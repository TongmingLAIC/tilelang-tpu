/*
 * Licensed to the Apache Software Foundation (ASF) under one
 * or more contributor license agreements.  See the NOTICE file
 * distributed with this work for additional information
 * regarding copyright ownership.  The ASF licenses this file
 * to you under the Apache License, Version 2.0 (the
 * "License"); you may not use this file except in compliance
 * with the License.  You may obtain a copy of the License at
 *
 *   http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing,
 * software distributed under the License is distributed on an
 * "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
 * KIND, either express or implied.  See the License for the
 * specific language governing permissions and limitations
 * under the License.
 */

/*! \file target/rv_tr_allocator.h
 *  \brief Issue-order allocation for compiler-owned BM1690E local views.
 */
#ifndef TVM_TL_TARGET_RV_TR_ALLOCATOR_H_
#define TVM_TL_TARGET_RV_TR_ALLOCATOR_H_

#include <algorithm>
#include <array>
#include <limits>
#include <map>
#include <string>
#include <tuple>
#include <vector>

#include <tvm/runtime/logging.h>

namespace tvm::codegen::rv_tr {

// This is the pool already used by the RV loop optimization. Other operators
// (e.g. TopK) have private registers and are boundaries, not participants.
constexpr int kFirst = 8;
constexpr int kCount = 8;

struct View {
  // An in-scope, whole-buffer descriptor fixes its address, shape and stride.
  // Empty tensor means a one-shot subregion: never share or hoist its binding.
  std::string tensor;
  std::string dtype;
  bool aligned;
  std::string broadcast_to;
  int reg;

  auto Key() const { return std::tie(tensor, dtype, aligned, broadcast_to); }
  bool SameView(const View &other) const { return Key() == other.Key(); }
};

struct Binding {
  View request;
  int slot;
  bool configure;
};

using Key = std::tuple<std::string, std::string, bool, std::string>;
using Uses = std::vector<View>;
using Step = std::vector<Binding>;

// A step is one instruction or a set of simultaneous loop requirements.
// A partially pinned loop can only appear at the end of a region.
inline std::vector<Step> Allocate(const std::vector<Uses> &steps,
                                  const Uses &pins, bool rename) {
  constexpr size_t never = std::numeric_limits<size_t>::max();
  struct Operand {
    int id;
    size_t next;
  };
  struct Slot {
    int id = -1;
    size_t next = never;
    bool pinned = false;
  };
  std::array<Slot, kCount> slots{};
  std::map<Key, int> ids;
  int next_id = 0;
  auto identify = [&](const View &v) {
    if (v.tensor.empty()) {
      return next_id++;
    }
    auto [it, inserted] = ids.emplace(v.Key(), next_id);
    next_id += inserted;
    return it->second;
  };
  for (const auto &pin : pins) {
    slots.at(pin.reg - kFirst) = {identify(pin), never, true};
  }

  // Reverse use chains. The destination consumes its descriptor even for an
  // overwrite. In-place operands at one instruction share a next-use point.
  std::vector<std::vector<Operand>> operands(steps.size());
  std::map<int, size_t> next;
  for (size_t i = steps.size(); i-- > 0;) {
    for (const auto &v : steps[i]) {
      int id = identify(v);
      auto it = next.find(id);
      operands[i].push_back({id, it == next.end() ? never : it->second});
    }
    for (const auto &use : operands[i]) {
      next[use.id] = i;
    }
  }

  std::vector<Step> plan(steps.size());
  for (size_t i = 0; i < steps.size(); ++i) {
    const auto &uses = operands[i];
    // Protect *all* current operands first. In particular the first miss
    // cannot evict a source we have yet to visit at the same instruction.
    std::array<bool, kCount> busy{};
    for (int j = 0; j < kCount; ++j) {
      busy[j] = slots[j].pinned ||
                std::any_of(uses.begin(), uses.end(), [&](const Operand &u) {
                  return slots[j].id == u.id;
                });
    }
    for (size_t k = 0; k < uses.size(); ++k) {
      const View &view = steps[i][k];
      const auto &use = uses[k];
      int chosen = view.reg - kFirst;
      ICHECK(chosen >= 0 && chosen < kCount);
      if (rename) {
        int best = -1;
        for (int j = 0; j < kCount; ++j) {
          if (slots[j].id == use.id) {
            best = j;
            break;
          }
          if (busy[j]) {
            continue;
          }
          // Reclaim a dead slot first. Under pressure evict the farthest
          // next use, breaking ties by the conventional operand register.
          if (best < 0 || slots[j].next > slots[best].next ||
              (slots[j].next == slots[best].next && j == chosen)) {
            best = j;
          }
        }
        ICHECK_GE(best, 0) << "RV TR plan exhausted its temporary slots";
        chosen = best;
      }
      auto &slot = slots[chosen];
      ICHECK(!slot.pinned || slot.id == use.id);
      plan[i].push_back({view, chosen + kFirst, slot.id != use.id});
      slot.id = use.id;
      slot.next = use.next;
      busy[chosen] = true;
    }
  }
  return plan;
}

// For each step S require |pins union S| <= kCount. This counts repeated
// operands once, but every sliced address needs a distinct scratch register.
// Fully pinned inner loops act as one step. Partial plans cannot be nested:
// their scratch registers may clobber live bindings of the enclosing loop.
inline Uses SelectPins(const std::vector<Uses> &steps, bool allow_partial) {
  struct Candidate {
    View view;
    size_t weight = 0;
  };
  std::map<Key, size_t> ids;
  std::vector<Candidate> candidates;
  std::vector<std::vector<size_t>> members(steps.size());
  std::vector<int> slack(steps.size(), kCount);
  for (size_t i = 0; i < steps.size(); ++i) {
    for (const auto &v : steps[i]) {
      if (v.tensor.empty()) {
        if (!allow_partial) {
          return {};
        }
        --slack[i];
        continue;
      }
      auto [it, inserted] = ids.emplace(v.Key(), candidates.size());
      if (inserted) {
        candidates.push_back({v});
      }
      const size_t id = it->second;
      auto &set = members[i];
      if (std::find(set.begin(), set.end(), id) == set.end()) {
        set.push_back(id);
        ++candidates[id].weight;
        --slack[i];
      }
    }
    ICHECK_GE(slack[i], 0);
  }
  if (!allow_partial && candidates.size() > kCount) {
    return {};
  }

  // Greedily reserve the most frequently needed feasible view. If a step
  // is already full, the next pin must be one of its current operands.
  Uses pins;
  while (pins.size() < kCount) {
    size_t full = 0;
    std::vector<size_t> covered(candidates.size(), 0);
    for (size_t i = 0; i < steps.size(); ++i) {
      if (slack[i] == 0) {
        ++full;
        for (size_t id : members[i]) {
          ++covered[id];
        }
      }
    }
    size_t best = candidates.size();
    for (size_t id = 0; id < candidates.size(); ++id) {
      if (covered[id] == full && candidates[id].weight > 0 &&
          (best == candidates.size() ||
           candidates[id].weight > candidates[best].weight)) {
        best = id;
      }
    }
    if (best == candidates.size()) {
      break;
    }
    candidates[best].weight = 0;
    auto v = candidates[best].view;
    v.reg = kFirst + static_cast<int>(pins.size());
    pins.push_back(v);
    for (size_t i = 0; i < steps.size(); ++i) {
      const auto &set = members[i];
      if (std::find(set.begin(), set.end(), best) == set.end()) {
        --slack[i];
      }
    }
  }
  return pins;
}

} // namespace tvm::codegen::rv_tr
#endif // TVM_TL_TARGET_RV_TR_ALLOCATOR_H_
