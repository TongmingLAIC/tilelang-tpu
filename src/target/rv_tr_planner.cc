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

/*! \file target/rv_tr_planner.cc
 *  \brief Analyze RV descriptor uses and plan register bindings before
 * emission.
 */
#include "rv_tr_planner.h"

#include <tvm/ir/transform.h>
#include <tvm/tir/builtin.h>
#include <tvm/tir/op.h>
#include <tvm/tir/stmt_functor.h>

#include <algorithm>
#include <utility>

#include "../op/op.h"

namespace tvm::codegen::rv_tr {
using namespace tir;

namespace {
// 0: original emission, 1: preserve unambiguous slots, 2: allocate views.
constexpr const char *kRVLoopTR = "tl.tpu_rv_loop_tr";
TVM_REGISTER_PASS_CONFIG_OPTION(kRVLoopTR, Integer);
// 0: original emission, 1: eliminate same-slot writes, 2: also rename by
// lifetime.
constexpr const char *kRVTRReuse = "tl.tpu_rv_tr_reuse";
TVM_REGISTER_PASS_CONFIG_OPTION(kRVTRReuse, Integer);

int ReadMode(const char *key) {
  auto ctx = transform::PassContext::Current();
  auto value = ctx->GetConfig<Integer>(key, Integer(2)).value().IntValue();
  ICHECK(value >= 0 && value <= 2) << key << " expects 0..2";
  return static_cast<int>(value);
}
} // namespace

Planner::Planner(Lookup lookup)
    : lookup_(std::move(lookup)), loop_mode_(ReadMode(kRVLoopTR)),
      reuse_mode_(ReadMode(kRVTRReuse)) {}

std::vector<Step> Planner::PlanSequence(const SeqStmtNode *seq,
                                        const Uses &pins) const {
  if (!reuse_mode_ || (!pins.empty() && !JointPlanning())) {
    return {};
  }

  // Plan each straight-line region independently. A barrier (including a
  // branch, sync, or operator with private registers) ends all bindings.
  std::vector<Step> plan(seq->seq.size());
  std::vector<Uses> region;
  auto flush = [&](size_t end) {
    if (region.empty()) {
      return;
    }
    auto steps = Allocate(region, pins, reuse_mode_ == 2);
    std::move(steps.begin(), steps.end(), plan.begin() + (end - steps.size()));
    region.clear();
  };
  for (size_t i = 0; i < seq->seq.size(); ++i) {
    const Stmt &stmt = seq->seq[i];
    Uses uses;
    if (CollectUses(stmt, false, &uses)) {
      region.push_back(std::move(uses));
      continue;
    }
    // A partially pinned loop may consume incoming bindings, but its
    // scratch slots have unknown contents on exit. End the region there.
    ICHECK(pins.empty());
    if (const auto *loop = stmt.as<ForNode>(); loop && JointPlanning()) {
      auto partial = PlanLoop(loop, true);
      if (!partial.empty()) {
        region.push_back(std::move(partial));
        flush(i + 1);
        continue;
      }
    }
    flush(i);
  }
  flush(seq->seq.size());
  return plan;
}

// Collect only instructions whose complete TR footprint is known. Operand,
// ownership and bounds validation is still performed by the normal emitter.
bool Planner::CollectUses(const Stmt &stmt, bool loop_only,
                          Uses *requests) const {
  if (const auto *loop = stmt.as<ForNode>()) {
    if (loop_only || loop_mode_ != 2 || !as_const_int(loop->min)) {
      return false;
    }
    *requests = PlanLoop(loop, false);
    return !requests->empty();
  }
  const auto *eval = stmt.as<EvaluateNode>();
  const auto *call = eval ? eval->value.as<CallNode>() : nullptr;
  if (!call || !call->op.same_as(builtin::call_extern()) ||
      call->args.empty()) {
    return false;
  }
  const auto *symbol = call->args[0].as<StringImmNode>();
  if (!symbol) {
    return false;
  }
  const std::string &name = symbol->value;
  const bool copy = name == "tl.tpu.copy";
  const bool fill = !loop_only && name == "tl.tpu.fill";
  const bool gemm = name == "tl.tpu.gemm";
  const bool elementwise =
      name == "tl.tpu.mul" || name == "tl.tpu.add" || name == "tl.tpu.sub" ||
      (!loop_only && (name == "tl.tpu.max" || name == "tl.tpu.div"));
  if ((!copy && !fill && !gemm && !elementwise) ||
      call->args.size() != ((copy || fill) ? 3U
                            : gemm         ? 10U
                                           : 4U)) {
    return false;
  }
  // copy(src, dst), gemm(A, B, C), elementwise(dst, lhs, rhs), fill(dst).
  constexpr int copy_slots[] = {kCopySrc, kCopyDst};
  constexpr int gemm_slots[] = {kLhs, kRhs, kResult};
  constexpr int arithmetic_slots[] = {kResult, kLhs, kRhs};
  const int *slots = copy ? copy_slots : gemm ? gemm_slots : arithmetic_slots;
  const size_t count = fill ? 1 : copy ? 2 : 3;
  std::optional<LocalDescriptor> dst;
  for (size_t i = 1; i <= count; ++i) {
    const auto *region = call->args[i].as<CallNode>();
    if (!region || !region->op.same_as(tl::RegionOp::Get()) ||
        region->args.empty()) {
      return false;
    }
    const auto *load = region->args[0].as<BufferLoadNode>();
    if (!load) {
      return false;
    }
    const auto &buffer = load->buffer;
    // A nested extern in an address expression may have side effects.
    if (copy) {
      bool nested = false;
      tir::PostOrderVisit(call->args[i], [&](const ObjectRef &node) {
        const auto *c = node.as<CallNode>();
        nested |= c && c != region;
      });
      if (nested) {
        return false;
      }
      if (buffer.scope() == "global") {
        continue;
      }
    }
    const DataType dtype = buffer->dtype;
    if (buffer.scope() == "local.matrix" || buffer->shape.size() != 2 ||
        load->indices.size() != 2 || region->args.size() != 4 ||
        (dtype != DataType::Float(16) && dtype != DataType::BFloat(16) &&
         dtype != DataType::Float(32)) ||
        (gemm && i != 3 && dtype == DataType::Float(32))) {
      return false;
    }
    const auto local = lookup_(buffer);
    if (!local) {
      return false;
    }
    // A sliced copy is a fresh view every time. Retain the original
    // address and stride calculation, and never hoist it out of a loop.
    bool whole = true;
    for (size_t axis = 0; axis < 2; ++axis) {
      const auto &index = load->indices[axis];
      const auto *ramp = index.as<RampNode>();
      if (!is_zero(ramp ? ramp->base : index) ||
          !StructuralEqual()(region->args[axis + 2], buffer->shape[axis])) {
        whole = false;
        break;
      }
    }
    if (!whole && (loop_only || !copy)) {
      return false;
    }
    std::string broadcast;
    if (elementwise && i == 1) {
      dst = local;
    } else if (elementwise && i == 3 && local->shape != dst->shape) {
      broadcast = dst->name;
    }
    requests->push_back({whole ? local->name : "", local->dtype, !copy,
                         broadcast, slots[i - 1]});
  }
  return true;
}

Uses Planner::PlanLoop(const ForNode *op, bool allow_partial) const {
  const auto *extent = as_const_int(op->extent);
  const auto *seq = op->body.as<SeqStmtNode>();
  if (!loop_mode_ || op->kind != ForKind::kSerial || !extent || *extent < 2 ||
      !seq) {
    return {};
  }

  if (JointPlanning()) {
    if (!as_const_int(op->min)) {
      return {};
    }
    std::vector<Uses> steps;
    for (const Stmt &stmt : seq->seq) {
      steps.emplace_back();
      if (!CollectUses(stmt, false, &steps.back())) {
        return {};
      }
    }
    return SelectPins(steps, allow_partial);
  }

  // Preserve the original loop-only policy for all other configurations.
  Uses requests;
  for (const Stmt &stmt : seq->seq) {
    if (!CollectUses(stmt, true, &requests)) {
      return {};
    }
  }

  // Give arithmetic operands their usual slots first. In mode 1 leave
  // conflicting slots in the loop. In mode 2 pin each unique view to a
  // distinct TR, staying inside the TR8..15 range used by this backend.
  std::stable_sort(
      requests.begin(), requests.end(),
      [](const auto &a, const auto &b) { return a.aligned > b.aligned; });
  Uses plan;
  for (auto view : requests) {
    if (loop_mode_ == 1 &&
        std::any_of(requests.begin(), requests.end(), [&](const auto &other) {
          return other.reg == view.reg && !view.SameView(other);
        })) {
      continue;
    }
    if (std::any_of(plan.begin(), plan.end(), [&](const auto &p) {
          return view.SameView(p) && (loop_mode_ == 2 || p.reg == view.reg);
        })) {
      continue;
    }
    auto busy = [&](int reg) {
      return std::any_of(plan.begin(), plan.end(),
                         [&](const auto &p) { return p.reg == reg; });
    };
    if (busy(view.reg)) {
      view.reg = kFirst;
      while (busy(view.reg)) {
        ++view.reg;
      }
      if (view.reg >= kFirst + kCount) {
        return {};
      }
    }
    plan.push_back(view);
  }
  return plan;
}

std::optional<int> Planner::PinnedSlot(const Uses &pins,
                                       const View &request) const {
  for (const auto &view : pins) {
    if ((loop_mode_ == 2 || request.reg == view.reg) &&
        view.SameView(request)) {
      return view.reg;
    }
  }
  // Mode 1 deliberately leaves conflicting slots dynamically configured.
  // Never overwrite a pinned slot if planning and emission drift apart.
  ICHECK_EQ(loop_mode_, 1);
  for (const auto &view : pins) {
    ICHECK_NE(view.reg, request.reg);
  }
  return std::nullopt;
}

} // namespace tvm::codegen::rv_tr
