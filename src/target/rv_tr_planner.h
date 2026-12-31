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

/*! \file target/rv_tr_planner.h
 *  \brief Plan compiler-owned local tensor registers for the BM1690E RV
 * backend.
 */
#ifndef TVM_TL_TARGET_RV_TR_PLANNER_H_
#define TVM_TL_TARGET_RV_TR_PLANNER_H_

#include <tvm/tir/stmt.h>

#include <array>
#include <functional>
#include <optional>
#include <string>
#include <vector>

#include "rv_tr_allocator.h"

namespace tvm::codegen::rv_tr {

// Conventional TRs identify operands in the plan. Allocation can rename them.
// Both the collector and the RV emitter must agree on this operand order.
constexpr int kCopySrc = kFirst;
constexpr int kCopyDst = kFirst + 1;
constexpr int kLhs = kFirst;
constexpr int kRhs = kFirst + 1;
constexpr int kResult = kFirst + 2;

// The emitter owns the mappings from in-scope buffers to LMEM descriptors.
// A lookup supplies only the information needed to distinguish local views.
struct LocalDescriptor {
  std::string name;
  std::string dtype;
  std::array<int, 2> shape;
};

class Planner {
public:
  using Lookup =
      std::function<std::optional<LocalDescriptor>(const tir::Buffer &)>;
  explicit Planner(Lookup lookup);

  // A non-empty plan has one step per statement. Empty steps use ordinary
  // emission. No register state is carried from one sequence to the next.
  std::vector<Step> PlanSequence(const tir::SeqStmtNode *seq,
                                 const Uses &pins) const;

  // Plan a standalone loop or summarize its invariant views for a parent.
  // Nested summaries may not reserve scratch slots in the enclosing region.
  Uses PlanLoop(const tir::ForNode *loop, bool allow_partial) const;

  // In loop-only modes the emitter resolves operands against the preheader
  // instead of receiving an explicit per-statement plan.
  std::optional<int> PinnedSlot(const Uses &pins, const View &request) const;

private:
  bool CollectUses(const tir::Stmt &stmt, bool loop_only, Uses *uses) const;
  bool JointPlanning() const { return loop_mode_ == 2 && reuse_mode_ == 2; }

  Lookup lookup_;
  int loop_mode_;
  int reuse_mode_;
};

} // namespace tvm::codegen::rv_tr
#endif // TVM_TL_TARGET_RV_TR_PLANNER_H_
