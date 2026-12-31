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

/*! \file target/codegen_rv.cc
 *  \brief BM1690E RV Tensor instruction selection for portable TPU ops.
 */

#include "codegen_tpu.h"

#include <tvm/runtime/logging.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace tvm {
namespace codegen {

namespace {

std::string RVDTypeName(DataType dtype) {
  if (dtype == DataType::Float(32)) {
    return "DT_FP32";
  }
  if (dtype == DataType::Float(16)) {
    return "DT_FP16";
  }
  if (dtype == DataType::BFloat(16)) {
    return "DT_BFP16";
  }
  if (dtype.is_e4m3_float8()) {
    return "DT_FP8E4M3";
  }
  if (dtype.is_e5m2_float8()) {
    return "DT_FP8E5M2";
  }
  LOG(FATAL) << "RV Tensor floating-point lowering does not support dtype "
             << dtype;
  return "DT_FP32";
}

void CheckRVShape(const std::vector<int> &shape, const char *operation,
                  const char *operand) {
  ICHECK_EQ(shape.size(), 2U)
      << "RV Tensor " << operation << " expects a TileLang 2-D local tile for "
      << operand;
  for (int extent : shape) {
    ICHECK_GT(extent, 0) << "RV Tensor " << operation << " requires positive "
                         << operand << " extents";
    ICHECK_LT(extent, 1 << 16)
        << "RV Tensor " << operation << " descriptor extent exceeds 16 bits";
  }
}

} // namespace

void CodeGenTileLangTPU::EmitRVTopK(
    const std::string &dst, const std::string &indices, const std::string &src,
    DataType dtype, bool is_local, int rows, int length, int k, bool descending,
    const std::vector<std::string> &workspace) {
  int width = 32;
  while (width < length) {
    width *= 2;
  }
  auto line = [&](const std::string &text) {
    PrintIndent();
    stream << text << "\n";
  };
  auto instruction = [&](const std::string &text) {
    line(text);
    line("rvt_sync_i(0xdeadbeef, 0);");
  };
  auto constant = [&](int reg, const std::string &value) {
    line("rv_topk_constant = " + value + ";");
    line("rvt_cr(" + std::to_string(reg) +
         ", PRECISION(DT_UINT32), SIGN(DT_UINT32), &rv_topk_constant);");
  };
  // DMA views retain their parent stride when selecting a prefix or column.
  auto view = [&](const std::string &tensor, const std::string &name,
                  const std::string &offset, int columns) {
    line("__tilelang_tpu_tensor_info " + name + " = " + tensor + ";");
    line(name + ".addr += " + offset + ";");
    line(name + ".shape.w = " + std::to_string(columns) + ";");
  };
  auto io_descriptor = [&](const std::string &tensor, int reg) {
    if (is_local) {
      EmitRVDescriptor(tensor, reg, false, "DT_UINT32", false);
    } else {
      // Whole global vectors may carry an implicit (zero-initialized) stride.
      line("rvt_gr(" + std::to_string(reg) +
           ", PRECISION(DT_UINT32), SIGN(DT_UINT32), " + tensor +
           ".addr, CONTINUOUS_LAYOUT, (array4_t){1, 1, 1, " + tensor +
           ".shape.w}, (int *)NULL);");
    }
  };

  line("{");
  line("uint64_t rv_topk_constant;");
  constant(1, "0");
  constant(2, "1");
  constant(3, "0x80000000ULL");
  constant(4, "0x7fffffffULL");
  constant(5, "0x7f800000ULL");
  constant(6, "0xffffffffULL");
  line("rvt_cfg_satu(0, false);");
  line("rvt_cfg_round_mode(0);");
  // TR8..14: value bits, ordering keys, original indices, partner, mask,
  // temporary, and immutable positions. TR15 holds the UINT16 permutation.
  for (int i = 0; i < 7; ++i) {
    EmitRVDescriptor(workspace[i], 8 + i, false, "DT_UINT32", true);
  }
  line("rvt_tr(15, PRECISION(DT_UINT16), SIGN(DT_UINT16), " +
       workspace[7] + ".addr, CONTINUOUS_LAYOUT, (array4_t){1, " +
       std::to_string(rows) + ", 1, " + std::to_string(width) +
       "}, (int *)NULL);");

  // Construct the index ramp with RV constant broadcasts and column DMA.
  // No tensor value or sorting decision is read by the host CPU.
  view(workspace[5], "rv_topk_column", "0", 1);
  // Keep the parent channel stride for rows that wrap to the same NPU lane.
  // Recomputing an aligned layout from W=1 misaddresses those rows on hardware.
  EmitRVDescriptor("rv_topk_column", 16, false, "DT_UINT32", false);
  line("for (int rv_topk_i = 0; rv_topk_i < " + std::to_string(width) +
       "; ++rv_topk_i) {");
  constant(7, "rv_topk_i");
  instruction("rvt_cp(16, 7);");
  view(workspace[6], "rv_topk_position", "rv_topk_i * 4", 1);
  EmitRVDescriptor("rv_topk_position", 17, false, "DT_UINT32", false);
  instruction("rvt_dma_cp(17, 16);");
  line("}");
  instruction("rvt_cp(10, 14);");
  instruction("rvt_cp(8, 1);");
  view(workspace[0], "rv_topk_input", "0", length);
  EmitRVDescriptor("rv_topk_input", 17, false, "DT_UINT32", false);
  io_descriptor(src, is_local ? 16 : 32);
  instruction(is_local ? "rvt_dma_cp(17, 16);" : "rvt_dma_ld(17, 32);");

  // Sort unsigned integer keys while moving the original 32-bit payload.
  // This preserves NaN payloads, subnormals, signed zeros, and integer bits.
  if (dtype == DataType::Float(32)) {
    instruction("rvt_and(13, 8, 4);");
    instruction("rvt_xor(11, 8, 3);");
    instruction("rvt_not(9, 8);");
    instruction("rvt_cmpgt(9, 8, 4, 9, 11);");
    instruction("rvt_cmpeq(9, 13, 1, 3, 9);");
    instruction("rvt_cmpgt(9, 13, 5, 6, 9);");
  } else if (dtype == DataType::Int(32)) {
    instruction("rvt_xor(9, 8, 3);");
  } else {
    instruction("rvt_cp(9, 8);");
  }
  constant(7, std::to_string(length));
  instruction("rvt_cmplt(9, 14, 7, 9, " +
              std::string(descending ? "1" : "6") + ");");

  // Bitonic compare-exchange network. Each compare uses (key, original
  // index), so ties are stable. Padding sorts after all real elements.
  line("for (int rv_topk_span = 2; rv_topk_span <= " +
       std::to_string(width) + "; rv_topk_span *= 2) {");
  line("for (int rv_topk_step = rv_topk_span / 2; rv_topk_step > 0; "
       "rv_topk_step /= 2) {");
  constant(7, "rv_topk_step");
  instruction("rvt_xor(13, 14, 7);");
  instruction("rvt_cvt_i2i(15, 13);");
  instruction("rvt_gather(11, 10, 15, 1, 1, 1);");
  instruction("rvt_cmplt(12, 10, 11, 2, 1);");
  instruction("rvt_gather(11, 9, 15, 1, 1, 1);");
  instruction("rvt_cmpeq(12, 9, 11, 12, 1);");
  instruction(std::string(descending ? "rvt_cmpgt" : "rvt_cmplt") +
              "(12, 9, 11, 2, 12);");
  instruction("rvt_and(11, 14, 7);");
  instruction("rvt_cmpeq(11, 11, 1, 2, 1);");
  constant(7, "rv_topk_span");
  instruction("rvt_and(13, 14, 7);");
  instruction("rvt_cmpeq(13, 13, 1, 2, 1);");
  instruction("rvt_xor(13, 13, 11);");
  instruction("rvt_xor(12, 12, 13);");
  for (int reg = 8; reg <= 10; ++reg) {
    instruction("rvt_gather(11, " + std::to_string(reg) + ", 15, 1, 1, 1);");
    instruction("rvt_cmpeq(13, 12, 2, " + std::to_string(reg) + ", 11);");
    instruction("rvt_cp(" + std::to_string(reg) + ", 13);");
  }
  line("}");
  line("}");

  const std::vector<std::string> outputs = {dst, indices};
  for (size_t i = 0; i < outputs.size(); ++i) {
    const std::string input_view = "rv_topk_result" + std::to_string(i);
    const std::string output_view = "rv_topk_output" + std::to_string(i);
    view(workspace[i == 0 ? 0 : 2], input_view, "0", k);
    view(outputs[i], output_view, "0", k);
    EmitRVDescriptor(input_view, 16, false, "DT_UINT32", false);
    io_descriptor(output_view, is_local ? 17 : 32);
    instruction(is_local ? "rvt_dma_cp(17, 16);" : "rvt_dma_st(32, 16);");
  }
  line("}");
}

void CodeGenTileLangTPU::EmitRVDescriptor(const std::string &tensor,
                                          int register_id, bool is_global,
                                          const std::string &dtype,
                                          bool hw_aligned) {
  const bool is_float = dtype == "DT_FP32" || dtype == "DT_FP16" ||
                        dtype == "DT_BFP16" || dtype == "DT_FP8E5M2" ||
                        dtype == "DT_FP8E4M3";
  PrintIndent();
  stream << (is_global ? "rvt_gr(" : "rvt_tr(") << register_id << ", PRECISION("
         << dtype << "), " << (is_float ? "FP8TYPE(" : "SIGN(") << dtype
         << "), " << tensor << ".addr, "
         << (hw_aligned ? "HW_ALIGN_LAYOUT" : "FREE_LAYOUT")
         << ", (array4_t){.n=" << tensor << ".shape.n, .c=" << tensor
         << ".shape.c, .h=" << tensor << ".shape.h, .w=" << tensor
         << ".shape.w}, "
         << (hw_aligned ? "(int *)NULL" : "(int *)&" + tensor + ".stride")
         << ");\n";
}

void CodeGenTileLangTPU::InitRVPlanner() {
  auto lookup = [this](const Buffer &buffer)
      -> std::optional<rv_tr::LocalDescriptor> {
    const auto *var = buffer->data.get();
    const auto name = var_idmap_.find(var);
    const auto shape = descriptor_shape4_.find(var);
    if (!buffer_addrs_.count(var) || name == var_idmap_.end() ||
        shape == descriptor_shape4_.end()) {
      return std::nullopt;
    }
    // Rank-two views are lowered as [1, rows, 1, columns].
    const auto &dims = shape->second;
    return rv_tr::LocalDescriptor{name->second, RVDTypeName(buffer->dtype),
                                  {dims[1], dims[3]}};
  };
  rv_planner_.emplace(std::move(lookup));
}

rv_tr::Uses CodeGenTileLangTPU::EmitRVLoopPreheader(const ForNode *op) {
  if (!rv_tr_step_) {
    auto pins = rv_planner_->PlanLoop(op, true);
    for (const auto &view : pins) {
      EmitRVLocalView(view);
    }
    return pins;
  }
  // The enclosing sequence may already hold some of the invariant views.
  rv_tr::Uses pins;
  for (const auto &binding : *rv_tr_step_) {
    auto &view = pins.emplace_back(binding.request);
    view.reg = binding.slot;
    if (binding.configure) {
      EmitRVLocalView(view);
    }
  }
  rv_tr_step_ = nullptr;
  return pins;
}

void CodeGenTileLangTPU::EmitRVLocalView(const rv_tr::View &view) {
  if (view.broadcast_to.empty()) {
    EmitRVDescriptor(view.tensor, view.reg, false, view.dtype, view.aligned);
    return;
  }
  // W broadcast uses the destination shape but the source address. A
  // shape-(M,1) DMA descriptor for the same source cannot serve both uses.
  const auto &src = view.tensor;
  const auto &dst = view.broadcast_to;
  PrintIndent();
  stream << "rvt_tr(" << view.reg << ", PRECISION(" << view.dtype << "), FP8TYPE("
         << view.dtype << "), " << src
         << ".addr, FREE_LAYOUT, (array4_t){.n=" << dst
         << ".shape.n, .c=" << dst << ".shape.c, .h=" << dst
         << ".shape.h, .w=" << dst << ".shape.w}, (int[4]){" << src
         << ".stride.n, " << src << ".stride.c, " << src
         << ".stride.h, 0});\n";
}

const rv_tr::Binding &CodeGenTileLangTPU::RVBinding(int reg) const {
  ICHECK(rv_tr_step_);
  const auto &step = *rv_tr_step_;
  auto it = std::find_if(step.begin(), step.end(), [&](const auto &binding) {
    return binding.request.reg == reg;
  });
  ICHECK(it != step.end()) << "Missing RV TR operand " << reg;
  return *it;
}

int CodeGenTileLangTPU::BindRVLocal(const std::string &tensor, int reg,
                                    const std::string &dtype, bool aligned,
                                    const std::string &broadcast_to) {
  const rv_tr::View request{tensor, dtype, aligned, broadcast_to, reg};
  if (rv_tr_step_) {
    const auto &binding = RVBinding(reg);
    ICHECK(binding.request.SameView(request) ||
           (binding.request.tensor.empty() && binding.configure &&
            binding.request.dtype == dtype && !aligned && broadcast_to.empty()))
        << "RV TR plan and emitted view disagree for " << tensor;
    if (binding.configure) {
      auto view = request;
      view.reg = binding.slot;
      EmitRVLocalView(view);
    }
    return binding.slot;
  }
  if (!rv_pins_.empty()) {
    if (auto slot = rv_planner_->PinnedSlot(rv_pins_, request)) {
      return *slot;
    }
  }
  EmitRVLocalView(request);
  return reg;
}

void CodeGenTileLangTPU::EmitRVCopy(const std::string &src, bool src_is_global,
                                    const std::string &src_dtype,
                                    const std::string &dst, bool dst_is_global,
                                    const std::string &dst_dtype) {
  // The DMA descriptors deliberately use FREE layout.  A TileLang region can
  // be a sub-view whose logical width is smaller than its parent's physical
  // HW-aligned row, so recomputing an aligned stride from the region shape is
  // not generally correct.
  auto bind = [&](const std::string &tensor, int reg, bool global,
                  const std::string &dtype) {
    if (!global) {
      return BindRVLocal(tensor, reg, dtype, false);
    }
    EmitRVDescriptor(tensor, reg, true, dtype, false);
    return reg;
  };
  const int src_register =
      bind(src, src_is_global ? 32 : rv_tr::kCopySrc, src_is_global, src_dtype);
  // A single-global-operand transfer can reuse GR32.  GR33 is only needed
  // when both endpoints are global and GR32 is already occupied by src.
  const int dst_reg = dst_is_global ? (src_is_global ? 33 : 32) : rv_tr::kCopyDst;
  const int dst_register = bind(dst, dst_reg, dst_is_global, dst_dtype);

  if (src_dtype != dst_dtype) {
    ICHECK(!src_is_global && !dst_is_global)
        << "RV Tensor copy-and-convert requires two local tensors; DMA does "
           "not perform dtype conversion";
    auto is_supported_float = [](const std::string &dtype) {
      return dtype == "DT_FP16" || dtype == "DT_BFP16" ||
             dtype == "DT_FP32" || dtype == "DT_FP8E4M3" ||
             dtype == "DT_FP8E5M2";
    };
    ICHECK(is_supported_float(src_dtype) && is_supported_float(dst_dtype))
        << "RV Tensor rvt_cvt_f2f only accepts supported floating-point "
           "source/destination types; integer conversion requires a distinct "
           "rvt_cvt_i2i/i2f/f2i lowering";
    PrintIndent();
    stream << "rvt_cfg_satu(0, true);\n";
    PrintIndent();
    stream << "rvt_cfg_round_mode(0);\n";
    PrintIndent();
    stream << "rvt_cvt_f2f(" << dst_register << ", " << src_register << ");\n";
    return;
  }

  PrintIndent();
  if (src_is_global && !dst_is_global) {
    stream << "rvt_dma_ld(" << dst_register << ", " << src_register << ");\n";
  } else if (!src_is_global && dst_is_global) {
    stream << "rvt_dma_st(" << dst_register << ", " << src_register << ");\n";
  } else {
    stream << "rvt_dma_cp(" << dst_register << ", " << src_register << ");\n";
  }
}

void CodeGenTileLangTPU::EmitRVMatrixCopy(const std::string &src,
                                          bool src_is_global,
                                          const std::string &dst,
                                          bool dst_is_global, DataType dtype,
                                          int64_t rows, int64_t cols) {
  ICHECK_EQ(dtype, DataType::Float(32));
  constexpr int64_t kElementsPerEU = 16;
  ICHECK_EQ(cols % kElementsPerEU, 0)
      << "RV FP32 matrix width must be a multiple of 16";
  ICHECK_NE(src_is_global, dst_is_global)
      << "RV matrix copy requires exactly one global operand";
  const std::string matrix_shape =
      "(array4_t){.n=" + std::to_string(rows) +
      ", .c=" + std::to_string(cols / kElementsPerEU) +
      ", .h=1, .w=" + std::to_string(kElementsPerEU) + "}";
  auto emit_global = [&](const std::string &tensor, int register_id) {
    PrintIndent();
    stream << "rvt_gr(" << register_id
           << ", PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << tensor
           << ".addr, FREE_LAYOUT, " << matrix_shape << ", (int[4]){" << tensor
           << ".stride.c, " << kElementsPerEU << ", " << kElementsPerEU
           << ", 1});\n";
  };
  auto emit_local = [&](const std::string &tensor, int register_id) {
    PrintIndent();
    stream << "rvt_tr(" << register_id
           << ", PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << tensor
           << ".addr, HW_ALIGN_LAYOUT, " << matrix_shape << ", (int *)NULL);\n";
  };
  if (src_is_global) {
    emit_global(src, 32);
    emit_local(dst, 9);
    PrintIndent();
    stream << "rvt_dma_ld(9, 32);\n";
  } else {
    emit_local(src, 8);
    emit_global(dst, 32);
    PrintIndent();
    stream << "rvt_dma_st(32, 8);\n";
  }
}

void CodeGenTileLangTPU::EmitRVFill(const std::string &dst, DataType dtype,
                                    double value) {
  const auto type = RVDTypeName(dtype);
  const int reg = BindRVLocal(dst, rv_tr::kResult, type, true);
  EmitRVConstant(value, type);
  stream << "rvt_cp(" << reg << ", 1);\n";
}

void CodeGenTileLangTPU::EmitRVGemm(const std::string &a, const std::string &b,
                                    const std::string &c, DataType a_dtype,
                                    DataType b_dtype, DataType c_dtype,
                                    bool transpose_a, bool transpose_b,
                                    bool accumulate, int64_t m, int64_t n,
                                    int64_t k) {
  ICHECK(a_dtype == b_dtype)
      << "RV Tensor GEMM requires matching A/B dtypes, got " << a_dtype
      << " and " << b_dtype;
  const bool is_fp32 = a_dtype == DataType::Float(32);
  const bool is_fp8 = a_dtype.is_e4m3_float8() || a_dtype.is_e5m2_float8();
  ICHECK(is_fp32 || a_dtype == DataType::Float(16) ||
         a_dtype == DataType::BFloat(16) || is_fp8)
      << "RV Tensor GEMM accepts FP8, FP16, BF16, or FP32 TileLang inputs, got "
      << a_dtype;
  if (is_fp32) {
    ICHECK_EQ(c_dtype, DataType::Float(32))
        << "RV Tensor FP32 GEMM requires an FP32 output/accumulator";
    ICHECK(!transpose_b)
        << "RV Tensor FP32 GEMM uses rvt_fmm_nn and requires KxN weights; "
           "transpose_B is available only on the FP16/BF16 fmm2 path";
  } else {
    ICHECK(!transpose_a)
        << "RV Tensor FP16/BF16/FP8 fmm2 does not expose a standalone "
           "transpose-A form";
    ICHECK(
        (accumulate && c_dtype == DataType::Float(32)) ||
        (!accumulate && (c_dtype == DataType::Float(32) ||
                         (!is_fp8 && c_dtype == a_dtype))))
        << "RV Tensor accumulating and FP8 fmm2 forms require an FP32 C tile; "
           "FP16/BF16 overwrite mode also permits C to match A/B, got "
        << c_dtype;
  }
  ICHECK_GT(m, 0);
  ICHECK_GT(n, 0);
  ICHECK_GT(k, 0);
  ICHECK_LT(m, 1 << 16);
  ICHECK_LT(n, 1 << 16);
  ICHECK_LT(k, 1 << 16);

  int ar = rv_tr::kLhs, br = rv_tr::kRhs, cr = rv_tr::kResult;
  if (is_fp32) {
    constexpr int64_t kElementsPerEU = 16;
    auto emit_matrix = [&](const std::string &tensor, int register_id,
                           int64_t rows, int64_t cols) {
      ICHECK_EQ(cols % kElementsPerEU, 0)
          << "RV FP32 matrix width must be a multiple of 16";
      PrintIndent();
      stream << "rvt_tr(" << register_id
             << ", PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << tensor
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=" << rows
             << ", .c=" << cols / kElementsPerEU
             << ", .h=1, .w=" << kElementsPerEU << "}, (int *)NULL);\n";
    };
    emit_matrix(a, 8, transpose_a ? k : m, transpose_a ? m : k);
    emit_matrix(b, 9, k, n);
    emit_matrix(c, 10, m, n);
  } else {
    ar = BindRVLocal(a, ar, RVDTypeName(a_dtype), true);
    br = BindRVLocal(b, br, RVDTypeName(b_dtype), true);
    cr = BindRVLocal(c, cr, RVDTypeName(c_dtype), true);
  }
  PrintIndent();
  stream << "rvt_cfg_satu(0, false);\n";
  PrintIndent();
  if (is_fp32) {
    const char *instruction = transpose_a
                                  ? (accumulate ? "rvt_fmma_tn" : "rvt_fmm_tn")
                                  : (accumulate ? "rvt_fmma_nn" : "rvt_fmm_nn");
    stream << instruction
           << "(10, 8, 9, 0, 0);\n";
    return;
  }
  stream << "rvt_cfg_quant(0);\n";
  PrintIndent();
  // Accumulation is an explicit semantic bit; fmm2 has both variants.
  const char *instruction = nullptr;
  if (transpose_b) {
    instruction = accumulate ? "rvt_fmm2a_nt" : "rvt_fmm2_nt";
  } else {
    instruction = accumulate ? "rvt_fmm2a_nn" : "rvt_fmm2_nn";
  }
  stream << instruction << "(" << cr << ", " << ar << ", " << br
         << ", 0, 0, 0);\n";
}

void CodeGenTileLangTPU::EmitRVElementwise(
    const std::string &operation, const std::string &dst,
    const std::string &src0, const std::string &src1, DataType dst_dtype,
    DataType src0_dtype, DataType src1_dtype, const std::vector<int> &dst_shape,
    const std::vector<int> &src0_shape, const std::vector<int> &src1_shape) {
  CheckRVShape(dst_shape, operation.c_str(), "output");
  CheckRVShape(src0_shape, operation.c_str(), "lhs");
  CheckRVShape(src1_shape, operation.c_str(), "rhs");
  ICHECK(dst_dtype == src0_dtype && dst_dtype == src1_dtype)
      << "RV Tensor " << operation
      << " currently requires matching input/output dtypes";
  RVDTypeName(dst_dtype);
  if (operation == "div") {
    ICHECK(dst_dtype == DataType::Float(16) ||
           dst_dtype == DataType::BFloat(16) ||
           dst_dtype == DataType::Float(32))
        << "rvt_fdiv only supports FP16, BF16, and FP32";
  }
  ICHECK(dst_shape == src0_shape) << "RV Tensor " << operation
                                  << " requires output and lhs shapes to match";
  ICHECK(src1_shape == dst_shape ||
         (src1_shape[0] == dst_shape[0] && src1_shape[1] == 1))
      << "RV Tensor " << operation
      << " only supports an equal rhs shape or W-dimension broadcast for the "
         "current 2-D TileLang mapping";
  const bool rhs_w_broadcast = src1_shape != dst_shape;

  const int lhs =
      BindRVLocal(src0, rv_tr::kLhs, RVDTypeName(src0_dtype), true);
  const int rhs =
      BindRVLocal(src1, rv_tr::kRhs, RVDTypeName(src1_dtype), true,
                  rhs_w_broadcast ? dst : "");
  const int out =
      BindRVLocal(dst, rv_tr::kResult, RVDTypeName(dst_dtype), true);
  PrintIndent();
  stream << "rvt_cfg_satu(0, false);\n";
  PrintIndent();
  stream << "rvt_cfg_round_mode(0);\n";
  if (operation == "div") {
    PrintIndent();
    stream << "rvt_cfg_rsqrt_iter(3);\n";
  }
  PrintIndent();
  stream << "rvt_f" << operation << "(" << out << ", " << lhs << ", " << rhs
         << ");\n";
}

// Extended operations own their fixed registers until the completion fence.
// Most use CR1 and TR8..11; DQ2 also owns CR2 and TR12..13.
// Use SDK descriptor constructors (including SIGN for integer views).
void CodeGenTileLangTPU::EmitRVConstant(double value,
                                        const std::string &dtype) {
  std::ostringstream literal;
  if (std::isinf(value)) {
    literal << (value > 0 ? "INFINITY" : "(-INFINITY)");
  } else if (std::isnan(value)) {
    literal << "NAN";
  } else {
    literal << std::scientific << std::setprecision(17) << value << "f";
  }
  stream << "{\nscalar_t rv_scalar = {.f32 = " << literal.str() << "};\n";
  // The .f32 initializer already supplies the bits consumed by an FP32 CR.
  if (dtype != "DT_FP32") {
    stream << "rv_scalar = tpu_cast(rv_scalar, " << dtype
           << ", DT_FP32, RM_HALF_TO_EVEN);\n";
  }
  stream << "uint64_t rv_bits = rv_scalar.u32;\n"
         << "rvt_cr(1, PRECISION(" << dtype << "), "
         << (dtype == "DT_INT32" ? "SIGN(" : "FP8TYPE(") << dtype
         << "), &rv_bits);\n}\n";
}

void CodeGenTileLangTPU::EmitRVScalar(const std::string &operation,
                                      const std::string &dst,
                                      const std::string &src, DataType dtype,
                                      double value) {
  const auto type = RVDTypeName(dtype);
  EmitRVDescriptor(src, 8, false, type, true);
  EmitRVDescriptor(dst, 10, false, type, true);
  EmitRVConstant(value, type);
  stream << "rvt_cfg_satu(0, false);\nrvt_cfg_round_mode(0);\n"
         << "rvt_f" << operation << "(10, 8, 1);\n";
}

void CodeGenTileLangTPU::EmitRVReduction(const std::string &operation,
                                         const std::string &src,
                                         const std::string &dst,
                                         const std::string &scratch,
                                         DataType dtype, int width) {
  const auto type = RVDTypeName(dtype);
  ICHECK(operation == "sum" || operation == "max")
      << "RV Tensor reduction supports sum or max, got " << operation;
  ICHECK_GT(width, 0);
  ICHECK_LT(width, 1 << 16)
      << "RV Tensor reduction width exceeds the stencil field";
  EmitRVDescriptor(src, 8, false, type, true);
  EmitRVDescriptor(dst, 10, false, type, true);
  // A rank-2 TileLang tile is described as (1, rows, 1, width). Pool across
  // W, keeping C (the TileLang row axis) unchanged.
  // Reset padding/insertion explicitly because these CSRs are shared by all
  // pooling instructions in the kernel.
  stream << "{\nuint32_t rv_pool_zero = 0;\n"
         << "rvt_cfg_pad(0, (array4_t){.n=0, .c=0, .h=0, .w=0}, "
            "&rv_pool_zero);\n"
         << "rvt_cfg_insrt(0, 0, 0, 0, &rv_pool_zero);\n}\n"
         << "rvt_cfg_satu(0, false);\nrvt_cfg_round_mode(0);\n";
  if (operation == "sum") {
    // rvt_pool_favg computes sum(px * w); a scalar weight of one makes it an
    // unscaled reduction. _rq=0 does not requantize the result.
    if (dtype != DataType::Float(32)) {
      // Pooling with low-precision input/output descriptors does not produce
      // an FP32-accumulated sum. Accumulate sixteen FP32 lanes in the output
      // tile's 64-byte aligned row, then pool once at the end. Each scratch
      // row also holds sixteen FP32s.
      stream << "rvt_tr(10, PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << dst
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=16}, (int *)NULL);\n";
      EmitRVConstant(0, "DT_FP32");
      stream << "rvt_cp(10, 1);\n";
      EmitRVConstant(1, "DT_FP32");
      stream << "{\nfor (int rv_offset = 0; rv_offset < " << width
             << "; rv_offset += 16) {\n"
             << "int rv_width = (" << width << " - rv_offset < 16) ? " << width
             << " - rv_offset : 16;\n"
             << "rvt_tr(8, PRECISION(" << type << "), FP8TYPE(" << type << "), "
             << src << ".addr + rv_offset * " << dtype.bytes()
             << ", FREE_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=rv_width}, (int[4]){" << src
             << ".stride.n, " << src << ".stride.c, " << src
             << ".stride.h, 1});\n"
             << "rvt_tr(11, PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << scratch
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=rv_width}, (int *)NULL);\n"
             << "rvt_cvt_f2f(11, 8);\n"
             << "rvt_tr(10, PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << dst
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=rv_width}, (int *)NULL);\n"
             << "rvt_fadd(10, 10, 11);\n"
             << "}\n}\n"
             << "rvt_tr(10, PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << dst
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=16}, (int *)NULL);\n"
             << "rvt_tr(9, PRECISION(DT_FP32), FP8TYPE(DT_FP32), " << scratch
             << ".addr, HW_ALIGN_LAYOUT, (array4_t){.n=1, .c=" << src
             << ".shape.c, .h=1, .w=1}, (int *)NULL);\n"
             << "rvt_cfg_stencil(1, 16, 1, 1, false, false);\n"
             << "rvt_pool_favg(9, 10, 1, 0);\n";
      EmitRVDescriptor(dst, 10, false, type, true);
      // Keep overflow and input infinities as infinities on the final cast.
      stream << "rvt_cfg_satu(0, false);\n"
             << "rvt_cvt_f2f(10, 9);\n";
    } else {
      stream << "rvt_cfg_stencil(1, " << width << ", 1, 1, false, false);\n";
      EmitRVConstant(1, type);
      stream << "rvt_pool_favg(10, 8, 1, 0);\n";
    }
  } else {
    stream << "rvt_cfg_stencil(1, " << width << ", 1, 1, false, false);\n"
           << "rvt_pool_fmax(10, 8);\n";
  }
}

void CodeGenTileLangTPU::EmitRVExp(const std::string &dst,
                                   const std::string &work0,
                                   const std::string &work1, DataType dtype) {
  ICHECK(dtype == DataType::Float(32))
      << "RV exp currently requires FP32 local tensors";
  // Port the validated exp(x/2)^2 range reduction from the former RV backend.
  // dst=TR8, integer exponent/work0=TR9, polynomial/work1=TR10, input=TR11.
  // Workspaces and coefficient storage are validated by the shared semantic
  // parser. The RV polynomial does not read or initialize the coefficient tile.
  EmitRVDescriptor(dst, 8, false, "DT_FP32", true);
  EmitRVDescriptor(work0, 9, false, "DT_FP32", true);
  EmitRVDescriptor(work1, 10, false, "DT_FP32", true);
  stream << "rvt_cfg_satu(0, false);\nrvt_cfg_round_mode(0);\n";
  stream << "rvt_cp(10, 8);\n";
  EmitRVConstant(-104, "DT_FP32");
  stream << "rvt_fmax(8, 8, 1);\n";
  EmitRVConstant(89, "DT_FP32");
  stream << "rvt_fmin(8, 8, 1);\n";
  // Self-comparison on this SDK does not reliably classify unordered values.
  EmitRVDescriptor(work0, 9, false, "DT_INT32", true);
  stream << "{ uint64_t bits = 0x7fffffff;\n"
         << "rvt_cr(1, PRECISION(DT_INT32), SIGN(DT_INT32), &bits); }\n"
         << "rvt_and(9, 10, 1);\n"
         << "{ uint64_t bits = 0x7f800000;\n"
         << "rvt_cr(1, PRECISION(DT_INT32), SIGN(DT_INT32), &bits); }\n"
         << "rvt_cmpgt(8, 9, 1, 10, 8);\n";
  EmitRVConstant(0.5, "DT_FP32");
  stream << "rvt_fmul(8, 8, 1);\n";
  EmitRVConstant(1.4426950408889634, "DT_FP32");
  stream << "rvt_fmul(10, 8, 1);\n"
         << "rvt_cvt_f2i(9, 10);\nrvt_cvt_i2f(10, 9);\n";
  EmitRVConstant(0.6931471805599453, "DT_FP32");
  stream << "rvt_fmul(10, 10, 1);\nrvt_fsub(8, 8, 10);\n";
  const double coefficients[] = {1,        1,         0.5,       1.0 / 6,
                                 1.0 / 24, 1.0 / 120, 1.0 / 720, 1.0 / 5040};
  EmitRVConstant(coefficients[7], "DT_FP32");
  stream << "rvt_cp(10, 1);\n";
  for (int i = 6; i >= 0; --i) {
    stream << "rvt_fmul(10, 10, 8);\n";
    EmitRVConstant(coefficients[i], "DT_FP32");
    stream << "rvt_fadd(10, 10, 1);\n";
  }
  EmitRVConstant(127, "DT_INT32");
  stream << "rvt_add(9, 9, 1, 0, 0);\n";
  EmitRVConstant(8388608, "DT_INT32");
  stream << "rvt_mul(9, 9, 1, 0, 0);\n";
  EmitRVDescriptor(work0, 9, false, "DT_FP32", true);
  stream << "rvt_fmul(8, 10, 9);\nrvt_fmul(8, 8, 8);\n";
}

// SG2260E has no DQ2 instruction. Work column-wise across NPU lanes so the
// fallback needs only one FP32 EU per row, independent of K/group size.
// RV manual: AND 3.6.9.1, signed shift operand 3.6.10.1, CVT 3.6.14.
void CodeGenTileLangTPU::EmitRVDQ2(
    const std::string &dst, const std::string &packed, const std::string &quant,
    const std::string &scratch, DataType dtype, DataType packed_dtype,
    int width, int group, int valid) {
  if (valid < width) {
    EmitRVFill(dst, dtype, 0.0);
  }
  const int word_bytes = packed_dtype.bits() / 8;
  const int codes_per_word = packed_dtype.bits() / 4;
  const std::string word_type = "DT_UINT" + std::to_string(packed_dtype.bits());
  // Strides are expressed in descriptor elements; addresses are bytes. In
  // particular, the UINT32 quantization table is viewed as FP16 bit patterns.
  auto column = [&](int reg, const std::string &tensor,
                    const std::string &type, const std::string &byte_offset,
                    int stride_factor, bool floating) {
    stream << "rvt_tr(" << reg << ", PRECISION(" << type << "), "
           << (floating ? "FP8TYPE(" : "SIGN(") << type << "), "
           << tensor << ".addr + " << byte_offset
           << ", FREE_LAYOUT, (array4_t){.n=1, .c=" << tensor
           << ".shape.c, .h=1, .w=1}, (int[4]){"
           << tensor << ".stride.n * " << stride_factor << ", "
           << tensor << ".stride.c * " << stride_factor << ", "
           << tensor << ".stride.h * " << stride_factor << ", 1});\n";
  };
  stream << "{\n"
         << "uint64_t dq_mask = 15;\n"
         << "rvt_cr(1, PRECISION(DT_UINT32), SIGN(DT_UINT32), &dq_mask);\n"
         << "rvt_cfg_satu(0, false);\n"
         << "rvt_cfg_round_mode(0);\n";
  column(9, scratch, "DT_UINT32", "0", 1, false);
  column(10, scratch, "DT_FP32", "4", 1, true);
  column(11, scratch, "DT_FP32", "8", 1, true);
  column(12, scratch, "DT_FP32", "12", 1, true);
  stream << "for (int dq_group = 0; dq_group < " << (valid + group - 1) / group
         << "; ++dq_group) {\n";
  column(8, quant, "DT_FP16", "dq_group * 4", 2, true);
  stream << "rvt_cvt_f2f(11, 8);\n";
  column(8, quant, "DT_FP16", "dq_group * 4 + 2", 2, true);
  stream << "rvt_cvt_f2f(12, 8);\n"
         << "for (int dq_i = 0; dq_i < " << group << "; ++dq_i) {\n"
         << "int dq_col = dq_group * " << group << " + dq_i;\n";
  if (valid < width) {
    stream << "if (dq_col >= " << valid << ") break;\n";
  }
  column(8, packed, word_type,
         "(dq_col / " + std::to_string(codes_per_word) + ") * " +
             std::to_string(word_bytes), 1, false);
  stream << (word_bytes == 4 ? "rvt_cp(9, 8);\n" : "rvt_cvt_i2i(9, 8);\n")
         << "int64_t dq_shift = -(dq_col % " << codes_per_word << ") * 4;\n"
         << "rvt_cr(2, PRECISION(DT_INT8), SIGN(DT_INT8), &dq_shift);\n"
         // Logical right shift is rounded too; RNE would corrupt nibbles.
         << "rvt_cfg_round_mode(2);\n"
         << "rvt_lshr(9, 9, 2);\n"
         << "rvt_and(9, 9, 1);\n"
         << "rvt_cfg_round_mode(0);\n"
         << "rvt_cvt_i2f(10, 9);\n"
         << "rvt_fsub(10, 10, 11);\n"
         << "rvt_fmul(10, 10, 12);\n";
  column(13, dst, RVDTypeName(dtype), "dq_col * 2", 1, true);
  stream << "rvt_cvt_f2f(13, 10);\n}\n}\n}\n";
}

void CodeGenTileLangTPU::EmitRVScatter(const std::string &dst,
                                       const std::string &src,
                                       const std::string &index,
                                       DataType dtype, int64_t rows) {
  // KV-cache write: scatter local rows into the paged cache at the slots named
  // by `index`.  The sequence is transcribed from the RV lowering of
  // `examples/cxx/llm/paged_attention_multicore.pl`, which emits exactly:
  //
  //   rvt_gr(34, .., cache.addr, CONTINUOUS_LAYOUT, .., (int *)NULL);
  //   rvt_tr(9,  .., rows.addr,  FREE_LAYOUT,      .., &rows.stride);
  //   rvt_tr(8,  .., table.addr, FREE_LAYOUT,      .., &table.stride);
  //   { uint64_t zero = 0; rvt_cfg_dmaidx(real_batch, &zero); }
  //   rvt_dma_fhscatter(34, 9, 8, 0, real_batch);
  //
  // Three conventions here are undocumented and were each established by a
  // board probe (see the `ppl_scatter` section of the survey note):
  //
  //   1. The row count rides on `rvt_cfg_dmaidx`'s first argument.  This
  //      lowering emitted a literal 0, which makes the instruction scatter
  //      nothing at all -- silently, since the kernel still compiles and runs.
  //   2. `rvt_dma_fhscatter`'s trailing argument is an *accumulate* flag, not
  //      the count.  A ramp-source probe showed the destination coming out as
  //      `dst_old + src` when it was set.  A KV-cache write overwrites, so it
  //      is 0.
  //   3. The index table is 1-based: slot `n` is written by index `n + 1`, and
  //      index 0 is skipped rather than wrapping.  The portable contract
  //      (`dst[index[h]] = src[h]`) is 0-based, so callers compensate.
  //
  // The operands also have to put their row/slot axis on H, which for a rank-2
  // TileLang buffer means declaring it rank-4 -- `NormalizeLocalShape` maps
  // (rows, cols) to {1, rows, 1, cols}, i.e. onto the C axis, and the
  // instruction walks H.  `ppl_scatter` imposes no rank, so this is a caller's
  // choice rather than something the lowering can enforce.
  //
  // Note the three different descriptor shapes: the destination is a global
  // tensor under CONTINUOUS_LAYOUT with computed strides, while source and index
  // table are local tiles under FREE_LAYOUT with explicit strides -- hence
  // EmitRVDescriptor(..., hw_aligned=false) for the two local operands and a
  // hand-rolled descriptor for the global one.
  ICHECK_GT(rows, 0) << "RV scatter needs at least one row to write";
  const auto type = RVDTypeName(dtype);
  PrintIndent();
  stream << "rvt_gr(34, PRECISION(" << type << "), FP8TYPE(" << type << "), "
         << dst << ".addr, CONTINUOUS_LAYOUT, (array4_t){.n=" << dst
         << ".shape.n, .c=" << dst << ".shape.c, .h=" << dst << ".shape.h, .w="
         << dst << ".shape.w}, (int *)NULL);\n";
  EmitRVDescriptor(src, 9, false, type, false);
  EmitRVDescriptor(index, 8, false, "DT_UINT32", false);
  PrintIndent();
  stream << "{\n";
  PrintIndent();
  stream << "uint64_t rv_scatter_zero = 0;\n";
  PrintIndent();
  stream << "rvt_cfg_dmaidx(" << rows << ", &rv_scatter_zero);\n";
  PrintIndent();
  stream << "}\n";
  PrintIndent();
  stream << "rvt_dma_fhscatter(34, 9, 8, 0, 0);\n";
}

void CodeGenTileLangTPU::EmitRVGather(
    const std::string &dst, const std::string &param, const std::string &index,
    DataType dtype, int parameter_rows, int count, int width) {
  const bool is_integer = dtype == DataType::UInt(32) || dtype == DataType::Int(32);
  const auto type = is_integer ? "DT_UINT32" : RVDTypeName(dtype);
  const auto format = is_integer ? "SIGN" : "FP8TYPE";
  // Source rows are DMA H rows; index/output rows are independent C channels.
  // hgather requires source.C and index.C not to both be one. For a single
  // lookup, zero C strides broadcast its index and destination over two
  // channels. Both stores write the same row bits to exactly the same range.
  const int channels = count == 1 ? 2 : count;
  const int output_c_stride = count == 1 ? 0 : width;
  const int index_c_stride = count == 1 ? 0 : 1;
  PrintIndent();
  stream << "{\n";
  PrintIndent();
  stream << "rvt_gr(32, PRECISION(" << type << "), " << format << "(" << type
         << "), " << dst << ".addr, FREE_LAYOUT, (array4_t){1, " << channels
         << ", 1, " << width << "}, (int[4]){"
         << static_cast<int64_t>(count) * width << ", " << output_c_stride
         << ", " << width << ", 1});\n";
  PrintIndent();
  stream << "rvt_gr(33, PRECISION(" << type << "), " << format << "(" << type
         << "), " << param << ".addr, CONTINUOUS_LAYOUT, (array4_t){1, 1, "
         << parameter_rows << ", " << width << "}, (int *)NULL);\n";
  PrintIndent();
  stream << "rvt_gr(34, PRECISION(DT_UINT32), SIGN(DT_UINT32), " << index
         << ".addr, FREE_LAYOUT, (array4_t){1, " << channels
         << ", 1, 1}, (int[4]){" << count << ", " << index_c_stride
         << ", 1, 1});\n";
  PrintIndent();
  stream << "uint64_t rv_gather_zero = 0;\n";
  PrintIndent();
  stream << "rvt_cfg_dmaidx(0, &rv_gather_zero);\n";
  PrintIndent();
  stream << "rvt_dma_hgather(32, 33, 34, 0);\n";
  PrintIndent();
  stream << "}\n";
}

void CodeGenTileLangTPU::EmitRVScatterAdd(
    const std::string &dst, const std::string &src, const std::string &index,
    DataType dtype, int destination_rows, int source_rows, int width) {
  // Put rows on H and partition columns across C. C>1 lets the UINT32 index
  // table broadcast across channels without violating fhscatter's contract.
  // Even widths use two contiguous column groups; odd widths use scalar W.
  const int channels = width % 2 == 0 ? 2 : width;
  const int group_width = width / channels;
  const auto type = RVDTypeName(dtype);
  PrintIndent();
  stream << "{\n";
  PrintIndent();
  stream << "rvt_gr(32, PRECISION(" << type << "), FP8TYPE(" << type << "), "
         << dst << ".addr, FREE_LAYOUT, (array4_t){1, " << channels << ", "
         << destination_rows << ", " << group_width << "}, (int[4]){"
         << static_cast<int64_t>(destination_rows) * width << ", "
         << group_width << ", " << width << ", 1});\n";
  PrintIndent();
  stream << "rvt_gr(33, PRECISION(" << type << "), FP8TYPE(" << type << "), "
         << src << ".addr, FREE_LAYOUT, (array4_t){1, " << channels << ", "
         << source_rows << ", " << group_width << "}, (int[4]){"
         << static_cast<int64_t>(source_rows) * width << ", " << group_width
         << ", " << width << ", 1});\n";
  PrintIndent();
  stream << "rvt_gr(34, PRECISION(DT_UINT32), SIGN(DT_UINT32), " << index
         << ".addr, FREE_LAYOUT, (array4_t){1, 1, " << source_rows
         << ", 1}, (int[4]){" << source_rows << ", " << source_rows
         << ", 1, 1});\n";
  PrintIndent();
  stream << "uint64_t rv_scatter_add_zero = 0;\n";
  PrintIndent();
  stream << "rvt_cfg_dmaidx(0, &rv_scatter_add_zero);\n";
  PrintIndent();
  stream << "rvt_dma_fhscatter(32, 33, 34, 0, 1);\n";
  PrintIndent();
  stream << "}\n";
}

} // namespace codegen
} // namespace tvm
