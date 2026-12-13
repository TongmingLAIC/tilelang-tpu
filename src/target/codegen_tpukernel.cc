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

/*! \file target/codegen_tpukernel.cc
 *  \brief TPU-Kernel instruction selection for portable and backend-owned
 *  semantic TPU ops.
 */

#include "codegen_tpu.h"
#include "tpuv7_lmem.h"

#include <tvm/runtime/logging.h>

#include <array>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace tvm {
namespace codegen {

namespace {

void ValidateExpFamilyShape(const std::vector<int> &shape4,
                            const std::string &op_name) {
  tl::tpuv7::ValidateDescriptorShape4(shape4, op_name.c_str());
  const int64_t hw =
      static_cast<int64_t>(shape4[2]) * static_cast<int64_t>(shape4[3]);
  if (hw > tl::tpuv7::kDescriptorDimMax) {
    std::ostringstream message;
    message << op_name << " requires h*w <= " << tl::tpuv7::kDescriptorDimMax
            << " for tpu_bdc_fp_exp, got " << shape4[2] << "*" << shape4[3]
            << "=" << hw;
    // This is invalid user IR, not an internal compiler invariant.  Throw a
    // regular runtime error so callers get a deterministic diagnostic without
    // depending on the platform's native backtrace implementation.
    throw tvm::runtime::Error(message.str());
  }
}

void ValidateReductionAlignedWidth(int64_t aligned_width,
                                   const std::string &op_name) {
  if (aligned_width <= 0) {
    throw tvm::runtime::Error(op_name + " aligned width must be positive");
  }
  if (aligned_width > tl::tpuv7::kDescriptorDimMax) {
    std::ostringstream message;
    message << op_name << " aligned width " << aligned_width
            << " exceeds the TPUv7/PPL dim4 limit "
            << tl::tpuv7::kDescriptorDimMax
            << "; the reduction lowering materializes this width in padded "
               "dim4 descriptors";
    throw tvm::runtime::Error(message.str());
  }
}

const char *TPUKernelDTypeName(DataType dtype) {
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
  LOG(FATAL) << "TPU-Kernel floating-point op does not support dtype " << dtype;
  return "DT_FP32";
}

std::string FloatingLiteral(double value) {
  if (std::isnan(value)) {
    return "(0.0f / 0.0f)";
  }
  if (std::isinf(value)) {
    return value > 0 ? "(1.0f / 0.0f)" : "(-1.0f / 0.0f)";
  }
  std::ostringstream os;
  os << std::scientific << value << 'f';
  return os.str();
}

} // namespace

// The BM1690E SDK exports HAU sort stubs. Emit a TPU-Kernel TIU sorting
// network instead. W-gather reads the partner at (position ^ step) for every
// element in a row, and the compare/select instructions run across the tile.
void CodeGenTileLangTPU::DeclareBM1690ETopK() {
  decl_stream << R"TOPK(
static inline variable_t tl_topk_tensor(local_addr_t addr) {
  return (variable_t){.type = TENSOR, .context.addr = addr};
}

static inline variable_t tl_topk_scalar(uint32_t x) {
  return (variable_t){.type = SCALAR, .context.scalar.u32 = x};
}

static inline void tl_topk_gather(local_addr_t out, local_addr_t in,
                                  local_addr_t perm, const dim4 *shape, int width) {
  // Each row has its own indices along W in the same lane as its data.
  tpu_bdc_batch_bcast_w_gather(out, in, perm, shape, width, DT_UINT32, DT_UINT16, false);
}

static void tl_bm1690e_topk(__tilelang_tpu_tensor_info dst,
                            __tilelang_tpu_tensor_info idx,
                            __tilelang_tpu_tensor_info src, bool local,
                            int rows, int length, int k, int width, bool descending,
                            data_type_t dtype, const local_addr_t work[8]) {
  const local_addr_t values = work[0], keys = work[1], indices = work[2],
                     partner = work[3], keep = work[4], temp = work[5],
                     positions = work[6], perm = work[7];
  const variable_t key = tl_topk_tensor(keys), other = tl_topk_tensor(partner),
                   flag = tl_topk_tensor(keep), tmp = tl_topk_tensor(temp),
                   position = tl_topk_tensor(positions);
  const variable_t zero = tl_topk_scalar(0), one = tl_topk_scalar(1),
                   sign = tl_topk_scalar(0x80000000u),
                   max_signed = tl_topk_scalar(0x7fffffffu),
                   infinity = tl_topk_scalar(0x7f800000u),
                   max_key = tl_topk_scalar(0xffffffffu),
                   limit = tl_topk_scalar(length);
  tpu_poll();
  for (int row = 0; row < rows; row += NPU_NUM) {
    int count = MIN(rows - row, NPU_NUM);
    dim4 shape = {1, count, 1, width}, input = {1, count, 1, length},
         output = {1, count, 1, k};
    int group = row / NPU_NUM;
    tpu_bdc_arithmetic_sequence_bcast(positions, count, 0, 1, width);
    tpu_bdc_cpy(indices, positions, &shape, NULL, NULL, DT_UINT32);
    tpu_bdc_set_C(values, zero.context.scalar, &shape, NULL, DT_UINT32);
    tpu_poll();
    if (local) {
      tpu_gdma_cpy_L2L(values, src.addr + group * src.stride.c * 4,
                       &input, NULL, &src.stride, DT_UINT32);
    } else {
      tpu_gdma_cpy_S2L(values, src.addr, &input, NULL, NULL, DT_UINT32);
    }
    tpu_poll();
    // Sort integer keys so FP32 data never passes through FP arithmetic.
    // Canonical keys for +/-0 and NaNs preserve input order on ties.
    if (dtype == DT_FP32) {
      variable_t raw = tl_topk_tensor(values);
      tpu_bdc_xor_C(partner, values, sign.context.scalar, &shape, NULL, NULL, DT_UINT32);
      tpu_bdc_not(keys, values, &shape, NULL, NULL, DT_UINT32);
      tpu_bdc_greater_select(keys, &raw, &max_signed, &key, &other, &shape, DT_UINT32, DT_UINT32);
      tpu_bdc_and_C(temp, values, max_signed.context.scalar, &shape, NULL, NULL, DT_UINT32);
      tpu_bdc_equal_select(keys, &tmp, &zero, &sign, &key, &shape, DT_UINT32, DT_UINT32);
      tpu_bdc_greater_select(keys, &tmp, &infinity, &max_key, &key, &shape, DT_UINT32, DT_UINT32);
    } else if (dtype == DT_INT32) {
      tpu_bdc_xor_C(keys, values, sign.context.scalar, &shape, NULL, NULL, DT_UINT32);
    } else {
      tpu_bdc_cpy(keys, values, &shape, NULL, NULL, DT_UINT32);
    }
    // All padding indices are larger than all real indices, even when the
    // worst key itself occurs in the input.
    if (length != width) {
      tpu_bdc_less_select(keys, &position, &limit, &key, descending ? &zero : &max_key,
                          &shape, DT_UINT32, DT_UINT32);
    }
    for (int span = 2; span <= width; span *= 2) {
      for (int step = span / 2; step; step /= 2) {
        scalar_t distance = {.u32 = step}, run = {.u32 = span};
        tpu_bdc_xor_C(temp, positions, distance, &shape, NULL, NULL, DT_UINT32);
        tpu_bdc_cast(perm, temp, &shape, NULL, NULL, DT_UINT16, DT_UINT32, RM_HALF_TO_EVEN);
        tl_topk_gather(partner, indices, perm, &shape, width);
        tpu_bdc_less(keep, indices, partner, one.context.scalar, &shape, NULL, NULL, NULL,
                     DT_UINT32, DT_UINT32);
        tl_topk_gather(partner, keys, perm, &shape, width);
        tpu_bdc_equal_select(keep, &key, &other, &flag, &zero, &shape, DT_UINT32, DT_UINT32);
        if (descending) {
          tpu_bdc_greater_select(keep, &key, &other, &one, &flag, &shape, DT_UINT32, DT_UINT32);
        } else {
          tpu_bdc_less_select(keep, &key, &other, &one, &flag, &shape, DT_UINT32, DT_UINT32);
        }
        // Flip the comparison on the opposite side of each bitonic run.
        tpu_bdc_and_C(temp, positions, distance, &shape, NULL, NULL, DT_UINT32);
        tpu_bdc_equal_C(temp, temp, zero.context.scalar, one.context.scalar, &shape,
                        NULL, NULL, DT_UINT32, DT_UINT32);
        tpu_bdc_xor(keep, keep, temp, &shape, NULL, NULL, NULL, DT_UINT32);
        tpu_bdc_and_C(temp, positions, run, &shape, NULL, NULL, DT_UINT32);
        tpu_bdc_equal_C(temp, temp, zero.context.scalar, one.context.scalar, &shape,
                        NULL, NULL, DT_UINT32, DT_UINT32);
        tpu_bdc_xor(keep, keep, temp, &shape, NULL, NULL, NULL, DT_UINT32);
        tpu_bdc_equal_select(keys, &flag, &one, &key, &other, &shape, DT_UINT32, DT_UINT32);
        tl_topk_gather(partner, indices, perm, &shape, width);
        variable_t ids = tl_topk_tensor(indices);
        tpu_bdc_equal_select(indices, &flag, &one, &ids, &other, &shape, DT_UINT32, DT_UINT32);
      }
    }
    tpu_bdc_cast(perm, indices, &shape, NULL, NULL, DT_UINT16, DT_UINT32, RM_HALF_TO_EVEN);
    tl_topk_gather(partner, values, perm, &shape, width);
    tpu_poll();
    if (local) {
      tpu_gdma_cpy_L2L(dst.addr + group * dst.stride.c * 4, partner,
                       &output, &dst.stride, NULL, DT_UINT32);
      tpu_gdma_cpy_L2L(idx.addr + group * idx.stride.c * 4, indices,
                       &output, &idx.stride, NULL, DT_UINT32);
    } else {
      tpu_gdma_cpy_L2S(dst.addr, partner, &output, NULL, NULL, DT_UINT32);
      tpu_gdma_cpy_L2S(idx.addr, indices, &output, NULL, NULL, DT_UINT32);
    }
    tpu_poll();
  }
}
)TOPK";
}

void CodeGenTileLangTPU::EmitTPUKernelCopy(
    const std::string &src, bool src_is_global, const std::string &src_dtype,
    const std::string &dst, bool dst_is_global, const std::string &dst_dtype) {
  PrintIndent();
  if (src_dtype != dst_dtype) {
    ICHECK(!src_is_global && !dst_is_global)
        << "TPU copy-and-convert currently requires two local tensors";
    auto is_supported_float = [](const std::string &dtype) {
      return dtype == "DT_FP16" || dtype == "DT_BFP16" ||
             dtype == "DT_FP32" || dtype == "DT_FP8E4M3" ||
             dtype == "DT_FP8E5M2";
    };
    ICHECK(is_supported_float(src_dtype) && is_supported_float(dst_dtype))
        << "TPU-Kernel copy-and-convert requires floating-point operands; got "
        << src_dtype << " -> " << dst_dtype;
    stream << "tpu_bdc_cast(" << dst << ".addr, " << src << ".addr, &" << dst
           << ".shape, (" << dst << ".default_stride ? NULL : &" << dst
           << ".stride), (" << src << ".default_stride ? NULL : &" << src
           << ".stride), " << dst_dtype << ", " << src_dtype
           << ", RM_HALF_TO_EVEN);\n";
    return;
  }

  const char *instruction = nullptr;
  if (src_is_global && !dst_is_global) {
    instruction = "tpu_gdma_cpy_S2L";
  } else if (!src_is_global && dst_is_global) {
    instruction = "tpu_gdma_cpy_L2S";
  } else if (src_is_global && dst_is_global) {
    instruction = "tpu_gdma_cpy_S2S";
  } else {
    instruction = "tpu_bdc_cpy";
  }
  stream << instruction << "(" << dst << ".addr, " << src << ".addr, &" << dst
         << ".shape, (" << dst << ".default_stride ? NULL : &" << dst
         << ".stride), (" << src << ".default_stride ? NULL : &" << src
         << ".stride), " << src_dtype << ");\n";
}

void CodeGenTileLangTPU::EmitTPUKernelMatrixCopy(
    const std::string &src, bool src_is_global, const std::string &dst,
    bool dst_is_global, DataType dtype, int64_t rows, int64_t cols) {
  ICHECK_EQ(dtype, DataType::Float(32));
  constexpr int64_t kElementsPerEU = 16;
  ICHECK_EQ(cols % kElementsPerEU, 0)
      << "TPU-Kernel FP32 matrix width must be a multiple of 16";
  ICHECK_NE(src_is_global, dst_is_global)
      << "TPU-Kernel matrix copy requires exactly one global operand";
  PrintIndent();
  if (src_is_global) {
    stream << "tpu_gdma_matrix_S2L(" << dst << ".addr, " << src << ".addr, "
           << rows << ", " << cols << ", " << kElementsPerEU << ", " << src
           << ".stride.c, DT_FP32);\n";
  } else {
    stream << "tpu_gdma_matrix_L2S(" << dst << ".addr, " << src << ".addr, "
           << rows << ", " << cols << ", " << kElementsPerEU << ", " << dst
           << ".stride.c, DT_FP32);\n";
  }
}

void CodeGenTileLangTPU::EmitTPUKernelFill(const std::string &dst,
                                           DataType dtype, double value) {
  const char *scalar_field = nullptr;
  const bool is_fp8 = dtype.is_e4m3_float8() || dtype.is_e5m2_float8();
  if (dtype == DataType::Float(16)) {
    scalar_field = "f16";
  } else if (dtype == DataType::Float(32)) {
    scalar_field = "f32";
  } else if (dtype == DataType::BFloat(16)) {
    scalar_field = "bf16";
  } else if (is_fp8) {
    scalar_field = "f32";
  } else {
    LOG(FATAL) << "TPU-Kernel fill does not support dtype " << dtype;
  }
  const char *dtype_name = TPUKernelDTypeName(dtype);

  PrintIndent();
  stream << "{\n";
  PrintIndent();
  stream << "scalar_t " << dst << "_scalar_" << scalar_field;
  stream << " = {.f32 = " << FloatingLiteral(value) << "};\n";
  if (dtype != DataType::Float(32)) {
    PrintIndent();
    stream << dst << "_scalar_" << scalar_field << " = tpu_cast(" << dst
           << "_scalar_" << scalar_field << ", " << dtype_name
           << ", DT_FP32, RM_HALF_TO_EVEN);\n";
  }
  PrintIndent();
  stream << "tpu_bdc_set_C(" << dst << ".addr, " << dst << "_scalar_"
         << scalar_field << ", &" << dst << ".shape, (" << dst
         << ".default_stride ? NULL : &" << dst << ".stride), " << dtype_name
         << ");\n";
  PrintIndent();
  stream << "}\n";
}

void CodeGenTileLangTPU::EmitTPUKernelGemm(
    const std::string &a, const std::string &b, const std::string &c,
    DataType a_dtype, DataType b_dtype, DataType c_dtype, bool transpose_a,
    bool transpose_b, bool accumulate, int64_t m, int64_t n, int64_t k) {
  ICHECK(a_dtype == b_dtype)
      << "TPU-Kernel GEMM requires matching input dtypes, got " << a_dtype
      << " and " << b_dtype;
  const bool is_fp32 = a_dtype == DataType::Float(32);
  const bool is_fp8 = a_dtype.is_e4m3_float8() || a_dtype.is_e5m2_float8();
  ICHECK(is_fp32 || a_dtype == DataType::Float(16) ||
         a_dtype == DataType::BFloat(16) || is_fp8)
      << "TPU-Kernel GEMM requires FP32, FP16, BF16, or matching FP8 inputs, "
         "got "
      << a_dtype;
  if (is_fp32) {
    ICHECK_EQ(c_dtype, DataType::Float(32))
        << "TPU-Kernel FP32 GEMM requires an FP32 output/accumulator";
    ICHECK(!transpose_b)
        << "TPU-Kernel FP32 GEMM currently requires KxN weights; the SDK "
           "does not expose an FP32 right-transpose form";
    PrintIndent();
    stream << (transpose_a ? "tpu_bdc_fp32_mm_L_trans(" : "tpu_bdc_fp32_mm(")
           << c << ".addr, " << a << ".addr, " << b << ".addr, 0, "
           << (transpose_a ? k : m) << ", " << (transpose_a ? m : k) << ", "
           << n << ", 16, 16, false, "
           << (accumulate ? "true" : "false") << ");\n";
    return;
  }
  ICHECK(!transpose_a)
      << "TPU-Kernel FP16/BF16/FP8 GEMM does not expose a standalone "
         "transpose-A form";
  if (is_fp8) {
    ICHECK_EQ(c_dtype, DataType::Float(32))
        << "TPU-Kernel FP8 GEMM requires an FP32 output/accumulator";
    const char *input_dtype = TPUKernelDTypeName(a_dtype);
    const char *output_dtype = TPUKernelDTypeName(c_dtype);
    PrintIndent();
    stream << (transpose_b ? "tpu_bdc_fp8_mm_R_trans(" : "tpu_bdc_fp8_mm(") << c
           << ".addr, " << a << ".addr, " << b << ".addr, " << m << ", " << k
           << ", " << n << ", " << output_dtype << ", " << input_dtype << ", "
           << input_dtype << ", " << (accumulate ? "true" : "false")
           << ", false, false, (var_context_t){0});\n";
    return;
  }
  ICHECK(c_dtype == DataType::Float(32) || (!accumulate && c_dtype == a_dtype))
      << "TPU-Kernel NN accumulation requires an FP32 C tile; "
         "non-accumulating forms additionally support C matching A/B";
  ICHECK(!transpose_b || !accumulate)
      << "TPU-Kernel has no accumulating right-transpose GEMM instruction; "
         "use accumulate=False or materialize the transpose";
  const char *input_dtype = TPUKernelDTypeName(a_dtype);
  const char *output_dtype = TPUKernelDTypeName(c_dtype);

  PrintIndent();
  if (!transpose_b) {
    stream << "tpu_bdc_fp_mm(" << c << ".addr, " << a << ".addr, " << b
           << ".addr, " << m << ", " << k << ", " << n << ", " << output_dtype
           << ", " << input_dtype << ", " << (accumulate ? "true" : "false")
           << ");\n";
  } else {
    stream << "tpu_bdc_fp_mm_R_trans(" << c << ".addr, " << a << ".addr, " << b
           << ".addr, " << m << ", " << k << ", " << n << ", " << output_dtype
           << ", " << input_dtype << ");\n";
  }
}

void CodeGenTileLangTPU::EmitTPUKernelElementwise(
    const std::string &operation, const std::string &dst,
    const std::string &src0, const std::string &src1, DataType dtype,
    const std::vector<int> &src0_shape, const std::vector<int> &src1_shape) {
  ICHECK(operation == "add" || operation == "sub" || operation == "mul" ||
         operation == "div" || operation == "max")
      << "Unsupported TPU-Kernel elementwise operation " << operation;
  const std::string dtype_name = TPUKernelDTypeName(dtype);
  std::string src1_stride;
  if (src1_shape[1] == 1 && src0_shape[1] != 1) {
    const std::string stride_var = name_supply_->FreshName(src1 + "_stride");
    PrintIndent();
    stream << "dim4 " << stride_var << ";\n";
    PrintIndent();
    stream << "tpu_aligned_stride(&" << stride_var << ", 0, &" << src1
           << ".shape, " << dtype_name << ");\n";
    PrintIndent();
    stream << stride_var << ".w = 0;\n";
    src1_stride = "&" + stride_var + ", ";
  } else {
    ICHECK_EQ(src1_shape[1], src0_shape[1]);
    src1_stride =
        "(" + src1 + ".default_stride ? NULL : &" + src1 + ".stride), ";
  }
  PrintIndent();
  stream << (operation == "max" ? "tpu_bdc_max" : "tpu_bdc_fp_" + operation)
         << "(" << dst << ".addr, " << src0 << ".addr, " << src1 << ".addr, &"
         << dst << ".shape, (" << dst << ".default_stride ? NULL : &" << dst
         << ".stride), (" << src0 << ".default_stride ? NULL : &" << src0
         << ".stride), " << src1_stride << dtype_name << ");\n";
}

void CodeGenTileLangTPU::EmitTPUKernelScalar(const std::string &operation,
                                             const std::string &dst,
                                             const std::string &src,
                                             DataType dtype, double value) {
  ICHECK(operation == "add" || operation == "mul")
      << "Unsupported TPU-Kernel scalar operation " << operation;
  ICHECK(dtype == DataType::Float(16) || dtype == DataType::BFloat(16) ||
         dtype == DataType::Float(32) || dtype.is_e4m3_float8() ||
         dtype.is_e5m2_float8())
      << "TPU-Kernel scalar " << operation
      << " supports FP8, FP16, BF16, and FP32, got " << dtype;
  ICHECK(std::isfinite(value))
      << "TPU-Kernel scalar " << operation << " requires a finite literal";
  const char *dtype_name = TPUKernelDTypeName(dtype);
  const std::string scalar = name_supply_->FreshName("tpukernel_scalar");

  PrintIndent();
  stream << "{\n";
  PrintIndent();
  stream << "scalar_t " << scalar << " = {.f32 = " << FloatingLiteral(value)
         << "};\n";
  if (dtype != DataType::Float(32)) {
    PrintIndent();
    stream << scalar << " = tpu_cast(" << scalar << ", " << dtype_name
           << ", DT_FP32, RM_HALF_TO_EVEN);\n";
  }
  PrintIndent();
  stream << "tpu_bdc_fp_" << operation << "_C(" << dst << ".addr, " << src
         << ".addr, " << scalar << ", &" << dst << ".shape, (" << dst
         << ".default_stride ? NULL : &" << dst << ".stride), (" << src
         << ".default_stride ? NULL : &" << src << ".stride), " << dtype_name
         << ");\n";
  PrintIndent();
  stream << "}\n";
}

void CodeGenTileLangTPU::EmitTPUKernelSoftwareDQ2(
    const std::string &dst, const std::string &packed, const std::string &quant,
    const std::string &scratch, DataType dtype, DataType packed_dtype,
    int width, int group, int valid) {
  const int word_bytes = packed_dtype.bits() / 8;
  const int codes_per_word = packed_dtype.bits() / 4;
  const int group_words = group / codes_per_word;
  // Tensor strides count elements, so the integer view of FP32 scratch
  // needs a wider stride when the packed words are UINT8 or UINT16.
  const int codes_stride_factor = 4 / word_bytes;
  const std::string word_type = "DT_UINT" + std::to_string(packed_dtype.bits());
  if (valid < width) {
    EmitTPUKernelFill(dst, dtype, 0.0);
  }
  // Four packed words and four FP32 values fit alongside the two group
  // parameters in each row of the FP32 (N, 16) scratch tile.
  PrintIndent();
  stream << "{\n"
         << "const dim4 dq_packed_stride = " << packed << ".stride;\n"
         << "const dim4 dq_quant_stride = {.n=" << quant << ".stride.n * 2, .c="
         << quant << ".stride.c * 2, .h=" << quant << ".stride.h * 2, .w=1};\n"
         << "const dim4 dq_scratch_stride = " << scratch << ".stride;\n"
         << "const dim4 dq_codes_stride = {dq_scratch_stride.n * " << codes_stride_factor
         << ", dq_scratch_stride.c * " << codes_stride_factor
         << ", dq_scratch_stride.h * " << codes_stride_factor << ", 1};\n"
         << "const dim4 dq_broadcast = {.n=" << scratch << ".stride.n, .c="
         << scratch << ".stride.c, .h=" << scratch << ".stride.h, .w=0};\n"
         << "const dim4 dq_out_stride = {.n=" << dst << ".stride.n, .c="
         << dst << ".stride.c, .h=" << dst << ".stride.h, .w=" << codes_per_word
         << "};\n"
         << "const local_addr_t dq_codes = " << scratch << ".addr;\n"
         << "const local_addr_t dq_values = dq_codes + 16;\n"
         << "const local_addr_t dq_offset = dq_values + 16;\n"
         << "const local_addr_t dq_scale = dq_offset + 4;\n"
         << "const scalar_t dq_mask = {.u32=15};\n"
         << "const dim4 dq_parameters = {.n=1, .c=" << dst << ".shape.c, .h=1, .w=1};\n"
         << "dim4 dq_shape = {.n=1, .c=" << dst << ".shape.c, .h=1, .w=4};\n"
         << "for (int dq_group = 0; dq_group < " << (valid + group - 1) / group << "; ++dq_group) {\n"
         << "  tpu_bdc_cast(dq_offset, " << quant << ".addr + dq_group * 4, "
         << "&dq_parameters, &dq_scratch_stride, &dq_quant_stride, DT_FP32, DT_FP16, RM_HALF_TO_EVEN);\n"
         << "  tpu_bdc_cast(dq_scale, " << quant << ".addr + dq_group * 4 + 2, "
         << "&dq_parameters, &dq_scratch_stride, &dq_quant_stride, DT_FP32, DT_FP16, RM_HALF_TO_EVEN);\n"
         << "  const int dq_begin = dq_group * " << group_words << ";\n"
         << "  for (int dq_word = dq_begin; dq_word < dq_begin + " << group_words
         << "; dq_word += 4) {\n"
         << "    for (int dq_nibble = 0; dq_nibble < " << codes_per_word << "; ++dq_nibble) {\n"
         << "      const int dq_col = dq_word * " << codes_per_word << " + dq_nibble;\n";
  if (valid < width) {
    stream << "      if (dq_col >= " << valid << ") break;\n"
           << "      const int remaining = 1 + (" << valid << " - 1 - dq_col) / "
           << codes_per_word << ";\n"
           << "      dq_shape.w = remaining < 4 ? remaining : 4;\n";
  }
  stream << "      tpu_bdc_logical_shift_C(dq_codes, " << packed
         << ".addr + dq_word * " << word_bytes
         << ", -4 * dq_nibble, &dq_shape, &dq_codes_stride, &dq_packed_stride, "
         << word_type << ", " << word_type << ", RM_TOWARDS_ZERO);\n"
         << "      tpu_bdc_and_C(dq_codes, dq_codes, dq_mask, &dq_shape, &dq_codes_stride, "
         << "&dq_codes_stride, " << word_type << ");\n"
         << "      tpu_bdc_cast(dq_values, dq_codes, &dq_shape, &dq_scratch_stride, "
         << "&dq_codes_stride, DT_FP32, " << word_type << ", RM_HALF_TO_EVEN);\n"
         << "      tpu_bdc_fp_sub(dq_values, dq_values, dq_offset, &dq_shape, "
         << "&dq_scratch_stride, &dq_scratch_stride, &dq_broadcast, DT_FP32);\n"
         << "      tpu_bdc_fp_mul(dq_values, dq_values, dq_scale, &dq_shape, "
         << "&dq_scratch_stride, &dq_scratch_stride, &dq_broadcast, DT_FP32);\n"
         << "      tpu_bdc_cast(" << dst << ".addr + dq_col * 2, dq_values, &dq_shape, "
         << "&dq_out_stride, &dq_scratch_stride, " << TPUKernelDTypeName(dtype)
         << ", DT_FP32, RM_HALF_TO_EVEN);\n"
         << "    }\n  }\n}\n}\n";
}

// The former TPU-Kernel-only entry point was named TryEmitTPUKernelSemantic.
// Portable operations now dispatch through this shared selector.
bool CodeGenTileLangTPU::TryEmitTPUSemantic(const CallNode *op,
                                            const std::string &op_name) {
  auto handle_elementwise_const = [&, this](const std::string &semantic_name,
                                            const std::string &operation) {
    ICHECK_EQ(op->args.size(), 4U)
        << semantic_name << " expects dst, src, and one floating literal";
    auto dst_operand =
        ParseWholeBufferRegion(op->args[1], semantic_name + " dst", 2);
    auto src_operand =
        ParseWholeBufferRegion(op->args[2], semantic_name + " src", 1);
    ICHECK(dst_operand.is_local && src_operand.is_local)
        << semantic_name << " operands must reside in local memory";
    const std::string &dst = dst_operand.descriptor;
    const std::string &src = src_operand.descriptor;
    DataType dst_dtype = dst_operand.dtype;
    DataType src_dtype = src_operand.dtype;
    ICHECK_EQ(dst_dtype, src_dtype)
        << semantic_name << " requires matching dst/src dtypes";
    ICHECK(dst_dtype == DataType::Float(16) ||
           dst_dtype == DataType::BFloat(16) ||
           dst_dtype == DataType::Float(32) || dst_dtype.is_e4m3_float8() ||
           dst_dtype.is_e5m2_float8())
        << semantic_name << " supports only FP8, FP16, BF16, and FP32, got "
        << dst_dtype;
    ICHECK_EQ(dst_operand.rank, src_operand.rank)
        << semantic_name << " requires matching dst/src ranks";
    ICHECK(dst_operand.shape4 == src_operand.shape4)
        << semantic_name << " requires matching dst/src shapes";
    const auto *value_node = op->args[3].as<FloatImmNode>();
    ICHECK(value_node) << semantic_name
                       << " currently requires a floating literal";
    double value = value_node->value;
    ICHECK(std::isfinite(value))
        << semantic_name << " requires a finite scalar literal";
    if (target_programming_model_ == "rv") {
      EmitRVScalar(operation, dst, src, dst_dtype, value);
    } else {
      EmitTPUKernelScalar(operation, dst, src, dst_dtype, value);
    }
  };
  if (op_name == "tl.tpu.mul_scalar") {
    handle_elementwise_const(op_name, "mul");
  } else if (op_name == "tl.tpu.add_scalar") {
    handle_elementwise_const(op_name, "add");
  } else if (op_name == "tl.tpu.exp") {
    ICHECK_EQ(op->args.size(), 5U)
        << op_name << " expects out, work0, work1, and coeff";
    std::array<SemanticTensorOperand, 4> operands{};
    std::array<std::string, 4> tensors{};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i), 3);
      ICHECK(operands[i].is_local)
          << op_name << " operands must all reside in local memory";
      tensors[i] = operands[i].descriptor;
    }
    DataType dtype = operands[0].dtype;
    ICHECK(dtype == DataType::Float(16) || dtype == DataType::BFloat(16) ||
           dtype == DataType::Float(32))
        << op_name << " supports only FP16, BF16, and FP32, got " << dtype;
    for (size_t i = 1; i < operands.size(); ++i) {
      ICHECK_EQ(operands[i].dtype, dtype)
          << op_name << " requires matching operand dtypes";
    }
    for (size_t i = 0; i < operands.size(); ++i) {
      for (size_t j = i + 1; j < operands.size(); ++j) {
        ICHECK(operands[i].data_var != operands[j].data_var)
            << op_name << " requires distinct storage for every operand";
      }
    }
    const size_t payload_rank = operands[0].rank;
    ICHECK_EQ(operands[1].rank, payload_rank);
    ICHECK_EQ(operands[2].rank, payload_rank);
    ICHECK_EQ(operands[3].rank, 2U)
        << op_name << " coefficient buffer must be rank 2";
    ICHECK(operands[0].shape4 == operands[1].shape4 &&
           operands[0].shape4 == operands[2].shape4)
        << op_name << " requires out/work0/work1 to have matching shapes";
    ValidateExpFamilyShape(operands[0].shape4, op_name);
    ICHECK(operands[3].shape4 == std::vector<int>({1, 64, 1, 32}))
        << op_name << " coefficient buffer must have shape (64, 32)";
    if (target_programming_model_ == "rv") {
      EmitRVExp(tensors[0], tensors[1], tensors[2], dtype);
      return true;
    }
    std::string dtype_name = TPUKernelDTypeName(dtype);
    this->PrintIndent();
    this->stream << "tpu_bdc_load_fp_exp_coeff(" << tensors[3] << ".addr, "
                 << dtype_name << ");\n";
    this->PrintIndent();
    this->stream << "tpu_bdc_fp_exp(" << tensors[0] << ".addr, " << tensors[0]
                 << ".addr, " << tensors[1] << ".addr, " << tensors[2]
                 << ".addr, " << tensors[3] << ".addr, &" << tensors[0]
                 << ".shape, " << dtype_name << ");\n";
  } else if (op_name == "tl.tpu.pack_dq2_params") {
    ICHECK_EQ(op->args.size(), 4U);
    auto dst = ParseWholeBufferRegion(op->args[1], op_name + " params", 2);
    auto zero = ParseWholeBufferRegion(op->args[2], op_name + " zero", 1);
    auto scale = ParseWholeBufferRegion(op->args[3], op_name + " scale", 1);
    ICHECK(dst.is_local && zero.is_local && scale.is_local);
    ICHECK(dst.rank == 2 && zero.rank == 2 && scale.rank == 2);
    ICHECK(dst.dtype == DataType::UInt(32) && zero.dtype == DataType::UInt(8) &&
           scale.dtype == DataType::Float(16));
    ICHECK(dst.shape4 == zero.shape4 && dst.shape4 == scale.shape4);
    ICHECK(dst.data_var != zero.data_var && dst.data_var != scale.data_var &&
           zero.data_var != scale.data_var);
    // A DQ2 word holds an FP16 zero point followed by an FP16 scale.
    // Express the UINT32 destination strides in units of FP16.
    PrintIndent();
    stream << "{\n__tilelang_tpu_tensor_info dq_half = " << dst.descriptor << ";\n"
           << "dq_half.stride.n *= 2; dq_half.stride.c *= 2;\n"
           << "dq_half.stride.h *= 2; dq_half.stride.w *= 2;\n"
           << "dq_half.default_stride = false;\n";
    if (target_programming_model_ == "rv") {
      EmitRVDescriptor(zero.descriptor, 8, false, "DT_UINT8", false);
      EmitRVDescriptor("dq_half", 9, false, "DT_FP16", false);
      stream << "rvt_cfg_round_mode(0);\nrvt_cvt_i2f(9, 8);\n";
    } else {
      stream << "tpu_bdc_cast(dq_half.addr, " << zero.descriptor
             << ".addr, &dq_half.shape, &dq_half.stride, &" << zero.descriptor
             << ".stride, DT_FP16, DT_UINT8, RM_HALF_TO_EVEN);\n";
    }
    stream << "dq_half.addr += 2;\n";
    if (target_programming_model_ == "rv") {
      EmitRVDescriptor(scale.descriptor, 8, false, "DT_FP16", false);
      EmitRVDescriptor("dq_half", 9, false, "DT_FP16", false);
      stream << "rvt_cp(9, 8);\n";
    } else {
      EmitTPUKernelCopy(scale.descriptor, false, "DT_FP16",
                        "dq_half", false, "DT_FP16");
    }
    stream << "}\n";
  } else if (op_name == "tl.tpu.dq2") {
    ICHECK(op->args.size() == 6U || op->args.size() == 7U)
        << op_name << " expects dst, packed weights, offset_scale, gsize, scratch and optional valid columns";
    auto dst_operand = ParseWholeBufferRegion(op->args[1], op_name + " dst", 2);
    auto packed_operand =
        ParseWholeBufferRegion(op->args[2], op_name + " src", 1);
    auto scale_operand =
        ParseWholeBufferRegion(op->args[3], op_name + " offset_scale", 1);
    ICHECK(dst_operand.is_local && packed_operand.is_local &&
           scale_operand.is_local)
        << op_name << " operands must all reside in local memory";
    ICHECK(dst_operand.data_var != packed_operand.data_var &&
           dst_operand.data_var != scale_operand.data_var &&
           packed_operand.data_var != scale_operand.data_var)
        << op_name << " requires distinct dst, src, and offset_scale storage";
    ICHECK(dst_operand.dtype == DataType::Float(16) ||
           dst_operand.dtype == DataType::BFloat(16))
        << op_name << " dst must be FP16 or BF16, got " << dst_operand.dtype;
    ICHECK(packed_operand.dtype == DataType::UInt(8) ||
           packed_operand.dtype == DataType::UInt(16) ||
           packed_operand.dtype == DataType::UInt(32))
        << op_name << " src must be UINT8, UINT16, or UINT32";
    ICHECK(scale_operand.dtype == DataType::UInt(32))
        << op_name
        << " offset_scale must be UINT32 (low 16 bits offset, high 16 bits "
           "scale, both FP16), got "
        << scale_operand.dtype;
    for (const auto *operand : {&dst_operand, &packed_operand, &scale_operand}) {
      ICHECK_EQ(operand->rank, 2U)
          << op_name << " requires rank-2 dst, src, and offset_scale";
    }
    const auto *gsize_node = op->args[4].as<IntImmNode>();
    ICHECK(gsize_node) << op_name << " requires a compile-time integer gsize";
    const int64_t gsize = gsize_node->value;
    ICHECK_GT(gsize, 0) << op_name << " requires a positive gsize";
    const int64_t k_extent = dst_operand.shape4[3];
    int64_t valid = k_extent;
    if (op->args.size() == 7U) {
      const auto *count = op->args[6].as<IntImmNode>();
      ICHECK(count) << op_name << " valid columns must be constant";
      valid = count->value;
    }
    ICHECK_GT(valid, 0);
    ICHECK_LE(valid, k_extent);
    const int codes_per_word = packed_operand.dtype.bits() / 4;
    ICHECK_EQ(packed_operand.shape4[3], (valid + codes_per_word - 1) / codes_per_word)
        << op_name << " packed width must cover exactly the valid columns";
    ICHECK_EQ(k_extent % gsize, 0)
        << op_name << " requires gsize to divide the dst W extent";
    ICHECK_EQ(scale_operand.shape4[3], k_extent / gsize)
        << op_name
        << " offset_scale must carry exactly one packed word per group";
    ICHECK(dst_operand.shape4[1] == packed_operand.shape4[1] &&
           dst_operand.shape4[1] == scale_operand.shape4[1])
        << op_name << " requires dst, src, and offset_scale to share the N "
                       "extent";
    auto scratch = ParseWholeBufferRegion(op->args[5], op_name + " scratch", 3);
    ICHECK(scratch.is_local && scratch.rank == 2U &&
           scratch.dtype == DataType::Float(32) &&
           scratch.shape4[1] == dst_operand.shape4[1] && scratch.shape4[3] == 16)
        << op_name << " scratch must be local FP32 (N,16)";
    for (const auto *operand : {&dst_operand, &packed_operand, &scale_operand}) {
      ICHECK(scratch.data_var != operand->data_var)
          << op_name << " scratch must not alias any operand";
    }
    if (target_programming_model_ == "rv") {
      EmitRVDQ2(dst_operand.descriptor, packed_operand.descriptor,
                scale_operand.descriptor, scratch.descriptor,
                dst_operand.dtype, packed_operand.dtype, k_extent, gsize, valid);
      return true;
    }
    ICHECK(gsize == 32 || gsize == 64 || gsize == 128 || gsize == 256)
        << op_name << " requires gsize to be 32, 64, 128, or 256, got " << gsize;
    if (target_chip_ == "bm1690e" || valid < k_extent) {
      // The BM1690E SDK provides a diagnostic stub for the DQ2 instruction.
      EmitTPUKernelSoftwareDQ2(dst_operand.descriptor, packed_operand.descriptor,
                              scale_operand.descriptor, scratch.descriptor,
                              dst_operand.dtype, packed_operand.dtype, k_extent,
                              gsize, valid);
      return true;
    }
    ICHECK_EQ(packed_operand.dtype, DataType::UInt(8))
        << op_name << " TPU-Kernel requires UINT8 packing";
    // Argument order and the DT_UINT4 src type follow the reference call:
    //   tpu_bdc_f16_group_dequant(dst, src, quant, &shape, src_dtype,
    //                             dst_dtype, group)
    // The shape is taken from dst (W = the unpacked element count).
    PrintIndent();
    this->stream << "tpu_bdc_f16_group_dequant(" << dst_operand.descriptor
                 << ".addr, " << packed_operand.descriptor << ".addr, "
                 << scale_operand.descriptor << ".addr, &"
                 << dst_operand.descriptor << ".shape, DT_UINT4, "
                 << TPUKernelDTypeName(dst_operand.dtype) << ", " << gsize
                 << ");\n";
  } else if (op_name == "tl.tpu.scatter") {
    ICHECK_EQ(op->args.size(), 4U)
        << op_name << " expects dst, src, and an index table";
    auto dst_operand = ParseWholeBufferRegion(op->args[1], op_name + " dst", 2);
    auto src_operand = ParseWholeBufferRegion(op->args[2], op_name + " src", 1);
    auto idx_operand =
        ParseWholeBufferRegion(op->args[3], op_name + " index", 1);
    ICHECK(!dst_operand.is_local)
        << op_name << " dst must be a global tensor -- it is the paged cache";
    ICHECK(src_operand.is_local && idx_operand.is_local)
        << op_name << " src and index must reside in local memory";
    ICHECK(dst_operand.dtype == DataType::Float(16) ||
           dst_operand.dtype == DataType::BFloat(16))
        << op_name << " dst must be FP16 or BF16, got " << dst_operand.dtype;
    ICHECK_EQ(src_operand.dtype, dst_operand.dtype)
        << op_name << " requires matching dst/src dtypes";
    ICHECK(idx_operand.dtype == DataType::UInt(32))
        << op_name << " index table must be UINT32, got " << idx_operand.dtype;
    ICHECK(dst_operand.data_var != src_operand.data_var &&
           dst_operand.data_var != idx_operand.data_var &&
           src_operand.data_var != idx_operand.data_var)
        << op_name << " requires distinct dst, src, and index storage";
    // Only the RV backend has a lowering for this on the target chip; the
    // TPU-Kernel layer's equivalent lives inside its fused attention kernels.
    ICHECK_EQ(target_programming_model_, "rv")
        << op_name
        << " has only an RV lowering; build with -tpu-programming-model=rv";
    // The index table names one destination slot per source row, so the row
    // count is the source tile's leading dimension.
    ICHECK_EQ(src_operand.shape4[1], idx_operand.shape4[1])
        << op_name << " needs one index table entry per source row, got "
        << src_operand.shape4[1] << " rows and " << idx_operand.shape4[1]
        << " entries";
    EmitRVScatter(dst_operand.descriptor, src_operand.descriptor,
                  idx_operand.descriptor, dst_operand.dtype,
                  static_cast<int64_t>(src_operand.shape4[1]));
  } else if (op_name == "tl.tpu.scatter_add" ||
             op_name == "tl.tpukernel.scatter_add") {
    ICHECK_EQ(op->args.size(), 7U)
        << op_name << " expects dst, src, indices, two local row tiles, and dim";
    constexpr std::array<int, 5> kAccessMasks = {3, 1, 1, 3, 3};
    std::array<SemanticTensorOperand, 5> operands{};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i),
          kAccessMasks[i]);
      ICHECK_EQ(operands[i].rank, 2U)
          << op_name << " requires rank-2 buffers";
      ICHECK_EQ(operands[i].is_local, i >= 3)
          << op_name << " requires global dst/src/indices and local row tiles";
      for (size_t j = 0; j < i; ++j) {
        ICHECK(operands[i].data_var != operands[j].data_var)
            << op_name << " requires distinct storage for every operand";
      }
    }
    const auto *dim = op->args[6].as<IntImmNode>();
    ICHECK(dim && dim->dtype.is_int() && dim->value == 0)
        << op_name << " only supports compile-time dim=0";
    const DataType dtype = operands[0].dtype;
    ICHECK(dtype == DataType::Float(16) || dtype == DataType::BFloat(16) ||
           dtype == DataType::Float(32))
        << op_name << " supports only FP16, BF16, and FP32 payloads";
    ICHECK_EQ(operands[1].dtype, dtype)
        << op_name << " requires matching dst/src dtypes";
    ICHECK(operands[2].dtype == DataType::Int(32) ||
           operands[2].dtype == DataType::UInt(32))
        << op_name << " requires INT32 or UINT32 indices";
    const int rows = operands[1].shape4[1];
    const int width = operands[1].shape4[3];
    ICHECK_EQ(operands[0].shape4[3], width)
        << op_name << " requires matching dst/src row widths";
    ICHECK_EQ(operands[2].shape4[1], rows)
        << op_name << " requires one index per source row";
    ICHECK_EQ(operands[2].shape4[3], 1)
        << op_name << " indices must have shape (count, 1)";
    for (size_t i = 3; i < operands.size(); ++i) {
      ICHECK_EQ(operands[i].dtype, dtype)
          << op_name << " row tiles must match the payload dtype";
      ICHECK(operands[i].shape4 == std::vector<int>({1, 1, 1, width}))
          << op_name << " local row tiles must have shape (1, width)";
    }
    if (target_programming_model_ == "rv") {
      ICHECK_GE(width, 2)
          << op_name << " RV Tensor requires row width >= 2 so source and "
                        "index do not both have C=1";
      EmitRVScatterAdd(operands[0].descriptor, operands[1].descriptor,
                       operands[2].descriptor, dtype,
                       operands[0].shape4[1], rows, width);
      return true;
    }
    constexpr int64_t kLocalMemBytes =
        tl::tpuv7::kBankNum * tl::tpuv7::kBankSize;
    ICHECK_EQ(buffer_addrs_.at(operands[3].data_var) / kLocalMemBytes,
              buffer_addrs_.at(operands[4].data_var) / kLocalMemBytes)
        << op_name << " local row tiles must start in the same NPU lane";

    const std::string &dst = operands[0].descriptor;
    const std::string &src = operands[1].descriptor;
    const std::string &indices = operands[2].descriptor;
    const std::string &accumulator = operands[3].descriptor;
    const std::string &source_row = operands[4].descriptor;
    const std::string dtype_name = TPUKernelDTypeName(dtype);
    const int64_t bytes = tl::tpuv7::DTypeBytes(dtype);
    const std::string destination_shape = name_supply_->FreshName("scatter_dst_shape");
    const std::string destination_stride = name_supply_->FreshName("scatter_dst_stride");
    const std::string row_shape = name_supply_->FreshName("scatter_row_shape");
    const std::string row = name_supply_->FreshName("scatter_i");
    this->PrintIndent();
    this->stream << "{\n";
    this->PrintIndent();
    this->stream << "dim4 " << destination_shape << " = {1, 1, "
                 << operands[0].shape4[1] << ", " << width << "};\n";
    this->PrintIndent();
    this->stream << "dim4 " << destination_stride << " = {"
                 << static_cast<int64_t>(operands[0].shape4[1]) * width
                 << ", "
                 << static_cast<int64_t>(operands[0].shape4[1]) * width
                 << ", " << width << ", 1};\n";
    this->PrintIndent();
    this->stream << "dim4 " << row_shape << " = {1, 1, 1, " << width << "};\n";
    this->PrintIndent();
    this->stream << "for (int " << row << " = 0; " << row << " < " << rows
                 << "; ++" << row << ") {\n";
    this->PrintIndent();
    this->stream << "  tpu_gdma_cpy_S2L(" << source_row << ".addr, " << src
                 << ".addr + (global_addr_t)" << row << " * " << width * bytes
                 << ", &" << row_shape << ", &" << source_row
                 << ".stride, NULL, " << dtype_name << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_gdma_h_gather_S2L(" << accumulator << ".addr, "
                 << dst << ".addr, " << indices
                 << ".addr + (global_addr_t)" << row << " * 4, false, "
                    "(scalar_t){.u32 = 0}, &" << row_shape << ", "
                 << operands[0].shape4[1] << ", &" << accumulator
                 << ".stride, &" << destination_stride << ", NULL, " << dtype_name
                 << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_add(" << accumulator << ".addr, "
                 << accumulator << ".addr, " << source_row
                 << ".addr, &" << row_shape << ", &" << accumulator
                 << ".stride, &" << accumulator << ".stride, &" << source_row
                 << ".stride, " << dtype_name << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_gdma_h_scatter_L2S(" << dst << ".addr, "
                 << accumulator << ".addr, " << indices
                 << ".addr + (global_addr_t)" << row << " * 4, false, &"
                 << destination_shape << ", 1, &" << destination_stride << ", &"
                 << accumulator << ".stride, NULL, " << dtype_name << ");\n";
    // The next row may gather this same destination index and reuse both
    // scratch tiles. Complete the update before that read-modify-write cycle.
    this->PrintIndent();
    this->stream << "  tpu_poll();\n";
    this->PrintIndent();
    this->stream << "}\n";
    this->PrintIndent();
    this->stream << "}\n";
  } else if (op_name == "tl.tpu.reduce_max") {
    ICHECK_EQ(op->args.size(), 7U)
        << op_name
        << " expects input, output, scratch, eu_num, align_w, and stride";
    std::array<SemanticTensorOperand, 3> operands{};
    constexpr std::array<int, 3> kAccessMasks = {3, 2, 3};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i),
          kAccessMasks[i]);
      ICHECK(operands[i].is_local)
          << op_name << " operands must all reside in local memory";
    }
    ICHECK(operands[0].data_var != operands[1].data_var &&
           operands[0].data_var != operands[2].data_var &&
           operands[1].data_var != operands[2].data_var)
        << op_name << " requires distinct input, output, and scratch storage";
    for (const auto &operand : operands) {
      ICHECK_EQ(operand.rank, 2U)
          << op_name << " requires rank-2 input, output, and scratch tensors";
    }
    // Resolve the input, output, and scratch descriptors.
    const auto &input_tensor = operands[0].descriptor;
    const auto &output_tensor = operands[1].descriptor;
    const auto &tmp_tensor = operands[2].descriptor;
    const auto *eu_imm = op->args[4].as<IntImmNode>();
    const auto *align_imm = op->args[5].as<IntImmNode>();
    const auto *stride_imm = op->args[6].as<IntImmNode>();
    ICHECK(eu_imm && align_imm && stride_imm)
        << op_name << " shape parameters must be compile-time integers";
    int64_t eu_num = eu_imm->value;
    int64_t align_w = align_imm->value;
    int64_t stride_n = stride_imm->value;
    // Select the floating-point format used by the pool sequence.
    auto dtype_ = operands[0].dtype;
    const bool is_fp8 =
        dtype_.is_e4m3_float8() || dtype_.is_e5m2_float8();
    ICHECK(dtype_ == DataType::Float(16) ||
           dtype_ == DataType::BFloat(16) ||
           dtype_ == DataType::Float(32) || is_fp8)
        << op_name << " supports FP8, FP16, BF16, and FP32, got " << dtype_;
    std::string dtype;
    if (dtype_ == DataType::Float(16)) {
      dtype = "DT_FP16";
    } else if (dtype_ == DataType::Float(32)) {
      dtype = "DT_FP32";
    } else if (dtype_ == DataType::BFloat(16)) {
      dtype = "DT_BFP16";
    } else if (is_fp8) {
      dtype = TPUKernelDTypeName(dtype_);
    }
    for (size_t i = 1; i < operands.size(); ++i) {
      ICHECK_EQ(operands[i].dtype, dtype_)
          << op_name << " requires matching input/output/scratch dtypes";
    }
    const std::vector<int> input_shape = {operands[0].shape4[1],
                                          operands[0].shape4[3]};
    const std::vector<int> output_shape = {operands[1].shape4[1],
                                           operands[1].shape4[3]};
    const std::vector<int> tmp_shape = {operands[2].shape4[1],
                                        operands[2].shape4[3]};
    ICHECK_GT(input_shape[0], 0);
    ICHECK_GT(input_shape[1], 0);
    int64_t expected_eu = tl::tpuv7::kEuBytes / (dtype_.bits() / 8);
    int64_t expected_align_w =
        ((input_shape[1] + expected_eu - 1) / expected_eu) * expected_eu;
    int64_t expected_stride_n =
        ((input_shape[0] + tl::tpuv7::kLaneNum - 1) / tl::tpuv7::kLaneNum) *
        expected_align_w;
    ICHECK_EQ(eu_num, expected_eu)
        << op_name << " eu_num must be derived from the 64-byte TPUv7 EU";
    ICHECK_EQ(align_w, expected_align_w)
        << op_name << " align_w disagrees with the input dtype/width";
    ValidateReductionAlignedWidth(expected_align_w, op_name);
    ICHECK_EQ(stride_n, expected_stride_n)
        << op_name << " stride disagrees with the TPUv7 local layout";
    ICHECK_EQ(output_shape[0], input_shape[0]);
    ICHECK_EQ(output_shape[1], 1);
    ICHECK_EQ(tmp_shape[0], input_shape[0]);
    ICHECK_EQ(tmp_shape[1], expected_eu)
        << op_name << " scratch width must equal the dtype-specific EU size";
    if (target_programming_model_ == "rv") {
      EmitRVReduction("max", input_tensor, output_tensor, tmp_tensor, dtype_,
                      input_shape[1]);
      return true;
    }

    this->PrintIndent();
    int sid = this->BeginScope();
    this->stream << "{\n";

    // Check the EU width and derived padded layout supplied by the frontend.
    this->PrintIndent();
    this->stream << "int eu_num = " << eu_num << ";\n";
    this->PrintIndent();
    this->stream << "int align_w = " << align_w << ";\n";

    // Build pad_val. FP_NEG_MAX returns the integer bit pattern of -MAX,
    // so we must populate the `u32` field to reinterpret the bits,
    // not the float field which would cast the integer to float.
    this->PrintIndent();
    this->stream << "scalar_t pad_val = {.u32 = FP_NEG_MAX(" << dtype
                 << ")};\n";

    // Build the two descriptor views used by the reduction stages.
    this->PrintIndent();
    this->stream << "dim4 in_reduce_h = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, align_w / eu_num, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 out_reduce_h = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 in_reduce_w = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 out_reduce_w = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, 1};\n";

    // Configure the pool geometry.
    this->PrintIndent();
    this->stream << "dim2 kernel = {align_w / eu_num, 1};\n";
    this->PrintIndent();
    this->stream << "padding_t pad = {0, 0, 0, 0};\n";
    this->PrintIndent();
    this->stream << "dim2 stride = {1, 1};\n";
    this->PrintIndent();
    this->stream << "dim2 dilation = {1, 1};\n";

    this->PrintIndent();
    this->stream << "if (align_w > " << input_tensor
                 << ".shape.w && align_w == eu_num) {\n";
    this->PrintIndent();
    this->stream << "  dim4 padded_stride = {" << stride_n
                 << ", align_w, align_w, 1};\n";
    this->PrintIndent();
    this->stream << "  dim4 padded_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, align_w};\n";
    this->PrintIndent();
    this->stream << "  dim4 copy_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, " << input_tensor
                 << ".shape.w};\n";
    this->PrintIndent();
    this->stream << "  __tilelang_tpu_tensor_info padded_input = {.shape = "
                 << "padded_shape, .stride = padded_stride, .addr = "
                 << tmp_tensor << ".addr, .default_stride = false};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info input_copy = {.shape = copy_shape, "
        << ".stride = {0}, .addr = " << input_tensor
        << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info padded_input_copy = {.shape = "
        << "copy_shape, .stride = padded_stride, .addr = " << tmp_tensor
        << ".addr, .default_stride = false};\n";
    this->PrintIndent();
    this->stream << "  __tilelang_tpu_tensor_info output_view = {.shape = "
                 << "out_reduce_w, .stride = {0}, .addr = " << output_tensor
                 << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_set_C(padded_input.addr, pad_val, "
                 << "&padded_shape, &padded_input.stride, " << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_cpy(padded_input_copy.addr, input_copy.addr, "
                 << "&copy_shape, &padded_input_copy.stride, "
                 << "(input_copy.default_stride ? NULL : &input_copy.stride), "
                 << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  dim2 kernel2 = {1, eu_num};\n";
    this->PrintIndent();
    this->stream << "  pad_val.u32 = FP_NEG_MAX(" << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_max_pool2d(output_view.addr, "
                 << "padded_input.addr, &padded_shape, &kernel2, &pad, "
                 << "&stride, &dilation, " << dtype << ", pad_val);\n";
    this->PrintIndent();
    this->stream << "} else {\n";

    this->PrintIndent();
    this->stream << "  if (align_w > " << input_tensor << ".shape.w) {\n";
    this->PrintIndent();
    this->stream << "    dim4 fill_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, align_w - " << input_tensor
                 << ".shape.w};\n";
    this->PrintIndent();
    int elem_size = dtype_.bytes();
    this->stream << "    int elem_size = " << elem_size << ";\n";
    this->PrintIndent();
    this->stream << "    int offset = " << input_tensor
                 << ".shape.w * elem_size;\n";
    this->PrintIndent();
    this->stream << "    dim4 fill_tensor_stride = {" << stride_n
                 << ", align_w, " << input_tensor << ".shape.w, 1};\n";
    this->PrintIndent();
    this->stream << "    __tilelang_tpu_tensor_info fill_tensor = {.shape = "
                    "fill_shape, .stride "
                    "= fill_tensor_stride, "
                 << ".addr = " << input_tensor
                 << ".addr + offset, .default_stride = false};\n";
    this->PrintIndent();
    this->stream
        << "    tpu_bdc_set_C(fill_tensor.addr, pad_val, &fill_shape, "
        << "(fill_tensor.default_stride ? NULL : &fill_tensor.stride), "
        << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  }\n";

    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info input_view = {.shape = in_reduce_h, "
           ".stride = {0}, "
        << ".addr = " << input_tensor << ".addr, .default_stride = true};\n";

    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info tmp_view = {.shape = out_reduce_h, "
           ".stride = {0}, "
        << ".addr = " << tmp_tensor << ".addr, .default_stride = true};\n";

    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_max_pool2d(tmp_view.addr, input_view.addr, "
                    "&input_view.shape, "
                 << "&kernel, &pad, &stride, &dilation, " << dtype
                 << ", pad_val);\n";
    this->PrintIndent();
    this->stream << "  dim2 kernel2 = {1, eu_num};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info output_view = {.shape = out_reduce_w, "
           ".stride = {0}, "
        << ".addr = " << output_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info tmp_view2 = {.shape = in_reduce_w, "
           ".stride = {0}, "
        << ".addr = " << tmp_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream << "  pad_val.u32 = FP_NEG_MAX(" << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_max_pool2d(output_view.addr, tmp_view2.addr, "
                    "&tmp_view2.shape, "
                 << "&kernel2, &pad, &stride, &dilation, " << dtype
                 << ", pad_val);\n";
    this->PrintIndent();
    this->stream << "}\n";

    // Close the composite operation scope.
    this->EndScope(sid);
    this->PrintIndent();
    this->stream << "}\n";
  } else if (op_name == "tl.tpu.reduce_sum") {
    ICHECK_EQ(op->args.size(), 7U)
        << op_name
        << " expects input, output, scratch, eu_num, align_w, and stride";
    std::array<SemanticTensorOperand, 3> operands{};
    constexpr std::array<int, 3> kAccessMasks = {3, 2, 3};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i),
          kAccessMasks[i]);
      ICHECK(operands[i].is_local)
          << op_name << " operands must all reside in local memory";
    }
    ICHECK(operands[0].data_var != operands[1].data_var &&
           operands[0].data_var != operands[2].data_var &&
           operands[1].data_var != operands[2].data_var)
        << op_name << " requires distinct input, output, and scratch storage";
    for (const auto &operand : operands) {
      ICHECK_EQ(operand.rank, 2U)
          << op_name << " requires rank-2 input, output, and scratch tensors";
    }
    // Resolve the input, output, and scratch descriptors.
    const auto &input_tensor = operands[0].descriptor;
    const auto &output_tensor = operands[1].descriptor;
    const auto &tmp_tensor = operands[2].descriptor;
    const auto *eu_imm = op->args[4].as<IntImmNode>();
    const auto *align_imm = op->args[5].as<IntImmNode>();
    const auto *stride_imm = op->args[6].as<IntImmNode>();
    ICHECK(eu_imm && align_imm && stride_imm)
        << op_name << " shape parameters must be compile-time integers";
    int64_t eu_num = eu_imm->value;
    int64_t align_w = align_imm->value;
    int64_t stride_n = stride_imm->value;

    auto dtype_ = operands[0].dtype;
    const bool is_fp8 =
        dtype_.is_e4m3_float8() || dtype_.is_e5m2_float8();
    ICHECK(dtype_ == DataType::Float(16) ||
           dtype_ == DataType::BFloat(16) ||
           dtype_ == DataType::Float(32) || is_fp8)
        << op_name << " supports FP16, BF16, and FP32, got " << dtype_;
    if (is_fp8) {
      throw tvm::runtime::Error(
          op_name +
          " does not support FP8 on TPU-Kernel or RV Tensor; convert to "
          "FP16, BF16, or FP32 before reduction");
    }
    std::string dtype, dtype_2;
    if (dtype_ == DataType::Float(16)) {
      dtype = "DT_FP16";
      dtype_2 = "f16";
    } else if (dtype_ == DataType::Float(32)) {
      dtype = "DT_FP32";
      dtype_2 = "f32";
    } else if (dtype_ == DataType::BFloat(16)) {
      dtype = "DT_BFP16";
      dtype_2 = "bf16";
    } else if (is_fp8) {
      dtype = TPUKernelDTypeName(dtype_);
      dtype_2 = "u32";
    }
    for (size_t i = 1; i < operands.size(); ++i) {
      ICHECK_EQ(operands[i].dtype, dtype_)
          << op_name << " requires matching input/output/scratch dtypes";
    }
    const std::vector<int> input_shape = {operands[0].shape4[1],
                                          operands[0].shape4[3]};
    const std::vector<int> output_shape = {operands[1].shape4[1],
                                           operands[1].shape4[3]};
    const std::vector<int> tmp_shape = {operands[2].shape4[1],
                                        operands[2].shape4[3]};
    ICHECK_GT(input_shape[0], 0);
    ICHECK_GT(input_shape[1], 0);
    int64_t expected_eu = tl::tpuv7::kEuBytes / (dtype_.bits() / 8);
    int64_t expected_align_w =
        ((input_shape[1] + expected_eu - 1) / expected_eu) * expected_eu;
    int64_t expected_stride_n =
        ((input_shape[0] + tl::tpuv7::kLaneNum - 1) / tl::tpuv7::kLaneNum) *
        expected_align_w;
    ICHECK_EQ(eu_num, expected_eu)
        << op_name << " eu_num must be derived from the 64-byte TPUv7 EU";
    ICHECK_EQ(align_w, expected_align_w)
        << op_name << " align_w disagrees with the input dtype/width";
    ValidateReductionAlignedWidth(expected_align_w, op_name);
    ICHECK_EQ(stride_n, expected_stride_n)
        << op_name << " stride disagrees with the TPUv7 local layout";
    ICHECK_EQ(output_shape[0], input_shape[0]);
    ICHECK_EQ(output_shape[1], 1);
    ICHECK_EQ(tmp_shape[0], input_shape[0]);
    ICHECK_EQ(tmp_shape[1], expected_eu)
        << op_name << " scratch width must equal the dtype-specific EU size";
    if (target_programming_model_ == "rv") {
      EmitRVReduction("sum", input_tensor, output_tensor, tmp_tensor, dtype_,
                      input_shape[1]);
      return true;
    }

    this->PrintIndent();
    int sid = this->BeginScope();
    this->stream << "{\n";
    // Check the EU width and derived padded layout supplied by the frontend.
    this->PrintIndent();
    this->stream << "int eu_num = " << eu_num << ";\n";
    this->PrintIndent();
    this->stream << "int align_w = " << align_w << ";\n";

    // Sum reduction pads inactive elements with zero.
    this->PrintIndent();
    this->stream << "scalar_t pad_val = {." << dtype_2 << " = 0};\n";

    // Build the two descriptor views used by the reduction stages.
    this->PrintIndent();
    this->stream << "dim4 in_reduce_h = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, align_w / eu_num, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 out_reduce_h = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 in_reduce_w = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, eu_num};\n";
    this->PrintIndent();
    this->stream << "dim4 out_reduce_w = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, 1};\n";

    // Configure the pool geometry.
    this->PrintIndent();
    this->stream << "dim2 kernel = {align_w / eu_num, 1};\n";
    this->PrintIndent();
    this->stream << "padding_t pad = {0, 0, 0, 0};\n";
    this->PrintIndent();
    this->stream << "dim2 stride = {1, 1};\n";
    this->PrintIndent();
    this->stream << "dim2 dilation = {1, 1};\n";

    this->PrintIndent();
    this->stream << "scalar_t scale = {.f32 = (float)1.000000000e+00};\n";
    if (dtype_ == DataType::Float(16)) {
      this->PrintIndent();
      this->stream
          << "scale = tpu_cast(scale, DT_FP16, DT_FP32, RM_HALF_TO_EVEN);\n";
    } else if (dtype_ == DataType::BFloat(16)) {
      this->PrintIndent();
      this->stream
          << "scale = tpu_cast(scale, DT_BFP16, DT_FP32, RM_HALF_TO_EVEN);\n";
    }

    this->PrintIndent();
    this->stream << "if (align_w > " << input_tensor
                 << ".shape.w && align_w == eu_num) {\n";
    this->PrintIndent();
    this->stream << "  dim4 padded_stride = {" << stride_n
                 << ", align_w, align_w, 1};\n";
    this->PrintIndent();
    this->stream << "  dim4 padded_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, align_w};\n";
    this->PrintIndent();
    this->stream << "  dim4 copy_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, " << input_tensor
                 << ".shape.w};\n";
    this->PrintIndent();
    this->stream << "  __tilelang_tpu_tensor_info padded_input = {.shape = "
                 << "padded_shape, .stride = padded_stride, .addr = "
                 << tmp_tensor << ".addr, .default_stride = false};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info input_copy = {.shape = copy_shape, "
        << ".stride = {0}, .addr = " << input_tensor
        << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info padded_input_copy = {.shape = "
        << "copy_shape, .stride = padded_stride, .addr = " << tmp_tensor
        << ".addr, .default_stride = false};\n";
    this->PrintIndent();
    this->stream << "  __tilelang_tpu_tensor_info output_view = {.shape = "
                 << "out_reduce_w, .stride = {0}, .addr = " << output_tensor
                 << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_set_C(padded_input.addr, pad_val, "
                 << "&padded_shape, &padded_input.stride, " << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_cpy(padded_input_copy.addr, input_copy.addr, "
                 << "&copy_shape, &padded_input_copy.stride, "
                 << "(input_copy.default_stride ? NULL : &input_copy.stride), "
                 << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  dim2 kernel2 = {1, eu_num};\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_avg_pool2d(output_view.addr, "
                 << "padded_input.addr, &padded_shape, &kernel2, &pad, "
                 << "&stride, &dilation, " << dtype << ", scale);\n";
    this->PrintIndent();
    this->stream << "} else {\n";
    this->PrintIndent();
    this->stream << "  if (align_w > " << input_tensor << ".shape.w) {\n";
    this->PrintIndent();
    this->stream << "    dim4 fill_shape = {" << input_tensor << ".shape.n, "
                 << input_tensor << ".shape.c, 1, align_w - " << input_tensor
                 << ".shape.w};\n";
    this->PrintIndent();
    int elem_size = dtype_.bits() / 8;
    this->stream << "    int elem_size = " << elem_size << ";\n";
    this->PrintIndent();
    this->stream << "    int offset = " << input_tensor
                 << ".shape.w * elem_size;\n";
    this->PrintIndent();
    this->stream << "    dim4 fill_tensor_stride = {" << stride_n
                 << ", align_w, " << input_tensor << ".shape.w, 1};\n";
    this->PrintIndent();
    this->stream << "    __tilelang_tpu_tensor_info fill_tensor = {.shape = "
                    "fill_shape, .stride "
                    "= fill_tensor_stride, "
                 << ".addr = " << input_tensor
                 << ".addr + offset, .default_stride = false};\n";
    this->PrintIndent();
    this->stream
        << "    tpu_bdc_set_C(fill_tensor.addr, pad_val, &fill_shape, "
        << "(fill_tensor.default_stride ? NULL : &fill_tensor.stride), "
        << dtype << ");\n";
    this->PrintIndent();
    this->stream << "  }\n";

    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info input_view = {.shape = in_reduce_h, "
           ".stride = {0}, "
        << ".addr = " << input_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info tmp_view = {.shape = out_reduce_h, "
           ".stride = {0}, "
        << ".addr = " << tmp_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_avg_pool2d(tmp_view.addr, input_view.addr, "
                    "&input_view.shape, "
                 << "&kernel, &pad, &stride, &dilation, " << dtype
                 << ", scale);\n";
    this->PrintIndent();
    this->stream << "  dim2 kernel2 = {1, eu_num};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info output_view = {.shape = out_reduce_w, "
           ".stride = {0}, "
        << ".addr = " << output_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream
        << "  __tilelang_tpu_tensor_info tmp_view2 = {.shape = in_reduce_w, "
           ".stride = {0}, "
        << ".addr = " << tmp_tensor << ".addr, .default_stride = true};\n";
    this->PrintIndent();
    this->stream << "  tpu_bdc_fp_avg_pool2d(output_view.addr, tmp_view2.addr, "
                    "&tmp_view2.shape, "
                 << "&kernel2, &pad, &stride, &dilation, " << dtype
                 << ", scale);\n";
    this->PrintIndent();
    this->stream << "}\n";

    // Close the composite operation scope.
    this->EndScope(sid);
    this->PrintIndent();
    this->stream << "}\n";
  } else if (op_name == "tl.tpu.rsqrt") {
    ICHECK_EQ(op->args.size(), 3U) << op_name << " expects dst and src";
    auto dst_operand = ParseWholeBufferRegion(op->args[1], op_name + " dst", 2);
    auto src_operand = ParseWholeBufferRegion(op->args[2], op_name + " src", 1);
    ICHECK(dst_operand.is_local && src_operand.is_local)
        << op_name << " operands must reside in local memory";
    auto dst_dtype = dst_operand.dtype;
    auto src_dtype = src_operand.dtype;
    ICHECK_EQ(dst_dtype, src_dtype)
        << op_name << " requires matching dst/src dtypes";
    ICHECK(dst_dtype == DataType::Float(16) ||
           dst_dtype == DataType::BFloat(16) ||
           dst_dtype == DataType::Float(32))
        << op_name << " supports only FP16, BF16, and FP32, got " << dst_dtype;
    const auto &dst = dst_operand.descriptor;
    const auto &src0 = src_operand.descriptor;
    ICHECK_EQ(dst_operand.rank, src_operand.rank)
        << op_name << " requires matching dst/src ranks";
    ICHECK(dst_operand.shape4 == src_operand.shape4)
        << op_name << " requires matching dst/src shapes";
    if (target_programming_model_ == "rv") {
      EmitRVDescriptor(src0, 8, false, TPUKernelDTypeName(dst_dtype), true);
      EmitRVDescriptor(dst, 10, false, TPUKernelDTypeName(dst_dtype), true);
      stream << "rvt_cfg_satu(0, false);\nrvt_cfg_round_mode(0);\n"
             << "rvt_cfg_rsqrt_iter(3);\nrvt_sfu_rsqrt(10, 8);\n";
      return true;
    }
    this->PrintIndent();
    this->stream << "tpu_bdc_fp_rsqrt(" << dst << ".addr, " << src0
                 << ".addr, &" << src0 << ".shape, "
                 << TPUKernelDTypeName(dst_dtype) << ");\n";

  } else if (op_name == "tl.tpukernel.gather" || op_name == "tl.tpu.gather" ||
             op_name == "tl.tpu.embedding") {
    ICHECK_EQ(op->args.size(), 5U)
        << op_name << " expects output, param, index, and param_h";
    std::array<SemanticTensorOperand, 3> operands{};
    constexpr std::array<int, 3> kAccessMasks = {2, 1, 1};
    const bool allow_vectors = op_name == "tl.tpu.gather";
    std::array<std::string, 3> tensors{};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i),
          kAccessMasks[i]);
      // The instruction encoding can name a local destination, and the
      // vendor's own lowering does set up the register-8 base plus
      // register-9 view pair for it.  Reproducing that here still produced
      // NaNs at every size tried, while the global form stays exact, so the
      // difference is somewhere this path does not model -- most likely the
      // LMEM base that the PPL allocator assigns.  Reject it loudly instead
      // of emitting a silently wrong kernel.
      ICHECK(!operands[i].is_local)
          << op_name << " requires global-memory operands; a local destination "
                        "is not supported yet (see EmitRVScatter for the "
                        "working local-descriptor pattern)";
      tensors[i] = operands[i].descriptor;
      ICHECK(operands[i].rank == 2 || (allow_vectors && operands[i].rank == 1))
          << op_name << " requires a row table or supported vector";
    }
    ICHECK(operands[0].data_var != operands[1].data_var &&
           operands[0].data_var != operands[2].data_var &&
           operands[1].data_var != operands[2].data_var)
        << op_name << " requires distinct output, param, and index storage";
    ICHECK_EQ(operands[0].rank, operands[1].rank);
    auto row_shape = [](const SemanticTensorOperand &operand) {
      const auto &shape = operand.shape4;
      return operand.rank == 1 ? std::vector<int>{1, shape[3], 1, 1} : shape;
    };
    const auto dst_shape = row_shape(operands[0]);
    const auto param_shape = row_shape(operands[1]);
    const auto index_shape = row_shape(operands[2]);
    const auto *param_h_imm = op->args[4].as<IntImmNode>();
    ICHECK(param_h_imm && param_h_imm->value > 0)
        << op_name << " param_h must be a positive compile-time integer";
    auto param_h = param_h_imm->value;
    auto dtype_ = operands[0].dtype;
    ICHECK_EQ(operands[1].dtype, dtype_)
        << op_name << " output and param dtypes must match";
    ICHECK(operands[2].dtype == DataType::UInt(32) ||
           (allow_vectors && operands[2].dtype == DataType::Int(32)))
        << op_name << " requires 32-bit indices";
    const bool is_gather = op_name != "tl.tpu.embedding";
    const bool uint32_gather = is_gather &&
                               (dtype_ == DataType::UInt(32) ||
                                (allow_vectors && dtype_ == DataType::Int(32)));
    ICHECK(uint32_gather || dtype_ == DataType::Float(16) || dtype_ == DataType::Float(32) ||
           dtype_ == DataType::BFloat(16) || dtype_.is_e4m3_float8() ||
           dtype_.is_e5m2_float8())
        << op_name
        << (is_gather
                ? " supports FP8, FP16, BF16, FP32, or UINT32 payloads, got "
                : " supports FP8, FP16, BF16, or FP32 payloads, got ")
        << dtype_;
    const std::string dtype = uint32_gather ? "DT_UINT32" : TPUKernelDTypeName(dtype_);
    ICHECK_EQ(dst_shape[0], 1);
    ICHECK_EQ(dst_shape[2], 1);
    ICHECK_EQ(param_shape[0], 1);
    ICHECK_EQ(param_shape[2], 1);
    ICHECK_EQ(index_shape[0], 1);
    ICHECK_EQ(index_shape[1], dst_shape[1])
        << op_name << " output row count must match index row count";
    ICHECK_EQ(index_shape[2], 1);
    ICHECK_EQ(index_shape[3], 1)
        << op_name << " index must have shape (count, 1)";
    ICHECK_EQ(param_shape[1], param_h)
        << op_name << " param_h must match param's leading dimension";
    ICHECK_EQ(dst_shape[3], param_shape[3])
        << op_name << " output and param row widths must match";
    const std::string &dst = tensors[0];
    const std::string &param = tensors[1];
    const std::string &index = tensors[2];
    if (target_programming_model_ == "rv") {
      if (is_gather) {
        EmitRVGather(dst, param, index, dtype_, param_h, dst_shape[1],
                      dst_shape[3]);
        return true;
      }
      // Row-major global tables: reinterpret logical C rows as DMA H rows.
      stream << "{\n";
      for (size_t i = 0; i < tensors.size(); ++i) {
        const auto &t = tensors[i];
        stream << "__tilelang_tpu_tensor_info emb" << i << " = " << t << ";\n";
        stream << "emb" << i << ".shape = (dim4){1,1," << t << ".shape.c," << t
               << ".shape.w};\n";
        // Whole global descriptors intentionally carry zero stride with
        // default_stride=true. FREE_LAYOUT needs explicit contiguous strides.
        stream << "emb" << i << ".stride = (dim4){" << t << ".shape.c*" << t
               << ".shape.w," << t << ".shape.c*" << t << ".shape.w," << t
               << ".shape.w,1};\n";
        EmitRVDescriptor("emb" + std::to_string(i), 32 + i, true,
                         i == 2 ? "DT_UINT32" : dtype, false);
      }
      stream << "rvt_dma_hgather(32, 33, 34, 0);\n}\n";
      return true;
    }

    this->PrintIndent();
    this->stream << "{\n";
    this->PrintIndent();
    this->stream << "dim4 __gather_shape = {1, 1, " << dst_shape[1] << ", "
                 << dst_shape[3] << "};\n";
    this->PrintIndent();
    this->stream << "tpu_gdma_h_gather_S2S(" << dst << ".addr, " << param
                 << ".addr, " << index << ".addr, "
                 << "false, (scalar_t){.u32 = 0}, &__gather_shape, " << param_h
                 << ", "
                 << "NULL, NULL, NULL, " << dtype << ");\n";
    this->PrintIndent();
    this->stream << "}\n";
  } else if (op_name == "tl.tpukernel.topk" || op_name == "tl.tpu.topk") {
    const bool has_workspace = op_name == "tl.tpu.topk";
    ICHECK_EQ(op->args.size(), has_workspace ? 15U : 7U)
        << op_name
        << " expects dst_data, dst_idx, src, eight workspace buffers for "
           "the portable ABI, then K, descended, and length";
    std::array<SemanticTensorOperand, 3> operands{};
    constexpr std::array<int, 3> kAccessMasks = {2, 2, 1};
    std::array<std::string, 3> tensors{};
    for (size_t i = 0; i < operands.size(); ++i) {
      operands[i] = ParseWholeBufferRegion(
          op->args[i + 1], op_name + " operand " + std::to_string(i),
          kAccessMasks[i]);
      tensors[i] = operands[i].descriptor;
    }
    const bool local_rows = operands[2].is_local;
    for (const auto &operand : operands) {
      ICHECK_EQ(operand.is_local, local_rows)
          << op_name << " requires either all-global or all-local operands";
      ICHECK_EQ(operand.rank, local_rows ? 2U : 1U)
          << op_name << " requires rank-1 global vectors or rank-2 local tiles";
    }
    ICHECK(operands[0].data_var != operands[1].data_var &&
           operands[0].data_var != operands[2].data_var &&
           operands[1].data_var != operands[2].data_var)
        << op_name << " requires distinct dst_data, dst_idx, and src storage";
    const size_t attribute_start = has_workspace ? 12 : 4;
    const auto *k_imm = op->args[attribute_start].as<IntImmNode>();
    const auto *descended_imm = op->args[attribute_start + 1].as<IntImmNode>();
    const auto *length_imm = op->args[attribute_start + 2].as<IntImmNode>();
    ICHECK(k_imm && length_imm && k_imm->value > 0 && length_imm->value > 0 &&
           k_imm->value <= length_imm->value)
        << op_name << " requires compile-time integers 0 < K <= length";
    ICHECK(descended_imm && descended_imm->dtype.is_bool())
        << op_name << " descended must be a compile-time boolean";
    auto K_val = k_imm->value;
    auto descended_val = descended_imm->value != 0;
    auto length_val = length_imm->value;

    auto dtype_ = operands[0].dtype;
    ICHECK_EQ(operands[2].dtype, dtype_)
        << op_name << " dst_data and src dtypes must match";
    ICHECK(operands[1].dtype == DataType::Int(32) ||
           (local_rows && operands[1].dtype == DataType::UInt(32)))
        << op_name << " dst_idx dtype must be int32 (or uint32 for local tiles)";
    std::string dtype;
    // tpu_hau_sort_natural_index supports FP32, INT32, and UINT32 only.
    if (dtype_ == DataType::Float(32)) {
      dtype = "DT_FP32";
    } else if (dtype_ == DataType::Int(32)) {
      dtype = "DT_INT32";
    } else if (dtype_ == DataType::UInt(32)) {
      dtype = "DT_UINT32";
    } else {
      ICHECK(false) << op_name << ": unsupported dtype " << dtype_
                    << "; HAU sort only supports fp32/int32/uint32";
    }

    const auto &dst_data_shape = operands[0].shape4;
    const auto &dst_idx_shape = operands[1].shape4;
    const auto &src_shape = operands[2].shape4;
    const std::string &dst_data = tensors[0];
    const std::string &dst_idx = tensors[1];
    const std::string &src = tensors[2];
    auto emit_bm1690e_topk = [&]() {
      const bool rv = target_programming_model_ == "rv";
      ICHECK(!rv || has_workspace) << "RV Top-K requires explicit local workspace";
      if (length_val > 32768) {
        throw tvm::runtime::Error(rv ? "RV Top-K length must not exceed 32768"
                                     : "BM1690E TPU-Kernel Top-K length must not exceed 32768");
      }
      int width = 32;
      while (width < length_val) {
        width *= 2;
      }
      const int rows = local_rows ? src_shape[1] : 1;
      std::vector<std::string> workspace;
      if (has_workspace) {
        std::unordered_set<const VarNode *> storage;
        for (const auto &operand : operands) {
          storage.insert(operand.data_var);
        }
        for (size_t i = 0; i < 8; ++i) {
          auto work = ParseWholeBufferRegion(op->args[4 + i], "Top-K workspace", 3);
          ICHECK(work.is_local && work.rank == 2 &&
                 work.shape4 == std::vector<int>({1, rows, 1, width}))
              << "Top-K workspace has an invalid shape or scope";
          ICHECK_EQ(work.dtype, DataType::UInt(i == 7 ? 16 : 32));
          ICHECK(storage.insert(work.data_var).second)
              << "Top-K workspaces and operands must use distinct storage";
          workspace.push_back(work.descriptor);
        }
      }
      if (rv) {
        EmitRVTopK(dst_data, dst_idx, src, dtype_, local_rows, rows,
                   length_val, K_val, descended_val, workspace);
        return;
      }

      // AddressAssign records the highest occupied byte across all local
      // allocations. Successive groups of rows reuse scratch above that peak.
      int64_t base = 0;
      if (!has_workspace) {
        auto peak = f_attrs.GetAttr<Integer>("tilelang.tpu.lmem.statistics.peak_bytes");
        ICHECK(peak.defined()) << "BM1690E TPU-Kernel Top-K requires assigned LMEM addresses";
        base = tl::tpuv7::AlignUp(peak.value()->value, tl::tpuv7::kTensorAlignBytes);
        const int64_t scratch_bytes = 30LL * width;
        if (base + scratch_bytes > tl::tpuv7::kBankNum * tl::tpuv7::kBankSize) {
          std::ostringstream message;
          message << "BM1690E TPU-Kernel Top-K requires " << scratch_bytes
                  << " scratch bytes per lane above the assigned LMEM peak " << base;
          throw tvm::runtime::Error(message.str());
        }
      }
      uses_bm1690e_topk_ = true;
      PrintIndent();
      stream << "tl_bm1690e_topk(" << dst_data << ", " << dst_idx << ", " << src
             << ", " << (local_rows ? "true" : "false") << ", " << rows << ", "
             << length_val << ", " << K_val << ", " << width << ", "
             << (descended_val ? "true" : "false") << ", " << dtype
             << ", (const local_addr_t[8]){";
      for (int i = 0; i < 8; ++i) {
        if (i) {
          stream << ", ";
        }
        if (has_workspace) {
          stream << workspace[i] << ".addr";
        } else {
          stream << base + i * width * 4;
        }
      }
      stream << "});\n";
    };
    if (local_rows) {
      ICHECK_EQ(dtype_, DataType::Float(32))
          << op_name << " local row-wise selection requires FP32 values";
      ICHECK_EQ(src_shape[3], length_val)
          << op_name << " length must match the local source row width";
      ICHECK_EQ(dst_data_shape[1], src_shape[1])
          << op_name << " local source and output row counts must match";
      ICHECK(dst_data_shape == dst_idx_shape)
          << op_name << " local value and index outputs must have matching shapes";
      ICHECK(dst_data_shape[3] == K_val || dst_data_shape[3] == length_val)
          << op_name << " local output width must equal K or length";
      if (target_programming_model_ == "rv" || target_chip_ == "bm1690e") {
        emit_bm1690e_topk();
        return true;
      }

      const std::string row = name_supply_->FreshName("topk_row");
      const std::string l2_input = name_supply_->FreshName("topk_l2_input");
      const std::string l2_values = name_supply_->FreshName("topk_l2_values");
      const std::string l2_indices = name_supply_->FreshName("topk_l2_indices");
      const std::string input_shape = name_supply_->FreshName("topk_input_shape");
      const std::string output_shape = name_supply_->FreshName("topk_output_shape");
      auto row_addr = [&](const std::string &tensor) {
        const std::string channel =
            "(tpu_npu_index(" + tensor + ".addr) + " + row + ")";
        return "((" + channel + " % NPU_NUM) * LOCAL_MEM_SIZE + (" + tensor +
               ".addr % LOCAL_MEM_SIZE) + (" + channel + " / NPU_NUM) * " +
               tensor + ".stride.c * 4)";
      };
      const int64_t input_bytes = ((length_val * 4 + 63) / 64) * 64;
      const int64_t output_bytes = ((K_val * 4 + 63) / 64) * 64;
      const char *index_dtype = operands[1].dtype == DataType::UInt(32)
                                    ? "DT_UINT32"
                                    : "DT_INT32";
      // HAU uses system memory. Reuse three disjoint L2 rows only after all
      // consumers have completed; source/output rows themselves stay in LMEM.
      PrintIndent();
      stream << "{\n";
      PrintIndent();
      stream << "TPUKERNEL_ASSERT_INFO(" << input_bytes + 2 * output_bytes
             << " <= tpu_l2_sram_size(), "
                "\"TileLang Top-K L2 scratch exceeds capacity\\n\");\n";
      PrintIndent();
      stream << "system_addr_t " << l2_input
             << " = tpu_l2_sram_get_start_addr();\n";
      PrintIndent();
      stream << "system_addr_t " << l2_values << " = " << l2_input << " + "
             << input_bytes << ";\n";
      PrintIndent();
      stream << "system_addr_t " << l2_indices << " = " << l2_values << " + "
             << output_bytes << ";\n";
      PrintIndent();
      stream << "dim4 " << input_shape << " = {1, 1, 1, " << length_val << "};\n";
      PrintIndent();
      stream << "dim4 " << output_shape << " = {1, 1, 1, " << K_val << "};\n";
      PrintIndent();
      stream << "for (int " << row << " = 0; " << row << " < " << src_shape[1]
             << "; ++" << row << ") {\n";
      PrintIndent();
      stream << "  tpu_gdma_cpy_L2S(" << l2_input << ", " << row_addr(src)
             << ", &" << input_shape << ", NULL, &" << src
             << ".stride, DT_FP32);\n";
      PrintIndent();
      stream << "  tpu_poll();\n";
      PrintIndent();
      stream << "  tpu_hau_sort_natural_index(" << l2_values << ", "
             << l2_indices << ", " << l2_input << ", " << length_val << ", " << K_val << ", "
             << (descended_val ? "true" : "false") << ", DT_FP32);\n";
      PrintIndent();
      stream << "  tpu_poll();\n";
      PrintIndent();
      stream << "  tpu_gdma_cpy_S2L(" << row_addr(dst_data)
             << ", " << l2_values << ", &" << output_shape << ", &" << dst_data
             << ".stride, NULL, DT_FP32);\n";
      PrintIndent();
      stream << "  tpu_gdma_cpy_S2L(" << row_addr(dst_idx)
             << ", " << l2_indices << ", &" << output_shape << ", &" << dst_idx
             << ".stride, NULL, " << index_dtype << ");\n";
      PrintIndent();
      stream << "  tpu_poll();\n";
      PrintIndent();
      stream << "}\n";
      PrintIndent();
      stream << "}\n";
      return true;
    }
    auto require_vector_shape = [&](const std::vector<int> &shape,
                                    int64_t expected, const char *operand) {
      ICHECK_EQ(shape.size(), 4U);
      ICHECK_EQ(shape[0], 1) << op_name << " " << operand << " must be rank 1";
      ICHECK_EQ(shape[1], 1) << op_name << " " << operand << " must be rank 1";
      ICHECK_EQ(shape[2], 1) << op_name << " " << operand << " must be rank 1";
      ICHECK_EQ(shape[3], expected)
          << op_name << " " << operand
          << " extent disagrees with its scalar contract";
    };
    require_vector_shape(src_shape, length_val, "src");
    // Sentinel experiments on BM1690 CModel confirm that HAU writes exactly K
    // values and indices.  Keep the output ABI honest instead of requiring an
    // unused, unspecified length-K tail.
    require_vector_shape(dst_data_shape, K_val, "dst_data");
    require_vector_shape(dst_idx_shape, K_val, "dst_idx");
    if (target_programming_model_ == "rv" || target_chip_ == "bm1690e") {
      emit_bm1690e_topk();
      return true;
    }

    // HAU does not inherit DMA completion merely from C call order. The
    // source may have been produced by an earlier global copy in this kernel.
    this->PrintIndent();
    this->stream << "tpu_poll();\n";
    this->PrintIndent();
    this->stream << "tpu_hau_sort_natural_index(" << dst_data << ".addr, "
                 << dst_idx << ".addr, " << src << ".addr, " << length_val
                 << ", " << K_val << ", " << (descended_val ? "true" : "false")
                 << ", " << dtype << ");\n";
    this->PrintIndent();
    this->stream << "tpu_poll();\n";
  } else {
    return false;
  }
  return true;
}

} // namespace codegen
} // namespace tvm
