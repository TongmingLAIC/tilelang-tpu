# TPU Operator-to-Instruction Mapping

This document defines the public `T.ppl_*` operation contract for the
TPU-Kernel and RV Tensor programming models. The support entries below are
based on numerical CModel validation on BM1690 and BM1690E, followed by
BM1690E PCIe validation where that programming model is available. The new
RV DQ2 software fallback has a separate CModel-only validation boundary;
it has not been accepted on PCIe.

The floating-point names used here are E4M3 (`e4m3_float8`), E5M2
(`e5m2_float8`), FP16 (`float16`), BF16 (`bfloat16`), and FP32 (`float32`).

## Data movement and initialization

| TileLang op | TPU-Kernel instruction | RV Tensor instruction | Supported dtypes |
| --- | --- | --- | --- |
| `ppl_copy` | `tpu_gdma_cpy_S2L`, `tpu_gdma_cpy_L2S`, `tpu_gdma_cpy_S2S`, or `tpu_bdc_cpy` | `rvt_dma_ld`, `rvt_dma_st`, or `rvt_dma_cp` | Same-dtype E4M3, E5M2, FP16, BF16, FP32, INT8/16/32, and UINT8/16/32 |
| `ppl_copy` with local float conversion | `tpu_bdc_cast` | `rvt_cvt_f2f` | Pairwise FP16/BF16/FP32; E4M3 or E5M2 to/from FP16, BF16, or FP32 |
| `ppl_copy` with FP32 matrix layout | `tpu_gdma_matrix_S2L` or `tpu_gdma_matrix_L2S` | Matrix descriptors plus `rvt_dma_ld` or `rvt_dma_st` | FP32 |
| `ppl_fill` | `tpu_bdc_set_C` | `rvt_cr` plus `rvt_cp` | E4M3, E5M2, FP16, BF16, FP32 |

Copy conversion is local-to-local only. Global DMA preserves dtype. A direct
E4M3-to-E5M2 conversion is not part of the public contract. FP32
`local.matrix` transfers must cover a complete rank-2 matrix, have a width
divisible by 16, and cross the global/local boundary.

## Elementwise and scalar arithmetic

All operands and outputs use the same dtype. Binary operations accept equal
rank-2 shapes and the portable RHS broadcast form `(M, 1)` to `(M, W)`.

| TileLang op | TPU-Kernel instruction | RV Tensor instruction | TPU-Kernel dtypes | RV Tensor dtypes |
| --- | --- | --- | --- | --- |
| `ppl_add` | `tpu_bdc_fp_add` | `rvt_fadd` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |
| `ppl_subtract` | `tpu_bdc_fp_sub` | `rvt_fsub` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |
| `ppl_mul` | `tpu_bdc_fp_mul` | `rvt_fmul` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |
| `ppl_div` | `tpu_bdc_fp_div` | `rvt_fdiv` | FP16, BF16, FP32 | FP16, BF16, FP32 |
| `ppl_max` | `tpu_bdc_max` | `rvt_fmax` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |
| `ppl_add_C` | `tpu_bdc_fp_add_C` | Constant register plus `rvt_fadd` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |
| `ppl_mul_C` | `tpu_bdc_fp_mul_C` | Constant register plus `rvt_fmul` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |

FP8 division is deliberately rejected. Direct instruction probes either fail
or return incorrect values, so FP8 programs must convert to FP16, BF16, or
FP32 before division and convert back afterward.

## Packed four-bit dequantization

| TileLang op | TPU-Kernel mapping | RV Tensor mapping | Contract |
| --- | --- | --- | --- |
| `ppl_dq2` | `tpu_bdc_f16_group_dequant` (BM1690E hardware unvalidated) | `rvt_cp`/`rvt_cvt_i2i`, `rvt_lshr`, `rvt_and`, `rvt_cvt_i2f`, `rvt_cvt_f2f`, `rvt_fsub`, `rvt_fmul` | FP16/BF16 output; UINT8/16/32 packed input on RV, UINT8 only on TPU-Kernel; UINT32 FP16 offset/scale pairs |

RV computes `(float32(q) - offset) * scale` and converts once to the output
storage dtype. Codes are unsigned and packed least-significant nibble first.
The right shift uses S8 negative shifts and round-to-zero (mode 2), then
restores nearest-even (mode 0) for floating-point operations. No `rvt_dq2`
instruction is emitted. All tensors are distinct rank-2 local tiles; K must
be divisible by codes-per-word and positive group size. Explicit FP32 `(N,16)`
scratch participates in allocation and effect analysis. RV group boundaries
need not align to packed words. TPU-Kernel retains groups 32/64/128/256.

See [the W4A16 implementation and validation boundary](LLAMA_OPERATOR_DEMO.md).
The RV demo uses UINT32 packing; this does not establish board safety or
resolve the reported UINT8 global-I/O hangs.

## Matrix multiplication

`ppl_gemm` requires matching A/B dtypes and an explicit `accumulate` value.

| A/B dtype | C dtype | Form | TPU-Kernel | RV Tensor |
| --- | --- | --- | --- | --- |
| FP32 | FP32 | NN overwrite/accumulate | `tpu_bdc_fp32_mm` | `rvt_fmm_nn` / `rvt_fmma_nn` |
| FP32 | FP32 | TN overwrite/accumulate | `tpu_bdc_fp32_mm_L_trans` | `rvt_fmm_tn` / `rvt_fmma_tn` |
| FP16 or BF16 | Same dtype or FP32 | NN overwrite | `tpu_bdc_fp_mm` | `rvt_fmm2_nn` |
| FP16 or BF16 | FP32 | NN accumulate | `tpu_bdc_fp_mm` with `result_add` | `rvt_fmm2a_nn` |
| FP16 or BF16 | Same dtype or FP32 | NT overwrite | `tpu_bdc_fp_mm_R_trans` | `rvt_fmm2_nt` |
| FP16 or BF16 | FP32 | NT accumulate | Unsupported | `rvt_fmm2a_nt` |
| E4M3 or E5M2 | FP32 | NN overwrite/accumulate | `tpu_bdc_fp8_mm` | `rvt_fmm2_nn` / `rvt_fmm2a_nn` |
| E4M3 or E5M2 | FP32 | NT overwrite/accumulate | `tpu_bdc_fp8_mm_R_trans` | `rvt_fmm2_nt` / `rvt_fmm2a_nt` |

FP32 operands use `local.matrix`; lower-precision operands use the regular
local layout. FP32 right transpose and lower-precision left transpose are not
exposed by the corresponding instruction families. TPU-Kernel's FP16/BF16
right-transpose instruction has no accumulation flag, so that single form is
rejected instead of silently overwriting C. Native FP32 input and output are
supported directly; no automatic down-conversion is required.

## Extended math and reductions

| TileLang op | TPU-Kernel mapping | RV Tensor mapping | TPU-Kernel dtypes | RV Tensor dtypes |
| --- | --- | --- | --- | --- |
| `ppl_exp` | Coefficient load plus `tpu_bdc_fp_exp` | Range reduction and polynomial composed from RV arithmetic/conversion instructions | FP16, BF16, FP32 | FP32 |
| `ppl_rsqrt` | `tpu_bdc_fp_rsqrt` | `rvt_sfu_rsqrt` | FP16, BF16, FP32 | FP16, BF16, FP32 |
| `ppl_reduce_sum` | Zero padding plus staged `tpu_bdc_fp_avg_pool2d` | FP32: one `rvt_pool_favg`; FP16/BF16: accumulate in 16 FP32 lanes, then pool once | FP16, BF16, FP32 | FP16, BF16, FP32 |
| `ppl_reduce_max` | Negative-maximum padding plus staged `tpu_bdc_fp_max_pool2d` | `rvt_pool_fmax` | E4M3, E5M2, FP16, BF16, FP32 | E4M3, E5M2, FP16, BF16, FP32 |

Both reductions currently accept rank-2 input and output and reduce only
`dim=1`. RV uses one `1 x width` pooling window for FP32. FP16/BF16 convert
each 16-element input block to FP32, add it into sixteen FP32 lanes, and pool
those lanes once before converting to the output dtype. This avoids precision
loss from pooling a wide input in the storage dtype. The final conversion
preserves NaN and infinity, including overflow to infinity. The RV ISA requires
FP8 storage to use FP16, BF16, or FP32 computation descriptors for this
instruction. The current SDK cannot execute that descriptor combination
reliably: direct CModel probes either fail or produce invalid values, and the
FP8-computation form produced zeros on hardware. FP8 sum is therefore rejected
on both backends. The demo kernels already convert FP8 normalization
intermediates to FP32 before reduction.
FP8 exp and FP8 rsqrt are also rejected because direct CModel probes do not
produce a valid result.
Max reduction does not guarantee NaN propagation on either backend; results
for rows containing NaNs are unspecified.

## Row lookup and sorting

| TileLang op | TPU-Kernel mapping | RV Tensor mapping | Supported dtypes |
| --- | --- | --- | --- |
| `ppl_embedding` | `tpu_gdma_h_gather_S2S` | `rvt_dma_hgather` | E4M3, E5M2, FP16, BF16, FP32 payload; UINT32 index |
| `ppl_gather` | `tpu_gdma_h_gather_S2S` | `rvt_dma_hgather` | E4M3, E5M2, FP16, BF16, FP32 or UINT32 payload, UINT32 indices |
| `ppl_scatter_add` | Gather, add and write back one row at a time | `rvt_dma_fhscatter` | FP16, BF16 or FP32 payload, INT32 or UINT32 indices |
| `ppl_topk` | `tpu_hau_sort_natural_index` on BM1690 | Stable comparison-exchange sort on BM1690E | FP32, INT32 or UINT32 global values with INT32 indices. FP32 local values with INT32 or UINT32 indices |

On BM1690E, the current runtime rejects the sorting interface used by
TPU-Kernel. For RV Tensor, allocate the local scratch buffers documented in
[`ppl_topk`](../tilelang/language/customize.py) and pass them as `workspace`.
The supported candidate length depends on how much local memory is available
for those buffers.

## Llama operator composition

The examples intentionally express model operators using the independent
primitives above:

| Demo operator | Primitive composition |
| --- | --- |
| RMSNorm | copy/cast, multiply, reduce-sum, scalar multiply/add, rsqrt, multiply |
| RoPE | copy/cast, multiply, subtract, add |
| SwiGLU | scalar multiply, exp, fill, add, divide, multiply |
| FlashAttention | GEMM, scalar multiply, add/subtract/max, exp, reduce-max/sum, divide, copy/cast |

There is no public fused `ppl_sigmoid` or `ppl_rope_add` operation. This keeps
the frontend semantics independent of one backend's composite implementation
and makes each instruction mapping independently testable.
