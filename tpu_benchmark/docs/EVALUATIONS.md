# BM1690E 算子时延

每行是一组输入尺寸、数据类型和算子参数，列出 TileLang-TPU 两种后端在相同输入下的实板用时。[输入配置](../catalog/README.md) · [计时方法](DESIGN.md#计时方法)

测试环境为 PPL SDK 1.7.206-gd6c3deaa-20260730、PCIe Gen5 x8、TPU 主频 1000 MHz。

计时从主机发起调用开始，到主机收到输出为止。

## 矩阵乘法（GEMM）

[输入尺寸和数据类型](../catalog/README.md#gemm)

部分矩阵尺寸测了两种分块。标有“K 分块 256”的配置，每块累加 256 项，其对应的默认配置每块累加 128 项。

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gemm_throughput` | 311.841 | 310.997 |
| `gemm_tail` | 176.053 | 173.695 |
| `gemm_prefill` | 1225.978 | 1229.935 |
| `gemm_trace_m1_n4096_k4096` | 76.600 | 76.467 |
| `gemm_trace_m1_n4096_k4096`（K 分块 256） | 75.409 | 75.006 |
| `gemm_trace_m2_n4096_k4096` | 73.617 | 73.419 |
| `gemm_trace_m7_n4096_k4096` | 74.012 | 74.414 |
| `gemm_trace_m7_n4096_k4096`（K 分块 256） | 72.639 | 73.045 |
| `gemm_trace_m16_n4096_k4096` | 75.434 | 75.461 |
| `gemm_trace_m32_n4096_k4096` | 75.402 | 75.680 |
| `gemm_trace_m32_n4096_k4096`（K 分块 256） | 75.990 | 76.032 |
| `gemm_trace_m64_n4096_k4096` | 76.643 | 76.392 |
| `gemm_trace_m64_n4096_k4096`（K 分块 256） | 75.061 | 74.986 |
| `gemm_trace_m128_n4096_k4096` | 152.457 | 153.191 |
| `gemm_trace_m256_n4096_k4096` | 317.115 | 316.557 |
| `gemm_trace_m1_n4096_k14336` | 198.198 | 202.864 |
| `gemm_trace_m7_n4096_k14336` | 214.419 | 221.785 |
| `gemm_trace_m32_n4096_k14336` | 198.985 | 197.850 |
| `gemm_trace_m64_n4096_k14336` | 409.772 | 418.321 |
| `gemm_trace_m1_n256_k7168` | 55.584 | 55.223 |
| `gemm_trace_m16_n256_k7168` | 55.151 | 54.989 |
| `gemm_trace_m32_n256_k7168` | 55.671 | 55.032 |
| `gemm_trace_m80_n256_k7168` | 57.396 | 57.081 |
| `gemm_trace_m901_n256_k7168` | 123.018 | 122.245 |

## RMSNorm

[输入尺寸和数据类型](../catalog/README.md#rmsnorm)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `rms_capacity_lo` | 56.087 | 55.323 |
| `rms_capacity_hi` | 56.155 | 55.626 |
| `rms_decode_tail` | 55.019 | 54.434 |
| `rms_stream` | 522.562 | 479.387 |
| `rmsnorm_trace_m1_d4096` | 54.031 | 53.889 |
| `rmsnorm_trace_m7_d4096` | 54.504 | 54.214 |
| `rmsnorm_trace_m16_d4096` | 56.217 | 54.504 |
| `rmsnorm_trace_m34_d4096` | 56.787 | 55.363 |
| `rmsnorm_trace_m64_d4096` | 59.699 | 57.469 |
| `rmsnorm_trace_m170_d4096` | 122.169 | 115.645 |
| `rmsnorm_trace_m1_d7168` | 54.520 | 53.813 |
| `rmsnorm_trace_m7_d7168` | 55.937 | 55.464 |
| `rmsnorm_trace_m18_d7168` | 57.737 | 56.081 |
| `rmsnorm_trace_m32_d7168` | 58.852 | 56.354 |
| `rmsnorm_trace_m64_d7168` | 64.183 | 58.671 |
| `rmsnorm_trace_m539_d7168` | 510.697 | 472.391 |

## SwiGLU 前馈网络

[输入尺寸和数据类型](../catalog/README.md#ffn)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `ffn_small` | 228.021 | 227.323 |
| `ffn_prefill` | 3111.501 | 3081.634 |
| `ffn_decode` | 612.409 | 615.753 |
| `ffn_tail` | 296.180 | 294.804 |
| `ffn_tokens_1` | 227.378 | 225.268 |
| `ffn_tokens_32` | 229.333 | 228.602 |
| `ffn_tokens_64` | 294.072 | 291.506 |

## GQA 预填充

[输入尺寸和数据类型](../catalog/README.md#gqa_prefill)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `prefill_square` | 627.539 | 639.887 |
| `prefill_prefix` | 1476.283 | 1454.251 |
| `prefill_tail` | 811.374 | 804.140 |
| `prefill_noncausal` | 429.850 | 430.578 |
| `gqa_trace_single_1` | 166.715 | 165.308 |
| `gqa_trace_single_7` | 169.537 | 167.855 |
| `gqa_trace_single_18` | 172.265 | 173.067 |
| `gqa_trace_single_35` | 232.856 | 233.373 |
| `gqa_trace_single_71` | 293.283 | 291.647 |
| `gqa_heads_kv4` | 381.057 | 384.202 |
| `gqa_heads_kv8` | 392.767 | 394.696 |
| `gqa_heads_kv16` | 387.487 | 394.168 |
| `gqa_heads_kv32` | 399.485 | 391.903 |

## 分页缓存 GQA 解码

[输入尺寸和数据类型](../catalog/README.md#paged_decode)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `decode_short` | 273.539 | 278.400 |
| `decode_ragged` | 791.645 | 789.995 |
| `decode_long` | 416.084 | 411.813 |
| `decode_mixed_batch` | 1482.277 | 1483.742 |
| `decode_p16_l127_scrambled` | 276.561 | 278.508 |
| `decode_p16_l512_ordered` | 277.556 | 281.448 |
| `decode_p16_l512_scrambled` | 280.734 | 282.319 |
| `decode_p16_l2048_scrambled` | 288.689 | 289.398 |
| `decode_p64_l512_ordered` | 280.441 | 283.080 |
| `decode_p64_l512_scrambled` | 275.670 | 276.781 |
| `decode_p64_l2048_scrambled` | 298.793 | 298.550 |
| `decode_trace_batch8_0` | 2062.711 | 2022.663 |
| `decode_trace_batch8_1` | 2028.657 | 2015.537 |
| `decode_trace_batch8_2` | 2083.513 | 2063.114 |

## GDN 状态递推

[输入尺寸和数据类型](../catalog/README.md#gdn)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gdn_prefill` | 9726.599 | 8530.306 |
| `gdn_decode` | 333.043 | 280.189 |
| `gdn_partial_chunk` | 4966.458 | 4395.400 |
| `gdn_wider_state` | 1393.804 | 1216.763 |
| `gdn_trace_decode_b1` | 61.947 | 58.713 |
| `gdn_trace_decode_b4` | 82.080 | 70.489 |
| `gdn_trace_decode_b8` | 161.784 | 138.620 |
| `gdn_trace_decode_b16` | 325.630 | 282.834 |
| `gdn_trace_prefill_t6` | 144.249 | 129.192 |
| `gdn_trace_prefill_t16` | 319.918 | 277.575 |
| `gdn_trace_prefill_t49` | 1152.931 | 1036.023 |
| `gdn_trace_prefill_t134` | 2662.323 | 2362.946 |

## 混合专家（MoE）

[输入尺寸和数据类型](../catalog/README.md#moe)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `moe_balanced` | 323.640 | 316.221 |
| `moe_decode` | 1259.935 | 1254.314 |
| `moe_hot_experts` | 708.233 | 706.044 |
| `moe_full_expert_count` | 5008.921 | 5019.856 |
| `moe_t16_balanced` | 246.273 | 247.030 |
| `moe_t16_hot` | 446.545 | 444.638 |
| `moe_t64_balanced` | 257.424 | 253.233 |
| `moe_t64_hot` | 465.898 | 464.971 |

## W4A16 量化矩阵乘法

[输入尺寸和数据类型](../catalog/README.md#w4a16)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `w4_decode` | 565.793 | 175.197 |
| `w4_prefill` | 565.326 | 174.186 |
| `w4_group_tail` | 160.502 | 72.551 |
| `w4_small_group` | 1209.584 | 568.501 |
| `w4_m1_n1024_k4096_g64` | 160.319 | 71.304 |
| `w4_m1_n1024_k4096_g128` | 157.917 | 71.599 |
| `w4_m16_n1024_k4096_g128` | 156.766 | 71.065 |
| `w4_m64_n1024_k4096_g128` | 307.000 | 86.949 |

## 二维卷积（Conv2D）

[输入尺寸和数据类型](../catalog/README.md#conv2d)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `conv_stem` | 62.009 | 62.469 |
| `conv_residual` | 57.848 | 57.747 |
| `conv_batch` | 73.769 | 74.160 |
| `conv_group_tail` | 121.832 | 121.494 |
| `conv_deepbench_0` | 54.547 | 54.340 |
| `conv_deepbench_1` | 55.412 | 54.529 |
| `conv_deepbench_2` | 59.061 | 58.881 |
| `conv_deepbench_3` | 54.529 | 54.327 |
| `conv_deepbench_4` | 58.611 | 59.074 |

## MLA 解码

[输入尺寸和数据类型](../catalog/README.md#mla_decode)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `mla_short` | 170.658 | 169.062 |
| `mla_ragged` | 500.354 | 499.724 |
| `mla_long` | 355.231 | 347.461 |
| `mla_trace_l8` | 164.400 | 164.966 |
| `mla_trace_l108` | 164.209 | 165.524 |
| `mla_trace_l508` | 166.762 | 165.853 |
| `mla_trace_l1008` | 171.555 | 170.314 |
| `mla_trace_l2708` | 173.973 | 173.830 |

## 压缩缓存稀疏解码（CSA）

[输入尺寸和数据类型](../catalog/README.md#csa_decode)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `csa_full` | 222.455 | 222.524 |
| `csa_reindex` | 222.704 | 222.798 |
| `csa_reuse` | 167.242 | 167.110 |
| `csa_c512_full` | 224.132 | 224.717 |
| `csa_c512_reindex` | 226.551 | 226.998 |
| `csa_c512_reuse` | 167.552 | 168.708 |
| `csa_c4096_full` | 222.065 | 221.875 |
| `csa_c4096_reindex` | 216.550 | 217.631 |
| `csa_c4096_reuse` | 165.490 | 165.211 |

## 分块稀疏注意力（MSA）

[输入尺寸和数据类型](../catalog/README.md#msa_prefill)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `msa_boundary` | 3021.145 | 3024.568 |
| `msa_long` | 6462.148 | 6446.834 |
| `msa_small_blocks` | 6160.265 | 6156.623 |
| `msa_q64_k2048_s64_top8` | 1408.024 | 1406.839 |
| `msa_q64_k2048_s128_top8` | 1454.771 | 1454.737 |
| `msa_q129_k2049_s128_top8` | 2993.152 | 2990.740 |
| `msa_q63_k2048_s128_top16` | 1521.465 | 1525.399 |

## mHC 残差混合

[输入尺寸和数据类型](../catalog/README.md#mhc)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `mhc_decode` | 55.342 | 54.999 |
| `mhc_batch` | 237.575 | 238.943 |
| `mhc_tail` | 805.253 | 809.466 |
| `mhc_t8` | 60.724 | 61.203 |
| `mhc_t32` | 145.711 | 145.761 |
| `mhc_t128` | 442.362 | 481.078 |

## 残差相加与 RMSNorm

[输入尺寸和数据类型](../catalog/README.md#add_rmsnorm)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `add_rmsnorm_trace_m1_d4096` | 54.314 | 54.569 |
| `add_rmsnorm_trace_m7_d4096` | 55.106 | 54.730 |
| `add_rmsnorm_trace_m16_d4096` | 56.644 | 55.052 |
| `add_rmsnorm_trace_m34_d4096` | 58.908 | 55.730 |
| `add_rmsnorm_trace_m64_d4096` | 61.887 | 58.066 |
| `add_rmsnorm_trace_m170_d4096` | 133.018 | 118.947 |
| `add_rmsnorm_trace_m1_d7168` | 54.664 | 54.366 |
| `add_rmsnorm_trace_m7_d7168` | 55.922 | 55.031 |
| `add_rmsnorm_trace_m18_d7168` | 58.802 | 56.526 |
| `add_rmsnorm_trace_m32_d7168` | 62.866 | 57.378 |
| `add_rmsnorm_trace_m64_d7168` | 71.395 | 60.652 |
| `add_rmsnorm_trace_m539_d7168` | 556.282 | 484.832 |

## 按索引取行

[输入尺寸和数据类型](../catalog/README.md#row_gather)

| 配置名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gather_m128_d128_ordered` | 55.120 | 54.741 |
| `gather_m128_d128_scrambled` | 55.496 | 54.912 |
| `gather_m128_d128_hot` | 55.558 | 55.120 |
| `gather_m2048_d128_ordered` | 55.058 | 54.806 |
| `gather_m2048_d128_scrambled` | 55.234 | 54.961 |
| `gather_m2048_d128_hot` | 55.613 | 55.742 |
| `gather_m128_d1024_ordered` | 60.203 | 60.232 |
| `gather_m128_d1024_scrambled` | 60.946 | 61.038 |
| `gather_m128_d1024_hot` | 61.105 | 61.215 |
| `gather_m2048_d1024_ordered` | 62.961 | 62.883 |
| `gather_m2048_d1024_scrambled` | 62.195 | 62.534 |
| `gather_m2048_d1024_hot` | 63.064 | 63.074 |
