# BM1690E 算子测试结果

161 个用例均已用 TPU-Kernel 和 RV 在板卡上测量。

161/161 个用例在两种后端都通过了 CModel 模拟器的正确性检查。

板卡测试日期为 2026-11-23、2026-11-24，共记录 4,648 次有效计时。
测试环境为 PPL 1.7.206-gd6c3deaa-20260730、Gen5 x8、1000 MHz。

电脑上的输入已准备好，从调用算子计到取回结果。用时包含板卡程序的加载和卸载、数据传输及电脑端处理。每份输入先预热 2 次，再记录 7 次用时。

两列使用相同的输入。两边同批测完时，表中采用双方都有结果的批次。[计时方法](docs/DESIGN.md#计时方法) · [用例目录](catalog/README.md)

GEMM 有 4 个用例各列出默认分块和“K 分块 256”两行。后者沿累加维度每块处理 256 个元素。

## GEMM

[输入尺寸和数据类型](catalog/README.md#gemm)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gemm_throughput` | 306.124 | 305.153 |
| `gemm_tail` | 161.726 | 162.530 |
| `gemm_prefill` | 1258.082 | 1262.835 |
| `gemm_trace_m1_n4096_k4096` | 72.807 | 72.854 |
| `gemm_trace_m1_n4096_k4096`（K 分块 256） | 72.103 | 72.020 |
| `gemm_trace_m2_n4096_k4096` | 72.635 | 72.381 |
| `gemm_trace_m7_n4096_k4096` | 72.526 | 72.403 |
| `gemm_trace_m7_n4096_k4096`（K 分块 256） | 71.929 | 72.016 |
| `gemm_trace_m16_n4096_k4096` | 73.846 | 73.774 |
| `gemm_trace_m32_n4096_k4096` | 72.991 | 73.170 |
| `gemm_trace_m32_n4096_k4096`（K 分块 256） | 72.413 | 72.154 |
| `gemm_trace_m64_n4096_k4096` | 74.701 | 75.077 |
| `gemm_trace_m64_n4096_k4096`（K 分块 256） | 73.428 | 73.608 |
| `gemm_trace_m128_n4096_k4096` | 152.490 | 152.935 |
| `gemm_trace_m256_n4096_k4096` | 316.567 | 316.116 |
| `gemm_trace_m1_n4096_k14336` | 199.731 | 199.748 |
| `gemm_trace_m7_n4096_k14336` | 207.610 | 200.804 |
| `gemm_trace_m32_n4096_k14336` | 199.506 | 201.939 |
| `gemm_trace_m64_n4096_k14336` | 392.611 | 395.822 |
| `gemm_trace_m1_n256_k7168` | 55.278 | 55.289 |
| `gemm_trace_m16_n256_k7168` | 55.267 | 55.181 |
| `gemm_trace_m32_n256_k7168` | 54.151 | 54.394 |
| `gemm_trace_m80_n256_k7168` | 55.982 | 55.009 |
| `gemm_trace_m901_n256_k7168` | 122.891 | 121.719 |

## RMSNorm

[输入尺寸和数据类型](catalog/README.md#rmsnorm)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `rms_capacity_lo` | 55.464 | 54.535 |
| `rms_capacity_hi` | 56.539 | 55.820 |
| `rms_decode_tail` | 53.825 | 53.732 |
| `rms_stream` | 507.181 | 469.229 |
| `rmsnorm_trace_m1_d4096` | 54.611 | 54.914 |
| `rmsnorm_trace_m7_d4096` | 54.101 | 54.359 |
| `rmsnorm_trace_m16_d4096` | 55.111 | 54.454 |
| `rmsnorm_trace_m34_d4096` | 56.642 | 54.876 |
| `rmsnorm_trace_m64_d4096` | 59.393 | 56.981 |
| `rmsnorm_trace_m170_d4096` | 122.646 | 115.288 |
| `rmsnorm_trace_m1_d7168` | 54.730 | 55.057 |
| `rmsnorm_trace_m7_d7168` | 55.349 | 55.080 |
| `rmsnorm_trace_m18_d7168` | 56.730 | 55.159 |
| `rmsnorm_trace_m32_d7168` | 58.001 | 55.354 |
| `rmsnorm_trace_m64_d7168` | 62.463 | 57.076 |
| `rmsnorm_trace_m539_d7168` | 501.996 | 465.504 |

## SwiGLU FFN

[输入尺寸和数据类型](catalog/README.md#ffn)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `ffn_small` | 232.367 | 231.066 |
| `ffn_prefill` | 3050.669 | 3049.076 |
| `ffn_decode` | 634.802 | 636.156 |
| `ffn_tail` | 293.315 | 293.118 |
| `ffn_tokens_1` | 223.220 | 223.660 |
| `ffn_tokens_32` | 233.017 | 229.674 |
| `ffn_tokens_64` | 294.961 | 292.656 |

## GQA prefill

[输入尺寸和数据类型](catalog/README.md#gqa_prefill)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `prefill_square` | 634.501 | 634.133 |
| `prefill_prefix` | 1511.443 | 1486.744 |
| `prefill_tail` | 821.396 | 812.990 |
| `prefill_noncausal` | 429.983 | 429.046 |
| `gqa_trace_single_1` | 164.609 | 163.471 |
| `gqa_trace_single_7` | 171.648 | 170.280 |
| `gqa_trace_single_18` | 171.789 | 172.419 |
| `gqa_trace_single_35` | 228.485 | 230.046 |
| `gqa_trace_single_71` | 298.119 | 294.168 |
| `gqa_heads_kv4` | 388.956 | 390.358 |
| `gqa_heads_kv8` | 381.829 | 384.749 |
| `gqa_heads_kv16` | 393.819 | 389.175 |
| `gqa_heads_kv32` | 387.566 | 392.591 |

## Paged GQA decode

[输入尺寸和数据类型](catalog/README.md#paged_decode)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `decode_short` | 282.063 | 283.738 |
| `decode_ragged` | 787.740 | 789.624 |
| `decode_long` | 427.146 | 431.222 |
| `decode_mixed_batch` | 1485.502 | 1486.364 |
| `decode_p16_l127_scrambled` | 280.873 | 281.571 |
| `decode_p16_l512_ordered` | 281.314 | 282.639 |
| `decode_p16_l512_scrambled` | 281.349 | 283.437 |
| `decode_p16_l2048_scrambled` | 295.291 | 296.680 |
| `decode_p64_l512_ordered` | 277.206 | 280.428 |
| `decode_p64_l512_scrambled` | 277.243 | 279.325 |
| `decode_p64_l2048_scrambled` | 291.479 | 292.079 |
| `decode_trace_batch8_0` | 2251.359 | 2206.806 |
| `decode_trace_batch8_1` | 2061.640 | 2072.884 |
| `decode_trace_batch8_2` | 2098.805 | 2109.242 |

## GDN

[输入尺寸和数据类型](catalog/README.md#gdn)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gdn_prefill` | 9839.047 | 8621.071 |
| `gdn_decode` | 327.948 | 281.469 |
| `gdn_partial_chunk` | 4957.306 | 4363.453 |
| `gdn_wider_state` | 1412.117 | 1204.716 |
| `gdn_trace_decode_b1` | 60.955 | 57.807 |
| `gdn_trace_decode_b4` | 80.722 | 68.872 |
| `gdn_trace_decode_b8` | 167.590 | 139.320 |
| `gdn_trace_decode_b16` | 326.007 | 280.133 |
| `gdn_trace_prefill_t6` | 143.384 | 128.169 |
| `gdn_trace_prefill_t16` | 321.500 | 278.488 |
| `gdn_trace_prefill_t49` | 1185.488 | 1049.778 |
| `gdn_trace_prefill_t134` | 2661.287 | 2355.181 |

## MoE

[输入尺寸和数据类型](catalog/README.md#moe)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `moe_balanced` | 317.819 | 314.787 |
| `moe_decode` | 1228.883 | 1220.761 |
| `moe_hot_experts` | 706.892 | 707.587 |
| `moe_full_expert_count` | 4898.569 | 4883.530 |
| `moe_t16_balanced` | 247.020 | 246.511 |
| `moe_t16_hot` | 442.903 | 442.304 |
| `moe_t64_balanced` | 251.123 | 250.222 |
| `moe_t64_hot` | 463.436 | 459.584 |

## W4A16

[输入尺寸和数据类型](catalog/README.md#w4a16)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `w4_decode` | 591.240 | 175.968 |
| `w4_prefill` | 566.375 | 174.156 |
| `w4_group_tail` | 162.681 | 70.615 |
| `w4_small_group` | 1171.458 | 567.381 |
| `w4_m1_n1024_k4096_g64` | 158.195 | 71.288 |
| `w4_m1_n1024_k4096_g128` | 151.458 | 69.979 |
| `w4_m16_n1024_k4096_g128` | 158.530 | 69.481 |
| `w4_m64_n1024_k4096_g128` | 303.429 | 86.254 |

## Conv2D

[输入尺寸和数据类型](catalog/README.md#conv2d)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `conv_stem` | 60.788 | 60.089 |
| `conv_residual` | 57.563 | 57.618 |
| `conv_batch` | 74.041 | 73.363 |
| `conv_group_tail` | 117.791 | 116.723 |
| `conv_deepbench_0` | 55.945 | 55.769 |
| `conv_deepbench_1` | 53.788 | 53.557 |
| `conv_deepbench_2` | 55.982 | 55.709 |
| `conv_deepbench_3` | 54.056 | 55.215 |
| `conv_deepbench_4` | 57.074 | 57.160 |

## MLA decode

[输入尺寸和数据类型](catalog/README.md#mla_decode)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `mla_short` | 164.080 | 164.547 |
| `mla_ragged` | 512.199 | 512.532 |
| `mla_long` | 342.835 | 340.807 |
| `mla_trace_l8` | 163.998 | 161.540 |
| `mla_trace_l108` | 163.475 | 165.803 |
| `mla_trace_l508` | 164.799 | 166.085 |
| `mla_trace_l1008` | 170.177 | 169.788 |
| `mla_trace_l2708` | 171.265 | 171.249 |

## CSA-style decode

[输入尺寸和数据类型](catalog/README.md#csa_decode)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `csa_full` | 220.322 | 221.368 |
| `csa_reindex` | 224.279 | 223.356 |
| `csa_reuse` | 162.703 | 162.851 |
| `csa_c512_full` | 216.960 | 217.112 |
| `csa_c512_reindex` | 221.151 | 227.521 |
| `csa_c512_reuse` | 164.694 | 162.898 |
| `csa_c4096_full` | 221.501 | 220.012 |
| `csa_c4096_reindex` | 216.971 | 215.733 |
| `csa_c4096_reuse` | 162.314 | 161.840 |

## MSA-style prefill

[输入尺寸和数据类型](catalog/README.md#msa_prefill)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `msa_boundary` | 2913.117 | 2924.612 |
| `msa_long` | 6212.085 | 6228.289 |
| `msa_small_blocks` | 6153.492 | 6137.328 |
| `msa_q64_k2048_s64_top8` | 1391.932 | 1387.486 |
| `msa_q64_k2048_s128_top8` | 1455.834 | 1454.311 |
| `msa_q129_k2049_s128_top8` | 2953.234 | 3004.747 |
| `msa_q63_k2048_s128_top16` | 1526.177 | 1524.444 |

## mHC mixing

[输入尺寸和数据类型](catalog/README.md#mhc)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `mhc_decode` | 55.454 | 55.194 |
| `mhc_batch` | 234.129 | 233.140 |
| `mhc_tail` | 866.838 | 866.095 |
| `mhc_t8` | 60.609 | 60.563 |
| `mhc_t32` | 140.316 | 139.816 |
| `mhc_t128` | 455.398 | 455.174 |

## Add + RMSNorm

[输入尺寸和数据类型](catalog/README.md#add_rmsnorm)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `add_rmsnorm_trace_m1_d4096` | 54.821 | 54.600 |
| `add_rmsnorm_trace_m7_d4096` | 55.601 | 54.724 |
| `add_rmsnorm_trace_m16_d4096` | 55.753 | 55.219 |
| `add_rmsnorm_trace_m34_d4096` | 58.081 | 55.893 |
| `add_rmsnorm_trace_m64_d4096` | 62.851 | 57.830 |
| `add_rmsnorm_trace_m170_d4096` | 126.043 | 115.659 |
| `add_rmsnorm_trace_m1_d7168` | 53.594 | 53.516 |
| `add_rmsnorm_trace_m7_d7168` | 55.328 | 54.293 |
| `add_rmsnorm_trace_m18_d7168` | 57.027 | 55.040 |
| `add_rmsnorm_trace_m32_d7168` | 60.457 | 57.768 |
| `add_rmsnorm_trace_m64_d7168` | 66.106 | 59.343 |
| `add_rmsnorm_trace_m539_d7168` | 548.270 | 485.578 |

## Row gather

[输入尺寸和数据类型](catalog/README.md#row_gather)

| 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | ---: | ---: |
| `gather_m128_d128_ordered` | 53.221 | 53.181 |
| `gather_m128_d128_scrambled` | 53.396 | 53.727 |
| `gather_m128_d128_hot` | 54.136 | 54.168 |
| `gather_m2048_d128_ordered` | 53.900 | 54.029 |
| `gather_m2048_d128_scrambled` | 54.404 | 54.621 |
| `gather_m2048_d128_hot` | 53.643 | 54.011 |
| `gather_m128_d1024_ordered` | 60.072 | 60.276 |
| `gather_m128_d1024_scrambled` | 60.669 | 60.329 |
| `gather_m128_d1024_hot` | 60.325 | 60.513 |
| `gather_m2048_d1024_ordered` | 62.016 | 62.305 |
| `gather_m2048_d1024_scrambled` | 60.118 | 61.084 |
| `gather_m2048_d1024_hot` | 61.775 | 62.531 |
