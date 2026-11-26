# BM1690E 算子测试结果

161 个用例均已用 TPU-Kernel 和 RV 在板卡上测量。

161/161 个用例在两种后端都通过了 CModel 模拟器的正确性检查。

测试环境为 PPL 1.7.206-gd6c3deaa-20260730、Gen5 x8、1000 MHz。

MSA 式 prefill 和 mHC 混合采用 `713e1519` 的补测结果。其余用例的测量版本为 `d347caeb`。

电脑上的输入已准备好，从调用算子计到取回结果。用时包含板卡程序的加载和卸载、数据传输及电脑端处理。每份输入先预热 5 次，再测 15 次并取中位数。

两个后端测同样的两份输入，每批把两份输入的用时取平均。表中采用两边都完成的批次。[计时方法](docs/DESIGN.md#计时方法) · [用例目录](catalog/README.md)

GEMM 有 4 个用例各列出默认分块和“K 分块 256”两行。后者沿累加维度每块处理 256 个元素。

## GEMM

[输入尺寸和数据类型](catalog/README.md#gemm)

| 用例名                                       | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------------------------------------- | -----------------: | ---------: |
| `gemm_throughput`                          |            311.841 |    310.997 |
| `gemm_tail`                                |            176.053 |    173.695 |
| `gemm_prefill`                             |           1225.978 |   1229.935 |
| `gemm_trace_m1_n4096_k4096`                |             76.600 |     76.467 |
| `gemm_trace_m1_n4096_k4096`（K 分块 256）  |             75.409 |     75.006 |
| `gemm_trace_m2_n4096_k4096`                |             73.617 |     73.419 |
| `gemm_trace_m7_n4096_k4096`                |             74.012 |     74.414 |
| `gemm_trace_m7_n4096_k4096`（K 分块 256）  |             72.639 |     73.045 |
| `gemm_trace_m16_n4096_k4096`               |             75.434 |     75.461 |
| `gemm_trace_m32_n4096_k4096`               |             75.402 |     75.680 |
| `gemm_trace_m32_n4096_k4096`（K 分块 256） |             75.990 |     76.032 |
| `gemm_trace_m64_n4096_k4096`               |             76.643 |     76.392 |
| `gemm_trace_m64_n4096_k4096`（K 分块 256） |             75.061 |     74.986 |
| `gemm_trace_m128_n4096_k4096`              |            152.457 |    153.191 |
| `gemm_trace_m256_n4096_k4096`              |            317.115 |    316.557 |
| `gemm_trace_m1_n4096_k14336`               |            198.198 |    202.864 |
| `gemm_trace_m7_n4096_k14336`               |            214.419 |    221.785 |
| `gemm_trace_m32_n4096_k14336`              |            198.985 |    197.850 |
| `gemm_trace_m64_n4096_k14336`              |            409.772 |    418.321 |
| `gemm_trace_m1_n256_k7168`                 |             55.584 |     55.223 |
| `gemm_trace_m16_n256_k7168`                |             55.151 |     54.989 |
| `gemm_trace_m32_n256_k7168`                |             55.671 |     55.032 |
| `gemm_trace_m80_n256_k7168`                |             57.396 |     57.081 |
| `gemm_trace_m901_n256_k7168`               |            123.018 |    122.245 |

## RMSNorm

[输入尺寸和数据类型](catalog/README.md#rmsnorm)

| 用例名                       | TPU-Kernel（毫秒） | RV（毫秒） |
| ---------------------------- | -----------------: | ---------: |
| `rms_capacity_lo`          |             56.875 |     55.815 |
| `rms_capacity_hi`          |             56.614 |     55.822 |
| `rms_decode_tail`          |             55.523 |     55.590 |
| `rms_stream`               |            508.115 |    469.200 |
| `rmsnorm_trace_m1_d4096`   |             54.666 |     54.608 |
| `rmsnorm_trace_m7_d4096`   |             54.981 |     54.677 |
| `rmsnorm_trace_m16_d4096`  |             55.194 |     54.404 |
| `rmsnorm_trace_m34_d4096`  |             57.211 |     56.329 |
| `rmsnorm_trace_m64_d4096`  |             58.897 |     56.823 |
| `rmsnorm_trace_m170_d4096` |            120.869 |    113.951 |
| `rmsnorm_trace_m1_d7168`   |             55.014 |     54.614 |
| `rmsnorm_trace_m7_d7168`   |             54.226 |     54.341 |
| `rmsnorm_trace_m18_d7168`  |             57.535 |     56.028 |
| `rmsnorm_trace_m32_d7168`  |             58.316 |     56.022 |
| `rmsnorm_trace_m64_d7168`  |             64.083 |     59.280 |
| `rmsnorm_trace_m539_d7168` |            507.723 |    471.980 |

## SwiGLU FFN

[输入尺寸和数据类型](catalog/README.md#ffn)

| 用例名            | TPU-Kernel（毫秒） | RV（毫秒） |
| ----------------- | -----------------: | ---------: |
| `ffn_small`     |            228.021 |    227.323 |
| `ffn_prefill`   |           3111.501 |   3081.634 |
| `ffn_decode`    |            612.409 |    615.753 |
| `ffn_tail`      |            296.180 |    294.804 |
| `ffn_tokens_1`  |            227.378 |    225.268 |
| `ffn_tokens_32` |            229.333 |    228.602 |
| `ffn_tokens_64` |            294.072 |    291.506 |

## GQA prefill

[输入尺寸和数据类型](catalog/README.md#gqa_prefill)

| 用例名                  | TPU-Kernel（毫秒） | RV（毫秒） |
| ----------------------- | -----------------: | ---------: |
| `prefill_square`      |            627.539 |    639.887 |
| `prefill_prefix`      |           1476.283 |   1454.251 |
| `prefill_tail`        |            811.374 |    804.140 |
| `prefill_noncausal`   |            429.850 |    430.578 |
| `gqa_trace_single_1`  |            166.715 |    165.308 |
| `gqa_trace_single_7`  |            169.537 |    167.855 |
| `gqa_trace_single_18` |            172.265 |    173.067 |
| `gqa_trace_single_35` |            232.856 |    233.373 |
| `gqa_trace_single_71` |            293.283 |    291.647 |
| `gqa_heads_kv4`       |            381.057 |    384.202 |
| `gqa_heads_kv8`       |            392.767 |    394.696 |
| `gqa_heads_kv16`      |            387.487 |    394.168 |
| `gqa_heads_kv32`      |            399.485 |    391.903 |

## Paged GQA decode

[输入尺寸和数据类型](catalog/README.md#paged_decode)

| 用例名                         | TPU-Kernel（毫秒） | RV（毫秒） |
| ------------------------------ | -----------------: | ---------: |
| `decode_short`               |            273.539 |    278.400 |
| `decode_ragged`              |            791.645 |    789.995 |
| `decode_long`                |            416.084 |    411.813 |
| `decode_mixed_batch`         |           1482.277 |   1483.742 |
| `decode_p16_l127_scrambled`  |            276.561 |    278.508 |
| `decode_p16_l512_ordered`    |            277.556 |    281.448 |
| `decode_p16_l512_scrambled`  |            280.734 |    282.319 |
| `decode_p16_l2048_scrambled` |            288.689 |    289.398 |
| `decode_p64_l512_ordered`    |            280.441 |    283.080 |
| `decode_p64_l512_scrambled`  |            275.670 |    276.781 |
| `decode_p64_l2048_scrambled` |            298.793 |    298.550 |
| `decode_trace_batch8_0`      |           2062.711 |   2022.663 |
| `decode_trace_batch8_1`      |           2028.657 |   2015.537 |
| `decode_trace_batch8_2`      |           2083.513 |   2063.114 |

## GDN

[输入尺寸和数据类型](catalog/README.md#gdn)

| 用例名                     | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------------------- | -----------------: | ---------: |
| `gdn_prefill`            |           9726.599 |   8530.306 |
| `gdn_decode`             |            333.043 |    280.189 |
| `gdn_partial_chunk`      |           4966.458 |   4395.400 |
| `gdn_wider_state`        |           1393.804 |   1216.763 |
| `gdn_trace_decode_b1`    |             61.947 |     58.713 |
| `gdn_trace_decode_b4`    |             82.080 |     70.489 |
| `gdn_trace_decode_b8`    |            161.784 |    138.620 |
| `gdn_trace_decode_b16`   |            325.630 |    282.834 |
| `gdn_trace_prefill_t6`   |            144.249 |    129.192 |
| `gdn_trace_prefill_t16`  |            319.918 |    277.575 |
| `gdn_trace_prefill_t49`  |           1152.931 |   1036.023 |
| `gdn_trace_prefill_t134` |           2662.323 |   2362.946 |

## MoE

[输入尺寸和数据类型](catalog/README.md#moe)

| 用例名                    | TPU-Kernel（毫秒） | RV（毫秒） |
| ------------------------- | -----------------: | ---------: |
| `moe_balanced`          |            323.640 |    316.221 |
| `moe_decode`            |           1259.935 |   1254.314 |
| `moe_hot_experts`       |            708.233 |    706.044 |
| `moe_full_expert_count` |           5008.921 |   5019.856 |
| `moe_t16_balanced`      |            246.273 |    247.030 |
| `moe_t16_hot`           |            446.545 |    444.638 |
| `moe_t64_balanced`      |            257.424 |    253.233 |
| `moe_t64_hot`           |            465.898 |    464.971 |

## W4A16

[输入尺寸和数据类型](catalog/README.md#w4a16)

| 用例名                      | TPU-Kernel（毫秒） | RV（毫秒） |
| --------------------------- | -----------------: | ---------: |
| `w4_decode`               |            565.793 |    175.197 |
| `w4_prefill`              |            565.326 |    174.186 |
| `w4_group_tail`           |            160.502 |     72.551 |
| `w4_small_group`          |           1209.584 |    568.501 |
| `w4_m1_n1024_k4096_g64`   |            160.319 |     71.304 |
| `w4_m1_n1024_k4096_g128`  |            157.917 |     71.599 |
| `w4_m16_n1024_k4096_g128` |            156.766 |     71.065 |
| `w4_m64_n1024_k4096_g128` |            307.000 |     86.949 |

## Conv2D

[输入尺寸和数据类型](catalog/README.md#conv2d)

| 用例名               | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------------- | -----------------: | ---------: |
| `conv_stem`        |             62.009 |     62.469 |
| `conv_residual`    |             57.848 |     57.747 |
| `conv_batch`       |             73.769 |     74.160 |
| `conv_group_tail`  |            121.832 |    121.494 |
| `conv_deepbench_0` |             54.547 |     54.340 |
| `conv_deepbench_1` |             55.412 |     54.529 |
| `conv_deepbench_2` |             59.061 |     58.881 |
| `conv_deepbench_3` |             54.529 |     54.327 |
| `conv_deepbench_4` |             58.611 |     59.074 |

## MLA decode

[输入尺寸和数据类型](catalog/README.md#mla_decode)

| 用例名              | TPU-Kernel（毫秒） | RV（毫秒） |
| ------------------- | -----------------: | ---------: |
| `mla_short`       |            170.658 |    169.062 |
| `mla_ragged`      |            500.354 |    499.724 |
| `mla_long`        |            355.231 |    347.461 |
| `mla_trace_l8`    |            164.400 |    164.966 |
| `mla_trace_l108`  |            164.209 |    165.524 |
| `mla_trace_l508`  |            166.762 |    165.853 |
| `mla_trace_l1008` |            171.555 |    170.314 |
| `mla_trace_l2708` |            173.973 |    173.830 |

## CSA-style decode

[输入尺寸和数据类型](catalog/README.md#csa_decode)

| 用例名                | TPU-Kernel（毫秒） | RV（毫秒） |
| --------------------- | -----------------: | ---------: |
| `csa_full`          |            221.161 |    220.274 |
| `csa_reindex`       |            221.506 |    222.026 |
| `csa_reuse`         |            166.215 |    165.747 |
| `csa_c512_full`     |            223.188 |    225.829 |
| `csa_c512_reindex`  |            217.798 |    219.663 |
| `csa_c512_reuse`    |            169.292 |    166.423 |
| `csa_c4096_full`    |            213.014 |    214.127 |
| `csa_c4096_reindex` |            219.040 |    219.038 |
| `csa_c4096_reuse`   |            158.069 |    158.592 |

## MSA-style prefill

[输入尺寸和数据类型](catalog/README.md#msa_prefill)

| 用例名                       | TPU-Kernel（毫秒） | RV（毫秒） |
| ---------------------------- | -----------------: | ---------: |
| `msa_boundary`             |           2948.591 |   2945.771 |
| `msa_long`                 |           6257.466 |   6249.892 |
| `msa_small_blocks`         |           5997.939 |   5989.066 |
| `msa_q64_k2048_s64_top8`   |           1384.974 |   1382.983 |
| `msa_q64_k2048_s128_top8`  |           1403.599 |   1414.857 |
| `msa_q129_k2049_s128_top8` |           2946.159 |   2955.102 |
| `msa_q63_k2048_s128_top16` |           1491.063 |   1489.389 |
## mHC mixing

[输入尺寸和数据类型](catalog/README.md#mhc)

| 用例名         | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------- | -----------------: | ---------: |
| `mhc_decode` |             54.057 |     54.161 |
| `mhc_batch`  |            232.166 |    235.152 |
| `mhc_tail`   |            817.596 |    819.889 |
| `mhc_t8`     |             61.446 |     61.786 |
| `mhc_t32`    |            142.326 |    142.931 |
| `mhc_t128`   |            433.868 |    434.719 |
## Add + RMSNorm

[输入尺寸和数据类型](catalog/README.md#add_rmsnorm)

| 用例名                           | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------------------------- | -----------------: | ---------: |
| `add_rmsnorm_trace_m1_d4096`   |             55.443 |     54.890 |
| `add_rmsnorm_trace_m7_d4096`   |             55.565 |     54.977 |
| `add_rmsnorm_trace_m16_d4096`  |             56.036 |     54.592 |
| `add_rmsnorm_trace_m34_d4096`  |             57.898 |     56.364 |
| `add_rmsnorm_trace_m64_d4096`  |             60.040 |     56.596 |
| `add_rmsnorm_trace_m170_d4096` |            128.610 |    118.154 |
| `add_rmsnorm_trace_m1_d7168`   |             54.358 |     54.286 |
| `add_rmsnorm_trace_m7_d7168`   |             56.170 |     55.463 |
| `add_rmsnorm_trace_m18_d7168`  |             58.102 |     55.869 |
| `add_rmsnorm_trace_m32_d7168`  |             60.560 |     57.256 |
| `add_rmsnorm_trace_m64_d7168`  |             66.823 |     60.268 |
| `add_rmsnorm_trace_m539_d7168` |            535.127 |    480.067 |

## Row gather

[输入尺寸和数据类型](catalog/README.md#row_gather)

| 用例名                           | TPU-Kernel（毫秒） | RV（毫秒） |
| -------------------------------- | -----------------: | ---------: |
| `gather_m128_d128_ordered`     |             55.120 |     54.741 |
| `gather_m128_d128_scrambled`   |             55.496 |     54.912 |
| `gather_m128_d128_hot`         |             55.558 |     55.120 |
| `gather_m2048_d128_ordered`    |             55.058 |     54.806 |
| `gather_m2048_d128_scrambled`  |             55.234 |     54.961 |
| `gather_m2048_d128_hot`        |             55.613 |     55.742 |
| `gather_m128_d1024_ordered`    |             60.203 |     60.232 |
| `gather_m128_d1024_scrambled`  |             60.946 |     61.038 |
| `gather_m128_d1024_hot`        |             61.105 |     61.215 |
| `gather_m2048_d1024_ordered`   |             62.961 |     62.883 |
| `gather_m2048_d1024_scrambled` |             62.195 |     62.534 |
| `gather_m2048_d1024_hot`       |             63.064 |     63.074 |
