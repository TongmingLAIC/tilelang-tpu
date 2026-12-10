# BM1690E 算子时延

每行是一组输入尺寸、数据类型和算子参数，列出 TileLang-TPU 两种后端在相同输入下的实板用时。[输入配置](../catalog/README.md) · [计时方法](DESIGN.md#计时方法)

在 SG2260E（BM1690E）实卡上，用同一份编译器和算子代码复测了 15 类算子的 161 组配置。GEMM 的 4 组配置各增加一种分块方案，共 165 行结果。两种后端均使用 PPL SDK 1.7.122-g05ebfb36-20260528 和 TPU runtime 2.0.0，PCIe 链路为 Gen5 x8，TPU 主频为 1000 MHz。本表所有配置均使用一个 TPU 核。

表中数值为设备时延，单位为微秒，覆盖算子计算和设备内部搬运。两个后端用相同的随机种子（73、2026）生成输入。每份输入预热 5 次，再采集 15 次。先分别取两个种子的时延中位数，再取这两个中位数的算术平均值。[板上计时与校准](DESIGN.md#板上时间戳)

## 矩阵乘法（GEMM）

[输入尺寸和数据类型](../catalog/README.md#gemm)

部分矩阵尺寸测了两种分块。标有“K 分块 256”的配置，每块累加 256 项，其对应的默认配置每块累加 128 项。

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `gemm_throughput` | 5333.400 | 5334.200 |
| `gemm_tail` | 1559.200 | 1559.160 |
| `gemm_prefill` | 21358.270 | 21341.660 |
| `gemm_trace_m1_n4096_k4096` | 1118.110 | 1120.300 |
| `gemm_trace_m1_n4096_k4096`（K 分块 256） | 771.340 | 772.810 |
| `gemm_trace_m2_n4096_k4096` | 1123.700 | 1125.320 |
| `gemm_trace_m7_n4096_k4096` | 1183.250 | 1173.550 |
| `gemm_trace_m7_n4096_k4096`（K 分块 256） | 812.220 | 812.720 |
| `gemm_trace_m16_n4096_k4096` | 1234.720 | 1235.530 |
| `gemm_trace_m32_n4096_k4096` | 1273.660 | 1278.120 |
| `gemm_trace_m32_n4096_k4096`（K 分块 256） | 884.090 | 880.310 |
| `gemm_trace_m64_n4096_k4096` | 1332.720 | 1328.410 |
| `gemm_trace_m64_n4096_k4096`（K 分块 256） | 959.860 | 960.850 |
| `gemm_trace_m128_n4096_k4096` | 2652.700 | 2649.770 |
| `gemm_trace_m256_n4096_k4096` | 5411.680 | 5402.990 |
| `gemm_trace_m1_n4096_k14336` | 3927.440 | 3911.300 |
| `gemm_trace_m7_n4096_k14336` | 4111.800 | 4128.540 |
| `gemm_trace_m32_n4096_k14336` | 4615.280 | 4619.960 |
| `gemm_trace_m64_n4096_k14336` | 5289.270 | 5276.910 |
| `gemm_trace_m1_n256_k7168` | 124.590 | 123.660 |
| `gemm_trace_m16_n256_k7168` | 135.010 | 133.940 |
| `gemm_trace_m32_n256_k7168` | 141.120 | 141.010 |
| `gemm_trace_m80_n256_k7168` | 288.260 | 287.280 |
| `gemm_trace_m901_n256_k7168` | 2242.720 | 2240.160 |

## RMSNorm

[输入尺寸和数据类型](../catalog/README.md#rmsnorm)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `rms_capacity_lo` | 496.530 | 382.870 |
| `rms_capacity_hi` | 483.720 | 384.710 |
| `rms_decode_tail` | 184.580 | 120.860 |
| `rms_stream` | 20830.230 | 15435.690 |
| `rmsnorm_trace_m1_d4096` | 24.090 | 17.000 |
| `rmsnorm_trace_m7_d4096` | 148.990 | 106.900 |
| `rmsnorm_trace_m16_d4096` | 328.780 | 243.780 |
| `rmsnorm_trace_m34_d4096` | 716.980 | 514.900 |
| `rmsnorm_trace_m64_d4096` | 1352.700 | 974.160 |
| `rmsnorm_trace_m170_d4096` | 3634.720 | 2565.950 |
| `rmsnorm_trace_m1_d7168` | 37.010 | 27.830 |
| `rmsnorm_trace_m7_d7168` | 255.340 | 183.690 |
| `rmsnorm_trace_m18_d7168` | 634.330 | 468.520 |
| `rmsnorm_trace_m32_d7168` | 1151.270 | 830.130 |
| `rmsnorm_trace_m64_d7168` | 2295.120 | 1657.660 |
| `rmsnorm_trace_m539_d7168` | 18604.940 | 13923.580 |

## SwiGLU 前馈网络

[输入尺寸和数据类型](../catalog/README.md#ffn)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `ffn_small` | 667.810 | 809.530 |
| `ffn_prefill` | 23217.570 | 25934.470 |
| `ffn_decode` | 10349.080 | 11132.230 |
| `ffn_tail` | 1501.260 | 1827.350 |
| `ffn_tokens_1` | 669.050 | 761.680 |
| `ffn_tokens_32` | 676.730 | 827.670 |
| `ffn_tokens_64` | 705.280 | 873.550 |

## GQA 预填充

[输入尺寸和数据类型](../catalog/README.md#gqa_prefill)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `prefill_square` | 1416.080 | 1501.100 |
| `prefill_prefix` | 1933.170 | 2497.670 |
| `prefill_tail` | 1123.690 | 1344.210 |
| `prefill_noncausal` | 845.310 | 749.100 |
| `gqa_trace_single_1` | 369.140 | 240.580 |
| `gqa_trace_single_7` | 377.280 | 262.290 |
| `gqa_trace_single_18` | 370.400 | 252.570 |
| `gqa_trace_single_35` | 379.960 | 281.440 |
| `gqa_trace_single_71` | 765.240 | 563.830 |
| `gqa_heads_kv4` | 723.450 | 1046.210 |
| `gqa_heads_kv8` | 722.750 | 1047.440 |
| `gqa_heads_kv16` | 716.640 | 1046.650 |
| `gqa_heads_kv32` | 716.870 | 973.710 |

## 分页缓存 GQA 解码

[输入尺寸和数据类型](../catalog/README.md#paged_decode)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `decode_short` | 326.380 | 336.560 |
| `decode_ragged` | 2553.920 | 2686.560 |
| `decode_long` | 3565.150 | 4072.660 |
| `decode_mixed_batch` | 5105.690 | 5307.040 |
| `decode_p16_l127_scrambled` | 368.070 | 255.830 |
| `decode_p16_l512_ordered` | 325.440 | 344.710 |
| `decode_p16_l512_scrambled` | 326.920 | 337.270 |
| `decode_p16_l2048_scrambled` | 1199.340 | 1284.200 |
| `decode_p64_l512_ordered` | 204.700 | 222.590 |
| `decode_p64_l512_scrambled` | 207.830 | 223.100 |
| `decode_p64_l2048_scrambled` | 697.870 | 829.050 |
| `decode_trace_batch8_0` | 14489.580 | 17073.020 |
| `decode_trace_batch8_1` | 11903.960 | 14048.340 |
| `decode_trace_batch8_2` | 13082.740 | 15484.730 |

## GDN 状态递推

[输入尺寸和数据类型](../catalog/README.md#gdn)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `gdn_prefill` | 26409.640 | 31813.030 |
| `gdn_decode` | 1572.460 | 1691.980 |
| `gdn_partial_chunk` | 15252.400 | 13373.320 |
| `gdn_wider_state` | 2690.740 | 3099.490 |
| `gdn_trace_decode_b1` | 97.950 | 104.140 |
| `gdn_trace_decode_b4` | 387.610 | 411.680 |
| `gdn_trace_decode_b8` | 804.420 | 852.630 |
| `gdn_trace_decode_b16` | 1547.790 | 1692.610 |
| `gdn_trace_prefill_t6` | 391.840 | 344.840 |
| `gdn_trace_prefill_t16` | 1013.090 | 830.400 |
| `gdn_trace_prefill_t49` | 2959.710 | 2406.520 |
| `gdn_trace_prefill_t134` | 7939.780 | 6549.430 |

## 混合专家（MoE）

[输入尺寸和数据类型](../catalog/README.md#moe)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `moe_balanced` | 7538.530 | 6373.070 |
| `moe_decode` | 8794.250 | 9037.930 |
| `moe_hot_experts` | 18965.230 | 18044.020 |
| `moe_full_expert_count` | 34857.480 | 36485.700 |
| `moe_t16_balanced` | 5066.120 | 5080.880 |
| `moe_t16_hot` | 4993.450 | 5051.380 |
| `moe_t64_balanced` | 3831.620 | 3255.400 |
| `moe_t64_hot` | 7769.300 | 7413.980 |

## W4A16 量化矩阵乘法

[输入尺寸和数据类型](../catalog/README.md#w4a16)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `w4_decode` | 12045.440 | 7004.960 |
| `w4_prefill` | 12106.000 | 7046.710 |
| `w4_group_tail` | 4453.740 | 2318.450 |
| `w4_small_group` | 12890.590 | 8278.480 |
| `w4_m1_n1024_k4096_g64` | 3173.960 | 2043.080 |
| `w4_m1_n1024_k4096_g128` | 2870.520 | 1753.590 |
| `w4_m16_n1024_k4096_g128` | 2884.300 | 1754.290 |
| `w4_m64_n1024_k4096_g128` | 2971.180 | 1768.770 |

## 二维卷积（Conv2D）

[输入尺寸和数据类型](../catalog/README.md#conv2d)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `conv_stem` | 5908.780 | 4691.070 |
| `conv_residual` | 822.730 | 816.650 |
| `conv_batch` | 9556.660 | 8250.050 |
| `conv_group_tail` | 2553.810 | 1981.610 |
| `conv_deepbench_0` | 695.240 | 519.130 |
| `conv_deepbench_1` | 671.130 | 620.090 |
| `conv_deepbench_2` | 4146.210 | 3828.490 |
| `conv_deepbench_3` | 198.550 | 187.320 |
| `conv_deepbench_4` | 11643.250 | 10884.850 |

## MLA 解码

[输入尺寸和数据类型](../catalog/README.md#mla_decode)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `mla_short` | 47.290 | 56.470 |
| `mla_ragged` | 405.770 | 513.970 |
| `mla_long` | 975.460 | 1333.690 |
| `mla_trace_l8` | 31.230 | 21.670 |
| `mla_trace_l108` | 98.640 | 77.530 |
| `mla_trace_l508` | 359.270 | 302.810 |
| `mla_trace_l1008` | 806.890 | 600.380 |
| `mla_trace_l2708` | 1870.870 | 1604.850 |

## 压缩缓存稀疏解码（CSA）

[输入尺寸和数据类型](../catalog/README.md#csa_decode)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `csa_full` | 1025.480 | 2457.520 |
| `csa_reindex` | 1786.120 | 4515.680 |
| `csa_reuse` | 34.950 | 56.380 |
| `csa_c512_full` | 416.050 | 620.650 |
| `csa_c512_reindex` | 572.780 | 650.130 |
| `csa_c512_reuse` | 19.490 | 27.820 |
| `csa_c4096_full` | 1878.790 | 4364.710 |
| `csa_c4096_reindex` | 1550.320 | 4064.740 |
| `csa_c4096_reuse` | 19.130 | 27.880 |

## 分块稀疏注意力（MSA）

[输入尺寸和数据类型](../catalog/README.md#msa_prefill)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `msa_boundary` | 26970.000 | 18546.770 |
| `msa_long` | 74332.780 | 60600.860 |
| `msa_small_blocks` | 79573.080 | 62304.520 |
| `msa_q64_k2048_s64_top8` | 12202.260 | 7114.820 |
| `msa_q64_k2048_s128_top8` | 12079.590 | 7645.840 |
| `msa_q129_k2049_s128_top8` | 24570.710 | 15466.280 |
| `msa_q63_k2048_s128_top16` | 3079.300 | 3762.250 |

## mHC 残差混合

[输入尺寸和数据类型](../catalog/README.md#mhc)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `mhc_decode` | 424.850 | 205.070 |
| `mhc_batch` | 27987.230 | 13283.660 |
| `mhc_tail` | 125831.290 | 56461.370 |
| `mhc_t8` | 3445.650 | 1643.350 |
| `mhc_t32` | 13479.090 | 6569.830 |
| `mhc_t128` | 53242.980 | 26177.490 |

## 残差相加与 RMSNorm

[输入尺寸和数据类型](../catalog/README.md#add_rmsnorm)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `add_rmsnorm_trace_m1_d4096` | 33.240 | 22.680 |
| `add_rmsnorm_trace_m7_d4096` | 228.370 | 146.770 |
| `add_rmsnorm_trace_m16_d4096` | 503.630 | 335.200 |
| `add_rmsnorm_trace_m34_d4096` | 1070.610 | 709.110 |
| `add_rmsnorm_trace_m64_d4096` | 2058.570 | 1324.150 |
| `add_rmsnorm_trace_m170_d4096` | 5334.200 | 3521.480 |
| `add_rmsnorm_trace_m1_d7168` | 54.720 | 37.920 |
| `add_rmsnorm_trace_m7_d7168` | 381.990 | 252.580 |
| `add_rmsnorm_trace_m18_d7168` | 962.380 | 646.420 |
| `add_rmsnorm_trace_m32_d7168` | 1699.550 | 1147.930 |
| `add_rmsnorm_trace_m64_d7168` | 3348.430 | 2287.670 |
| `add_rmsnorm_trace_m539_d7168` | 28705.740 | 19265.650 |

## 按索引取行

[输入尺寸和数据类型](../catalog/README.md#row_gather)

| 配置名 | TPU-Kernel（微秒） | RV（微秒） |
| --- | ---: | ---: |
| `gather_m128_d128_ordered` | 2.730 | 5.450 |
| `gather_m128_d128_scrambled` | 2.870 | 5.390 |
| `gather_m128_d128_hot` | 2.940 | 5.530 |
| `gather_m2048_d128_ordered` | 25.530 | 76.830 |
| `gather_m2048_d128_scrambled` | 25.890 | 76.720 |
| `gather_m2048_d128_hot` | 26.520 | 77.090 |
| `gather_m128_d1024_ordered` | 4.630 | 6.060 |
| `gather_m128_d1024_scrambled` | 4.530 | 6.180 |
| `gather_m128_d1024_hot` | 4.560 | 6.500 |
| `gather_m2048_d1024_ordered` | 53.400 | 89.390 |
| `gather_m2048_d1024_scrambled` | 53.650 | 89.020 |
| `gather_m2048_d1024_hot` | 54.080 | 95.030 |
