# BM1690E operator latency

Each row compares TPU-Kernel and RV Tensor (RV) on the same workload and
schedule. The table covers 161 input configurations across 15 operator
families. Four GEMM cases include a second schedule, bringing the total to
165 rows.

[Workload catalog](../catalog/README.md) · [Timing methodology](DESIGN.md#timing-methods) ·
[Reproduce the measurements](../README.md#measure-device-latency-over-pcie)

## Measurement conditions

| Component | Setting |
| --- | --- |
| Hardware | SG2260E (BM1690E), one TPU core at 1,000 MHz |
| Host link | PCIe Gen5 x8 |
| PPL SDK | `1.7.122-g05ebfb36-20260528` |
| TPU runtime | `2.0.4` |
| Python and PyTorch | Python 3.10.12 and PyTorch 2.9.1 (CPU) |
| Benchmark revision | [`364bbd4`](https://github.com/TongmingLAIC/tilelang-tpu/commit/364bbd4353727bbd89d0d2eb615258b46cc11c09) |

Times are in **microseconds (µs)** and include computation and internal
device transfers. Both backends used the same inputs for seeds 73 and 2026.
For each seed, the runner performed five warmup launches and recorded 15
samples. Each value is the arithmetic mean of the two per-seed medians.
The tables account for 9,900 samples.

## Validation

All 660 CModel checks passed at the revision above. On the board, the runner
checked the first output against the PyTorch reference before warmup. The
last output had to match both the reference and the first output. The
[device counter](DESIGN.md#device-timestamps) measured 49.9986–50.0032 MHz
against each core's monotonic clock, consistent with the 50 MHz timebase.

A correction to the FP16 GQA kernels added a second FP32 product to preserve
small attention weights. The benchmark team repeated all 16 affected board
runs. For the other 644 runs, the device sources, compiled modules, native
runner, inputs, and references matched the final build byte for byte.

## Matrix multiplication (GEMM)

[Shapes and data types](../catalog/README.md#gemm)

For cases with two schedules, the default K tile spans 128 elements. The alternate tile spans 256.

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `gemm_throughput` | 5370.550 | 5371.860 |
| `gemm_tail` | 1555.610 | 1556.630 |
| `gemm_prefill` | 21485.590 | 21480.760 |
| `gemm_trace_m1_n4096_k4096` | 1125.000 | 1126.600 |
| `gemm_trace_m1_n4096_k4096` (K tile = 256) | 775.240 | 772.370 |
| `gemm_trace_m2_n4096_k4096` | 1142.990 | 1143.250 |
| `gemm_trace_m7_n4096_k4096` | 1185.230 | 1180.710 |
| `gemm_trace_m7_n4096_k4096` (K tile = 256) | 817.780 | 815.490 |
| `gemm_trace_m16_n4096_k4096` | 1230.450 | 1227.730 |
| `gemm_trace_m32_n4096_k4096` | 1281.150 | 1279.420 |
| `gemm_trace_m32_n4096_k4096` (K tile = 256) | 886.050 | 883.090 |
| `gemm_trace_m64_n4096_k4096` | 1334.110 | 1334.540 |
| `gemm_trace_m64_n4096_k4096` (K tile = 256) | 965.250 | 964.040 |
| `gemm_trace_m128_n4096_k4096` | 2669.680 | 2667.420 |
| `gemm_trace_m256_n4096_k4096` | 5389.060 | 5381.530 |
| `gemm_trace_m1_n4096_k14336` | 3909.020 | 3927.640 |
| `gemm_trace_m7_n4096_k14336` | 4107.240 | 4103.490 |
| `gemm_trace_m32_n4096_k14336` | 4637.850 | 4639.610 |
| `gemm_trace_m64_n4096_k14336` | 5315.050 | 5322.250 |
| `gemm_trace_m1_n256_k7168` | 124.650 | 123.950 |
| `gemm_trace_m16_n256_k7168` | 135.370 | 134.760 |
| `gemm_trace_m32_n256_k7168` | 140.840 | 140.180 |
| `gemm_trace_m80_n256_k7168` | 288.670 | 287.780 |
| `gemm_trace_m901_n256_k7168` | 2248.010 | 2243.970 |

## RMSNorm

[Shapes and data types](../catalog/README.md#rmsnorm)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `rms_capacity_lo` | 478.780 | 384.080 |
| `rms_capacity_hi` | 475.260 | 385.040 |
| `rms_decode_tail` | 178.780 | 121.410 |
| `rms_stream` | 20640.910 | 15442.010 |
| `rmsnorm_trace_m1_d4096` | 22.650 | 17.090 |
| `rmsnorm_trace_m7_d4096` | 144.980 | 107.200 |
| `rmsnorm_trace_m16_d4096` | 327.830 | 245.160 |
| `rmsnorm_trace_m34_d4096` | 710.440 | 517.250 |
| `rmsnorm_trace_m64_d4096` | 1296.920 | 974.400 |
| `rmsnorm_trace_m170_d4096` | 3456.300 | 2574.980 |
| `rmsnorm_trace_m1_d7168` | 36.780 | 28.100 |
| `rmsnorm_trace_m7_d7168` | 245.170 | 183.140 |
| `rmsnorm_trace_m18_d7168` | 623.450 | 468.110 |
| `rmsnorm_trace_m32_d7168` | 1130.370 | 833.450 |
| `rmsnorm_trace_m64_d7168` | 2251.890 | 1658.250 |
| `rmsnorm_trace_m539_d7168` | 18631.940 | 13949.160 |

## SwiGLU feed-forward network

[Shapes and data types](../catalog/README.md#ffn)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `ffn_small` | 684.910 | 809.080 |
| `ffn_prefill` | 23307.880 | 25836.810 |
| `ffn_decode` | 10270.160 | 11073.850 |
| `ffn_tail` | 1498.250 | 1824.790 |
| `ffn_tokens_1` | 673.360 | 761.710 |
| `ffn_tokens_32` | 674.440 | 826.250 |
| `ffn_tokens_64` | 704.110 | 887.370 |

## GQA prefill

[Shapes and data types](../catalog/README.md#gqa_prefill)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `prefill_square` | 1579.340 | 1519.980 |
| `prefill_prefix` | 1932.350 | 2498.020 |
| `prefill_tail` | 1309.740 | 1516.820 |
| `prefill_noncausal` | 842.520 | 770.240 |
| `gqa_trace_single_1` | 368.830 | 240.370 |
| `gqa_trace_single_7` | 370.080 | 262.740 |
| `gqa_trace_single_18` | 365.540 | 254.720 |
| `gqa_trace_single_35` | 369.420 | 309.790 |
| `gqa_trace_single_71` | 741.170 | 567.550 |
| `gqa_heads_kv4` | 712.050 | 1002.560 |
| `gqa_heads_kv8` | 713.830 | 1054.780 |
| `gqa_heads_kv16` | 710.490 | 1001.080 |
| `gqa_heads_kv32` | 697.700 | 982.620 |

## Paged GQA decode

[Shapes and data types](../catalog/README.md#paged_decode)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `decode_short` | 338.160 | 355.310 |
| `decode_ragged` | 2613.100 | 2662.790 |
| `decode_long` | 3825.260 | 4172.590 |
| `decode_mixed_batch` | 5151.230 | 5302.500 |
| `decode_p16_l127_scrambled` | 363.970 | 255.420 |
| `decode_p16_l512_ordered` | 324.100 | 335.330 |
| `decode_p16_l512_scrambled` | 334.660 | 339.350 |
| `decode_p16_l2048_scrambled` | 1207.110 | 1284.080 |
| `decode_p64_l512_ordered` | 205.340 | 223.020 |
| `decode_p64_l512_scrambled` | 203.320 | 223.450 |
| `decode_p64_l2048_scrambled` | 704.570 | 833.100 |
| `decode_trace_batch8_0` | 14638.440 | 17187.120 |
| `decode_trace_batch8_1` | 11922.900 | 14089.900 |
| `decode_trace_batch8_2` | 13095.430 | 15489.350 |

## Gated Delta Network (GDN) recurrence

[Shapes and data types](../catalog/README.md#gdn)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `gdn_prefill` | 26363.830 | 31807.130 |
| `gdn_decode` | 1559.330 | 1709.500 |
| `gdn_partial_chunk` | 15189.140 | 13386.360 |
| `gdn_wider_state` | 2667.640 | 3080.430 |
| `gdn_trace_decode_b1` | 100.960 | 103.790 |
| `gdn_trace_decode_b4` | 388.430 | 409.180 |
| `gdn_trace_decode_b8` | 798.690 | 846.310 |
| `gdn_trace_decode_b16` | 1607.830 | 1696.750 |
| `gdn_trace_prefill_t6` | 415.690 | 345.870 |
| `gdn_trace_prefill_t16` | 995.890 | 834.920 |
| `gdn_trace_prefill_t49` | 2935.530 | 2401.420 |
| `gdn_trace_prefill_t134` | 7980.800 | 6578.260 |

## Mixture of experts (MoE)

[Shapes and data types](../catalog/README.md#moe)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `moe_balanced` | 7585.370 | 6399.840 |
| `moe_decode` | 8894.280 | 9014.460 |
| `moe_hot_experts` | 18956.150 | 18012.800 |
| `moe_full_expert_count` | 35306.780 | 36548.920 |
| `moe_t16_balanced` | 5092.550 | 5082.160 |
| `moe_t16_hot` | 5028.990 | 5084.440 |
| `moe_t64_balanced` | 3875.830 | 3266.810 |
| `moe_t64_hot` | 7795.760 | 7490.400 |

## W4A16 matrix multiplication

[Shapes and data types](../catalog/README.md#w4a16)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `w4_decode` | 11974.920 | 7010.830 |
| `w4_prefill` | 11946.610 | 7044.850 |
| `w4_group_tail` | 4431.310 | 2319.920 |
| `w4_small_group` | 12754.820 | 8267.540 |
| `w4_m1_n1024_k4096_g64` | 3133.020 | 2041.120 |
| `w4_m1_n1024_k4096_g128` | 2956.510 | 1752.940 |
| `w4_m16_n1024_k4096_g128` | 2867.720 | 1755.120 |
| `w4_m64_n1024_k4096_g128` | 2894.280 | 1769.480 |

## 2D convolution (Conv2D)

[Shapes and data types](../catalog/README.md#conv2d)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `conv_stem` | 6187.700 | 4689.680 |
| `conv_residual` | 836.600 | 819.270 |
| `conv_batch` | 9588.680 | 8209.280 |
| `conv_group_tail` | 2552.050 | 1994.860 |
| `conv_deepbench_0` | 666.460 | 521.700 |
| `conv_deepbench_1` | 666.400 | 618.310 |
| `conv_deepbench_2` | 4154.980 | 3820.510 |
| `conv_deepbench_3` | 197.460 | 188.390 |
| `conv_deepbench_4` | 11613.060 | 10891.590 |

## MLA decode

[Shapes and data types](../catalog/README.md#mla_decode)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `mla_short` | 47.310 | 55.370 |
| `mla_ragged` | 409.080 | 513.840 |
| `mla_long` | 980.620 | 1341.200 |
| `mla_trace_l8` | 30.790 | 21.870 |
| `mla_trace_l108` | 99.880 | 77.640 |
| `mla_trace_l508` | 369.540 | 302.330 |
| `mla_trace_l1008` | 835.990 | 600.760 |
| `mla_trace_l2708` | 1939.530 | 1612.920 |

## Compressed sparse attention (CSA) decode

[Shapes and data types](../catalog/README.md#csa_decode)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `csa_full` | 1020.090 | 2456.440 |
| `csa_reindex` | 1794.660 | 4518.300 |
| `csa_reuse` | 35.060 | 57.710 |
| `csa_c512_full` | 414.330 | 620.630 |
| `csa_c512_reindex` | 574.810 | 650.670 |
| `csa_c512_reuse` | 18.600 | 28.080 |
| `csa_c4096_full` | 1873.980 | 4376.710 |
| `csa_c4096_reindex` | 1550.470 | 4069.250 |
| `csa_c4096_reuse` | 18.520 | 28.180 |

## MiniMax Sparse Attention (MSA) prefill

[Shapes and data types](../catalog/README.md#msa_prefill)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `msa_boundary` | 27066.170 | 18495.040 |
| `msa_long` | 74663.920 | 60545.540 |
| `msa_small_blocks` | 79289.990 | 62238.030 |
| `msa_q64_k2048_s64_top8` | 12691.630 | 7168.070 |
| `msa_q64_k2048_s128_top8` | 12088.690 | 7637.000 |
| `msa_q129_k2049_s128_top8` | 24495.380 | 15395.590 |
| `msa_q63_k2048_s128_top16` | 3083.320 | 3771.370 |

## mHC residual mixing

[Shapes and data types](../catalog/README.md#mhc)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `mhc_decode` | 416.750 | 204.610 |
| `mhc_batch` | 27136.190 | 13283.190 |
| `mhc_tail` | 116618.730 | 56458.410 |
| `mhc_t8` | 3331.820 | 1639.870 |
| `mhc_t32` | 13113.960 | 6565.640 |
| `mhc_t128` | 52933.760 | 26188.390 |

## Residual addition and RMSNorm

[Shapes and data types](../catalog/README.md#add_rmsnorm)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `add_rmsnorm_trace_m1_d4096` | 33.630 | 22.720 |
| `add_rmsnorm_trace_m7_d4096` | 221.170 | 147.140 |
| `add_rmsnorm_trace_m16_d4096` | 499.420 | 335.590 |
| `add_rmsnorm_trace_m34_d4096` | 1062.930 | 708.700 |
| `add_rmsnorm_trace_m64_d4096` | 2003.450 | 1326.020 |
| `add_rmsnorm_trace_m170_d4096` | 5354.980 | 3537.620 |
| `add_rmsnorm_trace_m1_d7168` | 56.720 | 38.000 |
| `add_rmsnorm_trace_m7_d7168` | 376.130 | 253.210 |
| `add_rmsnorm_trace_m18_d7168` | 963.030 | 646.860 |
| `add_rmsnorm_trace_m32_d7168` | 1704.690 | 1148.770 |
| `add_rmsnorm_trace_m64_d7168` | 3362.640 | 2293.380 |
| `add_rmsnorm_trace_m539_d7168` | 29029.090 | 19290.220 |

## Row gather

[Shapes and data types](../catalog/README.md#row_gather)

| Case ID | TPU-Kernel (µs) | RV (µs) |
| --- | ---: | ---: |
| `gather_m128_d128_ordered` | 2.830 | 5.440 |
| `gather_m128_d128_scrambled` | 2.980 | 5.400 |
| `gather_m128_d128_hot` | 3.030 | 5.640 |
| `gather_m2048_d128_ordered` | 25.940 | 77.060 |
| `gather_m2048_d128_scrambled` | 25.920 | 76.540 |
| `gather_m2048_d128_hot` | 27.070 | 77.330 |
| `gather_m128_d1024_ordered` | 4.650 | 6.120 |
| `gather_m128_d1024_scrambled` | 4.540 | 6.150 |
| `gather_m128_d1024_hot` | 4.490 | 6.460 |
| `gather_m2048_d1024_ordered` | 53.430 | 89.680 |
| `gather_m2048_d1024_scrambled` | 53.830 | 88.960 |
| `gather_m2048_d1024_hot` | 55.030 | 95.560 |
