# BM1690E 算子测试结果

目录里的 161 个用例都在 BM1690E 板卡上测过用时，至少有一种后端的结果。第一张表单独列出 TPU-Kernel 和 RV 使用相同输入时的对照。全套用例的表里写明了当时测的是哪个后端。

CModel 是模拟器。有 161 个用例在两种后端都通过了结果检查，含 GEMM 改分块的测试，共 660 次检查通过。

## 两种后端用同一份输入的对照

15 个用例有两种后端的实板用时。每组对照使用同一份输入，只比较两边在同一批测得的用时。

电脑上的输入已准备好，从调用算子计到取回结果。用时包含板卡程序的加载和卸载、数据传输及电脑端处理。

每份输入先跑 2 次预热，再记 7 次用时。每份输入的用时按长短排序后取中间值，再把两份输入的中间值取平均。

| 算子 | 用例名 | TPU-Kernel（毫秒） | RV（毫秒） |
| --- | --- | ---: | ---: |
| GEMM | [gemm_trace_m1_n256_k7168](catalog/README.md#gemm) | 55.278 | 55.289 |
| RMSNorm | [rmsnorm_trace_m1_d4096](catalog/README.md#rmsnorm) | 54.611 | 54.914 |
| SwiGLU FFN | [ffn_tokens_1](catalog/README.md#ffn) | 223.220 | 223.660 |
| GQA prefill | [gqa_trace_single_1](catalog/README.md#gqa_prefill) | 164.609 | 163.471 |
| Paged GQA decode | [decode_p64_l512_ordered](catalog/README.md#paged_decode) | 277.206 | 280.428 |
| GDN | [gdn_trace_decode_b1](catalog/README.md#gdn) | 60.955 | 57.807 |
| MoE | [moe_t16_balanced](catalog/README.md#moe) | 247.020 | 246.511 |
| W4A16 | [w4_m1_n1024_k4096_g128](catalog/README.md#w4a16) | 151.458 | 69.979 |
| Conv2D | [conv_deepbench_0](catalog/README.md#conv2d) | 55.945 | 55.769 |
| MLA decode | [mla_trace_l8](catalog/README.md#mla_decode) | 163.998 | 161.540 |
| CSA-style decode | [csa_c4096_reuse](catalog/README.md#csa_decode) | 162.314 | 161.840 |
| MSA-style prefill | [msa_q64_k2048_s64_top8](catalog/README.md#msa_prefill) | 1391.932 | 1387.486 |
| mHC mixing | [mhc_decode](catalog/README.md#mhc) | 55.454 | 55.194 |
| Add + RMSNorm | [add_rmsnorm_trace_m1_d4096](catalog/README.md#add_rmsnorm) | 54.821 | 54.600 |
| Row gather | [gather_m128_d1024_ordered](catalog/README.md#row_gather) | 60.072 | 60.276 |

双后端测试共记录了 420 次运行的用时。[双后端测试记录](evidence/paired-receipts.tar.gz)

## 所有用例的实板用时

161 个用例有板卡用时。下表有 165 条实测结果，共记录了 10,642 次运行的用时。

输入已放在板卡上，从发出运行指令计到等待这一调用完成。

电脑上的输入已准备好，从调用算子计到取回结果。用时包含板卡程序的加载和卸载、数据传输及电脑端处理。[计时方法](docs/DESIGN.md#计时方法)

其中 4 条是 GEMM 改用另一种分块大小后的结果。表中的“K 分块 256”表示沿累加方向每块处理 256 个位置，默认分块为 128。

### gemm

[GEMM 的形状和精度](catalog/README.md#gemm)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `gemm_throughput` | TPU-Kernel | 电脑输入到取回输出 | 313.428 |
| `gemm_tail` | TPU-Kernel | 电脑输入到取回输出 | 162.850 |
| `gemm_prefill` | TPU-Kernel | 电脑输入到取回输出 | 1253.307 |
| `gemm_trace_m1_n4096_k4096` | TPU-Kernel | 输入已在板上 | 2.262 |
| `gemm_trace_m1_n4096_k4096`（K 分块 256） | TPU-Kernel | 输入已在板上 | 1.525 |
| `gemm_trace_m2_n4096_k4096` | TPU-Kernel | 输入已在板上 | 2.272 |
| `gemm_trace_m7_n4096_k4096` | TPU-Kernel | 输入已在板上 | 2.251 |
| `gemm_trace_m7_n4096_k4096`（K 分块 256） | TPU-Kernel | 输入已在板上 | 1.524 |
| `gemm_trace_m16_n4096_k4096` | TPU-Kernel | 输入已在板上 | 2.254 |
| `gemm_trace_m32_n4096_k4096` | TPU-Kernel | 输入已在板上 | 2.247 |
| `gemm_trace_m32_n4096_k4096`（K 分块 256） | TPU-Kernel | 输入已在板上 | 1.532 |
| `gemm_trace_m64_n4096_k4096` | TPU-Kernel | 输入已在板上 | 4.446 |
| `gemm_trace_m64_n4096_k4096`（K 分块 256） | TPU-Kernel | 输入已在板上 | 2.990 |
| `gemm_trace_m128_n4096_k4096` | TPU-Kernel | 电脑输入到取回输出 | 152.759 |
| `gemm_trace_m256_n4096_k4096` | TPU-Kernel | 电脑输入到取回输出 | 314.083 |
| `gemm_trace_m1_n4096_k14336` | TPU-Kernel | 电脑输入到取回输出 | 194.415 |
| `gemm_trace_m7_n4096_k14336` | TPU-Kernel | 电脑输入到取回输出 | 196.518 |
| `gemm_trace_m32_n4096_k14336` | TPU-Kernel | 电脑输入到取回输出 | 194.501 |
| `gemm_trace_m64_n4096_k14336` | TPU-Kernel | 电脑输入到取回输出 | 391.604 |
| `gemm_trace_m1_n256_k7168` | TPU-Kernel | 输入已在板上 | 0.291 |
| `gemm_trace_m16_n256_k7168` | TPU-Kernel | 输入已在板上 | 0.294 |
| `gemm_trace_m32_n256_k7168` | TPU-Kernel | 输入已在板上 | 0.293 |
| `gemm_trace_m80_n256_k7168` | TPU-Kernel | 输入已在板上 | 0.739 |
| `gemm_trace_m901_n256_k7168` | TPU-Kernel | 电脑输入到取回输出 | 119.996 |

### rmsnorm

[RMSNorm 的形状和精度](catalog/README.md#rmsnorm)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `rms_capacity_lo` | TPU-Kernel | 输入已在板上 | 1.940 |
| `rms_capacity_hi` | TPU-Kernel | 输入已在板上 | 1.852 |
| `rms_decode_tail` | TPU-Kernel | 输入已在板上 | 0.632 |
| `rms_stream` | TPU-Kernel | 电脑输入到取回输出 | 512.625 |
| `rmsnorm_trace_m1_d4096` | TPU-Kernel | 输入已在板上 | 0.142 |
| `rmsnorm_trace_m7_d4096` | TPU-Kernel | 输入已在板上 | 0.596 |
| `rmsnorm_trace_m16_d4096` | TPU-Kernel | 输入已在板上 | 1.206 |
| `rmsnorm_trace_m34_d4096` | TPU-Kernel | 输入已在板上 | 2.590 |
| `rmsnorm_trace_m64_d4096` | TPU-Kernel | 输入已在板上 | 4.692 |
| `rmsnorm_trace_m170_d4096` | TPU-Kernel | 电脑输入到取回输出 | 119.643 |
| `rmsnorm_trace_m1_d7168` | TPU-Kernel | 输入已在板上 | 0.189 |
| `rmsnorm_trace_m7_d7168` | TPU-Kernel | 输入已在板上 | 0.947 |
| `rmsnorm_trace_m18_d7168` | TPU-Kernel | 输入已在板上 | 2.350 |
| `rmsnorm_trace_m32_d7168` | TPU-Kernel | 输入已在板上 | 4.142 |
| `rmsnorm_trace_m64_d7168` | TPU-Kernel | 输入已在板上 | 8.204 |
| `rmsnorm_trace_m539_d7168` | TPU-Kernel | 电脑输入到取回输出 | 505.559 |

### ffn

[SwiGLU FFN 的形状和精度](catalog/README.md#ffn)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `ffn_small` | TPU-Kernel | 电脑输入到取回输出 | 228.696 |
| `ffn_prefill` | TPU-Kernel | 电脑输入到取回输出 | 3115.914 |
| `ffn_decode` | TPU-Kernel | 电脑输入到取回输出 | 624.868 |
| `ffn_tail` | TPU-Kernel | 电脑输入到取回输出 | 295.536 |
| `ffn_tokens_1` | TPU-Kernel | 电脑输入到取回输出 | 226.658 |
| `ffn_tokens_32` | TPU-Kernel | 电脑输入到取回输出 | 230.012 |
| `ffn_tokens_64` | TPU-Kernel | 电脑输入到取回输出 | 294.968 |

### gqa_prefill

[GQA prefill 的形状和精度](catalog/README.md#gqa_prefill)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `prefill_square` | TPU-Kernel | 电脑输入到取回输出 | 632.898 |
| `prefill_prefix` | TPU-Kernel | 电脑输入到取回输出 | 1472.040 |
| `prefill_tail` | TPU-Kernel | 电脑输入到取回输出 | 805.601 |
| `prefill_noncausal` | TPU-Kernel | 电脑输入到取回输出 | 426.003 |
| `gqa_trace_single_1` | TPU-Kernel | 电脑输入到取回输出 | 164.155 |
| `gqa_trace_single_7` | TPU-Kernel | 电脑输入到取回输出 | 166.865 |
| `gqa_trace_single_18` | TPU-Kernel | 电脑输入到取回输出 | 167.203 |
| `gqa_trace_single_35` | TPU-Kernel | 电脑输入到取回输出 | 229.766 |
| `gqa_trace_single_71` | TPU-Kernel | 电脑输入到取回输出 | 298.338 |
| `gqa_heads_kv4` | TPU-Kernel | 电脑输入到取回输出 | 389.202 |
| `gqa_heads_kv8` | TPU-Kernel | 电脑输入到取回输出 | 386.825 |
| `gqa_heads_kv16` | TPU-Kernel | 电脑输入到取回输出 | 388.082 |
| `gqa_heads_kv32` | TPU-Kernel | 电脑输入到取回输出 | 390.907 |

### paged_decode

[Paged GQA decode 的形状和精度](catalog/README.md#paged_decode)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `decode_short` | TPU-Kernel | 电脑输入到取回输出 | 281.091 |
| `decode_ragged` | TPU-Kernel | 电脑输入到取回输出 | 802.395 |
| `decode_long` | TPU-Kernel | 电脑输入到取回输出 | 429.326 |
| `decode_mixed_batch` | TPU-Kernel | 电脑输入到取回输出 | 1503.051 |
| `decode_p16_l127_scrambled` | TPU-Kernel | 电脑输入到取回输出 | 281.480 |
| `decode_p16_l512_ordered` | TPU-Kernel | 电脑输入到取回输出 | 287.280 |
| `decode_p16_l512_scrambled` | TPU-Kernel | 电脑输入到取回输出 | 281.793 |
| `decode_p16_l2048_scrambled` | TPU-Kernel | 电脑输入到取回输出 | 295.790 |
| `decode_p64_l512_ordered` | TPU-Kernel | 电脑输入到取回输出 | 280.904 |
| `decode_p64_l512_scrambled` | TPU-Kernel | 电脑输入到取回输出 | 282.453 |
| `decode_p64_l2048_scrambled` | TPU-Kernel | 电脑输入到取回输出 | 294.913 |
| `decode_trace_batch8_0` | TPU-Kernel | 电脑输入到取回输出 | 2212.522 |
| `decode_trace_batch8_1` | TPU-Kernel | 电脑输入到取回输出 | 2122.911 |
| `decode_trace_batch8_2` | TPU-Kernel | 电脑输入到取回输出 | 2182.745 |

### gdn

[GDN 的形状和精度](catalog/README.md#gdn)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `gdn_prefill` | TPU-Kernel | 电脑输入到取回输出 | 9873.205 |
| `gdn_decode` | TPU-Kernel | 电脑输入到取回输出 | 325.188 |
| `gdn_partial_chunk` | TPU-Kernel | 电脑输入到取回输出 | 5070.134 |
| `gdn_wider_state` | TPU-Kernel | 电脑输入到取回输出 | 1379.136 |
| `gdn_trace_decode_b1` | TPU-Kernel | 电脑输入到取回输出 | 59.926 |
| `gdn_trace_decode_b4` | TPU-Kernel | 电脑输入到取回输出 | 81.060 |
| `gdn_trace_decode_b8` | TPU-Kernel | 电脑输入到取回输出 | 160.221 |
| `gdn_trace_decode_b16` | TPU-Kernel | 电脑输入到取回输出 | 319.837 |
| `gdn_trace_prefill_t6` | TPU-Kernel | 电脑输入到取回输出 | 143.527 |
| `gdn_trace_prefill_t16` | TPU-Kernel | 电脑输入到取回输出 | 315.111 |
| `gdn_trace_prefill_t49` | TPU-Kernel | 电脑输入到取回输出 | 1153.183 |
| `gdn_trace_prefill_t134` | TPU-Kernel | 电脑输入到取回输出 | 2672.574 |

### moe

[MoE 的形状和精度](catalog/README.md#moe)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `moe_balanced` | TPU-Kernel | 电脑输入到取回输出 | 321.588 |
| `moe_decode` | TPU-Kernel | 电脑输入到取回输出 | 1204.303 |
| `moe_hot_experts` | TPU-Kernel | 电脑输入到取回输出 | 700.150 |
| `moe_full_expert_count` | TPU-Kernel | 电脑输入到取回输出 | 4856.975 |
| `moe_t16_balanced` | TPU-Kernel | 电脑输入到取回输出 | 251.985 |
| `moe_t16_hot` | TPU-Kernel | 电脑输入到取回输出 | 452.349 |
| `moe_t64_balanced` | TPU-Kernel | 电脑输入到取回输出 | 256.958 |
| `moe_t64_hot` | TPU-Kernel | 电脑输入到取回输出 | 457.920 |

### w4a16

[W4A16 的形状和精度](catalog/README.md#w4a16)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `w4_decode` | RV | 电脑输入到取回输出 | 172.134 |
| `w4_prefill` | RV | 电脑输入到取回输出 | 170.613 |
| `w4_group_tail` | RV | 输入已在板上 | 16.772 |
| `w4_small_group` | RV | 电脑输入到取回输出 | 576.882 |
| `w4_m1_n1024_k4096_g64` | RV | 输入已在板上 | 16.651 |
| `w4_m1_n1024_k4096_g128` | RV | 输入已在板上 | 15.774 |
| `w4_m16_n1024_k4096_g128` | RV | 输入已在板上 | 15.758 |
| `w4_m64_n1024_k4096_g128` | RV | 输入已在板上 | 31.443 |

### conv2d

[Conv2D 的形状和精度](catalog/README.md#conv2d)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `conv_stem` | TPU-Kernel | 电脑输入到取回输出 | 60.150 |
| `conv_residual` | TPU-Kernel | 电脑输入到取回输出 | 58.722 |
| `conv_batch` | TPU-Kernel | 电脑输入到取回输出 | 73.139 |
| `conv_group_tail` | TPU-Kernel | 电脑输入到取回输出 | 121.367 |
| `conv_deepbench_0` | TPU-Kernel | 电脑输入到取回输出 | 53.327 |
| `conv_deepbench_1` | TPU-Kernel | 电脑输入到取回输出 | 53.565 |
| `conv_deepbench_2` | TPU-Kernel | 电脑输入到取回输出 | 54.975 |
| `conv_deepbench_3` | TPU-Kernel | 电脑输入到取回输出 | 54.083 |
| `conv_deepbench_4` | TPU-Kernel | 电脑输入到取回输出 | 56.569 |

### mla_decode

[MLA decode 的形状和精度](catalog/README.md#mla_decode)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `mla_short` | TPU-Kernel | 电脑输入到取回输出 | 166.439 |
| `mla_ragged` | TPU-Kernel | 电脑输入到取回输出 | 509.423 |
| `mla_long` | TPU-Kernel | 电脑输入到取回输出 | 345.565 |
| `mla_trace_l8` | TPU-Kernel | 电脑输入到取回输出 | 162.086 |
| `mla_trace_l108` | TPU-Kernel | 电脑输入到取回输出 | 164.255 |
| `mla_trace_l508` | TPU-Kernel | 电脑输入到取回输出 | 166.861 |
| `mla_trace_l1008` | TPU-Kernel | 电脑输入到取回输出 | 168.283 |
| `mla_trace_l2708` | TPU-Kernel | 电脑输入到取回输出 | 171.172 |

### csa_decode

[CSA-style decode 的形状和精度](catalog/README.md#csa_decode)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `csa_full` | TPU-Kernel | 电脑输入到取回输出 | 219.950 |
| `csa_reindex` | TPU-Kernel | 电脑输入到取回输出 | 219.407 |
| `csa_reuse` | TPU-Kernel | 电脑输入到取回输出 | 164.428 |
| `csa_c512_full` | TPU-Kernel | 电脑输入到取回输出 | 221.642 |
| `csa_c512_reindex` | TPU-Kernel | 电脑输入到取回输出 | 220.577 |
| `csa_c512_reuse` | TPU-Kernel | 电脑输入到取回输出 | 164.908 |
| `csa_c4096_full` | TPU-Kernel | 电脑输入到取回输出 | 217.890 |
| `csa_c4096_reindex` | TPU-Kernel | 电脑输入到取回输出 | 216.587 |
| `csa_c4096_reuse` | TPU-Kernel | 电脑输入到取回输出 | 161.240 |

### msa_prefill

[MSA-style prefill 的形状和精度](catalog/README.md#msa_prefill)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `msa_boundary` | TPU-Kernel | 电脑输入到取回输出 | 2967.762 |
| `msa_long` | TPU-Kernel | 电脑输入到取回输出 | 6402.373 |
| `msa_small_blocks` | TPU-Kernel | 电脑输入到取回输出 | 6153.777 |
| `msa_q64_k2048_s64_top8` | TPU-Kernel | 电脑输入到取回输出 | 1409.944 |
| `msa_q64_k2048_s128_top8` | TPU-Kernel | 电脑输入到取回输出 | 1448.293 |
| `msa_q129_k2049_s128_top8` | TPU-Kernel | 电脑输入到取回输出 | 3032.805 |
| `msa_q63_k2048_s128_top16` | TPU-Kernel | 电脑输入到取回输出 | 1516.297 |

### mhc

[mHC mixing 的形状和精度](catalog/README.md#mhc)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `mhc_decode` | TPU-Kernel | 电脑输入到取回输出 | 54.295 |
| `mhc_batch` | TPU-Kernel | 电脑输入到取回输出 | 234.873 |
| `mhc_tail` | TPU-Kernel | 电脑输入到取回输出 | 838.657 |
| `mhc_t8` | TPU-Kernel | 电脑输入到取回输出 | 60.285 |
| `mhc_t32` | TPU-Kernel | 电脑输入到取回输出 | 142.427 |
| `mhc_t128` | TPU-Kernel | 电脑输入到取回输出 | 451.759 |

### add_rmsnorm

[Add + RMSNorm 的形状和精度](catalog/README.md#add_rmsnorm)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `add_rmsnorm_trace_m1_d4096` | TPU-Kernel | 输入已在板上 | 0.159 |
| `add_rmsnorm_trace_m7_d4096` | TPU-Kernel | 输入已在板上 | 0.753 |
| `add_rmsnorm_trace_m16_d4096` | TPU-Kernel | 输入已在板上 | 1.632 |
| `add_rmsnorm_trace_m34_d4096` | TPU-Kernel | 输入已在板上 | 3.716 |
| `add_rmsnorm_trace_m64_d4096` | TPU-Kernel | 输入已在板上 | 6.749 |
| `add_rmsnorm_trace_m170_d4096` | TPU-Kernel | 电脑输入到取回输出 | 126.723 |
| `add_rmsnorm_trace_m1_d7168` | TPU-Kernel | 输入已在板上 | 0.248 |
| `add_rmsnorm_trace_m7_d7168` | TPU-Kernel | 输入已在板上 | 1.346 |
| `add_rmsnorm_trace_m18_d7168` | TPU-Kernel | 输入已在板上 | 3.161 |
| `add_rmsnorm_trace_m32_d7168` | TPU-Kernel | 输入已在板上 | 6.147 |
| `add_rmsnorm_trace_m64_d7168` | TPU-Kernel | 输入已在板上 | 12.370 |
| `add_rmsnorm_trace_m539_d7168` | TPU-Kernel | 电脑输入到取回输出 | 534.523 |

### row_gather

[Row gather 的形状和精度](catalog/README.md#row_gather)

| 用例名 | 实测用的后端 | 测了哪段时间 | 用时（毫秒） |
| --- | --- | --- | ---: |
| `gather_m128_d128_ordered` | RV | 输入已在板上 | 0.064 |
| `gather_m128_d128_scrambled` | RV | 输入已在板上 | 0.063 |
| `gather_m128_d128_hot` | RV | 输入已在板上 | 0.064 |
| `gather_m2048_d128_ordered` | RV | 输入已在板上 | 0.135 |
| `gather_m2048_d128_scrambled` | RV | 输入已在板上 | 0.134 |
| `gather_m2048_d128_hot` | RV | 输入已在板上 | 0.136 |
| `gather_m128_d1024_ordered` | RV | 输入已在板上 | 0.062 |
| `gather_m128_d1024_scrambled` | RV | 输入已在板上 | 0.063 |
| `gather_m128_d1024_hot` | RV | 输入已在板上 | 0.068 |
| `gather_m2048_d1024_ordered` | RV | 输入已在板上 | 0.150 |
| `gather_m2048_d1024_scrambled` | RV | 输入已在板上 | 0.152 |
| `gather_m2048_d1024_hot` | RV | 输入已在板上 | 0.156 |

[较早的板卡测试记录](evidence/historical-receipts.tar.gz)
