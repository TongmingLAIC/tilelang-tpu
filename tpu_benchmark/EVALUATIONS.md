# 工作负载执行覆盖和时延

| 算子 | 登记 | CModel 双输入通过 | 实板计划 | 实板双输入计时 |
| --- | ---: | ---: | ---: | ---: |
| gemm | 20 | 20 | 16 | 7 |
| rmsnorm | 16 | 16 | 13 | 6 |
| ffn | 7 | 7 | 4 | 1 |
| gqa_prefill | 13 | 13 | 8 | 1 |
| paged_decode | 14 | 14 | 8 | 1 |
| gdn | 12 | 12 | 6 | 1 |
| moe | 8 | 8 | 4 | 1 |
| w4a16 | 8 | 8 | 6 | 1 |
| conv2d | 9 | 9 | 8 | 1 |
| mla_decode | 8 | 8 | 5 | 1 |
| csa_decode | 9 | 9 | 6 | 1 |
| msa_prefill | 7 | 7 | 4 | 1 |
| mhc | 6 | 6 | 4 | 1 |
| add_rmsnorm | 12 | 12 | 9 | 1 |
| row_gather | 12 | 12 | 12 | 1 |

| 注册配置 | 调度 | 边界 | CModel | 实板状态 | 实板块/次数 | P50 (µs) | P10–P90 (µs) |
| --- | --- | --- | --- | --- | ---: | ---: | ---: |
| `gemm_throughput` | default | complete | 2 passed | untested | — | — | — |
| `gemm_tail` | default | complete | 2 passed | untested | — | — | — |
| `gemm_prefill` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m1_n4096_k4096` | default | resident | 2 passed | passed | 2 / 256 | 2274.146 | 2249.486–2301.420 |
| `gemm_trace_m1_n4096_k4096` | wide_k | resident | 2 passed | passed | 2 / 256 | 1544.051 | 1521.251–1570.692 |
| `gemm_trace_m2_n4096_k4096` | default | resident | 2 passed | untested | — | — | — |
| `gemm_trace_m7_n4096_k4096` | default | resident | 2 passed | passed | 2 / 256 | 2251.485 | 2221.013–2275.734 |
| `gemm_trace_m7_n4096_k4096` | wide_k | resident | 2 passed | passed | 2 / 256 | 1526.495 | 1519.408–1538.674 |
| `gemm_trace_m16_n4096_k4096` | default | resident | 2 passed | passed | 1 / 128 | 2254.362 | 2220.065–2279.466 |
| `gemm_trace_m32_n4096_k4096` | default | resident | 2 passed | passed | 3 / 384 | 2246.551 | 2221.414–2277.939 |
| `gemm_trace_m32_n4096_k4096` | wide_k | resident | 2 passed | passed | 3 / 384 | 1532.146 | 1524.116–1544.975 |
| `gemm_trace_m64_n4096_k4096` | default | resident | 2 passed | passed | 3 / 384 | 4443.354 | 4379.268–4485.977 |
| `gemm_trace_m64_n4096_k4096` | wide_k | resident | 2 passed | infrastructure_error, passed | 2 / 256 | 2994.850 | 2982.894–3007.750 |
| `gemm_trace_m128_n4096_k4096` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m256_n4096_k4096` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m1_n4096_k14336` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m7_n4096_k14336` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m32_n4096_k14336` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m64_n4096_k14336` | default | complete | 2 passed | untested | — | — | — |
| `gemm_trace_m1_n256_k7168` | default | resident | 2 passed | untested | — | — | — |
| `gemm_trace_m16_n256_k7168` | default | resident | 2 passed | passed | 1 / 128 | 293.908 | 291.766–299.841 |
| `gemm_trace_m32_n256_k7168` | default | resident | 2 passed | passed | 1 / 128 | 292.688 | 290.143–297.868 |
| `gemm_trace_m80_n256_k7168` | default | resident | 2 passed | untested | — | — | — |
| `gemm_trace_m901_n256_k7168` | default | complete | 2 passed | untested | — | — | — |
| `rms_capacity_lo` | default | resident | 2 passed | infrastructure_error, passed | 1 / 128 | 1940.258 | 1911.750–1974.527 |
| `rms_capacity_hi` | default | resident | 2 passed | untested | — | — | — |
| `rms_decode_tail` | default | resident | 2 passed | passed | 1 / 128 | 631.863 | 612.818–650.498 |
| `rms_stream` | default | complete | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m1_d4096` | default | resident | 2 passed | passed | 1 / 128 | 142.216 | 139.321–146.594 |
| `rmsnorm_trace_m7_d4096` | default | resident | 2 passed | passed | 1 / 128 | 595.878 | 574.505–617.796 |
| `rmsnorm_trace_m16_d4096` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m34_d4096` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m64_d4096` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m170_d4096` | default | complete | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m1_d7168` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m7_d7168` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m18_d7168` | default | resident | 2 passed | untested | — | — | — |
| `rmsnorm_trace_m32_d7168` | default | resident | 2 passed | passed | 1 / 128 | 4141.914 | 4063.227–4226.252 |
| `rmsnorm_trace_m64_d7168` | default | resident | 2 passed | passed | 1 / 128 | 8203.965 | 8086.729–8289.478 |
| `rmsnorm_trace_m539_d7168` | default | complete | 2 passed | untested | — | — | — |
| `ffn_small` | default | complete | 2 passed | untested | — | — | — |
| `ffn_prefill` | default | complete | 2 passed | untested | — | — | — |
| `ffn_decode` | default | complete | 2 passed | untested | — | — | — |
| `ffn_tail` | default | complete | 2 passed | untested | — | — | — |
| `ffn_tokens_1` | default | complete | 2 passed | passed | 1 / 14 | 226657.578 | 222253.297–227554.548 |
| `ffn_tokens_32` | default | complete | 2 passed | untested | — | — | — |
| `ffn_tokens_64` | default | complete | 2 passed | untested | — | — | — |
| `prefill_square` | default | complete | 2 passed | untested | — | — | — |
| `prefill_prefix` | default | complete | 2 passed | untested | — | — | — |
| `prefill_tail` | default | complete | 2 passed | untested | — | — | — |
| `prefill_noncausal` | default | complete | 2 passed | untested | — | — | — |
| `gqa_trace_single_1` | default | complete | 2 passed | untested | — | — | — |
| `gqa_trace_single_7` | default | complete | 2 passed | untested | — | — | — |
| `gqa_trace_single_18` | default | complete | 2 passed | untested | — | — | — |
| `gqa_trace_single_35` | default | complete | 2 passed | passed | 1 / 14 | 229765.902 | 222647.154–232530.289 |
| `gqa_trace_single_71` | default | complete | 2 passed | untested | — | — | — |
| `gqa_heads_kv4` | default | complete | 2 passed | untested | — | — | — |
| `gqa_heads_kv8` | default | complete | 2 passed | untested | — | — | — |
| `gqa_heads_kv16` | default | complete | 2 passed | untested | — | — | — |
| `gqa_heads_kv32` | default | complete | 2 passed | untested | — | — | — |
| `decode_short` | default | complete | 2 passed | passed | 1 / 14 | 281090.834 | 275016.212–284823.166 |
| `decode_ragged` | default | complete | 2 passed | untested | — | — | — |
| `decode_long` | default | complete | 2 passed | untested | — | — | — |
| `decode_mixed_batch` | default | complete | 2 passed | untested | — | — | — |
| `decode_p16_l127_scrambled` | default | complete | 2 passed | untested | — | — | — |
| `decode_p16_l512_ordered` | default | complete | 2 passed | untested | — | — | — |
| `decode_p16_l512_scrambled` | default | complete | 2 passed | untested | — | — | — |
| `decode_p16_l2048_scrambled` | default | complete | 2 passed | untested | — | — | — |
| `decode_p64_l512_ordered` | default | complete | 2 passed | untested | — | — | — |
| `decode_p64_l512_scrambled` | default | complete | 2 passed | untested | — | — | — |
| `decode_p64_l2048_scrambled` | default | complete | 2 passed | untested | — | — | — |
| `decode_trace_batch8_0` | default | complete | 2 passed | untested | — | — | — |
| `decode_trace_batch8_1` | default | complete | 2 passed | untested | — | — | — |
| `decode_trace_batch8_2` | default | complete | 2 passed | untested | — | — | — |
| `gdn_prefill` | default | complete | 2 passed | untested | — | — | — |
| `gdn_decode` | default | complete | 2 passed | untested | — | — | — |
| `gdn_partial_chunk` | default | complete | 2 passed | untested | — | — | — |
| `gdn_wider_state` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_decode_b1` | default | complete | 2 passed | passed | 1 / 14 | 59926.171 | 59205.056–60502.344 |
| `gdn_trace_decode_b4` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_decode_b8` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_decode_b16` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_prefill_t6` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_prefill_t16` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_prefill_t49` | default | complete | 2 passed | untested | — | — | — |
| `gdn_trace_prefill_t134` | default | complete | 2 passed | untested | — | — | — |
| `moe_balanced` | default | complete | 2 passed | untested | — | — | — |
| `moe_decode` | default | complete | 2 passed | untested | — | — | — |
| `moe_hot_experts` | default | complete | 2 passed | untested | — | — | — |
| `moe_full_expert_count` | default | complete | 2 passed | untested | — | — | — |
| `moe_t16_balanced` | default | complete | 2 passed | passed | 1 / 14 | 251984.786 | 243318.086–254365.180 |
| `moe_t16_hot` | default | complete | 2 passed | untested | — | — | — |
| `moe_t64_balanced` | default | complete | 2 passed | untested | — | — | — |
| `moe_t64_hot` | default | complete | 2 passed | untested | — | — | — |
| `w4_decode` | default | complete | 2 passed | untested | — | — | — |
| `w4_prefill` | default | complete | 2 passed | untested | — | — | — |
| `w4_group_tail` | default | resident | 2 passed | untested | — | — | — |
| `w4_small_group` | default | complete | 2 passed | untested | — | — | — |
| `w4_m1_n1024_k4096_g64` | default | resident | 2 passed | untested | — | — | — |
| `w4_m1_n1024_k4096_g128` | default | resident | 2 passed | passed | 1 / 128 | 15774.202 | 15761.060–15783.803 |
| `w4_m16_n1024_k4096_g128` | default | resident | 2 passed | untested | — | — | — |
| `w4_m64_n1024_k4096_g128` | default | resident | 2 passed | untested | — | — | — |
| `conv_stem` | default | complete | 2 passed | untested | — | — | — |
| `conv_residual` | default | complete | 2 passed | untested | — | — | — |
| `conv_batch` | default | complete | 2 passed | untested | — | — | — |
| `conv_group_tail` | default | complete | 2 passed | untested | — | — | — |
| `conv_deepbench_0` | default | complete | 2 passed | untested | — | — | — |
| `conv_deepbench_1` | default | complete | 2 passed | untested | — | — | — |
| `conv_deepbench_2` | default | complete | 2 passed | untested | — | — | — |
| `conv_deepbench_3` | default | complete | 2 passed | passed | 1 / 14 | 54083.161 | 53720.752–54229.345 |
| `conv_deepbench_4` | default | complete | 2 passed | untested | — | — | — |
| `mla_short` | default | complete | 2 passed | untested | — | — | — |
| `mla_ragged` | default | complete | 2 passed | untested | — | — | — |
| `mla_long` | default | complete | 2 passed | untested | — | — | — |
| `mla_trace_l8` | default | complete | 2 passed | untested | — | — | — |
| `mla_trace_l108` | default | complete | 2 passed | untested | — | — | — |
| `mla_trace_l508` | default | complete | 2 passed | passed | 1 / 14 | 166860.802 | 161366.019–168033.763 |
| `mla_trace_l1008` | default | complete | 2 passed | untested | — | — | — |
| `mla_trace_l2708` | default | complete | 2 passed | untested | — | — | — |
| `csa_full` | default | complete | 2 passed | untested | — | — | — |
| `csa_reindex` | default | complete | 2 passed | untested | — | — | — |
| `csa_reuse` | default | complete | 2 passed | untested | — | — | — |
| `csa_c512_full` | default | complete | 2 passed | passed | 1 / 14 | 221641.625 | 215518.865–223034.235 |
| `csa_c512_reindex` | default | complete | 2 passed | untested | — | — | — |
| `csa_c512_reuse` | default | complete | 2 passed | untested | — | — | — |
| `csa_c4096_full` | default | complete | 2 passed | untested | — | — | — |
| `csa_c4096_reindex` | default | complete | 2 passed | untested | — | — | — |
| `csa_c4096_reuse` | default | complete | 2 passed | untested | — | — | — |
| `msa_boundary` | default | complete | 2 passed | untested | — | — | — |
| `msa_long` | default | complete | 2 passed | untested | — | — | — |
| `msa_small_blocks` | default | complete | 2 passed | untested | — | — | — |
| `msa_q64_k2048_s64_top8` | default | complete | 2 passed | passed | 1 / 14 | 1409944.065 | 1397846.985–1424633.345 |
| `msa_q64_k2048_s128_top8` | default | complete | 2 passed | untested | — | — | — |
| `msa_q129_k2049_s128_top8` | default | complete | 2 passed | untested | — | — | — |
| `msa_q63_k2048_s128_top16` | default | complete | 2 passed | untested | — | — | — |
| `mhc_decode` | default | complete | 2 passed | passed | 1 / 14 | 54295.276 | 53751.672–54848.947 |
| `mhc_batch` | default | complete | 2 passed | untested | — | — | — |
| `mhc_tail` | default | complete | 2 passed | untested | — | — | — |
| `mhc_t8` | default | complete | 2 passed | untested | — | — | — |
| `mhc_t32` | default | complete | 2 passed | untested | — | — | — |
| `mhc_t128` | default | complete | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m1_d4096` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m7_d4096` | default | resident | 2 passed | passed | 1 / 128 | 752.848 | 745.757–764.132 |
| `add_rmsnorm_trace_m16_d4096` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m34_d4096` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m64_d4096` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m170_d4096` | default | complete | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m1_d7168` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m7_d7168` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m18_d7168` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m32_d7168` | default | resident | 2 passed | untested | — | — | — |
| `add_rmsnorm_trace_m64_d7168` | default | resident | 2 passed | infrastructure_error | — | — | — |
| `add_rmsnorm_trace_m539_d7168` | default | complete | 2 passed | untested | — | — | — |
| `gather_m128_d128_ordered` | default | resident | 2 passed | passed | 1 / 128 | 63.970 | 61.886–66.585 |
| `gather_m128_d128_scrambled` | default | resident | 2 passed | untested | — | — | — |
| `gather_m128_d128_hot` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d128_ordered` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d128_scrambled` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d128_hot` | default | resident | 2 passed | untested | — | — | — |
| `gather_m128_d1024_ordered` | default | resident | 2 passed | untested | — | — | — |
| `gather_m128_d1024_scrambled` | default | resident | 2 passed | untested | — | — | — |
| `gather_m128_d1024_hot` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d1024_ordered` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d1024_scrambled` | default | resident | 2 passed | untested | — | — | — |
| `gather_m2048_d1024_hot` | default | resident | 2 passed | untested | — | — | — |

## 同输入 GEMM 调度对照

| 配置 | 成对块 | K128 (µs) | K256 (µs) | K128/K256 | 块中位数观测范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm_trace_m1_n4096_k4096` | 2 | 2274.146 | 1544.051 | 1.473× | 1.463–1.483× |
| `gemm_trace_m7_n4096_k4096` | 2 | 2251.485 | 1526.495 | 1.475× | 1.468–1.482× |
| `gemm_trace_m32_n4096_k4096` | 3 | 2246.551 | 1532.146 | 1.471× | 1.457–1.478× |
| `gemm_trace_m64_n4096_k4096` | 2 | 4447.700 | 2994.850 | 1.485× | 1.481–1.489× |
