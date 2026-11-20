# 工作负载执行覆盖和时延

| 算子 | 登记 | CModel 双输入通过 | 实板计划 | 实板双输入计时 |
| --- | ---: | ---: | ---: | ---: |
| gemm | 20 | 20 | 16 | 16 |
| rmsnorm | 16 | 16 | 13 | 13 |
| ffn | 7 | 7 | 4 | 4 |
| gqa_prefill | 13 | 13 | 8 | 8 |
| paged_decode | 14 | 14 | 8 | 8 |
| gdn | 12 | 12 | 6 | 6 |
| moe | 8 | 8 | 4 | 4 |
| w4a16 | 8 | 8 | 6 | 6 |
| conv2d | 9 | 9 | 8 | 8 |
| mla_decode | 8 | 8 | 5 | 5 |
| csa_decode | 9 | 9 | 6 | 6 |
| msa_prefill | 7 | 7 | 4 | 4 |
| mhc | 6 | 6 | 4 | 4 |
| add_rmsnorm | 12 | 12 | 9 | 9 |
| row_gather | 12 | 12 | 12 | 12 |

GEMM 的工作率按逻辑 FLOP 计算，gather 的工作率按选中输出的字节计算，两者均使用本行计时边界。

| 登记配置 | 调度 | 边界 | CModel | 最大 NRMSE | 实板状态 | 实板块/次数 | P50 (µs) | P10–P90 (µs) | 逻辑工作率 |
| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `gemm_throughput` | default | complete | 2 passed | 2.47e-05 | passed | 1 / 14 | 313428.259 | 309682.286–315083.652 | 0.0274 TFLOP/s |
| `gemm_tail` | default | complete | 2 passed | 2.38e-05 | passed | 1 / 14 | 162850.070 | 161298.886–168703.136 | 0.00681 TFLOP/s |
| `gemm_prefill` | default | complete | 2 passed | 5.38e-05 | passed | 1 / 14 | 1253307.340 | 1250057.546–1301660.388 | 0.0274 TFLOP/s |
| `gemm_trace_m1_n4096_k4096` | default | resident | 2 passed | 6.16e-05 | passed | 3 / 384 | 2261.609 | 2230.857–2296.681 | 0.0148 TFLOP/s |
| `gemm_trace_m1_n4096_k4096` | wide_k | resident | 2 passed | 6.16e-05 | passed | 3 / 384 | 1524.873 | 1520.217–1566.775 | 0.022 TFLOP/s |
| `gemm_trace_m2_n4096_k4096` | default | resident | 2 passed | 8.67e-05 | 计划外 | — | — | — | — |
| `gemm_trace_m7_n4096_k4096` | default | resident | 2 passed | 1.04e-04 | passed | 3 / 384 | 2251.441 | 2220.645–2277.734 | 0.104 TFLOP/s |
| `gemm_trace_m7_n4096_k4096` | wide_k | resident | 2 passed | 1.04e-04 | passed | 3 / 384 | 1524.136 | 1518.863–1538.310 | 0.154 TFLOP/s |
| `gemm_trace_m16_n4096_k4096` | default | resident | 2 passed | 2.76e-05 | passed | 1 / 128 | 2254.362 | 2220.065–2279.466 | 0.238 TFLOP/s |
| `gemm_trace_m32_n4096_k4096` | default | resident | 2 passed | 6.75e-05 | passed | 3 / 384 | 2246.551 | 2221.414–2277.939 | 0.478 TFLOP/s |
| `gemm_trace_m32_n4096_k4096` | wide_k | resident | 2 passed | 6.75e-05 | passed | 3 / 384 | 1532.146 | 1524.116–1544.975 | 0.701 TFLOP/s |
| `gemm_trace_m64_n4096_k4096` | default | resident | 2 passed | 7.17e-05 | passed | 4 / 512 | 4446.020 | 4386.321–4489.424 | 0.483 TFLOP/s |
| `gemm_trace_m64_n4096_k4096` | wide_k | resident | 2 passed | 7.17e-05 | infrastructure_error, passed | 3 / 384 | 2990.398 | 2980.530–3005.281 | 0.718 TFLOP/s |
| `gemm_trace_m128_n4096_k4096` | default | complete | 2 passed | 5.04e-05 | passed | 1 / 14 | 152758.859 | 148827.194–156830.069 | 0.0281 TFLOP/s |
| `gemm_trace_m256_n4096_k4096` | default | complete | 2 passed | 5.07e-05 | passed | 1 / 14 | 314082.773 | 308539.878–314785.619 | 0.0273 TFLOP/s |
| `gemm_trace_m1_n4096_k14336` | default | complete | 2 passed | 6.29e-05 | passed | 1 / 14 | 194414.812 | 193365.651–196268.515 | 0.000604 TFLOP/s |
| `gemm_trace_m7_n4096_k14336` | default | complete | 2 passed | 1.09e-04 | passed | 1 / 14 | 196518.486 | 195208.191–198034.039 | 0.00418 TFLOP/s |
| `gemm_trace_m32_n4096_k14336` | default | complete | 2 passed | 8.88e-05 | passed | 1 / 14 | 194501.033 | 193648.076–196589.045 | 0.0193 TFLOP/s |
| `gemm_trace_m64_n4096_k14336` | default | complete | 2 passed | 7.72e-05 | 计划外 | — | — | — | — |
| `gemm_trace_m1_n256_k7168` | default | resident | 2 passed | 0.00e+00 | passed | 1 / 128 | 290.715 | 288.293–295.467 | 0.0126 TFLOP/s |
| `gemm_trace_m16_n256_k7168` | default | resident | 2 passed | 3.02e-05 | passed | 1 / 128 | 293.908 | 291.766–299.841 | 0.2 TFLOP/s |
| `gemm_trace_m32_n256_k7168` | default | resident | 2 passed | 9.63e-05 | passed | 1 / 128 | 292.688 | 290.143–297.868 | 0.401 TFLOP/s |
| `gemm_trace_m80_n256_k7168` | default | resident | 2 passed | 6.16e-05 | 计划外 | — | — | — | — |
| `gemm_trace_m901_n256_k7168` | default | complete | 2 passed | 6.93e-05 | 计划外 | — | — | — | — |
| `rms_capacity_lo` | default | resident | 2 passed | 1.37e-07 | infrastructure_error, passed | 1 / 128 | 1940.258 | 1911.750–1974.527 | — |
| `rms_capacity_hi` | default | resident | 2 passed | 9.11e-08 | passed | 1 / 128 | 1852.035 | 1797.787–1900.451 | — |
| `rms_decode_tail` | default | resident | 2 passed | 1.15e-05 | passed | 1 / 128 | 631.863 | 612.818–650.498 | — |
| `rms_stream` | default | complete | 2 passed | 2.46e-05 | passed | 1 / 14 | 512624.682 | 510736.953–515487.142 | — |
| `rmsnorm_trace_m1_d4096` | default | resident | 2 passed | 0.00e+00 | passed | 1 / 128 | 142.216 | 139.321–146.594 | — |
| `rmsnorm_trace_m7_d4096` | default | resident | 2 passed | 7.61e-05 | passed | 1 / 128 | 595.878 | 574.505–617.796 | — |
| `rmsnorm_trace_m16_d4096` | default | resident | 2 passed | 0.00e+00 | 计划外 | — | — | — | — |
| `rmsnorm_trace_m34_d4096` | default | resident | 2 passed | 0.00e+00 | passed | 1 / 128 | 2590.061 | 2544.615–2631.930 | — |
| `rmsnorm_trace_m64_d4096` | default | resident | 2 passed | 2.31e-05 | passed | 1 / 128 | 4691.577 | 4653.736–4733.056 | — |
| `rmsnorm_trace_m170_d4096` | default | complete | 2 passed | 2.27e-05 | passed | 1 / 14 | 119642.682 | 118246.067–123157.312 | — |
| `rmsnorm_trace_m1_d7168` | default | resident | 2 passed | 2.29e-05 | passed | 1 / 128 | 189.045 | 184.987–192.682 | — |
| `rmsnorm_trace_m7_d7168` | default | resident | 2 passed | 0.00e+00 | passed | 1 / 128 | 946.901 | 941.301–955.226 | — |
| `rmsnorm_trace_m18_d7168` | default | resident | 2 passed | 3.82e-05 | 计划外 | — | — | — | — |
| `rmsnorm_trace_m32_d7168` | default | resident | 2 passed | 2.32e-05 | passed | 1 / 128 | 4141.914 | 4063.227–4226.252 | — |
| `rmsnorm_trace_m64_d7168` | default | resident | 2 passed | 3.87e-05 | passed | 1 / 128 | 8203.965 | 8086.729–8289.478 | — |
| `rmsnorm_trace_m539_d7168` | default | complete | 2 passed | 3.23e-05 | 计划外 | — | — | — | — |
| `ffn_small` | default | complete | 2 passed | 9.69e-05 | passed | 1 / 14 | 228696.340 | 221741.277–230305.934 | — |
| `ffn_prefill` | default | complete | 2 passed | 4.70e-04 | 计划外 | — | — | — | — |
| `ffn_decode` | default | complete | 2 passed | 3.78e-04 | passed | 1 / 14 | 624867.695 | 603620.010–665189.705 | — |
| `ffn_tail` | default | complete | 2 passed | 1.03e-04 | 计划外 | — | — | — | — |
| `ffn_tokens_1` | default | complete | 2 passed | 1.30e-04 | passed | 1 / 14 | 226657.578 | 222253.297–227554.548 | — |
| `ffn_tokens_32` | default | complete | 2 passed | 1.11e-04 | 计划外 | — | — | — | — |
| `ffn_tokens_64` | default | complete | 2 passed | 1.08e-04 | passed | 1 / 14 | 294968.132 | 291758.579–296842.818 | — |
| `prefill_square` | default | complete | 2 passed | 7.87e-06 | passed | 1 / 14 | 632897.975 | 630627.365–636037.845 | — |
| `prefill_prefix` | default | complete | 2 passed | 6.29e-05 | passed | 1 / 14 | 1472040.122 | 1444434.434–1488617.923 | — |
| `prefill_tail` | default | complete | 2 passed | 1.41e-05 | passed | 1 / 14 | 805601.142 | 795495.254–808359.461 | — |
| `prefill_noncausal` | default | complete | 2 passed | 2.66e-05 | 计划外 | — | — | — | — |
| `gqa_trace_single_1` | default | complete | 2 passed | 0.00e+00 | 计划外 | — | — | — | — |
| `gqa_trace_single_7` | default | complete | 2 passed | 3.82e-05 | passed | 1 / 14 | 166864.967 | 161943.365–168201.157 | — |
| `gqa_trace_single_18` | default | complete | 2 passed | 2.32e-05 | 计划外 | — | — | — | — |
| `gqa_trace_single_35` | default | complete | 2 passed | 2.21e-05 | passed | 1 / 14 | 229765.902 | 222647.154–232530.289 | — |
| `gqa_trace_single_71` | default | complete | 2 passed | 2.17e-05 | passed | 1 / 14 | 298338.039 | 292253.399–298707.383 | — |
| `gqa_heads_kv4` | default | complete | 2 passed | 4.82e-05 | passed | 1 / 14 | 389202.027 | 387567.198–391204.555 | — |
| `gqa_heads_kv8` | default | complete | 2 passed | 3.85e-05 | 计划外 | — | — | — | — |
| `gqa_heads_kv16` | default | complete | 2 passed | 3.23e-05 | 计划外 | — | — | — | — |
| `gqa_heads_kv32` | default | complete | 2 passed | 4.02e-05 | passed | 1 / 14 | 390907.108 | 383991.192–400295.584 | — |
| `decode_short` | default | complete | 2 passed | 2.49e-05 | passed | 1 / 14 | 281090.834 | 275016.212–284823.166 | — |
| `decode_ragged` | default | complete | 2 passed | 1.62e-06 | passed | 1 / 14 | 802394.802 | 795352.906–808507.922 | — |
| `decode_long` | default | complete | 2 passed | 2.02e-05 | passed | 1 / 14 | 429326.184 | 417525.665–439441.480 | — |
| `decode_mixed_batch` | default | complete | 2 passed | 6.22e-06 | 计划外 | — | — | — | — |
| `decode_p16_l127_scrambled` | default | complete | 2 passed | 1.07e-05 | passed | 1 / 14 | 281479.693 | 271767.694–282815.355 | — |
| `decode_p16_l512_ordered` | default | complete | 2 passed | 4.42e-05 | passed | 1 / 14 | 287280.272 | 273534.282–343576.171 | — |
| `decode_p16_l512_scrambled` | default | complete | 2 passed | 8.33e-08 | passed | 1 / 14 | 281793.319 | 280664.067–286535.470 | — |
| `decode_p16_l2048_scrambled` | default | complete | 2 passed | 6.80e-07 | 计划外 | — | — | — | — |
| `decode_p64_l512_ordered` | default | complete | 2 passed | 4.16e-08 | passed | 1 / 14 | 280903.699 | 278162.173–282190.631 | — |
| `decode_p64_l512_scrambled` | default | complete | 2 passed | 2.61e-06 | passed | 1 / 14 | 282452.546 | 272363.666–284674.473 | — |
| `decode_p64_l2048_scrambled` | default | complete | 2 passed | 1.29e-06 | 计划外 | — | — | — | — |
| `decode_trace_batch8_0` | default | complete | 2 passed | 4.29e-05 | 计划外 | — | — | — | — |
| `decode_trace_batch8_1` | default | complete | 2 passed | 5.43e-05 | 计划外 | — | — | — | — |
| `decode_trace_batch8_2` | default | complete | 2 passed | 6.32e-05 | 计划外 | — | — | — | — |
| `gdn_prefill` | default | complete | 2 passed | 1.52e-07 | 计划外 | — | — | — | — |
| `gdn_decode` | default | complete | 2 passed | 1.55e-05 | passed | 1 / 14 | 325188.337 | 322516.609–327170.563 | — |
| `gdn_partial_chunk` | default | complete | 2 passed | 3.70e-05 | 计划外 | — | — | — | — |
| `gdn_wider_state` | default | complete | 2 passed | 2.31e-07 | passed | 1 / 14 | 1379136.095 | 1371309.982–1390408.809 | — |
| `gdn_trace_decode_b1` | default | complete | 2 passed | 1.74e-08 | passed | 1 / 14 | 59926.171 | 59205.056–60502.344 | — |
| `gdn_trace_decode_b4` | default | complete | 2 passed | 6.70e-05 | passed | 1 / 14 | 81059.924 | 79851.809–82385.810 | — |
| `gdn_trace_decode_b8` | default | complete | 2 passed | 5.43e-06 | 计划外 | — | — | — | — |
| `gdn_trace_decode_b16` | default | complete | 2 passed | 2.69e-07 | 计划外 | — | — | — | — |
| `gdn_trace_prefill_t6` | default | complete | 2 passed | 1.50e-04 | 计划外 | — | — | — | — |
| `gdn_trace_prefill_t16` | default | complete | 2 passed | 6.68e-05 | passed | 1 / 14 | 315110.574 | 312257.923–315951.618 | — |
| `gdn_trace_prefill_t49` | default | complete | 2 passed | 1.78e-05 | passed | 1 / 14 | 1153182.788 | 1148670.681–1158366.105 | — |
| `gdn_trace_prefill_t134` | default | complete | 2 passed | 2.52e-05 | 计划外 | — | — | — | — |
| `moe_balanced` | default | complete | 2 passed | 1.14e-04 | passed | 1 / 14 | 321587.826 | 319875.823–324294.266 | — |
| `moe_decode` | default | complete | 2 passed | 1.49e-04 | passed | 1 / 14 | 1204303.081 | 1198565.215–1251739.393 | — |
| `moe_hot_experts` | default | complete | 2 passed | 3.48e-04 | 计划外 | — | — | — | — |
| `moe_full_expert_count` | default | complete | 2 passed | 1.47e-04 | 计划外 | — | — | — | — |
| `moe_t16_balanced` | default | complete | 2 passed | 4.64e-04 | passed | 1 / 14 | 251984.786 | 243318.086–254365.180 | — |
| `moe_t16_hot` | default | complete | 2 passed | 3.75e-04 | passed | 1 / 14 | 452348.851 | 436862.171–455019.660 | — |
| `moe_t64_balanced` | default | complete | 2 passed | 2.74e-04 | 计划外 | — | — | — | — |
| `moe_t64_hot` | default | complete | 2 passed | 2.14e-04 | 计划外 | — | — | — | — |
| `w4_decode` | default | complete | 2 passed | 2.59e-05 | infrastructure_error, passed | 1 / 14 | 172133.634 | 170184.596–175603.856 | — |
| `w4_prefill` | default | complete | 2 passed | 2.78e-05 | passed | 1 / 14 | 170612.826 | 169374.444–172519.951 | — |
| `w4_group_tail` | default | resident | 2 passed | 2.35e-05 | passed | 1 / 128 | 16771.925 | 16760.127–16784.555 | — |
| `w4_small_group` | default | complete | 2 passed | 2.42e-05 | 计划外 | — | — | — | — |
| `w4_m1_n1024_k4096_g64` | default | resident | 2 passed | 3.44e-05 | passed | 1 / 128 | 16650.513 | 16636.477–16660.988 | — |
| `w4_m1_n1024_k4096_g128` | default | resident | 2 passed | 1.52e-05 | passed | 1 / 128 | 15774.202 | 15761.060–15783.803 | — |
| `w4_m16_n1024_k4096_g128` | default | resident | 2 passed | 2.83e-05 | passed | 1 / 128 | 15757.913 | 15746.245–15768.830 | — |
| `w4_m64_n1024_k4096_g128` | default | resident | 2 passed | 2.29e-05 | 计划外 | — | — | — | — |
| `conv_stem` | default | complete | 2 passed | 1.10e-05 | passed | 1 / 14 | 60149.681 | 59511.866–61389.760 | — |
| `conv_residual` | default | complete | 2 passed | 3.49e-05 | passed | 1 / 14 | 58722.223 | 57524.511–60657.988 | — |
| `conv_batch` | default | complete | 2 passed | 2.94e-05 | 计划外 | — | — | — | — |
| `conv_group_tail` | default | complete | 2 passed | 1.27e-05 | passed | 1 / 14 | 121367.133 | 119020.500–122808.358 | — |
| `conv_deepbench_0` | default | complete | 2 passed | 7.41e-06 | passed | 1 / 14 | 53327.295 | 53043.226–53846.680 | — |
| `conv_deepbench_1` | default | complete | 2 passed | 1.09e-05 | passed | 1 / 14 | 53565.100 | 52989.462–54167.828 | — |
| `conv_deepbench_2` | default | complete | 2 passed | 2.45e-05 | passed | 1 / 14 | 54974.601 | 54624.800–55439.314 | — |
| `conv_deepbench_3` | default | complete | 2 passed | 1.28e-05 | passed | 1 / 14 | 54083.161 | 53720.752–54229.345 | — |
| `conv_deepbench_4` | default | complete | 2 passed | 2.40e-05 | infrastructure_error, passed | 1 / 14 | 56569.490 | 56242.095–57110.940 | — |
| `mla_short` | default | complete | 2 passed | 6.35e-05 | passed | 1 / 14 | 166438.583 | 162881.971–169289.439 | — |
| `mla_ragged` | default | complete | 2 passed | 2.33e-05 | passed | 1 / 14 | 509422.549 | 506866.161–511754.015 | — |
| `mla_long` | default | complete | 2 passed | 7.69e-05 | 计划外 | — | — | — | — |
| `mla_trace_l8` | default | complete | 2 passed | 6.19e-05 | 计划外 | — | — | — | — |
| `mla_trace_l108` | default | complete | 2 passed | 8.77e-07 | passed | 1 / 14 | 164254.869 | 160113.454–165571.329 | — |
| `mla_trace_l508` | default | complete | 2 passed | 6.05e-05 | passed | 1 / 14 | 166860.802 | 161366.019–168033.763 | — |
| `mla_trace_l1008` | default | complete | 2 passed | 3.95e-05 | passed | 1 / 14 | 168283.032 | 164269.222–171323.868 | — |
| `mla_trace_l2708` | default | complete | 2 passed | 3.17e-05 | 计划外 | — | — | — | — |
| `csa_full` | default | complete | 2 passed | 6.63e-05 | passed | 1 / 14 | 219950.369 | 216578.073–221941.484 | — |
| `csa_reindex` | default | complete | 2 passed | 1.37e-04 | passed | 1 / 14 | 219406.672 | 212659.786–221695.553 | — |
| `csa_reuse` | default | complete | 2 passed | 3.58e-05 | passed | 1 / 14 | 164427.636 | 160514.433–166831.843 | — |
| `csa_c512_full` | default | complete | 2 passed | 1.04e-08 | passed | 1 / 14 | 221641.625 | 215518.865–223034.235 | — |
| `csa_c512_reindex` | default | complete | 2 passed | 2.79e-06 | passed | 1 / 14 | 220577.344 | 213732.136–221958.420 | — |
| `csa_c512_reuse` | default | complete | 2 passed | 5.43e-06 | passed | 1 / 14 | 164908.334 | 160403.948–165971.092 | — |
| `csa_c4096_full` | default | complete | 2 passed | 2.26e-05 | 计划外 | — | — | — | — |
| `csa_c4096_reindex` | default | complete | 2 passed | 1.36e-06 | 计划外 | — | — | — | — |
| `csa_c4096_reuse` | default | complete | 2 passed | 4.39e-05 | 计划外 | — | — | — | — |
| `msa_boundary` | default | complete | 2 passed | 5.67e-05 | passed | 1 / 14 | 2967761.593 | 2959808.513–3006823.850 | — |
| `msa_long` | default | complete | 2 passed | 5.06e-05 | 计划外 | — | — | — | — |
| `msa_small_blocks` | default | complete | 2 passed | 4.92e-05 | 计划外 | — | — | — | — |
| `msa_q64_k2048_s64_top8` | default | complete | 2 passed | 3.20e-05 | passed | 1 / 14 | 1409944.065 | 1397846.985–1424633.345 | — |
| `msa_q64_k2048_s128_top8` | default | complete | 2 passed | 3.51e-05 | passed | 1 / 14 | 1448292.871 | 1432594.511–1476592.477 | — |
| `msa_q129_k2049_s128_top8` | default | complete | 2 passed | 5.11e-05 | 计划外 | — | — | — | — |
| `msa_q63_k2048_s128_top16` | default | complete | 2 passed | 4.37e-05 | passed | 1 / 14 | 1516297.210 | 1505140.101–1535659.703 | — |
| `mhc_decode` | default | complete | 2 passed | 0.00e+00 | passed | 1 / 14 | 54295.276 | 53751.672–54848.947 | — |
| `mhc_batch` | default | complete | 2 passed | 2.40e-05 | passed | 1 / 14 | 234873.051 | 229918.772–238451.101 | — |
| `mhc_tail` | default | complete | 2 passed | 1.34e-05 | 计划外 | — | — | — | — |
| `mhc_t8` | default | complete | 2 passed | 1.35e-05 | passed | 1 / 14 | 60285.481 | 59604.284–60927.563 | — |
| `mhc_t32` | default | complete | 2 passed | 3.41e-05 | passed | 1 / 14 | 142427.243 | 139943.956–148125.672 | — |
| `mhc_t128` | default | complete | 2 passed | 2.39e-05 | 计划外 | — | — | — | — |
| `add_rmsnorm_trace_m1_d4096` | default | resident | 2 passed | 0.00e+00 | passed | 1 / 128 | 158.935 | 155.847–162.789 | — |
| `add_rmsnorm_trace_m7_d4096` | default | resident | 2 passed | 1.14e-05 | passed | 1 / 128 | 752.848 | 745.757–764.132 | — |
| `add_rmsnorm_trace_m16_d4096` | default | resident | 2 passed | 3.78e-06 | 计划外 | — | — | — | — |
| `add_rmsnorm_trace_m34_d4096` | default | resident | 2 passed | 2.22e-05 | passed | 1 / 128 | 3715.963 | 3554.926–3874.105 | — |
| `add_rmsnorm_trace_m64_d4096` | default | resident | 2 passed | 1.69e-05 | passed | 1 / 128 | 6749.232 | 6629.062–6869.147 | — |
| `add_rmsnorm_trace_m170_d4096` | default | complete | 2 passed | 1.72e-05 | passed | 1 / 14 | 126722.883 | 123312.231–127951.248 | — |
| `add_rmsnorm_trace_m1_d7168` | default | resident | 2 passed | 9.13e-05 | passed | 1 / 128 | 248.303 | 240.483–256.273 | — |
| `add_rmsnorm_trace_m7_d7168` | default | resident | 2 passed | 6.96e-05 | passed | 1 / 128 | 1345.869 | 1330.573–1360.207 | — |
| `add_rmsnorm_trace_m18_d7168` | default | resident | 2 passed | 3.05e-05 | 计划外 | — | — | — | — |
| `add_rmsnorm_trace_m32_d7168` | default | resident | 2 passed | 1.85e-05 | passed | 1 / 128 | 6147.079 | 5829.474–6450.949 | — |
| `add_rmsnorm_trace_m64_d7168` | default | resident | 2 passed | 1.87e-05 | infrastructure_error, passed | 1 / 128 | 12370.150 | 11679.322–12776.599 | — |
| `add_rmsnorm_trace_m539_d7168` | default | complete | 2 passed | 2.72e-05 | 计划外 | — | — | — | — |
| `gather_m128_d128_ordered` | default | resident | 2 passed | — | passed | 1 / 128 | 63.970 | 61.886–66.585 | 0.512 GB/s |
| `gather_m128_d128_scrambled` | default | resident | 2 passed | — | passed | 1 / 128 | 63.217 | 61.333–67.365 | 0.518 GB/s |
| `gather_m128_d128_hot` | default | resident | 2 passed | — | infrastructure_error, passed | 1 / 128 | 63.833 | 61.233–70.961 | 0.513 GB/s |
| `gather_m2048_d128_ordered` | default | resident | 2 passed | — | passed | 1 / 128 | 135.159 | 132.614–139.507 | 3.88 GB/s |
| `gather_m2048_d128_scrambled` | default | resident | 2 passed | — | passed | 1 / 128 | 134.325 | 132.084–137.684 | 3.9 GB/s |
| `gather_m2048_d128_hot` | default | resident | 2 passed | — | passed | 1 / 128 | 135.841 | 133.516–138.255 | 3.86 GB/s |
| `gather_m128_d1024_ordered` | default | resident | 2 passed | — | passed | 1 / 128 | 62.445 | 60.712–65.591 | 4.2 GB/s |
| `gather_m128_d1024_scrambled` | default | resident | 2 passed | — | passed | 1 / 128 | 63.074 | 61.814–66.042 | 4.16 GB/s |
| `gather_m128_d1024_hot` | default | resident | 2 passed | — | passed | 1 / 128 | 68.096 | 66.513–71.002 | 3.85 GB/s |
| `gather_m2048_d1024_ordered` | default | resident | 2 passed | — | passed | 1 / 128 | 150.315 | 147.752–154.866 | 27.9 GB/s |
| `gather_m2048_d1024_scrambled` | default | resident | 2 passed | — | passed | 1 / 128 | 151.500 | 149.266–157.271 | 27.7 GB/s |
| `gather_m2048_d1024_hot` | default | resident | 2 passed | — | passed | 1 / 128 | 156.018 | 153.784–161.027 | 26.9 GB/s |

## 同输入 GEMM 调度对照

| 配置 | 成对块 | K128 (µs) | K256 (µs) | K128/K256 | 块中位数观测范围 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `gemm_trace_m1_n4096_k4096` | 3 | 2261.609 | 1524.873 | 1.469× | 1.463–1.483× |
| `gemm_trace_m7_n4096_k4096` | 3 | 2251.441 | 1524.136 | 1.478× | 1.468–1.482× |
| `gemm_trace_m32_n4096_k4096` | 3 | 2246.551 | 1532.146 | 1.471× | 1.457–1.478× |
| `gemm_trace_m64_n4096_k4096` | 3 | 4448.685 | 2990.398 | 1.489× | 1.481–1.489× |
