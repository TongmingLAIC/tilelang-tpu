# 工作负载目录

运行时将表中的配置 ID 传给 `--case`。登记的后端与计时起止点对应历史实板记录。用 `--backend both` 采集两后端的用时。`--panel` 选用首轮的 113 个配置。形状来源、原始 trace 轴和版本随配置登记。[配置清单](workloads.jsonl) · [算子定义](definitions.json) · [逐算子用时](../EVALUATIONS.md)

| 算子 | 类型 / 用途 | 登记配置 | 首轮实板计划 |
| --- | --- | ---: | ---: |
| [GEMM](#gemm) | primitive / core | 20 | 16 |
| [RMSNorm](#rmsnorm) | primitive / core | 16 | 13 |
| [SwiGLU FFN](#ffn) | subgraph / core | 7 | 4 |
| [GQA prefill](#gqa_prefill) | subgraph / core | 13 | 8 |
| [Paged GQA decode](#paged_decode) | subgraph / core | 14 | 8 |
| [GDN](#gdn) | subgraph / core | 12 | 6 |
| [MoE](#moe) | subgraph / core | 8 | 4 |
| [W4A16](#w4a16) | primitive / core | 8 | 6 |
| [Conv2D](#conv2d) | primitive / core | 9 | 8 |
| [MLA decode](#mla_decode) | subgraph / frontier | 8 | 5 |
| [CSA-style decode](#csa_decode) | subgraph / frontier | 9 | 6 |
| [MSA-style prefill](#msa_prefill) | subgraph / frontier | 7 | 4 |
| [mHC mixing](#mhc) | subgraph / frontier | 6 | 4 |
| [Add + RMSNorm](#add_rmsnorm) | subgraph / core | 12 | 9 |
| [Row gather](#row_gather) | primitive / diagnostic | 12 | 12 |

## gemm

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `gemm_throughput` | M=256, N=4096, K=4096 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_tail` | M=33, N=4097, K=4103 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_prefill` | M=1024, N=4096, K=4096 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m1_n4096_k4096` | M=1, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m2_n4096_k4096` | M=2, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 补测 |
| `gemm_trace_m7_n4096_k4096` | M=7, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m16_n4096_k4096` | M=16, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m32_n4096_k4096` | M=32, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m64_n4096_k4096` | M=64, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m128_n4096_k4096` | M=128, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m256_n4096_k4096` | M=256, N=4096, K=4096 | bf16 | gemm_n4096_k4096 | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m1_n4096_k14336` | M=1, N=4096, K=14336 | bf16 | gemm_n4096_k14336 | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m7_n4096_k14336` | M=7, N=4096, K=14336 | bf16 | gemm_n4096_k14336 | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m32_n4096_k14336` | M=32, N=4096, K=14336 | bf16 | gemm_n4096_k14336 | TPU-Kernel | 主机输入到输出 | 是 |
| `gemm_trace_m64_n4096_k14336` | M=64, N=4096, K=14336 | bf16 | gemm_n4096_k14336 | TPU-Kernel | 主机输入到输出 | 补测 |
| `gemm_trace_m1_n256_k7168` | M=1, N=256, K=7168 | bf16 | gemm_n256_k7168 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m16_n256_k7168` | M=16, N=256, K=7168 | bf16 | gemm_n256_k7168 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m32_n256_k7168` | M=32, N=256, K=7168 | bf16 | gemm_n256_k7168 | TPU-Kernel | 输入在板上 | 是 |
| `gemm_trace_m80_n256_k7168` | M=80, N=256, K=7168 | bf16 | gemm_n256_k7168 | TPU-Kernel | 输入在板上 | 补测 |
| `gemm_trace_m901_n256_k7168` | M=901, N=256, K=7168 | bf16 | gemm_n256_k7168 | TPU-Kernel | 主机输入到输出 | 补测 |

## rmsnorm

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `rms_capacity_lo` | M=24, D=4080 | fp32 | prior_design | TPU-Kernel | 输入在板上 | 是 |
| `rms_capacity_hi` | M=24, D=4096 | fp32 | prior_design | TPU-Kernel | 输入在板上 | 是 |
| `rms_decode_tail` | M=7, D=4097 | fp16 | prior_design | TPU-Kernel | 输入在板上 | 是 |
| `rms_stream` | M=1024, D=4096 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `rmsnorm_trace_m1_d4096` | M=1, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m7_d4096` | M=7, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m16_d4096` | M=16, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 补测 |
| `rmsnorm_trace_m34_d4096` | M=34, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m64_d4096` | M=64, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m170_d4096` | M=170, D=4096, epsilon=1e-05 | bf16 | rmsnorm_h4096 | TPU-Kernel | 主机输入到输出 | 是 |
| `rmsnorm_trace_m1_d7168` | M=1, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m7_d7168` | M=7, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m18_d7168` | M=18, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 补测 |
| `rmsnorm_trace_m32_d7168` | M=32, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m64_d7168` | M=64, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `rmsnorm_trace_m539_d7168` | M=539, D=7168, epsilon=1e-05 | bf16 | rmsnorm_h7168 | TPU-Kernel | 主机输入到输出 | 补测 |

## ffn

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `ffn_small` | T=16, D=1024, I=3072 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `ffn_prefill` | T=128, D=4096, I=12288 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `ffn_decode` | T=1, D=4096, I=12288 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `ffn_tail` | T=65, D=1024, I=3073 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `ffn_tokens_1` | T=1, D=1024, I=3072 | fp16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `ffn_tokens_32` | T=32, D=1024, I=3072 | fp16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `ffn_tokens_64` | T=64, D=1024, I=3072 | fp16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |

## gqa_prefill

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `prefill_square` | Lq=256, Lk=256, Hq=32, Hkv=8, D=128, mask=causal_suffix | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `prefill_prefix` | Lq=128, Lk=2048, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `prefill_tail` | Lq=129, Lk=513, Hq=32, Hkv=8, D=128, mask=causal_suffix | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `prefill_noncausal` | Lq=257, Lk=257, Hq=16, Hkv=16, D=64, mask=full | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `gqa_trace_single_1` | Lq=1, Lk=1, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | gqa_ragged_prefill_causal_h32_kv8_d128 | TPU-Kernel | 主机输入到输出 | 补测 |
| `gqa_trace_single_7` | Lq=7, Lk=7, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | gqa_ragged_prefill_causal_h32_kv8_d128 | TPU-Kernel | 主机输入到输出 | 是 |
| `gqa_trace_single_18` | Lq=18, Lk=18, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | gqa_ragged_prefill_causal_h32_kv8_d128 | TPU-Kernel | 主机输入到输出 | 补测 |
| `gqa_trace_single_35` | Lq=35, Lk=35, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | gqa_ragged_prefill_causal_h32_kv8_d128 | TPU-Kernel | 主机输入到输出 | 是 |
| `gqa_trace_single_71` | Lq=71, Lk=71, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | gqa_ragged_prefill_causal_h32_kv8_d128 | TPU-Kernel | 主机输入到输出 | 是 |
| `gqa_heads_kv4` | Lq=128, Lk=512, Hq=32, Hkv=4, D=128, mask=causal_suffix | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `gqa_heads_kv8` | Lq=128, Lk=512, Hq=32, Hkv=8, D=128, mask=causal_suffix | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `gqa_heads_kv16` | Lq=128, Lk=512, Hq=32, Hkv=16, D=128, mask=causal_suffix | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `gqa_heads_kv32` | Lq=128, Lk=512, Hq=32, Hkv=32, D=128, mask=causal_suffix | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |

## paged_decode

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `decode_short` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=ordered | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_ragged` | Hq=32, Hkv=8, D=128, P=16, lengths=[63, 257, 1024, 2049], locality=scrambled | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_long` | Hq=32, Hkv=8, D=128, P=32, lengths=[8193], locality=scrambled | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_mixed_batch` | Hq=32, Hkv=8, D=128, P=32, lengths=[31, 32, 33, 255, 513, 1025, 2057, 4096], locality=scrambled | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `decode_p16_l127_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[127], locality=scrambled | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_p16_l512_ordered` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=ordered | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_p16_l512_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=scrambled | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_p16_l2048_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[2048], locality=scrambled | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `decode_p64_l512_ordered` | Hq=32, Hkv=8, D=128, P=64, lengths=[512], locality=ordered | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_p64_l512_scrambled` | Hq=32, Hkv=8, D=128, P=64, lengths=[512], locality=scrambled | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `decode_p64_l2048_scrambled` | Hq=32, Hkv=8, D=128, P=64, lengths=[2048], locality=scrambled | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `decode_trace_batch8_0` | Hq=32, Hkv=8, D=128, P=64, lengths=[3200, 2112, 4992, 6848, 18304, 2048, 2112, 1344], locality=scrambled, pool_pages=910 | bf16 | gqa_paged_decode_h32_kv8_d128_ps64 | TPU-Kernel | 主机输入到输出 | 补测 |
| `decode_trace_batch8_1` | Hq=32, Hkv=8, D=128, P=64, lengths=[2304, 1216, 4096, 5952, 17408, 1152, 1216, 448], locality=scrambled, pool_pages=839 | bf16 | gqa_paged_decode_h32_kv8_d128_ps64 | TPU-Kernel | 主机输入到输出 | 补测 |
| `decode_trace_batch8_2` | Hq=32, Hkv=8, D=128, P=64, lengths=[2688, 1600, 4480, 6336, 17792, 1536, 1600, 832], locality=scrambled, pool_pages=902 | bf16 | gqa_paged_decode_h32_kv8_d128_ps64 | TPU-Kernel | 主机输入到输出 | 补测 |

## gdn

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `gdn_prefill` | B=1, T=128, Hk=16, Hv=32, Dk=128, Dv=128 | fp32 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `gdn_decode` | B=4, T=1, Hk=16, Hv=32, Dk=128, Dv=128 | bf16_state_fp32 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_partial_chunk` | B=1, T=65, Hk=16, Hv=32, Dk=128, Dv=128 | bf16_state_fp32 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `gdn_wider_state` | B=2, T=17, Hk=4, Hv=8, Dk=128, Dv=256 | fp32 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_trace_decode_b1` | B=1, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_decode_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_trace_decode_b4` | B=4, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_decode_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_trace_decode_b8` | B=8, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_decode_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 补测 |
| `gdn_trace_decode_b16` | B=16, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_decode_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 补测 |
| `gdn_trace_prefill_t6` | B=1, T=6, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_prefill_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 补测 |
| `gdn_trace_prefill_t16` | B=1, T=16, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_prefill_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_trace_prefill_t49` | B=1, T=49, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_prefill_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 是 |
| `gdn_trace_prefill_t134` | B=1, T=134, Hk=4, Hv=8, Dk=128, Dv=128 | bf16_state_fp32 | gdn_prefill_qk4_v8_d128_k_last | TPU-Kernel | 主机输入到输出 | 补测 |

## moe

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `moe_balanced` | T=128, D=1024, I=512, E=16, K=4, routing=balanced | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `moe_decode` | T=8, D=2048, I=512, E=64, K=8, routing=balanced | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `moe_hot_experts` | T=129, D=2048, I=512, E=64, K=8, routing=hot | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `moe_full_expert_count` | T=32, D=2048, I=512, E=256, K=8, routing=balanced | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `moe_t16_balanced` | T=16, D=1024, I=512, E=16, K=4, routing=balanced | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `moe_t16_hot` | T=16, D=1024, I=512, E=16, K=4, routing=hot | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `moe_t64_balanced` | T=64, D=1024, I=512, E=16, K=4, routing=balanced | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `moe_t64_hot` | T=64, D=1024, I=512, E=16, K=4, routing=hot | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |

## w4a16

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `w4_decode` | M=1, N=4096, K=4096, G=128 | fp16_w4 | prior_design | RV | 主机输入到输出 | 是 |
| `w4_prefill` | M=32, N=4096, K=4096, G=128 | fp16_w4 | prior_design | RV | 主机输入到输出 | 是 |
| `w4_group_tail` | M=13, N=1025, K=4097, G=128 | fp16_w4 | prior_design | RV | 输入在板上 | 是 |
| `w4_small_group` | M=64, N=4096, K=4096, G=64 | fp16_w4 | prior_design | RV | 主机输入到输出 | 补测 |
| `w4_m1_n1024_k4096_g64` | M=1, N=1024, K=4096, G=64 | fp16_w4 | controlled | RV | 输入在板上 | 是 |
| `w4_m1_n1024_k4096_g128` | M=1, N=1024, K=4096, G=128 | fp16_w4 | controlled | RV | 输入在板上 | 是 |
| `w4_m16_n1024_k4096_g128` | M=16, N=1024, K=4096, G=128 | fp16_w4 | controlled | RV | 输入在板上 | 是 |
| `w4_m64_n1024_k4096_g128` | M=64, N=1024, K=4096, G=128 | fp16_w4 | controlled | RV | 输入在板上 | 补测 |

## conv2d

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `conv_stem` | B=1, Ci=3, Co=64, H=224, W=224, R=7, S=7, stride=2, pad=3, groups=1 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_residual` | B=1, Ci=64, Co=64, H=56, W=56, R=3, S=3, stride=1, pad=1, groups=1 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_batch` | B=8, Ci=128, Co=128, H=28, W=28, R=3, S=3, stride=1, pad=1, groups=1 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `conv_group_tail` | B=2, Ci=66, Co=70, H=57, W=55, R=3, S=3, stride=1, pad=1, groups=2 | fp16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_deepbench_0` | B=1, Ci=3, Co=64, H=108, W=108, R=3, S=3, stride=2, pad=1, groups=1 | fp16 | deepbench | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_deepbench_1` | B=1, Ci=64, Co=256, H=56, W=56, R=1, S=1, stride=2, pad=0, groups=1 | fp16 | deepbench | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_deepbench_2` | B=1, Ci=256, Co=256, H=14, W=14, R=3, S=3, stride=1, pad=1, groups=1 | fp16 | deepbench | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_deepbench_3` | B=1, Ci=192, Co=64, H=28, W=28, R=1, S=1, stride=1, pad=0, groups=1 | fp16 | deepbench | TPU-Kernel | 主机输入到输出 | 是 |
| `conv_deepbench_4` | B=1, Ci=512, Co=512, H=7, W=7, R=3, S=3, stride=1, pad=1, groups=1 | fp16 | deepbench | TPU-Kernel | 主机输入到输出 | 是 |

## mla_decode

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `mla_short` | H=16, R=512, Dr=64, P=16, lengths=[512], locality=ordered | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `mla_ragged` | H=16, R=512, Dr=64, P=32, lengths=[127, 1025, 4097], locality=scrambled | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `mla_long` | H=32, R=512, Dr=64, P=32, lengths=[16385], locality=scrambled | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `mla_trace_l8` | H=16, R=512, Dr=64, P=1, lengths=[8], locality=scrambled, scale=0.1352337747812271 | bf16 | mla_paged_decode_h16_ckv512_kpe64_ps1 | TPU-Kernel | 主机输入到输出 | 补测 |
| `mla_trace_l108` | H=16, R=512, Dr=64, P=1, lengths=[108], locality=scrambled, scale=0.1352337747812271 | bf16 | mla_paged_decode_h16_ckv512_kpe64_ps1 | TPU-Kernel | 主机输入到输出 | 是 |
| `mla_trace_l508` | H=16, R=512, Dr=64, P=1, lengths=[508], locality=scrambled, scale=0.1352337747812271 | bf16 | mla_paged_decode_h16_ckv512_kpe64_ps1 | TPU-Kernel | 主机输入到输出 | 是 |
| `mla_trace_l1008` | H=16, R=512, Dr=64, P=1, lengths=[1008], locality=scrambled, scale=0.1352337747812271 | bf16 | mla_paged_decode_h16_ckv512_kpe64_ps1 | TPU-Kernel | 主机输入到输出 | 是 |
| `mla_trace_l2708` | H=16, R=512, Dr=64, P=1, lengths=[2708], locality=scrambled, scale=0.1352337747812271 | bf16 | mla_paged_decode_h16_ckv512_kpe64_ps1 | TPU-Kernel | 主机输入到输出 | 补测 |

## csa_decode

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `csa_full` | H=16, D=512, Hi=16, Di=128, C=2048, S=4, K=512, W=128, mode=full, locality=all, A=0 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_reindex` | H=16, D=512, Hi=32, Di=128, C=8192, S=2, K=512, W=128, mode=reindex, locality=uniform, A=2048 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_reuse` | H=32, D=512, Hi=32, Di=128, C=8192, S=2, K=512, W=128, mode=reuse, locality=clustered, A=0 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_c512_full` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=full, locality=all, A=0 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_c512_reindex` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=reindex, locality=uniform, A=256 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_c512_reuse` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=reuse, locality=uniform, A=0 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `csa_c4096_full` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=full, locality=all, A=0 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `csa_c4096_reindex` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=reindex, locality=uniform, A=2048 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `csa_c4096_reuse` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=reuse, locality=uniform, A=0 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |

## msa_prefill

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `msa_boundary` | Lq=128, Lk=4096, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `msa_long` | Lq=129, Lk=16385, Hq=32, Hkv=2, D=128, Di=64, S=128, K=16 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `msa_small_blocks` | Lq=257, Lk=8193, Hq=16, Hkv=1, D=128, Di=64, S=64, K=32 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `msa_q64_k2048_s64_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=64, K=8 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `msa_q64_k2048_s128_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `msa_q129_k2049_s128_top8` | Lq=129, Lk=2049, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |
| `msa_q63_k2048_s128_top16` | Lq=63, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |

## mhc

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `mhc_decode` | T=1, D=5120, S=4 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `mhc_batch` | T=65, D=5120, S=4 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 是 |
| `mhc_tail` | T=257, D=5121, S=4 | bf16 | prior_design | TPU-Kernel | 主机输入到输出 | 补测 |
| `mhc_t8` | T=8, D=5120, S=4 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `mhc_t32` | T=32, D=5120, S=4 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 是 |
| `mhc_t128` | T=128, D=5120, S=4 | bf16 | controlled | TPU-Kernel | 主机输入到输出 | 补测 |

## add_rmsnorm

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `add_rmsnorm_trace_m1_d4096` | M=1, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m7_d4096` | M=7, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m16_d4096` | M=16, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 补测 |
| `add_rmsnorm_trace_m34_d4096` | M=34, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m64_d4096` | M=64, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m170_d4096` | M=170, D=4096, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h4096 | TPU-Kernel | 主机输入到输出 | 是 |
| `add_rmsnorm_trace_m1_d7168` | M=1, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m7_d7168` | M=7, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m18_d7168` | M=18, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 补测 |
| `add_rmsnorm_trace_m32_d7168` | M=32, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m64_d7168` | M=64, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 输入在板上 | 是 |
| `add_rmsnorm_trace_m539_d7168` | M=539, D=7168, epsilon=1e-05 | bf16 | fused_add_rmsnorm_h7168 | TPU-Kernel | 主机输入到输出 | 补测 |

## row_gather

| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |
| --- | --- | --- | --- | --- | --- | --- |
| `gather_m128_d128_ordered` | R=8192, M=128, D=128, locality=ordered | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m128_d128_scrambled` | R=8192, M=128, D=128, locality=scrambled | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m128_d128_hot` | R=8192, M=128, D=128, locality=hot | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d128_ordered` | R=8192, M=2048, D=128, locality=ordered | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d128_scrambled` | R=8192, M=2048, D=128, locality=scrambled | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d128_hot` | R=8192, M=2048, D=128, locality=hot | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m128_d1024_ordered` | R=8192, M=128, D=1024, locality=ordered | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m128_d1024_scrambled` | R=8192, M=128, D=1024, locality=scrambled | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m128_d1024_hot` | R=8192, M=128, D=1024, locality=hot | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d1024_ordered` | R=8192, M=2048, D=1024, locality=ordered | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d1024_scrambled` | R=8192, M=2048, D=1024, locality=scrambled | bf16 | controlled | RV | 输入在板上 | 是 |
| `gather_m2048_d1024_hot` | R=8192, M=2048, D=1024, locality=hot | bf16 | controlled | RV | 输入在板上 | 是 |
