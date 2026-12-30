# BM1690E workload catalog

Each case ID identifies a shape, data type, and set of operator parameters. Pass the ID to `--case` or a section name to `--family`.

[Run the benchmark](../README.md) · [Device latency](../docs/EVALUATIONS.md) · [Workload selection](../docs/DESIGN.md#workload-selection)

[Matrix multiplication (GEMM)](#gemm) · [RMSNorm](#rmsnorm) · [SwiGLU feed-forward network](#ffn) · [GQA prefill](#gqa_prefill) · [Paged GQA decode](#paged_decode) · [Gated Delta Network (GDN) recurrence](#gdn) · [Mixture of experts (MoE)](#moe) · [W4A16 matrix multiplication](#w4a16) · [2D convolution (Conv2D)](#conv2d) · [MLA decode](#mla_decode) · [Compressed sparse attention (CSA) decode](#csa_decode) · [MiniMax Sparse Attention (MSA) prefill](#msa_prefill) · [mHC residual mixing](#mhc) · [Residual addition and RMSNorm](#add_rmsnorm) · [Row gather](#row_gather)

## gemm

An `M × K` input and a `K × N` weight matrix produce an `M × N` output.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `gemm_throughput` | M=256, N=4096, K=4096 | FP16 |
| `gemm_tail` | M=33, N=4097, K=4103 | FP16 |
| `gemm_prefill` | M=1024, N=4096, K=4096 | BF16 |
| `gemm_trace_m1_n4096_k4096` | M=1, N=4096, K=4096 | BF16 |
| `gemm_trace_m2_n4096_k4096` | M=2, N=4096, K=4096 | BF16 |
| `gemm_trace_m7_n4096_k4096` | M=7, N=4096, K=4096 | BF16 |
| `gemm_trace_m16_n4096_k4096` | M=16, N=4096, K=4096 | BF16 |
| `gemm_trace_m32_n4096_k4096` | M=32, N=4096, K=4096 | BF16 |
| `gemm_trace_m64_n4096_k4096` | M=64, N=4096, K=4096 | BF16 |
| `gemm_trace_m128_n4096_k4096` | M=128, N=4096, K=4096 | BF16 |
| `gemm_trace_m256_n4096_k4096` | M=256, N=4096, K=4096 | BF16 |
| `gemm_trace_m1_n4096_k14336` | M=1, N=4096, K=14336 | BF16 |
| `gemm_trace_m7_n4096_k14336` | M=7, N=4096, K=14336 | BF16 |
| `gemm_trace_m32_n4096_k14336` | M=32, N=4096, K=14336 | BF16 |
| `gemm_trace_m64_n4096_k14336` | M=64, N=4096, K=14336 | BF16 |
| `gemm_trace_m1_n256_k7168` | M=1, N=256, K=7168 | BF16 |
| `gemm_trace_m16_n256_k7168` | M=16, N=256, K=7168 | BF16 |
| `gemm_trace_m32_n256_k7168` | M=32, N=256, K=7168 | BF16 |
| `gemm_trace_m80_n256_k7168` | M=80, N=256, K=7168 | BF16 |
| `gemm_trace_m901_n256_k7168` | M=901, N=256, K=7168 | BF16 |

## rmsnorm

Each of the `M` rows has `D` elements. The kernel adds `epsilon` to the mean square before taking the reciprocal square root.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `rms_capacity_lo` | M=24, D=4080 | FP32 |
| `rms_capacity_hi` | M=24, D=4096 | FP32 |
| `rms_decode_tail` | M=7, D=4097 | FP16 |
| `rms_stream` | M=1024, D=4096 | BF16 |
| `rmsnorm_trace_m1_d4096` | M=1, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m7_d4096` | M=7, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m16_d4096` | M=16, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m34_d4096` | M=34, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m64_d4096` | M=64, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m170_d4096` | M=170, D=4096, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m1_d7168` | M=1, D=7168, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m7_d7168` | M=7, D=7168, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m18_d7168` | M=18, D=7168, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m32_d7168` | M=32, D=7168, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m64_d7168` | M=64, D=7168, epsilon=1e-05 | BF16 |
| `rmsnorm_trace_m539_d7168` | M=539, D=7168, epsilon=1e-05 | BF16 |

## ffn

`T` counts tokens. `D` and `I` are the input and intermediate widths.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `ffn_small` | T=16, D=1024, I=3072 | FP16 |
| `ffn_prefill` | T=128, D=4096, I=12288 | BF16 |
| `ffn_decode` | T=1, D=4096, I=12288 | BF16 |
| `ffn_tail` | T=65, D=1024, I=3073 | FP16 |
| `ffn_tokens_1` | T=1, D=1024, I=3072 | FP16 |
| `ffn_tokens_32` | T=32, D=1024, I=3072 | FP16 |
| `ffn_tokens_64` | T=64, D=1024, I=3072 | FP16 |

## gqa_prefill

`Lq` and `Lk` are the query and key/value sequence lengths. `Hq` query heads share `Hkv` key/value heads of width `D`. The mask allows each query to attend to its causal prefix with queries aligned to the end of the keys (`causal_suffix`) or to all keys (`full`).

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `prefill_square` | Lq=256, Lk=256, Hq=32, Hkv=8, D=128, mask=causal_suffix | FP16 |
| `prefill_prefix` | Lq=128, Lk=2048, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `prefill_tail` | Lq=129, Lk=513, Hq=32, Hkv=8, D=128, mask=causal_suffix | FP16 |
| `prefill_noncausal` | Lq=257, Lk=257, Hq=16, Hkv=16, D=64, mask=full | BF16 |
| `gqa_trace_single_1` | Lq=1, Lk=1, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_trace_single_7` | Lq=7, Lk=7, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_trace_single_18` | Lq=18, Lk=18, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_trace_single_35` | Lq=35, Lk=35, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_trace_single_71` | Lq=71, Lk=71, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_heads_kv4` | Lq=128, Lk=512, Hq=32, Hkv=4, D=128, mask=causal_suffix | BF16 |
| `gqa_heads_kv8` | Lq=128, Lk=512, Hq=32, Hkv=8, D=128, mask=causal_suffix | BF16 |
| `gqa_heads_kv16` | Lq=128, Lk=512, Hq=32, Hkv=16, D=128, mask=causal_suffix | BF16 |
| `gqa_heads_kv32` | Lq=128, Lk=512, Hq=32, Hkv=32, D=128, mask=causal_suffix | BF16 |

## paged_decode

Each request has one query. `lengths` lists the cached token counts. The pool holds `pool_pages` pages of `P` tokens each in logical order (`ordered`) or a shuffled order (`scrambled`). `Hq` and `Hkv` count query and key/value heads of width `D`.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `decode_short` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=ordered | FP16 |
| `decode_ragged` | Hq=32, Hkv=8, D=128, P=16, lengths=[63, 257, 1024, 2049], locality=scrambled | BF16 |
| `decode_long` | Hq=32, Hkv=8, D=128, P=32, lengths=[8193], locality=scrambled | FP16 |
| `decode_mixed_batch` | Hq=32, Hkv=8, D=128, P=32, lengths=[31, 32, 33, 255, 513, 1025, 2057, 4096], locality=scrambled | BF16 |
| `decode_p16_l127_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[127], locality=scrambled | BF16 |
| `decode_p16_l512_ordered` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=ordered | BF16 |
| `decode_p16_l512_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[512], locality=scrambled | BF16 |
| `decode_p16_l2048_scrambled` | Hq=32, Hkv=8, D=128, P=16, lengths=[2048], locality=scrambled | BF16 |
| `decode_p64_l512_ordered` | Hq=32, Hkv=8, D=128, P=64, lengths=[512], locality=ordered | BF16 |
| `decode_p64_l512_scrambled` | Hq=32, Hkv=8, D=128, P=64, lengths=[512], locality=scrambled | BF16 |
| `decode_p64_l2048_scrambled` | Hq=32, Hkv=8, D=128, P=64, lengths=[2048], locality=scrambled | BF16 |
| `decode_trace_batch8_0` | Hq=32, Hkv=8, D=128, P=64, lengths=[3200, 2112, 4992, 6848, 18304, 2048, 2112, 1344], locality=scrambled, pool_pages=910 | BF16 |
| `decode_trace_batch8_1` | Hq=32, Hkv=8, D=128, P=64, lengths=[2304, 1216, 4096, 5952, 17408, 1152, 1216, 448], locality=scrambled, pool_pages=839 | BF16 |
| `decode_trace_batch8_2` | Hq=32, Hkv=8, D=128, P=64, lengths=[2688, 1600, 4480, 6336, 17792, 1536, 1600, 832], locality=scrambled, pool_pages=902 | BF16 |

## gdn

`B` requests each contain `T` tokens. `Hk` and `Hv` count key and value heads. `Dk` and `Dv` give their respective widths.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `gdn_prefill` | B=1, T=128, Hk=16, Hv=32, Dk=128, Dv=128 | FP32 |
| `gdn_decode` | B=4, T=1, Hk=16, Hv=32, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_partial_chunk` | B=1, T=65, Hk=16, Hv=32, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_wider_state` | B=2, T=17, Hk=4, Hv=8, Dk=128, Dv=256 | FP32 |
| `gdn_trace_decode_b1` | B=1, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_decode_b4` | B=4, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_decode_b8` | B=8, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_decode_b16` | B=16, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_prefill_t6` | B=1, T=6, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_prefill_t16` | B=1, T=16, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_prefill_t49` | B=1, T=49, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |
| `gdn_trace_prefill_t134` | B=1, T=134, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 inputs, FP32 state |

## moe

Each of the `T` tokens selects `K` of `E` experts. Routing distributes tokens across experts (`balanced`) or concentrates them on a few experts (`hot`). `D` and `I` are the input and intermediate widths.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `moe_balanced` | T=128, D=1024, I=512, E=16, K=4, routing=balanced | FP16 |
| `moe_decode` | T=8, D=2048, I=512, E=64, K=8, routing=balanced | BF16 |
| `moe_hot_experts` | T=129, D=2048, I=512, E=64, K=8, routing=hot | BF16 |
| `moe_full_expert_count` | T=32, D=2048, I=512, E=256, K=8, routing=balanced | FP16 |
| `moe_t16_balanced` | T=16, D=1024, I=512, E=16, K=4, routing=balanced | BF16 |
| `moe_t16_hot` | T=16, D=1024, I=512, E=16, K=4, routing=hot | BF16 |
| `moe_t64_balanced` | T=64, D=1024, I=512, E=16, K=4, routing=balanced | BF16 |
| `moe_t64_hot` | T=64, D=1024, I=512, E=16, K=4, routing=hot | BF16 |

## w4a16

The input has `M` rows and the output has `N` columns. Groups of `G` weights along the reduction dimension `K` share quantization parameters.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `w4_decode` | M=1, N=4096, K=4096, G=128 | FP16 activations, 4-bit weights |
| `w4_prefill` | M=32, N=4096, K=4096, G=128 | FP16 activations, 4-bit weights |
| `w4_group_tail` | M=13, N=1025, K=4097, G=128 | FP16 activations, 4-bit weights |
| `w4_small_group` | M=64, N=4096, K=4096, G=64 | FP16 activations, 4-bit weights |
| `w4_m1_n1024_k4096_g64` | M=1, N=1024, K=4096, G=64 | FP16 activations, 4-bit weights |
| `w4_m1_n1024_k4096_g128` | M=1, N=1024, K=4096, G=128 | FP16 activations, 4-bit weights |
| `w4_m16_n1024_k4096_g128` | M=16, N=1024, K=4096, G=128 | FP16 activations, 4-bit weights |
| `w4_m64_n1024_k4096_g128` | M=64, N=1024, K=4096, G=128 | FP16 activations, 4-bit weights |

## conv2d

`B` images have height `H`, width `W`, and `Ci` input channels. An `R × S` kernel produces `Co` output channels. `stride`, `pad`, and `groups` specify the stride, padding, and number of channel groups.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `conv_stem` | B=1, Ci=3, Co=64, H=224, W=224, R=7, S=7, stride=2, pad=3, groups=1 | FP16 |
| `conv_residual` | B=1, Ci=64, Co=64, H=56, W=56, R=3, S=3, stride=1, pad=1, groups=1 | BF16 |
| `conv_batch` | B=8, Ci=128, Co=128, H=28, W=28, R=3, S=3, stride=1, pad=1, groups=1 | BF16 |
| `conv_group_tail` | B=2, Ci=66, Co=70, H=57, W=55, R=3, S=3, stride=1, pad=1, groups=2 | FP16 |
| `conv_deepbench_0` | B=1, Ci=3, Co=64, H=108, W=108, R=3, S=3, stride=2, pad=1, groups=1 | FP16 |
| `conv_deepbench_1` | B=1, Ci=64, Co=256, H=56, W=56, R=1, S=1, stride=2, pad=0, groups=1 | FP16 |
| `conv_deepbench_2` | B=1, Ci=256, Co=256, H=14, W=14, R=3, S=3, stride=1, pad=1, groups=1 | FP16 |
| `conv_deepbench_3` | B=1, Ci=192, Co=64, H=28, W=28, R=1, S=1, stride=1, pad=0, groups=1 | FP16 |
| `conv_deepbench_4` | B=1, Ci=512, Co=512, H=7, W=7, R=3, S=3, stride=1, pad=1, groups=1 | FP16 |

## mla_decode

`H` counts query heads. `R` and `Dr` are the latent and positional widths. `lengths` lists the cached token counts. The pool holds `pool_pages` pages of `P` tokens in logical order (`ordered`) or shuffled order (`scrambled`). `scale` multiplies the attention scores.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `mla_short` | H=16, R=512, Dr=64, P=16, lengths=[512], locality=ordered | BF16 |
| `mla_ragged` | H=16, R=512, Dr=64, P=32, lengths=[127, 1025, 4097], locality=scrambled | BF16 |
| `mla_long` | H=32, R=512, Dr=64, P=32, lengths=[16385], locality=scrambled | BF16 |
| `mla_trace_l8` | H=16, R=512, Dr=64, P=1, lengths=[8], locality=scrambled, scale=0.1352337747812271 | BF16 |
| `mla_trace_l108` | H=16, R=512, Dr=64, P=1, lengths=[108], locality=scrambled, scale=0.1352337747812271 | BF16 |
| `mla_trace_l508` | H=16, R=512, Dr=64, P=1, lengths=[508], locality=scrambled, scale=0.1352337747812271 | BF16 |
| `mla_trace_l1008` | H=16, R=512, Dr=64, P=1, lengths=[1008], locality=scrambled, scale=0.1352337747812271 | BF16 |
| `mla_trace_l2708` | H=16, R=512, Dr=64, P=1, lengths=[2708], locality=scrambled, scale=0.1352337747812271 | BF16 |

## csa_decode

Attention uses `H` heads of width `D`. The indexer uses `Hi` heads of width `Di`. The cache has `C` rows and compression ratio `S`. Attention combines `K` selected rows with a local window of `W` tokens. Selection searches the entire cache (`full`), searches `A` candidates (`reindex`), or reuses supplied row IDs (`reuse`). Reused IDs are contiguous (`clustered`) or sampled uniformly (`uniform`).

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `csa_full` | H=16, D=512, Hi=16, Di=128, C=2048, S=4, K=512, W=128, mode=full, locality=all, A=0 | BF16 |
| `csa_reindex` | H=16, D=512, Hi=32, Di=128, C=8192, S=2, K=512, W=128, mode=reindex, locality=uniform, A=2048 | BF16 |
| `csa_reuse` | H=32, D=512, Hi=32, Di=128, C=8192, S=2, K=512, W=128, mode=reuse, locality=clustered, A=0 | BF16 |
| `csa_c512_full` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=full, locality=all, A=0 | BF16 |
| `csa_c512_reindex` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=reindex, locality=uniform, A=256 | BF16 |
| `csa_c512_reuse` | H=16, D=512, Hi=16, Di=128, C=512, S=4, K=128, W=128, mode=reuse, locality=uniform, A=0 | BF16 |
| `csa_c4096_full` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=full, locality=all, A=0 | BF16 |
| `csa_c4096_reindex` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=reindex, locality=uniform, A=2048 | BF16 |
| `csa_c4096_reuse` | H=16, D=512, Hi=16, Di=128, C=4096, S=4, K=128, W=128, mode=reuse, locality=uniform, A=0 | BF16 |

## msa_prefill

`Lq` and `Lk` are the query and key/value sequence lengths. `Hq` and `Hkv` count the corresponding heads. `D` and `Di` are the attention and indexer widths. Each query selects up to `K` blocks of `S` tokens.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `msa_boundary` | Lq=128, Lk=4096, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | BF16 |
| `msa_long` | Lq=129, Lk=16385, Hq=32, Hkv=2, D=128, Di=64, S=128, K=16 | BF16 |
| `msa_small_blocks` | Lq=257, Lk=8193, Hq=16, Hkv=1, D=128, Di=64, S=64, K=32 | BF16 |
| `msa_q64_k2048_s64_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=64, K=8 | BF16 |
| `msa_q64_k2048_s128_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | BF16 |
| `msa_q129_k2049_s128_top8` | Lq=129, Lk=2049, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | BF16 |
| `msa_q63_k2048_s128_top16` | Lq=63, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | BF16 |

## mhc

Each of the `T` tokens has `S` residual streams of width `D`. The mixing matrix indexes the input stream first and the output stream second.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `mhc_decode` | T=1, D=5120, S=4 | BF16 |
| `mhc_batch` | T=65, D=5120, S=4 | BF16 |
| `mhc_tail` | T=257, D=5121, S=4 | BF16 |
| `mhc_t8` | T=8, D=5120, S=4 | BF16 |
| `mhc_t32` | T=32, D=5120, S=4 | BF16 |
| `mhc_t128` | T=128, D=5120, S=4 | BF16 |

## add_rmsnorm

The kernel returns the normalized output and the updated residual. Each of the `M` rows has `D` elements. `epsilon` stabilizes normalization.

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `add_rmsnorm_trace_m1_d4096` | M=1, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m7_d4096` | M=7, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m16_d4096` | M=16, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m34_d4096` | M=34, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m64_d4096` | M=64, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m170_d4096` | M=170, D=4096, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m1_d7168` | M=1, D=7168, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m7_d7168` | M=7, D=7168, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m18_d7168` | M=18, D=7168, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m32_d7168` | M=32, D=7168, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m64_d7168` | M=64, D=7168, epsilon=1e-05 | BF16 |
| `add_rmsnorm_trace_m539_d7168` | M=539, D=7168, epsilon=1e-05 | BF16 |

## row_gather

The kernel reads `M` rows of width `D` from a table of `R` rows. Indices select rows in order (`ordered`), at random (`scrambled`), or repeatedly from the first 64 rows (`hot`).

| Case ID | Shape and parameters | Data type |
| --- | --- | --- |
| `gather_m128_d128_ordered` | R=8192, M=128, D=128, locality=ordered | BF16 |
| `gather_m128_d128_scrambled` | R=8192, M=128, D=128, locality=scrambled | BF16 |
| `gather_m128_d128_hot` | R=8192, M=128, D=128, locality=hot | BF16 |
| `gather_m2048_d128_ordered` | R=8192, M=2048, D=128, locality=ordered | BF16 |
| `gather_m2048_d128_scrambled` | R=8192, M=2048, D=128, locality=scrambled | BF16 |
| `gather_m2048_d128_hot` | R=8192, M=2048, D=128, locality=hot | BF16 |
| `gather_m128_d1024_ordered` | R=8192, M=128, D=1024, locality=ordered | BF16 |
| `gather_m128_d1024_scrambled` | R=8192, M=128, D=1024, locality=scrambled | BF16 |
| `gather_m128_d1024_hot` | R=8192, M=128, D=1024, locality=hot | BF16 |
| `gather_m2048_d1024_ordered` | R=8192, M=2048, D=1024, locality=ordered | BF16 |
| `gather_m2048_d1024_scrambled` | R=8192, M=2048, D=1024, locality=scrambled | BF16 |
| `gather_m2048_d1024_hot` | R=8192, M=2048, D=1024, locality=hot | BF16 |

[Workload shapes and sources](workloads.jsonl) · [Input and output definitions](definitions.json)
