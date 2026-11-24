# 算子用例目录

共 161 个用例。每个用例固定一组输入尺寸、数据类型和算子参数。选好以后，把用例名传给 `--case`。可以按同一个用例名查板卡用时。[测试结果](../EVALUATIONS.md) · [尺寸怎么选](../docs/DESIGN.md#输入尺寸怎么选)

| 算子 | 用例数 |
| --- | ---: |
| [GEMM](#gemm) | 20 |
| [RMSNorm](#rmsnorm) | 16 |
| [SwiGLU FFN](#ffn) | 7 |
| [GQA prefill](#gqa_prefill) | 13 |
| [Paged GQA decode](#paged_decode) | 14 |
| [GDN](#gdn) | 12 |
| [MoE](#moe) | 8 |
| [W4A16](#w4a16) | 8 |
| [Conv2D](#conv2d) | 9 |
| [MLA decode](#mla_decode) | 8 |
| [CSA-style decode](#csa_decode) | 9 |
| [MSA-style prefill](#msa_prefill) | 7 |
| [mHC mixing](#mhc) | 6 |
| [Add + RMSNorm](#add_rmsnorm) | 12 |
| [Row gather](#row_gather) | 12 |

## gemm

`M` 是输入行数，`N` 是输出列数，`K` 是每个输出元素累加的长度。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`M` 是行数，`D` 是每行的元素数，`epsilon` 是归一化时防止除零的小常数。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`T` 是 token 数，`D` 是输入宽度，`I` 是中间层宽度。

| 用例名 | 输入尺寸和参数 | 数据类型 |
| --- | --- | --- |
| `ffn_small` | T=16, D=1024, I=3072 | FP16 |
| `ffn_prefill` | T=128, D=4096, I=12288 | BF16 |
| `ffn_decode` | T=1, D=4096, I=12288 | BF16 |
| `ffn_tail` | T=65, D=1024, I=3073 | FP16 |
| `ffn_tokens_1` | T=1, D=1024, I=3072 | FP16 |
| `ffn_tokens_32` | T=32, D=1024, I=3072 | FP16 |
| `ffn_tokens_64` | T=64, D=1024, I=3072 | FP16 |

## gqa_prefill

`Lq` 和 `Lk` 分别是查询和键值的序列长度。`Hq` 和 `Hkv` 是各自的头数，`D` 是每个头的宽度。`mask` 允许查询读取当前位置及更早位置（`causal_suffix`）或整个序列（`full`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`lengths` 列出各请求缓存的 token 数，`P` 是每页容纳的 token 数，`pool_pages` 是缓存总页数。`Hq` 和 `Hkv` 分别是查询头数和键值头数，`D` 是每个头的宽度。页按顺序放置（`ordered`）或打乱位置（`scrambled`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`B` 是请求数，`T` 是每个请求的 token 数。`Hk` 和 `Hv` 分别是键头数和值头数，`Dk` 和 `Dv` 是对应的头宽度。

| 用例名 | 输入尺寸和参数 | 数据类型 |
| --- | --- | --- |
| `gdn_prefill` | B=1, T=128, Hk=16, Hv=32, Dk=128, Dv=128 | FP32 |
| `gdn_decode` | B=4, T=1, Hk=16, Hv=32, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_partial_chunk` | B=1, T=65, Hk=16, Hv=32, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_wider_state` | B=2, T=17, Hk=4, Hv=8, Dk=128, Dv=256 | FP32 |
| `gdn_trace_decode_b1` | B=1, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_decode_b4` | B=4, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_decode_b8` | B=8, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_decode_b16` | B=16, T=1, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_prefill_t6` | B=1, T=6, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_prefill_t16` | B=1, T=16, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_prefill_t49` | B=1, T=49, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |
| `gdn_trace_prefill_t134` | B=1, T=134, Hk=4, Hv=8, Dk=128, Dv=128 | BF16 输入，FP32 状态 |

## moe

`T` 是 token 数，`D` 和 `I` 是输入和中间层宽度。`E` 是专家总数，`K` 是每个 token 选择的专家数。各 token 分散到多个专家（`balanced`），或集中到少数专家（`hot`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`M` 是输入行数，`N` 是输出列数，`K` 是每个输出元素累加的长度。沿 `K` 维每 `G` 个权重共用一组量化参数。

| 用例名 | 输入尺寸和参数 | 数据类型 |
| --- | --- | --- |
| `w4_decode` | M=1, N=4096, K=4096, G=128 | FP16 激活，4 位权重 |
| `w4_prefill` | M=32, N=4096, K=4096, G=128 | FP16 激活，4 位权重 |
| `w4_group_tail` | M=13, N=1025, K=4097, G=128 | FP16 激活，4 位权重 |
| `w4_small_group` | M=64, N=4096, K=4096, G=64 | FP16 激活，4 位权重 |
| `w4_m1_n1024_k4096_g64` | M=1, N=1024, K=4096, G=64 | FP16 激活，4 位权重 |
| `w4_m1_n1024_k4096_g128` | M=1, N=1024, K=4096, G=128 | FP16 激活，4 位权重 |
| `w4_m16_n1024_k4096_g128` | M=16, N=1024, K=4096, G=128 | FP16 激活，4 位权重 |
| `w4_m64_n1024_k4096_g128` | M=64, N=1024, K=4096, G=128 | FP16 激活，4 位权重 |

## conv2d

`B` 是图像数，`Ci` 和 `Co` 是输入和输出通道数。`H`、`W` 是输入高宽，`R`、`S` 是卷积核高宽。`stride`、`pad` 和 `groups` 分别表示步长、填充和分组数。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`H` 是查询头数，`R` 和 `Dr` 分别是压缩分量和位置分量的宽度。`P` 是每页容纳的 token 数，`lengths` 列出各请求的缓存长度，`pool_pages` 是缓存总页数。`scale` 是注意力分数的缩放系数。页按顺序放置（`ordered`）或打乱位置（`scrambled`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`H`、`D` 是注意力头数和头宽度，`Hi`、`Di` 是检索用的头数和头宽度。`C` 是压缩缓存行数，`S` 记录压缩比例，`K` 是要取的缓存行数，`W` 是局部窗口长度。全量检索（`full`）搜索整个缓存，部分检索（`reindex`）从 `A` 个候选中选取，复用（`reuse`）直接使用已有的行号。行号可以相邻（`clustered`）或均匀抽取（`uniform`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`Lq`、`Lk` 分别是查询和键值的序列长度，`Hq`、`Hkv` 是头数。`D` 和 `Di` 是注意力和检索的宽度，`S` 是每个块的 token 数，`K` 是选取的块数。

| 用例名 | 输入尺寸和参数 | 数据类型 |
| --- | --- | --- |
| `msa_boundary` | Lq=128, Lk=4096, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | BF16 |
| `msa_long` | Lq=129, Lk=16385, Hq=32, Hkv=2, D=128, Di=64, S=128, K=16 | BF16 |
| `msa_small_blocks` | Lq=257, Lk=8193, Hq=16, Hkv=1, D=128, Di=64, S=64, K=32 | BF16 |
| `msa_q64_k2048_s64_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=64, K=8 | BF16 |
| `msa_q64_k2048_s128_top8` | Lq=64, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | BF16 |
| `msa_q129_k2049_s128_top8` | Lq=129, Lk=2049, Hq=16, Hkv=1, D=128, Di=64, S=128, K=8 | BF16 |
| `msa_q63_k2048_s128_top16` | Lq=63, Lk=2048, Hq=16, Hkv=1, D=128, Di=64, S=128, K=16 | BF16 |

## mhc

`T` 是 token 数，`S` 是残差流条数，`D` 是每条流的宽度。

| 用例名 | 输入尺寸和参数 | 数据类型 |
| --- | --- | --- |
| `mhc_decode` | T=1, D=5120, S=4 | BF16 |
| `mhc_batch` | T=65, D=5120, S=4 | BF16 |
| `mhc_tail` | T=257, D=5121, S=4 | BF16 |
| `mhc_t8` | T=8, D=5120, S=4 | BF16 |
| `mhc_t32` | T=32, D=5120, S=4 | BF16 |
| `mhc_t128` | T=128, D=5120, S=4 | BF16 |

## add_rmsnorm

`M` 是行数，`D` 是每行的元素数，`epsilon` 是归一化时防止除零的小常数。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

`R` 是总行数，`M` 是要取的行数，`D` 是每行的元素数。按顺序取行（`ordered`）、随机取行（`scrambled`）或反复取少数常用行（`hot`）。

| 用例名 | 输入尺寸和参数 | 数据类型 |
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

脚本读取 JSON 清单里的尺寸和参数。清单的 `origin` 字段保存了尺寸的出处。[用例数据](workloads.jsonl) · [输入和输出定义](definitions.json)
