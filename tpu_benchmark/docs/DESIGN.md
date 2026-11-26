# BM1690E 算子基准设计

本基准比较同一板卡、同一输入下，TPU-Kernel 和 RV 执行一个算子调用的用时。算子覆盖矩阵计算、逐行归约、索引读写、状态递推和低位权重处理，可分别观察输入规模和访问方式变化时的时延。编译优化的单独效果需要同一后端的优化开关对照，设备单元利用率需要板卡计数器。

## 输入尺寸怎么选

161 个用例中，62 个选取 FlashInfer-Bench 的推理记录尺寸，5 个取自 DeepBench 卷积表，其余 94 个按模型配置、匹配对照和边界条件构造。公开记录提供真实调用出现过的尺寸，输入数值按用例和种子生成。用例改变多个参数时，测得的是该组参数的整体效果。统计结论限于表中的用例。[FlashInfer-Bench §3.2](https://arxiv.org/html/2601.00227v1#S3.SS2) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [用例清单](../catalog/workloads.jsonl)

## 为什么选这些算子

| 算子（用例数） | 选择依据与可比较的设置 |
| --- | --- |
| GEMM（20） | 投影层的用时取决于矩阵形状。固定 BF16 权重矩阵的形状，将输入行数从 1 扩到 256，每个权重元素可以服务更多行的乘加。另测长累加维度、分块尾部，并在 4 个相同输入用例中比较 K 分块 128 和 256。[Roofline](https://escholarship.org/uc/item/5tz795vq) |
| RMSNorm（16） | 平方均值归约与逐元素缩放覆盖计算密度较低的路径。固定行数和 FP32 精度比较宽度 4,080 与 4,096，另有固定行宽的 BF16 行数序列及宽度 4,097 的尾部用例。[RMSNorm](https://arxiv.org/abs/1910.07467) |
| Add + RMSNorm（12） | 12 个用例与 RMSNorm 的公开尺寸对应，行数、宽度、类型和 epsilon 相同。用例测量 FP32 残差相加及归一化，返回归一化结果。FlashInfer 的接口还原地写回残差和。[FlashInfer 残差归一化](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html) |
| SwiGLU FFN（7） | 两个上投影、乘性门控和下投影检验多个矩阵计算与逐元素操作的组合。在固定宽度及精度下扫描 token 数，另测 Qwen3-8B 的 4,096 → 12,288 宽度组合。[GLU Variants](https://arxiv.org/abs/2002.05202) · [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| GQA prefill（13） | 查询头共享键值头，键值张量大小和分组布局随共享比例变化。在同一序列长度和掩码下固定 32 个查询头，将键值头从 4 扩到 32。用方形和长前缀用例覆盖不同大小的稠密分数矩阵。[GQA](https://aclanthology.org/2023.emnlp-main.298/) · [注意力的访存分析](https://arxiv.org/abs/2205.14135) |
| Paged GQA decode（14） | 分页缓存同时涉及页表寻址、按索引取键值和注意力。在缓存长度为 512、精度和头配置相同的用例中比较 16 与 64 token 的页，以及顺序和打乱的页表。长度不齐的批次检验各请求的有效范围。[PagedAttention](https://arxiv.org/abs/2309.06180) · [实现](../operators/paged_decode.py) |
| Row gather（12） | 将 Paged GQA 使用的按索引取行单独测量。在固定表大小、行宽和取行数时，比较顺序访问、随机访问和重复读取少数行。改变行宽或取行数可检查数据量对一次调用的影响。[PagedAttention](https://arxiv.org/abs/2309.06180) · [实现](../operators/gather.py) |
| GDN（12） | 固定形状的 FP32 状态由每个 token 递推更新。固定头配置分别改变请求数和序列长度，另测宽状态与非整齐序列。输入提供初始状态，输出包含最终状态。基准覆盖论文 §3.1 的逐 token 递推，§3.3 的分块并行尚未实现。[Gated Delta Networks](https://arxiv.org/html/2412.06464v3#S3) |
| MoE（8） | 固定 token 数、专家数与每 token 选择的专家数，比较路由分散和集中时各专家负载变化带来的时延。另用 256 选 8 的配置覆盖较大的专家池。[稀疏 MoE](https://arxiv.org/abs/1701.06538) · [Qwen3.6 配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| W4A16（8） | 给定打包权重和分组量化参数，测量拆包、反量化与混合精度乘加。比较同形状下组宽 64 与 128，以及固定组宽下的输入行数。奇数 K 用例验证最后一个字节的半字节边界。[AWQ](https://arxiv.org/abs/2306.00978) · [实现](../operators/w4a16.py) |
| Conv2D（9） | 五项公开卷积尺寸覆盖多种滑窗大小和步长，另测输入通道尾部及分组卷积，考察通道布局和空间邻域对调用时间的影响。[DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [实现](../operators/conv2d.py) |
| MLA decode（8） | 潜变量缓存把键值压缩到低维分量，并单独存放位置分量。固定两部分宽度 512、64，用长度 8 到 2,708 的公开尺寸比较读缓存及注意力，再覆盖非整页和长缓存。[DeepSeek-V2 §2.1](https://arxiv.org/html/2405.04434v5#S2.SS1) · [实现](../operators/mla_decode.py) |
| CSA 式 decode（9） | 压缩缓存的选行可走全量检索、候选子集重检索或复用索引三条路径。`csa_c512_*` 和 `csa_c4096_*` 各组内固定缓存尺寸、取出行数和局部窗口，比较三条路径与注意力的总用时。缓存、候选行和复用行号由输入提供。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3) · [实现](../operators/csa.py) |
| MSA 式 prefill（7） | 每个键值头组保留查询所在的块，并按可见 token 的最高分挑选其余块。输入提供投影后的张量，注意力只访问入选块的可见 token。固定序列长度和选块数比较块长 64、128，另测部分可见的末块。[MiniMax Sparse Attention §3](https://arxiv.org/html/2606.13392v2#S3) · [实现](../operators/msa.py) |
| mHC 混合（6） | 在 4 条残差流、宽度 5,120 下改变 token 数，测量预混合和残差更新。计时前生成残差混合矩阵，矩阵的行和与列和在 FP32 舍入误差范围内均为 1。[mHC §4](https://arxiv.org/html/2512.24880v2#S4) · [DeepSeek-V4.1-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) |

## 哪些部分在板卡上执行

每种设备程序都从 TileLang `T.prim_func` 编译。目标参数 `tpu-programming-model` 选择 TPU-Kernel 或 RV，前者生成 TPU-Kernel 接口调用，后者生成 RV Tensor 指令接口调用。例如，行读取分别生成 `tpu_gdma_h_gather_S2S` 和 `rvt_dma_hgather`。下表列出主要步骤，主机填充、布局转换及输出整理也计入用时。[编译入口](../operators/common.py) · [目标选择](../../tilelang/engine/lower.py) · [行读取代码生成](../../src/target/codegen_tpukernel.cc)

| 算子 | 板卡上的计算 | 主机上的主要步骤 |
| --- | --- | --- |
| GEMM、RMSNorm、Add + RMSNorm、Row gather | 乘加、归约与缩放、读取索引行 | 切分过大的输入，核对行索引 |
| W4A16 | 拆包、反量化及矩阵乘加 | 准备打包权重和量化参数，按列切分投影 |
| SwiGLU FFN、MoE | 三个投影和 SwiGLU | MoE 的 Top-K 路由、分组和加权合并 |
| Conv2D | 分组 GEMM | 展开滑窗和还原输出布局 |
| GQA prefill、Paged GQA decode | GEMM 和 softmax，分页解码也在板卡上取 KV 行 | 缩放分数，应用因果掩码或把页表展开成行号 |
| MLA decode | GEMM 和 softmax，输出压缩空间中的结果 | 读取分页缓存，拼接内容和位置分量 |
| CSA 式 decode、MSA 式 prefill | 索引点积、入选行的注意力 | 选行或选块并取出 KV。CSA 的压缩缓存和分层候选池由输入提供 |
| GDN | 逐 token 状态递推 | 按请求、头和状态行整理张量 |
| mHC 混合 | 窄矩阵与残差流的乘加 | 拼接系数并将分支输出加回残差流 |

注意力基线把打分、softmax 和乘 V 分开执行。稀疏用例的计时包含主机选取。BM1690E 的 TPU-Kernel 路径目前拒绝设备 Top-K，这些用例的两种后端都由主机完成排序。W4A16 的 RV 路径在矩阵乘法中累加各组的结果，TPU-Kernel 路径通过单独的设备加法累加。[Top-K 可用性检查](../../tilelang/engine/lower.py) · [注意力实现](../operators/attention.py) · [W4A16 实现](../operators/w4a16.py)

## 怎么核对结果

种子 73 和 2026 为每个用例生成两份固定输入，两种后端共用这些张量。CModel 的输出与独立 PyTorch CPU 参考逐一比对。索引和取行输出逐位检查，其余浮点输出按精度检查逐元素误差，并在参考均方根大于零时检查归一化均方根误差，限定在 0.02 内。上板时核对同一后端的输入、参考值和生成程序，检查首末输出、输入是否改动和板卡状态。[检查代码](../validation.py) · [运行程序](../run/__init__.py)

两种后端另用构造输入检查 W4A16 半字节尾部、重复和越界索引、分页缓存末页、GDN 状态续算、CSA 分数相同的候选行、MSA 的因果边界与查询所在的块，以及 mHC 矩阵的行列和。这些检查在 CModel 中运行。结果的覆盖范围是用例清单给定的形状和精度。[边界检查](../check_edges.py)

## 分块和流水线

基准按代码中的规则选分块。大部分 FP16 和 BF16 GEMM 使用 `32 × 64 × 128`（M、N、K），短 K 和 FP32 GEMM 使用更小的块。RMSNorm 和 softmax 的行内分块分别最多 256 和 512 个元素。W4A16 的 M、N 分块均为 32，K 分块由权重的量化组宽决定。GEMM 表中的四个 K 分块对照把 128 改为 256，两组用时均保留。MSA 的选块长度属于算法输入。[GEMM 分块](../operators/gemm.py) · [归一化](../operators/norm.py) · [softmax](../operators/attention.py) · [W4A16](../operators/w4a16.py)

TPU 编译流程目前关闭通用软件流水线规划和注入，基准中的 K 循环是 `T.serial`，没有 `num_stages` 候选。仓库的 `AutoTuner.run_with_runner` 可以枚举显式候选，通过后端提供的编译、正确性检查和计时选出最快的有效配置。这套基准没有接入自动搜索，结果表给出固定实现和少量分块对照。[TPU 编译流程](../../tilelang/engine/phase.py) · [自动调优入口](../../tilelang/autotuner/__init__.py)

## 计时方法

1. **从调用算子到取回输出。** 先在电脑上准备输入，首次调用完成编译并核对输出。随后每次计时从电脑调用算子开始，到输出回到电脑为止。电脑端处理、板卡程序的加载和卸载、数据传输和板卡执行都计入用时。
2. **每份输入取中位数。** 先预热 5 次，再测 15 次。把用时从短到长排列，取第 8 个，减少个别特别慢或快的调用对结果的影响。[重复测量与中位数](https://google.github.io/benchmark/user_guide.html)
3. **两份输入的用时取平均。** TPU-Kernel 和 RV 测相同的两份输入。测第二份时交换两个后端的先后顺序。每个后端把两份输入各自的中位数取平均，以毫秒填入表格。补测时，采用两边都在同一批次通过检查的结果。

[运行步骤](../README.md) · [板卡用时](../EVALUATIONS.md)
