# BM1690E 算子评测设计

本评测在 BM1690E 上记录 TileLang 算子的正确性和实板时延。公开形状给出推理中的矩阵宽度、请求长度和状态大小。控制组改动一个与执行直接相关的变量，例如 GEMM 的规约分块或 gather 的索引局部性。驻留程序使用单核。涉及多个设备阶段的实现按完整调用计量。

先导研究 `bm1690e_agent_cooptimization_20261116` 用 GEMM、RMSNorm、GQA 和 GDN 的八个形状检验调度搜索策略，并核对了部分引擎命令与周期。本库扩展了工作负载范围，统一输入验收、实板计时和失败记录。设备时间窗、跨引擎时基和外存事务仍需独立标定。

## 采用的公开评测形式

| 研究或工具 | 原评测的组织方式 | 本库中的对应项 |
| --- | --- | --- |
| FlashInfer-Bench | 分别登记接口定义、负载、实现和验收，按推理 trace 选择形状。 | 接口和形状独立登记。按数据集版本及 UUID 追溯轴与页长，重新生成样本并验收。 |
| DeepBench | 固定问题尺寸、布局、转置、卷积步长与填充，按实例和后端报告时间。 | 用固定权重扫 GEMM 的 `M`。卷积沿用五组服务推理形状，另测分组和尾部。 |
| KernelBench | 将单算子和子图分级，随机输入通过参考检查后再计时。 | 两份独立输入核对全部输出。登记失败项，成对比较只使用双方通过的用例。 |
| TritonBench | 多种实现接收同一组形状，逐配置报告时延和吞吐。 | GEMM 对照保持布局、精度、输入和逻辑工作量一致。结合时延报告逻辑工作率。 |
| MLPerf Inference | LoadGen 在规定场景下驱动请求，同时考核服务性能与模型质量。 | 本库以单次算子调用为计时单位。服务级评测另需请求和批调度记录及模型质量门槛。 |

借用的接口和形状保留来源版本。[FlashInfer-Bench 论文](https://arxiv.org/abs/2601.00227) · [FlashInfer 定义规范](https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/docs/flashinfer-trace/definition.mdx) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [KernelBench（ICML 2025）](https://proceedings.mlr.press/v267/ouyang25a.html) · [TritonBench GEMM](https://github.com/meta-pytorch/tritonbench/blob/1bf697fc6096acac88150e467665a03f937a813f/tritonbench/operators/gemm/operator.py) · [MLPerf Inference 规则](https://docs.mlcommons.org/inference/submission/)

## 算子选择与可验证主张

| 工作负载 | 执行约束 | 形状与变量 | 支持机制结论所需的证据 |
| --- | --- | --- | --- |
| GEMM | 投影和前馈矩阵乘。更多输入行提高权重复用。 | 固定权重形状和精度，扫描 `M`，另测长 K、窄 N 与三轴尾块。 | 同一输入切换 K 分块，比较驻留时延和逻辑 TFLOP/s。判断预取或重叠还需搬运量和引擎时间窗。 |
| RMSNorm | 行归约、共享增益和片上读写。 | 扫 BF16 宽 4,096/7,168 的行数，用 FP32 宽 4,080/4,096 和宽 4,097 的尾块检查布局。 | 用同宽曲线观察行级扩展。判断容量拐点需要核对生成程序的分配路径和外存流量。 |
| Add + RMSNorm | 残差加法与归约融合，有两份流式输入。 | 采用与 RMSNorm 对应的行数和宽度，固定舍入与 epsilon。 | 在同一计时口径下和未融合程序配对，核对中间张量写回。本库提供融合实现的时延基线。 |
| SwiGLU FFN | 三个投影、激活和中间精度转换。 | 固定权重形状，比较解码与 prefill 的 token 数，另测尾宽。 | 对照同一精度下融合前后的完整时延、设备调用次数和中间张量写回。 |
| GQA prefill | 序列长度决定矩阵规模，因果边界限定可访问的 KV，共享 KV 头可提高复用。 | 测单请求 trace、带前缀的 `Lq≪Lk`、非对齐长度及固定 `Hq` 下的 KV 头数。 | 固定掩码语义和输出精度，核对有效评分对、提交工作量和输出 O。 |
| Paged GQA decode | 每个请求只有少量 query 行，KV 页面可能分散存放。 | 比较页长 16/32/64、上下文长度、页局部性和变长批次，三个配置保留 trace 页池及各请求的页数。 | 核对有效 KV 行，计量布局转换和页 gather。固定形状切换顺序页表和打乱页表可检验局部性。 |
| Row gather | 用独立的行选择调用观察间接访存开销。 | 固定 8,192 行池，改变行宽及选取数量，测试顺序、均匀随机和热行索引。 | 逐位核对输出并计算逻辑字节数。外存带宽与缓存命中需要校准过的物理事务计数。 |
| GDN | 时间步依赖上一步状态，请求和头之间可以并行。 | 按 trace 和模型头数扫描批量及序列长度，包含非零初态和跨调用续算。 | 校验 token 输出和 FP32 末状态。用序列长度衡量递推开销，用批量衡量独立状态的并行扩展。 |
| MoE | 路由决定各专家的矩阵规模，并引入分发和加权汇总。 | 固定 token 数、专家数和 top-k，切换均衡与集中路由，另测更多专家和小批量。 | 核对各专家收到的 token 数、投影和加权输出。完整调用计入主机路由。 |
| W4A16 | 压缩权重减少读入字节，解包和反量化消耗设备资源。 | 测分组宽度 64/128、不同投影行数和奇数 K。RV 在设备端解包。 | 核对四位权重的位序和 FP16 反量化结果。与稠密 GEMM 比较时固定反量化后的权重，明确转换与计时边界。 |
| Conv2D | 空间窗口、通道分组和图像批量改变数据布局及打包开销。 | 覆盖 DeepBench 的 1×1、3×3、7×7，另测步长、分组与尾部。 | 完整调用包含 im2col。与原生卷积比较时固定输入、输出布局以及填充规则。 |
| MLA decode | value 复用压缩缓存中的 latent，评分还使用位置分量。 | 固定 `R=512,Dr=64`，扫描 trace 中的上下文长度，另测变长批次和更长缓存。 | 采用 trace 的缩放常数，按相同缓存语义比较逻辑读取量和完整时延。 |
| CSA 式 decode | Full、Reindex、Reuse 路径执行的索引和检索工作量不同。 | 固定压缩池和 top-k 的几何，改变候选范围，逐模式校验选中索引和 O。 | 跨模式比较需要候选覆盖同一胜出集合，并核对最终输出。本库按各自的登记输入报告时延。 |
| MSA 式 prefill | 每个 KV 组选择稀疏块，选块和主注意力的工作量随长度变化。 | 固定头布局，改变块长、top-k 和前缀，纳入部分可见的末块。 | 核对选中块与未来 token 隔离，结合可见 token 数和实际访存解释时延。 |
| mHC 混合 | 小系数矩阵混合多条宽残差流。 | 固定四路，扫描 token 数和宽度尾块，直接输入混合系数。 | 同时验收预混合和更新后的所有流。评测从已生成的系数开始。 |

GQA、分页、GDN 和 MLA 的建模依据分别见 [FlashAttention](https://arxiv.org/abs/2205.14135)、[PagedAttention](https://arxiv.org/abs/2309.06180)、[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 和 [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)。低位权重和前沿子图分别见 [GPTQ](https://arxiv.org/abs/2210.17323)、[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) 和 [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)。

## 算子语义与数值验收

- GEMM 以 FP32 累加，再转为登记的输出精度。SwiGLU 将 gate、up 投影以及进入 down 投影前的中间张量舍入到接口精度。MoE 按 logits 降序取 top-k，同分时按专家 ID 升序。选中的 logits 归一化后用于在 FP32 中加权汇总专家输出。
- RMSNorm 归约和缩放使用 FP32。Add + RMSNorm 先在 FP32 对两份输入求和，再应用同一公式，返回归一化结果。trace 对应的 epsilon 固定为 `1e-5`，较早控制组保留自己的 `1e-6`。
- GQA 的每组 query 共享一个 KV head，后缀因果查询 `i` 可读取 `j ≤ Lk − Lq + i`。分页用例只读取有效页表项覆盖的 token。MLA 拼接 latent 和位置分量计算评分，并使用登记的缩放常数。两种注意力都以稳定 softmax 加权得到 O。
- GDN 对每个请求和 value head 保持 FP32 状态。对第 `t` 步，先令 `S = alpha[t] * S`，再令 `S = S + beta[t] * (v[t] − S @ k[t]) ⊗ k[t]`。输出 `S @ q[t]` 和最后状态，初始状态输入保持原样。每个 value head 读所对应的 key head。
- W4A16 的偶数 K 位置取字节低半，奇数取高半，按组计算 `FP16((q − zero) * scale)`。设备参数使用等价的 UINT32 打包与 FP16 元数据。尾 K 的对齐填充用零激活遮蔽。Conv2D 使用 NCHW 输入输出、OIHW 权重，组间独立。
- CSA Full/Reindex 对候选行累积 index heads 的加权正部内积，选中后和局部窗口一起参加注意力。Reuse 接受已排序 ID。MSA 每个 query/KV 组只用可见 token 的索引内积计算块最大值，按分数及 ID 选择块，再执行块内注意力。mHC 返回预混合 `a @ X` 和流更新 `R @ X + b ⊗ u`。

CPU 参考由 PyTorch 独立计算，GDN 的参考在每步按接口约定使用 FP32 状态。验收检查所有输出的形状、类型和有限性。路由索引与 gather 结果逐位比较。其余输出同时满足逐元素容差 `atol + rtol × |reference|` 和张量 NRMSE 上限 0.02。每个种子都检查调用前后的输入摘要。分页尾槽、非法页、GDN 状态续算、W4 半字节、同分排序和未来 token 隔离另有边界用例。[验收代码](validation.py) · [边界回执](evidence/edges.json)

## 配置来源与采集范围

一条登记记录固定算子、形状、精度、布局和后端，并用种子 73 和 2026 生成两份输入。同形状下改变精度或访问分布时使用独立记录。控制组例如固定 gather 的行池和输出大小，改变索引局部性。实际线上请求的频率需要另行采集。[工作负载目录](WORKLOADS.md)

161 个配置中，有 62 个保留公开推理 trace 的轴，5 个复用 DeepBench 的卷积形状。首轮的 113 个实板配置涵盖全部 DeepBench 用例、同权重的 GEMM 行数扫描、分页局部性对照和 gather 的完整变量组合。补测登记了目录中剩余的 48 个配置，继续沿用相同的程序、输入和采集参数。各批次的采集计划和失败记录随结果归档。[实板结果](RESULTS.md)

- `trace_axes` 保存数据集版本、定义、UUID、原始轴和文件摘要。张量值在本库生成，GEMM 使用本库的转置 ABI，单请求 GQA 返回 O，MLA 使用紧凑页池，GDN 直接接收递推系数。
- `reference_geometry` 保存 DeepBench 的原始形状。`controlled` 和 `prior_design` 记录机制对照或原设计中的模型维度。
- CModel 验收覆盖完整目录。`board_panel` 标识首轮计划，补测在采集前另行登记。结果保留所有配置与尝试状态。同输入、同精度、同计时口径且均通过验收的程序方可配对。

模型配置提供权重宽度和头数等轴。请求大小、页表分布和状态值由各用例登记。

| 公开配置组 | 保留的官方模型轴 | 来源 |
| --- | --- | --- |
| FFN 4096/12288、GQA 32/8/128 | Qwen3-8B 的隐藏宽度、FFN 中间宽度和 Q/KV 头 | [固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| QK16/V32 的 GDN、256 专家 MoE | Qwen3.6-35B-A3B 的线性注意力头宽 128。专家层保留隐藏宽 2,048、中间宽 512、256 专家及 top-8 的几何 | [固定配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| mHC 四路、5120 宽及 CSA 式 512/128 | DeepSeek-V4.1-Flash 的公开流数、模型宽度、注意力宽度、索引宽度、top-512 和窗口 128。压缩池和候选数按机制实验指定 | [固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [CSA2 第 2.3 节](https://arxiv.org/html/2609.19969v1#S2.SS3) |

## 计时与利用率

**驻留同步**在加载模块、上传输入和分配输出后，使用 C++ `steady_clock` 测量发射到流同步返回的时延。每份输入预热 16 次，采集 64 次。

**完整调用**从 Python 主机张量开始，计入主机编排、各阶段的模块装卸、设备传输、设备执行和输出整理。每份输入预热 2 次，采集 7 次。两种口径都在计时前完成编译和 CPU 参考计算，并核对采样前及最后一次调用的输出。每个板卡进程还要通过运行前后的设备检查。

原始回执以 µs 保存，图表统一使用 ms。每块先取两个种子各自的中位数并等权平均，再取各块的中位数作为 P50。P10 和 P90 按原始样本的秩计算。配对实验在同块内按同一输入相除，再汇总各块的比值。跨日差异需要同程序复测来估计。CModel 只做数值验收。[时延图表](EVALUATIONS.md)

GEMM 的逻辑 TFLOP/s 使用 `2MNK`，gather 的逻辑 GB/s 使用选中输出的字节数。采集时关闭 profiler。报告逐引擎活跃率、重叠和物理带宽前，需要用矩阵、向量、连续与间接 DMA 校准事件覆盖、共同时间轴、时钟和事务字节。[Roofline 原文](https://escholarship.org/uc/item/5tz795vq)
