# BM1690E 算子评测设计

本评测检验 AI 编译器能否在相同接口和精度下缩短算子调用，以及收益是否来自矩阵调度、访存布局、索引处理或跨阶段融合。在 BM1690E 上先建立单核基线。控制组扫描与执行机制直接相关的轴，公开模型形状用于检验结果在代表性输入尺寸上的适用范围。

原 `bm1690e_agent_cooptimization_20261116` 研究用 GEMM、RMSNorm、GQA 和 GDN 的八个冻结形状检验搜索策略，结论的适用范围是这四族的受控调度。其资源验收核对了部分逐引擎命令和周期，完整设备时间窗、跨引擎时基和外存事务仍需标定。扩展为算子基准时，主要补齐公开形状来源、跨算子一致的调用和失败分母，以及可配对的比较条件。首轮结果保留单算子机制试验的结论范围。

## 采用的公开评测形式

| 研究或工具 | 原评测的组织方式 | 本库中的对应项 |
| --- | --- | --- |
| FlashInfer-Bench | 定义固定参考语义和张量轴，workload 将轴绑定到具体输入，solution 与环境绑定，evaluation 保存正确性和计时。生产输入随服役系统采集并按性能相关变量去重。 | [定义](definitions.json)和[工作负载 JSONL](workloads.jsonl)分离。借用已发布的轴与页长，按原数据集版本和 UUID 追溯。BM1690E 重新生成数值样本并独立验收。 |
| DeepBench | 固定 GEMM 的 `M,N,K`、转置，或卷积的批量、空间、通道、卷积窗口、padding 和 stride。按问题实例和后端展示时间。 | 按同一权重尺寸扫 GEMM 的 `M`。卷积继承若干 server inference 元组，额外保留分组和边缘尺寸，按原始形状逐行展示。 |
| KernelBench | 单一算子和可融合子图分级。同一 PyTorch 合同测试随机输入，在输出通过后计算性能。 | 原语与子图分别展示。两份数值样本、独立 CPU 参考、多输出验收和失败覆盖。编译器比较只在共同可配对域报告。 |
| TritonBench | 同一 operator 的形状迭代器喂给多个 provider。按 x 值给出延迟、TFLOP/s 等指标。 | 逐用例保留相同的布局、精度和有用工作量。GEMM 成对展示 K 分块实验。工作率以登记逻辑 FLOP 或字节计算。 |
| MLPerf Inference | 固定场景、模型和准确率，由 LoadGen 驱动完整服务场景。 | 端到端服务性能另需请求到达过程、批调度、模型质量验收和完整运行。当前评测单位是算子调用。 |

原始来源为 [FlashInfer-Bench 论文](https://arxiv.org/abs/2601.00227) · [FlashInfer 定义规范](https://github.com/flashinfer-ai/flashinfer-bench/blob/15618a67e8d7b7f49ca61b5ba3b9f26a876d0bee/docs/flashinfer-trace/definition.mdx) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [KernelBench（ICML 2025）](https://proceedings.mlr.press/v267/ouyang25a.html) · [TritonBench GEMM](https://github.com/meta-pytorch/tritonbench/blob/1bf697fc6096acac88150e467665a03f937a813f/tritonbench/operators/gemm/operator.py) · [MLPerf Inference 规则](https://docs.mlcommons.org/inference/submission/)

## 算子选择与可验证主张

| 工作负载 | 它代表的执行约束 | 固定和扫描的变量 | 支持机制结论所需的证据 |
| --- | --- | --- | --- |
| GEMM | 投影与前馈矩阵乘。单 token 重用低，prefill 的行数增加后才有更高的计算强度。 | 固定两个权重轴和精度，按 trace 扫 `M=1…256`。另设长 K、窄 N 与三轴尾块。 | 同一输入切换 K 块，比较驻留同步及有效 TFLOP/s。若要归因于预取或重叠，还需测实际搬运量和联合时间窗。 |
| RMSNorm | 行归约和共享增益。数据量、行级并行和片上读写之间有明确关系。 | BF16 宽 4,096/7,168 扫描行数，FP32 4,080/4,096 与 4,097 尾宽检查布局。 | 比较同一宽度的行数曲线。容量拐点还要求生成程序确实改变分配路径，并检查外存流量。 |
| Add + RMSNorm | 残差和与归约的融合测试，引入第二份流式输入。 | 采用与 RMSNorm 可对应的同宽行数，保持 y 的舍入与 epsilon。 | 与同一加和、归约合同的未融合程序对比，检查中间写回和同一调用边界。这一轮提供融合实现的基线。 |
| SwiGLU FFN | 三个投影、激活和中间精度转换。 | 同一权重几何扫 token 行数，加入解码、prefill 和非整块宽度。 | 对照相同精度边界下融合前后完整调用、核数与中间写回。单 GEMM 的吞吐只解释其中一个阶段。 |
| GQA prefill | 序列轴决定矩阵规模，后缀因果边界控制可跳过的 tile，共享 KV 头改变复用。 | 扫单请求 trace 轴、带前缀的 `Lq≪Lk`、非对齐和固定 `Hq` 的 KV 组数。 | 保持 mask 和输出精度，检查有效评分对数、提交工作量与 O 张量。非因果与因果用例各自成组。 |
| Paged GQA decode | 解码 query 行少、页面不连续，适合检验间接搬运和归约。 | 页长 16/32/64、上下文跨度、局部性和 ragged batch。其中三行保留 trace 页池大小及各请求页数。 | 记录有效 KV 行、布局转换与页 gather 的成本，顺序和打乱的同形状可测局部性敏感度。 |
| Row gather | 单独测试间接 DMA，隔离 attention 的矩阵计算。 | 固定 8,192 行池，扫描行宽、选择数，以及顺序、均匀随机、热行三种重复访问。 | 输出逐位一致，核对目标字节数。只有校准过的物理事务计数才能推断外存带宽或缓存命中。 |
| GDN | 每步依赖之前状态，独立请求/头能并行。更新和归约须保持 FP32。 | 依据 trace 和模型 heads 扫 batch 与时间轴，包括非零初态和跨调用重入。 | 同时比较 token 输出和 FP32 末状态。序列增长与 batch 扩展用于区分递推链与独立状态并行。 |
| MoE | 路由造成不规则分发、专家尺度 GEMM 和加权合并。 | 相同 token、专家数与 top-k 下切换 balanced/hot，追加专家数和小批量。 | 读取每专家有效 token 计数，确保投影和混合语义一致，记录 host 路由与完整调用。 |
| W4A16 | 压缩权重降低读入字节，硬件或软件展开占用向量资源。 | 扫分组宽度 64/128、投影行数和奇数 K。RV 接收压缩数据并在设备解包。 | 独立验证四位位序和 FP16 展开。对照固定相同反量化权重的 dense GEMM 时，应把有用字节和转换边界明确列出。 |
| Conv2D | 补充视觉任务。空间邻域、通道组与图像批量同时改变，不能由纯矩阵投影覆盖。 | 承接 DeepBench 的 1×1/3×3/7×7，额外设 stride、通道分组与尾部。 | 计时包含 im2col。与原生卷积比较时必须用相同输入、输出布局和 padding。 |
| MLA decode | 压缩 cache 中 value 复用 latent，score 分别依赖 latent 和位置分量。 | 固定 `R=512,Dr=64` 扫观察到的上下文长度，并测试 ragged 和更长 cache。 | 保留 trace 缩放常数。按同样的 cache 语义比较逻辑读取和完整链路时延。 |
| CSA 式 decode | 最新跨层 cache 路径引入 Full/Reindex/Reuse 三种入口，计算和检索比例变化。 | 控制压缩池和 top-k 的几何及候选范围，分模式验收 Top-K 索引和 O。 | 跨模式因果对照要求候选保证覆盖同一胜出集合，最终 O 可配对。当前模式输入独立，逐模式报告。 |
| MSA 式 prefill | 按 KV 组选择稀疏块时，索引和主注意力均会随长度改变。 | 固定头布局扫块长、top-k 和前缀，加入部分可见末块。 | 先校验选块和未来 token 隔离，再统计有效可见 token 与实际访存。稀疏比例不能直接换算为硬件速度比。 |
| mHC 混合 | 小系数矩阵作用于多条宽残差流，矩阵极瘦且数据流显著。 | 扫 token 数、宽度尾及固定四路。系数作为显式输入。 | 同时验收 pre-mix 与更新后的所有流。系数生成、约束投影和模型训练不在此合同内。 |

GQA、分页、GDN 和 MLA 的建模依据分别见 [FlashAttention](https://arxiv.org/abs/2205.14135)、[PagedAttention](https://arxiv.org/abs/2309.06180)、[Gated Delta Networks](https://arxiv.org/abs/2412.06464) 和 [DeepSeek-V3 技术报告](https://arxiv.org/abs/2412.19437)。低位权重和前沿子图分别见 [GPTQ](https://arxiv.org/abs/2210.17323)、[DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) 和 [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392)。

## 调用与数值合同

- GEMM 以 FP32 累加，再转为登记的输出精度。SwiGLU 在 gate、up 投影后及 SiLU 和乘法组成的中间张量处保留接口 dtype。MoE 按 logits 降序取 top-k，同分按专家 ID 升序，对选中 logits 归一化，然后按 FP32 混合专家输出。
- RMSNorm 归约和缩放使用 FP32。Add + RMSNorm 先在 FP32 对两份输入求和，再应用同一公式，返回归一化结果。trace 对应的 epsilon 固定为 `1e-5`，较早控制组保留自己的 `1e-6`。
- GQA 每组 query 共享一个 KV head。后缀因果查询 `i` 允许读取 `j ≤ Lk − Lq + i`。分页组从有效页表项收集实际 token。MLA 使用拼接 score 及独立登记的缩放，均以稳定 softmax 加权，返回 O。
- GDN 对每个请求和 value head 保持 FP32 状态。对第 `t` 步，先令 `S = alpha[t] * S`，再令 `S = S + beta[t] * (v[t] − S @ k[t]) ⊗ k[t]`。输出 `S @ q[t]` 和最后状态，初始状态输入保持原样。每个 value head 读所对应的 key head。
- W4A16 的偶数 K 位置取字节低半，奇数取高半，按组计算 `FP16((q − zero) * scale)`。设备参数使用等价的 UINT32 打包与 FP16 元数据。尾 K 的对齐填充用零激活遮蔽。Conv2D 使用 NCHW 输入输出、OIHW 权重，组间独立。
- CSA Full/Reindex 对候选行累积 index heads 的加权正部内积，选中后和局部窗口一起参加注意力。Reuse 接受已排序 ID。MSA 每个 query/KV 组只用可见 token 的索引内积计算块最大值，按分数及 ID 选择块，再执行块内注意力。mHC 返回预混合 `a @ X` 和流更新 `R @ X + b ⊗ u`。

独立参考使用高精度 PyTorch 表达，GDN 按合同在每步保持 FP32 状态。验收比较全部输出、形状、dtype 与有限性。路由索引和纯 gather 结果做精确比较。浮点结果同时执行逐元素绝对加相对误差和 0.02 整张量 NRMSE 门槛。每个种子都检查输入摘要，避免静默覆盖。边界探针额外验证分页尾槽、非法页、分段 GDN、W4 半字节、稳定平手和未来 token 隔离。

## 配置与分母

登记行是具体算子、形状、精度、调用布局和后端。所有用例各验收两份固定输入。复用形状的精度或数据分布变体是单独登记行，不算新算子。先按代表性负载固定几何，再添加局部机制对照，一次只变更分组宽度、请求规模或局部性等所需的轴。长尾、压力用例以及已公开的形状验证与调优入口均单列。

161 行中有 62 行保留公开服务 trace 的轴，5 行复用 DeepBench 的卷积几何。预定的 113 个实板形状保留全部 DeepBench 元组、同权重的 GEMM 行数、页局部性对照和完整的 gather 因子组合，也覆盖会使基础实现分段的代表性形状。其余 48 个登记项仍参加完整数值验收。

- `trace_axes` 保留数据集 revision、定义、UUID、原始轴和源文件摘要。张量值按本库生成器重建。GEMM 按本库的转置 ABI 储存。GQA 单请求只返回 O。MLA 使用紧凑页池。GDN 接收明确的递推系数。每条发生改变的迁移说明随登记行保存。
- `reference_geometry` 保存 DeepBench 的原始元组。它提供借用的形状，不提供可与 BM1690E 直接相除的设备时间。
- `controlled` 与 `prior_design` 由机制实验和模型维度决定。结果逐形状报告，配置频数不当作线上负载权重。
- CModel 分母为完整公开清单，实板分母为采集前的 `board_panel`。失败和未测保留原来的行。发现无法运行的组合时保留旧行，变更语义或放宽规模需重新登记。只有同形状、同精度、同数值验收、同计时边界的成功程序才形成配对。

模型几何对应如下。请求大小、页表分布与状态值仍由各用例独立指定。

| 公开配置组 | 保留的官方模型轴 | 来源 |
| --- | --- | --- |
| FFN 4096/12288、GQA 32/8/128 | Qwen3-8B 的隐藏宽度、FFN 中间宽度和 Q/KV 头 | [固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| QK16/V32 的 GDN、256 专家 MoE | Qwen3.6-35B-A3B 的线性注意力头宽 128。专家层保留隐藏宽 2,048、中间宽 512、256 专家及 top-8 的几何 | [固定配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| mHC 四路、5120 宽及 CSA 式 512/128 | DeepSeek-V4.1-Flash 的公开流数、模型宽度、注意力宽度、索引宽度、top-512 和窗口 128。压缩池和候选数按机制实验指定 | [固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [CSA2 第 2.3 节](https://arxiv.org/html/2609.19969v1#S2.SS3) |

以 `GQA prefill Hq=32` 为例，KV head 扫描改变共享程度，因果关系仍按同一后缀定义。这里就共同语义下的利用率和时间提出假设。跨模型、KV 精度或全服务的外推需要实测另外的配置和模型质量。

## 计时与利用率

驻留同步为 C++ `steady_clock` 上的发射加流同步。开始前上传公开输入、分配输出、加载设备模块。一个完整设备程序反复执行，两次读回分别检查初次及末次输出。完整调用为 Python 宿主从标准输入到最终输出，计入主机编排、Stage 模块装卸、设备传输、设备工作和输出整理。编译及参考计算发生在计时前。CModel 只做正确性检查。

所有时间以 µs 保存。先以每份输入的重复中位数汇总，再对两份输入等权、跨块取中位数。分位数、块数、实际样本及温度/时钟随回执报告。速度比由同块、同输入的两个驻留程序形成配对。跨天结论需要各会话可追踪且包含同程序 A/A。单会话的范围只描述观测波动。对比不同编译提交时固定同一前端程序。修改 tile 的实验只归因于对应调度选择。

有用 TFLOP/s 按合同工作量除以实板时间计算。设备首尾时间、TIU/GDMA/HAU 活跃率和重叠需要单独的计数资格。校准应使用独立矩阵、向量、连续与间接 DMA，以及串行和并行的正负控，建立各引擎事件覆盖、共同时间轴、时钟和事务字节语义。达到效率门槛需结合匹配持续速率与置信区间。未校准项填 NA。性能回路关闭 profiler。[Roofline 原文](https://escholarship.org/uc/item/5tz795vq)
