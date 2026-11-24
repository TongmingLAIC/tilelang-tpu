# BM1690E 算子评测设计

## 算子与形状

公开 trace 提供模型的真实轴，控制组固定其余参数再改变一项执行变量。比如，GEMM 固定权重形状扫描输入行数，行 gather 固定行池扫描索引局部性。161 个配置中有 62 个沿用公开推理 trace 的轴，5 个沿用 DeepBench 的卷积形状。每条登记记录保留精度、输入布局和形状来源。[配置目录](../catalog/README.md) · [登记清单](../catalog/workloads.jsonl)

接口、负载、实现和验收分别登记。形状按公开 trace 选取，张量在本库重新生成。GEMM 调度对照固定形状、布局和精度，按相同输入比较用时。各实现通过独立参考检查后再计时。[FlashInfer-Bench](https://arxiv.org/abs/2601.00227) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [TritonBench GEMM](https://github.com/meta-pytorch/tritonbench/blob/1bf697fc6096acac88150e467665a03f937a813f/tritonbench/operators/gemm/operator.py) · [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html)

| 算子 | 执行特征 | 配置中的变量 |
| --- | --- | --- |
| GEMM | 投影和前馈矩阵乘。更多输入行提高权重复用。 | 固定权重形状和精度，扫描 `M`，另测长 K、窄 N 与三轴尾块。 |
| RMSNorm | 行归约、共享增益和片上读写。 | 扫 BF16 宽 4,096/7,168 的行数，用 FP32 宽 4,080/4,096 和宽 4,097 的尾块检查布局。 |
| Add + RMSNorm | 残差加法与归约融合，有两份流式输入。 | 采用与 RMSNorm 对应的行数和宽度，固定舍入与 epsilon。 |
| SwiGLU FFN | 三个投影、激活和中间精度转换。 | 固定权重形状，比较解码与 prefill 的 token 数，另测尾宽。 |
| GQA prefill | 序列长度决定矩阵规模，因果边界限定可访问的 KV，共享 KV 头可提高复用。 | 测单请求 trace、带前缀的 `Lq≪Lk`、非对齐长度及固定 `Hq` 下的 KV 头数。 |
| Paged GQA decode | 每个请求只有少量 query 行，KV 页面可能分散存放。 | 比较页长 16/32/64、上下文长度、页局部性和变长批次，三个配置保留 trace 页池及各请求的页数。 |
| Row gather | 用独立的行选择调用观察间接访存开销。 | 固定 8,192 行池，改变行宽及选取数量，测试顺序、均匀随机和热行索引。 |
| GDN | 时间步依赖上一步状态，请求和头之间可以并行。 | 按 trace 和模型头数扫描批量及序列长度，包含非零初态和跨调用续算。 |
| MoE | 路由决定各专家的矩阵规模，并引入分发和加权汇总。 | 固定 token 数、专家数和 top-k，切换均衡与集中路由，另测更多专家和小批量。 |
| W4A16 | 压缩权重减少读入字节，解包和反量化消耗设备资源。 | 测分组宽度 64/128、不同投影行数和奇数 K。两后端均在设备端解包。 |
| Conv2D | 空间窗口、通道分组和图像批量改变数据布局及打包开销。 | 覆盖 DeepBench 的 1×1、3×3、7×7，另测步长、分组与尾部。 |
| MLA decode | value 复用压缩缓存中的 latent，评分还使用位置分量。 | 固定 `R=512,Dr=64`，扫描 trace 中的上下文长度，另测变长批次和更长缓存。 |
| CSA 式 decode | Full、Reindex、Reuse 路径执行的索引和检索工作量不同。 | 固定压缩池和 top-k 的几何，改变候选范围，逐模式校验选中索引和 O。 |
| MSA 式 prefill | 每个 KV 组选择稀疏块，选块和主注意力的工作量随长度变化。 | 固定头布局，改变块长、top-k 和前缀，纳入部分可见的末块。 |
| mHC 混合 | 小系数矩阵混合多条宽残差流。 | 固定四路，扫描 token 数和宽度尾块，直接输入混合系数。 |

模型配置用于确定权重宽度、头数和专家数等轴。请求大小、页分布和状态值按用例登记。

| 公开配置组 | 保留的官方模型轴 | 来源 |
| --- | --- | --- |
| FFN 4096/12288、GQA 32/8/128 | Qwen3-8B 的隐藏宽度、FFN 中间宽度和 Q/KV 头 | [固定配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| QK16/V32 的 GDN、256 专家 MoE | Qwen3.6-35B-A3B 的线性注意力头宽 128。专家层保留隐藏宽 2,048、中间宽 512、256 专家及 top-8 的几何 | [固定配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| mHC 四路、5120 宽及 CSA 式 512/128 | DeepSeek-V4.1-Flash 的公开流数、模型宽度、注意力宽度、索引宽度、top-512 和窗口 128。压缩池和候选数按机制实验指定 | [固定配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [CSA2 第 2.3 节](https://arxiv.org/html/2609.19969v1#S2.SS3) |

GQA 与分页注意力覆盖密集评分、共享 KV 头与间接访问。GDN、MLA、CSA、MSA 和 mHC 引入递推状态、压缩缓存、稀疏选择或残差流混合。表中控制变量用于定位这些计算和访存成本随形状变化的表现。[FlashAttention](https://arxiv.org/abs/2205.14135) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [GDN](https://arxiv.org/abs/2412.06464) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) · [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) · [GPTQ](https://arxiv.org/abs/2210.17323)

## 数值验收

- GEMM 以 FP32 累加，再转为登记的输出精度。SwiGLU 将 gate、up 投影以及进入 down 投影前的中间张量舍入到接口精度。MoE 按 logits 降序取 top-k，同分时按专家 ID 升序。选中的 logits 归一化后用于在 FP32 中加权汇总专家输出。
- RMSNorm 归约和缩放使用 FP32。Add + RMSNorm 先在 FP32 对两份输入求和，再应用同一公式，返回归一化结果。trace 对应的 epsilon 固定为 `1e-5`，较早控制组保留自己的 `1e-6`。
- GQA 的每组 query 共享一个 KV head，后缀因果查询 `i` 可读取 `j ≤ Lk − Lq + i`。分页用例只读取有效页表项覆盖的 token。MLA 拼接 latent 和位置分量计算评分，并使用登记的缩放常数。注意力用稳定 softmax 加权得到 O。
- GDN 对每个请求和 value head 保持 FP32 状态。对第 `t` 步，先令 `S = alpha[t] * S`，再令 `S = S + beta[t] * (v[t] − S @ k[t]) ⊗ k[t]`。输出 `S @ q[t]` 和最后状态，初始状态输入保持原样。每个 value head 读所对应的 key head。
- W4A16 的偶数 K 位置取字节低半，奇数取高半，按组计算 `FP16((q − zero) * scale)`。设备参数使用等价的 UINT32 打包与 FP16 元数据。尾 K 的对齐填充用零激活遮蔽。Conv2D 使用 NCHW 输入输出、OIHW 权重，组间独立。
- CSA Full/Reindex 对候选行累积 index heads 的加权正部内积，选中后和局部窗口一起参加注意力。Reuse 接受已排序 ID。MSA 每个 query/KV 组只用可见 token 的索引内积计算块最大值，按分数及 ID 选择块，再执行块内注意力。mHC 返回预混合 `a @ X` 和流更新 `R @ X + b ⊗ u`。

CPU 参考由 PyTorch 独立计算，GDN 的参考在每步按接口约定使用 FP32 状态。验收检查所有输出的形状、类型和有限性。路由索引与 gather 结果逐位比较。其余输出同时满足逐元素容差 `atol + rtol × |reference|` 和张量 NRMSE 上限 0.02。每个种子都检查调用前后的输入摘要。[验收代码](../validation.py)

另有六项边界用例，覆盖分页尾槽与非法页、GDN 状态续算、W4 半字节、同分排序、未来 token 隔离以及 gather 的重复和非法索引。用 `tilelang.jit.tpu_cmodel` 启动私有 CModel 进程，在进程内以 `python3 -m tpu_benchmark.check_edges` 运行，传入 `rv` 或 `tpukernel`。[边界用例](../check_edges.py) · [边界回执](../evidence/validation/edges.json)

## 计时方法

原流程为每个配置登记一个后端。历史记录来自 141 个 TPU-Kernel 配置和 20 个 RV 配置。现在 15 类算子都能选择两种目标编译。W4A16 在 TPU 上用移位、掩码和 FP32 运算解包压缩权重。RV 在矩阵乘中累加每组乘积，TPU-Kernel 先求每组乘积，再在设备上累加到 FP32 输出块。[W4A16 实现](../operators/w4a16.py)

双后端实板表每类选一个代表配置，两侧使用相同形状、精度和输入。计时从主机张量开始，到取回单个算子的输出为止，包含主机编排、模块装卸和数据传输。用种子 73 和 2026 生成两份固定输入。每份输入预热 2 次、计时 7 次。每块先取两份输入各自的中位数，再等权平均。有多个共同采集块时，再取这些块的中位数。板卡计划按种子和采集块交替两后端的先后顺序。

历史记录还有一种起点。输入提前上传后，从发起设备调用计到等待完成。该口径每份输入预热 16 次、计时 64 次。旧表曾为两种起止点各留一列，横杠表示该配置只采了另一列。复算历史数据时沿用各记录的起止点。

每个用例在计时前完成编译和 CPU 参考计算，核对首个输出，计时后核对末次输出和输入摘要。实板运行核对同一后端的 CModel 回执中的输入、参考和生成程序摘要。实板进程开始和结束时都检查设备状态。CModel 用于数值验收，时延取自实板采样。[运行与复算](../README.md) · [逐算子用时](../EVALUATIONS.md)

## 采集环境

历史采集程序对应提交 `b9fb221e`，基于 RV `122bc59a` 和 CModel 模块切换修复 `92044958`。两轮使用 BM1690E、PCIe Gen5 ×8、PPL 1.7.206-gd6c3deaa，PyTorch 主机阶段使用单线程。采集计划、设备快照、生成程序摘要和样本均随回执保存。[历史回执](../evidence/historical-receipts.tar.gz) · [双后端回执](../evidence/paired-receipts.tar.gz) · [CModel 模块切换修复](https://github.com/TongmingLAIC/tilelang-tpu/pull/55)
