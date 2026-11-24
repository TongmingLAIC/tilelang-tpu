# BM1690E 算子怎么测

## 输入尺寸怎么选

一个用例固定一组输入尺寸、数据类型和算子参数。161 个用例中，62 个采用 FlashInfer-Bench 公开推理记录里的尺寸，5 个采用 DeepBench 的卷积尺寸。其余用例由本项目构造。例如，固定权重矩阵的形状，改变 GEMM 的输入行数，就能观察同一个投影在处理一行和多行时分别要多久。[FlashInfer-Bench](https://arxiv.org/abs/2601.00227) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h)

输入张量的数值按固定规则生成。测试程序先与独立参考比对，再记录用时。用例的形状、原记录的版本和出处可在 JSON 清单中按用例名查找。[用例清单](../catalog/workloads.jsonl) · [TritonBench GEMM](https://github.com/meta-pytorch/tritonbench/blob/1bf697fc6096acac88150e467665a03f937a813f/tritonbench/operators/gemm/operator.py) · [KernelBench](https://proceedings.mlr.press/v267/ouyang25a.html)

构造用例时，部分宽度、头数和专家数沿用公开模型里的参数。序列长度、页的位置和初始状态按测试目的设置。

| 模型 | 用到了哪些参数 |
| --- | --- |
| Qwen3-8B | FFN 的输入宽度 4,096 和中间宽度 12,288。GQA 有 32 个查询头和 8 个键值头，每个头宽 128。[模型配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| Qwen3.6-35B-A3B | GDN 用 16 个键头、32 个值头，头宽 128。MoE 用 256 个专家，每个 token 选 8 个，输入和中间层宽度分别为 2,048 和 512。[模型配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| DeepSeek-V4.1-Flash | mHC 用 4 条残差流，宽度为 5,120。CSA 取缓存行数和局部窗口分别为 512 和 128。缓存大小和候选行数按用例设置。[模型配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) · [CSA2 说明](https://arxiv.org/html/2609.19969v1#S2.SS3) |

## 每类算子在测什么

| 算子 | 这些用例为什么这样选 |
| --- | --- |
| GEMM | 固定权重矩阵的尺寸和数据类型，比较不同输入行数的用时。也测累加维度很长、输出列数少，以及尺寸无法整除分块大小的情况。 |
| RMSNorm | 比较行数和每行宽度对归一化用时的影响。宽度用到 4,080、4,096、4,097 和 7,168，包含最后一块未填满的情况。 |
| Add + RMSNorm | 选与 RMSNorm 相同的典型尺寸，测先把两份输入相加、再归一化的用时。 |
| SwiGLU FFN | 在相同的权重尺寸下改变 token 数，覆盖每次只处理一个 token 和批量处理 token。 |
| GQA prefill | 改变查询和键值序列的长度，以及一个键值头服务多少个查询头。也测查询只覆盖长前缀末尾的情况。 |
| Paged GQA decode | 比较每页 16、32、64 个 token。改变页的位置和各请求的缓存长度，观察分页访问怎样影响整个算子的用时。 |
| Row gather | 从固定为 8,192 行的表里取数据，改变每行宽度和取出行数。分别测顺序读取、随机读取和反复读取少数行。 |
| GDN | 改变请求数和每次处理的 token 数，测试状态更新的用时。输入含非零初始状态，也检查把一次运算拆成两段能否接着算。 |
| MoE | 固定 token 数和专家数，比较 token 分散给不同专家与集中到少数专家时的用时。也测小批量和专家较多的情况。 |
| W4A16 | 每 64 或 128 个权重共用一组量化参数。改变输入行数，并用奇数 `K` 检查最后一个字节未用到的半字节。 |
| Conv2D | 用 1×1、3×3、7×7 的卷积核，改变步长和分组，覆盖图像或通道尺寸在分块末尾有余数的情况。 |
| MLA decode | 固定压缩分量宽 512、位置分量宽 64，改变缓存长度，也测一批请求的缓存长度各不相同。 |
| CSA 式 decode | 保持压缩缓存和取出行数相同，比较扫描整个缓存、只搜索给定的候选行和直接使用已有行号的用时。 |
| MSA 式 prefill | 固定注意力头的配置，改变块大小、选块数和前缀长度。加入最后一个块只露出一部分 token 的情况。 |
| mHC 混合 | 固定为 4 条残差流，改变 token 数和每条流的宽度。给定混合系数，测混合和更新残差流的用时。 |

分页缓存、压缩缓存、稀疏选块和状态更新的背景可查对应算法。用例所用的尺寸和参数在目录中逐项列出。[用例目录](../catalog/README.md) · [FlashAttention](https://arxiv.org/abs/2205.14135) · [PagedAttention](https://arxiv.org/abs/2309.06180) · [GDN](https://arxiv.org/abs/2412.06464) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [DeepSeek-V4.1-Flash](https://arxiv.org/abs/2609.19969) · [MiniMax Sparse Attention](https://arxiv.org/abs/2606.13392) · [GPTQ](https://arxiv.org/abs/2210.17323)

## 怎么核对结果

用种子 73 和 2026 生成两份固定输入。PyTorch 在 CPU 上独立算出参考结果，CModel 则在模拟器中运行算子。检查程序会核对输出形状、数据类型和输入是否被改动。

索引和按行读取的结果逐位核对。其余浮点输出要求为有限数，并逐元素检查，允许误差为 `atol + rtol × |参考值|`。两个系数按算子和输出类型选取。参考值的均方根大于零时，再检查整个张量的归一化误差（均方根误差除以参考值的均方根），上限为 0.02。[检查代码](../validation.py)

另有六项边界检查，涵盖分页尾部与无效页号、GDN 状态续算、W4A16 的奇数权重长度、分数相同的排序、未来 token 和重复或越界的行号。用 `tilelang.jit.tpu_cmodel` 启动私有 CModel 进程，在其中运行 `python3 -m tpu_benchmark.check_edges rv` 或 `python3 -m tpu_benchmark.check_edges tpukernel`。[边界检查代码](../check_edges.py) · [边界检查记录](../evidence/validation/edges.json)

## 输出怎么算

- GEMM 用 FP32 累加，写回时转成用例指定的数据类型。SwiGLU 前两次投影的输出和下投影的输入按用例精度舍入。MoE 选得分最高的专家，同分时编号小的优先，再用选中专家的分数计算权重，在 FP32 中加权求和。
- RMSNorm 在 FP32 中求平方均值和归一化。Add + RMSNorm 先在 FP32 中把残差加到输入上。默认 `epsilon=1e-6`，公开推理记录对应的用例使用 `1e-5`。
- GQA 每组查询头共用一组键值。采用后缀因果掩码时，查询 `i` 可读到的位置为 `j ≤ Lk − Lq + i`。分页解码只读取页表中各请求实际用到的 token。MLA 用压缩分量和位置分量共同计算注意力分数。
- GDN 对每个请求的每个值头保存 FP32 状态 `S`。每一步先用 `alpha[t]` 缩放状态，再加上 `beta[t] * (v[t] − S @ k[t]) ⊗ k[t]`，其中 `⊗` 是向量外积。每步输出 `S @ q[t]`，最后再返回更新后的状态。
- W4A16 每个字节的低 4 位存偶数位置的权重，高 4 位存奇数位置的权重。每组权重按 `FP16((q − zero) * scale)` 还原，补齐的输入位置使用零激活。两种后端都在板卡上拆包和还原权重。RV 在矩阵乘里累加各组乘积，TPU-Kernel 先分别计算，再加到 FP32 的输出块上。[W4A16 实现](../operators/w4a16.py)
- Conv2D 的图像按批量、通道、高、宽排列（NCHW）。每组独立卷积，卷积核按输出通道、组内输入通道、高、宽排列（OIHW）。
- CSA 的检索模式按各检索头的内积正值加权打分。复用模式直接使用给定的行号。选中的行和局部窗口一起参加注意力计算。MSA 选块时只看可见 token 的分数，每个块以块内的最高分参与排序，同分时优先选编号小的块。mHC 同时返回预混合结果 `a @ X` 和更新后的残差流 `R @ X + b ⊗ u`。

## 计时方法

板卡结果的用时以单次算子调用为单位。两种测法在结果表里各有一个名称。

| 结果表中的写法 | 实际量的时间 | 每份输入怎么测 |
| --- | --- | --- |
| 输入已在板上 | 输入已经传到板卡。从发出运行指令计到等待这一调用完成。 | 先预热 16 次，再记录 64 次用时。 |
| 电脑输入到取回输出 | 电脑上的输入已经准备好。从调用算子计到取回结果，用时包含板卡程序的加载和卸载、数据传输及电脑端处理。 | 先预热 2 次，再记录 7 次用时。 |

双后端对照统一采用从电脑调用算子到取回输出的测法，两边处理相同的输入。两个后端轮流先跑。同一批测试里两边都跑完的结果才用于对照。[双后端用时](../EVALUATIONS.md)

每份输入的重复用时先按大小排序，取中间值，两份输入的中间值再取平均。遇到同一用例测了多批，最后取各批结果的中位数。

计时前已完成编译和 CPU 参考计算。实板运行会核对输入、参考结果和生成的板卡程序是否与模拟器检查时一致。测试程序在计时前后核对输出，也会检查输入和设备状态。[运行步骤](../README.md)

## 测试环境与原始记录

测试使用 BM1690E、PCIe Gen5 ×8 和 PPL 1.7.206-gd6c3deaa，PyTorch 的电脑端计算使用单线程。归档包括用例、运行顺序、板卡状态和每次运行的用时。`provenance.json` 记录源码提交、构建和程序文件的指纹，可用来核对是哪一次运行。[双后端测试记录](../evidence/paired-receipts.tar.gz) · [较早的板卡测试记录](../evidence/historical-receipts.tar.gz) · [CModel 模块切换修复](https://github.com/TongmingLAIC/tilelang-tpu/pull/55)
