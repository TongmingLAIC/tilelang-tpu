# BM1690E 基准设计

基准比较同一组输入在 TileLang-TPU 两种后端上的运行时间。TPU-Kernel 和 RV 各自生成设备程序，使用相同的张量和参考输出接受检查。表中的时间对应一次完整调用。[编译入口](../operators/common.py) · [时延结果](../EVALUATIONS.md)

## 输入尺寸怎么选

FlashInfer-Bench 提供真实推理请求中出现的矩阵尺寸、序列长度和头数，DeepBench 提供公开的卷积尺寸。这些记录用于选择尺寸，具体张量由测试程序生成。[FlashInfer-Bench §3.2](https://arxiv.org/html/2601.00227v1#S3.SS2) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h)

自行设计的配置用于对照和边界检查。例如，固定矩阵乘法的权重形状，从单行输入扩展到多行，可以观察每次调用处理更多输入带来的变化。分块后有余数的尺寸、未填满的缓存页和重复索引，用于检查尾部和索引处理。每组配置的尺寸和出处都保存在输入清单中。[输入配置](../catalog/README.md) · [输入清单](../catalog/workloads.jsonl)

## 算子与测量范围

| 算子 | 配置选择 | 一次调用包含的计算 |
| --- | --- | --- |
| 矩阵乘法（GEMM） | 固定权重形状改变输入行数，另选长累加维度及分块尾部。相同矩阵尺寸下还比较了两种累加分块。[Roofline 模型](https://escholarship.org/uc/item/5tz795vq) | 设备完成矩阵乘加，主机负责补齐和拆分过大的输入。 |
| RMSNorm 与残差相加 | 固定行宽改变行数，并用不能整齐分块的行宽检查归约。残差相加配置与 RMSNorm 共用一组公开尺寸。[RMSNorm](https://arxiv.org/abs/1910.07467) · [FlashInfer 参考](https://github.com/flashinfer-ai/flashinfer/blob/74fb3fb8a64cd36b8f4452a5ef1a7f865eef013e/flashinfer/trace/templates/norm.py) | 设备完成 FP32 归约与缩放。带残差输入时也返回更新后的残差，对应 FlashInfer 写回的第二份张量。 |
| SwiGLU 前馈网络 | 固定模型宽度比较不同 token 数，另选 Qwen3-8B 的前馈层宽度。[GLU Variants](https://arxiv.org/abs/2002.05202) · [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) | 设备完成三个矩阵投影及中间的 SwiGLU。 |
| GQA 预填充 | 固定查询头数比较不同的键值头数，同时覆盖整个序列和已有长前缀时的注意力。[GQA](https://aclanthology.org/2023.emnlp-main.298/) · [PyTorch 注意力](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html) | 设备分步计算注意力分数、softmax 和加权结果，主机应用因果掩码。 |
| 分页缓存 GQA 解码 | 固定缓存长度和头配置，对比页大小及缓存页的排列顺序。不同请求也可以有不同的缓存长度。[PagedAttention](https://arxiv.org/abs/2309.06180) | 主机由页表算出行号，设备按行读取键值并计算注意力。 |
| 按索引取行 | 固定表大小和行宽，对比顺序访问、随机访问和反复读取少数行。 | 设备按索引取行，主机检查索引范围。[实现](../operators/gather.py) |
| GDN 状态递推 | 改变请求数、序列长度和状态宽度，检查初始状态和返回状态能否衔接。[Gated Delta Networks §3](https://arxiv.org/html/2412.06464v3#S3) | 设备从给定的初始状态逐 token 更新，并返回最终状态。 |
| 混合专家（MoE） | 固定 token 数及专家数，对比分散和集中路由。另选 256 个专家中取 8 个的配置。[稀疏 MoE](https://arxiv.org/abs/1701.06538) · [Qwen3.6 配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988deae5f47a7/config.json) | 主机根据给定的分数选专家并合并输出，设备运行专家的 SwiGLU 前馈网络。 |
| W4A16 量化矩阵乘法 | 固定矩阵形状比较量化组宽，并用奇数累加长度检查最后半个字节。[AWQ](https://arxiv.org/abs/2306.00978) | 设备拆包、反量化并完成乘加。TPU-Kernel 用单独的加法合并各组的结果，RV 在矩阵乘法中累加。[实现](../operators/w4a16.py) |
| 二维卷积（Conv2D） | 公开卷积尺寸覆盖不同的滑窗和步长，另选分组和通道尾部配置。[DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) | 主机展开滑窗，设备完成各通道组的矩阵乘法。 |
| MLA 解码 | 固定压缩缓存和位置分量的宽度，改变缓存长度并覆盖最后一页未填满的情况。[DeepSeek-V2 §2.1](https://arxiv.org/html/2405.04434v5#S2.SS1) | 主机取出缓存行，设备计算注意力并返回压缩空间中的结果。 |
| 压缩缓存稀疏解码（CSA） | 固定缓存尺寸、选取行数和局部窗口大小，对比全量查找、在给定候选中查找和直接复用行号。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3) | 输入提供缓存、候选或复用行号。设备计算点积和注意力，主机按分数选行并按位置排列。每个头的附加分数只进入 softmax 分母。[DeepSeek 索引实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/model.py) · [DeepSeek 注意力实现](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/kernel.py) |
| 分块稀疏注意力（MSA） | 固定序列长度和选块数，对比每块 64 或 128 个 token 时的候选块数及注意力范围。另测最后一块仅部分可见的情况。[MiniMax Sparse Attention §3](https://arxiv.org/html/2606.13392v2#S3) | 输入是投影后的张量。保留查询所在块，其余块按可见位置的最高分选取，输出块号按升序排列。选中块内的可见位置参与注意力计算。[MiniMax 选块测试](https://github.com/MiniMax-AI/MSA/blob/80434d7f67877c6570ca19cac444b84bc9855dac/tests/smoke/test_sparse_topk_forced.py) |
| mHC 残差混合 | 固定残差流条数和宽度，改变 token 数。计时前对合成分数应用 DeepSeek 的系数变换和 Sinkhorn 归一化。[DeepSeek 系数生成](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/4dd75a8b448d95ae8e284d5c5a1e4b8808bd583b/inference/kernel.py) | 从给定系数计算预混合与残差更新。残差矩阵按源流、目标流索引，计算与 DeepSeek 的 PyTorch 实现一致。[DeepSeek PyTorch 参考](https://github.com/deepseek-ai/TileKernels/blob/c1cf914a82e6901c679445f872051ce44ac2cc63/tile_kernels/torch/mhc.py) |

CSA 和 MSA 的选取与排序都在主机上完成。分数相同时优先选择编号较小的行或块。BM1690E 的 TPU-Kernel 后端目前不支持设备 Top-K。[Top-K 支持范围](../../tilelang/engine/lower.py) · [注意力实现](../operators/attention.py)

## 怎么核对结果

每组配置生成两份固定输入，两种后端共用。CModel 的输出与 PyTorch CPU 参考比较。索引和取行结果要求逐位相同。其他输出检查形状、数据类型和数值误差。板卡测试核对输入、参考输出和生成程序，并检查计时前后的结果与板卡状态。[PyTorch 参考](../operators/reference.py) · [误差检查](../validation.py) · [运行程序](../run/__init__.py)

构造的边界输入另外检查缓存页尾、重复和越界索引、GDN 状态续算、只影响 softmax 分母的注意力分数、MSA 的因果边界和选块顺序、mHC 残差矩阵轴顺序及残差归一化的两份输出。[边界检查](../check_edges.py)

## 计时方法

计时前生成输入、编译程序并检查输出。从主机发起算子调用开始计时，到主机收到输出为止。这个时间包含主机执行的步骤、张量在主机与板卡之间的传输、设备程序的加载和卸载以及板卡计算。

对每份输入先预热 5 次，再记录 15 次用时，取中位数以减轻偶发慢调用的影响。两种后端依次测量同一份输入，换第二份输入时交换运行顺序。表中的用时是两份输入各自中位数的平均值，两个后端的对照采用同一批次的结果。[重复测量与中位数](https://google.github.io/benchmark/user_guide.html)

## 分块怎么选

基准按形状和精度选用固定分块。多数 FP16 和 BF16 矩阵乘法使用 `32 × 64 × 128` 的 M、N、K 分块，短 K 和 FP32 使用更小的块。部分配置另测 K 分块 256。W4A16 沿 K 按量化组读取权重。[GEMM 分块](../operators/gemm.py) · [W4A16 实现](../operators/w4a16.py)

基准尚未接入自动搜索。TPU 编译流程关闭了自动软件流水线规划，矩阵乘法的累加循环按顺序发出搬运和计算。TileLang 提供候选配置的调优接口，可由后端接入编译、验证和计时流程。[TPU 编译流程](../../tilelang/engine/phase.py) · [调优接口](../../tilelang/autotuner/__init__.py)
