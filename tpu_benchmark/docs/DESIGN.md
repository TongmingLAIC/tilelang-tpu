# BM1690E 算子基准设计

本基准比较同一板卡、同一输入下，TPU-Kernel 和 RV 执行一个算子调用的用时。算子覆盖矩阵计算、逐行归约、索引读写、状态递推和低位权重处理，可分别观察输入规模和访问方式变化时的时延。编译优化的单独效果需要同一后端的优化开关对照，设备单元利用率需要板卡计数器。

## 输入尺寸怎么选

161 个用例中，62 个选取 FlashInfer-Bench 的推理记录尺寸，5 个取自 DeepBench 卷积表，其余 94 个按模型配置、匹配对照和边界条件构造。公开记录提供真实调用出现过的尺寸，输入数值按用例和种子生成。用例改变多个参数时，测得的是该组参数的整体效果。统计结论限于表中的用例。[FlashInfer-Bench §3.2](https://arxiv.org/html/2601.00227v1#S3.SS2) · [DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [用例清单](../catalog/workloads.jsonl)

## 为什么选这些算子

| 算子（用例数） | 选择依据与可比较的设置 |
| --- | --- |
| GEMM（20） | 投影层的用时取决于矩阵形状。固定 BF16 权重矩阵的形状，将输入行数从 1 扩到 256，每个权重元素可以服务更多行的乘加。另测长累加维度、分块尾部，并在 4 个相同输入用例中比较 K 分块 128 和 256。[Roofline](https://escholarship.org/uc/item/5tz795vq) |
| RMSNorm（16） | 平方均值归约与逐元素缩放覆盖计算密度较低的路径。固定行数和 FP32 精度比较宽度 4,080 与 4,096，另有固定行宽的 BF16 行数序列及宽度 4,097 的尾部用例。[RMSNorm](https://arxiv.org/abs/1910.07467) |
| Add + RMSNorm（12） | 推理中残差相加可和归一化一起调用。12 个用例与 RMSNorm 的公开尺寸对应，行数、宽度、类型和 epsilon 相同，便于比较带残差输入的整次调用。[FlashInfer 残差归一化](https://docs.flashinfer.ai/generated/flashinfer.norm.fused_add_rmsnorm.html) |
| SwiGLU FFN（7） | 两个上投影、乘性门控和下投影检验多个矩阵计算与逐元素操作的组合。在固定宽度及精度下扫描 token 数，另测 Qwen3-8B 的 4,096 → 12,288 宽度组合。[GLU Variants](https://arxiv.org/abs/2002.05202) · [Qwen3-8B 配置](https://huggingface.co/Qwen/Qwen3-8B/blob/b968826d9c46dd6066d109eabc6255188de91218/config.json) |
| GQA prefill（13） | 查询头共享键值头，键值张量大小和分组布局随共享比例变化。在同一序列长度和掩码下固定 32 个查询头，将键值头从 4 扩到 32。用方形和长前缀用例覆盖不同大小的稠密分数矩阵。[GQA](https://aclanthology.org/2023.emnlp-main.298/) · [注意力的访存分析](https://arxiv.org/abs/2205.14135) |
| Paged GQA decode（14） | 分页缓存同时涉及页表寻址、按索引取键值和注意力。在缓存长度为 512、精度和头配置相同的用例中比较 16 与 64 token 的页，以及顺序和打乱的页表。长度不齐的批次检验各请求的有效范围。[PagedAttention](https://arxiv.org/abs/2309.06180) · [实现](../operators/paged_decode.py) |
| Row gather（12） | 将 Paged GQA 使用的按索引取行单独测量。在固定表大小、行宽和取行数时，比较顺序访问、随机访问和重复读取少数行。改变行宽或取行数可检查数据量对一次调用的影响。[PagedAttention](https://arxiv.org/abs/2309.06180) · [实现](../operators/gather.py) |
| GDN（12） | 固定形状的 FP32 状态由每个 token 递推更新，提供与 KV 缓存读取不同的负载。固定头配置分别改变请求数和序列长度，另测宽状态与非整齐序列。用例入口接收初始状态并返回最终状态，续算由边界检查验证。[Gated Delta Networks](https://arxiv.org/abs/2412.06464) · [状态检查](../check_edges.py) |
| MoE（8） | 稀疏路由使不同专家收到的 token 数不同。固定 token、专家数与每 token 的 Top-K，比较分散和集中路由。另用 256 选 8 的配置覆盖较大的专家池。计时包含主机分组、设备专家 FFN 与输出合并。[稀疏 MoE](https://arxiv.org/abs/1701.06538) · [Qwen3.6 配置](https://huggingface.co/Qwen/Qwen3.6-35B-A3B/blob/345d467b117d1fd5eda9b879a5988de9ae5f47a7/config.json) |
| W4A16（8） | 给定打包权重和分组量化参数，测量拆包、反量化与混合精度乘加。比较同形状下组宽 64 与 128，以及固定组宽下的输入行数。奇数 K 用例验证最后一个字节的半字节边界。[AWQ](https://arxiv.org/abs/2306.00978) · [实现](../operators/w4a16.py) |
| Conv2D（9） | 覆盖带空间邻域的算子和分组布局。五项公开卷积尺寸配合输入通道尾部、分组和不同步长的用例，测量主机展开滑窗与对应分组 GEMM 的合计用时。[DeepBench 卷积表](https://github.com/baidu-research/DeepBench/blob/da81ba7820739e2e506dc27f382d15be5479f98f/code/kernels/conv_problems.h) · [实现](../operators/conv2d.py) |
| MLA decode（8） | 潜变量缓存把键值压缩到低维分量，并单独存放位置分量。固定两部分宽度 512、64，用长度 8 到 2,708 的公开尺寸比较读缓存及注意力，再覆盖非整页和长缓存。[DeepSeek-V2 §2.1](https://arxiv.org/html/2405.04434v5#S2.SS1) · [实现](../operators/mla_decode.py) |
| CSA 式 decode（9） | 压缩缓存的选行可走全量检索、候选子集重检索或复用索引三条路径。`csa_c512_*` 和 `csa_c4096_*` 各组内固定缓存尺寸、取出行数和局部窗口，比较三条路径与注意力的总用时。缓存、候选行和复用行号由输入提供。[DeepSeek-V4.1-Flash §2.3](https://arxiv.org/html/2609.19969v1#S2.SS3) · [实现](../operators/csa.py) |
| MSA 式 prefill（7） | 每个键值头组对可见块评分并保留 Top-K 块，再运行注意力。固定序列长度和选块数比较块长 64、128，考察候选块数和有效注意力长度同时变化的影响。另测部分可见的末块。[MiniMax Sparse Attention](https://arxiv.org/html/2606.13392v2) · [实现](../operators/msa.py) |
| mHC 混合（6） | 多条残差流的线性混合同时涉及读写和窄矩阵计算。在 4 条流、宽度 5,120 下改变 token 数。混合系数由输入提供，测量范围是预混合与残差更新。[mHC](https://arxiv.org/abs/2512.24880) · [DeepSeek-V4.1-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/314113f8a7dadb388215396ba5fbee2c610a04d6/config.json) |

## 怎么核对结果

种子 73 和 2026 为每个用例生成两份固定输入，两种后端共用这些张量。CModel 的输出与独立 PyTorch CPU 参考逐一比对。索引和取行输出逐位检查，其余浮点输出按精度检查逐元素误差，并在参考均方根大于零时检查归一化均方根误差，限定在 0.02 内。上板时核对相同输入、参考值及生成的程序，检查计时前后输出、输入是否改动和板卡状态。[检查代码](../validation.py) · [运行程序](../run/__init__.py)

## 计时方法

**测量量。** 输入在主机准备好后，从调用算子开始，到主机取回输出为止。包含主机处理、设备程序加载和卸载、数据传输及设备执行。第一次调用完成编译与正确性检查，随后才开始预热或计时。CModel 用于正确性检查。两个种子的用时分别取中位数，再平均为该后端在该批次的用时。[运行程序](../run/__init__.py) · [结果汇总](../reporting/__main__.py)

**覆盖结果。** [现有板卡表](../EVALUATIONS.md) 使用首次核验后再预热 2 次、采样 7 次的固定参数。165 个用例和分块配置各有 1 个两种后端同时通过的配对批次。在这 165 对结果中，用同进程前 3 次或后 3 次计时计算后端时延比，有 40 对的比值相差超过 1%。这些用时用于记录用例覆盖及典型量级。

**预热与采样校准。** 六个代表用例各测三批、两种后端及两份输入，每个进程在首次核验调用后连续计时 23 次。比较第 3–9 次和第 17–23 次，有 50/72 组进程内中位数相差超过 1%，配对后的后端时延比有 5/18 组相差超过 1%。用例为 `rmsnorm_trace_m1_d4096`、`gemm_trace_m256_n4096_k4096`、`w4_m1_n1024_k4096_g128`、`decode_p64_l512_ordered`、`gdn_trace_prefill_t6` 和 `moe_t16_balanced`。

`rmsnorm_trace_m1_d4096` 另用三批、每进程 125 次调用校准。测试了 0、2、4、8、16、24、32 次预热和 7、15、31 次采样窗口。各组合跨 12 条时序的最大窗口偏移，最低仍为 1.60%。固定主机 CPU 亲和性并延长至 253 次调用，增加 48、64 次预热及 63 次采样窗口候选后，最低偏移仍为 1.46%，高于 1% 的筛查预算。

对用于性能结论的用例，用 `--complete-warmups 0` 保留连续调用的 `sample_us`。对预先选定的候选预热数 `w` 和采样数 `r`，比较丢弃最初 `w` 次后的首个长度为 `r` 的窗口与末尾两个同长度窗口，三者互不重叠。以最后窗口为参照，以辨别 5% 的时延比差异为目标时，允许每个后端的窗口中位数偏移至多 1%。在这个预算内，两端窗口中位数的比值最多偏移约 2.02%。选两种后端、两份输入的各条校准序列均通过且 `w+r` 最小的组合，在新的配对批次中固定 `--complete-warmups` 和 `--complete-repeats`。持续漂移时保留有序样本并报告测量条件。[Barrett 等，预热的时序诊断](https://arxiv.org/abs/1602.00602) · [Kalibera 与 Jones，重复层级和先导试验](https://kar.kent.ac.uk/33611/)

**后端对照。** 预先固定批次数，用 `--timing call` 和不同的 `--block` 在同一构建、设备及主机线程设置下运行。同时记录软件版本、板卡频率和主机进程的 CPU 亲和性。每批为两份输入分别启动两个后端的新进程，交替先跑的后端。用 `--json` 中同批的 `block_medians_us` 计算 TPU-Kernel 与 RV 的用时比，并取各批比值的中位数。

将各批比值排序，以第 2 小和第 2 大为中位数区间的端点。对于独立同分布的连续测量，要让两种先后顺序各占一半、区间覆盖率至少达到 95%，最少需要 10 批，覆盖率为 `1 − 2×(1+10)/2¹⁰ ≈ 97.9%`。只有整个区间高于 1.05 或低于 1/1.05 才声明达到预设差异。每个后端的时延区间也按此规则计算。报告各批用时、区间、测量环境和失败原因。重测时对同一用例重开完整配对批次。[Hoefler 与 Belli，实验控制和不确定性](https://spcl.inf.ethz.ch/Publications/index.php?pub=236) · [运行步骤](../README.md)
