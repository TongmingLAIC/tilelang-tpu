# BM1690E 算子实板结果

实板时延覆盖 **161/161** 个登记配置、**15/15** 个算子接口，共 **10,642** 个有效计时样本。每个算子的图表都列出配置级 P50 和 P10–P90。[逐算子时延](EVALUATIONS.md)

| 采集批次 | 日期（北京时间） | 通过 / 登记 | 驻留同步 | 完整调用 | 有效样本 |
| --- | --- | ---: | ---: | ---: | ---: |
| 首轮 | 2026 年 11 月 20 日 | 113/113 | 43 | 70 | 9,172 |
| 补测 | 2026 年 11 月 23 日 | 48/48 | 7 | 41 | 1,470 |

通过数与两种计时口径只统计基线调度。有效样本按单次计时调用计，同一配置在多个块中重复采集时逐块计入。首轮的 9,172 含 4 个 K256 调度行的 1,536 个样本，113 个基线配置为 7,636 个。

只汇总同一块内两个种子都通过数值验收和设备检查的样本。采集记录保留了 10 次设备环境中断。11 月 23 日补测遇到设备流创建和管理查询超时，板卡恢复后用新块继续采集。两轮的固件恢复回执均随档案保存。有效采样前后读到的 TPU 时钟为 1000 MHz，芯片温度为 42–44 °C。[采集计划和原始回执](evidence/receipts.tar.gz)。仓库只保存回执，机器可读结果由它重建，入口见[从回执重算时延](README.md#从回执重算时延)。

## 各算子时延

表中的范围来自各配置的基线 P50。驻留同步从主机发射到流同步返回。完整调用还包含主机编排、逐阶段模块装卸和张量传输。每个算子的详细图表给出单个配置的时延和样本数。[计时协议](DESIGN.md#计时与利用率)

| 算子 | 已测 / 登记 | 驻留同步 P50（ms） | 完整调用 P50（ms） | 时延图 |
| --- | ---: | ---: | ---: | --- |
| [GEMM](EVALUATIONS.md#gemm) | 20/20 | 0.291–4.446 | 119.996–1,253.307 | [图](evidence/latency/gemm.png) |
| [RMSNorm](EVALUATIONS.md#rmsnorm) | 16/16 | 0.142–8.204 | 119.643–512.625 | [图](evidence/latency/rmsnorm.png) |
| [SwiGLU FFN](EVALUATIONS.md#ffn) | 7/7 | — | 226.658–3,115.914 | [图](evidence/latency/ffn.png) |
| [GQA prefill](EVALUATIONS.md#gqa_prefill) | 13/13 | — | 164.155–1,472.040 | [图](evidence/latency/gqa_prefill.png) |
| [Paged GQA decode](EVALUATIONS.md#paged_decode) | 14/14 | — | 280.904–2,212.522 | [图](evidence/latency/paged_decode.png) |
| [GDN](EVALUATIONS.md#gdn) | 12/12 | — | 59.926–9,873.205 | [图](evidence/latency/gdn.png) |
| [MoE](EVALUATIONS.md#moe) | 8/8 | — | 251.985–4,856.975 | [图](evidence/latency/moe.png) |
| [W4A16](EVALUATIONS.md#w4a16) | 8/8 | 15.758–31.443 | 170.613–576.882 | [图](evidence/latency/w4a16.png) |
| [Conv2D](EVALUATIONS.md#conv2d) | 9/9 | — | 53.327–121.367 | [图](evidence/latency/conv2d.png) |
| [MLA decode](EVALUATIONS.md#mla_decode) | 8/8 | — | 162.086–509.423 | [图](evidence/latency/mla_decode.png) |
| [CSA-style decode](EVALUATIONS.md#csa_decode) | 9/9 | — | 161.240–221.642 | [图](evidence/latency/csa_decode.png) |
| [MSA-style prefill](EVALUATIONS.md#msa_prefill) | 7/7 | — | 1,409.944–6,402.373 | [图](evidence/latency/msa_prefill.png) |
| [mHC mixing](EVALUATIONS.md#mhc) | 6/6 | — | 54.295–838.657 | [图](evidence/latency/mhc.png) |
| [Add + RMSNorm](EVALUATIONS.md#add_rmsnorm) | 12/12 | 0.159–12.370 | 126.723–534.523 | [图](evidence/latency/add_rmsnorm.png) |
| [Row gather](EVALUATIONS.md#row_gather) | 12/12 | 0.062–0.156 | — | [图](evidence/latency/row_gather.png) |

在 8,192 行的池中选择 2,048 行、每行 1,024 个 BF16 元素时，顺序、随机和热行三种 gather 的驻留 P50 为 0.150–0.156 ms。按选中输出的字节数计算，逻辑工作率为 26.9–27.9 GB/s。各配置来自一个测量块。[Gather 时延和样本](EVALUATIONS.md#row_gather)

## GEMM 同输入调度对照

11 月 20 日在 BF16、`N=K=4096` 下固定 M/N 分块和输入输出布局，把 K tile 从 128 增至 256。归档的生成程序显示两种调度都用 `bm=32`、`bn=64`。规约总块数从 32 减到 16，生成程序先处理首块，之后的循环迭代从 31 次降到 15 次。同一块内两种调度按种子成对执行，第二个种子交换顺序，按同一输入的时延相除。

四个配置的配对加速为 **1.47–1.49×**，各有 3 个配对块，全部来自 11 月 20 日。`M=1、7、32` 落在同一个物理 M tile 内，驻留时延接近。`M=64` 占两个 M tile，时延接近前三者的两倍。逐配置的 K128、K256 时延、比值和块间观测范围见[调度对照表](EVALUATIONS.md#同输入-gemm-调度对照)。

![GEMM 驻留 P50 和同输入配对加速](evidence/gemm_k_tiles.png)

该结果只覆盖这组形状和固定版本。跨日差异、跨编译器收益以及设备引擎利用率仍需独立的复测或校准。

## CModel 正确性

161 个配置按两份固定输入验收，四个 GEMM 配置另验收 K256，合计 **330 项**。浮点输出最大 NRMSE 为 `4.70e-4`，索引和 gather 结果逐位通过。在 `a36ef207` 上复验时，五项模拟进程达到执行时限后复测通过。两轮的输入、参考、生成程序和误差统计逐项一致。CModel 回执只提供正确性证据。[复验回执](evidence/cmodel-confirmation.tar.gz)

六项边界检查覆盖 GDN 状态续算、分页尾槽与非法页、W4 奇数 K、CSA 同分排序、MSA 未来 token 隔离以及 gather 重复和非法行。GDN 的合批把 `B=4,Hv=32,T=1` 的设备调用从 128 次减到 4 次。256 专家、`T=32,topk=8` 的均衡 MoE 合批后需要 64 次设备调用。[边界回执](evidence/edges.json) · [设备调用对照](evidence/cmodel-confirmation.tar.gz)

## 测量环境与版本

实板主机为 AMD Ryzen 9 9950X，PCIe 链路 Gen5 ×8，主机阶段和 CPU 参考使用单个 PyTorch 计算线程。归档回执可核对的是 Python 3.10.12、PPL 1.7.206-gd6c3deaa、设备驱动 2.0.0 和 1000 MHz 的 TPU 时钟。PyTorch 2.13.0+cpu 与 NumPy 2.2.6 来自采集时的环境，未单独归档。

两轮采集使用同一套构建。采集程序和算子对应 `b9fb221e`，TileLang 以 RV `122bc59a` 为基线加上 CModel 模块切换修复 `92044958`，TVM 构建对应 `a8a54d2b`。归档中的 `provenance.json` 保存 23 项摘要。其中 19 项是仓库文件，可与 `b9fb221e` 逐项核对。另外 4 项是 SDK 与构建依赖，即 `ppl-compile`、`ppl_wrapper_func.h`、`libtvm.so` 和 `libtilelang_module.so`，只记录摘要。当前工作树的 `native.py`、`run.py`、`validation.py`、`operators/baseline.py` 和 `operators/reference.py` 在 `b9fb221e` 之后有修订，重新采集会得到不同的身份指纹，需要新的输出目录。[CModel 切换问题](https://github.com/TongmingLAIC/tilelang-tpu/issues/54) · [修复 PR](https://github.com/TongmingLAIC/tilelang-tpu/pull/55)
