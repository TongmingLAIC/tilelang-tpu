# TileLang-TPU 算子评测

本库在 BM1690E 上评估从矩阵乘、归约和索引，到推理中的注意力、稀疏路由和状态递推。配置包含生产 trace 的观测维度、DeepBench 卷积几何，以及为隔离编译机制设计的对照。每个登记项都有独立 CPU 参考和真实 TileLang 前端程序。

| 材料 | 内容 |
| --- | --- |
| [评测设计](DESIGN.md) | 算子选择依据、研究问题、对照与证据门槛 |
| [工作负载表](WORKLOADS.md) · [定义](definitions.json) · [登记清单](workloads.jsonl) | 每项具体形状、精度、来源与计时边界 |
| [TileLang 实现](operators/kernels.py) · [算子编排](operators/baseline.py) · [CPU 参考](operators/reference.py) | 设备原语、逻辑合同与参考 |
| [结果](RESULTS.md) | CModel 验收、实板覆盖、逐形状时延和同输入的调度对照 |

## 运行

在仓库根目录运行。使用 RV 分支的 TileLang 与 TVM，编译原生库时参考[构建指南](../README.md)。设置 BM1690E 的 PPL SDK，工作目录放在系统 `/tmp` 之外，以供私有 CModel 写出。环境变量 `BM1690E_PYTHON`、`TVM_PYTHON_PATH`、`TVM_LIBRARY_PATH` 和 `TILELANG_LIBRARY_PATH` 可指定另一套同源码构建。

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p "$HOME/tmp"
out=$(mktemp -d "$HOME/tmp/tpu-benchmark.XXXXXXXX")
./tpu_benchmark/env.sh list --family gqa_prefill
./tpu_benchmark/env.sh cmodel --out "$out" --jobs 6 --timeout 900
```

实板运行读取同一输出目录中的匹配 CModel 回执。默认目标为设备 0，队列文件由本机运行环境提供。每份驻留程序默认执行 16 次预热和 64 次计时，完整调用默认 2 次预热和 7 次计时。

```bash
queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
./tpu_benchmark/env.sh pcie --out "$out" --queue "$queue" --panel
python3 -m tpu_benchmark.reporting "$out"
```

`--case` 和 `--family` 可多次指定，`--block` 记录独立的实板进程重复。每个种子的 CModel 进程只做正确性验收。实板回执保留原始时延、匹配的数值摘要和设备状态。编译物和逐次日志写入运行目录。

管理查询失败或共享板卡占用会中止当前块。`--resume` 保留控制进程已登记的状态，继续执行尚未启动的条目。只有工作进程回执的中断条目标为 `interrupted_unindexed`。实板复测此类条目或失败项时使用新块号，CModel 复测使用新的运行目录。结果页只汇总同一块内两份输入都验收通过的计时。原始回执可解压到新目录，再用 `python3 -m tpu_benchmark.reporting <目录> --blocks <块号...> --json` 从归档复算。结果 JSON 的 `pcie_blocks` 记录本次报告使用的块号。
