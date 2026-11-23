# TileLang-TPU 算子评测

本库收录 BM1690E 上的 15 个算子接口和 161 个配置，每个配置都有 TileLang 实现、CPU 参考和实板时延。评测用种子 73 和 2026 生成两份固定输入，先通过 CModel 数值验收，再按登记的计时口径上板采样。

| 读者要做什么 | 入口 |
| --- | --- |
| 看覆盖情况和结论 | [实板结果](RESULTS.md) |
| 查单个算子的逐配置时延 | [逐算子时延](EVALUATIONS.md) |
| 查形状、精度、后端和来源 | [工作负载目录](WORKLOADS.md)，机器可读为[登记清单](workloads.jsonl)和[接口定义](definitions.json) |
| 弄清计时口径、验收门槛和算子语义 | [评测设计](DESIGN.md) |
| 读实现 | [TileLang 程序](operators/kernels.py) · [调用编排](operators/baseline.py) · [CPU 参考](operators/reference.py) |
| 复算已发表结果 | [原始回执](evidence/receipts.tar.gz)，命令见下文 |

每个配置登记一种计时口径。驻留同步先加载模块、上传输入并分配输出，计量发射到流同步返回的时间。完整调用从 Python 主机张量开始，计入主机编排、逐阶段模块装卸、传输和输出整理。配对使用同一组输入、相同精度和计时口径，两边均须通过验收。

## 运行

在仓库根目录运行。先构建当前分支的 TileLang 与 TVM，再指定 BM1690E 的 PPL SDK。CModel 在用户目录下创建独立运行目录。`BM1690E_PYTHON`、`TVM_PYTHON_PATH`、`TVM_LIBRARY_PATH` 和 `TILELANG_LIBRARY_PATH` 可指向相同源码构建的环境。[构建指南](../README.md)

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p "$HOME/tmp"
out=$(mktemp -d "$HOME/tmp/tpu-benchmark.XXXXXXXX")
./tpu_benchmark/env.sh list --family gqa_prefill
./tpu_benchmark/env.sh cmodel --out "$out" --jobs 6 --timeout 900
```

实板运行读取同一输出目录内的 CModel 回执，核对输入和生成程序。目标为设备 0，`--queue` 使用本机的共用板卡锁。每个种子的驻留同步执行 16 次预热和 64 次计时，完整调用执行 2 次预热和 7 次计时。

```bash
mkdir -p "$HOME/tmp/tilelang"
queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
./tpu_benchmark/env.sh pcie --out "$out" --queue "$queue"
python3 -m tpu_benchmark.reporting "$out"
```

`--panel` 只运行首轮计划的 113 个配置。可重复传入 `--case` 或 `--family` 来缩小范围，`--block` 为采集块指定编号。管理查询失败或板卡被占用时，当前块停止。`--resume` 从同一块内尚未启动的用例继续。失败或中断用例的实板复测使用新块号，CModel 复测使用新目录。

## 从回执重算时延

报告程序读取采集计划、CModel 验收和实板回执。只有同一块内两个种子都通过的计时才进入汇总。`--blocks` 可指定块号，导出的 JSON 保留用到的块号和各次尝试的状态。生成图件需要 Matplotlib。

```bash
mkdir -p "$HOME/tmp"
replay=$(mktemp -d "$HOME/tmp/tpu-benchmark-replay.XXXXXXXX")
tar -xzf tpu_benchmark/evidence/receipts.tar.gz -C "$replay"
python3 -m tpu_benchmark.reporting "$replay" --json > "$replay/measurements.json"
python3 -m tpu_benchmark.reporting --catalog > "$replay/WORKLOADS.md"
MPLBACKEND=Agg python3 -m tpu_benchmark.reporting.plot_latency "$replay/measurements.json" "$replay/latency"
MPLBACKEND=Agg python3 -m tpu_benchmark.reporting.plot_gemm "$replay/measurements.json" "$replay/gemm_k_tiles.png"
python3 -m tpu_benchmark.reporting "$replay" --chart-dir latency > "$replay/EVALUATIONS.md"
```

`--json` 从回执生成机器可读结果，包含覆盖情况、165 条时延记录和配对实验。`--catalog` 重建工作负载目录。其余命令重建逐算子时延页、15 张时延图和 GEMM 调度对照图。发布的表和图可直接查阅。[工作负载目录](WORKLOADS.md) · [逐算子时延](EVALUATIONS.md)
