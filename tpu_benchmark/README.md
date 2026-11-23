# TileLang-TPU 算子评测

本库收录 BM1690E 上的 15 个算子接口和 161 个配置，覆盖矩阵乘、归约、索引、注意力、稀疏路由和状态递推。每个配置都有 TileLang 实现、独立的 CPU 参考和两份固定输入。逐算子结果页提供时延图与明细表。[逐算子时延](EVALUATIONS.md)

| 材料 | 内容 |
| --- | --- |
| [实板结果](RESULTS.md) | 覆盖情况、时延概览和 GEMM 同输入调度对照 |
| [评测设计](DESIGN.md) | 算子选择、输入与输出约定、数值门槛和计时方法 |
| [工作负载目录](WORKLOADS.md) · [接口定义](definitions.json) · [登记清单](workloads.jsonl) | 配置 ID、形状、精度、来源与后端 |
| [TileLang 程序](operators/kernels.py) · [调用编排](operators/baseline.py) · [CPU 参考](operators/reference.py) | 算子实现和参考计算 |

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
queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
./tpu_benchmark/env.sh pcie --out "$out" --queue "$queue"
python3 -m tpu_benchmark.reporting "$out"
```

`--panel` 只运行首轮计划的 113 个配置。可重复传入 `--case` 或 `--family` 来缩小范围，`--block` 为采集块指定编号。管理查询失败或板卡被占用时，当前块停止。`--resume` 从同一块内尚未启动的用例继续。失败或中断用例的实板复测使用新块号，CModel 复测使用新目录。

## 从回执重算时延

报告程序读取采集计划、CModel 验收和实板回执。只有同一块内两个种子都通过的计时才进入汇总。`--blocks` 可指定块号，导出的 JSON 保留用到的块号和各次尝试的状态。生成时延图需要 Matplotlib。[原始回执](evidence/receipts.tar.gz)

```bash
mkdir -p "$HOME/tmp"
replay=$(mktemp -d "$HOME/tmp/tpu-benchmark-replay.XXXXXXXX")
tar -xzf tpu_benchmark/evidence/receipts.tar.gz -C "$replay"
python3 -m tpu_benchmark.reporting "$replay" --json > "$replay/measurements.json"
MPLBACKEND=Agg python3 -m tpu_benchmark.reporting.plot_latency "$replay/measurements.json" "$replay/latency"
python3 -m tpu_benchmark.reporting "$replay" --chart-dir latency > "$replay/EVALUATIONS.md"
```
