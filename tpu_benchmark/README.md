# BM1690E 算子评测

这里有 15 类算子和 161 个配置，可用 TPU-Kernel 或 RV 编译。

| 要做什么 | 从哪里开始 |
| --- | --- |
| 看实板用时 | [逐算子结果](EVALUATIONS.md)包含 15 个代表配置的双后端对照和完整的历史记录。 |
| 挑选用例 | 在[配置目录](catalog/README.md)里查形状和精度，把配置 ID 传给 `--case`。 |
| 查计时和验收方法 | [评测设计](docs/DESIGN.md)说明计时起止点、输入来源和数值容差。 |
| 找算子代码 | 根据[算子入口](operators/__init__.py)找到实现模块。 |

## 运行一个配置

在仓库根目录浏览 W4A16 配置，用系统 Python 即可。

```bash
python3 -m tpu_benchmark.run list --family w4a16
```

数值验收和实板测量使用已构建的 TileLang、TVM 与 BM1690E PPL SDK。运行脚本默认读取 `build-tpu`，可以用 `TILELANG_LIBRARY_PATH`、`TVM_LIBRARY_PATH`、`TVM_PYTHON_PATH` 和 `BM1690E_PYTHON` 指定构建与解释器。[TileLang 构建指南](../README.md)

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p "$HOME/tmp/tilelang"
bench_case=w4_m1_n1024_k4096_g128
bench_out=$(mktemp -d "$HOME/tmp/tpu-benchmark.XXXXXXXX")
bench_queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"

./tpu_benchmark/env.sh cmodel --case "$bench_case" --backend both --out "$bench_out" --timeout 540
./tpu_benchmark/env.sh pcie --case "$bench_case" --backend both --out "$bench_out" --queue "$bench_queue"
python3 -m tpu_benchmark.reporting "$bench_out" --paired
```

CModel 验收与实板测量使用同一个 `--out`。实板运行使用设备 0，`--queue` 指向本机评测进程共用的板卡锁。可重复传入 `--case` 选择多个配置，或用 `--family` 选择一类算子。

`--backend tpukernel` 或 `--backend rv` 只采集一侧。显式指定后端时，默认从主机输入计到取回单个算子的输出。`--timing registered` 沿用历史计时起止点。省略后端选项时，按配置登记的后端和起止点运行。

使用采集时的源码和构建，用 `--resume` 继续原计划中尚未启动的用例。失败的实板用例用新 `--block` 重测，失败的 CModel 用例用新输出目录复测。

## 回执与复算

| 文件 | 用途 |
| --- | --- |
| [双后端实板回执](evidence/paired-receipts.tar.gz) | 复算双后端对照表，内含 660 次 CModel 验收和 420 个实板计时样本。 |
| [历史实板回执](evidence/historical-receipts.tar.gz) | 复算 161 个配置的历史用时，包含额外 GEMM 调度在内共 165 条记录。 |
| [早期 CModel 复验](evidence/validation/cmodel-confirmation.tar.gz) | 核对早期版本的正确性与设备调用次数。 |
| [边界用例回执](evidence/validation/edges.json) | 查询分页、状态续算、权重解包与索引等边界检查。 |

从前两份回执重建发布的结果页。

```bash
mkdir -p "$HOME/tmp"
bench_paired=$(mktemp -d "$HOME/tmp/tpu-benchmark-paired.XXXXXXXX")
bench_history=$(mktemp -d "$HOME/tmp/tpu-benchmark-history.XXXXXXXX")
tar -xzf tpu_benchmark/evidence/paired-receipts.tar.gz -C "$bench_paired"
tar -xzf tpu_benchmark/evidence/historical-receipts.tar.gz -C "$bench_history"
python3 -m tpu_benchmark.reporting "$bench_paired" --history "$bench_history"
```

## 维护入口

`catalog/` 里的 JSON 文件是配置源，目录首页可用 `python3 -m tpu_benchmark.reporting --catalog` 生成。`run/` 存放采集程序和实板调用代码，`reporting/` 从回执生成结果。[配置目录](catalog/README.md) · [采集程序](run/__init__.py) · [报告生成](reporting/__main__.py)

开发时可用数值校验工具比对外部 NPZ 输出，参数见 `python3 -m tpu_benchmark.validation --help`。独立边界检查在私有 CModel 进程中运行。[数值校验](validation.py) · [边界检查](check_edges.py) · [边界用例说明](docs/DESIGN.md#数值验收)
