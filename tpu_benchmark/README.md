# BM1690E 算子测试

目录里有 15 类算子、161 个用例，每个用例都有至少一种后端的板卡用时。每类还选了一个用例，用同一份输入分别跑 TPU-Kernel 和 RV。[实板用时](EVALUATIONS.md)

从目录中选择所需的输入尺寸和数据类型，把用例名传给 `--case`。[用例目录](catalog/README.md)

## 跑一个用例

在仓库根目录用下面的命令列出 W4A16 用例。

```bash
python3 -m tpu_benchmark.run list --family w4a16
```

开始测试前，先构建 TileLang 和 TVM，并指定 BM1690E 的 PPL SDK。脚本默认从 `build-tpu` 加载构建。用 `TILELANG_LIBRARY_PATH`、`TVM_LIBRARY_PATH` 和 `TVM_PYTHON_PATH` 可以另选构建与 TVM 的 Python 包，用 `BM1690E_PYTHON` 可以指定 Python 解释器。[构建指南](../README.md)

下面以一个 W4A16 用例为例。`cmodel` 在模拟器中把算子输出与 CPU 结果比对。`pcie` 读取同一目录下的检查记录，在板卡上重复运行算子并记录用时。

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

在两条运行命令里重复传入 `--case` 可选多个用例，传入 `--family` 可选一类算子。省略这两个筛选参数时，示例命令会跑全套用例。实板测量使用设备 0。同一张板卡上的测试进程共用 `--queue` 指定的锁文件。

`--backend both` 会把两种后端都跑一遍。只测一种时，填 `tpukernel` 或 `rv`。显式选择后端时，默认从调用算子计到电脑取回结果。加 `--timing registered` 可以按较早的实板结果所用的方式计时。省略 `--backend` 时，命令自动采用用例文件里的后端和测法。[计时方法](docs/DESIGN.md#计时方法)

运行中断后，用原来的源码、构建和输出目录，加 `--resume` 继续还没开始的用例。重测失败的板卡任务时给一个新的 `--block` 编号。模拟器检查失败时用新输出目录重测。

## 从原始记录重建结果页

| 记录 | 什么时候看 |
| --- | --- |
| [双后端测试记录](evidence/paired-receipts.tar.gz) | 重算 15 个用例的对照表。内含 420 次板卡用时和两种后端的模拟器检查记录。 |
| [较早的板卡测试记录](evidence/historical-receipts.tar.gz) | 查询全部 161 个用例的用时。另有 4 条 GEMM 改分块后的结果。 |
| [早期模拟器复查](evidence/validation/cmodel-confirmation.tar.gz) | 排查早期版本的算子输出和设备调用次数。 |
| [边界用例记录](evidence/validation/edges.json) | 查分页尾部、状态续算、解包和行索引等检查。 |

用前两份记录生成完整结果页。

```bash
mkdir -p "$HOME/tmp"
bench_paired=$(mktemp -d "$HOME/tmp/tpu-benchmark-paired.XXXXXXXX")
bench_history=$(mktemp -d "$HOME/tmp/tpu-benchmark-history.XXXXXXXX")
tar -xzf tpu_benchmark/evidence/paired-receipts.tar.gz -C "$bench_paired"
tar -xzf tpu_benchmark/evidence/historical-receipts.tar.gz -C "$bench_history"
python3 -m tpu_benchmark.reporting "$bench_paired" --history "$bench_history"
```

## 查实现和修改用例

算子实现在 `operators/`。先在算子入口找到对应模块，可用 PyTorch 参考实现核对输出。[算子入口](operators/__init__.py) · [参考实现](operators/reference.py)

尺寸、类型和来源写在用例清单中。改动清单后，可用 `python3 -m tpu_benchmark.reporting --catalog` 重建用例目录。板卡测量的步骤与结果汇总由两个程序负责。[用例清单](catalog/workloads.jsonl) · [运行程序](run/__init__.py) · [报告生成程序](reporting/__main__.py)

用 `python3 -m tpu_benchmark.validation --help` 可以查看如何比对两个 NPZ 文件里的输出。涉及分页和状态的独立检查在模拟器中运行。[数值检查工具](validation.py) · [边界检查](check_edges.py) · [检查方法](docs/DESIGN.md#怎么核对结果)
