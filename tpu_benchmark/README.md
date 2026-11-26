# BM1690E 算子测试

本套测试包含 15 类算子、161 个用例。每个用例都需要在 TPU-Kernel 和 RV 上通过模拟器检查并完成板卡计时。结果页按用例列出两种后端的用时，未完成的地方标明原因。[实板结果](EVALUATIONS.md) · [用例目录](catalog/README.md) · [测试方法](docs/DESIGN.md)

## 运行测试

从仓库根目录运行命令。先构建 TileLang 和 TVM，并准备 BM1690E 的 PPL SDK。脚本默认从 `build-tpu` 加载构建。可用 `TILELANG_LIBRARY_PATH`、`TVM_LIBRARY_PATH` 和 `TVM_PYTHON_PATH` 选择已有构建，用 `BM1690E_PYTHON` 选择 Python 解释器。[构建指南](../README.md)

下面的命令先用 CModel 核对全套用例的输出，再用板卡 0 测量用时。两步使用同一输出目录。使用同一张板卡的任务共用 `--queue` 指定的锁文件。[计时方法](docs/DESIGN.md#计时方法)

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p tpu_benchmark/.runs "$HOME/tmp/tilelang"
bench_out=$(mktemp -d "$PWD/tpu_benchmark/.runs/bm1690e.XXXXXXXX")
bench_queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"

./tpu_benchmark/env.sh cmodel --backend both --timing call --out "$bench_out" --timeout 540
./tpu_benchmark/env.sh pcie --backend both --timing call --out "$bench_out" --queue "$bench_queue" --timeout 540
python3 -m tpu_benchmark.reporting "$bench_out"
```

只测部分用例时，两条运行命令使用相同的 `--case` 或 `--family`。用例名可从目录查找，也可用 `python3 -m tpu_benchmark.run list --family w4a16` 列出一类用例。[用例目录](catalog/README.md)

某批运行中断后，保留原来的代码、构建、输出目录和参数，追加 `--resume`。重测失败的板卡用例时，在同一目录内指定新的 `--block` 编号。模拟器检查失败时，用新的输出目录重测。

## 更新结果

每批测完后，从本地输出目录更新同一份 `EVALUATIONS.md`。同一构建和计时设置下的补测可以用原输出目录。修改某个算子或其输入后，用新目录核对并重测受影响的用例，更新这些行和对应的代码版本。修改两种后端共用的编译构建或计时设置时，用新目录重测全套。

整套测试完成后，可以直接生成结果页。

```bash
python3 -m tpu_benchmark.reporting "$bench_out" > "$bench_out/EVALUATIONS.md" &&
    mv "$bench_out/EVALUATIONS.md" tpu_benchmark/EVALUATIONS.md
```

逐次用时、日志和生成的程序都保存在本地 `.runs/` 下，由 Git 忽略。提交时保留结果页、算子代码、用例和测试工具。

## 查实现和用例

每个算子的 TileLang 实现可以从 `operators/` 下的入口查到。同目录内的 PyTorch 代码提供核对输出用的参考实现。[算子入口](operators/__init__.py) · [参考实现](operators/reference.py)

尺寸、数据类型和出处保存在用例清单中。修改清单后，用下面的命令更新用例目录。[用例清单](catalog/workloads.jsonl)

```bash
python3 -m tpu_benchmark.reporting --catalog > tpu_benchmark/catalog/README.md
```
