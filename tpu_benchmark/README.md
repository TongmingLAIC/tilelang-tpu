# BM1690E 算子基准

在同一张 BM1690E 板卡上比较 TileLang-TPU 的 TPU-Kernel 和 RV 后端。测试包括矩阵乘法、归一化、注意力、混合专家和量化计算。每个算子有多组输入尺寸和参数，例如矩阵乘法可以固定权重形状，改变输入行数来观察时延。[时延结果](docs/EVALUATIONS.md) · [输入配置](catalog/README.md) · [测试设计](docs/DESIGN.md)

## 运行测试

从仓库根目录执行。先构建 TileLang 和 TVM，并将 `PPL_PROJECT_ROOT` 设为 BM1690E 的 PPL SDK 路径。脚本默认使用 `build-tpu`。已有构建可通过 `TILELANG_LIBRARY_PATH`、`TVM_LIBRARY_PATH` 和 `TVM_PYTHON_PATH` 指定。可用 `BM1690E_PYTHON` 指定安装了依赖的 Python 解释器。[构建指南](../README.md)

第一条测试命令在 CModel 模拟器中检查输出，第二条在板卡 0 上计时。两条命令使用相同的输出目录。多项任务使用同一张板卡时，`--queue` 指向同一个锁文件。[正确性检查](docs/DESIGN.md#怎么核对结果) · [计时方法](docs/DESIGN.md#计时方法)

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p tpu_benchmark/.runs "$HOME/tmp/tilelang"
bench_out=$(mktemp -d "$PWD/tpu_benchmark/.runs/bm1690e.XXXXXXXX")
bench_queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"

./tpu_benchmark/env.sh cmodel --backend both --timing call --out "$bench_out" --timeout 540
./tpu_benchmark/env.sh pcie --backend both --timing call --out "$bench_out" --queue "$bench_queue" --timeout 540
python3 -m tpu_benchmark.reporting "$bench_out"
```

只测一组输入时，在两条测试命令中加上相同的 `--case`。例如，`--case gemm_trace_m1_n4096_k4096` 测试输入行数为 1、权重矩阵为 4096 × 4096 的 BF16 矩阵乘法。按算子运行可用 `--family gemm`。[配置名称](catalog/README.md#gemm)

## 更新结果页

全套测试完成后，可以把生成的表格写入结果页。只重测部分配置时，更新结果页中对应的行。更换编译构建或计时方法后，使用新的输出目录运行全套测试。

```bash
python3 -m tpu_benchmark.reporting "$bench_out" > "$bench_out/EVALUATIONS.md" &&
    mv "$bench_out/EVALUATIONS.md" tpu_benchmark/docs/EVALUATIONS.md
```

运行中断时，可以用原参数加 `--resume` 继续。需要重新执行失败的板卡测试时，用原输出目录并指定新的 `--block` 编号。CModel 检查失败时，修复后换新目录重跑。采样记录、日志和生成的程序保存在本地 `.runs/` 下，由 Git 忽略。

## 查实现和输入配置

TileLang-TPU 算子与 PyTorch 参考实现都在 `operators/` 下。尺寸、数据类型和出处保存在输入清单中。[TileLang-TPU 算子](operators/__init__.py) · [PyTorch 参考](operators/reference.py) · [输入清单](catalog/workloads.jsonl)

修改输入清单后可重新生成配置页。

```bash
python3 -m tpu_benchmark.reporting --catalog > tpu_benchmark/catalog/README.md
```
