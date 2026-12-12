# BM1690E 算子基准

在同一张 BM1690E 板卡上比较 TileLang-TPU 的 TPU-Kernel 和 RV 后端。测试包括矩阵乘法、归一化、注意力、混合专家和量化计算。每个算子有多组输入尺寸和参数，例如矩阵乘法可以固定权重形状，改变输入行数来观察时延。[时延结果](docs/EVALUATIONS.md) · [输入配置](catalog/README.md) · [测试设计](docs/DESIGN.md)

## 运行测试

在 x86_64 Linux 主机上，从当前分支的仓库根目录使用 Bash 执行。按[安装指南](../docs/get_started/Installation.md)准备 PPL 1.7 SDK，设置 `PPL_PROJECT_ROOT`，并在当前检出目录构建 TileLang 和 TVM。基准需要 Python 3.10 或更高版本，以及提供 `torch.nn.functional.rms_norm` 的 PyTorch（2.4 起）。本次实测使用 Python 3.10.12 和 CPU 版 PyTorch 2.9.1。激活安装了项目依赖的虚拟环境，或将 `BM1690E_PYTHON` 设为该环境中 Python 的绝对路径。

CModel 需要 `bubblewrap`（`bwrap`）和可用的 Linux 用户命名空间。仓库和结果目录应位于主机的 `/tmp` 之外。实卡阶段使用设备 0，需要 BM1690E 的 TPUv7 驱动及运行时、`tpu-smi` 和 `fuser`（Ubuntu/Debian 的 `psmisc` 包）。脚本默认从 `build-tpu/` 和 `build-tpu/tvm/` 加载本次构建的库。使用其他构建目录时，分别设置 `TILELANG_LIBRARY_PATH` 和 `TVM_LIBRARY_PATH`；若 TVM 的 Python 源码也在其他目录，将 `TVM_PYTHON_PATH` 和 `TVM_IMPORT_PYTHON_PATH` 同时指向对应的 `python/` 目录。

### 选择测试范围

在同一个 Bash 会话中设置以下变量。SDK 路径默认沿用安装指南的目录；已导出的 `PPL_PROJECT_ROOT` 优先。`selection=()` 运行全套。首次核验环境可取消单个 GEMM 配置前的注释；只测一组算子时，取消对应 `--family` 行的注释。每次只选一行。多项任务共用设备 0 时，`bench_queue` 要指向它们约定的同一个可写锁文件；示例路径适用于同一用户下的任务。锁被占用时，命令会直接退出。

```bash
export PPL_PROJECT_ROOT="${PPL_PROJECT_ROOT:-$HOME/toolchains/ppl_v1.7.122-g05ebfb36-20260528}"
bench_python="${BM1690E_PYTHON:-python3}"
bench_queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
selection=()
# selection=(--case gemm_trace_m1_n4096_k4096)
# selection=(--family row_gather --family mhc)
# selection=(--family gqa_prefill --family paged_decode --family mla_decode --family gdn)
# selection=(--family moe --family csa_decode --family msa_prefill)
```

全套覆盖 15 类算子的 161 组输入配置。4 组 GEMM 各有一个额外分块方案，共 165 行结果。每行测试两个后端和两个随机种子，因此 CModel 和实卡各运行 660 项。以上三个算子组合分别有 18、47 和 24 组输入配置。[输入配置](catalog/README.md)

### 验证并计时

以下命令先在 CModel 中对照 PyTorch 参考结果，所选任务全部通过后才在设备 0 上串行测量。两步共用同一个输出目录、编译器、SDK 和 Python 环境。每个测试进程只加载一个编译好的 kernel。每份实卡输入预热 5 次，再采样 15 次；全套共采集 9,900 个时延样本。[正确性检查](docs/DESIGN.md#怎么核对结果) · [计时范围](docs/DESIGN.md#板上时间戳)

```bash
mkdir -p tpu_benchmark/.runs &&
    bench_out=$(mktemp -d "$PWD/tpu_benchmark/.runs/device.XXXXXXXX") &&
    echo "本次输出目录 $bench_out" &&
    args=("${selection[@]}" --backend both --timing device --out "$bench_out") &&
    ./tpu_benchmark/env.sh cmodel "${args[@]}" --jobs 2 --timeout 900 &&
    ./tpu_benchmark/env.sh pcie "${args[@]}" --queue "$bench_queue" --resident-warmups 5 --resident-repeats 15 --timeout 900 &&
    "$bench_python" -m tpu_benchmark.reporting "$bench_out"
```

采样记录、日志和生成的程序位于 `$bench_out`。每项实卡任务开始和结束时都要求设备 0 空闲。运行器检查设备文件无占用，且 `tpu-smi` 返回 `Active`、内存占用 `0MB`、利用率 `0%`。检查失败会停止该批次。可在 `$bench_out/pcie-index-0.json`（首次运行）查看原因。

运行中断后，保留原输出目录，在原来的 CModel 或 PCIe 命令末尾添加 `--resume`，继续尚未记录的任务。已记录为失败的任务会被跳过。如果 CModel 失败或留下了没有完整记录的用例目录，修复原因后用新的输出目录从 CModel 开始。重测实卡失败项时，可保留通过的 CModel 结果，给 PCIe 命令指定未用过的批次编号（如 `--block 1`）；同一配置的两个后端和两个种子应在同一批次测完。

## 更新结果页

将 Markdown 报告导出到本次运行目录。若另开 Bash 会话，将 `bench_out` 设为运行时打印的输出目录，并使用同一 Python 环境。只复测部分配置时，把已测的行更新到[时延结果页](docs/EVALUATIONS.md)，并注明测量条件。更换构建或计时方式时，创建新的运行目录。设备时延以微秒计。

```bash
"${BM1690E_PYTHON:-python3}" -m tpu_benchmark.reporting "$bench_out" > "$bench_out/EVALUATIONS.md"
```

## 查实现和输入配置

TileLang-TPU 算子与 PyTorch 参考实现都在 `operators/` 下。尺寸、数据类型和出处保存在输入清单中。[TileLang-TPU 算子](operators/__init__.py) · [PyTorch 参考](operators/reference.py) · [输入清单](catalog/workloads.jsonl)

修改输入清单后可重新生成配置页。

```bash
catalog_out=$(mktemp) &&
    "${BM1690E_PYTHON:-python3}" -m tpu_benchmark.reporting --catalog > "$catalog_out" &&
    cp "$catalog_out" tpu_benchmark/catalog/README.md && rm -f "$catalog_out"
```
