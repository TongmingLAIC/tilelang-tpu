# BM1690E 算子评测

评测库提供 15 类算子、161 个配置的 TileLang 实现，以及独立的 PyTorch 数值参考。GEMM、W4A16 和各类注意力均有独立的实现模块。两后端共用张量准备和适用的设备程序。[算子实现](operators/__init__.py) · [配置与来源](WORKLOADS.md) · [评测设计](DESIGN.md)

[逐算子用时](EVALUATIONS.md)先展示 15 个代表配置的双后端实板对照，再给出 161 个配置的历史结果。对照从给定的主机张量计到取回一个算子的输出，包含主机编排、模块装卸和数据传输。每份输入预热 2 次、计时 7 次，把 7 个读数排序后取中间值，再对两份输入的结果取平均。CModel 用于数值验收。

## 运行

在仓库根目录构建 TileLang 与 TVM，并指定 BM1690E 的 PPL SDK。默认从 `build-tpu` 加载构建，可通过 `TILELANG_LIBRARY_PATH`、`TVM_LIBRARY_PATH`、`TVM_PYTHON_PATH` 和 `BM1690E_PYTHON` 选择对应环境。[构建指南](../README.md)

```bash
export PPL_PROJECT_ROOT=/absolute/path/to/ppl-sdk
mkdir -p "$HOME/tmp/tilelang"
out=$(mktemp -d "$HOME/tmp/tpu-benchmark.XXXXXXXX")
queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
cases=(--case w4_m1_n1024_k4096_g128)

./tpu_benchmark/env.sh list --backend both "${cases[@]}"
./tpu_benchmark/env.sh cmodel --backend both "${cases[@]}" --out "$out" --jobs 6 --timeout 540
./tpu_benchmark/env.sh pcie --backend both "${cases[@]}" --out "$out" --queue "$queue"
python3 -m tpu_benchmark.reporting "$out" --paired
```

重复 `--case` 可选择多个配置。设 `cases=()` 运行全目录。`--backend tpukernel` 和 `--backend rv` 可单独采集一侧。`--timing registered` 复用历史配置的计时起止点。省略后端选项时，按清单登记的后端和起止点执行。

实板运行使用设备 0，并核对同一目录中的 CModel 回执。中断后可传入 `--resume` 继续原计划中尚未启动的用例。在新 `--block` 中重测失败的实板用例，用新目录复测失败的 CModel 用例。

## 从回执重算

新归档保存双后端的数值验收和实板回执，历史归档保存 165 条用时记录。报告按采集计划、输入摘要、生成程序与设备状态核对每次计时。[双后端回执](evidence/paired-receipts.tar.gz) · [历史回执](evidence/receipts.tar.gz)

```bash
mkdir -p "$HOME/tmp"
paired=$(mktemp -d "$HOME/tmp/tpu-benchmark-paired.XXXXXXXX")
history=$(mktemp -d "$HOME/tmp/tpu-benchmark-history.XXXXXXXX")
tar -xzf tpu_benchmark/evidence/paired-receipts.tar.gz -C "$paired"
tar -xzf tpu_benchmark/evidence/receipts.tar.gz -C "$history"
python3 -m tpu_benchmark.reporting "$paired" --history "$history"
```

上述命令重建逐算子用时页。用 `--paired` 单独生成新对照表，用 `--json` 导出用时、验收和样本统计，用 `--catalog` 重建配置页。早期复验和边界检查也保留了原始回执。[CModel 复验](evidence/cmodel-confirmation.tar.gz) · [边界检查](evidence/edges.json)
