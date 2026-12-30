# BM1690E operator benchmarks

Compare the TPU-Kernel and RV Tensor (RV) backends on the same BM1690E
workloads. Start with a single case in CModel to check the build against a
PyTorch CPU reference. If you have a board, reuse that run directory to
measure device latency over PCIe.

[Workload catalog](catalog/README.md) · [Published results](docs/EVALUATIONS.md) ·
[Benchmark design](docs/DESIGN.md)

## Find a workload

Run the commands below from the repository root in Bash. Listing cases only
requires Python 3.10 or later. Each JSON line describes one case and backend.

```bash
./tpu_benchmark/env.sh list --family row_gather --backend both --timing device
```

Use `--case` with an ID from the [catalog](catalog/README.md) or `--family` with
a section name. Repeat either flag to select multiple cases or families. When
you supply both flags, a case must match both filters.

## Set up the environment

Follow the [installation guide](../docs/get_started/Installation.md) on x86-64
Linux. Build TileLang and TVM from this checkout, set `PPL_PROJECT_ROOT` to the
PPL 1.7 SDK, and activate the project environment. The suite requires Python
3.10 or later and PyTorch 2.4 or later for `torch.nn.functional.rms_norm`.
You can also set `BM1690E_PYTHON` to the absolute path of the interpreter.

- **CModel** requires `bubblewrap` (`bwrap`) and Linux user namespaces. Keep the
  checkout and results outside the host's `/tmp`. Each worker has a private
  `/tmp` mount.
- **PCIe** requires a BM1690E board, the TPUv7 driver and runtime, `tpu-smi`,
  and `fuser` (the `psmisc` package on Debian and Ubuntu). The runner uses
  device 0. On a shared host, your account needs read and write access to
  `/run/lock/tilelang-tpu-device-0.lock` if it already exists.
- **Custom builds** can override `TILELANG_LIBRARY_PATH` and `TVM_LIBRARY_PATH`,
  which default to `build-tpu/` and `build-tpu/tvm/`. If TVM lives elsewhere,
  set `TVM_IMPORT_PYTHON_PATH` to its `python/` directory. The launcher also
  accepts `TVM_PYTHON_PATH` as a fallback.

## Validate one case in CModel

The following example gathers 128 rows of 128 BF16 values. It runs both
backends with seeds 73 and 2026. Expect four lines ending in `passed`.
CModel validation requires no physical device.

```bash
bench_python="${BM1690E_PYTHON:-python3}"
selection=(--case gather_m128_d128_ordered)
mkdir -p tpu_benchmark/.runs &&
    bench_out=$(mktemp -d "$PWD/tpu_benchmark/.runs/device.XXXXXXXX") &&
    printf 'Run directory: %s\n' "$bench_out" &&
    args=("${selection[@]}" --backend both --timing device --out "$bench_out") &&
    ./tpu_benchmark/env.sh cmodel "${args[@]}" --jobs 2 --timeout 900
```

For a different run, change `selection` before creating a fresh directory.
For example, `selection=(--family gqa_prefill --family paged_decode)` selects
two attention families. Use `selection=()` for the full suite.

The full suite covers 161 cases in 15 families. Four GEMM cases have a second
tiling schedule, giving 165 case and schedule combinations. With two backends
and two seeds, each stage runs 660 tasks.

## Measure device latency over PCIe

After every selected CModel task passes, run the following commands in the
same shell. Keep the checkout, build, SDK, interpreter, and `args` unchanged.
Set `bench_queue` to the same writable lock file for all benchmark jobs sharing
device 0. The example uses a per-user queue. The runner also acquires the
system device lock for each task.

```bash
bench_queue="$HOME/tmp/tilelang/bm1690e_cooptimization_device0.lock"
./tpu_benchmark/env.sh pcie "${args[@]}" --queue "$bench_queue" \
    --resident-warmups 5 --resident-repeats 15 --timeout 900 &&
    "$bench_python" -m tpu_benchmark.reporting "$bench_out"
```

The runner checks the first output before warmup and the last output after
sampling. It records 15 samples per task, or 9,900 for a full run. The
[device timer](docs/DESIGN.md#device-timestamps) measures computation and
internal transfers in microseconds. Use `--timing call` in both stages of a
fresh run to measure the full host call instead.

### Recover an interrupted run

- Inspect `cmodel-index.json`, `pcie-index-0.json`, and the per-task logs under
  `$bench_out/runs/`. Before and after each PCIe task, device 0 must have no
  open handles and `tpu-smi` must report `Active`, `0MB` used, and `0%`
  utilization. If a lock is busy or inaccessible, resolve the contention or
  permissions with the host administrator before retrying.
- Add `--resume` to the original command to continue unrecorded tasks.
  The runner skips indexed tasks, including failures. After a failed CModel
  check or an incomplete CModel task directory, fix the cause and start in a
  fresh directory.
- To retry PCIe with valid CModel results, use an unused batch ID such as
  `--block 1`. Run both backends and both seeds in the same batch so the
  reporter can compare them. A new build or timing mode requires a fresh run.

## Inspect and maintain results

The reporter reads the saved validation records and timestamps. Use
`--blocks 1 2` to select specific PCIe batches. These commands save a local
Markdown report and the underlying statistics.

```bash
"$bench_python" -m tpu_benchmark.reporting "$bench_out" --markdown "$bench_out/EVALUATIONS.md"
"$bench_python" -m tpu_benchmark.reporting "$bench_out" --json > "$bench_out/results.json"
```

Keep [published results](docs/EVALUATIONS.md) tied to the build, hardware, and
sampling policy used for the measurements. For a partial rerun, update only the
measured rows and identify the conditions that changed.

The [operator implementations](operators/__init__.py) and
[PyTorch references](operators/reference.py) share the
[input and output definitions](catalog/definitions.json). After editing the
[workload manifest](catalog/workloads.jsonl), regenerate the catalog and run
the host-side regression tests.

```bash
catalog_out=$(mktemp) &&
    "$bench_python" -m tpu_benchmark.reporting --catalog > "$catalog_out" &&
    cp "$catalog_out" tpu_benchmark/catalog/README.md && rm -f "$catalog_out"
"$bench_python" -m pytest -q testing/python/jit/test_tpu_benchmark_runner.py
```
