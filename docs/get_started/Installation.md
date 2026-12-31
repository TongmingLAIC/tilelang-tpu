# Installing TileLang-TPU

This guide builds TileLang-TPU on an x86-64 Linux host using Python 3.10. The
native build is enough to generate and inspect TPU source. Follow the optional
runtime setup to execute a kernel in CModel or on a PCIe board.

## Build from source

The native build uses a C++17 compiler and CMake 3.26 or later.

### Install system packages

Install the system packages on Ubuntu or Debian.

```bash
sudo apt-get update
sudo apt-get install -y \
  build-essential ca-certificates git \
  python3 python3-dev python3-venv \
  libedit-dev libtinfo-dev libxml2-dev zlib1g-dev
```

### Clone TileLang-TPU

Choose a checkout directory outside `/tmp` so the isolated CModel worker can
read the source tree.

```bash
git clone --branch feature/sg2260e-rv-support https://github.com/TongmingLAIC/tilelang-tpu.git
cd tilelang-tpu
git submodule update --init --recursive 3rdparty/tvm
```

The TPU build uses the TVM revision included as a submodule. The remaining
commands assume that the current directory is the TileLang-TPU repository root.

### Create a Python environment

Replace `python3` with the path to your Python 3.10 interpreter if needed.
The environment includes CMake and the Python dependencies.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools wheel
python -m pip install -r requirements.txt "cmake>=3.26"
```

### Build and verify

Build the native libraries and verify that TileLang imports from this checkout.

```bash
./build_tpu.sh
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
python -c 'import tilelang; print(tilelang.__version__)'
```

TileLang finds `build-tpu/libtilelang_module.so` and `build-tpu/tvm/libtvm.so`
automatically. With the import working, try the
[source generation example](../../README.md#quick-start). You can stop here
if you only need to inspect generated source.

### Install test dependencies

Install these dependencies if you plan to run the test suite.

```bash
python -m pip install -r requirements-test.txt
```

## Set up the PPL SDK

Follow this step to run kernels in CModel or over PCIe.

Use the full development package with the PPL 1.7 layout. The commands below
use the official [SOPHGO PPL v1.7.122 release](https://github.com/sophgo/PPL/releases/tag/v1.7.122)
as an example and install the release asset
[`ppl_v1.7.122-g05ebfb36-20260528.tar.gz`](https://github.com/sophgo/PPL/releases/download/v1.7.122/ppl_v1.7.122-g05ebfb36-20260528.tar.gz)
under `$HOME/toolchains`.

For an existing PPL 1.7 installation, export `PPL_PROJECT_ROOT` with the path
to its SDK directory and proceed to the chip map check. To download the example
release, install `curl` if it is missing.

```bash
sudo apt-get install -y curl
mkdir -p "${HOME}/toolchains"
curl -fL \
  https://github.com/sophgo/PPL/releases/download/v1.7.122/ppl_v1.7.122-g05ebfb36-20260528.tar.gz \
  -o "${HOME}/toolchains/ppl_v1.7.122-g05ebfb36-20260528.tar.gz"
tar -xzf "${HOME}/toolchains/ppl_v1.7.122-g05ebfb36-20260528.tar.gz" \
  -C "${HOME}/toolchains"

export PPL_PROJECT_ROOT="${HOME}/toolchains/ppl_v1.7.122-g05ebfb36-20260528"
```

`PPL_PROJECT_ROOT` must point to the extracted directory that contains
`deps/`. Check the chip map before continuing.

```bash
python - <<'PY'
import json
import os
from pathlib import Path

chip_map_path = Path(os.environ["PPL_PROJECT_ROOT"]) / "deps/chip/chip_map.json"
chip_map = json.loads(chip_map_path.read_text(encoding="utf-8"))
print(f"BM1690:  {chip_map['bm1690']}")
print(f"BM1690E: {chip_map['bm1690e']}")
PY
```

Expect the following chip mappings.

```text
BM1690:  tpub_7_1
BM1690E: tpub_7_1_e
```

## Run a kernel in CModel

CModel simulates the TPU on the host CPU. After
[setting up the PPL SDK](#set-up-the-ppl-sdk), install `bubblewrap` and make sure
Linux user namespaces are available. The launcher uses both to give each run
its own `/tmp`.

```bash
sudo apt-get install -y bubblewrap
```

To check that the SDK includes the CModel components for both chips, run the
following.

```bash
python - <<'PY'
import os

from tilelang.jit.adapter.ppl_layout import resolve_ppl_layout

root = os.environ["PPL_PROJECT_ROOT"]
for chip in ("bm1690", "bm1690e"):
    layout = resolve_ppl_layout(root, chip)
    layout.require_runtime("cmodel")
    if chip == "bm1690e":
        layout.require_rvt_api()
    print(f"{chip}: {layout.arch}, {layout.physical_core_count} cores")
PY
```

Expect the architecture and core count for each chip.

```text
bm1690: tpub_7_1, 8 cores
bm1690e: tpub_7_1_e, 4 cores
```

Run the same FP16 matmul as the [source generation example](../../README.md#quick-start).
The launcher creates the result directory. Choose a fresh path for each run.

```bash
run_dir="$HOME/tmp/tilelang/matmul-rv-$(date +%s%N)"
python -m tilelang.jit.tpu_cmodel --output-dir "$run_dir" -- \
  python -m tpu_demo.run \
  --case matmul.float16 \
  --chip bm1690e \
  --programming-model rv \
  --runtime-mode cmodel && printf 'Results in %s\n' "$run_dir"
```

Look in `$run_dir` for the result and logs.

- `stdout.log` contains the demo JSON with the PyTorch comparison. Look for
  `"status": "passed"` here to confirm the numerical check passed.
- `stderr.log` contains diagnostics from the worker and launcher.
- `isolation_summary.json` reports the launcher status, exit code, and duration.

Set `--programming-model tpukernel` to run the TPU-Kernel version. For more
cases, see the [TPU demo guide](../../tpu_demo/README.md).

## Run kernels over PCIe

After [setting up the PPL SDK](#set-up-the-ppl-sdk), install the TPUv7 driver
and runtime supplied with your BM1690 or BM1690E card. If the runtime is
installed outside the default
`/opt/tpuv7/tpuv7-current/lib`, set its library directory before running the
checks.

```bash
export TILELANG_TPU_PCIE_RUNTIME_PATH=/absolute/path/to/tpuv7-runtime/lib
```

Check the device and runtime library.

```bash
tpu-smi
test -f "${TILELANG_TPU_PCIE_RUNTIME_PATH:-/opt/tpuv7/tpuv7-current/lib}/libtpuv7_rt.so"
```

If the SDK lacks `riscv64-unknown-linux-gnu-gcc` under
`$PPL_PROJECT_ROOT/third_party/toolchains_dir/`, run the SDK's toolchain
downloader. The v1.7.122 archive above needs this step for PCIe.

```bash
sudo apt-get install -y wget
PPL_RUNTIME_PATH="$PPL_PROJECT_ROOT/deps" CHIP=bm1690e DEV_MODE=pcie \
  bash "$PPL_PROJECT_ROOT/deps/scripts/download_toolchain.sh"
```

The following check inspects the BM1690E PCIe compiler, firmware, and host
runtime without launching a kernel. Replace `bm1690e` with `bm1690` in either
Python check to inspect the BM1690 SDK components.

```bash
python - <<'PY'
import os

from tilelang.jit.adapter.ppl_layout import resolve_ppl_layout

layout = resolve_ppl_layout(os.environ["PPL_PROJECT_ROOT"], "bm1690e")
layout.require_runtime("pcie")
print(f"Cross-compiler: {layout.pcie_cross_gcc()}")
print(f"Firmware:       {layout.firmware_archive}")
print(f"Runtime:        {layout.pcie_runtime_lib()}")
PY
```

PCIe profiling also needs the TPUDNN headers and library included in the PPL
SDK. The following command checks both.

```bash
python - <<'PY'
import os

from tilelang.jit.adapter.ppl_layout import resolve_ppl_layout

layout = resolve_ppl_layout(os.environ["PPL_PROJECT_ROOT"], "bm1690e")
layout.require_profiling("pcie")
print("PCIe profiling is ready")
PY
```

The supervised demo runner currently requires `--chip bm1690e`. BM1690 PCIe
support is unverified on hardware. To run the BM1690E validation sequence,
set up [CModel](#run-a-kernel-in-cmodel) for the first two stages and follow
the [TPU demo guide](../../tpu_demo/README.md#cmodel-and-pcie-validation).

## Start a new shell

Restore the Python environment and source path in a new shell.

```bash
cd /absolute/path/to/tilelang-tpu
source .venv/bin/activate
export PYTHONPATH="$PWD${PYTHONPATH:+:${PYTHONPATH}}"
```

For CModel or PCIe execution, also restore `PPL_PROJECT_ROOT` from
[the SDK setup](#set-up-the-ppl-sdk). If you use a custom PCIe runtime path,
restore `TILELANG_TPU_PCIE_RUNTIME_PATH` as well.

## Update the installation

```bash
git pull --ff-only
git submodule update --init --recursive 3rdparty/tvm
./build_tpu.sh
```

After C++-only changes, run an incremental build.

```bash
cmake --build build-tpu --parallel 10
```

## Troubleshooting

### `PPL 1.7 SDK layout is required`

Set `PPL_PROJECT_ROOT` to the extracted SDK directory. The file
`$PPL_PROJECT_ROOT/deps/chip/chip_map.json` must exist.

### `libtilelang_module.so` or `libtvm.so` is missing

Run `./build_tpu.sh` from the repository root and keep the source tree on
`PYTHONPATH`.

### CMake is older than 3.26

Activate `.venv` and upgrade CMake.

```bash
python -m pip install --upgrade "cmake>=3.26"
```

### PCIe loads the CModel runtime

Set `TILELANG_TPU_PCIE_RUNTIME_PATH` to the installed TPUv7 board runtime. The
SDK path `deps/runtime/tpuv7-runtime/lib` is reserved for CModel.
