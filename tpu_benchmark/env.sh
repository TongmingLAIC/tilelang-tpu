#!/usr/bin/env bash
# Run the benchmark with the TileLang/TVM build and PPL SDK selected by the caller.
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export TILELANG_LIBRARY_PATH="${TILELANG_LIBRARY_PATH:-$root/build-tpu}"
export TVM_LIBRARY_PATH="${TVM_LIBRARY_PATH:-$root/build-tpu/tvm}"
export PPL_PROJECT_ROOT="${PPL_PROJECT_ROOT:?set PPL_PROJECT_ROOT to the BM1690E PPL SDK}"
export PPL_RUNTIME_PATH="${PPL_RUNTIME_PATH:-$PPL_PROJECT_ROOT/deps}"
export PYTHONPATH="$root:${TVM_PYTHON_PATH:-$root/3rdparty/tvm/python}${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$TILELANG_LIBRARY_PATH:$TVM_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export PYTHONDONTWRITEBYTECODE=1
exec "${BM1690E_PYTHON:-python3}" -m tpu_benchmark.run "$@"
