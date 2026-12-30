#!/usr/bin/env bash
# Use the selected TileLang build, TVM checkout, and PPL SDK.
set -euo pipefail

root=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export PYTHONDONTWRITEBYTECODE=1

# Catalog queries and help only use the Python standard library.
case "${1:-}" in
    cmodel|pcie)
        export PPL_PROJECT_ROOT="${PPL_PROJECT_ROOT:?set PPL_PROJECT_ROOT to the BM1690E PPL SDK}"
        export PPL_RUNTIME_PATH="${PPL_RUNTIME_PATH:-$PPL_PROJECT_ROOT/deps}"
        export TILELANG_LIBRARY_PATH="${TILELANG_LIBRARY_PATH:-$root/build-tpu}"
        export TVM_LIBRARY_PATH="${TVM_LIBRARY_PATH:-$root/build-tpu/tvm}"
        export TVM_IMPORT_PYTHON_PATH="${TVM_IMPORT_PYTHON_PATH:-${TVM_PYTHON_PATH:-$root/3rdparty/tvm/python}}"
        export PYTHONPATH="$TVM_IMPORT_PYTHON_PATH${PYTHONPATH:+:$PYTHONPATH}"
        export LD_LIBRARY_PATH="$TILELANG_LIBRARY_PATH:$TVM_LIBRARY_PATH${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        ;;
esac

export PYTHONPATH="$root${PYTHONPATH:+:$PYTHONPATH}"
exec "${BM1690E_PYTHON:-python3}" -m tpu_benchmark.run "$@"
