# TileLang-TPU

Write tiled kernels for SOPHGO TPUs in [TileLang](https://github.com/tile-ai/tilelang),
a Python language for expressing operations on blocks of data. Generate
TPU-Kernel and RV Tensor code from the same kernel on BM1690E, then run it
using the [SOPHGO PPL](https://github.com/sophgo/PPL) SDK.

## Supported Targets

| Chip | Physical cores | Programming models | Runtime modes |
| --- | ---: | --- | --- |
| BM1690 | 8 | TPU-Kernel | CModel, PCIe |
| BM1690E | 4 | TPU-Kernel, RV Tensor | CModel, PCIe |

CModel simulates the TPU on the host CPU. The supervised PCIe demo runner
currently requires BM1690E. See the
[PCIe validation sequence](tpu_demo/README.md#cmodel-and-pcie-validation).

## Quick Start

Follow [Build from source](docs/get_started/Installation.md#build-from-source)
in the installation guide. Generating source only needs the Python environment
and the native build. The SDK and a runtime are needed to execute a kernel.

### One Matmul, Two Backends

The [FP16 matmul](tpu_demo/matmul/matmul.py) uses `T.ppl_copy` and `T.ppl_gemm`
for data movement and tiled matrix multiplication. From the repository root
with the Python environment active, generate source for both BM1690E backends
and print the matrix multiplication instruction each one emits.

```bash
python - <<'PY'
import tilelang
from tpu_demo.matmul import build_matmul

program = build_matmul(dtype="float16")
for model in ("tpukernel", "rv"):
    artifact = tilelang.lower(
        program,
        target=f"tpu -mcpu=bm1690e -tpu-programming-model={model}",
        runtime_mode="cmodel",
    )
    for line in artifact.kernel_source.splitlines():
        if "tpu_bdc_fp_mm(" in line or "rvt_fmm2a_nn(" in line:
            print(model, line.strip().split("(", 1)[0])
            break
PY
```

Expect these two lines.

```text
tpukernel tpu_bdc_fp_mm
rv rvt_fmm2a_nn
```

Run the same matmul and check it against PyTorch in
[CModel](docs/get_started/Installation.md#run-a-kernel-in-cmodel), or follow
it through [the compiler](docs/compiler/index.md) to see how it is lowered.

## Operator Examples

The [demo guide](tpu_demo/README.md) includes elementwise arithmetic, matmul,
RMSNorm, RoPE, SwiGLU, and FlashAttention. Use the [operation mapping](tpu_demo/OP_MAPPING.md)
to look up supported programming models and data types for `T.ppl_*` operations.

## BM1690E Benchmarks

The [benchmark guide](tpu_benchmark/README.md) shows how to validate workloads
against PyTorch in CModel and measure device latency over PCIe. The
[workload catalog](tpu_benchmark/catalog/README.md) includes GEMM, attention,
and mixture-of-experts workloads. Compare both backends in the
[published results](tpu_benchmark/docs/EVALUATIONS.md).

## Development

Rebuild after C++ changes with `cmake --build build-tpu --parallel`. With the
[test dependencies installed](docs/get_started/Installation.md#install-test-dependencies),
run the core TPU code generation tests.

```bash
python -m pytest -q testing/python/jit/test_tpu_core_codegen.py -k 'not pcie'
```

Run `./format.sh` before submitting changes. See [Contributing](CONTRIBUTING.md)
for build, test, and contribution instructions.

TileLang-TPU is distributed under the [MIT License](LICENSE).
