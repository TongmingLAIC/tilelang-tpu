# TPU Operator Examples

This directory contains user-facing TileLang examples for SOPHGO TPUs. The
operator packages export a `build_*` function for constructing a TileLang
program and a `run` function that executes one numerical comparison against a
PyTorch reference. The `pipeline_add` and `pipeline_matmul` packages instead
provide serial and manually double-buffered TPU-Kernel builders for compiler
experiments; their guarded numerical and device runners live under
`testing/python/jit/`. They do not implement automatic software pipelining.

See [OP_MAPPING.md](./OP_MAPPING.md) for the complete public-op mapping,
instruction selection, dtype matrix, and backend-specific restrictions.

## List and run examples

Follow the [CModel setup](../docs/get_started/Installation.md#run-a-kernel-in-cmodel).
Run commands from the repository root with the configured Python environment active.
Start by running the FP16 matmul from the [project quick start](../README.md#one-matmul-two-backends).

```bash
python -m tilelang.jit.tpu_cmodel \
  --output-dir "$HOME/tmp/tilelang/demo-rv-$(date +%s%N)" -- \
  python -m tpu_demo.run \
  --case matmul.float16 \
  --chip bm1690e \
  --programming-model rv \
  --runtime-mode cmodel
```

The example compares the result with PyTorch and reports `"status": "passed"`
on success. Run `python -m tpu_demo.run` inside the CModel launcher with a fresh
result directory. The launcher creates its temporary storage under `~/tmp/tilelang`.
To validate the same case in CModel for both chips and then on a board, follow
the [CModel and PCIe validation sequence](#cmodel-and-pcie-validation).

List every case.

```bash
python testing/python/jit/tpu_demo_ops_matrix.py --list-cases
```

List RV Tensor cases.

```bash
python testing/python/jit/tpu_demo_ops_matrix.py \
  --list-cases \
  --programming-model rv
```

## Operator support

The [case registry](cases.py) includes the basic examples below as well as
[Llama MLP](llama_mlp/llama_mlp.py), [paged attention](paged_attention/paged_attention.py),
[GPTQ W4A16](gptq_w4a16/gptq_w4a16.py), [W8A16 dequantization](w8a16_dq/w8a16_dq.py),
[W8A16 MLP](w8a16_mlp/w8a16_mlp.py), [MLA decode](mla_decode/mla_decode.py),
and [MoE experts](moe_experts/moe_experts.py). For the RV GPTQ implementation,
see the [dequantization notes (in Chinese)](LLAMA_OPERATOR_DEMO.md).

Use the [case listing](#list-and-run-examples) to see every registered workload.
Board validation requires passing CModel results and a successful run through
the [supervised PCIe matrix](#cmodel-and-pcie-validation).

| Operator | Default workload | FP16 | BF16 | FP32 | E4M3 | E5M2 | TPU-Kernel | RV Tensor |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Add | Elementwise `(4, 32)` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Subtract | Elementwise `(4, 32)` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Multiply | Elementwise `(4, 32)` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Divide | Elementwise `(4, 32)` | Yes | Yes | Yes | No | No | Yes | Yes |
| Matmul | `32 x 32` by `32 x 32`, tiled `16 x 16 x 16` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| RMSNorm | Weighted normalization on `(8, 64)` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| Split-K RMSNorm | `(8, 128)`, split into width-32 tiles | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| RoPE | `(8, 32)`, interleaved even/odd elements | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| SwiGLU | `(8, 32)` | Yes | Yes | Yes | Yes | Yes | Yes | Yes |
| FlashAttention | BSHD `(1, 32, 1, 16)`, causal and non-causal | Yes | Yes | Yes | Yes | Yes | Yes | Yes |

FP8 division is excluded because direct TPU-Kernel and RV instruction probes
do not produce a valid numerical result. Operators that require division,
exponential, reciprocal square root, or sum reduction convert their FP8
inputs to FP32, perform those independent primitive operations, and convert
the result back. The examples do not use fused sigmoid or fused RoPE ops.

The compiler supports BM1690 and BM1690E as PCIe targets. The supervised PCIe
demo runner currently requires `--chip bm1690e`.

| Target | TPU-Kernel CModel | TPU-Kernel PCIe | RV Tensor CModel | RV Tensor PCIe |
| --- | --- | --- | --- | --- |
| BM1690 | Yes | Supported, unverified | Not available | Not available |
| BM1690E | Yes | Yes | Yes | Yes |

## Kernel selection

A frontend kernel is shared when the semantic expression is identical and
only the public dtype or target instruction selection changes. A separate
kernel is used when storage layout, intermediate dtype, or operation sequence
must differ. The result payload records the selected name in
`parameters.kernel_variant`.

| Operator | FP16/BF16/FP8 kernel | FP32 kernel | Important detail |
| --- | --- | --- | --- |
| Add | `elementwise_add` | `elementwise_add` | Direct same-dtype instruction |
| Subtract | `elementwise_sub` | `elementwise_sub` | Direct same-dtype instruction |
| Multiply | `elementwise_mul` | `elementwise_mul` | Direct same-dtype instruction |
| Divide | `elementwise_div` for FP16/BF16 | `elementwise_div` | FP8 is unsupported |
| Matmul | `matmul_low_precision` | `matmul_fp32` | FP32 uses native `local.matrix`; FP8 accumulates in FP32 |
| RMSNorm | `rmsnorm_low_precision` | `rmsnorm_fp32` | Low-precision public tensors use FP32 normalization intermediates |
| Split-K RMSNorm | `rmsnorm_splitk_low_precision` | `rmsnorm_splitk_fp32` | Two serial passes over width tiles |
| RoPE | `rope` | `rope` | One primitive expression; FP32 trigonometric tables and arithmetic |
| SwiGLU | `swiglu_low_precision` | `swiglu_fp32` | Sigmoid is expressed as exp, add, divide, and multiply |
| FlashAttention | `flashattn_low_precision` | `flashattn_fp32` | FP32 public tensors use BF16 matrix operands for NT GEMM |

TPU-Kernel and RV Tensor share these frontend kernels. Their instruction
selection remains independent in backend code generation.

## Builder functions

The operator packages export:

- `tpu_demo.elementwise.build_elementwise`
- `tpu_demo.matmul.build_matmul`
- `tpu_demo.rmsnorm.build_rmsnorm`
- `tpu_demo.rmsnorm.build_rmsnorm_splitk`
- `tpu_demo.rope.build_rope`
- `tpu_demo.swiglu.build_swiglu`
- `tpu_demo.flashattn.build_flashattn`

The manual command-group experiments provide
`tpu_demo.pipeline_add.pipeline_add.build_pipeline_add` and
`tpu_demo.pipeline_matmul.pipeline_matmul.build_pipelined_matmul`. They use
`T.tpukernel_parallel_start()` / `T.tpukernel_parallel_end()` to mark a
non-nested TPU-Kernel command group. Each group must open and close inside the
same loop iteration, and the compiler conservatively keeps participating local
buffers live for the whole group.

For example:

```python
from tpu_demo.matmul import build_matmul

program = build_matmul(
    m=32,
    n=32,
    k=32,
    block_m=16,
    block_n=16,
    block_k=16,
    dtype="float16",
    programming_model="rv",
)
```

In the [matmul kernel](matmul/matmul.py), `T.Kernel(..., is_cpu=True)` expresses
the tile grid as serial loops without GPU thread bindings. The `tpu` target
passed to `tilelang.lower` or `tilelang.compile` selects TPU code generation.

Builders create TileLang programs. `tpu_demo.run.run_case` generates inputs,
compiles and executes the program, and checks the output. The
`tpu_demo.cases` registry can be imported without loading a TPU runtime.

## Numerical contract

Each case compiles and launches one kernel, then checks:

1. Output shape and dtype.
2. Finite output values where the mathematical result should be finite.
3. Elementwise error with the operator/dtype tolerances in
   `tpu_demo/common.py`.

Current example constraints are:

- Dimensions are positive compile-time integers.
- Tiled dimensions divide exactly; tail handling is not implemented.
- Native FP32 matmul uses `local.matrix` on both programming models.
- FP16/BF16/FP8 matmul uses same-dtype matrix inputs and FP32 accumulation.
- FlashAttention converts public FP32 Q/K/V to BF16 because its first matrix
  product needs the lower-precision NT form. Its softmax state remains FP32.
- Low-precision RMSNorm, RoPE, and SwiGLU use explicit FP32 intermediates.
- FlashAttention takes an FP32 additive mask and tests causal and non-causal
  execution. The `descending-max` and `weighted-keys` inputs expose online
  softmax state-update errors; they are validation variants, not new modes.

## Unit tests

After changing an example or registry, run:

```bash
python -m pytest -q \
  testing/python/jit/test_tpu_demo_contract.py \
  testing/python/jit/test_tpu_demo_ops_matrix.py
```

`test_tpu_demo_contract.py` checks builders, shapes, dtypes, comparison rules,
and invalid combinations. `test_tpu_demo_ops_matrix.py` checks matrix
selection, promotion order, and PCIe safety gates. The actual CModel/PCIe
runner is `tpu_demo_ops_matrix.py`.

## CModel and PCIe validation

### Validate FP16 matmul

The matrix runner saves the two CModel summaries required for PCIe. Start
with a clean Git worktree and a fresh output directory for each stage. Use
the same commit, source files, and shared toolchain throughout. Each stage
prints `MATRIX_OK <path>/summary.json` when all selected runs pass. Wait for
this result before starting the next stage. If the commit, source files, or
shared toolchain change, rerun both CModel stages in fresh output directories.
For quick checks while editing, use the
[single-case CModel command](#list-and-run-examples).

The CModel launcher provides a private `/tmp` and starts the matrix runner in
the launcher's output directory. Use the script's absolute path from the
repository root. Inside each output directory, the runner writes
`matrix/summary.json`.

#### 1. Run BM1690 CModel with TPU-Kernel

```bash
export TILELANG_TPU_DEMO_RUN="$HOME/tmp/tilelang/demo-matrix-$(date +%s%N)"

python -m tilelang.jit.tpu_cmodel \
  --output-dir "${TILELANG_TPU_DEMO_RUN}/bm1690-cmodel" --timeout 300 -- \
  python "$PWD/testing/python/jit/tpu_demo_ops_matrix.py" \
  --case matmul.float16 \
  --runtime-mode cmodel \
  --chip bm1690 \
  --programming-model tpukernel \
  --output-dir matrix
```

#### 2. Run BM1690E CModel with RV Tensor

Use the same shell so the output path stays set.

```bash
python -m tilelang.jit.tpu_cmodel \
  --output-dir "${TILELANG_TPU_DEMO_RUN}/bm1690e-cmodel" --timeout 300 -- \
  python "$PWD/testing/python/jit/tpu_demo_ops_matrix.py" \
  --case matmul.float16 \
  --runtime-mode cmodel \
  --chip bm1690e \
  --programming-model rv \
  --output-dir matrix
```

#### 3. Run supervised BM1690E PCIe with RV Tensor

Continue after both CModel stages pass.
First complete the [PCIe setup](../docs/get_started/Installation.md#run-kernels-over-pcie).
The runner uses `tpu-smi` to check that device `0` is the only visible card and
contains a single chip with `Active` status and `0%` utilization.

```bash
python testing/python/jit/tpu_demo_ops_matrix.py \
  --case matmul.float16 \
  --runtime-mode pcie \
  --chip bm1690e \
  --programming-model rv \
  --device-id 0 \
  --allow-pcie \
  --allow-pcie-profile \
  --bm-cmodel-summary "${TILELANG_TPU_DEMO_RUN}/bm1690-cmodel/matrix/summary.json" \
  --sg-cmodel-summary "${TILELANG_TPU_DEMO_RUN}/bm1690e-cmodel/matrix/summary.json" \
  --output-dir "${TILELANG_TPU_DEMO_RUN}/bm1690e-pcie"
```

The PCIe runner takes an exclusive device lock, checks board state before and
after launches, and stops on the first compile, runtime, numerical, profiling,
or health error.

### Expand to the full matrix

Use a fresh `TILELANG_TPU_DEMO_RUN` for the wider run. Remove
`--case matmul.float16` from both CModel commands and `--programming-model rv`
from the BM1690E CModel command. BM1690E then runs TPU-Kernel and RV Tensor
serially. The launcher's `--timeout 300` is for the single-case example.
Increase the launcher timeout to cover the entire CModel stage when running
the full matrix. Once both stages pass, the full PCIe command replaces
`--case matmul.float16` with `--all-pcie-cases`, omits `--programming-model rv`,
and uses the new summaries and the same PCIe acknowledgements.

Use `--all-pcie-cases` only when every scheduled case is cleared for execution
on the device. The registry includes RV GPTQ W4A16, whose DQ2 software fallback
has only been validated in CModel. The example's UINT32 packing leaves the
reported UINT8 global-I/O hangs unresolved. Review the
[operator mapping](OP_MAPPING.md#packed-four-bit-dequantization)
and [hardware notes](LLAMA_OPERATOR_DEMO.md#硬件限制及后续验收).

### Profiling results

CModel saves raw command dumps that PerfAI can process. On PCIe, TPUDNN
records one kernel launch per case and the runner saves the raw records
even when the vendor decoder is unavailable. See the
[profiling implementation](../tilelang/jit/adapter/tpu_profiling.py) for details.
To require decoded per-instruction timing on PCIe, add these flags.

```bash
--require-decoded-timing \
--pcie-decoder-python /path/to/decoder/python \
--pcie-decoder-pythonpath /path/to/decoder/package
```

Use the [benchmark guide](../tpu_benchmark/README.md) for latency measurements.
