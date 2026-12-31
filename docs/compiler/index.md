# TPU compiler design

TileLang lowers a tiled TPU kernel from Python to TVM TensorIR (TIR), then
generates device C for the selected programming model. Both programming
models share the same validation and local memory assignment passes.

```text
Python DSL (T.ppl_fill, T.ppl_copy, T.ppl_gemm)
  -> TIR (tl.tpu.* calls and buffer regions)
  -> Validate, lower, optimize, and assign local memory (LMEM) addresses
  -> Generate device C for TPU-Kernel or RV Tensor
  -> JIT build with the PPL SDK and load the host library
  -> Launch main_kernel in CModel or over PCIe
```

The FP16 [matmul demo](../../tpu_demo/matmul/matmul.py) follows this path on
both BM1690E programming models. It multiplies two 32 × 32 inputs using
16 × 16 × 16 tiles. For each output tile it zeroes an FP32 accumulator,
copies two pairs of FP16 tiles into local memory, accumulates their products,
converts the result to FP16 in local memory and stores the tile to global
memory. The demo requires exact tiling, so this trace has full tiles and
two reduction iterations per output tile.

## Inspect the IR and device source

Run this Python example from the repository root after
[building TileLang-TPU](../get_started/Installation.md#build-from-source).
`tilelang.lower` generates device source for both models in one process.
The native build is sufficient for this example. The PPL SDK is used when
building and loading executable kernels.

```python
import tilelang
from tpu_demo.matmul import build_matmul

program = build_matmul(dtype="float16")
print("Semantic TIR")
print(program.script())

source_tokens = (
    "for (", "tpu_aligned_stride(", "tpu_bdc_set_C(", "tpu_gdma_cpy_",
    "tpu_bdc_fp_mm(", "tpu_bdc_cast(", ".f32 = ", "rvt_gr(", "rvt_tr(",
    "rvt_cr(", "rvt_cp(", "rvt_dma_", "rvt_fmm2a_nn(", "rvt_cvt_f2f(",
)
for model in ("tpukernel", "rv"):
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={model}"
    artifact = tilelang.lower(program, target=target, runtime_mode="cmodel")
    print(f"\nDevice source ({model})")
    for line in artifact.kernel_source.splitlines():
        if any(token in line for token in source_tokens):
            print(line)
```

1. In the TIR, `tl.tpu.fill` clears `C_acc`. The serial `ko` loop contains
   two `tl.tpu.copy` calls and `tl.tpu.gemm`. The copies after the loop
   convert the accumulator to FP16 and store the output tile.
2. In either source listing, find the FP32 zero before the `ko` loop.
   TPU-Kernel fills the tile with `tpu_bdc_set_C`. RV Tensor uses `rvt_cr`
   to configure the constant register and `rvt_cp` to fill the tile.
3. Inside the loop, find two input loads followed by the accumulating GEMM.
   The conversion and global store follow the loop. Match the calls against
   the [instruction table](#device-instruction-selection). The source also
   shows stride calculations and, for RV Tensor, global and local tensor
   register setup.

The [core code generation tests](../../testing/python/jit/test_tpu_core_codegen.py)
check TIR operation names and instruction selection independently of execution.

## From Python to semantic TIR

`build_matmul` returns the `matmul_low_precision` PrimFunc. The grid in
`T.Kernel(..., is_cpu=True)` supplies the two output tile indices through
serial control flow for the TPU path. The reduction uses `T.serial`. The
four `T.alloc_shared` calls declare local tiles for the inputs, accumulator
and converted result.

The `T.ppl_*` helpers in
[customize.py](../../tilelang/language/customize.py) produce side-effecting
`tir.call_extern` nodes named `tl.tpu.copy`, `tl.tpu.fill` and
`tl.tpu.gemm`. Their operands are `tl.region` markers that retain buffer
identity, minima, extents and a read/write mask. In
`T.ppl_copy(A[by * block_m, ko * block_k], A_compute)`, the index marks the
origin of a tile and the full local operand supplies the extents. In
`T.ppl_gemm(A_compute, B_compute, C_acc, accumulate=True)`, the two inputs
are read and the accumulator is read and written. The call also carries the
transpose flags and matrix dimensions. Keeping this structure lets address
assignment reason about the same storage and access semantics that code
generation uses.

## Target and runtime selection

A complete TPU target has the TVM target kind `tpu`, a chip in `-mcpu`
and a programming model in `-tpu-programming-model`. The chip selects
hardware capabilities and the SDK architecture. BM1690 supports TPU-Kernel
and BM1690E supports TPU-Kernel and RV Tensor. The programming model selects
the device instruction family and command lifecycle. The same FP16 PrimFunc
can use either BM1690E model.

The JIT takes `runtime_mode` separately. CModel is the default and uses
the simulated runtime. PCIe uses the board runtime and requires an explicit
load opt-in and device ID. Runtime mode influences the SDK build and loading
path. The device source selector uses the chip and programming model from the
target. See [TPU target configuration](../../tilelang/engine/tpu_config.py)
and [native target validation](../../src/target/tpu_target_info.h).

## Validation and lowering

`tilelang.lower` uses `validate_target_module_contract` before running
passes and again before address assignment. The TPU contract checks target
identity, the set of accepted calls and the form of the remaining TIR. For
example, the `BufferLoad` used as the origin marker inside a canonical
`tl.region` is valid. An executable tensor load has no TPU descriptor
lowering and is rejected. The verifier also rejects unsupported loop kinds,
vector expressions and GPU synchronization intrinsics. This catches invalid
source constructs and invalid pass output before the allocator relies on
buffer effects. Native code generation checks descriptor operands and
instruction-specific constraints at the point where they are needed.
See [lower.py](../../tilelang/engine/lower.py) and the
[residual IR tests](../../testing/python/jit/test_tpu_residual_ir.py).

`LowerAndLegalize` binds the target, legalizes the frontend and simplifies the
IR. The TPU branch of `OptimizeForTarget` plans allocation placement, lowers
opaque blocks and applies conservative scalar transformations. The semantic
calls and structured allocations remain visible. The TPU path leaves GPU
vectorization and flat storage rewriting out of this sequence because source
emission consumes scalar control flow and structured descriptors. Automatic
software pipelining would need a TPU dependency model for DMA and compute
commands. See [phase.py](../../tilelang/engine/phase.py).

## Address assignment and descriptors

`AssignTPUAddresses` places the four local allocations using the TPUv7 memory
geometry and their access lifetimes. The accumulator spans the reduction
loop, and its local address must remain valid through the final conversion.
The pass records byte offsets as `tilelang.tpu.lmem.address.<data-var>`
PrimFunc attributes. Device source generation consumes those offsets and
builds local descriptors with four-dimensional shapes and aligned strides.
Global descriptors take their base addresses from kernel parameters and
describe the enclosing tensors. The DMA descriptors for sliced global tiles
include the offset and strides of each tile's view. In the reduction loop
the global tile address changes with the reduction index while the local
tile can retain its address.

See [Local memory assignment](local_memory.md) for the placement rules,
storage identity and the effect of explicit command groups.

## Device instruction selection

The TPU branch sends the full module to `target.build.tilelang_tpu`, which
emits source for one PrimFunc and a registered `main_kernel` entry. Common
code reads the semantic operands and descriptors. The selected emitter uses
the following instructions along the FP16 matmul path.

| Step | TPU-Kernel | RV Tensor |
| --- | --- | --- |
| Zero the FP32 accumulator (`T.ppl_fill`) | `tpu_bdc_set_C` | `rvt_cr` followed by `rvt_cp` |
| Load FP16 inputs | `tpu_gdma_cpy_S2L` | `rvt_dma_ld` |
| Accumulate into FP32 | `tpu_bdc_fp_mm` with accumulation enabled | `rvt_fmm2a_nn` |
| Convert FP32 to FP16 locally | `tpu_bdc_cast` | `rvt_cvt_f2f` |
| Store FP16 output | `tpu_gdma_cpy_L2S` | `rvt_dma_st` |

TPU-Kernel emits SDK calls using the descriptor fields and brackets execution
with `tpu_initialize` and `tpu_poll`. RV Tensor configures global and
local tensor registers and emits the corresponding RV instructions. Its
compiler-owned lifecycle starts the stream, configures the lane mask in the
device function and synchronizes at the end. The choice of local tensor
register slots is covered in [RV Tensor register planning](rv_tensor_register_planning.md).
See the [native build entry](../../src/target/rt_mod_tpu.cc),
[common device emitter](../../src/target/codegen_tpu.cc),
[TPU-Kernel emitter](../../src/target/codegen_tpukernel.cc) and
[RV Tensor emitter](../../src/target/codegen_rv.cc).

## JIT and execution

`tilelang.compile` runs lowering through `JITKernel` and passes the
artifact's device source and target/runtime identity to the JIT adapter.
The TPU wrapper writes the generated device source and host wrapper files in
a private build directory. `LibraryGenerator` resolves the chip's PPL SDK,
compiles and links the requested runtime artifacts, then loads and binds the
host library. This boundary owns SDK lookup, build diagnostics and runtime
identity checks. The device module exposes `main_kernel` and the loaded
host library exposes `tilelang_tpu_run`.

The adapter reserves one vendor runtime identity per Python process before
loading the first host library. Use a fresh process when changing the chip,
core topology, programming model, runtime mode, PCIe device ID, or PPL SDK
identity, which includes the runtime and backend library paths.

At invocation, the Python adapter stages tensor data and passes a positional
pointer array to `tilelang_tpu_run`. The host wrapper manages runtime
resources, transfers inputs to device buffers, invokes `main_kernel` and
returns data to the host. The Python adapter copies back results after a
successful return. With `out_idx=-1`, calling the compiled matmul as
`kernel(a, b)` returns an allocated `C`. The demo uses the explicit
`kernel(a, b, c)` form and compares `c` against an FP32 PyTorch matmul
converted to FP16. See the [JIT kernel](../../tilelang/jit/kernel.py),
[TPU source wrapper](../../tilelang/jit/adapter/wrapper.py),
[library generator](../../tilelang/jit/adapter/libgen.py),
[host template](../../src/tl_templates/tpu/main_template.cpp) and
[Python adapter](../../tilelang/jit/adapter/tpu.py).

To run the same demo, complete the
[CModel setup](../get_started/Installation.md#run-a-kernel-in-cmodel) and use a
fresh output directory for each run.

```bash
python -m tilelang.jit.tpu_cmodel \
  --output-dir "$HOME/tmp/tilelang/matmul-rv-$(date +%s%N)" -- \
  python -m tpu_demo.run --case matmul.float16 --chip bm1690e \
  --programming-model rv --runtime-mode cmodel
```

## Where to investigate a failure

| Symptom | First place to inspect |
| --- | --- |
| Shape, dtype or storage error while constructing the PrimFunc | The relevant `ppl_*` helper in [customize.py](../../tilelang/language/customize.py) and [frontend contract tests](../../testing/python/jit/test_tpu_frontend_contract.py) |
| Residual IR contract violation | The function and node category in the diagnostic, then the original or post-pass TIR in [lower.py](../../tilelang/engine/lower.py) |
| LMEM capacity, shape or overlap failure | Final allocations and effects in [Local memory assignment](local_memory.md) and [descriptor contract tests](../../testing/python/jit/test_tpu_codegen_descriptor_contract.py) |
| Wrong instruction family or unexpected tensor register setup | The target and generated source from the source-only inspection, then the [core code generation tests](../../testing/python/jit/test_tpu_core_codegen.py) |
| SDK, wrapper build, library load or tensor marshalling failure | [LibraryGenerator](../../tilelang/jit/adapter/libgen.py) and the [adapter tests](../../testing/python/jit/test_tpu_adapter.py) |
| Numerical error after successful dispatch | The CModel demo's reference comparison and the order, dtype and tile offsets of the generated instructions in the [matmul demo](../../tpu_demo/matmul/matmul.py) |
