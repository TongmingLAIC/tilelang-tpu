# RV Tensor register planning

On BM1690E, RV Tensor instructions name registers that hold descriptors
for their operands. The compiler-managed local views use tensor registers
(TRs) 8–15. Each binding describes an LMEM address, shape, layout and
dtype, with explicit strides when the layout requires them. Address assignment
chooses where the tile data lives. Register planning chooses which TR
holds the view consumed by an instruction and when that view must be
configured. The same tile can keep its descriptor across writes when its
address, dtype and layout are unchanged.

## Why one tile can need two views

In the [FP16 matmul](index.md), every reduction step loads A and B from a
different global region into the same local allocations. RV configures the
global descriptors with `rvt_gr` as each transfer is emitted. The local
DMA descriptors use `FREE_LAYOUT` so explicit strides can describe a
region of a padded tile. GEMM uses `HW_ALIGN_LAYOUT` for local compute
operands. DMA and GEMM can therefore require different TR bindings for
the same local allocation. Hoisting a whole local view out of the loop
avoids repeated setup of that view. A local slice whose address depends on
the loop index still needs a descriptor inside the loop.

The planner considers operations whose TR usage it knows. It identifies
reusable views in straight-line code and can pin eligible loop-invariant
views across a serial loop with a compile-time trip count of at least two.
Branches, synchronization and operations that use private register
assignments limit how far the planner can carry bindings. Under joint
planning, pinning can leave slots available for temporary views, with
local setup emitted when needed. Sliced and global DMA address expressions
continue to be evaluated at their use sites.

## Inspect descriptor setup

Set the options in a TVM `PassContext` for `tilelang.lower` or in
`pass_configs` for `tilelang.compile`. The following source-only
comparison can run from the repository root with the TileLang-TPU build
available.

```python
import tilelang
from tilelang import tvm
from tpu_demo.matmul import build_matmul

program = build_matmul(dtype="float16")
target = "tpu -mcpu=bm1690e -tpu-programming-model=rv"

for loop_mode, reuse_mode in ((0, 0), (2, 2)):
    config = {"tl.tpu_rv_loop_tr": loop_mode, "tl.tpu_rv_tr_reuse": reuse_mode}
    with tvm.transform.PassContext(opt_level=3, config=config):
        artifact = tilelang.lower(program, target=target, runtime_mode="cmodel")
    source = artifact.kernel_source
    print((loop_mode, reuse_mode), "TR setups", source.count("rvt_tr("))
    for line in source.splitlines():
        if any(token in line for token in (
            "for (", "rvt_tr(", "rvt_gr(", "rvt_dma_ld(", "rvt_fmm2a_nn(",
            "rvt_cvt_f2f(", "rvt_dma_st(",
        )):
            print(line)
```

In this build, both configurations emit five static `rvt_tr` call sites
inside the `ko` reduction loop, alongside the `rvt_gr` setup for each
input load. The drop from nine total call sites with `(0, 0)` to eight
with `(2, 2)` occurs after the loop. With register planning enabled,
`rvt_cvt_f2f(9, 8)` writes through the `C_output` descriptor in TR 9
and `rvt_dma_st(32, 9)` reuses that descriptor. With planning disabled,
the store configures a second descriptor for `C_output` in TR 8.
Register assignments and call-site counts can change with code generation.
Runtime execution counts depend on loop trip counts, and latency requires
measurement.

## Pass options

Both options accept integers from `0` to `2` and default to `2`. They
apply to RV Tensor source generation.

| Mode | `tl.tpu_rv_loop_tr` | `tl.tpu_rv_tr_reuse` |
| --- | --- | --- |
| `0` | Disable loop descriptor hoisting | Disable descriptor reuse |
| `1` | Hoist invariant descriptors in conflict-free original slots | Skip redundant descriptor writes to the same slot |
| `2` | Allocate slots for loop-invariant descriptors | Also reassign slots based on descriptor lifetimes |

With both options set to `2`, hoisting and reuse are planned jointly.
With independent settings, a loop body with pinned registers skips the
independent reuse pass. Ordinary descriptor setup remains available when
a view cannot be hoisted or a binding cannot be reused.

To isolate the effect of register planning, benchmark `(2, 2)` against
`(0, 0)` with the same compiler build. RV Tensor code generation still
elides FP32-to-FP32 scalar casts at every setting, as covered by the
[scalar constant tests](../../testing/python/jit/test_tpu_rv_scalar_constants.py).
To measure both optimizations together, use a compiler revision from before
their introduction as the baseline.

The [RV code generator](../../src/target/codegen_rv.cc) emits descriptor
updates and consumes register bindings from the
[planner](../../src/target/rv_tr_planner.cc) and
[allocator](../../src/target/rv_tr_allocator.h). The
[register planning tests](../../testing/python/jit/test_tpu_rv_loop_tr.py)
check dynamic addresses, synchronization, branch joins and register
pressure. In `test_same_slot_then_lifetime_reuse_across_gemm_loop`, a BF16
projection checks that joint planning removes local descriptor setup
from the reduction loop and preserves the expected load and GEMM operands.
