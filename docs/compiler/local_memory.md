# Local memory assignment

A TileLang TPU program describes which tiles live in local memory (LMEM).
`AddressAssign` chooses their byte offsets before device source emission.
It can reuse an address range when allocation lifetimes are disjoint.
Simultaneously live allocations require distinct byte ranges. Valid placements
can also put concurrent reads in different banks to reduce contention.

## Storage identity and layout

`T.alloc_shared` produces a local buffer in the TPU path. The finalized TIR
keeps its `Allocate` and `DeclBuffer` structure so the storage owner
and logical shape remain available. The storage owner is the allocation's
data `Var`. A second operand `Buffer` object can name the same storage if
it preserves the descriptor contract. Address analysis resolves those aliases
to the same owner. A second allocating declaration for that owner is
ambiguous, and changing rank, shape or dtype can make source emission
describe a different tile. The compiler rejects those cases.

Address assignment and code generation share the geometry in
[tpuv7_lmem.h](../../src/target/tpuv7_lmem.h). The allocator has a
256 KiB address range organized into 16 banks of 16 KiB. Regular local
shapes use N/C/H/W descriptors, with channels distributed across 64 lanes
and the H × W plane rounded to the 64-byte execution-unit width. For
example, a regular rank-two tile of logical shape `(16, 16)` maps to
`(1, 16, 1, 16)`. Its FP16 row occupies 32 logical bytes and rounds to
64 bytes. With one group of channels, the allocator reserves 64 bytes in
the LMEM address space. `local.matrix` has a separate rank-two layout
used for native FP32 GEMM.

Addresses travel to the emitter as `tilelang.tpu.lmem.address.*`
attributes. The attribute key uses the data-variable name because PrimFunc
attribute keys are strings. The lowering pipeline gives distinct allocation
Vars unique names if a macro expansion reused a name. The allocator
tracks storage by Var identity.

## Why lifetimes follow effects

`BufferUseCollector` in [address_assign.cc](../../src/transform/address_assign.cc)
uses the effects of the TPU semantic operations. In the [FP16 matmul](index.md),
the input copies write the local input tiles and GEMM reads them. An
accumulating GEMM also reads and writes its FP32 accumulator. A copy
keeps its source and destination live during the same operation. These
facts keep aliased representations from hiding an access and let the
allocator prefer bank separation for the three GEMM reads. Sharing a
bank can still be valid when the live byte ranges are distinct.

A serial pass over a loop body cannot determine whether a tile read in
one iteration is overwritten before the next read. The allocator
therefore extends the lifetime of any outer allocation used inside a
potentially repeating loop across that loop. The FP32 accumulator is
the direct example. Allocations created inside a loop can reuse bytes
within an iteration when their lives are disjoint, subject to the same
rule for any nested loop. Tests cover loop backedges, storage aliases
and accumulator placement in the
[address assignment suite](../../testing/python/transform/test_tilelang_transform_address_assign.py).

## Explicit command groups

The [manual TPU-Kernel matmul](../../tpu_demo/pipeline_matmul/pipeline_matmul.py)
preloads one A/B tile pair, then alternates between two pairs. Each grouped
iteration computes with the current pair while issuing DMA loads for the
next pair. After the loop it computes the final pair and stores the result.
Separate input allocations let the transfer and GEMM use distinct
storage. The accumulator remains shared across the serial sequence of GEMMs.

Within a group, command order in TIR is insufficient to infer disjoint
lifetimes because DMA and compute may overlap. The allocator extends each
participating allocation across the entire group. The kernel author must
still arrange the command dependencies and avoid unsafe concurrent reads and
writes. A `T.tpukernel_parallel_start()` must be paired with an end on the
same control-flow path and within the same loop iteration. Groups cannot be
nested. Markers are supported by the TPU-Kernel model. The
[residual IR tests](../../testing/python/jit/test_tpu_residual_ir.py) cover
marker structure and model checks. The address assignment suite shows that
two sequential uses can share an address and that the same uses require
separate addresses inside a parallel command group.

## Inspect an allocation plan

Run the passes on a serial and double-buffered FP16 matmul with the same
logical dimensions. This uses the lowering phases directly to expose
assigned offsets before source emission. The example requires only the
TileLang-TPU build.

```python
from tilelang import tvm
from tilelang.engine.lower import validate_target_module_contract
from tilelang.engine.phase import AssignTPUAddresses, LowerAndLegalize, OptimizeForTarget
from tpu_demo.matmul import build_matmul
from tpu_demo.pipeline_matmul.pipeline_matmul import build_pipelined_matmul

serial = build_matmul(m=16, n=16, k=48, dtype="float16")
grouped = build_pipelined_matmul(m=16, n=16, k=48, block_k=16)
target = tvm.target.Target("tpu -mcpu=bm1690e -tpu-programming-model=tpukernel")

for program in (serial, grouped):
    symbol = str(program.attrs["global_symbol"])
    module = tvm.IRModule({symbol: program})
    validate_target_module_contract(module, target)
    module = LowerAndLegalize(module, target)
    module = OptimizeForTarget(module, target)
    validate_target_module_contract(module, target)
    module = AssignTPUAddresses(module, target)
    attrs = module[symbol].attrs
    print(symbol)
    for key in sorted(str(key) for key in attrs._dict().keys()):
        if key.startswith(("tilelang.tpu.lmem.address.", "tilelang.tpu.lmem.statistics.")):
            print(key, attrs[key])
```

Look for one A/B pair in the serial plan and two pairs in the grouped plan.
`peak_bytes` is the highest occupied end offset in the address space.
`live_bytes_lower_bound` is the largest sum of simultaneously live
allocation sizes under the analysis. Their gap can include space left for
bank separation. `weighted_bank_conflicts` weights shared-bank estimates
by operation frequency where the loop trip count is known. These are
compile-time placement statistics. The grouped kernel's actual overlap
and latency require execution measurements.
