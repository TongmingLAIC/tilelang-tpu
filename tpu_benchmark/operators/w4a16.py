"""W4A16: four-bit weights, FP16 activations.

The host packs two FP16 quantization parameters per group and supplies UINT32
words of 4-bit codes. Both backends unpack the weights on the device. RV adds
each group product through GEMM accumulation. TPU-Kernel has no accumulating
right-transpose GEMM instruction, so it computes each group product in FP32 and
adds it to the output tile in a separate device operation.

TPU-Kernel also bounds the commands issued per dispatch, which splits a wide
projection into several launches. Every registered W4A16 config uses the
one-launch resident scope, so those configs compile on TPU-Kernel but cannot be
timed there as registered; a TPU-Kernel measurement needs the full-host-call
scope or a narrower N. RV is the measured backend for this operator.
"""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile


def w4a16(m, n, k, bm, bn, group, separate_accumulation=False):
    @T.prim_func
    def kernel(A: T.Tensor((m, k), "float16"), B: T.Tensor((n, k // 8), "uint32"),
               Params: T.Tensor((n, k // group), "uint32"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(n // bn, m // bm, is_cpu=True) as (ni, mi):
            act = T.alloc_shared((bm, group), "float16")
            packed = T.alloc_shared((bn, group // 8), "uint32")
            quant = T.alloc_shared((bn, 1), "uint32")
            weight = T.alloc_shared((bn, group), "float16")
            acc = T.alloc_shared((bm, bn), "float32")
            out = T.alloc_shared((bm, bn), "float16")
            T.ppl_fill(acc, 0.0)
            for tile in T.serial(k // group):
                T.ppl_copy(A[mi * bm, tile * group], act)
                T.ppl_copy(B[ni * bn, tile * (group // 8)], packed)
                T.ppl_copy(Params[ni * bn, tile], quant)
                T.ppl_dq2(weight, packed, quant, group)
                if separate_accumulation:
                    partial = T.alloc_shared((bm, bn), "float32")
                    T.ppl_gemm(act, weight, partial, transpose_B=True, accumulate=False)
                    T.ppl_add(acc, acc, partial)
                else:
                    T.ppl_gemm(act, weight, acc, transpose_B=True, accumulate=True)
            T.ppl_copy(acc, out)
            T.ppl_copy(out, Y[mi * bm, ni * bn])

    return kernel


def quantized_projection(engine, a, packed, zero, scale, group):
    m, k = a.shape
    n = packed.shape[0]
    bm, bn = 32, 32
    mp, np, kp = (round_tile(size, tile) for size, tile in ((m, bm), (n, bn), (k, group)))
    codes = pad(packed, np, kp // 2).view(torch.uint32)
    offsets = pad(zero.half(), np, kp // group)
    scales = pad(scale, np, kp // group)
    # Adjacent binary16 halves are offset then scale on the little-endian ABI.
    metadata = torch.stack((offsets, scales), dim=-1).view(torch.uint32).squeeze(-1)
    activation = pad(a, mp, kp)
    out = torch.empty((mp, np), dtype=a.dtype)
    tpukernel = engine.backend == "tpukernel"
    group_budget = 2048
    if tpukernel:
        # The BDC unpacking sequence uses six commands per four weights.
        # Bound the number of commands between dispatches on BM1690E.
        group_budget = min(group_budget, (1 << 17) // (6 * group // 4 + 8))
    nstep = max(1, group_budget // ((kp // group) * (mp // bm))) * bn
    for start in range(0, np, nstep):
        stop = min(np, start + nstep)
        block = torch.empty((mp, stop - start), dtype=a.dtype)
        args = (mp, stop - start, kp, bm, bn, group)
        if tpukernel:
            args += (True,)
        engine.launch("w4a16", args,
                      (activation, codes[start:stop], metadata[start:stop]), (block,))
        out[:, start:stop] = block
    return out[:m, :n].contiguous()


def run(engine, s, x):
    return {"y": quantized_projection(engine, x["a"], x["packed"], x["zero"], x["scale"], s["G"])}


common.PROGRAMS["w4a16"] = w4a16
OPERATORS = {"w4a16": run}
