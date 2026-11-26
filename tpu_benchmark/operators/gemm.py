"""GEMM: ``Y = A @ B`` with FP32 accumulation.

Inputs ``a`` (M, K) and ``b`` (K, N); output ``y`` (M, N) in the registered precision.
The device accumulates all K tiles for each output tile in one launch. The host
pads the inputs, splits independent batches and output rows or columns to bound
tile products per launch, then crops the padded output.
"""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile

K_TILES_PER_LAUNCH = 4096


def matmul(batch, m, n, k, bm, bn, bk, dtype, result_dtype):
    storage = "local.matrix" if dtype == "float32" else "shared.dyn"

    @T.prim_func
    def kernel(A: T.Tensor((batch * m, k), dtype), B: T.Tensor((batch * k, n), dtype),
               Y: T.Tensor((batch * m, n), result_dtype)):
        with T.Kernel(n // bn, m // bm, batch, is_cpu=True) as (ni, mi, i):
            a = T.alloc_shared((bm, bk), dtype, scope=storage)
            b = T.alloc_shared((bk, bn), dtype, scope=storage)
            acc = T.alloc_shared((bm, bn), "float32", scope=storage)
            y = T.alloc_shared((bm, bn), result_dtype)
            T.ppl_copy(A[i * m + mi * bm, 0], a)
            T.ppl_copy(B[i * k, ni * bn], b)
            T.ppl_gemm(a, b, acc, accumulate=False)
            for part in T.serial(k // bk - 1):
                T.ppl_copy(A[i * m + mi * bm, (part + 1) * bk], a)
                T.ppl_copy(B[i * k + (part + 1) * bk, ni * bn], b)
                T.ppl_gemm(a, b, acc, accumulate=True)
            if result_dtype == "float32":
                T.ppl_copy(acc, Y[i * m + mi * bm, ni * bn])
            else:
                T.ppl_copy(acc, y)
                T.ppl_copy(y, Y[i * m + mi * bm, ni * bn])

    return kernel


def matmul_tiles(k, dtype, schedule):
    """Return the (bm, bn, bk) tile used for one GEMM launch."""
    if dtype == common.DTYPES["float32"]:
        return 32, 32, 32 if k <= 32 else 64
    if k <= 64:
        return 32, 32, 32 if k <= 32 else 64
    return 32, 64, 256 if schedule == "wide_k" else 128


def gemm(engine, x, w, dtype=None):
    matrix = x.ndim == 2
    x, w = (x[None], w[None]) if matrix else (x, w)
    batch, m, k = x.shape
    n = w.shape[-1]
    out_dtype = dtype or x.dtype
    bm, bn, bk = matmul_tiles(k, x.dtype, engine.schedule)
    kp = round_tile(k, bk)
    tiles = K_TILES_PER_LAUNCH // (kp // bk)
    nstep = min(round_tile(n, bn) // bn, tiles)
    mstep = min(round_tile(m, bm) // bm, tiles // nstep)
    bstep = tiles // (nstep * mstep)
    if batch <= bstep and m <= mstep * bm and n <= nstep * bn:
        result = _tile(engine, x, w, out_dtype, bm, bn, bk)
    else:
        result = torch.empty((batch, m, n), dtype=out_dtype)
        for i in range(0, batch, bstep):
            for row in range(0, m, mstep * bm):
                for col in range(0, n, nstep * bn):
                    b = slice(i, i + bstep)
                    a = slice(row, row + mstep * bm)
                    c = slice(col, col + nstep * bn)
                    result[b, a, c] = _tile(engine, x[b, a], w[b, :, c], out_dtype, bm, bn, bk)
    return result[0] if matrix else result


def _tile(engine, x, w, dtype, bm, bn, bk):
    batch, m, k = x.shape
    n = w.shape[-1]
    mp, np, kp = (round_tile(size, tile) for size, tile in ((m, bm), (n, bn), (k, bk)))
    result = torch.empty((batch, mp, np), dtype=dtype)
    args = (batch, mp, np, kp, bm, bn, bk, common.TYPE_NAMES[x.dtype], common.TYPE_NAMES[dtype])
    engine.launch("matmul", args,
                  (pad(x, mp, kp).view(batch * mp, kp), pad(w, kp, np).view(batch * kp, np)),
                  (result.view(batch * mp, np),))
    return result[:, :m, :n].contiguous()


def run(engine, s, x):
    return {"y": gemm(engine, x["a"], x["b"])}


common.PROGRAMS["matmul"] = matmul
OPERATORS = {"gemm": run}
