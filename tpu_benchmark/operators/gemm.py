"""Tiled GEMM on the original matrix strides, with FP32 accumulation."""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile

K_TILES_PER_LAUNCH = 4096


def weight_element(weights, row, col, matrix_rows):
    """Address either a packed matrix or an expert-major (E, rows, 1, cols) view."""
    if len(weights.shape) == 4:
        return weights[row // matrix_rows, row % matrix_rows, 0, col]
    return weights[row, col]


def projection(k, bk, dtype):
    """Build a dot-product tile shared by the standalone GEMM and FFN."""
    storage = "local.matrix" if dtype == "float32" else "shared.dyn"
    block = min(k, bk)
    whole, tail = divmod(k, block)

    @T.macro
    def compute(A, B, acc, arow, brow, col, rows, cols):
        a = T.alloc_shared((rows, block), dtype, scope=storage)
        b = T.alloc_shared((block, cols), dtype, scope=storage)
        T.ppl_copy(A[arow, 0], a)
        T.ppl_copy(weight_element(B, brow, col, k), b)
        T.ppl_gemm(a, b, acc, accumulate=False)
        for part in T.serial(whole - 1):
            T.ppl_copy(A[arow, (part + 1) * block], a)
            T.ppl_copy(weight_element(B, brow + (part + 1) * block, col, k), b)
            T.ppl_gemm(a, b, acc, accumulate=True)
        if tail > 0:
            a_tail = T.alloc_shared((rows, max(1, tail)), dtype, scope=storage)
            b_tail = T.alloc_shared((max(1, tail), cols), dtype, scope=storage)
            T.ppl_copy(A[arow, whole * block], a_tail)
            T.ppl_copy(weight_element(B, brow + whole * block, col, k), b_tail)
            T.ppl_gemm(a_tail, b_tail, acc, accumulate=True)

    return compute


def matmul(batch, m, n, k, bm, bn, bk, dtype, result_dtype):
    storage = "local.matrix" if dtype == "float32" else "shared.dyn"
    compute = projection(k, bk, dtype)
    mr, nr = m % bm, n % bn

    @T.macro
    def output_tile(A, B, Y, i, mi, ni, rows, cols):
        row = i * m + mi * bm
        col = ni * bn
        acc = T.alloc_shared((rows, cols), "float32", scope=storage)
        compute(A, B, acc, row, i * k, col, rows, cols)
        if result_dtype == "float32":
            T.ppl_copy(acc, Y[row, col])
        else:
            y = T.alloc_shared((rows, cols), result_dtype)
            T.ppl_copy(acc, y)
            T.ppl_copy(y, Y[row, col])

    @T.macro
    def output_row(A, B, Y, i, mi, rows):
        for ni in T.serial(n // bn):
            output_tile(A, B, Y, i, mi, ni, rows, bn)
        if nr > 0:
            output_tile(A, B, Y, i, mi, n // bn, rows, max(1, nr))

    @T.prim_func
    def kernel(A: T.Tensor((batch * m, k), dtype), B: T.Tensor((batch * k, n), dtype),
               Y: T.Tensor((batch * m, n), result_dtype)):
        with T.Kernel(batch, is_cpu=True) as (i,):
            for mi in T.serial(m // bm):
                output_row(A, B, Y, i, mi, bm)
            if mr > 0:
                output_row(A, B, Y, i, m // bm, max(1, mr))

    return kernel


def device_matmul_tiles(k, dtype, schedule):
    """Return the (bm, bn, bk) tile for a GEMM launch."""
    if dtype == common.DTYPES["float32"] or k <= 64:
        return 32, 32, 32 if k <= 32 else 64
    return 64, 128, 256 if schedule == "wide_k" else 128


def device_gemm(engine, x, w, dtype=None):
    matrix = x.ndim == 2
    x, w = (x[None], w[None]) if matrix else (x, w)
    batch, m, k = x.shape
    n = w.shape[-1]
    out_dtype = dtype or x.dtype
    bm, bn, bk = device_matmul_tiles(k, x.dtype, engine.schedule)
    result = torch.empty((batch * m, n), dtype=out_dtype)
    args = (batch, m, n, k, min(m, bm), min(n, bn), bk,
            common.TYPE_NAMES[x.dtype], common.TYPE_NAMES[out_dtype])
    engine.launch("matmul", args, (x.reshape(batch * m, k), w.reshape(batch * k, n)), (result,))
    return result if matrix else result.view(batch, m, n)


# Composite benchmarks call GEMM on batched and transposed views, including
# FP32 attention matrices whose matrix-DMA widths must be multiples of 16.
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
    return {"y": device_gemm(engine, x["a"], x["b"])}


common.PROGRAMS["matmul"] = matmul
OPERATORS = {"gemm": run}
