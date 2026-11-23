"""RMSNorm and fused Add + RMSNorm.

Both reduce and scale in FP32. ``add_rmsnorm`` first adds the residual in FP32 and
returns the normalised sum only, as the interface specifies. The row count is split
so that one launch stays inside the on-chip row budget.
"""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile


def rmsnorm(rows, width, chunk, dtype, norm_width, epsilon, add_residual=False):
    @T.macro
    def compute(X, R, W, Y):
        with T.Kernel(rows, is_cpu=True) as (row,):
            raw = T.alloc_shared((1, chunk), dtype)
            x = T.alloc_shared((1, chunk), "float32")
            w = T.alloc_shared((1, chunk), "float32")
            square = T.alloc_shared((1, chunk), "float32")
            partial = T.alloc_shared((1, 1), "float32")
            total = T.alloc_shared((1, 1), "float32")
            inv = T.alloc_shared((1, 1), "float32")
            y = T.alloc_shared((1, chunk), dtype)
            T.ppl_fill(total, 0.0)
            for column in T.serial(width // chunk):
                T.ppl_copy(X[row, column * chunk], raw)
                T.ppl_copy(raw, x)
                if add_residual:
                    T.ppl_copy(R[row, column * chunk], raw)
                    T.ppl_copy(raw, w)
                    T.ppl_add(x, x, w)
                T.ppl_mul(square, x, x)
                T.ppl_reduce_sum(square, partial, dim=1)
                T.ppl_add(total, total, partial)
            T.ppl_mul_C(total, total, 1.0 / norm_width)
            T.ppl_add_C(total, total, epsilon)
            T.ppl_rsqrt(inv, total)
            for column in T.serial(width // chunk):
                T.ppl_copy(X[row, column * chunk], raw)
                T.ppl_copy(raw, x)
                if add_residual:
                    T.ppl_copy(R[row, column * chunk], raw)
                    T.ppl_copy(raw, w)
                    T.ppl_add(x, x, w)
                T.ppl_copy(W[0, column * chunk], raw)
                T.ppl_copy(raw, w)
                T.ppl_mul(x, x, inv)
                T.ppl_mul(x, x, w)
                T.ppl_copy(x, y)
                T.ppl_copy(y, Y[row, column * chunk])

    if add_residual:
        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), R: T.Tensor((rows, width), dtype),
                   W: T.Tensor((1, width), dtype), Y: T.Tensor((rows, width), dtype)):
            compute(X, R, W, Y)
    else:
        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), W: T.Tensor((1, width), dtype),
                   Y: T.Tensor((rows, width), dtype)):
            compute(X, X, W, Y)
    return kernel


def norm(engine, x, w, epsilon, residual=None):
    rows, width = x.shape
    chunk = min(256, round_tile(width, 16))
    padded = round_tile(width, chunk)
    row_step = max(1, 2048 // (padded // chunk))
    out = torch.empty((rows, padded), dtype=x.dtype)
    weight = pad(w.reshape(1, -1), 1, padded)
    for start in range(0, rows, row_step):
        stop = min(rows, start + row_step)
        count = stop - start
        inputs = [pad(x[start:stop], count, padded)]
        if residual is not None:
            inputs.append(pad(residual[start:stop], count, padded))
        args = (count, padded, chunk, common.TYPE_NAMES[x.dtype], width, epsilon, residual is not None)
        engine.launch("rmsnorm", args, (*inputs, weight), (out[start:stop],))
    return out[:, :width].contiguous()


def run(engine, s, x):
    return {"y": norm(engine, x["x"], x["w"], s.get("epsilon", 1e-6), x.get("residual"))}


common.PROGRAMS["rmsnorm"] = rmsnorm
OPERATORS = {"rmsnorm": run, "add_rmsnorm": run}
