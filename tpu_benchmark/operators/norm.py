"""RMSNorm and Add + RMSNorm on the original, unpadded rows."""
import torch
import tilelang.language as T

from . import common


def rmsnorm(rows, width, chunk, dtype, epsilon, add_residual):
    full = (width - 1) // chunk
    tail = width - full * chunk

    @T.macro
    def load_values(X, R, row, column, raw, value, residual):
        T.ppl_copy(X[row, column], raw)
        T.ppl_copy(raw, value)
        if add_residual:
            T.ppl_copy(R[row, column], raw)
            T.ppl_copy(raw, residual)
            T.ppl_add(value, value, residual)

    @T.macro
    def accumulate(X, R, ResidualOut, row, column, size, total):
        raw = T.alloc_shared((1, size), dtype)
        value = T.alloc_shared((1, size), "float32")
        square = T.alloc_shared((1, size), "float32")
        partial = T.alloc_shared((1, 1), "float32")
        load_values(X, R, row, column, raw, value, square)
        if add_residual:
            T.ppl_copy(value, raw)
            T.ppl_copy(raw, ResidualOut[row, column])
        T.ppl_mul(square, value, value)
        T.ppl_reduce_sum(square, partial, dim=1)
        T.ppl_add(total, total, partial)

    @T.macro
    def normalize(X, R, W, Y, row, column, size, inv):
        raw = T.alloc_shared((1, size), dtype)
        value = T.alloc_shared((1, size), "float32")
        weight = T.alloc_shared((1, size), "float32")
        load_values(X, R, row, column, raw, value, weight)
        T.ppl_copy(W[0, column], raw)
        T.ppl_copy(raw, weight)
        T.ppl_mul(value, value, inv)
        T.ppl_mul(value, value, weight)
        T.ppl_copy(value, raw)
        T.ppl_copy(raw, Y[row, column])

    @T.macro
    def compute(X, R, W, Y, ResidualOut):
        with T.Kernel(rows, is_cpu=True) as (row,):
            total = T.alloc_shared((1, 1), "float32")
            inv = T.alloc_shared((1, 1), "float32")
            T.ppl_fill(total, 0.0)
            for part in T.serial(full):
                accumulate(X, R, ResidualOut, row, part * chunk, chunk, total)
            accumulate(X, R, ResidualOut, row, full * chunk, tail, total)
            T.ppl_mul_C(total, total, 1.0 / width)
            T.ppl_add_C(total, total, epsilon)
            T.ppl_rsqrt(inv, total)
            for part in T.serial(full):
                normalize(X, R, W, Y, row, part * chunk, chunk, inv)
            normalize(X, R, W, Y, row, full * chunk, tail, inv)

    if add_residual:

        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), R: T.Tensor((rows, width), dtype),
                   W: T.Tensor((1, width), dtype), Y: T.Tensor(
                       (rows, width), dtype), ResidualOut: T.Tensor((rows, width), dtype)):
            compute(X, R, W, Y, ResidualOut)
    else:

        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), W: T.Tensor((1, width), dtype), Y: T.Tensor(
            (rows, width), dtype)):
            compute(X, X, W, Y, Y)

    return kernel


def run(engine, s, x):
    values, residual = x["x"], x.get("residual")
    rows, width = values.shape
    inputs = [values]
    outputs = {"y": torch.empty_like(values)}
    if residual is not None:
        inputs.append(residual)
        outputs["residual_out"] = torch.empty_like(values)
    inputs.append(x["w"].view(1, width))
    args = (rows, width, min(width, 1024), common.TYPE_NAMES[values.dtype], s.get("epsilon",
                                                                                  1e-6), residual
            is not None)
    engine.launch("rmsnorm", args, tuple(inputs), tuple(outputs.values()))
    return outputs


common.PROGRAMS["rmsnorm"] = rmsnorm
OPERATORS = {"rmsnorm": run, "add_rmsnorm": run}
