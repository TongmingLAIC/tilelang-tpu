"""FP16 activation projection using packed UINT4 weights and per-group parameters."""
import torch
import tilelang.language as T

from . import common


def w4a16(m, n, k, group, separate_accumulation):
    # A wide N tile amortizes unpacking and bounds command counts on BM1690E.
    block_m, block_n = min(m, 64), min(n, 512)
    full_m, full_n = (m - 1) // block_m, (n - 1) // block_n
    groups = (k + group - 1) // group
    packed_width = (k + 1) // 2

    @T.macro
    def product(act, weights, acc, rows, cols):
        if separate_accumulation:
            partial = T.alloc_shared((rows, cols), "float32")
            T.ppl_gemm(act, weights, partial, transpose_B=True, accumulate=False)
            T.ppl_add(acc, acc, partial)
        else:
            T.ppl_gemm(act, weights, acc, transpose_B=True, accumulate=True)

    @T.macro
    def accumulate_group(A, B, Zero, Scale, acc, row, col, rows, cols, gid, valid):
        act = T.alloc_shared((rows, group), "float16")
        packed = T.alloc_shared((cols, (valid + 1) // 2), "uint8")
        zero = T.alloc_shared((cols, 1), "uint8")
        scale = T.alloc_shared((cols, 1), "float16")
        weights = T.alloc_shared((cols, group), "float16")
        if valid < group:
            T.ppl_fill(act, 0.0)
        T.ppl_copy(A[row, gid * group], act[:, :valid])
        T.ppl_copy(B[col, gid * (group // 2)], packed)
        T.ppl_copy(Zero[col, gid], zero)
        T.ppl_copy(Scale[col, gid], scale)
        T.ppl_dq2(weights, packed, zero, group, scale=scale, valid_columns=valid)
        product(act, weights, acc, rows, cols)

    @T.macro
    def output_tile(A, B, Zero, Scale, Y, row, col, rows, cols):
        acc = T.alloc_shared((rows, cols), "float32")
        out = T.alloc_shared((rows, cols), "float16")
        T.ppl_fill(acc, 0.0)
        for gid in T.serial(groups - 1):
            accumulate_group(A, B, Zero, Scale, acc, row, col, rows, cols, gid, group)
        accumulate_group(A, B, Zero, Scale, acc, row, col, rows, cols, groups - 1,
                         k - (groups - 1) * group)
        T.ppl_copy(acc, out)
        T.ppl_copy(out, Y[row, col])

    @T.macro
    def output_rows(A, B, Zero, Scale, Y, row, rows):
        for ni in T.serial(full_n):
            output_tile(A, B, Zero, Scale, Y, row, ni * block_n, rows, block_n)
        output_tile(A, B, Zero, Scale, Y, row, full_n * block_n, rows, n - full_n * block_n)

    @T.prim_func
    def kernel(A: T.Tensor((m, k), "float16"), B: T.Tensor((n, packed_width), "uint8"),
               Zero: T.Tensor((n, groups), "uint8"), Scale: T.Tensor(
                   (n, groups), "float16"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(1, is_cpu=True):
            for mi in T.serial(full_m):
                output_rows(A, B, Zero, Scale, Y, mi * block_m, block_m)
            output_rows(A, B, Zero, Scale, Y, full_m * block_m, m - full_m * block_m)

    return kernel


def run(engine, s, x):
    m, n, k, group = (s[key] for key in ("M", "N", "K", "G"))
    out = torch.empty((m, n), dtype=x["a"].dtype)
    engine.launch("w4a16", (m, n, k, group, engine.backend == "tpukernel"),
                  (x["a"], x["packed"], x["zero"], x["scale"]), (out,))
    return {"y": out}


common.PROGRAMS["w4a16"] = w4a16
OPERATORS = {"w4a16": run}
