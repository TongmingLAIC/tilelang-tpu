"""SwiGLU FFN: three projections with an elementwise gate between them.

``ffn`` projects ``x`` through ``wg`` and ``wu``, applies ``silu(g) * u`` in FP32 and
rounds the result to the interface precision before the ``wd`` projection. MoE reuses
this sequence per expert group, so it lives here rather than in the MoE module.
"""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile
from .gemm import gemm


def swiglu(rows, width, chunk, dtype):
    @T.prim_func
    def kernel(G: T.Tensor((rows, width), dtype), U: T.Tensor((rows, width), dtype),
               Y: T.Tensor((rows, width), dtype)):
        with T.Kernel(rows, width // chunk, is_cpu=True) as (row, col):
            raw = T.alloc_shared((1, chunk), dtype)
            g = T.alloc_shared((1, chunk), "float32")
            u = T.alloc_shared((1, chunk), "float32")
            exp = T.alloc_shared((1, chunk), "float32")
            work_a = T.alloc_shared((1, chunk), "float32")
            work_b = T.alloc_shared((1, chunk), "float32")
            coeff = T.alloc_shared((64, 32), "float32")
            activated = T.alloc_shared((1, chunk), "float32")
            T.ppl_copy(G[row, col * chunk], raw)
            T.ppl_copy(raw, g)
            T.ppl_copy(U[row, col * chunk], raw)
            T.ppl_copy(raw, u)
            T.ppl_mul_C(exp, g, -1.0)
            T.ppl_exp(exp, work_a, work_b, coeff)
            T.ppl_add_C(exp, exp, 1.0)
            T.ppl_div(activated, g, exp)
            T.ppl_mul(g, activated, u)
            T.ppl_copy(g, raw)
            T.ppl_copy(raw, Y[row, col * chunk])

    return kernel


def ffn(engine, x, gate, up, down):
    g, u = gemm(engine, x, gate), gemm(engine, x, up)
    shape = g.shape
    width = shape[-1]
    g, u = g.reshape(-1, width), u.reshape(-1, width)
    rows = len(g)
    chunk = min(128, round_tile(width, 16))
    padded = round_tile(width, chunk)
    result = torch.empty((rows, padded), dtype=x.dtype)
    row_step = max(1, 1024 // (padded // chunk))
    for start in range(0, rows, row_step):
        stop = min(rows, start + row_step)
        count = stop - start
        engine.launch("swiglu", (count, padded, chunk, common.TYPE_NAMES[x.dtype]),
                      (pad(g[start:stop], count, padded), pad(u[start:stop], count, padded)),
                      (result[start:stop],))
    return gemm(engine, result[:, :width].reshape(shape).contiguous(), down)


def run(engine, s, x):
    return {"y": ffn(engine, x["x"], x["wg"], x["wu"], x["wd"])}


common.PROGRAMS["swiglu"] = swiglu
OPERATORS = {"ffn": run}
