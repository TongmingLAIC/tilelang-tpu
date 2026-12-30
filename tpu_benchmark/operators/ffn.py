"""SwiGLU FFN with a tile of intermediate activations resident in local memory."""
import torch
import tilelang.language as T

from . import common
from .common import pad, round_tile
from .gemm import gemm, projection, weight_element


def ffn_token_rows(width, intermediate, bn, bk, dtype):
    """Build the token-tile computation shared by dense and routed expert FFNs."""
    compute = projection(width, bk, dtype)
    full_i, tail_i = divmod(intermediate, bk)

    @T.macro
    def hidden_tile(X, Gate, Up, hidden, batch_id, xrow, col, rows, cols):
        g = T.alloc_shared((rows, cols), "float32")
        u = T.alloc_shared((rows, cols), "float32")
        raw = T.alloc_shared((rows, cols), dtype)
        work_a = T.alloc_shared((rows, cols), "float32")
        work_b = T.alloc_shared((rows, cols), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        denominator = T.alloc_shared((rows, cols), "float32")
        activated = T.alloc_shared((rows, cols), "float32")

        compute(X, Gate, g, xrow, batch_id * width, col, rows, cols)
        T.ppl_copy(g, raw)
        T.ppl_copy(raw, g)
        compute(X, Up, u, xrow, batch_id * width, col, rows, cols)
        T.ppl_copy(u, raw)
        T.ppl_copy(raw, u)

        T.ppl_mul_C(denominator, g, -1.0)
        T.ppl_exp(denominator, work_a, work_b, coeff)
        T.ppl_add_C(denominator, denominator, 1.0)
        T.ppl_div(activated, g, denominator)
        T.ppl_mul(g, activated, u)
        T.ppl_copy(g, hidden[0:rows, col:col + cols])

    @T.macro
    def down_tile(Down, hidden, Y, batch_id, xrow, col, rows, cols):
        acc = T.alloc_shared((rows, cols), "float32")
        part = T.alloc_shared((rows, bk), dtype)
        w = T.alloc_shared((bk, cols), dtype)
        out = T.alloc_shared((rows, cols), dtype)
        T.ppl_copy(hidden[0, 0], part)
        T.ppl_copy(weight_element(Down, batch_id * intermediate, col, intermediate), w)
        T.ppl_gemm(part, w, acc, accumulate=False)
        for j in T.serial(full_i - 1):
            T.ppl_copy(hidden[0, (j + 1) * bk], part)
            T.ppl_copy(
                weight_element(Down, batch_id * intermediate + (j + 1) * bk, col, intermediate), w)
            T.ppl_gemm(part, w, acc, accumulate=True)
        if tail_i > 0:
            part_tail = T.alloc_shared((rows, max(1, tail_i)), dtype)
            w_tail = T.alloc_shared((max(1, tail_i), cols), dtype)
            T.ppl_copy(hidden[0, full_i * bk], part_tail)
            T.ppl_copy(
                weight_element(Down, batch_id * intermediate + full_i * bk, col, intermediate),
                w_tail)
            T.ppl_gemm(part_tail, w_tail, acc, accumulate=True)
        T.ppl_copy(acc, out)
        T.ppl_copy(out, Y[xrow, col])

    @T.macro
    def token_rows(X, Gate, Up, Down, Y, batch_id, xrow, rows):
        hidden = T.alloc_shared((rows, intermediate), dtype)
        for j in T.serial(full_i):
            hidden_tile(X, Gate, Up, hidden, batch_id, xrow, j * bk, rows, bk)
        if tail_i > 0:
            hidden_tile(X, Gate, Up, hidden, batch_id, xrow, full_i * bk, rows, max(1, tail_i))
        for j in T.serial(width // bn):
            down_tile(Down, hidden, Y, batch_id, xrow, j * bn, rows, bn)
        if width % bn > 0:
            down_tile(Down, hidden, Y, batch_id, xrow, (width // bn) * bn, rows, max(1, width % bn))

    return token_rows


def fused_ffn(batch, tokens, width, intermediate, bm, bn, bk, dtype):
    token_rows = ffn_token_rows(width, intermediate, bn, bk, dtype)

    @T.prim_func
    def kernel(X: T.Tensor((batch * tokens, width), dtype), Gate: T.Tensor(
        (batch * width, intermediate), dtype), Up: T.Tensor((batch * width, intermediate), dtype),
               Down: T.Tensor((batch * intermediate, width), dtype), Y: T.Tensor(
                   (batch * tokens, width), dtype)):
        with T.Kernel(batch, is_cpu=True) as (i,):
            for t in T.serial(tokens // bm):
                token_rows(X, Gate, Up, Down, Y, i, i * tokens + t * bm, bm)
            if tokens % bm > 0:
                token_rows(X, Gate, Up, Down, Y, i, i * tokens + (tokens // bm) * bm,
                           max(1, tokens % bm))

    return kernel


def device_ffn(engine, x, gate, up, down):
    batched = x.ndim == 3
    batch = x.shape[0] if batched else 1
    tokens, width = x.shape[-2:]
    intermediate = gate.shape[-1]
    y = torch.empty((batch * tokens, width), dtype=x.dtype)
    args = (batch, tokens, width, intermediate, min(tokens, 64), min(width, 128),
            min(intermediate, 128), common.TYPE_NAMES[x.dtype])
    engine.launch(
        "fused_ffn", args,
        (x.reshape(batch * tokens, width), gate.reshape(batch * width, intermediate),
         up.reshape(batch * width, intermediate), down.reshape(batch * intermediate, width)), (y,))
    return y.view(x.shape)


# Composite benchmarks also use this standalone activation program with
# FP32 projections and batched expert weights.
def swiglu(rows, width, chunk, dtype):

    @T.prim_func
    def kernel(G: T.Tensor((rows, width), dtype), U: T.Tensor((rows, width), dtype), Y: T.Tensor(
        (rows, width), dtype)):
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
    return {"y": device_ffn(engine, x["x"], x["wg"], x["wu"], x["wd"])}


common.PROGRAMS["swiglu"] = swiglu
common.PROGRAMS["fused_ffn"] = fused_ffn
OPERATORS = {"ffn": run}
