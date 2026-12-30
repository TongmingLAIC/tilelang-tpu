"""Gated Delta Network with FP32 state carried across the complete token sequence."""
import torch
import tilelang.language as T

from . import common


def replicate_rows(rows):
    """Copy row zero to all value rows using disjoint, doubling device DMA transfers."""
    if rows == 1:

        @T.macro
        def expand(table):
            T.evaluate(0)
    else:
        prefix = 1 << ((rows - 1).bit_length() - 1)
        expand_prefix = replicate_rows(prefix)

        @T.macro
        def expand(table):
            expand_prefix(table)
            T.ppl_copy(table[:, :rows - prefix, :, :], table[:, prefix:rows, :, :])

    return expand


def gdn(batch, tokens, key_heads, value_heads, dk, dv, dtype):
    group = value_heads // key_heads
    expand = replicate_rows(dv)

    @T.macro
    def load_fp32(src, local):
        if dtype == "float32":
            T.ppl_copy(src, local)
        else:
            raw = T.alloc_shared(local.shape, dtype)
            T.ppl_copy(src, raw)
            T.ppl_copy(raw, local)

    @T.prim_func
    def kernel(Q: T.Tensor((1, 1, batch * tokens, key_heads * dk), dtype), K: T.Tensor(
        (1, 1, batch * tokens, key_heads * dk), dtype), V: T.Tensor(
            (batch * tokens * value_heads, dv, 1, 1), dtype), A: T.Tensor(
                (1, 1, batch * tokens, value_heads), "float32"),
               B: T.Tensor((1, 1, batch * tokens, value_heads), "float32"), S: T.Tensor(
                   (batch * value_heads * dv, dk), "float32"), QK: T.Tensor(
                       (1, dv, tokens, 2 * dk), dtype), AB: T.Tensor((1, dv, tokens, 2), "float32"),
               O: T.Tensor((batch * tokens * value_heads, dv, 1, 1), dtype), End: T.Tensor(
                   (batch * value_heads * dv, dk), "float32")):
        with T.Kernel(1, is_cpu=True):
            for h in T.serial(batch * value_heads):
                request = h // value_heads
                vh = h % value_heads
                kh = vh // group
                # Lay out the shared key head and both gates across value rows.
                T.ppl_copy(Q[0, 0, request * tokens:(request + 1) * tokens, kh * dk:(kh + 1) * dk],
                           QK[0, 0, :, :dk])
                T.ppl_copy(K[0, 0, request * tokens:(request + 1) * tokens, kh * dk:(kh + 1) * dk],
                           QK[0, 0, :, dk:])
                T.ppl_copy(A[0, 0, request * tokens:(request + 1) * tokens, vh:vh + 1],
                           AB[0, 0, :, :1])
                T.ppl_copy(B[0, 0, request * tokens:(request + 1) * tokens, vh:vh + 1], AB[0, 0, :,
                                                                                           1:])
                expand(QK)
                expand(AB)

                state = T.alloc_shared((dv, dk), "float32")
                q = T.alloc_shared((dv, dk), "float32")
                k = T.alloc_shared((dv, dk), "float32")
                product = T.alloc_shared((dv, dk), "float32")
                value = T.alloc_shared((dv, 1), "float32")
                a = T.alloc_shared((dv, 1), "float32")
                b = T.alloc_shared((dv, 1), "float32")
                total = T.alloc_shared((dv, 1), "float32")
                T.ppl_copy(S[h * dv, 0], state)
                for t in T.serial(tokens):
                    row = (request * tokens + t) * value_heads + vh
                    load_fp32(QK[0, :, t:t + 1, :dk], q)
                    load_fp32(QK[0, :, t:t + 1, dk:], k)
                    T.ppl_copy(AB[0, :, t:t + 1, :1], a)
                    T.ppl_copy(AB[0, :, t:t + 1, 1:], b)
                    load_fp32(V[row, :, :, :], value)
                    T.ppl_mul(state, state, a)
                    T.ppl_mul(product, state, k)
                    T.ppl_reduce_sum(product, total, dim=1)
                    T.ppl_subtract(value, value, total)
                    T.ppl_mul(value, value, b)
                    T.ppl_mul(product, k, value)
                    T.ppl_add(state, state, product)
                    T.ppl_mul(product, state, q)
                    T.ppl_reduce_sum(product, total, dim=1)
                    if dtype == "float32":
                        T.ppl_copy(total, O[row, :, :, :])
                    else:
                        raw = T.alloc_shared((dv, 1), dtype)
                        T.ppl_copy(total, raw)
                        T.ppl_copy(raw, O[row, :, :, :])
                T.ppl_copy(state, End[h * dv, 0])

    return kernel


def run(engine, s, x):
    q, k, v, a, b, initial = (x[key] for key in ("q", "k", "v", "alpha", "beta", "initial"))
    batch, tokens, key_heads, dk = q.shape
    value_heads, dv = v.shape[-2:]
    output = torch.empty_like(v, memory_format=torch.contiguous_format)
    state = torch.empty_like(initial, memory_format=torch.contiguous_format)
    args = (batch, tokens, key_heads, value_heads, dk, dv, common.TYPE_NAMES[q.dtype])
    engine.launch(
        "gdn",
        args, (q.reshape(1, 1, batch * tokens, key_heads * dk),
               k.reshape(1, 1, batch * tokens, key_heads * dk), v.reshape(
                   -1, dv, 1, 1), a.reshape(1, 1, batch * tokens, value_heads),
               b.reshape(1, 1, batch * tokens, value_heads), initial.reshape(-1, dk)),
        (output.view(-1, dv, 1, 1), state.view(-1, dk)),
        workspace=(((1, dv, tokens, 2 * dk), q.dtype), ((1, dv, tokens, 2), a.dtype)))
    return {"o": output, "state": state}


common.PROGRAMS["gdn"] = gdn
OPERATORS = {"gdn": run}
