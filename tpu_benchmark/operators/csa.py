"""Compressed-cache sparse attention with device selection and a denominator-only sink."""
import torch
import tilelang.language as T

from . import common
from .routing import row_topk


def csa(mode, heads, depth, index_heads, index_depth, pool, candidates, keep, window, dtype):
    tokens = window + keep
    tile = min(512, candidates)

    @T.macro
    def score_tile(QI, KI, Weight, Score, start, size):
        # Accumulate head weights in FP32. Each row of KI is one candidate.
        keys = T.alloc_shared((size, index_depth), dtype)
        q = T.alloc_shared((1, index_depth), dtype)
        dot = T.alloc_shared((1, size), "float32")
        total = T.alloc_shared((1, size), "float32")
        zero = T.alloc_shared((1, 1), "float32")
        weight = T.alloc_shared((1, 1), "float32")
        T.ppl_copy(KI[start, 0], keys)
        T.ppl_fill(zero, 0.0)
        T.ppl_fill(total, 0.0)
        for h in T.serial(index_heads):
            T.ppl_copy(QI[h, 0], q)
            T.ppl_copy(Weight[h, 0], weight)
            T.ppl_gemm(q, keys, dot, transpose_B=True, accumulate=False)
            T.ppl_max(dot, dot, zero)
            T.ppl_mul(dot, dot, weight)
            T.ppl_add(total, total, dot)
        T.ppl_copy(total, Score[start:start + size])

    @T.macro
    def rank(QI, KI, Weight, Score, BestValues, BestPositions):
        for i in T.serial(candidates // tile):
            score_tile(QI, KI, Weight, Score, i * tile, tile)
        if candidates % tile:
            score_tile(QI, KI, Weight, Score, candidates // tile * tile, max(1, candidates % tile))
        row_topk(BestValues, BestPositions, Score, keep, True, 1, candidates)

    @T.macro
    def attend(Q, Cache, Local, Sink, Selected, Gathered, KV, Out):
        T.ppl_gather(Gathered, Cache, Selected, pool)
        T.ppl_copy(Local, KV[0:window, 0:depth])
        T.ppl_copy(Gathered, KV[window:tokens, 0:depth])
        q = T.alloc_shared((heads, depth), dtype)
        kv = T.alloc_shared((tokens, depth), dtype)
        scores = T.alloc_shared((heads, tokens), "float32")
        maximum = T.alloc_shared((heads, 1), "float32")
        sink = T.alloc_shared((heads, 1), "float32")
        denom = T.alloc_shared((heads, 1), "float32")
        a = T.alloc_shared((heads, tokens), "float32")
        b = T.alloc_shared((heads, tokens), "float32")
        sa = T.alloc_shared((heads, 1), "float32")
        sb = T.alloc_shared((heads, 1), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        T.ppl_copy(Q, q)
        T.ppl_copy(KV, kv)
        T.ppl_gemm(q, kv, scores, transpose_B=True, accumulate=False)
        T.ppl_mul_C(scores, scores, depth**-0.5)
        T.ppl_copy(Sink, sink)
        T.ppl_reduce_max(scores, maximum, dim=1)
        T.ppl_max(maximum, maximum, sink)
        T.ppl_subtract(scores, scores, maximum)
        T.ppl_subtract(sink, sink, maximum)
        T.ppl_exp(scores, a, b, coeff)
        T.ppl_exp(sink, sa, sb, coeff)
        T.ppl_reduce_sum(scores, denom, dim=1)
        T.ppl_add(denom, denom, sink)
        T.ppl_div(scores, scores, denom)

        weights = T.alloc_shared((heads, tokens), dtype)
        result = T.alloc_shared((heads, depth), "float32")
        out = T.alloc_shared((heads, depth), dtype)
        T.ppl_copy(scores, weights)
        T.ppl_gemm(weights, kv, result, accumulate=False)
        T.ppl_copy(result, out)
        T.ppl_copy(out, Out)

    if mode == "reuse":

        @T.prim_func
        def kernel(Q: T.Tensor((heads, depth), dtype), Cache: T.Tensor(
            (pool, depth), dtype), Local: T.Tensor((window, depth), dtype), Sink: T.Tensor(
                (heads, 1), "float32"), IDs: T.Tensor((keep,), "int32"), Gathered: T.Tensor(
                    (keep, depth), dtype), KV: T.Tensor((tokens, depth), dtype), Out: T.Tensor(
                        (heads, depth), dtype), Selected: T.Tensor((keep,), "int32")):
            with T.Kernel(1, is_cpu=True):
                T.ppl_copy(IDs, Selected)
                attend(Q, Cache, Local, Sink, IDs, Gathered, KV, Out)
    elif mode == "full":

        @T.prim_func
        def kernel(Q: T.Tensor((heads, depth), dtype), Cache: T.Tensor(
            (pool, depth), dtype), Local: T.Tensor((window, depth), dtype), Sink: T.Tensor(
                (heads, 1), "float32"), QI: T.Tensor((index_heads, index_depth), dtype),
                   KI: T.Tensor((pool, index_depth), dtype), Weight: T.Tensor(
                       (index_heads, 1), "float32"), Score: T.Tensor(
                           (pool,), "float32"), BestValues: T.Tensor((keep,), "float32"),
                   BestPositions: T.Tensor((keep,), "int32"), SortPositions: T.Tensor(
                       (keep,), "int32"), Gathered: T.Tensor((keep, depth), dtype), KV: T.Tensor(
                           (tokens, depth), dtype), Out: T.Tensor(
                               (heads, depth), dtype), Selected: T.Tensor((keep,), "int32")):
            with T.Kernel(1, is_cpu=True):
                rank(QI, KI, Weight, Score, BestValues, BestPositions)
                row_topk(Selected, SortPositions, BestPositions, keep, False, 1, keep)
                attend(Q, Cache, Local, Sink, Selected, Gathered, KV, Out)
    else:

        @T.prim_func
        def kernel(Q: T.Tensor((heads, depth), dtype), Cache: T.Tensor(
            (pool, depth), dtype), Local: T.Tensor((window, depth), dtype), Sink: T.Tensor(
                (heads, 1), "float32"), QI: T.Tensor((index_heads, index_depth), dtype),
                   KI: T.Tensor((pool, index_depth), dtype), Weight: T.Tensor(
                       (index_heads, 1), "float32"), IDs: T.Tensor((candidates,), "int32"),
                   Ordered: T.Tensor((candidates,), "int32"), OrderPositions: T.Tensor(
                       (candidates,), "int32"), Keys: T.Tensor(
                           (candidates, index_depth), dtype), Score: T.Tensor(
                               (candidates,), "float32"), BestValues: T.Tensor(
                                   (keep,), "float32"), BestPositions: T.Tensor((keep,), "int32"),
                   BestIDs: T.Tensor((keep,), "int32"), SortPositions: T.Tensor(
                       (keep,), "int32"), Gathered: T.Tensor((keep, depth), dtype), KV: T.Tensor(
                           (tokens, depth), dtype), Out: T.Tensor(
                               (heads, depth), dtype), Selected: T.Tensor((keep,), "int32")):
            with T.Kernel(1, is_cpu=True):
                # Give stable Top-K increasing physical row IDs as its tie order.
                row_topk(Ordered, OrderPositions, IDs, candidates, False, 1, candidates)
                T.ppl_gather(Keys, KI, Ordered, pool)
                rank(QI, Keys, Weight, Score, BestValues, BestPositions)
                T.ppl_gather(BestIDs, Ordered, BestPositions, candidates)
                row_topk(Selected, SortPositions, BestIDs, keep, False, 1, keep)
                attend(Q, Cache, Local, Sink, Selected, Gathered, KV, Out)

    return kernel


def run(engine, s, x):
    mode = s["mode"]
    heads, depth, pool, keep, window = (s[key] for key in ("H", "D", "C", "K", "W"))
    candidates = {"full": pool, "reindex": s["A"], "reuse": keep}[mode]
    ids = x["ids"]
    if (ids.dtype != torch.int32 or ids.shape != (candidates,) or candidates < keep or bool(
        ((ids < 0) | (ids >= pool)).any()) or (mode == "reuse" and bool(
            (ids[1:] <= ids[:-1]).any())) or
        (mode != "reuse" and ids.unique().numel() != candidates)):
        raise ValueError("expected distinct valid compressed-cache row IDs")

    dtype = x["q"].dtype
    inputs = [x["q"], x["cache"], x["local"], x["sink"].view(heads, 1)]
    workspace = []
    if mode != "reuse":
        inputs.extend((x["qi"], x["ki"], x["weight"].view(s["Hi"], 1)))
    if mode == "reindex":
        workspace.extend((((candidates,), torch.int32), ((candidates,), torch.int32),
                          ((candidates, s["Di"]), dtype)))
    if mode in ("reindex", "reuse"):
        inputs.append(ids)
    if mode != "reuse":
        workspace.extend(
            (((candidates,), torch.float32), ((keep,), torch.float32), ((keep,), torch.int32)))
        if mode == "reindex":
            workspace.append(((keep,), torch.int32))
        workspace.append(((keep,), torch.int32))
    workspace.extend((((keep, depth), dtype), ((window + keep, depth), dtype)))
    out = torch.empty_like(x["q"])
    chosen = torch.empty((keep,), dtype=torch.int32)
    args = (mode, heads, depth, s["Hi"], s["Di"], pool, candidates, keep, window,
            common.TYPE_NAMES[dtype])
    engine.launch("csa_decode", args, tuple(inputs), (out, chosen), workspace=tuple(workspace))
    return {"o": out, "indices": chosen}


common.PROGRAMS["csa_decode"] = csa
OPERATORS = {"csa_decode": run}
