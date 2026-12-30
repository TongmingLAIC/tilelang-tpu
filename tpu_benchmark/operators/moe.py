"""Sparse MoE with device-side routing, token dispatch, expert FFNs and combination."""
import torch
import tilelang.language as T

from . import common
from .ffn import ffn_token_rows
from .routing import row_topk


def moe(tokens, width, intermediate, experts, k, dtype):
    routes = tokens * k
    router_tile = min(tokens, 8)
    expert_tile = min(tokens, 16)
    compute = ffn_token_rows(width, intermediate, min(width, 256), min(intermediate, 256), dtype)

    @T.macro
    def route_rows(Logits, Ids, Weights, start, rows):
        logits = T.alloc_shared((rows, experts), "float32")
        chosen = T.alloc_shared((rows, k), "float32")
        ids = T.alloc_shared((rows, k), "int32")
        maximum = T.alloc_shared((rows, 1), "float32")
        work_a = T.alloc_shared((rows, k), "float32")
        work_b = T.alloc_shared((rows, k), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        T.ppl_copy(Logits[start, 0], logits)
        row_topk(chosen, ids, logits, k, True, rows, experts)
        T.ppl_reduce_max(chosen, maximum, dim=1)
        T.ppl_subtract(chosen, chosen, maximum)
        T.ppl_exp(chosen, work_a, work_b, coeff)
        T.ppl_reduce_sum(chosen, maximum, dim=1)
        T.ppl_div(chosen, chosen, maximum)
        T.ppl_copy(chosen, Weights[start, 0])
        T.ppl_copy(ids, Ids[start, 0])
        # The control processor consumes the DMA-written routing IDs below.
        T.ppl_sync()

    @T.prim_func
    def kernel(X: T.Tensor((tokens, width), dtype), Logits: T.Tensor(
        (tokens, experts), "float32"), Gate: T.Tensor((experts, width, 1, intermediate), dtype),
               Up: T.Tensor((experts, width, 1, intermediate), dtype), Down: T.Tensor(
                   (experts, intermediate, 1, width), dtype), Ids: T.Tensor(
                       (tokens, k), "int32"), Weights: T.Tensor(
                           (tokens, k), "float32"), Offsets: T.Tensor(
                               (experts + 1, 1), "int32"), Cursor: T.Tensor((experts, 1), "int32"),
               Position: T.Tensor((tokens, k), "int32"), PackedX: T.Tensor(
                   (routes, width), dtype), PackedY: T.Tensor((routes, width), dtype), Y: T.Tensor(
                       (tokens, width), dtype)):
        with T.Kernel(1, is_cpu=True):
            for block in T.serial(tokens // router_tile):
                route_rows(Logits, Ids, Weights, block * router_tile, router_tile)
            if tokens % router_tile:
                route_rows(Logits, Ids, Weights, (tokens // router_tile) * router_tile,
                           max(1, tokens % router_tile))

            # Count assignments and turn the histogram into contiguous ranges.
            for i in T.serial(experts + 1):
                T.ppl_write_i32(Offsets, i, 0, 0)
            for t in T.serial(tokens):
                for slot in T.serial(k):
                    expert = T.ppl_read_i32(Ids, t, slot, mutable=True) % experts
                    count = T.ppl_read_i32(Offsets, expert + 1, 0, mutable=True)
                    T.ppl_write_i32(Offsets, expert + 1, 0, count + 1)
            for e in T.serial(experts):
                begin = T.ppl_read_i32(Offsets, e, 0, mutable=True)
                count = T.ppl_read_i32(Offsets, e + 1, 0, mutable=True)
                T.ppl_write_i32(Cursor, e, 0, begin)
                T.ppl_write_i32(Offsets, e + 1, 0, begin + count)

            for t in T.serial(tokens):
                for slot in T.serial(k):
                    expert = T.ppl_read_i32(Ids, t, slot, mutable=True) % experts
                    pos = T.ppl_read_i32(Cursor, expert, 0, mutable=True) % routes
                    T.ppl_write_i32(Position, t, slot, pos)
                    T.ppl_copy(X[t:t + 1, :], PackedX[pos, 0])
                    T.ppl_write_i32(Cursor, expert, 0, pos + 1)

            for e in T.serial(experts):
                start = T.ppl_read_i32(Offsets, e, 0, mutable=True)
                end = T.ppl_read_i32(Offsets, e + 1, 0, mutable=True)
                count = end - start
                for block in T.serial(count // expert_tile):
                    row = (start + block * expert_tile) % (routes - expert_tile + 1)
                    compute(PackedX, Gate, Up, Down, PackedY, e, row, expert_tile)
                for tail in T.serial(count % expert_tile):
                    row = (end - count % expert_tile + tail) % routes
                    compute(PackedX, Gate, Up, Down, PackedY, e, row, 1)
                if count > 0:
                    T.ppl_sync()

            for t in T.serial(tokens):
                total = T.alloc_shared((1, width), "float32")
                raw = T.alloc_shared((1, width), dtype)
                out = T.alloc_shared((1, width), "float32")
                weight = T.alloc_shared((1, 1), "float32")
                T.ppl_fill(total, 0.0)
                for slot in T.serial(k):
                    pos = T.ppl_read_i32(Position, t, slot, mutable=True) % routes
                    T.ppl_copy(PackedY[pos, 0], raw)
                    T.ppl_copy(raw, out)
                    T.ppl_copy(Weights[t, slot], weight)
                    T.ppl_mul(out, out, weight)
                    T.ppl_add(total, total, out)
                T.ppl_copy(total, raw)
                T.ppl_copy(raw, Y[t, 0])

    return kernel


def run(engine, s, x):
    values, logits = x["x"], x["logits"]
    tokens, width = values.shape
    experts, _, intermediate = x["wg"].shape
    k = s["K"]
    if k < 1 or k > experts:
        raise ValueError("MoE requires 1 <= K <= the number of experts")
    routes = tokens * k
    y = torch.empty_like(values)
    scratch = (((tokens, k), torch.int32), ((tokens, k), torch.float32),
               ((experts + 1, 1), torch.int32), ((experts, 1), torch.int32),
               ((tokens, k), torch.int32), ((routes, width), values.dtype), ((routes, width),
                                                                             values.dtype))
    engine.launch(
        "moe", (tokens, width, intermediate, experts, k, common.TYPE_NAMES[values.dtype]),
        (values, logits, x["wg"].view(experts, width, 1, intermediate), x["wu"].view(
            experts, width, 1, intermediate), x["wd"].view(experts, intermediate, 1, width)), (y,),
        workspace=scratch)
    return {"y": y}


common.PROGRAMS["moe"] = moe
OPERATORS = {"moe": run}
