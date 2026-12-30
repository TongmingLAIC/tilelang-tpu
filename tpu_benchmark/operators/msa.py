"""MSA prefill with device-side block selection and suffix-causal attention."""
import torch
import tilelang.language as T

from . import common
from .routing import row_topk


def _copy_prefix(width):
    """Copy a dynamic number of columns using fixed-size DMA descriptors."""

    @T.macro
    def empty(Src, Dst, row, count):
        T.evaluate(0)

    def step(columns, smaller):

        @T.macro
        def copy(Src, Dst, row, count):
            if (count // columns) % 2:
                # Valid transfers end within width. Modulo makes this bound explicit.
                start = (count // (2 * columns) * (2 * columns)) % (width - columns + 1)
                T.ppl_copy(Src[row:row + 1, start:start + columns], Dst[0, start])
            smaller(Src, Dst, row, count)

        return copy

    impl = empty
    for bit in range(width.bit_length()):
        impl = step(1 << bit, impl)
    return impl


def _copy_current(block, lk, capacity):
    """Copy the visible prefix of the current KV block in at most log2(S)+1 DMAs per tensor."""

    @T.macro
    def empty(K, V, SelectedK, SelectedV, head, current, earlier, valid):
        T.evaluate(0)

    def step(rows, smaller):

        @T.macro
        def copy(K, V, SelectedK, SelectedV, head, current, earlier, valid):
            if (valid // rows) % 2:
                prefix = (valid // (2 * rows)) * (2 * rows)
                src = head * lk + (current * block + prefix) % (lk - rows + 1)
                dst = (earlier * block + prefix) % (capacity - rows + 1)
                T.ppl_copy(K[src:src + rows, :], SelectedK[dst, 0])
                T.ppl_copy(V[src:src + rows, :], SelectedV[dst, 0])
            smaller(K, V, SelectedK, SelectedV, head, current, earlier, valid)

        return copy

    impl = empty
    for bit in range(min(lk, block).bit_length()):
        impl = step(1 << bit, impl)
    return impl


def msa(lq, lk, hq, hkv, depth, index_depth, block, limit, dtype):
    if min(lq, lk, hq, hkv, depth, index_depth, block, limit) < 1 or lq > lk or hq % hkv:
        raise ValueError("MSA requires positive sizes, Lq <= Lk and Hq divisible by Hkv")
    group = hq // hkv
    previous = (lk - 1) // block
    rank_needed = 1 < limit <= previous
    rank_width = max(previous, 1)
    keep = max(1, min(limit - 1, previous))
    capacity = min(limit, previous + 1) * block
    rows_per_tile = min(lq, 32)
    prefix = _copy_prefix(rank_width)
    copy_current = _copy_current(block, lk, capacity)
    # Before this query position every visible block fits and ranking is redundant.
    dense_rows = max(0, min(lq, limit * block - (lk - lq)))

    @T.macro
    def score_blocks(QI, KI, Maxima, head, begin, rows):
        qi = T.alloc_shared((rows, index_depth), dtype)
        ki = T.alloc_shared((block, index_depth), dtype)
        dots = T.alloc_shared((rows, block), "float32")
        maxima = T.alloc_shared((rows, 1), "float32")
        T.ppl_copy(QI[begin, head * index_depth], qi)
        for b in T.serial(previous):
            T.ppl_copy(KI[b * block, 0], ki)
            T.ppl_gemm(qi, ki, dots, transpose_B=True, accumulate=False)
            T.ppl_reduce_max(dots, maxima, dim=1)
            T.ppl_copy(maxima, Maxima[begin, b])

    @T.macro
    def choose(Maxima, Ranked, Sorted, Perm, Ids, head, row, current, earlier, ranked):
        dest = row * hkv + head
        if ranked:
            cand = T.alloc_shared((1, rank_width), "float32")
            values = T.alloc_shared((1, keep), "float32")
            positions = T.alloc_shared((1, keep), "int32")
            T.ppl_fill(cand, -T.infinity("float32"))
            prefix(Maxima, cand, row, current)
            # Stable ranking breaks score ties by ID. A second sort puts the
            # selected IDs in position order before gathering their KV blocks.
            row_topk(values, positions, cand, keep, True, 1, rank_width)
            T.ppl_copy(positions, Ranked)
            row_topk(Sorted, Perm, Ranked, keep, False, 1, keep)
            T.ppl_copy(Sorted, Ids[dest, 0])
            T.ppl_sync()
        else:
            for slot in T.serial(earlier):
                T.ppl_write_i32(Ids, dest, slot, slot)
        T.ppl_write_i32(Ids, dest, earlier, current)
        if not ranked:
            for slot in T.serial(limit):
                if slot > earlier:
                    T.ppl_write_i32(Ids, dest, slot, -1)

    @T.macro
    def attend(Q, K, V, SelectedK, SelectedV, Step, Ids, Out, head, row, current, earlier, valid,
               ranked):
        count = earlier * block + valid
        keys = T.alloc_shared((capacity, depth), dtype)
        values = T.alloc_shared((capacity, depth), dtype)
        # Each interior block is overwritten in full. Only the current block
        # needs fresh padding; slots beyond it have never been used by this head.
        zeros = T.alloc_shared((block, depth), dtype)
        T.ppl_fill(zeros, 0.0)
        T.ppl_copy(zeros, SelectedK[earlier * block, 0])
        T.ppl_copy(zeros, SelectedV[earlier * block, 0])
        if previous:
            for slot in T.serial(earlier):
                if ranked:
                    bid = T.ppl_read_i32(
                        Ids, row * hkv + head, slot, mutable=True) % max(1, previous)
                    T.ppl_copy(K[head * lk + bid * block, 0],
                               SelectedK[slot * block:slot * block + block, :])
                    T.ppl_copy(V[head * lk + bid * block, 0],
                               SelectedV[slot * block:slot * block + block, :])
                else:
                    T.ppl_copy(K[head * lk + slot * block, 0],
                               SelectedK[slot * block:slot * block + block, :])
                    T.ppl_copy(V[head * lk + slot * block, 0],
                               SelectedV[slot * block:slot * block + block, :])
        copy_current(K, V, SelectedK, SelectedV, head, current, earlier, valid)
        T.ppl_copy(SelectedK, keys)
        T.ppl_copy(SelectedV, values)
        query = T.alloc_shared((group, depth), dtype)
        logits = T.alloc_shared((group, capacity), "float32")
        mask = T.alloc_shared((group, capacity), "float32")
        T.ppl_copy(Q[head * group, row * depth], query)
        T.ppl_gemm(query, keys, logits, transpose_B=True, accumulate=False)
        T.ppl_mul_C(logits, logits, depth**-0.5)
        T.ppl_copy(Step[0, (capacity - count) % capacity], mask)
        T.ppl_add(logits, logits, mask)
        maximum = T.alloc_shared((group, 1), "float32")
        denominator = T.alloc_shared((group, 1), "float32")
        a = T.alloc_shared((group, capacity), "float32")
        b = T.alloc_shared((group, capacity), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        T.ppl_reduce_max(logits, maximum, dim=1)
        T.ppl_subtract(logits, logits, maximum)
        T.ppl_exp(logits, a, b, coeff)
        T.ppl_reduce_sum(logits, denominator, dim=1)
        T.ppl_div(logits, logits, denominator)
        prob = T.alloc_shared((group, capacity), dtype)
        result = T.alloc_shared((group, depth), "float32")
        raw = T.alloc_shared((group, depth), dtype)
        T.ppl_copy(logits, prob)
        T.ppl_gemm(prob, values, result, accumulate=False)
        T.ppl_copy(result, raw)
        T.ppl_copy(raw, Out[head * group, row * depth])

    @T.prim_func
    def kernel(Q: T.Tensor((hq, lq * depth), dtype), K: T.Tensor(
        (hkv * lk, depth), dtype), V: T.Tensor((hkv * lk, depth), dtype), QI: T.Tensor(
            (lq, hkv * index_depth), dtype), KI: T.Tensor((lk, index_depth), dtype),
               Maxima: T.Tensor((lq, rank_width), "float32"), Ranked: T.Tensor(
                   (keep,), "int32"), Sorted: T.Tensor((keep,), "int32"), Perm: T.Tensor(
                       (keep,), "int32"), Step: T.Tensor((group, 2 * capacity), "float32"),
               SelectedK: T.Tensor((capacity, depth), dtype), SelectedV: T.Tensor(
                   (capacity, depth), dtype), Out: T.Tensor((hq, lq * depth), dtype), Ids: T.Tensor(
                       (lq * hkv, limit), "int32")):
        with T.Kernel(1, is_cpu=True):
            half = T.alloc_shared((group, capacity), "float32")
            T.ppl_fill(half, 0.0)
            T.ppl_copy(half, Step[0, 0])
            T.ppl_fill(half, -T.infinity("float32"))
            T.ppl_copy(half, Step[0, capacity])
            for h in T.serial(hkv):
                if dense_rows:
                    zero = T.alloc_shared((capacity, depth), dtype)
                    T.ppl_fill(zero, 0.0)
                    T.ppl_copy(zero, SelectedK)
                    T.ppl_copy(zero, SelectedV)
                if rank_needed:
                    for tile in T.serial(lq // rows_per_tile):
                        score_blocks(QI, KI, Maxima, h, tile * rows_per_tile, rows_per_tile)
                    if lq % rows_per_tile:
                        score_blocks(QI, KI, Maxima, h, lq // rows_per_tile * rows_per_tile,
                                     max(1, lq % rows_per_tile))
                if dense_rows:
                    for row in T.serial(dense_rows):
                        last = lk - lq + row
                        current = last // block
                        choose(Maxima, Ranked, Sorted, Perm, Ids, h, row, current, current, False)
                        attend(Q, K, V, SelectedK, SelectedV, Step, Ids, Out, h, row, current,
                               current, last % block + 1, False)
                if dense_rows < lq:
                    for i in T.serial(lq - dense_rows):
                        row = dense_rows + i
                        last = lk - lq + row
                        current = last // block
                        choose(Maxima, Ranked, Sorted, Perm, Ids, h, row, current, limit - 1,
                               rank_needed)
                        attend(Q, K, V, SelectedK, SelectedV, Step, Ids, Out, h, row, current,
                               limit - 1, last % block + 1, rank_needed)

    return kernel


def run(engine, s, x):
    lq, lk, hq, hkv, d, di, block, limit = (
        s[key] for key in ("Lq", "Lk", "Hq", "Hkv", "D", "Di", "S", "K"))
    previous = (lk - 1) // block
    keep = max(1, min(limit - 1, previous))
    capacity = min(limit, previous + 1) * block
    q = x["q"]
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    indices = torch.empty((lq, hkv, limit), dtype=torch.int32)
    scratch = (((lq, max(previous,
                         1)), torch.float32), ((keep,), torch.int32), ((keep,), torch.int32),
               ((keep,), torch.int32), ((hq // hkv, 2 * capacity), torch.float32),
               ((capacity, d), q.dtype), ((capacity, d), q.dtype))
    engine.launch(
        "msa_prefill", (lq, lk, hq, hkv, d, di, block, limit, common.TYPE_NAMES[q.dtype]),
        (q.reshape(hq, lq * d), x["k"].reshape(hkv * lk, d), x["v"].reshape(
            hkv * lk, d), x["qi"].reshape(lq, hkv * di), x["ki"]),
        (out.view(hq, lq * d), indices.view(lq * hkv, limit)),
        workspace=scratch)
    return {"o": out, "indices": indices}


common.PROGRAMS["msa_prefill"] = msa
OPERATORS = {"msa_prefill": run}
