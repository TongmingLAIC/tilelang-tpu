"""Device-side page traversal and streaming softmax for GQA and latent decode."""
import torch
import tilelang.language as T

from . import common
from .attention import fp16_value_product


def _tile_width(page, capacity):
    # A new block starts at a page boundary even for non-power-of-two pages.
    return page * min(capacity, max(1, 512 // page))


def decode(batch, q_heads, kv_heads, depth, second_depth, page, pages, capacity, dtype, scale,
           latent):
    group = q_heads // kv_heads
    tile = _tile_width(page, capacity)

    @T.macro
    def copy_page(Cache, Scratch, physical, slot, head, width):
        # The source is token-major with consecutive KV heads per token.
        T.ppl_copy(Cache[physical * page:physical * page + page, head * width:head * width + width],
                   Scratch[slot, 0])

    @T.macro
    def pack(K, V, Pages, KS, VS, batch_id, head, begin, valid, partial):
        if partial:
            # The final GEMM reads a whole tile. Clear padding on the device so
            # even nonfinite data in unused physical cache slots cannot enter PV.
            z0 = T.alloc_shared((tile, depth), dtype)
            z1 = T.alloc_shared((tile, second_depth), dtype)
            T.ppl_fill(z0, 0.0)
            T.ppl_fill(z1, 0.0)
            T.ppl_copy(z0, KS)
            T.ppl_copy(z1, VS)
        # Modulo leaves validated metadata unchanged and gives the copy-bounds
        # analysis a static range for each data-dependent physical address.
        for p in T.serial(valid // page):
            pid = T.ppl_read_i32(Pages, batch_id, begin // page + p) % pages
            copy_page(K, KS, pid, p * page, head, depth)
            copy_page(V, VS, pid, p * page, head, second_depth)
        if partial and page > 1:
            tail = valid % page
            if tail > 0:
                pid = T.ppl_read_i32(Pages, batch_id, (begin + valid) // page) % pages
                for r in T.serial(tail):
                    slot = valid // page * page + r
                    T.ppl_copy(
                        K[pid * page + r:pid * page + r + 1, head * depth:head * depth + depth],
                        KS[slot, 0])
                    T.ppl_copy(
                        V[pid * page + r:pid * page + r + 1,
                          head * second_depth:head * second_depth + second_depth], VS[slot, 0])

    @T.macro
    def accumulate(K, V, Pages, KS, VS, Step, q, qr, maximum, denom, weighted, b, h, begin, valid,
                   partial):
        pack(K, V, Pages, KS, VS, b, h, begin, valid, partial)
        k = T.alloc_shared((tile, depth), dtype)
        v = T.alloc_shared((tile, second_depth), dtype)
        scores = T.alloc_shared((group, tile), "float32")
        T.ppl_copy(KS, k)
        T.ppl_copy(VS, v)
        T.ppl_gemm(q, k, scores, transpose_B=True, accumulate=False)
        if latent:
            rotary = T.alloc_shared((group, tile), "float32")
            T.ppl_gemm(qr, v, rotary, transpose_B=True, accumulate=False)
            T.ppl_add(scores, scores, rotary)
        T.ppl_mul_C(scores, scores, scale)
        if partial:
            mask = T.alloc_shared((group, tile), "float32")
            T.ppl_copy(Step[0, tile - valid], mask)
            T.ppl_add(scores, scores, mask)

        current = T.alloc_shared((group, 1), "float32")
        factor = T.alloc_shared((group, 1), "float32")
        exp_a = T.alloc_shared((group, 1), "float32")
        exp_b = T.alloc_shared((group, 1), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        T.ppl_reduce_max(scores, current, dim=1)
        T.ppl_max(current, current, maximum)
        T.ppl_subtract(factor, maximum, current)
        T.ppl_exp(factor, exp_a, exp_b, coeff)
        T.ppl_mul(denom, denom, factor)
        T.ppl_copy(current, maximum)

        a = T.alloc_shared((group, tile), "float32")
        work = T.alloc_shared((group, tile), "float32")
        T.ppl_subtract(scores, scores, current)
        T.ppl_exp(scores, a, work, coeff)
        old_total = T.alloc_shared((group, 1), "float32")
        T.ppl_copy(denom, old_total)
        T.ppl_reduce_sum(scores, factor, dim=1)
        T.ppl_add(denom, denom, factor)
        # Combine normalized contributions. Delaying division until the end
        # could overflow the unnormalized PV sum even for a finite mean.
        T.ppl_div(factor, old_total, denom)
        T.ppl_mul(weighted, weighted, factor)
        T.ppl_div(scores, scores, denom)
        product = T.alloc_shared((group, depth), "float32")
        if dtype == "float16" and not latent:
            fp16_value_product(scores, v, product, group, tile, depth)
        else:
            prob = T.alloc_shared((group, tile), dtype)
            T.ppl_copy(scores, prob)
            if latent:
                T.ppl_gemm(prob, k, product, accumulate=False)
            else:
                T.ppl_gemm(prob, v, product, accumulate=False)
        T.ppl_add(weighted, weighted, product)

    @T.macro
    def compute(Q, QR, K, V, Pages, Lengths, KS, VS, Step, Y):
        with T.Kernel(1, is_cpu=True):
            step_part = T.alloc_shared((group, tile), "float32")
            T.ppl_fill(step_part, 0.0)
            T.ppl_copy(step_part, Step[0, 0])
            T.ppl_fill(step_part, -T.infinity("float32"))
            T.ppl_copy(step_part, Step[0, tile])
            for b in T.serial(batch):
                length = (T.ppl_read_i32(Lengths, b, 0) - 1) % (capacity * page) + 1
                for h in T.serial(kv_heads):
                    q = T.alloc_shared((group, depth), dtype)
                    qr = T.alloc_shared((group, second_depth), dtype)
                    T.ppl_copy(Q[b * q_heads + h * group, 0], q)
                    if latent:
                        T.ppl_copy(QR[b * q_heads + h * group, 0], qr)
                    maximum = T.alloc_shared((group, 1), "float32")
                    denom = T.alloc_shared((group, 1), "float32")
                    weighted = T.alloc_shared((group, depth), "float32")
                    T.ppl_fill(maximum, -T.infinity("float32"))
                    T.ppl_fill(denom, 0.0)
                    T.ppl_fill(weighted, 0.0)
                    for j in T.serial(length // tile):
                        accumulate(K, V, Pages, KS, VS, Step, q, qr, maximum, denom, weighted, b, h,
                                   j * tile, tile, False)
                    if length % tile > 0:
                        accumulate(K, V, Pages, KS, VS, Step, q, qr, maximum, denom, weighted, b, h,
                                   length // tile * tile, length % tile, True)
                    result = T.alloc_shared((group, depth), dtype)
                    T.ppl_copy(weighted, result)
                    T.ppl_copy(result, Y[b * q_heads + h * group, 0])

    if latent:

        @T.prim_func
        def kernel(Q: T.Tensor((batch * q_heads, depth), dtype), QR: T.Tensor(
            (batch * q_heads, second_depth), dtype), C: T.Tensor((pages * page, depth), dtype),
                   R: T.Tensor((pages * page, second_depth), dtype), Pages: T.Tensor(
                       (batch, capacity), "int32"), Lengths: T.Tensor(
                           (batch, 1), "int32"), KS: T.Tensor((tile, depth), dtype),
                   VS: T.Tensor((tile, second_depth), dtype), Step: T.Tensor(
                       (group, 2 * tile), "float32"), Y: T.Tensor((batch * q_heads, depth), dtype)):
            compute(Q, QR, C, R, Pages, Lengths, KS, VS, Step, Y)
    else:

        @T.prim_func
        def kernel(Q: T.Tensor((batch * q_heads, depth), dtype), K: T.Tensor(
            (pages * page, kv_heads * depth), dtype), V: T.Tensor(
                (pages * page, kv_heads * depth), dtype), Pages: T.Tensor(
                    (batch, capacity), "int32"), Lengths: T.Tensor(
                        (batch, 1), "int32"), KS: T.Tensor((tile, depth), dtype), VS: T.Tensor(
                            (tile, depth), dtype), Step: T.Tensor((group, 2 * tile), "float32"),
                   Y: T.Tensor((batch * q_heads, depth), dtype)):
            compute(Q, Q, K, V, Pages, Lengths, KS, VS, Step, Y)

    return kernel


def _run(engine, s, x, latent):
    q = x["qc"] if latent else x["q"]
    k, v = (x["c"], x["p"]) if latent else (x["k"], x["v"])
    batch, heads, depth = q.shape
    page_count, page_size = k.shape[:2]
    table, lengths = x["pages"], x["lengths"]
    # Validate addresses before launch. The original table and lengths are
    # passed unchanged; each work item follows its active pages on the device.
    if (table.ndim != 2 or table.size(0) != batch or tuple(lengths.shape) != (batch,) or
            table.dtype != torch.int32 or lengths.dtype != torch.int32):
        raise ValueError("paged decode requires a batch of int32 page tables and lengths")
    capacity = table.size(1)
    if bool(((lengths <= 0) | (lengths > capacity * page_size)).any()):
        raise ValueError("decode length lies outside page table capacity")
    active = torch.arange(capacity)[None, :] * page_size < lengths[:, None]
    if bool((active & ((table < 0) | (table >= page_count))).any()):
        raise ValueError("valid token maps to an invalid page")
    kv_heads = 1 if latent else k.size(2)
    second_depth = v.size(-1)
    tile = _tile_width(page_size, capacity)
    scale = s.get("scale", 192**-0.5) if latent else depth**-0.5
    args = (batch, heads, kv_heads, depth, second_depth, page_size, page_count, capacity,
            common.TYPE_NAMES[q.dtype], scale, latent)
    inputs = [q.reshape(-1, depth)]
    if latent:
        inputs.append(x["qr"].reshape(-1, second_depth))
    inputs.extend((k.reshape(page_count * page_size,
                             -1), v.reshape(page_count * page_size,
                                            -1), table, lengths.view(batch, 1)))
    result = torch.empty_like(q, memory_format=torch.contiguous_format)
    engine.launch(
        "paged_attention",
        args,
        tuple(inputs), (result.view(-1, depth),),
        workspace=(((tile, depth), q.dtype), ((tile, second_depth), q.dtype),
                   ((heads // kv_heads, 2 * tile), torch.float32)))
    return {"o": result}


def run_paged(engine, s, x):
    return _run(engine, s, x, False)


def run_mla(engine, s, x):
    return _run(engine, s, x, True)


common.PROGRAMS["paged_attention"] = decode
