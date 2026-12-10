"""Grouped-query prefill on head-major Q, K and V with a suffix-causal or full mask."""
import torch
import tilelang.language as T

from . import common


def prefill(q_heads, kv_heads, q_len, kv_len, depth, dtype, causal):
    if min(q_heads, kv_heads, q_len, kv_len, depth) < 1 or q_heads % kv_heads:
        raise ValueError("GQA requires positive dimensions and an integer query-to-KV head ratio")
    if causal and q_len > kv_len:
        raise ValueError("suffix-causal queries must fit within the key sequence")
    group = q_heads // kv_heads
    q_tile = min(64, q_len)
    whole, tail = divmod(q_len, q_tile)

    @T.macro
    def attend(Q, K, V, Mask, Out, head, start, rows):
        q = T.alloc_shared((rows, depth), dtype)
        k = T.alloc_shared((kv_len, depth), dtype)
        scores = T.alloc_shared((rows, kv_len), "float32")
        T.ppl_copy(Q[head * q_len + start, 0], q)
        T.ppl_copy(K[head // group * kv_len, 0], k)
        T.ppl_gemm(q, k, scores, transpose_B=True, accumulate=False)
        T.ppl_mul_C(scores, scores, depth ** -0.5)
        if causal:
            mask = T.alloc_shared((rows, kv_len), "float32")
            T.ppl_copy(Mask[start, 0], mask)
            T.ppl_add(scores, scores, mask)

        maximum = T.alloc_shared((rows, 1), "float32")
        denominator = T.alloc_shared((rows, 1), "float32")
        work_a = T.alloc_shared((rows, kv_len), "float32")
        work_b = T.alloc_shared((rows, kv_len), "float32")
        coeff = T.alloc_shared((64, 32), "float32")
        T.ppl_reduce_max(scores, maximum, dim=1)
        T.ppl_subtract(scores, scores, maximum)
        T.ppl_exp(scores, work_a, work_b, coeff)
        T.ppl_reduce_sum(scores, denominator, dim=1)

        # Normalize before the BF16 value product so large finite values do
        # not overflow its FP32 accumulator. With FP16 values the accumulator
        # has ample range; delaying normalization preserves small weights.
        weights = T.alloc_shared((rows, kv_len), dtype)
        values = T.alloc_shared((kv_len, depth), dtype)
        product = T.alloc_shared((rows, depth), "float32")
        out = T.alloc_shared((rows, depth), dtype)
        if dtype == "bfloat16":
            T.ppl_div(scores, scores, denominator)
        T.ppl_copy(scores, weights)
        T.ppl_copy(V[head // group * kv_len, 0], values)
        T.ppl_gemm(weights, values, product, accumulate=False)
        if dtype == "float16":
            T.ppl_div(product, product, denominator)
        T.ppl_copy(product, out)
        T.ppl_copy(out, Out[head * q_len + start, 0])

    @T.macro
    def all_heads(Q, K, V, Mask, Out):
        for head in T.serial(q_heads):
            for block in T.serial(whole):
                attend(Q, K, V, Mask, Out, head, block * q_tile, q_tile)
            if tail:
                attend(Q, K, V, Mask, Out, head, whole * q_tile, max(1, tail))

    if causal:
        @T.prim_func
        def kernel(Q: T.Tensor((q_heads * q_len, depth), dtype),
                   K: T.Tensor((kv_heads * kv_len, depth), dtype),
                   V: T.Tensor((kv_heads * kv_len, depth), dtype),
                   Step: T.Tensor((1, 2 * kv_len), "float32"),
                   Mask: T.Tensor((q_len, kv_len), "float32"),
                   Out: T.Tensor((q_heads * q_len, depth), dtype)):
            with T.Kernel(1, is_cpu=True):
                step = T.alloc_shared((1, kv_len), "float32")
                T.ppl_fill(step, 0.0)
                T.ppl_copy(step, Step[0, 0])
                T.ppl_fill(step, -T.infinity("float32"))
                T.ppl_copy(step, Step[0, kv_len])

                # Row r admits kv_len - q_len + r + 1 keys. Slicing a single
                # step vector builds the triangular suffix mask for all heads.
                for row in T.serial(q_len):
                    offset = q_len - row - 1
                    T.ppl_copy(Step[0:1, offset:offset + kv_len], Mask[row, 0])
                all_heads(Q, K, V, Mask, Out)
    else:
        @T.prim_func
        def kernel(Q: T.Tensor((q_heads * q_len, depth), dtype),
                   K: T.Tensor((kv_heads * kv_len, depth), dtype),
                   V: T.Tensor((kv_heads * kv_len, depth), dtype),
                   Out: T.Tensor((q_heads * q_len, depth), dtype)):
            with T.Kernel(1, is_cpu=True):
                all_heads(Q, K, V, Q, Out)
    return kernel


def run(engine, s, x):
    q, k, v = (x[name] for name in ("q", "k", "v"))
    q_heads, q_len, depth = q.shape
    kv_heads, kv_len, _ = k.shape
    causal = s["mask"] == "causal_suffix"
    args = (q_heads, kv_heads, q_len, kv_len, depth, common.TYPE_NAMES[q.dtype], causal)
    output = torch.empty_like(q)
    workspace = (((1, 2 * kv_len), torch.float32), ((q_len, kv_len), torch.float32)) if causal else ()
    engine.launch("gqa_prefill", args, (q.view(-1, depth), k.view(-1, depth), v.view(-1, depth)),
                  (output.view(-1, depth),), workspace=workspace)
    return {"o": output}


common.PROGRAMS["gqa_prefill"] = prefill
OPERATORS = {"gqa_prefill": run}
