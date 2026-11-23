"""Gated Delta Network recurrence.

State ``S`` is FP32 per request and value head. Step ``t`` applies
``S = alpha[t] * S`` then ``S = S + beta[t] * (v[t] - S @ k[t]) ⊗ k[t]``, and emits
``S @ q[t]``. One launch covers ``heads * dv`` independent states, batched over as many
heads as fit the per-launch row budget. The final state is returned so a later call can
continue the same recurrence.
"""
import torch
import tilelang.language as T

from . import common


def gdn(heads, tokens, dk, dv):
    @T.prim_func
    def kernel(Q: T.Tensor((heads * tokens, dk), "float32"), K: T.Tensor((heads * tokens, dk), "float32"),
               V: T.Tensor((heads * tokens, dv, 1), "float32"),
               A: T.Tensor((heads * tokens, 1), "float32"), B: T.Tensor((heads * tokens, 1), "float32"),
               S: T.Tensor((heads * dv, dk), "float32"), O: T.Tensor((heads * tokens, dv, 1), "float32"),
               End: T.Tensor((heads * dv, dk), "float32")):
        with T.Kernel(dv, heads, is_cpu=True) as (row, head):
            state = T.alloc_shared((1, dk), "float32")
            q = T.alloc_shared((1, dk), "float32")
            k = T.alloc_shared((1, dk), "float32")
            v = T.alloc_shared((1, 1), "float32")
            a = T.alloc_shared((1, 1), "float32")
            b = T.alloc_shared((1, 1), "float32")
            total = T.alloc_shared((1, 1), "float32")
            dot = T.alloc_shared((1, dk), "float32")
            T.ppl_copy(S[head * dv + row, 0], state)
            for i in T.serial(tokens):
                index = head * tokens + i
                T.ppl_copy(Q[index, 0], q)
                T.ppl_copy(K[index, 0], k)
                T.ppl_copy(V[index:index + 1, row:row + 1, 0:1], v)
                T.ppl_copy(A[index, 0], a)
                T.ppl_copy(B[index, 0], b)
                T.ppl_mul(state, state, a)
                T.ppl_mul(dot, state, k)
                T.ppl_reduce_sum(dot, total, dim=1)
                T.ppl_subtract(v, v, total)
                T.ppl_mul(v, v, b)
                T.ppl_mul(dot, k, v)
                T.ppl_add(state, state, dot)
                T.ppl_mul(dot, state, q)
                T.ppl_reduce_sum(dot, total, dim=1)
                T.ppl_copy(total, O[index:index + 1, row:row + 1, 0:1])
            T.ppl_copy(state, End[head * dv + row, 0])

    return kernel


def run(engine, s, x):
    q, k, v, alpha, beta, initial = (x[name] for name in ("q", "k", "v", "alpha", "beta", "initial"))
    b, t, hk, dk = q.shape
    hv, dv = v.shape[-2:]
    heads = b * hv
    q, k = (a.repeat_interleave(hv // hk, dim=2).transpose(1, 2).reshape(heads, t, dk)
            for a in (q, k))
    values = v.transpose(1, 2).reshape(heads, t, dv)
    alpha, beta = (a.transpose(1, 2).reshape(heads, t) for a in (alpha, beta))
    initial = initial.reshape(heads, dv, dk)
    output = torch.empty((heads, t, dv), dtype=v.dtype)
    state = torch.empty_like(initial)
    rows_per_launch = max(1, 4096 // t)
    step = min(dv, rows_per_launch)
    for row in range(0, dv, step):
        rows = slice(row, row + step)
        count = min(step, dv - row)
        head_step = rows_per_launch // count
        for head in range(0, heads, head_step):
            group = slice(head, head + head_step)
            n = min(head_step, heads - head)
            args = (q[group].reshape(n * t, dk), k[group].reshape(n * t, dk),
                    values[group, :, rows].reshape(n * t, count, 1),
                    alpha[group].reshape(n * t, 1), beta[group].reshape(n * t, 1),
                    initial[group, rows].reshape(n * count, dk))
            result = torch.empty((n * t, count, 1), dtype=torch.float32)
            final = torch.empty((n * count, dk), dtype=torch.float32)
            engine.launch("gdn", (n, t, dk, count),
                          tuple(a.float().contiguous() for a in args), (result, final))
            output[group, :, rows] = result.reshape(n, t, count).to(v.dtype)
            state[group, rows] = final.reshape(n, count, dk)
    return {"o": output.view(b, hv, t, dv).transpose(1, 2).contiguous(),
            "state": state.view(b, hv, dv, dk)}


common.PROGRAMS["gdn"] = gdn
OPERATORS = {"gdn": run}
