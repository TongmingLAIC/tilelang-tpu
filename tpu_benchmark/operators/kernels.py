"""TileLang TPUKernel arithmetic building blocks."""
import tilelang.language as T


def matmul(batch, m, n, k, bm, bn, bk, dtype, result_dtype):
    storage = "local.matrix" if dtype == "float32" else "shared.dyn"

    @T.prim_func
    def kernel(A: T.Tensor((batch * m, k), dtype), B: T.Tensor((batch * k, n), dtype),
               Y: T.Tensor((batch * m, n), result_dtype)):
        with T.Kernel(n // bn, m // bm, batch, is_cpu=True) as (ni, mi, i):
            a = T.alloc_shared((bm, bk), dtype, scope=storage)
            b = T.alloc_shared((bk, bn), dtype, scope=storage)
            acc = T.alloc_shared((bm, bn), "float32", scope=storage)
            y = T.alloc_shared((bm, bn), result_dtype)
            T.ppl_copy(A[i * m + mi * bm, 0], a)
            T.ppl_copy(B[i * k, ni * bn], b)
            T.ppl_gemm(a, b, acc, accumulate=False)
            for part in T.serial(k // bk - 1):
                T.ppl_copy(A[i * m + mi * bm, (part + 1) * bk], a)
                T.ppl_copy(B[i * k + (part + 1) * bk, ni * bn], b)
                T.ppl_gemm(a, b, acc, accumulate=True)
            if result_dtype == "float32":
                T.ppl_copy(acc, Y[i * m + mi * bm, ni * bn])
            else:
                T.ppl_copy(acc, y)
                T.ppl_copy(y, Y[i * m + mi * bm, ni * bn])

    return kernel


def rmsnorm(rows, width, chunk, dtype, norm_width, epsilon, add_residual=False):
    @T.macro
    def compute(X, R, W, Y):
        with T.Kernel(rows, is_cpu=True) as (row,):
            raw = T.alloc_shared((1, chunk), dtype)
            x = T.alloc_shared((1, chunk), "float32")
            w = T.alloc_shared((1, chunk), "float32")
            square = T.alloc_shared((1, chunk), "float32")
            partial = T.alloc_shared((1, 1), "float32")
            total = T.alloc_shared((1, 1), "float32")
            inv = T.alloc_shared((1, 1), "float32")
            y = T.alloc_shared((1, chunk), dtype)
            T.ppl_fill(total, 0.0)
            for column in T.serial(width // chunk):
                T.ppl_copy(X[row, column * chunk], raw)
                T.ppl_copy(raw, x)
                if add_residual:
                    T.ppl_copy(R[row, column * chunk], raw)
                    T.ppl_copy(raw, w)
                    T.ppl_add(x, x, w)
                T.ppl_mul(square, x, x)
                T.ppl_reduce_sum(square, partial, dim=1)
                T.ppl_add(total, total, partial)
            T.ppl_mul_C(total, total, 1.0 / norm_width)
            T.ppl_add_C(total, total, epsilon)
            T.ppl_rsqrt(inv, total)
            for column in T.serial(width // chunk):
                T.ppl_copy(X[row, column * chunk], raw)
                T.ppl_copy(raw, x)
                if add_residual:
                    T.ppl_copy(R[row, column * chunk], raw)
                    T.ppl_copy(raw, w)
                    T.ppl_add(x, x, w)
                T.ppl_copy(W[0, column * chunk], raw)
                T.ppl_copy(raw, w)
                T.ppl_mul(x, x, inv)
                T.ppl_mul(x, x, w)
                T.ppl_copy(x, y)
                T.ppl_copy(y, Y[row, column * chunk])

    if add_residual:
        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), R: T.Tensor((rows, width), dtype),
                   W: T.Tensor((1, width), dtype), Y: T.Tensor((rows, width), dtype)):
            compute(X, R, W, Y)
    else:
        @T.prim_func
        def kernel(X: T.Tensor((rows, width), dtype), W: T.Tensor((1, width), dtype),
                   Y: T.Tensor((rows, width), dtype)):
            compute(X, X, W, Y)
    return kernel


def gather(rows, count, width, dtype):
    @T.prim_func
    def kernel(Table: T.Tensor((rows, width), dtype), Index: T.Tensor((count, 1), "uint32"),
               Out: T.Tensor((count, width), dtype)):
        with T.Kernel(1, is_cpu=True):
            T.ppl_gather(Out, Table, Index, rows)

    return kernel


def w4a16(m, n, k, bm, bn, group):
    @T.prim_func
    def kernel(A: T.Tensor((m, k), "float16"), B: T.Tensor((n, k // 8), "uint32"),
               Params: T.Tensor((n, k // group), "uint32"), Y: T.Tensor((m, n), "float16")):
        with T.Kernel(n // bn, m // bm, is_cpu=True) as (ni, mi):
            act = T.alloc_shared((bm, group), "float16")
            packed = T.alloc_shared((bn, group // 8), "uint32")
            quant = T.alloc_shared((bn, 1), "uint32")
            weight = T.alloc_shared((bn, group), "float16")
            acc = T.alloc_shared((bm, bn), "float32")
            out = T.alloc_shared((bm, bn), "float16")
            T.ppl_fill(acc, 0.0)
            for tile in T.serial(k // group):
                T.ppl_copy(A[mi * bm, tile * group], act)
                T.ppl_copy(B[ni * bn, tile * (group // 8)], packed)
                T.ppl_copy(Params[ni * bn, tile], quant)
                T.ppl_dq2(weight, packed, quant, group)
                T.ppl_gemm(act, weight, acc, transpose_B=True, accumulate=True)
            T.ppl_copy(acc, out)
            T.ppl_copy(out, Y[mi * bm, ni * bn])

    return kernel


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


def softmax(rows, width, chunk):
    @T.prim_func
    def kernel(X: T.Tensor((rows, width), "float32"), Y: T.Tensor((rows, width), "float32")):
        with T.Kernel(rows, is_cpu=True) as (row,):
            x = T.alloc_shared((1, chunk), "float32")
            maximum = T.alloc_shared((1, 1), "float32")
            total = T.alloc_shared((1, 1), "float32")
            partial = T.alloc_shared((1, 1), "float32")
            shifted = T.alloc_shared((1, chunk), "float32")
            out = T.alloc_shared((1, chunk), "float32")
            work_a = T.alloc_shared((1, chunk), "float32")
            work_b = T.alloc_shared((1, chunk), "float32")
            coeff = T.alloc_shared((64, 32), "float32")
            T.ppl_copy(X[row, 0], x)
            T.ppl_reduce_max(x, maximum, dim=1)
            if width == chunk:
                T.ppl_subtract(shifted, x, maximum)
                T.ppl_exp(shifted, work_a, work_b, coeff)
                T.ppl_reduce_sum(shifted, total, dim=1)
                T.ppl_div(out, shifted, total)
                T.ppl_copy(out, Y[row, 0])
            else:
                for j in T.serial(width // chunk - 1):
                    T.ppl_copy(X[row, (j + 1) * chunk], x)
                    T.ppl_reduce_max(x, partial, dim=1)
                    T.ppl_max(maximum, maximum, partial)
                T.ppl_fill(total, 0.0)
                for j in T.serial(width // chunk):
                    T.ppl_copy(X[row, j * chunk], x)
                    T.ppl_subtract(shifted, x, maximum)
                    T.ppl_exp(shifted, work_a, work_b, coeff)
                    T.ppl_reduce_sum(shifted, partial, dim=1)
                    T.ppl_add(total, total, partial)
                for j in T.serial(width // chunk):
                    T.ppl_copy(X[row, j * chunk], x)
                    T.ppl_subtract(shifted, x, maximum)
                    T.ppl_exp(shifted, work_a, work_b, coeff)
                    T.ppl_div(out, shifted, total)
                    T.ppl_copy(out, Y[row, j * chunk])

    return kernel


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
