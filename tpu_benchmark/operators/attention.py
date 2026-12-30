"""Shared dot-product attention and TileLang softmax."""
import torch
import torch.nn.functional as F
import tilelang.language as T

from . import common
from .common import round_tile
from .gemm import gemm


@T.macro
def fp16_value_product(probabilities, values, product, rows, length, depth):
    # Keep the original FP16 values in the main product. Compute the weight
    # rounding error in FP32, then use BF16's wider exponent range for the
    # correction. Tiny probabilities can still contribute a finite FP16 sum.
    # Both products accumulate into the same FP32 tile.
    weights = T.alloc_shared((rows, length), "float16")
    residual = T.alloc_shared((rows, length), "float32")
    correction = T.alloc_shared((rows, length), "bfloat16")
    wide_values = T.alloc_shared((length, depth), "bfloat16")
    T.ppl_copy(probabilities, weights)
    T.ppl_gemm(weights, values, product, accumulate=False)
    T.ppl_copy(weights, residual)
    T.ppl_subtract(residual, probabilities, residual)
    T.ppl_copy(residual, correction)
    T.ppl_copy(values, wide_values)
    T.ppl_gemm(correction, wide_values, product, accumulate=True)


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


def probabilities(engine, scores):
    """Stable softmax over the last axis, computed on the device."""
    shape = scores.shape
    width = shape[-1]
    scores = scores.reshape(-1, width)
    rows = len(scores)
    chunk = min(512, round_tile(width, 32))
    padded = round_tile(width, chunk)
    if padded != width:
        scores = F.pad(scores, (0, padded - width), value=-1e9)
    result = torch.empty_like(scores, memory_format=torch.contiguous_format)
    row_step = max(1, 1024 // (padded // chunk))
    for start in range(0, rows, row_step):
        stop = min(rows, start + row_step)
        engine.launch("softmax", (stop - start, padded, chunk), (scores[start:stop].contiguous(),),
                      (result[start:stop],))
    return result[:, :width].reshape(shape).contiguous()


def attend(engine, q, k, v, scale, valid=None):
    """Scale-dot-product attention with an optional validity mask."""
    scores = gemm(engine, q, k.transpose(-1, -2), torch.float32) * scale
    if valid is not None:
        scores.masked_fill_(~valid, -1e9)
    p = probabilities(engine, scores)
    return gemm(engine, p, v.float(), torch.float32).to(q.dtype)


common.PROGRAMS["softmax"] = softmax
