"""Grouped NCHW convolution with device-side window extraction and FP32 accumulation."""

import math
import torch
import tilelang.language as T

from . import common


def conv2d(batch, ci, co, height, width, kh, kw, stride, pad, groups, dtype):
    in_group, out_group = ci // groups, co // groups
    # Whole channel tiles avoid offsetting a lane-distributed local C slice.
    bk = in_group if in_group <= 64 else math.gcd(in_group, 64)
    bm = out_group if out_group <= 64 else math.gcd(out_group, 64)
    ph = height + 2 * pad
    phase_width = (width + 2 * pad + stride - 1) // stride
    pw = phase_width * stride
    oh = (ph - kh) // stride + 1
    ow = (width + 2 * pad - kw) // stride + 1

    @T.prim_func
    def kernel(X: T.Tensor((1, batch * ci, height, width), dtype),
               W: T.Tensor((co, in_group * kh * kw), dtype),
               Padded: T.Tensor((1, batch * ci, ph, pw), dtype),
               Weights: T.Tensor((kh * kw * co, in_group), dtype),
               Y: T.Tensor((1, batch * co, oh, ow), dtype)):
        with T.Kernel(1, is_cpu=True):
            zeros = T.alloc_shared((bk, pw), dtype)
            T.ppl_fill(zeros, 0.0)
            for block in T.serial(batch * ci // bk):
                for iy in T.serial(ph):
                    T.ppl_copy(zeros, Padded[0, block * bk, iy, 0])

            # A stride phase occupies consecutive columns. Each window row
            # can then be read as one dense channel-by-output-width tile.
            if stride == 1:
                T.ppl_copy(X, Padded[0, 0, pad, pad])
            else:
                for ix in T.serial(width):
                    px = (ix + pad) % stride * phase_width + (ix + pad) // stride
                    T.ppl_copy(X[0, 0:batch * ci, 0:height, ix:ix + 1],
                               Padded[0, 0, pad, px])

            for tap in T.serial(kh * kw):
                for ic in T.serial(in_group):
                    offset = ic * kh * kw + tap
                    T.ppl_copy(W[0:co, offset:offset + 1], Weights[tap * co, ic])

            for group_batch in T.serial(batch * groups):
                for mb in T.serial(out_group // bm):
                    for oy in T.serial(oh):
                        a = T.alloc_shared((bm, bk), dtype)
                        x = T.alloc_shared((bk, ow), dtype)
                        acc = T.alloc_shared((bm, ow), "float32")
                        out = T.alloc_shared((bm, ow), dtype)
                        T.ppl_fill(acc, 0.0)
                        for ry in T.serial(kh):
                            for rx in T.serial(kw):
                                for kb in T.serial(in_group // bk):
                                    oc = group_batch % groups * out_group + mb * bm
                                    T.ppl_copy(Weights[(ry * kw + rx) * co + oc, kb * bk], a)
                                    T.ppl_copy(Padded[0, group_batch * in_group + kb * bk,
                                                      oy * stride + ry,
                                                      rx % stride * phase_width + rx // stride], x)
                                    T.ppl_gemm(a, x, acc, accumulate=True)
                        T.ppl_copy(acc, out)
                        T.ppl_copy(out, Y[0, group_batch * out_group + mb * bm, oy, 0])

    return kernel


def run(engine, s, x):
    b, ci, h, w = x["x"].shape
    co, in_group, kh, kw = x["w"].shape
    stride, pad, groups = s["stride"], s["pad"], s["groups"]
    ph = h + 2 * pad
    pw = common.round_tile(w + 2 * pad, stride)
    oh = (ph - kh) // stride + 1
    ow = (w + 2 * pad - kw) // stride + 1
    dtype = x["x"].dtype
    y = torch.empty((b, co, oh, ow), dtype=dtype)
    args = (b, ci, co, h, w, kh, kw, stride, pad, groups, common.TYPE_NAMES[dtype])
    engine.launch("conv2d", args,
                  (x["x"].reshape(1, b * ci, h, w), x["w"].reshape(co, -1)),
                  (y.view(1, b * co, oh, ow),),
                  workspace=(((1, b * ci, ph, pw), dtype), ((kh * kw * co, in_group), dtype)))
    return {"y": y}


common.PROGRAMS["conv2d"] = conv2d
OPERATORS = {"conv2d": run}
