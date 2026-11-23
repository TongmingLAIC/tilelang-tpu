"""Conv2D via im2col plus one GEMM per channel group.

Input is NCHW, weights are OIHW, and groups are independent. ``F.unfold`` builds the
im2col columns on the host in FP32 and rounds them to the interface precision before
the GEMM, so the measured call includes the im2col and the final permute back to NCHW.
Output size follows ``(H + 2*pad - R) // stride + 1``.
"""
import torch
import torch.nn.functional as F

from .gemm import gemm


def run(engine, s, x):
    b, _, h, w = x["x"].shape
    oh = (h + 2 * s["pad"] - s["R"]) // s["stride"] + 1
    ow = (w + 2 * s["pad"] - s["S"]) // s["stride"] + 1
    cols = F.unfold(x["x"].float(), (s["R"], s["S"]), padding=s["pad"],
                    stride=s["stride"]).transpose(1, 2).to(x["x"].dtype)
    parts = []
    weights = x["w"].flatten(1)
    for left, right in zip(cols.chunk(s["groups"], dim=-1), weights.chunk(s["groups"]), strict=True):
        flat = left.reshape(b * oh * ow, -1)
        parts.append(gemm(engine, flat, right.T))
    output = torch.cat(parts, -1).reshape(b, oh, ow, s["Co"])
    return {"y": output.permute(0, 3, 1, 2).contiguous()}


OPERATORS = {"conv2d": run}
