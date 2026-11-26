"""mHC mixing of several wide residual streams.

One GEMM takes the concatenated ``[a | R.T]`` coefficients against ``S`` streams and
returns both outputs of the interface: the pre-mix ``a @ X`` and the stream update
``R.T @ X + b ⊗ u``. As in DeepSeek's PyTorch reference, ``R`` is indexed by
source stream then destination stream. The operator takes the coefficients as inputs.
"""
import torch

from .gemm import gemm


def run(engine, s, x):
    coeff = torch.cat((x["a"][:, None], x["r"].transpose(-1, -2)), dim=1)
    mixed = gemm(engine, coeff, x["x"].float())
    return {"z": mixed[:, 0].bfloat16().contiguous(),
            "y": (mixed[:, 1:] + x["b"][..., None] * x["u"][:, None]).bfloat16()}


OPERATORS = {"mhc": run}
