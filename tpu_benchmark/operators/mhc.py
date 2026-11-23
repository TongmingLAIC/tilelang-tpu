"""mHC mixing of several wide residual streams.

One GEMM takes the concatenated ``[a | R]`` coefficients against ``S`` streams and
returns both outputs of the interface: the pre-mix ``a @ X`` and the stream update
``R @ X + b ⊗ u``. Coefficients are inputs; generating them is outside this operator.
"""
import torch

from .gemm import gemm


def run(engine, s, x):
    coeff = torch.cat((x["a"][:, None], x["r"]), dim=1)
    mixed = gemm(engine, coeff, x["x"].float())
    return {"z": mixed[:, 0].bfloat16().contiguous(),
            "y": (mixed[:, 1:] + x["b"][..., None] * x["u"][:, None]).bfloat16()}


OPERATORS = {"mhc": run}
