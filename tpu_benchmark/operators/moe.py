"""Mixture of experts with host-side routing.

Routing runs on the host: the top-k experts per token come from a stable descending
sort of the logits, so equal scores keep ascending expert IDs. Tokens are grouped by
expert and by equal group size, each group runs the SwiGLU FFN of
:mod:`tpu_benchmark.operators.ffn`, and the expert outputs are combined in FP32 with
softmax-normalised routing weights. The measured call therefore includes routing,
grouping and the combine, not just the expert matmuls.
"""
import torch

from . import common
from .common import topk
from .ffn import ffn


def run(engine, s, x):
    logits = x["logits"]
    indices = topk(logits, s["K"])
    weights = logits.gather(1, indices).softmax(-1)
    experts = torch.zeros((*indices.shape, s["D"]), dtype=torch.float32)
    groups = {}
    for expert in indices.unique().tolist():
        tokens, order = torch.where(indices == expert)
        groups.setdefault(len(tokens), []).append((expert, tokens, order))
    for group in groups.values():
        for start in range(0, len(group), 16):
            ids, tokens, slots = zip(*group[start:start + 16], strict=True)
            ids = list(ids)
            gate, up, down = (x[name][ids] for name in ("wg", "wu", "wd"))
            tokens, slots = torch.stack(tokens), torch.stack(slots)
            experts[tokens, slots] = ffn(engine, x["x"][tokens], gate, up, down).float()
    result = torch.zeros_like(experts[:, 0])
    for j in range(s["K"]):
        result += weights[:, j, None] * experts[:, j]
    return {"y": result.to(x["x"].dtype)}


OPERATORS = {"moe": run}
