"""Grouped-query attention prefill with an optional suffix-causal mask."""
import torch

from .attention import attend


def run(engine, s, x):
    q, k, v = (x[name] for name in ("q", "k", "v"))
    mask = None
    group = s["Hq"] // s["Hkv"]
    if s["mask"] == "causal_suffix":
        mask = torch.arange(s["Lk"])[None, :] <= torch.arange(s["Lq"])[:, None] + s["Lk"] - s["Lq"]
        mask = mask.repeat(group, 1)
    out = attend(engine, q.reshape(len(k), -1, s["D"]), k, v, s["D"] ** -0.5, mask)
    return {"o": out.reshape(q.shape)}


OPERATORS = {"gqa_prefill": run}
