"""CSA-style sparse decode.

Three selection modes share one attention over a compressed cache. ``full`` scores
every candidate row, ``reindex`` scores a candidate subset, and ``reuse`` takes
the supplied IDs in position order. Index scores sum the weighted ReLU of each
head's dot product.
Ties resolve to the lower row ID. The attention sink participates in the softmax
denominator without adding a value vector.
"""
import torch

from .attention import probabilities
from .common import topk
from .gemm import gemm


def run(engine, s, x):
    mode = s["mode"]
    ids = x["ids"].long()
    count = {"full": s["C"], "reindex": s["A"], "reuse": s["K"]}[mode]
    if mode != "reuse":
        ids = ids.sort().values
    if (ids.shape != (count,) or count < s["K"] or
            bool(((ids < 0) | (ids >= s["C"])).any()) or bool((ids[1:] <= ids[:-1]).any())):
        raise ValueError("expected distinct valid compressed-cache row IDs")
    if mode != "reuse":
        scores = gemm(engine, x["qi"], x["ki"][ids].T, torch.float32)
        weighted = (scores.clamp_min(0.0) * x["weight"][:, None]).sum(dim=0)
        ids = ids[topk(weighted, s["K"])].sort().values
    kv = torch.cat((x["local"], x["cache"][ids]))
    logits = gemm(engine, x["q"], kv.T, torch.float32) * s["D"] ** -0.5
    weights = probabilities(engine, torch.cat((logits, x["sink"][:, None]), dim=-1))
    output = gemm(engine, weights[:, :-1], kv.float(), torch.float32).to(x["q"].dtype)
    return {"o": output, "indices": ids.int().contiguous()}


OPERATORS = {"csa_decode": run}
