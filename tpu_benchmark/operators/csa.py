"""CSA-style sparse decode.

Three selection modes share one attention over a compressed cache. ``full`` scores
every candidate row, ``reindex`` scores a candidate subset, and ``reuse`` takes an
already-sorted ID vector and skips scoring entirely. Scores accumulate the positive
part of each index head's inner product, weighted per head, and ties resolve to the
lower row ID. Selected rows are concatenated with the local window before attention.
"""
import torch

from . import common
from .attention import attend
from .common import topk
from .gemm import gemm


def run(engine, s, x):
    if s["mode"] == "reuse":
        ids = x["ids"].long()
    else:
        candidates = x["ids"].long().sort().values
        scores = gemm(engine, x["qi"], x["ki"][candidates].T, torch.float32)
        weighted = (scores.clamp_min(0.0) * x["weight"][:, None]).sum(dim=0)
        ids = candidates[topk(weighted, s["K"])]
    if len(ids) != s["K"] or ids.unique().numel() != len(ids) or bool(((ids < 0) | (ids >= s["C"])).any()):
        raise ValueError("invalid compressed-cache selection")
    kv = torch.cat((x["cache"][ids], x["local"]))
    output = attend(engine, x["q"], kv, kv, s["D"] ** -0.5)
    return {"o": output, "indices": ids.int().contiguous()}


OPERATORS = {"csa_decode": run}
