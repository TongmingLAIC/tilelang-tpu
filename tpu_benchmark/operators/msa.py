"""MSA-style sparse prefill.

For every query and KV group the host takes the maximum index-score of each visible
block, keeps the top-k blocks by score with ties going to the lower block ID, and then
runs attention over the selected tokens only. Block selection is restricted to the
``Lk - Lq + i + 1`` visible tokens, so a change to a future token cannot alter an
earlier query's output. Queries are submitted in rows of eight to bound host work.
"""
import torch

from . import common
from .attention import attend
from .common import topk
from .gemm import gemm


def run(engine, s, x):
    q, k, v = (x[name] for name in ("q", "k", "v"))
    lq, lk, block = s["Lq"], s["Lk"], s["S"]
    hq, hkv, dk = s["Hq"], s["Hkv"], s["D"]
    group = hq // hkv
    out = torch.empty_like(q)
    indices = torch.full((lq, hkv, s["K"]), -1, dtype=torch.int32)
    for g in range(hkv):
        score = gemm(engine, x["qi"][:, g], x["ki"].T, torch.float32)
        heads = slice(g * group, (g + 1) * group)
        for start in range(0, lq, 8):
            end = min(lq, start + 8)
            selections = []
            for i in range(start, end):
                count = lk - lq + i + 1
                blocks = score[i, :count].split(block)
                best = topk(torch.stack([values.max() for values in blocks]), s["K"])
                indices[i, g, :len(best)] = best.int()
                # Preserve token order in the independent reference.
                tokens = torch.cat([torch.arange(j * block, min((j + 1) * block, count))
                                    for j in best.sort().values.tolist()])
                selections.append(tokens)
            token_rows = torch.nn.utils.rnn.pad_sequence(selections, batch_first=True, padding_value=-1)
            valid = token_rows[:, None, :] >= 0
            tok = token_rows.clamp_min(0)
            a = attend(engine, q[heads, start:end].transpose(0, 1), k[g, tok], v[g, tok],
                       dk ** -0.5, valid)
            out[heads, start:end] = a.transpose(0, 1)
    return {"o": out, "indices": indices}


OPERATORS = {"msa_prefill": run}
