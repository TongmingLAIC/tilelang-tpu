"""MSA-style sparse prefill.

For every query and KV group the host reserves one slot for the block containing the
query, then ranks other visible blocks by their maximum index score. Ties go to the
lower block ID. Output indices list the query block first. Attention uses only the
selected tokens among the ``Lk - Lq + i + 1`` visible positions. Queries are submitted
in rows of eight to bound host work.
"""
import torch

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
                block_scores = torch.stack([values.max() for values in score[i, :count].split(block)])
                # The last visible block contains the query and occupies one slot.
                earlier = topk(block_scores[:-1], s["K"] - 1)
                best = torch.cat((earlier.new_tensor([len(block_scores) - 1]), earlier))
                indices[i, g, :len(best)] = best.int()
                # Keep selected tokens in sequence order for attention.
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
