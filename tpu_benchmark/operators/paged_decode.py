"""Grouped-query decode over the valid rows of a paged key-value cache."""
import torch

from .attention import attend
from .common import page_rows
from .gather import gather


def run(engine, s, x):
    lengths = x["lengths"].tolist()
    size = x["k"].shape[0] * s["P"]
    rows = torch.cat([page_rows(table, length, s["P"], x["k"].shape[0])
                      for table, length in zip(x["pages"], lengths, strict=True)])
    gathered = [gather(engine, x[key].reshape(size, -1), rows)
                .view(len(rows), s["Hkv"], s["D"]).split(lengths) for key in ("k", "v")]
    result = []
    for i in range(len(lengths)):
        k, v = (parts[i].transpose(0, 1) for parts in gathered)
        q = x["q"][i]
        out = attend(engine, q.reshape(s["Hkv"], -1, s["D"]), k, v, s["D"] ** -0.5)
        result.append(out.reshape(q.shape))
    return {"o": torch.stack(result)}


OPERATORS = {"paged_decode": run}
