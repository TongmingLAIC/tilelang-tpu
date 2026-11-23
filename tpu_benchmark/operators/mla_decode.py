"""Multi-head latent attention decode with compressed and rotary cache inputs."""
import torch

from .attention import attend
from .common import paged


def run(engine, s, x):
    result = []
    for i, count in enumerate(x["lengths"].tolist()):
        c, p = (paged(x[name], x["pages"][i], count) for name in ("c", "p"))
        query = torch.cat((x["qc"][i], x["qr"][i]), dim=-1)
        result.append(attend(engine, query, torch.cat((c, p), dim=-1), c,
                             s.get("scale", 192 ** -0.5)))
    return {"o": torch.stack(result)}


OPERATORS = {"mla_decode": run}
