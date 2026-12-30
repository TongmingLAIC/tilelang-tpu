"""Public input construction and independent CPU references for the contracts."""
from hashlib import sha256

import numpy as np
import torch
from torch.nn import functional as F

PRECISIONS = {
    "fp16": torch.float16,
    "bf16": torch.bfloat16,
    "fp32": torch.float32,
    "fp16_w4": torch.float16,
    "bf16_state_fp32": torch.bfloat16,
}


def fixtures(family, case, version, seed):
    identity = f"{version}/{case['id']}/{seed}".encode()
    rng = np.random.Generator(
        np.random.PCG64(int.from_bytes(sha256(identity).digest()[:8], "little")))
    s = case["shape"]
    dtype = PRECISIONS[case["precision"]]

    def rand(*shape, fan_in=1, storage=dtype):
        flat = torch.empty(shape, dtype=storage).view(-1)
        for start in range(0, len(flat), 1 << 20):
            block = flat[start:start + (1 << 20)]
            sample = rng.standard_normal(len(block))
            np.clip(sample, -3, 3, out=sample)
            sample *= 0.25 / fan_in**0.5
            block.copy_(torch.from_numpy(sample))
        return flat.view(shape)

    def uniform(shape, low, high, storage=torch.float32):
        return torch.from_numpy(rng.uniform(low, high, shape)).to(storage)

    def ffn(prefix, d, i):
        return {
            "wg": rand(*prefix, d, i, fan_in=d),
            "wu": rand(*prefix, d, i, fan_in=d),
            "wd": rand(*prefix, i, d, fan_in=i)
        }

    if family == "gemm":
        m, n, k = (s[key] for key in ("M", "N", "K"))
        return {"a": rand(m, k), "b": rand(k, n, fan_in=k)}
    if family in {"rmsnorm", "add_rmsnorm"}:
        x = {"x": rand(s["M"], s["D"]), "w": uniform((s["D"],), 0.75, 1.25, dtype)}
        if family == "add_rmsnorm":
            x["residual"] = rand(s["M"], s["D"])
        return x
    if family == "row_gather":
        rows, count, width = (s[key] for key in ("R", "M", "D"))
        if s["locality"] == "ordered":
            indices = np.arange(count) % rows
        elif s["locality"] == "hot":
            indices = rng.integers(min(64, rows), size=count)
        else:
            indices = rng.integers(rows, size=count)
        return {"table": rand(rows, width), "indices": torch.as_tensor(indices, dtype=torch.int32)}
    if family == "ffn":
        return {"x": rand(s["T"], s["D"]), **ffn((), s["D"], s["I"])}
    if family in {"gqa_prefill", "msa_prefill"}:
        lq, lk, hq, hkv, d = (s[key] for key in ("Lq", "Lk", "Hq", "Hkv", "D"))
        x = {"q": rand(hq, lq, d), "k": rand(hkv, lk, d), "v": rand(hkv, lk, d)}
        if family == "msa_prefill":
            x["qi"], x["ki"] = rand(lq, hkv, s["Di"]), rand(lk, s["Di"])
        return x
    if family in {"paged_decode", "mla_decode"}:
        p = s["P"]
        lengths = s["lengths"]
        page_counts = [(n + p - 1) // p for n in lengths]
        pages = torch.full((len(lengths), max(page_counts)), -1, dtype=torch.int32)
        active = sum(page_counts)
        total = s.get("pool_pages", active)
        order = np.arange(total) if s["locality"] == "ordered" else rng.permutation(total)
        begin = 0
        for i, count in enumerate(page_counts):
            pages[i, :count] = torch.from_numpy(order[begin:begin + count])
            begin += count
        x = {"pages": pages, "lengths": torch.tensor(lengths, dtype=torch.int32)}
        if family == "paged_decode":
            x.update(
                q=rand(len(lengths), s["Hq"], s["D"]),
                k=rand(total, p, s["Hkv"], s["D"]),
                v=rand(total, p, s["Hkv"], s["D"]))
        else:
            x.update(
                qc=rand(len(lengths), s["H"], s["R"]),
                qr=rand(len(lengths), s["H"], s["Dr"]),
                c=rand(total, p, s["R"]),
                p=rand(total, p, s["Dr"]))
        for i, length in enumerate(lengths):
            end = length % p
            if end:
                keys = ("k", "v") if family == "paged_decode" else ("c", "p")
                for key in keys:
                    x[key][pages[i, page_counts[i] - 1], end:] = 0.75
        return x
    if family == "gdn":
        b, t, hk, hv, dk, dv = (s[key] for key in ("B", "T", "Hk", "Hv", "Dk", "Dv"))
        q = F.normalize(rand(b, t, hk, dk, storage=torch.float64), dim=-1).to(dtype)
        k = F.normalize(rand(b, t, hk, dk, storage=torch.float64), dim=-1).to(dtype)
        return {
            "q": q,
            "k": k,
            "v": rand(b, t, hv, dv),
            "alpha": torch.exp(-uniform((b, t, hv), 0, .15)),
            "beta": uniform((b, t, hv), 0, 1),
            "initial": uniform((b, hv, dv, dk), -.01, .01)
        }
    if family == "moe":
        t, d, i, e, k = (s[key] for key in ("T", "D", "I", "E", "K"))
        x = rand(t, d)
        logits = uniform((t, e), -2, -1.5)
        for token in range(t):
            start = 0 if s["routing"] == "hot" and token % 8 != 7 else token * k
            valid = (torch.arange(k) + start) % e
            logits[token, valid] = uniform((k,), 2, 2.5)
        return {"x": x, "logits": logits, **ffn((e,), d, i)}
    if family == "w4a16":
        m, n, k, g = (s[key] for key in ("M", "N", "K", "G"))
        q = torch.from_numpy(rng.integers(0, 16, (n, (k + 1) // 2, 2), dtype=np.uint8))
        shape = (n, (k + g - 1) // g)
        return {
            "a": rand(m, k),
            "packed": q[:, :, 0] + 16 * q[:, :, 1],
            "scale": uniform(shape, .01, .04, torch.float16),
            "zero": torch.from_numpy(rng.integers(4, 12, shape, dtype=np.uint8))
        }
    if family == "conv2d":
        b, ci, co, h, w, r, c, groups = (
            s[key] for key in ("B", "Ci", "Co", "H", "W", "R", "S", "groups"))
        return {
            "x": rand(b, ci, h, w),
            "w": rand(co, ci // groups, r, c, fan_in=ci // groups * r * c)
        }
    if family == "csa_decode":
        h, d, hi, di, c, k, w = (s[key] for key in ("H", "D", "Hi", "Di", "C", "K", "W"))
        x = {"q": rand(h, d), "cache": rand(c, d), "local": rand(w, d)}
        if s["mode"] == "reuse":
            if s["locality"] == "clustered":
                ids = np.arange(k) + rng.integers(c - k + 1)
            else:
                ids = np.sort(rng.choice(c, k, replace=False))
        else:
            ids = np.arange(c) if s["mode"] == "full" else rng.choice(c, s["A"], replace=False)
            x.update(qi=rand(hi, di), ki=rand(c, di), weight=uniform((hi,), 0.5, 1.5))
        x["ids"] = torch.as_tensor(ids, dtype=torch.int32)
        x["sink"] = uniform((h,), -0.5, 0.5)
        return x
    if family == "mhc":
        t, d, count = (s[key] for key in ("T", "D", "S"))
        eps = 1e-6
        a = uniform((t, count), -1, 1).sigmoid() + eps
        r = uniform((t, count, count), -1, 1).softmax(dim=-1) + eps
        # DeepSeek's Sinkhorn normalization, performed before timing.
        r = r / (r.sum(dim=-2, keepdim=True) + eps)
        for _ in range(19):
            r = r / (r.sum(dim=-1, keepdim=True) + eps)
            r = r / (r.sum(dim=-2, keepdim=True) + eps)
        return {
            "x": rand(t, count, d),
            "u": rand(t, d),
            "a": a,
            "r": r,
            "b": 2 * uniform((t, count), -1, 1).sigmoid()
        }
    raise ValueError(family)


def _ffn(x, gate, up, down):
    dtype = x.dtype
    g = (x.double() @ gate.double()).to(dtype).double()
    u = (x.double() @ up.double()).to(dtype).double()
    h = (F.silu(g) * u).to(dtype)
    return (h.double() @ down.double()).to(dtype)


def _attention(q, k, v, scale, mask=None):
    score = q.double() @ k.double().T * scale
    if mask is not None:
        score = score.masked_fill(~mask, -torch.inf)
    return (score.softmax(-1) @ v.double()).to(q.dtype)


def _gather_pages(x, pool, i, length):
    p = x[pool].shape[1]
    return torch.stack([x[pool][int(x["pages"][i, j // p]), j % p] for j in range(length)])


def reference(family, s, x):
    if family == "gemm":
        return {"y": (x["a"].double() @ x["b"].double()).to(x["a"].dtype)}
    if family == "rmsnorm":
        a = x["x"].double()
        denominator = (a.square().mean(-1, keepdim=True) + s.get("epsilon", 1e-6)).sqrt()
        return {"y": (a * x["w"].double() / denominator).to(x["x"].dtype)}
    if family == "add_rmsnorm":
        residual = x["x"].float() + x["residual"].float()
        normalized = F.rms_norm(residual, (s["D"],), x["w"].float(), s.get("epsilon", 1e-6))
        dtype = x["x"].dtype
        return {"y": normalized.to(dtype), "residual_out": residual.to(dtype)}
    if family == "row_gather":
        return {"y": torch.stack([x["table"][row] for row in x["indices"].tolist()])}
    if family == "ffn":
        return {"y": _ffn(x["x"], x["wg"], x["wu"], x["wd"])}
    if family == "gqa_prefill":
        groups = s["Hq"] // s["Hkv"]
        mask = torch.ones((s["Lq"], s["Lk"]), dtype=torch.bool)
        if s["mask"] == "causal_suffix":
            mask = mask.tril(s["Lk"] - s["Lq"])
        return {
            "o":
                torch.stack([
                    _attention(q, x["k"][h // groups], x["v"][h // groups], s["D"]**-0.5, mask)
                    for h, q in enumerate(x["q"])
                ])
        }
    if family in {"paged_decode", "mla_decode"}:
        out = []
        for i, length in enumerate(x["lengths"].tolist()):
            if family == "paged_decode":
                k, v = (_gather_pages(x, field, i, length) for field in ("k", "v"))
                group = s["Hq"] // s["Hkv"]
                out.append(
                    torch.stack([
                        _attention(q, k[:, h // group], v[:, h // group], s["D"]**-0.5)
                        for h, q in enumerate(x["q"][i])
                    ]))
            else:
                c, p = (_gather_pages(x, field, i, length) for field in ("c", "p"))
                scores = x["qc"][i].double() @ c.double().T + x["qr"][i].double() @ p.double().T
                out.append(
                    ((scores * s.get("scale", 192**-0.5)).softmax(-1) @ c.double()).to(c.dtype))
        return {"o": torch.stack(out)}
    if family == "gdn":
        groups = s["Hv"] // s["Hk"]
        q, k = (x[key].repeat_interleave(groups, dim=2).float() for key in ("q", "k"))
        state = x["initial"].clone()
        out = []
        for t in range(s["T"]):
            state = state * x["alpha"][:, t, :, None, None]
            prediction = torch.einsum("bhdk,bhk->bhd", state, k[:, t])
            delta = (x["v"][:, t].float() - prediction) * x["beta"][:, t, :, None]
            state = state + delta.unsqueeze(-1) * k[:, t, :, None, :]
            out.append(torch.einsum("bhdk,bhk->bhd", state, q[:, t]))
        return {"o": torch.stack(out, dim=1).to(x["v"].dtype), "state": state}
    if family == "moe":
        groups = {}
        logits = x["logits"].tolist()
        routed = [sorted(range(s["E"]), key=lambda j: (-row[j], j))[:s["K"]] for row in logits]
        for token, experts in enumerate(routed):
            for slot, expert in enumerate(experts):
                groups.setdefault(expert, []).append((token, slot))
        values = torch.empty((s["T"], s["K"], s["D"]), dtype=torch.float64)
        for expert, assignments in groups.items():
            tokens, slots = zip(*assignments, strict=True)
            values[tokens,
                   slots] = _ffn(x["x"][list(tokens)],
                                 *(x[name][expert] for name in ("wg", "wu", "wd"))).double()
        weights = x["logits"].double().gather(1, torch.tensor(routed)).softmax(-1)
        return {"y": (values * weights.unsqueeze(-1)).sum(1).to(x["x"].dtype)}
    if family == "w4a16":
        decoded = []
        for pos in range(s["K"]):
            byte = x["packed"][:, pos // 2].to(torch.int32)
            q = byte % 16 if pos % 2 == 0 else byte // 16
            group = pos // s["G"]
            row = (q.double() - x["zero"][:, group].double()) * x["scale"][:, group].double()
            decoded.append(row.half())
        return {"y": (x["a"].double() @ torch.stack(decoded).double()).half()}
    if family == "conv2d":
        return {
            "y":
                F.conv2d(
                    x["x"].double(),
                    x["w"].double(),
                    stride=s["stride"],
                    padding=s["pad"],
                    groups=s["groups"]).to(x["x"].dtype)
        }
    if family == "csa_decode":
        ids = x["ids"].tolist()
        if s["mode"] != "reuse":
            score = (x["ki"].double() @ x["qi"].double().T).clamp_min(0) @ x["weight"].double()
            picked = sorted(ids, key=lambda i: (-float(score[i]), i))[:s["K"]]
            ids = sorted(picked)
        kv = torch.cat((x["local"], x["cache"][ids])).double()
        scores = (x["q"].double() @ kv.T) * s["D"]**-0.5
        log_denominator = torch.logaddexp(
            scores.logsumexp(-1, keepdim=True), x["sink"].double()[:, None])
        return {
            "o": ((scores - log_denominator).exp() @ kv).to(x["q"].dtype),
            "indices": torch.tensor(ids, dtype=torch.int32)
        }
    if family == "msa_prefill":
        lq, lk, hkv, block, limit = (s[key] for key in ("Lq", "Lk", "Hkv", "S", "K"))
        indices = torch.full((lq, hkv, limit), -1, dtype=torch.int32)
        o = torch.empty_like(x["q"])
        group = s["Hq"] // hkv
        for i in range(lq):
            length = lk - lq + i + 1
            for g in range(hkv):
                scores = x["ki"][:length].double() @ x["qi"][i, g].double()
                maxima = [
                    float(scores[j:min(j + block, length)].max()) for j in range(0, length, block)
                ]
                local = (length - 1) // block
                earlier = sorted(range(local), key=lambda j: (-maxima[j], j))
                order = sorted([local, *earlier[:limit - 1]])
                indices[i, g, :len(order)] = torch.tensor(order, dtype=torch.int32)
                keep = [j for j in range(length) if j // block in order]
                hs = slice(g * group, (g + 1) * group)
                o[hs, i] = _attention(x["q"][hs, i], x["k"][g, keep], x["v"][g, keep], s["D"]**-0.5)
        return {"o": o, "indices": indices}
    if family == "mhc":
        src, a, r, b, u = (x[key].float() for key in ("x", "a", "r", "b", "u"))
        pre = (a[..., None] * src).sum(dim=1)
        streams = torch.einsum("tio,tid->tod", r, src)
        return {"z": pre.bfloat16(), "y": (streams + b[..., None] * u[:, None]).bfloat16()}
    raise ValueError(family)
