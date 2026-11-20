"""TileLang device arithmetic with explicit host stages for the baseline."""
import hashlib

import torch
import torch.nn.functional as F

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
TYPE_NAMES = {value: key for key, value in DTYPES.items()}
TARGET = "tpu -mcpu=bm1690e -tpu-programming-model={model}"
MATMUL_K_TILES_PER_LAUNCH = 4096

HOST_STAGES = {
    "gemm": "pack and crop nondivisible matrix tails",
    "rmsnorm": "pack and crop width tails",
    "ffn": "orchestrate three GEMMs and SwiGLU, with tail packing",
    "add_rmsnorm": "pack and crop width tails",
    "row_gather": "validate row indices",
    "gqa_prefill": "pack shared-KV head groups and apply the causal mask",
    "paged_decode": "validate page table, build physical row indices and pack head groups",
    "gdn": "pack independent states and map shared key heads, including storage conversion",
    "moe": "stable routing, gather token groups and combine weighted outputs",
    "w4a16": "repack four-bit codes to U32 and encode FP16 metadata; RV dequantizes on device",
    "conv2d": "im2col and group layout",
    "mla_decode": "read latent pages, concatenate rotary inputs and submit per head",
    "csa_decode": "index-score reduction, stable selection and gather",
    "msa_prefill": "causal block maxima, stable selection and gather",
    "mhc": "form per-token coefficient matrices and submit each tile",
}


def _round_tile(size, tile):
    return (size + tile - 1) // tile * tile


def _pad(tensor, rows, cols):
    height, width = tensor.shape[-2:]
    if (height, width) == (rows, cols):
        return tensor.contiguous()
    return F.pad(tensor, (0, cols - width, 0, rows - height)).contiguous()


class Engine:
    """Own all compiled primfuncs used by one process and runtime."""

    def __init__(self, runtime, model="tpukernel", sources=None, dispatch=None, schedule="default"):
        import tilelang
        from . import kernels

        self.tilelang = tilelang
        self.kernels = kernels
        self.runtime = runtime
        self.target = TARGET.format(model=model)
        self.compiled = {}
        self.sources = sources
        self.dispatches = 0
        self.dispatch = dispatch
        self.schedule = schedule

    def launch(self, method, arguments, inputs, outputs):
        if self.runtime == "cmodel" and self.dispatches >= 384:
            raise RuntimeError("CModel module registration budget exhausted")
        key = (method, arguments)
        if self.dispatch is not None:
            if self.dispatches:
                raise RuntimeError("a resident workload must issue exactly one kernel")
            self.dispatch(method, arguments, inputs, outputs)
            self.dispatches += 1
            return
        if key not in self.compiled:
            symbol = "baseline_" + method + "_" + hashlib.sha256(repr(key).encode()).hexdigest()[:12]
            program = getattr(self.kernels, method)(*arguments).with_attr("global_symbol", symbol)
            count = len(outputs)
            indices = -1 if count == 1 else list(range(-count, 0))
            kernel = self.tilelang.compile(
                program, out_idx=indices, target=self.target, runtime_mode=self.runtime
            )
            if self.sources is not None:
                digest = hashlib.sha256(kernel.artifact.kernel_source.encode()).hexdigest()
                if self.sources.get(repr(key)) != digest:
                    raise RuntimeError(f"device source did not match CModel: {key!r}")
            self.compiled[key] = kernel
        if self.runtime == "cmodel":
            for output in outputs:
                output.fill_(float("nan"))
        self.compiled[key](*inputs, *outputs)
        self.dispatches += 1

    def source_hashes(self):
        return {
            repr(key): hashlib.sha256(kernel.artifact.kernel_source.encode()).hexdigest()
            for key, kernel in self.compiled.items()
        }

    def gemm(self, x, w, dtype=None):
        matrix = x.ndim == 2
        x, w = (x[None], w[None]) if matrix else (x, w)
        batch, m, k = x.shape
        n = w.shape[-1]
        out_dtype = dtype or x.dtype
        bm, bn, bk = matmul_tiles(k, x.dtype, self.schedule)
        kp = _round_tile(k, bk)
        tiles = MATMUL_K_TILES_PER_LAUNCH // (kp // bk)
        nstep = min(_round_tile(n, bn) // bn, tiles)
        mstep = min(_round_tile(m, bm) // bm, tiles // nstep)
        bstep = tiles // (nstep * mstep)
        if batch <= bstep and m <= mstep * bm and n <= nstep * bn:
            result = self._gemm_tile(x, w, out_dtype, bm, bn, bk)
        else:
            result = torch.empty((batch, m, n), dtype=out_dtype)
            for i in range(0, batch, bstep):
                for row in range(0, m, mstep * bm):
                    for col in range(0, n, nstep * bn):
                        b = slice(i, i + bstep)
                        a = slice(row, row + mstep * bm)
                        c = slice(col, col + nstep * bn)
                        result[b, a, c] = self._gemm_tile(x[b, a], w[b, :, c], out_dtype, bm, bn, bk)
        return result[0] if matrix else result

    def _gemm_tile(self, x, w, dtype, bm, bn, bk):
        batch, m, k = x.shape
        n = w.shape[-1]
        mp, np, kp = (_round_tile(size, tile) for size, tile in ((m, bm), (n, bn), (k, bk)))
        result = torch.empty((batch, mp, np), dtype=dtype)
        args = (batch, mp, np, kp, bm, bn, bk, TYPE_NAMES[x.dtype], TYPE_NAMES[dtype])
        self.launch("matmul", args,
                    (_pad(x, mp, kp).view(batch * mp, kp), _pad(w, kp, np).view(batch * kp, np)),
                    (result.view(batch * mp, np),))
        return result[:, :m, :n].contiguous()

    def norm(self, x, w, epsilon, residual=None):
        rows, width = x.shape
        chunk = min(256, _round_tile(width, 16))
        padded = _round_tile(width, chunk)
        row_step = max(1, 2048 // (padded // chunk))
        out = torch.empty((rows, padded), dtype=x.dtype)
        weight = _pad(w.reshape(1, -1), 1, padded)
        for start in range(0, rows, row_step):
            stop = min(rows, start + row_step)
            count = stop - start
            inputs = [_pad(x[start:stop], count, padded)]
            if residual is not None:
                inputs.append(_pad(residual[start:stop], count, padded))
            args = (count, padded, chunk, TYPE_NAMES[x.dtype], width, epsilon, residual is not None)
            self.launch("rmsnorm", args, (*inputs, weight), (out[start:stop],))
        return out[:, :width].contiguous()

    def gather(self, table, indices):
        rows, width = table.shape
        if bool(((indices < 0) | (indices >= rows)).any()):
            raise ValueError("gather index lies outside the row table")
        out = torch.empty((indices.numel(), width), dtype=table.dtype)
        self.launch("gather", (rows, indices.numel(), width, TYPE_NAMES[table.dtype]),
                    (table.contiguous(), indices.reshape(-1, 1).to(torch.uint32)), (out,))
        return out

    def quantized_projection(self, a, packed, zero, scale, group):
        m, k = a.shape
        n = packed.shape[0]
        bm, bn = 32, 32
        mp, np, kp = (_round_tile(size, tile) for size, tile in ((m, bm), (n, bn), (k, group)))
        codes = _pad(packed, np, kp // 2).view(torch.uint32)
        offsets = _pad(zero.half(), np, kp // group)
        scales = _pad(scale, np, kp // group)
        # Adjacent binary16 halves are offset then scale on the little-endian ABI.
        metadata = torch.stack((offsets, scales), dim=-1).view(torch.uint32).squeeze(-1)
        activation = _pad(a, mp, kp)
        out = torch.empty((mp, np), dtype=a.dtype)
        # Each group expands to several RV vector operations before MM2.
        nstep = max(1, (2048 // ((kp // group) * (mp // bm)))) * bn
        for start in range(0, np, nstep):
            stop = min(np, start + nstep)
            block = torch.empty((mp, stop - start), dtype=a.dtype)
            self.launch("w4a16", (mp, stop - start, kp, bm, bn, group),
                        (activation, codes[start:stop], metadata[start:stop]), (block,))
            out[:, start:stop] = block
        return out[:m, :n].contiguous()

    def ffn(self, x, gate, up, down):
        g, u = self.gemm(x, gate), self.gemm(x, up)
        shape = g.shape
        width = shape[-1]
        g, u = g.reshape(-1, width), u.reshape(-1, width)
        rows = len(g)
        chunk = min(128, _round_tile(width, 16))
        padded = _round_tile(width, chunk)
        result = torch.empty((rows, padded), dtype=x.dtype)
        row_step = max(1, 1024 // (padded // chunk))
        for start in range(0, rows, row_step):
            stop = min(rows, start + row_step)
            count = stop - start
            self.launch("swiglu", (count, padded, chunk, TYPE_NAMES[x.dtype]),
                        (_pad(g[start:stop], count, padded), _pad(u[start:stop], count, padded)),
                        (result[start:stop],))
        return self.gemm(result[:, :width].reshape(shape).contiguous(), down)

    def probabilities(self, scores):
        shape = scores.shape
        width = shape[-1]
        scores = scores.reshape(-1, width)
        rows = len(scores)
        chunk = min(512, _round_tile(width, 32))
        padded = _round_tile(width, chunk)
        if padded != width:
            scores = F.pad(scores, (0, padded - width), value=-1e9)
        result = torch.empty_like(scores, memory_format=torch.contiguous_format)
        row_step = max(1, 1024 // (padded // chunk))
        for start in range(0, rows, row_step):
            stop = min(rows, start + row_step)
            self.launch("softmax", (stop - start, padded, chunk), (scores[start:stop].contiguous(),),
                        (result[start:stop],))
        return result[:, :width].reshape(shape).contiguous()

    def attention(self, q, k, v, scale, valid=None):
        scores = self.gemm(q, k.transpose(-1, -2), torch.float32) * scale
        if valid is not None:
            scores.masked_fill_(~valid, -1e9)
        p = self.probabilities(scores)
        return self.gemm(p, v.float(), torch.float32).to(q.dtype)


def matmul_tiles(k, dtype, schedule):
    if dtype == torch.float32:
        return 32, 32, 32 if k <= 32 else 64
    if k <= 64:
        return 32, 32, 32 if k <= 32 else 64
    return 32, 64, 256 if schedule == "wide_k" else 128


def _topk(scores, k):
    # Stable descending order preserves ascending IDs at ties.
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]


def _page_rows(table, length, page_size, page_count):
    needed = (length + page_size - 1) // page_size
    ids = table[:needed].long()
    if ids.numel() != needed or bool(((ids < 0) | (ids >= page_count)).any()):
        raise ValueError("valid token maps to an invalid page")
    return (ids[:, None] * page_size + torch.arange(page_size)).flatten()[:length]


def _paged(pool, table, length):
    page_size = pool.size(1)
    rows = _page_rows(table, length, page_size, len(pool))
    flat = pool.reshape(len(pool) * page_size, -1)
    return flat[rows].reshape(length, *pool.shape[2:])


def run_operator(engine, family, s, x):
    if family == "gemm":
        return {"y": engine.gemm(x["a"], x["b"])}
    if family in {"rmsnorm", "add_rmsnorm"}:
        return {"y": engine.norm(x["x"], x["w"], s.get("epsilon", 1e-6), x.get("residual"))}
    if family == "row_gather":
        return {"y": engine.gather(x["table"], x["indices"])}
    if family == "ffn":
        return {"y": engine.ffn(x["x"], x["wg"], x["wu"], x["wd"])}
    if family == "gqa_prefill":
        q, k, v = (x[name] for name in ("q", "k", "v"))
        mask = None
        group = s["Hq"] // s["Hkv"]
        if s["mask"] == "causal_suffix":
            mask = torch.arange(s["Lk"])[None, :] <= torch.arange(s["Lq"])[:, None] + s["Lk"] - s["Lq"]
            mask = mask.repeat(group, 1)
        out = engine.attention(q.reshape(len(k), -1, s["D"]), k, v, s["D"] ** -0.5, mask)
        return {"o": out.reshape(q.shape)}
    if family in {"paged_decode", "mla_decode"}:
        lengths = x["lengths"].tolist()
        gathered = None
        if family == "paged_decode":
            keys = ("k", "v")
            size = x["k"].shape[0] * s["P"]
            rows = torch.cat([_page_rows(table, length, s["P"], x["k"].shape[0])
                              for table, length in zip(x["pages"], lengths, strict=True)])
            gathered = [engine.gather(x[key].reshape(size, -1), rows)
                        .view(len(rows), s["Hkv"], s["D"]).split(lengths) for key in keys]
        result = []
        for i, count in enumerate(lengths):
            if family == "paged_decode":
                k, v = (parts[i].transpose(0, 1) for parts in gathered)
                q = x["q"][i]
                out = engine.attention(q.reshape(s["Hkv"], -1, s["D"]), k, v, s["D"] ** -0.5)
                result.append(out.reshape(q.shape))
            else:
                c, p = (_paged(x[name], x["pages"][i], count) for name in ("c", "p"))
                query = torch.cat((x["qc"][i], x["qr"][i]), dim=-1)
                result.append(engine.attention(query, torch.cat((c, p), dim=-1), c,
                                               s.get("scale", 192 ** -0.5)))
        return {"o": torch.stack(result)}
    if family == "gdn":
        q, k, v, alpha, beta, initial = (x[name] for name in ("q", "k", "v", "alpha", "beta", "initial"))
        b, t, hk, dk = q.shape
        hv, dv = v.shape[-2:]
        heads = b * hv
        q, k = (a.repeat_interleave(hv // hk, dim=2).transpose(1, 2).reshape(heads, t, dk)
                for a in (q, k))
        values = v.transpose(1, 2).reshape(heads, t, dv)
        alpha, beta = (a.transpose(1, 2).reshape(heads, t) for a in (alpha, beta))
        initial = initial.reshape(heads, dv, dk)
        output = torch.empty((heads, t, dv), dtype=v.dtype)
        state = torch.empty_like(initial)
        rows_per_launch = max(1, 4096 // t)
        step = min(dv, rows_per_launch)
        for row in range(0, dv, step):
            rows = slice(row, row + step)
            count = min(step, dv - row)
            head_step = rows_per_launch // count
            for head in range(0, heads, head_step):
                group = slice(head, head + head_step)
                n = min(head_step, heads - head)
                args = (q[group].reshape(n * t, dk), k[group].reshape(n * t, dk),
                        values[group, :, rows].reshape(n * t, count, 1),
                        alpha[group].reshape(n * t, 1), beta[group].reshape(n * t, 1),
                        initial[group, rows].reshape(n * count, dk))
                result = torch.empty((n * t, count, 1), dtype=torch.float32)
                final = torch.empty((n * count, dk), dtype=torch.float32)
                engine.launch("gdn", (n, t, dk, count),
                              tuple(a.float().contiguous() for a in args), (result, final))
                output[group, :, rows] = result.reshape(n, t, count).to(v.dtype)
                state[group, rows] = final.reshape(n, count, dk)
        return {"o": output.view(b, hv, t, dv).transpose(1, 2).contiguous(),
                "state": state.view(b, hv, dv, dk)}
    if family == "moe":
        logits = x["logits"]
        indices = _topk(logits, s["K"])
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
                experts[tokens, slots] = engine.ffn(x["x"][tokens], gate, up, down).float()
        result = torch.zeros_like(experts[:, 0])
        for j in range(s["K"]):
            result += weights[:, j, None] * experts[:, j]
        return {"y": result.to(x["x"].dtype)}
    if family == "w4a16":
        return {"y": engine.quantized_projection(x["a"], x["packed"], x["zero"], x["scale"], s["G"])}
    if family == "conv2d":
        b, _, h, w = x["x"].shape
        oh = (h + 2 * s["pad"] - s["R"]) // s["stride"] + 1
        ow = (w + 2 * s["pad"] - s["S"]) // s["stride"] + 1
        cols = F.unfold(x["x"].float(), (s["R"], s["S"]), padding=s["pad"],
                        stride=s["stride"]).transpose(1, 2).to(x["x"].dtype)
        parts = []
        weights = x["w"].flatten(1)
        for left, right in zip(cols.chunk(s["groups"], dim=-1), weights.chunk(s["groups"]), strict=True):
            flat = left.reshape(b * oh * ow, -1)
            parts.append(engine.gemm(flat, right.T))
        output = torch.cat(parts, -1).reshape(b, oh, ow, s["Co"])
        return {"y": output.permute(0, 3, 1, 2).contiguous()}
    if family == "csa_decode":
        if s["mode"] == "reuse":
            ids = x["ids"].long()
        else:
            candidates = x["ids"].long().sort().values
            scores = engine.gemm(x["qi"], x["ki"][candidates].T, torch.float32)
            weighted = (scores.clamp_min(0.0) * x["weight"][:, None]).sum(dim=0)
            ids = candidates[_topk(weighted, s["K"])]
        if len(ids) != s["K"] or ids.unique().numel() != len(ids) or bool(((ids < 0) | (ids >= s["C"])).any()):
            raise ValueError("invalid compressed-cache selection")
        kv = torch.cat((x["cache"][ids], x["local"]))
        output = engine.attention(x["q"], kv, kv, s["D"] ** -0.5)
        return {"o": output, "indices": ids.int().contiguous()}
    if family == "msa_prefill":
        q, k, v = (x[name] for name in ("q", "k", "v"))
        lq, lk, block = s["Lq"], s["Lk"], s["S"]
        hq, hkv, dk = s["Hq"], s["Hkv"], s["D"]
        group = hq // hkv
        out = torch.empty_like(q)
        indices = torch.full((lq, hkv, s["K"]), -1, dtype=torch.int32)
        for g in range(hkv):
            score = engine.gemm(x["qi"][:, g], x["ki"].T, torch.float32)
            heads = slice(g * group, (g + 1) * group)
            for start in range(0, lq, 8):
                end = min(lq, start + 8)
                selections = []
                for i in range(start, end):
                    count = lk - lq + i + 1
                    blocks = score[i, :count].split(block)
                    best = _topk(torch.stack([values.max() for values in blocks]), s["K"])
                    indices[i, g, :len(best)] = best.int()
                    # Preserve token order in the independent reference.
                    tokens = torch.cat([torch.arange(j * block, min((j + 1) * block, count))
                                        for j in best.sort().values.tolist()])
                    selections.append(tokens)
                token_rows = torch.nn.utils.rnn.pad_sequence(selections, batch_first=True, padding_value=-1)
                valid = token_rows[:, None, :] >= 0
                tok = token_rows.clamp_min(0)
                a = engine.attention(q[heads, start:end].transpose(0, 1), k[g, tok], v[g, tok],
                                     dk ** -0.5, valid)
                out[heads, start:end] = a.transpose(0, 1)
        return {"o": out, "indices": indices}
    if family == "mhc":
        coeff = torch.cat((x["a"][:, None], x["r"]), dim=1)
        mixed = engine.gemm(coeff, x["x"].float())
        return {"z": mixed[:, 0].bfloat16().contiguous(),
                "y": (mixed[:, 1:] + x["b"][..., None] * x["u"][:, None]).bfloat16()}
    raise ValueError(f"unknown family {family!r}")
