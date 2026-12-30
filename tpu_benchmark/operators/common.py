"""Device engine and tensor preparation shared by every operator module.

Each operator module owns its TileLang programs and registers them in ``PROGRAMS``
by the method name used at launch, so ``Engine.launch`` and the resident runner
resolve the same builder for both backends.
"""
import hashlib

import torch
from torch.nn import functional as F

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
TYPE_NAMES = {value: key for key, value in DTYPES.items()}
TARGET = "tpu -mcpu=bm1690e -tpu-programming-model={model}"
BACKENDS = ("tpukernel", "rv")
PROGRAMS = {}


def initialize_output(buffer):
    sentinel = float("nan") if buffer.is_floating_point() else torch.iinfo(buffer.dtype).min
    buffer.fill_(sentinel)


def build(method, arguments):
    """Return the TileLang PrimFunc registered for ``method``."""
    return PROGRAMS[method](*arguments)


def round_tile(size, tile):
    return (size + tile - 1) // tile * tile


def pad(tensor, rows, cols):
    height, width = tensor.shape[-2:]
    if (height, width) == (rows, cols):
        return tensor.contiguous()
    return F.pad(tensor, (0, cols - width, 0, rows - height)).contiguous()


def topk(scores, k):
    # Stable descending order preserves ascending IDs at ties.
    return torch.argsort(scores, dim=-1, descending=True, stable=True)[..., :k]


def page_rows(table, length, page_size, page_count):
    needed = (length + page_size - 1) // page_size
    ids = table[:needed].long()
    if ids.numel() != needed or bool(((ids < 0) | (ids >= page_count)).any()):
        raise ValueError("valid token maps to an invalid page")
    return (ids[:, None] * page_size + torch.arange(page_size)).flatten()[:length]


def paged(pool, table, length):
    """Materialise one request's rows from a paged pool."""
    page_size = pool.size(1)
    rows = page_rows(table, length, page_size, len(pool))
    flat = pool.reshape(len(pool) * page_size, -1)
    return flat[rows].reshape(length, *pool.shape[2:])


class Engine:
    """Own every compiled PrimFunc used by one process, runtime and backend."""

    def __init__(self,
                 runtime,
                 backend="tpukernel",
                 sources=None,
                 dispatch=None,
                 schedule="default"):
        import tilelang

        self.tilelang = tilelang
        self.runtime = runtime
        self.backend = backend
        self.target = TARGET.format(model=backend)
        self.compiled = {}
        self.sources = sources
        self.dispatches = 0
        self.dispatch = dispatch
        self.schedule = schedule

    def launch(self, method, arguments, inputs, outputs, *, workspace=()):
        key = (method, arguments)
        if self.dispatch is not None:
            if self.dispatches:
                raise RuntimeError("a resident workload must issue exactly one kernel")
            if workspace:
                self.dispatch(method, arguments, inputs, outputs, workspace=workspace)
            else:
                self.dispatch(method, arguments, inputs, outputs)
            self.dispatches += 1
            return
        if key not in self.compiled:
            symbol = "baseline_" + method + "_" + hashlib.sha256(
                repr(key).encode()).hexdigest()[:12]
            program = build(method, arguments).with_attr("global_symbol", symbol)
            count = len(outputs)
            indices = -1 if count == 1 else list(range(-count, 0))
            kernel = self.tilelang.compile(
                program, out_idx=indices, target=self.target, runtime_mode=self.runtime)
            if self.sources is not None:
                digest = hashlib.sha256(kernel.artifact.kernel_source.encode()).hexdigest()
                if self.sources.get(repr(key)) != digest:
                    raise RuntimeError(f"device source did not match CModel: {key!r}")
            self.compiled[key] = kernel
        if self.runtime == "cmodel":
            for output in outputs:
                initialize_output(output)
        scratch = [torch.empty(shape, dtype=dtype) for shape, dtype in workspace]
        self.compiled[key](*inputs, *scratch, *outputs)
        self.dispatches += 1

    def source_hashes(self):
        return {
            repr(key): hashlib.sha256(kernel.artifact.kernel_source.encode()).hexdigest()
            for key, kernel in self.compiled.items()
        }
