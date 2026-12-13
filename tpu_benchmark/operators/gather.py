"""Row gather: copy selected rows out of a table with one indexed launch.

Inputs are ``table`` (R, D) and ``indices`` (M,); output is ``y`` (M, D). The device
program takes the whole index vector in a single launch, so this is the one operator
whose device work is fully described by its index locality. Paged attention reuses it
to materialise scattered KV pages.
"""
import torch
import tilelang.language as T

from . import common


def gather_program(rows, count, width, dtype):
    @T.prim_func
    def kernel(Table: T.Tensor((rows, width), dtype), Index: T.Tensor((count, 1), "uint32"),
               Out: T.Tensor((count, width), dtype)):
        with T.Kernel(1, is_cpu=True):
            T.ppl_gather(Out, Table, Index, rows)

    return kernel


def gather(engine, table, indices):
    rows, width = table.shape
    # Validate original host inputs once before the native runner uploads and
    # launches. The device consumes these same row IDs for every timed read.
    if bool(((indices < 0) | (indices >= rows)).any()):
        raise ValueError("gather index lies outside the row table")
    out = torch.empty((indices.numel(), width), dtype=table.dtype)
    engine.launch("gather", (rows, indices.numel(), width, common.TYPE_NAMES[table.dtype]),
                  (table.contiguous(), indices.reshape(-1, 1).to(torch.uint32)), (out,))
    return out


def run(engine, s, x):
    return {"y": gather(engine, x["table"], x["indices"])}


common.PROGRAMS["gather"] = gather_program
OPERATORS = {"row_gather": run}
