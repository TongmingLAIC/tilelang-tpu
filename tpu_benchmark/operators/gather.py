"""Gather rows from a table in a single device launch.

The host validates the row IDs. The device reads an (R, D) table using
M supplied indices and returns an (M, D) tensor in the original data type.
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
