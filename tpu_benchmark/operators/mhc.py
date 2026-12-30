"""Pre-mix and update residual streams using the supplied mHC coefficients."""
import torch
import tilelang.language as T

from . import common


def mhc(tokens, streams, width, tile):
    full_tiles = (width - 1) // tile
    last_column = full_tiles * tile

    @T.macro
    def add_source(X, W, source_row, column, weight_row, weight_column, raw, activation,
                   coefficient, product, total):
        T.ppl_copy(X[source_row, column], raw)
        T.ppl_copy(raw, activation)
        T.ppl_copy(W[weight_row, weight_column], coefficient)
        T.ppl_mul(product, activation, coefficient)
        T.ppl_add(total, total, product)

    @T.macro
    def mix_columns(X, U, A, R, B, Z, Y, token, column, columns):
        raw = T.alloc_shared((1, columns), "bfloat16")
        activation = T.alloc_shared((1, columns), "float32")
        update = T.alloc_shared((1, columns), "float32")
        product = T.alloc_shared((1, columns), "float32")
        total = T.alloc_shared((1, columns), "float32")
        coefficient = T.alloc_shared((1, 1), "float32")
        T.ppl_copy(U[token, column], raw)
        T.ppl_copy(raw, update)

        T.ppl_fill(total, 0.0)
        for source in T.serial(streams):
            add_source(X, A, token * streams + source, column, token, source, raw, activation,
                       coefficient, product, total)
        T.ppl_copy(total, raw)
        T.ppl_copy(raw, Z[token, column])

        for destination in T.serial(streams):
            T.ppl_fill(total, 0.0)
            for source in T.serial(streams):
                source_row = token * streams + source
                add_source(X, R, source_row, column, source_row, destination, raw, activation,
                           coefficient, product, total)
            T.ppl_copy(B[token, destination], coefficient)
            T.ppl_mul(product, update, coefficient)
            T.ppl_add(total, total, product)
            T.ppl_copy(total, raw)
            T.ppl_copy(raw, Y[token * streams + destination, column])

    @T.prim_func
    def kernel(X: T.Tensor((tokens * streams, width), "bfloat16"), U: T.Tensor(
        (tokens, width), "bfloat16"), A: T.Tensor((tokens, streams), "float32"), R: T.Tensor(
            (tokens * streams, streams), "float32"), B: T.Tensor((tokens, streams), "float32"),
               Z: T.Tensor((tokens, width), "bfloat16"), Y: T.Tensor((tokens * streams, width),
                                                                     "bfloat16")):
        with T.Kernel(tokens, is_cpu=True) as (token,):
            for block in T.serial(full_tiles):
                mix_columns(X, U, A, R, B, Z, Y, token, block * tile, tile)
            mix_columns(X, U, A, R, B, Z, Y, token, last_column, width - last_column)

    return kernel


def run(engine, s, x):
    tokens, streams, width = x["x"].shape
    z = torch.empty_like(x["u"])
    y = torch.empty_like(x["x"], memory_format=torch.contiguous_format)
    engine.launch(
        "mhc",
        (tokens, streams, width, 512),
        (x["x"].reshape(tokens * streams, width), x["u"], x["a"], x["r"].reshape(
            tokens * streams, streams), x["b"]),
        (z, y.view(tokens * streams, width)),
    )
    return {"z": z, "y": y}


common.PROGRAMS["mhc"] = mhc
OPERATORS = {"mhc": run}
