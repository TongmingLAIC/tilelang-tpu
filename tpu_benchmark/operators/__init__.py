"""TileLang operators for the BM1690E benchmark suite.

One entry point maps every operator family to the module that implements it. Each
module owns its TileLang programs, its host orchestration and its input/output
contract, and registers its programs in ``PROGRAMS`` under the method name used at
launch. ``common`` holds the engine, tensor preparation and the shared building blocks,
so a second backend reuses the same programs instead of a copy.

    family                    module
    ------------------------  ------------------------------
    gemm                      gemm
    rmsnorm, add_rmsnorm      norm
    ffn                       ffn
    gqa_prefill               gqa_prefill
    paged_decode              paged_decode
    mla_decode                mla_decode
    gdn                       gdn
    moe                       moe
    w4a16                     w4a16
    conv2d                    conv2d
    csa_decode                csa
    msa_prefill               msa
    mhc                       mhc
    row_gather                gather

``run_operator(engine, family, shape, inputs)`` is the dispatch used by the worker and
by the edge checks. The CPU reference lives in :mod:`tpu_benchmark.operators.reference`.
"""
from . import (csa, common, conv2d, ffn, gather, gemm, gdn, gqa_prefill, mhc, mla_decode,
               moe, msa, norm, paged_decode, reference, w4a16)

MODULES = (csa, conv2d, ffn, gather, gemm, gdn, gqa_prefill, mhc, mla_decode, moe, msa, norm,
           paged_decode, w4a16)
OPERATORS = {}
for _module in MODULES:
    OPERATORS.update(_module.OPERATORS)
PROGRAMS = common.PROGRAMS

Engine = common.Engine
BACKENDS = common.BACKENDS
build_program = common.build
fixtures = reference.fixtures
reference = reference.reference


def run_operator(engine, family, shape, inputs):
    """Run one operator call for ``family`` on ``engine``."""
    return OPERATORS[family](engine, shape, inputs)


__all__ = ["BACKENDS", "Engine", "MODULES", "OPERATORS", "PROGRAMS", "build_program", "common",
           "fixtures", "reference", "run_operator"]
