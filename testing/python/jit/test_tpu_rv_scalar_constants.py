# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Source checks for RV constant materialization. The CLI runs one CModel kernel."""

import argparse
import math
import re
import struct
from pathlib import Path

import pytest
import torch

import tilelang
import tilelang.language as T
from tilelang import tvm

from test_tpu_rv_essential_ops import TARGET, make_kernel

# Destination dtype, FP32 input value, and whether the SDK conversion is required.
FILLS = {
    "f32-positive": ("float32", 0.1, False),
    "f32-negative": ("float32", -1.0 / 3, False),
    "f32-zero": ("float32", 0.0, False),
    "f32-minnormal": ("float32", 2.0**-126, False),
    "f32-maxnormal": ("float32", float.fromhex("0x1.fffffep127"), False),
    "f32-negzero": ("float32", -0.0, False),
    "f32-subnormal": ("float32", 2.0**-149, False),
    "f32-inf": ("float32", float("inf"), False),
    "f32-neginf": ("float32", -float("inf"), False),
    "f32-nan": ("float32", float("nan"), False),
    "fp16": ("float16", 1.00048828125, True),
    "bf16": ("bfloat16", -0.101, True),
    "fp8-e4m3": ("e4m3_float8", 0.125, True),
    "fp8-e5m2": ("e5m2_float8", 0.125, True),
}
SDK_DTYPE = {
    "float32": "DT_FP32",
    "float16": "DT_FP16",
    "bfloat16": "DT_BFP16",
    "e4m3_float8": "DT_FP8E4M3",
    "e5m2_float8": "DT_FP8E5M2"
}


def fill_kernel(dtype, value):
    constant = tvm.tir.FloatImm("float32", value)

    @T.prim_func
    def fill(output: T.Tensor((2, 17), dtype)):
        with T.Kernel(1, is_cpu=True):
            tile = T.alloc_shared((2, 17), dtype)
            T.ppl_fill(tile, constant)
            T.ppl_copy(tile, output)

    return fill


@pytest.mark.parametrize("case", FILLS)
def test_scalar_fill_conversion(case):
    dtype, value, needs_cast = FILLS[case]
    source = tilelang.lower(fill_kernel(dtype, value), target=TARGET).kernel_source
    sdk_dtype = SDK_DTYPE[dtype]
    materialization = re.search(
        r"scalar_t (?P<scalar>\w+) = \{\.f32 = (?P<literal>[^}]+)\};\s*"
        r"(?:(?P=scalar) = tpu_cast\((?P=scalar), (?P<cast>\w+), DT_FP32, RM_HALF_TO_EVEN\);\s*)?"
        r"uint64_t (?P<bits>\w+) = (?P=scalar)\.u32;\s*"
        rf"rvt_cr\(1, PRECISION\({sdk_dtype}\), FP8TYPE\({sdk_dtype}\), &(?P=bits)\);",
        source,
    )
    assert materialization, source
    assert materialization["cast"] == (sdk_dtype if needs_cast else None)
    assert source.count("tpu_cast(") == int(needs_cast)

    literal = materialization["literal"]
    special = {"INFINITY": math.inf, "(-INFINITY)": -math.inf, "NAN": math.nan}
    if literal in special:
        emitted = special[literal]
    else:
        assert literal.endswith("f")
        emitted = float(literal[:-1])
        assert math.isfinite(emitted)
    if math.isnan(value):
        # The C NAN macro may use a target-specific payload.
        assert math.isnan(emitted)
    else:
        assert struct.pack("!f", emitted) == struct.pack("!f", value)


def test_exp_converts_integer_constants_and_loads_fp32_constants_directly():
    source = tilelang.lower(make_kernel("exp"), target=TARGET).kernel_source
    assert "rvt_fmul(" in source
    assert "rvt_cr(1, PRECISION(DT_FP32)" in source
    conversions = re.findall(r"tpu_cast\(\w+, (\w+), (\w+),", source)
    assert conversions.count(("DT_INT32", "DT_FP32")) == 2
    assert ("DT_FP32", "DT_FP32") not in conversions


def run_fill(case, save_bits, compare_bits):
    dtype, value, _ = FILLS[case]
    torch_dtype = {"e4m3_float8": "float8_e4m3fn", "e5m2_float8": "float8_e5m2"}.get(dtype, dtype)
    tilelang.disable_cache()
    compiled = tilelang.compile(
        fill_kernel(dtype, value), out_idx=[0], target=TARGET, runtime_mode="cmodel")
    result = torch.empty((2, 17), dtype=getattr(torch, torch_dtype))
    result.view(torch.uint8).fill_(0x5A)
    compiled(result)
    bits = result.view(torch.uint8).numpy().tobytes()
    expected = torch.full(result.shape, value, dtype=torch.float32).to(result.dtype)
    assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8)), case
    if compare_bits:
        assert bits == compare_bits.read_bytes(), case
    if save_bits:
        save_bits.write_bytes(bits)
    print(f"{case}: first output element = {bits[:result.element_size()].hex()} (little endian)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=FILLS, required=True)
    parser.add_argument("--save-bits", type=Path)
    parser.add_argument("--compare-bits", type=Path)
    options = parser.parse_args()
    run_fill(options.case, options.save_bits, options.compare_bits)
