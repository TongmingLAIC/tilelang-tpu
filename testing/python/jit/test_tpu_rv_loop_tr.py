# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.
"""Source-only checks for RV tensor register allocation and loop reuse."""

import re

import pytest

import tilelang
import tilelang.language as T
from tilelang import tvm

from test_tpu_core_codegen import _portable_copy_program


OPTION = "tl.tpu_rv_loop_tr"


def _source(kernel, mode=None, model="rv", *, reuse=None):
    config = {} if mode is None else {OPTION: mode}
    if reuse is not None:
        config["tl.tpu_rv_tr_reuse"] = reuse
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={model}"
    with tvm.transform.PassContext(config=config):
        return tilelang.lower(kernel, target=target, runtime_mode="cmodel").kernel_source


def _loop(source):
    # Select the first serial loop.
    match = re.search(r"for \(int32_t .*?\) \{\n(.*?)^\s*\}", source, re.M | re.S)
    assert match, source
    return source[:match.start()], match[1], source[match.end():]


@pytest.mark.parametrize(("dtype", "token"), [("float16", "DT_FP16"), ("float32", "DT_FP32")])
def test_local_copy_reuses_descriptors_across_dma_transfers(dtype, token):
    source = _source(_portable_copy_program(dtype, "local"), 2, reuse=2)
    # Each local descriptor is configured once and reused by the next transfer.
    assert source.count("rvt_tr(") == 2
    slots = {}
    transfers = []
    for line in source.splitlines():
        view = re.search(r"rvt_(tr|gr)\((\d+), .*?\b(\w+)\.addr,", line)
        if view:
            kind, reg, tensor = view.groups()
            assert f"PRECISION({token})" in line and f"FP8TYPE({token})" in line
            assert "FREE_LAYOUT" in line
            assert (kind == "tr") == tensor.endswith("_local")
            if kind == "tr":
                assert 8 <= int(reg) <= 15
            slots[reg] = tensor
        dma = re.search(r"rvt_dma_(\w+)\((\d+), (\d+)\)", line)
        if dma:
            op, dst, src = dma.groups()
            transfers.append((op, slots[dst], slots[src]))
    assert transfers == [
        ("ld", "source_local", "source"),
        ("cp", "destination_local", "source_local"),
        ("st", "destination", "destination_local"),
    ]
    assert "rvt_cvt_" not in source
    assert "tpu_gdma_cpy_" not in source


def _projection(sync=False):
    @T.prim_func
    def kernel(A: T.Tensor((8, 83), "float16"), B: T.Tensor((83, 16), "float16"),
               O: T.Tensor((8, 16), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((8, 16), "float16")
            b = T.alloc_shared((16, 16), "float16")
            acc = T.alloc_shared((8, 16), "float32")
            T.ppl_copy(A[0, 0], a)
            T.ppl_copy(B[0, 0], b)
            T.ppl_gemm(a, b, acc, accumulate=False)
            for part in T.serial(4):
                T.ppl_copy(A[0, (part + 1) * 16], a)
                T.ppl_copy(B[(part + 1) * 16, 0], b)
                if sync:
                    T.ppl_sync()
                T.ppl_gemm(a, b, acc, accumulate=True)
            a_tail = T.alloc_shared((8, 3), "float16")
            b_tail = T.alloc_shared((3, 16), "float16")
            T.ppl_copy(A[0, 80], a_tail)
            T.ppl_copy(B[80, 0], b_tail)
            T.ppl_gemm(a_tail, b_tail, acc, accumulate=True)
            T.ppl_copy(acc, O)

    return kernel


@pytest.mark.parametrize(("mode", "setups"), [(0, 5), (1, 3), (2, 0)])
def test_projection_reuses_local_views_but_refreshes_global_addresses(mode, setups):
    before, body, after = _loop(_source(_projection(), mode, reuse=0))
    assert before.count("rvt_fmm2_nn(") == 1
    assert body.count("rvt_tr(") == setups
    assert body.count("rvt_gr(") == 2
    assert body.count("rvt_dma_ld(") == 2
    assert body.count("rvt_fmm2a_nn(") == 1
    assert after.count("rvt_fmm2a_nn(") == 1
    # The K=3 tail must use fresh A and B views for DMA and for computation.
    tail = after.split("rvt_fmm2a_nn(")[0]
    assert tail.count("rvt_tr(") >= 4
    if mode == 1:
        # Only the shared slot is still overwritten by both loads and GEMM.
        assert re.findall(r"rvt_tr\((\d+),", body) == ["9"] * 3
        assert re.findall(r"rvt_dma_ld\((\d+),", body) == ["9", "9"]
        assert "rvt_fmm2a_nn(10, 8, 9," in body
        preheader = before.split("rvt_fmm2_nn(")[1]
        assert sorted(re.findall(r"rvt_tr\((\d+),", preheader)) == ["10", "8"]
    if mode == 2:
        # Check actual instruction operands, independent of the allocator's slot choices.
        views = dict(re.findall(r"rvt_tr\((\d+), (.*)", before))
        loads = re.findall(r"rvt_dma_ld\((\d+),", body)
        dst, a, b = re.search(r"rvt_fmm2a_nn\((\d+), (\d+), (\d+),", body).groups()
        assert len(set(loads + [dst, a, b])) == 5
        assert all("FREE_LAYOUT" in views[reg] for reg in loads)
        assert all("HW_ALIGN_LAYOUT" in views[reg] for reg in (dst, a, b))
        assert "DT_FP32" in views[dst]


@pytest.mark.parametrize("reuse", [0, 1, 2])
def test_mhc_broadcast_is_distinct_from_the_scalar_dma_view(reuse):
    @T.prim_func
    def mix(X: T.Tensor((4, 32), "bfloat16"), W: T.Tensor((4, 1), "float32"),
            O: T.Tensor((1, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            raw = T.alloc_shared((1, 32), "bfloat16")
            activation = T.alloc_shared((1, 32), "float32")
            coefficient = T.alloc_shared((1, 1), "float32")
            product = T.alloc_shared((1, 32), "float32")
            total = T.alloc_shared((1, 32), "float32")
            T.ppl_fill(total, 0.0)
            # As in mHC, all five views are also used outside the source
            # loop. Otherwise TVM may sink their allocations into the loop.
            T.ppl_copy(X[0, 0], raw)
            T.ppl_copy(raw, activation)
            T.ppl_copy(W[0, 0], coefficient)
            T.ppl_mul(product, activation, coefficient)
            T.ppl_add(total, total, product)
            for i in T.serial(3):
                T.ppl_copy(X[i + 1, 0], raw)
                T.ppl_copy(raw, activation)
                T.ppl_copy(W[i + 1, 0], coefficient)
                T.ppl_mul(product, activation, coefficient)
                T.ppl_add(total, total, product)
            T.ppl_copy(total, O)

    before, body, _ = _loop(_source(mix, 2, reuse=reuse))
    assert body.count("rvt_gr(") == 2
    assert _loop(_source(mix, 0, reuse=0))[1].count("rvt_tr(") == 10
    assert "rvt_tr(" not in body
    assert body.count("rvt_fadd(") == 1
    views = dict(re.findall(r"rvt_tr\((\d+), (.*)", before + body.split("rvt_fmul(")[0]))
    weight = re.search(r"rvt_fmul\(\d+, \d+, (\d+)\)", body)[1]
    _, scalar = re.findall(r"rvt_dma_ld\((\d+),", body)
    assert scalar != weight
    assert "FREE_LAYOUT" in views[scalar] and ", 0}" not in views[scalar]
    assert "FREE_LAYOUT" in views[weight] and ", 0}" in views[weight]


def test_sync_prevents_reuse_across_iterations():
    kernel = _projection(sync=True)
    baseline = _source(kernel, 0, reuse=0)
    assert "rvt_sync_i(" in _loop(baseline)[1]
    assert _source(kernel, 2, reuse=0) == baseline
    for mode in (1, 2):
        body = _loop(_source(kernel, 2, reuse=mode))[1]
        before, after = body.split("rvt_sync_i(")
        assert before.count("rvt_tr(") == 2
        assert after.count("rvt_tr(") == 3


def _copy_columns():
    @T.prim_func
    def copy_columns(A: T.Tensor((8, 64), "float16"), O: T.Tensor((8, 64), "float16")):
        with T.Kernel(1, is_cpu=True):
            part = T.alloc_shared((8, 16), "float16")
            tile = T.alloc_shared((8, 64), "float16")
            T.ppl_copy(A[0, 0], part)
            T.ppl_copy(part, tile[0, 0])
            for i in T.serial(4):
                T.ppl_copy(A[0, i * 16], part)
                T.ppl_copy(part, tile[0, i * 16])
            T.ppl_copy(tile, O)

    return copy_columns


def test_dynamic_local_column_address_stays_in_loop():
    copy_columns = _copy_columns()
    baseline = _source(copy_columns, 0, reuse=0)
    assert "rvt_dma_cp(" in _loop(baseline)[1]
    assert _source(copy_columns, 2, reuse=0) == baseline
    before, body, _ = _loop(_source(copy_columns, 2, reuse=2))
    # The load and local copy share a pinned part. tile[0, i*16] stays fresh.
    assert body.count("rvt_tr(") == 1
    part = re.search(r"rvt_dma_ld\((\d+),", body)[1]
    dst, src = re.search(r"rvt_dma_cp\((\d+), (\d+)\)", body).groups()
    assert src == part and dst != src
    assert f"rvt_tr({part}," in before and f"rvt_tr({dst}," in body
    assert "tile.addr +" in body and "tile.stride.w" in body


def _pressure_kernel():
    # Five local buffers each need DMA and aligned arithmetic views.
    @T.prim_func
    def sum_rows(A: T.Tensor((20, 32), "float32"), O: T.Tensor((4, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((1, 32), "float32")
            b = T.alloc_shared((1, 32), "float32")
            c = T.alloc_shared((1, 32), "float32")
            d = T.alloc_shared((1, 32), "float32")
            e = T.alloc_shared((1, 32), "float32")
            T.ppl_fill(a, 0.0)
            T.ppl_fill(b, 0.0)
            T.ppl_fill(c, 0.0)
            T.ppl_fill(d, 0.0)
            T.ppl_fill(e, 0.0)
            for i in T.serial(4):
                T.ppl_copy(A[i, 0], a)
                T.ppl_copy(A[i + 4, 0], b)
                T.ppl_copy(A[i + 8, 0], c)
                T.ppl_copy(A[i + 12, 0], d)
                T.ppl_copy(A[i + 16, 0], e)
                T.ppl_add(a, a, b)
                T.ppl_add(a, a, c)
                T.ppl_add(a, a, d)
                T.ppl_add(a, a, e)
                T.ppl_copy(a, O[i, 0])

    return sum_rows


def test_pressure_reserves_temporary_slots_instead_of_dropping_the_loop_plan():
    kernel = _pressure_kernel()
    assert _source(kernel, 2, reuse=0) == _source(kernel, 0, reuse=0)
    before, body, _ = _loop(_source(kernel, 2, reuse=2))
    pins = set(re.findall(r"rvt_tr\((\d+),", before))
    scratch = set(re.findall(r"rvt_tr\((\d+),", body))
    assert len(pins) == 7 and len(scratch) == 1 and pins.isdisjoint(scratch)
    # The first two aligned fills survive into the loop. Three remaining
    # aligned views take turns in the scratch register on each iteration.
    assert before.count("rvt_tr(") == 10
    assert body.count("rvt_tr(") == 3
    for out, lhs, rhs in re.findall(r"rvt_fadd\((\d+), (\d+), (\d+)\)", body):
        assert out == lhs and out != rhs


def test_rv_options_are_inactive_on_tpukernel():
    kernel = _projection()
    baseline = _source(kernel, 0, "tpukernel", reuse=0)
    assert _source(kernel, model="tpukernel") == baseline
    assert _source(kernel, 2, "tpukernel", reuse=0) == baseline
    assert _source(kernel, 2, "tpukernel", reuse=2) == baseline


def test_same_slot_then_lifetime_reuse_across_gemm_loop():
    @T.prim_func
    def projection(A: T.Tensor((1, 512), "bfloat16"), B: T.Tensor((512, 16), "bfloat16"),
                   O: T.Tensor((1, 16), "bfloat16")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((1, 128), "bfloat16")
            b = T.alloc_shared((128, 16), "bfloat16")
            acc = T.alloc_shared((1, 16), "float32")
            y = T.alloc_shared((1, 16), "bfloat16")
            T.ppl_copy(A[0, 0], a)
            T.ppl_copy(B[0, 0], b)
            T.ppl_gemm(a, b, acc, accumulate=False)
            for i in T.serial(3):
                T.ppl_copy(A[0, (i + 1) * 128], a)
                T.ppl_copy(B[(i + 1) * 128, 0], b)
                T.ppl_gemm(a, b, acc, accumulate=True)
            T.ppl_copy(acc, y)
            T.ppl_copy(y, O)

    baseline, fixed, live = [_source(projection, 2, reuse=mode) for mode in range(3)]
    assert [src.count("rvt_tr(") for src in (baseline, fixed, live)] == [13, 10, 7]
    # Same-slot elimination must not change a single instruction operand.
    def commands(source):
        return re.findall(r"rvt_(?!tr\(|gr\().*?;", source)

    assert commands(fixed) == commands(baseline)
    before, body, after = _loop(live)
    assert before.count("rvt_tr(") == 5 and "rvt_tr(" not in body
    assert re.findall(r"rvt_dma_ld\((\d+),", before) == re.findall(r"rvt_dma_ld\((\d+),", body)
    assert re.search(r"rvt_fmm2_nn(.*)", before)[1] == re.search(r"rvt_fmm2a_nn(.*)", body)[1]
    assert re.search(r"rvt_cvt_f2f\((\d+),", after)[1] == re.search(r"rvt_dma_st\(32, (\d+)", after)[1]


def _role_change():
    @T.prim_func
    def chain(A: T.Tensor((8, 32), "float32"), O: T.Tensor((8, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((8, 32), "float32")
            y = T.alloc_shared((8, 32), "float32")
            z = T.alloc_shared((8, 32), "float32")
            T.ppl_copy(A, x)
            T.ppl_fill(y, 2.0)
            T.ppl_add(z, x, y)
            T.ppl_mul(z, x, y)
            T.ppl_div(x, z, y)
            T.ppl_max(z, x, y)
            T.ppl_sync()
            T.ppl_add(z, x, y)
            T.ppl_copy(z, O)

    return chain


def test_reuse_without_loop_pass_and_sync_barrier():
    kernel = _role_change()
    for mode, count in [(0, 14), (1, 9), (2, 4)]:
        source = _source(kernel, 0, reuse=mode)
        before, after = source.split("rvt_sync_i(", 1)
        assert before.count("rvt_tr(") == count
        assert after.split("rvt_fadd(")[0].count("rvt_tr(") == 3
        if mode == 2:
            z, x, y = re.search(r"rvt_fadd\((\d+), (\d+), (\d+)\)", before).groups()
            assert len({z, x, y}) == 3
            assert f"rvt_fdiv({x}, {z}, {y})" in before


@pytest.mark.parametrize("reuse", [1, 2])
def test_fixed_register_op_ends_reuse_region(reuse):
    @T.prim_func
    def chain(A: T.Tensor((1, 32), "float32"), O: T.Tensor((1, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((1, 32), "float32")
            y = T.alloc_shared((1, 32), "float32")
            z = T.alloc_shared((1, 32), "float32")
            T.ppl_copy(A, x)
            T.ppl_fill(y, 2.0)
            T.ppl_add(z, x, y)
            # The scalar emitter writes its own TRs without consulting the plan.
            T.ppl_mul_C(x, z, T.float32(0.5))
            T.ppl_add(z, x, y)
            T.ppl_max(z, z, y)
            T.ppl_copy(z, O)

    source = _source(chain, 2, reuse=reuse)
    after_scalar = source.split("rvt_fmul(")[1]
    setup, reused = after_scalar.split("rvt_fadd(")
    assert setup.count("rvt_tr(") == 3
    # After the barrier, only the changed lhs needs a write in fixed-slot mode.
    assert reused.split("rvt_fmax(")[0].count("rvt_tr(") == (1 if reuse == 1 else 0)


def test_invalid_reuse_option():
    with pytest.raises(Exception, match="tl.tpu_rv_tr_reuse expects 0..2"):
        _source(_projection(), 2, reuse=3)


def test_nested_full_loop_preserves_outer_pins_and_data_flow():
    @T.prim_func
    def nested(A: T.Tensor((8, 32), "float32"), O: T.Tensor((2, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((1, 32), "float32")
            total = T.alloc_shared((1, 32), "float32")
            T.ppl_copy(A[0, 0], x)
            T.ppl_fill(total, 0.0)
            for i in T.serial(2):
                T.ppl_fill(total, 0.0)
                for j in T.serial(4):
                    T.ppl_copy(A[i * 4 + j, 0], x)
                    T.ppl_add(total, total, x)
                T.ppl_copy(total, O[i, 0])

    source = _source(nested, 2, reuse=2)
    before, outer, inner = source.split("for (int32_t ")
    assert before.count("rvt_tr(") == 4
    assert "rvt_tr(" not in outer + inner
    assert "rvt_gr(" in inner and "rvt_dma_st(" in inner
    total = re.search(r"rvt_cp\((\d+), 1\)", outer)[1]
    assert f"rvt_fadd({total}, {total}," in inner


def test_conditional_does_not_leak_bindings_to_join():
    @T.prim_func
    def branch(A: T.Tensor((3, 32), "float32"), O: T.Tensor((3, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            x = T.alloc_shared((1, 32), "float32")
            y = T.alloc_shared((1, 32), "float32")
            for i in T.serial(3):
                T.ppl_copy(A[i, 0], x)
                T.ppl_fill(y, 1.0)
                if i == 1:
                    T.ppl_add(x, x, y)
                T.ppl_mul(x, x, y)
                T.ppl_copy(x, O[i, 0])

    for mode in (1, 2):
        source = _source(branch, 2, reuse=mode)
        assert "if (" in source
        join = source.split("rvt_fadd(")[1].split("rvt_fmul(")[0]
        assert join.count("rvt_tr(") == (3 if mode == 1 else 2)


def test_pressure_evicts_the_farthest_next_use():
    # Nine arithmetic descriptors. Each of a..h is still live at the fill
    # of i, and h is used last. Its slot should be recycled and restored.
    @T.prim_func
    def chain(O: T.Tensor((1, 32), "float32")):
        with T.Kernel(1, is_cpu=True):
            a = T.alloc_shared((1, 32), "float32")
            b = T.alloc_shared((1, 32), "float32")
            c = T.alloc_shared((1, 32), "float32")
            d = T.alloc_shared((1, 32), "float32")
            e = T.alloc_shared((1, 32), "float32")
            f = T.alloc_shared((1, 32), "float32")
            g = T.alloc_shared((1, 32), "float32")
            h = T.alloc_shared((1, 32), "float32")
            i = T.alloc_shared((1, 32), "float32")
            T.ppl_fill(a, 1.0)
            T.ppl_fill(b, 2.0)
            T.ppl_fill(c, 3.0)
            T.ppl_fill(d, 4.0)
            T.ppl_fill(e, 5.0)
            T.ppl_fill(f, 6.0)
            T.ppl_fill(g, 7.0)
            T.ppl_fill(h, 8.0)
            T.ppl_fill(i, 9.0)
            T.ppl_add(i, i, a)
            T.ppl_add(i, i, b)
            T.ppl_add(i, i, c)
            T.ppl_add(i, i, d)
            T.ppl_add(i, i, e)
            T.ppl_add(i, i, f)
            T.ppl_add(i, i, g)
            T.ppl_add(i, i, h)
            T.ppl_copy(i, O)

    source = _source(chain, 0, reuse=2)
    fills = re.findall(r"rvt_cp\((\d+), 1\)", source)
    assert len(set(fills[:8])) == 8 and fills[7] == fills[8]
    adds = re.findall(r"rvt_fadd\((\d+), (\d+), (\d+)\)", source)
    assert len(adds) == 8
    assert all(out == lhs == fills[8] and rhs != out for out, lhs, rhs in adds)
    assert [rhs for _, _, rhs in adds[:7]] == fills[:7]
    assert source.count("h.addr, HW_ALIGN_LAYOUT") == 2
    assert source.count("rvt_tr(") == 11
