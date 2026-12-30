"""Global INT32 metadata reads in device control flow on both BM1690E backends."""
import pytest
import tilelang
import tilelang.language as T
import torch


def make_kernel():

    @T.prim_func
    def read_metadata_rows(Meta: T.Tensor((2, 3), "int32"), X: T.Tensor((8, 4), "float32"),
                           Y: T.Tensor((6, 4), "float32")):
        with T.Kernel(1, is_cpu=True):
            line = T.alloc_shared((1, 4), "float32")
            for row in T.serial(2):
                for col in T.serial(3):
                    index = T.ppl_read_i32(Meta, row, col)
                    if index < 0:
                        T.ppl_copy(X[(-index) % 8, 0], line)
                        T.ppl_mul_C(line, line, -1.0)
                    else:
                        T.ppl_copy(X[index % 8, 0], line)
                    T.ppl_copy(line, Y[row * 3 + col, 0])

    return read_metadata_rows


def inputs_and_reference():
    meta = torch.tensor([[-1, 3, 7], [0, -6, 2]], dtype=torch.int32)
    data = torch.arange(1, 33, dtype=torch.float32).view(8, 4)
    indices = meta.flatten().long()
    expected = data[indices.abs()] * torch.where(indices < 0, -1.0, 1.0)[:, None]
    return meta, data, expected


@pytest.mark.parametrize("backend", ("tpukernel", "rv"))
def test_read_i32_lowering(backend):
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={backend}"
    source = tilelang.lower(make_kernel(), target=target, runtime_mode="cmodel").kernel_source
    assert "tpu_global_mem_addr(" in source


def metadata_handoff():

    @T.prim_func
    def kernel(source: T.Tensor((8,), "int32"), order: T.Tensor((4,), "int32"), scratch: T.Tensor(
        (4, 1), "int32"), values: T.Tensor((4,), "int32"), result: T.Tensor((4, 1), "int32")):
        with T.Kernel(1, is_cpu=True):
            for row in T.serial(4):
                T.ppl_write_i32(scratch, row, 0, 3 - row)
            T.ppl_sync()
            T.ppl_gather(values, source, scratch, 8)
            T.ppl_gather(result, scratch, order, 4)
            T.ppl_sync()
            for row in T.serial(4):
                index = T.ppl_read_i32(result, row, 0, mutable=True)
                T.ppl_write_i32(result, row, 0, index * 11 - row)
            T.ppl_sync()

    return kernel


@pytest.mark.parametrize("backend", ("tpukernel", "rv"))
def test_metadata_write_and_dma_handoff(backend):
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={backend}"
    source = tilelang.lower(metadata_handoff(), target=target, runtime_mode="cmodel").kernel_source
    assert "tpu_global_mem_addr(" in source
    assert "tpu_flush_cache(addr, sizeof(int32_t))" in source
    assert "tpu_invalidate_cache(addr, sizeof(int32_t))" in source
    assert ("rvt_sync_i(" if backend == "rv" else "tpu_poll(") in source


if __name__ == "__main__":
    import argparse
    from tilelang.jit.tpu_cmodel import require_private_cmodel

    parser = argparse.ArgumentParser()
    parser.add_argument("backend", choices=("tpukernel", "rv"))
    parser.add_argument("--handoff", action="store_true")
    args = parser.parse_args()
    require_private_cmodel()
    target = f"tpu -mcpu=bm1690e -tpu-programming-model={args.backend}"
    if args.handoff:
        kernel = tilelang.compile(
            metadata_handoff(), target=target, out_idx=[3, 4], runtime_mode="cmodel")
        data = torch.tensor([-5, 4, -9, 23, -42, 0, 1024, -1000], dtype=torch.int32)
        order = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
        scratch = torch.empty((4, 1), dtype=torch.int32)
        values = torch.empty(4, dtype=torch.int32)
        result = torch.empty((4, 1), dtype=torch.int32)
        kernel(data, order, scratch, values, result)
        assert values.tolist() == [23, -9, 4, -5]
        assert result.flatten().tolist() == [0, 21, 31, 8]
    else:
        kernel = tilelang.compile(make_kernel(), target=target, out_idx=[2], runtime_mode="cmodel")
        meta, data, expected = inputs_and_reference()
        torch.testing.assert_close(kernel(meta, data), expected, rtol=0, atol=0)
