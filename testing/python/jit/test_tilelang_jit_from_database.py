# Copyright (c) Tile-AI Corporation.
# Licensed under the MIT License.

import pytest
import torch

from tilelang import language as T
from tilelang.contrib.cc import create_shared, get_cplus_compiler
from tilelang.engine.param import KernelParam
from tilelang.jit.adapter.cython import CythonKernelAdapter
from tilelang.jit.adapter.libgen import LibraryGenerator
from tilelang.jit.adapter.wrapper import TLWrapper
from tilelang.jit.kernel import JITKernel
from tvm.target import Target


@T.prim_func
def add_one(A: T.Tensor((4,), "float32"), B: T.Tensor((4,), "float32")):
    for i in T.serial(4):
        B[i] = A[i] + 1


@pytest.fixture
def load_kernel(tmp_path, monkeypatch):
    compiler = get_cplus_compiler()
    if compiler is None:
        pytest.skip("A C++ compiler is required to build the test library")

    def load(target, source, *, from_database=True):
        source_path = tmp_path / "kernel.cpp"
        library_path = tmp_path / "kernel.so"
        source_path.write_text(source)
        create_shared(str(library_path), str(source_path), cc=compiler)
        params = [KernelParam.from_buffer(add_one.buffer_map[param]) for param in add_one.params]
        if not from_database:

            def use_test_library(generator):
                generator.libpath = str(library_path)

            monkeypatch.setattr(TLWrapper, "wrap", lambda _, source: source)
            monkeypatch.setattr(LibraryGenerator, "compile_lib", use_test_library)
            return CythonKernelAdapter(params, -1, target, add_one, kernel_global_source=source)

        return JITKernel.from_database(
            func=add_one,
            kernel_global_source=source,
            kernel_lib_path=str(library_path),
            params=params,
            target=target,
            target_host=None,
            out_idx=-1,
            execution_backend="cython",
        )

    return load


@pytest.mark.skipif("tpu" not in Target.list_kinds(), reason="TVM has no TPU target support")
@pytest.mark.parametrize("from_database", [True, False], ids=["restored", "fresh"])
def test_tpu_kernel_uses_host_abi(load_kernel, from_database):
    kernel = load_kernel(
        "tpu",
        """
extern "C" int tilelang_tpu_run(void **args) {
    const auto *input = static_cast<const float *>(args[0]);
    auto *output = static_cast<float *>(args[1]);
    if (input[0] < 0) {
        return 7;
    }
    for (int i = 0; i < 4; ++i) {
        output[i] = input[i] + 1;
    }
    return 0;
}
""",
        from_database=from_database)
    input_storage = torch.arange(6, dtype=torch.float32)
    output_storage = torch.full((6,), -1.0)
    inputs = input_storage[1:5]
    output = output_storage[1:5]

    assert kernel(inputs, output) == 0
    torch.testing.assert_close(input_storage, torch.arange(6, dtype=torch.float32))
    torch.testing.assert_close(output_storage, torch.tensor([-1.0, 2.0, 3.0, 4.0, 5.0, -1.0]))
    assert kernel(-inputs, output) == 7
    with pytest.raises(ValueError, match="Expected 2 TPU buffers including outputs, got 1"):
        kernel(inputs)


def test_restore_non_tpu_kernel(load_kernel):
    kernel = load_kernel(
        "c", """
static bool initialized = false;

extern "C" int init() {
    initialized = true;
    return 0;
}

extern "C" const char *get_last_error() {
    return "The library was not initialized";
}

extern "C" int call(const float *input, float *output, void *) {
    if (!initialized) {
        return 1;
    }
    for (int i = 0; i < 4; ++i) {
        output[i] = input[i] + 1;
    }
    return 0;
}
""")
    inputs = torch.arange(4, dtype=torch.float32)
    torch.testing.assert_close(kernel(inputs), inputs + 1)
