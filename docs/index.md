# TileLang-TPU documentation

TileLang-TPU compiles tiled TileLang kernels for the SOPHGO BM1690 and BM1690E
TPUs. Both chips support TPU-Kernel, and BM1690E also supports RV Tensor.

## Build, inspect, and run kernels

Start by [building TileLang-TPU from source](get_started/Installation.md#build-from-source).

- [Inspect the IR and device source](compiler/index.md#inspect-the-ir-and-device-source)
  for an FP16 matmul on TPU-Kernel and RV Tensor. The native build is
  sufficient for this example.
- [Set up the PPL SDK](get_started/Installation.md#set-up-the-ppl-sdk) and
  [run a kernel in CModel](get_started/Installation.md#run-a-kernel-in-cmodel)
  to check its result in the simulator.
- [Run kernels over PCIe](get_started/Installation.md#run-kernels-over-pcie)
  after the CModel check to validate execution on hardware.

Browse the [TPU demos](../tpu_demo/README.md) for other operators and the
[benchmark guide](../tpu_benchmark/README.md) for workload validation and
device timing.

## Understand the generated code

- How does a TileLang kernel become device C? Follow the FP16 matmul through
  the passes in [TPU compiler design](compiler/index.md).
- Why do tiles share an address or occupy different banks? See
  [Local memory assignment](compiler/local_memory.md).
- Why do RV Tensor instructions reuse or reconfigure a tensor register? See
  [RV Tensor register planning](compiler/rv_tensor_register_planning.md).

## Browse the documentation

The upstream TileLang guides below cover the shared Python DSL and GPU/CPU
programming. View the source on [GitHub](https://github.com/TongmingLAIC/tilelang-tpu).

:::{toctree}
:maxdepth: 2
:caption: Get started

get_started/Installation
:::

:::{toctree}
:maxdepth: 1
:caption: TPU compiler

compiler/index
compiler/local_memory
compiler/rv_tensor_register_planning
:::

:::{toctree}
:maxdepth: 1
:caption: Upstream tutorials

get_started/overview
tutorials/writing_kernels_with_tilelibrary
tutorials/writing_kernels_with_thread_primitives
tutorials/annotate_memory_layout
tutorials/debug_tools_for_tilelang
tutorials/auto_tuning
tutorials/jit_compilation
tutorials/pipelining_computations_and_data_movements
:::

:::{toctree}
:maxdepth: 1
:caption: Upstream deep learning operators

deeplearning_operators/elementwise
deeplearning_operators/gemv
deeplearning_operators/matmul
deeplearning_operators/matmul_dequant
deeplearning_operators/flash_attention
deeplearning_operators/flash_linear_attention
deeplearning_operators/convolution
deeplearning_operators/tmac_gpu
:::

:::{toctree}
:maxdepth: 2
:caption: Language reference

language_ref/ast
language_ref/primitives
language_ref/tilelibrary
:::

:::{toctree}
:maxdepth: 1
:caption: API reference

api/modules
:::

:::{toctree}
:maxdepth: 1
:caption: Privacy

privacy
:::
