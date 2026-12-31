# TileLang-TPU documentation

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

The [upstream TileLang overview](get_started/overview.md) introduces the
shared Python DSL and GPU/CPU programming model.

## Build the documentation locally

Keep the build's Python environment active so Sphinx can import TileLang for
the API reference. Run these commands from the repository root.

```bash
python -m pip install -r docs/requirements.txt
make -C docs html
python -m http.server --directory docs/_build/html 8000
```

Open [the local site](http://localhost:8000/). The build generates the Python
API pages from the source tree and writes the site to `docs/_build/html`.
