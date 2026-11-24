"""Adapter from a single TileLang PrimFunc to the shared resident PCIe runner."""
import json
import os
import re

from benchmark.tpu_ops.build import build_runner, command, digest
from benchmark.tpu_ops.command_safety import require_board_source

from ..operators import build_program


SAMPLES = re.compile(r"^TPU_BENCH_SAMPLES_US=(\[.*\])$", re.M)


def tensor_bytes(tensor):
    import torch

    return memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B")


class ResidentCall:
    def __init__(self, case, runtime, directory, warmups, repeats, backend):
        self.case = case
        self.backend = backend
        self.runtime = runtime
        self.directory = directory
        self.warmups = warmups
        self.repeats = repeats
        self.samples = []
        self.build = {}

    def __call__(self, method, arguments, inputs, outputs):
        import torch

        directory = self.directory
        spec = {"op": "matmul" if method == "matmul" else method,
                "shape": list(self.case["shape"].values())}
        if self.runtime == "pcie":
            previous = directory.parent / "cmodel"
            source = previous / "kernel.c"
            audit = previous / "command-epoch-audit.json"
            require_board_source({"case": spec, "model": self.backend, "implementation": "tilelang"},
                                 source.read_text(), digest(source), json.loads(audit.read_bytes()) if audit.is_file() else None)
        program = build_program(method, arguments)
        self.build = build_runner(spec, {}, directory, os.environ["PPL_PROJECT_ROOT"], self.backend,
                                  self.runtime, "tilelang", program=program)
        self.build["physical_tensors"] = [
            {"shape": list(x.shape), "dtype": str(x.dtype).removeprefix("torch."), "bytes": x.numel() * x.element_size()}
            for x in (*inputs, *outputs)
        ]

        names = []
        for index, tensor in enumerate((*inputs, *outputs)):
            if index >= len(inputs):
                tensor.fill_(float("nan"))
            path = directory / f"tensor_{index}.bin"
            raw = tensor_bytes(tensor)
            path.write_bytes(raw)
            names.append(f"{path.name} {len(raw)}\n")
        manifest = directory / "buffers.txt"
        manifest.write_text("".join(names))
        try:
            log = command([directory / "runner", directory / "module.so", manifest, self.warmups, self.repeats],
                          directory, "native-run", timeout=160)
            match = SAMPLES.search(log)
            if match is None:
                raise RuntimeError("missing native timing receipt")
            self.samples = json.loads(match[1])
            if len(self.samples) != self.repeats:
                raise RuntimeError("native timing receipt has the wrong sample count")
            for index, tensor in enumerate((*inputs, *outputs)):
                stem = directory / f"tensor_{index}.bin"
                first = stem.with_suffix(".bin.out")
                last = stem.with_suffix(".bin.final")
                expected_bytes = tensor.numel() * tensor.element_size()
                if any(p.stat().st_size != expected_bytes for p in (first, last)):
                    raise ValueError("native output size changed")
                if digest(first) != digest(last):
                    raise ValueError("native result changed between first and last launch")
                if index < len(inputs):
                    if digest(stem) != digest(last):
                        raise ValueError(f"native input buffer {index} was modified")
                else:
                    # Materialize owned writable memory before wrapping the returned bytes.
                    bits = torch.frombuffer(bytearray(last.read_bytes()), dtype=torch.uint8)
                    tensor.copy_(bits.view(tensor.dtype).reshape(tensor.shape))
        finally:
            for path in directory.glob("tensor_*.bin*"):
                path.unlink()
