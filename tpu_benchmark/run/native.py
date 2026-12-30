"""Adapter from a single TileLang PrimFunc to the shared resident PCIe runner."""
import json
import math
import os
import re

from benchmark.tpu_ops.build import build_runner, command, digest
from benchmark.tpu_ops.command_safety import require_board_source

from ..operators import build_program
from ..operators.common import initialize_output
from .device_timing import validate_device_samples

SAMPLES = re.compile(r"^TPU_BENCH_SAMPLES_US=(\[.*\])$", re.M)
DEVICE_SAMPLES = re.compile(r"^TPU_BENCH_DEVICE_SAMPLES_US=(\[.*\])$", re.M)
DEVICE_TIMING = re.compile(r"^TPU_BENCH_DEVICE_TIMING=(\{.*\})$", re.M)


def tensor_bytes(tensor):
    import torch

    return memoryview(tensor.contiguous().view(torch.uint8).numpy()).cast("B")


class ResidentCall:

    def __init__(self,
                 case,
                 runtime,
                 directory,
                 warmups,
                 repeats,
                 backend,
                 *,
                 device_timing=False,
                 validate=None):
        if (warmups or repeats) and validate is None:
            raise ValueError("repeated launches require a first-output validator")
        self.validate = validate
        self.case = case
        self.backend = backend
        self.runtime = runtime
        self.directory = directory
        self.warmups = warmups
        self.repeats = repeats
        self.samples = []
        self.build = {}
        self.device_timing = device_timing
        self.timing = None

    def __call__(self, method, arguments, inputs, outputs, *, workspace=()):
        import torch

        directory = self.directory
        spec = {
            "op": "matmul" if method == "matmul" else method,
            "shape": list(self.case["shape"].values())
        }
        if self.runtime == "pcie":
            previous = directory.parent / "cmodel"
            source = previous / "kernel.c"
            audit = previous / "command-epoch-audit.json"
            require_board_source({
                "case": spec,
                "model": self.backend,
                "implementation": "tilelang"
            }, source.read_text(), digest(source),
                                 json.loads(audit.read_bytes()) if audit.is_file() else None)
        program = build_program(method, arguments)
        self.build = build_runner(
            spec, {},
            directory,
            os.environ["PPL_PROJECT_ROOT"],
            self.backend,
            self.runtime,
            "tilelang",
            program=program,
            device_timing=self.device_timing)
        self.build["physical_tensors"] = [{
            "shape": list(x.shape),
            "dtype": str(x.dtype).removeprefix("torch."),
            "bytes": x.numel() * x.element_size()
        } for x in (*inputs, *outputs)]

        names = []
        for index, tensor in enumerate((*inputs, *outputs)):
            if index >= len(inputs):
                initialize_output(tensor)
            path = directory / f"tensor_{index}.bin"
            raw = tensor_bytes(tensor)
            path.write_bytes(raw)
            names.append(f"{path.name} {len(raw)}\n")
        if workspace:
            scratch = [{
                "shape": list(shape),
                "dtype": str(dtype).removeprefix("torch."),
                "bytes": math.prod(shape) * dtype.itemsize
            } for shape, dtype in workspace]
            if any(entry["bytes"] <= 0 for entry in scratch):
                raise ValueError("device workspace must have positive size")
            self.build["device_workspace"] = scratch
            names[len(inputs):len(inputs)] = [f"@workspace {entry['bytes']}\n" for entry in scratch]
        manifest = directory / "buffers.txt"
        manifest.write_text("".join(names))

        def load_outputs(suffix):
            for index, tensor in enumerate((*inputs, *outputs)):
                stem = directory / f"tensor_{index}.bin"
                path = stem.with_suffix(f".bin.{suffix}")
                if path.stat().st_size != tensor.numel() * tensor.element_size():
                    raise ValueError("native output size changed")
                if index < len(inputs):
                    if digest(stem) != digest(path):
                        raise ValueError(f"native input buffer {index} was modified")
                else:
                    if suffix == "final" and digest(stem.with_suffix(".bin.out")) != digest(path):
                        raise ValueError("native result changed between first and last launch")
                    bits = torch.frombuffer(bytearray(path.read_bytes()), dtype=torch.uint8)
                    tensor.copy_(bits.view(tensor.dtype).reshape(tensor.shape))

        def check_first():
            load_outputs("out")
            return self.validate(outputs)

        try:
            args = [
                directory / "runner", directory / "module.so", manifest, self.warmups, self.repeats
            ]
            if self.validate is not None:
                args.append("--validate")
            log = command(
                args,
                directory,
                "native-run",
                timeout=160,
                validate=check_first if self.validate is not None else None)
            if self.validate is None:
                load_outputs("out")
            load_outputs("final")
            if self.device_timing:
                if self.runtime == "pcie":
                    stamps, samples = DEVICE_TIMING.search(log), DEVICE_SAMPLES.search(log)
                    if not stamps or not samples:
                        raise RuntimeError("native runner did not return on-device timestamps")
                    self.timing, self.samples = json.loads(stamps[1]), json.loads(samples[1])
                    validate_device_samples(self.timing, self.samples, self.build["cores"],
                                            self.repeats)
            else:
                match = SAMPLES.search(log)
                if match is None:
                    raise RuntimeError("missing native timing receipt")
                self.samples = json.loads(match[1])
                if len(self.samples) != self.repeats:
                    raise RuntimeError("native timing receipt has the wrong sample count")
        finally:
            for path in directory.glob("tensor_*.bin*"):
                path.unlink()
