"""Frozen operator definitions and concrete workload registrations."""
from functools import cache
import json
from pathlib import Path

CATALOG = Path(__file__).resolve().parent
ROOT = CATALOG.parent
DEFINITIONS = CATALOG / "definitions.json"
WORKLOADS = CATALOG / "workloads.jsonl"


@cache
def definitions():
    return json.loads(DEFINITIONS.read_bytes())


def workloads(path=WORKLOADS):
    cases = {}
    for index, line in enumerate(Path(path).read_text().splitlines(), start=1):
        if not line.strip():
            continue
        case = json.loads(line)
        name, family, shape = (case[key] for key in ("id", "family", "shape"))
        spec = definitions()["families"][family]
        if name in cases or not name.replace("_", "").isalnum():
            raise ValueError(f"line {index}: invalid or duplicate case ID {name}")
        if case["precision"] not in spec["precision"]:
            raise ValueError(f"{name}: precision not registered for {family}")
        if not set(spec["axes"]) <= set(shape) or not set(shape) <= set(spec["axes"] +
                                                                        spec["optional_axes"]):
            raise ValueError(f"{name}: shape axes do not match {family}")
        for key, value in shape.items():
            if type(value) is int and (value < 0 or (value == 0 and key not in {"A", "pad"})):
                raise ValueError(f"{name}: nonpositive shape dimension {key}")
        if "lengths" in shape:
            lengths = shape["lengths"]
            if not lengths or any(type(n) is not int or n < 1 for n in lengths):
                raise ValueError(f"{name}: lengths must contain positive integers")
            if shape.get("pool_pages", sum(lengths)) < sum(
                (n + shape["P"] - 1) // shape["P"] for n in lengths):
                raise ValueError(f"{name}: page pool is smaller than its request table")
        if family in {"gqa_prefill", "paged_decode", "msa_prefill"} and shape["Hq"] % shape["Hkv"]:
            raise ValueError(f"{name}: query head count must divide into KV groups")
        if family == "gdn" and shape["Hv"] % shape["Hk"]:
            raise ValueError(f"{name}: value head count must divide into key groups")
        if family == "conv2d" and (shape["Ci"] % shape["groups"] or shape["Co"] % shape["groups"]):
            raise ValueError(f"{name}: channels must divide into convolution groups")
        if family == "w4a16" and shape["G"] % 32:
            raise ValueError(f"{name}: W4A16 requires groups divisible by 32")
        if case["model"] not in {"rv", "tpukernel"}:
            raise ValueError(f"{name}: unknown programming model")
        if case["scope"] not in {"resident", "complete"
                                } or case["split"] not in {"development", "public_validation"}:
            raise ValueError(f"{name}: unknown measurement boundary or split")
        cases[name] = case
    return cases
