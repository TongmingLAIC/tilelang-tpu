"""Generate the workload catalog or report verified BM1690E benchmark results."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
import os
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from ..catalog import ROOT, definitions, workloads
from ..run import DEVICE_FAMILIES, measurement_scope
from ..run.device_timing import validate_device_samples
from . import FAMILY_NAMES

SCOPE_NAMES = {"resident": "Resident buffers", "complete": "Full call", "device": "Device"}
SCOPE_NOTES = {
    "resident": "The host times launch and synchronization with buffers already on the device.",
    "complete": "The host times the full call from submission until it receives the outputs.",
    "device": "Device latency spans the earliest start and the latest completion across cores, "
              "including computation and internal data transfers.",
}
BACKEND_NAMES = {"tpukernel": "TPU-Kernel", "rv": "RV"}
SCHEDULE_NAMES = {"default": "default", "wide_k": "K tile = 256"}
PRECISION_NAMES = {
    "fp16": "FP16",
    "bf16": "BF16",
    "fp32": "FP32",
    "bf16_state_fp32": "BF16 inputs, FP32 state",
    "fp16_w4": "FP16 activations, 4-bit weights",
}
SHAPE_NOTES = {
    "gemm": "An `M × K` input and a `K × N` weight matrix produce an `M × N` output.",
    "rmsnorm": "Each of the `M` rows has `D` elements. The kernel adds `epsilon` to the mean "
               "square before taking the reciprocal square root.",
    "ffn": "`T` counts tokens. `D` and `I` are the input and intermediate widths.",
    "gqa_prefill": "`Lq` and `Lk` are the query and key/value sequence lengths. `Hq` query "
                   "heads share `Hkv` key/value heads of width `D`. The mask allows each query "
                   "to attend to its causal prefix with queries aligned to the end of the keys "
                   "(`causal_suffix`) or to all keys (`full`).",
    "paged_decode": "Each request has one query. `lengths` lists the cached token counts. "
                    "The pool holds `pool_pages` pages of `P` tokens each in logical order "
                    "(`ordered`) or a shuffled order (`scrambled`). `Hq` and `Hkv` count query "
                    "and key/value heads of width `D`.",
    "gdn": "`B` requests each contain `T` tokens. `Hk` and `Hv` count key and value heads. "
           "`Dk` and `Dv` give their respective widths.",
    "moe": "Each of the `T` tokens selects `K` of `E` experts. Routing distributes tokens "
           "across experts (`balanced`) or concentrates them on a few experts (`hot`). "
           "`D` and `I` are the input and intermediate widths.",
    "w4a16": "The input has `M` rows and the output has `N` columns. Groups of `G` weights "
             "along the reduction dimension `K` share quantization parameters.",
    "conv2d": "`B` images have height `H`, width `W`, and `Ci` input channels. An `R × S` "
              "kernel produces `Co` output channels. `stride`, `pad`, and `groups` specify "
              "the stride, padding, and number of channel groups.",
    "mla_decode": "`H` counts query heads. `R` and `Dr` are the latent and positional widths. "
                  "`lengths` lists the cached token counts. The pool holds `pool_pages` pages "
                  "of `P` tokens in logical order (`ordered`) or shuffled order (`scrambled`). "
                  "`scale` multiplies the attention scores.",
    "csa_decode": "Attention uses `H` heads of width `D`. The indexer uses `Hi` heads of "
                  "width `Di`. The cache has `C` rows and compression ratio `S`. Attention "
                  "combines `K` selected rows with a local window of `W` tokens. Selection "
                  "searches the entire cache (`full`), searches `A` candidates (`reindex`), "
                  "or reuses supplied row IDs (`reuse`). Reused IDs are contiguous "
                  "(`clustered`) or sampled uniformly (`uniform`).",
    "msa_prefill": "`Lq` and `Lk` are the query and key/value sequence lengths. `Hq` and "
                   "`Hkv` count the corresponding heads. `D` and `Di` are the attention "
                   "and indexer widths. Each query selects up to `K` blocks of `S` tokens.",
    "mhc": "Each of the `T` tokens has `S` residual streams of width `D`. The mixing matrix "
           "indexes the input stream first and the output stream second.",
    "add_rmsnorm": "The kernel returns the normalized output and the updated residual. "
                   "Each of the `M` rows has `D` elements. `epsilon` stabilizes normalization.",
    "row_gather": "The kernel reads `M` rows of width `D` from a table of `R` rows. Indices "
                  "select rows in order (`ordered`), at random (`scrambled`), or repeatedly "
                  "from the first 64 rows (`hot`).",
}
BOARD_STATUS_NAMES = {
    "batch_stopped": "Batch stopped after a device or runtime error",
    "cmodel_gate_missing_or_failed": "CModel validation missing or failed",
    "error": "Execution error",
    "infrastructure_error": "Device or runtime error",
    "interrupted_unindexed": "Worker interrupted before indexing",
    "mutated_input": "Input modified",
    "unsupported": "Unsupported by this backend",
    "worker_exit_failed": "Worker exited unsuccessfully",
    "wrong_output": "Incorrect device output",
}


def read(path):
    return json.loads(path.read_bytes())


def geometry(shape):
    return ", ".join(f"{key}={value}" for key, value in shape.items())


def inventory(cases):
    groups = {family: [] for family in definitions()["families"]}
    for case in cases.values():
        groups[case["family"]].append(case)
    lines = [
        "# BM1690E workload catalog", "",
        "Each case ID identifies a shape, data type, and set of operator parameters. "
        "Pass the ID to `--case` or a section name to `--family`.", "",
        "[Run the benchmark](../README.md) · [Device latency](../docs/EVALUATIONS.md) · "
        "[Workload selection](../docs/DESIGN.md#workload-selection)", "", " · ".join(
            f"[{FAMILY_NAMES[family]}](#{family})" for family, group in groups.items() if group)
    ]
    for family, group in groups.items():
        if not group:
            continue
        lines.extend([
            "", f"## {family}", "", SHAPE_NOTES[family], "",
            "| Case ID | Shape and parameters | Data type |", "| --- | --- | --- |"
        ])
        for case in group:
            precision = PRECISION_NAMES.get(case["precision"], case["precision"])
            lines.append(f"| `{case['id']}` | {geometry(case['shape'])} | {precision} |")
    lines.extend([
        "",
        "[Workload shapes and sources](workloads.jsonl) · [Input and output definitions](definitions.json)"
    ])
    return "\n".join(lines) + "\n"


def entry_key(row, cases):
    """(case, schedule, seed, backend) of one attempt.

    Records written before the backend dimension existed carry their backend in
    ``model``, or fall back to the config's registered one.
    """
    backend = row.get("backend") or row.get("model") or cases[row["case"]]["model"]
    return row["case"], row["schedule"], row["seed"], backend


def attempt_path(directory, case, schedule, seed, backend, cases, mode):
    """Locate one attempt. Only a backend other than the registered one adds a path level."""
    root = directory / "runs" / case / schedule / f"seed-{seed}"
    if backend != cases[case]["model"]:
        root = root / backend
    return root / mode


def read_index(path, runtime, cases, block=None):
    rows = read(path)
    index = {entry_key(row, cases): row for row in rows}
    if len(index) != len(rows) or any(
            row["runtime"] != runtime or (block is not None and row["block"] != block)
            for row in rows):
        raise ValueError(f"duplicate or mislabeled entries in {path}")
    return index


def good(task, directory, identity, runtime, cases):
    if task is None or task["status"] != "passed" or task.get("returncode") != 0:
        return None
    case, schedule, seed, backend = entry_key(task, cases)
    mode = "cmodel" if runtime == "cmodel" else f"pcie-{task['block']}"
    location = attempt_path(directory, case, schedule, seed, backend, cases, mode)
    result = read(location / "receipt.json")
    if (result["status"], result["runtime"], entry_key(result, cases),
            result["identity_sha256"]) != ("passed", runtime, entry_key(task, cases), identity):
        raise ValueError(f"receipt identity mismatch for {task}")
    if result["block"] != task["block"]:
        raise ValueError(f"worker receipt has a different block for {task}")
    artifact = result.get("artifact", {})
    if result["model"] != backend or artifact.get("model", backend) != backend:
        raise ValueError(f"worker lowered a different backend for {task}")
    for name, digest in artifact.get("validated_sources", {}).items():
        if sha256((location / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"generated source differs from its receipt in {location}: {name}")
    if not result["initial"]["passed"]:
        raise ValueError(f"numerical acceptance failed for {task}")
    if runtime == "cmodel" and "sample_us" in result:
        raise ValueError("CModel receipts must be correctness-only")
    if runtime == "pcie" and (not result["final"]["passed"] or not result["sample_us"] or
                              any(not math.isfinite(t) or t <= 0 for t in result["sample_us"])):
        raise ValueError(f"invalid timed result for {task}")
    if runtime == "pcie" and result["scope"] == "device":
        validate_device_samples(
            result.get("device_timing"), result["sample_us"], artifact["cores"],
            len(result["sample_us"]))
    if runtime == "pcie" and any(
        (task.get(phase, {}).get("status"), task.get(phase, {}).get("mem_usage"),
         task.get(phase, {}).get("tpu_util")) != ("Active", "0MB", "0%")
            for phase in ("health_before", "health_after")):
        raise ValueError(f"missing idle device checks for {task}")
    return result


def quantile(values, q):
    return sorted(values)[max(0, math.ceil(len(values) * q) - 1)]


def measure(directory, cases, blocks):
    provenance = read(directory / "provenance.json")
    identity = provenance["sha256"]
    if sha256(json.dumps(provenance["identity"], sort_keys=True).encode()).hexdigest() != identity:
        raise ValueError("run identity differs from its registered fingerprint")
    timing_profile = provenance["identity"].get("timing", "registered")
    if timing_profile not in ("registered", "call", "device"):
        raise ValueError("unknown timing profile in the run identity")
    if len(set(blocks)) != len(blocks):
        raise ValueError("select distinct board blocks")
    cmodel = read_index(directory / "cmodel-index.json", "cmodel", cases)
    board = {}
    pending = {}
    sampling = {}
    for block in sorted(blocks):
        plan = read(directory / f"pcie-plan-{block}.json")
        index_path = directory / f"pcie-index-{block}.json"
        index = read_index(index_path, "pcie", cases, block) if index_path.is_file() else {}
        if plan.get("timing", "registered") != timing_profile:
            raise ValueError(f"timing profile differs in block {block}")
        # Plans predate the backend dimension: their tasks are (case, schedule, seed).
        registered = [
            tuple(t) + (cases[t[0]]["model"],) if len(t) == 3 else tuple(t) for t in plan["tasks"]
        ]
        if list(index) != registered[:len(index)]:
            raise ValueError(f"board index differs from its registered order in block {block}")
        last = next(reversed(index.values()), {})
        status = "batch_stopped" if last.get("status") == "infrastructure_error" else "pending"
        pending[block] = dict.fromkeys(registered[len(index):], status)
        board[block] = index
        sampling[block] = plan["sampling"]
    if timing_profile == "device":
        selected = {key[0] for key in cmodel}
        for block in blocks:
            selected.update(
                task[0] for task in read(directory / f"pcie-plan-{block}.json")["tasks"])
        cases = {
            name: case
            for name, case in cases.items()
            if name in selected and case["family"] in DEVICE_FAMILIES
        }
    seeds = definitions()["seeds"]
    rows = []
    paired = []
    for case in cases.values():
        scope = measurement_scope(case, timing_profile)
        sampling_scope = "resident" if scope == "device" else scope
        per_backend = {}
        fixture_hashes = {}
        for strategy in case.get("schedules", ["default"]):
            for backend in BACKEND_NAMES:
                keys = [(case["id"], strategy, seed, backend) for seed in seeds]
                functional = [
                    good(cmodel.get(key), directory, identity, "cmodel", cases) for key in keys
                ]
                for seed, receipt in zip(seeds, functional, strict=True):
                    if receipt is None:
                        continue
                    hashes = (receipt["input_sha256"], receipt["reference_sha256"])
                    if receipt["scope"] != scope or fixture_hashes.setdefault(seed,
                                                                              hashes) != hashes:
                        raise ValueError(f"timing or inputs differ for {case['id']} seed {seed}")
                series = {}
                days = set()
                observation = {
                    "case": case["id"],
                    "family": case["family"],
                    "schedule": strategy,
                    "shape": case["shape"],
                    "precision": case["precision"],
                    "scope": scope,
                    "model": backend,
                    "backend": backend,
                    "registered_model": case["model"],
                    "board_panel": case["board_panel"],
                    "cmodel_statuses": [
                        cmodel.get(key, {}).get("status", "untested") for key in keys
                    ],
                    "pcie_statuses": {}
                }
                nrmse = [
                    output["nrmse"] for receipt in functional if receipt
                    for output in receipt["initial"]["outputs"].values()
                    if output.get("nrmse") is not None
                ]
                if nrmse:
                    observation["cmodel_max_nrmse"] = max(nrmse)
                for block, items in board.items():
                    observation["pcie_statuses"][str(block)] = [
                        items[key]["status"] if key in items else pending[block].get(
                            key, "untested") for key in keys
                    ]
                    if any(
                            items.get(key, {}).get("error") ==
                            "PCIe worker timed out or left a live descendant" for key in keys):
                        observation["pcie_worker_timeout_or_cleanup_failure"] = True
                    timed = [
                        good(items.get(key), directory, identity, "pcie", cases) for key in keys
                    ]
                    if not all(timed):
                        continue
                    for gate, receipt in zip(functional, timed, strict=True):
                        if gate is None or any(gate[field] != receipt[field]
                                               for field in ("input_sha256", "reference_sha256")):
                            raise ValueError(f"board run lost the matching CModel gate for {keys}")
                        if receipt["scope"] != scope:
                            raise ValueError(
                                "the runtime boundary or backend differs from the attempt")
                        if (len(receipt["sample_us"]), receipt["warmups"]) != (
                                sampling[block][f"{sampling_scope}_repeats"],
                                sampling[block][f"{sampling_scope}_warmups"]):
                            raise ValueError(
                                f"sample counts differ from the registered plan in block {block}")
                        if receipt.get("artifact"):
                            if gate["artifact"]["validated_sources"] != receipt["artifact"][
                                    "validated_sources"]:
                                raise ValueError("native source identity changed")
                        elif gate["sources"] != receipt["sources"]:
                            raise ValueError("staged source identity changed")
                    series[block] = [item["sample_us"] for item in timed]
                    days.update(
                        datetime.fromisoformat(items[key]["started_utc"]).astimezone(
                            ZoneInfo("Asia/Shanghai")).date().isoformat()
                        for key in keys
                        if "started_utc" in items[key])
                if series:
                    mids = {
                        block: [median(sample) for sample in inputs]
                        for block, inputs in series.items()
                    }
                    observations = [
                        time for per_seed in series.values() for sample in per_seed
                        for time in sample
                    ]
                    timing = median(median(m) for m in mids.values())
                    observation.update(
                        blocks=len(mids),
                        sample_count=len(observations),
                        median_us=timing,
                        p10_us=quantile(observations, 0.10),
                        p90_us=quantile(observations, 0.90),
                        block_medians_us={
                            b: median(values) for b, values in mids.items()
                        },
                        board_dates=sorted(days))
                    if case["family"] == "gemm":
                        s = case["shape"]
                        observation["useful_tflop_s"] = 2 * s["M"] * s["N"] * s["K"] / timing / 1e6
                    if case["family"] == "row_gather":
                        s = case["shape"]
                        itemsize = 4 if case["precision"] == "fp32" else 2
                        observation[
                            "selected_output_gb_s"] = s["M"] * s["D"] * itemsize / timing / 1000
                    per_backend.setdefault(backend, {})[strategy] = mids
                rows.append(observation)
        for backend, strategies in per_backend.items():
            if "default" in strategies and "wide_k" in strategies:
                c, w = strategies["default"], strategies["wide_k"]
                ratios = {
                    b: [t0 / t1 for t0, t1 in zip(c[b], w[b], strict=True)]
                    for b in c.keys() & w.keys()
                }
                if ratios:
                    centers = [median(values) for values in ratios.values()]
                    paired.append({
                        "case": case["id"],
                        "backend": backend,
                        "blocks": len(ratios),
                        "seed_speedups": ratios,
                        "matched_median_us": {
                            "default": median(median(c[b]) for b in ratios),
                            "wide_k": median(median(w[b]) for b in ratios)
                        },
                        "speedup": median(centers),
                        "observed_range": [min(centers), max(centers)]
                    })
    # paired_gemm keeps its published shape for the registered backend; the per-backend
    # map also covers a second backend measured against the same inputs.
    paired_by_backend = {}
    for entry in paired:
        paired_by_backend.setdefault(entry["backend"], []).append(entry)
    paired = [{
        key: value for key, value in entry.items() if key != "backend"
    } for entry in paired if entry["backend"] == cases[entry["case"]]["model"]]
    primary = [row for row in rows if row["schedule"] == "default"]
    measured = [row for row in primary if "median_us" in row]
    measured_panel = [row for row in measured if row["board_panel"]]
    attempts = [row for index in board.values() for row in index.values()]
    health = [
        row[key] for row in attempts if row["status"] == "passed"
        for key in ("health_before", "health_after") if key in row
    ]
    coverage = {
        "registered":
            len(cases),
        "cmodel_cases_passed":
            sum(
                all(s == "passed"
                    for s in row["cmodel_statuses"])
                for row in primary
                if row["backend"] == row["registered_model"]),
        "board_panel":
            sum(case["board_panel"] for case in cases.values()),
        "board_cases_measured":
            len({row["case"] for row in measured_panel}),
        "board_families_measured":
            len({row["family"] for row in measured_panel}),
        "board_scopes":
            dict(
                Counter(row["scope"]
                        for row in measured_panel
                        if row["backend"] == row["registered_model"])),
        "additional_board_cases_measured":
            len({row["case"] for row in measured} - {row["case"] for row in measured_panel}),
        "board_cases_measured_total":
            len({row["case"] for row in measured}),
        "board_scopes_total":
            dict(
                Counter(
                    row["scope"] for row in measured if row["backend"] == row["registered_model"])),
        "board_dates":
            sorted({day for row in rows for day in row.get("board_dates", [])}),
        "valid_board_timing_samples":
            sum(row.get("sample_count", 0) for row in rows),
        "invalidated_infrastructure_events":
            sum(row["status"] == "infrastructure_error" for row in attempts),
        "monitored_pcie_links":
            sorted({
                f"{row['pcie_link_speed'].capitalize()} {row['pcie_link_width']}" for row in health
                if "pcie_link_speed" in row and "pcie_link_width" in row
            }),
        "monitored_clocks_mhz":
            sorted({int(row["tpu_clk"].removesuffix("M")) for row in health}),
        "monitored_temperatures_c":
            sorted({int(row["chip_temp"].removesuffix("C")) for row in health}),
    }
    backends = {
        backend: sorted({row["case"] for row in measured if row["backend"] == backend})
        for backend in sorted({row["backend"] for row in rows})
    }
    sample_counts = {}
    for scope in (("resident",) if timing_profile == "device" else ("resident", "complete")):
        counts = {
            (plan[f"{scope}_warmups"], plan[f"{scope}_repeats"]) for plan in sampling.values()
        }
        if len(counts) == 1:
            warmups, repeats = counts.pop()
            sample_counts["device" if timing_profile == "device" and scope ==
                          "resident" else scope] = {
                              "warmups": warmups,
                              "repeats": repeats
                          }
    return {
        "identity_sha256": identity,
        "sdk": Path(provenance["identity"]["sdk"]).name,
        "pcie_blocks": blocks,
        "coverage": coverage,
        "sampling": sample_counts,
        "backend_cases": {
            k: len(v) for k, v in backends.items()
        },
        "rows": rows,
        "paired_gemm": paired,
        "paired_gemm_by_backend": paired_by_backend
    }


def _status(row):
    history = row["pcie_statuses"].values()
    statuses = {status for group in history for status in group}
    latest = next((group for group in reversed(history) if set(group) != {"untested"}), ())
    notes = []
    completed = max((group.count("passed") for group in history), default=0)
    if completed:
        notes.append(
            f"Only {completed} of {len(row['cmodel_statuses'])} seeds completed in one batch")
    failures = statuses - {"passed", "untested", "pending", "batch_stopped"}
    for status in sorted(failures):
        if status == "infrastructure_error" and row.get("pcie_worker_timeout_or_cleanup_failure"):
            notes.append("PCIe worker timed out or failed to exit")
        else:
            notes.append(BOARD_STATUS_NAMES.get(status, status))
    if not failures and "batch_stopped" in latest:
        notes.append(BOARD_STATUS_NAMES["batch_stopped"])
    if notes:
        return ", ".join(notes)
    model = set(row["cmodel_statuses"])
    if model == {"passed"}:
        return "PCIe measurement pending" if "pending" in latest else "No PCIe run"
    if model - {"passed", "untested"}:
        return "CModel validation failed"
    return "CModel validation incomplete"


def _paired_blocks(backends):
    tk, rv = (backends[name].get("block_medians_us", {}) for name in BACKEND_NAMES)
    return tk.keys() & rv.keys()


def render(result, *, output_dir=None):
    """Show both backends for every configuration, including unfinished runs."""
    # Redirected reports traditionally use paths relative to docs/EVALUATIONS.md.
    base = output_dir if output_dir is not None else ROOT / "docs"
    catalog = os.path.relpath(ROOT / "catalog/README.md", base)
    design = os.path.relpath(ROOT / "docs/DESIGN.md", base)
    rows = result["rows"]
    coverage = result["coverage"]
    groups = {}
    for row in rows:
        group = groups.setdefault(row["family"], {})
        backends = group.setdefault((row["case"], row["schedule"]), {})
        backends[row["backend"]] = row
    lines = [
        "# BM1690E operator latency", "",
        "Each row compares TPU-Kernel and RV Tensor (RV) on the same workload and schedule.", "",
        f"[Workload catalog]({catalog}) · [Timing methodology]({design}#timing-methods)"
    ]
    if coverage["board_dates"]:
        sdk = result["sdk"].removeprefix("ppl_v")
        environment = [f"PPL SDK {sdk}"]
        environment.extend(f"PCIe {link}" for link in coverage["monitored_pcie_links"])
        environment.extend(f"{clock} MHz TPU clock" for clock in coverage["monitored_clocks_mhz"])
        lines.extend(["", ", ".join(environment) + "."])
    scopes = {row["scope"] for row in rows}
    unit, divisor = ("µs", 1) if scopes == {"device"} else ("ms", 1000)
    for scope in sorted(scopes):
        lines.extend(["", SCOPE_NOTES[scope]])
    if any(not _paired_blocks(backends)
           for group in groups.values()
           for backends in group.values()):
        lines.extend([
            "",
            "Some cases lack a pair of measurements from the same batch. See the table for details."
        ])
    mixed = len(scopes) > 1
    scope_head = " Timing scope |" if mixed else ""
    scope_rule = " --- |" if mixed else ""
    for family, group in groups.items():
        lines.extend(
            ["", f"## {FAMILY_NAMES[family]}", "", f"[Shapes and data types]({catalog}#{family})"])
        if any(schedule == "wide_k" for _, schedule in group):
            lines.extend([
                "",
                "For cases with two schedules, the default K tile spans 128 elements. The alternate tile spans 256."
            ])
        lines.extend([
            "", f"| Case ID |{scope_head} TPU-Kernel ({unit}) | RV ({unit}) |",
            f"| --- |{scope_rule} ---: | ---: |"
        ])
        for (case, schedule), backends in group.items():
            label = f"`{case}`"
            if schedule != "default":
                label += f" ({SCHEDULE_NAMES[schedule]})"
            tk, rv = (backends[backend] for backend in BACKEND_NAMES)
            tk_times, rv_times = (row.get("block_medians_us", {}) for row in (tk, rv))
            shared = _paired_blocks(backends)
            cells = []
            for row, times in ((tk, tk_times), (rv, rv_times)):
                if shared:
                    latency = median(times[block] for block in shared)
                    cells.append(f"{latency / divisor:.3f}")
                elif times:
                    note = " (different batches)" if tk_times and rv_times else ""
                    cells.append(f"{row['median_us'] / divisor:.3f}{note}")
                else:
                    cells.append(_status(row))
            scope_cell = f" {SCOPE_NAMES[tk['scope']]} |" if mixed else ""
            lines.append(f"| {label} |{scope_cell} {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def board_blocks(directory):
    # A block has a plan before the first worker writes an index entry.
    return sorted({
        int(path.stem.rsplit("-", 1)[1])
        for pattern in ("pcie-plan-*.json", "pcie-index-*.json")
        for path in directory.glob(pattern)
    })


def main():
    parser = argparse.ArgumentParser(prog="python -m tpu_benchmark.reporting", description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="run directory passed to --out")
    parser.add_argument(
        "--blocks", nargs="*", type=int, help="select PCIe batch IDs (default: all batches)")
    format_group = parser.add_mutually_exclusive_group()
    format_group.add_argument(
        "--markdown",
        type=Path,
        metavar="FILE",
        help="save a Markdown report with links relative to FILE")
    format_group.add_argument("--json", action="store_true", help="print results as JSON")
    format_group.add_argument(
        "--catalog", action="store_true", help="print the workload catalog as Markdown")
    format_group.add_argument("--paired", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    cases = workloads()
    if args.catalog:
        print(inventory(cases), end="")
        return
    if args.directory is None:
        parser.error("provide a run directory")
    blocks = args.blocks if args.blocks is not None else board_blocks(args.directory)
    result = measure(args.directory, cases, blocks)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.markdown:
        args.markdown.write_text(render(result, output_dir=args.markdown.parent), encoding="utf-8")
    else:
        print(render(result), end="")


if __name__ == "__main__":
    main()
