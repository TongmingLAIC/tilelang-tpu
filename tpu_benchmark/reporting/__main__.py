"""Recompute per-shape coverage and timing from immutable benchmark receipts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import tarfile

from ..catalog import definitions, workloads


def read(path):
    return json.loads(path.read_bytes())


def geometry(shape):
    return ", ".join(f"{key}={value}" for key, value in shape.items())


def inventory(cases):
    lines = ["# 公开工作负载表", "", "每行固定计算合同、精度、形状及计时边界。"
             "原始 trace 轴、统一样本和来源记录见[登记清单](workloads.jsonl)。", "",
             "| 算子 | 分级 | 公开配置 | 预定实板配置 |", "| --- | --- | ---: | ---: |"]
    groups = definitions()["families"]
    for family, spec in groups.items():
        selected = [x for x in cases.values() if x["family"] == family]
        lines.append(f"| {family} | {spec['level']} / {spec['tier']} | "
                     f"{len(selected)} | {sum(x['board_panel'] for x in selected)} |")
    for family in groups:
        lines.extend(["", f"## {family}", "", "| ID | 形状 | 精度 | 来源 | 后端 | 计时边界 | 实板面板 |",
                      "| --- | --- | --- | --- | --- | --- | --- |"])
        for case in cases.values():
            if case["family"] != family:
                continue
            origin = case["origin"]
            source = origin.get("definition", origin.get("collection", origin["kind"]))
            panel = "是" if case["board_panel"] else "—"
            lines.append(f"| `{case['id']}` | {geometry(case['shape'])} | {case['precision']} | "
                         f"{source} | {case['model']} | {case['scope']} | {panel} |")
    return "\n".join(lines) + "\n"


def entry_key(row):
    return row["case"], row["schedule"], row["seed"]


def read_index(path, runtime, block=None):
    rows = read(path)
    index = {entry_key(row): row for row in rows}
    if len(index) != len(rows) or any(row["runtime"] != runtime or
                                      (block is not None and row["block"] != block) for row in rows):
        raise ValueError(f"duplicate or mislabeled entries in {path}")
    return index


def good(task, directory, identity, runtime):
    if task is None or task["status"] != "passed" or task.get("returncode") != 0:
        return None
    case, schedule, seed = entry_key(task)
    mode = "cmodel" if runtime == "cmodel" else f"pcie-{task['block']}"
    location = directory / "runs" / case / schedule / f"seed-{seed}" / mode
    result = read(location / "receipt.json")
    if (result["status"], result["runtime"], entry_key(result), result["identity_sha256"]) != (
            "passed", runtime, entry_key(task), identity):
        raise ValueError(f"receipt identity mismatch for {task}")
    if result["block"] != task["block"]:
        raise ValueError(f"worker receipt has a different block for {task}")
    for name, digest in result.get("artifact", {}).get("validated_sources", {}).items():
        if sha256((location / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"generated source differs from its receipt in {location}: {name}")
    if not result["initial"]["passed"]:
        raise ValueError(f"numerical acceptance failed for {task}")
    if runtime == "cmodel" and "sample_us" in result:
        raise ValueError("CModel receipts must be correctness-only")
    if runtime == "pcie" and (not result["final"]["passed"] or not result["sample_us"] or any(
            not math.isfinite(t) or t <= 0 for t in result["sample_us"])):
        raise ValueError(f"invalid timed result for {task}")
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
    if len(set(blocks)) != len(blocks):
        raise ValueError("select distinct board blocks")
    cmodel = read_index(directory / "cmodel-index.json", "cmodel")
    board = {}
    sampling = {}
    for block in blocks:
        index = read_index(directory / f"pcie-index-{block}.json", "pcie", block)
        plan = read(directory / f"pcie-plan-{block}.json")
        if list(index) != [tuple(t) for t in plan["tasks"]][:len(index)]:
            raise ValueError(f"board index differs from its registered order in block {block}")
        board[block] = index
        sampling[block] = plan["sampling"]
    seeds = definitions()["seeds"]
    rows = []
    paired = []
    for case in cases.values():
        base_rows = {}
        for strategy in case.get("schedules", ["default"]):
            keys = [(case["id"], strategy, seed) for seed in seeds]
            functional = [good(cmodel.get(key), directory, identity, "cmodel") for key in keys]
            series = {}
            observation = {"case": case["id"], "family": case["family"], "schedule": strategy,
                           "shape": case["shape"], "precision": case["precision"], "scope": case["scope"],
                           "model": case["model"], "board_panel": case["board_panel"],
                           "cmodel_statuses": [cmodel.get(key, {}).get("status", "untested") for key in keys],
                           "pcie_statuses": {}}
            nrmse = [output["nrmse"] for receipt in functional if receipt
                     for output in receipt["initial"]["outputs"].values() if output.get("nrmse") is not None]
            if nrmse:
                observation["cmodel_max_nrmse"] = max(nrmse)
            for block, items in board.items():
                observation["pcie_statuses"][str(block)] = [
                    items.get(key, {}).get("status", "untested") for key in keys]
                timed = [good(items.get(key), directory, identity, "pcie") for key in keys]
                if not all(timed):
                    continue
                for gate, receipt in zip(functional, timed, strict=True):
                    if gate is None or any(gate[field] != receipt[field]
                                           for field in ("input_sha256", "reference_sha256")):
                        raise ValueError(f"board run lost the matching CModel gate for {keys}")
                    if receipt["scope"] != case["scope"] or receipt["model"] != case["model"]:
                        raise ValueError("the runtime boundary differs from the workload registration")
                    scope = case["scope"]
                    if (len(receipt["sample_us"]), receipt["warmups"]) != (
                            sampling[block][f"{scope}_repeats"], sampling[block][f"{scope}_warmups"]):
                        raise ValueError(f"sample counts differ from the registered plan in block {block}")
                    if receipt.get("artifact"):
                        if gate["artifact"]["validated_sources"] != receipt["artifact"]["validated_sources"]:
                            raise ValueError("native source identity changed")
                    elif gate["sources"] != receipt["sources"]:
                        raise ValueError("staged source identity changed")
                series[block] = [item["sample_us"] for item in timed]
            if series:
                mids = {block: [median(sample) for sample in inputs] for block, inputs in series.items()}
                observations = [time for per_seed in series.values() for sample in per_seed for time in sample]
                timing = median(median(m) for m in mids.values())
                observation.update(
                    blocks=len(mids), sample_count=len(observations), median_us=timing,
                    p10_us=quantile(observations, 0.10), p90_us=quantile(observations, 0.90),
                    block_medians_us={b: median(values) for b, values in mids.items()})
                if case["family"] == "gemm":
                    s = case["shape"]
                    observation["useful_tflop_s"] = 2 * s["M"] * s["N"] * s["K"] / timing / 1e6
                if case["family"] == "row_gather":
                    s = case["shape"]
                    itemsize = 4 if case["precision"] == "fp32" else 2
                    observation["selected_output_gb_s"] = s["M"] * s["D"] * itemsize / timing / 1000
                base_rows[strategy] = mids
            rows.append(observation)
        if "default" in base_rows and "wide_k" in base_rows:
            c, w = base_rows["default"], base_rows["wide_k"]
            ratios = {b: [t0 / t1 for t0, t1 in zip(c[b], w[b], strict=True)] for b in c.keys() & w.keys()}
            if ratios:
                centers = [median(values) for values in ratios.values()]
                paired.append({"case": case["id"], "blocks": len(ratios), "seed_speedups": ratios,
                               "matched_median_us": {"default": median(median(c[b]) for b in ratios),
                                                     "wide_k": median(median(w[b]) for b in ratios)},
                               "speedup": median(centers), "observed_range": [min(centers), max(centers)]})
    primary = [row for row in rows if row["schedule"] == "default"]
    measured = [row for row in primary if "median_us" in row]
    measured_panel = [row for row in measured if row["board_panel"]]
    attempts = [row for index in board.values() for row in index.values()]
    health = [row[key] for row in attempts if row["status"] == "passed"
              for key in ("health_before", "health_after") if key in row]
    coverage = {
        "registered": len(cases),
        "cmodel_cases_passed": sum(all(s == "passed" for s in row["cmodel_statuses"]) for row in primary),
        "board_panel": sum(case["board_panel"] for case in cases.values()),
        "board_cases_measured": len(measured_panel),
        "board_families_measured": len({row["family"] for row in measured_panel}),
        "board_scopes": dict(Counter(row["scope"] for row in measured_panel)),
        "additional_board_cases_measured": len(measured) - len(measured_panel),
        "valid_board_timing_samples": sum(row.get("sample_count", 0) for row in rows),
        "invalidated_infrastructure_events": sum(row["status"] == "infrastructure_error" for row in attempts),
        "monitored_clocks_mhz": sorted({int(row["tpu_clk"].removesuffix("M")) for row in health}),
        "monitored_temperatures_c": sorted({int(row["chip_temp"].removesuffix("C")) for row in health}),
    }
    return {"identity_sha256": identity, "pcie_blocks": blocks, "coverage": coverage,
            "rows": rows, "paired_gemm": paired}


def render(result):
    rows = result["rows"]
    primary = [r for r in rows if r["schedule"] == "default"]
    lines = ["# 工作负载执行覆盖和时延", "",
             "| 算子 | 登记 | CModel 双输入通过 | 实板计划 | 实板双输入计时 |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for family in definitions()["families"]:
        group = [r for r in primary if r["family"] == family]
        valid = sum(all(x == "passed" for x in r["cmodel_statuses"]) for r in group)
        lines.append(f"| {family} | {len(group)} | {valid} | {sum(r['board_panel'] for r in group)} | "
                     f"{sum(r['board_panel'] and 'median_us' in r for r in group)} |")
    lines.extend(["", "GEMM 的工作率按逻辑 FLOP 计算，gather 的工作率按选中输出的字节计算，两者均使用本行计时边界。", "",
                  "| 登记配置 | 调度 | 边界 | CModel | 最大 NRMSE | 实板状态 | 实板块/次数 | P50 (µs) | P10–P90 (µs) | 逻辑工作率 |",
                  "| --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: | ---: |"])
    for row in rows:
        counts = Counter(row["cmodel_statuses"])
        status = ", ".join(f"{n} {k}" for k, n in sorted(counts.items()))
        nrmse = f"{row['cmodel_max_nrmse']:.2e}" if "cmodel_max_nrmse" in row else "—"
        if "median_us" in row:
            sample = f"{row['blocks']} / {row['sample_count']}"
            timings = f"{row['median_us']:.3f} | {row['p10_us']:.3f}–{row['p90_us']:.3f}"
        else:
            sample, timings = "—", "— | —"
        attempted = {s for values in row["pcie_statuses"].values() for s in values if s != "untested"}
        if "passed" in attempted and "median_us" not in row:
            attempted.remove("passed")
            attempted.add("仅单输入通过")
        board = ", ".join(sorted(attempted)) or ("待测" if row["board_panel"] else "计划外")
        rate = "—"
        if "useful_tflop_s" in row:
            rate = f"{row['useful_tflop_s']:.3g} TFLOP/s"
        if "selected_output_gb_s" in row:
            rate = f"{row['selected_output_gb_s']:.3g} GB/s"
        lines.append(f"| `{row['case']}` | {row['schedule']} | {row['scope']} | {status} | {nrmse} | "
                     f"{board} | {sample} | {timings} | {rate} |")
    if result["paired_gemm"]:
        lines.extend(["", "## 同输入 GEMM 调度对照", "",
                      "| 配置 | 成对块 | K128 (µs) | K256 (µs) | K128/K256 | 块中位数观测范围 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in result["paired_gemm"]:
            low, high = row["observed_range"]
            times = row["matched_median_us"]
            lines.append(f"| `{row['case']}` | {row['blocks']} | {times['default']:.3f} | "
                         f"{times['wide_k']:.3f} | {row['speedup']:.3f}× | {low:.3f}–{high:.3f}× |")
    return "\n".join(lines) + "\n"


def archive(directory, output, blocks):
    """Keep raw numerical/timing receipts and the plans needed to recompute the tables."""
    with tarfile.open(output, "x:gz") as tar:
        tar.add(directory / "provenance.json", arcname="provenance.json")
        for filename in ("board-recovery.json", "cmodel-comparison.json"):
            metadata = directory / filename
            if metadata.is_file():
                tar.add(metadata, arcname=filename)
        attempts = {}
        for name in ("cmodel-index.json", *(f"pcie-index-{block}.json" for block in blocks)):
            tar.add(directory / name, arcname=name)
            for task in read(directory / name):
                mode = "cmodel" if task["runtime"] == "cmodel" else f"pcie-{task['block']}"
                path = directory / "runs" / task["case"] / task["schedule"] / f"seed-{task['seed']}" / mode
                attempts[path] = task["status"]
        for block in blocks:
            path = directory / f"pcie-plan-{block}.json"
            tar.add(path, arcname=path.name)
        modes = {"cmodel", *(f"pcie-{block}" for block in blocks)}
        receipts = {p.parent for p in (directory / "runs").rglob("receipt.json") if p.parent.name in modes}
        for path in sorted(attempts.keys() | receipts):
            artifacts = ("kernel.c", "kernel.cpp", "kernel.h", "build.json") if attempts.get(path) == "passed" else (
                "stderr.log", "stdout.log")
            for name in ("receipt.json", *artifacts):
                artifact = path / name
                if artifact.is_file():
                    tar.add(artifact, arcname=artifact.relative_to(directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--blocks", nargs="*", type=int, help="select board blocks; omit to read all indexed blocks")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--catalog", action="store_true")
    parser.add_argument("--archive", type=Path)
    args = parser.parse_args()
    cases = workloads()
    if args.catalog:
        print(inventory(cases), end="")
        return
    if args.directory is None:
        parser.error("provide a run directory")
    blocks = args.blocks
    if blocks is None:
        blocks = sorted(int(path.stem.removeprefix("pcie-index-")) for path in args.directory.glob("pcie-index-*.json"))
    result = measure(args.directory, cases, blocks)
    if args.archive:
        archive(args.directory, args.archive, blocks)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    else:
        print(render(result), end="")


if __name__ == "__main__":
    main()
