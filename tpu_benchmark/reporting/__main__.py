"""Recompute per-shape coverage and timing from immutable benchmark receipts."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
import tarfile
from zoneinfo import ZoneInfo

from ..catalog import definitions, workloads
from . import FAMILY_NAMES


# The two timing boundaries, named after what the clock covers.
SCOPE_NAMES = {"resident": "输入在板上", "complete": "主机输入到输出"}
SCOPE_NOTES = {
    "resident": "输入预先放在板上，从发起设备调用计到等待完成。",
    "complete": "从给定的主机张量计到取回单个算子的输出，包含主机编排、模块装卸和传输。",
}
BACKEND_NAMES = {"tpukernel": "TPU-Kernel", "rv": "RV"}
SCHEDULE_NAMES = {"default": "基线", "wide_k": "K256"}
BOARD_STATUS_NAMES = {
    "cmodel_gate_missing_or_failed": "CModel 验收缺失或失败",
    "error": "执行异常",
    "infrastructure_error": "设备环境中断",
    "interrupted_unindexed": "采集进程中断",
    "unsupported": "后端不支持",
    "worker_exit_failed": "执行进程失败",
    "wrong_output": "输出不符",
}


def read(path):
    return json.loads(path.read_bytes())


def geometry(shape):
    return ", ".join(f"{key}={value}" for key, value in shape.items())


def inventory(cases):
    groups = definitions()["families"]
    lines = ["# 工作负载目录", "", "运行时将表中的配置 ID 传给 `--case`。"
             "登记的后端与计时起止点对应历史实板记录。用 `--backend both` 采集两后端的用时。"
             "`--panel` 选用首轮的 113 个配置。"
             "形状来源、原始 trace 轴和版本随配置登记。[配置清单](workloads.jsonl) · "
             "[算子定义](definitions.json) · [逐算子用时](../EVALUATIONS.md)", "",
             "| 算子 | 类型 / 用途 | 登记配置 | 首轮实板计划 |", "| --- | --- | ---: | ---: |"]
    for family, spec in groups.items():
        selected = [x for x in cases.values() if x["family"] == family]
        lines.append(f"| [{FAMILY_NAMES[family]}](#{family}) | {spec['level']} / {spec['tier']} | "
                     f"{len(selected)} | {sum(x['board_panel'] for x in selected)} |")
    for family in groups:
        lines.extend(["", f"## {family}", "",
                      "| 配置 ID | 形状 | 精度 | 来源 | 登记后端 | 计时起止 | 首轮计划 |",
                      "| --- | --- | --- | --- | --- | --- | --- |"])
        for case in cases.values():
            if case["family"] != family:
                continue
            origin = case["origin"]
            source = origin.get("definition", origin.get("collection", origin["kind"]))
            panel = "是" if case["board_panel"] else "补测"
            lines.append(f"| `{case['id']}` | {geometry(case['shape'])} | {case['precision']} | "
                         f"{source} | {BACKEND_NAMES[case['model']]} | {SCOPE_NAMES[case['scope']]} | {panel} |")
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
    if len(index) != len(rows) or any(row["runtime"] != runtime or
                                      (block is not None and row["block"] != block) for row in rows):
        raise ValueError(f"duplicate or mislabeled entries in {path}")
    return index


def good(task, directory, identity, runtime, cases):
    if task is None or task["status"] != "passed" or task.get("returncode") != 0:
        return None
    case, schedule, seed, backend = entry_key(task, cases)
    mode = "cmodel" if runtime == "cmodel" else f"pcie-{task['block']}"
    location = attempt_path(directory, case, schedule, seed, backend, cases, mode)
    result = read(location / "receipt.json")
    if (result["status"], result["runtime"], entry_key(result, cases), result["identity_sha256"]) != (
            "passed", runtime, entry_key(task, cases), identity):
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


def backends_for(case, strategy, indexes):
    """Backends with at least one attempt for this config, the registered one first."""
    found = {key[3] for index in indexes for key in index
             if key[0] == case["id"] and key[1] == strategy}
    if not found:
        return [case["model"]]
    head = [case["model"]] if case["model"] in found else []
    return head + sorted(found - {case["model"]})


def measure(directory, cases, blocks):
    provenance = read(directory / "provenance.json")
    identity = provenance["sha256"]
    if sha256(json.dumps(provenance["identity"], sort_keys=True).encode()).hexdigest() != identity:
        raise ValueError("run identity differs from its registered fingerprint")
    timing_profile = provenance["identity"].get("timing", "registered")
    if timing_profile not in ("registered", "call"):
        raise ValueError("unknown timing profile in the run identity")
    if len(set(blocks)) != len(blocks):
        raise ValueError("select distinct board blocks")
    cmodel = read_index(directory / "cmodel-index.json", "cmodel", cases)
    board = {}
    sampling = {}
    for block in blocks:
        index = read_index(directory / f"pcie-index-{block}.json", "pcie", cases, block)
        plan = read(directory / f"pcie-plan-{block}.json")
        if plan.get("timing", "registered") != timing_profile:
            raise ValueError(f"timing profile differs in block {block}")
        # Plans predate the backend dimension: their tasks are (case, schedule, seed).
        registered = [tuple(t) + (cases[t[0]]["model"],) if len(t) == 3 else tuple(t)
                      for t in plan["tasks"]]
        if list(index) != registered[:len(index)]:
            raise ValueError(f"board index differs from its registered order in block {block}")
        board[block] = index
        sampling[block] = plan["sampling"]
    indexes = [cmodel, *board.values()]
    seeds = definitions()["seeds"]
    rows = []
    paired = []
    for case in cases.values():
        scope = "complete" if timing_profile == "call" else case["scope"]
        per_backend = {}
        fixture_hashes = {}
        for strategy in case.get("schedules", ["default"]):
            for backend in backends_for(case, strategy, indexes):
                keys = [(case["id"], strategy, seed, backend) for seed in seeds]
                functional = [good(cmodel.get(key), directory, identity, "cmodel", cases) for key in keys]
                for seed, receipt in zip(seeds, functional, strict=True):
                    if receipt is None:
                        continue
                    hashes = (receipt["input_sha256"], receipt["reference_sha256"])
                    if receipt["scope"] != scope or fixture_hashes.setdefault(seed, hashes) != hashes:
                        raise ValueError(f"timing or inputs differ for {case['id']} seed {seed}")
                series = {}
                days = set()
                observation = {"case": case["id"], "family": case["family"], "schedule": strategy,
                               "shape": case["shape"], "precision": case["precision"],
                               "scope": scope, "model": backend, "backend": backend,
                               "registered_model": case["model"], "board_panel": case["board_panel"],
                               "cmodel_statuses": [cmodel.get(key, {}).get("status", "untested")
                                                   for key in keys],
                               "pcie_statuses": {}}
                nrmse = [output["nrmse"] for receipt in functional if receipt
                         for output in receipt["initial"]["outputs"].values() if output.get("nrmse") is not None]
                if nrmse:
                    observation["cmodel_max_nrmse"] = max(nrmse)
                for block, items in board.items():
                    observation["pcie_statuses"][str(block)] = [
                        items.get(key, {}).get("status", "untested") for key in keys]
                    timed = [good(items.get(key), directory, identity, "pcie", cases) for key in keys]
                    if not all(timed):
                        continue
                    for gate, receipt in zip(functional, timed, strict=True):
                        if gate is None or any(gate[field] != receipt[field]
                                               for field in ("input_sha256", "reference_sha256")):
                            raise ValueError(f"board run lost the matching CModel gate for {keys}")
                        if receipt["scope"] != scope:
                            raise ValueError("the runtime boundary or backend differs from the attempt")
                        if (len(receipt["sample_us"]), receipt["warmups"]) != (
                                sampling[block][f"{scope}_repeats"], sampling[block][f"{scope}_warmups"]):
                            raise ValueError(f"sample counts differ from the registered plan in block {block}")
                        if receipt.get("artifact"):
                            if gate["artifact"]["validated_sources"] != receipt["artifact"]["validated_sources"]:
                                raise ValueError("native source identity changed")
                        elif gate["sources"] != receipt["sources"]:
                            raise ValueError("staged source identity changed")
                    series[block] = [item["sample_us"] for item in timed]
                    days.update(datetime.fromisoformat(items[key]["started_utc"]).astimezone(
                        ZoneInfo("Asia/Shanghai")).date().isoformat() for key in keys
                        if "started_utc" in items[key])
                if series:
                    mids = {block: [median(sample) for sample in inputs]
                            for block, inputs in series.items()}
                    observations = [time for per_seed in series.values()
                                    for sample in per_seed for time in sample]
                    timing = median(median(m) for m in mids.values())
                    observation.update(
                        blocks=len(mids), sample_count=len(observations), median_us=timing,
                        p10_us=quantile(observations, 0.10), p90_us=quantile(observations, 0.90),
                        block_medians_us={b: median(values) for b, values in mids.items()},
                        board_dates=sorted(days))
                    if case["family"] == "gemm":
                        s = case["shape"]
                        observation["useful_tflop_s"] = 2 * s["M"] * s["N"] * s["K"] / timing / 1e6
                    if case["family"] == "row_gather":
                        s = case["shape"]
                        itemsize = 4 if case["precision"] == "fp32" else 2
                        observation["selected_output_gb_s"] = s["M"] * s["D"] * itemsize / timing / 1000
                    per_backend.setdefault(backend, {})[strategy] = mids
                rows.append(observation)
        for backend, strategies in per_backend.items():
            if "default" in strategies and "wide_k" in strategies:
                c, w = strategies["default"], strategies["wide_k"]
                ratios = {b: [t0 / t1 for t0, t1 in zip(c[b], w[b], strict=True)]
                          for b in c.keys() & w.keys()}
                if ratios:
                    centers = [median(values) for values in ratios.values()]
                    paired.append({"case": case["id"], "backend": backend, "blocks": len(ratios),
                                   "seed_speedups": ratios,
                                   "matched_median_us": {"default": median(median(c[b]) for b in ratios),
                                                         "wide_k": median(median(w[b]) for b in ratios)},
                                   "speedup": median(centers),
                                   "observed_range": [min(centers), max(centers)]})
    # paired_gemm keeps its published shape for the registered backend; the per-backend
    # map also covers a second backend measured against the same inputs.
    paired_by_backend = {}
    for entry in paired:
        paired_by_backend.setdefault(entry["backend"], []).append(entry)
    paired = [{key: value for key, value in entry.items() if key != "backend"}
              for entry in paired if entry["backend"] == cases[entry["case"]]["model"]]
    primary = [row for row in rows if row["schedule"] == "default"]
    measured = [row for row in primary if "median_us" in row]
    measured_panel = [row for row in measured if row["board_panel"]]
    attempts = [row for index in board.values() for row in index.values()]
    health = [row[key] for row in attempts if row["status"] == "passed"
              for key in ("health_before", "health_after") if key in row]
    coverage = {
        "registered": len(cases),
        "cmodel_cases_passed": sum(all(s == "passed" for s in row["cmodel_statuses"])
                                   for row in primary if row["backend"] == row["registered_model"]),
        "board_panel": sum(case["board_panel"] for case in cases.values()),
        "board_cases_measured": len({row["case"] for row in measured_panel}),
        "board_families_measured": len({row["family"] for row in measured_panel}),
        "board_scopes": dict(Counter(row["scope"] for row in measured_panel
                                     if row["backend"] == row["registered_model"])),
        "additional_board_cases_measured":
            len({row["case"] for row in measured} - {row["case"] for row in measured_panel}),
        "board_cases_measured_total": len({row["case"] for row in measured}),
        "board_scopes_total": dict(Counter(row["scope"] for row in measured
                                           if row["backend"] == row["registered_model"])),
        "board_dates": sorted({day for row in rows for day in row.get("board_dates", [])}),
        "valid_board_timing_samples": sum(row.get("sample_count", 0) for row in rows),
        "invalidated_infrastructure_events": sum(row["status"] == "infrastructure_error"
                                                 for row in attempts),
        "monitored_clocks_mhz": sorted({int(row["tpu_clk"].removesuffix("M")) for row in health}),
        "monitored_temperatures_c": sorted({int(row["chip_temp"].removesuffix("C")) for row in health}),
    }
    backends = {backend: sorted({row["case"] for row in measured if row["backend"] == backend})
                for backend in sorted({row["backend"] for row in rows})}
    sample_counts = {}
    for scope in ("resident", "complete"):
        counts = {(plan[f"{scope}_warmups"], plan[f"{scope}_repeats"]) for plan in sampling.values()}
        if len(counts) == 1:
            warmups, repeats = counts.pop()
            sample_counts[scope] = {"warmups": warmups, "repeats": repeats}
    return {"identity_sha256": identity, "pcie_blocks": blocks, "coverage": coverage,
            "sampling": sample_counts,
            "backend_cases": {k: len(v) for k, v in backends.items()},
            "rows": rows, "paired_gemm": paired,
            "paired_gemm_by_backend": paired_by_backend}


def _status(row):
    """How far this config got, in words, over both the CModel and the board attempts."""
    board = {status for group in row["pcie_statuses"].values() for status in group
             if status != "untested"}
    model = set(row["cmodel_statuses"])
    failed = sorted((board | model) - {"passed", "untested"})
    notes = [BOARD_STATUS_NAMES.get(status, status) for status in failed]
    if "median_us" in row:
        label = "已实测"
    elif model == {"passed"}:
        label = "CModel 通过，待实测"
    elif failed:
        label = "编译/数值失败"
    else:
        label = "未测"
    if not notes:
        return label
    return f"{label}（另有{'、'.join(notes)}）" if label == "已实测" else f"{label}（{'、'.join(notes)}）"


def render(result):
    """Show the recorded timing boundary with each operator configuration."""
    rows = result["rows"]
    coverage = result["coverage"]
    measured = sum("median_us" in row for row in rows)
    lines = [
        "# BM1690E 逐算子用时", "",
        f"{coverage['board_cases_measured_total']} 个配置有实板用时，"
        f"按后端与调度共 {measured} 条记录。"
        f"原始计时样本共 {coverage['valid_board_timing_samples']:,} 个。",
        "",
        "历史记录使用两种计时起止点。" + SCOPE_NOTES["resident"] + SCOPE_NOTES["complete"],
        "",
        "同一配置沿用登记的计时起止点。旧表的横杠表示该配置只采了另一种起止点。"
        "时延按毫秒给出。[计时方法](docs/DESIGN.md#计时方法)",
    ]
    for family, name in FAMILY_NAMES.items():
        group = [row for row in rows if row["family"] == family]
        if not group:
            continue
        lines.extend(["", f"## {family}", "", f"[{name} 的形状和精度](catalog/README.md#{family})", "",
                      "| 配置 | 后端 | 计时起止 | 用时（毫秒） |",
                      "| --- | --- | --- | ---: |"])
        for row in group:
            label = f"`{row['case']}`"
            if row["schedule"] != "default":
                label += f"（{SCHEDULE_NAMES[row['schedule']]}）"
            latency = f"{row['median_us'] / 1000:.3f}" if "median_us" in row else _status(row)
            lines.append(f"| {label} | {BACKEND_NAMES[row['backend']]} | "
                         f"{SCOPE_NAMES[row['scope']]} | {latency} |")
    return "\n".join(lines) + "\n"


def render_paired(result):
    """Show board attempts by case, matching measured blocks between backends."""
    grouped = {}
    for row in result["rows"]:
        grouped.setdefault((row["family"], row["case"], row["schedule"]), {})[row["backend"]] = row
    order = {family: index for index, family in enumerate(FAMILY_NAMES)}
    sampled = [
        (family, case, schedule, backends)
        for (family, case, schedule), backends in grouped.items()
        if len(backends) == 2 and any(
            status != "untested"
            for row in backends.values()
            for statuses in row["pcie_statuses"].values()
            for status in statuses
        )
    ]
    sampled.sort(key=lambda item: (order[item[0]], item[1], item[2]))
    lines = ["# BM1690E 双后端用时", ""]
    if not sampled:
        return "\n".join([*lines, "尚未采集双后端实板用时。", ""])

    scopes = {row["scope"] for *_, backends in sampled for row in backends.values()}
    mixed = len(scopes) > 1
    for scope in sorted(scopes):
        lines.append(SCOPE_NOTES[scope])
    lines.append("")
    plan = result.get("sampling", {}).get(next(iter(scopes))) if not mixed else None
    if plan:
        lines.append(f"每份输入预热 {plan['warmups']} 次、计时 {plan['repeats']} 次。"
                     "将每份输入的读数排序后取中间值，再把两份输入的结果等权平均。")
    lines.extend(["两后端使用同一配置与输入。数值来自两侧均完成的采集块。CModel 用于数值验收。", ""])

    scope_head = " 计时起止 |" if mixed else ""
    scope_rule = " --- |" if mixed else ""
    lines.extend([f"| 算子 | 配置 |{scope_head} TPU-Kernel（毫秒） | RV（毫秒） |",
                  f"| --- | --- |{scope_rule} ---: | ---: |"])
    for family, case, schedule, backends in sampled:
        tk, rv = (backends[name] for name in ("tpukernel", "rv"))
        scope = tk["scope"]
        tk_times, rv_times = (row.get("block_medians_us", {}) for row in (tk, rv))
        blocks = tk_times.keys() & rv_times.keys()
        if blocks and scope == rv["scope"]:
            tk_cell = f"{median(tk_times[block] for block in blocks) / 1000:.3f}"
            rv_cell = f"{median(rv_times[block] for block in blocks) / 1000:.3f}"
        elif tk_times and rv_times:
            tk_cell = rv_cell = "待同批次采集" if scope == rv["scope"] else "起止点不同"
        else:
            tk_cell, rv_cell = (_status(row) for row in (tk, rv))
        config = f"[{case}](catalog/README.md#{family})"
        if schedule != "default":
            config += f"（{SCHEDULE_NAMES[schedule]}）"
        scope_cell = f" {SCOPE_NAMES[scope]} |" if mixed else ""
        lines.append(f"| {FAMILY_NAMES[family]} | {config} |{scope_cell} {tk_cell} | {rv_cell} |")
    return "\n".join(lines) + "\n"


def render_release(current, history):
    paired = render_paired(current).split("\n\n", 1)[1].strip()
    historical = render(history).split("\n\n", 1)[1].strip().splitlines()
    historical = [f"#{line}" if line.startswith("## ") else line for line in historical]
    cases = {}
    accepted = 0
    for row in current["rows"]:
        accepted += row["cmodel_statuses"].count("passed")
        if row["schedule"] == "default" and all(s == "passed" for s in row["cmodel_statuses"]):
            cases.setdefault(row["case"], set()).add(row["backend"])
    dual_cases = sum(len(backends) == 2 for backends in cases.values())
    coverage = current["coverage"]
    lines = ["# BM1690E 逐算子用时", "",
             f"CModel 在两后端均通过的配置有 {dual_cases} 个，"
             f"共通过 {accepted} 次数值验收（含额外的 GEMM 调度）。"
             f"本轮实板采集覆盖 {coverage['board_cases_measured_total']} 个代表配置，"
             f"共 {coverage['valid_board_timing_samples']:,} 个计时样本。"
             "[双后端回执](evidence/paired-receipts.tar.gz)", "",
             "## 双后端用时", "", paired, "",
             "## 历史实板用时", "", *historical, "",
             "[历史回执](evidence/historical-receipts.tar.gz)", ""]
    return "\n".join(lines)


def archive(directory, output, blocks, cases):
    """Keep raw numerical/timing receipts and the plans needed to recompute the tables."""
    with tarfile.open(output, "x:gz") as tar:
        tar.add(directory / "provenance.json", arcname="provenance.json")
        for filename in ("board-recovery.json", "board-extension.json", "board-extension-recovery.json",
                         "cmodel-comparison.json"):
            metadata = directory / filename
            if metadata.is_file():
                tar.add(metadata, arcname=filename)
        attempts = {}
        for name in ("cmodel-index.json", *(f"pcie-index-{block}.json" for block in blocks)):
            tar.add(directory / name, arcname=name)
            for task in read(directory / name):
                mode = "cmodel" if task["runtime"] == "cmodel" else f"pcie-{task['block']}"
                path = attempt_path(directory, task["case"], task["schedule"], task["seed"],
                                    entry_key(task, cases)[3], cases, mode)
                attempts[path] = task["status"]
        for block in blocks:
            path = directory / f"pcie-plan-{block}.json"
            tar.add(path, arcname=path.name)
        modes = {"cmodel", *(f"pcie-{block}" for block in blocks)}
        receipts = {p.parent for p in (directory / "runs").rglob("receipt.json") if p.parent.name in modes}
        for path in sorted(attempts.keys() | receipts):
            artifacts = ("kernel.c", "kernel.cpp", "kernel.h", "build.json", "command-epoch-audit.json")
            if attempts.get(path) != "passed":
                artifacts = ("stderr.log", "stdout.log")
            for name in ("receipt.json", *artifacts):
                artifact = path / name
                if artifact.is_file():
                    tar.add(artifact, arcname=artifact.relative_to(directory))


def board_blocks(directory):
    return sorted(int(path.stem.removeprefix("pcie-index-")) for path in directory.glob("pcie-index-*.json"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--blocks", nargs="*", type=int, help="select board blocks; omit to read all indexed blocks")
    format_group = parser.add_mutually_exclusive_group()
    format_group.add_argument("--json", action="store_true")
    format_group.add_argument("--catalog", action="store_true")
    format_group.add_argument("--paired", action="store_true",
                              help="render one table comparing both backends on the same inputs")
    format_group.add_argument("--history", type=Path,
                              help="combine the paired run with historical timing receipts")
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
        blocks = board_blocks(args.directory)
    result = measure(args.directory, cases, blocks)
    if args.archive:
        archive(args.directory, args.archive, blocks, cases)
    if args.json:
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.paired:
        print(render_paired(result), end="")
    elif args.history:
        history = measure(args.history, cases, board_blocks(args.history))
        print(render_release(result, history), end="")
    else:
        print(render(result), end="")


if __name__ == "__main__":
    main()
