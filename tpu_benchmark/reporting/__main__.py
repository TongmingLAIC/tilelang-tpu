"""Recompute per-shape coverage and timing from immutable benchmark receipts."""
import argparse
from collections import Counter
from datetime import datetime
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import median
from zoneinfo import ZoneInfo

from ..catalog import definitions, workloads
from . import FAMILY_NAMES


SCOPE_NAMES = {"resident": "输入已在板上", "complete": "电脑输入到取回输出"}
SCOPE_NOTES = {
    "resident": "输入已放在板卡上，从发出运行指令计到等待这一调用完成。",
    "complete": "电脑上的输入已准备好，从调用算子计到取回结果。"
                "用时包含板卡程序的加载和卸载、数据传输及电脑端处理。",
}
BACKEND_NAMES = {"tpukernel": "TPU-Kernel", "rv": "RV"}
SCHEDULE_NAMES = {"default": "默认分块", "wide_k": "K 分块 256"}
PRECISION_NAMES = {
    "fp16": "FP16",
    "bf16": "BF16",
    "fp32": "FP32",
    "bf16_state_fp32": "BF16 输入，FP32 状态",
    "fp16_w4": "FP16 激活，4 位权重",
}
SHAPE_NOTES = {
    "gemm": "`M` 是输入行数，`N` 是输出列数，`K` 是每个输出元素累加的长度。",
    "rmsnorm": "`M` 是行数，`D` 是每行的元素数，`epsilon` 是归一化时防止除零的小常数。",
    "ffn": "`T` 是 token 数，`D` 是输入宽度，`I` 是中间层宽度。",
    "gqa_prefill": "`Lq` 和 `Lk` 分别是查询和键值的序列长度。"
                   "`Hq` 和 `Hkv` 是各自的头数，`D` 是每个头的宽度。"
                   "`mask` 允许查询读取当前位置及更早位置（`causal_suffix`）或整个序列（`full`）。",
    "paged_decode": "`lengths` 列出各请求缓存的 token 数，`P` 是每页容纳的 token 数，"
                    "`pool_pages` 是缓存总页数。`Hq` 和 `Hkv` 分别是查询头数和键值头数，"
                    "`D` 是每个头的宽度。页按顺序放置（`ordered`）或打乱位置（`scrambled`）。",
    "gdn": "`B` 是请求数，`T` 是每个请求的 token 数。"
           "`Hk` 和 `Hv` 分别是键头数和值头数，`Dk` 和 `Dv` 是对应的头宽度。",
    "moe": "`T` 是 token 数，`D` 和 `I` 是输入和中间层宽度。"
           "`E` 是专家总数，`K` 是每个 token 选择的专家数。"
           "各 token 分散到多个专家（`balanced`），或集中到少数专家（`hot`）。",
    "w4a16": "`M` 是输入行数，`N` 是输出列数，`K` 是每个输出元素累加的长度。"
             "沿 `K` 维每 `G` 个权重共用一组量化参数。",
    "conv2d": "`B` 是图像数，`Ci` 和 `Co` 是输入和输出通道数。"
              "`H`、`W` 是输入高宽，`R`、`S` 是卷积核高宽。"
              "`stride`、`pad` 和 `groups` 分别表示步长、填充和分组数。",
    "mla_decode": "`H` 是查询头数，`R` 和 `Dr` 分别是压缩分量和位置分量的宽度。"
                  "`P` 是每页容纳的 token 数，`lengths` 列出各请求的缓存长度，"
                  "`pool_pages` 是缓存总页数。`scale` 是注意力分数的缩放系数。"
                  "页按顺序放置（`ordered`）或打乱位置（`scrambled`）。",
    "csa_decode": "`H`、`D` 是注意力头数和头宽度，`Hi`、`Di` 是检索用的头数和头宽度。"
                  "`C` 是压缩缓存行数，`S` 记录压缩比例，`K` 是要取的缓存行数，"
                  "`W` 是局部窗口长度。全量检索（`full`）搜索整个缓存，"
                  "部分检索（`reindex`）从 `A` 个候选中选取，复用（`reuse`）直接使用已有的行号。"
                  "行号可以相邻（`clustered`）或均匀抽取（`uniform`）。",
    "msa_prefill": "`Lq`、`Lk` 分别是查询和键值的序列长度，`Hq`、`Hkv` 是头数。"
                   "`D` 和 `Di` 是注意力和检索的宽度，`S` 是每个块的 token 数，`K` 是选取的块数。",
    "mhc": "`T` 是 token 数，`S` 是残差流条数，`D` 是每条流的宽度。",
    "add_rmsnorm": "`M` 是行数，`D` 是每行的元素数，`epsilon` 是归一化时防止除零的小常数。",
    "row_gather": "`R` 是总行数，`M` 是要取的行数，`D` 是每行的元素数。"
                  "按顺序取行（`ordered`）、随机取行（`scrambled`）或反复取少数常用行（`hot`）。",
}
BOARD_STATUS_NAMES = {
    "batch_stopped": "该批因板卡或运行环境异常停止",
    "cmodel_gate_missing_or_failed": "模拟器检查缺失或未通过",
    "error": "执行异常",
    "infrastructure_error": "板卡或运行环境异常",
    "interrupted_unindexed": "采集进程中断",
    "mutated_input": "输入被改动",
    "unsupported": "后端不支持",
    "worker_exit_failed": "执行进程失败",
    "wrong_output": "板卡输出不符",
}


def read(path):
    return json.loads(path.read_bytes())


def geometry(shape):
    return ", ".join(f"{key}={value}" for key, value in shape.items())


def inventory(cases):
    groups = {family: [] for family in definitions()["families"]}
    for case in cases.values():
        groups[case["family"]].append(case)
    lines = ["# 算子用例目录", "",
             f"共 {len(cases)} 个用例，按算子列出输入尺寸、数据类型和参数。"
             "单独测试时，把用例名传给 `--case`。两种后端的板卡用时可按用例名查找。"
             "[测试结果](../EVALUATIONS.md) · [尺寸怎么选](../docs/DESIGN.md#输入尺寸怎么选)", "",
             "| 算子 | 用例数 |", "| --- | ---: |"]
    for family, group in groups.items():
        if group:
            lines.append(f"| [{FAMILY_NAMES[family]}](#{family}) | {len(group)} |")
    for family, group in groups.items():
        if not group:
            continue
        lines.extend(["", f"## {family}", "", SHAPE_NOTES[family], "",
                      "| 用例名 | 输入尺寸和参数 | 数据类型 |", "| --- | --- | --- |"])
        for case in group:
            precision = PRECISION_NAMES.get(case["precision"], case["precision"])
            lines.append(f"| `{case['id']}` | {geometry(case['shape'])} | {precision} |")
    lines.extend(["", "脚本读取 JSON 清单里的尺寸和参数。清单的 `origin` 字段保存了尺寸的出处。"
                  "[用例数据](workloads.jsonl) · [输入和输出定义](definitions.json)"])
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
    pending = {}
    sampling = {}
    for block in sorted(blocks):
        plan = read(directory / f"pcie-plan-{block}.json")
        index_path = directory / f"pcie-index-{block}.json"
        index = read_index(index_path, "pcie", cases, block) if index_path.is_file() else {}
        if plan.get("timing", "registered") != timing_profile:
            raise ValueError(f"timing profile differs in block {block}")
        # Plans predate the backend dimension: their tasks are (case, schedule, seed).
        registered = [tuple(t) + (cases[t[0]]["model"],) if len(t) == 3 else tuple(t)
                      for t in plan["tasks"]]
        if list(index) != registered[:len(index)]:
            raise ValueError(f"board index differs from its registered order in block {block}")
        last = next(reversed(index.values()), {})
        status = "batch_stopped" if last.get("status") == "infrastructure_error" else "pending"
        pending[block] = dict.fromkeys(registered[len(index):], status)
        board[block] = index
        sampling[block] = plan["sampling"]
    seeds = definitions()["seeds"]
    rows = []
    paired = []
    for case in cases.values():
        scope = "complete" if timing_profile == "call" else case["scope"]
        per_backend = {}
        fixture_hashes = {}
        for strategy in case.get("schedules", ["default"]):
            for backend in BACKEND_NAMES:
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
                        items[key]["status"] if key in items else pending[block].get(key, "untested")
                        for key in keys]
                    if any(items.get(key, {}).get("error") == "PCIe worker timed out or left a live descendant"
                           for key in keys):
                        observation["pcie_worker_timeout_or_cleanup_failure"] = True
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
        "monitored_pcie_links": sorted({f"{row['pcie_link_speed'].capitalize()} {row['pcie_link_width']}"
                                        for row in health if "pcie_link_speed" in row and "pcie_link_width" in row}),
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
    return {"identity_sha256": identity, "sdk": Path(provenance["identity"]["sdk"]).name,
            "pcie_blocks": blocks, "coverage": coverage,
            "sampling": sample_counts,
            "backend_cases": {k: len(v) for k, v in backends.items()},
            "rows": rows, "paired_gemm": paired,
            "paired_gemm_by_backend": paired_by_backend}


def _status(row):
    history = row["pcie_statuses"].values()
    statuses = {status for group in history for status in group}
    latest = next((group for group in reversed(history) if set(group) != {"untested"}), ())
    notes = []
    completed = max((group.count("passed") for group in history), default=0)
    if completed:
        notes.append(f"单批只完成 {completed}/{len(row['cmodel_statuses'])} 份输入")
    failures = statuses - {"passed", "untested", "pending", "batch_stopped"}
    for status in sorted(failures):
        if status == "infrastructure_error" and row.get("pcie_worker_timeout_or_cleanup_failure"):
            notes.append("上板任务超时或进程未退出")
        else:
            notes.append(BOARD_STATUS_NAMES.get(status, status))
    if not failures and "batch_stopped" in latest:
        notes.append(BOARD_STATUS_NAMES["batch_stopped"])
    if notes:
        return f"缺测（{'、'.join(notes)}）"
    model = set(row["cmodel_statuses"])
    if model == {"passed"}:
        return "待实板（本批尚未跑到）" if "pending" in latest else "待实板（尚未安排上板）"
    if model - {"passed", "untested"}:
        return "缺测（模拟器检查未通过）"
    return "缺测（模拟器检查尚未完成）"


def render(result):
    """Show both backends for every configuration, including unfinished runs."""
    rows = result["rows"]
    coverage = result["coverage"]
    groups = {}
    for row in rows:
        group = groups.setdefault(row["family"], {})
        backends = group.setdefault((row["case"], row["schedule"]), {})
        backends[row["backend"]] = row
    primary = [backends for group in groups.values() for (_, schedule), backends in group.items()
               if schedule == "default"]
    total = len(primary)
    both = sum(all("median_us" in row for row in backends.values()) for backends in primary)
    functional = sum(all(set(row["cmodel_statuses"]) == {"passed"} for row in backends.values())
                     for backends in primary)
    lines = ["# BM1690E 算子测试结果", ""]
    if both == total:
        lines.append(f"{total} 个用例均已用 TPU-Kernel 和 RV 在板卡上测量。")
    else:
        tk, rv = (result["backend_cases"].get(backend, 0) for backend in BACKEND_NAMES)
        lines.append(f"共 {total} 个用例，每个都要测 TPU-Kernel 和 RV。"
                     f"TPU-Kernel 已测 {tk}/{total}，RV 已测 {rv}/{total}，两边都完成的有 {both}/{total}。"
                     "缺测原因见各用例的对应列。")
    lines.extend(["", f"{functional}/{total} 个用例在两种后端都通过了 CModel 模拟器的正确性检查。"])
    if coverage["board_dates"]:
        dates = "、".join(coverage["board_dates"])
        samples = coverage["valid_board_timing_samples"]
        lines.extend(["", f"板卡测试日期为 {dates}，共记录 {samples:,} 次有效计时。"])
        sdk = result["sdk"].removeprefix("ppl_v")
        environment = [f"PPL {sdk}", *coverage["monitored_pcie_links"]]
        environment.extend(f"{clock} MHz" for clock in coverage["monitored_clocks_mhz"])
        lines.append("测试环境为 " + "、".join(environment) + "。")
    scopes = {row["scope"] for row in rows}
    for scope in sorted(scopes):
        lines.extend(["", SCOPE_NOTES[scope]])
        plan = result["sampling"].get(scope)
        if plan:
            lines[-1] += f"每份输入先预热 {plan['warmups']} 次，再记录 {plan['repeats']} 次用时。"
    lines.extend(["", "两列使用相同的输入。两边同批测完时，表中采用双方都有结果的批次。"
                  "[计时方法](docs/DESIGN.md#计时方法) · [用例目录](catalog/README.md)"])
    wide_k = [backends for group in groups.values() for (_, schedule), backends in group.items()
              if schedule == "wide_k"]
    if wide_k:
        lines.extend(["", f"GEMM 有 {len(wide_k)} 个用例各列出默认分块和“K 分块 256”两行。"
                      "后者沿累加维度每块处理 256 个元素。"])
        completed = sum(all("median_us" in row for row in backends.values()) for backends in wide_k)
        if completed < len(wide_k):
            lines[-1] += f"改用 256 分块的结果中，{completed}/{len(wide_k)} 行已测完两种后端。"
    mixed = len(scopes) > 1
    scope_head = " 测了哪段时间 |" if mixed else ""
    scope_rule = " --- |" if mixed else ""
    for family, group in groups.items():
        lines.extend(["", f"## {FAMILY_NAMES[family]}", "",
                      f"[输入尺寸和数据类型](catalog/README.md#{family})", "",
                      f"| 用例名 |{scope_head} TPU-Kernel（毫秒） | RV（毫秒） |",
                      f"| --- |{scope_rule} ---: | ---: |"])
        for (case, schedule), backends in group.items():
            label = f"`{case}`"
            if schedule != "default":
                label += f"（{SCHEDULE_NAMES[schedule]}）"
            tk, rv = (backends[backend] for backend in BACKEND_NAMES)
            tk_times, rv_times = (row.get("block_medians_us", {}) for row in (tk, rv))
            shared = tk_times.keys() & rv_times.keys()
            cells = []
            for row, times in ((tk, tk_times), (rv, rv_times)):
                if shared:
                    latency = median(times[block] for block in shared)
                    cells.append(f"{latency / 1000:.3f}")
                elif times:
                    note = "（不同批次）" if tk_times and rv_times else ""
                    cells.append(f"{row['median_us'] / 1000:.3f}{note}")
                else:
                    cells.append(_status(row))
            scope_cell = f" {SCOPE_NAMES[tk['scope']]} |" if mixed else ""
            lines.append(f"| {label} |{scope_cell} {' | '.join(cells)} |")
    return "\n".join(lines) + "\n"


def board_blocks(directory):
    # A block has a plan before the first worker writes an index entry.
    return sorted({int(path.stem.rsplit("-", 1)[1])
                   for pattern in ("pcie-plan-*.json", "pcie-index-*.json")
                   for path in directory.glob(pattern)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path)
    parser.add_argument("--blocks", nargs="*", type=int, help="select board blocks; omit to read all blocks")
    format_group = parser.add_mutually_exclusive_group()
    format_group.add_argument("--json", action="store_true")
    format_group.add_argument("--catalog", action="store_true")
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
    else:
        print(render(result), end="")


if __name__ == "__main__":
    main()
