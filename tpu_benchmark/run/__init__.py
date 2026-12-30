"""List, validate and measure the BM1690E operator catalog."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

from ..catalog import CATALOG, DEFINITIONS, ROOT, WORKLOADS, definitions, workloads

BACKENDS = ("tpukernel", "rv")
COMPLETE_WARMUPS = 5
COMPLETE_REPEATS = 15
DEVICE_FAMILIES = ("gemm", "rmsnorm", "add_rmsnorm", "ffn", "conv2d", "w4a16", "mhc", "row_gather",
                   "gqa_prefill", "paged_decode", "mla_decode", "gdn", "csa_decode", "msa_prefill",
                   "moe")


def measurement_scope(case, timing):
    if timing == "device":
        return "device"
    return "complete" if timing == "call" else case["scope"]


def selected_backends(case, requested):
    if requested == "both":
        return BACKENDS
    return (requested or case["model"],)


def read(path):
    return json.loads(path.read_bytes())


def put(path, value):
    pending = path.with_suffix(".pending")
    pending.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    pending.replace(path)


def file_hash(path):
    with Path(path).open("rb") as stream:
        digest = sha256()
        while data := stream.read(1 << 20):
            digest.update(data)
    return digest.hexdigest()


def identity():
    repo = ROOT.parent
    sdk = Path(os.environ["PPL_PROJECT_ROOT"])
    source_dirs = (ROOT, CATALOG, ROOT / "run", ROOT / "operators")
    files = [path for directory in source_dirs for path in sorted(directory.glob("*.py"))]
    files += [
        DEFINITIONS, WORKLOADS, sdk / "bin/ppl-compile", sdk / "inc/ppl_wrapper_func.h",
        repo / "src/tl_templates/tpu/main_template.cpp",
        Path(os.environ["TVM_LIBRARY_PATH"]) / "libtvm.so",
        Path(os.environ["TILELANG_LIBRARY_PATH"]) / "libtilelang_module.so"
    ]
    files += [
        repo / "benchmark/tpu_ops" / name
        for name in ("build.py", "native_runner.cpp", "command_safety.py", "device_clock.py",
                     "device_clock.h")
    ]
    files += [repo / "tilelang/engine/lower.py", repo / "tilelang/language/customize.py"]
    files += [
        repo / "tilelang/jit/adapter" / name for name in ("tpu.py", "libgen.py", "wrapper.py")
    ]
    return {
        "tilelang_commit":
            subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"],
                                    text=True).strip(),
        "tvm_commit":
            subprocess.check_output(
                ["git", "-C", str(repo), "rev-parse", "HEAD:3rdparty/tvm"], text=True).strip(),
        "python":
            sys.version.split()[0],
        "sdk":
            str(sdk.resolve()),
        "files": {
            str(path.relative_to(repo) if path.is_relative_to(repo) else path): file_hash(path)
            for path in files
        }
    }


def result_check(contract, expected, actual, *, exact=False):
    import torch
    from ..validation import compare

    if set(expected) != set(contract) or set(actual) != set(contract):
        raise ValueError("output names differ from the registered definition")

    def array(tensor):
        if tensor.dtype == torch.bfloat16:
            return tensor.contiguous().view(torch.uint16).numpy()
        return tensor.numpy()

    checked = {
        name: compare(array(expected[name]), array(actual[name]), dims, dtype, exact=exact)
        for name, (dims, dtype) in contract.items()
    }
    return {"passed": all(row["passed"] for row in checked.values()), "outputs": checked}


class InitialOutputMismatch(ValueError):
    """The first resident launch failed the registered numerical contract."""


def run_worker(args):
    import torch

    from .native import ResidentCall, tensor_bytes
    from ..operators import Engine, run_operator
    from ..operators.reference import fixtures, reference
    from ..validation import output_contract

    torch.set_num_threads(1)
    case = workloads()[args.case]
    args.backend = args.backend or case["model"]
    scope = measurement_scope(case, args.timing)
    if args.runtime == "cmodel":
        from tilelang.jit.tpu_cmodel import require_private_cmodel
        require_private_cmodel()
    fingerprint = read(args.out / "provenance.json")
    if fingerprint["identity"].get("timing", "registered") != args.timing:
        raise RuntimeError("worker timing differs from the registered run")
    destination = task_dir(args, args.case, args.schedule, args.seed, args.backend)
    destination.mkdir(parents=True, exist_ok=True)
    result = {
        "status":
            "error",
        "runtime":
            args.runtime,
        "case":
            args.case,
        "seed":
            args.seed,
        "schedule":
            args.schedule,
        "scope":
            scope,
        "model":
            args.backend,
        "backend":
            args.backend,
        "registered_model":
            case["model"],
        "identity_sha256":
            fingerprint["sha256"],
        "phase":
            "fixture",
        "block":
            args.block,
        "module_lifecycle":
            "switch_active" if args.runtime == "cmodel" else
            ("resident" if scope in ("resident", "device") else "per_dispatch")
    }
    try:
        inputs = fixtures(case["family"], case, definitions()["version"], args.seed)
        ref = reference(case["family"], case["shape"], inputs)
        result["input_sha256"] = {
            key: sha256(tensor_bytes(x)).hexdigest() for key, x in inputs.items()
        }
        result["reference_sha256"] = {
            key: sha256(tensor_bytes(x)).hexdigest() for key, x in ref.items()
        }
        contract = output_contract(case["family"], case)
        prior = None
        if args.runtime == "pcie":
            prior = read(destination.parent / "cmodel/receipt.json")
            fields = ("case", "seed", "schedule", "scope", "model", "backend", "identity_sha256",
                      "input_sha256", "reference_sha256")
            if prior["status"] != "passed" or any(
                    result[field] != prior[field] for field in fields):
                raise RuntimeError("PCIe requires the matching correctness receipt")
        exact = case["family"] == "row_gather"

        def validate_first(outputs):
            # Kernel output buffers follow the registered output order. Undo
            # physical flattening before applying the usual per-output checks.
            result["phase"] = "numerical"
            actual = {
                name: tensor.view(shape)
                for (name, (shape, _)), tensor in zip(contract.items(), outputs, strict=True)
            }
            result["initial"] = result_check(contract, ref, actual, exact=exact)
            if not result["initial"]["passed"]:
                raise InitialOutputMismatch("first launch failed reference validation")
            result["phase"] = "measurement"
            return True

        native = None
        if scope in ("resident", "device"):
            n = args.resident_warmups if prior else 0
            r = args.resident_repeats if prior else 0
            native = ResidentCall(
                case,
                args.runtime,
                destination,
                n,
                r,
                args.backend,
                device_timing=scope == "device",
                validate=validate_first if prior else None)
        src = prior.get("sources") if prior and not native else None

        def call():
            return run_operator(engine, case["family"], case["shape"], inputs)

        engine = Engine(
            args.runtime, args.backend, sources=src, dispatch=native, schedule=args.schedule)
        result["phase"] = "first_call"
        first = call()
        result["dispatches_per_call"] = engine.dispatches
        result["phase"] = "numerical"
        checked = result_check(contract, ref, first, exact=exact)
        result.setdefault("initial", checked)
        if native:
            result["artifact"] = native.build
            if prior and native.build["validated_sources"] != prior["artifact"]["validated_sources"]:
                raise RuntimeError("native PCIe sources differ from the validated CModel sources")
        else:
            result["sources"] = engine.source_hashes()
            if prior and result["sources"] != src:
                raise RuntimeError("PCIe stage set differs from CModel")
        if not checked["passed"]:
            result["status"] = "wrong_output"
            return 1
        if prior:
            result["phase"] = "measurement"
            result["warmups"] = args.resident_warmups if native else args.complete_warmups
            if native:
                samples = native.samples
                final = checked
                if scope == "device":
                    result["device_timing"] = native.timing
            else:
                for _ in range(args.complete_warmups):
                    call()
                samples = []
                for _ in range(args.complete_repeats):
                    start = time.perf_counter_ns()
                    last = call()
                    samples.append((time.perf_counter_ns() - start) / 1000.0)
                final = result_check(contract, ref, last, exact=exact)
            if not samples or any(not math.isfinite(x) or x <= 0 for x in samples):
                raise RuntimeError("invalid PCIe timing samples")
            result["sample_us"] = samples
            result["final"] = final
            if not final["passed"]:
                result["status"] = "wrong_output"
                return 1
        if any(
                sha256(tensor_bytes(inputs[k])).hexdigest() != v
                for k, v in result["input_sha256"].items()):
            result["status"] = "mutated_input"
            return 1
        result.update(status="passed", phase="finished")
        return 0
    except InitialOutputMismatch as error:
        result.update(status="wrong_output", error=str(error))
        return 1
    except NotImplementedError as error:
        result.update(status="unsupported", error=str(error))
        return 1
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
        result.update(error=f"{type(error).__name__}: {error}")
        raise
    finally:
        put(destination / "receipt.json", result)


def attempt_root(out, name, strategy, seed, backend):
    """Attempts for one task. A backend other than the registered one gets its own subtree,
    so historical receipts stay where the reporting expects them."""
    root = out / "runs" / name / strategy / f"seed-{seed}"
    return root if backend == workloads()[name]["model"] else root / backend


def task_dir(args, name, strategy, seed, backend=None):
    """Attempt directory. ``backend`` falls back to the requested, then the registered one."""
    backend = backend or getattr(args, "backend", None) or workloads()[name]["model"]
    suffix = "cmodel" if args.runtime == "cmodel" else f"pcie-{args.block}"
    return attempt_root(args.out, name, strategy, seed, backend) / suffix


def worker_environment(runtime):
    blocked = {
        "TILELANG_TPU_ALLOW_PCIE_LOAD", "TILELANG_TPU_ALLOW_PCIE_PROFILE", "TILELANG_TPU_DEVICE_ID",
        "TILELANG_TPU_BOARD_VALIDATION_SESSION", "FILE_DUMP_CMD", "BMLIB_ENABLE_ALL_PROFILE"
    }
    env = {
        name: value
        for name, value in os.environ.items()
        if name not in blocked and not name.startswith("TILELANG_TPU_PROFILE")
    }
    env.update(
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_WAIT_POLICY="PASSIVE",
        GOMP_SPINCOUNT="0",
        TPU_RT_CORE_NUM="4",
        CMODEL_FAST_EXEC="1",
        PYTHONDONTWRITEBYTECODE="1",
        TILELANG_TPU_BENCHMARK_RUNS="0",
        TILELANG_TPU_POST_EACH_CALL="0" if runtime == "cmodel" else "1",
        PYTHONUNBUFFERED="1")
    if runtime == "pcie":
        env.update(
            TILELANG_TPU_ALLOW_PCIE_LOAD="1",
            TILELANG_TPU_DEVICE_ID="0",
            TILELANG_TPU_BOARD_VALIDATION_SESSION="1")
    return env


def board_health():
    smi = Path(os.environ.get("TPUV7_PCIE_RUNTIME_ROOT",
                              "/opt/tpuv7/tpuv7-current")) / "bin/tpu-smi"
    users = subprocess.run(["fuser", "/dev/sg-host-drv-0", "/dev/sglock"],
                           capture_output=True,
                           timeout=8)
    if users.returncode != 1 or users.stdout.strip() or users.stderr.strip():
        raise RuntimeError("device handles remain open or occupancy could not be verified")
    try:
        for attempt in range(4):
            if attempt:
                time.sleep(0.5)
            log = subprocess.check_output([smi, "--dev=0", "--noloop", "--json_format"],
                                          text=True,
                                          timeout=8)
            chip = json.loads(log[log.index("{"):])["card0"]["chip0"]
            if (chip["status"], chip["mem_usage"], chip["tpu_util"]) == ("Active", "0MB", "0%"):
                return chip
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        raise RuntimeError(f"device management probe failed: {error}") from error
    raise RuntimeError(f"device management did not establish a healthy idle device: {chip}")


def run_task(args, task):
    name, strategy, seed, backend = task
    output = task_dir(args, name, strategy, seed, backend)
    case = workloads()[name]
    row = {
        "case": name,
        "schedule": strategy,
        "seed": seed,
        "backend": backend,
        "block": args.block,
        "runtime": args.runtime,
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "status": "not_measured"
    }
    if output.exists():
        # A worker can write a receipt before its exit and the post-run board check.
        row["status"] = "interrupted_unindexed"
        return row
    if args.runtime == "pcie":
        gates = [
            attempt_root(args.out, name, strategy, sample, backend) / "cmodel/receipt.json"
            for sample in definitions()["seeds"]
        ]
        if any(not p.is_file() or read(p)["status"] != "passed" for p in gates):
            row["status"] = "cmodel_gate_missing_or_failed"
            return row
    output.parent.mkdir(parents=True, exist_ok=True)
    timing = getattr(args, "timing", "registered")
    cmd = [
        sys.executable, "-m", "tpu_benchmark.run", args.runtime, "--worker", "--out",
        str(args.out), "--case", name, "--schedule", strategy, "--seed",
        str(seed), "--block",
        str(args.block), "--backend", backend, "--timing", timing
    ]
    for opt in ("resident_warmups", "resident_repeats", "complete_warmups", "complete_repeats"):
        cmd += [f"--{opt.replace('_', '-')}", str(getattr(args, opt))]
    env = worker_environment(args.runtime)
    if args.runtime == "cmodel":
        cmd = [
            sys.executable, "-m", "tilelang.jit.tpu_cmodel", "--output-dir",
            str(output), "--timeout",
            str(args.timeout), "--", *cmd
        ]
        with (output.parent / "isolation.log").open("w") as log:
            process = subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        row["returncode"] = process.returncode
    else:
        from tilelang.jit.adapter.tpu_profiling import TPUInstructionProfiler, run_tpu_supervised_command

        output.mkdir()
        try:
            row["health_before"] = board_health()
            with TPUInstructionProfiler.exclusive_pcie_device(0):
                process = run_tpu_supervised_command(
                    cmd,
                    cwd=output,
                    environment=env,
                    timeout_s=args.timeout,
                    fail_closed_device_id=0)
            for filename, raw in (("stdout.log", process.stdout), ("stderr.log", process.stderr)):
                (output / filename).write_text(raw)
            row["returncode"] = process.returncode
            if process.timed_out or not process.cleanup_complete:
                raise RuntimeError("PCIe worker timed out or left a live descendant")
            row["health_after"] = board_health()
        except (OSError, RuntimeError, subprocess.SubprocessError) as error:
            row.update(status="infrastructure_error", error=str(error))
            return row
    receipt = output / "receipt.json"
    if receipt.exists():
        row["status"] = read(receipt)["status"]
        if row["status"] == "passed" and row["returncode"] != 0:
            row["status"] = "worker_exit_failed"
    else:
        row["status"] = "worker_exit_failed"
    row["scope"] = measurement_scope(case, timing)
    return row


def run_panel(args, cases):
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f"another benchmark process owns {args.out}") from error
        return execute_panel(args, cases)


def task_key(row, cases_by_id):
    """Identity of one attempt. Receipts written before the backend dimension existed
    keep their registered backend."""
    backend = row.get("backend") or row.get("model") or cases_by_id[row["case"]]["model"]
    return row["case"], row["schedule"], row["seed"], backend


def execute_panel(args, cases):
    cases_by_id = workloads()
    requested = getattr(args, "backend", None)
    timing = getattr(args, "timing", "registered")
    path = args.out / "provenance.json"
    ident = identity()
    if timing != "registered":
        ident = {**ident, "timing": timing}
    fingerprint = {
        "identity": ident,
        "sha256": sha256(json.dumps(ident, sort_keys=True).encode()).hexdigest()
    }
    if not path.exists() and args.runtime == "cmodel":
        put(path, fingerprint)
    elif not path.exists() or read(path) != fingerprint:
        raise RuntimeError("the output directory belongs to a different benchmark build")
    plan = [(case["id"], schedule, seed, backend)
            for case in cases
            for schedule in case.get("schedules", ["default"])
            for seed in definitions()["seeds"]
            for backend in selected_backends(case, requested)]
    if args.runtime == "pcie":
        # Alternate the first backend and schedule across seeds and blocks.
        rng = random.Random(57811 + args.block)
        cases = list(cases)
        rng.shuffle(cases)
        plan = []
        for case in cases:
            for slot, seed in enumerate(definitions()["seeds"]):
                schedules = case.get("schedules", ["default"])
                backends = selected_backends(case, requested)
                if (slot + args.block) % 2:
                    schedules = schedules[::-1]
                    backends = backends[::-1]
                plan.extend((case["id"], schedule, seed, backend)
                            for schedule in schedules
                            for backend in backends)
    index = args.out / ("cmodel-index.json"
                        if args.runtime == "cmodel" else f"pcie-index-{args.block}.json")
    existing = read(index) if index.is_file() and args.resume else []
    if index.exists() and not args.resume:
        raise FileExistsError(f"preserve {index} by using --resume or a new directory")
    by_key = {task_key(row, cases_by_id): row for row in existing}
    pending = [task for task in plan if task not in by_key]

    def record(task, row):
        by_key[task] = row
        put(index, list(by_key.values()))
        print(
            f"{args.runtime} {row['case']} {row['schedule']} {row['seed']} "
            f"{row.get('backend', '')} {row['status']}",
            flush=True)

    # On recovery, a distinct block ID preserves the interrupted block and its logs.
    if args.runtime == "pcie":
        if args.queue is None:
            raise ValueError("PCIe runs require --queue for the host's shared device lock")
        with args.queue.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            plan_path = args.out / f"pcie-plan-{args.block}.json"
            sampling = {
                name: getattr(args, name) for name in ("resident_warmups", "resident_repeats",
                                                      "complete_warmups", "complete_repeats")
            }
            registered = {"sampling": sampling, "tasks": [list(task) for task in plan]}
            if timing != "registered":
                registered["timing"] = timing
            driver = Path("/sys/module/sgcard/version")
            if driver.is_file():
                registered["driver_version"] = driver.read_text().strip()
            if plan_path.exists():
                stored = read(plan_path)
                # Plans written before the backend dimension list three fields per task.
                stored["tasks"] = [
                    list(t) + ([cases_by_id[t[0]]["model"]] if len(t) == 3 else [])
                    for t in stored["tasks"]
                ]
                if stored != registered:
                    raise ValueError("retain the original plan or choose a new block ID")
            else:
                put(plan_path, registered)
            for task in pending:
                row = run_task(args, task)
                record(task, row)
                if row["status"] == "infrastructure_error":
                    return 1
    else:
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            for task, row in zip(
                    pending, pool.map(lambda task: run_task(args, task), pending), strict=True):
                record(task, row)
    return int(any(by_key[task]["status"] != "passed" for task in plan))


def main():
    parser = argparse.ArgumentParser(prog="python -m tpu_benchmark.run", description=__doc__)
    parser.add_argument("runtime", choices=("list", "cmodel", "pcie"))
    parser.add_argument("--out", type=Path, help="run directory shared by CModel and PCIe")
    parser.add_argument("--case", action="append", help="select a case ID (repeatable)")
    parser.add_argument("--family", action="append", help="select an operator family (repeatable)")
    parser.add_argument(
        "--scope", choices=("resident", "complete"), help="filter by the registered timing scope")
    parser.add_argument(
        "--panel", action="store_true", help="select the predeclared PCIe coverage panel")
    parser.add_argument(
        "--timeout",
        type=float,
        default=220,
        help="time limit in seconds per worker (default: %(default)s)")
    parser.add_argument(
        "--jobs",
        type=int,
        default=1,
        help="number of parallel CModel workers (default: %(default)s)")
    parser.add_argument(
        "--resume",
        action="store_true",
        help="skip tasks already recorded in the index, including failures")
    parser.add_argument(
        "--queue", type=Path, help="shared queue lock file for device 0 (required for PCIe)")
    parser.add_argument("--block", type=int, default=0, help="PCIe batch ID (default: %(default)s)")
    parser.add_argument(
        "--backend",
        choices=(*BACKENDS, "both"),
        help="select TPU-Kernel, RV or both for every configuration")
    parser.add_argument(
        "--timing",
        choices=("call", "registered", "device"),
        help="timing method (default: call with --backend, registered otherwise)")
    parser.add_argument("--seed", type=int, help=argparse.SUPPRESS)
    parser.add_argument("--schedule", default="default", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--resident-warmups",
        type=int,
        default=16,
        help="warmup launches for resident or device timing (default: %(default)s)")
    parser.add_argument(
        "--resident-repeats",
        type=int,
        default=64,
        help="samples for resident or device timing (default: %(default)s)")
    parser.add_argument(
        "--complete-warmups",
        type=int,
        default=COMPLETE_WARMUPS,
        help="warmup calls for full-call timing (default: %(default)s)")
    parser.add_argument(
        "--complete-repeats",
        type=int,
        default=COMPLETE_REPEATS,
        help="samples for full-call timing (default: %(default)s)")
    args = parser.parse_args()
    args.timing = args.timing or ("call" if args.backend else "registered")
    all_cases = workloads()
    if args.case and not set(args.case) <= all_cases.keys():
        parser.error("unknown case ID")
    if args.family and not set(args.family) <= definitions()["families"].keys():
        parser.error("unknown family")
    cases = [
        case for name, case in all_cases.items() if (not args.case or name in args.case) and
        (not args.family or case["family"] in args.family) and
        (not args.scope or case["scope"] == args.scope) and (not args.panel or case["board_panel"])
    ]
    if not cases:
        parser.error("workload selection is empty")
    if args.timing == "device" and any(case["family"] not in DEVICE_FAMILIES for case in cases):
        parser.error("select a device-timed family with --family: " + ", ".join(DEVICE_FAMILIES))
    if args.runtime == "list":
        for case in cases:
            for backend in selected_backends(case, args.backend):
                view = {**case, "model": backend}
                view["scope"] = measurement_scope(case, args.timing)
                print(json.dumps(view, separators=(",", ":")))
        return 0
    if not args.out or args.jobs < 1 or args.block < 0 or not math.isfinite(
            args.timeout) or args.timeout <= 0:
        parser.error("run requires a results directory and positive job count and timeout")
    if min(args.resident_repeats, args.complete_repeats) < 1 or min(args.resident_warmups,
                                                                    args.complete_warmups) < 0:
        parser.error("repeats must be positive and warmups nonnegative")
    args.out = args.out.resolve()
    if args.worker:
        if (len(cases) != 1 or args.seed not in definitions()["seeds"] or
                args.schedule not in cases[0].get("schedules", ["default"]) or
                args.backend not in BACKENDS):
            parser.error("invalid worker case, seed, schedule or backend")
        args.case = cases[0]["id"]
        return run_worker(args)
    return run_panel(args, cases)
