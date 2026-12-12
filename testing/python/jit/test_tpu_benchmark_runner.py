"""Regression tests for collecting and reporting benchmark results without board access."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from benchmark.tpu_ops.build import command
from tpu_benchmark import run
from tpu_benchmark.catalog import workloads
from tpu_benchmark.reporting.__main__ import board_blocks, measure, render
from tpu_benchmark.run.device_timing import validate_device_samples


@pytest.mark.parametrize("approve", [True, False])
def test_native_runner_waits_for_reference_check(tmp_path, approve):
    # Exercise the actual parent process and its socket without a TPU runtime.
    worker = """
import os
from pathlib import Path
Path("first").write_bytes(b"result")
os.write(0, b"?")
if os.read(0, 1) == b"Y":
    Path("warmup").touch()
    print("measured")
"""

    def validate():
        assert (tmp_path / "first").read_bytes() == b"result"
        assert not (tmp_path / "warmup").exists()
        return approve

    args = [sys.executable, "-c", worker]
    if approve:
        assert "measured" in command(args, tmp_path, "run", timeout=5, validate=validate)
    else:
        with pytest.raises(ValueError, match="not approved"):
            command(args, tmp_path, "run", timeout=5, validate=validate)
    assert (tmp_path / "warmup").exists() is approve


def test_native_runner_cannot_skip_validation(tmp_path):
    with pytest.raises(RuntimeError, match="missing native validation request"):
        command([sys.executable, "-c", "pass"], tmp_path, "run", timeout=5, validate=lambda: True)


def test_device_samples_cover_the_whole_multicore_launch():
    clock = {"source": "device RISC-V time CSR", "tick_hz": 50_000_000,
             "samples": [[[50, 125], [55, 150]], [[205, 295], [200, 250]]]}
    validate_device_samples(clock, [2.0, 1.9], cores=2, repeats=2)
    with pytest.raises(ValueError, match="unrecognized device clock source"):
        validate_device_samples({**clock, "source": "host steady clock"}, [2.0, 1.9], cores=2, repeats=2)
    with pytest.raises(ValueError, match="50 MHz"):
        validate_device_samples({**clock, "tick_hz": 1_000_000_000}, [2.0, 1.9], cores=2, repeats=2)
    with pytest.raises(ValueError, match="first-to-last"):
        validate_device_samples(clock, [3.4, 2.8], cores=2, repeats=2)
    with pytest.raises(ValueError, match="participating core"):
        validate_device_samples(clock, [2.0, 1.9], cores=3, repeats=2)
    with pytest.raises(ValueError, match="went backwards"):
        validate_device_samples({**clock, "samples": list(reversed(clock["samples"]))},
                                [1.9, 2.0], cores=2, repeats=2)


def test_resume_does_not_accept_a_worker_receipt_without_controller_exit(tmp_path, monkeypatch):
    case = workloads()["gather_m128_d128_ordered"]
    sampling = dict(resident_warmups=16, resident_repeats=64,
                    complete_warmups=run.COMPLETE_WARMUPS, complete_repeats=run.COMPLETE_REPEATS)
    args = SimpleNamespace(out=tmp_path, runtime="pcie", block=7, resume=True, queue=tmp_path / "queue", **sampling)
    identity = {"test": "resume"}
    monkeypatch.setattr(run, "identity", lambda: identity)

    def no_board_access():
        raise AssertionError("a recorded or interrupted worker must not touch the board")

    monkeypatch.setattr(run, "board_health", no_board_access)
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run.put(tmp_path / "provenance.json", {"identity": identity, "sha256": fingerprint})
    plan = {"sampling": sampling, "tasks": [[case["id"], "default", seed] for seed in (73, 2026)]}
    driver = Path("/sys/module/sgcard/version")
    if driver.is_file():
        plan["driver_version"] = driver.read_text().strip()
    run.put(tmp_path / "pcie-plan-7.json", plan)
    worker_dir = run.task_dir(args, case["id"], "default", 2026)
    worker_dir.mkdir(parents=True)
    worker_receipt = {"status": "passed", "sample_us": [33]}
    run.put(worker_dir / "receipt.json", worker_receipt)
    accepted = {"runtime": "pcie", "case": case["id"], "schedule": "default", "seed": 73,
                "block": 7, "status": "passed", "returncode": 0}
    index = tmp_path / "pcie-index-7.json"
    run.put(index, [accepted])

    assert run.run_panel(args, [case]) == 1
    rows = run.read(index)
    assert rows[0] == accepted
    assert rows[1]["status"] == "interrupted_unindexed"
    assert run.read(worker_dir / "receipt.json") == worker_receipt
    assert run.run_panel(args, [case]) == 1
    assert run.read(index) == rows


def test_second_controller_cannot_mutate_the_same_results_directory(tmp_path):
    with (tmp_path / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="another benchmark process owns"):
            run.run_panel(SimpleNamespace(out=tmp_path), [])


def test_report_shows_the_reason_for_each_missing_backend(tmp_path):
    name = "gather_m128_d128_ordered"
    cases = {name: workloads()[name]}
    identity = {"timing": "call", "sdk": "/sdk"}
    fingerprint = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    run.put(tmp_path / "provenance.json", {"identity": identity, "sha256": fingerprint})
    run.put(tmp_path / "cmodel-index.json", [])
    run.put(tmp_path / "pcie-plan-1.json", {
        "sampling": dict(resident_warmups=16, resident_repeats=64,
                         complete_warmups=run.COMPLETE_WARMUPS, complete_repeats=run.COMPLETE_REPEATS),
        "timing": "call",
        "tasks": [[name, "default", seed, backend] for seed in (73, 2026) for backend in run.BACKENDS],
    })

    assert board_blocks(tmp_path) == [1]
    run.put(tmp_path / "pcie-index-1.json", [
        {"runtime": "pcie", "case": name, "schedule": "default", "seed": 73,
         "block": 1, "backend": "tpukernel", "status": "infrastructure_error",
         "error": "PCIe worker timed out or left a live descendant"},
    ])
    report = render(measure(tmp_path, cases, [1]))

    assert f"| `{name}` | 缺测（上板任务超时或进程未退出） | 缺测（该批因板卡或运行环境异常停止） |" in report


def test_report_requires_a_shared_batch_to_count_a_backend_pair():
    name = "gemm_trace_m1_n4096_k4096"
    rows = [dict(case=name, family="gemm", schedule=schedule, backend=backend,
                 scope="complete", cmodel_statuses=["passed", "passed"],
                 block_medians_us={block: 1000}, median_us=1000)
            for schedule in ("default", "wide_k")
            for block, backend in enumerate(run.BACKENDS, start=1)]
    result = dict(rows=rows, coverage={"board_dates": []}, sampling={},
                  backend_cases={backend: 1 for backend in run.BACKENDS})

    report = render(result)

    assert "尚未在同一批次测完两种后端的配置" in report
    assert f"| `{name}` | 1.000（不同批次） | 1.000（不同批次） |" in report
    assert f"| `{name}`（K 分块 256） | 1.000（不同批次） | 1.000（不同批次） |" in report
