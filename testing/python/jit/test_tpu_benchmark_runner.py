"""Regression tests for the operator benchmark controller without board access."""

import fcntl
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tpu_benchmark import run
from tpu_benchmark.catalog import workloads


def test_resume_does_not_accept_a_worker_receipt_without_controller_exit(tmp_path, monkeypatch):
    case = workloads()["gather_m128_d128_ordered"]
    sampling = dict(resident_warmups=16, resident_repeats=64, complete_warmups=2, complete_repeats=7)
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
