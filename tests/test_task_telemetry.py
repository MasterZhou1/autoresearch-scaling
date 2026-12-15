"""Tests for Telemetry: synthetic generator, analytical floor, static AST guard, judge, and CPU worker round loop."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from ars import controller as ctrl_mod
from ars import journal as journal_mod
from ars.spec import load_specs
from ars.task import TaskError, load_task
from tasks.telemetry import judge, telemetry
from tasks.telemetry.task import HERE

EXPECTED_SANDBOX = "bwrap" if shutil.which("bwrap") else "none"
BASELINE = (HERE / "solver.py").read_text()


def _eval(tmp_path: Path, source: str, seeds: str, cpu_limit_s: float = 5.0) -> dict:
    p = tmp_path / "solver.py"
    p.write_text(source)
    return judge.evaluate(p, seeds=judge.parse_seeds(seeds), cpu_limit_s=cpu_limit_s, workdir=tmp_path)


def test_telemetry_generator_is_deterministic_with_positive_analytical_floor():
    log1, bits1 = telemetry.generate(900001)
    log2, bits2 = telemetry.generate(900001)
    assert log1 == log2 and bits1 == bits2
    assert len(log1) == telemetry.RECORDS * telemetry.RECORD_BYTES
    floor_bytes = bits1 / 8.0
    assert 3000.0 < floor_bytes < len(log1)

    log3, _ = telemetry.generate(900002)
    assert log3 != log1


def test_telemetry_judge_roundtrip_and_static_checks(tmp_path: Path):
    r = _eval(tmp_path, BASELINE, "900001,900002")
    assert r["status"] == "ok" and r["sandbox"] == EXPECTED_SANDBOX
    assert r["mean_bytes"] is not None and 0 < r["mean_bytes"] < telemetry.RECORDS * telemetry.RECORD_BYTES

    # Disallowed import rejected statically as invalid_program
    r_imp = _eval(tmp_path, "import zlib\n", "900001")
    assert r_imp["status"] == "invalid_program" and r_imp["mean_bytes"] is None

    # Lossy / wrong decoder rejected as incorrect
    bad_codec = (
        "import sys\n"
        "data = sys.stdin.buffer.read()\n"
        "sys.stdout.buffer.write(data if sys.argv[1] == 'c' else b'corrupted')\n"
    )
    r_inc = _eval(tmp_path, bad_codec, "900001")
    assert r_inc["status"] == "incorrect" and r_inc["mean_bytes"] is None

    # Crash
    r_crash = _eval(tmp_path, "raise SystemExit(2)\n", "900001")
    assert r_crash["status"] == "crash"

    with pytest.raises(TaskError):
        load_task("telemetry", {"search_seeds": 0})


def test_telemetry_end_to_end_controller_on_cpu_workers(tmp_path: Path, telemetry_workers):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "runs": [{
            "run_id": "tel-e2e",
            "task": "telemetry",
            "task_options": {"search_seeds": 2, "cpu_limit_s": 5.0},
            "agent": "stub",
            "k": 1,
            "max_rounds": 1,
            "sealed_points": [1],
            "sealed_seeds": 2,
            "job_time_limit_s": 120,
            "stub": {"edits": [["def main", "def main"]]},
            "paths": {"runs_root": str(tmp_path / "runs")},
        }]
    }))
    specs = load_specs(spec_path)
    ctrl_mod.Controller(
        specs,
        [w.url for w in telemetry_workers["search"]],
        [w.url for w in telemetry_workers["sealed"]],
        poll_s=0.1,
    ).run()

    lines = journal_mod.read(specs[0].run_dir / "journal.jsonl")
    results = [l for l in lines if l["kind"] == "result" and l["sealed"] is None]
    assert len(results) == 2 and all(r["status"] == "ok" and r["mean_bytes"] > 0 for r in results)
    assert all("gpu_seconds" not in r and r["facts"]["torch"] is None for r in results)
