"""Tests for AHC014 (RectJoin): official generator/scorer parity, judge statuses, and CPU worker round loop."""
from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import pytest

from ars import controller as ctrl_mod
from ars import journal as journal_mod
from ars.spec import load_specs
from ars.task import TaskError, load_task
from tasks.ahc014 import judge, rectjoin
from tasks.ahc014.task import HERE

EXPECTED_SANDBOX = "bwrap" if shutil.which("bwrap") else "none"
REFERENCE = json.loads((HERE / "reference.json").read_text())
BASELINE = (HERE / "solver.py").read_text()


def _eval(tmp_path: Path, source: str, seeds: str, cpu_limit_s: float = judge.CPU_LIMIT_S) -> dict:
    p = tmp_path / "solver.py"
    p.write_text(source)
    return judge.evaluate(p, seeds=judge.parse_seeds(seeds), cpu_limit_s=cpu_limit_s, workdir=tmp_path)


def test_generator_matches_official_reference_inputs():
    inputs = REFERENCE["inputs"]
    assert len(inputs) >= 400
    mismatches = [
        s for s, digest in inputs.items()
        if hashlib.sha256(rectjoin.input_text(*rectjoin.generate(int(s))).encode()).hexdigest() != digest
    ]
    assert mismatches == []


def test_scorer_matches_official_reference_scores():
    cases = REFERENCE["cases"]
    assert len(cases) >= 20
    for c in cases:
        n, ps = rectjoin.generate(c["seed"])
        score, error, _ = rectjoin.score_text(n, ps, c["output"])
        assert (score, error) == (c["score"], c["error"])


def test_judge_baseline_and_error_handling(tmp_path: Path):
    expected = {c["seed"]: c["score"] for c in REFERENCE["cases"] if c["label"] == "baseline"}
    seeds = sorted(s for s in expected if s > 0)[:3]
    r = _eval(tmp_path, BASELINE, ",".join(map(str, seeds)))
    assert r["status"] == "ok" and r["sandbox"] == EXPECTED_SANDBOX
    assert r["scores"] == [expected[s] for s in seeds]
    assert r["mean_score"] == pytest.approx(sum(expected[s] for s in seeds) / len(seeds))

    bad = next(c for c in REFERENCE["cases"] if c["seed"] == 1 and "Overlapped" in c["error"])
    src_bad = f"import sys\nsys.stdin.read()\nsys.stdout.write({bad['output']!r})\n"
    r_inv = _eval(tmp_path, src_bad, "1")
    assert r_inv["status"] == "invalid_output" and r_inv["mean_score"] is None

    r_crash = _eval(tmp_path, "raise SystemExit(3)\n", "1")
    assert r_crash["status"] == "crash" and r_crash["mean_score"] is None

    with pytest.raises(TaskError):
        load_task("ahc014", {"search_seeds": 0})


def test_ahc014_end_to_end_controller_on_cpu_workers(tmp_path: Path, ahc014_workers):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "runs": [{
            "run_id": "ahc-e2e",
            "task": "ahc014",
            "task_options": {"search_seeds": 2, "cpu_limit_s": 5.0},
            "agent": "stub",
            "k": 1,
            "max_rounds": 1,
            "sealed_points": [1],
            "sealed_seeds": 2,
            "job_time_limit_s": 120,
            "stub": {"edits": [["MAX_PASSES = 1000", "MAX_PASSES = 2"]]},
            "paths": {"runs_root": str(tmp_path / "runs")},
        }]
    }))
    specs = load_specs(spec_path)
    ctrl_mod.Controller(
        specs,
        [w.url for w in ahc014_workers["search"]],
        [w.url for w in ahc014_workers["sealed"]],
        poll_s=0.1,
    ).run()

    lines = journal_mod.read(specs[0].run_dir / "journal.jsonl")
    search_results = [l for l in lines if l["kind"] == "result" and l["sealed"] is None]
    assert len(search_results) == 2 and all(r["status"] == "ok" and r["mean_score"] > 0 for r in search_results)
    assert all("gpu_seconds" not in r and r["facts"]["torch"] is None for r in search_results)
