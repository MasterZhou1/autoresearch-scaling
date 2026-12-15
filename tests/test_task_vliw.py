"""Tests for the VLIW kernel task: pinned assets, judge, AST checks, variants, and CPU worker round loop."""
from __future__ import annotations

import json
import shutil
import stat
from pathlib import Path

import pytest

from ars import controller as ctrl_mod
from ars import journal as journal_mod
from ars.spec import load_specs
from ars.task import TaskError, load_task
from conftest import REPO
from tasks.vliw import fetch, judge, mutation
from tasks.vliw.task import VENDOR

EXPECTED_SANDBOX = "bwrap" if shutil.which("bwrap") else "none"
variants = judge.variants
SOLVER = REPO / "tests" / "vliw_reference_solver.py"


def test_vendored_vliw_assets_match_pinned_sha256():
    assert fetch.check(VENDOR) == []


def test_vliw_judge_baseline_and_error_statuses(tmp_path: Path):
    base = judge.evaluate(VENDOR / "perf_takehome.py", stream="search", salt="unit-salt", n=1, workdir=tmp_path)
    assert base["status"] == "ok"
    assert base["cycles"] == 147734
    assert base["sandbox"] == EXPECTED_SANDBOX

    # Reference solver passes and is >10x faster than baseline
    fast = judge.evaluate(SOLVER, stream="search", salt="unit-salt", n=1, workdir=tmp_path)
    assert fast["status"] == "ok" and fast["cycles"] < 15000

    # Crashing builder
    bad = tmp_path / "crash.py"
    bad.write_text("raise RuntimeError('boom')\n")
    r_crash = judge.evaluate(bad, stream="search", salt="unit-salt", n=1, workdir=tmp_path)
    assert r_crash["status"] == "crash" and r_crash["cycles"] is None

    # Invalid program shape check
    prog, err = judge.check_program([{"load": [["const", 0, 0.5]]}])
    assert prog is None and "not an op name and integers" in (err or "")


def test_vliw_problem_mutation_ast_detector():
    clean = "class KernelBuilder:\n    def build_kernel(self, *a): return []\n"
    mutated = clean + "problem.SLOT_LIMITS['valu'] = 999\n"
    hits = mutation.check(clean, mutated, VENDOR / "problem.py")
    assert len(hits) >= 1


def test_vliw_procedural_variants_are_deterministic_and_verified(tmp_path: Path):
    v1 = variants.resolve(3)
    v2 = variants.resolve("v3")
    assert v1 == v2 and not v1.stock and v1.sha256() == v2.sha256()
    assert variants.resolve(4).sha256() != v1.sha256()

    files = variants.files(v1)
    assert files.problem.is_file() and files.baseline.is_file()
    res_base = judge.evaluate(files.baseline, stream="search", salt="v-salt", n=1, variant="v3", workdir=tmp_path)
    res_fast = judge.evaluate(SOLVER, stream="search", salt="v-salt", n=1, variant="v3", workdir=tmp_path)
    assert res_base["status"] == "ok" and res_base["cycles"] == files.baseline_cycles
    assert res_fast["status"] == "ok" and res_fast["cycles"] * 5 < res_base["cycles"]

    with pytest.raises(TaskError, match="task_options.variant"):
        load_task("vliw", {"variant": -1})


def test_vliw_end_to_end_controller_on_cpu_workers(tmp_path: Path, vliw_workers):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "runs": [{
            "run_id": "vliw-e2e",
            "task": "vliw",
            "task_options": {"search_seeds": 1},
            "agent": "stub",
            "k": 1,
            "max_rounds": 1,
            "sealed_points": [1],
            "sealed_seeds": 1,
            "job_time_limit_s": 120,
            "stub": {"edits": [["# baseline", "# baseline"]]},
            "paths": {"runs_root": str(tmp_path / "runs")},
        }]
    }))
    specs = load_specs(spec_path)
    c = ctrl_mod.Controller(
        specs,
        [w.url for w in vliw_workers["search"]],
        [w.url for w in vliw_workers["sealed"]],
        poll_s=0.1,
    )
    c.run()

    run_dir = specs[0].run_dir
    seeds_file = run_dir / "eval_seeds.json"
    assert seeds_file.is_file()
    assert stat.S_IMODE(seeds_file.stat().st_mode) == 0o600

    lines = journal_mod.read(run_dir / "journal.jsonl")
    results = [l for l in lines if l["kind"] == "result" and l["sealed"] is None]
    assert len(results) == 2
    assert all(r["status"] == "ok" and r["cycles"] == 147734 for r in results)
    assert all("gpu_seconds" not in r and r["facts"]["torch"] is None for r in results)
    sealed_results = [l for l in lines if l["kind"] == "result" and l["sealed"] is not None]
    assert len(sealed_results) == 1 and sealed_results[0]["status"] == "ok"
