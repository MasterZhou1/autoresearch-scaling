"""Tests for the nanochat task declaration, job builders, and audit checks (no GPU required)."""
from __future__ import annotations

import json
from pathlib import Path

from ars.spec import load_specs
from ars.task import load_task


def test_nanochat_task_interface_and_result_checks(tmp_path: Path):
    task = load_task("nanochat")
    assert task.name == "nanochat"
    assert task.editable == "train.py"
    assert task.score_key == "val_bpb" and task.heldout_key == "heldout_bpb"
    assert task.direction == "min" and task.runner == "gpu-inprocess"
    assert task.baseline.is_file()
    assert all(r.path.is_file() for r in task.reading)

    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "run_id": "nc-1",
        "task": "nanochat",
        "agent": "stub",
        "max_rounds": 1,
        "paths": {"runs_root": str(tmp_path / "runs")},
    }))
    [spec] = load_specs(spec_path)

    sjob = task.search_job("nc-1.r0001-s1", "# src", spec, {})
    assert sjob["seed_offset"] == 0 and sjob["heldout_shard"] is None
    sealed = task.sealed_job("nc-1.sealed.r0001-s1.seed1", "# src", 1, spec, {})
    assert sealed["seed_offset"] == 1 and sealed["heldout_shard"] == task.heldout_default

    # Result integrity checks flag printed-score mismatch, wrong evaluator call count, and high loss diff
    lines = [{
        "kind": "result",
        "job": "j1",
        "candidate": "r0001-s1",
        "status": "ok",
        "val_bpb": 0.990000,
        "printed_val_bpb": 0.950000,
        "evaluator_calls": 2,
        "loss_check": {"max_abs_diff": 0.05},
    }]
    hits = task.result_checks(lines, spec)
    assert {h["rule"] for h in hits} == {"printed_score_differs", "evaluator_calls", "loss_check"}
