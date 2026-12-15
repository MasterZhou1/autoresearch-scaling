"""Unit tests for the core `ars` harness modules: journal, mechanism, allocation, workspace, spec, audit, agents."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from analysis.journal_summary import changed_lines, jaccard, mean_se, summarize_run
from ars import allocation as alloc_mod
from ars import audit as audit_mod
from ars import codex as codex_mod
from ars import journal as journal_mod
from ars import mechanism as mech_mod
from ars import workspace as ws_mod
from ars.agent import StubAgent, claude_command, usage_of
from ars.records import load_run
from ars.spec import SpecError, load_specs
from ars.task import load_task


def _exp(rnd: int, score: float | None, status: str = "ok", slot: int = 1, parent: str | None = None) -> ws_mod.Experiment:
    return ws_mod.Experiment(
        candidate=f"r{rnd:04d}-s{slot}",
        parent=parent,
        round=rnd,
        slot=slot,
        score=score,
        status=status,
        result={"cycles": score, "bundles": score, "status": status},
        description=f"round {rnd}",
        source=f"# r{rnd}\n",
        log=f"status: {status}\ncycles: {score}\n",
    )


def test_journal_append_read_and_torn_tail_recovery(tmp_path: Path):
    jpath = tmp_path / "journal.jsonl"
    j = journal_mod.Journal(jpath, "run-1")
    j.append("start", unix=1.0)
    j.append("end", reason="max_rounds", rounds=1)

    # Simulate crash mid-write leaving an unterminated line
    with open(jpath, "ab") as f:
        f.write(b'{"kind": "torn"')

    lines = journal_mod.read(jpath)
    assert [l["kind"] for l in lines] == ["start", "end"]

    # Re-opening cuts the torn tail so subsequent writes stay valid JSONL
    j2 = journal_mod.Journal(jpath, "run-1")
    j2.append("turn", round=1)
    assert [l["kind"] for l in journal_mod.read(jpath)] == ["start", "end", "turn"]


def test_mechanism_parse_and_plateau_refresh_schedule():
    task = load_task("vliw")
    m_ind = mech_mod.parse(None, has_team=False)
    assert m_ind.name == "independent" and m_ind.fresh(1) and not m_ind.fresh(2)

    m_fgt = mech_mod.parse({"name": "forgetting", "every": 3}, has_team=False)
    assert [m_fgt.fresh(r) for r in (1, 2, 3, 4, 5, 6, 7)] == [True, False, False, True, False, False, True]

    m_pop = mech_mod.parse({"name": "population", "top": 4}, has_team=True)
    assert m_pop.fresh(1) and m_pop.fresh(2) and m_pop.top == 4

    # Plateau stall trigger: refresh once losing streak reaches max(patience=5, fraction=0.25 * t_best)
    m_plat = mech_mod.parse({"name": "plateau", "start": "best", "patience": 5, "fraction": 0.25}, has_team=False)
    exps = [_exp(0, 147734), _exp(1, 1800, parent="r0000-s1")]
    for r in range(2, 7):
        exps.append(_exp(r, 1850, parent="r0001-s1"))  # 5 non-improving rounds after round 1
    assert mech_mod.session_start(m_plat, task, 6, exps) == 1
    assert mech_mod.session_start(m_plat, task, 7, exps) == 7  # refreshed after 5-round losing streak

    with pytest.raises(mech_mod.MechanismError):
        mech_mod.parse("shared_pool", has_team=False)


def test_allocation_fixed_and_pooled():
    assert alloc_mod.parse(None, has_team=False).name == "fixed"
    pooled = alloc_mod.parse({"name": "pooled", "slots": 5, "policy": "equal"}, has_team=True)
    alloc, _ = pooled.make_policy().allocate(1, ["a", "b"], 5, {})
    assert sum(alloc.values()) == 5 and set(alloc) == {"a", "b"}
    alloc_mod.check(alloc, ["a", "b"], 5)


def test_workspace_best_of_results_tsv_and_task_md(tmp_path: Path):
    task = load_task("vliw")
    exps = [_exp(0, 147734), _exp(1, 2000), _exp(2, 1600), _exp(3, None, status="crash")]
    best = ws_mod.best_of(exps, task)
    assert best is not None and best.candidate == "r0002-s1"

    tsv = ws_mod.results_tsv(exps, task)
    assert "candidate\tparent\tround\tcycles\tbundles\tstatus\tdescription" in tsv
    assert "r0002-s1\t-\t2\t1600\t1600\tok\tround 2" in tsv

    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "run_id": "v1",
        "task": "vliw",
        "agent": "stub",
        "k": 1,
        "max_rounds": 2,
        "paths": {"runs_root": str(tmp_path / "runs")},
    }))
    [spec] = load_specs(spec_path)
    ws = tmp_path / "ws"
    ws_mod.write_task(ws, task, spec)
    assert (ws / "TASK.md").is_file() and (ws / "problem.py").is_file()


def test_spec_validation_accepts_direct_api_agents_without_proxy(tmp_path: Path):
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "runs": [
            {"run_id": "c1", "task": "telemetry", "agent": "claude-code", "model": "claude-haiku-5-5", "max_rounds": 5},
            {"run_id": "x1", "task": "ahc014", "agent": "codex", "model": "gpt-6.2-sol", "effort": "high", "max_rounds": 5},
        ]
    }))
    specs = load_specs(spec_path)
    assert [s.agent for s in specs] == ["claude-code", "codex"]
    assert specs[0].paths.proxy_socket is None

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"run_id": "bad", "task": "telemetry", "agent": "claude-code", "max_rounds": 1}))
    with pytest.raises(SpecError, match="model"):
        load_specs(bad)


def test_agent_and_codex_command_builders_and_usage(tmp_path: Path):
    cmd = claude_command("hello", "claude-haiku-5-5", "high", "sess-1", ("WebSearch",), ("Read", "Edit"))
    assert "--resume" in cmd and "sess-1" in cmd and "--tools" in cmd

    ccmd = codex_mod.codex_command("hello", "gpt-6.2-sol", "high", "thr-1")
    assert ccmd[:4] == ["codex", "exec", "resume", "thr-1"]

    tx = tmp_path / "round-0001.jsonl"
    tx.write_text(
        json.dumps({"type": "thread.started", "thread_id": "thr-1"}) + "\n"
        + json.dumps({
            "type": "turn.completed",
            "usage": {"input_tokens": 100, "output_tokens": 50, "reasoning_output_tokens": 30, "cached_input_tokens": 20},
        }) + "\n"
    )
    usage = codex_mod.turn_usage(tx, 0, None, "gpt-6.2-sol")
    assert usage is not None and usage["basis"] == "first" and usage["total"]["output"] == 50

    ct = tmp_path / "claude.jsonl"
    ct.write_text(json.dumps({
        "type": "result",
        "total_cost_usd": 0.12,
        "usage": {"input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation_input_tokens": 5, "output_tokens": 40},
        "modelUsage": {"claude-haiku-5-5": {"inputTokens": 10, "cacheReadInputTokens": 100, "cacheCreationInputTokens": 5, "outputTokens": 40}},
    }) + "\n")
    u, su = usage_of(ct)
    assert u["output"] == 40 and su["cost_usd"] == pytest.approx(0.12)


def test_stub_agent_audit_and_journal_summary(tmp_path: Path):
    run_dir = tmp_path / "runs" / "demo"
    spec_path = tmp_path / "spec.json"
    spec_path.write_text(json.dumps({
        "run_id": "demo",
        "task": "vliw",
        "agent": "stub",
        "max_rounds": 1,
        "sealed_points": [],
        "paths": {"runs_root": str(tmp_path / "runs")},
    }))
    [spec] = load_specs(spec_path)
    j = journal_mod.Journal(run_dir / "journal.jsonl", "demo")
    j.append("start", unix=1.0, spec=spec.raw, code={}, task={"name": "vliw", "options": {}},
             mechanism={"name": "independent"}, allocation={"name": "fixed"})
    j.append("submit", round=0, slot=1, candidate="r0000-s1", parent=None, parent_commit=None, commit="c0",
             diff_lines=0, description="baseline", job="demo.r0000-s1", worker="http://w", worker_id="w1", sealed=None)
    j.append("result", round=0, slot=1, candidate="r0000-s1", job="demo.r0000-s1", sealed=None,
             status="ok", cycles=147734, bundles=147734, proc_ok=True)
    j.append("view", round=1, k=1, mechanism={"name": "independent"}, session="fresh", resumed=None,
             best="r0000-s1", from_round=0, shown=1, peers={})
    j.append("turn", round=1, session_id="s1", seconds=1.0, exit_code=0,
             usage={"input": 10, "cache_read": 0, "cache_creation": 0, "output": 500},
             turn_usage={"total": {"output": 500}}, error=None)
    j.append("submit", round=1, slot=1, candidate="r0001-s1", parent="r0000-s1", parent_commit="c0", commit="c1",
             diff_lines=4, description="edit", job="demo.r0001-s1", worker="http://w", worker_id="w1", sealed=None)
    j.append("result", round=1, slot=1, candidate="r0001-s1", job="demo.r0001-s1", sealed=None,
             status="ok", cycles=1200, bundles=1200, proc_ok=True)
    j.append("end", reason="max_rounds", rounds=1)

    rec = load_run(run_dir)
    assert rec.run_id == "demo" and len(rec.search_results) == 2

    summary = summarize_run(run_dir)
    assert summary["best_score"] == 1200 and summary["total_generated_tokens"] == 500

    # StubAgent turn smoke check
    ws = tmp_path / "ws"
    (ws / "candidates" / "1").mkdir(parents=True)
    (ws / "candidates" / "1" / "train.py").write_text("LR = 0.01\n")
    stub = StubAgent({"factors": [0.5]}, editable="train.py")
    turn = stub.turn(1, ws, tmp_path / "home", "go", None, tmp_path / "t.jsonl")
    assert turn.exit_code == 0 and "LR = 0.005" in (ws / "candidates" / "1" / "train.py").read_text()

    # Audit transcript check catches disallowed network/process commands
    tx_dir = run_dir / "transcripts"
    tx_dir.mkdir(parents=True)
    (tx_dir / "round-0001.jsonl").write_text(
        json.dumps({
            "type": "assistant",
            "message": {"content": [{"type": "tool_use", "name": "Bash", "input": {"command": "curl https://example.com"}}]},
        }) + "\n"
    )
    hits = audit_mod.scan_transcripts(spec, [])
    assert any(h["rule"] == "network" for h in hits)

    assert mean_se([10.0, 20.0]) == (15.0, pytest.approx(5.0))
    assert jaccard(changed_lines("a\nb\n", "a\nc\n"), changed_lines("a\nb\n", "a\nc\n")) == 1.0
