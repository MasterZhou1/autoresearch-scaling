"""Lightweight run-journal summarizer for local `ars` experiment directories.

Reads `<run>/journal.jsonl` and `<run>/records/<candidate>/` read-only and extracts
per-round best-so-far trajectories, effective work (generated tokens), edit diffs, and
sealed evaluation summaries.
"""
from __future__ import annotations

import difflib
import math
import statistics
from pathlib import Path

from ars.records import RunRecords, load_run


def mean_se(values: list[float]) -> tuple[float | None, float | None]:
    """Return `(mean, standard_error)` with `se = None` for fewer than 2 values."""
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    return mean, statistics.stdev(values) / math.sqrt(len(values))


def changed_lines(old: str, new: str) -> set[str]:
    """Return normalized added/removed non-blank lines between two source strings."""
    out = set()
    for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm="", n=0):
        if line[:1] in "+-" and not line.startswith(("+++", "---")):
            body = " ".join(line[1:].split())
            if body:
                out.add(line[0] + body)
    return out


def jaccard(a: set, b: set) -> float | None:
    """Jaccard similarity between two sets, or `None` if both are empty."""
    if not a and not b:
        return None
    return len(a & b) / len(a | b)


def summarize_run(run_dir: Path) -> dict:
    """Summarize one local run directory from its journal."""
    rec: RunRecords = load_run(run_dir)
    task = rec.task
    score_key = task.score_key
    turns = {t["round"]: t for t in rec.turns}
    submits = {s["candidate"]: s for s in rec.submits if s.get("sealed") is None}
    results = {r["candidate"]: r for r in rec.search_results}

    rows = []
    best_score = None
    best_cid = None
    cum_output = 0

    for cid in sorted(submits, key=lambda c: (submits[c]["round"], submits[c]["slot"])):
        sub = submits[cid]
        res = results.get(cid)
        rnd = sub["round"]
        turn = turns.get(rnd, {})
        if rnd > 0 and sub["slot"] == 1:
            usage = (turn.get("turn_usage") or {}).get("total") or turn.get("usage") or {}
            cum_output += int(usage.get("output") or 0)
        score = res.get(score_key) if res and res.get("status") == "ok" else None
        improved = score is not None and (best_score is None or task.better(score, best_score))
        if improved:
            best_score, best_cid = score, cid
        rows.append({
            "run": rec.run_id,
            "task": task.name,
            "round": rnd,
            "slot": sub["slot"],
            "candidate": cid,
            "status": res["status"] if res else "pending",
            "score": score,
            "best_so_far": best_score,
            "best_candidate": best_cid,
            "improved": improved if rnd > 0 else False,
            "diff_lines": sub.get("diff_lines"),
            "cum_generated_tokens": cum_output,
        })

    return {
        "run_id": rec.run_id,
        "task": task.name,
        "mechanism": rec.mechanism,
        "rounds": max((r["round"] for r in rows), default=0),
        "best_score": best_score,
        "best_candidate": best_cid,
        "total_generated_tokens": cum_output,
        "rows": rows,
    }


def load_stage(stage_dir: Path) -> list[dict]:
    """Summarize every run directory under `stage_dir` that contains a `journal.jsonl`."""
    stage_dir = Path(stage_dir)
    out = []
    for child in sorted(stage_dir.iterdir()):
        if child.is_dir() and (child / "journal.jsonl").exists():
            out.append(summarize_run(child))
    return out
