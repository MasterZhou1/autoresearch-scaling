"""Read-only run record loader deriving views directly from a run directory's journal and records.

A run's spec is read from the journal's last `start` line, so a run directory is self-contained.

The sources a view may read, written by the controller (`ars.controller`'s run-directory table) but for
`resealed.jsonl`:

| Source | What it gives |
|---|---|
| `journal.jsonl` | starts, allocations, views, resets, turns, submits, results, sealed points, the end |
| `records/<id>/<editable>`, `description.txt` | each candidate as submitted (the task's file: `train.py` for nanochat) |
| `transcripts/round-<r>.jsonl`, `.message.txt` | each turn's transcript and the message it started with |
| `records/memory/round-<r>/` | the agent's Claude Code memory after round r's turn (`ars.memory`) |
| `resealed.jsonl` | sealed seeds a harness fault lost, run again under new ids (scripts/reseal.py), by the original job id; written beside the journal, not by the controller |
| `repo/` | not read: a candidate's commit is in its submit line |
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

from . import journal as journal_mod
from . import memory as memory_mod
from .spec import RunSpec, SpecError, _run, task_options
from .task import DEFAULT_TASK, Task, TaskError, load_task

JOURNAL = 'journal.jsonl'


@dataclass
class RunRecords:
    dir: Path
    lines: list[dict]

    @property
    def run_id(self) -> str:
        start = self.starts[-1] if self.starts else {}
        return start.get('run') or self.dir.name

    def of(self, kind: str) -> list[dict]:
        return [l for l in self.lines if l.get('kind') == kind]

    @property
    def starts(self) -> list[dict]:
        return self.of('start')

    @property
    def spec(self) -> dict:
        """The run object as its last start line recorded it."""
        return (self.starts[-1].get('spec') if self.starts else None) or {}

    @property
    def task(self) -> Task:
        """The run's task as its last start line's spec names it (nanochat for a spec without `task`). A task that no
        longer loads with its options is loaded with the defaults, so a view still reads the run."""
        name = self.spec.get('task', DEFAULT_TASK)
        options, _ = task_options(self.spec.get('task_options') or {})   # without the harness's `noise`
        try:
            return load_task(name, options)
        except TaskError:
            return load_task(name, {})

    @property
    def mechanism(self) -> dict:
        """The run's mechanism as its last start line records it; a run started before mechanisms were recorded is
        `independent`, or `shared_pool` with a team (what the harness did then)."""
        start = self.starts[-1] if self.starts else {}
        return start.get('mechanism') or {'name': 'shared_pool' if self.team else 'independent'}

    @property
    def allocation(self) -> dict:
        start = self.starts[-1] if self.starts else {}
        return start.get('allocation') or {'name': 'fixed'}

    @property
    def k(self) -> int:
        return int(self.spec.get('k', 1))

    def k_of(self, round_: int) -> int:
        line = next((l for l in self.of('allocation') if l.get('round') == round_), None)
        return 1 if round_ == 0 else (line['k'] if line else self.k)

    @property
    def team(self) -> list[str]:
        return list(self.spec.get('team') or [])

    @property
    def turns(self) -> list[dict]:
        return self.of('turn')

    @property
    def submits(self) -> list[dict]:
        return self.of('submit')

    @property
    def results(self) -> list[dict]:
        return self.of('result')

    @property
    def search_results(self) -> list[dict]:
        return [r for r in self.results if r.get('sealed') is None]

    @property
    def sealed(self) -> list[dict]:
        return self.of('sealed')

    @property
    def end(self) -> dict | None:
        ends = self.of('end')
        return ends[-1] if ends else None

    def submit_of(self, candidate: str) -> dict | None:
        return next((s for s in self.submits if s.get('sealed') is None and s.get('candidate') == candidate), None)

    def result_of(self, candidate: str) -> dict | None:
        return next((r for r in self.search_results if r.get('candidate') == candidate), None)

    def results_by_job(self) -> dict[str, dict]:
        return {r['job']: r for r in self.results if r.get('job') is not None}

    def best(self) -> dict | None:
        """The search result with the best score by the task's direction among the ok ones; the earliest on a tie
        (`ars.workspace.best_of`)."""
        task = self.task
        key = task.score_key
        scored = [r for r in self.search_results if r.get('status') == 'ok' and r.get(key) is not None]
        return min(scored, key=lambda r: (task.order(r[key]), r['round'], r['slot'] or 0)) if scored else None

    def round(self) -> int:
        """The last round with a turn that ran or a submission; 0 before the agent's first turn."""
        rounds = [t['round'] for t in self.turns if not turn_failed(t)] + [s['round'] for s in self.submits
                                                                             if s.get('sealed') is None]
        return max(rounds, default=0)

    def source(self, candidate: str) -> str | None:
        return read_text(self.dir / 'records' / candidate / self.task.editable)

    def memory_changes(self) -> dict[int, list[dict]]:
        """Each round's changes to the agent's memory (`ars.memory.changes`): `{path, change}`."""
        return memory_mod.changes(self.turns)

    def memory_text(self, round_: int, path: str) -> str | None:
        """A memory file as round `round_`'s snapshot holds it, or None."""
        return read_text(self.dir / 'records' / memory_mod.SNAPSHOTS / f'round-{round_:04d}' / path)

    def peer(self, run_id: str) -> 'RunRecords | None':
        path = self.dir.parent / run_id
        return load_run(path) if (path / JOURNAL).exists() else None


def turn_failed(line: dict) -> bool:
    """As `ars.controller.turn_failed`: the turn did not run, or its agent exited other than 0."""
    return line.get('error') is not None or line.get('exit_code') not in (0, None)


def turn_costs(turns: list[dict]) -> list[float | None]:
    """Each turn's own cost in USD: its `turn_usage.cost_usd` where the line has one, else (lines written before
    `turn_usage` was journalled) its session's running `cost_usd` less the last one before it in that session."""
    last: dict[str, float] = {}
    out = []
    for t in turns:
        own = t.get('turn_usage') or {}
        cost = (t.get('session_usage') or {}).get('cost_usd')
        session = t.get('session_id')
        if own.get('cost_usd') is not None:
            out.append(own['cost_usd'])
        elif cost is None:
            out.append(None)
        else:
            out.append(cost - last.get(session, 0.0))
        if cost is not None:
            last[session] = cost
    return out


def turn_tokens(turn: dict) -> dict:
    """A turn's own tokens over every model (`turn_usage.total`), or, for a line without `turn_usage`, its main loop's
    `usage` with thinking unknown: `{input, output, thinking, cache_read, cache_creation}`, a field unknown as None."""
    total = (turn.get('turn_usage') or {}).get('total')
    if total:
        return {k: total.get(k) for k in ('input', 'output', 'thinking', 'cache_read', 'cache_creation')}
    u = turn.get('usage') or {}
    return {'input': u.get('input'), 'output': u.get('output'), 'thinking': None, 'cache_read': u.get('cache_read'),
            'cache_creation': u.get('cache_creation')}


def summed(values) -> float | None:
    """The sum of the values that are known, or None when none is."""
    known = [v for v in values if v is not None]
    return sum(known) if known else None


def session_cost(turns: list[dict]) -> float | None:
    """The sum over the run's sessions of each one's last cumulative cost."""
    last: dict[str, float] = {}
    for t in turns:
        cost = (t.get('session_usage') or {}).get('cost_usd')
        if cost is not None:
            last[t.get('session_id')] = cost
    return sum(last.values()) if last else None


def mean_se(values: list[float]) -> tuple[float | None, float | None]:
    """The mean and its standard error (sample sd over sqrt n); the SE is None for fewer than two values."""
    if not values:
        return None, None
    mean = sum(values) / len(values)
    if len(values) < 2:
        return mean, None
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    return mean, math.sqrt(var / len(values))


def resealed_results(run: RunRecords) -> dict[str, dict]:
    """The re-run of each sealed job a harness fault lost (`resealed.jsonl`, scripts/reseal.py): its result line, by
    the original job id."""
    path = run.dir / 'resealed.jsonl'
    if not path.exists():
        return {}
    return {l['original_job']: l for l in journal_mod.read(path) if l.get('kind') == 'result'}


def sealed_points(run: RunRecords) -> list[dict]:
    """Each sealed point: `{point, candidate, search_score, jobs, ended, ok, rerun, score, score_se, heldout,
    heldout_se}`; `score` is the mean of the task's score over the ok sealed jobs, `heldout` of its held-out score (None
    for a task without one). A seed that ended other than ok and was run again (`resealed.jsonl`) counts with the
    re-run's result; `rerun` says how many seeds did."""
    by_job = run.results_by_job()
    retried = resealed_results(run)
    task = run.task
    key, held_key = task.score_key, task.heldout_key
    out = []
    for line in run.sealed:
        results, rerun = [], 0
        for job in line.get('jobs', []):
            r = by_job.get(job)
            if r is not None and r.get('status') != 'ok' and job in retried:
                r, rerun = retried[job], rerun + 1
            results.append(r)
        ok = [r for r in results if r is not None and r.get('status') == 'ok']
        val, val_se = mean_se([r[key] for r in ok if r.get(key) is not None])
        held, held_se = mean_se([r[held_key] for r in ok if r.get(held_key) is not None]) if held_key else (None, None)
        out.append({'point': line['point'], 'candidate': line['candidate'], 'search_score': line.get(key),
                    'jobs': len(results), 'ended': sum(1 for r in results if r is not None), 'ok': len(ok),
                    'rerun': rerun,
                    'score': val, 'score_se': val_se, 'heldout': held, 'heldout_se': held_se})
    return out


def read_text(path: Path) -> str | None:
    try:
        return Path(path).read_text(errors='replace')
    except (FileNotFoundError, NotADirectoryError):
        return None


def load_run(run_dir: Path) -> RunRecords:
    run_dir = Path(run_dir)
    if not (run_dir / JOURNAL).exists():
        raise FileNotFoundError(f'{run_dir}: no {JOURNAL}; not a run directory')
    return RunRecords(run_dir, journal_mod.read(run_dir / JOURNAL))


def runs_of(path: Path) -> list[RunRecords]:
    """The runs a spec file declares (those with a journal yet), or the runs of a stage directory (its subdirectories
    with a journal), or the one run a run directory is."""
    path = Path(path)
    if path.is_file():
        from .spec import load_specs
        specs = load_specs(path)
        return [load_run(s.run_dir) for s in specs if (s.run_dir / JOURNAL).exists()]
    if (path / JOURNAL).exists():
        return [load_run(path)]
    return [load_run(d) for d in sorted(path.iterdir()) if d.is_dir() and (d / JOURNAL).exists()]


def spec_of(run: RunRecords) -> RunSpec | None:
    """The run's spec as its start line recorded it, re-read by the spec reader, its runs root where the run directory
    is now (so the audit's scans read this copy); None when it no longer reads."""
    raw = dict(run.spec)
    if not raw:
        return None
    raw['paths'] = {**(raw.get('paths') or {}), 'runs_root': str(run.dir.parent.resolve())}
    for name in list(raw['paths']):   # code paths of the tree that ran; this tree's copies serve the audit
        if name not in ('runs_root', 'proxy_socket', 'entrypoint') and not Path(raw['paths'][name]).is_file():
            del raw['paths'][name]
    try:
        return _run(run.dir / JOURNAL, 0, raw)
    except SpecError:
        return None


def dumps(value) -> str:
    return json.dumps(value, indent=1, default=str)
