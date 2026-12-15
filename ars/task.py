"""The task interface: what a task directory declares, and the registry that finds a task by the spec's name.

A task is a directory `tasks/<name>/` whose `task.py` has a function `make(options: dict) -> Task`. The harness reads
only that declaration; nothing in `ars/` names a task or knows its judge. `options` is the spec's `task_options`
object; a task refuses an option it does not know with `TaskError`, which the spec reader names as the field.

The parts every task declares (class attributes of `Task`, set by each task's subclass):

| Part | Type | What it is |
|---|---|---|
| `name` | str | the spec's `task` |
| `editable` | str | the one file in each slot (`candidates/<i>/<editable>`), and the tree entry of each candidate's commit |
| `source_key` | str | the job's field that carries the candidate's source |
| `baseline` | Path | round 0's candidate; the spec's `paths.baseline` overrides it |
| `reading` | tuple of `Reading` | read-only files copied into the workspace; a `Reading` with a `spec_key` is overridden by `paths.<spec_key>` |
| `runner` | str | `gpu-inprocess` (the persistent GPU worker runs the candidate in its own process) or `cpu-subprocess` (a CPU worker runs the task's judge command per job) |
| `job_time_limit_s` | float | the spec's default for `job_time_limit_s`: the worker's limit on one job |
| `score_key`, `direction`, `score_format` | str | the journal key of the score, `min` or `max`, and its format spec for results.tsv and the messages |
| `heldout_key` | str or None | the journal key of the held-out score of a sealed job, or None when the task has no held-out set |
| `heldout_default` | str or None | the spec's default for `heldout_shard` (a file name in the sealed worker's `--heldout-dir`); None when unused |
| `sealed_seeds` | int | the spec's default for `sealed_seeds` |
| `sealed_one_job` | bool | whether one sealed job covers all `sealed_seeds` (VLIW: one judge call over 32 inputs), else one job per seed |
| `salts` | tuple of str | the secret evaluation seeds a run gets at its first start (`eval_seeds.json` in the run directory, never in a workspace) |
| `statuses` | tuple of str | the result statuses the task's jobs end with; `worker_died` is every task's |
| `columns` | tuple of `Column` | results.tsv's columns between the score and the status |
| `result_keys` | tuple of str | a result line's fields after `status`, in order; each is read from the worker's result by its name, except `log` (the records' path of the job's log) |
| `task_md` | Path | the TASK.md template (`str.format` fields: `k`, `s`, `peers`, `peer_parent`, and `task_md_fields`) |
| `allowed_tools` | tuple or None | Claude Code's `--tools` (the built-in tools available), or None for its default set |
| `disallowed_tools` | tuple | Claude Code's `--disallowedTools` |
| `candidate_rules` | dict | the audit's rules over each candidate's diff: name to regular expression |
| `takes_noise` | bool | whether the spec may give the run evaluator noise (`task_options.noise`, `ars.noise`); then the task has `noisy_view` |

Its methods, by who calls them:

| Method | Caller | What it gives |
|---|---|---|
| `search_job`, `sealed_job` | the controller | the job dict sent to a worker |
| `job_from_submit` | the controller | the same job again, rebuilt from its submit line, for a worker that never received it |
| `submit_fields`, `sealed_fields` | the controller | the task's fields at the end of a submit line, and inside its `sealed` object |
| `unsent_result` | the controller | a result line's fields after `status` for a slot whose file was not a regular file |
| `task_md_fields` | the workspace | TASK.md's task-specific fields |
| `noisy_view` | the controller | under evaluator noise, a search result line and its log as the agent sees them: the noisy score, and nothing that tells the true one |
| `assets` | conditions.json | the identity of the judge's own files (VLIW: the judge's and the simulator's sha256) |
| `transcript_names`, `result_checks` | the audit | names whose mention in a tool call is a hit; the task's rules over its result lines |
| `candidate_checks` | the audit | hits on a candidate's changed lines from rules that read the whole file, parent and candidate (VLIW: the AST): `(rule, change, line)` |
| `check_job`, `describe_job` | the worker | the accepted job (or why it is refused); its words in the worker's log |
| `inprocess` | a `gpu-inprocess` worker | the hooks the in-process runner calls (`ars.runners.inprocess`) |
| `judge_argv`, `judge_result` | a `cpu-subprocess` worker | the judge's command for one job; its result, from the judge's output |
"""
from __future__ import annotations

import importlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

REPO = Path(__file__).resolve().parent.parent
TASKS = REPO / 'tasks'
DEFAULT_TASK = 'nanochat'
RUNNERS = ('gpu-inprocess', 'cpu-subprocess')
COMMON_RESULT_KEYS = ('started', 'ended', 'error', 'log', 'proc_ok', 'worker_pid', 'facts')


class TaskError(ValueError):
    """A task cannot be found, or refuses its options; the message names the option."""


@dataclass(frozen=True)
class Reading:
    name: str                  # the file's name in the workspace
    path: Path                 # where it is read from
    spec_key: str | None = None   # the spec's `paths.<spec_key>` overrides `path`


@dataclass(frozen=True)
class Column:
    name: str                       # results.tsv's header
    value: Callable[[dict], str]    # the cell, from the experiment's result line


class Task:
    name: str
    editable: str
    source_key: str
    baseline: Path
    reading: tuple[Reading, ...] = ()
    runner: str
    job_time_limit_s: float
    score_key: str
    direction: str = 'min'
    score_format: str
    heldout_key: str | None = None
    heldout_default: str | None = None
    sealed_seeds: int
    sealed_one_job: bool = False
    salts: tuple[str, ...] = ()
    statuses: tuple[str, ...] = ('ok', 'crash', 'timeout', 'worker_died')
    columns: tuple[Column, ...] = ()
    result_keys: tuple[str, ...]
    task_md: Path
    allowed_tools: tuple[str, ...] | None = None
    disallowed_tools: tuple[str, ...] = ('WebSearch', 'WebFetch')
    candidate_rules: dict[str, str] = {}
    takes_noise: bool = False

    def __init__(self, options: dict | None = None):
        self.options = dict(options or {})
        unknown = sorted(set(self.options) - set(self.option_defaults()))
        if unknown:
            raise TaskError(f'task_options.{unknown[0]}: the task {self.name} has no such option '
                            f'(it takes: {", ".join(sorted(self.option_defaults())) or "none"})')

    def option_defaults(self) -> dict:
        """The options the task takes, with their defaults."""
        return {}

    def option(self, name: str):
        return self.options.get(name, self.option_defaults()[name])

    # -- scores --

    def fmt(self, value) -> str:
        """A score as results.tsv and the messages show it; `-` for none."""
        return '-' if value is None else format(value, self.score_format)

    def order(self, score: float) -> float:
        """A sort key under which lower is better."""
        return score if self.direction == 'min' else -score

    def better(self, a: float, b: float) -> bool:
        return self.order(a) < self.order(b)

    # -- the controller's side --

    def search_job(self, job_id: str | None, source: str, spec, salts: dict) -> dict:
        raise NotImplementedError

    def sealed_job(self, job_id: str, source: str, seed: int, spec, salts: dict) -> dict:
        raise NotImplementedError

    def job_from_submit(self, line: dict, source: str, spec, salts: dict) -> dict:
        raise NotImplementedError

    def sealed_job_ids(self, run_id: str, candidate: str, spec) -> list[tuple[int, str]]:
        """A sealed point's (seed index, job id) pairs."""
        if self.sealed_one_job:
            return [(1, f'{run_id}.sealed.{candidate}')]
        return [(i, f'{run_id}.sealed.{candidate}.seed{i}') for i in range(1, spec.sealed_seeds + 1)]

    def submit_fields(self, job: dict) -> dict:
        return {}

    def sealed_fields(self, job: dict) -> dict:
        return {}

    def unsent_result(self, error: str) -> dict:
        out = {k: None for k in self.result_keys}
        out['error'] = error
        return out

    def task_md_fields(self, spec) -> dict:
        return {}

    def noisy_view(self, line: dict, log: str, noisy) -> tuple[dict, str]:
        """Under evaluator noise (`ars.noise`): a search result line and its log as the agent sees them, its score
        `noisy` and nothing that tells the true one."""
        raise TaskError(f'the task {self.name} takes no noise')

    def assets(self) -> dict:
        """The identity of what the task's judge reads beyond the spec's files (conditions.json)."""
        return {}

    # -- the audit's side --

    def transcript_names(self, spec) -> dict[str, str]:
        return {}

    def result_checks(self, lines: list[dict], spec) -> list[dict]:
        return []

    def candidate_checks(self, old: str, new: str) -> list[tuple[str, str, str]]:
        return []

    # -- the worker's side --

    def check_job(self, job: dict) -> tuple[str | None, dict | None]:
        raise NotImplementedError

    def describe_job(self, job: dict) -> str:
        return ''

    def inprocess(self):
        raise TaskError(f'the task {self.name} has no in-process runner')

    def judge_argv(self, job: dict, job_dir: Path) -> list[str]:
        raise TaskError(f'the task {self.name} has no judge command')

    def judge_result(self, job: dict, job_dir: Path, exit_code: int | None, timed_out: bool) -> tuple[dict, str]:
        raise TaskError(f'the task {self.name} has no judge command')


def load_task(name: str, options: dict | None = None) -> Task:
    """The task `tasks/<name>/task.py` declares, made with `options`; `TaskError` if there is none."""
    if not isinstance(name, str) or not name.isidentifier() or not (TASKS / name / 'task.py').is_file():
        known = sorted(p.parent.name for p in TASKS.glob('*/task.py'))
        raise TaskError(f'no task {name!r}: expected one of {", ".join(known)}')
    module = importlib.import_module(f'tasks.{name}.task')
    task = module.make(options or {})
    if task.runner not in RUNNERS:
        raise TaskError(f'task {name}: runner {task.runner!r} is not one of {RUNNERS}')
    missing = [k for k in COMMON_RESULT_KEYS if k not in task.result_keys]
    if missing:
        raise TaskError(f'task {name}: result_keys lacks {missing}')
    return task


def finite(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)
