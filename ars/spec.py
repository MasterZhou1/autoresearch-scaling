"""The run spec: one reader for the JSON file that declares one or several runs, and its one failure rule.

A spec file is either one run object or `{"runs": [run, ...]}`; the runs of one file are driven by one controller, and
a team's runs must be in the same file. A field that is missing or of the wrong type raises `SpecError`, which names
the file, the run and the field. Relative paths are read against the spec file's directory.

| Field | Type | Default | What it is |
|---|---|---|---|
| `run_id` | str | required | the run's name: letters, digits, `-`, `_`, `.` |
| `task` | str | `nanochat` | the task (`tasks/<name>/task.py`, `ars.task`); its declaration gives the defaults marked "the task's" |
| `task_options` | object | {} | the task's own options (`tasks/<name>/task.py`); an option the task does not take is an error |
| `task_options.noise` | object or absent | absent | evaluator noise, read by the harness and not passed to the task: `{"sd": SD, "seed": SEED, "repeats": R}` (SD ≥ 0 in the score's units, R ≥ 1, default 1); the agent sees each search score plus the mean of R N(0, SD) draws, and the sealed pick follows it; the sealed jobs are exact (`ars.noise`). Only for a task that takes it (`Task.takes_noise`: vliw) |
| `agent` | str | `claude-code` | `claude-code`, `codex` (`ars.codex`), or `stub` (tests) |
| `model` | str | required for claude-code and codex | the agent's model (`claude --model`, or codex's `model`) |
| `effort` | str or null | null | `claude --effort`: low, medium, high, xhigh, max; for codex also `ultra` (`model_reasoning_effort`, `ars.codex.EFFORTS`) |
| `message_on` | str | `argv` | how a claude-code turn's message reaches Claude Code: `argv`, as the positional `claude -p MESSAGE`; `stdin`, on its standard input, with `claude -p` and no message (`ars.agent.run_sandboxed`), for a message longer than Linux takes in one argument (128 KiB), as a long `paths.opening` makes; the message is kept with the transcript either way. Only for agent claude-code |
| `k` | int | 1 | candidates per round; the agent is told it each round. Not set under a pooled allocation |
| `team` | list of str | [] | the peer run ids this run sees read-only; each must be in the same file |
| `mechanism` | str or object | `independent`, or `shared_pool` with a team | what the workspace shows and when a session starts afresh: `independent`, `shared_pool`, `{"name": "forgetting", "every": R}`, `{"name": "population", "top": K}`, `{"name": "plateau", "start": "scratch", "best" or "team_best"}`; forgetting and plateau take `"history": "all"` (`ars.mechanism`) |
| `allocation` | str or object | `fixed` | how the team's slots are given out: `fixed` (k each), or `{"name": "pooled", "slots": G, "policy": "equal"}` (`ars.allocation`) |
| `max_rounds` | int or null | null | the last agent round; never shown to the agent |
| `max_wall_seconds` | number or null | null | no round starts after this many seconds from the run's start; never shown to the agent |
| `sealed_points` | list of int | [8, 16, 32, 64, 128] | the rounds S after which the best-so-far is sealed |
| `sealed_seeds` | int | the task's (nanochat 4) | seeds per sealed point; nanochat's offsets are 1..sealed_seeds, one job each; a task with `sealed_one_job` scores them all in one job |
| `heldout_shard` | str or null | the task's (nanochat `shard_06541.parquet`) | the held-out file's name, resolved by each sealed worker in its own `--heldout-dir`; null for a task without one |
| `job_time_limit_s` | number | the task's (nanochat 600) | the worker's limit on one job |
| `guidance` | str or null | null | a guidance switch: a paragraph added to the end of TASK.md under `## Guidance` (docs/question.md); the start line records it with the spec |
| `answer_requests` | bool | false | when the agent's last turn asked a human whether or how to go on (`ars.workspace.asks_a_human`), the turn's message opens with an answer: no one answers during the run, and it needs no permission for any change, including those it named; the view line records `answered` |
| `answer_text` | string or null | null | with `answer_requests`, the text the answer opens with instead of the default (`ars.workspace.ANSWER`) |
| `audit_every` | integer or null | null | with `answer_requests`, also open every `audit_every`-th round's message with the answer text, asked or not; the view line's `answered` records either |
| `dream` | bool | false | between sessions (a mechanism whose sessions start afresh), before each fresh session after the first, a separate turn of the agent's model reads the run's experiments and the last note and writes a note the sessions read as `notes/NOTES.md` (`ars.controller`'s `dream`); the journal's `dream` line records it |
| `review` | bool | false | between sessions (a mechanism whose sessions start afresh), before each fresh session after the first, a separate turn of the agent's model reads the run's records as a reviewer and writes 3 ranked structural changes in words (`ars.workspace.REVIEW_MESSAGE`); that fresh session's first message opens with them, unedited, under `ars.workspace.REVIEW_FRAME` (`ars.controller`'s `review`); the journal's `review` line records it; not with `dream` |
| `feedback` | str or null | null | `paired`: each last-round result in the turn's message also shows its difference from the best before it on the same cases, with that difference's standard error (a task whose results carry per-case `scores`, as AHC014's) |
| `stub` | object | {} | the stub agent's options (tests only; `ars.agent.StubAgent`) |
| `paths.runs_root` | path | `<repo>/runs` | the run's directory is `runs_root/run_id` |
| `paths.baseline` | path | the task's | round 0's candidate |
| `paths.<key>` | path | the task's | a reading file the task lets the spec replace (nanochat: `paths.prepare`, the prepare.py copied into the workspace) |
| `paths.proxy_socket` | path or null | null | optional Unix socket for an external sandbox relay |
| `paths.claude` | path or null | null | optional pinned Claude Code executable; null uses `claude` from PATH |
| `paths.codex` | path or null | null | optional pinned Codex executable; null uses `codex` from PATH |
| `paths.entrypoint` | path or null | null | optional relay entrypoint script when using bwrap sandboxing |
| `paths.opening` | path or null | null | a text file whose content opens the run's first turn's message |

At least one of `max_rounds` and `max_wall_seconds` must be set, so every run ends. The runs of a team must name the
same task, mechanism and allocation, and a pooled team's members must name each other, with at least one slot each.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import allocation as allocation_mod
from . import codex as codex_mod
from . import mechanism as mechanism_mod
from . import noise as noise_mod
from .allocation import Allocation
from .mechanism import Mechanism
from .noise import Noise
from .task import DEFAULT_TASK, Task, TaskError, load_task

REPO = Path(__file__).resolve().parent.parent
AGENTS = ('claude-code', 'codex', 'stub')
MESSAGE_ON = ('argv', 'stdin')   # `message_on`
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max')
NEEDS_MODEL = ('claude-code', 'codex')
RUN_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]*$')


class SpecError(ValueError):
    """A spec file's field is missing or wrong; the message names the file, the run and the field."""


@dataclass(frozen=True)
class RunPaths:
    runs_root: Path
    baseline: Path
    reading: tuple[tuple[str, Path], ...]   # (name in the workspace, file), the task's reading files
    proxy_socket: Path | None
    entrypoint: Path | None = None
    claude: Path | None = None
    codex: Path | None = None
    opening: Path | None = None


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    agent: str
    model: str | None
    effort: str | None
    k: int
    team: tuple[str, ...]
    max_rounds: int | None
    max_wall_seconds: float | None
    sealed_points: tuple[int, ...]
    sealed_seeds: int
    heldout_shard: str | None
    job_time_limit_s: float
    paths: RunPaths
    task: Task
    mechanism: Mechanism
    allocation: Allocation
    guidance: str | None = None
    feedback: str | None = None
    answer_requests: bool = False
    answer_text: str | None = None
    audit_every: int | None = None
    dream: bool = False
    review: bool = False
    message_on: str = 'argv'
    noise: Noise | None = None   # `task_options.noise` (`ars.noise`)
    stub: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict)   # the run object as read, recorded in the journal's start line
    source: Path | None = None   # the spec file it was read from

    @property
    def task_name(self) -> str:
        return self.task.name

    @property
    def run_dir(self) -> Path:
        return self.paths.runs_root / self.run_id


def task_options(options: dict) -> tuple[dict, object]:
    """The spec's `task_options` split into the task's own and the harness's `noise` (None when absent), which the
    task never sees; the spec as read keeps both."""
    options = dict(options)
    return options, options.pop('noise', None)


def load_specs(path: Path) -> list[RunSpec]:
    """Every run the spec file declares, checked; teams are checked against the file's run ids."""
    path = Path(path).resolve()
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as e:
        raise SpecError(f'{path}: cannot read: {e}') from e
    items = data.get('runs') if isinstance(data, dict) and 'runs' in data else [data]
    if not isinstance(items, list) or not items:
        raise SpecError(f'{path}: runs: expected a non-empty list of run objects')
    specs = [_run(path, i, item) for i, item in enumerate(items)]
    ids = [s.run_id for s in specs]
    for s in specs:
        if ids.count(s.run_id) > 1:
            raise SpecError(f'{path}: run {s.run_id}: run_id: appears more than once')
        for peer in s.team:
            if peer not in ids or peer == s.run_id:
                raise SpecError(f'{path}: run {s.run_id}: team: {peer!r} is not another run of this file')
    by_id = {s.run_id: s for s in specs}
    for s in specs:
        for peer in s.team:
            other = by_id[peer]
            for name, mine, theirs in (('task', s.task_name, other.task_name),
                                       ('mechanism', s.mechanism.record(), other.mechanism.record()),
                                       ('allocation', s.allocation.record(), other.allocation.record())):
                if mine != theirs:
                    raise SpecError(f'{path}: run {s.run_id}: {name}: {mine!r}, but its peer {peer} has {theirs!r}')
        if s.allocation.name == 'pooled':
            members = sorted((s.run_id, *s.team))
            for peer in s.team:
                if sorted((peer, *by_id[peer].team)) != members:
                    raise SpecError(f'{path}: run {s.run_id}: allocation: a pooled team\'s members must each name '
                                    f'all the others; {peer} names {list(by_id[peer].team)}')
            if s.allocation.slots < len(members):
                raise SpecError(f'{path}: run {s.run_id}: allocation.slots: {s.allocation.slots} for '
                                f'{len(members)} runs; each needs at least one')
    return specs


def _run(path: Path, index: int, item) -> RunSpec:
    where = f'{path}: run #{index}'
    if not isinstance(item, dict):
        raise SpecError(f'{where}: expected an object')

    def get(name, kind, default=..., *, none=False):
        if name not in item:
            if default is ...:
                raise SpecError(f'{where}: {name}: required')
            return default
        value = item[name]
        if value is None and none:
            return None
        if kind is float and isinstance(value, int) and not isinstance(value, bool):
            value = float(value)
        if not isinstance(value, kind) or (kind is int and isinstance(value, bool)):
            raise SpecError(f'{where}: {name}: expected {kind.__name__}{" or null" if none else ""}, got {value!r}')
        return value

    run_id = get('run_id', str)
    if not RUN_ID.match(run_id):
        raise SpecError(f'{where}: run_id: {run_id!r} is not letters, digits, -, _ and .')
    where = f'{path}: run {run_id}'
    task_name = get('task', str, DEFAULT_TASK)
    options = get('task_options', dict, {})
    options, noise = task_options(options)
    try:
        task = load_task(task_name, options)
    except TaskError as e:
        field_name = 'task: ' if str(e).startswith('no task') else ''   # an option's error names task_options.<x>
        raise SpecError(f'{where}: {field_name}{e}') from e
    if noise is not None:
        if not task.takes_noise:
            raise SpecError(f'{where}: task_options.noise: the task {task.name} takes no noise (vliw does)')
        try:
            noise = noise_mod.parse(noise)
        except noise_mod.NoiseError as e:
            raise SpecError(f'{where}: task_options.noise: {e}') from e
    agent = get('agent', str, 'claude-code')
    if agent not in AGENTS:
        raise SpecError(f'{where}: agent: expected one of {AGENTS}, got {agent!r}')
    model = get('model', str, None, none=True)
    if agent in NEEDS_MODEL and not model:
        raise SpecError(f'{where}: model: required for agent {agent}')
    effort = get('effort', str, None, none=True)
    efforts = codex_mod.EFFORTS if agent == 'codex' else EFFORTS
    if effort is not None and effort not in efforts:
        raise SpecError(f'{where}: effort: expected one of {efforts} or null, got {effort!r}')
    message_on = get('message_on', str, 'argv')
    if message_on not in MESSAGE_ON:
        raise SpecError(f'{where}: message_on: expected one of {MESSAGE_ON}, got {message_on!r}')
    if message_on != 'argv' and agent != 'claude-code':
        raise SpecError(f'{where}: message_on: {message_on!r} is only for agent claude-code, not {agent}')
    k = get('k', int, 1)
    if k < 1:
        raise SpecError(f'{where}: k: expected at least 1, got {k}')
    team = get('team', list, [])
    if not all(isinstance(p, str) for p in team):
        raise SpecError(f'{where}: team: expected a list of run ids')
    try:
        mechanism = mechanism_mod.parse(item.get('mechanism'), bool(team))
    except mechanism_mod.MechanismError as e:
        raise SpecError(f'{where}: mechanism: {e}') from e
    try:
        allocation = allocation_mod.parse(item.get('allocation'), bool(team))
    except allocation_mod.AllocationError as e:
        raise SpecError(f'{where}: allocation: {e}') from e
    if allocation.name == 'pooled' and 'k' in item:
        raise SpecError(f'{where}: k: a pooled allocation sets each round\'s k; leave k out')
    max_rounds = get('max_rounds', int, None, none=True)
    max_wall = get('max_wall_seconds', float, None, none=True)
    if max_rounds is None and max_wall is None:
        raise SpecError(f'{where}: max_rounds, max_wall_seconds: set at least one, so the run ends')
    if (max_rounds is not None and max_rounds < 1) or (max_wall is not None and max_wall <= 0):
        raise SpecError(f'{where}: max_rounds, max_wall_seconds: expected positive values')
    points = get('sealed_points', list, [8, 16, 32, 64, 128])
    if not all(isinstance(p, int) and not isinstance(p, bool) and p >= 1 for p in points):
        raise SpecError(f'{where}: sealed_points: expected a list of positive ints')
    seeds = get('sealed_seeds', int, task.sealed_seeds)
    if seeds < 1:
        raise SpecError(f'{where}: sealed_seeds: expected at least 1, got {seeds}')
    heldout = get('heldout_shard', str, task.heldout_default, none=True)
    if task.heldout_key is None and heldout is not None:
        raise SpecError(f'{where}: heldout_shard: the task {task.name} has no held-out file')
    if task.heldout_key is not None and (not heldout or '/' in heldout or heldout.startswith('.')):
        raise SpecError(f'{where}: heldout_shard: expected a file name, got {heldout!r}')
    limit = get('job_time_limit_s', float, task.job_time_limit_s)
    if limit <= 0:
        raise SpecError(f'{where}: job_time_limit_s: expected a positive number')
    stub = get('stub', dict, {})
    guidance = get('guidance', str, None, none=True)
    feedback = get('feedback', str, None, none=True)
    if feedback not in (None, 'paired'):
        raise SpecError(f'{where}: feedback: expected null or "paired", got {feedback!r}')
    answer_requests = get('answer_requests', bool, False)
    answer_text = get('answer_text', str, None, none=True)
    audit_every = get('audit_every', int, None, none=True)
    if audit_every is not None and audit_every < 2:
        raise SpecError(f'{where}: audit_every: expected an integer of at least 2 or null, got {audit_every!r}')
    if (answer_text is not None or audit_every is not None) and not answer_requests:
        raise SpecError(f'{where}: answer_text and audit_every need answer_requests: true')
    dream = get('dream', bool, False)
    if dream and mechanism.name not in mechanism_mod.SESSIONED:
        raise SpecError(f'{where}: dream: needs a mechanism whose sessions start afresh ({", ".join(mechanism_mod.SESSIONED)})')
    review = get('review', bool, False)
    if review and mechanism.name not in mechanism_mod.SESSIONED:
        raise SpecError(f'{where}: review: needs a mechanism whose sessions start afresh ({", ".join(mechanism_mod.SESSIONED)})')
    if review and dream:
        raise SpecError(f'{where}: review and dream: choose one')
    paths = get('paths', dict, {})

    def at(name, default, *, none=False):
        value = paths.get(name, default)
        if value is None:
            if none:
                return None
            raise SpecError(f'{where}: paths.{name}: required')
        if not isinstance(value, (str, Path)):
            raise SpecError(f'{where}: paths.{name}: expected a path, got {value!r}')
        p = Path(value)
        return p if p.is_absolute() else (path.parent / p).resolve()

    reading = []
    for r in task.reading:
        file = at(r.spec_key, r.path) if r.spec_key else r.path
        if not Path(file).is_file():
            raise SpecError(f'{where}: paths.{r.spec_key or r.name}: no file at {file}')
        reading.append((r.name, Path(file)))
    run_paths = RunPaths(runs_root=at('runs_root', REPO / 'runs'),
                         baseline=at('baseline', task.baseline),
                         reading=tuple(reading),
                         proxy_socket=at('proxy_socket', None, none=True),
                         entrypoint=at('entrypoint', None, none=True),
                         claude=at('claude', None, none=True),
                         codex=at('codex', None, none=True),
                         opening=at('opening', None, none=True))
    for name, binary in (('claude', run_paths.claude), ('codex', run_paths.codex)):
        if binary is not None and not binary.is_file():
            raise SpecError(f'{where}: paths.{name}: no file at {binary}')
    if run_paths.opening is not None and not run_paths.opening.is_file():
        raise SpecError(f'{where}: paths.opening: no file at {run_paths.opening}')
    if not run_paths.baseline.is_file():
        raise SpecError(f'{where}: paths.baseline: no file at {run_paths.baseline}')
    return RunSpec(run_id=run_id, agent=agent, model=model, effort=effort, k=k, team=tuple(team),
                   max_rounds=max_rounds, max_wall_seconds=max_wall, sealed_points=tuple(sorted(set(points))),
                   sealed_seeds=seeds, heldout_shard=heldout, job_time_limit_s=limit, paths=run_paths, task=task,
                   mechanism=mechanism, allocation=allocation, guidance=guidance, feedback=feedback, answer_requests=answer_requests, answer_text=answer_text, audit_every=audit_every, dream=dream, review=review, message_on=message_on, noise=noise, stub=stub, raw=item,
                   source=path)
