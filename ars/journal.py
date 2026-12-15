"""The run's journal: an append-only JSONL file, one object per line, each line fsynced as it is written.

An experiment has two lines: `submit` (its identity) is written before the job is sent to a worker, `result` after the
worker's answer, so a crash between them leaves a submitted experiment whose state the controller asks the worker for.
A reader skips a torn last line (one without its newline, from a crash mid-write), and the writer cuts that torn tail
off before it appends, so a torn line never merges with the next one.

Every line has `kind`, `run`, `time` (UTC, ISO 8601) and `format` (`FORMAT`, the version of the lines' shapes this
table gives). A reader refuses a line of a format it does not know (`UnknownFormat`). Lines written before the field
was added (stage 1, 2026-11-04 and 5) have none and are read as format 0, the shapes before the task interface: a
compatibility read (`UNVERSIONED`), whose exit is the end of stage 1's analysis on this code (once it is pinned to a
release, the read and its test go).

The kinds:

| kind | Written | Fields besides kind, run, time |
|---|---|---|
| `start` | when the controller starts or resumes the run | `unix` (the start as Unix time), `spec` (the run object as read), `code` (sha256 of the harness and task files plus git HEAD), `task` (`{name, options}`, the options with their defaults), `mechanism`, `allocation` (`ars.mechanism`, `ars.allocation`: the settings in effect); under evaluator noise `noise` (`{sd, seed, repeats}`, `ars.noise`) |
| `allocation` | under a pooled allocation, before a round's turns, in every member's journal | `round`, `policy` (`{name, ...parameters}`), `slots` (G), `k` (this run's), `team` (each member's k), `inputs` (what the policy read) |
| `view` | before a round's turn, once a round | `round`, `k`, `mechanism`, `session` (`fresh` or `resumed`), `resumed` (the session id resumed, or null), `best` (the id every slot is prefilled with), `from_round` (the first round of the session's own experiments shown), `shown` (how many experiments history/ and results.tsv show), `peers` (each peer's best shown), and under forgetting and population `shown_ids` (every id shown, the peers' included); with `answer_requests`, `answered` (the message answers the last turn's request) |
| `reset` | when a round's session starts afresh after the first (forgetting, population, plateau) | `round`, `mechanism`, `previous_session`, `restart_from` (the experiment the new session starts from) |
| `dream` | with the spec's `dream`, before the `turn` line of a fresh session after the first | `round`, `session_id`, `seconds`, `exit_code`, `transcript` (the dream turn's), `usage`, `turn_usage` (as a turn's), `previous_note` (the note it was shown, or null), `note` (`{path, bytes, sha256}` of the note it wrote, or null), `error` (why there is no new note; the sessions keep the last) |
| `review` | with the spec's `review`, before the `turn` line of a fresh session after the first | `round`, `session_id`, `seconds`, `exit_code`, `transcript` (the review turn's), `usage`, `turn_usage` (as a turn's), `review` (`{path, bytes, sha256}` of the REVIEW.md it wrote, or null), `error` (why there is none; that session then opens without a review) |
| `turn` | after each agent turn | `round`, `session_id`, `seconds`, `started`, `ended`, `exit_code`, `transcript`, `usage`, `session_usage`, `turn_usage`, `error` (the turn could not run), `facts`, `rate_limits`, `memory_removed`, `memory` |
| `submit` | before an experiment is sent | `round`, `slot`, `candidate`, `parent`, `parent_commit`, `commit`, `diff_lines`, `description`, `job`, `worker` (URL), `worker_id`, `sealed`, then the task's `submit_fields` (nanochat: `seed_offset`, `heldout_shard`; VLIW: `stream`, `n`) |
| `result` | after the worker's answer | `round`, `slot`, `candidate`, `job`, `sealed`, `status`, then the task's `result_keys` (nanochat: `val_bpb`, `heldout_bpb`, `training_seconds`, `gpu_seconds`, `peak_vram_mb`, `num_steps`, `started`, `ended`, `error`, `log`, `evaluator_calls`, `printed_val_bpb`, `loss_check`, `proc_ok`, `worker_pid`, `facts`); under evaluator noise a search result adds `noisy_<score key>` (VLIW `noisy_cycles`), the score the agent was shown, the true one staying in its own field (`ars.noise`) |
| `sealed` | when a sealed point's jobs are scheduled | `point` (S), `candidate` (the best-so-far by the task's score), the score under the task's key (nanochat `val_bpb`), `jobs` (one per seed, or one for a task whose sealed job covers every seed); under evaluator noise the candidate is the best by the noisy score, the score under the task's key is its true search score, and `noisy_<score key>` its noisy one |
| `end` | when the run stops | `reason` (`max_rounds`, `max_wall_seconds`, or `no_ok_experiment`: no experiment is ok, so no slot can be prefilled), `rounds` |

Field notes:

| Field | Meaning |
|---|---|
| `status` | `ok`, `crash`, `timeout` or `worker_died`, and a task's own (VLIW: `incorrect`, `invalid_program`) |
| `val_bpb` | the value the frozen `evaluate_bpb` returned (its last call), or null; `printed_val_bpb` is what train.py printed |
| `heldout_bpb` | sealed jobs only: the same trained model scored by the same evaluator on the held-out shard |
| `loss_check` | the model's reported loss against cross-entropy from its own logits on one val batch: `{max_abs_diff, mean_abs_diff}` (nats per token) or `{error}` (`ars.worker.check_loss`) |
| `proc_ok` | whether the worker's /proc still listed processes as the job ended |
| `usage` | the turn's tokens from Claude Code's result line: `input`, `cache_read`, `cache_creation`, `output` (main loop, no subagents); a Codex turn's are its own totals (`turn_usage.total`, with `thinking`), since codex reports no main loop of its own |
| `session_usage` | the session's running totals over every model, subagents included: the same four, and `cost_usd` if reported (Claude Code carries `total_cost_usd` and `modelUsage` over `--resume`); a Codex turn's are its thread's totals as `turn.completed` reports them, with no cost |
| `turn_usage` | this try's own spend over every model, subagents included (`ars.facts.turn_usage`): `basis` (how it was derived), `cost_usd`, `thinking_main_loop`, `by_model` and `total` (`input`, `output`, `thinking`, `cache_read`, `cache_creation`, `cost_usd`), `subagents_spawned`, and the running totals it was derived from; null when the try wrote no result line. A Codex turn's is `ars.codex.turn_usage`: the same fields and `basis` rule, from its thread's totals, with `thread` besides, no cost (codex reports none) and one model, the one asked for (its stream names the model of no answer) |
| `sealed` | null for a search experiment; for a sealed one `{point, seed, ...the task's sealed_fields, source}` (nanochat: `seed_offset`) |
| `job` | the worker's job id, `<run>.<candidate>`; null when no job was sent (the slot had no regular file) |
| `gpu_seconds` | the job's wall time on its one GPU, from its start in the worker to its end |
| `memory_removed` | the agent's Claude Code memory files removed before this try (`ars.memory`: forgetting and population, a try that starts a fresh session): `[{path, bytes}]`; null when the memory was kept. A Codex run has no such memory (`ars.codex`: codex's memories are off, and a fresh session is a new thread), so the list is empty |
| `memory` | the agent's memory after this try, copied to `records/memory/round-<r>/` (`ars.memory`): `{snapshot, files: {path: {bytes, sha256}}, skipped}`. Lines written before memory was recorded have neither field |
| `facts` | a result's: the worker's environment (`ars.facts`: host, CUDA device, kernel module, torch, Python, the env's lock, the code); a turn's: the Claude Code version and the models used, or, for a Codex turn, the codex version, the settings in effect, the thread, the turn's status and error and its items (`ars.codex.turn_facts`). Null fields are facts that could not be read; lines written before facts were recorded have none |
| `rate_limits` | the try's `rate_limit_event` lines (`ars.facts.rate_limits`); empty for a Codex turn, whose stream has none: a Codex login's usage windows are in the model API's answers, which only the credential proxy sees |
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

FORMAT = 1   # this table's shapes: the task interface, mechanisms, allocations, rate limits
UNVERSIONED = 0   # compatibility read: stage 1's lines have no `format` (the module docstring)
KNOWN_FORMATS = (UNVERSIONED, FORMAT)


class UnknownFormat(ValueError):
    """A journal line of a format this code does not know; the message names the file, the line and the format."""


def iso(t: float) -> str:
    """A Unix time as the journal writes it: UTC, ISO 8601, milliseconds."""
    return time.strftime('%Y-%m-%dT%H:%M:%S', time.gmtime(t)) + f'.{int((t % 1) * 1000):03d}Z'


class Journal:
    """The writer of one run's journal. Each append writes one line, flushes and fsyncs it."""

    def __init__(self, path: Path, run: str):
        self.path = Path(path)
        self.run = run
        self.path.parent.mkdir(parents=True, exist_ok=True)
        _cut_torn_tail(self.path)

    def append(self, kind: str, **fields) -> dict:
        line = {'kind': kind, 'run': self.run, 'time': iso(time.time()), 'format': FORMAT, **fields}
        data = (json.dumps(line, sort_keys=False) + '\n').encode()
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            os.write(fd, data)
            os.fsync(fd)
        finally:
            os.close(fd)
        return line


def read(path: Path) -> list[dict]:
    """Every complete line of a journal; a torn last line is skipped. A bad line before the last raises, and so does
    a line of an unknown format."""
    path = Path(path)
    if not path.exists():
        return []
    raw = path.read_bytes()
    lines = raw.split(b'\n')
    complete, tail = lines[:-1], lines[-1]   # tail is b'' when the file ends with a newline
    out = []
    for number, line in enumerate(complete, 1):
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f'{path}: line {number} is not JSON: {e}') from e
        found = value.get('format', UNVERSIONED) if isinstance(value, dict) else None
        if found not in KNOWN_FORMATS:
            raise UnknownFormat(f'{path}: line {number} has format {found!r}; this code reads {KNOWN_FORMATS}')
        out.append(value)
    del tail   # a torn line: never acknowledged, so never counted
    return out


def _cut_torn_tail(path: Path) -> None:
    if not path.exists():
        return
    raw = path.read_bytes()
    if raw and not raw.endswith(b'\n'):
        keep = raw.rfind(b'\n') + 1
        with open(path, 'r+b') as f:
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
