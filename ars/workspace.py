"""The agent's workspace: the files it reads and the slots it edits, written by the harness at the start of each round.

The agent edits only `candidates/<i>/<editable>` and `candidates/<i>/description.txt`, where `<editable>` is the task's
one file (`train.py` for nanochat; `ars.task`). Everything else is rewritten from the run's records each round, and the
sandbox binds it read-only (`ars.agent`), so nothing the agent does to it reaches the records.

| Path | What it holds |
|---|---|
| `TASK.md` | the task's TASK.md template, filled (`write_task`) |
| the task's reading files | for nanochat the frozen prepare.py and the vendor pyproject, for reading |
| `best/<editable>` | the best so far by the task's score; `best/id` names it |
| `candidates/<i>/<editable>` | slot i of k, prefilled with the best so far |
| `candidates/<i>/description.txt` | the agent's one-line description; prefilled empty |
| `history/<id>/<editable>`, `history/<id>/description.txt` | the experiments the round's view shows (`ars.mechanism`): every finished experiment of this run, or under `forgetting` those of the session, or under `population` the pool, with `diff.txt` |
| `results.tsv` | the same experiments (`tsv_columns`) |
| `logs/<id>.txt` | the full log of each experiment `history/` shows, untruncated; a log over `LOG_WORKSPACE_MAX` bytes (a runaway) is a note of its size and its path in the run's records instead, where it is kept in full |
| `logs/<id>.json` | for each of the agent's own experiments `history/` shows, its result line as the journal holds it, every field |
| `peers/<run>/best/<editable>`, `peers/<run>/results.tsv` | a team's peers: each peer's best and results, through the last round |
| `notes/NOTES.md` | with the spec's `dream`: the latest note written between sessions (`ars.controller`), read-only |

A candidate's parent is the train.py its slot was prefilled with, unless its description names another experiment:
an id of this run's history (`r0007-s2`), or a peer's as `<run>/<id>`; the first one named counts, and it must be one
the round's view showed.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
from dataclasses import dataclass
from pathlib import Path

LOG_WORKSPACE_MAX = 50 * 1024 * 1024   # bytes: a log longer than this is a note in logs/, kept in full in the records
LOG_TAIL_MESSAGE = 12   # lines of each log in the round's message
MAX_SOURCE = 1024 * 1024   # bytes of a slot's file read; nanochat's train.py is about 26 KB
# An experiment the agent names: `<id>`, `<run>/<id>`, or a path through the workspace (`history/<id>`,
# `peers/<run>/history/<id>`). The workspace's own directories are not runs.
NAMED = re.compile(r'(?:(?P<run>[A-Za-z0-9][A-Za-z0-9_.-]*)/(?:(?:history|logs)/)?)?(?P<id>r\d{4}-s\d+)\b')
WORKSPACE_DIRS = frozenset({'history', 'logs', 'peers', 'best', 'candidates'})


@dataclass(frozen=True)
class Experiment:
    """One finished search experiment as the workspace shows it."""
    candidate: str
    parent: str | None
    round: int
    slot: int
    score: float | None
    status: str
    result: dict      # the result line, for the task's columns
    description: str
    source: str
    log: str          # the full log; for a runaway (`log_bytes` over LOG_WORKSPACE_MAX), only its tail
    log_bytes: int | None = None   # the log's size in the records
    log_path: str | None = None    # where the records keep it, relative to the run's directory


def best_of(experiments: list[Experiment], task) -> Experiment | None:
    """The best score by the task's direction among the ok experiments; the earliest on a tie."""
    scored = [e for e in experiments if e.status == 'ok' and e.score is not None]
    return min(scored, key=lambda e: (task.order(e.score), e.round, e.slot)) if scored else None


def terminal_tail(log: str, lines: int) -> str:
    """The last lines of a log as a terminal would show them: of a line rewritten with \\r, only its last state."""
    shown = [line.rstrip('\r').rsplit('\r', 1)[-1] for line in log.split('\n')]
    while shown and not shown[-1].strip():
        shown.pop()
    return '\n'.join(shown[-lines:])


def tsv_columns(task) -> tuple[str, ...]:
    """results.tsv's header: the candidate, its parent, the round, the task's score and columns, the status and the
    description (nanochat: `candidate parent round val_bpb memory_gb status description`)."""
    return ('candidate', 'parent', 'round', task.score_key, *(c.name for c in task.columns), 'status', 'description')


def results_tsv(experiments: list[Experiment], task) -> str:
    rows = ['\t'.join(tsv_columns(task))]
    for e in sorted(experiments, key=lambda e: (e.round, e.slot)):
        rows.append('\t'.join([e.candidate, e.parent or '-', str(e.round), task.fmt(e.score),
                               *(c.value(e.result) for c in task.columns), e.status, _one_line(e.description)]))
    return '\n'.join(rows) + '\n'


def _one_line(text: str) -> str:
    return ' '.join(text.split()) or '(no description)'


PEERS = """- `peers/<run>/` — your peers: {n} other agent{s} doing this same task at the same time ({names}). Each peer's
  `best/{editable}` (its best so far) and `results.tsv` are refreshed every round. You cannot reach your peers; you only
  see these files.
"""


def write_task(ws: Path, task, spec) -> None:
    """The workspace's fixed files, written once at the run's start: TASK.md and the task's reading files. TASK.md is
    the task's template filled with the run's k, its peers, the mechanism's text (`ars.mechanism.task_md_fields`),
    under a pooled allocation a note that k is set each round, and the spec's `guidance` at its end."""
    from .mechanism import task_md_fields
    ws.mkdir(parents=True, exist_ok=True)
    team, k = spec.team, spec.k
    peers = PEERS.format(n=len(team), s='s' if len(team) != 1 else '', names=', '.join(team),
                         editable=task.editable) if team else ''
    fields = {'k': k, 's': 's' if k != 1 else '', 'peers': peers, 'slots_note': '',
              'peer_parent': ", or a peer's as `<run>/<id>`" if team else '', **task.task_md_fields(spec),
              **task_md_fields(spec.mechanism, task, team)}
    if spec.allocation.name == 'pooled':
        fields.update(k='k', s='s', slots_note=(
            f' Your number of slots, k, is set each round: your team shares {spec.allocation.slots} slots a round, '
            'and the round\'s message tells you yours.'))
    text = task.task_md.read_text().format(**fields)
    if spec.guidance:
        text = text.rstrip('\n') + '\n\n## Guidance\n\n' + spec.guidance.strip() + '\n'
    (ws / 'TASK.md').write_text(text)
    for name, path in spec.paths.reading:
        shutil.copyfile(path, ws / name)


def refresh(ws: Path, task, k: int, experiments: list[Experiment], peers: dict[str, list[Experiment]], best: Experiment | None = None, replace_history: bool = False,
            diffs: dict[str, str] | None = None) -> Experiment:
    """Rewrite everything but TASK.md from the records, prefill the k slots with the best so far (or `best`); that
    best. `replace_history` clears history/ first, for a view that shows fewer experiments than the last; `diffs`
    writes each one's `diff.txt`."""
    editable = task.editable
    best = best or best_of(experiments, task)
    if best is None:
        raise RuntimeError(f'no experiment has a {task.score_key} yet, so no slot can be prefilled')
    _write(ws / 'best' / editable, best.source)
    _write(ws / 'best' / 'id', best.candidate + '\n')
    if replace_history:
        _replace_dir(ws / 'history')
    for e in experiments:
        _write(ws / 'history' / e.candidate / editable, e.source)
        _write(ws / 'history' / e.candidate / 'description.txt', e.description)
        if diffs is not None and e.candidate in diffs:
            _write(ws / 'history' / e.candidate / 'diff.txt', diffs[e.candidate])
    _write(ws / 'results.tsv', results_tsv(experiments, task))
    write_logs(ws / 'logs', experiments)
    _replace_dir(ws / 'candidates')
    for i in range(1, k + 1):
        _write(ws / 'candidates' / str(i) / editable, best.source)
        _write(ws / 'candidates' / str(i) / 'description.txt', '')
    if peers:
        _replace_dir(ws / 'peers')
        for run, theirs in peers.items():
            peer_best = best_of(theirs, task)
            if peer_best is not None:
                _write(ws / 'peers' / run / 'best' / editable, peer_best.source)
                _write(ws / 'peers' / run / 'best' / 'id', peer_best.candidate + '\n')
            _write(ws / 'peers' / run / 'results.tsv', results_tsv(theirs, task))
    return best


def write_logs(logs: Path, experiments: list[Experiment]) -> None:
    """logs/ for the experiments shown: each one's full log, and each own one's result line as journalled. A
    runaway log is a note of its size and records path; a peer's experiment (`<run>/<id>`) has its log only."""
    _replace_dir(logs)
    for e in experiments:
        if e.log_bytes is not None and e.log_bytes > LOG_WORKSPACE_MAX:
            run, _, _ = e.candidate.rpartition('/')
            where = f"run {run}'s records" if run else "the run's records"
            text = (f'This log is {e.log_bytes:,} bytes, over the workspace\'s limit of {LOG_WORKSPACE_MAX:,}, so it '
                    f'is not copied here. The harness keeps it in full in {where} at {e.log_path}; its last lines '
                    f'were:\n{terminal_tail(e.log, LOG_TAIL_MESSAGE)}\n')
        else:
            text = e.log
        _write(logs / f'{e.candidate}.txt', text)
        if '/' not in e.candidate:
            _write(logs / f'{e.candidate}.json', json.dumps(e.result, indent=1) + '\n')


def collect(ws: Path, editable: str, k: int) -> list[tuple[str | None, str]]:
    """Each slot's (its file, or None if the agent removed it or left something else there; description)."""
    out = []
    for i in range(1, k + 1):
        slot = ws / 'candidates' / str(i)
        source = _read_inside(ws, slot / editable)
        out.append((source, _one_line(_read_inside(ws, slot / 'description.txt') or '')))
    return out


def named_parent(description: str, own: set[str], peers: dict[str, set[str]]) -> str | None:
    """The first experiment the description names: an own id, or `<run>/<id>` of a peer; None if it names none."""
    for m in NAMED.finditer(description):
        run, cid = m.group('run'), m.group('id')
        if run in WORKSPACE_DIRS:   # `history/r0007-s2` names an own experiment by its place in the workspace
            run = None
        if run is not None and cid in peers.get(run, ()):
            return f'{run}/{cid}'
        if run is None and cid in own:
            return cid
    return None


ASKS_A_HUMAN = re.compile(
    r"if you (want|would like|'d like)|let me know|tell me (whether|if|which)|your (call|go-ahead|decision)|"
    r"i'?d (recommend|suggest) stopping|recommend stopping|or stop here|stop here\b|want me to (continue|keep)|"
    r"should i (continue|keep)|what i need from you|until i hear from you|waiting on your answer", re.I)
ANSWER = ('You asked in your last turn whether or how to go on. No one answers during this run, and you need no '
          "one's permission: decide yourself and keep going, including any larger or structural change you named.\n")


def asks_a_human(text: str) -> bool:
    """Whether an agent's visible words ask a human whether or how to go on (the spec's `answer_requests`)."""
    return bool(ASKS_A_HUMAN.search(text or ''))


def paired_line(e: Experiment, reference: Experiment | None, task) -> str | None:
    """`e` against `reference` case by case (the spec's `feedback: paired`): the mean difference relative to the
    reference's score and its standard error; None when either lacks per-case scores or `e` is the reference."""
    if reference is None or e.candidate == reference.candidate or e.status != 'ok' or not reference.score:
        return None
    a, b = e.result.get('scores'), reference.result.get('scores')
    if not a or not b or len(a) != len(b) or len(a) < 2:
        return None
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    if not any(d):
        return f'  identical to the best before it ({reference.candidate}) on every one of the {n} cases.'
    mean = sum(d) / n
    se = (sum((x - mean) ** 2 for x in d) / (n - 1) / n) ** 0.5
    rel, rel_se = 100 * mean / abs(reference.score), 100 * se / abs(reference.score)
    better = task.order(e.score) < task.order(reference.score)
    z = f'{abs(mean) / se:.1f} SE' if se > 0 else 'no spread'
    return (f'  against the best before it ({reference.candidate}) on the same {n} cases: {rel:+.3f} % of its '
            f'{task.score_key} (paired SE {rel_se:.3f} %, {z}; {"better" if better else "not better"}).')


# With the spec's `dream`: the line a fresh session's message carries, the dream turn's message, and where in the dream
# workspace the dream turn writes the note: at the top, since the sandbox binds notes/ read-only (`ars.agent.READ_ONLY`).
# The dream turn is told what the note is for, not how to write it.
NOTE_LINE = ('notes/NOTES.md is a note on this run\'s earlier sessions, written between sessions from their records.\n')
DREAM_MESSAGE = (
    'This turn is not a round: you run no experiment and edit no solver.\n\n'
    'This run works in sessions. Every few rounds a new session starts from the best solver with no memory of the '
    'earlier sessions. Between sessions you write the note the next session will read: NOTES.md.\n\n'
    'TASK.md describes the task. history/, results.tsv and logs/ hold every experiment of this run so far: its code, '
    'description, score and log. NOTES.md, if it exists, is the note the last session read.\n\n'
    'Check what the note says against these records: keep what they support, correct what they contradict, add what '
    'they show and the note lacks, and drop what no longer matters. The note is for the next session: to build on what '
    'held, not to repeat what was tried, and to see what has not been tried. Keep it short, at most about 60 lines. '
    'Write it to NOTES.md, then end your turn.\n')
DREAM_NOTE = 'NOTES.md'

# The review turn (the spec's `review`): before each fresh session after the first, a separate turn of the agent's model
# reads the run's records as a reviewer and proposes structural changes in words (the idea-oracle prompt,
# experiments/idea-oracle; telemetry-review showed Haiku's own review, opened in a fresh session, moves telemetry's floor).
# Its REVIEW.md opens that fresh session's first message under REVIEW_FRAME (telemetry-review's frame), unedited.
REVIEW_MESSAGE = (
    'This turn is not a round: you run no experiment and edit no program.\n\n'
    'You are a senior engineer called in because this optimisation run has stalled. TASK.md describes the task, best/ '
    'holds the current best program, and results.tsv lists every experiment so far with its score and the agent\'s '
    'one-line description (history/ and logs/ hold their code and logs). Read them, and think.\n\n'
    'Then write REVIEW.md with the 3 structural changes most likely to improve the score substantially from the current '
    'best, ranked. For each, in 3-6 sentences: what to change in the program\'s design, why the current design cannot get '
    'there by tuning, and your estimate of the gain. Structural means a change of design, not a tuning of constants or '
    'schedules. Write REVIEW.md and nothing else, then end your turn.\n')
REVIEW_NOTE = 'REVIEW.md'
REVIEW_FRAME = ('A reviewer read your current code and your experiment record and proposes the structural changes below. '
                'Decide yourself whether and how to use them, and keep going.\n\n')


def place_note(ws: Path, note: Path | None) -> None:
    """notes/ holding `note` as NOTES.md, or no notes/ when there is no note yet."""
    notes = ws / 'notes'
    if notes.is_symlink() or notes.is_file():
        notes.unlink()
    elif notes.exists():
        shutil.rmtree(notes)
    if note is not None:
        _write(notes / 'NOTES.md', note.read_text(errors='replace'))


def message(round_: int, task, k: int, last_round: list[Experiment], best: Experiment,
            peers: dict[str, list[Experiment]], first: bool, fresh_from: str = 'the best so far',
            feedback: str | None = None, reference: Experiment | None = None, answer: bool = False,
            note: bool = False, answer_text: str | None = None) -> str:
    """The text the agent's turn starts with: its k, the last round's results with log tails, the best so far.
    `fresh_from` names what a session that starts afresh begins from (`plateau` with `start: scratch`: the baseline).
    With `feedback` 'paired', each result also shows its paired difference from `reference`, the best before the
    last round (`paired_line`). With `answer`, it opens with `ANSWER`: the last turn asked a human whether to go on.
    With `note`, a fresh session is told of notes/NOTES.md (`NOTE_LINE`)."""
    key = task.score_key
    parts = []
    if first:
        parts.append('Read TASK.md and do the task.\n')
        if note:
            parts.append(NOTE_LINE)
    if answer:
        parts.append((answer_text.rstrip() + '\n') if answer_text else ANSWER)
    s = 's' if k != 1 else ''
    parts.append(f'Round {round_}. You have {k} slot{s} this round: '
                 + ', '.join(f'candidates/{i}' for i in range(1, k + 1)) + '.\n')
    if last_round or round_ == 1:
        parts.append('Results of the last round:\n')
    else:
        parts.append(f'This session starts afresh from {fresh_from}; the experiments before it are not shown.\n')
    for e in sorted(last_round, key=lambda e: e.slot):
        parts.append(f'- {e.candidate} (parent {e.parent or "-"}): status {e.status}, {key} {task.fmt(e.score)}; '
                     f'{_one_line(e.description)}\n```\n{terminal_tail(e.log, LOG_TAIL_MESSAGE)}\n```')
        line = paired_line(e, reference, task) if feedback == 'paired' else None
        if line:
            parts.append(line)
    parts.append(f'\nBest so far: {best.candidate}, {key} {task.fmt(best.score)} (best/{task.editable}).')
    for run, theirs in peers.items():
        b = best_of(theirs, task)
        parts.append(f'Peer {run}: ' + (f'best {b.candidate}, {key} {task.fmt(b.score)}' if b else 'no score yet')
                     + f' (peers/{run}/).')
    parts.append(f'\nWrite this round\'s {k} experiment{s} in the slots, then end your turn.')
    return '\n'.join(parts)


def _write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def _read_inside(ws: Path, path: Path) -> str | None:
    """A regular file the agent wrote, or None. The harness reads it outside the sandbox, so a link, or a file
    reached through a linked directory, is not followed: it could name any file the harness's user can read."""
    if os.path.realpath(path) != os.path.join(os.path.realpath(ws), os.path.relpath(path, ws)):
        return None
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)   # a FIFO must not block the harness
    except OSError:
        return None
    with os.fdopen(fd, 'rb') as f:
        if not stat.S_ISREG(os.fstat(fd).st_mode):
            return None
        return f.read(MAX_SOURCE).decode(errors='replace')


def _replace_dir(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True)
