"""The controller: the round loop of docs/harness.md for one or several runs, with sealed re-evaluation alongside.

`python -m ars.controller SPEC.json --workers URL,... [--sealed-workers URL,...]`

The runs of one spec file move in lockstep: round r starts for every run once every run's round r-1 has its results,
so a team's peers see each other's results through the same round. A round of one run:

0. Under a pooled allocation, the team's slots for the round are set by its policy and journalled in every member's
   journal (`allocation`, `ars.allocation`); otherwise a run has its `k`.
1. Its workspace is refreshed from its records, as the run's mechanism shows them (`ars.mechanism.view`, from its own
   and its peers' records), and the view is journalled (`view`, and `reset` when a session starts afresh).
2. The agent takes its turn (`ars.agent`), resuming its session unless the view starts a fresh one; the turns of all
   runs go at once, one thread each. Under forgetting and population, a try that starts a fresh session first empties
   the agent's Claude Code memory (`ars.memory`). A `turn` line follows, after the memory is copied into the records.
   With the spec's `dream`, a fresh session after the first is preceded by a dream turn (`Run.dream`): a fresh session
   of the agent's model, in a workspace of its own showing every experiment of the run so far and the last note,
   rewrites the note; it is kept in the records and shown read-only as `notes/NOTES.md` in the agent's workspace.
   A `dream` line is journalled before the round's `turn` line.
3. Each slot's file (the task's `editable`, `train.py` for nanochat) is committed to the run's git repository (one
   commit per candidate, its parent the parent candidate's commit, its message the description), then journalled
   (`submit`), then sent, as the task's job (`ars.task`), to the least-loaded search worker.
4. The controller polls the workers; each finished job's log is copied into the run's records and a `result` line is
   written. The round ends when all its jobs have ended.
5. After round S in `sealed_points`, the run's best-so-far by the task's score is sent to the sealed workers as the
   task's sealed jobs (nanochat: seed offsets 1..sealed_seeds and the held-out shard; VLIW: one job of sealed_seeds new
   inputs); the next rounds do not wait for them. A candidate already sealed at an earlier point is not run again: the
   point's `sealed` line names the same jobs.

Round 0 is the harness's own: the baseline as is, slot 1, before the agent's first turn, so that the first
message has a result and every slot a best to start from. It is not an agent round and has no turn.

A run stops before a round would pass `max_rounds`, or once `max_wall_seconds` have passed since its first start; its
`end` line is written once its sealed jobs have ended too. A run that ended at `max_rounds` is extended by restarting
its controller with a larger `max_rounds`: the new start line follows the end line, the agent's session is resumed,
and the run goes on from its next round (`ended` reads only end lines after the last start).

Restart. All state is in the journal, the records and the workers, so the same command continues a run where it
stopped. A round whose turn is journalled is not taken again. A slot already submitted is not sent again. For a job
journalled but not known to its worker, the worker's id (`/health`) decides: the same worker never received it, so it
is sent now; another worker behind the URL (a new node) means its state is unknown, and it is recorded `worker_died`.
A job's state is asked once a poll: a worker that cannot be reached is asked again at the next poll, without
limit, with a notice every minute, and so is a job still running `LATE_MARGIN_S` past its time limit. A submit,
a log or a health check waits for its worker with backoff (`ars.workers_client`): a line on stderr after a
minute and every ten, and after `give_up_s` (an hour) `WorkerUnreachable` stops the controller.

The run directory:

| Path | What it holds |
|---|---|
| `journal.jsonl` | the journal (`ars.journal`) |
| `repo/` | the run's git repository: one commit per candidate, `refs/candidates/<id>`; a peer's adopted commit is fetched as `refs/peers/<run>/<id>` |
| `records/<id>/<editable>`, `description.txt`, `log` | each search candidate as submitted and its full log |
| `eval_seeds.json` | a task's secret evaluation seeds (`ars.task`, `salts`), made at the run's first start, mode 0600; never in the workspace or a journal line |
| `records/sealed/<job>.log` | each sealed job's log |
| `workspace/` | the agent's workspace (`ars.workspace`) |
| `claude-home/` | the agent's Claude Code config directory: its sessions and its memory (`projects/*/memory/`); a Codex run has `codex-home/` instead, its CODEX_HOME, which holds its threads |
| `records/memory/round-<r>/` | the agent's memory after round r's turn (`ars.memory`) |
| `transcripts/round-<r>.jsonl`, `round-<r>.message.txt` | each turn's stream-json transcript, and the message it started with |
| `dream/`, `dream-home/` | with `dream`: the dream turn's workspace and Claude Code config directory, rewritten before each dream |
| `records/dreams/round-<r>/NOTES.md`, `transcripts/dream-<r>.jsonl` | with `dream`: the note written before round r's fresh session, and that dream turn's transcript |
"""
from __future__ import annotations

import argparse
import difflib
import hashlib
import json
import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

from . import allocation as allocation_mod
from . import codex as codex_mod
from . import facts as facts_mod
from . import journal as journal_mod
from . import mechanism as mechanism_mod
from . import memory as memory_mod
from . import workspace as ws_mod
from .agent import agent_for
from .spec import REPO, RunSpec, load_specs
from .workers_client import TRANSIENT, WorkerPool, WorkerUnreachable
from .workspace import Experiment, best_of

NOTICE_EVERY_S = 60.0
LATE_MARGIN_S = 120.0   # a job running this long past its time limit is said in the log: its watchdog did not end it
GIT_ENV = {'GIT_AUTHOR_NAME': 'ars', 'GIT_AUTHOR_EMAIL': 'ars@localhost', 'GIT_COMMITTER_NAME': 'ars',
           'GIT_COMMITTER_EMAIL': 'ars@localhost', 'GIT_CONFIG_NOSYSTEM': '1', 'GIT_CONFIG_GLOBAL': '/dev/null'}


def candidate_id(round_: int, slot: int) -> str:
    return f'r{round_:04d}-s{slot}'


def diff_lines(old: str, new: str) -> int:
    """Lines added plus lines removed."""
    return sum(1 for line in difflib.unified_diff(old.splitlines(), new.splitlines(), lineterm='', n=0)
               if line[:1] in '+-' and not line.startswith(('+++', '---')))


def code_identity() -> dict:
    """Hash snapshot of the harness and task files plus current git HEAD if available."""
    files = facts_mod.code_files(REPO)
    head = None
    try:
        r = subprocess.run(['git', '-C', str(REPO), 'rev-parse', 'HEAD'], capture_output=True, text=True, check=False)
        if r.returncode == 0:
            head = r.stdout.strip() or None
    except OSError:
        pass
    return {'git_head': head, 'sha256': facts_mod.code_digest(files), 'files': files}


def transcript_lines(path: Path) -> int:
    try:
        with open(path, 'rb') as f:
            return sum(1 for _ in f)
    except FileNotFoundError:
        return 0


def experiments_of(run_dir: Path, task, before_round: int | None = None) -> list[Experiment]:
    """A run's finished search experiments from its journal and records, those of rounds before `before_round`. Under
    evaluator noise (a result line with `noisy_<score_key>`, `ars.noise`), each as the agent sees it: its score the
    noisy one, its result line and log the task's `noisy_view`; the journal and the records keep the true ones."""
    lines = journal_mod.read(run_dir / 'journal.jsonl')
    submits = {l['candidate']: l for l in lines if l['kind'] == 'submit' and l['sealed'] is None}
    noisy = noisy_key(task)
    out = []
    for l in lines:
        if l['kind'] != 'result' or l.get('sealed') is not None:
            continue
        if before_round is not None and l['round'] >= before_round:
            continue
        s = submits[l['candidate']]
        rec = run_dir / 'records' / l['candidate']
        log, size = _read_log(rec / 'log')
        score, result = l.get(task.score_key), l
        if noisy in l:
            score = l[noisy]
            result, log = task.noisy_view(l, log, score)
        out.append(Experiment(candidate=l['candidate'], parent=s['parent'], round=l['round'], slot=l['slot'],
                              score=score, status=l['status'], result=result,
                              description=s['description'], source=_read(rec / task.editable), log=log,
                              log_bytes=size, log_path=f'records/{l["candidate"]}/log'))
    return out


def noisy_key(task) -> str:
    """The search result line's field of the score the agent was shown under evaluator noise (VLIW: `noisy_cycles`)."""
    return f'noisy_{task.score_key}'


def _read_log(path: Path) -> tuple[str, int | None]:
    """A candidate's log and its size; of a runaway (over `ws_mod.LOG_WORKSPACE_MAX` bytes) only the last 64 KiB."""
    try:
        size = path.stat().st_size
    except FileNotFoundError:
        return '', None
    if size <= ws_mod.LOG_WORKSPACE_MAX:
        return _read(path), size
    with open(path, 'rb') as f:
        f.seek(max(0, size - 65536))
        return f.read().decode(errors='replace'), size


def _read(path: Path) -> str:
    try:
        return path.read_text(errors='replace')
    except FileNotFoundError:
        return ''


class Repo:
    """The run's git repository of candidates, written with git's plumbing: one commit per candidate."""

    def __init__(self, path: Path, editable: str):
        self.path = path
        self.editable = editable
        if not (path / 'HEAD').exists() and not (path / '.git').exists():
            path.mkdir(parents=True, exist_ok=True)
            self.git('init', '-q', '--bare')

    def git(self, *args: str, stdin: str | None = None) -> str:
        r = subprocess.run(['git', '-C', str(self.path), *args], input=stdin, capture_output=True, text=True,
                           env={**os.environ, **GIT_ENV})
        if r.returncode != 0:
            raise RuntimeError(f'git {" ".join(args)}: {r.stderr.strip()}')
        return r.stdout.strip()

    def commit(self, cid: str, source: str, message: str, parent: str | None) -> str:
        blob = self.git('hash-object', '-w', '--stdin', stdin=source)
        tree = self.git('mktree', stdin=f'100644 blob {blob}\t{self.editable}\n')
        sha = self.git('commit-tree', tree, *(['-p', parent] if parent else []), '-m', message)
        self.git('update-ref', f'refs/candidates/{cid}', sha)
        return sha

    def fetch_peer(self, peer_repo: Path, peer: str, cid: str) -> str:
        ref = f'refs/peers/{peer}/{cid}'
        self.git('fetch', '-q', '--no-tags', str(peer_repo), f'+refs/candidates/{cid}:{ref}')
        return self.git('rev-parse', ref)


class Run:
    """One run's records and its steps; every decision is read back from its journal, so a restart continues it."""

    def __init__(self, spec: RunSpec, controller: 'Controller'):
        self.spec = spec
        self.task = spec.task
        self.c = controller
        self.dir = spec.run_dir
        self.ws = self.dir / 'workspace'
        self.home = self.dir / ('codex-home' if spec.agent == 'codex' else 'claude-home')
        self.records = self.dir / 'records'
        self.agent = agent_for(spec)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.journal = journal_mod.Journal(self.dir / 'journal.jsonl', spec.run_id)
        self.lines = journal_mod.read(self.journal.path)
        self.repo = Repo(self.dir / 'repo', self.task.editable)
        self.pending_turn = None
        self.pending_dream: dict | None = None
        self.pending_review: dict | None = None
        self.salts: dict[str, str] = {}

    # -- the journal, read back --

    def write(self, kind: str, **fields) -> dict:
        line = self.journal.append(kind, **fields)
        self.lines.append(line)
        return line

    def of(self, kind: str) -> list[dict]:
        return [l for l in self.lines if l['kind'] == kind]

    def submit_line(self, cid: str) -> dict | None:
        return next((l for l in self.of('submit') if l['sealed'] is None and l['candidate'] == cid), None)

    def results_by_job(self) -> dict:
        return {l['job']: l for l in self.of('result') if l['job'] is not None}

    def turn_line(self, round_: int) -> dict | None:
        """The round's last turn line: a failed turn is taken again (TURN_ATTEMPTS), each try a line of its own."""
        return next((l for l in reversed(self.of('turn')) if l['round'] == round_), None)

    def round_submitted(self, round_: int) -> bool:
        return any(l['sealed'] is None and l['round'] == round_ for l in self.of('submit'))

    def session_id(self) -> str | None:
        ids = [l['session_id'] for l in self.of('turn') if l['session_id']]
        return ids[-1] if ids else None

    def ended(self) -> bool:
        """An end line after the run's last start: a restart that extends the run writes a start after its end."""
        kinds = [l['kind'] for l in self.lines]
        ends = [i for i, k in enumerate(kinds) if k == 'end']
        starts = [i for i, k in enumerate(kinds) if k == 'start']
        return bool(ends) and (not starts or ends[-1] > starts[-1])

    def extendable(self) -> bool:
        """An ended run that stopped at max_rounds, whose spec now allows more rounds: a restart continues it, its
        agent's session resumed."""
        ends = self.of('end')
        return (self.ended() and ends[-1].get('reason') == 'max_rounds' and self.spec.max_rounds is not None
                and self.spec.max_rounds > (ends[-1].get('rounds') or 0))

    def started_at(self) -> float:
        return self.of('start')[0]['unix']

    def outstanding(self) -> list[dict]:
        done = self.results_by_job()
        return [l for l in self.of('submit') if l['job'] is not None and l['job'] not in done]

    def allocation_line(self, round_: int) -> dict | None:
        return next((l for l in self.of('allocation') if l['round'] == round_), None)

    def k_of(self, round_: int) -> int:
        """The round's slots: 1 in round 0; the journalled allocation's under a pooled allocation; else k."""
        if round_ == 0:
            return 1
        line = self.allocation_line(round_)
        return line['k'] if line is not None else self.spec.k

    def dream_line(self, round_: int) -> dict | None:
        return next((l for l in self.of('dream') if l['round'] == round_), None)

    def review_line(self, round_: int) -> dict | None:
        return next((l for l in self.of('review') if l['round'] == round_), None)

    def latest_note(self, round_: int) -> Path | None:
        """The last note written before round `round_`'s turn or at it, or None."""
        notes = sorted(p for p in (self.records / 'dreams').glob('round-*/NOTES.md')
                       if int(p.parent.name.split('-')[1]) <= round_)
        return notes[-1] if notes else None

    def view_line(self, round_: int) -> dict | None:
        return next((l for l in self.of('view') if l['round'] == round_), None)

    def round_ended(self, round_: int) -> bool:
        slots = self.k_of(round_)
        ended = {(l['round'], l['slot']) for l in self.of('result') if l.get('sealed') is None}
        return all((round_, s) in ended for s in range(1, slots + 1))

    # -- steps --

    def load_salts(self) -> dict[str, str]:
        """The task's secret evaluation seeds, made at the run's first start (`eval_seeds.json`, 0600) and read back on restart."""
        path = self.dir / 'eval_seeds.json'
        salts = json.loads(path.read_text()) if path.exists() else {}
        missing = [n for n in self.task.salts if n not in salts]
        if missing:
            salts.update({n: secrets.token_hex(16) for n in missing})
            fd = os.open(path.with_suffix('.tmp'), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, 'w') as f:
                f.write(json.dumps(salts, indent=1) + '\n')
            os.replace(path.with_suffix('.tmp'), path)
        return salts

    def start(self) -> None:
        self.salts = self.load_salts() if self.task.salts else {}
        task = {'name': self.task.name, 'options': {**self.task.option_defaults(), **self.task.options}}
        noise = {'noise': self.spec.noise.record()} if self.spec.noise is not None else {}
        self.write('start', unix=time.time(), spec=self.spec.raw, code=self.c.code, task=task,
                   mechanism=self.spec.mechanism.record(), allocation=self.spec.allocation.record(), **noise)
        ws_mod.write_task(self.ws, self.task, self.spec)
        for line in self.outstanding():
            self.c.pool_of(line).track(line['worker'], line['job'])

    def may_start(self, round_: int) -> str | None:
        """None if round `round_` may start, else why the run stops (the end line's reason)."""
        if self.spec.max_rounds is not None and round_ > self.spec.max_rounds:
            return 'max_rounds'
        if self.spec.max_wall_seconds is not None and time.time() - self.started_at() >= self.spec.max_wall_seconds:
            return 'max_wall_seconds'
        if self.round_view(round_).best is None:
            # Nothing to prefill a slot with (the baseline itself failed): this run stops; the others go on
            return 'no_ok_experiment'
        return None

    def experiments(self, run_dir: Path | None = None, before_round: int | None = None) -> list[Experiment]:
        return experiments_of(run_dir or self.dir, self.task, before_round)

    def submit_baseline(self) -> None:
        cid = candidate_id(0, 1)
        if self.submit_line(cid) is None:
            self.submit(0, 1, self.spec.paths.baseline.read_text(), 'baseline', parent=None)

    def peer_experiments(self, round_: int) -> dict[str, list]:
        """Each peer's experiments before round `round_`."""
        return {p: self.experiments(self.spec.paths.runs_root / p, before_round=round_) for p in self.spec.team}

    def round_view(self, round_: int) -> mechanism_mod.View:
        """Round `round_`'s view (`ars.mechanism`), from the records before it."""
        mine = self.experiments(before_round=round_)
        return mechanism_mod.view(self.spec.mechanism, self.task, self.spec.run_id, round_, mine,
                                  self.peer_experiments(round_))

    def resume_for(self, round_: int) -> str | None:
        """The session the round's turn resumes: none when the mechanism starts a fresh one at this round (forgetting,
        population, plateau), else the run's last."""
        m = self.spec.mechanism
        if m.name in mechanism_mod.SESSIONED and (m.fresh(round_) if m.name != 'plateau' else mechanism_mod.fresh_at(
                m, self.task, round_, self.experiments(before_round=round_),
                mechanism_mod.seen_peers(self.spec.run_id, self.peer_experiments(round_)))):
            return None
        return self.session_id()

    def source_of(self, ref: str | None) -> str:
        if ref is None:
            return ''
        if '/' in ref:
            peer, cid = ref.split('/', 1)
            return _read(self.spec.paths.runs_root / peer / 'records' / cid / self.task.editable)
        return _read(self.records / ref / self.task.editable)

    def prepare_turn(self, round_: int) -> str:
        """Refresh the workspace for round `round_` from its view, journal the view (once a round); the message the
        turn starts with."""
        view = self.round_view(round_)
        resumed = self.resume_for(round_)
        k = self.k_of(round_)
        m = self.spec.mechanism
        answered = self.spec.answer_requests and round_ > 1 and (ws_mod.asks_a_human(self.visible_text(round_ - 1)) or bool(
            self.spec.audit_every and round_ % self.spec.audit_every == 0))
        if self.view_line(round_) is None:
            if m.name in mechanism_mod.SESSIONED and resumed is None and self.session_id() is not None:
                self.write('reset', round=round_, mechanism=m.name, previous_session=self.session_id(),
                           restart_from=view.best.candidate)
            extra = {'answered': answered} if self.spec.answer_requests else {}
            self.write('view', round=round_, k=k, **view.record(m, self.task, resumed), **extra)
        diffs = None
        if m.name == 'population':
            diffs = {e.candidate: ''.join(difflib.unified_diff(
                self.source_of(e.parent).splitlines(keepends=True), e.source.splitlines(keepends=True),
                f'{e.parent or "/dev/null"}/{self.task.editable}', f'{e.candidate}/{self.task.editable}'))
                for e in view.shown}
        best = ws_mod.refresh(self.ws, self.task, k, view.shown, view.peers, best=view.best,
                              replace_history=m.name in mechanism_mod.SESSIONED, diffs=diffs)
        if self.spec.dream:
            ws_mod.place_note(self.ws, self.latest_note(round_))
        fresh_from = ({'scratch': 'the baseline', 'team_best': 'the best so far across your team'}.get(m.start, 'the best so far')
                      if m.name == 'plateau' else 'the best so far')
        reference = (best_of([e for e in view.shown if e.round < round_ - 1], self.task)
                     if self.spec.feedback == 'paired' else None)
        text = ws_mod.message(round_, self.task, k, view.last_round, best, view.peers, first=resumed is None,
                              fresh_from=fresh_from, feedback=self.spec.feedback, reference=reference, answer=answered,
                              note=self.spec.dream and resumed is None and round_ > 1, answer_text=self.spec.answer_text)
        if self.spec.paths.opening is not None and round_ == 1:   # `paths.opening` opens the run's first turn only
            text = self.spec.paths.opening.read_text(errors='replace').rstrip() + '\n\n' + text
        return text

    def visible_text(self, round_: int) -> str:
        """The agent's visible words in round `round_`'s transcript (its assistant text blocks)."""
        path = self.dir / 'transcripts' / f'round-{round_:04d}.jsonl'
        if not path.exists():
            return ''
        out = []
        for line in path.read_text(errors='replace').splitlines():
            try:
                d = json.loads(line)
            except ValueError:
                continue
            content = (d.get('message') or {}).get('content') if d.get('type') == 'assistant' else None
            if isinstance(content, list):
                out += [b.get('text') or '' for b in content if isinstance(b, dict) and b.get('type') == 'text']
        return '\n'.join(out)

    def dream(self, round_: int) -> dict:
        """The dream turn before round `round_`'s fresh session: a fresh session of the agent's model, in `dream/`
        (TASK.md, every experiment of the run before the round, the last note as NOTES.md, no slots), rewrites NOTES.md
        (`ws_mod.DREAM_NOTE`), kept as records/dreams/round-<r>/NOTES.md when it is not empty. Never raises: a failure is the
        line's `error`, and the sessions keep the last note."""
        dws, home = self.dir / 'dream', self.dir / 'dream-home'
        transcript = self.dir / 'transcripts' / f'dream-{round_:04d}.jsonl'
        transcript.parent.mkdir(parents=True, exist_ok=True)
        line = {'round': round_, 'session_id': None, 'seconds': None, 'exit_code': None,
                'transcript': str(transcript.relative_to(self.dir)), 'usage': None, 'turn_usage': None,
                'previous_note': None, 'note': None, 'error': None}
        try:
            mine = self.experiments(before_round=round_)
            ws_mod.write_task(dws, self.task, self.spec)
            ws_mod.refresh(dws, self.task, 0, mine, {}, replace_history=True)
            last = self.latest_note(round_ - 1)
            ws_mod.place_note(dws, None)
            target = dws / ws_mod.DREAM_NOTE
            if target.exists() or target.is_symlink():
                target.unlink()
            if last is not None:
                target.write_text(last.read_text(errors='replace'))
            line['previous_note'] = str(last.relative_to(self.dir)) if last else None
            memory_mod.clear(home)
            since = transcript_lines(transcript)
            turn = self.agent.turn(round_, dws, home, ws_mod.DREAM_MESSAGE, None, transcript)
            line.update(session_id=turn.session_id, seconds=turn.seconds, exit_code=turn.exit_code, usage=turn.usage,
                        turn_usage=self.read_turn(transcript, since, None)[1])
            text = ws_mod._read_inside(dws, target)
            if text and text.strip():
                dest = self.records / 'dreams' / f'round-{round_:04d}' / 'NOTES.md'
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
                line['note'] = {'path': str(dest.relative_to(self.dir)), 'bytes': len(text.encode()),
                                'sha256': hashlib.sha256(text.encode()).hexdigest()}
            else:
                line['error'] = f'the dream turn left {ws_mod.DREAM_NOTE} missing or empty; the last note is kept'
        except Exception as e:   # the round goes on with the last note
            line['error'] = f'{type(e).__name__}: {e}'
        return line

    def review(self, round_: int) -> dict:
        """The review turn before round `round_`'s fresh session: a fresh session of the agent's model, in `review/` (TASK.md,
        the best so far and every experiment of the run before the round, no slots), writes REVIEW.md (`ws_mod.REVIEW_NOTE`),
        kept as records/reviews/round-<r>/REVIEW.md when it is not empty. Never raises: a failure is the line's `error`, and
        that session opens without a review."""
        rws, home = self.dir / 'review', self.dir / 'review-home'
        transcript = self.dir / 'transcripts' / f'review-{round_:04d}.jsonl'
        transcript.parent.mkdir(parents=True, exist_ok=True)
        line = {'round': round_, 'session_id': None, 'seconds': None, 'exit_code': None,
                'transcript': str(transcript.relative_to(self.dir)), 'usage': None, 'turn_usage': None,
                'review': None, 'error': None}
        try:
            mine = self.experiments(before_round=round_)
            ws_mod.write_task(rws, self.task, self.spec)
            ws_mod.refresh(rws, self.task, 0, mine, {}, replace_history=True)
            target = rws / ws_mod.REVIEW_NOTE
            if target.exists() or target.is_symlink():
                target.unlink()
            memory_mod.clear(home)
            since = transcript_lines(transcript)
            turn = self.agent.turn(round_, rws, home, ws_mod.REVIEW_MESSAGE, None, transcript)
            line.update(session_id=turn.session_id, seconds=turn.seconds, exit_code=turn.exit_code, usage=turn.usage,
                        turn_usage=self.read_turn(transcript, since, None)[1])
            text = ws_mod._read_inside(rws, target)
            if text and text.strip():
                dest = self.records / 'reviews' / f'round-{round_:04d}' / ws_mod.REVIEW_NOTE
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_text(text)
                line['review'] = {'path': str(dest.relative_to(self.dir)), 'bytes': len(text.encode()),
                                  'sha256': hashlib.sha256(text.encode()).hexdigest()}
            else:
                line['error'] = f'the review turn left {ws_mod.REVIEW_NOTE} missing or empty; the session opens without one'
        except Exception as e:   # the round goes on without a review
            line['error'] = f'{type(e).__name__}: {e}'
        return line

    def read_turn(self, transcript: Path, since: int, resumed: str | None) -> tuple[dict, dict | None, list[dict]]:
        """Read a try's facts, token spend, and rate-limit events from its transcript."""
        if self.spec.agent == 'codex':
            version = self.c.codex_versions.get(self.spec.paths.codex)
            return (codex_mod.turn_facts(transcript, since, version, self.spec.model, self.spec.effort),
                    codex_mod.turn_usage(transcript, since, resumed, self.spec.model), [])
        version = self.c.claude_versions.get(self.spec.paths.claude) if self.spec.agent == 'claude-code' else None
        return (facts_mod.turn_facts(transcript, since, version), facts_mod.turn_usage(transcript, since, resumed),
                facts_mod.rate_limits(transcript, since))

    def take_turn(self, round_: int, message: str) -> None:
        """The agent's turn, in a thread of its own; the controller journals it after. With `dream`, a fresh session
        after the first is preceded by its dream turn (`dream`), unless that round's dream is journalled already."""
        transcript = self.dir / 'transcripts' / f'round-{round_:04d}.jsonl'
        transcript.parent.mkdir(parents=True, exist_ok=True)
        resumed = self.resume_for(round_)
        if self.spec.dream and resumed is None and round_ > 1 and self.dream_line(round_) is None:
            self.pending_dream = self.dream(round_)
        if self.spec.dream:
            note = self.latest_note(round_)
            ws_mod.place_note(self.ws, note)
            if note is None:   # no dream has written a note yet
                message = message.replace(ws_mod.NOTE_LINE, '')
        if self.spec.review and resumed is None and round_ > 1:
            if self.review_line(round_) is None and self.pending_review is None:
                self.pending_review = self.review(round_)
            review = self.records / 'reviews' / f'round-{round_:04d}' / ws_mod.REVIEW_NOTE
            if review.exists():   # the fresh session's first message opens with the review, unedited
                message = ws_mod.REVIEW_FRAME + review.read_text(errors='replace').strip() + '\n\n' + message
        transcript.with_suffix('.message.txt').write_text(message)
        since = transcript_lines(transcript)   # this try's part of the transcript starts here
        # A fresh session under forgetting, population or plateau forgets: Claude Code reads its memory at every session's
        # start.
        removed = (memory_mod.clear(self.home) if resumed is None and self.spec.mechanism.name in
                   mechanism_mod.SESSIONED else None)
        try:
            turn = self.agent.turn(round_, self.ws, self.home, message, resumed, transcript)
            self.pending_turn = (turn, None, transcript, since, resumed, removed)
        except Exception as e:   # the turn failed to run; the slots are taken as they are
            self.pending_turn = (None, f'{type(e).__name__}: {e}', transcript, since, resumed, removed)

    def journal_turn(self, round_: int) -> None:
        if self.pending_dream is not None:
            self.write('dream', **self.pending_dream)
            self.pending_dream = None
        if self.pending_review is not None:
            self.write('review', **self.pending_review)
            self.pending_review = None
        turn, error, transcript, since, resumed, removed = self.pending_turn
        self.pending_turn = None
        rel = str(transcript.relative_to(self.dir))
        name = f'round-{round_:04d}'
        memory = memory_mod.snapshot(self.home, self.records / memory_mod.SNAPSHOTS / name,
                                     f'records/{memory_mod.SNAPSHOTS}/{name}')
        facts, own, limits = self.read_turn(transcript, since, resumed)
        for r in facts.get('refusals') or []:   # recorded and told; the run goes on as its turns allow
            then = (f'Claude Code went on with {r["fallback_model"]}' if r['kind'] == 'fallback'
                    else 'the request stayed refused')
            self.c.notice(f'refusal:{self.spec.run_id}',
                          f'{self.spec.run_id} round {round_}: the API refused {r["original_model"]} '
                          f'({r["category"]}) and {then}; the journal\'s turn facts list it (refusals)')
        if turn is None:
            self.write('turn', round=round_, session_id=self.session_id(), seconds=None, started=None, ended=None,
                       exit_code=None, transcript=rel, usage=None, session_usage=None, turn_usage=own, error=error,
                       facts=facts, rate_limits=limits, memory_removed=removed, memory=memory)
            return
        self.write('turn', round=round_, session_id=turn.session_id, seconds=turn.seconds,
                   started=journal_mod.iso(turn.started), ended=journal_mod.iso(turn.ended), exit_code=turn.exit_code,
                   transcript=rel, usage=turn.usage, session_usage=turn.session_usage, turn_usage=own, error=None,
                   facts=facts, rate_limits=limits, memory_removed=removed, memory=memory)

    def submit_slots(self, round_: int) -> None:
        view = self.round_view(round_)
        prefill = view.best.candidate
        own, peers = view.allowed()   # a parent must be shown, and have a file
        for slot, (source, description) in enumerate(ws_mod.collect(self.ws, self.task.editable, self.k_of(round_)),
                                                     1):
            cid = candidate_id(round_, slot)
            if self.submit_line(cid) is not None:
                continue
            parent = ws_mod.named_parent(description, own, peers) or prefill
            if source is None:
                unsent = self.task.search_job(None, '', self.spec, self.salts)
                self.write('submit', round=round_, slot=slot, candidate=cid, parent=parent, parent_commit=None,
                           commit=None, diff_lines=None, description=description, job=None, worker=None,
                           worker_id=None, sealed=None, **self.task.submit_fields(unsent))
                error = f'candidates/{slot}/{self.task.editable} was not a regular file at the end of the turn'
                self.write('result', round=round_, slot=slot, candidate=cid, job=None, sealed=None, status='crash',
                           **self.task.unsent_result(error), **self.noisy(cid, None))
                continue
            self.submit(round_, slot, source, description, parent)

    def parent_source_and_commit(self, parent: str | None) -> tuple[str, str | None]:
        if parent is None:
            return '', None
        if '/' in parent:
            peer, cid = parent.split('/', 1)
            peer_dir = self.spec.paths.runs_root / peer
            return (_read(peer_dir / 'records' / cid / self.task.editable),
                    self.repo.fetch_peer(peer_dir / 'repo', peer, cid))
        return _read(self.records / parent / self.task.editable), self.submit_line(parent)['commit']

    def submit(self, round_: int, slot: int, source: str, description: str, parent: str | None) -> None:
        cid = candidate_id(round_, slot)
        rec = self.records / cid
        rec.mkdir(parents=True, exist_ok=True)
        (rec / self.task.editable).write_text(source)
        (rec / 'description.txt').write_text(description + '\n')
        parent_source, parent_commit = self.parent_source_and_commit(parent)
        commit = self.repo.commit(cid, source, description or '(no description)', parent_commit)
        pool = self.c.search
        url = pool.pick()
        job = self.task.search_job(f'{self.spec.run_id}.{cid}', source, self.spec, self.salts)
        self.write('submit', round=round_, slot=slot, candidate=cid, parent=parent, parent_commit=parent_commit,
                   commit=commit, diff_lines=diff_lines(parent_source, source) if parent else None,
                   description=description, job=job['id'], worker=url, worker_id=self.c.worker_id(url), sealed=None,
                   **self.task.submit_fields(job))
        pool.submit(url, job)

    def schedule_sealed(self, point: int) -> None:
        if any(l['point'] == point for l in self.of('sealed')):
            return
        best = best_of(self.experiments(before_round=point + 1), self.task)
        if best is None:   # no experiment is ok, so there is nothing to seal
            return
        pairs = self.task.sealed_job_ids(self.spec.run_id, best.candidate, self.spec)
        jobs = [job_id for _, job_id in pairs]
        scores = {self.task.score_key: best.score}
        if self.spec.noise is not None:   # the pick is by the noisy score; the line's score stays the true one
            line = next(l for l in self.of('result') if l['sealed'] is None and l['candidate'] == best.candidate)
            scores = {self.task.score_key: line.get(self.task.score_key), noisy_key(self.task): best.score}
        self.write('sealed', point=point, candidate=best.candidate, **scores, jobs=jobs)
        submitted = {l['job'] for l in self.of('submit')}
        source = _read(self.records / best.candidate / self.task.editable)
        for seed, job_id in pairs:
            if job_id in submitted:
                continue
            pool = self.c.sealed
            url = pool.pick()
            job = self.task.sealed_job(job_id, source, seed, self.spec, self.salts)
            self.write('submit', round=point, slot=None, candidate=best.candidate, parent=None, parent_commit=None,
                       commit=self.submit_line(best.candidate)['commit'], diff_lines=None, description=None,
                       job=job_id, worker=url, worker_id=self.c.worker_id(url),
                       sealed={'point': point, 'seed': seed, **self.task.sealed_fields(job), 'source': best.candidate},
                       **self.task.submit_fields(job))
            pool.submit(url, job)

    def collect(self) -> None:
        """Ask the workers about every job without a result; journal those that ended."""
        for line in self.outstanding():
            pool = self.c.pool_of(line)
            client = pool.client(line['worker'])
            try:
                state = client.state_once(line['job'])
            except TRANSIENT as e:
                self.c.notice(line['worker'], f'{line["worker"]} unreachable ({e}); job {line["job"]} is asked again')
                continue
            if state is None:
                self.unknown_job(line, client)
            elif state['state'] == 'done':
                pool.poll(line['worker'], line['job'])
                self.journal_result(line, state['result'], client.log(line['job']))
            elif (state['state'] == 'running'
                  and (state.get('running_s') or 0) > self.spec.job_time_limit_s + LATE_MARGIN_S):
                # The worker's watchdog ends a job at its limit; one still running is stuck where it cannot be
                # interrupted (a CUDA kernel), and every run of this controller waits for it.
                self.c.notice(f'late {line["job"]}', f'job {line["job"]} on {line["worker"]} has run '
                              f'{state["running_s"]:.0f} s, past its limit of {self.spec.job_time_limit_s:g} s; '
                              'the controller waits for it')

    def unknown_job(self, line: dict, client) -> None:
        """A journalled job its worker does not know: sent now if the same worker is there, else worker_died."""
        try:
            worker_id = client.health().get('worker_id')
        except (TRANSIENT, WorkerUnreachable):   # asked again at the next poll
            return
        if worker_id is not None and worker_id == line['worker_id']:
            source = _read(self.records / line['candidate'] / self.task.editable)
            client.submit(self.task.job_from_submit(line, source, self.spec, self.salts))
            return
        self.journal_result(line, {'status': 'worker_died',
                                   'error': f'the worker now at {line["worker"]} ({worker_id}) is not the one this job '
                                            f'was sent to ({line["worker_id"]}); its state is unknown, so it is not '
                                            'sent again'}, '')

    def journal_result(self, line: dict, result: dict, log: str) -> None:
        sealed = line['sealed']
        if sealed is None:
            path = self.records / line['candidate'] / 'log'
        else:
            path = self.records / 'sealed' / f'{line["job"]}.log'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(log)
        rel = str(path.relative_to(self.dir))
        fields = {k: rel if k == 'log' else result.get(k) for k in self.task.result_keys}
        if sealed is None:
            fields.update(self.noisy(line['candidate'], fields.get(self.task.score_key)))
        self.write('result', round=line['round'], slot=line['slot'], candidate=line['candidate'], job=line['job'],
                   sealed=sealed, status=result['status'], **fields)

    def noisy(self, candidate: str, score) -> dict:
        """A search result line's `noisy_<score_key>` under evaluator noise (`ars.noise`), the score the agent is shown;
        nothing without it."""
        if self.spec.noise is None:
            return {}
        return {noisy_key(self.task): self.spec.noise.score(self.spec.run_id, candidate, score)}


class Controller:
    def __init__(self, specs: list[RunSpec], workers: list[str], sealed_workers: list[str], poll_s: float = 5.0,
                 give_up_s: float = 3600.0):
        if any(s.sealed_points for s in specs) and not sealed_workers:
            raise ValueError('--sealed-workers: required, since a run has sealed points')
        self.search = WorkerPool(workers, give_up_s)
        self.sealed = WorkerPool(sealed_workers or workers, give_up_s)
        self.poll_s = poll_s
        self.code = code_identity()
        # `claude --version` of the executable each Claude Code run calls: its spec's `paths.claude` when it pins one,
        # else the sandbox PATH's, which updates itself. Read once per controller start (ars.facts).
        self.claude_versions = {p: facts_mod.claude_code_version(str(p) if p else None)
                                for p in {s.paths.claude for s in specs if s.agent == 'claude-code'}}
        # The same for the codex executable each Codex run calls (`paths.codex`, else the sandbox PATH's).
        self.codex_versions = {p: facts_mod.codex_version(str(p) if p else None)
                               for p in {s.paths.codex for s in specs if s.agent == 'codex'}}
        self.claude_version = _joined(self.claude_versions)
        self.codex_version = _joined(self.codex_versions)
        self._notices: dict[str, float] = {}
        self.runs = [Run(s, self) for s in specs]

    def allocate(self, round_: int, runs: list[Run]) -> None:
        """Journal round `round_`'s allocation for every pooled team among `runs`, once (`ars.allocation`): read back
        if any member has it already, so a restart never allocates a round twice."""
        groups: dict[tuple[str, ...], list[Run]] = {}
        for r in runs:
            if r.spec.allocation.name == 'pooled':
                groups.setdefault(tuple(sorted((r.spec.run_id, *r.spec.team))), []).append(r)
        for members in groups.values():
            done = [m.allocation_line(round_) for m in members if m.allocation_line(round_) is not None]
            names = sorted(m.spec.run_id for m in members)
            a = members[0].spec.allocation
            if done:
                team, inputs = done[0]['team'], done[0]['inputs']
            else:
                history = {m.spec.run_id: m.experiments(before_round=round_) for m in members}
                team, inputs = a.make_policy().allocate(round_, names, a.slots, history)
                allocation_mod.check(team, names, a.slots)
            for m in members:
                if m.allocation_line(round_) is None:
                    m.write('allocation', round=round_, policy=a.record()['policy'], slots=a.slots,
                            k=team[m.spec.run_id], team=team, inputs=inputs)

    def pool_of(self, line: dict) -> WorkerPool:
        return self.search if line['sealed'] is None else self.sealed

    def worker_id(self, url: str) -> str | None:
        client = self.search.clients.get(url.rstrip('/')) or self.sealed.client(url)
        return client.health().get('worker_id')

    def notice(self, key: str, text: str) -> None:
        now = time.monotonic()
        if now - self._notices.get(key, -NOTICE_EVERY_S) >= NOTICE_EVERY_S:
            self._notices[key] = now
            print(f'ars.controller: {text}', file=sys.stderr, flush=True)

    def wait(self, until) -> None:
        """Poll every run's jobs until `until()` holds."""
        while True:
            for run in self.runs:
                run.collect()
            if until():
                return
            time.sleep(self.poll_s)

    def run(self) -> None:
        live = [r for r in self.runs if not r.ended() or r.extendable()]
        for run in live:
            run.start()
        for run in live:
            run.submit_baseline()
        self.wait(lambda: all(r.round_ended(0) for r in live))
        round_ = 1
        stopped: dict[str, str] = {}
        while True:
            active = []
            for run in live:
                if run.spec.run_id in stopped:
                    continue
                reason = None if run.turn_line(round_) is not None else run.may_start(round_)
                if reason is None:
                    active.append(run)
                else:
                    stopped[run.spec.run_id] = reason
            if not active:
                break
            self.allocate(round_, active)
            turns = [r for r in active if r.turn_line(round_) is None
                     or (turn_failed(r.turn_line(round_)) and not r.round_submitted(round_))]
            messages = {r.spec.run_id: r.prepare_turn(round_) for r in turns}
            threads = [threading.Thread(target=r.take_turn, args=(round_, messages[r.spec.run_id])) for r in turns]
            for t in threads:
                t.start()
            for t in threads:
                t.join()
            for run in turns:
                run.journal_turn(round_)
            for run in turns:
                for attempt in range(1, TURN_ATTEMPTS):
                    if not turn_failed(run.turn_line(round_)):
                        break
                    time.sleep(TURN_RETRY_WAIT_S)
                    run.take_turn(round_, messages[run.spec.run_id])
                    run.journal_turn(round_)
                line = run.turn_line(round_)
                if turn_failed(line):
                    # A run whose agent cannot be reached (an account gone, a broken binary) would otherwise go on
                    # submitting its prefilled slots, the best so far unchanged, round after round. Stop before
                    # submitting: a restart takes this round's turn again, from the journal.
                    raise SystemExit(f'ars.controller: run {run.spec.run_id}, round {round_}: the agent turn failed '
                                     f'{TURN_ATTEMPTS} times (last: exit {line.get("exit_code")}, {line.get("error")}); '
                                     f'stopped before submitting the round, so a restart continues it')
            for run in active:
                run.submit_slots(round_)
            self.wait(lambda: all(r.round_ended(round_) for r in active))
            for run in active:
                for point in run.spec.sealed_points:
                    if point <= round_:
                        run.schedule_sealed(point)
            round_ += 1
        self.wait(lambda: all(not r.outstanding() for r in live))
        for run in live:
            done = [l['round'] for l in run.of('turn')]
            run.write('end', reason=stopped.get(run.spec.run_id), rounds=max(done, default=0))


def _joined(versions: dict) -> str | None:
    """The versions of one agent's executables, joined by a bar when they differ; None when no run uses it."""
    read = sorted({v or 'unknown' for v in versions.values()})
    return ' | '.join(read) if read else None


TURN_ATTEMPTS = 3          # tries of one agent turn before the controller stops
TURN_RETRY_WAIT_S = float(os.environ.get('ARS_TURN_RETRY_WAIT_S', 60.0))   # seconds between them (tests: 0)


def turn_failed(line: dict | None) -> bool:
    """A turn line whose turn did not run (`error`) or whose agent exited other than 0."""
    return line is not None and (line.get('error') is not None or line.get('exit_code') not in (0, None))


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Run the round loop for the runs of a spec file.')
    ap.add_argument('spec', type=Path)
    ap.add_argument('--workers', required=True, help='comma-separated base URLs of the search workers')
    ap.add_argument('--sealed-workers', default='', help='comma-separated base URLs of the workers for sealed jobs')
    ap.add_argument('--poll-s', type=float, default=5.0, help='seconds between polls of the workers')
    a = ap.parse_args(argv)
    split = lambda s: [u for u in s.split(',') if u]   # noqa: E731
    Controller(load_specs(a.spec), split(a.workers), split(a.sealed_workers), a.poll_s).run()


if __name__ == '__main__':
    main()
