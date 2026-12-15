"""The persistent worker: one process that takes a task's jobs over a small HTTP API, keeps each job's state on disk,
and runs them with the task's runner.

The worker proper is the same for every task: the API, the job state on disk, recovery after a restart, the queue and
`/health`. The runner is the task's (`ars.task`, `runner`):

| Runner | Module | Where it runs | How a job runs |
|---|---|---|---|
| `gpu-inprocess` | `ars.runners.inprocess` | one worker per GPU on a GPU node | the candidate in the worker's own main thread, one at a time; no GPU process exits between candidates (docs/harness.md, "GPU workers") |
| `cpu-subprocess` | `ars.runners.judge` | a CPU machine | the task's judge command, one subprocess per job, `--slots` at once; no torch is imported |

A job's state is kept on disk, so a restarted worker still answers for the jobs its previous process accepted: one
that was running then is `worker_died`, one that was queued runs. The worker enables faulthandler, so a candidate that
crashes the process (a segfault) leaves Python's fatal-error report and stack at the end of its job's log. When the operator stopped the previous process on
purpose (a restart onto new code), `--requeue-interrupted` instead moves the running job's `started` and `log` into
`attempts/<n>/` with a note, and runs the job again under the same id, before the queued ones.

Run one per GPU on a node, for example `CUDA_VISIBLE_DEVICES=3 python -m ars.worker --port 8103 --state DIR
--heldout-dir DIR` with ARS_DATA_DIR and ARS_TOKENIZER_DIR set for nanochat's frozen prepare. `--device cpu` runs the
in-process path on CPU (tests, with a fake prepare given by `--prepare`). A CPU task's worker: `python -m ars.worker
--task vliw --slots 8 --state DIR --port 8200`.

The API:

| Request | Body or query | Answer |
|---|---|---|
| `POST /jobs` | the job (the task's `check_job`) | `{id, state, ...}`; the same id with the same job again answers its state, with another job 409; 500 with the cause when the job cannot be written to the state directory |
| `GET /jobs/<id>` | | `{id, state, result}`, state `queued`, `running` or `done`; a running job also has `running_s`, the seconds since it started; 404 for a job never accepted |
| `GET /jobs/<id>/log` | `tail=N` (lines) | the job's log, text |
| `GET /health` | | `{worker_id, pid, device, proc_ok, state_ok, started, running, queued, done, cuda_error, task, slots, facts}`; `running` is the oldest running job's `{id, seconds}` or null; `state_ok` is false when the state directory's `jobs/` is not a writable directory (a new job would be refused) |

A job's common fields are `id` (unique per worker; the controller's `<run>.<candidate>`) and `time_limit_s`; the rest
are the task's (nanochat: `train_py`, `seed_offset`, `heldout_shard`; `tasks/<name>/task.py`).

The state directory:

| Path | What it holds |
|---|---|
| `port` | the port the API listens on, written once it listens |
| `worker_id` | this state directory's id, made at its first start: a new node's worker has another |
| `worker.log` | the worker's own log: starts, requests, job starts and ends |
| `jobs/<id>/request.json` | the job as accepted, written and fsynced before the 200 |
| `jobs/<id>/<editable>` | the candidate (`train.py` for nanochat) |
| `jobs/<id>/started` | written when a runner takes the job |
| `jobs/<id>/log` | the job's log: the candidate's stdout and stderr in-process; the judge's log for a CPU task |
| `jobs/<id>/result.json` | the result, the runner's fields and `facts` |
| `jobs/<id>/attempts/<n>/` | an attempt a deliberate restart interrupted (`--requeue-interrupted`): its `started`, its `log` and `interrupted.json` (when, and the worker that took the job again) |
| `facts.json` | the worker's facts (`ars.facts`: host, CUDA device, kernel module, versions, code), read once at its start |
"""
from __future__ import annotations

import argparse
import faulthandler
import json
import os
import queue
import re
import sys
import threading
import time
import traceback
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from ars import facts as facts_mod
from ars.journal import iso
from ars.task import DEFAULT_TASK, load_task

MAX_BODY = 4 * 1024 * 1024
JOB_ID = re.compile(r'^[A-Za-z0-9][A-Za-z0-9_.-]{0,200}$')


def atomic_write(path: Path, text: str, mode: int = 0o644) -> None:
    tmp = path.with_name(path.name + '.tmp')
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, 'w') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Worker:
    def __init__(self, state: Path, task, runner=None):
        self.state = state
        self.jobs = state / 'jobs'
        self.jobs.mkdir(parents=True, exist_ok=True)
        self.task = task
        self.runner = runner
        self.queue: queue.Queue[str] = queue.Queue()
        self.lock = threading.Lock()
        self.seq = 0
        self.running: dict[str, float] = {}
        self.started = time.time()
        self.done = 0
        self.facts: dict | None = None   # ars.facts.worker_facts, read once at start, attached to every result
        self._log = open(state / 'worker.log', 'a', buffering=1)
        id_file = state / 'worker_id'
        if not id_file.exists():
            atomic_write(id_file, uuid.uuid4().hex)
        self.worker_id = id_file.read_text().strip()

    def log(self, message: str) -> None:
        self._log.write(f'{iso(time.time())} pid={os.getpid()} {message}\n')

    def _empty(self) -> dict:
        out = {self.task.score_key: None}
        if self.task.heldout_key:
            out[self.task.heldout_key] = None
        return out

    # -- state on disk --

    def recover(self, requeue_interrupted: bool = False) -> None:
        """Answer for the jobs a previous process accepted: running ones died with it (or, after a deliberate restart,
        run again with the interrupted attempt kept), queued ones run now."""
        interrupted, pending = [], []
        for d in self.jobs.iterdir():
            request = d / 'request.json'
            if not request.exists():
                continue
            job = json.loads(request.read_text())
            self.seq = max(self.seq, job['seq'])
            if (d / 'result.json').exists():
                continue
            if (d / 'started').exists() and requeue_interrupted:
                n = 1 + max((int(a.name) for a in (d / 'attempts').glob('*') if a.name.isdigit()), default=0)
                kept = d / 'attempts' / str(n)
                kept.mkdir(parents=True)
                for name in ('started', 'log'):
                    if (d / name).exists():
                        (d / name).rename(kept / name)
                atomic_write(kept / 'interrupted.json', json.dumps(
                    {'requeued_at': iso(time.time()), 'by_worker_pid': os.getpid(),
                     'reason': 'the previous worker process was stopped by the operator during this job'}))
                self.log(f'recover {job["id"]}: interrupted, requeued (attempt {n} kept in attempts/{n})')
                interrupted.append((job['seq'], job['id']))
            elif (d / 'started').exists():
                now = time.time()
                self._write_result(d, {'status': 'worker_died', 'error': 'the worker process ended during this job; '
                                       "when the candidate crashed it, the job's log ends with the cause",
                                       **self._empty(), 'ended': iso(now)})
                self.log(f'recover {job["id"]}: worker_died')
            else:
                pending.append((job['seq'], job['id']))
        for _, job_id in sorted(interrupted) + sorted(pending):
            self.log(f'recover {job_id}: queued')
            self.queue.put(job_id)

    def state_of(self, job_id: str) -> dict | None:
        d = self.jobs / job_id
        if not (d / 'request.json').exists():
            return None
        result = d / 'result.json'
        if result.exists():
            return {'id': job_id, 'state': 'done', 'result': json.loads(result.read_text())}
        started = d / 'started'
        if started.exists():
            try:
                running_s = round(time.time() - started.stat().st_mtime, 1)
            except OSError:   # it ended between the two looks
                running_s = None
            return {'id': job_id, 'state': 'running', 'result': None, 'running_s': running_s}
        return {'id': job_id, 'state': 'queued', 'result': None}

    def submit(self, job: dict) -> tuple[int, dict]:
        job_id = job.get('id')
        if not isinstance(job_id, str) or not JOB_ID.match(job_id):
            return 400, {'error': 'id: expected letters, digits, -, _ and .'}
        error, accepted = self.task.check_job(job)
        if error is not None:
            return 400, {'error': error}
        with self.lock:
            d = self.jobs / job_id
            existing = d / 'request.json'
            if existing.exists():
                old = json.loads(existing.read_text())
                old.pop('seq', None)
                old.pop('accepted', None)
                if old != accepted:
                    return 409, {'error': f'job {job_id} was accepted with another body'}
                return 200, self.state_of(job_id)
            d.mkdir(parents=True, exist_ok=True)
            (d / self.task.editable).write_text(accepted[self.task.source_key])
            self.seq += 1
            # The request may hold a task's secret (a salt): readable by this user only.
            atomic_write(existing, json.dumps({**accepted, 'seq': self.seq, 'accepted': iso(time.time())}), 0o600)
            self.queue.put(job_id)
        self.log(f'accept {job_id} {self.task.describe_job(accepted)}')
        return 200, self.state_of(job_id)

    def health(self) -> dict:
        with self.lock:
            running = min(self.running.items(), key=lambda kv: kv[1]) if self.running else None
        runner = self.runner
        return {'worker_id': self.worker_id, 'pid': os.getpid(), 'device': getattr(runner, 'device', None),
                'proc_ok': facts_mod.proc_ok(), 'state_ok': self.jobs.is_dir() and os.access(self.jobs, os.W_OK),
                'started': iso(self.started),
                'running': None if running is None else {'id': running[0], 'seconds': time.time() - running[1]},
                'queued': self.queue.qsize(), 'done': self.done, 'cuda_error': getattr(runner, 'cuda_error', None),
                'task': self.task.name, 'slots': getattr(runner, 'slots', 1), 'facts': self.facts}

    def _write_result(self, d: Path, result: dict) -> None:
        atomic_write(d / 'result.json', json.dumps({**result, 'facts': self.facts}))

    # -- running jobs --

    def serve_forever(self) -> None:
        """Take jobs from the queue: in the main thread for an in-process runner, else in `slots` threads."""
        if self.runner.main_thread:
            self._take()
        for _ in range(self.runner.slots):
            threading.Thread(target=self._take, daemon=True).start()
        threading.Event().wait()

    def _take(self) -> None:
        while True:
            self.run(self.queue.get())

    def run(self, job_id: str) -> None:
        d = self.jobs / job_id
        if (d / 'result.json').exists():
            return
        job = json.loads((d / 'request.json').read_text())
        atomic_write(d / 'started', iso(time.time()))
        with self.lock:
            self.running[job_id] = time.time()
        self.log(f'start {job_id}')
        try:
            result = self.runner.execute(job, d)
        except BaseException as e:   # the worker's own failure, not the candidate's: record it and go on
            result = {'status': 'crash', 'error': f'worker: {type(e).__name__}: {e}', **self._empty()}
        self._write_result(d, result)
        with self.lock:
            self.running.pop(job_id, None)
            self.done += 1
        self.log(f'end {job_id} status={result["status"]} {self.task.score_key}={result.get(self.task.score_key)}')


# ---------------------------------------------------------------------------
# The HTTP API, served from a background thread
# ---------------------------------------------------------------------------

def serve(worker: Worker, host: str, port: int) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def _send(self, code: int, body, content_type='application/json'):
            data = (json.dumps(body) if content_type == 'application/json' else body).encode()
            self.send_response(code)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            url = urlparse(self.path)
            parts = [p for p in url.path.split('/') if p]
            if parts == ['health']:
                return self._send(200, worker.health())
            if len(parts) in (2, 3) and parts[0] == 'jobs' and JOB_ID.match(parts[1]):
                state = worker.state_of(parts[1])
                if state is None:
                    return self._send(404, {'error': f'no job {parts[1]}'})
                if len(parts) == 2:
                    return self._send(200, state)
                if parts[2] == 'log':
                    log = worker.jobs / parts[1] / 'log'
                    text = log.read_text(errors='replace') if log.exists() else ''
                    tail = parse_qs(url.query).get('tail')
                    if tail:
                        text = '\n'.join(text.split('\n')[-int(tail[0]):])
                    return self._send(200, text, 'text/plain; charset=utf-8')
            self._send(404, {'error': 'no such endpoint'})

        def do_POST(self):
            if urlparse(self.path).path.rstrip('/') != '/jobs':
                return self._send(404, {'error': 'no such endpoint'})
            length = int(self.headers.get('Content-Length') or 0)
            if length > MAX_BODY:
                return self._send(413, {'error': 'body too large'})
            try:
                job = json.loads(self.rfile.read(length))
            except json.JSONDecodeError:
                return self._send(400, {'error': 'body: expected JSON'})
            if not isinstance(job, dict):
                return self._send(400, {'error': 'body: expected an object'})
            try:
                code, body = worker.submit(job)
            except OSError as e:
                # The state directory cannot take the job (gone, unwritable, full). Answer it, so the client sees a
                # refusal naming the cause instead of a dropped connection it would retry for up to an hour.
                worker.log(f'refuse {job.get("id")}: cannot write the job to {worker.jobs}: {e}')
                code, body = 500, {'error': f'the worker cannot write the job to its state directory {worker.jobs}: {e}'}
            self._send(code, body)

        def log_message(self, fmt, *args):   # never to stderr: during an in-process job, fd 2 is the job's log
            worker.log('http ' + fmt % args)

    class Server(ThreadingHTTPServer):
        daemon_threads = True

        def handle_error(self, request, client_address):
            worker.log('http error ' + traceback.format_exc().replace('\n', ' | '))

    server = Server((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def make_runner(task, a, log):
    if task.runner == 'gpu-inprocess':
        from ars.runners.inprocess import InProcessRunner
        return InProcessRunner(task, a.device, a.prepare.resolve() if a.prepare else None,
                               a.heldout_dir.resolve() if a.heldout_dir else None, log)
    from ars.runners.judge import JudgeRunner
    return JudgeRunner(task, a.slots, log)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--state', type=Path, required=True, help='the state directory (jobs, logs, port)')
    ap.add_argument('--host', default='127.0.0.1')
    ap.add_argument('--port', type=int, default=0, help='0: any free port, written to STATE/port')
    ap.add_argument('--task', default=DEFAULT_TASK, help='the task whose jobs this worker runs (tasks/<name>/)')
    ap.add_argument('--device', choices=('cuda', 'cpu'), default='cuda', help='gpu-inprocess: where candidates run')
    ap.add_argument('--prepare', type=Path, default=None,
                    help="gpu-inprocess: the frozen prepare module (default the task's; tests: a fake)")
    ap.add_argument('--heldout-dir', type=Path, default=None,
                    help='gpu-inprocess: where the held-out shards are, outside the training data directory')
    ap.add_argument('--slots', type=int, default=1, help='cpu-subprocess: jobs at once')
    ap.add_argument('--requeue-interrupted', action='store_true',
                    help='after a deliberate restart: run the job the previous process was running again, keeping '
                         'its attempt in jobs/<id>/attempts/<n>/, instead of recording it worker_died')
    a = ap.parse_args(argv)
    a.state = a.state.resolve()   # each job runs with its own directory as the working directory
    task = load_task(a.task)
    if a.slots < 1:
        sys.exit('ars.worker: --slots: expected at least 1')
    if task.runner != 'cpu-subprocess' and a.slots != 1:
        sys.exit(f'ars.worker: --slots: the task {task.name} runs in-process, one job at a time')
    a.state.mkdir(parents=True, exist_ok=True)
    worker = Worker(a.state, task)
    worker.runner = make_runner(task, a, worker.log)
    # A candidate that crashes the process (a segfault, as CUDA graphs under max-autotune did on 2026-11-05) leaves
    # Python's fatal-error report and stack in fd 2, which during a job is that job's log: the agent reads the cause.
    faulthandler.enable(file=sys.stderr, all_threads=False)
    started = worker.runner.start()   # imports and sets up the runner's libraries before the facts are read
    worker.facts, code_files = facts_mod.worker_facts(worker.runner.device)
    facts_mod.write_worker_facts(a.state, worker.facts, code_files)
    worker.log(f'worker start task={task.name} {started} facts={json.dumps(worker.facts)}')
    worker.recover(a.requeue_interrupted)
    server = serve(worker, a.host, a.port)
    atomic_write(a.state / 'port', str(server.server_address[1]))
    worker.serve_forever()


if __name__ == '__main__':
    main()
