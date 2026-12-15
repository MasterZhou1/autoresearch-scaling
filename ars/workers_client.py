"""The controller's client for a set of workers at given base URLs: submit, ask a job's state, fetch its log.

In production each URL is a local end of an SSH port forward to one worker on the node; in tests, a worker on
localhost. A worker that cannot be reached is asked again with backoff (`BACKOFF_S`, doubling to `BACKOFF_MAX_S`)
until `give_up_s` has passed, then `WorkerUnreachable` is raised. A request still unanswered after `QUIET_S` is said on
stderr (the controller's log), then every `NOTICE_EVERY_S`, so a long wait is never silent.

A job is never sent twice while its state is unknown. When a submission's answer is lost, the client asks the worker
for the job's state until it gets an answer: a 404 means the worker never accepted it, and only then is it sent again.
The worker also treats a second POST of the same job id and body as a question about its state (`ars.worker`), so even
a duplicate that slips through cannot start the job twice.
"""
from __future__ import annotations

import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass

BACKOFF_S = 0.5
BACKOFF_MAX_S = 30.0
QUIET_S = 60.0           # a request unanswered this long is said on stderr
NOTICE_EVERY_S = 600.0   # and again at this interval while it stays unanswered
REQUEST_TIMEOUT_S = 30.0
TRANSIENT = (OSError, http.client.HTTPException)   # no answer, or a torn one: urllib's URLError is an OSError


class WorkerUnreachable(RuntimeError):
    """A worker gave no answer for longer than the client waits."""


class WorkerRefused(RuntimeError):
    """A worker answered a request with an error status (400, 409, 413)."""


@dataclass
class Answer:
    status: int
    body: object


class WorkerClient:
    """One worker at one base URL."""

    def __init__(self, url: str, give_up_s: float = 3600.0):
        self.url = url.rstrip('/')
        self.give_up_s = give_up_s
        self.posts = 0   # POSTs sent, for tests and logs

    def _say_waiting(self, what: str, start: float, say_at: float, error: BaseException) -> float:
        """Say on stderr that `what` is still unanswered, once `say_at` has passed; the next time to say it."""
        now = time.monotonic()
        if now < say_at:
            return say_at
        print(f'ars.workers_client: {self.url}: {what} unanswered for {now - start:.0f} s ({error}); asking again '
              f'until {self.give_up_s:g} s', file=sys.stderr, flush=True)
        return now + NOTICE_EVERY_S

    def _request(self, method: str, path: str, body: dict | None = None) -> Answer:
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.url + path, data=data, method=method,
                                     headers={'Content-Type': 'application/json'} if data else {})
        try:
            with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S) as r:
                raw, ctype, status = r.read(), r.headers.get('Content-Type', ''), r.status
        except urllib.error.HTTPError as e:
            raw, ctype, status = e.read(), e.headers.get('Content-Type', ''), e.code
        text = raw.decode(errors='replace')
        return Answer(status, json.loads(text) if 'json' in ctype else text)

    def _until_answered(self, method: str, path: str, body: dict | None = None) -> Answer:
        """The request, asked again with backoff while the worker cannot be reached."""
        start = time.monotonic()
        deadline, wait, say_at = start + self.give_up_s, BACKOFF_S, start + QUIET_S
        while True:
            try:
                return self._request(method, path, body)
            except TRANSIENT as e:
                if time.monotonic() + wait > deadline:
                    raise WorkerUnreachable(f'{self.url}{path}: no answer for {self.give_up_s:g} s: {e}') from e
                say_at = self._say_waiting(f'{method} {path}', start, say_at, e)
                time.sleep(wait)
                wait = min(wait * 2, BACKOFF_MAX_S)

    def submit(self, job: dict) -> dict:
        """Send a job; its state as the worker answers it. Sent again only after the worker says it never had it."""
        start = time.monotonic()
        deadline, wait, say_at = start + self.give_up_s, BACKOFF_S, start + QUIET_S
        while True:
            try:
                self.posts += 1
                answer = self._request('POST', '/jobs', job)
            except TRANSIENT as e:
                # The POST may or may not have arrived: learn which before anything else is sent.
                state = self.state(job['id'])
                if state is not None:
                    return state
                if time.monotonic() + wait > deadline:
                    raise WorkerUnreachable(f'{self.url}: job {job["id"]} not accepted in {self.give_up_s:g} s: {e}')
                say_at = self._say_waiting(f'POST /jobs ({job["id"]})', start, say_at, e)
                time.sleep(wait)
                wait = min(wait * 2, BACKOFF_MAX_S)
                continue
            if answer.status != 200:
                raise WorkerRefused(f'{self.url}: job {job["id"]}: {answer.status} {answer.body}')
            return answer.body

    def state(self, job_id: str) -> dict | None:
        """The job's state (`queued`, `running`, `done` with its result), or None if the worker never accepted it."""
        answer = self._until_answered('GET', f'/jobs/{job_id}')
        if answer.status == 404:
            return None
        if answer.status != 200:
            raise WorkerRefused(f'{self.url}: job {job_id}: {answer.status} {answer.body}')
        return answer.body

    def state_once(self, job_id: str) -> dict | None:
        """As `state`, asked once: a worker that cannot be reached raises one of TRANSIENT."""
        answer = self._request('GET', f'/jobs/{job_id}')
        if answer.status == 404:
            return None
        if answer.status != 200:
            raise WorkerRefused(f'{self.url}: job {job_id}: {answer.status} {answer.body}')
        return answer.body

    def log(self, job_id: str, tail: int | None = None) -> str:
        answer = self._until_answered('GET', f'/jobs/{job_id}/log' + (f'?tail={tail}' if tail else ''))
        return answer.body if answer.status == 200 else ''

    def health(self) -> dict:
        return self._until_answered('GET', '/health').body


class WorkerPool:
    """A set of workers; each new job goes to the worker with the fewest jobs this pool has sent and not seen end."""

    def __init__(self, urls: list[str], give_up_s: float = 3600.0):
        if not urls:
            raise ValueError('a worker pool needs at least one URL')
        self.clients = {u.rstrip('/'): WorkerClient(u, give_up_s) for u in urls}
        self.given = list(self.clients)   # new jobs go only to these; a URL known from the journal is only asked about
        self.outstanding: dict[str, set[str]] = {u: set() for u in self.clients}

    def client(self, url: str) -> WorkerClient:
        url = url.rstrip('/')
        if url not in self.clients:   # a worker named in the journal but not given now: still asked about its jobs
            self.clients[url] = WorkerClient(url, next(iter(self.clients.values())).give_up_s)
            self.outstanding[url] = set()
        return self.clients[url]

    def pick(self) -> str:
        """The given worker with the fewest outstanding jobs (the first given on a tie); never one only the journal names."""
        return min(self.given, key=lambda u: (len(self.outstanding[u]), self.given.index(u)))

    def submit(self, url: str, job: dict) -> dict:
        state = self.client(url).submit(job)
        self.outstanding[url.rstrip('/')].add(job['id'])
        return state

    def track(self, url: str, job_id: str) -> None:
        self.client(url)
        self.outstanding[url.rstrip('/')].add(job_id)

    def poll(self, url: str, job_id: str) -> dict | None:
        """The job's state; once it is done, the pool stops counting it against its worker."""
        state = self.client(url).state(job_id)
        if state is None or state['state'] == 'done':
            self.outstanding[url.rstrip('/')].discard(job_id)
        return state
