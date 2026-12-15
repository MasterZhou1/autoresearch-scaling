"""The `cpu-subprocess` runner: a CPU task's judge command, one subprocess per job, `slots` jobs at once.

It imports no torch. Each job runs the command the task gives (`Task.judge_argv`) in the job's directory, in a session
of its own (so a wall-clock overrun kills every process it started), with no core files (the worker sets its own
limit at its start, which the judges inherit), stdin from /dev/null, and a cleared environment but `PATH` and `LANG`.
No `preexec_fn` runs, since the jobs start from several threads. A judge outlives a worker that is killed, until the
judge's own limits end it; the restarted worker reports that job `worker_died`. Its stdout and stderr go to the job's
`log`. The task then reads the judge's own output into the result (`Task.judge_result`), and may rewrite the log the
agent is shown.

The result's common fields: `status` (the task's statuses, and `timeout` past the job's `time_limit_s`), `error`,
`proc_ok`, `started`, `ended`, `seconds` (wall), `worker_pid`, `device` (`cpu`); then the task's fields, its
CPU-seconds among them (a CPU job has no `gpu_seconds`).

A CPU worker runs on a CPU machine, never on a GPU node: whether a CPU process exiting can trigger the site's /proc
fault there is not known (docs/harness.md, "GPU workers"). Nor on the machine the agents run on: a judge's files and
its command line would be visible through that machine's /proc.
"""
from __future__ import annotations

import os
import resource
import signal
import subprocess
import time
from pathlib import Path

from ..facts import proc_ok
from ..journal import iso

JUDGE_ENV = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8'}


class JudgeRunner:
    """Runs `slots` jobs at once, each in a worker thread of its own."""
    main_thread = False

    def __init__(self, task, slots: int, log):
        self.task = task
        self.slots = slots
        self.log = log
        self.device = 'cpu'
        self.cuda_error = None

    def start(self) -> str:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        return f'runner=cpu-subprocess slots={self.slots}'

    def execute(self, job: dict, d: Path) -> dict:
        started = time.time()
        argv = self.task.judge_argv(job, d)
        timed_out, code = False, None
        with open(d / 'log', 'wb') as out:
            p = subprocess.Popen(argv, cwd=d, stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                                 env=dict(JUDGE_ENV), start_new_session=True)
            try:
                code = p.wait(timeout=job['time_limit_s'])
            except subprocess.TimeoutExpired:
                timed_out = True
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
        fields, log = self.task.judge_result(job, d, code, timed_out)
        if log is not None:
            (d / 'log').write_text(log)
        ended = time.time()
        if timed_out:
            fields = {**fields, 'status': 'timeout', 'error': f'past the time limit of {job["time_limit_s"]:g} s'}
        return {**fields, 'proc_ok': proc_ok(), 'started': iso(started), 'ended': iso(ended),
                'seconds': ended - started, 'worker_pid': os.getpid(), 'device': self.device}
