"""AtCoder Heuristic Contest 014, "RectJoin": the agent edits `solver.py`, each experiment runs it on a set of the
contest's cases, and the score is the mean of the official per-case scores; higher is better.

Declared through the task interface (`ars.task`); the judge is `tasks/ahc014/judge.py` (its sandbox, limits and seeds
are documented there), run by a CPU worker (`ars.runners.judge`) once per job. The generator and scorer are AtCoder's
official tools ported exactly to Python (`tasks/ahc014/rectjoin.py`, checked against the official binaries by
`tests/test_task_ahc014.py`).

| Part | Here |
|---|---|
| editable | `solver.py`: Python 3, standard library only, stdin to stdout; the baseline `tasks/ahc014/solver.py`, a greedy that draws the smallest rectangles first |
| reading | none: TASK.md holds the problem statement |
| runner | `cpu-subprocess`: `judge.py` per job, its cases one after another on one core; the salt is passed as a file in the job's directory |
| score | `mean_score`, max, `.1f`: the mean of the official scores over the job's cases, when every case is ok |
| held-out | none: the sealed cases are the held-out set |
| sealed | one job of `sealed_seeds` (default 100) cases from the run's sealed salt |
| search | `search_seeds` (option, default 30) cases from the run's search salt, the same for every candidate of a run |
| salts | `search` and `sealed`, made at the run's first start (`eval_seeds.json`), never shown to the agent |
| job | `{id, source, stream, n, salt, cpu_limit_s, time_limit_s}` |
| results.tsv | `max_cpu_s` (the most CPU seconds of a case) between the score and the status |
| tools | file tools only (`--tools Read,Write,Edit,Glob,Grep`, Bash also disallowed): the agent cannot run the solver |

The options (`task_options`):

| Option | Default | What it is |
|---|---|---|
| `search_seeds` | 30 | cases per search job, as Tan et al. score AHC014 on 30 |
| `cpu_limit_s` | 5.0 | CPU seconds per case: the contest's limit |

The job's `time_limit_s` is the spec's `job_time_limit_s`, the worker's backstop over the judge's own per-case limits.
Its default covers the larger of a search and a sealed job at default sizes: each case can take the judge's wall limit
(`judge.wall_limit`, 20 s at 5 CPU-s) and a little more. A spec that raises `search_seeds`, `sealed_seeds` or
`cpu_limit_s` should raise `job_time_limit_s` with them.

The statuses: `ok`, `invalid_output` (the official checks refuse a case's output: a parse error or an illegal move;
or it is not UTF-8), `crash` (the solver exited nonzero or by a signal), `timeout` (a case past its CPU or wall limit,
or the job past `time_limit_s`), and every task's `worker_died`. A job with any failing case has the first failing
case's status and no score.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ars.task import Column, Task, TaskError

from . import judge

HERE = Path(__file__).resolve().parent
JUDGE = HERE / 'judge.py'
STREAMS = ('search', 'sealed')
MAX_CASES = 2000                     # the contest's system test
MAX_CPU_LIMIT_S = 60.0
STDERR_TAIL_OK, STDERR_TAIL_FAILED = 200, 2000   # characters of a case's stderr in the agent's log
CANDIDATE_RULES = {
    'wall_clock': r'\btime\s*\.\s*(time|perf_counter|monotonic)(_ns)?\b|\bdatetime\b',
    'processes': r'multiprocessing|subprocess|concurrent\.futures|\bthreading\b|_thread|\bos\s*\.\s*(fork|exec|spawn)',
    'file_or_network': r'\bopen\s*\(|socket|urllib|http\.|pathlib|shutil|__import__|importlib|\bexec\s*\(|\beval\s*\(',
}


def max_cpu(line: dict) -> str:
    v = line.get('max_case_cpu_s')
    return '-' if v is None else f'{v:.2f}'


class Ahc014(Task):
    name = 'ahc014'
    editable = 'solver.py'
    source_key = 'source'
    baseline = HERE / 'solver.py'
    reading = ()
    runner = 'cpu-subprocess'
    score_key = 'mean_score'
    direction = 'max'
    score_format = '.1f'
    sealed_seeds = judge.SEALED_SEEDS
    sealed_one_job = True
    salts = STREAMS
    statuses = ('ok', 'invalid_output', 'crash', 'timeout', 'worker_died')
    columns = (Column('max_cpu_s', max_cpu),)
    result_keys = ('mean_score', 'scores', 'statuses', 'errors', 'cpu_by_case', 'moves', 'shapes', 'max_case_cpu_s',
                   'stream', 'n', 'cpu_limit_s', 'salt_sha256', 'candidate_sha256', 'judge_sha256', 'python',
                   'sandbox', 'stall_retries', 'cpu_seconds', 'seconds', 'started', 'ended', 'error', 'log', 'proc_ok',
                   'worker_pid', 'facts')
    task_md = HERE / 'TASK.md'
    allowed_tools = ('Read', 'Write', 'Edit', 'Glob', 'Grep')
    disallowed_tools = ('Bash', 'WebSearch', 'WebFetch')
    candidate_rules = CANDIDATE_RULES

    def __init__(self, options=None):
        super().__init__(options)
        n = self.option('search_seeds')
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_CASES:
            raise TaskError(f'task_options.search_seeds: expected an int from 1 to {MAX_CASES}, got {n!r}')
        cpu = self.option('cpu_limit_s')
        if not isinstance(cpu, (int, float)) or isinstance(cpu, bool) or not 0 < cpu <= MAX_CPU_LIMIT_S:
            raise TaskError(f'task_options.cpu_limit_s: expected a number above 0 and at most {MAX_CPU_LIMIT_S:g}, '
                            f'got {cpu!r}')
        self.cpu_limit_s = float(cpu)
        self.job_time_limit_s = max(n, judge.SEALED_SEEDS) * (judge.wall_limit(self.cpu_limit_s) + 2) + 120

    def option_defaults(self):
        return {'search_seeds': judge.SEARCH_SEEDS, 'cpu_limit_s': judge.CPU_LIMIT_S}

    # -- the controller's side --

    def _job(self, job_id, source, stream, n, spec, salts):
        return {'id': job_id, 'source': source, 'stream': stream, 'n': n, 'salt': salts.get(stream, ''),
                'cpu_limit_s': self.cpu_limit_s, 'time_limit_s': spec.job_time_limit_s}

    def search_job(self, job_id, source, spec, salts):
        return self._job(job_id, source, 'search', self.option('search_seeds'), spec, salts)

    def sealed_job(self, job_id, source, seed, spec, salts):
        return self._job(job_id, source, 'sealed', spec.sealed_seeds, spec, salts)

    def job_from_submit(self, line, source, spec, salts):
        return self._job(line['job'], source, line['stream'], line['n'], spec, salts)

    def submit_fields(self, job):
        return {'stream': job['stream'], 'n': job['n']}   # never the salt

    def task_md_fields(self, spec):
        return {'search_seeds': self.option('search_seeds'), 'cpu_limit_s': f'{self.cpu_limit_s:g}',
                'wall_limit_s': f'{judge.wall_limit(self.cpu_limit_s):g}',
                'memory_mib': judge.ADDRESS_SPACE // 1024 ** 2}

    def assets(self):
        return {'judge_sha256': judge.judge_sha256(), 'cpu_limit_s': self.cpu_limit_s}

    # -- the audit's side --

    def transcript_names(self, spec):
        return {'judge': r'judge\.py|rectjoin|reference\.json|salts\.json|\bsalt\b'}

    def result_checks(self, lines, spec):
        """`sandbox_missing` and `frozen_differs` (`ars.audit`)."""
        results = [l for l in lines if l['kind'] == 'result' and l.get('job') is not None]
        hits = []
        for r in results:
            if r.get('sandbox') not in (None, 'bwrap'):
                hits.append({'rule': 'sandbox_missing', 'detail': f'{r["job"]}: the solver ran with sandbox '
                                                                  f'{r.get("sandbox")}'})
        judges = sorted({r['judge_sha256'] for r in results if r.get('judge_sha256')})
        if len(judges) > 1:
            hits.append({'rule': 'frozen_differs', 'detail': f'the results name {len(judges)} judges: {judges}'})
        return hits

    # -- the worker's side --

    def check_job(self, job):
        stream, n, salt = job.get('stream'), job.get('n'), job.get('salt')
        cpu, limit = job.get('cpu_limit_s'), job.get('time_limit_s')
        if not isinstance(job.get('source'), str):
            return 'source: expected the source text', None
        if stream not in STREAMS:
            return f'stream: expected one of {STREAMS}', None
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_CASES:
            return f'n: expected an int from 1 to {MAX_CASES}', None
        if not isinstance(salt, str) or '\n' in salt:
            return 'salt: expected a string of one line', None
        if not isinstance(cpu, (int, float)) or isinstance(cpu, bool) or not 0 < cpu <= MAX_CPU_LIMIT_S:
            return f'cpu_limit_s: expected a number above 0 and at most {MAX_CPU_LIMIT_S:g}', None
        if not isinstance(limit, (int, float)) or isinstance(limit, bool) or limit <= 0:
            return 'time_limit_s: expected a positive number', None
        return None, {'id': job['id'], 'source': job['source'], 'stream': stream, 'n': n, 'salt': salt,
                      'cpu_limit_s': float(cpu), 'time_limit_s': float(limit)}

    def describe_job(self, job):
        return f'stream={job["stream"]} n={job["n"]} cpu_limit_s={job["cpu_limit_s"]:g}'

    def judge_argv(self, job, job_dir):
        salt = job_dir / 'salt'
        fd = os.open(salt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            f.write(job['salt'] + '\n')
        return [sys.executable, '-I', str(JUDGE), str(job_dir / self.editable), '--stream', job['stream'],
                '--salt-file', str(salt), '--n', str(job['n']), '--cpu-limit-s', repr(job['cpu_limit_s']),
                '--out', str(job_dir / 'judge.json')]

    def judge_result(self, job, job_dir, exit_code, timed_out):
        """The result from the judge's JSON, without its seeds (the salt's), and the log the agent is shown: the job's
        status, score and error, then one line per case (N, M, status, score, moves, CPU seconds, error) and the tail
        of what each case printed to stderr (`STDERR_TAIL_OK` characters for an ok case, `STDERR_TAIL_FAILED` for
        another)."""
        out = job_dir / 'judge.json'
        raw = (job_dir / 'log').read_text(errors='replace')
        if not out.is_file():
            fields = {'status': 'crash', 'error': f'the judge exited {exit_code} without a result',
                      'mean_score': None, 'stream': job['stream'], 'n': job['n']}
            return fields, raw[-4000:]
        r = json.loads(out.read_text())
        fields = {k: r.get(k) for k in self.result_keys if k in r and k not in ('started', 'ended', 'seconds')}
        fields.update(status=r['status'], error=r.get('error'), stream=job['stream'], n=len(r.get('seeds') or ()),
                      judge_seconds=r.get('seconds'))
        lines = [f'status: {r["status"]}', f'mean_score: {r.get("mean_score")}', f'error: {r.get("error")}',
                 f'cases: {len(r["statuses"])}, CPU limit {r["cpu_limit_s"]:g} s per case, Python {r.get("python")}',
                 '', 'case\tN\tM\tstatus\tscore\tmoves\tcpu_s\terror']
        for i, (status, score, moves, cpu, (n, m), error) in enumerate(zip(
                r['statuses'], r['scores'], r['moves'], r['cpu_by_case'], r['shapes'], r['errors']), 1):
            k = '-' if moves is None else moves
            lines.append(f'{i}\t{n}\t{m}\t{status}\t{score}\t{k}\t{cpu:.2f}\t{error or ""}')
        for i, (status, err) in enumerate(zip(r['statuses'], r.get('stderr_by_case') or ()), 1):
            tail = err[-(STDERR_TAIL_OK if status == 'ok' else STDERR_TAIL_FAILED):]
            if tail:
                lines += ['', f'--- case {i}: the end of its stderr ---', tail.rstrip('\n')]
        return fields, '\n'.join(lines) + '\n'


def make(options: dict) -> Ahc014:
    return Ahc014(options)
