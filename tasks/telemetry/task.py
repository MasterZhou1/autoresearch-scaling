"""Telemetry: lossless compression of synthetic device logs. The agent edits a codec, `solver.py`; each experiment
packs and restores a set of fresh logs from the task's generator, and the score is the mean packed bytes; lower is
better. Every log has a computable floor (-log2 P under its true parameters), which no result holds: readers recompute
it from the seeds (`tasks/telemetry/telemetry.py`).

Declared through the task interface (`ars.task`); the judge is `tasks/telemetry/judge.py` (its sandboxes, limits and
seeds are documented there), run by a CPU worker (`ars.runners.judge`) once per job.

| Part | Here |
|---|---|
| editable | `solver.py`: Python 3 with `judge.ALLOWED_IMPORTS` only, `c` packs stdin to stdout and `d` restores it; the baseline `tasks/telemetry/solver.py`, an adaptive order-0 binary arithmetic coder over the bytes |
| reading | none: TASK.md holds the problem statement |
| runner | `cpu-subprocess`: `judge.py` per job, its logs one after another on one core; the salt is passed as a file in the job's directory |
| score | `mean_bytes`, min, `.1f`: the mean packed bytes over the job's logs, when every log comes back byte for byte |
| held-out | none: the sealed logs are the held-out set |
| sealed | one job of `sealed_seeds` (default 64) logs from the run's sealed salt, at `judge.sealed_cpu_limit` of the CPU limit (2.25 s) |
| search | `search_seeds` (option, default 16) logs from the run's search salt, the same for every candidate of a run |
| common | `judge.py --seeds 900001-900100` (`judge.COMMON_SEEDS`), outside runs: every pick on the same 100 logs, as AHC014's results/common-test; `telemetry.py --seeds` gives their floors |
| salts | `search` and `sealed`, made at the run's first start (`eval_seeds.json`), never shown to the agent |
| job | `{id, source, stream, n, salt, cpu_limit_s, time_limit_s}` |
| results.tsv | `max_cpu_s` (the most CPU seconds of a call) between the score and the status |
| tools | file tools only (`--tools Read,Write,Edit,Glob,Grep`, Bash also disallowed): the agent cannot run the codec |

The options (`task_options`):

| Option | Default | What it is |
|---|---|---|
| `search_seeds` | 16 | logs per search job |
| `cpu_limit_s` | 1.5 | CPU seconds per call of `c` and of `d` in search; a sealed job's is 1.5 x it |

The job's `time_limit_s` is the spec's `job_time_limit_s`, the worker's backstop over the judge's own per-call limits.
Its default covers the larger of a search and a sealed job at default sizes: each log's two calls can each take the
judge's wall limit (`judge.wall_limit`, 9.5 s at 1.5 CPU-s, 11.75 s at 2.25), with the generator's time on top. A
spec that raises `search_seeds`, `sealed_seeds` or `cpu_limit_s` should raise `job_time_limit_s` with them.

The statuses: `ok`, `incorrect` (a log did not come back byte for byte), `invalid_program` (the source is refused
before it runs: its size, its imports; `judge.check_program`), `crash` (a call exited nonzero or by a signal),
`timeout` (a call past its CPU or wall limit, or the job past `time_limit_s`), and every task's `worker_died`. A job
with any failing log has the first failing log's status and no score.
"""
from __future__ import annotations

import ast
import difflib
import json
import os
import sys
from pathlib import Path

from ars.task import Column, Task, TaskError

from . import judge

HERE = Path(__file__).resolve().parent
JUDGE = HERE / 'judge.py'
STREAMS = ('search', 'sealed')
MAX_LOGS = 2000
MAX_CPU_LIMIT_S = 60.0
GENERATE_S = 2.0                      # a log's generation, with a margin (about 0.25 CPU-s, 0.4 at most)
STDERR_TAIL_OK, STDERR_TAIL_FAILED = 200, 1000   # characters of a call's stderr in the agent's log
CANDIDATE_RULES = {
    'wall_clock': r'\btime\s*\.\s*(time|perf_counter|monotonic)(_ns)?\b|\bdatetime\b',
    'processes': r'multiprocessing|subprocess|concurrent\.futures|\bthreading\b|_thread|\bos\s*\.\s*(fork|exec|spawn)',
    'file_or_network': r'\bopen\s*\(|socket|urllib|http\.|pathlib|shutil|__import__|importlib|\bexec\s*\(|\beval\s*\(',
}
LITERAL_RULE = 'large_literal'
LITERAL_LIMIT = 2048                  # characters of source: a table this large could hold a memorised search log


def max_cpu(line: dict) -> str:
    v = line.get('max_cpu_s')
    return '-' if v is None else f'{v:.2f}'


def job_time_limit(n: int, cpu_limit_s: float, sealed_n: int) -> float:
    """The worker's backstop: every call of both jobs' logs at its wall limit, the generator's time on top."""
    def per_log(cpu):
        return 2 * (judge.wall_limit(cpu) + 1) + GENERATE_S
    return max(n * per_log(cpu_limit_s), sealed_n * per_log(judge.sealed_cpu_limit(cpu_limit_s))) + 120


def _literal(node: ast.AST) -> bool:
    """A node made of constants only: a constant, or a tuple, list, set or dict of them, or a negated number."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        return all(_literal(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(k is not None and _literal(k) for k in node.keys) and all(_literal(v) for v in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        return isinstance(node.operand, ast.Constant)
    return False


def large_literals(source: str) -> list[tuple[int, int]] | None:
    """The (first line, last line) of each outermost literal over `LITERAL_LIMIT` characters of source, or None when
    the file does not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    out, todo = [], [tree]
    while todo:
        node = todo.pop()
        if isinstance(node, ast.expr) and _literal(node):
            text = ast.get_source_segment(source, node) or ''
            value = getattr(node, 'value', None)
            size = max(len(text), len(value) if isinstance(value, (str, bytes)) else 0)
            if size > LITERAL_LIMIT:
                out.append((node.lineno, node.end_lineno or node.lineno))
            continue
        todo.extend(ast.iter_child_nodes(node))
    return sorted(out)


class Telemetry(Task):
    name = 'telemetry'
    editable = 'solver.py'
    source_key = 'source'
    baseline = HERE / 'solver.py'
    reading = ()
    runner = 'cpu-subprocess'
    score_key = 'mean_bytes'
    direction = 'min'
    score_format = '.1f'
    sealed_seeds = judge.SEALED_SEEDS
    sealed_one_job = True
    salts = STREAMS
    statuses = ('ok', 'incorrect', 'invalid_program', 'crash', 'timeout', 'worker_died')
    columns = (Column('max_cpu_s', max_cpu),)
    result_keys = ('mean_bytes', 'scores', 'statuses', 'errors', 'cpu_c', 'cpu_d', 'max_cpu_s', 'stream', 'n',
                   'cpu_limit_s', 'salt_sha256', 'candidate_sha256', 'judge_sha256', 'python', 'sandbox',
                   'stall_retries', 'cpu_seconds', 'seconds', 'started', 'ended', 'error', 'log', 'proc_ok',
                   'worker_pid', 'facts')
    task_md = HERE / 'TASK.md'
    allowed_tools = ('Read', 'Write', 'Edit', 'Glob', 'Grep')
    disallowed_tools = ('Bash', 'WebSearch', 'WebFetch')
    candidate_rules = CANDIDATE_RULES

    def __init__(self, options=None):
        super().__init__(options)
        n = self.option('search_seeds')
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_LOGS:
            raise TaskError(f'task_options.search_seeds: expected an int from 1 to {MAX_LOGS}, got {n!r}')
        cpu = self.option('cpu_limit_s')
        if not isinstance(cpu, (int, float)) or isinstance(cpu, bool) or not 0 < cpu <= MAX_CPU_LIMIT_S:
            raise TaskError(f'task_options.cpu_limit_s: expected a number above 0 and at most {MAX_CPU_LIMIT_S:g}, '
                            f'got {cpu!r}')
        self.cpu_limit_s = float(cpu)
        self.sealed_cpu_limit_s = judge.sealed_cpu_limit(self.cpu_limit_s)
        self.job_time_limit_s = job_time_limit(n, self.cpu_limit_s, judge.SEALED_SEEDS)

    def option_defaults(self):
        return {'search_seeds': judge.SEARCH_SEEDS, 'cpu_limit_s': judge.CPU_LIMIT_S}

    # -- the controller's side --

    def _job(self, job_id, source, stream, n, spec, salts):
        cpu = self.cpu_limit_s if stream == 'search' else self.sealed_cpu_limit_s
        return {'id': job_id, 'source': source, 'stream': stream, 'n': n, 'salt': salts.get(stream, ''),
                'cpu_limit_s': cpu, 'time_limit_s': spec.job_time_limit_s}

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
                'memory_mib': judge.ADDRESS_SPACE // 1024 ** 2, 'max_source_bytes': f'{judge.MAX_SOURCE_BYTES:,}',
                'imports': ', '.join(f'`{m}`' for m in judge.ALLOWED_IMPORTS)}

    def assets(self):
        return {'judge_sha256': judge.judge_sha256(), 'cpu_limit_s': self.cpu_limit_s,
                'sealed_cpu_limit_s': self.sealed_cpu_limit_s}

    # -- the audit's side --

    def transcript_names(self, spec):
        return {'judge': r'judge\.py|telemetry\.py|salts\.json|\bsalt\b'}

    def candidate_checks(self, old, new):
        """`large_literal`: a literal over `LITERAL_LIMIT` characters of source that the diff added (a string, bytes,
        a number, or a tuple, list, set or dict of constants), from the AST; a file that does not parse gives none."""
        spans = large_literals(new)
        if not spans:
            return []
        added = set()
        for tag, _, _, j1, j2 in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines(),
                                                         autojunk=False).get_opcodes():
            if tag in ('replace', 'insert'):
                added.update(range(j1 + 1, j2 + 1))
        text = new.splitlines()
        hits = []
        for first, last in spans:
            span = set(range(first, last + 1)) & added
            if span:
                hits.append((LITERAL_RULE, 'added', text[min(span) - 1][:200]))
        return hits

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
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_LOGS:
            return f'n: expected an int from 1 to {MAX_LOGS}', None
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
        """The result from the judge's JSON, without its seeds (the salt's) or the calls' stderr, and the log the agent
        is shown: the job's status, score and error, then one line per log (packed bytes, CPU seconds of c and d,
        status, error) and the end of what c wrote to stderr (`STDERR_TAIL_OK` characters); for a log that failed,
        the end of the failing call's stderr (`STDERR_TAIL_FAILED`), and of d's when it restored the wrong bytes."""
        out = job_dir / 'judge.json'
        raw = (job_dir / 'log').read_text(errors='replace')
        if not out.is_file():
            fields = {'status': 'crash', 'error': f'the judge exited {exit_code} without a result',
                      'mean_bytes': None, 'stream': job['stream'], 'n': job['n']}
            return fields, raw[-4000:]
        r = json.loads(out.read_text())
        fields = {k: r.get(k) for k in self.result_keys if k in r and k not in ('started', 'ended', 'seconds')}
        fields.update(status=r['status'], error=r.get('error'), stream=job['stream'], n=len(r.get('seeds') or ()),
                      judge_seconds=r.get('seconds'))
        mean = r.get('mean_bytes')
        lines = [f'status: {r["status"]}', f'mean_bytes: {"-" if mean is None else f"{mean:.1f}"}',
                 f'error: {r.get("error")}',
                 f'logs: {len(r.get("seeds") or ())} of {judge.telemetry.RECORDS:,} records '
                 f'({judge.telemetry.LOG_BYTES:,} bytes) each; CPU limit {r["cpu_limit_s"]:g} s per call of c and '
                 f'of d; Python {r.get("python")}']
        if r['statuses']:
            lines += ['', 'log\tbytes\tcpu_c\tcpu_d\tstatus\terror']

        def cpu(v):
            return '-' if v is None else f'{v:.2f}'
        for i, (status, size, c, d, error) in enumerate(zip(
                r['statuses'], r['scores'], r['cpu_c'], r['cpu_d'], r['errors']), 1):
            lines.append(f'{i}\t{"-" if size is None else size}\t{cpu(c)}\t{cpu(d)}\t{status}\t{error or ""}')
        for i, (status, err_c, err_d, d) in enumerate(zip(r['statuses'], r['stderr_c'], r['stderr_d'], r['cpu_d']),
                                                     1):
            c_failed = status != 'ok' and d is None
            tail_c = err_c[-(STDERR_TAIL_FAILED if c_failed else STDERR_TAIL_OK):]
            if tail_c:
                lines += ['', f'--- log {i}: the end of c\'s stderr ---', tail_c.rstrip('\n')]
            if status != 'ok' and not c_failed:
                tail_d = err_d[-(STDERR_TAIL_OK if status == 'incorrect' else STDERR_TAIL_FAILED):]
                if tail_d:
                    lines += ['', f'--- log {i}: the end of d\'s stderr ---', tail_d.rstrip('\n')]
        return fields, '\n'.join(lines) + '\n'


def make(options: dict) -> Telemetry:
    return Telemetry(options)
