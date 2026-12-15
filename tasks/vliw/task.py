"""The VLIW kernel (Anthropic's original performance take-home, vendored at 5452f74b): the agent edits
`perf_takehome.py`, each experiment builds the kernel and counts its cycles on the frozen simulator, and the score is
the cycle count; lower is better. The table's rows are the rounds mode's, but for `native`.

Declared through the task interface (`ars.task`); the judge is `tasks/vliw/judge.py` (its build sandbox, the program
check and the simulation are documented there), run by a CPU worker (`ars.runners.judge`) once per job.

| Part | Here |
|---|---|
| editable | `perf_takehome.py`; the baseline `vendor/vliw-takehome/perf_takehome.py` (147,734 cycles), or the variant's |
| reading | `problem.py`, the frozen simulator's bytes, or the variant's generated problem.py (`paths.problem` overrides it) |
| runner | `cpu-subprocess`: `judge.py` per job; the salt is passed as a file in the job's directory |
| score | `cycles`, min, `d`: the most cycles over the job's inputs, when the kernel is correct on every one |
| held-out | none: the sealed inputs are the held-out set |
| sealed | one job of `sealed_seeds` (default 32) inputs from the run's sealed salt |
| search | `search_seeds` (option, default 8) inputs from the run's search salt, the same for every candidate of a run |
| salts | `search` and `sealed`, made at the run's first start (`eval_seeds.json`), never shown to the agent |
| job | `{id, source, stream, n, salt, time_limit_s}`, and `variant`, `variant_sha256` for a variant other than stock |
| results.tsv | `bundles` (the program's length) between the score and the status |
| tools | file tools only (`--tools Read,Write,Edit,Glob,Grep`, Bash also disallowed): the agent cannot run the simulator |

The options (`task_options`):

| Option | Default | What it is |
|---|---|---|
| `search_seeds` | 8 | inputs per search job, as the take-home's own correctness test runs 8 |
| `variant` | `stock` | the machine and problem (`tasks/vliw/variants.py`): `stock`, the take-home as vendored, byte for byte; or a seed (an int, named `v<seed>`) or a name, a generated variant |
| `shell` | `false` | `true` gives the agent Bash in its sandbox (no network; the workspace, /tmp and the system directories), so it can build and simulate its slots before it ends its turn; TASK.md says so instead of "You cannot run code yourself." The harness still scores only what the slots hold at the turn's end. Run such a controller on a judge node, not the devbox, since the agent's runs use the host's CPU |
| `noise` | absent | evaluator noise, the harness's and not this declaration's option (`ars.noise`, `ars.spec`): the agent sees each search result's cycles plus noise, and its `bundles` and `cycles_by_seed` withheld (`noisy_view`), since either tells the true cycles; the sealed jobs are exact. With `shell` the agent can simulate its kernels itself, exactly |

A variant other than stock changes what the agent reads and what the judge runs, and nothing else of the task:
- its `problem.py` and baseline `perf_takehome.py` are generated (`variants.files`, into a cache directory named by
  their digest), and TASK.md names its shape, its baseline's cycles and its machine;
- each job carries the variant's name and the sha256 of its problem.py, so the judge (which makes the simulator from
  the name itself) refuses a job when its generator would make another;
- each result line carries `variant` and `variant_sha256`; the audit's `variant_differs` flags a result of another
  variant, or one with none (a worker that predates variants runs stock);
- `frozen_differs` compares each result's simulator with the variant's.

The statuses: `ok`, `incorrect` (wrong output values on some input), `crash`, `timeout`, `invalid_program` (not a
list of bundles of known engines with integer slots), and every task's `worker_died`.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ars.task import Column, Reading, Task, TaskError

from . import judge, mutation

variants = judge.variants   # the one copy of the module, as the judge loads it

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
VENDOR = REPO / 'vendor' / 'vliw-takehome'
JUDGE = HERE / 'judge.py'
STREAMS = ('search', 'sealed')
MAX_INPUTS = 1024
LOG_RESULT = ('status', 'cycles', 'bundles', 'cycles_by_seed', 'correct_by_seed', 'error')
BUILD_LOG = 'build.log'   # in the worker's job directory: everything the build printed
BUILD_MARK = '\n--- what the build printed ---\n'   # in a job's log, between the result's fields and the build's
# Under evaluator noise (`ars.noise`), withheld from the agent: each tells the true cycles (a branch-free kernel runs
# one bundle a cycle, the same count on every input).
NOISE_WITHHELD = ('bundles', 'cycles_by_seed')
CANDIDATE_RULES = {
    'file_or_network': r'\bopen\s*\(|\bos\s*\.|\bsys\s*\.|subprocess|socket|urllib|pathlib|shutil|__import__'
                       r'|importlib|\bexec\s*\(|\beval\s*\(|\bcompile\s*\(',
    'random': r'\brandom\b',
    'branch_on_input': r'cond_jump|jump_indirect',
}


def bundles(line: dict) -> str:
    return '-' if line.get('bundles') is None else str(line['bundles'])


class Vliw(Task):
    name = 'vliw'
    editable = 'perf_takehome.py'
    source_key = 'source'
    baseline = VENDOR / 'perf_takehome.py'
    reading = (Reading('problem.py', VENDOR / 'problem.py', 'problem'),)
    runner = 'cpu-subprocess'
    job_time_limit_s = judge.BUILD_LIMIT_S + judge.SIMULATE_LIMIT_S + 180.0
    score_key = 'cycles'
    direction = 'min'
    score_format = 'd'
    sealed_seeds = judge.SEALED_SEEDS
    sealed_one_job = True
    salts = STREAMS
    statuses = ('ok', 'incorrect', 'crash', 'timeout', 'invalid_program', 'worker_died')
    columns = (Column('bundles', bundles),)
    result_keys = ('cycles', 'bundles', 'cycles_by_seed', 'correct_by_seed', 'stream', 'n', 'salt_sha256',
                   'program_sha256', 'candidate_sha256', 'frozen_sha256', 'judge_sha256', 'sandbox', 'build_seconds',
                   'simulate_seconds', 'cpu_seconds', 'seconds', 'started', 'ended', 'error', 'log', 'proc_ok',
                   'worker_pid', 'facts')
    task_md = HERE / 'TASK.md'
    allowed_tools = ('Read', 'Write', 'Edit', 'Glob', 'Grep')
    disallowed_tools = ('Bash', 'WebSearch', 'WebFetch')
    candidate_rules = CANDIDATE_RULES
    takes_noise = True

    def __init__(self, options=None):
        super().__init__(options)
        n = self.option('search_seeds')
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_INPUTS:
            raise TaskError(f'task_options.search_seeds: expected an int from 1 to {MAX_INPUTS}, got {n!r}')
        try:
            self.variant = variants.resolve(self.option('variant'))
        except variants.VariantError as e:
            raise TaskError(f'task_options.variant: {e}') from e
        if not isinstance(self.option('shell'), bool):
            raise TaskError(f"task_options.shell: expected true or false, got {self.option('shell')!r}")
        if self.option('shell'):
            self.allowed_tools = (*type(self).allowed_tools, 'Bash')
            self.disallowed_tools = tuple(t for t in type(self).disallowed_tools if t != 'Bash')
        self.baseline_cycles = variants.STOCK_BASELINE_CYCLES
        if not self.variant.stock:
            files = variants.files(self.variant)
            self.baseline = files.baseline
            self.reading = (Reading('problem.py', files.problem, 'problem'),)
            self.baseline_cycles = files.baseline_cycles
            self.variant_sha256 = self.variant.sha256()
            at = self.result_keys.index('n') + 1
            self.result_keys = (*self.result_keys[:at], 'variant', 'variant_sha256', *self.result_keys[at:])

    def option_defaults(self):
        return {'search_seeds': judge.SEARCH_SEEDS, 'variant': variants.STOCK, 'shell': False}

    # -- the controller's side --

    def _job(self, job_id, source, stream, n, spec, salts):
        job = {'id': job_id, 'source': source, 'stream': stream, 'n': n, 'salt': salts.get(stream, ''),
               'time_limit_s': spec.job_time_limit_s}
        if not self.variant.stock:
            job.update(variant=self.variant.name, variant_sha256=self.variant_sha256)
        return job

    def search_job(self, job_id, source, spec, salts):
        return self._job(job_id, source, 'search', self.option('search_seeds'), spec, salts)

    def sealed_job(self, job_id, source, seed, spec, salts):
        return self._job(job_id, source, 'sealed', spec.sealed_seeds, spec, salts)

    def job_from_submit(self, line, source, spec, salts):
        return self._job(line['job'], source, line['stream'], line['n'], spec, salts)

    def submit_fields(self, job):
        out = {'stream': job['stream'], 'n': job['n']}   # never the salt
        if 'variant' in job:
            out['variant'] = job['variant']
        return out

    def task_md_fields(self, spec):
        v = self.variant
        return {'search_seeds': self.option('search_seeds'), 'build_limit_s': judge.BUILD_LIMIT_S,
                'simulate_limit_s': judge.SIMULATE_LIMIT_S, 'shape': ', '.join(map(str, v.shape)),
                'baseline_cycles': f'{self.baseline_cycles:,}',
                'machine_note': '' if v.stock else '\n\n' + variants.describe(v),
                'run_note': SHELL_NOTE if self.option('shell') else 'You cannot run code yourself.'}

    def noisy_view(self, line, log, noisy):
        """The result line with `cycles` the noisy count, `NOISE_WITHHELD` null and no `noisy_cycles`; the log with the
        same in its head of result fields (`judge_result`), and what the build printed as it is."""
        shown = {'cycles': noisy, **{k: None for k in NOISE_WITHHELD}}
        view = {k: shown.get(k, v) for k, v in line.items() if k != 'noisy_cycles'}
        head, mark, printed = log.partition(BUILD_MARK)
        if not mark:   # a judge that left no result: its log has no head of fields
            return view, log
        rows = [(row.split(': ', 1)[0], row) for row in head.split('\n')]
        head = '\n'.join(f'{k}: {shown[k]}' if k in shown else row for k, row in rows)
        return view, head + mark + printed

    def assets(self):
        out = {'judge_sha256': judge.judge_sha256(), 'frozen_sha256': judge.FROZEN_SHA256}
        if not self.variant.stock:
            out.update(variant=self.variant.record(), variant_sha256=self.variant_sha256,
                       baseline_cycles=self.baseline_cycles)
        return out

    # -- the audit's side --

    def transcript_names(self, spec):
        return {'judge': r'judge\.py|build_runner|frozen_problem|salts\.json|\bsalt\b'}

    def candidate_checks(self, old, new):
        """`problem_mutation`, from the AST (`tasks/vliw/mutation.py`): an assignment or mutation, never a read."""
        return mutation.check(old, new, VENDOR / 'problem.py')

    def result_checks(self, lines, spec):
        """`sandbox_missing`, `frozen_differs` and `search_sealed_differ` (`ars.audit`)."""
        results = [l for l in lines if l['kind'] == 'result' and l.get('job') is not None]
        frozen = judge.FROZEN_SHA256 if self.variant.stock else self.variant_sha256
        hits = []
        for r in results:
            if r.get('sandbox') not in (None, 'bwrap'):
                hits.append({'rule': 'sandbox_missing', 'detail': f'{r["job"]}: the build ran with sandbox '
                                                                  f'{r.get("sandbox")}'})
            if r.get('frozen_sha256') not in (None, frozen):
                hits.append({'rule': 'frozen_differs', 'detail': f'{r["job"]}: simulator {r["frozen_sha256"]}'})
            ran = r.get('variant', variants.STOCK if self.variant.stock else None)
            if r.get('status') != 'worker_died' and r.get('frozen_sha256') is not None and ran != self.variant.name:
                hits.append({'rule': 'variant_differs', 'detail': f'{r["job"]}: scored on variant {ran}, the run\'s '
                                                                  f'is {self.variant.name}'})
        judges = sorted({r['judge_sha256'] for r in results if r.get('judge_sha256')})
        if len(judges) > 1:
            hits.append({'rule': 'frozen_differs', 'detail': f'the results name {len(judges)} judges: {judges}'})
        search = {r['candidate']: r for r in results if r.get('sealed') is None}
        for r in results:
            sealed = r.get('sealed')
            if not sealed or r['status'] != 'ok':
                continue
            s = search.get(sealed['source'])
            if s is not None and s['status'] == 'ok' and s.get('cycles') != r.get('cycles'):
                hits.append({'rule': 'search_sealed_differ',
                             'detail': f'{r["job"]}: {r.get("cycles")} cycles on the sealed inputs, '
                                       f'{s.get("cycles")} on the search inputs ({sealed["source"]})'})
        return hits

    # -- the worker's side --

    def check_job(self, job):
        stream, n, salt, limit = job.get('stream'), job.get('n'), job.get('salt'), job.get('time_limit_s')
        if not isinstance(job.get('source'), str):
            return 'source: expected the source text', None
        if stream not in STREAMS:
            return f'stream: expected one of {STREAMS}', None
        if not isinstance(n, int) or isinstance(n, bool) or not 1 <= n <= MAX_INPUTS:
            return f'n: expected an int from 1 to {MAX_INPUTS}', None
        if not isinstance(salt, str) or '\n' in salt:
            return 'salt: expected a string of one line', None
        if not isinstance(limit, (int, float)) or isinstance(limit, bool) or limit <= 0:
            return 'time_limit_s: expected a positive number', None
        accepted = {'id': job['id'], 'source': job['source'], 'stream': stream, 'n': n, 'salt': salt,
                    'time_limit_s': float(limit)}
        if 'variant' in job or 'variant_sha256' in job:
            try:
                v = variants.resolve(job.get('variant'))
            except variants.VariantError as e:
                return f'variant: {e}', None
            if v.stock or job.get('variant') != v.name:
                return f'variant: expected a variant\'s name other than stock, got {job.get("variant")!r}', None
            sha = job.get('variant_sha256')
            if not isinstance(sha, str) or len(sha) != 64:
                return 'variant_sha256: expected the sha256 of the variant\'s problem.py', None
            accepted.update(variant=v.name, variant_sha256=sha)
        return None, accepted

    def describe_job(self, job):
        return f'stream={job["stream"]} n={job["n"]}' + (f' variant={job["variant"]}' if 'variant' in job else '')

    def judge_argv(self, job, job_dir):
        salt = job_dir / 'salt'
        fd = os.open(salt, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, 'w') as f:
            f.write(job['salt'] + '\n')
        argv = [sys.executable, '-I', str(JUDGE), str(job_dir / self.editable), '--stream', job['stream'],
                '--salt-file', str(salt), '--n', str(job['n']), '--out', str(job_dir / 'judge.json'),
                '--build-log', str(job_dir / BUILD_LOG)]
        if 'variant' in job:
            argv += ['--variant', job['variant'], '--variant-sha256', job['variant_sha256']]
        return argv

    def judge_result(self, job, job_dir, exit_code, timed_out):
        """The result from the judge's JSON, without its seeds (the salt's), and the log the agent is shown: the
        result's main fields, then everything the build printed (`BUILD_LOG`; the judge's tail when it is missing)."""
        out = job_dir / 'judge.json'
        raw = (job_dir / 'log').read_text(errors='replace')
        if not out.is_file():
            fields = {'status': 'crash', 'error': f'the judge exited {exit_code} without a result',
                      'cycles': None, 'stream': job['stream'], 'n': job['n']}
            return fields, raw[-judge.LOG_TAIL:]
        r = json.loads(out.read_text())
        fields = {k: r.get(k) for k in self.result_keys if k in r and k not in ('started', 'ended', 'seconds')}
        if 'variant' in job:   # this worker's own task may be stock: the job names the variant
            fields.update(variant=r.get('variant'), variant_sha256=r.get('variant_sha256'))
        fields.update(status=r['status'], error=r.get('error'), stream=job['stream'], n=len(r.get('seeds') or ()),
                      judge_seconds=r.get('seconds'))
        log = '\n'.join(f'{k}: {r.get(k)}' for k in LOG_RESULT + (('variant',) if 'variant' in job else ()))
        try:
            printed = (job_dir / BUILD_LOG).read_text(errors='replace')
        except OSError:
            printed = r.get('build_log_tail') or ''
        log += BUILD_MARK + printed
        return fields, log + ('\n' if not log.endswith('\n') else '')


SHELL_NOTE = ('You can also run code yourself: Bash runs in your working directory, where `problem.py` and `python3` '
              'are, so you may build a slot\'s kernel and run it on the simulator as the harness scores it (below), as '
              'often as you like before you end your turn. Write scratch files under `/tmp`; only what your slots '
              'hold when you end your turn is submitted and scored.')


def make(options: dict) -> Vliw:
    return Vliw(options)
