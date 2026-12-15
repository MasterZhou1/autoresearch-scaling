"""The telemetry task's frozen judge: packs and restores each log of a job with a candidate codec, each call in a
sandbox of its own, and scores the packed bytes.

A candidate is a `solver.py`, Python 3 with a few standard modules, run twice per log: `solver.py c` reads the log on
stdin and writes a packed form to stdout; `solver.py d` reads that packed form and must write the log back byte for
byte. The logs come from the task's generator (`tasks/telemetry/telemetry.py`). The job's score is the mean packed
bytes over its logs; lower is better.

`python3 -I tasks/telemetry/judge.py SOLVER.py [--stream search|sealed] [--salt S | --salt-file F] [--n N]
[--seeds LIST] [--cpu-limit-s S] [--out RESULT.json]`. The harness's CPU runner passes the salt as a file
(`--salt-file`, 0600 in the worker's job directory), so it is never on a command line another process can read.
`--seeds 900001-900100` (or `1,5,9`) names the generator's seeds directly instead of a stream, for checks outside a
run: `COMMON_SEEDS` is the common set every pick is compared on, as AHC014's (results/common-test).

Before any log, the candidate's source is checked (`check_program`); a source that fails is `invalid_program` and
no log runs:

| Check | Refused |
|---|---|
| size | over `MAX_SOURCE_BYTES` |
| text | not UTF-8, or not Python 3 (a syntax error) |
| imports | any module but `ALLOWED_IMPORTS` (and their submodules); a relative import |
| dynamic imports | the names `BANNED_NAMES` (`__import__`, `exec`, `eval`, `compile`, ...) and the attributes `BANNED_ATTRS` (`sys.modules`, `__subclasses__`, ...) anywhere in the tree |

The check is static: it closes the one-token ways round the import list, not every one (a string built at run time
can still reach `sys.modules` through `getattr`). The audit's `candidate_rules` flag the rest for a reader.

One log, in three processes, so the candidate's code never shares a process with the generator, and the decoder
never sees the log:

| Step | Where | What it does |
|---|---|---|
| generate | the judge | the log of the case's seed; its floor is discarded here, never written |
| pack | a bwrap sandbox: system directories read-only, the solver read-only, a private /tmp, no network, a pid namespace of its own with the solver as its pid 1, no /proc, rlimits | `python3 -s -B /job/solver.py c`, the log on stdin, stdout and stderr to files outside the sandbox; the environment holds `PYTHONHASHSEED=0`, `PATH`, `LANG` and `HOME` only |
| restore | a second, fresh sandbox, the same, with its own private /tmp | `python3 -s -B /job/solver.py d`, the packed bytes on stdin; the log's file is deleted before it starts |
| compare | the judge | the restored bytes against the log |

The limits of one call (each of `c` and `d`):

| Limit | Value | Past it |
|---|---|---|
| CPU time | `--cpu-limit-s`: `CPU_LIMIT_S` (1.5 s) in search, `sealed_cpu_limit` of it (2.25 s) in sealed and for `--seeds`, measured from the solver's rusage, Python's start and children it waited for included | `timeout`, whatever it wrote |
| wall time | `wall_limit(cpu)`: 3 x the CPU limit + 5 s, for a solver that sleeps or waits | `timeout`; with under `STALL_CPU_S` CPU seconds used the solver never ran, and the call is run again, up to `STALL_RETRIES` times (`stall_retries`) |
| memory | `ADDRESS_SPACE`, 1024 MiB (AHC014's), as address space | the solver's MemoryError: `crash` |
| output | `MAX_OUTPUT_BYTES` each for stdout and stderr | `crash` |

A log's status: `ok`; `timeout`; `crash` (a nonzero exit or a signal, of either call); `incorrect` (`d` exited 0 but
its bytes are not the log's). The job is `ok` when every log is, and its `mean_bytes` is the mean of the packed sizes;
otherwise its status is the first failing log's and it has no score; `invalid_program` runs no log.

Determinism. Nothing but the input reaches a call: no seed, no clock, no file. A codec's bytes depend only on its
source and the log, so its score has no noise: the same candidate gives the same bytes on every run and machine.

The seeds:

| Stream | Logs | Use |
|---|---|---|
| `search` | `SEARCH_SEEDS`, the same for every candidate of a run | the score the agent is shown |
| `sealed` | `SEALED_SEEDS` | the sealed re-evaluation: new logs no search used |
| `--seeds` | `COMMON_SEEDS` for the common set | picks compared across runs, paired by log |

A log's generator seed is the first 8 bytes of sha256(`<stream>:<salt>:<i>`), as AHC014's. Both salts are the
controller's and never reach the sandbox, a workspace or the agent's log, so no candidate can know its inputs.

The result (JSON):

| Field | What it is |
|---|---|
| `status`, `error` | the job's status, and why it is not `ok` |
| `mean_bytes` | the mean packed bytes when `ok`; else null. The score |
| `scores`, `statuses`, `errors`, `cpu_c`, `cpu_d`, `stderr_c`, `stderr_d` | per log, in order: its packed bytes, the score's terms (null when `c` failed), status, error (its first `ERROR_CHARS` characters), the CPU seconds of `c` and of `d` (null when it did not run), and the last 4,000 characters each wrote to stderr |
| `max_cpu_s` | the most CPU seconds of a call |
| `seeds`, `stream`, `salt_sha256` | the generator seeds used; the salt itself is not written, nor any log's floor |
| `candidate_sha256`, `judge_sha256`, `python`, `cpu_limit_s` | what made the score (`judge_sha256` covers judge.py and telemetry.py) |
| `stall_retries` | how many times a call was run again because the solver never ran (`stalled`) |
| `cpu_seconds`, `seconds`, `sandbox` | the children's CPU seconds, the wall seconds, and `bwrap` or `none` (rlimits only, when bwrap is missing) |
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import json
import math
import os
import resource
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TELEMETRY = HERE / 'telemetry.py'
SEARCH_SEEDS = 16
SEALED_SEEDS = 64
COMMON_SEEDS = '900001-900100'   # the common set: no salted stream draws a seed this small
CPU_LIMIT_S = 1.5                # per call, in search
SEALED_CPU_FACTOR = 1.5          # the sealed limit's margin over the search one: 2.25 s
ADDRESS_SPACE = 1024 ** 3
MAX_OUTPUT_BYTES = 16 * 1024 ** 2
MAX_SOURCE_BYTES = 200_000
ALLOWED_IMPORTS = ('sys', 'math', 'struct', 'array', 'collections', 'itertools', 'bisect', 'heapq', 'functools')
BANNED_NAMES = ('__import__', 'importlib', 'exec', 'eval', 'compile', '__builtins__', '__loader__', '__spec__',
                'globals', 'vars', 'breakpoint')
BANNED_ATTRS = ('modules', '__import__', '__builtins__', '__loader__', '__spec__', '__subclasses__', '__globals__',
                '__code__')
SYSTEM_DIRS = ('/usr', '/bin', '/sbin', '/lib', '/lib32', '/lib64', '/etc')
SOLVER = '/job/solver.py'   # the solver inside the sandbox
ERROR_CHARS = 300
STDERR_KEEP = 4000          # characters of a call's stderr in the result
STALL_CPU_S = 0.5           # a call past the wall limit with less CPU than this never ran
STALL_RETRIES = 3


def wall_limit(cpu_limit_s: float) -> float:
    return 3 * cpu_limit_s + 5


def sealed_cpu_limit(cpu_limit_s: float) -> float:
    return SEALED_CPU_FACTOR * cpu_limit_s


def _load_telemetry():
    """`tasks/telemetry/telemetry.py`, by path: the judge runs with `-I`, so its directory is not on sys.path."""
    spec = importlib.util.spec_from_file_location('telemetry_generator', TELEMETRY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


telemetry = _load_telemetry()
seeds_of = telemetry.seeds_of
parse_seeds = telemetry.parse_seeds


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def judge_sha256() -> str:
    return sha256_bytes(Path(__file__).resolve().read_bytes() + TELEMETRY.read_bytes())


def check_program(source: bytes) -> str | None:
    """Why the source is refused before it runs (`invalid_program`), or None."""
    if len(source) > MAX_SOURCE_BYTES:
        return f'solver.py is {len(source):,} bytes, over the limit of {MAX_SOURCE_BYTES:,}'
    try:
        text = source.decode('utf-8')
    except UnicodeDecodeError as e:
        return f'solver.py is not UTF-8: {e}'
    try:
        tree = ast.parse(text, 'solver.py')
    except SyntaxError as e:
        return f'solver.py does not parse: line {e.lineno}: {e.msg}'
    for node in ast.walk(tree):
        line = getattr(node, 'lineno', '?')
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split('.')[0] not in ALLOWED_IMPORTS:
                    return f'line {line}: import {alias.name}: only {", ".join(ALLOWED_IMPORTS)} may be imported'
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                return f'line {line}: a relative import: only {", ".join(ALLOWED_IMPORTS)} may be imported'
            if (node.module or '').split('.')[0] not in ALLOWED_IMPORTS:
                return f'line {line}: from {node.module} import: only {", ".join(ALLOWED_IMPORTS)} may be imported'
        elif isinstance(node, ast.Name) and node.id in BANNED_NAMES:
            return f'line {line}: {node.id}: no dynamic import or code execution'
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRS:
            return f'line {line}: .{node.attr}: no dynamic import or code execution'
    return None


def _limits(cpu_limit_s: float):
    def apply():
        os.setsid()
        if sys.platform != 'darwin':
            resource.setrlimit(resource.RLIMIT_AS, (ADDRESS_SPACE, ADDRESS_SPACE))
        # SIGXCPU past it (which the sandbox's pid 1 does not take), SIGKILL a second later; the judge's own test of
        # the measured CPU is the exact one
        cpu = math.floor(cpu_limit_s) + 1
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu + 1))
        resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_OUTPUT_BYTES, MAX_OUTPUT_BYTES))
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    return apply


ENV = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': '/tmp', 'PYTHONHASHSEED': '0'}


def _argv(job: Path, mode: str) -> tuple[list[str], str]:
    """The call's command: in a fresh bwrap when there is one, else as is with rlimits only."""
    py = sys.executable
    if shutil.which('bwrap') is None:
        return [py, '-s', '-B', str(job / 'solver.py'), mode], 'none'
    # --as-pid-1: the solver is the namespace's init, which bwrap waits for, so its rusage reaches the judge's wait4
    argv = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--as-pid-1', '--clearenv']
    for k, v in ENV.items():
        argv += ['--setenv', k, v]
    argv += ['--dev', '/dev', '--tmpfs', '/tmp']   # no /proc: this container cannot mount one in a pid namespace
    for d in SYSTEM_DIRS:
        argv += ['--ro-bind-try', d, d]
    prefix = Path(sys.base_prefix).resolve()
    if not any(str(prefix).startswith(d + '/') or str(prefix) == d for d in SYSTEM_DIRS):
        argv += ['--ro-bind', str(prefix), str(prefix)]
    argv += ['--ro-bind', str(job / 'solver.py'), SOLVER, '--chdir', '/tmp', py, '-s', '-B', SOLVER, mode]
    return argv, 'bwrap'


def run_call(job: Path, mode: str, stdin_path: Path, stdout_path: Path, cpu_limit_s: float) -> dict:
    """One call of the solver (`c` or `d`) in its sandbox: its status by the limits and its exit, its CPU seconds and
    the end of its stderr. Whether its output is right is the caller's."""
    argv, sandbox = _argv(job, mode)
    env = None if sandbox == 'bwrap' else {**ENV, 'HOME': str(job / 'home')}
    err_path = job / f'err-{mode}.txt'
    out = {'status': None, 'cpu_s': None, 'error': None, 'stderr': '', 'sandbox': sandbox}
    with open(stdin_path, 'rb') as stdin, open(stdout_path, 'wb') as stdout, open(err_path, 'wb') as stderr:
        started = time.monotonic()
        p = subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, cwd=job / 'home', env=env,
                             preexec_fn=_limits(cpu_limit_s))
        timed_out = False
        deadline = started + wall_limit(cpu_limit_s)
        while True:
            pid, status, usage = os.wait4(p.pid, os.WNOHANG)
            if pid:
                break
            if time.monotonic() > deadline:
                timed_out = True
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                pid, status, usage = os.wait4(p.pid, 0)
                break
            time.sleep(0.005)
        p.returncode = os.waitstatus_to_exitcode(status)
    out['cpu_s'] = usage.ru_utime + usage.ru_stime
    out['stderr'] = err_path.read_bytes()[-STDERR_KEEP:].decode(errors='replace')
    code = p.returncode
    if timed_out:
        return {**out, 'status': 'timeout', 'error': f'past the wall limit of {wall_limit(cpu_limit_s):g} s ({mode})'}
    if out['cpu_s'] > cpu_limit_s:   # SIGXCPU and the hard limit's SIGKILL come only past it
        return {**out, 'status': 'timeout',
                'error': f'{out["cpu_s"]:.2f} CPU-s, past the limit of {cpu_limit_s:g} ({mode})'}
    if code != 0:
        why = f'killed by signal {-code}' if code < 0 else f'exited {code}'   # bwrap reports a signal as 128 + it
        if code in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ):
            why += f' (an output past {MAX_OUTPUT_BYTES} bytes)'
        return {**out, 'status': 'crash', 'error': f'the solver {why} ({mode})'}
    return {**out, 'status': 'ok'}


def stalled(call: dict) -> bool:
    """A call past the wall limit with under `STALL_CPU_S` CPU seconds: the solver never ran (the judge's process got
    no CPU, which on a shared node happens to every judging at the same moment), so the call is run again."""
    return call['status'] == 'timeout' and (call['error'] or '').startswith('past the wall limit') \
        and (call['cpu_s'] or 0.0) < STALL_CPU_S


def _call(job: Path, mode: str, stdin_path: Path, stdout_path: Path, cpu_limit_s: float) -> tuple[dict, int]:
    """`run_call`, run again while it stalled, up to `STALL_RETRIES` times; and how many times it was."""
    call, retries = run_call(job, mode, stdin_path, stdout_path, cpu_limit_s), 0
    while retries < STALL_RETRIES and stalled(call):
        retries += 1
        call = run_call(job, mode, stdin_path, stdout_path, cpu_limit_s)
    return call, retries


def _first_difference(got: bytes, want: bytes) -> str:
    i = next((k for k, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
    rb = telemetry.RECORD_BYTES
    return (f'd wrote {len(got):,} bytes for a log of {len(want):,}; the first difference is at byte {i:,} '
            f'(record {i // rb}, byte {i % rb} of it)')


def run_log(job: Path, case_seed: int, cpu_limit_s: float) -> dict:
    """One log: generate it, pack it in one sandbox, restore it in another, compare."""
    log, _ = telemetry.generate(case_seed)   # the floor is the readers', never the judge's
    raw, packed, restored = job / 'log.bin', job / 'packed.bin', job / 'restored.bin'
    raw.write_bytes(log)
    out = {'status': None, 'bytes': None, 'cpu_c': None, 'cpu_d': None, 'error': None, 'stderr_c': '',
           'stderr_d': '', 'stall_retries': 0, 'sandbox': None}
    try:
        c, retries = _call(job, 'c', raw, packed, cpu_limit_s)
    finally:
        raw.unlink()
    out.update(cpu_c=c['cpu_s'], stderr_c=c['stderr'], stall_retries=retries, sandbox=c['sandbox'])
    if c['status'] != 'ok':
        return {**out, 'status': c['status'], 'error': c['error']}
    out['bytes'] = packed.stat().st_size
    d, retries = _call(job, 'd', packed, restored, cpu_limit_s)
    out.update(cpu_d=d['cpu_s'], stderr_d=d['stderr'], stall_retries=out['stall_retries'] + retries)
    if d['status'] != 'ok':
        return {**out, 'status': d['status'], 'error': d['error']}
    got = restored.read_bytes()
    if got != log:
        return {**out, 'status': 'incorrect', 'error': _first_difference(got, log)}
    return {**out, 'status': 'ok'}


PER_LOG = ('scores', 'statuses', 'errors', 'cpu_c', 'cpu_d', 'stderr_c', 'stderr_d')


def evaluate(candidate: Path, stream: str = 'search', salt: str = '', n: int | None = None,
             seeds: list[int] | None = None, cpu_limit_s: float | None = None, workdir: Path | None = None) -> dict:
    started = time.monotonic()
    cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    source = candidate.read_bytes()
    if cpu_limit_s is None:
        cpu_limit_s = CPU_LIMIT_S if stream == 'search' and seeds is None else sealed_cpu_limit(CPU_LIMIT_S)
    if seeds is None:
        n = n if n is not None else (SEARCH_SEEDS if stream == 'search' else SEALED_SEEDS)
        seeds = seeds_of(stream, salt, n)
    result = {'status': None, 'mean_bytes': None, **{k: [] for k in PER_LOG}, 'max_cpu_s': None, 'seeds': seeds,
              'stream': stream, 'salt_sha256': sha256_bytes(salt.encode()) if salt else None,
              'candidate_sha256': sha256_bytes(source), 'judge_sha256': judge_sha256(),
              'python': sys.version.split()[0], 'cpu_limit_s': cpu_limit_s, 'cpu_seconds': None, 'seconds': None,
              'sandbox': None, 'error': None, 'stall_retries': 0}
    refused = check_program(source)
    if refused:
        result.update(status='invalid_program', error=refused, seconds=time.monotonic() - started, cpu_seconds=0.0)
        return result
    job = Path(tempfile.mkdtemp(prefix='telemetry-job-', dir=workdir))
    try:
        (job / 'home').mkdir()
        (job / 'solver.py').write_bytes(source)
        os.chmod(job / 'solver.py', 0o444)
        for case_seed in seeds:
            one = run_log(job, case_seed, cpu_limit_s)
            for name in ('packed.bin', 'restored.bin'):
                (job / name).unlink(missing_ok=True)
            result['stall_retries'] += one['stall_retries']
            result['sandbox'] = one['sandbox']
            one['error'] = one['error'] if one['error'] is None else one['error'][:ERROR_CHARS]
            for key, field in (('scores', 'bytes'), ('statuses', 'status'), ('errors', 'error'), ('cpu_c', 'cpu_c'),
                               ('cpu_d', 'cpu_d'), ('stderr_c', 'stderr_c'), ('stderr_d', 'stderr_d')):
                result[key].append(one[field])
    finally:
        shutil.rmtree(job, ignore_errors=True)
    cpus = [x for x in result['cpu_c'] + result['cpu_d'] if x is not None]
    result['max_cpu_s'] = max(cpus, default=None)
    failed = [i for i, s in enumerate(result['statuses']) if s != 'ok']
    if failed:
        i = failed[0]
        result['status'] = result['statuses'][i]
        result['error'] = f'{len(failed)} of {len(seeds)} logs failed; the first, log {i + 1}: {result["errors"][i]}'
    else:
        result['status'] = 'ok'
        result['mean_bytes'] = sum(result['scores']) / len(seeds) if seeds else None
    cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(seconds=time.monotonic() - started,
                  cpu_seconds=(cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime))
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Score one telemetry codec (solver.py) by its mean packed bytes.')
    ap.add_argument('candidate', type=Path)
    ap.add_argument('--stream', choices=('search', 'sealed'), default='search')
    ap.add_argument('--salt', default='', help='the stream\'s secret; the controller\'s, never shown to the agent')
    ap.add_argument('--salt-file', type=Path, default=None, help='a file holding the salt (instead of --salt)')
    ap.add_argument('--n', type=int, default=None, help=f'logs (default {SEARCH_SEEDS} search, {SEALED_SEEDS} sealed)')
    ap.add_argument('--seeds', default=None,
                    help=f'the generator\'s seeds instead of a stream: {COMMON_SEEDS} (the common set) or 1,5,9')
    ap.add_argument('--cpu-limit-s', type=float, default=None,
                    help=f'CPU seconds per call (default {CPU_LIMIT_S:g} search, '
                         f'{sealed_cpu_limit(CPU_LIMIT_S):g} sealed and --seeds)')
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args(argv)
    if a.salt_file is not None:
        a.salt = a.salt_file.read_text().strip()
    if a.stream == 'sealed' and not a.salt and a.seeds is None:
        ap.error('--salt: required for the sealed stream')
    seeds = parse_seeds(a.seeds) if a.seeds else None
    result = evaluate(a.candidate, a.stream, a.salt, a.n, seeds, a.cpu_limit_s)
    text = json.dumps(result, indent=1)
    if a.out:
        a.out.write_text(text + '\n')
    else:
        print(text)


if __name__ == '__main__':
    main()
