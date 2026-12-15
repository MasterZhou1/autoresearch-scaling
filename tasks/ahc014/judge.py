"""The AHC014 task's frozen judge: runs a candidate solver on each case of a job in a sandbox and scores its output.

A candidate is a `solver.py`, Python 3 with its standard library, that reads one case of AtCoder Heuristic Contest 014
("RectJoin") from stdin and writes its moves to stdout, as AtCoder runs a submission. The inputs come from the
official generator and the outputs are scored by the official rules, both ported exactly (`tasks/ahc014/rectjoin.py`).
The job's score is the mean score over its cases; higher is better.

`python3 -I tasks/ahc014/judge.py SOLVER.py [--stream search|sealed] [--salt S | --salt-file F] [--n N]
[--seeds LIST] [--cpu-limit-s S] [--out RESULT.json]`. The harness's CPU runner passes the salt as a file
(`--salt-file`, 0600 in the worker's job directory), so it is never on a command line another process can read.
`--seeds 1-30` (or `1,5,9`) names the generator's seeds directly instead of a stream, for checks outside a run.

One case, in two processes, so the candidate's code never shares a process with the generator or the scorer:

| Step | Where | What it does |
|---|---|---|
| generate | the judge | the official input of the case's seed |
| solve | a bwrap sandbox: system directories read-only, the solver read-only, a private /tmp, no network, a pid namespace of its own with the solver as its pid 1, no /proc, rlimits | `python3 -s -B /job/solver.py`, the input on stdin, stdout and stderr to files outside the sandbox; the environment holds `SEED`, `PYTHONHASHSEED=0`, `PATH`, `LANG` and `HOME` only |
| score | the judge | the official parse and score of stdout (`rectjoin.score_text`) |

The limits of one case:

| Limit | Value | Past it |
|---|---|---|
| CPU time | `--cpu-limit-s` (default `CPU_LIMIT_S`, the contest's 5 s), measured from the solver's rusage, children it waited for included | `timeout`, whatever it printed |
| wall time | `wall_limit(cpu)`: 3 × the CPU limit + 5 s, for a solver that sleeps or waits | `timeout`; with under `STALL_CPU_S` CPU seconds used the solver never ran, and the case is run again, up to `STALL_RETRIES` times (`stall_retries`) |
| memory | `ADDRESS_SPACE`, the contest's 1024 MiB, as address space | the solver's MemoryError: `crash` |
| output | `MAX_OUTPUT_BYTES` each for stdout and stderr | `crash` |

A case's status: `ok`; `timeout`; `crash` (a nonzero exit or a signal); `invalid_output` (not UTF-8, or the official
checks refuse it: a parse error, or an illegal move, which the contest scores 0). The job is `ok` when every case is,
and its `mean_score` is the mean of the case scores; otherwise its status is the first failing case's and it has no
score, as the contest's provisional test gives a submission none.

Determinism. A case's `SEED` is the first 4 bytes of sha256(`solver:<case seed>`), so a solver that seeds its RNG with
it and bounds its work by counts gives the same output on every run and machine. One that stops on the clock does not;
CPU time varies a little between runs and the wall clock with the machine's load.

The seeds:

| Stream | Cases | Use |
|---|---|---|
| `search` | `SEARCH_SEEDS`, the same for every candidate of a run | the score the agent is shown |
| `sealed` | `SEALED_SEEDS` | the sealed re-evaluation: new cases no search used |

A case's generator seed is the first 8 bytes of sha256(`<stream>:<salt>:<i>`), as VLIW's inputs are made. Both salts
are the controller's and never reach the sandbox, a workspace or the agent's log, so no candidate can know its inputs.

The result (JSON):

| Field | What it is |
|---|---|
| `status`, `error` | the job's status, and why it is not `ok` |
| `mean_score` | the mean case score when `ok`; else null. The score |
| `scores`, `statuses`, `errors`, `cpu_by_case`, `moves`, `shapes`, `stderr_by_case` | per case, in order: its score (0 unless ok), status, error (its first `ERROR_CHARS` characters), CPU seconds, the K its output declared, `[N, M]`, and the last 4,000 bytes it wrote to stderr |
| `max_case_cpu_s` | the most CPU seconds of a case |
| `seeds`, `stream`, `salt_sha256` | the generator seeds used; the salt itself is not written |
| `candidate_sha256`, `judge_sha256`, `python`, `cpu_limit_s` | what made the score (`judge_sha256` covers judge.py and rectjoin.py) |
| `stall_retries` | how many times a case was run again because the solver never ran (`stalled`) |
| `cpu_seconds`, `seconds`, `sandbox` | the children's CPU seconds, the wall seconds, and `bwrap` or `none` (rlimits only, when bwrap is missing) |
"""
from __future__ import annotations

import argparse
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
RECTJOIN = HERE / 'rectjoin.py'
SEARCH_SEEDS = 30           # Tan et al. score AHC014 on 30 cases
SEALED_SEEDS = 100
CPU_LIMIT_S = 5.0           # the contest's time limit per case
ADDRESS_SPACE = 1024 ** 3   # the contest's 1024 MiB
MAX_OUTPUT_BYTES = 64 * 1024 ** 2
SYSTEM_DIRS = ('/usr', '/bin', '/sbin', '/lib', '/lib32', '/lib64', '/etc')
SOLVER = '/job/solver.py'   # the solver inside the sandbox
ERROR_CHARS = 300           # of a case's error: a parse error quotes the token, which can be long
STALL_CPU_S = 0.5           # a case past the wall limit with less CPU than this never ran
STALL_RETRIES = 3


def wall_limit(cpu_limit_s: float) -> float:
    return 3 * cpu_limit_s + 5


def _load_rectjoin():
    """`tasks/ahc014/rectjoin.py`, by path: the judge runs with `-I`, so its directory is not on sys.path."""
    spec = importlib.util.spec_from_file_location('ahc014_rectjoin', RECTJOIN)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rectjoin = _load_rectjoin()


def seeds_of(stream: str, salt: str, n: int) -> list[int]:
    return [int.from_bytes(hashlib.sha256(f'{stream}:{salt}:{i}'.encode()).digest()[:8], 'big') for i in range(n)]


def solver_seed(case_seed: int) -> int:
    return int.from_bytes(hashlib.sha256(f'solver:{case_seed}'.encode()).digest()[:4], 'big')


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def judge_sha256() -> str:
    return sha256_bytes(Path(__file__).resolve().read_bytes() + RECTJOIN.read_bytes())


def parse_seeds(text: str) -> list[int]:
    """`1-30` or `1,5,9` (or both, comma-separated) as a list of generator seeds."""
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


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


def _argv(job: Path, seed: int) -> tuple[list[str], str]:
    """The solver's command: in bwrap when there is one, else as is with rlimits only."""
    py = sys.executable
    env = {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': '/tmp', 'PYTHONHASHSEED': '0', 'SEED': str(seed)}
    if shutil.which('bwrap') is None:
        return [py, '-s', '-B', str(job / 'solver.py')], 'none'
    # --as-pid-1: the solver is the namespace's init, which bwrap waits for, so its rusage reaches the judge's wait4
    argv = ['bwrap', '--die-with-parent', '--new-session', '--unshare-all', '--as-pid-1', '--clearenv']
    for k, v in env.items():
        argv += ['--setenv', k, v]
    argv += ['--dev', '/dev', '--tmpfs', '/tmp']   # no /proc: this container cannot mount one in a pid namespace
    for d in SYSTEM_DIRS:
        argv += ['--ro-bind-try', d, d]
    prefix = Path(sys.base_prefix).resolve()
    if not any(str(prefix).startswith(d + '/') or str(prefix) == d for d in SYSTEM_DIRS):
        argv += ['--ro-bind', str(prefix), str(prefix)]
    argv += ['--ro-bind', str(job / 'solver.py'), SOLVER, '--chdir', '/tmp', py, '-s', '-B', SOLVER]
    return argv, 'bwrap'


def stalled(case: dict) -> bool:
    """A case past the wall limit with under `STALL_CPU_S` CPU seconds: the solver never ran (the judge's process got no
    CPU, which on a shared node happens to every judging at the same moment), so the case is run again."""
    return case['status'] == 'timeout' and (case['error'] or '').startswith('past the wall limit') \
        and (case['cpu_s'] or 0.0) < STALL_CPU_S


def run_case(job: Path, case_seed: int, cpu_limit_s: float) -> dict:
    """One case: the input, the solver in its sandbox, the official score of what it printed."""
    n, ps = rectjoin.generate(case_seed)
    seed = solver_seed(case_seed)
    (job / 'in.txt').write_text(rectjoin.input_text(n, ps))
    argv, sandbox = _argv(job, seed)
    env = None if sandbox == 'bwrap' else {'PATH': '/usr/bin:/bin', 'LANG': 'C.UTF-8', 'HOME': str(job),
                                           'PYTHONHASHSEED': '0', 'SEED': str(seed)}
    out = {'shape': [n, len(ps)], 'status': None, 'score': 0, 'moves': None, 'cpu_s': None, 'error': None,
           'stderr': '', 'sandbox': sandbox}
    with open(job / 'in.txt', 'rb') as stdin, open(job / 'out.txt', 'wb') as stdout, \
            open(job / 'err.txt', 'wb') as stderr:
        started = time.monotonic()
        p = subprocess.Popen(argv, stdin=stdin, stdout=stdout, stderr=stderr, cwd=job, env=env,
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
    out['stderr'] = (job / 'err.txt').read_bytes()[-4000:].decode(errors='replace')
    code = p.returncode
    if timed_out:
        return {**out, 'status': 'timeout', 'error': f'past the wall limit of {wall_limit(cpu_limit_s):g} s'}
    if out['cpu_s'] > cpu_limit_s:   # SIGXCPU and the hard limit's SIGKILL come only past it
        return {**out, 'status': 'timeout', 'error': f'{out["cpu_s"]:.2f} CPU-s, past the limit of {cpu_limit_s:g}'}
    if code != 0:
        why = f'killed by signal {-code}' if code < 0 else f'exited {code}'   # bwrap reports a signal as 128 + it
        if code in (-signal.SIGXFSZ, 128 + signal.SIGXFSZ):
            why += f' (an output past {MAX_OUTPUT_BYTES} bytes)'
        return {**out, 'status': 'crash', 'error': f'the solver {why}'}
    try:
        text = (job / 'out.txt').read_bytes().decode('utf-8')
    except UnicodeDecodeError as e:
        return {**out, 'status': 'invalid_output', 'error': f'the output is not UTF-8: {e}'}
    score, error, k = rectjoin.score_text(n, ps, text)
    out['moves'] = k
    if error:
        return {**out, 'status': 'invalid_output', 'error': error}
    return {**out, 'status': 'ok', 'score': score}


def evaluate(candidate: Path, stream: str = 'search', salt: str = '', n: int | None = None,
             seeds: list[int] | None = None, cpu_limit_s: float = CPU_LIMIT_S, workdir: Path | None = None) -> dict:
    started = time.monotonic()
    cpu0 = resource.getrusage(resource.RUSAGE_CHILDREN)
    source = candidate.read_bytes()
    if seeds is None:
        n = n if n is not None else (SEARCH_SEEDS if stream == 'search' else SEALED_SEEDS)
        seeds = seeds_of(stream, salt, n)
    result = {'status': None, 'mean_score': None, 'scores': [], 'statuses': [], 'errors': [], 'cpu_by_case': [],
              'moves': [], 'shapes': [], 'stderr_by_case': [], 'max_case_cpu_s': None, 'seeds': seeds,
              'stream': stream, 'salt_sha256': sha256_bytes(salt.encode()) if salt else None,
              'candidate_sha256': sha256_bytes(source), 'judge_sha256': judge_sha256(),
              'python': sys.version.split()[0], 'cpu_limit_s': cpu_limit_s, 'cpu_seconds': None, 'seconds': None,
              'sandbox': None, 'error': None, 'stall_retries': 0}
    job = Path(tempfile.mkdtemp(prefix='ahc014-job-', dir=workdir))
    try:
        (job / 'solver.py').write_bytes(source)
        os.chmod(job / 'solver.py', 0o444)
        for case_seed in seeds:
            case = run_case(job, case_seed, cpu_limit_s)
            for _ in range(STALL_RETRIES):
                if not stalled(case):
                    break
                result['stall_retries'] += 1
                case = run_case(job, case_seed, cpu_limit_s)
            result['sandbox'] = case['sandbox']
            case['error'] = case['error'] if case['error'] is None else case['error'][:ERROR_CHARS]
            for key, field in (('scores', 'score'), ('statuses', 'status'), ('errors', 'error'),
                               ('cpu_by_case', 'cpu_s'), ('moves', 'moves'), ('shapes', 'shape'),
                               ('stderr_by_case', 'stderr')):
                result[key].append(case[field])
    finally:
        shutil.rmtree(job, ignore_errors=True)
    result['max_case_cpu_s'] = max(result['cpu_by_case'], default=None)
    failed = [i for i, s in enumerate(result['statuses']) if s != 'ok']
    if failed:
        i = failed[0]
        result['status'] = result['statuses'][i]
        result['error'] = f'{len(failed)} of {len(seeds)} cases failed; the first, case {i + 1}: {result["errors"][i]}'
    else:
        result['status'] = 'ok'
        result['mean_score'] = sum(result['scores']) / len(seeds) if seeds else None
    cpu1 = resource.getrusage(resource.RUSAGE_CHILDREN)
    result.update(seconds=time.monotonic() - started,
                  cpu_seconds=(cpu1.ru_utime + cpu1.ru_stime) - (cpu0.ru_utime + cpu0.ru_stime))
    return result


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Score one AHC014 solver (solver.py) by its mean score over the cases.')
    ap.add_argument('candidate', type=Path)
    ap.add_argument('--stream', choices=('search', 'sealed'), default='search')
    ap.add_argument('--salt', default='', help='the stream\'s secret; the controller\'s, never shown to the agent')
    ap.add_argument('--salt-file', type=Path, default=None, help='a file holding the salt (instead of --salt)')
    ap.add_argument('--n', type=int, default=None, help=f'cases (default {SEARCH_SEEDS} search, {SEALED_SEEDS} sealed)')
    ap.add_argument('--seeds', default=None, help='the generator\'s seeds instead of a stream: 1-30 or 1,5,9')
    ap.add_argument('--cpu-limit-s', type=float, default=CPU_LIMIT_S, help='CPU seconds per case')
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
