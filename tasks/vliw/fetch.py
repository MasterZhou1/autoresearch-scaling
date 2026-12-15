"""The VLIW task's assets: Anthropic's original performance take-home, vendored at a pinned commit and checked by sha256.

The take-home is vendored as `vendor/vliw-takehome/` (see `SOURCE.md` for the upstream URL and pinned commit),
alongside `vendor/autoresearch`. `python3 -I tasks/vliw/fetch.py` checks every file in `FILES` against
its sha256 there; `--clone DIR` clones the upstream repository at `COMMIT` into DIR (outside this repository) and
checks that copy instead, verifying that the vendored bytes match upstream. Nothing here is executed.

| File | Its role in the task |
|---|---|
| `tests/frozen_problem.py` | the judge's simulator, reference kernel and input generator (`tasks/vliw/judge.py`) |
| `problem.py` | the same bytes; the copy the agent reads and the candidate imports |
| `perf_takehome.py` | the baseline candidate: `KernelBuilder.build_kernel` at 147,734 cycles |
| `tests/submission_tests.py` | the official check, run once by `check.py` to show the judge counts the same cycles |
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

URL = 'https://github.com/anthropics/original_performance_takehome'
COMMIT = '5452f74bd977807ac2e74f3d29432b9df6f25197'   # 2026-01-22, "Merge pull request #8"; the repository's HEAD on 2026-11-05
FILES = {
    'tests/frozen_problem.py': 'fadb0f0858e2259f5759077a5544b9906dad3ceee80d37b4f0aa77da730c93c9',
    'problem.py': 'fadb0f0858e2259f5759077a5544b9906dad3ceee80d37b4f0aa77da730c93c9',
    'perf_takehome.py': 'af14cbb2e8666aaba375aa6875e731b176875cb89b6f870473ae05cda979c15d',
    'tests/submission_tests.py': '11c57cc999da93acb41201191073cd657ddffa87635359b3157c6e177c18ea0a',
}
REPO = Path(__file__).resolve().parents[2]
DEFAULT_DEST = REPO / 'vendor' / 'vliw-takehome'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(dest: Path) -> list[str]:
    """The files of `FILES` that are missing or differ; empty when the assets are as pinned."""
    bad = []
    for name, want in FILES.items():
        p = dest / name
        if not p.is_file() or p.is_symlink():
            bad.append(f'{name}: missing or not a regular file')
        elif sha256(p) != want:
            bad.append(f'{name}: sha256 {sha256(p)}, expected {want}')
    return bad


def clone(dest: Path) -> None:
    """Clone upstream at COMMIT into `dest`, a directory that must not exist yet."""
    if dest.exists():
        raise SystemExit(f'{dest}: exists; --clone makes a fresh copy')
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['git', 'clone', '--quiet', '--no-checkout', URL, str(dest)], check=True)
    subprocess.run(['git', '-C', str(dest), 'checkout', '--quiet', '--detach', COMMIT], check=True)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Check the vendored VLIW take-home against its pins.')
    ap.add_argument('--clone', type=Path, default=None, help='clone upstream at the pinned commit here and check it')
    a = ap.parse_args(argv)
    dest = DEFAULT_DEST
    if a.clone is not None:
        dest = a.clone.resolve()
        clone(dest)
    bad = check(dest)
    if bad:
        raise SystemExit(f'{dest}: files differ from the pins:\n' + '\n'.join(bad))
    print(f'{dest}: {COMMIT}, {len(FILES)} files as pinned')


if __name__ == '__main__':
    sys.exit(main())
