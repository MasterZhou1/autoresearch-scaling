"""The VLIW judge's build step, run inside the sandbox: the candidate's KernelBuilder, its program written as JSON.

`python -I build_runner.py JOB H N_NODES BATCH ROUNDS` imports `JOB/perf_takehome.py` (which imports the read-only
`JOB/problem.py`), calls `KernelBuilder().build_kernel(H, N_NODES, BATCH, ROUNDS)` and writes `kb.instrs` to
`JOB/program.json`. It is the only judge file the sandbox holds, so the candidate sees no seeds, salts or paths.
"""
import json
import os
import sys


def main(job: str, *shape: str) -> None:
    sys.path.insert(0, job)
    sys.setrecursionlimit(10_000)
    import perf_takehome   # the candidate
    kb = perf_takehome.KernelBuilder()
    kb.build_kernel(*(int(x) for x in shape))
    tmp = os.path.join(job, 'program.json.tmp')
    with open(tmp, 'w') as f:
        json.dump(kb.instrs, f, separators=(',', ':'))
    os.replace(tmp, os.path.join(job, 'program.json'))


if __name__ == '__main__':
    main(*sys.argv[1:])
