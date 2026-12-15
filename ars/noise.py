"""Evaluator noise: the spec's `task_options.noise`, `{"sd": SD, "seed": SEED, "repeats": R}` (R 1 by default), for
a controlled study of a noisy evaluator on a task whose judge is exact (VLIW).

Each search result's score as the agent sees it is the true score plus the mean of R independent N(0, SD) draws,
rounded to an integer (the VLIW judge's cycles are integers). Draw i of a candidate comes from sha256 of (seed,
run_id, candidate id, i), never from Python's global random, so a restarted controller, or any reader, gets the same
values. A candidate id is a slot of one round, so a kernel submitted again gets new draws.

The search result line keeps the true score in its own field and adds the noisy one as `noisy_<score_key>`
(`noisy_cycles`); the controller reads the experiments as the agent sees them from that field (`ars.controller`'s
`experiments_of`), so the view, the workspace, the best so far, the messages and the sealed pick all follow the noisy
score. The sealed jobs are scored exactly. docs/harness.md, "Evaluator noise", has the whole rule.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from statistics import NormalDist

FIELDS = ('sd', 'seed', 'repeats')
_NORMAL = NormalDist()


class NoiseError(ValueError):
    """The spec's `task_options.noise` is not of the documented shape; the message names the part."""


@dataclass(frozen=True)
class Noise:
    sd: float
    seed: int
    repeats: int = 1

    def record(self) -> dict:
        """The noise as the start line records it."""
        return {'sd': self.sd, 'seed': self.seed, 'repeats': self.repeats}

    def draw(self, run_id: str, candidate: str) -> float:
        """The mean of `repeats` N(0, sd) draws for one candidate of one run."""
        total = 0.0
        for i in range(self.repeats):
            digest = hashlib.sha256(f'{self.seed}\0{run_id}\0{candidate}\0{i}'.encode()).digest()
            u = (int.from_bytes(digest[:8], 'big') + 0.5) / 2 ** 64   # in (0, 1)
            total += _NORMAL.inv_cdf(u)
        return self.sd * total / self.repeats

    def score(self, run_id: str, candidate: str, true) -> int | None:
        """The score the agent is shown for a true one; None for none."""
        return None if true is None else round(true + self.draw(run_id, candidate))


def parse(value) -> Noise:
    """The spec's `task_options.noise` object, checked."""
    if not isinstance(value, dict):
        raise NoiseError(f'expected an object {{"sd": ..., "seed": ..., "repeats": ...}}, got {value!r}')
    unknown = sorted(set(value) - set(FIELDS))
    if unknown:
        raise NoiseError(f'{unknown[0]}: no such field (it takes: {", ".join(FIELDS)})')
    for name in ('sd', 'seed'):
        if name not in value:
            raise NoiseError(f'{name}: required')
    sd, seed, repeats = value['sd'], value['seed'], value.get('repeats', 1)
    if not isinstance(sd, (int, float)) or isinstance(sd, bool) or not math.isfinite(sd) or sd < 0:
        raise NoiseError(f'sd: expected a number of cycles of at least 0, got {sd!r}')
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise NoiseError(f'seed: expected an int, got {seed!r}')
    if not isinstance(repeats, int) or isinstance(repeats, bool) or repeats < 1:
        raise NoiseError(f'repeats: expected an int of at least 1, got {repeats!r}')
    return Noise(sd=float(sd), seed=seed, repeats=repeats)
