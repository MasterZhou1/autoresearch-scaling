"""The telemetry task's generator: one synthetic fleet log per seed, and the log's floor.

A log is `RECORDS` records of `RECORD_BYTES` bytes, sorted by time (TASK.md, "The problem", gives the layout). Each
log has its own fleet: D devices (4 to 24), each with a period, a jitter, a miss probability, a temp process and an
affine temp-to-load map, and a sticky 8-state mode chain shared by the fleet. Every draw is an integer one
(`random.Random.getrandbits`, `randrange`, `randint`), so a seed gives the same log on any machine and Python 3.

`generate(seed)` returns the log's bytes and its floor: -log2 P(log | the log's true parameters), in bits, summed
over the records the log keeps. A codec that knew the parameters would need about that many bits; one that has to
learn them needs more. The analytical reference overstates -log2 P slightly in two places:
- a device's first record charges 16 bits for its temp, which is drawn from 4,001 values (log2 4001 = 11.97 bits);
- a gap below 1 ms is clamped to 1, which merges outcomes the formula counts apart.

A case's seed is the first 8 bytes of sha256(`<stream>:<salt>:<i>`), as the AHC014 judge seeds its cases. The judge
discards the floor at the call (`tasks/telemetry/judge.py`): no result, log or workspace holds it. A reader
recomputes it from the seeds: `python3 -I tasks/telemetry/telemetry.py --seeds 900001-900100` prints each log's
seed, bytes and floor in bytes (the common set's), and `--stream S --salt-file F --n N` a salted stream's.

The generation, per log (the prototype's, draw for draw):

| Draw | Values |
|---|---|
| D | 4..24 devices |
| rho | the fleet's temp momentum, 0..12 sixteenths |
| stay | the mode chain's stay probability, 58000..65300 / 65536 |
| rows | 8 x 8 mode-switch weights, each a square of 1..16 |
| per device | period P from `PERIODS` (skewed), jitter scale, miss probability 300..4000 / 65536, temp innovation scale, load noise scale, load slope a (/64) and offset b, alarm threshold, phase, initial seq, initial temp (-2000..2000) and mode |
| per report | misses m (geometric), jitter j (two-sided geometric): gap (m + 1) P + j, at least 1; seq += m + 1; temp innovation e = rho e_prev / 16 + a two-sided geometric draw; a mode switch with probability 1 - stay, to a row-weighted new mode; load noise (two-sided geometric) |

Each device is generated for `RECORDS` reports (or until its time passes 2^31 ms); the devices' reports are merged by
(time, device) and the first `RECORDS` kept.
"""
from __future__ import annotations

import argparse
import hashlib
import math
import random
import struct
import sys

RECORDS = 4096
RECORD_BYTES = 14
LOG_BYTES = RECORDS * RECORD_BYTES
PERIODS = (100, 200, 250, 500, 1000, 2000, 5000)
BODY = struct.Struct('<BIHhHB')   # dev, ts, seq, temp, load, state: bytes 0-11
CHK = struct.Struct('<H')         # Fletcher-16 of bytes 0-11: bytes 12-13


def case_seed(stream: str, salt: str, i: int) -> int:
    return int.from_bytes(hashlib.sha256(f'{stream}:{salt}:{i}'.encode()).digest()[:8], 'big')


def seeds_of(stream: str, salt: str, n: int) -> list[int]:
    return [case_seed(stream, salt, i) for i in range(n)]


def parse_seeds(text: str) -> list[int]:
    """`1-30` or `1,5,9` (or both, comma-separated) as a list of generator seeds."""
    out = []
    for part in text.split(','):
        lo, _, hi = part.partition('-')
        out += list(range(int(lo), int(hi) + 1)) if hi else [int(lo)]
    return out


def _geo(rng: random.Random, t: int) -> int:
    """P(g) = (1 - th) th^g, th = t / 65536, from integer draws only."""
    g = 0
    while rng.getrandbits(16) < t:
        g += 1
    return g


def _dlap(rng: random.Random, t: int) -> int:
    """Two-sided geometric: P(k) = (1 - th) / (1 + th) th^|k|."""
    return _geo(rng, t) - _geo(rng, t)


def _lp_geo(g: int, t: int) -> float:
    th = t / 65536
    return math.log2(1 - th) + g * math.log2(th)


def _lp_dlap(k: int, t: int) -> float:
    th = t / 65536
    return math.log2((1 - th) / (1 + th)) + abs(k) * math.log2(th)


def fletcher16(data: bytes) -> int:
    s1 = s2 = 0
    for x in data:
        s1 = (s1 + x) % 255
        s2 = (s2 + s1) % 255
    return (s2 << 8) | s1


def generate(seed: int) -> tuple[bytes, float]:
    """The log of `seed` and its floor in bits (-log2 P under the true parameters, the prototype's formula)."""
    rng = random.Random(seed)
    n_dev = rng.randint(4, 24)
    rho = rng.randint(0, 12)                        # temp momentum, sixteenths
    stay = rng.randint(58000, 65300)                # P(the mode stays) * 65536
    rows = [[rng.randint(1, 16) ** 2 for _ in range(8)] for _ in range(8)]
    devices = []
    for _ in range(n_dev):
        period = PERIODS[min(rng.randrange(7), rng.randrange(7) + 2) % 7]
        devices.append(dict(P=period, tj=rng.randint(20000, 62000), miss=rng.randint(300, 4000),
                            tt=rng.randint(30000, 63500), tl=rng.randint(20000, 62000),
                            a=rng.randint(-128, 128), b=rng.randint(8000, 50000), thr=rng.randint(-600, 600),
                            ts=rng.randrange(period), seq=rng.getrandbits(16), temp=rng.randint(-2000, 2000), e=0,
                            mode=rng.randrange(8)))
    reports = []
    for d, s in enumerate(devices):
        ts = s['ts']
        first_bits = math.log2(s['P']) + 16 + 16 + 3   # phase, seq, temp, mode, as uniform
        for k in range(RECORDS):
            if k == 0:
                bits = first_bits
            else:
                bits = 0.0
                m = _geo(rng, s['miss'])
                j = _dlap(rng, s['tj'])
                gap = (m + 1) * s['P'] + j
                if gap < 1:
                    gap = 1
                ts += gap
                s['seq'] = (s['seq'] + m + 1) & 0xFFFF
                pull = (rho * s['e']) // 16
                e = pull + _dlap(rng, s['tt'])
                bits -= _lp_geo(m, s['miss']) + _lp_dlap(j, s['tj']) + _lp_dlap(e - pull, s['tt'])
                s['e'] = e
                s['temp'] += e
                if rng.getrandbits(16) >= stay:
                    row = rows[s['mode']]
                    tot = sum(row) - row[s['mode']]
                    x = rng.randrange(tot)
                    new = None
                    for q in range(8):
                        if q == s['mode']:
                            continue
                        if x < row[q]:
                            new = q
                            break
                        x -= row[q]
                    bits -= math.log2(1 - stay / 65536) + math.log2(row[new] / tot)
                    s['mode'] = new
                else:
                    bits -= math.log2(stay / 65536)
            noise = _dlap(rng, s['tl'])
            bits -= _lp_dlap(noise, s['tl'])
            temp = ((s['temp'] + 32768) & 0xFFFF) - 32768
            load = ((s['a'] * temp) // 64 + s['b'] + noise) & 0xFFFF
            state = s['mode'] | (0x80 if temp > s['thr'] else 0)
            reports.append((ts, d, s['seq'], temp, load, state, bits))
            if ts > 2 ** 31:
                break
    reports.sort()   # by (ts, d): a device's times strictly increase, so the pair is unique
    out = bytearray()
    floor_bits = 0.0
    for ts, d, seq, temp, load, state, bits in reports[:RECORDS]:
        body = BODY.pack(d, ts, seq, temp, load, state)
        out += body + CHK.pack(fletcher16(body))
        floor_bits += bits
    return bytes(out), floor_bits


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description='Print each log\'s seed, bytes and floor (bytes): the readers\' floor.')
    ap.add_argument('--seeds', default=None, help='generator seeds: 900001-900100 (the common set) or 1,5,9')
    ap.add_argument('--stream', choices=('search', 'sealed'), default=None)
    ap.add_argument('--salt-file', default=None, help='the stream\'s salt, as a file (with --stream and --n)')
    ap.add_argument('--n', type=int, default=None)
    a = ap.parse_args(argv)
    if a.seeds is not None:
        seeds = parse_seeds(a.seeds)
    elif a.stream and a.salt_file and a.n:
        with open(a.salt_file) as f:
            seeds = seeds_of(a.stream, f.read().strip(), a.n)
    else:
        ap.error('--seeds, or --stream with --salt-file and --n')
    print('seed\tlog_bytes\tfloor_bytes')
    for seed in seeds:
        log, floor_bits = generate(seed)
        print(f'{seed}\t{len(log)}\t{floor_bits / 8:.3f}')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
