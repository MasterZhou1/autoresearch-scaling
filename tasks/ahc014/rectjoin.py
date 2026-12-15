"""AHC014 "RectJoin": AtCoder's official input generator and scorer, ported from Rust to Python, standard library only.

The source is AtCoder's local tools for the contest (https://img.atcoder.jp/ahc014/a3c240f5b1.zip, `tools/src/lib.rs`,
`gen.rs` and `vis.rs`; the zip states no licence; ALE-Bench ships the same files under CC BY-ND 4.0). The port keeps
the official semantics exactly:

| Official | Here | What it does |
|---|---|---|
| `gen(seed, 0, 0)` | `generate(seed)` | the input of a seed: `ChaCha20Rng::seed_from_u64(seed ^ 3808)` (rand 0.7.3, rand_chacha 0.2.2, rand_core 0.5.1), N, M and a shuffled grid; seed 0 is the hand-made sample |
| `Input`'s `Display` | `input_text` | `N M`, then one `x y` line per dot |
| `parse_output` | `parse_output` | K, then K rectangles of 8 integers in [0, N-1]; tokens after them are ignored |
| `compute_score` | `compute_score` | each move checked and applied in order (`check_move`, `apply_move`); the score, or 0 and the error |
| `vis` (the scorer's binary) | `score_text` | the score of an output text, as `vis in out` prints `Score = ...` |

`tasks/ahc014/reference.json` holds the official binaries' inputs and scores this port is tested against
(`tests/test_task_ahc014.py`; `scripts/ahc014_reference.py` made it).
"""
from __future__ import annotations

import math
import re

MASK32 = 0xFFFFFFFF
MASK64 = 0xFFFFFFFFFFFFFFFF
DXY = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))
I32_MAX = 2 ** 31 - 1
SAMPLE = (33, ((13, 24), (14, 24), (15, 24), (16, 24), (17, 24), (12, 23), (18, 23), (11, 22), (19, 22), (10, 21),
               (20, 21), (9, 20), (21, 20), (8, 19), (15, 19), (18, 19), (22, 19), (8, 18), (12, 18), (15, 18),
               (18, 18), (22, 18), (8, 17), (12, 17), (15, 17), (18, 17), (22, 17), (8, 16), (12, 16), (15, 16),
               (18, 16), (22, 16), (8, 15), (12, 15), (15, 15), (18, 15), (22, 15), (9, 14), (12, 14), (15, 14),
               (18, 14), (21, 14), (10, 13), (12, 13), (15, 13), (18, 13), (20, 13), (22, 13), (11, 12), (12, 12),
               (15, 12), (18, 12), (19, 12), (23, 12), (12, 11), (15, 11), (18, 11), (24, 11)))


# -- the official RNG: ChaCha20 as rand_chacha 0.2.2 makes it, seeded as rand_core 0.5.1 does --

def _rotl(x: int, n: int) -> int:
    return ((x << n) | (x >> (32 - n))) & MASK32


def _chacha20_block(key: list[int], counter: int) -> list[int]:
    """One ChaCha20 block: 16 words, the 64-bit block counter in words 12-13 and a zero stream in words 14-15."""
    state = [0x61707865, 0x3320646E, 0x79622D32, 0x6B206574, *key,
             counter & MASK32, (counter >> 32) & MASK32, 0, 0]
    x = list(state)
    for _ in range(10):
        for a, b, c, d in ((0, 4, 8, 12), (1, 5, 9, 13), (2, 6, 10, 14), (3, 7, 11, 15),
                           (0, 5, 10, 15), (1, 6, 11, 12), (2, 7, 8, 13), (3, 4, 9, 14)):
            x[a] = (x[a] + x[b]) & MASK32
            x[d] = _rotl(x[d] ^ x[a], 16)
            x[c] = (x[c] + x[d]) & MASK32
            x[b] = _rotl(x[b] ^ x[c], 12)
            x[a] = (x[a] + x[b]) & MASK32
            x[d] = _rotl(x[d] ^ x[a], 8)
            x[c] = (x[c] + x[d]) & MASK32
            x[b] = _rotl(x[b] ^ x[c], 7)
    return [(x[i] + state[i]) & MASK32 for i in range(16)]


class ChaCha20Rng:
    """`rand_chacha::ChaCha20Rng` as a stream of u32 words: `next_u32` takes one; `next_u64` two, the low word first,
    which is what rand_core's `BlockRng` gives across its buffer's end too."""

    def __init__(self, seed: bytes):
        assert len(seed) == 32
        self.key = [int.from_bytes(seed[i:i + 4], 'little') for i in range(0, 32, 4)]
        self.counter = 0
        self.words: list[int] = []
        self.index = 0

    @classmethod
    def seed_from_u64(cls, state: int) -> ChaCha20Rng:
        """rand_core 0.5.1's default `seed_from_u64`: PCG32 fills the 32-byte seed, 4 bytes at a time."""
        mul, inc = 6364136223846793005, 11634580027462260723
        seed = b''
        state &= MASK64
        for _ in range(8):
            state = (state * mul + inc) & MASK64
            xorshifted = (((state >> 18) ^ state) >> 27) & MASK32
            rot = state >> 59
            seed += (((xorshifted >> rot) | (xorshifted << ((32 - rot) & 31))) & MASK32).to_bytes(4, 'little')
        return cls(seed)

    def next_u32(self) -> int:
        if self.index >= len(self.words):
            self.words = _chacha20_block(self.key, self.counter)
            self.counter += 1
            self.index = 0
        w = self.words[self.index]
        self.index += 1
        return w

    def gen_range_u32(self, low: int, high: int) -> int:
        """rand 0.7.3's `UniformInt::<u32>::sample_single(low, high)`, high exclusive: a widening multiply with the
        conservative rejection zone. i32 bounds sample the same way, on their unsigned difference."""
        assert low < high
        rng = (high - low) & MASK32
        zone = ((rng << (32 - rng.bit_length())) - 1) & MASK32   # (range << range.leading_zeros()).wrapping_sub(1)
        while True:
            m = self.next_u32() * rng
            if (m & MASK32) <= zone:
                return low + (m >> 32)

    def shuffle(self, items: list) -> None:
        """rand 0.7.3's `SliceRandom::shuffle`: Fisher-Yates from the end, `gen_range(0, i + 1)` as u32."""
        for i in range(len(items) - 1, 0, -1):
            j = self.gen_range_u32(0, i + 1)
            items[i], items[j] = items[j], items[i]


# -- the input --

def generate(seed: int) -> tuple[int, list[tuple[int, int]]]:
    """The official input of `seed` (an unsigned 64-bit integer): (N, the M dots in the file's order)."""
    if seed == 0:
        return SAMPLE[0], list(SAMPLE[1])
    rng = ChaCha20Rng.seed_from_u64(seed ^ 3808)
    n = rng.gen_range_u32(15, 31) * 2 + 1
    m = rng.gen_range_u32(n, max(n * n // 12 + 1, n + 1))
    ps = [(x, y) for x in range(n // 4, 3 * n // 4 + 1) for y in range(n // 4, 3 * n // 4 + 1)]
    rng.shuffle(ps)
    return n, ps[:m]


def input_text(n: int, ps: list[tuple[int, int]]) -> str:
    return f'{n} {len(ps)}\n' + ''.join(f'{x} {y}\n' for x, y in ps)


def parse_input(text: str) -> tuple[int, list[tuple[int, int]]]:
    tokens = [int(t) for t in text.split()]
    n, m = tokens[0], tokens[1]
    return n, [(tokens[2 + 2 * i], tokens[3 + 2 * i]) for i in range(m)]


# -- the output --

# Rust's `char::is_whitespace` (Unicode White_Space), which `split_whitespace` splits on; Python's `str.split` also
# splits on \x1c-\x1f, which Rust does not.
_RUST_WHITESPACE = re.compile('[\t\n\x0b\x0c\r \x85\xa0  -     　]+')
_RUST_I32 = re.compile(r'[+-]?[0-9]+')


class OutputError(ValueError):
    """The output cannot be parsed; the message is the official one."""


def _read(token: str | None, lb: int, ub: int) -> int:
    """The official `read::<i32>`: Rust's `str::parse` (an optional sign, ASCII digits, within i32), then the range."""
    if token is None:
        raise OutputError('Unexpected EOF')
    if not _RUST_I32.fullmatch(token) or not -I32_MAX - 1 <= int(token) <= I32_MAX:
        raise OutputError(f'Parse error: {token}')
    v = int(token)
    if v < lb or ub < v:
        raise OutputError(f'Out of range: {v}')
    return v


def parse_output(n: int, text: str) -> list[tuple[tuple[int, int], ...]]:
    """The official `parse_output`: K in [0, 10^9], then K rectangles of four points in [0, N-1]; the rest ignored."""
    tokens = iter(t for t in _RUST_WHITESPACE.split(text) if t)
    k = _read(next(tokens, None), 0, 1000000000)
    out = []
    for _ in range(k):
        out.append(tuple((_read(next(tokens, None), 0, n - 1), _read(next(tokens, None), 0, n - 1))
                         for _ in range(4)))
    return out


class State:
    """The official `State`: which grid points hold a dot, and which unit segments are drawn, per direction."""

    def __init__(self, n: int, ps: list[tuple[int, int]]):
        self.n = n
        self.has_point = [[False] * n for _ in range(n)]
        self.used = [[[False] * 8 for _ in range(n)] for _ in range(n)]
        for x, y in ps:
            self.has_point[x][y] = True

    def check_move(self, rect) -> str:
        """The official `check_move`: '' when the move is legal, else its message."""
        hp, used = self.has_point, self.used
        for i in range(1, 4):
            if not hp[rect[i][0]][rect[i][1]]:
                return f'({rect[i][0]}, {rect[i][1]}) does not contain a dot'
        if hp[rect[0][0]][rect[0][1]]:
            return f'({rect[0][0]}, {rect[0][1]}) already contains a dot'
        dx01, dy01 = rect[1][0] - rect[0][0], rect[1][1] - rect[0][1]
        dx03, dy03 = rect[3][0] - rect[0][0], rect[3][1] - rect[0][1]
        if dx01 * dx03 + dy01 * dy03 != 0:
            return 'Illegal rectangle'
        if dx01 != 0 and dy01 != 0 and abs(dx01) != abs(dy01):
            return 'Illegal rectangle'
        if (rect[1][0] + dx03, rect[1][1] + dy03) != rect[2]:
            return 'Illegal rectangle'
        for i in range(4):
            x, y = rect[i]
            tx, ty = rect[(i + 1) % 4]
            dx, dy = (tx > x) - (tx < x), (ty > y) - (ty < y)
            d = DXY.index((dx, dy))
            while (x, y) != (tx, ty):
                if (x, y) != rect[i] and hp[x][y]:
                    return f'There is an obstacle at ({x}, {y})'
                if used[x][y][d]:
                    return 'Overlapped rectangles'
                x += dx
                y += dy
                if used[x][y][d ^ 4]:
                    return 'Overlapped rectangles'
        return ''

    def apply_move(self, rect) -> None:
        self.has_point[rect[0][0]][rect[0][1]] = True
        for i in range(4):
            x, y = rect[i]
            tx, ty = rect[(i + 1) % 4]
            dx, dy = (tx > x) - (tx < x), (ty > y) - (ty < y)
            d = DXY.index((dx, dy))
            while (x, y) != (tx, ty):
                self.used[x][y][d] = True
                x += dx
                y += dy
                self.used[x][y][d ^ 4] = True


def weight(p: tuple[int, int], n: int) -> int:
    dx, dy = p[0] - n // 2, p[1] - n // 2
    return dx * dx + dy * dy + 1


def _round(v: float) -> int:
    """Rust's `f64::round` for v >= 0: halves away from zero."""
    r = math.floor(v)
    return int(r) + (1 if v - r >= 0.5 else 0)


def compute_score(n: int, ps: list[tuple[int, int]], out) -> tuple[int, str]:
    """The official `compute_score`: (the score, '') for a legal sequence of moves, else (0, the error and its turn)."""
    state = State(n, ps)
    for t, rect in enumerate(out):
        err = state.check_move(rect)
        if err:
            return 0, f'{err} (turn: {t})'
        state.apply_move(rect)
    num = sum(weight(p, n) for p in ps) + sum(weight(rect[0], n) for rect in out)
    den = sum(weight((i, j), n) for i in range(n) for j in range(n))
    return _round(1e6 * float(n * n) / float(len(ps)) * float(num) / float(den)), ''


def score_text(n: int, ps: list[tuple[int, int]], text: str) -> tuple[int, str, int | None]:
    """The score of an output text as the official scorer prints it: (score, error or '', K when it parsed)."""
    try:
        out = parse_output(n, text)
    except OutputError as e:
        return 0, str(e), None
    score, err = compute_score(n, ps, out)
    return score, err, len(out)
