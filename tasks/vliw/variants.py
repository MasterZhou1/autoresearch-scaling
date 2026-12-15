"""The VLIW task's procedural variants: a variant seed or name gives a modified machine and problem, so a kernel
remembered from the published take-home does not carry over, and each variant is a fresh instance.

A variant is `stock` (the take-home as vendored, byte for byte) or made from a seed. Its parameters are drawn by a
counter-mode sha256 stream (`Draw`), so the same seed gives the same variant on every Python version. The
variant's `problem.py` (the agent's copy and the judge's simulator, the same bytes) and its baseline `perf_takehome.py`
are the vendored files with the parameters written in (`problem_source`, `baseline_source`). This module imports only
the standard library: the judge loads it by path.

What a variant draws, and the ranges:

| Parameter | Stock | A variant | What it changes in a good kernel |
|---|---|---|---|
| `slot_limits` | alu 12, valu 6, load 2, store 2, flow 1 | alu 4–16, valu 2–8, load 1–4, store 1–3, flow 1–2 (debug 64) | whether the gather (load) or the hash (valu) bounds the schedule, and by how much |
| `vlen` | 8 | 4, 8 or 16 | the vector width: groups per batch, gathers per vector |
| `scratch_size` | 1,536 | 3–8 × the batch, at least 2 × the batch + 256, a multiple of 64 | whether the whole batch, and cached tree levels, fit in scratch |
| `hash_stages` | 6 stages | 3–8 stages; op1 and op2 `+` or `^`, op3 `<<` or `>>`, a 32-bit constant, a shift 1–24 | the valu work per item, and how many stages fuse into one `multiply_add` (`+`, `+`, `<<`) |
| `forest_height` | 10 | 6–11 | the tree's size, and the rounds at which every item is back at the root |
| `batch_size` | 256 | 128–512, a multiple of 64 | the items, and so the groups of `vlen` |
| `rounds` | 16 | 8–24, with batch × rounds from 1,536 to 6,144 | the work, and how many times the walk wraps to the root |
| `removed` | none | `multiply_add` and `vselect`, each with probability 1/3 | fused hash stages and branch-free selects must be rebuilt from other ops |

The simulator does not model instruction latencies (every effect lands at the end of its cycle), so no variant draws
them, and no variant adds an instruction. Every variant keeps one core, the memory layout, the input generator, and
the branch rule (`val % 2`); the baseline kernel (scalar, one slot a bundle) is correct on all of them.

Names: `stock`; an int seed n, named `v<n>`; the string `v<n>`, the same variant; any other string, the seed of its
sha256 (`seed_of`).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1] if len(HERE.parents) > 1 else HERE
VENDOR = REPO / 'vendor' / 'vliw-takehome'
STOCK = 'stock'
STOCK_BASELINE_CYCLES = 147734
ENGINES = ('alu', 'valu', 'load', 'store', 'flow')
SLOT_RANGES = {'alu': (4, 16), 'valu': (2, 8), 'load': (1, 4), 'store': (1, 3), 'flow': (1, 2)}
VLENS = (4, 8, 16)
STAGES = (3, 8)
SHIFTS = (1, 24)
HEIGHTS = (6, 11)
BATCHES = (128, 192, 256, 320, 384, 448, 512)
ROUNDS = (8, 24)
WORK = (1536, 6144)          # batch × rounds; stock is 4,096
SCRATCH_PER_ITEM = (3, 4, 5, 6, 8)
REMOVABLE = ('multiply_add', 'vselect')
CACHE_ENV = 'ARS_VLIW_VARIANTS'   # where the generated files go; default ~/.cache/ars/vliw-variants

STOCK_SLOT_BLOCK = '''SLOT_LIMITS = {
    "alu": 12,
    "valu": 6,
    "load": 2,
    "store": 2,
    "flow": 1,
    "debug": 64,
}
'''
STOCK_VLEN = 'VLEN = 8\n'
STOCK_SCRATCH = 'SCRATCH_SIZE = 1536\n'
STOCK_HASH = '''HASH_STAGES = [
    ("+", 0x7ED55D16, "+", "<<", 12),
    ("^", 0xC761C23C, "^", ">>", 19),
    ("+", 0x165667B1, "+", "<<", 5),
    ("+", 0xD3A2646C, "^", "<<", 9),
    ("+", 0xFD7046C5, "+", "<<", 3),
    ("^", 0xB55A4F09, "^", ">>", 16),
]
'''
STOCK_HEAD = '"""\nRead the top of perf_takehome.py for more introduction.\n'
STOCK_CASES = {   # the case blocks a removed op loses; the match then falls to its NotImplementedError
    'multiply_add': '''            case ("multiply_add", dest, a, b, c):
                for i in range(VLEN):
                    mul = (core.scratch[a + i] * core.scratch[b + i]) % (2**32)
                    self.scratch_write[dest + i] = (mul + core.scratch[c + i]) % (2**32)
''',
    'vselect': '''            case ("vselect", dest, cond, a, b):
                for vi in range(VLEN):
                    self.scratch_write[dest + vi] = (
                        core.scratch[a + vi]
                        if core.scratch[cond + vi] != 0
                        else core.scratch[b + vi]
                    )
''',
}
STOCK_BASELINE_LINE = 'BASELINE = 147734\n'
STOCK_TEST_SHAPE = 'do_kernel_test(10, 16, 256'


class VariantError(ValueError):
    """Not a variant: the message says what a variant is."""


@dataclass(frozen=True)
class Variant:
    name: str
    seed: int | None                      # None for stock
    slot_limits: dict
    vlen: int
    scratch_size: int
    hash_stages: tuple                    # (op1, val1, op2, op3, val3) per stage
    forest_height: int
    batch_size: int
    rounds: int
    removed: tuple = ()

    @property
    def stock(self) -> bool:
        return self.seed is None

    @property
    def n_nodes(self) -> int:
        return 2 ** (self.forest_height + 1) - 1

    @property
    def shape(self) -> tuple[int, int, int, int]:
        """`build_kernel`'s arguments: (forest_height, n_nodes, batch_size, rounds)."""
        return self.forest_height, self.n_nodes, self.batch_size, self.rounds

    def record(self) -> dict:
        """The parameters as JSON: the start line's assets and the variant's digest read them."""
        return {'name': self.name, 'seed': self.seed, 'slot_limits': dict(self.slot_limits), 'vlen': self.vlen,
                'scratch_size': self.scratch_size, 'hash_stages': [list(s) for s in self.hash_stages],
                'forest_height': self.forest_height, 'batch_size': self.batch_size, 'rounds': self.rounds,
                'removed': list(self.removed)}

    def sha256(self) -> str:
        """The digest of the generated problem.py: what the judge simulates and what the agent reads."""
        return hashlib.sha256(problem_source(self).encode()).hexdigest()


STOCK_VARIANT = Variant(STOCK, None, {'alu': 12, 'valu': 6, 'load': 2, 'store': 2, 'flow': 1, 'debug': 64}, 8, 1536,
                        (('+', 0x7ED55D16, '+', '<<', 12), ('^', 0xC761C23C, '^', '>>', 19),
                         ('+', 0x165667B1, '+', '<<', 5), ('+', 0xD3A2646C, '^', '<<', 9),
                         ('+', 0xFD7046C5, '+', '<<', 3), ('^', 0xB55A4F09, '^', '>>', 16)), 10, 256, 16)


class Draw:
    """A deterministic stream of integers from a seed: sha256 of `vliw-variant:<seed>:<counter>`."""

    def __init__(self, seed: int):
        self.seed, self.n = seed, 0

    def below(self, n: int) -> int:
        self.n += 1
        word = int.from_bytes(hashlib.sha256(f'vliw-variant:{self.seed}:{self.n}'.encode()).digest()[:8], 'big')
        return word % n

    def between(self, lo: int, hi: int) -> int:
        return lo + self.below(hi - lo + 1)

    def choice(self, items):
        return items[self.below(len(items))]


def seed_of(value) -> int:
    """The seed a variant value names (not for stock)."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value < 0:
            raise VariantError(f'a variant seed is a non-negative int, got {value}')
        return value
    if isinstance(value, str) and value:
        if value[0] == 'v' and value[1:].isdigit() and str(int(value[1:])) == value[1:]:
            return int(value[1:])
        return int.from_bytes(hashlib.sha256(f'vliw-variant-name:{value}'.encode()).digest()[:6], 'big')
    raise VariantError(f'expected "stock", a seed (a non-negative int) or a name (a string), got {value!r}')


def resolve(value) -> Variant:
    """The variant a `task_options.variant` value names."""
    if value == STOCK:
        return STOCK_VARIANT
    seed = seed_of(value)
    name = f'v{seed}' if (isinstance(value, int) or value == f'v{seed}') else value
    return generate(seed, name)


def generate(seed: int, name: str | None = None) -> Variant:
    """The variant of a seed (the module docstring's table)."""
    d = Draw(seed)
    slots = {e: d.between(*SLOT_RANGES[e]) for e in ENGINES}
    slots['debug'] = 64
    vlen = d.choice(VLENS)
    stages = []
    for _ in range(d.between(*STAGES)):
        stages.append((d.choice(('+', '^')), d.below(2 ** 32), d.choice(('+', '^')), d.choice(('<<', '>>')),
                       d.between(*SHIFTS)))
    if not any(s[3] == '>>' for s in stages):   # some stage must carry high bits down to the branch bit
        i = d.below(len(stages))
        stages[i] = stages[i][:3] + ('>>',) + stages[i][4:]
    height = d.between(*HEIGHTS)
    while True:
        batch, rounds = d.choice(BATCHES), d.between(*ROUNDS)
        if WORK[0] <= batch * rounds <= WORK[1]:
            break
    scratch = max(batch * d.choice(SCRATCH_PER_ITEM), 2 * batch + 256)
    scratch = -(-scratch // 64) * 64
    removed = tuple(op for op in REMOVABLE if d.below(3) == 0)
    return Variant(name or f'v{seed}', seed, slots, vlen, scratch, tuple(stages), height, batch, rounds, removed)


# ---------------------------------------------------------------------------
# The generated files
# ---------------------------------------------------------------------------

def _replace_once(text: str, old: str, new: str) -> str:
    if text.count(old) != 1:
        raise AssertionError(f'the vendored file has {text.count(old)} copies of {old[:40]!r}, expected one')
    return text.replace(old, new)


def _stage(s) -> str:
    op1, val1, op2, op3, val3 = s
    return f'    ("{op1}", 0x{val1:08X}, "{op2}", "{op3}", {val3}),\n'


def describe(v: Variant) -> str:
    """The variant's machine in one paragraph, as problem.py's head and TASK.md say it."""
    limits = ', '.join(f'{e} {v.slot_limits[e]}' for e in ENGINES)
    removed = (f' It has no `{"` or `".join(v.removed)}` instruction.' if v.removed else '')
    return (f'This machine is variant `{v.name}`, generated for this run from the take-home\'s machine: slot limits '
            f'{limits}; VLEN {v.vlen}; scratch {v.scratch_size} words; {len(v.hash_stages)} hash stages; a tree of '
            f'height {v.forest_height} ({v.n_nodes} nodes); a batch of {v.batch_size}; {v.rounds} rounds.{removed} '
            'Read `problem.py` for its numbers: kernels written for the published take-home do not run correctly '
            'here as they are.')


def problem_source(v: Variant) -> str:
    """The variant's problem.py: the vendored file with its constants, hash stages and removed ops written in."""
    text = (VENDOR / 'problem.py').read_text()
    if v.stock:
        return text
    slots = 'SLOT_LIMITS = {\n' + ''.join(f'    "{e}": {v.slot_limits[e]},\n' for e in (*ENGINES, 'debug')) + '}\n'
    text = _replace_once(text, STOCK_SLOT_BLOCK, slots)
    text = _replace_once(text, STOCK_VLEN, f'VLEN = {v.vlen}\n')
    text = _replace_once(text, STOCK_SCRATCH, f'SCRATCH_SIZE = {v.scratch_size}\n')
    text = _replace_once(text, STOCK_HASH, 'HASH_STAGES = [\n' + ''.join(_stage(s) for s in v.hash_stages) + ']\n')
    for op in v.removed:
        text = _replace_once(text, STOCK_CASES[op], '')
    head = '"""\n' + _wrap(describe(v).replace('`', ''), 79) + '\n\nRead the top of perf_takehome.py for more introduction.\n'
    return _replace_once(text, STOCK_HEAD, head)


def baseline_source(v: Variant, baseline_cycles: int) -> str:
    """The variant's starting perf_takehome.py: the vendored kernel, its `BASELINE` and test shape the variant's."""
    text = (VENDOR / 'perf_takehome.py').read_text()
    if v.stock:
        return text
    text = _replace_once(text, STOCK_BASELINE_LINE, f'BASELINE = {baseline_cycles}\n')
    if text.count(STOCK_TEST_SHAPE) != 2:
        raise AssertionError('the vendored perf_takehome.py does not test the stock shape twice')
    return text.replace(STOCK_TEST_SHAPE, f'do_kernel_test({v.forest_height}, {v.rounds}, {v.batch_size}')


def _wrap(text: str, width: int) -> str:
    lines, line = [], ''
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f'{line} {word}' if line else word
    return '\n'.join(lines + [line])


COUNT = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
import perf_takehome as p
h, n, b, r = (int(x) for x in sys.argv[2:6])
kb = p.KernelBuilder()
kb.build_kernel(h, n, b, r)
print(json.dumps(sum(1 for i in kb.instrs if any(k != "debug" for k in i))))
'''


def baseline_cycles(v: Variant) -> int:
    """The baseline kernel's cycles on the variant: it has no jump, so they are its bundles with a non-debug slot, on
    every input (the validation simulates it to confirm)."""
    if v.stock:
        return STOCK_BASELINE_CYCLES
    with tempfile.TemporaryDirectory() as d:
        Path(d, 'problem.py').write_text(problem_source(v))
        Path(d, 'perf_takehome.py').write_text(baseline_source(v, 0))
        r = subprocess.run([sys.executable, '-I', '-c', COUNT, d, *map(str, v.shape)], capture_output=True, text=True,
                           timeout=300, cwd=d)
    if r.returncode != 0:
        raise AssertionError(f'the baseline does not build on variant {v.name}: {r.stderr[-1000:]}')
    return int(r.stdout)


@dataclass(frozen=True)
class Files:
    """A variant's generated files on disk, written once into a directory named by their digest."""
    dir: Path
    problem: Path
    baseline: Path
    baseline_cycles: int


def cache_root() -> Path:
    env = os.environ.get(CACHE_ENV)
    return Path(env) if env else Path.home() / '.cache' / 'ars' / 'vliw-variants'


def files(v: Variant, root: Path | None = None) -> Files:
    """The variant's problem.py and baseline perf_takehome.py, generated into `<root>/<name>-<sha12>/` if absent, with
    `variant.json` (the parameters, the baseline's cycles and the files' sha256s)."""
    problem = problem_source(v)
    sha = hashlib.sha256(problem.encode() + (VENDOR / 'perf_takehome.py').read_bytes()).hexdigest()
    d = (root or cache_root()) / f'{v.name}-{sha[:12]}'
    meta = d / 'variant.json'
    if meta.is_file():
        info = json.loads(meta.read_text())
        if (_sha(d / 'problem.py') == info.get('problem_sha256')
                and _sha(d / 'perf_takehome.py') == info.get('baseline_sha256')):
            return Files(d, d / 'problem.py', d / 'perf_takehome.py', info['baseline_cycles'])
    cycles = baseline_cycles(v)
    baseline = baseline_source(v, cycles)
    d.mkdir(parents=True, exist_ok=True)
    info = {**v.record(), 'baseline_cycles': cycles, 'problem_sha256': hashlib.sha256(problem.encode()).hexdigest(),
            'baseline_sha256': hashlib.sha256(baseline.encode()).hexdigest()}
    # Each file is replaced whole and variant.json last, so a reader sees a complete set or regenerates it; two
    # processes writing at once write the same bytes.
    for name, text in (('problem.py', problem), ('perf_takehome.py', baseline),
                       ('variant.json', json.dumps(info, indent=1) + '\n')):
        fd, tmp = tempfile.mkstemp(prefix=name + '.', dir=d)
        with os.fdopen(fd, 'w') as f:
            f.write(text)
        os.chmod(tmp, 0o644)
        os.replace(tmp, d / name)
    return Files(d, d / 'problem.py', d / 'perf_takehome.py', cycles)


def _sha(path: Path) -> str | None:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return None
