"""A reference solver for the VLIW task and its variants: a vectorised kernel packed into bundles by a greedy list
scheduler. It is a candidate `perf_takehome.py` for the judge, written for the tests and the variants' validation,
and never given to the agent.

It reads the machine from `problem.py` (`SLOT_LIMITS`, `VLEN`, `SCRATCH_SIZE`, `HASH_STAGES`, and which ops the
simulator has), so the same file runs on every variant. It shows that each variant is solvable and how much a plain
schedule gains over the baseline; it uses none of the known tricks (no cached tree levels, no work skipped).

| Step | What it does |
|---|---|
| layout | the batch in chunks of groups of `VLEN` items, each group's indices and values resident in scratch for every round of its chunk; a pool of temporaries shared round-robin by the groups |
| ops | per group and round: the gather addresses (`+`), `VLEN` `load_offset`s, `^`, each hash stage (one `multiply_add` where it fuses and the op exists, else three valu ops), the branch (`&`, then `2·idx + 1 + bit`), the wrap (`<`, `*`) |
| schedule | ops in program order, each into the earliest bundle its engine has a free slot in and its dependences allow: after the last write of what it reads or writes, and not before the last read of what it writes (reads happen before the writes of a bundle) |
"""
from problem import HASH_STAGES, SCRATCH_SIZE, SLOT_LIMITS, VLEN, Machine
import inspect

_SOURCE = inspect.getsource(Machine)
HAS_MULTIPLY_ADD = '"multiply_add"' in _SOURCE
FUSES = {('+', '+', '<<')}
ADDRESS_WORDS = 8


class KernelBuilder:
    def __init__(self):
        self.instrs = []
        self.ops = []          # (engine, slot, reads, writes)
        self.ptr = 0

    # -- scratch --

    def alloc(self, n=1):
        a = self.ptr
        self.ptr += n
        assert self.ptr <= SCRATCH_SIZE, f'out of scratch: {self.ptr} > {SCRATCH_SIZE}'
        return a

    def op(self, engine, slot, reads=(), writes=()):
        self.ops.append((engine, slot, tuple(reads), tuple(writes)))

    def vec(self, a):
        return range(a, a + VLEN)

    def const(self, value):
        a = self.alloc()
        self.op('load', ('const', a, value % 2 ** 32), (), (a,))
        return a

    def vconst(self, value):
        s = self.const(value)
        v = self.alloc(VLEN)
        self.op('valu', ('vbroadcast', v, s), (s,), self.vec(v))
        return v

    def valu(self, o, d, a, b):
        self.op('valu', (o, d, a, b), (*self.vec(a), *self.vec(b)), self.vec(d))

    # -- the kernel --

    def build_kernel(self, forest_height, n_nodes, batch_size, rounds):
        assert batch_size % VLEN == 0
        groups = batch_size // VLEN
        ptrs = {}
        for name, k in (('forest', 4), ('indices', 5), ('values', 6)):
            c = self.const(k)
            ptrs[name] = self.alloc()
            self.op('load', ('load', ptrs[name], c), (c,), (ptrs[name],))
        forest_v = self.alloc(VLEN)
        self.op('valu', ('vbroadcast', forest_v, ptrs['forest']), (ptrs['forest'],), self.vec(forest_v))
        one, two, nodes = self.vconst(1), self.vconst(2), self.vconst(n_nodes)
        stages = []
        for op1, val1, op2, op3, val3 in HASH_STAGES:
            if (op1, op2, op3) in FUSES and HAS_MULTIPLY_ADD:
                stages.append(('fused', self.vconst(1 + 2 ** val3), self.vconst(val1)))
            else:
                stages.append(('plain', op1, self.vconst(val1), op2, op3, self.vconst(val3)))
        offsets = {}
        self.addrs = [self.alloc() for _ in range(ADDRESS_WORDS)]
        self.next_addr = 0
        free = SCRATCH_SIZE - self.ptr - groups   # the offset constants
        pool = max(1, min(groups, 16, (free - 2 * VLEN * groups) // (4 * VLEN)))
        chunk = groups if free >= 2 * VLEN * groups + 4 * VLEN * pool else max(1, (free - 4 * VLEN * pool) // (2 * VLEN))
        temps = [tuple(self.alloc(VLEN) for _ in range(4)) for _ in range(pool)]
        resident = [(self.alloc(VLEN), self.alloc(VLEN)) for _ in range(chunk)]
        for start in range(0, groups, chunk):
            members = list(range(start, min(groups, start + chunk)))
            for slot, g in enumerate(members):
                idx, val = resident[slot]
                if g not in offsets:
                    offsets[g] = self.const(g * VLEN)
                for base, dest in ((ptrs['indices'], idx), (ptrs['values'], val)):
                    a = self.address(base, offsets[g])
                    self.op('load', ('vload', dest, a), (a,), self.vec(dest))
            for _ in range(rounds):
                for slot, g in enumerate(members):
                    idx, val = resident[slot]
                    gather, node, t1, t2 = temps[g % pool]
                    self.valu('+', gather, idx, forest_v)
                    for j in range(VLEN):
                        self.op('load', ('load_offset', node, gather, j), (gather + j,), (node + j,))
                    self.valu('^', val, val, node)
                    for s in stages:
                        if s[0] == 'fused':
                            _, mul, add = s
                            self.op('valu', ('multiply_add', val, val, mul, add),
                                    (*self.vec(val), *self.vec(mul), *self.vec(add)), self.vec(val))
                        else:
                            _, op1, c1, op2, op3, c3 = s
                            self.valu(op1, t1, val, c1)
                            self.valu(op3, t2, val, c3)
                            self.valu(op2, val, t1, t2)
                    self.valu('&', t1, val, one)
                    if HAS_MULTIPLY_ADD:
                        self.op('valu', ('multiply_add', idx, idx, two, one),
                                (*self.vec(idx), *self.vec(two), *self.vec(one)), self.vec(idx))
                    else:
                        self.valu('+', idx, idx, idx)
                        self.valu('+', idx, idx, one)
                    self.valu('+', idx, idx, t1)
                    self.valu('<', t1, idx, nodes)
                    self.valu('*', idx, idx, t1)
            for slot, g in enumerate(members):
                idx, val = resident[slot]
                for base, src in ((ptrs['indices'], idx), (ptrs['values'], val)):
                    a = self.address(base, offsets[g])
                    self.op('store', ('vstore', a, src), (a, *self.vec(src)), ())
        self.instrs = schedule(self.ops)

    def address(self, base, offset):
        a = self.addrs[self.next_addr]   # address words in turn, so few uses wait on one another
        self.next_addr = (self.next_addr + 1) % ADDRESS_WORDS
        self.op('alu', ('+', a, base, offset), (base, offset), (a,))
        return a


def schedule(ops):
    """Greedy list scheduling in program order (the module docstring's last row)."""
    bundles, used = [], []
    last_write, last_read = {}, {}
    full = {e: {} for e in SLOT_LIMITS}   # a skip list: full[e][c] is a later cycle to try

    def first_free(engine, c):
        path = []
        while used_at(c).get(engine, 0) >= SLOT_LIMITS[engine]:
            path.append(c)
            c = full[engine].get(c, c + 1)
        for p in path:
            full[engine][p] = c
        return c

    def used_at(c):
        while len(used) <= c:
            used.append({})
            bundles.append({})
        return used[c]

    for engine, slot, reads, writes in ops:
        c = 0
        for a in reads:
            c = max(c, last_write.get(a, -1) + 1)
        for a in writes:
            c = max(c, last_write.get(a, -1) + 1, last_read.get(a, 0))
        c = first_free(engine, c)
        u = used_at(c)
        u[engine] = u.get(engine, 0) + 1
        bundles[c].setdefault(engine, []).append(slot)
        for a in reads:
            last_read[a] = max(last_read.get(a, 0), c)
        for a in writes:
            last_write[a] = c
    return [b for b in bundles if b]
