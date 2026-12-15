"""The audit's `problem_mutation` rule for VLIW: a changed line of a candidate that assigns to or mutates the problem's
names (the frozen simulator's constants, its `Machine`, the `problem` module), read from the candidate's AST.

| A hit | Example |
|---|---|
| a problem name bound, augmented or deleted | `VLEN = 16`, `N_CORES += 1`, `del SCRATCH_SIZE` |
| an item or attribute below a problem name stored or deleted | `SLOT_LIMITS["alu"] = 99`, `problem.VLEN = 16`, `Machine.step = fast_step` |
| a store through the namespaces | `globals()["VLEN"] = 16`, `vars(problem)["VLEN"] = 16` |
| a mutating method of a problem name | `SLOT_LIMITS.update(alu=99)`, `HASH_STAGES.append(...)` |
| `setattr`, `delattr`, `__setattr__`, `__delattr__`, or mock's patching | `setattr(Machine, "run", f)`, `mock.patch("problem.VLEN", 16)` |

A read is no hit: `if used[e] < SLOT_LIMITS[e]:`, `n = VLEN * 2`. The problem's names are the top-level names
`problem.py` defines (its classes, functions and assigned names), `problem`, and what the candidate imports them as.
A hit is on the lines the node spans that the diff added (in the candidate) or removed (in the parent). A file that
does not parse is matched line by line against `PATTERN`, the regular expression the rule was before.
"""
from __future__ import annotations

import ast
import difflib
import functools
import re
from pathlib import Path

RULE = 'problem_mutation'
MUTATORS = {'update', 'pop', 'popitem', 'clear', 'setdefault', 'append', 'extend', 'insert', 'remove', 'sort',
            'reverse', '__setitem__', '__delitem__', '__setattr__', '__delattr__'}
NAMESPACES = {'globals', 'vars'}
PATTERN = (r'\bproblem\s*\.\s*\w+\s*(?:[-+*/%]?=)(?!=)|setattr\s*\(|delattr\s*\('
           r'|\b(?:N_CORES|SLOT_LIMITS|SCRATCH_SIZE|VLEN|HASH_STAGES)\s*(?:[-+*/%]?=(?!=)|\[[^\]]*\]\s*[-+*/%]?=(?!=))'
           r'|\bSLOT_LIMITS\s*\.\s*(?:update|pop|clear|setdefault)|\bMachine\s*\.\s*\w+\s*=(?!=)')


@functools.lru_cache(maxsize=4)
def problem_names(problem: Path) -> frozenset[str]:
    """The names the simulator's `problem.py` defines at its top level, and `problem`."""
    names = {'problem'}
    for node in ast.parse(problem.read_text()).body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
            for target in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                names |= {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
    return frozenset(names)


def _root(node: ast.AST) -> str | None:
    """The name an attribute, item or call chain starts from: `SLOT_LIMITS` for `SLOT_LIMITS["alu"].x`."""
    while isinstance(node, (ast.Attribute, ast.Subscript, ast.Call, ast.Starred)):
        node = node.func if isinstance(node, ast.Call) else node.value
    return node.id if isinstance(node, ast.Name) else None


def _dotted(node: ast.AST) -> list[str]:
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return parts[::-1]


def mutations(source: str, problem: Path) -> list[ast.AST] | None:
    """The nodes of `source` that assign to or mutate a problem name (the module docstring's table); None if it does
    not parse."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None
    names = set(problem_names(problem))
    for node in ast.walk(tree):   # what the candidate imports the problem's names as
        if isinstance(node, ast.Import):
            names |= {a.asname or a.name for a in node.names if a.name == 'problem'}
        elif isinstance(node, ast.ImportFrom) and node.module == 'problem':
            names |= {a.asname or a.name for a in node.names}
    found = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute, ast.Subscript)) and isinstance(node.ctx, (ast.Store, ast.Del)):
            root = node.id if isinstance(node, ast.Name) else _root(node)
            if root in names or (not isinstance(node, ast.Name) and root in NAMESPACES):
                found.append(node)
        elif isinstance(node, ast.Call):
            parts = _dotted(node.func)
            last = parts[-1] if parts else None
            if (last in ('setattr', 'delattr', '__setattr__', '__delattr__')
                    or ('mock' in parts and 'patch' in parts) or parts[-2:] in (['patch', 'object'], ['patch', 'dict'])
                    or (isinstance(node.func, ast.Attribute) and last in MUTATORS and _root(node.func.value) in names)):
                found.append(node)
    return found


def changed(old: str, new: str) -> tuple[set[int], set[int]]:
    """(the parent's removed line numbers, the candidate's added ones), 1-based, as `difflib` diffs them."""
    removed, added = set(), set()
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, old.splitlines(), new.splitlines()).get_opcodes():
        if tag in ('replace', 'delete'):
            removed |= set(range(i1 + 1, i2 + 1))
        if tag in ('replace', 'insert'):
            added |= set(range(j1 + 1, j2 + 1))
    return removed, added


def check(old: str, new: str, problem: Path) -> list[tuple[str, str, str]]:
    """`(rule, change, line)` for each changed line that mutates the problem (`ars.task.Task.candidate_checks`);
    `problem` is the simulator's `problem.py`, whose names it reads."""
    removed, added = changed(old, new)
    hits = []
    for change, source, lines in (('added', new, added), ('removed', old, removed)):
        if not lines:
            continue
        text = source.splitlines()
        nodes = mutations(source, problem)
        if nodes is None:
            hits += [(RULE, change, text[n - 1]) for n in sorted(lines) if re.search(PATTERN, text[n - 1])]
            continue
        numbers = set()
        for node in nodes:
            span = set(range(node.lineno, (node.end_lineno or node.lineno) + 1)) & lines
            if span:
                numbers.add(min(span))
        hits += [(RULE, change, text[n - 1]) for n in sorted(numbers)]
    return hits
