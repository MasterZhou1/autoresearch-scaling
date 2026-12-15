"""The agent's Claude Code memory: its auto-memory files in the run's config directory, emptied when a mechanism starts
a session afresh and copied into the records after every turn.

Claude Code keeps its auto-memory in `<config>/projects/<project>/memory/` (in the sandbox `/tmp/claude-home`, on the
host the run's `claude-home/`), and reads it at every session's start, resumed or not. So:

| Mechanism | The memory |
|---|---|
| `independent`, `shared_pool` | kept, as Claude Code keeps it |
| `forgetting`, `population` | emptied before every try of a turn that starts a fresh session (`clear`), so the new session forgets; the turn line's `memory_removed` lists what was removed |

After every try of a turn, the memory is copied to `records/memory/round-<r>/` (`snapshot`; a later try of the round
replaces it), and the turn line's `memory` lists it. The copy:

| Bound | What happens past it |
|---|---|
| a regular file only | a link, or anything else not a regular file or a directory, is listed in `skipped` and not followed |
| `MAX_FILE_BYTES` a file | the file is listed in `skipped` |
| `MAX_FILES` files, `MAX_BYTES` in all | the rest are listed in `skipped` |

Paths are relative to the config directory (`projects/-tmp-lab/memory/MEMORY.md`). The turn line's `memory`:
`{snapshot, files: {path: {bytes, sha256}}, skipped: [{path, reason}]}`; `memory_removed`: `[{path, bytes}]`, or null
under a mechanism that keeps the memory or a turn that resumes its session.
"""
from __future__ import annotations

import hashlib
import os
import shutil
import stat
from pathlib import Path

MAX_FILES = 200
MAX_FILE_BYTES = 1 << 20
MAX_BYTES = 8 << 20
SNAPSHOTS = 'memory'   # below the run's records/


def memory_dirs(home: Path) -> list[Path]:
    """Every `projects/<project>/memory/` under the config directory that is a directory, not a link, all the way
    down from `home`."""
    projects = Path(home) / 'projects'
    if not _real_dir(projects):
        return []
    return sorted(p / 'memory' for p in projects.iterdir() if _real_dir(p) and _real_dir(p / 'memory'))


def _real_dir(path: Path) -> bool:
    try:
        return stat.S_ISDIR(os.lstat(path).st_mode)
    except FileNotFoundError:
        return False


def clear(home: Path) -> list[dict]:
    """Empty every memory directory, keeping the directory; what was removed, `{path, bytes}` per file or link. A link
    is removed as a link, never followed."""
    home = Path(home)
    removed = []

    def empty(d: Path) -> None:
        for entry in sorted(os.scandir(d), key=lambda x: x.name):
            path = Path(entry.path)
            if entry.is_dir(follow_symlinks=False):
                empty(path)
                path.rmdir()
            else:
                removed.append({'path': str(path.relative_to(home)), 'bytes': entry.stat(follow_symlinks=False).st_size})
                path.unlink()
    for d in memory_dirs(home):
        empty(d)
    return removed


def snapshot(home: Path, dest: Path, rel: str) -> dict:
    """Copy the memory into `dest` (replacing it), within the bounds; the turn line's `memory`. `rel` is `dest` as the
    line names it."""
    home, dest = Path(home), Path(dest)
    files, skipped, total = {}, [], 0
    tmp = dest.with_name(dest.name + '.tmp')
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    for d in memory_dirs(home):
        for root, dirs, names in os.walk(d, followlinks=False):
            for name in sorted(dirs):
                if os.path.islink(os.path.join(root, name)):
                    skipped.append({'path': str(Path(root, name).relative_to(home)), 'reason': 'link'})
            dirs[:] = sorted(n for n in dirs if not os.path.islink(os.path.join(root, n)))
            for name in sorted(names):
                path = Path(root, name)
                path_rel = str(path.relative_to(home))
                st = os.lstat(path)
                if not stat.S_ISREG(st.st_mode):
                    skipped.append({'path': path_rel, 'reason': 'link' if stat.S_ISLNK(st.st_mode) else 'not a file'})
                elif st.st_size > MAX_FILE_BYTES:
                    skipped.append({'path': path_rel, 'reason': f'{st.st_size} bytes, over {MAX_FILE_BYTES}'})
                elif len(files) >= MAX_FILES or total + st.st_size > MAX_BYTES:
                    skipped.append({'path': path_rel, 'reason': f'over {MAX_FILES} files or {MAX_BYTES} bytes'})
                else:
                    fd = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
                    with os.fdopen(fd, 'rb') as f:
                        data = f.read(MAX_FILE_BYTES + 1)[:MAX_FILE_BYTES]
                    out = tmp / path_rel
                    out.parent.mkdir(parents=True, exist_ok=True)
                    out.write_bytes(data)
                    files[path_rel] = {'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()}
                    total += len(data)
    shutil.rmtree(dest, ignore_errors=True)
    tmp.rename(dest)
    return {'snapshot': rel, 'files': files, 'skipped': skipped}


def changes(turns: list[dict]) -> dict[int, list[dict]]:
    """Each round's memory changes, from its last turn line with `memory`, against the memory the round's turn began
    with (the previous round's, or none after `memory_removed`): `{path, change}`, change `added`, `changed` or
    `removed`, in path order. A round whose turn lines have no `memory` (written before snapshots) is absent."""
    out: dict[int, list[dict]] = {}
    before: dict = {}
    by_round: dict[int, list[dict]] = {}
    for t in turns:
        by_round.setdefault(t.get('round'), []).append(t)
    for r in sorted(k for k in by_round if k is not None):
        tries = by_round[r]
        last = next((t for t in reversed(tries) if t.get('memory') is not None), None)
        if last is None:
            continue
        start = {} if any(t.get('memory_removed') is not None for t in tries) else before
        after = last['memory'].get('files') or {}
        diff = []
        for path in sorted(set(start) | set(after)):
            if path not in start:
                diff.append({'path': path, 'change': 'added'})
            elif path not in after:
                diff.append({'path': path, 'change': 'removed'})
            elif start[path].get('sha256') != after[path].get('sha256'):
                diff.append({'path': path, 'change': 'changed'})
        out[r] = diff
        before = after
    return out
