"""Environment and turn facts attached to worker results and agent journal entries.

Each fact is read once at runtime and recorded alongside the corresponding result or turn. Unreadable facts default to
`None` and never interrupt a run.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
NVIDIA_PROC = Path('/proc/driver/nvidia')
KERNEL_VERSION = re.compile(r'.*?Kernel Module\s+(\S+)')
NVIDIA_VERSION = NVIDIA_PROC / 'version'
VERSION_TIMEOUT_S = 30
RATE_LIMIT_EVENTS = 20


def code_files(tree: Path = REPO) -> dict[str, str]:
    """SHA-256 digests of source files under `ars/` and `tasks/`."""
    out = {}
    for root_name in ('ars', 'tasks'):
        root = Path(tree) / root_name
        if not root.is_dir():
            continue
        for p in sorted(root.rglob('*')):
            if p.is_file() and '__pycache__' not in p.parts and not p.name.endswith('.pyc'):
                out[p.relative_to(tree).as_posix()] = hashlib.sha256(p.read_bytes()).hexdigest()
    return out


def code_digest(files: dict[str, str]) -> str:
    """Combined SHA-256 over the sorted `(path, hash)` pairs."""
    h = hashlib.sha256()
    for name in sorted(files):
        h.update(f'{name}\0{files[name]}\n'.encode())
    return h.hexdigest()


def _safe(read, *args):
    try:
        return read(*args)
    except Exception:
        return None


def proc_ok() -> bool:
    """Whether this container's /proc still lists processes and has /proc/self: the site's fault clears it
    (docs/harness.md, "GPU workers")."""
    try:
        return os.path.isdir('/proc/self') and any(name.isdigit() for name in os.listdir('/proc'))
    except OSError:
        return False


def nvidia_kernel_module(path: Path = NVIDIA_VERSION) -> str | None:
    """The NVIDIA kernel module's version from its /proc file, or None."""
    def read():
        lines = Path(path).read_text(errors='replace').splitlines()
        match = KERNEL_VERSION.match(lines[0]) if lines else None
        return match.group(1) if match else None
    return _safe(read)


def cuda_device(device: str) -> dict | None:
    """`{name, uuid}` of CUDA device 0 (the worker's one GPU) as torch reports it, or None on CPU or failure."""
    if device != 'cuda':
        return None

    def read():
        import torch
        props = torch.cuda.get_device_properties(0)
        uuid = getattr(props, 'uuid', None)
        return {'name': props.name, 'uuid': None if uuid is None else str(uuid)}
    return _safe(read)


def env_lock_sha256(prefix: str | None = None) -> str | None:
    def read():
        return hashlib.sha256((Path(prefix or sys.prefix) / 'project' / 'uv.lock').read_bytes()).hexdigest()
    return _safe(read)


def torch_version() -> str | None:
    """torch's version when this process has imported it (a GPU worker's runner has); None in a CPU worker, which
    never imports it."""
    torch = sys.modules.get('torch')
    return getattr(torch, '__version__', None) if torch is not None else None


def data_identity() -> dict | None:
    """The worker's data directory and its root's manifest's sha256, or None without ARS_DATA_DIR."""
    data = os.environ.get('ARS_DATA_DIR')
    if not data:
        return None
    manifest = Path(data).parent / 'manifest.json'
    return {'dir': data, 'manifest_sha256': _safe(lambda: hashlib.sha256(manifest.read_bytes()).hexdigest())}


def worker_facts(device: str, tree: Path = REPO) -> tuple[dict, dict | None]:
    """(the facts a worker attaches to each result, its code's file hashes), read now."""
    files = _safe(code_files, tree)
    facts = {'host': _safe(lambda: os.uname().nodename), 'pid': os.getpid(), 'cuda_device': cuda_device(device),
             'nvidia_kernel_module': nvidia_kernel_module(), 'torch': torch_version(),
             'python': _safe(platform.python_version), 'env_lock_sha256': env_lock_sha256(),
             'code_tree': str(tree), 'code_sha256': _safe(code_digest, files) if files is not None else None,
             'pin_commit': None, 'data': _safe(data_identity)}
    return facts, files


def write_worker_facts(state: Path, facts: dict, files: dict | None) -> None:
    """`<state>/facts.json`: the facts and the file hashes, replaced at each start. A failure to write is ignored."""
    try:
        tmp = Path(state) / 'facts.json.tmp'
        tmp.write_text(json.dumps({'facts': facts, 'code_files': files}, indent=1) + '\n')
        os.replace(tmp, Path(state) / 'facts.json')
    except OSError:
        pass


def claude_code_version(path: str | None = None) -> str | None:
    """`claude --version`'s first line for the executable at `path`, else for `claude` on the sandbox's PATH
    (`ars.agent.PATH`), or None."""
    return _version('claude', path)


def codex_version(path: str | None = None) -> str | None:
    """`codex --version`'s first line (`codex-cli <version>`) for the executable at `path`, else for `codex` on the
    sandbox's PATH, or None. It is read with a CODEX_HOME of its own, so the host's `~/.codex` is never touched."""
    return _version('codex', path)


def _version(program: str, path: str | None) -> str | None:
    def read():
        import tempfile
        from .agent import PATH
        exe = path or shutil.which(program, path=PATH)
        if exe is None:
            return None
        with tempfile.TemporaryDirectory(prefix='ars-version-') as home:
            r = subprocess.run([exe, '--version'], capture_output=True, text=True, timeout=VERSION_TIMEOUT_S,
                               stdin=subprocess.DEVNULL, env={**os.environ, 'CODEX_HOME': home})
        line = (r.stdout.strip().splitlines() or [''])[0].strip()
        return (line or None) if r.returncode == 0 else None
    return _safe(read)


# Claude Code's stream-json lines for a request the API refused, and the `kind` the turn facts give each.
REFUSAL_LINES = {'model_refusal_fallback': 'fallback', 'model_refusal_no_fallback': 'refused'}


def turn_facts(transcript: Path, since: int, claude_version: str | None) -> dict:
    """A turn's facts from its part of the transcript (lines from `since` on): the table's fields."""
    def read():
        models, assistant, refusals, version = set(), set(), [], None
        with open(transcript, errors='replace') as f:
            for i, line in enumerate(f):
                if i < since or not line.startswith('{'):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get('type') == 'system' and event.get('subtype') == 'init' and version is None:
                    version = event.get('claude_code_version')
                if event.get('type') == 'result' and isinstance(event.get('modelUsage'), dict):
                    models.update(str(m) for m in event['modelUsage'])
                if event.get('type') == 'assistant' and isinstance(event.get('message'), dict) \
                        and event['message'].get('model'):
                    assistant.add(str(event['message']['model']))
                kind = REFUSAL_LINES.get(event.get('subtype')) if event.get('type') == 'system' else None
                if kind:
                    refusals.append({'kind': kind, 'original_model': event.get('original_model'),
                                     'fallback_model': event.get('fallback_model'),
                                     'category': event.get('api_refusal_category'),
                                     'request_id': event.get('request_id'), 'scope': event.get('scope')})
        return {'models': sorted(models), 'assistant_models': sorted(assistant), 'refusals': refusals,
                'transcript_claude_code_version': version}
    found = _safe(read) or {'models': None, 'assistant_models': None, 'refusals': None,
                            'transcript_claude_code_version': None}
    return {'claude_code_version': claude_version, **found}


def rate_limits(transcript: Path, since: int) -> list[dict]:
    """The try's rate-limit events (the module docstring's table); empty when there are none. Never raises."""
    def read():
        out = []
        with open(transcript, errors='replace') as f:
            for i, line in enumerate(f):
                if i < since or '"rate_limit_event"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                info = event.get('rate_limit_info') if isinstance(event, dict) else None
                if not isinstance(info, dict):
                    continue
                at = info.get('resetsAt')
                entry = {'type': info.get('rateLimitType'), 'status': info.get('status'),
                         'utilization': info.get('utilization'),
                         'resets_at': _iso(at) if isinstance(at, (int, float)) else None, 'resets_at_unix': at,
                         'overage_status': info.get('overageStatus'), 'using_overage': info.get('isUsingOverage'),
                         'windows': info.get('unifiedWindows')}
                if entry not in out:
                    out.append(entry)
        return out[-RATE_LIMIT_EVENTS:]
    return _safe(read) or []


def _iso(t: float) -> str:
    from .journal import iso
    return iso(t)


# ---------------------------------------------------------------------------
# A turn's own spend
# ---------------------------------------------------------------------------

# A result line's `modelUsage` fields, as the journal names them. Claude Code 2.1.318's `total_cost_usd` and
# `modelUsage` are the session's running totals, carried over `--resume` (read off the stage-1 transcripts: round 2's
# modelUsage less round 1's is round 2's `usage`), while `usage` is this process's main loop only.
MODEL_FIELDS = (('input', 'inputTokens'), ('output', 'outputTokens'), ('thinking', 'thinkingTokens'),
                ('cache_read', 'cacheReadInputTokens'), ('cache_creation', 'cacheCreationInputTokens'),
                ('cost_usd', 'costUSD'))


def _results(path: Path, until: int | None = None) -> list[dict]:
    out = []
    try:
        with open(path, errors='replace') as f:
            for i, line in enumerate(f):
                if until is not None and i >= until:
                    break
                if '"result"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get('type') == 'result':
                    out.append(event)
    except OSError:
        pass
    return out


def previous_result(transcript: Path, since: int, session: str) -> dict | None:
    """The last result line of session `session` before this try: in this transcript before line `since`, else in the
    run's earlier transcripts of the same kind (`round-<r>.jsonl`, or a native run's `launch-<n>.jsonl`), newest
    first."""
    for event in reversed(_results(transcript, since)):
        if event.get('session_id') == session:
            return event
    kind = Path(transcript).name.split('-')[0]
    earlier = sorted((p for p in Path(transcript).parent.glob(f'{kind}-*.jsonl') if p.name < Path(transcript).name),
                     reverse=True)
    for path in earlier:
        for event in reversed(_results(path)):
            if event.get('session_id') == session:
                return event
    return None


def _by_model(result: dict) -> dict:
    usage = result.get('modelUsage')
    if not isinstance(usage, dict):
        return {}
    return {str(m): {name: (v.get(key) if isinstance(v, dict) else None) for name, key in MODEL_FIELDS}
            for m, v in usage.items()}


def _minus(now: dict, before: dict) -> dict:
    out = {}
    for name, _ in MODEL_FIELDS:
        a, b = now.get(name), before.get(name, 0) if before else 0
        out[name] = None if a is None or b is None else a - b
    return out


def _total(by_model: dict) -> dict:
    out = {}
    for name, _ in MODEL_FIELDS:
        values = [m.get(name) for m in by_model.values()]
        out[name] = None if not values or any(v is None for v in values) else sum(values)
    return out


def turn_usage(transcript: Path, since: int, resumed: str | None) -> dict | None:
    """This try's own spend, from its result line and the last result of the session it resumed; None when the try
    wrote no result line. Never raises.

    | Field | What it is |
    |---|---|
    | `basis` | `first` (no session was resumed: the totals are the turn's own), `resumed` (the totals less the resumed session's last result), `restarted` (a total fell below the last result's, so the session did not carry them: counted from zero), `unknown` (the resumed session's last result is not in the transcripts: the turn's own values are null) |
    | `cost_usd` | this turn's own cost, by `total_cost_usd` |
    | `thinking_main_loop` | the result's `usage.output_tokens_details.thinking_tokens`: the main loop's thinking tokens; null when the stream does not give it |
    | `by_model` | each model's own `input`, `output`, `thinking`, `cache_read`, `cache_creation`, `cost_usd` this turn, subagents' models included (a field the stream does not give is null) |
    | `total` | `by_model` summed per field (null when any model lacks it) |
    | `subagents_spawned` | the result's `subagent_stats.spawned` |
    | `session_cost_usd`, `session_by_model` | the running totals as the result reports them |
    """
    def read():
        tail = _results_from(transcript, since)
        if not tail:
            return None
        result = tail[-1]
        now, cost = _by_model(result), result.get('total_cost_usd')
        before, before_cost, basis = {}, 0.0, 'first'
        if resumed:
            prev = previous_result(transcript, since, resumed)
            if prev is None:
                basis = 'unknown'
            else:
                before, before_cost, basis = _by_model(prev), prev.get('total_cost_usd') or 0.0, 'resumed'
        own = None
        if basis != 'unknown':
            own = {m: _minus(v, before.get(m, {})) for m, v in now.items()}
            fell = (cost is not None and cost < before_cost - 1e-12) or any(
                (x.get(name) or 0) < 0 for x in own.values() for name, _ in MODEL_FIELDS)
            if fell:
                basis, own = 'restarted', {m: _minus(v, {}) for m, v in now.items()}
                before_cost = 0.0
        details = (result.get('usage') or {}).get('output_tokens_details')
        stats = result.get('subagent_stats')
        return {'basis': basis,
                'cost_usd': None if own is None or cost is None else cost - before_cost,
                'thinking_main_loop': details.get('thinking_tokens') if isinstance(details, dict) else None,
                'by_model': own, 'total': None if own is None else _total(own),
                'subagents_spawned': stats.get('spawned') if isinstance(stats, dict) else None,
                'session_cost_usd': cost, 'session_by_model': now}
    return _safe(read)


def _results_from(path: Path, since: int) -> list[dict]:
    out = []
    try:
        with open(path, errors='replace') as f:
            for i, line in enumerate(f):
                if i < since or '"result"' not in line:
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict) and event.get('type') == 'result':
                    out.append(event)
    except OSError:
        pass
    return out
