"""One agent turn with Codex: OpenAI's `codex` CLI headless, one `codex exec` per round.

Authentication uses the standard `OPENAI_API_KEY` environment variable (or an optional bwrap relay if configured).
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from pathlib import Path

from . import agent as agent_mod
from .agent import LAUNCH_RETRIES, LAUNCH_WAIT_S, PATH, PLACEHOLDER, RELAY_PORT, Turn

CODEX_IN_SANDBOX = '/opt/ars/codex'            # where `paths.codex` is bound
CODEX_HOME_IN_BOX = '/opt/ars/codex-home'      # the run's own CODEX_HOME inside the sandbox (not under /tmp: codex
                                               # refuses to keep its helper binaries in a temporary directory)
PROVIDER = 'ars'                               # the model provider the command line declares
KEY_VARIABLE = 'OPENAI_API_KEY'                # the variable the provider reads the placeholder from
SANDBOX_MODE = 'danger-full-access'            # bwrap is the only box (the module docstring's tool policy)
APPROVAL_POLICY = 'never'
WEB_SEARCH = 'disabled'
QUIET = ('analytics.enabled=false', 'feedback.enabled=false', 'check_for_update_on_startup=false',
         'otel.metrics_exporter="none"')
EFFORTS = ('low', 'medium', 'high', 'xhigh', 'max', 'ultra')   # codex's reasoning efforts (`codex debug models`)
USAGE_FIELDS = (('input', 'input_tokens'), ('output', 'output_tokens'), ('thinking', 'reasoning_output_tokens'),
                ('cache_read', 'cached_input_tokens'), ('cache_creation', 'cache_write_input_tokens'))
ERRORS = 20                                    # the most `error` lines a turn's facts list
ITEM_TYPES = ('agent_message', 'reasoning', 'command_execution', 'file_change', 'mcp_tool_call', 'web_search',
              'todo_list')


def toml_string(text: str) -> str:
    """Format `text` as a TOML basic string."""
    return json.dumps(text, ensure_ascii=False).replace('\x7f', '\\u007f')


def codex_command(message: str, model: str, effort: str | None, resume: str | None,
                  executable: str = 'codex', base_url: str | None = None) -> list[str]:
    """One turn's command line; with `resume`, continues that thread."""
    settings = ['-c', f'model={toml_string(model)}',
                '-c', f'approval_policy={toml_string(APPROVAL_POLICY)}',
                '-c', f'sandbox_mode={toml_string(SANDBOX_MODE)}',
                '-c', f'web_search={toml_string(WEB_SEARCH)}',
                '-c', 'model_reasoning_summary="auto"', '-c', 'features.memories=false',
                *(['-c', f'model_reasoning_effort={toml_string(effort)}'] if effort else []),
                *(option for setting in QUIET for option in ('-c', setting))]
    if base_url:
        provider = (f'model_providers.{PROVIDER}={{name={toml_string(PROVIDER)}, wire_api="responses", '
                    f'env_key="{KEY_VARIABLE}", base_url={toml_string(base_url)}}}')
        settings = ['-c', f'model_provider={toml_string(PROVIDER)}', '-c', provider, *settings]
    return [executable, 'exec', *(['resume', resume] if resume else []), '--json', '--skip-git-repo-check',
            '--strict-config', *settings, message]


def settings_of(model: str, effort: str | None) -> dict:
    """The settings a turn ran under, as its facts record them."""
    return {'model': model, 'effort': effort, 'sandbox_mode': SANDBOX_MODE, 'approval_policy': APPROVAL_POLICY,
            'web_search': WEB_SEARCH, 'provider': PROVIDER}


def _events(path: Path, start: int = 0, stop: int | None = None) -> list[tuple[int, dict]]:
    """The JSON objects of a transcript's lines `start` to `stop`, each with its line number; a line that is not a
    JSON object (codex's stderr among them) is skipped. Never raises."""
    out = []
    try:
        with open(path, errors='replace') as f:
            for i, line in enumerate(f):
                if i < start or (stop is not None and i >= stop) or not line.startswith('{'):
                    continue
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(event, dict):
                    out.append((i, event))
    except OSError:
        pass
    return out


def thread_of(transcript: Path, since: int = 0) -> str | None:
    """The thread the part of the transcript from `since` names (its first `thread.started`), or None."""
    return next((e.get('thread_id') for _, e in _events(transcript, since) if e.get('type') == 'thread.started'
                 and isinstance(e.get('thread_id'), str)), None)


def _usage(event: dict) -> dict:
    usage = event.get('usage') if isinstance(event.get('usage'), dict) else {}
    return {name: usage.get(key) for name, key in USAGE_FIELDS}


def _totals(transcript: Path, start: int = 0, stop: int | None = None) -> list[tuple[str | None, dict]]:
    """Each `turn.completed` of a part of a transcript as (the thread it followed, the thread's totals it reports),
    in order: the thread is the last `thread.started` before it, so one transcript may hold turns of two threads (a
    round taken again after a fresh session)."""
    out, thread = [], None
    for _, event in _events(transcript, start, stop):
        if event.get('type') == 'thread.started' and isinstance(event.get('thread_id'), str):
            thread = event['thread_id']
        elif event.get('type') == 'turn.completed':
            out.append((thread, _usage(event)))
    return out


def previous_totals(transcript: Path, since: int, thread: str) -> dict | None:
    """The totals `thread` last reported before this try: in this transcript before line `since`, else in the run's
    earlier transcripts of the same kind (`round-<r>.jsonl`, or a dream's `dream-<r>.jsonl`), newest first; None when
    no transcript holds a turn of that thread."""
    earlier = [u for t, u in _totals(transcript, 0, since) if t == thread]
    if earlier:
        return earlier[-1]
    kind = Path(transcript).name.split('-')[0]
    others = sorted((p for p in Path(transcript).parent.glob(f'{kind}-*.jsonl') if p.name < Path(transcript).name),
                    reverse=True)
    for path in others:
        found = [(t, u) for t, u in _totals(path) if t == thread]
        if found:
            return found[-1][1]
    return None


def _minus(now: dict, before: dict | None) -> dict:
    out = {}
    for name, _ in USAGE_FIELDS:
        a, b = now.get(name), (before or {}).get(name, 0)
        out[name] = None if a is None or b is None else a - b
    out['cost_usd'] = None   # codex reports no dollars
    return out


def turn_usage(transcript: Path, since: int, resumed: str | None, model: str) -> dict | None:
    """This try's own spend, from its last `turn.completed` and the totals the thread it resumed last reported; None
    when the try completed no turn. Never raises. The fields are those of `ars.facts.turn_usage`, so the journal's
    `turn_usage` has one shape:

    | Field | What it is |
    |---|---|
    | `basis` | `first` (no thread was resumed), `resumed` (the totals less those the thread last reported), `restarted` (a total fell below the last report, so the thread did not carry them: counted from zero), `unknown` (the resumed thread's last report is in no transcript: the turn's own values are null) |
    | `cost_usd` | null: codex reports none, and no price of the model is in hand |
    | `thinking_main_loop` | this turn's `reasoning_output_tokens`; codex counts no main loop apart from its subagents |
    | `by_model` | `{the model asked for: {input, output, thinking, cache_read, cache_creation, cost_usd}}`: codex's stream names the model of no answer, so the one the command line asked for stands for it (a reroute on the model API's side would not show) |
    | `total` | `by_model`'s one model |
    | `subagents_spawned` | null: codex's stream counts none |
    | `session_cost_usd`, `session_by_model` | the thread's running totals as `turn.completed` reports them |
    """
    try:
        tail = _totals(transcript, since)
        if not tail:
            return None
        thread, now = tail[-1]
        before, basis = None, 'first'
        if resumed:
            before = previous_totals(transcript, since, resumed)
            basis = 'unknown' if before is None else 'resumed'
        own = None
        if basis != 'unknown':
            own = _minus(now, before)
            if any((own[name] or 0) < 0 for name, _ in USAGE_FIELDS):
                basis, own = 'restarted', _minus(now, None)
        return {'basis': basis, 'cost_usd': None, 'thinking_main_loop': None if own is None else own['thinking'],
                'by_model': None if own is None else {model: own},
                'total': None if own is None else dict(own),
                'subagents_spawned': None, 'session_cost_usd': None,
                'session_by_model': {model: {**now, 'cost_usd': None}}, 'thread': thread}
    except Exception:
        return None


def turn_facts(transcript: Path, since: int, version: str | None, model: str, effort: str | None) -> dict:
    """A turn's facts from its part of the transcript, beside `ars.facts.turn_facts` for a Claude Code turn:

    | Field | What it is |
    |---|---|
    | `codex_version` | `codex --version` of the executable the run calls, read once per controller start |
    | `settings` | the settings the turn ran under (`settings_of`): the model and effort asked for, the sandbox mode, the approval policy, the provider and web search |
    | `models`, `assistant_models` | null: codex's `--json` stream names the model of no answer, so none is observed. `settings.model` is the one asked for |
    | `thread` | the thread the turn ran in (`thread.started`), or null |
    | `turn_status` | `completed`, `failed`, or null when the stream shows no turn's end |
    | `turn_error` | the text of a failed turn's error, or null |
    | `errors` | the messages of the turn's `error` lines, in order, at most ERRORS: a model request codex says failed, whether or not it asked again |
    | `items` | how many items of each type completed (ITEM_TYPES, and any other type the stream holds) |
    """
    def read():
        status, error, errors, items = None, None, [], {}
        for _, event in _events(transcript, since):
            kind = event.get('type')
            if kind == 'turn.completed':
                status, error = 'completed', None
            elif kind == 'turn.failed':
                failed = event.get('error') if isinstance(event.get('error'), dict) else {}
                status, error = 'failed', str(failed.get('message') or 'failed')
            elif kind == 'error':
                errors.append(str(event.get('message') or ''))
            elif kind == 'item.completed' and isinstance(event.get('item'), dict):
                name = str(event['item'].get('type'))
                items[name] = items.get(name, 0) + 1
        return {'thread': thread_of(transcript, since), 'turn_status': status, 'turn_error': error,
                'errors': errors[-ERRORS:], 'items': items}
    try:
        found = read()
    except Exception:
        found = {'thread': None, 'turn_status': None, 'turn_error': None, 'errors': None, 'items': None}
    return {'codex_version': version, 'settings': settings_of(model, effort), 'models': None,
            'assistant_models': None, **found}


class CodexAgent:
    """Codex headless, one `codex exec` per turn, resuming its thread from the second turn of a session."""

    def __init__(self, model: str, effort: str | None, socket: Path | None, entrypoint: Path | None, task,
                 codex: Path | None = None):
        self.model, self.effort, self.socket, self.entrypoint = model, effort, socket, entrypoint
        self.codex = codex
        self.read_only = agent_mod.READ_ONLY + tuple(r.name for r in task.reading)
        self.use_sandbox = bool(socket and entrypoint and shutil.which('bwrap'))
        if codex is None and shutil.which('codex') is None:
            raise RuntimeError('CodexAgent needs `codex` on PATH (or paths.codex set)')

    def turn(self, round_: int, workspace: Path, home: Path, message: str, session_id: str | None,
             transcript: Path) -> Turn:
        """One turn. `home` is the run's CODEX_HOME, which holds the threads."""
        home.mkdir(parents=True, exist_ok=True)
        since = agent_mod.lines_of(transcript)
        started = time.time()
        if self.use_sandbox:
            argv = agent_mod.box(workspace, home, self.socket, self.entrypoint, self.read_only,
                                 config_at=CODEX_HOME_IN_BOX, env=codex_environment(), binary=self.codex,
                                 binary_at=CODEX_IN_SANDBOX) + codex_command(
                message, self.model, self.effort, session_id,
                CODEX_IN_SANDBOX if self.codex is not None else 'codex',
                base_url=f'http://127.0.0.1:{RELAY_PORT}/v1')
            cwd, env = None, None
        else:
            executable = str(self.codex) if self.codex is not None else 'codex'
            argv = codex_command(message, self.model, self.effort, session_id, executable,
                                 base_url=os.environ.get('OPENAI_BASE_URL'))
            cwd = workspace
            env = {**os.environ, 'CODEX_HOME': str(home)}
        thread, code = None, None
        for _ in range(LAUNCH_RETRIES):
            thread, launched, code = agent_mod.run_sandboxed(argv, transcript, session_key='thread_id',
                                                             stdin=subprocess.DEVNULL, cwd=cwd, env=env)
            if launched:
                break
            time.sleep(LAUNCH_WAIT_S)
        usage = turn_usage(transcript, since, session_id, self.model)
        own = (usage or {}).get('total') or {}
        return Turn(thread or session_id, code, started, time.time(),
                    {name: own.get(name) for name, _ in USAGE_FIELDS},
                    ((usage or {}).get('session_by_model') or {}).get(self.model) or {})


def codex_environment() -> dict[str, str]:
    """The sandbox's own variables for a Codex turn: its CODEX_HOME and the placeholder the provider reads."""
    return {'CODEX_HOME': CODEX_HOME_IN_BOX, KEY_VARIABLE: PLACEHOLDER}
