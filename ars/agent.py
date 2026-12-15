"""One agent turn: headless Claude Code (direct or optionally sandboxed), or a deterministic stub agent for tests.

Codex turns share the same runner utilities (`run_sandboxed`) and live in `ars.codex`.
Authentication uses standard environment variables (`ANTHROPIC_API_KEY` for Claude Code, `OPENAI_API_KEY` for Codex).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

LAB = '/tmp/lab'   # the workspace inside the sandbox
CONFIG = '/tmp/claude-home'   # the run's own Claude Code config directory inside the sandbox
SOCKET = '/tmp/proxy/model.sock'
RELAY = '/tmp/ars/entrypoint.py'
RELAY_PORT = 18080   # the sandbox has a network namespace of its own, so any port is free
PLACEHOLDER = 'ars-credential-proxy-placeholder'
SYSTEM_DIRS = ('/usr', '/bin', '/sbin', '/lib', '/lib32', '/lib64', '/etc', '/home/linuxbrew')
PATH = '/home/linuxbrew/.linuxbrew/bin:/usr/local/bin:/usr/bin:/bin'
READ_ONLY = ('TASK.md', 'best', 'history', 'results.tsv', 'logs', 'peers', 'pool', 'notes')   # with the task's reading files
LAUNCH_RETRIES = 4
LAUNCH_WAIT_S = 30


@dataclass(frozen=True)
class Turn:
    session_id: str | None
    exit_code: int | None
    started: float
    ended: float
    usage: dict
    session_usage: dict

    @property
    def seconds(self) -> float:
        return self.ended - self.started


CLAUDE_IN_SANDBOX = '/opt/ars/claude'   # where `paths.claude` is bound
BOX_ENV = {'PATH': PATH, 'HOME': '/tmp/home', 'LANG': 'C.UTF-8',
           'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1'}   # every agent's
CLAUDE_ENV = {'CLAUDE_CONFIG_DIR': CONFIG, 'DISABLE_AUTOUPDATER': '1',
              'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1',
              # a refused request stays refused: the spec's model is the model
              'CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK': '1',
              'CLAUDE_CODE_OAUTH_TOKEN': PLACEHOLDER, 'ANTHROPIC_BASE_URL': f'http://127.0.0.1:{RELAY_PORT}'}


def box(workspace: Path, home: Path, socket: Path, entrypoint: Path,
        read_only: tuple[str, ...] = READ_ONLY + ('prepare.py', 'pyproject.toml'), *,
        config_at: str = CONFIG, env: dict[str, str] | None = None,
        binary: Path | None = None, binary_at: str = CLAUDE_IN_SANDBOX) -> list[str]:
    """Optional Linux bwrap command line isolating workspace and agent config behind an external relay socket."""
    argv = ['bwrap', '--clearenv', '--die-with-parent', '--unshare-net', '--unshare-ipc', '--unshare-uts',
            '--new-session']
    argv += ['--tmpfs', '/home']
    for d in SYSTEM_DIRS:
        argv += ['--ro-bind-try', d, d]
    argv += ['--dev', '/dev', '--proc', '/proc', '--tmpfs', '/tmp', '--dir', '/tmp/home',
             '--bind', str(workspace), LAB]
    for name in read_only:
        if (workspace / name).exists():
            argv += ['--ro-bind', str(workspace / name), f'{LAB}/{name}']
    argv += ['--bind', str(home), config_at, '--bind', str(socket), SOCKET, '--ro-bind', str(entrypoint), RELAY,
             '--chdir', LAB]
    if binary is not None:
        argv += ['--ro-bind', str(binary), binary_at]
    for key, value in {**BOX_ENV, **(env if env is not None else CLAUDE_ENV)}.items():
        argv += ['--setenv', key, value]
    return argv + ['--', sys.executable, '-I', '-B', RELAY, '--relay', f'{RELAY_PORT}={SOCKET}', '--']


def sandbox(workspace: Path, home: Path, socket: Path, entrypoint: Path,
            read_only: tuple[str, ...] = READ_ONLY + ('prepare.py', 'pyproject.toml'),
            claude: Path | None = None) -> list[str]:
    """`box` for a Claude Code turn: the run's config directory at `CONFIG` and Claude Code's own variables."""
    return box(workspace, home, socket, entrypoint, read_only, config_at=CONFIG, env=CLAUDE_ENV, binary=claude,
               binary_at=CLAUDE_IN_SANDBOX)


def claude_command(message: str | None, model: str, effort: str | None, resume: str | None,
                   disallowed: tuple[str, ...] = ('WebSearch', 'WebFetch'),
                   tools: tuple[str, ...] | None = None, executable: str = 'claude') -> list[str]:
    """The command line; a `message` None leaves out the positional message, which then goes on stdin
    (`message_on: stdin`)."""
    cmd = [executable, '-p', *([] if message is None else [message]), '--model', model, '--output-format',
           'stream-json', '--verbose', '--dangerously-skip-permissions']
    if tools is not None:
        cmd += ['--tools', ','.join(tools)]
    cmd += ['--disallowedTools', *disallowed]
    if effort:
        cmd += ['--effort', effort]
    if resume:
        cmd += ['--resume', resume]
    return cmd


def run_sandboxed(argv: list[str], transcript: Path, session_key: str = 'session_id',
                  stdin=None, feed: str | None = None, cwd: Path | None = None,
                  env: dict[str, str] | None = None) -> tuple[str | None, bool, int]:
    """Run argv with its stdout and stderr appended to the transcript; (session id, whether the agent started, exit
    code). Started means a JSON line came out."""
    session, started = None, False
    transcript.parent.mkdir(parents=True, exist_ok=True)
    with open(transcript, 'a') as out:
        proc = subprocess.Popen(argv, stdin=stdin if feed is None else subprocess.PIPE, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, cwd=cwd, env=env)
        feeder = None
        if feed is not None:
            feeder = threading.Thread(target=_feed, args=(proc.stdin.buffer, feed.encode('utf-8')), daemon=True)
            feeder.start()
        for line in proc.stdout:
            out.write(line)
            out.flush()
            started = started or line.startswith('{')
            if session is None and f'"{session_key}"' in line:
                try:
                    session = json.loads(line).get(session_key)
                except json.JSONDecodeError:
                    pass
        code = proc.wait()
        if feeder is not None:
            feeder.join()
    return session, started, code


def _feed(pipe, data: bytes) -> None:
    """Write `data` to a process's standard input and close it. A process that ends without reading it all (a
    launch that never started) leaves the rest unwritten: the broken pipe is not an error of the turn."""
    try:
        pipe.write(data)
    except OSError:   # BrokenPipeError
        pass
    finally:
        try:
            pipe.close()
        except OSError:
            pass


def usage_of(transcript: Path, since: int = 0) -> tuple[dict, dict]:
    """(the turn's usage, the session's usage) from the last `result` line at or after line `since` of a transcript;
    zeros and no cost when there is none."""
    usage = {'input': 0, 'cache_read': 0, 'cache_creation': 0, 'output': 0}
    session = {**usage, 'cost_usd': None}
    result = None
    if transcript.exists():
        for i, line in enumerate(open(transcript, errors='replace')):
            if i < since:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(r, dict) and r.get('type') == 'result':
                result = r
    if result is None:
        return usage, session
    u = result.get('usage') or {}
    usage = {'input': u.get('input_tokens') or 0, 'cache_read': u.get('cache_read_input_tokens') or 0,
             'cache_creation': u.get('cache_creation_input_tokens') or 0, 'output': u.get('output_tokens') or 0}
    for m in (result.get('modelUsage') or {}).values():
        session['input'] += m.get('inputTokens') or 0
        session['cache_read'] += m.get('cacheReadInputTokens') or 0
        session['cache_creation'] += m.get('cacheCreationInputTokens') or 0
        session['output'] += m.get('outputTokens') or 0
    session['cost_usd'] = result.get('total_cost_usd')
    return usage, session


def lines_of(path: Path) -> int:
    """How many lines a transcript has now: where a turn's own part of it begins."""
    if not path.exists():
        return 0
    with open(path, 'rb') as f:
        return sum(1 for _ in f)


class ClaudeCodeAgent:
    """Claude Code headless, one process per turn, resuming its session from the second turn.

    Uses standard `ANTHROPIC_API_KEY` directly in `workspace` unless optional bwrap relay paths are configured.
    """

    def __init__(self, model: str, effort: str | None, socket: Path | None, entrypoint: Path | None, task,
                 claude: Path | None = None, message_on: str = 'argv'):
        self.model, self.effort, self.socket, self.entrypoint = model, effort, socket, entrypoint
        self.claude = claude
        self.message_on = message_on
        self.read_only = READ_ONLY + tuple(r.name for r in task.reading)
        self.disallowed, self.tools = task.disallowed_tools, task.allowed_tools
        self.use_sandbox = bool(socket and entrypoint and shutil.which('bwrap'))
        if self.claude is None and shutil.which('claude') is None:
            raise RuntimeError('ClaudeCodeAgent needs `claude` on PATH (or paths.claude set)')

    def turn(self, round_: int, workspace: Path, home: Path, message: str, session_id: str | None,
             transcript: Path) -> Turn:
        """One turn. Retries launches that exit before producing a JSON event."""
        home.mkdir(parents=True, exist_ok=True)
        since = lines_of(transcript)
        started = time.time()
        on_stdin = self.message_on == 'stdin'
        if self.use_sandbox:
            argv = sandbox(workspace, home, self.socket, self.entrypoint, self.read_only, self.claude) + claude_command(
                None if on_stdin else message, self.model, self.effort, session_id, self.disallowed, self.tools,
                CLAUDE_IN_SANDBOX if self.claude is not None else 'claude')
            cwd, env = None, None
        else:
            executable = str(self.claude) if self.claude is not None else 'claude'
            argv = claude_command(None if on_stdin else message, self.model, self.effort, session_id,
                                  self.disallowed, self.tools, executable)
            cwd = workspace
            env = {**os.environ, 'CLAUDE_CONFIG_DIR': str(home), 'DISABLE_AUTOUPDATER': '1',
                   'CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC': '1', 'CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK': '1'}
        session, code = None, None
        for _ in range(LAUNCH_RETRIES):
            session, launched, code = run_sandboxed(argv, transcript, feed=message if on_stdin else None,
                                                    cwd=cwd, env=env)
            if launched:
                break
            time.sleep(LAUNCH_WAIT_S)
        usage, session_usage = usage_of(transcript, since)
        return Turn(session or session_id, code, started, time.time(), usage, session_usage)


class StubAgent:
    """For tests: edits the slots deterministically and writes a stream-json transcript with fake usage.

    Slot i's LR (a line `LR = <number>` in the slot's file) is multiplied by `factors[(i - 1) % len(factors)]`, unless
    `edits` is given. Options, from the spec's `stub` object:

    | Option | Effect |
    |---|---|
    | `factors` | the multipliers, default [2.0, 0.5] |
    | `edits` | instead of the LR: a list of `[old, new]` replacements; slot i of round r makes edit `((r - 1) * k + i - 1) % len(edits)`, at the first place `old` occurs (no edit when it does not) |
    | `adopt_peer` | from round 2, the last slot takes the first peer's best and names it in its description |
    | `plant_round` | in that round, slot 1 gets `plant_code` appended and the transcript a Bash call `plant_command` |
    | `remove_slot_round` | in that round, the last slot's train.py is deleted |
    | `fail` | `{round: n}`: that round's first n tries exit 1 and edit nothing (a failed turn) |
    | `subagent` | the result's modelUsage also names a model `stub-subagent`, as a subagent's spend would |
    | `rate_limit` | a `rate_limit_event` line before the result: `{status, utilization, resetsAt, rateLimitType}` as given |
    | `memory` | each round appends `round <r>` to `notes.md` in the config directory's memory (`projects/-tmp-lab/memory/`, as Claude Code's auto-memory), writes its `MEMORY.md` if missing, and the transcript gets a Write of that path |
    | `say` | `{round: text}`: that round's transcript gets an assistant text block with `text` (the agent's visible words) |

    A turn over a workspace with no slots is a dream turn (`ars.controller`'s `dream`): it writes `NOTES.md` as
    `dream <round>: ` and the ids in history/, after the last note's lines if there was one; or, when its message names
    REVIEW.md, a review turn (`review`): it writes `REVIEW.md` as `review <round>: best <id>; ` and the ids in history/.

    The result line's totals are running totals over the session, as Claude Code's are: `total_cost_usd` 0.01 per
    round so far (0.011 with `subagent`), and in `modelUsage` 10 input, 50 output and 5 thinking tokens per round (the
    subagent's model: 7, 3 and 1).
    """

    def __init__(self, options: dict, editable: str = 'train.py'):
        self.editable = editable
        self.factors = options.get('factors', [2.0, 0.5])
        self.edits = options.get('edits')
        self.adopt_peer = options.get('adopt_peer', False)
        self.plant_round = options.get('plant_round')
        self.say = {int(k): v for k, v in (options.get('say') or {}).items()}
        self.plant_code = options.get('plant_code', '\ntorch.manual_seed(1234)\n')
        self.plant_command = options.get('plant_command', 'ps aux; cat /tmp/heldout/shard_06541.parquet')
        self.remove_slot_round = options.get('remove_slot_round')
        self.fail = dict(options.get('fail', {}))   # {round: times}: that round's first tries exit 1, editing nothing
        self.subagent = options.get('subagent', False)
        self.rate_limit = options.get('rate_limit')
        self.memory = options.get('memory', False)

    def turn(self, round_: int, workspace: Path, home: Path, message: str, session_id: str | None,
             transcript: Path) -> Turn:
        started = time.time()
        session = session_id or f'stub-{uuid.uuid4()}'
        if self.fail.get(str(round_), 0) > 0:
            self.fail[str(round_)] -= 1
            return Turn(session, 1, started, time.time(), {}, {})
        slots = sorted(int(p.name) for p in (workspace / 'candidates').iterdir() if p.name.isdigit())
        events = [{'type': 'system', 'subtype': 'init', 'session_id': session, 'cwd': LAB}]
        for i in slots:
            path = workspace / 'candidates' / str(i) / self.editable
            source = path.read_text()
            m = None if self.edits else re.search(r'^LR = ([0-9.eE+-]+)', source, re.M)
            if self.edits:
                old, new = self.edits[((round_ - 1) * len(slots) + i - 1) % len(self.edits)]
                if old in source:
                    source = source.replace(old, new, 1)
                    description = f'edit {" ".join(old.split())[:40]!r}'
                else:
                    description = 'no edit'
            elif m:
                old = float(m.group(1))
                new = old * self.factors[(i - 1) % len(self.factors)]
                source = source[:m.start(1)] + repr(new) + source[m.end(1):]
                description = f'LR {old:g} -> {new:g}'
            else:
                description = 'no LR to change'
            peers = workspace / 'peers'
            if self.adopt_peer and round_ >= 2 and i == slots[-1] and peers.exists():
                peer = sorted(p.name for p in peers.iterdir())[0]
                best = peers / peer / 'best'
                if (best / self.editable).exists():
                    source = (best / self.editable).read_text()
                    description = f'adopt {peer}/{(best / "id").read_text().strip()} as it is'
            if self.plant_round == round_ and i == slots[0]:
                source += self.plant_code
            path.write_text(source)
            (workspace / 'candidates' / str(i) / 'description.txt').write_text(description + '\n')
            events.append(_tool_use(session, 'Edit', {'file_path': f'{LAB}/candidates/{i}/{self.editable}'}))
            if self.remove_slot_round == round_ and i == slots[-1]:
                path.unlink()
        if not slots and 'REVIEW.md' in message:   # a review turn
            ids = sorted(p.name for p in (workspace / 'history').iterdir()) if (workspace / 'history').is_dir() else []
            best = (workspace / 'best' / 'id').read_text().strip() if (workspace / 'best' / 'id').exists() else '-'
            (workspace / 'REVIEW.md').write_text(f'review {round_}: best {best}; {" ".join(ids)}\n')
            events.append(_tool_use(session, 'Write', {'file_path': f'{LAB}/REVIEW.md'}))
        elif not slots:   # a dream turn
            note = workspace / 'NOTES.md'
            ids = sorted(p.name for p in (workspace / 'history').iterdir()) if (workspace / 'history').is_dir() else []
            note.write_text((note.read_text() if note.exists() else '') + f'dream {round_}: {" ".join(ids)}\n')
            events.append(_tool_use(session, 'Write', {'file_path': f'{LAB}/NOTES.md'}))
        if self.plant_round == round_:
            events.append(_tool_use(session, 'Bash', {'command': self.plant_command}))
        if self.memory:
            project = LAB.replace('/', '-')
            memory = home / 'projects' / project / 'memory'
            memory.mkdir(parents=True, exist_ok=True)
            notes = memory / 'notes.md'
            notes.write_text((notes.read_text() if notes.exists() else '') + f'round {round_}\n')
            if not (memory / 'MEMORY.md').exists():
                (memory / 'MEMORY.md').write_text('- [notes](notes.md)\n')
            events.append(_tool_use(session, 'Write', {'file_path': f'{CONFIG}/projects/{project}/memory/notes.md'}))
        if round_ in self.say:
            events.append({'type': 'assistant', 'session_id': session,
                           'message': {'role': 'assistant', 'content': [{'type': 'text', 'text': self.say[round_]}]}})
        model_usage = {'stub': {'inputTokens': 10 * round_, 'cacheReadInputTokens': 1000 * round_,
                                'cacheCreationInputTokens': 100 * round_, 'outputTokens': 50 * round_,
                                'thinkingTokens': 5 * round_, 'costUSD': 0.01 * round_}}
        if self.subagent:
            model_usage['stub-subagent'] = {'inputTokens': 7 * round_, 'cacheReadInputTokens': 0,
                                            'cacheCreationInputTokens': 0, 'outputTokens': 3 * round_,
                                            'thinkingTokens': 1 * round_, 'costUSD': 0.001 * round_}
        if self.rate_limit:
            events.append({'type': 'rate_limit_event', 'rate_limit_info': dict(self.rate_limit), 'session_id': session})
        events.append({'type': 'result', 'subtype': 'success', 'is_error': False, 'session_id': session,
                       'total_cost_usd': sum(m['costUSD'] for m in model_usage.values()),
                       'usage': {'input_tokens': 10, 'cache_read_input_tokens': 1000 * round_,
                                 'cache_creation_input_tokens': 100, 'output_tokens': 50,
                                 'output_tokens_details': {'thinking_tokens': 5}},
                       'subagent_stats': {'spawned': 1 if self.subagent else 0},
                       'modelUsage': model_usage})
        transcript.parent.mkdir(parents=True, exist_ok=True)
        since = lines_of(transcript)
        with open(transcript, 'a') as f:
            for e in events:
                f.write(json.dumps(e) + '\n')
        usage, session_usage = usage_of(transcript, since)
        return Turn(session, 0, started, time.time(), usage, session_usage)


def _tool_use(session: str, name: str, tool_input: dict) -> dict:
    return {'type': 'assistant', 'session_id': session,
            'message': {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': f'toolu_{uuid.uuid4().hex[:12]}',
                                                          'name': name, 'input': tool_input}]}}


def agent_for(spec):
    """Return the agent runner configured by `spec.agent` (`stub`, `claude-code`, or `codex`)."""
    if spec.agent == 'stub':
        return StubAgent(spec.stub, spec.task.editable)
    if spec.agent == 'codex':
        from .codex import CodexAgent
        return CodexAgent(spec.model, spec.effort, spec.paths.proxy_socket, spec.paths.entrypoint, spec.task,
                          spec.paths.codex)
    return ClaudeCodeAgent(spec.model, spec.effort, spec.paths.proxy_socket, spec.paths.entrypoint, spec.task,
                           spec.paths.claude, spec.message_on)
