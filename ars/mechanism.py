"""The collaboration mechanism, a run setting: what an agent's workspace shows each round and when its session starts
afresh. One reader for the spec's `mechanism`, the text it puts in TASK.md, and the per-round view.

| Mechanism | Spec | Sessions | What the workspace shows |
|---|---|---|---|
| `independent` | `"independent"` (the default without a team) | one, resumed every round | the run's own experiments; no peers |
| `shared_pool` | `"shared_pool"` (the default with a team) | one, resumed every round | its own experiments, and each peer's best and results.tsv read-only (`peers/`) |
| `forgetting` | `{"name": "forgetting", "every": R}` (`"history": "all"` to keep every earlier experiment in view) | a new one at rounds R+1, 2R+1, ... (no `--resume`) | the experiments of this session: the one it started from (the team's best when it began) and its own since, or with `history: all` all its own; for a team, each peer's experiments since too |
| `population` | `{"name": "population", "top": K}` | a new one every round (stateless) | the pool: the top K ok experiments across the team by the task's score, each with its diff against its parent; no peers/ |
| `plateau` | `{"name": "plateau", "start": "scratch", "best" or "team_best", "patience": P, "fraction": F}` (P 5 and F 0.25 by default; `"history": "all"` as forgetting's) | a new one after a round that ends the run's own plateau: when the rounds since the session's last improvement reach max(P, F × the session round of that improvement) | the experiments of this session: the one it started from (the baseline for `scratch`, the run's best so far for `best`, the team's best so far for `team_best`) and its own since, or with `history: all` all its own; under `team_best` (a team only), each peer's experiments since the session began. `scratch` and `best` run alone |

Berkeley's forget (Tan et al.) is `forgetting`; AlphaEvolve's and AIRA₂'s database is `population`. `plateau` restarts
each run on its own plateau (results/plateau-restart): its sessions end where the run's records say, so where a session
began is replayed from the run's experiments (`session_start`), as reproducible after a restart as the records. The
run's sealed picks are its best over every session. A team's runs must name the same mechanism. Round 1 is every run's first session, so its view is fresh under every mechanism.

Each round's view is computed from the records before the round (the lockstep makes the peers' records complete), and
journalled (`view`, and `reset` when a session starts afresh after the first; `ars.journal`). A slot's parent named in
its description must be one the view showed. Ids of a peer's experiments are `<run>/<id>` everywhere the agent sees
them.
"""
from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field

from .workspace import Experiment, best_of

NAMES = ('independent', 'shared_pool', 'forgetting', 'population', 'plateau')
SESSIONED = ('forgetting', 'population', 'plateau')   # the mechanisms whose sessions start afresh after the first
PLATEAU_STARTS = ('scratch', 'best', 'team_best')
HISTORIES = ('session', 'all')


class MechanismError(ValueError):
    """The spec's `mechanism` is not one of the table's; the message names the part."""


@dataclass(frozen=True)
class Mechanism:
    name: str
    every: int | None = None   # forgetting: rounds per session
    top: int | None = None     # population: the pool's size
    start: str | None = None   # plateau: where a new session starts, `scratch` (the baseline) or `best` (the run's best)
    patience: int | None = None    # plateau: the fewest rounds without improvement that end a session
    fraction: float | None = None  # plateau: and at least this share of the session round of its last improvement
    history: str | None = None   # forgetting, plateau: `session` (this session's experiments) or `all` (all the run's own)

    def record(self) -> dict:
        """The mechanism as the start line, the view lines and conditions.json record it."""
        out = {'name': self.name}
        if self.every is not None:
            out['every'] = self.every
        if self.top is not None:
            out['top'] = self.top
        if self.name == 'plateau':
            out.update(start=self.start, patience=self.patience, fraction=self.fraction)
        if self.history is not None:
            out['history'] = self.history
        return out

    def window_start(self, round_: int) -> int:
        """The round the session of round `round_` began at, for the mechanisms whose sessions depend on the round alone
        (`plateau`'s depend on the records: `session_start`)."""
        if self.name == 'plateau':
            raise ValueError('plateau: where a session began depends on the run\'s records; use session_start')
        if self.name == 'forgetting':
            return round_ - (round_ - 1) % self.every
        if self.name == 'population':
            return round_
        return 1

    def fresh(self, round_: int) -> bool:
        """Whether round `round_`'s turn starts a new session, without `--resume`."""
        return self.window_start(round_) == round_


def parse(value, has_team: bool) -> Mechanism:
    """The spec's `mechanism`: a name, or `{name, every}` / `{name, top}`; None for the default."""
    if value is None:
        return Mechanism('shared_pool' if has_team else 'independent')
    if isinstance(value, str):
        value = {'name': value}
    if not isinstance(value, dict) or not isinstance(value.get('name'), str):
        raise MechanismError(f'expected a name or an object with a name, got {value!r}')
    name = value['name']
    if name not in NAMES:
        raise MechanismError(f'name: expected one of {NAMES}, got {name!r}')
    allowed = {'forgetting': {'name', 'every', 'history'}, 'population': {'name', 'top'},
               'plateau': {'name', 'start', 'patience', 'fraction', 'history'}}.get(name, {'name'})
    extra = sorted(set(value) - allowed)
    if extra:
        raise MechanismError(f'{extra[0]}: {name} takes no such setting')
    if name == 'plateau':
        return _parse_plateau(value, has_team)
    if name == 'independent' and has_team:
        raise MechanismError('independent: a run with a team sees its peers; use shared_pool, or no team')
    if name == 'shared_pool' and not has_team:
        raise MechanismError('shared_pool: needs a team')
    for key in sorted(allowed - {'name', 'history'}):
        n = value.get(key)
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise MechanismError(f'{key}: expected a positive int, got {n!r}')
    return Mechanism(name, value.get('every'), value.get('top'), history=_history(value))


def _history(value: dict) -> str | None:
    history = value.get('history')
    if history is not None and history not in HISTORIES:
        raise MechanismError(f'history: expected one of {HISTORIES}, got {history!r}')
    return history


def _parse_plateau(value: dict, has_team: bool) -> Mechanism:
    start = value.get('start')
    if start not in PLATEAU_STARTS:
        raise MechanismError(f'start: expected one of {PLATEAU_STARTS}, got {start!r}')
    if has_team and start != 'team_best':
        raise MechanismError(f'start: {start} restarts a run from its own records; a team member uses team_best')
    if not has_team and start == 'team_best':
        raise MechanismError('start: team_best restarts from the team\'s best and needs a team')
    patience = value.get('patience', 5)
    if not isinstance(patience, int) or isinstance(patience, bool) or patience < 1:
        raise MechanismError(f'patience: expected a positive int, got {patience!r}')
    fraction = value.get('fraction', 0.25)
    if not isinstance(fraction, (int, float)) or isinstance(fraction, bool) or fraction < 0:
        raise MechanismError(f'fraction: expected a number of at least 0, got {fraction!r}')
    return Mechanism('plateau', start=start, patience=patience, fraction=float(fraction), history=_history(value))


def session_start(mechanism: Mechanism, task, round_: int, mine: list[Experiment],
                  others: list[Experiment] = ()) -> int:
    """The round the session of round `round_` began at: for `plateau`, replayed from the run's experiments before it
    (and, under `team_best`, its peers' as it sees them, `others`, for the best each session starts from).

    A session that began at round w is ended by round t when t − w + 1 − L ≥ max(patience, fraction × L), where L is the
    session round (counted from 1 at w) of the run's own last improvement on the best it started from, and 0 if none
    yet. The next session begins at t + 1."""
    if mechanism.name != 'plateau':
        return mechanism.window_start(round_)
    by_round: dict[int, list[Experiment]] = {}
    for e in mine:
        by_round.setdefault(e.round, []).append(e)
    w = 1
    best = plateau_origin(mechanism, task, mine, w, others)
    last = 0
    for t in range(1, round_):
        for e in by_round.get(t, []):
            if e.status == 'ok' and e.score is not None and (best is None or task.order(e.score) < task.order(best.score)):
                best, last = e, t - w + 1
        if (t - w + 1) - last >= max(mechanism.patience, mechanism.fraction * last):
            w, last = t + 1, 0
            best = plateau_origin(mechanism, task, mine, w, others)
    return w


def plateau_origin(mechanism: Mechanism, task, mine: list[Experiment], start_round: int,
                   others: list[Experiment] = ()) -> Experiment | None:
    """The experiment a `plateau` session beginning at `start_round` starts from: the baseline, the run's best before
    it, or (`team_best`) the best before it of the run and its peers (`others`, as the run sees them)."""
    if mechanism.start == 'scratch':
        return next((e for e in mine if e.round == 0), None)
    pool = list(mine) + (list(others) if mechanism.start == 'team_best' else [])
    return best_of([e for e in pool if e.round < start_round], task)


def fresh_at(mechanism: Mechanism, task, round_: int, mine: list[Experiment], others: list[Experiment] = ()) -> bool:
    """Whether round `round_`'s turn starts a new session (no `--resume`) after the run's first."""
    if mechanism.name not in SESSIONED:
        return False
    return round_ > 1 and session_start(mechanism, task, round_, mine, others) == round_


def seen_peers(run_id: str, peers: dict[str, list[Experiment]]) -> list[Experiment]:
    """Every peer experiment as run `run_id` sees it (`seen`), one list."""
    return [seen(e, p, run_id) for p, theirs in peers.items() for e in theirs]


# ---------------------------------------------------------------------------
# What TASK.md says (the templates' `{history_lines}`, `{first_run}`, `{older}` and `{peers}`)
# ---------------------------------------------------------------------------

def task_md_fields(mechanism: Mechanism, task, team: tuple[str, ...]) -> dict:
    ed = task.editable
    first = f'**The first run**: the harness has already run the baseline, `{ed}` as is'
    older = ("If you feel like you're getting stuck in some way, you can start a slot from an older experiment in "
             "`history/`, but\nyou should probably do this very very sparingly (if ever).")
    if mechanism.name in ('independent', 'shared_pool'):
        return {'history_lines': f"- `history/<id>/` — every past experiment's `{ed}` and `description.txt`.\n"
                                 "- `results.tsv` — every experiment so far.",
                'first_run': f'{first}; its result is in `results.tsv`.', 'older': older}
    if mechanism.name == 'forgetting' and mechanism.history == 'all':
        return {'history_lines': f'- `history/<id>/` — every past experiment of yours, and the one this session started '
                                 f'from (the best so far when it began), each with its `{ed}` and `description.txt`.\n'
                                 '- `results.tsv` — the same experiments.',
                'first_run': f'{first}. Each session starts from the best so far, which is in `results.tsv`.',
                'older': older}
    if mechanism.name == 'forgetting':
        return {'history_lines': '- `history/<id>/` — the experiments of this session: the one it started from (the best '
                                 'so far when it began) and every\n  experiment since, each with its '
                                 f'`{ed}` and `description.txt`.\n- `results.tsv` — the same experiments.',
                'first_run': f'{first}. Each session starts from the best so far, which is in `results.tsv`.',
                'older': older}
    if mechanism.name == 'plateau':
        origin = {'scratch': 'the baseline', 'best': 'the best so far when it began',
                  'team_best': 'the best so far across your team when it began'}[mechanism.start]
        if mechanism.history == 'all':
            return {'history_lines': f'- `history/<id>/` — every past experiment of yours, and the one this session started from '
                                     f'({origin}), each with its `{ed}` and `description.txt`.\n'
                                     '- `results.tsv` — the same experiments.',
                    'first_run': f'{first}. Each session starts from {origin}, which is in `results.tsv`.',
                    'older': older}
        return {'history_lines': f'- `history/<id>/` — the experiments of this session: the one it started from ({origin}) '
                                 f'and every\n  experiment since, each with its `{ed}` and `description.txt`.\n'
                                 '- `results.tsv` — the same experiments.',
                'first_run': f'{first}. Each session starts from {origin}, which is in `results.tsv`.',
                'older': older}
    across = 'across your team (yours and your peers\', as `<run>/<id>`)' if team else 'so far'
    return {'history_lines': f'- `history/<id>/` — the pool: the top {mechanism.top} experiments {across} by '
                             f'{task.score_key}, each with its\n  `{ed}`, `description.txt` and `diff.txt` (its diff '
                             'against its parent).\n- `results.tsv` — the pool.',
            'first_run': f'{first}; it stays in the pool until better experiments push it out.',
            'older': 'Each round starts a new session that sees only the pool. Choose which pool experiment each slot '
                     'starts from:\ncopy its file from `history/<id>/` into the slot, and name its id in the '
                     'description.',
            'peers': ''}


# ---------------------------------------------------------------------------
# The view of one round
# ---------------------------------------------------------------------------

def seen(e: Experiment, owner: str, viewer: str) -> Experiment:
    """A peer's experiment as the viewer sees it: its id and its parent's as `<run>/<id>`, the viewer's own bare."""
    if owner == viewer:
        return e

    def ref(cid):
        if cid is None:
            return None
        run, _, bare = cid.rpartition('/')
        run = run or owner
        return bare if run == viewer else f'{run}/{bare}'
    return dataclasses.replace(e, candidate=ref(e.candidate), parent=ref(e.parent))


@dataclass
class View:
    """What one round's workspace shows, and what the round's slots may name."""
    round: int
    fresh: bool                               # the turn starts a new session
    shown: list[Experiment]                   # history/ and results.tsv
    best: Experiment                          # best/ and every slot's prefill
    peers: dict[str, list[Experiment]]        # peers/: each peer's experiments shown
    last_round: list[Experiment]              # the message's results (logs/ holds every shown one)
    from_round: int                           # the first round of the session's own experiments shown
    pool: list[Experiment] = field(default_factory=list)

    def allowed(self) -> tuple[set[str], dict[str, set[str]]]:
        """(own ids, {peer: ids}) a description may name as its parent."""
        own = {e.candidate for e in self.shown if e.source and '/' not in e.candidate}
        peers: dict[str, set[str]] = {}
        for e in self.shown:
            if e.source and '/' in e.candidate:
                run, cid = e.candidate.split('/', 1)
                peers.setdefault(run, set()).add(cid)
        for run, theirs in self.peers.items():
            peers.setdefault(run, set()).update(e.candidate for e in theirs if e.source)
        return own, peers

    def record(self, mechanism: Mechanism, task, resumed: str | None) -> dict:
        """The view line's fields (`ars.journal`)."""
        out = {'mechanism': mechanism.name, 'session': 'fresh' if self.fresh else 'resumed', 'resumed': resumed,
               'best': self.best.candidate, 'from_round': self.from_round, 'shown': len(self.shown),
               'peers': {run: getattr(best_of(theirs, task), 'candidate', None) for run, theirs in self.peers.items()}}
        if mechanism.name in SESSIONED:
            out['shown_ids'] = [e.candidate for e in self.shown] + [
                f'{run}/{e.candidate}' for run, theirs in self.peers.items() for e in theirs]
        return out


def view(mechanism: Mechanism, task, run_id: str, round_: int, mine: list[Experiment],
         peers: dict[str, list[Experiment]]) -> View:
    """Round `round_`'s view from the run's experiments and its peers' before it (the module docstring's table)."""
    last = [e for e in mine if e.round == round_ - 1]
    if mechanism.name == 'plateau':
        others = seen_peers(run_id, peers)
        start_round = session_start(mechanism, task, round_, mine, others)
        fresh = start_round == round_
        origin = plateau_origin(mechanism, task, mine, start_round, others)
        own = mine if mechanism.history == 'all' else [e for e in mine if e.round >= start_round]
        shown = ([origin] if origin is not None and origin not in own else []) + own
        peer_view = {p: [e for e in theirs if e.round >= start_round] for p, theirs in peers.items()}
        return View(round_, fresh, shown, best_of(shown, task), peer_view, [] if fresh and round_ > 1 else last,
                    start_round)
    fresh = mechanism.fresh(round_)
    if mechanism.name in ('independent', 'shared_pool'):
        return View(round_, round_ == 1, mine, best_of(mine, task), peers, last, 0)
    everyone = list(mine) + [seen(e, p, run_id) for p, theirs in peers.items() for e in theirs]
    if mechanism.name == 'population':
        ok = [e for e in everyone if e.status == 'ok' and e.score is not None]
        pool = sorted(ok, key=lambda e: (task.order(e.score), e.round, e.slot, e.candidate))[:mechanism.top]
        if not pool:
            raise RuntimeError(f'no experiment has a {task.score_key} yet, so the pool is empty')
        return View(round_, True, pool, pool[0], {}, last, round_, pool)
    start_round = mechanism.window_start(round_)
    start = best_of([e for e in everyone if e.round < start_round], task)
    since = mine if mechanism.history == 'all' else [e for e in mine if e.round >= start_round]
    shown = ([start] if start not in since else []) + since
    peer_view = {p: [e for e in theirs if e.round >= start_round] for p, theirs in peers.items()}
    best = best_of(shown, task)
    return View(round_, fresh, shown, best, peer_view, [] if fresh and round_ > 1 else last, start_round)
