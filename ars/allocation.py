"""The allocation, a run setting: how a team's runs get their slots (GPUs, or a CPU task's judge slots) each round.

| Allocation | Spec | What a run gets |
|---|---|---|
| `fixed` | `"fixed"` (the default) | `k` slots every round, on the shared workers |
| `pooled` | `{"name": "pooled", "slots": G, "policy": P}` | the team shares G slots a round; before each round the policy sets each run's k_i(t), with Σ k_i = G and each k_i ≥ 1, and each agent is told its own k_i that round |

A pooled run has no `k` of its own. Every run of a team names the same allocation; the rounds stay in lockstep. Each
round's allocation is journalled in every member's journal before the round's turns (`allocation`: the policy, its
inputs, the whole team's k_i and the run's own), and read back on a restart, so a round is never allocated twice.

A policy is a class in `POLICIES`, named by the spec as a string or as `{"name": ..., ...its parameters}`. It gets the
round, the members, G and each member's finished experiments before the round, and returns each member's k_i with the
inputs it used, which are journalled. `equal` is built; a bandit (slots in proportion to recent improvement, or UCB
on gains) is one more class.

| Policy | Parameters | k_i(t) |
|---|---|---|
| `equal` | none | G // N each; the G mod N extra slots go to the members in turn, starting at member (t - 1) mod N of the sorted team |
"""
from __future__ import annotations

from dataclasses import dataclass, field


class AllocationError(ValueError):
    """The spec's `allocation` is not one of the table's; the message names the part."""


class Policy:
    """The plug-in point: `allocate` returns ({member: k_i}, the inputs to journal)."""
    name: str
    parameters: tuple[str, ...] = ()

    def __init__(self, params: dict):
        self.params = params

    def allocate(self, round_: int, members: list[str], slots: int, history: dict) -> tuple[dict[str, int], dict]:
        raise NotImplementedError


class Equal(Policy):
    name = 'equal'

    def allocate(self, round_, members, slots, history):
        n = len(members)
        base, extra = divmod(slots, n)
        start = (round_ - 1) % n
        lucky = {members[(start + i) % n] for i in range(extra)}
        return {m: base + (m in lucky) for m in members}, {'members': members, 'slots': slots, 'first_extra': start}


POLICIES: dict[str, type[Policy]] = {'equal': Equal}


@dataclass(frozen=True)
class Allocation:
    name: str
    slots: int | None = None
    policy: str | None = None
    params: dict = field(default_factory=dict)

    def record(self) -> dict:
        if self.name == 'fixed':
            return {'name': 'fixed'}
        return {'name': self.name, 'slots': self.slots, 'policy': {'name': self.policy, **self.params}}

    def make_policy(self) -> Policy:
        return POLICIES[self.policy](self.params)


def parse(value, has_team: bool) -> Allocation:
    if value is None or value == 'fixed' or value == {'name': 'fixed'}:
        return Allocation('fixed')
    if not isinstance(value, dict) or value.get('name') != 'pooled':
        raise AllocationError(f'expected "fixed" or {{"name": "pooled", "slots": G, "policy": P}}, got {value!r}')
    extra = sorted(set(value) - {'name', 'slots', 'policy'})
    if extra:
        raise AllocationError(f'{extra[0]}: pooled takes no such setting')
    if not has_team:
        raise AllocationError('pooled: needs a team to share the slots')
    slots = value.get('slots')
    if not isinstance(slots, int) or isinstance(slots, bool) or slots < 1:
        raise AllocationError(f'slots: expected a positive int, got {slots!r}')
    policy = value.get('policy', 'equal')
    if isinstance(policy, str):
        policy = {'name': policy}
    if not isinstance(policy, dict) or policy.get('name') not in POLICIES:
        raise AllocationError(f'policy: expected one of {sorted(POLICIES)}, got {policy!r}')
    params = {k: v for k, v in policy.items() if k != 'name'}
    unknown = sorted(set(params) - set(POLICIES[policy['name']].parameters))
    if unknown:
        raise AllocationError(f'policy.{unknown[0]}: {policy["name"]} takes no such parameter')
    return Allocation('pooled', slots, policy['name'], params)


def check(allocation: dict[str, int], members: list[str], slots: int) -> None:
    """A policy's answer must give every member at least one slot and the team exactly G."""
    if sorted(allocation) != sorted(members) or any(not isinstance(k, int) or k < 1 for k in allocation.values()) \
            or sum(allocation.values()) != slots:
        raise RuntimeError(f'the allocation policy returned {allocation} for {members} and {slots} slots: each member '
                           'needs at least one slot, and the team exactly the pool')
