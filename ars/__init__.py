"""Minimal fixed autoresearch harness for scaling-law experiments.

A task (`vliw`, `ahc014`, `telemetry`, `nanochat`) lives in `tasks/<name>/` and declares itself through `ars.task`.

Modules:
- `task`: task interface and dynamic registry of `tasks/<name>/task.py`
- `spec`: run specification JSON parser and validator
- `mechanism`: collaboration and refresh schedules (`independent`, `shared_pool`, `forgetting`, `population`, `plateau`)
- `allocation`: fixed and pooled per-round slot allocation
- `journal`: append-only fsynced JSONL run record
- `facts`: environment and turn token/cost telemetry readers
- `noise`: deterministic evaluator noise injection for exact-judge tasks
- `workspace`: per-round agent workspace assembly (`TASK.md`, `best/`, `candidates/`, `history/`, `results.tsv`, `peers/`)
- `agent`, `codex`: headless Claude Code, Codex, and deterministic stub agent runners
- `memory`: session memory snapshot and reset helpers
- `controller`: lockstep multi-run round loop with refresh schedules and sealed re-evaluation
- `worker`, `workers_client`, `runners/`: persistent HTTP evaluation workers (CPU subprocess judge and GPU in-process)
- `records`, `audit`: read-only run record loader and candidate/transcript/journal integrity checks
"""
