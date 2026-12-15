"""Evaluator noise (`ars.noise` and VLIW `task_options.noise`) unit and controller-replay tests."""
from __future__ import annotations

import json
import random
import subprocess
from pathlib import Path

import pytest

from ars import journal
from ars.noise import Noise, NoiseError, parse
from ars.records import RunRecords
from ars.spec import SpecError, load_specs
from conftest import PYTHON, REPO

RUN = "nz"
TRUE = {"r0000-s1": 5150, "r0001-s1": 5137, "r0001-s2": 5123}
INCORRECT_BUNDLES = 5110

DRIVER = r'''
import json, shutil, sys
from pathlib import Path
tree, spec_path, phase, out = sys.argv[1], Path(sys.argv[2]), sys.argv[3], Path(sys.argv[4])
sys.path.insert(0, tree)
from ars import controller
from ars.spec import load_specs
from tasks.vliw.task import LOG_RESULT

TRUE = json.loads(sys.argv[5])
INCORRECT_BUNDLES = int(sys.argv[6])
MARK = '\n--- what the build printed ---\n'


class Pool:
    clients = {}
    def pick(self): return 'http://fake'
    def submit(self, url, job): pass
    def track(self, url, job): pass


def judged(cid, stream='search'):
    ok = cid in TRUE
    b = TRUE[cid] if ok else INCORRECT_BUNDLES
    r = {'status': 'ok' if ok else 'incorrect', 'cycles': TRUE[cid] if ok else None, 'bundles': b,
         'cycles_by_seed': [b, b], 'correct_by_seed': [ok, ok], 'stream': stream, 'n': 2,
         'error': None if ok else 'seed 1: wrong output values', 'seconds': 1.0, 'proc_ok': True}
    return r, '\n'.join(f'{k}: {r.get(k)}' for k in LOG_RESULT) + MARK + f'building {cid}\n'


def finish(run, cid):
    line = next(l for l in run.of('submit') if l['sealed'] is None and l['candidate'] == cid)
    run.journal_result(line, *judged(cid))


c = controller.Controller(load_specs(spec_path), ['http://fake'], ['http://fake'])
c.search = c.sealed = Pool()
c.worker_id = lambda url: 'w'
[run] = c.runs
run.start()
if phase == 'a':
    run.submit_baseline()
    finish(run, 'r0000-s1')
    (out / 'message-1.txt').write_text(run.prepare_turn(1))
    shutil.copytree(run.ws, out / 'workspace-1')
    for slot, mark in ((1, 'A'), (2, 'B'), (3, 'C')):
        d = run.ws / 'candidates' / str(slot)
        (d / 'perf_takehome.py').write_text((d / 'perf_takehome.py').read_text() + f'# {mark}\n')
        (d / 'description.txt').write_text(f'try {mark}\n')
    run.submit_slots(1)
    finish(run, 'r0001-s1')
else:
    finish(run, 'r0001-s2')
    finish(run, 'r0001-s3')
    run.schedule_sealed(1)
    sealed = next(l for l in run.of('submit') if l['sealed'] is not None)
    run.journal_result(sealed, *judged(sealed['candidate'], 'sealed'))
    (out / 'message-2.txt').write_text(run.prepare_turn(2))
    shutil.copytree(run.ws, out / 'workspace-2')
'''


def _spec_file(root: Path, noise: dict | None = None, **extra) -> Path:
    options = {"search_seeds": 2, **({"noise": noise} if noise is not None else {})}
    run = {
        "run_id": RUN,
        "task": "vliw",
        "task_options": options,
        "agent": "stub",
        "k": 3,
        "max_rounds": 2,
        "sealed_points": [1],
        "sealed_seeds": 2,
        "job_time_limit_s": 120,
        "paths": {"runs_root": "runs"},
        **extra,
    }
    path = root / "spec.json"
    path.write_text(json.dumps({"runs": [run]}, indent=1))
    return path


def _replay(root: Path, noise: dict | None = None) -> Path:
    root.mkdir(parents=True)
    spec = _spec_file(root, noise)
    (root / "driver.py").write_text(DRIVER)
    for phase in ("a", "b"):
        r = subprocess.run(
            [PYTHON, str(root / "driver.py"), str(REPO), str(spec), phase, str(root), json.dumps(TRUE), str(INCORRECT_BUNDLES)],
            cwd=REPO,
            capture_output=True,
            text=True,
            timeout=120,
        )
        assert r.returncode == 0, r.stderr
    return root / "runs" / RUN


def test_noise_draws_are_deterministic_and_scale_with_repeats():
    n1 = Noise(sd=60.0, seed=7, repeats=1)
    n4 = Noise(sd=60.0, seed=7, repeats=4)
    # Deterministic regardless of Python's global RNG state
    random.seed(999)
    a = n1.draw("run-a", "r0001-s1")
    random.seed(123)
    b = n1.draw("run-a", "r0001-s1")
    assert a == b
    assert n1.draw("run-a", "r0001-s1") != n1.draw("run-a", "r0001-s2")
    assert n1.score("run-a", "r0001-s1", None) is None

    # Empirical SD shrinks by 1/sqrt(repeats)
    s1 = [n1.draw("r", f"c{i}") for i in range(400)]
    s4 = [n4.draw("r", f"c{i}") for i in range(400)]
    sd1 = (sum(x * x for x in s1) / len(s1)) ** 0.5
    sd4 = (sum(x * x for x in s4) / len(s4)) ** 0.5
    assert 45.0 < sd1 < 75.0
    assert 20.0 < sd4 < 40.0


def test_noise_parse_validation_and_task_support(tmp_path: Path):
    assert parse({"sd": 15, "seed": 3}) == Noise(sd=15.0, seed=3, repeats=1)
    for bad in ({}, {"sd": -1, "seed": 1}, {"sd": 10, "seed": 1, "repeats": 0}, {"sd": 10, "seed": 1, "extra": 1}):
        with pytest.raises(NoiseError):
            parse(bad)

    # Non-noise task rejects task_options.noise
    bad_spec = tmp_path / "ahc.json"
    bad_spec.write_text(json.dumps({
        "run_id": "a", "task": "ahc014", "task_options": {"noise": {"sd": 10, "seed": 1}},
        "agent": "stub", "max_rounds": 1,
    }))
    with pytest.raises(SpecError, match="takes no noise"):
        load_specs(bad_spec)


def test_controller_replay_with_noise_keeps_true_scores_and_hides_them_from_agent(tmp_path: Path):
    # Pick a seed where noisy order disagrees with true order (winner's curse inversion)
    chosen_seed = next(
        s for s in range(1, 200)
        if Noise(60.0, s).score(RUN, "r0001-s1", TRUE["r0001-s1"])
        < Noise(60.0, s).score(RUN, "r0001-s2", TRUE["r0001-s2"])
        < Noise(60.0, s).score(RUN, "r0000-s1", TRUE["r0000-s1"])
    )
    noise = Noise(sd=60.0, seed=chosen_seed, repeats=1)
    run_dir = _replay(tmp_path / "noisy", noise.record())

    lines = journal.read(run_dir / "journal.jsonl")
    search_results = {l["candidate"]: l for l in lines if l["kind"] == "result" and l["sealed"] is None}
    for cid, true_val in TRUE.items():
        assert search_results[cid]["cycles"] == true_val
        assert search_results[cid]["noisy_cycles"] == noise.score(RUN, cid, true_val)

    # Sealed pick follows the noisy winner (r0001-s1), while recording both true and noisy search scores
    sealed_line = next(l for l in lines if l["kind"] == "sealed")
    assert sealed_line["candidate"] == "r0001-s1"
    assert sealed_line["cycles"] == TRUE["r0001-s1"]
    assert sealed_line["noisy_cycles"] == noise.score(RUN, "r0001-s1", TRUE["r0001-s1"])

    # Agent workspace shows noisy scores and redacts bundles/cycles_by_seed that would leak true cycles
    ws2 = tmp_path / "noisy" / "workspace-2"
    assert (ws2 / "best" / "id").read_text().strip() == "r0001-s1"
    log_json = json.loads((ws2 / "logs" / "r0001-s1.json").read_text())
    assert log_json["cycles"] == noise.score(RUN, "r0001-s1", TRUE["r0001-s1"])
    assert log_json["bundles"] is None and log_json["cycles_by_seed"] is None

    rec = RunRecords(run_dir, lines)
    assert len(rec.search_results) == 4
