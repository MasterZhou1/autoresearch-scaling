"""Shared pytest fixtures for CPU task workers."""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

os.environ.setdefault("ARS_VLIW_VARIANTS", tempfile.mkdtemp(prefix="ars-vliw-variants-"))


@dataclass
class WorkerProcess:
    state: Path
    port: int
    proc: subprocess.Popen

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"

    def kill(self) -> None:
        if self.proc.poll() is None:
            self.proc.send_signal(signal.SIGKILL)
            self.proc.wait()


def _launch_cpu_task(state: Path, task: str, slots: int) -> subprocess.Popen:
    out = open(state.parent / f"{state.name}.out", "a")
    return subprocess.Popen(
        [PYTHON, "-m", "ars.worker", "--task", task, "--slots", str(slots), "--state", str(state), "--port", "0"],
        cwd=REPO,
        env={**os.environ, "OMP_NUM_THREADS": "1", "PYTHONPATH": str(REPO)},
        stdout=out,
        stderr=subprocess.STDOUT,
    )


def _wait_for_port(w: WorkerProcess) -> None:
    for _ in range(400):
        if w.proc.poll() is not None:
            log = w.state.parent / f"{w.state.name}.out"
            tail = log.read_text(errors="replace")[-1000:] if log.exists() else ""
            raise RuntimeError(f"worker exited with {w.proc.returncode}:\n{tail}")
        if (w.state / "port").exists():
            break
        time.sleep(0.05)
    else:
        raise RuntimeError("worker did not write its port file in time")
    w.port = int((w.state / "port").read_text())


@pytest.fixture(scope="session")
def _all_workers():
    procs: list[WorkerProcess] = []
    yield procs
    for w in procs:
        w.kill()


def _cpu_task_workers(task: str, tmp_path_factory, _all_workers) -> dict[str, list[WorkerProcess]]:
    out: dict[str, list[WorkerProcess]] = {"search": [], "sealed": []}
    for kind, slots in (("search", 2), ("sealed", 1)):
        state = tmp_path_factory.mktemp(f"{task}-{kind}") / "state"
        state.mkdir()
        out[kind].append(WorkerProcess(state, 0, _launch_cpu_task(state, task, slots)))
    for w in out["search"] + out["sealed"]:
        _wait_for_port(w)
        _all_workers.append(w)
    return out


@pytest.fixture(scope="session")
def vliw_workers(tmp_path_factory, _all_workers) -> dict[str, list[WorkerProcess]]:
    return _cpu_task_workers("vliw", tmp_path_factory, _all_workers)


@pytest.fixture(scope="session")
def ahc014_workers(tmp_path_factory, _all_workers) -> dict[str, list[WorkerProcess]]:
    return _cpu_task_workers("ahc014", tmp_path_factory, _all_workers)


@pytest.fixture(scope="session")
def telemetry_workers(tmp_path_factory, _all_workers) -> dict[str, list[WorkerProcess]]:
    return _cpu_task_workers("telemetry", tmp_path_factory, _all_workers)
