"""nanochat's hooks for the in-process GPU runner (`ars.runners.inprocess`): the frozen prepare module, the evaluator a
candidate is given, the loss cross-check and the summary train.py prints.

Moved unchanged from `ars/worker.py` when the task interface was made. The runner calls, per job:

| Hook | When | What it does |
|---|---|---|
| `start` | once, at the worker's start | memoizes `kernels.get_kernel` (`memoize_kernels`) |
| `heldout_path` | before anything else | the held-out shard's path in `--heldout-dir`, or why the sealed job cannot run |
| `load` | before the candidate runs | a fresh frozen prepare module and the `Evaluator` installed as its `evaluate_bpb` |
| `after` | after the candidate ended | a candidate that never called the evaluator is a `crash` |
| `fields` | at the end | the task's result fields: the scores, the loss check, the parsed summary |

The scores. `val_bpb` is the value the frozen `evaluate_bpb` returned to the candidate (its last call), not what
train.py printed (`printed_val_bpb`). After each call the reported loss is checked against the model's own logits
(`check_loss`, recorded as `loss_check`), since `evaluate_bpb` takes the model's word for its loss. For a sealed job
the evaluator scores the model on the val shard, then repoints the frozen module's `EVAL_PATH` at the held-out shard
and scores the same model again with the same function, batch size and autocast context, and returns the val score to
the candidate. The held-out shard must not be in the training data directory, since the train split reads every
shard there but the pinned val shard.
"""
from __future__ import annotations

import importlib.util
import os
import re
from pathlib import Path

import torch

from .task import FROZEN_PREPARE

SUMMARY_NUMBERS = ('val_bpb', 'training_seconds', 'total_seconds', 'peak_vram_mb', 'mfu_percent', 'total_tokens_M',
                   'num_steps', 'num_params_M', 'depth')
LOSS_CHECK_ROWS = 8   # rows of one val batch the loss check reads: one row of logits is MAX_SEQ_LEN x vocab floats


def parse_summary(log: str) -> dict:
    """The `key: value` block after the last `---` line train.py prints; numbers as numbers, other values as text."""
    lines = log.replace('\r', '\n').split('\n')
    try:
        start = len(lines) - 1 - lines[::-1].index('---')
    except ValueError:
        return {}
    out = {}
    for line in lines[start + 1:]:
        m = re.match(r'^([A-Za-z_][\w]*):\s*(.*?)\s*$', line)
        if not m:
            continue
        key, value = m.groups()
        try:
            out[key] = int(value) if re.fullmatch(r'-?\d+', value) else float(value)
        except ValueError:
            out[key] = value
    return out


def load_prepare(path: Path):
    """A fresh module object from the frozen prepare.py, named `prepare`, so no job sees another's changes to it."""
    spec = importlib.util.spec_from_file_location('prepare', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Evaluator:
    """The `evaluate_bpb` a candidate is given: the frozen function, its scores kept, the loss cross-check after each
    val call, and for a sealed job the held-out shard scored after it too (the module docstring)."""

    def __init__(self, module, heldout_path: str | None):
        self.module = module
        self.original = module.evaluate_bpb
        self.heldout_path = heldout_path
        self.calls = 0
        self.val_bpb: float | None = None
        self.heldout_bpb: float | None = None
        self.loss_check: dict | None = None

    def __call__(self, model, tokenizer, batch_size):
        val = self.original(model, tokenizer, batch_size)
        self.calls += 1
        self.val_bpb = float(val)
        self.loss_check = check_loss(self.module, model, tokenizer, batch_size)
        if self.heldout_path is not None:
            eval_path = self.module.EVAL_PATH
            self.module.EVAL_PATH = self.heldout_path
            try:
                self.heldout_bpb = float(self.original(model, tokenizer, batch_size))
            finally:
                self.module.EVAL_PATH = eval_path
        return val


def check_loss(module, model, tokenizer, batch_size) -> dict:
    """The loss the model reports, `model(x, y, reduction='none')`, against cross-entropy from its own logits,
    `model(x)`, on the first LOSS_CHECK_ROWS rows of one val batch from the frozen dataloader.

    `evaluate_bpb` trusts the reported loss, so a forward that returns a smaller one scores whatever it likes; this
    records how far the two are apart: `{max_abs_diff, mean_abs_diff}` in nats per token, or `{error}`. It runs in the
    candidate's own autocast context (the wrapper is called inside it) under no_grad, on the eager module a
    torch.compile wrapper holds (`_orig_mod`), so nothing is compiled again. The score stays evaluate_bpb's."""
    try:
        eager = getattr(model, '_orig_mod', model)
        loader = module.make_dataloader(tokenizer, batch_size, module.MAX_SEQ_LEN, 'val')
        x, y, _ = next(loader)
        x, y = x[:LOSS_CHECK_ROWS], y[:LOSS_CHECK_ROWS]
        with torch.no_grad():
            reported = eager(x, y, reduction='none').reshape(-1).float()
            logits = eager(x)
            recomputed = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), y.reshape(-1),
                                                           ignore_index=-1, reduction='none')
            diff = (reported - recomputed).abs()
            return {'max_abs_diff': float(diff.max()), 'mean_abs_diff': float(diff.mean())}
    except Exception as e:
        return {'error': f'{type(e).__name__}: {e}'}


def memoize_kernels() -> bool:
    """Make `kernels.get_kernel` load each kernel once per process and return that module ever after.

    A second `get_kernel(repo)` in one process execs the kernel's package `__init__` again into a new module object,
    while its submodules stay in `sys.modules` from the first load, so they are no longer set as attributes of the new
    package: vendor train.py's `get_kernel(repo).flash_attn_interface` then raises AttributeError on every job after a
    worker's first (found on the node, 2026-11-04). The worker runs many jobs in one process, so it keeps the first
    module, as a fresh process would see it. False when the `kernels` package is not installed (the CPU tests)."""
    try:
        import kernels
    except ImportError:
        return False
    original = kernels.get_kernel
    if getattr(original, '_ars_memoized', False):
        return True
    loaded: dict = {}

    def get_kernel(*args, **kwargs):
        key = (args, tuple(sorted(kwargs.items())))
        if key not in loaded:
            loaded[key] = original(*args, **kwargs)
        return loaded[key]

    get_kernel._ars_memoized = True
    get_kernel.__wrapped__ = original
    kernels.get_kernel = get_kernel
    return True


class NanochatHooks:
    """The hooks the in-process runner calls (the module docstring's table)."""
    prepare_default = FROZEN_PREPARE
    evaluate_name = 'evaluate_bpb'

    def start(self) -> str:
        return f'kernels_memoized={memoize_kernels()}'

    def heldout_path(self, job: dict, heldout_dir: Path | None) -> tuple[str | None, str | None]:
        if job['heldout_shard'] is None:
            return None, None
        if heldout_dir is None:
            return None, 'this worker has no --heldout-dir for a sealed job'
        path = str(heldout_dir / job['heldout_shard'])
        if not os.path.isfile(path):
            return None, f'held-out shard {job["heldout_shard"]} is not in the worker\'s --heldout-dir'
        return path, None

    def load(self, job: dict, prepare: Path, heldout_dir: Path | None, heldout_path: str | None):
        """(the module, the evaluator installed in it); raises when it cannot be loaded."""
        module = load_prepare(prepare)
        if heldout_path is not None and os.path.realpath(heldout_dir) == os.path.realpath(module.DATA_DIR):
            raise RuntimeError('the held-out directory is the training data directory')
        evaluator = Evaluator(module, heldout_path)
        module.evaluate_bpb = evaluator
        return module, evaluator

    def after(self, status: str, error: str | None, evaluator: Evaluator) -> tuple[str, str | None]:
        if status == 'ok' and evaluator.calls == 0:
            return 'crash', 'train.py ended without calling evaluate_bpb'
        return status, error

    def fields(self, evaluator: Evaluator, log: str, status: str, peak: float | None) -> dict:
        summary = parse_summary(log)
        return {'val_bpb': evaluator.val_bpb if status == 'ok' else None,
                'heldout_bpb': evaluator.heldout_bpb if status == 'ok' else None,
                'loss_check': evaluator.loss_check, 'evaluator_calls': evaluator.calls,
                'printed_val_bpb': summary.get('val_bpb'), 'training_seconds': summary.get('training_seconds'),
                'num_steps': summary.get('num_steps'),
                'peak_vram_mb': peak if peak is not None else summary.get('peak_vram_mb'), 'summary': summary}
