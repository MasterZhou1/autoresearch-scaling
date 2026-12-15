"""The `gpu-inprocess` runner: a candidate runs inside the persistent GPU worker, in its main thread, one at a time.

No GPU process exits between candidates (docs/harness.md, "GPU workers"). Each candidate runs in a fresh `__main__`
module the runner owns (`run_main`, what runpy.run_path does), with `sys.modules['prepare']` a freshly loaded frozen
prepare module (the task's `load` hook). After each job the runner resets torch, dynamo and CUDA state and restores the
process's globals the candidate may change.

What a job leaves. After `torch._dynamo.reset()`, `weakref.finalize`'s registry still holds callbacks bound to dynamo's
guard managers, and a guard's closure holds the candidate's globals: its model, optimizer and data stayed allocated,
about 370 MiB a job for the baseline, until candidates that fit a fresh GPU ran out of memory (found 2026-11-05 in stage
1's records; `experiments/leak-probe/`). So after each job the candidate's namespace and the prepare module's are
cleared (`forget_namespace`), and those finalizers are detached (`detach_dynamo_finalizers`), before the GC and
`empty_cache`. The result's
`allocated_after_mb` is what is still allocated after that reset: 0 when nothing is left. The task's hooks (`Task.inprocess()`, for example `tasks/nanochat/inprocess.py`) give the frozen module, the
evaluator installed in it and the task's result fields; everything else here is the same for every in-process task.

The result's common fields: `status` (`ok`, `crash`, `timeout`), `error`, `proc_ok`, `seed_offset` and `seed_calls`
(the seeds the candidate passed, before the offset), `started`, `ended`, `seconds`, `gpu_seconds` (the job's wall
time on its one GPU), `worker_pid`, `device`, `allocated_before_mb` and `allocated_after_mb` (CUDA memory allocated at
the job's start and after its reset, MiB; None on CPU); then the hooks' fields.

Limits. A candidate stuck inside one C call that never returns to Python (a hung CUDA kernel) cannot be interrupted
in-process; its job stays `running`, and `/health` shows how long. A CUDA error that poisons the context is reported in
`/health` as `cuda_error`; the worker then needs a restart, which the operator does when no other GPU process runs.
Threads a candidate starts are not stopped. A candidate that catches BaseException around a loop that never ends
defeats the watchdog. Settings CUDA reads once per process (`PYTORCH_ALLOC_CONF`, set at launch) cannot change between
jobs.
"""
from __future__ import annotations

import builtins
import functools
import gc
import os
import signal
import sys
import threading
import time
import traceback
import types
import warnings
import weakref
from pathlib import Path

import torch

from ..facts import proc_ok
from ..journal import iso

TIMEOUT_REPEAT_S = 5.0


class JobTimeout(BaseException):
    """Raised in the main thread by the watchdog; a BaseException so a candidate's `except Exception` passes it on."""


def torch_flags() -> dict:
    """The global torch settings a candidate may change, as getters read them."""
    return {
        'default_dtype': torch.get_default_dtype(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cuda_matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cuda_matmul_allow_fp16_reduced': torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction,
        'cuda_matmul_allow_bf16_reduced': torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'deterministic_algorithms': (torch.are_deterministic_algorithms_enabled(),
                                     torch.is_deterministic_algorithms_warn_only_enabled()),
        'grad_enabled': torch.is_grad_enabled(),
        'autocast_cuda': torch.is_autocast_enabled('cuda'),
        'autocast_cpu': torch.is_autocast_enabled('cpu'),
        'default_device': torch.get_default_device(),
        'num_threads': torch.get_num_threads(),
        'cudnn_sdp': torch.backends.cuda.cudnn_sdp_enabled(),
    }


def restore_torch_flags(saved: dict) -> None:
    """Put back what `torch_flags` read; the matmul precision first, since setting it also sets the TF32 flag."""
    torch.set_default_dtype(saved['default_dtype'])
    torch.set_float32_matmul_precision(saved['float32_matmul_precision'])
    torch.backends.cuda.matmul.allow_tf32 = saved['cuda_matmul_allow_tf32']
    torch.backends.cudnn.allow_tf32 = saved['cudnn_allow_tf32']
    torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = saved['cuda_matmul_allow_fp16_reduced']
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = saved['cuda_matmul_allow_bf16_reduced']
    torch.backends.cudnn.benchmark = saved['cudnn_benchmark']
    torch.backends.cudnn.deterministic = saved['cudnn_deterministic']
    enabled, warn_only = saved['deterministic_algorithms']
    torch.use_deterministic_algorithms(enabled, warn_only=warn_only)
    torch.set_grad_enabled(saved['grad_enabled'])
    torch.set_autocast_enabled('cuda', saved['autocast_cuda'])
    torch.set_autocast_enabled('cpu', saved['autocast_cpu'])
    torch.clear_autocast_cache()
    if torch.get_default_device() != saved['default_device']:
        torch.set_default_device(saved['default_device'])
    if torch.get_num_threads() != saved['num_threads']:
        torch.set_num_threads(saved['num_threads'])
    torch.backends.cuda.enable_cudnn_sdp(saved['cudnn_sdp'])


def run_main(source: Path, module: types.ModuleType) -> None:
    """Run the file as `__main__` in `module`'s namespace, as runpy.run_path does, so the runner keeps the namespace
    and can clear it after the job: `__main__` in sys.modules is `module` while it runs, and put back after."""
    module.__dict__.update(__file__=str(source), __cached__=None, __loader__=None, __package__='', __spec__=None,
                           __builtins__=builtins)
    code = compile(source.read_bytes(), str(source), 'exec', dont_inherit=True)
    saved = sys.modules.get('__main__')
    sys.modules['__main__'] = module
    try:
        exec(code, module.__dict__)
    finally:
        if saved is not None:
            sys.modules['__main__'] = saved


def forget_namespace(namespace: dict) -> None:
    """Clear a job's namespace, after dropping the hooks dynamo keeps to delete the names it installed there.

    dynamo puts globals into the namespace of the code it compiles (`__builtins_dict___N`, `__compiled_fn_N`) and
    keeps a hook per name in `CleanupManager.instance` (torch._dynamo.utils, private) that deletes it once the compiled
    code is gone. With the namespace cleared those hooks would raise KeyError, printed as "Exception ignored", so the
    hooks for this namespace go first. If torch's structure differs, the namespace is still cleared."""
    try:
        from torch._dynamo.utils import CleanupManager
        manager = CleanupManager.instance
        for idx, hooks in list(manager.values.items()):
            kept = [h for h in hooks if getattr(h, 'scope', None) is not namespace]
            if len(kept) == len(hooks):
                continue
            CleanupManager.count -= len(hooks) - len(kept)
            if kept:
                manager.values[idx] = kept
            else:
                manager.values.pop(idx, None)
                manager.refs.pop(idx, None)
    except (ImportError, AttributeError):
        pass
    namespace.clear()


def detach_dynamo_finalizers() -> int:
    """Detach the `weakref.finalize` callbacks bound to an object of torch._dynamo; how many were detached.

    Called after `torch._dynamo.reset()`, which has dropped the cache entries those callbacks would invalidate. The
    registry is `weakref.finalize`'s own (`_registry`, private but unchanged since Python 3.4)."""
    detached = 0
    for f, info in list(weakref.finalize._registry.items()):
        func = getattr(info, 'func', None)
        while isinstance(func, functools.partial):
            func = func.func
        owner = getattr(func, '__self__', None)
        if owner is not None and type(owner).__module__.startswith('torch._dynamo'):
            f.detach()
            detached += 1
    return detached


class SeedOffset:
    """While installed, `torch.manual_seed(s)` and `torch.cuda.manual_seed(s)` seed `s + offset`, and record `s`.

    `torch.manual_seed` seeds CUDA itself through `torch.cuda.manual_seed_all`, which is left alone so the offset is
    added once."""

    def __init__(self, offset: int):
        self.offset = offset
        self.calls: list[int] = []
        self.originals = (torch.manual_seed, torch.random.manual_seed, torch.cuda.manual_seed)

    def install(self) -> None:
        cpu, _, cuda = self.originals

        def manual_seed(seed):
            self.calls.append(int(seed))
            return cpu(int(seed) + self.offset)

        def cuda_manual_seed(seed):
            self.calls.append(int(seed))
            return cuda(int(seed) + self.offset)

        torch.manual_seed = torch.random.manual_seed = manual_seed
        torch.cuda.manual_seed = cuda_manual_seed

    def remove(self) -> None:
        torch.manual_seed, torch.random.manual_seed, torch.cuda.manual_seed = self.originals


class Watchdog:
    """Sends SIGUSR1 to the main thread once the limit has passed, and again every TIMEOUT_REPEAT_S until disarmed;
    the handler raises JobTimeout while armed."""

    def __init__(self, limit_s: float):
        self.limit_s = limit_s
        self.armed = False
        self.fired = False
        self._stop = threading.Event()
        self._main = threading.main_thread().ident

    def arm(self) -> None:
        self.armed = True
        threading.Thread(target=self._watch, daemon=True).start()

    def disarm(self) -> None:
        self.armed = False
        self._stop.set()

    def _watch(self) -> None:
        wait = self.limit_s
        while not self._stop.wait(wait):
            if not self.armed:
                return
            self.fired = True
            signal.pthread_kill(self._main, signal.SIGUSR1)
            wait = TIMEOUT_REPEAT_S


class InProcessRunner:
    """Runs one job at a time in the main thread (`slots` is 1)."""
    slots = 1
    main_thread = True

    def __init__(self, task, device: str, prepare: Path | None, heldout_dir: Path | None, log):
        self.task = task
        self.hooks = task.inprocess()
        self.device = device
        self.prepare = prepare or self.hooks.prepare_default
        self.heldout_dir = heldout_dir
        self.log = log
        self.watchdog: Watchdog | None = None
        self.cuda_error: str | None = None

    def start(self) -> str:
        """At the worker's start: the CUDA allocator setting, cuDNN SDPA off, and the task's own start hook."""
        # train.py sets this at its top, but CUDA's allocator reads it once, at the process's first allocation: set
        # here so every job runs as the baseline intends, the first one included. A candidate's other value has no
        # effect.
        os.environ.setdefault('PYTORCH_ALLOC_CONF', 'expandable_segments:True')
        # Disable cuDNN SDPA backend by default for consistent deterministic behavior across CUDA drivers.
        torch.backends.cuda.enable_cudnn_sdp(False)
        if self.device == 'cuda' and not torch.cuda.is_available():
            sys.exit('ars.worker: --device cuda, but torch sees no GPU')
        signal.signal(signal.SIGUSR1, self._on_timeout)
        return f'device={self.device} prepare={self.prepare} {self.hooks.start()}'

    def _on_timeout(self, signum, frame):
        if self.watchdog is not None and self.watchdog.armed:
            raise JobTimeout()

    def _empty(self) -> dict:
        out = {self.task.score_key: None}
        if self.task.heldout_key:
            out[self.task.heldout_key] = None
        return out

    def execute(self, job: dict, d: Path) -> dict:
        started = time.time()
        heldout_path, error = self.hooks.heldout_path(job, self.heldout_dir)
        if error is not None:
            return {'status': 'crash', 'error': error, **self._empty(), 'started': iso(started),
                    'ended': iso(time.time()), 'seconds': 0.0, 'gpu_seconds': 0.0}

        flags, environ, cwd, argv = torch_flags(), dict(os.environ), os.getcwd(), list(sys.argv)
        warning_filters, handlers = list(warnings.filters), {s: signal.getsignal(s) for s in
                                                             (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1)}
        stdout, stderr = sys.stdout, sys.stderr
        try:
            module, evaluator = self.hooks.load(job, self.prepare, self.heldout_dir, heldout_path)
        except BaseException as e:
            return {'status': 'crash', 'error': f'loading prepare: {type(e).__name__}: {e}', **self._empty(),
                    'started': iso(started), 'ended': iso(time.time())}
        seeds = SeedOffset(job.get('seed_offset', 0))
        before = None
        if self.device == 'cuda':
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated() / 1024 / 1024
        main = types.ModuleType('__main__')

        source = d / self.task.editable
        status, error = 'ok', None
        log_fd = os.open(d / 'log', os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o644)
        sys.stdout.flush()
        sys.stderr.flush()
        saved_fds = os.dup(1), os.dup(2)
        os.dup2(log_fd, 1)
        os.dup2(log_fd, 2)
        self.watchdog = watchdog = Watchdog(job['time_limit_s'])
        try:
            try:
                sys.modules['prepare'] = module
                sys.argv = [str(source)]
                os.chdir(d)
                seeds.install()
                watchdog.arm()
                run_main(source, main)
            finally:
                watchdog.disarm()
        except JobTimeout:
            status, error = 'timeout', f'past the time limit of {job["time_limit_s"]:g} s'
        except SystemExit as e:
            if e.code not in (None, 0):
                status, error = 'crash', f'exit({e.code!r})'
        except BaseException as e:
            status, error = 'crash', f'{type(e).__name__}: {e}'
            text = ''.join(traceback.format_exception(e))
            os.write(2, text.encode(errors='replace'))
            traceback.clear_frames(e.__traceback__)
            e.__traceback__ = None
            del e
        finally:
            self.watchdog = None
            for stream in (sys.stdout, sys.stderr):
                try:
                    stream.flush()
                except Exception:
                    pass
            sys.stdout, sys.stderr = stdout, stderr
            os.dup2(saved_fds[0], 1)
            os.dup2(saved_fds[1], 2)
            for fd in (*saved_fds, log_fd):
                os.close(fd)
            seeds.remove()
            forget_namespace(main.__dict__)
            sys.modules.pop('prepare', None)
            sys.argv = argv
            os.chdir(cwd)
            os.environ.clear()
            os.environ.update(environ)
            warnings.filters[:] = warning_filters
            for s, h in handlers.items():
                signal.signal(s, h)
        sys.last_traceback = sys.last_value = sys.last_type = None

        status, error = self.hooks.after(status, error, evaluator)
        forget_namespace(module.__dict__)
        del main, module
        peak, after = self.reset(flags)
        ended = time.time()
        fields = self.hooks.fields(evaluator, (d / 'log').read_text(errors='replace'), status, peak)
        return {'status': status, 'error': error, **fields, 'proc_ok': proc_ok(),
                'allocated_before_mb': before, 'allocated_after_mb': after,
                'seed_offset': job.get('seed_offset', 0), 'seed_calls': seeds.calls, 'started': iso(started),
                'ended': iso(ended), 'seconds': ended - started, 'gpu_seconds': ended - started,
                'worker_pid': os.getpid(), 'device': self.device}

    def reset(self, flags: dict) -> tuple[float | None, float | None]:
        """Reset torch, dynamo, the GC and CUDA after a job: (the job's CUDA peak, what is still allocated after the
        reset), in MiB, or (None, None) on CPU."""
        restore_torch_flags(flags)
        torch._dynamo.reset()
        detach_dynamo_finalizers()
        gc.unfreeze()
        gc.enable()
        gc.collect()
        if self.device != 'cuda':
            return None, None
        peak = after = None
        try:
            torch.cuda.synchronize()
            peak = torch.cuda.max_memory_allocated() / 1024 / 1024
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            after = torch.cuda.memory_allocated() / 1024 / 1024
        except Exception as e:   # a poisoned context: every later job would fail the same way
            self.cuda_error = f'{type(e).__name__}: {e}'
            self.log(f'cuda_error {self.cuda_error}')
        return peak, after
