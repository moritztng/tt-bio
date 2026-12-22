"""Host prefetch for every model: the lease's next job featurised in a child process while the chip
folds this one, its tensors handed back over shared memory.

One mechanism, per-model hooks. A hook is a module-level function `hook(path, cfg, **kw)` named as
"module:attr" (`_prefetch_hook` in tt_bio.worker), and it must be the SAME function the in-line path
calls, so a prefetched job and a job that featurises itself run identical code. Carried over from
OpenFold3's `of3_prefetch.py` (wk/bxf-of3 f6b0e5029, 1.093-1.095x on a rate cell), which was
this module with its hook hard-wired. The next job reaches the worker through the lookahead lease
(`_WorkerState._prefetch_next`): the serve loop leases one job at a time, so without it there is none.

Why a process. ttnn op dispatch holds the GIL, so a featuriser THREAD and the fold's dispatch are
strictly serialised: OpenFold3's thread form measured 1.0-1.2 s a fold SLOWER. A child owns its GIL.

Why shared memory. Host inputs reach 0.75-1.6 GB; a pickle round trip costs more than the
featurisation it hides. `file_system` sharing names a /dev/shm segment per storage, so the parent
maps the bytes rather than copying them (0.013 s for a 1.6 GB set, perf/bxf_of3/shm_handover.py).
NOT `file_descriptor` (torch's default): the receiver connects back to the sender's resource-sharer
thread, which a featurising child does not reliably serve (EOFError in answer_challenge).

The result is the sequential result. Featurisation seeds its own generators from the job's seed and,
in a child, cannot touch the folding process's RNG at all. Any failure (raise, crash, timeout) makes
`take` return None and the job featurises itself in line: a failure costs latency, never correctness.
"""
from __future__ import annotations

import dataclasses
import importlib
import os
import queue as _queue
import traceback
from pathlib import Path
from typing import Any

_STOP = "__stop__"


def threads_from_env() -> int:
    """Cores the child may take. It hides behind a whole fold, so it needs few, and every core it
    takes is one the folding process is not dispatching on."""
    try:
        n = int(os.environ.get("TT_BIO_PREFETCH_THREADS", os.environ.get("TT_BIO_OF3_PREFETCH_THREADS", "4")))
    except ValueError:
        n = 4
    return max(1, n)


def enabled() -> bool:
    """`TT_BIO_PREFETCH=0` turns the prefetch off (the A leg of an ABBA cell). On by default."""
    from tt_bio.envflags import env_flag
    return env_flag("TT_BIO_PREFETCH", True)


def _share(obj, seen=None):
    """Move every tensor reachable from `obj` into shared memory, in place."""
    import torch

    seen = set() if seen is None else seen
    if id(obj) in seen:
        return
    seen.add(id(obj))
    if isinstance(obj, torch.Tensor):
        if not obj.is_shared():
            obj.share_memory_()
    elif isinstance(obj, dict):
        for v in obj.values():
            _share(v, seen)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _share(v, seen)
    elif dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            _share(getattr(obj, f.name), seen)


def resolve(hook: str):
    mod, _, attr = hook.partition(":")
    return getattr(importlib.import_module(mod), attr)


def _child(req, resp, threads: int):
    """Featurise whatever the parent sends, hand it back over shared memory, until told to stop."""
    for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[k] = str(threads)
    import torch
    import torch.multiprocessing as mp

    mp.set_sharing_strategy("file_system")
    torch.set_grad_enabled(False)
    torch.set_num_threads(threads)
    from tt_bio import esmfold2 as _E

    _E.set_progress(lambda *x, **k: None)   # a prefetch's stages are not the folding job's stages
    while True:
        msg = req.get()
        if msg == _STOP:
            return
        job_id, hook, path, cfg, kw = msg
        try:
            out = resolve(hook)(Path(path), cfg, **kw)
            _share(out)
            resp.put((job_id, out, None))
        except Exception:
            resp.put((job_id, None, traceback.format_exc()))


class HostPrefetch:
    """One slot: the lease's next job, featurised in a child while this one folds.

    `take` returns None for anything that was not prefetched or did not finish, and the caller
    featurises in line.
    """

    def __init__(self, threads: int | None = None):
        self.threads = threads_from_env() if threads is None else threads
        self._proc = self._req = self._resp = None
        self._inflight: dict[str, str] = {}     # job id -> hook
        self._done: dict[str, Any] = {}

    def _start(self) -> None:
        if self._proc is not None and self._proc.is_alive():
            return
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        self._req, self._resp = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=_child, args=(self._req, self._resp, self.threads),
                                 daemon=True, name="tt-bio-prefetch")
        self._proc.start()

    def submit(self, job_id: str, hook: str, path, cfg: dict, **kw) -> None:
        if job_id in self._inflight or job_id in self._done:
            return
        try:
            self._start()
            self._req.put((job_id, hook, str(path), cfg, kw))
            self._inflight[job_id] = hook
        except Exception:
            traceback.print_exc()           # the job featurises itself when its turn comes

    def take(self, job_id: str, hook: str, timeout: float = 600.0):
        """The prefetched result for `job_id`, or None. A result built by a different hook (the
        run's model changed under the same job id) is never handed out."""
        if job_id in self._done:
            want, out = self._done.pop(job_id)
            return out if want == hook else None
        if self._inflight.get(job_id) != hook:
            return None
        try:
            while True:
                got, out, err = self._resp.get(timeout=timeout)
                built_by = self._inflight.pop(got, None)
                if err is not None:
                    print(f"[host-prefetch] {got} failed, featurising in line:\n{err}", flush=True)
                    out = None
                if got == job_id:
                    return out
                if out is not None:
                    self._done[got] = (built_by, out)
        except (_queue.Empty, EOFError, OSError):
            self._inflight.pop(job_id, None)
            return None

    def close(self) -> None:
        try:
            if self._proc is not None and self._proc.is_alive():
                self._req.put(_STOP)
                self._proc.join(timeout=10)
        except Exception:
            pass
        finally:
            self._proc, self._inflight, self._done = None, {}, {}
