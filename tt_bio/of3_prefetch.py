"""OpenFold3's host prefetch, in a child process that hands its tensors over shared memory.

What it featurises. The worker loop leases one job at a time, so the next job only exists once the
fold leases it ahead (`_WorkerState._lease_and_prefetch_openfold3`, called after the fold's draws).

Why a process. Featurising the next job while the chip folds this one is worth 0.38 s on the page
cell and ~0.92 s on a served fold, but it cannot be done on a thread: ttnn op dispatch holds the
GIL, so the featuriser's Python and the fold's dispatch are strictly serialised and the thread form
measured 1.0-1.2 s a fold SLOWER (`state/bxf/OF3.md` pass 52). A child process owns its own GIL.

Why shared memory. The result is big: a served target's host inputs are 0.75-1.6 GB, which costs
~2.25 s to pickle and ~2.2 s to unpickle, more than the featurisation it hides. `file_system`
sharing names a /dev/shm segment per storage, so the parent maps the bytes rather than copying
them: 0.013 s to receive and touch all 56 tensors of a 1.6 GB set, measured by
`perf/bxf_of3/shm_handover.py`, every tensor `torch.equal` to an in-line featurisation.

NOT `file_descriptor` (torch's default): that makes the RECEIVER connect back to the sender's
resource-sharer thread, which a featurising child does not reliably serve (EOFError in
answer_challenge on the first get).

The result is the sequential result. Featurisation seeds torch, numpy and python's `random` from
the job's own seed, and in a child it seeds a private interpreter, so unlike the thread form it
cannot perturb the folding process's RNG at all. Every conformer still comes from its own seed in
residue order.
"""
from __future__ import annotations

import dataclasses
import os
import shutil
import queue as _queue
import traceback
from pathlib import Path
from typing import Any

_STOP = "__stop__"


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
    from tt_bio._vendor.openfold3.core.data.primitives.structure import query
    from tt_bio.worker import openfold3_host_inputs

    _E.set_progress(lambda *x, **k: None)   # a prefetch's stages are not the folding job's stages
    while True:
        msg = req.get()
        if msg == _STOP:
            return
        job_id, path, cfg, levers = msg
        try:
            with query.background_build():  # conformers on one core: this is hidden behind a fold
                host = openfold3_host_inputs(Path(path), cfg, model_name=cfg.get("model", "openfold3"),
                                             levers=tuple(levers), quiet=True)
            _share(host)
            resp.put((job_id, host, None))
        except Exception:
            resp.put((job_id, None, traceback.format_exc()))
        finally:
            # The staged input was a private copy for this child; the job stages its own.
            if Path(path).parent.name.startswith("tt-bio-pre-"):
                shutil.rmtree(Path(path).parent, ignore_errors=True)


class HostPrefetch:
    """One slot: this chip's next job, featurised in a child while this one folds.

    `take` returns None for anything that was not prefetched or did not finish, and the caller
    featurises in line, so a failure costs latency and never correctness.
    """

    def __init__(self, threads: int = 4):
        self.threads, self._proc, self._req, self._resp = threads, None, None, None
        self._inflight: set[str] = set()
        self._done: dict[str, Any] = {}

    def _start(self) -> bool:
        if self._proc is not None and self._proc.is_alive():
            return True
        import torch.multiprocessing as mp

        ctx = mp.get_context("spawn")
        self._req, self._resp = ctx.Queue(), ctx.Queue()
        self._proc = ctx.Process(target=_child, args=(self._req, self._resp, self.threads),
                                 daemon=True, name="of3-prefetch")
        self._proc.start()
        return True

    def submit(self, job_id: str, path, cfg: dict, levers=()) -> None:
        if job_id in self._inflight or job_id in self._done:
            return
        try:
            self._start()
            self._req.put((job_id, str(path), cfg, tuple(levers)))
            self._inflight.add(job_id)
        except Exception:
            traceback.print_exc()           # the job featurises itself when its turn comes

    def take(self, job_id: str, timeout: float = 600.0):
        if job_id in self._done:
            return self._done.pop(job_id)
        if job_id not in self._inflight:
            return None
        try:
            while True:
                got, host, err = self._resp.get(timeout=timeout)
                self._inflight.discard(got)
                if err is not None:
                    print(f"[of3-prefetch] {got} failed, featurising in line:\n{err}", flush=True)
                    host = None
                if got == job_id:
                    return host
                if host is not None:
                    self._done[got] = host
        except (_queue.Empty, EOFError, OSError):
            self._inflight.discard(job_id)
            return None

    def close(self) -> None:
        try:
            if self._proc is not None and self._proc.is_alive():
                self._req.put(_STOP)
                self._proc.join(timeout=10)
        except Exception:
            pass
        finally:
            self._proc, self._inflight, self._done = None, set(), {}
