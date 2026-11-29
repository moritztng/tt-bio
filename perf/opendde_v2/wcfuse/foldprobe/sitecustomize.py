"""Stage marks inside a fold, for any tree and any harness that spawns its folds: put this directory first on PYTHONPATH.

Python imports `sitecustomize` at start-up in every process, the harness's spawned chip processes included. The import
hook below wraps these calls as their modules load and prints one `FOLDPROBE` line to stderr per call:
  tt_bio.opendde    OpenDDE.fold, ._residue_trunk, .expand_and_refine
  tt_bio.protenix   Protenix._diffusion_pair_cond, ._pair_z_seam, ._confidences, edm_sample
  tt_bio.tenstorrent  Pairformer.__call__ and TriangleMultiplication.__call__ on a pair of FOLDPROBE_MIN_H tokens or
                    more (default 1537), with the pair shape, dtype and what the call added to TRIMUL_T1_BIG_STATS
                    [served, tails T2 declined, refusals] where the tree has it
  tt_bio.hostlane   every submitted job: seconds queued behind the lane's earlier jobs, then its run time
A device call is synchronised on both sides, so its ms is device plus host time of that stage and `start` / `end` are
epochs to join with a clock or power log. Attribution only: the synchronises serialise work a production fold
overlaps, so never quote a wall from a probed run.
"""
import importlib.abc
import importlib.util
import os
import sys
import time

MIN_H = int(os.environ.get("FOLDPROBE_MIN_H", "1537"))


def _say(site, t0, t1, detail=""):
    print(f"FOLDPROBE {site} ms {(t1 - t0) * 1e3:.1f} start {t0:.2f} end {t1:.2f}{detail}", file=sys.stderr, flush=True)


def _mark(call, site, dev, want=None, detail=None):
    """`call` timed between two device synchronises. site: a label or f(args); dev: f(args, kwargs) -> device;
    want: f(args, kwargs) -> bool, False passes the call through; detail: f(args, kwargs) -> g() -> str, built before
    the call (it may consume its input) and read after it."""
    def timed(*a, **kw):
        if want and not want(a, kw):
            return call(*a, **kw)
        import ttnn
        d, more = dev(a, kw), detail(a, kw) if detail else str
        ttnn.synchronize_device(d)
        t0 = time.time()
        out = call(*a, **kw)
        ttnn.synchronize_device(d)
        _say(site(a) if callable(site) else site, t0, time.time(), more())
        return out
    return timed


def _tenstorrent(T):
    def pair(i, name):
        return lambda a, kw: a[i] if len(a) > i else kw[name]

    def detail(get):
        def before(a, kw):
            z, s0 = get(a, kw), list(getattr(T, "TRIMUL_T1_BIG_STATS", ()))
            shape, dtype = tuple(z.shape), z.dtype
            return lambda: f" shape {shape} {dtype} big {[b - a for a, b in zip(s0, getattr(T, 'TRIMUL_T1_BIG_STATS', ()))]}"
        return before

    for cls, site, get in ((T.TriangleMultiplication, lambda a: "trimul_end" if a[0].ending else "trimul_start", pair(1, "x")),
                           (T.Pairformer, "pairformer", pair(2, "z"))):
        cls.__call__ = _mark(cls.__call__, site, lambda a, kw, g=get: g(a, kw).device(),
                             want=lambda a, kw, g=get: g(a, kw).shape[-2] >= MIN_H, detail=detail(get))


def _methods(cls, names, dev=lambda a, kw: a[0].dev):
    for n in names:
        setattr(cls, n, _mark(getattr(cls, n), f"{cls.__name__}.{n}", dev))


def _protenix(P):
    _methods(P.Protenix, ("_diffusion_pair_cond", "_pair_z_seam", "_confidences"))
    P.edm_sample = _mark(P.edm_sample, "edm_sample", lambda a, kw: a[0].dev)


def _opendde(O):
    _methods(O.OpenDDE, ("fold", "_residue_trunk", "expand_and_refine"))


def _hostlane(H):
    submit = H.submit

    def timed_submit(fn, *a, **kw):
        queued = time.time()

        def job(*a, **kw):
            t0 = time.time()
            try:
                return fn(*a, **kw)
            finally:
                _say(f"lane {getattr(fn, '__qualname__', fn)}", t0, time.time(), f" queued_ms {(t0 - queued) * 1e3:.1f}")
        return submit(job, *a, **kw)

    H.submit = timed_submit


PATCHES = {"tt_bio.tenstorrent": _tenstorrent, "tt_bio.protenix": _protenix, "tt_bio.opendde": _opendde,
           "tt_bio.hostlane": _hostlane}


class _Hook(importlib.abc.MetaPathFinder):
    """Hands each module of PATCHES to the normal import machinery, then patches it once it has executed."""
    busy = set()

    def find_spec(self, name, path, target=None):
        if name not in PATCHES or name in self.busy:
            return None
        self.busy.add(name)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self.busy.discard(name)
        run = spec.loader.exec_module

        def exec_module(module):
            run(module)
            PATCHES[name](module)

        spec.loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
