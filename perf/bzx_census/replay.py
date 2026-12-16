#!/usr/bin/env python3
"""BZX census, device-time arm: one live PairformerLayer / MSALayer call, eager vs trace replay.

The phases arm says how long a stage takes with the host in the loop (synced wall) and how much
main-thread CPU it spends issuing. This arm takes the same unit off the host: a real call is grabbed
mid-fold (inputs cloned on device, shipped shapes), then timed (a) eager, synced per call, with the
issue CPU beside it, and (b) captured once into a ttnn trace and replayed, which is device time with
no Python and no dispatch in it. eager - replay is the host/dispatch cost of that unit.
Values in the replayed buffers do not matter for cycle counts; the output is not used.
"""
from __future__ import annotations

import argparse, json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(ROOT / "perf"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--pf-call", type=int, default=100, help="which PairformerLayer call of the fold to grab")
    ap.add_argument("--msa-call", type=int, default=5)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import tt_baseline as B
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(ROOT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=None)
    fix = ROOT / "perf" / "size512" / "fixtures"
    one_fold, meta, state = B.build_fold("boltz2", ROOT / ".msa_xmodel_boltz2_512", fix / "cdk2x2_512.yaml",
                                         fix / "cdk2x2_512.a3m", fast=a.fast)[:3]
    import ttnn
    import tt_bio.tenstorrent as T
    out = {"fast": a.fast, "card": os.environ.get("TT_VISIBLE_DEVICES"), "units": {},
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    flush = lambda: a.out.write_text(json.dumps(out, indent=1))
    grabbed, seen = {}, {}

    def clone(x):
        return ttnn.clone(x) if isinstance(x, ttnn.Tensor) else x

    def grabber(name, cls, nth):
        orig = cls.__call__

        def w(self, *args, **kw):
            seen[name] = seen.get(name, 0) + 1
            if seen[name] == nth and name not in grabbed and not T.CAPTURING[0]:
                grabbed[name] = (self, [clone(x) for x in args], {k: clone(v) for k, v in kw.items()}, orig)
            return orig(self, *args, **kw)
        cls.__call__ = w
        return orig

    fold_s, _ = one_fold()                       # cold
    out["cold_s"] = round(fold_s, 3)
    origs = {"PairformerLayer": grabber("PairformerLayer", T.PairformerLayer, a.pf_call),
             "MSALayer": grabber("MSALayer", T.MSALayer, a.msa_call)}
    fold_s, _ = one_fold()                       # warm, grabs
    out["grab_fold_s"] = round(fold_s, 3)
    out["calls_per_fold"] = dict(seen)
    T.PairformerLayer.__call__ = origs["PairformerLayer"]
    T.MSALayer.__call__ = origs["MSALayer"]
    dev = T.get_device()
    out["trace_region_bytes"] = T.trace_region_size()

    def free(o):
        for x in (o if isinstance(o, (tuple, list)) else (o,)):
            if isinstance(x, ttnn.Tensor):
                try:
                    ttnn.deallocate(x)
                except Exception:
                    pass

    for name, (self, args, kw, fn) in grabbed.items():
        u = out["units"][name] = {}
        eager = []
        for i in range(a.reps + 2):
            ca, ck = [clone(x) for x in args], {k: clone(v) for k, v in kw.items()}
            ttnn.synchronize_device(dev)
            t0, c0 = time.perf_counter(), time.thread_time()
            o = fn(self, *ca, **ck)
            c1 = time.thread_time()
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            free(o); free(ca); free(list(ck.values()))
            if i >= 2:
                eager.append((t1 - t0, c1 - c0))
        eager.sort()
        u["eager_ms_median"] = round(1e3 * eager[len(eager) // 2][0], 3)
        u["eager_issue_cpu_ms_median"] = round(1e3 * sorted(c for _, c in eager)[len(eager) // 2], 3)
        flush()
        try:
            ca, ck = [clone(x) for x in args], {k: clone(v) for k, v in kw.items()}
            ttnn.synchronize_device(dev)
            tid, o = T.capture_trace(dev, lambda: fn(self, *ca, **ck))
            for _ in range(2):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            one = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                one.append(time.perf_counter() - t0)
            t0 = time.perf_counter()
            for _ in range(a.reps):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            u["replay_ms_back_to_back"] = round(1e3 * (time.perf_counter() - t0) / a.reps, 3)
            one.sort()
            u["replay_ms_synced_median"] = round(1e3 * one[len(one) // 2], 3)
            ttnn.release_trace(dev, tid)
        except Exception as e:
            u["replay_error"] = repr(e)[:400]
        flush()
        print(name, u, flush=True)
    # Diffusion: per step, the device replay alone (execute_trace bracketed by syncs) against the whole traced
    # step (input copies + replay + blocking readback) and the sampler's host work between steps.
    d = out["diffusion"] = {"exec_s": 0.0, "step_s": 0.0, "n_exec": 0, "n_step": 0, "capture_s": 0.0}
    _ex, _ft, _cap, _smp = ttnn.execute_trace, T.DiffusionModule.forward_traced, T.DiffusionModule._capture_diff_trace, None
    import tt_bio.boltz2 as BZ
    _smp = BZ.AtomDiffusion.sample

    def ex(*args, **kw):
        ttnn.synchronize_device(dev); t0 = time.perf_counter()
        r = _ex(*args, **kw); ttnn.synchronize_device(dev)
        d["exec_s"] += time.perf_counter() - t0; d["n_exec"] += 1
        return r

    def ft(self, *args, **kw):
        t0 = time.perf_counter(); r = _ft(self, *args, **kw)
        d["step_s"] += time.perf_counter() - t0; d["n_step"] += 1
        return r

    def cp(self, *args, **kw):
        t0 = time.perf_counter(); r = _cap(self, *args, **kw); ttnn.synchronize_device(dev)
        d["capture_s"] += time.perf_counter() - t0
        return r

    def smp(self, *args, **kw):
        ttnn.synchronize_device(dev); t0 = time.perf_counter()
        r = _smp(self, *args, **kw); ttnn.synchronize_device(dev)
        d["sample_s"] = time.perf_counter() - t0
        return r
    ttnn.execute_trace, T.DiffusionModule.forward_traced = ex, ft
    T.DiffusionModule._capture_diff_trace, BZ.AtomDiffusion.sample = cp, smp
    fold_s, _ = one_fold()
    ttnn.execute_trace, T.DiffusionModule.forward_traced = _ex, _ft
    T.DiffusionModule._capture_diff_trace, BZ.AtomDiffusion.sample = _cap, _smp
    d["fold_s"] = round(fold_s, 3)
    for k in list(d):
        if isinstance(d[k], float):
            d[k] = round(d[k], 4)
    flush()
    print("diffusion", d, flush=True)
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
