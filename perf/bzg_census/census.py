#!/usr/bin/env python3
"""BZG census: where one warm Boltz-2 fold goes, per stage, at the page fixture or at ColabFold's protocol.

Taken from the BZX census (wk/bzx-census perf/bzx_census/census.py) with the protocol made explicit:
  --single     one-row alignment (the query alone), which is how Boltz-2 folds a single sequence
  --recycles / --steps / --samples   default to the shipped 3 / 200 / 1
The default reproduces the page fixture (cdk2x2_512, 35-row a3m, shipped recycles/steps).

Three arms in one process, after one cold fold that is discarded:
  plain   uninstrumented warm folds: wall, main-thread CPU (time.thread_time, the Python-side
          op issue cost), process CPU, AICLK sampled during the fold.
  phases  every named stage wrapped in a device sync on both sides. Per stage: inclusive wall,
          main-thread CPU spent BEFORE the trailing sync (issue cost of that stage), call count.
          issue CPU ~= wall means the stage is dispatch-bound, issue CPU << wall means the device
          is the limit. The syncs cost overlap, so a phases fold is a split, never a wall.
  count   the phases wrappers plus a counter on every ttnn entry point, one fold: ttnn calls
          per stage. Its walls are inflated by the counters and are not reported as time.
"""
from __future__ import annotations

import argparse, hashlib, importlib, json, os, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(ROOT / "perf"))

H = [("state", "prepare"), ("mod", "tt_bio.main:to_batch"), ("mod", "tt_bio.main:write_result")]
B2, TT = "tt_bio.boltz2", "tt_bio.tenstorrent"
STAGES = [f"{B2}:Boltz2.predict_step", f"{B2}:InputEmbedder.forward", f"{TT}:InputAtomEncoderDevice.__call__",
          f"{TT}:PairAssemblyDevice.__call__", f"{TT}:TrunkModule.forward", f"{TT}:TrunkRecycle.__call__",
          f"{TT}:MSAModule.forward", f"{TT}:MSA.__call__", f"{TT}:MSALayer.__call__",
          f"{TT}:OuterProductMean.__call__", f"{TT}:PairWeightedAveraging.__call__",
          f"{TT}:PairformerModule.forward", f"{TT}:Pairformer.__call__", f"{TT}:PairformerLayer.__call__",
          f"{TT}:TriangleMultiplication.__call__", f"{TT}:TriangleAttention.__call__",
          f"{TT}:Transition.__call__", f"{TT}:AttentionPairBias.__call__",
          f"{B2}:DistogramModule.forward", f"{TT}:PairConditioningDevice.__call__",
          f"{B2}:DiffusionConditioning.forward", f"{TT}:AtomPairDevice.__call__",
          f"{B2}:AtomDiffusion.sample", f"{TT}:DiffusionModule.forward",
          f"{B2}:ConfidenceModule.forward", f"{TT}:ConfidenceHeadsDevice.__call__"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--phase-reps", type=int, default=2)
    ap.add_argument("--trace", action="store_const", const=True, default=None)
    ap.add_argument("--no-trace", dest="trace", action="store_const", const=False)
    ap.add_argument("--single", action="store_true", help="fold the query alone (one-row alignment)")
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--no-count", action="store_true", help="skip the ttnn call-count fold")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    import tt_baseline as B
    import clocksample
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps
    B.RECYCLING_STEPS = _resolve_recycling_steps(a.recycles, "boltz2")
    B.SAMPLING_STEPS = a.steps if a.steps is not None else _resolve_sampling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(ROOT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=a.trace)
    fix = ROOT / "perf" / "size512" / "fixtures"
    a3m, msa_dir = fix / "cdk2x2_512.a3m", ROOT / ".msa_bzg_census_512"
    if a.single:
        lines = a3m.read_text().splitlines()
        q = next(i for i, l in enumerate(lines) if l.startswith(">"))
        a3m = a.out.parent / "cdk2x2_512_single.a3m"
        a3m.write_text("\n".join(lines[q:q + 2]) + "\n")
        msa_dir = ROOT / ".msa_bzg_census_512_single"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, fix / "cdk2x2_512.yaml", a3m, samples=a.samples,
                                         fast=a.fast, trace=a.trace, recycling_steps=B.RECYCLING_STEPS)[:3]
    struct_dir = Path(meta["struct_dir"])
    import ttnn
    import tt_bio.tenstorrent as T
    out = {"single": a.single, "samples": a.samples, "a3m_rows": sum(l.startswith(">") for l in a3m.read_text().splitlines()),
           "fast": a.fast, "trace": a.trace, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "recycling_steps": meta.get("recycling_steps"), "sampling_steps": B.SAMPLING_STEPS,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "folds": []}
    flush = lambda: a.out.write_text(json.dumps(out, indent=1))

    ph = {}                      # key -> {"s", "cpu_s", "n", "calls", "top_s"}
    cnt = {"n": 0}
    stack = []

    _syncdev = ttnn.synchronize_device          # bound before the op counters wrap ttnn

    def sync():
        _syncdev(T.get_device())

    capturing = {"on": False}
    _cap = T.capture_trace

    def cap(*args, **kw):            # a sync inside begin/end_trace_capture is a TT_FATAL
        capturing["on"] = True
        try:
            return _cap(*args, **kw)
        finally:
            capturing["on"] = False
    T.capture_trace = cap

    def wrap(key0, fn):
        def w(*args, **kw):
            if capturing["on"] or key0 in stack:   # inside a capture, or a recursive call: no double count
                return fn(*args, **kw)
            key = f"diff/{key0}" if f"{B2}:AtomDiffusion.sample" in stack and "AtomDiffusion" not in key0 else key0
            sync()
            t0, c0, n0 = time.perf_counter(), time.thread_time(), cnt["n"]
            stack.append(key0)
            try:
                return fn(*args, **kw)
            finally:
                stack.pop()
                c1 = time.thread_time()
                sync()
                r = ph.setdefault(key, {"s": 0.0, "cpu_s": 0.0, "n": 0, "calls": 0, "top_s": 0.0})
                dt = time.perf_counter() - t0
                r["s"] += dt; r["cpu_s"] += c1 - c0; r["n"] += 1; r["calls"] += cnt["n"] - n0
                if not stack:
                    r["top_s"] += dt
        return w

    sites = []
    for kind, spec in H + [("mod", s) for s in STAGES]:
        if kind == "state":
            owner, attr = state, spec
        else:
            mod, path = spec.split(":")
            owner = importlib.import_module(mod)
            *cls, attr = path.split(".")
            try:
                for c in cls:
                    owner = getattr(owner, c)
            except AttributeError:
                out.setdefault("missing", []).append(spec); continue
        if not hasattr(owner, attr):
            out.setdefault("missing", []).append(spec); continue
        sites.append((owner, attr, getattr(owner, attr), spec if kind == "mod" else f"state.{spec}"))

    ops = []
    for mod in (ttnn, ttnn.experimental, ttnn.transformer):
        for name in dir(mod):
            fn = getattr(mod, name, None)
            if not name.startswith("_") and callable(fn) and type(fn).__name__ in (
                    "FastOperation", "Operation", "builtin_function_or_method"):
                ops.append((mod, name, fn))
    depth = {"d": 0}

    def cwrap(fn):
        def w(*args, **kw):
            if depth["d"]:
                return fn(*args, **kw)
            depth["d"] = 1
            cnt["n"] += 1
            try:
                return fn(*args, **kw)
            finally:
                depth["d"] = 0
        return w

    def fold(arm):
        ph.clear(); cnt["n"] = 0
        with clocksample.during(period=0.5) as clk:
            t0, c0, p0 = time.perf_counter(), time.thread_time(), time.process_time()
            _s, m = one_fold()
            wall = time.perf_counter() - t0
            cpu, pcpu = time.thread_time() - c0, time.process_time() - p0
        cs = clk.summary().get(0) or {}
        rec = {"arm": arm, "wall_s": round(wall, 3), "fold_s": round(_s, 3), "main_thread_cpu_s": round(cpu, 3),
               "process_cpu_s": round(pcpu, 3), "plddt": m.get("plddt", m.get("complex_plddt")),
               "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
               "loadavg": open("/proc/loadavg").read().split()[:3],
               "cif_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                              for p in sorted(struct_dir.glob("*.cif"))}}
        if ph:
            rec["phases"] = {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items()}
                             for k, v in ph.items()}
        if cnt["n"]:
            rec["ttnn_calls"] = cnt["n"]
        out["folds"].append(rec); flush()
        print(f"[{arm}] wall {wall:.3f} fold {_s:.3f} cpu {cpu:.3f} aiclk {cs.get('median')} "
              f"plddt {rec['plddt']} {list(rec['cif_sha256'].values())}", flush=True)

    fold("cold")
    out["trace_region_bytes"] = T.trace_region_size() if hasattr(T, "trace_region_size") else None
    for i in range(a.reps):
        fold(f"plain{i}")
    for o, at, fn, key in sites:
        setattr(o, at, wrap(key, fn))
    for i in range(a.phase_reps):
        fold(f"phases{i}")
    if not a.no_count:
        for mod, name, fn in ops:
            setattr(mod, name, cwrap(fn))
        fold("count")
        for mod, name, fn in ops:
            setattr(mod, name, fn)
    for o, at, fn, key in sites:
        setattr(o, at, fn)
    fold("plain_after")
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
