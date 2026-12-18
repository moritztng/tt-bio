"""Stage and sub-op host-enqueue vs device-drain attribution for OpenDDE v2 on Blackhole.

Adapted from perf/bxf_mol1/subprof.py (cae4ededc). Measures on the 512-aa page fixture:
  1. Bare warm fold (wall, fold_s, main_cpu_s, proc_cpu_s, host_frac_main, in-fold AICLK).
  2. Synchronised stage split: _residue_trunk, expand_and_refine, _diffusion_pair_cond,
     _pair_z_seam, _atom_cond, edm_sample, _confidences.
  3. Sub-op host-enqueue vs device-drain split inside the trunk, refiner, sampler, and confidence
     families (depth-0 kernel wrappers with synchronize_device before and after).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

TTNN_OPS = (
    "matmul", "linear", "layer_norm", "add", "add_", "mul", "mul_", "sigmoid", "permute",
    "transpose", "reshape", "to_memory_config", "sharded_to_interleaved", "interleaved_to_sharded",
    "concat", "slice", "pad", "repeat", "typecast", "clone", "copy", "experimental",
)
TT_BIO_MODULES = (
    "tt_bio.trimul_tail", "tt_bio.trimul_fused", "tt_bio.bmm_res", "tt_bio.pair_ln",
    "tt_bio.triatt_ln", "tt_bio.triatt_sdpa", "tt_bio.triatt_sdpa_tail", "tt_bio.triatt_qkv",
    "tt_bio.pair_swiglu_ws", "tt_bio.pair_transpose", "tt_bio.sdpa_generic",
    "tt_bio.mm_gres", "tt_bio.mm_gate", "tt_bio.adaln_m5", "tt_bio.recentre", "tt_bio.edm_device",
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--notrace", action="store_true",
                    help="fold with the ttnn trace OFF. The denoise normally replays a captured "
                         "trace, so no Python ttnn op is called inside it and every sub-op wrapper "
                         "is bypassed: sampler.edm charges 45.3 s in one call and 0.456 s of "
                         "sub-ops. Trace off is the only way to see the composition, but it is a "
                         "DIFFERENT fold (per-step dispatch instead of replay), so the result is "
                         "read as composition, never quoted as the sampler's cost.")
    ap.add_argument("--mps", type=int, default=None,
                    help="max_parallel_samples: how many samples share one device denoise call. "
                         "Unset = protenix.DEFAULT_MAX_PARALLEL_SAMPLES (5), which is what ships, so "
                         "a 16-sample census runs four chunks of four and the device-resident EDM "
                         "rollout (lever edm_device, gated on one chunk) does not fire.")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default="")
    ap.add_argument("--families", default="trunk,refiner,conf",
                    help="comma list of family prefixes to charge sub-ops for (sampler is traced)")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    if a.levers:
        os.environ["TT_BIO_LEVERS"] = a.levers

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()

    import ttnn
    import tt_bio.protenix as PX
    import tt_baseline as B
    import clocksample

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_subprof_ddev2_{a.size}_c{_c}"
    one_fold, meta, state = B.build_fold(
        "opendde-v2", msa_dir, tgt, a3m, samples=a.samples, fast=a.fast, instrument=False,
        max_parallel_samples=a.mps, trace=(False if a.notrace else None))[:3]
    m = state.model
    P = m._protenix
    dev = m.dev

    def run_timed(tag):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            mt0 = time.thread_time()
            pt0 = time.process_time()
            fold_s, out = one_fold()
            ttnn.synchronize_device(dev)
            wall = time.perf_counter() - t0
            mt = time.thread_time() - mt0
            pt = time.process_time() - pt0
        sm = clk.summary()
        node = next(iter(sm.values())) if sm else {}
        plddt = out.get("plddt") if isinstance(out, dict) else None
        rec = {
            "wall_s": round(wall, 3), "fold_s": round(fold_s, 3),
            "main_cpu_s": round(mt, 3), "proc_cpu_s": round(pt, 3),
            "host_frac_main": round(mt / max(wall, 1e-9), 4),
            "plddt": plddt, "aiclk": node,
            "load": open("/proc/loadavg").read().split()[:3],
        }
        print(f"[{tag}] {json.dumps(rec)}", flush=True)
        return rec

    cold = run_timed("cold")
    bare = run_timed("bare_warm")

    # ---- pass 1: coarse stage split (sync only at stage boundaries) ------------------------
    stages = defaultdict(float)
    stage_host = defaultdict(float)
    stage_n = defaultdict(int)

    def stage_wrap(name, fn):
        def w(*args, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            mt0 = time.thread_time()
            try:
                return fn(*args, **kw)
            finally:
                t1 = time.perf_counter()
                mt1 = time.thread_time()
                ttnn.synchronize_device(dev)
                stages[name] += time.perf_counter() - t0
                stage_host[name] += mt1 - mt0
                stage_n[name] += 1
        return w

    stage_targets = [
        (m, "_residue_trunk", "residue_trunk"),
        (m, "expand_and_refine", "expand_and_refine"),
        (P, "_diffusion_pair_cond", "diffusion_pair_cond"),
        (P, "_pair_z_seam", "pair_z_seam"),
        (P.diffusion, "_atom_cond", "atom_cond"),
        (PX, "edm_sample", "edm_sample"),
        (P, "_confidences", "confidences"),
    ]
    stage_saved = []
    for obj, attr, name in stage_targets:
        orig = getattr(obj, attr)
        setattr(obj, attr, stage_wrap(name, orig))
        stage_saved.append((obj, attr, orig))

    stage_run = run_timed("stage_warm")
    for obj, attr, orig in stage_saved:
        setattr(obj, attr, orig)

    stage_rows = [{
        "stage": k, "total_s": round(stages[k], 3),
        "main_cpu_s": round(stage_host[k], 3),
        "calls": stage_n[k],
    } for k in sorted(stages, key=lambda k: -stages[k])]
    print("\n=== stage split (bare %.3fs, staged %.3fs) ===" % (bare["fold_s"], stage_run["fold_s"]), flush=True)
    for s in stage_rows:
        print("  STAGE %-24s %7.3fs  main_cpu=%6.3fs  n=%d" % (s["stage"], s["total_s"], s["main_cpu_s"], s["calls"]), flush=True)

    # ---- pass 2: per-family sub-op host-enqueue vs device-drain split ----------------------
    charged = set(a.families.split(","))
    cur = [None]
    depth = [0]
    sub = defaultdict(float)
    sub_host = defaultdict(float)
    sub_n = defaultdict(int)
    fam = defaultdict(float)
    fam_n = defaultdict(int)

    import tt_bio.tenstorrent as _TT
    def sub_wrap(name, fn):
        def w(*args, **kw):
            if depth[0] or _TT.CAPTURING[0] or cur[0] is None or cur[0].split(".")[0] not in charged:
                return fn(*args, **kw)
            depth[0] += 1
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                t1 = time.perf_counter()
                ttnn.synchronize_device(dev)
                k = f"{cur[0]}|{name}"
                sub[k] += time.perf_counter() - t0
                sub_host[k] += t1 - t0
                sub_n[k] += 1
                depth[0] -= 1
        return w

    class fam_wrap:
        def __init__(self, bucket, fn):
            self._b, self._fn = bucket, fn

        def __getattr__(self, k):
            return getattr(self._fn, k)

        def __call__(self, *args, **kw):
            prev = cur[0]
            cur[0] = self._b
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return self._fn(*args, **kw)
            finally:
                ttnn.synchronize_device(dev)
                fam[self._b] += time.perf_counter() - t0
                fam_n[self._b] += 1
                cur[0] = prev

    patched = []

    def patch(obj, attr, name):
        fn = getattr(obj, attr, None)
        if fn is None or not callable(fn):
            return
        setattr(obj, attr, sub_wrap(name, fn))
        patched.append((obj, attr, fn))

    for modname in TT_BIO_MODULES:
        mod = sys.modules.get(modname)
        if mod is None:
            continue
        short = modname.split(".")[-1]
        for attr in dir(mod):
            if attr.startswith("_"):
                continue
            fn = getattr(mod, attr)
            if callable(fn) and getattr(fn, "__module__", "") == modname and not isinstance(fn, type):
                patch(mod, attr, f"{short}.{attr}")

    for op in TTNN_OPS:
        if op == "experimental":
            exp = getattr(ttnn, "experimental", None)
            if exp is None:
                continue
            for attr in ("nlp_create_qkv_heads", "nlp_concat_heads", "typecast", "all_gather_matmul", "minimal_matmul"):
                patch(exp, attr, f"ttnn.experimental.{attr}")
            continue
        patch(ttnn, op, f"ttnn.{op}")

    def wrap_pl(prefix, pl):
        pl.triangle_multiplication_start = fam_wrap(f"{prefix}.trimul_out", pl.triangle_multiplication_start)
        pl.triangle_multiplication_end = fam_wrap(f"{prefix}.trimul_in", pl.triangle_multiplication_end)
        if pl.triangle_attention_start is not None:
            pl.triangle_attention_start = fam_wrap(f"{prefix}.triatt_start", pl.triangle_attention_start)
            pl.triangle_attention_end = fam_wrap(f"{prefix}.triatt_end", pl.triangle_attention_end)
        pl.transition_z = fam_wrap(f"{prefix}.trans_z", pl.transition_z)

    for pl in P.trunk.PF.blocks:
        wrap_pl("trunk", pl)
    for pl in m.refiner.blocks:
        wrap_pl("refiner", pl)
    for pl in P.confidence_head.pf.blocks:
        wrap_pl("conf", pl)
    orig_edm = PX.edm_sample
    PX.edm_sample = fam_wrap("sampler.edm", orig_edm)

    sub_run = run_timed("subop_warm")

    PX.edm_sample = orig_edm
    for obj, attr, fn in patched:
        setattr(obj, attr, fn)

    rows = []
    for k in sorted(sub, key=lambda k: -sub[k]):
        f, name = k.split("|", 1)
        rows.append({
            "family": f, "subop": name, "total_s": round(sub[k], 3),
            "host_s": round(sub_host[k], 3), "drain_s": round(sub[k] - sub_host[k], 3),
            "calls": sub_n[k], "ms_per_call": round(1000.0 * sub[k] / max(sub_n[k], 1), 3),
        })
    fams = [{"family": k, "total_s": round(v, 3), "calls": fam_n[k],
             "ms_per_call": round(1000.0 * v / max(fam_n[k], 1), 3)}
            for k, v in sorted(fam.items(), key=lambda kv: -kv[1])]

    # Aggregate host vs drain per family
    fam_hd = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    for r in rows:
        x = fam_hd[r["family"]]
        x[0] += r["total_s"]; x[1] += r["host_s"]; x[2] += r["drain_s"]; x[3] += r["calls"]
    fam_hd_rows = [{
        "family": k, "charged_s": round(v[0], 3), "host_s": round(v[1], 3),
        "drain_s": round(v[2], 3), "host_share": round(v[1] / max(v[0], 1e-9), 3), "calls": v[3],
    } for k, v in sorted(fam_hd.items(), key=lambda kv: -kv[1][0])]

    out = {
        "model": "opendde-v2", "size": a.size, "samples": a.samples, "fast": a.fast,
        "max_parallel_samples": a.mps,
        "notrace": a.notrace,
        "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
        "levers": a.levers, "charged_families": sorted(charged),
        "cold": cold, "bare_warm": bare, "stage_warm": stage_run, "subop_warm": sub_run,
        "stages": stage_rows, "families": fams, "family_host_drain": fam_hd_rows, "subops": rows,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))

    print("\n=== stage split (bare %.3fs, staged %.3fs) ===" % (bare["fold_s"], stage_run["fold_s"]))
    for s in stage_rows:
        print("  STAGE %-24s %7.3fs  main_cpu=%6.3fs  n=%d" % (
            s["stage"], s["total_s"], s["main_cpu_s"], s["calls"]))
    print("\n=== family host vs drain (subop %.3fs) ===" % sub_run["fold_s"])
    for f in fam_hd_rows:
        print("  FAM %-22s charged=%6.3fs  host=%6.3fs  drain=%6.3fs  host%%=%5.1f%%  n=%d" % (
            f["family"], f["charged_s"], f["host_s"], f["drain_s"], 100 * f["host_share"], f["calls"]))
    print("\n=== top 35 subops ===")
    for r in rows[:35]:
        print("  %-20s %-32s %6.3fs  host=%6.3fs  drain=%6.3fs  n=%5d  %7.3f ms/call" % (
            r["family"], r["subop"], r["total_s"], r["host_s"], r["drain_s"], r["calls"], r["ms_per_call"]))
    print(f"\nWROTE {a.out}")


if __name__ == "__main__":
    main()
