#!/usr/bin/env python3
"""Stage-split rate measurement for Mol-1 fold_many (zero knob env vars)."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path



def _snap_stats():
    out = {}
    for mod_name, attrs in (
        ("tt_bio.triatt_ln", ("STATS",)),
        ("tt_bio.triatt_sdpa_tail", ("STATS",)),
        ("tt_bio.trimul_tail", ("STATS", "RES_STATS", "T1_STATS", "T1_WS_STATS", "T1_OR_STATS", "T2_STATS", "T2PK_STATS", "MASK_STATS")),
        ("tt_bio.bmm_res", ("STATS", "WHOLE_CH_STATS")),
        ("tt_bio.ln_split", ("STATS",)),
        ("tt_bio.dit_mcast", ("STATS_GRES", "STATS_FUSED")),
    ):
        try:
            m = __import__(mod_name, fromlist=["x"])
        except Exception:
            continue
        for attr in attrs:
            v = getattr(m, attr, None)
            if isinstance(v, (list, tuple)) and all(isinstance(x, (int, float)) for x in v):
                short = mod_name.rsplit(".", 1)[-1]; out[f"{short}.{attr}"] = list(v)
    return out

def _hash_cifs(d: Path) -> list[str]:
    return sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(d.rglob("*.cif")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--label", default="stage_b4")
    ap.add_argument("--attr", action="append", default=[], help="module:ATTR=val before build")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    applied_attrs = {}
    for spec in a.attr:
        mod_name, rest = spec.split(":", 1)
        attr_name, val_s = rest.split("=", 1)
        mod = __import__(mod_name, fromlist=[attr_name])
        val = eval(val_s, {"__builtins__": {}}, {"True": True, "False": False, "None": None})
        setattr(mod, attr_name, val)
        applied_attrs[f"{mod_name}.{attr_name}"] = val
    if applied_attrs:
        print(f"ATTRS={applied_attrs}", flush=True)

    import ttnn
    import tt_baseline as B
    import clocksample
    from tt_bio import protenix as P
    from tt_bio import ln_split, dit_mcast
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "mol1")

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_stage_b{a.width}_{a.size}_c{_c}"
    _one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=a.fast,
        recycling_steps=a.recycles, samples=a.samples)[:3]
    base_cfg = dict(meta["job_cfg"])
    struct_root = Path(meta["struct_dir"])

    model = state.model
    dev = model.dev
    rec = {}

    def sync():
        ttnn.synchronize_device(dev)

    def add(k, dt):
        rec[k] = rec.get(k, 0.0) + dt

    # Wrap worker & model methods with synced wall timers
    orig_inputs = state._protenix_inputs
    def w_inputs(*args, **kw):
        t0 = time.perf_counter()
        r = orig_inputs(*args, **kw)
        add("featurise", time.perf_counter() - t0)
        return r
    state._protenix_inputs = w_inputs

    orig_emit = state._protenix_emit
    def w_emit(*args, **kw):
        t0 = time.perf_counter()
        r = orig_emit(*args, **kw)
        add("emit", time.perf_counter() - t0)
        return r
    state._protenix_emit = w_emit

    orig_th = model._trunk_host_inputs
    def w_th(*args, **kw):
        t0 = time.perf_counter()
        r = orig_th(*args, **kw)
        add("trunk_host_inputs_wall", time.perf_counter() - t0)
        return r
    model._trunk_host_inputs = w_th

    orig_ts = model._trunk_stage
    def w_ts(*args, **kw):
        sync(); t0 = time.perf_counter()
        r = orig_ts(*args, **kw)
        sync(); add("trunk_stage", time.perf_counter() - t0)
        return r
    model._trunk_stage = w_ts

    orig_zbd = model.confidence_head.z_base_from_device
    def w_zbd(*args, **kw):
        rec["dev_z_seam_hits"] = rec.get("dev_z_seam_hits", 0) + 1
        sync(); t0 = time.perf_counter()
        r = orig_zbd(*args, **kw)
        sync(); add("z_base_from_device", time.perf_counter() - t0)
        return r
    model.confidence_head.z_base_from_device = w_zbd

    orig_pc = model._diffusion_pair_cond
    def w_pc(*args, **kw):
        sync(); t0 = time.perf_counter()
        r = orig_pc(*args, **kw)
        sync(); add("pair_cond", time.perf_counter() - t0)
        return r
    model._diffusion_pair_cond = w_pc

    orig_pzs = model._pair_z_seam
    def w_pzs(*args, **kw):
        sync(); t0 = time.perf_counter()
        r = orig_pzs(*args, **kw)
        sync(); add("pair_z_seam", time.perf_counter() - t0)
        return r
    model._pair_z_seam = w_pzs

    orig_mc = P.merge_conds
    def w_mc(*args, **kw):
        sync(); t0 = time.perf_counter()
        r = orig_mc(*args, **kw)
        sync(); add("merge_conds", time.perf_counter() - t0)
        return r
    P.merge_conds = w_mc

    orig_ro = model.diffusion.rollout_device
    def w_ro(*args, **kw):
        rec["rollout_device_hits"] = rec.get("rollout_device_hits", 0) + 1
        return orig_ro(*args, **kw)
    model.diffusion.rollout_device = w_ro

    orig_edm = P.edm_sample
    def w_edm(*args, **kw):
        rec["edm_trace_arg"] = bool(kw.get("trace", False))
        sync(); t0 = time.perf_counter()
        r = orig_edm(*args, **kw)
        sync(); add("edm_sample", time.perf_counter() - t0)
        return r
    P.edm_sample = w_edm

    orig_cf = model._confidence_for
    def w_cf(*args, **kw):
        sync(); t0 = time.perf_counter()
        r = orig_cf(*args, **kw)
        sync(); add("confidence", time.perf_counter() - t0)
        return r
    model._confidence_for = w_cf

    orig_cdr = model.confidence_head.confidence_device_reads
    def w_cdr(*args, **kw):
        rec["conf_reads_hits"] = rec.get("conf_reads_hits", 0) + 1
        sync(); t0 = time.perf_counter()
        r = orig_cdr(*args, **kw)
        sync(); add("confidence_enqueue", time.perf_counter() - t0)
        return r
    model.confidence_head.confidence_device_reads = w_cdr

    orig_fm = model.fold_many
    def w_fm(*args, **kw):
        rec["fold_many_trace_arg"] = bool(kw.get("trace", False))
        t0 = time.perf_counter()
        r = orig_fm(*args, **kw)
        sync(); add("fold_many_total", time.perf_counter() - t0)
        return r
    model.fold_many = w_fm

    def run_batch(tag):
        rec.clear()
        sdir = struct_root / tag
        shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True)
        cfg = dict(base_cfg, struct_dir=str(sdir))
        ks0 = _snap_stats()
        ln0 = list(ln_split.STATS) if hasattr(ln_split, "STATS") else []
        g0 = list(dit_mcast.STATS_GRES) if hasattr(dit_mcast, "STATS_GRES") else []
        f0 = list(dit_mcast.STATS_FUSED) if hasattr(dit_mcast, "STATS_FUSED") else []
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            if a.width > 1:
                outs = state.predict_many([tgt] * a.width, cfg)
                metrics = outs[0][0]
                plddts = [o[0].get("plddt") for o in outs]
            else:
                metrics, _best, _feats = state.predict_one(tgt, cfg)
                plddts = [metrics.get("plddt")]
            wall = time.perf_counter() - t0
        sm = clk.summary()
        med = min((v["median"] for v in sm.values()), default=None)
        dg = _hash_cifs(sdir)
        # check max_slot_diff on cif hashes / plddts
        max_plddt_diff = max(abs(x - plddts[0]) for x in plddts if x is not None) if plddts else None
        shutil.rmtree(sdir, ignore_errors=True)
        ln1 = list(ln_split.STATS) if hasattr(ln_split, "STATS") else []
        ln_d = [ln1[i] - ln0[i] for i in range(min(len(ln0), len(ln1)))]
        g1 = list(dit_mcast.STATS_GRES) if hasattr(dit_mcast, "STATS_GRES") else []
        g_d = [g1[i] - g0[i] for i in range(min(len(g0), len(g1)))]
        f1 = list(dit_mcast.STATS_FUSED) if hasattr(dit_mcast, "STATS_FUSED") else []
        ks1 = _snap_stats()
        ks_d = {k: [ks1[k][i] - ks0[k][i] for i in range(min(len(ks0.get(k, [])), len(ks1[k])))] for k in ks1 if k in ks0}
        f_d = [f1[i] - f0[i] for i in range(min(len(f0), len(f1)))]
        stages_spf = {k: round(v / a.width, 4) for k, v in rec.items() if isinstance(v, float)}
        counters = {k: v for k, v in rec.items() if not isinstance(v, float)}
        out = {
            "tag": tag, "wall_s": round(wall, 4), "s_per_fold": round(wall / a.width, 4),
            "aiclk_median": med, "aiclk": sm,
            "plddt": metrics.get("plddt") if isinstance(metrics, dict) else None,
            "ptm": metrics.get("ptm") if isinstance(metrics, dict) else None,
            "max_plddt_diff": max_plddt_diff,
            "n_unique_digests": len(set(dg)),
            "digests": dg[:2],
            "stages_s_per_fold": stages_spf,
            "counters": counters,
            "ln_split_delta": ln_d,
            "dit_gres_delta": g_d,
            "dit_fused_delta": f_d,
            "kernel_stats_delta": ks_d,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }
        print(f"[{tag}] wall={out['wall_s']:.4f}s s/f={out['s_per_fold']:.4f}s aiclk={med} plddt={out['plddt']} uniq_dg={out['n_unique_digests']} counters={counters}", flush=True)
        print(f"  stages/f={stages_spf}", flush=True)
        print(f"  ln_d={ln_d} gres_d={g_d} fused_d={f_d} ks={ks_d}", flush=True)
        return out

    cold = run_batch("cold")
    warmups = [run_batch(f"warm{i}") for i in range(a.warmup)]
    batches = [run_batch(f"b{i}") for i in range(a.batches)]
    med_spf = statistics.median(b["s_per_fold"] for b in batches)
    res = {
        "label": a.label, "target": a.target, "size": a.size,
        "recycles": a.recycles, "steps": B.SAMPLING_STEPS, "samples": a.samples,
        "width": a.width, "fast": a.fast, "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "cold": cold, "warmup": warmups, "batches": batches,
        "median_s_per_fold": round(med_spf, 4),
        "active_levers": sorted(getattr(model, "_levers", ())),
        "size_levers": sorted(getattr(model, "_size_levers", ())),
        "ratio_vs_a100_5p5299": round(4.0 * 5.5299 / med_spf, 3),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== MEDIAN s/f={med_spf:.4f}s ({res['ratio_vs_a100_5p5299']}x vs 8xA100) ===", flush=True)


if __name__ == "__main__":
    main()
