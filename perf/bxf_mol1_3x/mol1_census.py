#!/usr/bin/env python3
"""1-fold synced census of Mol-1 cfcb_512 --fast: exact bmm_res shapes/counts/times + trunk stage breakdown."""
import argparse
import collections
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--fast", action="store_true", default=True)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--width", type=int, default=1)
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

    import ttnn
    import tt_baseline as B
    import clocksample
    from tt_bio import bmm_res, tenstorrent as T, protenix as P
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "mol1")

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_census_c{_c}"
    _one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=a.fast,
        recycling_steps=a.recycles, samples=1)[:3]
    cfg = dict(meta["job_cfg"])
    model = state.model
    dev = model.dev

    def sync():
        ttnn.synchronize_device(dev)

    # First run 1 cold fold (no hooks) to warm caches
    if a.width > 1:
        state.predict_many([tgt] * a.width, cfg)
    else:
        state.predict_one(tgt, cfg)
    sync()

    # Now instrument for 1 warm fold/batch
    bmm_counts = collections.Counter()
    bmm_ms = collections.defaultdict(float)
    bmm_rot_counts = collections.Counter()
    orig_bmm = bmm_res.matmul

    def w_bmm(x, y, *args, **kw):
        sa = tuple(int(d) for d in x.shape)
        ta = bool(kw.get("transpose_a", False))
        tb = bool(kw.get("transpose_b", False))
        odt = str(kw.get("out_dtype", ttnn.bfloat16)).split(".")[-1]
        idt = str(x.dtype).split(".")[-1]
        bt = str(x.memory_config().buffer_type).split(".")[-1]
        ckc = kw.get("compute_kernel_config")
        fid = str(ckc.math_fidelity).split(".")[-1] if ckc is not None else "None"
        rot_arg = kw.get("rot", False)
        sync()
        t0 = time.perf_counter()
        out = orig_bmm(x, y, *args, **kw)
        sync()
        dt = (time.perf_counter() - t0) * 1000.0
        key = f"{sa}|{idt}->{odt}|{bt}|ta={int(ta)},tb={int(tb)}|{fid}"
        bmm_counts[key] += 1
        bmm_ms[key] += dt
        if out is not None and callable(rot_arg):
            bmm_rot_counts[key + f"|rot={int(bool(rot_arg(out)))}"] += 1
        elif out is not None:
            bmm_rot_counts[key + f"|rot={int(bool(rot_arg))}"] += 1
        return out

    bmm_res.matmul = w_bmm

    # Instrument key trunk ops (synced)
    op_ms = collections.defaultdict(float)
    op_n = collections.Counter()

    def wrap_attr(obj, name, label):
        if not hasattr(obj, name):
            return
        orig = getattr(obj, name)
        def wrapped(*args, **kw):
            sync()
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            sync()
            op_ms[label] += (time.perf_counter() - t0) * 1000.0
            op_n[label] += 1
            return r
        setattr(obj, name, wrapped)

    def wrap_mod_cls(cls_obj, name, label):
        if not hasattr(cls_obj, name):
            return
        orig = getattr(cls_obj, name)
        def wrapped(*args, **kw):
            sync()
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            sync()
            op_ms[label] += (time.perf_counter() - t0) * 1000.0
            op_n[label] += 1
            return r
        setattr(cls_obj, name, wrapped)

    # Top-level stage wraps
    wrap_attr(model, "_embedder_atoms", "input_embedder_atoms")
    wrap_attr(model.input_aae, "__call__", "input_aae")
    wrap_attr(model.diff_feat, "c_l", "diff_feat_c_l")
    wrap_attr(model.diff_feat, "p_lm", "diff_feat_p_lm")
    wrap_attr(model.trunk, "_msa", "trunk_msa_total")
    wrap_attr(model, "_diffusion_pair_cond", "diffusion_pair_cond")
    wrap_attr(model.confidence_head, "z_base_from_device", "conf_z_base_dev")
    wrap_attr(model.confidence_head, "confidence_device_reads", "conf_device_reads")

    # Module-level kernel timers
    from tt_bio import trimul_tail, pair_ln, pair_swiglu_ws, triatt_sdpa_tail
    for _cls, _lbl in [
        ("TriangleMultiplication", "trimul_total"),
        ("TriangleAttention", "triatt_total"),
        ("AttentionPairBias", "apb_total"),
        ("PairWeightedAveraging", "pwa_total"),
        ("Transition", "transition_total"),
        ("PairformerLayer", "pf_layer_total"),
        ("MSALayer", "msa_layer_total"),
    ]:
        _c = getattr(T, _cls, None)
        if _c is not None:
            wrap_mod_cls(_c, "__call__", _lbl)
    wrap_mod_cls(trimul_tail, "t1_fused", "trimul_t1_fused")
    wrap_mod_cls(trimul_tail, "t1_fused_wstream", "trimul_t1_wstream")
    wrap_mod_cls(trimul_tail, "fused_tail_ln", "trimul_t2_ln")
    wrap_mod_cls(trimul_tail, "fused_tail_ln_cm", "trimul_t2_cm")
    wrap_mod_cls(pair_ln, "proj", "pair_ln")
    wrap_mod_cls(triatt_sdpa_tail, "run", "triatt_sdpa_tail")
    wrap_mod_cls(pair_swiglu_ws, "run", "pair_swiglu_ws")

    # Also instrument merge_conds if width > 1
    orig_mc = P.merge_conds
    mc_ms = collections.defaultdict(float)
    def w_mc(dm, conds):
        sync()
        t0 = time.perf_counter()
        r = orig_mc(dm, conds)
        sync()
        mc_ms["total"] = (time.perf_counter() - t0) * 1000.0
        return r
    P.merge_conds = w_mc

    with clocksample.during(period=0.5) as clk:
        t0 = time.perf_counter()
        if a.width > 1:
            state.predict_many([tgt] * a.width, cfg)
        else:
            state.predict_one(tgt, cfg)
        sync()
        wall = time.perf_counter() - t0

    bmm_table = []
    for k, cnt in sorted(bmm_counts.items(), key=lambda kv: -bmm_ms[kv[0]]):
        bmm_table.append({
            "key": k, "calls": cnt, "total_ms": round(bmm_ms[k], 2),
            "avg_ms": round(bmm_ms[k] / cnt, 4),
            "s_per_fold": round(bmm_ms[k] / 1000.0 / a.width, 4),
        })
    ops_table = []
    for k, ms in sorted(op_ms.items(), key=lambda kv: -kv[1]):
        ops_table.append({
            "op": k, "calls": op_n[k], "total_ms": round(ms, 2),
            "avg_ms": round(ms / max(1, op_n[k]), 4),
            "s_per_fold": round(ms / 1000.0 / a.width, 4),
        })
    res = {
        "wall_s": round(wall, 4),
        "s_per_fold": round(wall / a.width, 4),
        "width": a.width,
        "aiclk": clk.summary(),
        "bmm_res": bmm_table,
        "bmm_res_rot": dict(bmm_rot_counts),
        "ops": ops_table,
        "merge_conds_ms": dict(mc_ms),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== CENSUS wall={wall:.3f}s ({wall/a.width:.3f}s/f) ===", flush=True)
    print("--- bmm_res (synced, note per-call sync adds overhead!) ---", flush=True)
    for row in bmm_table:
        print(" ", row, flush=True)
    print("--- ops (nested, synced) ---", flush=True)
    for row in ops_table[:25]:
        print(" ", row, flush=True)


if __name__ == "__main__":
    main()
