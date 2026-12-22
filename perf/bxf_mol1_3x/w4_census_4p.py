#!/usr/bin/env python3
"""Wave 4 4-pass fine census for Mol-1 cfcb_512 --fast:
Part A: B=6 fold_many unaccounted breakdown (s_trunk_tt _to_host, p_lm+z_term, z_base, conf_futs wait, _free_ttnn_tensors, merge_conds sub-ops)
Part B: B=6 1-step eager synced edm_sample breakdown (atxE, atxD, token_dit adaln/qkvg/sdpa/fc12g/gres)
Part C: B=1 4-pass trunk op breakdown including Template c_z=64 ms/fold
"""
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
    ap.add_argument("--recycles", type=int, default=4)
    ap.add_argument("--width", type=int, default=6)
    ap.add_argument("--attr", action="append", default=[])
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

    for spec in a.attr:
        mod_name, rest = spec.split(":", 1)
        attr_name, val_s = rest.split("=", 1)
        mod = __import__(mod_name, fromlist=[attr_name])
        val = eval(val_s, {"__builtins__": {}}, {"True": True, "False": False, "None": None})
        setattr(mod, attr_name, val)

    import ttnn
    import tt_baseline as B
    import clocksample
    from tt_bio import protenix as P, esmc, tenstorrent as T
    from tt_bio import dit_mcast, ln_split, triatt_ln, triatt_sdpa_tail, trimul_tail, pair_ln, pair_swiglu_ws, bmm_res
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "mol1")

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / "cfcb_512.yaml", fixdir / "cfcb_512.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_w4_census_c{_c}"
    _one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=True,
        recycling_steps=a.recycles, samples=1)[:3]
    cfg = dict(meta["job_cfg"])
    model = state.model
    dev = model.dev

    def sync():
        ttnn.synchronize_device(dev)

    # Warmup B=6 and B=1
    state.predict_many([tgt] * a.width, cfg)
    sync()

    # === Part A: B=6 fold_many fine breakdown (no per-op trunk syncs, only stage seams) ===
    st = collections.defaultdict(float)
    cnt = collections.Counter()

    def wrap_stage(obj, name, key, do_sync=True):
        orig = getattr(obj, name)
        def fn(*args, **kw):
            if do_sync:
                sync()
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            if do_sync:
                sync()
            st[key] += time.perf_counter() - t0
            cnt[key] += 1
            return r
        setattr(obj, name, fn)
        return orig

    orig_th = wrap_stage(model, "_trunk_host_inputs", "trunk_host_inputs", do_sync=False)
    orig_ts = wrap_stage(model, "_trunk_stage", "trunk_stage", do_sync=True)
    orig_tc = wrap_stage(model, "_trunk_cond", "trunk_cond", do_sync=True)
    orig_zbd = wrap_stage(model.confidence_head, "z_base_from_device", "z_base_from_device", do_sync=True)
    orig_pc = wrap_stage(model, "_diffusion_pair_cond", "pair_cond", do_sync=True)
    orig_pzs = wrap_stage(model, "_pair_z_seam", "pair_z_seam", do_sync=True)
    orig_cdr = wrap_stage(model.confidence_head, "confidence_device_reads", "conf_enqueue", do_sync=True)
    orig_ce = wrap_stage(model, "_confidence_enqueue", "_confidence_enqueue_total", do_sync=True)
    orig_mc = wrap_stage(P, "merge_conds", "merge_conds", do_sync=True)
    orig_edm = wrap_stage(P, "edm_sample", "edm_sample", do_sync=True)
    orig_free = esmc._free_ttnn_tensors
    def w_free(*args, **kw):
        sync()
        t0 = time.perf_counter()
        r = orig_free(*args, **kw)
        sync()
        st["free_ttnn_tensors"] += time.perf_counter() - t0
        cnt["free_ttnn_tensors"] += 1
        return r
    esmc._free_ttnn_tensors = w_free

    # Also measure real conf_futs wait inside fold_many by wrapping hostlane Future/result
    orig_fm = model.fold_many
    orig_inp = wrap_stage(state, "_protenix_inputs", "featurise", do_sync=False)
    orig_emit = wrap_stage(state, "_protenix_emit", "emit", do_sync=False)

    # Time _to_host calls inside trunk_cond
    orig_to_host = getattr(P, "_to_host", None)
    if orig_to_host is not None:
        wrap_stage(P, "_to_host", "protenix_to_host", do_sync=True)

    # Wrap confidence host postproc Wait via a tiny hook on _trunk_cond return futures
    orig_fm_inner = model.fold_many
    def w_fm(feats_list, **kw):
        t0 = time.perf_counter()
        out = orig_fm_inner(feats_list, **kw)
        sync()
        st["fold_many_wall"] += time.perf_counter() - t0
        return out
    model.fold_many = w_fm

    # Wrap s_trunk_tt.to_torch / ttnn.from_device during _trunk_cond using a simple flag
    in_tc = [False]
    orig_tc_fn = model._trunk_cond
    def w_tc2(*args, **kw):
        in_tc[0] = True
        try:
            return orig_tc_fn(*args, **kw)
        finally:
            in_tc[0] = False
    model._trunk_cond = w_tc2

    orig_fdev = ttnn.from_device
    def w_fdev(*args, **kw):
        t0 = time.perf_counter()
        r = orig_fdev(*args, **kw)
        dt = time.perf_counter() - t0
        if in_tc[0]:
            st["tc_from_device"] += dt
            cnt["tc_from_device"] += 1
        else:
            st["other_from_device"] += dt
            cnt["other_from_device"] += 1
        return r
    ttnn.from_device = w_fdev

    with clocksample.during(period=0.5) as clk_a:
        t0 = time.perf_counter()
        state.predict_many([tgt] * a.width, cfg)
        sync()
        wall_a = time.perf_counter() - t0

    # Restore Part A wrappers
    model._trunk_host_inputs = orig_th
    model._trunk_stage = orig_ts
    model._trunk_cond = orig_tc
    model.confidence_head.z_base_from_device = orig_zbd
    model._diffusion_pair_cond = orig_pc
    model._pair_z_seam = orig_pzs
    model.confidence_head.confidence_device_reads = orig_cdr
    model._confidence_enqueue = orig_ce
    P.merge_conds = orig_mc
    P.edm_sample = orig_edm
    esmc._free_ttnn_tensors = orig_free
    model.fold_many = orig_fm
    state._protenix_inputs = orig_inp
    state._protenix_emit = orig_emit
    if orig_to_host is not None:
        P._to_host = orig_to_host
    ttnn.from_device = orig_fdev

    part_a = {
        "wall_s": round(wall_a, 4),
        "s_per_fold": round(wall_a / a.width, 4),
        "aiclk": clk_a.summary(),
        "stages_s_per_fold": {k: round(v / a.width, 4) for k, v in sorted(st.items())},
        "counts": dict(cnt),
    }
    print("=== PART A (B=6 stage split) ===", flush=True)
    print(json.dumps(part_a, indent=2), flush=True)

    # === Part A2: Measure conf_futs wait vs enqueue directly ===
    # Run fold_many directly on pre-featurised list to isolate fold_many_tail
    feats_list = [orig_inp(tgt, cfg)[0] if isinstance(orig_inp(tgt, cfg), tuple) else orig_inp(tgt, cfg) for _ in range(1)]
    # Easier: intercept feats_list passed to model.fold_many
    cap_feats = []
    def grab_fm(fl, **kw):
        cap_feats.append((fl, kw))
        return orig_fm(fl, **kw)
    model.fold_many = grab_fm
    state.predict_many([tgt] * a.width, cfg)
    model.fold_many = orig_fm
    fl, fkw = cap_feats[0]

    # Measure direct confidence enqueue + wait + free inside a clean copy
    t_f0 = time.perf_counter()
    conds, auxs = [], []
    for f in fl:
        c, ax = model._trunk_cond(f, n_cycles=fkw.get("n_cycles"), seed=fkw.get("seed"),
                                  return_confidence=True, dev_z_budget=a.width)
        conds.append(c); auxs.append(ax)
    sync(); t_tr = time.perf_counter()
    merged = P.merge_conds(model.diffusion, conds)
    sync(); t_mc = time.perf_counter()
    coords = P.edm_sample(model.diffusion, merged, auxs[0]["N"], n_step=fkw.get("n_step", 200),
                          multiplicity=a.width, max_parallel_samples=a.width,
                          member_seeds=[fkw.get("seed")] * a.width, trace=fkw.get("trace", False))
    sync(); t_ed = time.perf_counter()
    out_c = [coords[b:b + 1] for b in range(a.width)]
    orig_free((merged, conds))
    sync(); t_fr = time.perf_counter()
    conf_futs = [model._confidence_enqueue(auxs[b], fl[b], out_c[b][0]) for b in range(a.width)]
    sync(); t_ce = time.perf_counter()
    _confs = [f.result() for f in conf_futs]
    t_cw = time.perf_counter()
    part_a2 = {
        "trunk_cond_all_spf": round((t_tr - t_f0) / a.width, 4),
        "merge_conds_spf": round((t_mc - t_tr) / a.width, 4),
        "edm_sample_spf": round((t_ed - t_mc) / a.width, 4),
        "free_merged_spf": round((t_fr - t_ed) / a.width, 4),
        "conf_enqueue_spf": round((t_ce - t_fr) / a.width, 4),
        "conf_futs_wait_spf": round((t_cw - t_ce) / a.width, 4),
        "total_spf": round((t_cw - t_f0) / a.width, 4),
    }
    print("=== PART A2 (fold_many exact serial seam, no hostlane overlap on trunk_host_inputs) ===", flush=True)
    print(json.dumps(part_a2, indent=2), flush=True)

    # === Part B: 1-step eager synced breakdown of edm_sample (B=6) ===
    dm = model.diffusion
    d_ms = collections.defaultdict(float)
    d_n = collections.Counter()

    def wrap_d(obj, name, key):
        if not hasattr(obj, name):
            return None
        orig = getattr(obj, name)
        def fn(*args, **kw):
            sync()
            t0 = time.perf_counter()
            r = orig(*args, **kw)
            sync()
            d_ms[key] += (time.perf_counter() - t0) * 1000.0
            d_n[key] += 1
            return r
        setattr(obj, name, fn)
        return orig

    saved_d = []
    for obj, nm, k in [
        (dm.atxE, "__call__", "atxE"),
        (dm.atxD, "__call__", "atxD"),
        (dm, "_denoise_device_m", "denoise_device_m"),
        (dit_mcast, "matmul_gate_add", "dit_mga"),
        (dit_mcast, "fc12g", "dit_fc12g"),
        (dit_mcast, "qkvg", "dit_qkvg"),
        (ln_split, "adaln", "ln_split_adaln"),
    ]:
        if hasattr(obj, nm):
            saved_d.append((obj, nm, wrap_d(obj, nm, k)))

    # Wrap first-level dit blocks (adaln_a, apb, adaln_c, trans)
    for bi, (aa, apb, ac, *_) in enumerate(dm._dit):
        for obj, k in [(aa, "dit_adaln_a"), (apb, "dit_apb"), (ac, "dit_adaln_c"), (tr, "dit_trans")]:
            orig = obj.__call__
            def mk(o, key):
                def fn(*args, **kw):
                    sync(); t0 = time.perf_counter()
                    r = o(*args, **kw)
                    sync(); d_ms[key] += (time.perf_counter() - t0) * 1000.0; d_n[key] += 1
                    return r
                return fn
            obj.__call__ = mk(orig, k)
            saved_d.append((obj, "__call__", orig))

    # Re-create merged conds for 2-step eager (1 warm + 1 timed)
    conds2, auxs2 = [], []
    for f in fl[:a.width]:
        c, ax = model._trunk_cond(f, n_cycles=fkw.get("n_cycles"), seed=fkw.get("seed"),
                                  return_confidence=False, dev_z_budget=a.width)
        conds2.append(c); auxs2.append(ax)
    merged2 = P.merge_conds(dm, conds2)
    merged2["_same_n_real"] = True
    # 1 eager step (trace=False)
    d_ms.clear(); d_n.clear()
    sync(); t_e0 = time.perf_counter()
    P.edm_sample(dm, merged2, auxs2[0]["N"], n_step=2, multiplicity=a.width,
                 max_parallel_samples=a.width, member_seeds=[fkw.get("seed")] * a.width, trace=False)
    sync(); t_e1 = time.perf_counter()
    for obj, nm, orig in reversed(saved_d):
        if orig is not None:
            setattr(obj, nm, orig)
    orig_free((merged2, conds2))
    # Divide by 2 steps and scale to 200 steps/batch -> /width per fold
    part_b = {
        "two_steps_wall_ms": round((t_e1 - t_e0) * 1000.0, 2),
        "per_step_ms": {k: round(v / 2.0, 3) for k, v in sorted(d_ms.items(), key=lambda kv: -kv[1])},
        "calls_per_step": {k: d_n[k] / 2.0 for k in d_n},
        "est_200steps_spf": {k: round((v / 2.0) * 200.0 / 1000.0 / a.width, 4) for k, v in sorted(d_ms.items(), key=lambda kv: -kv[1])},
    }
    print("=== PART B (B=6 eager 1-step edm_sample breakdown) ===", flush=True)
    print(json.dumps(part_b, indent=2), flush=True)

    # === Part C: B=1 4-pass trunk op census (including template c_z=64) ===
    op_ms = collections.defaultdict(float)
    op_n = collections.Counter()
    saved_c = []
    def wc(obj, nm, k):
        if not hasattr(obj, nm):
            return
        orig = getattr(obj, nm)
        def fn(*args, **kw):
            sync(); t0 = time.perf_counter()
            r = orig(*args, **kw)
            sync(); op_ms[k] += (time.perf_counter() - t0) * 1000.0; op_n[k] += 1
            return r
        setattr(obj, nm, fn)
        saved_c.append((obj, nm, orig))

    wc(model.trunk, "_template", "trunk_template_cz64")
    wc(model.trunk, "_msa", "trunk_msa")
    wc(trimul_tail, "t1_fused", "trimul_t1_fused")
    wc(trimul_tail, "t1_fused_wstream", "trimul_t1_wstream")
    wc(trimul_tail, "fused_tail_ln", "trimul_t2_ln")
    wc(pair_ln, "proj", "pair_ln")
    wc(triatt_ln, "ln_qkvgb_heads", "triatt_ln")
    wc(triatt_sdpa_tail, "sdpa_tail", "triatt_sdpa_tail")
    wc(pair_swiglu_ws, "pair_swiglu_hsplit", "pair_swiglu_hsplit")
    wc(pair_swiglu_ws, "pair_swiglu", "pair_swiglu")
    wc(bmm_res, "matmul", "bmm_res")
    for cls_nm, lbl in [("TriangleMultiplication", "trimul_total"), ("TriangleAttention", "triatt_total"),
                        ("AttentionPairBias", "apb_total"), ("Transition", "transition_total")]:
        c = getattr(T, cls_nm, None)
        if c is not None:
            wc(c, "__call__", lbl)

    with clocksample.during(period=0.5) as clk_c:
        t0 = time.perf_counter()
        state.predict_one(tgt, cfg)
        sync()
        wall_c = time.perf_counter() - t0
    for obj, nm, orig in reversed(saved_c):
        setattr(obj, nm, orig)

    part_c = {
        "wall_s": round(wall_c, 4),
        "aiclk": clk_c.summary(),
        "ops": [
            {"op": k, "calls": op_n[k], "total_ms": round(v, 2), "avg_ms": round(v / max(1, op_n[k]), 4)}
            for k, v in sorted(op_ms.items(), key=lambda kv: -kv[1])
        ],
    }
    print("=== PART C (B=1 4-pass trunk op census, note per-call sync overhead) ===", flush=True)
    for row in part_c["ops"]:
        print(" ", row, flush=True)

    res = {"part_a": part_a, "part_a2": part_a2, "part_b": part_b, "part_c": part_c}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print("WROTE", a.out, flush=True)


if __name__ == "__main__":
    main()
