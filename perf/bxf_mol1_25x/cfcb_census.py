#!/usr/bin/env python3
"""Warm per-block + reach census for Mol-1 on cfcb_512 (3 recycles, 200 steps, 1 sample)."""
import argparse
import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--step-probe", type=int, default=20)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import ttnn
    import tt_bio.protenix as P
    import tt_bio.tenstorrent as T
    import tt_bio.bmm_res as BR
    import tt_bio.pair_ln as PLN
    import tt_bio.triatt_ln as TLN
    import tt_bio.triatt_sdpa_tail as TST
    import tt_bio.trimul_tail as TT
    import tt_bio.dit_mcast as DM
    import tt_baseline as B
    import clocksample

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_census_mol1_{a.size}_c{_c}"
    one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=a.fast, instrument=False,
        recycling_steps=a.recycles, samples=a.samples)[:3]
    m = state.model
    dev = m.diffusion.dev
    card = os.environ.get("TT_VISIBLE_DEVICES", "?")

    def run_timed(tag):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, res = one_fold()
            ttnn.synchronize_device(dev)
            wall = time.perf_counter() - t0
        sm = clk.summary()
        node_clk = next(iter(sm.values())) if sm else {}
        load = open("/proc/loadavg").read().split()[:3]
        plddt = res.get("plddt") if isinstance(res, dict) else None
        ptm = res.get("ptm") if isinstance(res, dict) else None
        print(f"[{tag}] wall={wall:.3f}s fold_s={fold_s:.3f}s plddt={plddt} ptm={ptm} aiclk={node_clk} load={load}", flush=True)
        return {"wall_s": round(wall, 3), "fold_s": round(fold_s, 3), "plddt": plddt, "ptm": ptm, "aiclk": node_clk, "loadavg": load}

    cold = run_timed("cold")
    bare = run_timed("bare_warm")

    coarse = defaultdict(float)
    coarse_n = defaultdict(int)
    probe = {}

    def sync_wrap(bucket, fn):
        def w(*args, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            try:
                return fn(*args, **kw)
            finally:
                ttnn.synchronize_device(dev)
                coarse[bucket] += time.perf_counter() - t0
                coarse_n[bucket] += 1
        return w

    origs = {}
    for obj, attr, bucket in [
        (state, "_protenix_inputs", "featurise"),
        (state, "_protenix_emit", "write"),
        (m, "_trunk_stage", "trunk_stage"),
        (m, "_diffusion_pair_cond", "diff_pair_cond"),
        (m, "_confidence_start", "conf_start"),
        (m, "_confidences", "conf_samples"),
        (m.trunk, "host_inputs", "trunk_host_inputs"),
    ]:
        origs[(id(obj), attr)] = (obj, attr, getattr(obj, attr))
        setattr(obj, attr, sync_wrap(bucket, getattr(obj, attr)))

    orig_edm = P.edm_sample
    def edm_coarse(*args, **kw):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        x = orig_edm(*args, **kw)
        ttnn.synchronize_device(dev)
        coarse["diff_denoise"] += time.perf_counter() - t0
        coarse_n["diff_denoise"] += 1
        tr = getattr(m.diffusion, "_trace", None)
        if a.step_probe and tr is not None:
            ttnn.synchronize_device(dev)
            tp0 = time.perf_counter()
            for _ in range(a.step_probe):
                ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            probe["device_step_ms"] = round(1000.0 * (time.perf_counter() - tp0) / a.step_probe, 3)
            probe["device_200steps_s"] = round(probe["device_step_ms"] * 0.2, 3)
            probe["wall_step_ms"] = round(1000.0 * coarse["diff_denoise"] / 200.0, 3)
            probe["host_gap_200steps_s"] = round(coarse["diff_denoise"] - probe["device_step_ms"] * 0.2, 3)
        return x
    P.edm_sample = edm_coarse

    coarse_run = run_timed("coarse_warm")
    for obj, attr, fn in origs.values():
        setattr(obj, attr, fn)
    P.edm_sample = orig_edm

    fine = defaultdict(float)
    fine_n = defaultdict(int)
    fine_host = defaultdict(float)
    fine_drain = defaultdict(float)

    class fine_wrap:
        def __init__(self, bucket, fn):
            self._bucket, self._fn = bucket, fn
        def __getattr__(self, k):
            return getattr(self._fn, k)
        def __call__(self, *args, **kw):
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = self._fn(*args, **kw)
            t1 = time.perf_counter()
            ttnn.synchronize_device(dev)
            t2 = time.perf_counter()
            b = self._bucket
            fine[b] += t2 - t0
            fine_host[b] += t1 - t0
            fine_drain[b] += t2 - t1
            fine_n[b] += 1
            return r

    def wrap_pl(prefix, pl):
        pl.triangle_multiplication_start = fine_wrap(f"{prefix}.trimul_out", pl.triangle_multiplication_start)
        pl.triangle_multiplication_end = fine_wrap(f"{prefix}.trimul_in", pl.triangle_multiplication_end)
        if pl.triangle_attention_start is not None:
            pl.triangle_attention_start = fine_wrap(f"{prefix}.triatt_start", pl.triangle_attention_start)
            pl.triangle_attention_end = fine_wrap(f"{prefix}.triatt_end", pl.triangle_attention_end)
        pl.transition_z = fine_wrap(f"{prefix}.trans_z", pl.transition_z)
        if pl.transform_s:
            pl.attention_pair_bias = fine_wrap(f"{prefix}.apb", pl.attention_pair_bias)
            pl.transition_s = fine_wrap(f"{prefix}.trans_s", pl.transition_s)

    for pl in m.trunk.TPL:
        wrap_pl("tpl", pl)
    for i, (opm, pwa, tm, pl) in enumerate(m.trunk.MSA):
        opm_w = fine_wrap("msa.opm", opm)
        pwa_w = fine_wrap("msa.pwa", pwa) if pwa is not None else None
        tm_w = fine_wrap("msa.trans_m", tm) if tm is not None else None
        wrap_pl("msa", pl)
        m.trunk.MSA[i] = (opm_w, pwa_w, tm_w, pl)
    for i, pl in enumerate(m.trunk.PF.blocks):
        prefix = "pairmixer_448" if pl.triangle_attention_start is None else "pairformer_320"
        wrap_pl(prefix, pl)
    for pl in m.confidence_head.pf.blocks:
        wrap_pl("conf_448", pl)
    m.trunk.trunk_input = fine_wrap("trunk_input", m.trunk.trunk_input)
    m._diffusion_pair_cond = fine_wrap("diff_pair_cond", m._diffusion_pair_cond)
    P.edm_sample = fine_wrap("diff_denoise", P.edm_sample)

    for lst in (DM.STATS_GRES, DM.STATS_FUSED, DM.STATS_QKVG, BR.STATS, PLN.STATS,
                TLN.STATS, TST.STATS, TT.T1_STATS, TT.T2_STATS):
        if isinstance(lst, list):
            for idx in range(len(lst)):
                lst[idx] = 0
    fine_run = run_timed("fine_warm")

    active_levers = sorted(m._levers | getattr(m, "_size_levers", frozenset()))
    stats = {
        "active_levers_512": active_levers,
        "n_active_levers_512": len(active_levers),
        "n_cycles": m.trunk.N_CYCLES,
        "recycling_steps": meta.get("recycling_steps"),
        "dit_dtype": str(getattr(m.diffusion, "_dit_dtype", None)),
        "dit_lp": None if getattr(m.diffusion, "_dit_lp", None) is None else str(m.diffusion._dit_lp),
        "dit_mcast_gres": list(DM.STATS_GRES),
        "dit_mcast_fused": list(DM.STATS_FUSED),
        "dit_mcast_qkvg": list(DM.STATS_QKVG),
        "trimul_routes": dict(getattr(T, "TRIMUL_ROUTES", {})),
        "t1_stats": list(getattr(TT, "T1_STATS", [])),
        "t1_why": dict(getattr(TT, "T1_WHY", {})),
        "t2_stats": list(getattr(TT, "T2_STATS", [])),
        "bmm_res_stats": list(getattr(BR, "STATS", [])),
        "pair_ln_stats": list(getattr(PLN, "STATS", [])),
        "triatt_ln_stats": list(getattr(TLN, "STATS", [])),
        "triatt_sdpa_tail_stats": list(getattr(TST, "STATS", [])),
        "programs": int(dev.num_program_cache_entries()),
    }
    res = {
        "model": "mol1",
        "target": a.target,
        "size": a.size,
        "recycles": a.recycles,
        "fast": a.fast,
        "card": card,
        "tt_bio_levers_env": os.environ.get("TT_BIO_LEVERS"),
        "cold": cold,
        "bare_warm": bare,
        "coarse_warm": coarse_run,
        "coarse_s": {k: round(v, 3) for k, v in sorted(coarse.items(), key=lambda kv: -kv[1])},
        "coarse_n": dict(coarse_n),
        "diff_probe": probe,
        "fine_warm": fine_run,
        "fine_rows": [
            {
                "family": k,
                "total_s": round(fine[k], 3),
                "host_s": round(fine_host[k], 3),
                "drain_s": round(fine_drain[k], 3),
                "calls": fine_n[k],
                "ms_per_call": round(1000.0 * fine[k] / fine_n[k], 3) if fine_n[k] else 0.0,
                "share_of_bare_pct": round(100.0 * fine[k] / bare["wall_s"], 1),
            }
            for k in sorted(fine, key=lambda k: -fine[k])
        ],
        "stats": stats,
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\n=== SUMMARY bare={bare['wall_s']}s coarse={coarse_run['wall_s']}s fine={fine_run['wall_s']}s ===", flush=True)
    print("COARSE:", res["coarse_s"], flush=True)
    print("DIFF_PROBE:", probe, flush=True)
    print("DIT_STATE:", {"dtype": stats["dit_dtype"], "lp": stats["dit_lp"],
                         "gres": stats["dit_mcast_gres"], "fused": stats["dit_mcast_fused"], "qkvg": stats["dit_mcast_qkvg"]}, flush=True)
    for row in res["fine_rows"]:
        print(f"  {row['family']:26s} {row['total_s']:7.3f}s ({row['share_of_bare_pct']:5.1f}%) "
              f"host={row['host_s']:6.3f}s drain={row['drain_s']:6.3f}s n={row['calls']:4d} {row['ms_per_call']:6.2f} ms/c", flush=True)
    print("REACH:", {k: stats[k] for k in ("t1_stats", "t2_stats", "bmm_res_stats", "pair_ln_stats",
                                           "triatt_ln_stats", "triatt_sdpa_tail_stats")}, flush=True)


if __name__ == "__main__":
    main()
