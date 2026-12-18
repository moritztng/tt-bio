#!/usr/bin/env python3
"""Single-process traced lever & stage-ablation screen for G2 small sizes (128 b32/b64, 256 b8/b16).

Opens the device and loads RFD4 weights ONCE, then measures each candidate knob/ablation
against an adjacent baseline in the same process with AICLK sampled during every timed burst.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402


def _clk(c):
    return {
        "aiclk": c.summary(),
        "watts": {i: {"min": round(min(w), 1), "median": round(statistics.median(w), 1),
                      "max": round(max(w), 1)} for i, w in c.power.items() if w},
    }


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a.float() - b.float()).pow(2).mean().sqrt().item()
    r = a.float().pow(2).mean().sqrt().item()
    return d / max(r, 1e-12)


def _clear_caches():
    from tt_bio import bmm_res, pair_swiglu_ws, trimul_tail
    trimul_tail._CACHE.clear()
    trimul_tail.T1_REFUSED.clear()
    bmm_res._CACHE.clear()
    pair_swiglu_ws._CACHE.clear()


def _measure_traced(dev, trunk, s, z, cond, masks, levers, reps: int, want_out: bool = False):
    from tt_bio import tenstorrent as T

    def free(ts):
        for t in ts:
            if t is not None and t.is_allocated():
                ttnn.deallocate(t)

    def run_one():
        return trunk.run_pass(ttnn.clone(s), ttnn.clone(z), cond, masks)

    with T.lever_scope(levers):
        out0 = run_one()
        ttnn.synchronize_device(dev)
        ref_z = ttnn.to_torch(out0[1]).float().cpu() if want_out else None
        ref_s = ttnn.to_torch(out0[0]).float().cpu() if want_out else None
        free(out0)
        tid, tres = T.capture_trace(dev, run_one)
        ttnn.synchronize_device(dev)
        ms = []
        with clocksample.during(period=0.1) as clk:
            for _ in range(reps):
                t = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                ms.append(1e3 * (time.perf_counter() - t))
        ttnn.release_trace(dev, tid)
        free(tres)
        ttnn.synchronize_device(dev)
    return {
        "ms_median": round(statistics.median(ms), 3),
        "ms_min": round(min(ms), 3),
        "clk": _clk(clk),
        "load": round(os.getloadavg()[0], 2),
    }, (ref_s, ref_z)


def _set_fidelity(trunk, target: str, fid):
    """Temporarily override fidelity on target subsystem ('t1', 'pair_relu', 'all_pair')."""
    from tt_bio.rfd4 import trunk as TR
    saved = []
    f_ckc = TR._with_fidelity(trunk.compute_kernel_config, fid)
    for pu in trunk.pair_updates.values():
        if target in ("t1", "all_pair"):
            for tri in (pu.tri_out, pu.tri_in):
                saved.append((tri, "compute_kernel_config", tri.compute_kernel_config))
                tri.compute_kernel_config = f_ckc
        if target in ("pair_relu", "all_pair"):
            saved.append((pu, "compute_kernel_config", pu.compute_kernel_config))
            pu.compute_kernel_config = f_ckc
    return saved


def _restore(saved):
    for obj, attr, val in reversed(saved):
        if isinstance(obj, dict):
            obj[attr] = val
        elif val is _MISSING:
            delattr(obj, attr)
        else:
            setattr(obj, attr, val)


_MISSING = object()


def _apply_attrs(pairs):
    saved = []
    for obj, attr, val in pairs:
        if isinstance(obj, dict):
            saved.append((obj, attr, obj[attr]))
            obj[attr] = val
        else:
            saved.append((obj, attr, getattr(obj, attr, _MISSING)))
            setattr(obj, attr, val)
    return saved


def run_suite(dev, trunk, cfg, n: int, b: int, reps: int, out_path: Path):
    from tt_bio import bmm_res, trimul_tail as TT
    from tt_bio.rfd4 import trunk_bias_fused as TBF
    from tt_bio.rfd4 import trunk as TR

    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0, z0 = torch.randn(b, n, tok, generator=g), torch.randn(b, n, n, pair, generator=g)
    c0 = torch.randn(b, n, dc, generator=g)
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(torch.ones(b, n), dev, residual_dtype=ttnn.float32)
    s, z, cond = up(s0, ttnn.float32), up(z0, trunk.pair_residual_dtype), up(c0, ttnn.bfloat16)

    base_levers = set(trunk._levers)
    _clear_caches()
    base_res, (base_s, base_z) = _measure_traced(dev, trunk, s, z, cond, masks, base_levers, reps, want_out=True)
    bms = base_res["ms_median"]
    print(f"[n={n} b={b}] BASE={bms:.2f}ms (min {base_res['ms_min']:.2f}ms) clk={base_res['clk']['aiclk']}", flush=True)

    results = {"n": n, "batch": b, "reps": reps, "base": base_res, "probes": {}}

    def probe(name, *, levers=None, attrs=(), fidel=None, abl=False):
        saved = []
        lev = base_levers if levers is None else levers
        try:
            if attrs:
                saved.extend(_apply_attrs(attrs))
            if fidel is not None:
                saved.extend(_set_fidelity(trunk, fidel[0], fidel[1]))
            _clear_caches()
            t1_before = list(TT.T1_STATS)
            t2cm_before = list(TT.T2CM_STATS)
            r, (ps, pz) = _measure_traced(dev, trunk, s, z, cond, masks, lev, reps, want_out=not abl)
            t1_delta = [TT.T1_STATS[0] - t1_before[0], TT.T1_STATS[1] - t1_before[1]]
            t2cm_delta = [TT.T2CM_STATS[0] - t2cm_before[0], TT.T2CM_STATS[1] - t2cm_before[1]]
            sp = round(bms / r["ms_median"], 4)
            delta_ms = round(r["ms_median"] - bms, 3)
            rec = {**r, "speedup": sp, "delta_ms": delta_ms, "t1_sd": t1_delta, "t2cm_sd": t2cm_delta}
            if not abl and pz is not None:
                rec["z_rel_rms"] = round(_rel_rms(base_z, pz), 5)
                rec["s_rel_rms"] = round(_rel_rms(base_s, ps), 5)
                rec["exact"] = bool(torch.equal(base_z, pz) and torch.equal(base_s, ps))
            results["probes"][name] = rec
            print(f"  {name:28s} {r['ms_median']:7.2f}ms ({delta_ms:+6.2f}ms, {sp:.4f}x) "
                  f"t1={t1_delta} cm={t2cm_delta} exact={rec.get('exact', '-')} zrms={rec.get('z_rel_rms', '-')} "
                  f"clk={r['clk']['aiclk']}", flush=True)
        except Exception as e:
            results["probes"][name] = {"error": f"{type(e).__name__}: {e}"}
            print(f"  {name:28s} ERROR: {type(e).__name__}: {e}", flush=True)
        finally:
            _restore(saved)
            _clear_caches()

    # 1. trimul_t1b8_near (critical for b64 / b16!)
    probe("t1b8_near", levers=base_levers | {"trimul_t1b8_near"})

    # 2. T2_BLOCK[(8,12)] SBW=4 (won -0.51 s/d bit-exact on WH!) + T2 opts + T2_PSIG + T1_STATS
    probe("T2_SBW=4", attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])
    probe("T2_SBW=3", attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 3))])
    probe("T2_SBW=2", attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 2))])
    probe("T2_LN_BATCH=1", attrs=[(TT, "T2_LN_BATCH", True)])
    probe("T2_SBW4+LN_BATCH", attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4)), (TT, "T2_LN_BATCH", True)])
    probe("t2_psig", levers=base_levers | {"trimul_t2_psig"})
    probe("t2_psig+SBW4", levers=base_levers | {"trimul_t2_psig"},
          attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])
    probe("t1_stats", levers=base_levers | {"trimul_t1_stats"})
    probe("t1_stats+stats2", levers=base_levers | {"trimul_t1_stats", "trimul_t1_stats2"})

    # 3. Batched T2CM (B > 1) — eliminates all 14 permute_back_pk calls!
    probe("T2CM_BATCH_P1", attrs=[(TT, "T2CM_BATCH", True), (TT, "T2CM_MIN_P", 1)])
    probe("T2CM_BATCH_P2", attrs=[(TT, "T2CM_BATCH", True), (TT, "T2CM_MIN_P", 2)])
    probe("T2CM_BATCH_P1+SBW4", attrs=[(TT, "T2CM_BATCH", True), (TT, "T2CM_MIN_P", 1),
                                       (TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])
    probe("T2CM_BATCH_P2+SBW4", attrs=[(TT, "T2CM_BATCH", True), (TT, "T2CM_MIN_P", 2),
                                       (TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])
    if b in (64, 16):
        probe("near+T2CM_P1+SBW4", levers=base_levers | {"trimul_t1b8_near"},
              attrs=[(TT, "T2CM_BATCH", True), (TT, "T2CM_MIN_P", 1),
                     (TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])
        probe("near+T2_SBW4", levers=base_levers | {"trimul_t1b8_near"},
              attrs=[(TT.T2_BLOCK, (8, 12), (2, 12, 1, 2, 4))])

    # 4. bmm_res probes (depth 4/8, a_depth, res_a, no_bres, no_read_rot)
    probe("bmm_depth=4", attrs=[(bmm_res, "FORCE_SPLIT", 1), (bmm_res, "FORCE_DEPTH", 4),
                                (bmm_res, "FORCE_BUDGET", 1200 * 1024)])
    probe("bmm_depth=8", attrs=[(bmm_res, "FORCE_SPLIT", 1), (bmm_res, "FORCE_DEPTH", 8),
                                (bmm_res, "FORCE_BUDGET", 1200 * 1024)])
    probe("bmm_a_depth=4", attrs=[(bmm_res, "FORCE_SPLIT", 1), (bmm_res, "FORCE_A_DEPTH", 4),
                                  (bmm_res, "FORCE_DEPTH", 4), (bmm_res, "FORCE_BUDGET", 1200 * 1024)])
    probe("bmm_res_a=1", attrs=[(bmm_res, "FORCE_RES_A", True)])
    probe("bmm_no_read_rot", attrs=[(bmm_res, "READ_ROT", False)])
    probe("no_trimul_bres", levers=base_levers - {"trimul_bres"})

    # 5. Token linear (seq_linear untaped)
    probe("SEQ_MM_UNTAPED=1", attrs=[(TBF, "SEQ_MM_UNTAPED", True)])

    # 6. Individual T1 BH opts (only on primary cells 128:32 and 256:8 to save time)
    if (n, b) in ((128, 32), (256, 8)):
        for k, val in [
            ("T1_WFL=1", (TT, "T1_WFL", 1)),
            ("T1_PSIG_NOSTALL=1", (TT, "T1_PSIG_NOSTALL", True)),
            ("T1_RR=1", (TT, "T1_RR", True)),
            ("T1_Q_ORDER=4", (TT, "T1_Q_ORDER", 4)),
            ("T1_H_OUTER=1", (TT, "T1_H_OUTER", True)),
            ("T1_GATH_WR=1", (TT, "T1_GATH_WR", True)),
            ("T1_LN_BATCH=1", (TT, "T1_LN_BATCH", True)),
            ("T1_SPLIT=1", (TT, "T1_SPLIT", 1)),
            ("T1_MCAST=1", (TT, "T1_MCAST", 1)),
            ("T1_FGD=2", (TT, "T1_FGD", 2)),
            ("T1_ZPRE=2", (TT, "T1_ZPRE", 2)),
            ("T1_ROWS=16", (TT, "T1_ROWS", 16)),
            ("T1_ROWS=4", (TT, "T1_ROWS", 4)),
        ]:
            probe(k, attrs=[val])

        # 7. Fidelity probes (LoFi speed & numerics on pair_relu / trimul)
        probe("pair_relu_LoFi", levers=base_levers - {"pair_block_hifi2"},
              fidel=("pair_relu", ttnn.MathFidelity.LoFi))
        probe("trimul_LoFi", levers=base_levers - {"trimul_gin_hifi2", "trimul_tail_hifi2", "trimul_bres_hifi2"},
              fidel=("t1", ttnn.MathFidelity.LoFi))
        probe("all_pair_LoFi",
              levers=base_levers - {"pair_block_hifi2", "trimul_gin_hifi2", "trimul_tail_hifi2", "trimul_bres_hifi2"},
              fidel=("all_pair", ttnn.MathFidelity.LoFi))

        # 8. Stage ablations
        for bit, lbl in [(1, "T1_ABL1_nomm"), (2, "T1_ABL2_nowr"), (4, "T1_ABL4_nord"), (8, "T1_ABL8_noln")]:
            probe(lbl, attrs=[(TT, "T1_ABL", bit)], abl=True)
        for bit, lbl in [(1, "T2_ABL1_nomm"), (2, "T2_ABL2_nowr"), (4, "T2_ABL4_nord"), (8, "T2_ABL8_noln")]:
            probe(lbl, attrs=[(TT, "T2_ABL", bit)], abl=True)
        for bit, lbl in [(1, "BRES_ABL1_nomm"), (2, "BRES_ABL2_nowr"), (4, "BRES_ABL4_noa"), (8, "BRES_ABL8_nob")]:
            probe(lbl, attrs=[(bmm_res, "FORCE_ABL", bit), (bmm_res, "FORCE_SPLIT", 1),
                              (bmm_res, "FORCE_BUDGET", 1200 * 1024)], abl=True)

    # Free cell tensors
    for t in [s, z, cond] + list(masks.values() if isinstance(masks, dict) else masks):
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cases", default="128:32,256:8,128:64,256:16")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    a = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N
    from tt_bio.rfd4 import trunk as TR

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(a.weights)
    cfg = config["nn"]
    trunk = TR.Trunk(T.WeightScope({k: v.float() for k, v in N._sub(state, "nn.").items()}),
                     TR.compute_kernel_config(), nlayers=cfg["nlayers"], n_heads=cfg["nheads"],
                     every_n=cfg["update_pair_repr_every_n"], residual_dtype=ttnn.float32)

    out_dir = Path(a.out_dir)
    for item in a.cases.split(","):
        n_s, b_s = item.strip().split(":")
        run_suite(dev, trunk, cfg, int(n_s), int(b_s), a.reps, out_dir / f"probe_{n_s}_b{b_s}.json")


if __name__ == "__main__":
    main()
