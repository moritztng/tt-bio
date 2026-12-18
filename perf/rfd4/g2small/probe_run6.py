#!/usr/bin/env python3
"""Run 6 probe on Blackhole:
1. Wave v5 token levers (tok_cond_bcast, tok_qkvg_packed, tok_min_mm/_f16, tok_attn_mask_fused v3,
   tok_rms_adaln_packed, fast gate_res/qkv_heads/rfd4_attn) + fixed trimul_t1b8_near at 128 b128 & 256 b32.
   Uses realistic 3-pass Trunk.__call__ with row-constant cond_packed (matching real engine.design).
2. Deep T1 & T2PK BH knob sweep + stage-skip ablations (T1_ABL / T2_ABL) at 128 b64 & 256 b16.
3. Full-design gap diagnosis (design_s vs 180 * traced_pass) at 128 b64 & 256 b16.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "perf"))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
import torch  # noqa: E402
import ttnn  # noqa: E402

_MISSING = object()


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
    from tt_bio.rfd4 import trunk as TR
    trimul_tail._CACHE.clear()
    trimul_tail.T1_REFUSED.clear()
    bmm_res._CACHE.clear()
    pair_swiglu_ws._CACHE.clear()
    TR._TOK_MM2D_PC_CACHE.clear()
    TR._TOK_MIN_MM_CFG_CACHE.clear()


def _free_trunk(trunk, dev):
    from tt_bio import tenstorrent as T
    for t in trunk.device_weights().values():
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    for pu in getattr(trunk, "pair_updates", {}).values():
        for attr in ("_tr_ws_orig", "_tr_ws_fold"):
            ws = getattr(pu, attr, None)
            if ws is not None:
                for x in (ws if isinstance(ws, (list, tuple)) else [ws]):
                    if hasattr(x, "is_allocated") and x.is_allocated():
                        ttnn.deallocate(x)
    for attr in ("_all_adaln_gw", "_all_adaln_gb", "_all_adaln_bw", "_all_scale_w", "_all_scale_b"):
        t = getattr(trunk, attr, None)
        if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    for blk in getattr(trunk, "blocks", []):
        for attr in ("qkvg_w", "qkvg_b"):
            t = getattr(blk.mhba.mha, attr, None)
            if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)
    del trunk
    gc.collect()
    ttnn.synchronize_device(dev)
    T.clear_device_caches() if hasattr(T, "clear_device_caches") else None


def _prep_folded_pair_weights(trunk):
    from tt_bio import pair_swiglu_ws
    for pu in trunk.pair_updates.values():
        pu._tr_ws_orig = pu.tr_ws
        g = lambda k, w=pu.weights: w[f"transition_out.{k}"].float()  # noqa: E731
        pu._tr_ws_fold = pair_swiglu_ws.relu_weights_folded(
            g("linear_1.weight").t(), g("linear_1.bias"),
            g("linear_2.weight").t(), g("linear_2.bias"),
            g("layer_norm.weight"), g("layer_norm.bias"),
            pu.device, dtype=ttnn.bfloat8_b,
        )


def _set_pair_folded(trunk, on: bool):
    saved = []
    for pu in trunk.pair_updates.values():
        saved.append((pu, "tr_ws", pu.tr_ws))
        saved.append((pu, "tr_ws_folded", pu.tr_ws_folded))
        pu.tr_ws = pu._tr_ws_fold if on else pu._tr_ws_orig
        pu.tr_ws_folded = on
    return saved


def _apply_attrs(pairs):
    saved = []
    for obj, attr, val in pairs:
        if isinstance(obj, dict):
            saved.append((obj, attr, obj.get(attr, _MISSING)))
            obj[attr] = val
        else:
            saved.append((obj, attr, getattr(obj, attr, _MISSING)))
            setattr(obj, attr, val)
    return saved


def _restore(saved):
    for obj, attr, val in reversed(saved):
        if isinstance(obj, dict):
            if val is _MISSING:
                obj.pop(attr, None)
            else:
                obj[attr] = val
        elif val is _MISSING:
            delattr(obj, attr)
        else:
            setattr(obj, attr, val)


def _build_trunk(state_nn, cfg, extra_levers=()):
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import trunk as TR
    levs = frozenset(TR.NORMAL_LEVERS) | frozenset(extra_levers)
    with T.lever_scope(levs):
        tr = TR.Trunk(
            T.WeightScope(dict(state_nn)),
            TR.compute_kernel_config(),
            nlayers=cfg["nlayers"],
            n_heads=cfg["nheads"],
            every_n=cfg["update_pair_repr_every_n"],
            residual_dtype=ttnn.float32,
        )
    _prep_folded_pair_weights(tr)
    return tr


def _measure_call_traced(dev, trunk, s, z, conds_host, mask_host, masks, levers, reps: int, use_cond_pack: bool):
    """Measure one realistic depth=3 Trunk.__call__ (3 passes, same as 1 diffusion step) traced & eager."""
    from tt_bio import tenstorrent as T

    def free(ts):
        for t in ts:
            if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)

    # Prepare device conditioning (packed if tok_cond_bcast, else full [B, N, dc] list)
    cond_packed = None
    pack_declined = None
    if use_cond_pack:
        # `pack_conds_host` reads the trunk's OWN lever set and its packed adaln weights, so the
        # case's levers have to be in place before it is asked.
        orig_lev_pack = trunk._levers
        trunk._levers = frozenset(levers)
        try:
            pk = trunk.pack_conds_host(conds_host, mask_host, dev)
        finally:
            trunk._levers = orig_lev_pack
    else:
        pk = None
    if use_cond_pack and pk is not None:
        c_tt, cond_packed = pk
        cs = [c_tt]
    else:
        if use_cond_pack:
            # Declined: say which of the three preconditions failed instead of losing the case.
            pack_declined = {
                "all_adaln_gw_built": getattr(trunk, "_all_adaln_gw", None) is not None,
                "tok_cond_bcast_in_case_levers": "tok_cond_bcast" in set(levers),
                "tok_cond_bcast_at_build": "tok_cond_bcast" in set(trunk._levers),
                "mask_all_true": bool(mask_host.bool().all()),
                "mask_at_mix_in_levers": "mask_at_mix" in set(levers),
            }
            print(json.dumps({"name": "pack_conds_declined", "why": pack_declined}), flush=True)
        cs = [ttnn.from_torch(c.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
              for c in conds_host]

    def run_one():
        return trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)

    orig_levers = trunk._levers
    trunk._levers = frozenset(levers)
    try:
        with T.lever_scope(levers):
            # Warmup + capture reference output
            out0 = run_one()
            ttnn.synchronize_device(dev)
            ref_s = ttnn.to_torch(out0[0]).float().cpu()
            free(out0)

            # Eager timing (3 reps) to measure eager dispatch gap too
            e_ms = []
            for _ in range(3):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                o = run_one()
                ttnn.synchronize_device(dev)
                e_ms.append(1e3 * (time.perf_counter() - t0))
                free(o)

            # Traced timing (if trace fits DRAM)
            traced_ms = None
            traced_min = None
            traced_err = None
            with clocksample.during(period=0.2) as clk:
                try:
                    tid, tres = T.capture_trace(dev, run_one)
                    ttnn.synchronize_device(dev)
                    ms = []
                    for _ in range(reps):
                        t = time.perf_counter()
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                        ms.append(1e3 * (time.perf_counter() - t))
                    ttnn.release_trace(dev, tid)
                    free(tres)
                    ttnn.synchronize_device(dev)
                    traced_ms = round(statistics.median(ms), 3)
                    traced_min = round(min(ms), 3)
                except Exception as exc:
                    traced_err = f"{type(exc).__name__}: {str(exc)[:160]}"
                    ttnn.synchronize_device(dev)
                    # Re-run 3 eager reps under clock sample so clk has busy samples
                    e_ms2 = []
                    for _ in range(reps):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        o = run_one()
                        ttnn.synchronize_device(dev)
                        e_ms2.append(1e3 * (time.perf_counter() - t0))
                        free(o)
                    e_ms = e_ms2
    finally:
        trunk._levers = orig_levers
        free(cs)
        ttnn.synchronize_device(dev)

    return {
        "traced_ms": traced_ms,
        "traced_min": traced_min,
        "traced_err": traced_err,
        "eager_ms": round(statistics.median(e_ms), 3),
        "per_pass_ms": round((traced_ms if traced_ms is not None else statistics.median(e_ms)) / len(conds_host), 3),
        "clk": _clk(clk),
        "load": round(os.getloadavg()[0], 2),
        "cond_packed": cond_packed is not None,
        "pack_declined": pack_declined,
    }, ref_s


def run_part1_cell(dev, state_nn, cfg, n: int, b: int, reps: int, out_path: Path):
    """Part 1: Compare base, V5, V6 (cond_bcast + qkvg + min_mm/_f16 + T1/T2 BH tune + HiFi2) at depth=3."""
    from tt_bio import trimul_tail as TT
    from tt_bio.rfd4 import trunk as TR

    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    depth = 3
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, tok, generator=g)
    z0 = torch.randn(b, n, n, pair, generator=g)
    # Realistic row-constant conditioning (same across tokens and batch for each recycle pass)
    conds_host = [torch.randn(1, 1, dc, generator=g).expand(b, n, dc).contiguous() for _ in range(depth)]
    mask_host = torch.ones(b, n)

    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(mask_host, dev, residual_dtype=ttnn.float32)

    base_levers = frozenset(TR.NORMAL_LEVERS)
    stack_attrs = [
        (TT, "T2_SBW", 4),
        (TT, "T2_LN_FUSED", 3),
        (TT, "T2_LN_BATCH", True),
        (TT, "T2_PSIG", 2),
        (TT, "T2_ZW", True),
        (TT, "T1_LN_FUSED", 3),
        (TT, "T1_LN_BATCH", False),
        (TT, "T1_GATH_WR", True),
    ]
    bh_tune_attrs = stack_attrs + [
        (TT, "T1_LN_BLK", 4),
        (TT, "T2_LN_BLK", 4),
        (TT, "T1_PSIG_NOSTALL", True),
    ]

    # Always pass trimul_t1b8_near so 128 b32/b128 and 256 b8/b32 on 110 cores all get T1B8!
    v5_core = ("pair_block_lofi", "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused",
               "trimul_t1b8_near", "trimul_t1_lofi")
    v6_tok = ("tok_exact_clean", "tok_cond_bcast", "tok_qkvg_packed", "tok_attn_mask_fused", "tok_rms_adaln_packed")

    results = {
        "n": n, "batch": b, "depth": depth, "reps": reps,
        "grid": [int(dev.compute_with_storage_grid_size().x), int(dev.compute_with_storage_grid_size().y)],
        "cases": [],
    }
    print(f"\n=== PART 1 CELL n={n} b={b} depth={depth} reps={reps} grid={results['grid']} ===", flush=True)

    # Trunk A: plain trunk (no tok_cond_bcast, no tok_qkvg_packed)
    trunk_a = _build_trunk(state_nn, cfg, extra_levers=())
    s = up(s0, ttnn.float32)
    z = up(z0, trunk_a.pair_residual_dtype)

    cases_a = [
        ("base", base_levers, [], False, False),
        ("V5_T1LOFI", base_levers | frozenset(v5_core + ("tok_mm2d", "tok_rms_adaln")), stack_attrs, True, False),
        ("V5_FULL_LOFI", base_levers | frozenset(v5_core + ("tok_mm2d", "tok_rms_adaln")),
         stack_attrs + [(TT, "T2_LOFI", True)], True, False),
    ]
    ref_s = None
    base_ms = None

    def run_cases(trunk, case_list):
        nonlocal ref_s, base_ms
        for name, lev, attrs, folded, use_cp in case_list:
            saved = []
            try:
                _clear_caches()
                TT.T1_STATS[:] = [0, 0]
                TT.T2_STATS[:] = [0, 0]
                TT.T2PK_STATS[:] = [0]
                TR.TOK_MM2D_STATS[:] = [0, 0]
                TR.TOK_MIN_MM_STATS[:] = [0, 0]
                saved.extend(_apply_attrs(attrs))
                if folded:
                    saved.extend(_set_pair_folded(trunk, True))
                res, out_s = _measure_call_traced(dev, trunk, s, z, conds_host, mask_host, masks, lev, reps, use_cp)
                key_ms = res["traced_ms"] if res["traced_ms"] is not None else res["eager_ms"]
                rec = {
                    "name": name,
                    **res,
                    "t1_sd": list(TT.T1_STATS),
                    "t2_sd": list(TT.T2_STATS),
                    "t2pk": int(TT.T2PK_STATS[0]),
                    "mm2d_sd": list(TR.TOK_MM2D_STATS),
                    "minmm_sd": list(TR.TOK_MIN_MM_STATS),
                }
                if name == "base":
                    ref_s = out_s
                    base_ms = key_ms
                    rec["delta_ms"] = 0.0
                    rec["ratio"] = 1.0
                else:
                    rec["delta_ms"] = round(key_ms - base_ms, 3)
                    rec["ratio"] = round(base_ms / key_ms, 4)
                    rec["s_rms"] = round(_rel_rms(ref_s, out_s), 5)
            except Exception as exc:
                rec = {"name": name, "error": f"{type(exc).__name__}: {exc}"}
            finally:
                _restore(saved)
                _clear_caches()
            results["cases"].append(rec)
            print(json.dumps(rec), flush=True)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(results, indent=2) + "\n")

    run_cases(trunk_a, cases_a)
    _free_trunk(trunk_a, dev)

    # Trunk B: V6 trunk (with tok_cond_bcast + tok_qkvg_packed built into weights)
    trunk_b = _build_trunk(state_nn, cfg, extra_levers=("tok_cond_bcast", "tok_qkvg_packed"))
    v6_hifi2_core = ("pair_block_fast", "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused", "trimul_t1b8_near")
    cases_b = [
        ("V6_COND_QKVG_MM2D", base_levers | frozenset(v5_core + v6_tok + ("tok_mm2d",)), stack_attrs, True, True),
        ("V6_COND_QKVG_MINMM", base_levers | frozenset(v5_core + v6_tok + ("tok_min_mm", "tok_mm2d")), stack_attrs, True, True),
        ("V6_COND_QKVG_MINMM_F16", base_levers | frozenset(v5_core + v6_tok + ("tok_min_mm_f16", "tok_mm2d")), stack_attrs, True, True),
        ("V6_BH_TUNE_MM2D", base_levers | frozenset(v5_core + v6_tok + ("tok_mm2d",)), bh_tune_attrs, True, True),
        ("V6_BH_TUNE_MINMM_F16", base_levers | frozenset(v5_core + v6_tok + ("tok_min_mm_f16", "tok_mm2d")), bh_tune_attrs, True, True),
        ("V6_BH_TUNE_T2LOFI", base_levers | frozenset(v5_core + v6_tok + ("tok_min_mm_f16", "tok_mm2d")),
         bh_tune_attrs + [(TT, "T2_LOFI", True)], True, True),
        ("V6_HIFI2", base_levers | frozenset(v6_hifi2_core + v6_tok + ("tok_min_mm_f16", "tok_mm2d")), bh_tune_attrs, True, True),
    ]
    run_cases(trunk_b, cases_b)
    _free_trunk(trunk_b, dev)

    # Bracket base_end
    trunk_c = _build_trunk(state_nn, cfg, extra_levers=())
    run_cases(trunk_c, [("base_end", base_levers, [], False, False)])
    _free_trunk(trunk_c, dev)

    for t in [s, z] + [m for m in masks if m is not None]:
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)


def run_part2_t1t2_sweep(dev, state_nn, cfg, n: int, b: int, reps: int, out_path: Path):
    """Part 2: Deep T1 & T2PK BH knob sweep + stage-skip ablations on 1 pass (run_pass) at 128 b64 / 256 b16."""
    from tt_bio import tenstorrent as T, trimul_tail as TT
    from tt_bio.rfd4 import trunk as TR

    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, tok, generator=g)
    z0 = torch.randn(b, n, n, pair, generator=g)
    c0 = torch.randn(1, 1, dc, generator=g).expand(b, n, dc).contiguous()
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(torch.ones(b, n), dev, residual_dtype=ttnn.float32)

    trunk = _build_trunk(state_nn, cfg, extra_levers=("tok_cond_bcast", "tok_qkvg_packed"))
    s = up(s0, ttnn.float32)
    z = up(z0, trunk.pair_residual_dtype)
    cond = up(c0, ttnn.bfloat16)

    lev = frozenset(TR.NORMAL_LEVERS) | frozenset((
        "pair_block_lofi", "trimul_t2pk", "trimul_t2_psig", "trimul_ln_fused",
        "trimul_t1b8_near", "trimul_t1_lofi", "tok_mm2d", "tok_rms_adaln",
    ))
    base_attrs = [
        (TT, "T2_SBW", 4),
        (TT, "T2_LN_FUSED", 3),
        (TT, "T2_LN_BATCH", True),
        (TT, "T2_PSIG", 2),
        (TT, "T2_ZW", True),
        (TT, "T1_LN_FUSED", 3),
        (TT, "T1_LN_BATCH", False),
        (TT, "T1_GATH_WR", True),
        (TT, "T1_LN_BLK", 4),
        (TT, "T2_LN_BLK", 4),
        (TT, "T1_PSIG_NOSTALL", True),
    ]

    knobs = [
        ("ref", []),
        ("t1_lnblk1", [(TT, "T1_LN_BLK", 1)]),
        ("t2_lnblk1", [(TT, "T2_LN_BLK", 1)]),
        ("t1_nostall0", [(TT, "T1_PSIG_NOSTALL", False)]),
        ("t1_wfl1", [(TT, "T1_WFL", 1)]),
        ("t1_zpre1", [(TT, "T1_ZPRE", 1)]),
        ("t1_zpre2", [(TT, "T1_ZPRE", 2)]),
        ("t1_fgd2", [(TT, "T1_FGD", 2)]),
        ("t1_qo4", [(TT, "T1_Q_ORDER", 4)]),
        ("t1_dbl_out", [(TT, "T1_DBL_OUT", True)]),
        ("t1_nb4", [(TT, "T1_NB", 4)]),
        ("t1_nb16", [(TT, "T1_NB", 16)]),
        ("t1_mcast0", [(TT, "T1_MCAST", 0)]),
        ("t1_ho1", [(TT, "T1_H_OUTER", True)]),
        ("t1_zil1", [(TT, "T1_ZIL", 1)]),
        ("t2pk_in2", [(TT, "T2PK_IN", 2)]),
        ("t2pk_in4", [(TT, "T2PK_IN", 4)]),
        ("t2_gpace2", [(TT, "T2_GPACE", 2)]),
        ("t2_gpace4", [(TT, "T2_GPACE", 4)]),
        ("t2_wpace4", [(TT, "T2_WPACE", 4)]),
        ("t2_xpace0", [(TT, "T2_XPACE", 0)]),
        ("t2_mcast0", [(TT, "T2_MCAST", set())]),
        ("t2_lofi", [(TT, "T2_LOFI", True)]),
    ]
    if n == 128 and b == 64:
        # Stage-skip ablations to locate exact bottleneck inside T1 and T2PK
        knobs += [
            ("ABL_T1_ln", [(TT, "T1_ABL", 1)]),
            ("ABL_T1_gout", [(TT, "T1_ABL", 2)]),
            ("ABL_T1_abmm", [(TT, "T1_ABL", 4)]),
            ("ABL_T1_gate", [(TT, "T1_ABL", 8)]),
            ("ABL_T1_zrd", [(TT, "T1_ABL", 16)]),
            ("ABL_T1_gath", [(TT, "T1_ABL", 32)]),
            ("ABL_T1_wr", [(TT, "T1_ABL", 64)]),
            ("ABL_T2_ln", [(TT, "T2_ABL", 1)]),
            ("ABL_T2_pmm", [(TT, "T2_ABL", 2)]),
            ("ABL_T2_epi", [(TT, "T2_ABL", 8)]),
            ("ABL_T2_sig", [(TT, "T2_ABL", 16)]),
        ]
    knobs.append(("ref_end", []))

    results = {"n": n, "batch": b, "reps": reps, "cases": []}
    print(f"\n=== PART 2 T1/T2 SWEEP n={n} b={b} reps={reps} ===", flush=True)
    ref_ms = None
    ref_z = None

    def free(ts):
        for t in ts:
            if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)

    def run_one():
        return trunk.run_pass(ttnn.clone(s), ttnn.clone(z), cond, masks)

    for name, extra in knobs:
        saved = []
        try:
            _clear_caches()
            TT.T1_STATS[:] = [0, 0]
            TT.T2PK_STATS[:] = [0]
            saved.extend(_apply_attrs(base_attrs + extra))
            saved.extend(_set_pair_folded(trunk, True))
            with T.lever_scope(lev):
                out0 = run_one()
                ttnn.synchronize_device(dev)
                out_z = ttnn.to_torch(out0[1]).float().cpu()
                free(out0)
                tid, tres = T.capture_trace(dev, run_one)
                ttnn.synchronize_device(dev)
                ms = []
                with clocksample.during(period=0.2) as clk:
                    for _ in range(reps):
                        t0 = time.perf_counter()
                        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                        ms.append(1e3 * (time.perf_counter() - t0))
                ttnn.release_trace(dev, tid)
                free(tres)
                ttnn.synchronize_device(dev)
            med = round(statistics.median(ms), 3)
            rec = {
                "name": name, "ms_median": med, "ms_min": round(min(ms), 3),
                "t1_sd": list(TT.T1_STATS), "t2pk": int(TT.T2PK_STATS[0]),
                "clk": _clk(clk),
            }
            if name == "ref":
                ref_ms = med
                ref_z = out_z
                rec["delta_ms"] = 0.0
            else:
                rec["delta_ms"] = round(med - ref_ms, 3)
                if not name.startswith("ABL_"):
                    rec["z_rms_vs_ref"] = round(_rel_rms(ref_z, out_z), 5)
                    rec["exact_vs_ref"] = bool(torch.equal(ref_z, out_z))
        except Exception as exc:
            rec = {"name": name, "error": f"{type(exc).__name__}: {str(exc)[:180]}"}
        finally:
            _restore(saved)
            _clear_caches()
        results["cases"].append(rec)
        print(json.dumps(rec), flush=True)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    _free_trunk(trunk, dev)
    for t in [s, z, cond] + [m for m in masks if m is not None]:
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--part1", default="128:64,256:16,128:32,256:8,128:128,256:32")
    ap.add_argument("--part2", default="128:64,256:16")
    ap.add_argument("--reps", type=int, default=6)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(args.weights)
    cfg = config["nn"]
    state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}

    out_dir = Path(args.out_dir)
    for item in [x.strip() for x in args.part1.split(",") if x.strip()]:
        n_s, b_s = item.split(":")
        n, b = int(n_s), int(b_s)
        reps = args.reps if b <= 32 else max(4, args.reps - 2)
        run_part1_cell(dev, state_nn, cfg, n, b, reps, out_dir / f"p1_{n}_b{b}.json")

    for item in [x.strip() for x in args.part2.split(",") if x.strip()]:
        n_s, b_s = item.split(":")
        n, b = int(n_s), int(b_s)
        run_part2_t1t2_sweep(dev, state_nn, cfg, n, b, args.reps, out_dir / f"p2_t1t2_{n}_b{b}.json")


if __name__ == "__main__":
    main()
