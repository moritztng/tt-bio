#!/usr/bin/env python3
"""Wormhole RFD4 token-track diagnostic & paired A/B harness (rfn-wh-token G3).

Two modes, both warm, synced, instrument-off, and fast (<=4 min per cell on .108):

  --mode site_cost
      Unsynced site doubling (wall_ms, dispatch_ms, per-site gain_ms, per-token-op gain_ms,
      outside_pair_ms, leftover_ms) PLUS eager vs +trunk_trace paired check on the same chip.

  --mode ab
      Sequential paired A/B on one chip sharing the loaded host checkpoint dict across
      token-track lever arms (base, trace, exact_clean, adaln_packed, qkv_packed, adaln_w8,
      and combined eager/traced stacks), with baseline bracketed at start & end and exact
      numerical diffs (max_abs, rel_l2, cos) of s_out against base.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()

import torch  # noqa: E402
import ttnn  # noqa: E402


def _diff(a: torch.Tensor, b: torch.Tensor) -> dict:
    af = a.detach().double()
    bf = b.detach().double()
    diff = af - bf
    max_abs = float(diff.abs().max())
    denom = float(bf.norm())
    rel_l2 = float(diff.norm() / denom) if denom > 0 else float(diff.norm())
    af1, bf1 = af.reshape(-1), bf.reshape(-1)
    cden = float(af1.norm() * bf1.norm())
    cos = float(torch.dot(af1, bf1) / cden) if cden > 0 else 1.0
    return {"max_abs": round(max_abs, 7), "rel_l2": round(rel_l2, 7), "cos": round(cos, 8),
            "bit_exact": bool(torch.equal(a, b))}


def _build_trunk(TR, T, state_nn, cfg, levers: str):
    prev = os.environ.get("TT_BIO_LEVERS")
    if levers:
        os.environ["TT_BIO_LEVERS"] = levers
    elif "TT_BIO_LEVERS" in os.environ:
        del os.environ["TT_BIO_LEVERS"]
    try:
        return TR.Trunk(
            T.WeightScope(state_nn),
            TR.compute_kernel_config(),
            nlayers=cfg["nlayers"],
            n_heads=cfg["nheads"],
            every_n=cfg["update_pair_repr_every_n"],
            residual_dtype=ttnn.float32,
        )
    finally:
        if prev is None:
            os.environ.pop("TT_BIO_LEVERS", None)
        else:
            os.environ["TT_BIO_LEVERS"] = prev


def _free_trunk(trunk, dev):
    try:
        trunk.release_traces(dev)
    except Exception:
        pass
    for t in trunk.device_weights().values():
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    cached = getattr(trunk, "_masks", None)
    if cached is not None:
        for t in cached[2]:
            if t is not None and hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)
        trunk._masks = None
    gc.collect()


def _make_inputs(cfg, dev, n: int, real: int, b: int, depth: int, trunk, TR, *, row_const_cond: bool = False):
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, cfg["token_dim"], generator=g)
    z0 = torch.randn(b, n, n, cfg["pair_repr_dim"], generator=g)
    if row_const_cond:
        c0 = [torch.randn(1, 1, cfg["dim_cond"], generator=g).expand(b, n, -1).contiguous() for _ in range(depth)]
    else:
        c0 = [torch.randn(b, n, cfg["dim_cond"], generator=g) for _ in range(depth)]
    mask = torch.ones(b, n)
    mask[:, real:] = 0
    mc = mask[..., None]
    s0 = s0 * mc
    z0 = z0 * (mc[:, :, None] * mc[:, None, :])
    if row_const_cond:
        c0 = [c * mc for c in c0]

    def up(t, dt):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

    masks = TR.trunk_masks(mask, dev, residual_dtype=ttnn.float32)
    s = up(s0, ttnn.float32)
    z = up(z0, trunk.pair_dtype(masks))
    conds = [up(c, ttnn.bfloat16) for c in c0]
    return s, z, conds, masks, mask, c0


def _measure_trace_on_trunk(trunk, dev, s, z, conds, masks, reps: int, need_pair: bool = False):
    """Capture a trace via `trunk.after_pass` and time replayed calls (with and without input copies)."""
    # 2 warm calls for after_pass to capture on the 2nd
    for _ in range(2):
        so, zo = trunk(s, z, conds, masks, need_pair=need_pair)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(so)
        ttnn.deallocate(zo)
        trunk.after_pass(dev, s, z, conds, masks, need_pair=need_pair)
    key = trunk.trace_key(s, z, conds, need_pair)
    if key not in trunk.traces:
        return {"captured": False, "failed": key in getattr(trunk, "_trace_failed", set())}
    tr = trunk.traces[key]
    # Warm 2 replays
    for _ in range(2):
        out = trunk.replay(dev, s, z, conds, masks, need_pair=need_pair)
        assert out is not None
        ttnn.synchronize_device(dev)
    walls, disps, exec_only = [], [], []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = trunk.replay(dev, s, z, conds, masks, need_pair=need_pair)
        t_d = time.perf_counter() - t0
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        walls.append(1e3 * (t1 - t0))
        disps.append(1e3 * t_d)
        # Also time execute_trace alone (without input copies) to isolate copy overhead
        ttnn.synchronize_device(dev)
        te0 = time.perf_counter()
        ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
        ttnn.synchronize_device(dev)
        exec_only.append(1e3 * (time.perf_counter() - te0))
    s_torch = ttnn.to_torch(out[0]).float()
    return {
        "captured": True,
        "wall_ms": round(statistics.median(walls), 3),
        "walls": [round(x, 3) for x in walls],
        "dispatch_ms": round(statistics.median(disps), 3),
        "exec_only_ms": round(statistics.median(exec_only), 3),
        "copy_ms": round(statistics.median(walls) - statistics.median(exec_only), 3),
        "s_torch": s_torch,
    }


def run_site_cost(a, dev, state_nn, cfg, TR, T):
    from perf.rfd4.e2e.site_cost import Doubler, install

    trunk = _build_trunk(TR, T, state_nn, cfg, "+trunk_trace")
    s, z, conds, masks, _, _ = _make_inputs(cfg, dev, a.n, a.real, a.batch, a.depth, trunk, TR)

    d = Doubler()
    install(d, TR, T)

    def call(target=None):
        d.target = target
        d.stamp.clear()
        d.calls.clear()
        ttnn.synchronize_device(dev)
        t = time.perf_counter()
        so, zo = trunk(s, z, conds, masks, need_pair=False)
        t_disp = time.perf_counter() - t
        ttnn.synchronize_device(dev)
        ms = 1e3 * (time.perf_counter() - t)
        ttnn.deallocate(so)
        ttnn.deallocate(zo)
        d.target = None
        return ms, 1e3 * t_disp

    for _ in range(2):
        call()
    walls, disps = zip(*(call() for _ in range(5)))
    stamps = {k: 1e3 * v for k, v in d.stamp.items()}
    calls = dict(d.calls)
    wall = statistics.median(walls)
    disp_med = statistics.median(disps)

    def gain(target):
        call(target)
        diffs = []
        for _ in range(a.reps):
            base, _ = call()
            dbl, _ = call(target)
            diffs.append(dbl - base)
        return round(statistics.median(diffs), 3), [round(x, 3) for x in diffs]

    sites, failed = {}, {}
    order = ["pair_update", "attn_adaln", "attn", "attn_scale", "transition_adaln", "transition",
             "transition_scale", "token_residual", "bias_read", "bias_mask", "recycle"]
    for key in order:
        if not calls.get(key):
            continue
        try:
            med, diffs = gain(key)
        except Exception as exc:  # noqa: BLE001
            failed[key] = repr(exc)[:300]
            d.site, d.target, ttnn.deallocate = None, None, d.free
            continue
        sites[key] = {
            "calls": calls[key],
            "gain_ms": med,
            "gains": diffs,
            "dispatch_ms": round(stamps.get(key, 0.0), 3),
            "gain_us_a_call": round(1e3 * med / calls[key], 1),
            "dispatch_us_a_call": round(1e3 * stamps.get(key, 0.0) / calls[key], 1),
        }

    ops_res = {}
    for name in ("linear", "rms_norm", "multiply", "add", "typecast", "concat", "sdpa", "merge_heads"):
        key = "op:" + name
        if not calls.get(key):
            continue
        try:
            med, diffs = gain(key)
        except Exception as exc:  # noqa: BLE001
            failed[key] = repr(exc)[:300]
            d.site, d.target, ttnn.deallocate = None, None, d.free
            continue
        ops_res[name] = {
            "calls": calls[key],
            "gain_ms": med,
            "gains": diffs,
            "gain_us_a_call": round(1e3 * med / calls[key], 1),
        }

    wall_end = statistics.median(call()[0] for _ in range(3))
    d.restore()

    # Now measure clean eager (no doubler wrappers!) vs +trunk_trace on the same trunk!
    eager_walls, eager_disps = [], []
    s_eager = None
    for i in range(5):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        so, zo = trunk(s, z, conds, masks, need_pair=False)
        td = time.perf_counter() - t0
        ttnn.synchronize_device(dev)
        t1 = time.perf_counter()
        eager_walls.append(1e3 * (t1 - t0))
        eager_disps.append(1e3 * td)
        if i == 0:
            s_eager = ttnn.to_torch(so).float()
        ttnn.deallocate(so)
        ttnn.deallocate(zo)

    tr_res = _measure_trace_on_trunk(trunk, dev, s, z, conds, masks, reps=5, need_pair=False)
    if tr_res.get("captured"):
        s_tr = tr_res.pop("s_torch")
        tr_res["diff_vs_eager"] = _diff(s_tr, s_eager)

    per_design = 60.0 / a.batch / 1e3
    total = sum(v["gain_ms"] for v in sites.values())
    token = sum(v["gain_ms"] for k, v in sites.items() if k != "pair_update")
    eager_med = statistics.median(eager_walls)
    out = {
        "mode": "site_cost",
        "n": a.n, "real": a.real, "batch": a.batch, "depth": a.depth,
        "levers": sorted(getattr(trunk, "_levers", ())),
        "doubler_wall_ms": round(wall, 3),
        "doubler_wall_ms_end": round(wall_end, 3),
        "doubler_dispatch_ms": round(disp_med, 3),
        "eager_clean_wall_ms": round(eager_med, 3),
        "eager_clean_walls": [round(x, 3) for x in eager_walls],
        "eager_clean_dispatch_ms": round(statistics.median(eager_disps), 3),
        "trunk_trace": tr_res,
        "trace_delta_ms": round(tr_res["wall_ms"] - eager_med, 3) if tr_res.get("captured") else None,
        "trace_delta_s_per_design": round((tr_res["wall_ms"] - eager_med) * per_design, 3) if tr_res.get("captured") else None,
        "sites": sites,
        "ops_in_token_sites": ops_res,
        "failed": failed,
        "sum_gain_ms": round(total, 3),
        "leftover_ms": round(wall - total, 3),
        "leftover_pct": round(100 * (wall - total) / wall, 2),
        "outside_pair_ms": round(wall - sites.get("pair_update", {}).get("gain_ms", float("nan")), 3),
        "token_sites_ms": round(token, 3),
        "s_a_design": {
            "eager_clean": round(eager_med * per_design, 3),
            "traced": round(tr_res["wall_ms"] * per_design, 3) if tr_res.get("captured") else None,
            "doubler_call": round(wall * per_design, 3),
            "outside_pair": round((wall - sites.get("pair_update", {}).get("gain_ms", 0.0)) * per_design, 3),
            "token_sites": round(token * per_design, 3),
            "leftover": round((wall - total) * per_design, 3),
            **{k: round(v["gain_ms"] * per_design, 3) for k, v in sites.items()},
        },
        "load1": round(os.getloadavg()[0], 2),
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    _free_trunk(trunk, dev)
    return out


def run_ab(a, dev, state_nn, cfg, TR, T):
    arms = [
        ("base_start", "", False),
        ("trace_only", "+trunk_trace", True),
        ("exact_clean", "+tok_exact_clean", False),
        ("adaln_packed", "+tok_adaln_packed", False),
        ("qkv_packed", "+tok_qkv_packed", False),
        ("adaln_w8", "+tok_adaln_packed,+tok_adaln_w8", False),
        ("mm2d", "+tok_mm2d", False),
        ("attn_mask_fused", "+tok_attn_mask_fused", False),
        ("exact_mm2d", "+tok_exact_clean,+tok_mm2d", False),
        ("exact_qkv_mm2d", "+tok_exact_clean,+tok_qkv_packed,+tok_mm2d", False),
        ("exact_qkv_mm2d_mask", "+tok_exact_clean,+tok_qkv_packed,+tok_mm2d,+tok_attn_mask_fused", False),
        ("rms_adaln", "+tok_rms_adaln", False),
        ("rms_adaln_packed", "+tok_rms_adaln_packed", False),
        ("rms_adaln_packed_w8", "+tok_rms_adaln_packed,+tok_adaln_w8", False),
        ("clean_v3", "+tok_exact_clean,+tok_qkv_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed", False),
        ("clean_v3_w8", "+tok_exact_clean,+tok_qkv_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,+tok_adaln_w8", False),
        ("cond_bcast", "+tok_cond_bcast", False),
        ("clean_v4", "+tok_exact_clean,+tok_qkv_packed,+tok_attn_mask_fused,+tok_cond_bcast", False),
        ("clean_v5", "+tok_exact_clean,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_cond_bcast,+tok_min_mm", False),
        ("clean_v5_f16", "+tok_exact_clean,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_cond_bcast,+tok_min_mm_f16", False),
        ("clean_v5_qkv", "+tok_exact_clean,+tok_qkv_packed,+tok_attn_mask_fused,+tok_cond_bcast,+tok_min_mm", False),
        ("mm2d_rms_adaln", "+tok_exact_clean,+tok_qkv_packed,+tok_mm2d,+tok_rms_adaln", False),
        ("full_clean", "+tok_exact_clean,+tok_qkv_packed,+tok_mm2d,+tok_attn_mask_fused,+tok_rms_adaln", False),
        ("mm2d_adaln_w8", "+tok_exact_clean,+tok_qkv_packed,+tok_mm2d,+tok_adaln_w8", False),
        ("exact_qkv_mm2d_traced", "+trunk_trace,+tok_exact_clean,+tok_qkv_packed,+tok_mm2d", True),
        ("stack_eager", "+tok_exact_clean,+tok_adaln_packed,+tok_qkv_packed,+tok_mm2d,+tok_attn_mask_fused", False),
        ("stack_w8_eager", "+tok_exact_clean,+tok_adaln_packed,+tok_qkv_packed,+tok_adaln_w8,+tok_mm2d,+tok_attn_mask_fused", False),
        ("stack_traced", "+trunk_trace,+tok_exact_clean,+tok_adaln_packed,+tok_qkv_packed,+tok_mm2d,+tok_attn_mask_fused", True),
        ("stack_w8_traced", "+trunk_trace,+tok_exact_clean,+tok_adaln_packed,+tok_qkv_packed,+tok_adaln_w8,+tok_mm2d,+tok_attn_mask_fused", True),
        ("base_end", "", False),
    ]
    if a.arms:
        want = set(a.arms.split(","))
        arms = [x for x in arms if x[0] in want]

    # Build inputs once (pair_dtype is identical across all these token levers).
    tmp_tr = _build_trunk(TR, T, state_nn, cfg, "")
    s, z, conds, masks, mask_h, conds_h = _make_inputs(
        cfg, dev, a.n, a.real, a.batch, a.depth, tmp_tr, TR, row_const_cond=a.row_const_cond,
    )
    _free_trunk(tmp_tr, dev)
    per_design = 60.0 / a.batch / 1e3

    from tt_bio.rfd4 import attn_fused as _AF
    from tt_bio.rfd4 import gate_res_fused as _GR
    from tt_bio.rfd4 import rope_qkv_fused as _RQ
    from tt_bio.rfd4 import trunk_bias_fused as _TBF
    from tt_bio import rms_adaln as _RA

    results = {}
    ref_s = None
    base_ms = None

    for name, lev, do_trace in arms:
        print(f"[ab] starting arm={name} levers={lev!r} trace={do_trace}", flush=True)
        trunk = _build_trunk(TR, T, state_nn, cfg, lev)
        packed = trunk.pack_conds_host(conds_h, mask_h, dev) if a.row_const_cond else None
        arm_conds = [packed[0]] if packed is not None else conds
        arm_cp = packed[1] if packed is not None else None
        try:
            # 2 warm calls
            for _ in range(2):
                so, zo = trunk(s, z, arm_conds, masks, need_pair=False, cond_packed=arm_cp)
                ttnn.synchronize_device(dev)
                ttnn.deallocate(so)
                ttnn.deallocate(zo)

            rq0 = list(_RQ.STATS)
            gr0 = dict(_GR.STATS)
            af0 = list(_AF.STATS)
            mm2d0 = list(TR.TOK_MM2D_STATS)
            minmm0 = list(TR.TOK_MIN_MM_STATS)
            ra0 = list(_RA.STATS)
            adaln_keys0 = [k for k in _TBF._PROG_CACHE if k and k[0] == "adaln_fwd"]

            # Time eager
            walls, disps = [], []
            s_out_t = None
            for i in range(a.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                so, zo = trunk(s, z, arm_conds, masks, need_pair=False, cond_packed=arm_cp)
                td = time.perf_counter() - t0
                ttnn.synchronize_device(dev)
                t1 = time.perf_counter()
                walls.append(1e3 * (t1 - t0))
                disps.append(1e3 * td)
                if i == 0:
                    s_out_t = ttnn.to_torch(so).float()
                ttnn.deallocate(so)
                ttnn.deallocate(zo)

            med = statistics.median(walls)
            rec = {
                "levers": lev,
                "eager_ms": round(med, 3),
                "eager_walls": [round(x, 3) for x in walls],
                "eager_dispatch_ms": round(statistics.median(disps), 3),
                "eager_s_per_design": round(med * per_design, 3),
                "kernel_deltas": {
                    "rope_qkv": [b - a0 for a0, b in zip(rq0, _RQ.STATS)],
                    "gate_res": {k: _GR.STATS[k] - gr0[k] for k in _GR.STATS},
                    "attn_fused": [b - a0 for a0, b in zip(af0, _AF.STATS)],
                    "tok_mm2d": [b - a0 for a0, b in zip(mm2d0, TR.TOK_MM2D_STATS)],
                    "tok_min_mm": [b - a0 for a0, b in zip(minmm0, TR.TOK_MIN_MM_STATS)],
                    "rms_adaln": [b - a0 for a0, b in zip(ra0, _RA.STATS)],
                    "adaln_fwd_cached": len([k for k in _TBF._PROG_CACHE if k and k[0] == "adaln_fwd"]),
                },
            }
            if ref_s is None:
                ref_s = s_out_t
                base_ms = med
                rec["diff_vs_base"] = {"max_abs": 0.0, "rel_l2": 0.0, "cos": 1.0, "bit_exact": True}
            else:
                rec["diff_vs_base"] = _diff(s_out_t, ref_s)
                rec["delta_ms"] = round(med - base_ms, 3)
                rec["delta_s_per_design"] = round((med - base_ms) * per_design, 3)

            if do_trace:
                tr_res = _measure_trace_on_trunk(trunk, dev, s, z, conds, masks, reps=a.reps, need_pair=False)
                if tr_res.get("captured"):
                    s_tr = tr_res.pop("s_torch")
                    tr_res["diff_vs_eager_self"] = _diff(s_tr, s_out_t)
                    tr_res["diff_vs_base"] = _diff(s_tr, ref_s)
                    tr_res["s_per_design"] = round(tr_res["wall_ms"] * per_design, 3)
                    tr_res["delta_vs_base_ms"] = round(tr_res["wall_ms"] - base_ms, 3)
                    tr_res["delta_vs_base_s_per_design"] = round((tr_res["wall_ms"] - base_ms) * per_design, 3)
                rec["trace"] = tr_res

            results[name] = rec
            print(
                f"[ab] done arm={name} eager={med:.2f}ms"
                + (f" ({rec['delta_s_per_design']:+.3f}s/d)" if "delta_s_per_design" in rec else "")
                + (f" trace={rec['trace'].get('wall_ms')}ms" if do_trace else "")
                + f" bit_exact={rec['diff_vs_base']['bit_exact']} rel_l2={rec['diff_vs_base']['rel_l2']}",
                flush=True,
            )
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.out).write_text(json.dumps({
                "mode": "ab", "partial": True,
                "n": a.n, "real": a.real, "batch": a.batch, "depth": a.depth, "reps": a.reps,
                "arms": results,
            }, indent=1))
        except Exception as exc:  # noqa: BLE001
            results[name] = {"levers": lev, "error": repr(exc)[:400]}
            print(f"[ab] ERROR arm={name}: {exc!r}", flush=True)
        finally:
            _free_trunk(trunk, dev)
            if packed is not None and packed[0].is_allocated():
                ttnn.deallocate(packed[0])

    return {
        "mode": "ab",
        "n": a.n, "real": a.real, "batch": a.batch, "depth": a.depth, "reps": a.reps,
        "arms": results,
        "load1": round(os.getloadavg()[0], 2),
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("site_cost", "ab"), required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=352)
    ap.add_argument("--real", type=int, default=336)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--depth", type=int, default=3)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--arms", default="", help="comma-separated arm subset for --mode ab")
    ap.add_argument("--row-const-cond", action="store_true", help="use realistic row-constant conditioning")
    a = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import network as N
    from tt_bio.rfd4 import trunk as TR

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(E._resolve_weights(a.weights))
    cfg = config["nn"]
    state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}

    if a.mode == "site_cost":
        out = run_site_cost(a, dev, state_nn, cfg, TR, T)
    else:
        out = run_ab(a, dev, state_nn, cfg, TR, T)

    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
