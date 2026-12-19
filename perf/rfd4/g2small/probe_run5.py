#!/usr/bin/env python3
"""Run 5 targeted probe:
1. Verify trimul_t1b8_near + clean trimul_t1_lofi inside the full stack at 128 b32 & 256 b8.
2. Probe B200-matched wider batches (128 b128 & 256 b32) for DRAM fit & per-design speedup.
3. Run a synced per-op breakdown of STACK_FULL_LOFI at 128 b64 & 256 b16 to expose remaining ms.
"""
from __future__ import annotations

import argparse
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
    trimul_tail._CACHE.clear()
    trimul_tail.T1_REFUSED.clear()
    bmm_res._CACHE.clear()
    pair_swiglu_ws._CACHE.clear()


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
        with clocksample.during(period=0.2) as clk:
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


def run_cell(dev, trunk, cfg, n: int, b: int, reps: int, out_path: Path):
    from tt_bio import trimul_tail as TT
    from tt_bio.rfd4 import trunk as TR

    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, tok, generator=g)
    z0 = torch.randn(b, n, n, pair, generator=g)
    c0 = torch.randn(b, n, dc, generator=g)
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(torch.ones(b, n), dev, residual_dtype=ttnn.float32)
    s = up(s0, ttnn.float32)
    z = up(z0, trunk.pair_residual_dtype)
    cond = up(c0, ttnn.bfloat16)

    base_levers = frozenset(trunk._levers)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    results = {
        "n": n, "batch": b, "reps": reps,
        "grid": [int(dev.compute_with_storage_grid_size().x), int(dev.compute_with_storage_grid_size().y)],
        "cases": [],
    }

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
    tok_win = ("tok_mm2d", "tok_rms_adaln")
    need_b8near = (n == 128 and b == 32) or (n == 256 and b == 8)
    b8n = ("trimul_t1b8_near",) if need_b8near else ()

    cases = [
        ("base", (), (), [], False),
        ("STACK_HIFI2", ("pair_block_fast", "trimul_t2pk") + tok_win + b8n, (), stack_attrs, True),
        ("STACK_PAIR_LOFI", ("pair_block_lofi", "trimul_t2pk") + tok_win + b8n, (), stack_attrs, True),
        ("STACK_FULL_LOFI", ("pair_block_lofi", "trimul_t2pk", "trimul_t1_lofi") + tok_win + b8n, (),
         stack_attrs + [(TT, "T2_LOFI", True)], True),
        ("STACK_FULL_T1LOFI_ONLY", ("pair_block_lofi", "trimul_t2pk", "trimul_t1_lofi") + tok_win + b8n, (),
         stack_attrs, True),
    ]
    if need_b8near:
        cases.append(
            ("STACK_FULL_LOFI_nob8near", ("pair_block_lofi", "trimul_t2pk", "trimul_t1_lofi") + tok_win, (),
             stack_attrs + [(TT, "T2_LOFI", True)], True)
        )
    cases.append(("base_end", (), (), [], False))

    print(f"\n=== CELL n={n} b={b} reps={reps} grid={results['grid']} ===", flush=True)
    ref_s = ref_z = None
    base_ms = None
    for name, add, rem, attrs, folded in cases:
        lev = (base_levers | frozenset(add)) - frozenset(rem)
        saved = []
        try:
            _clear_caches()
            TT.T1_STATS[:] = [0, 0]
            TT.T2_STATS[:] = [0, 0]
            TT.T2PK_STATS[:] = [0]
            TR.TOK_MM2D_STATS[:] = [0, 0]
            saved.extend(_apply_attrs(attrs))
            if folded:
                saved.extend(_set_pair_folded(trunk, True))
            res, (out_s, out_z) = _measure_traced(dev, trunk, s, z, cond, masks, lev, reps, want_out=True)
            rec = {
                "name": name,
                "ms_median": res["ms_median"],
                "ms_min": res["ms_min"],
                "clk": res["clk"],
                "load": res["load"],
                "t1_sd": list(TT.T1_STATS),
                "t2_sd": list(TT.T2_STATS),
                "t2pk": int(TT.T2PK_STATS[0]),
                "mm2d_sd": list(TR.TOK_MM2D_STATS),
            }
            if name == "base":
                ref_s, ref_z = out_s, out_z
                base_ms = res["ms_median"]
                rec["delta_ms"] = 0.0
                rec["ratio"] = 1.0
            else:
                rec["delta_ms"] = round(res["ms_median"] - base_ms, 3)
                rec["ratio"] = round(base_ms / res["ms_median"], 4)
                rec["s_rms"] = round(_rel_rms(ref_s, out_s), 5)
                rec["z_rms"] = round(_rel_rms(ref_z, out_z), 5)
                rec["exact"] = bool(torch.equal(ref_s, out_s) and torch.equal(ref_z, out_z))
        except Exception as exc:
            rec = {"name": name, "error": f"{type(exc).__name__}: {exc}"}
        finally:
            _restore(saved)
            _clear_caches()
        results["cases"].append(rec)
        print(json.dumps(rec), flush=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")

    for t in [s, z, cond] + list(masks.values() if isinstance(masks, dict) else masks):
        if hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)


def run_op_breakdown(dev, trunk, cfg, n: int, b: int, out_path: Path):
    """Synced per-op breakdown of STACK_FULL_LOFI to rank remaining milliseconds."""
    from tt_bio import bmm_res, outer_residual, pair_swiglu_ws, tenstorrent as T, trimul_tail as TT
    from tt_bio.rfd4 import trunk as TR

    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, tok, generator=g)
    z0 = torch.randn(b, n, n, pair, generator=g)
    c0 = torch.randn(b, n, dc, generator=g)
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    masks = TR.trunk_masks(torch.ones(b, n), dev, residual_dtype=ttnn.float32)
    s = up(s0, ttnn.float32)
    z = up(z0, trunk.pair_residual_dtype)
    cond = up(c0, ttnn.bfloat16)

    stack_attrs = [
        (TT, "T2_SBW", 4),
        (TT, "T2_LN_FUSED", 3),
        (TT, "T2_LN_BATCH", True),
        (TT, "T2_PSIG", 2),
        (TT, "T2_ZW", True),
        (TT, "T2_LOFI", True),
        (TT, "T1_LN_FUSED", 3),
        (TT, "T1_LN_BATCH", False),
        (TT, "T1_GATH_WR", True),
    ]
    lev = frozenset(trunk._levers) | frozenset(
        ("pair_block_lofi", "trimul_t2pk", "trimul_t1_lofi", "trimul_t1b8_near", "tok_mm2d", "tok_rms_adaln")
    )
    saved = _apply_attrs(stack_attrs) + _set_pair_folded(trunk, True)
    totals = defaultdict(float)
    counts = defaultdict(int)
    active = [False]

    def wrap(mod, attr, label):
        orig = getattr(mod, attr)
        saved.append((mod, attr, orig))

        def wrapped(*a, **kw):
            if not active[0]:
                return orig(*a, **kw)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = orig(*a, **kw)
            ttnn.synchronize_device(dev)
            totals[label] += 1e3 * (time.perf_counter() - t0)
            counts[label] += 1
            return r

        setattr(mod, attr, wrapped)

    try:
        _clear_caches()
        wrap(TT, "fused_in_ln", "T1_fused_in_ln")
        wrap(bmm_res, "matmul", "bmm_res")
        wrap(TT, "fused_tail_ln", "T2_fused_tail_ln")
        wrap(pair_swiglu_ws, "pair_relu", "pair_relu_lofi")
        wrap(outer_residual, "outer_residual", "outer_residual")
        wrap(TR, "_tok_mm2d_linear", "tok_mm2d_linear")
        wrap(TR.ops, "linear", "ops_linear_fallback")
        with T.lever_scope(lev):
            # Warmup
            o = trunk.run_pass(ttnn.clone(s), ttnn.clone(z), cond, masks)
            ttnn.synchronize_device(dev)
            for t in o:
                if t is not None and t.is_allocated():
                    ttnn.deallocate(t)
            # Timed reps (3 passes)
            pass_ms = []
            active[0] = True
            with clocksample.during(period=0.2) as clk:
                for _ in range(3):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = trunk.run_pass(ttnn.clone(s), ttnn.clone(z), cond, masks)
                    ttnn.synchronize_device(dev)
                    pass_ms.append(1e3 * (time.perf_counter() - t0))
                    for t in o:
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
            active[0] = False
        bd = {
            "n": n, "batch": b,
            "total_synced_ms_per_pass": round(sum(pass_ms) / len(pass_ms), 2),
            "clk": _clk(clk),
            "ops": sorted(
                [{"op": k, "ms_per_pass": round(totals[k] / 3.0, 2), "calls_per_pass": counts[k] // 3}
                 for k in totals],
                key=lambda x: -x["ms_per_pass"],
            ),
        }
        accounted = sum(x["ms_per_pass"] for x in bd["ops"])
        bd["unaccounted_ms_per_pass"] = round(bd["total_synced_ms_per_pass"] - accounted, 2)
        print(f"\n=== OP BREAKDOWN n={n} b={b} (STACK_FULL_LOFI) ===", flush=True)
        print(json.dumps(bd, indent=2), flush=True)
        out_path.write_text(json.dumps(bd, indent=2) + "\n")
    finally:
        _restore(saved)
        _clear_caches()
        for t in [s, z, cond] + list(masks.values() if isinstance(masks, dict) else masks):
            if hasattr(t, "is_allocated") and t.is_allocated():
                ttnn.deallocate(t)
        ttnn.synchronize_device(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cases", default="128:32,256:8,128:128,256:32")
    ap.add_argument("--breakdown", default="128:64,256:16")
    ap.add_argument("--reps", type=int, default=12)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N, trunk as TR

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(args.weights)
    cfg = config["nn"]
    trunk = TR.Trunk(T.WeightScope({k: v.float() for k, v in N._sub(state, "nn.").items()}),
                     TR.compute_kernel_config(), nlayers=cfg["nlayers"], n_heads=cfg["nheads"],
                     every_n=cfg["update_pair_repr_every_n"], residual_dtype=ttnn.float32)
    _prep_folded_pair_weights(trunk)

    out_dir = Path(args.out_dir)
    for item in [x.strip() for x in args.cases.split(",") if x.strip()]:
        n_s, b_s = item.split(":")
        n, b = int(n_s), int(b_s)
        reps = args.reps if b <= 32 else max(6, args.reps - 4)
        run_cell(dev, trunk, cfg, n, b, reps, out_dir / f"probe_{n}_b{b}.json")

    for item in [x.strip() for x in args.breakdown.split(",") if x.strip()]:
        n_s, b_s = item.split(":")
        n, b = int(n_s), int(b_s)
        run_op_breakdown(dev, trunk, cfg, n, b, out_dir / f"breakdown_{n}_b{b}.json")


if __name__ == "__main__":
    main()
