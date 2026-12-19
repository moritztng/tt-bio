#!/usr/bin/env python3
"""Run 3 single-process traced lever & stack screen for G2 small sizes (128 b32/b64, 256 b8/b16).

Opens the device and loads RFD4 weights ONCE, then screens the unified shared-kernel stack on Blackhole p150a:
  - pair_block_fast / pair_block_lofi (from wk/rfn-wh-transition)
  - trimul_t2pk + T2_SBW=4 + T2_LN_FUSED={1,3} + T2_LN_BATCH + T2_PSIG + T2_ZW + T2_LOFI (from wk/rfn-wh-fuse)
  - T1_LN_FUSED={1,3} + T1_LN_BATCH={2,4} + T1_GATH_WR + T1_LN_HIFI4/LoFi + -trimul_t1b8
  - bmm_res LoFi, token HiFi2/LoFi, SEQ_MM_UNTAPED
  - Full combined stacks: STACK_HIFI2, STACK_PAIR_LOFI, STACK_ALL_LOFI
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
    """Pre-build both standard and folded pair_relu weights so cases can toggle pair_block_fast/lofi cleanly."""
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


def _set_tri_fidelity(trunk, fid: str):
    from tt_bio.rfd4 import trunk as TR
    saved = []
    f_ckc = TR._with_fidelity(trunk.compute_kernel_config, fid)
    for pu in trunk.pair_updates.values():
        for tri in (pu.tri_out, pu.tri_in):
            saved.append((tri, "compute_kernel_config", tri.compute_kernel_config))
            tri.compute_kernel_config = f_ckc
    return saved


def _set_tok_fidelity(trunk, w_fid: str, ada_fid: str):
    from tt_bio.rfd4 import trunk as TR
    saved = []
    w_ckc = TR._with_fidelity(trunk.compute_kernel_config, w_fid)
    a_ckc = TR._with_fidelity(trunk.compute_kernel_config, ada_fid)
    for blk in trunk.blocks:
        for obj in (blk.mhba.mha, blk.transition.transition):
            if hasattr(obj, "wckc"):
                saved.append((obj, "wckc", obj.wckc))
                obj.wckc = w_ckc
            if hasattr(obj, "qkv_ckc"):
                saved.append((obj, "qkv_ckc", obj.qkv_ckc))
                obj.qkv_ckc = w_ckc
        for obj in (blk.mhba.adaln, blk.mhba.scale_output, blk.transition.adaln, blk.transition.scale_output):
            if hasattr(obj, "mm_ckc"):
                saved.append((obj, "mm_ckc", obj.mm_ckc))
                obj.mm_ckc = a_ckc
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


def run_cell(dev, trunk, cfg, n: int, b: int, reps: int, out_path: Path, t1_abl: bool = False):
    from tt_bio import tenstorrent as T, trimul_tail as TT
    from tt_bio.rfd4 import trunk as TR, trunk_bias_fused as TBF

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

    t2pk_lnf1_attrs = [
        (TT, "T2_SBW", 4),
        (TT, "T2_LN_FUSED", 1),
        (TT, "T2_LN_BATCH", True),
        (TT, "T2_PSIG", 2),
    ]
    t2pk_lnf3_attrs = [
        (TT, "T2_SBW", 4),
        (TT, "T2_LN_FUSED", 3),
        (TT, "T2_LN_BATCH", True),
        (TT, "T2_PSIG", 2),
    ]
    t1_lnf1_attrs = [
        (TT, "T1_LN_FUSED", 1),
        (TT, "T1_LN_BATCH", 2),
        (TT, "T1_GATH_WR", True),
    ]
    t1_lnf3_attrs = [
        (TT, "T1_LN_FUSED", 3),
        (TT, "T1_LN_BATCH", 2),
        (TT, "T1_GATH_WR", True),
    ]

    # Each case: (name, levers_add, levers_del, attrs, folded_pair, tri_fid, tok_fid)
    cases = [
        ("base", (), (), [], False, None, None),
        ("pair_block_fast", ("pair_block_fast",), (), [], True, None, None),
        ("pair_block_lofi", ("pair_block_lofi",), (), [], True, None, None),
        ("t2pk_base", ("trimul_t2pk",), (), [(TT, "T2_SBW", 4)], False, None, None),
        ("t2pk_lnf1", ("trimul_t2pk",), (), t2pk_lnf1_attrs, False, None, None),
        ("t2pk_lnf3", ("trimul_t2pk",), (), t2pk_lnf3_attrs, False, None, None),
        ("t2pk_opt_mb4", ("trimul_t2pk",), (),
         [(TT, "T2_SBW", 4), (TT, "T2_PSIG", 2), (TT, "T2PK_MB", 4), (TT, "T2_LN_BATCH", False), (TT, "T2_LN_FUSED", 1)],
         False, None, None),
        ("t2pk_lnf3_zw", ("trimul_t2pk",), (), t2pk_lnf3_attrs + [(TT, "T2_ZW", True)], False, None, None),
        ("t2pk_lnf3_lofi", ("trimul_t2pk",), (), t2pk_lnf3_attrs + [(TT, "T2_LOFI", True)], False, None, None),
        ("t1_lnf1_lnb2", (), (), t1_lnf1_attrs, False, None, None),
        ("t1_lnf3_lnb2", (), (), t1_lnf3_attrs, False, None, None),
        ("t1_lnf3_lnb4", (), (), [(TT, "T1_LN_FUSED", 3), (TT, "T1_LN_BATCH", 4), (TT, "T1_GATH_WR", True)], False, None, None),
        ("t1_lnf3_lofi", (), ("trimul_gin_hifi2",), t1_lnf3_attrs + [(TT, "T1_LN_HIFI4", True)], False, "lofi", None),
        ("bmm_lofi", (), (), [(T, "_TRIMUL_EINSUM_FID", "lofi")], False, None, None),
        ("tok_hifi2", (), (), [], False, None, ("hifi2", "hifi2")),
        ("tok_lofi", (), (), [], False, None, ("lofi", "hifi2")),
        ("seq_mm_untaped", (), (), [(TBF, "SEQ_MM_UNTAPED", True)], False, None, None),
    ]
    if b >= 64 or (n == 256 and b >= 16):
        cases.extend([
            ("t1_nob8_lnf3", (), ("trimul_t1b8",), t1_lnf3_attrs, False, None, None),
            ("STACK_HIFI2_nob8", ("pair_block_fast", "trimul_t2pk"), ("trimul_t1b8",),
             t2pk_lnf3_attrs + t1_lnf3_attrs, True, None, None),
            ("STACK_PAIR_LOFI_nob8", ("pair_block_lofi", "trimul_t2pk"), ("trimul_t1b8",),
             t2pk_lnf3_attrs + t1_lnf3_attrs, True, None, None),
            ("STACK_ALL_LOFI_nob8", ("pair_block_lofi", "trimul_t2pk"), ("trimul_t1b8", "trimul_gin_hifi2"),
             t2pk_lnf3_attrs + t1_lnf3_attrs + [(TT, "T2_LOFI", True), (TT, "T1_LN_HIFI4", True),
                                                (T, "_TRIMUL_EINSUM_FID", "lofi")],
             True, "lofi", ("lofi", "hifi2")),
        ])
    cases.extend([
        ("STACK_HIFI2", ("pair_block_fast", "trimul_t2pk"), (),
         t2pk_lnf3_attrs + t1_lnf3_attrs, True, None, None),
        ("STACK_PAIR_LOFI", ("pair_block_lofi", "trimul_t2pk"), (),
         t2pk_lnf3_attrs + t1_lnf3_attrs, True, None, None),
        ("STACK_PAIR_T2LOFI", ("pair_block_lofi", "trimul_t2pk"), (),
         t2pk_lnf3_attrs + t1_lnf3_attrs + [(TT, "T2_LOFI", True)], True, None, None),
        ("STACK_ALL_LOFI", ("pair_block_lofi", "trimul_t2pk"), ("trimul_gin_hifi2",),
         t2pk_lnf3_attrs + t1_lnf3_attrs + [(TT, "T2_LOFI", True), (TT, "T1_LN_HIFI4", True),
                                            (T, "_TRIMUL_EINSUM_FID", "lofi")],
         True, "lofi", ("lofi", "hifi2")),
        ("base_end", (), (), [], False, None, None),
    ])
    if t1_abl:
        cases.extend([
            ("T1_ABL16_zrd", (), (), [(TT, "T1_ABL", 16)], False, None, None),
            ("T1_ABL32_gath", (), (), [(TT, "T1_ABL", 32)], False, None, None),
            ("T1_ABL64_wr", (), (), [(TT, "T1_ABL", 64)], False, None, None),
        ])

    print(f"\n=== CELL n={n} b={b} reps={reps} grid={results['grid']} ===", flush=True)
    ref_s = ref_z = None
    base_ms = None
    for name, add, rem, attrs, folded, tri_fid, tok_fid in cases:
        lev = (base_levers | frozenset(add)) - frozenset(rem)
        saved = []
        try:
            _clear_caches()
            TT.T1_STATS[:] = [0, 0]
            TT.T2_STATS[:] = [0, 0]
            TT.T2PK_STATS[:] = [0]
            saved.extend(_apply_attrs(attrs))
            if folded:
                saved.extend(_set_pair_folded(trunk, True))
            if tri_fid is not None:
                saved.extend(_set_tri_fidelity(trunk, tri_fid))
            if tok_fid is not None:
                saved.extend(_set_tok_fidelity(trunk, tok_fid[0], tok_fid[1]))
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--cases", default="128:32,256:8,128:64,256:16")
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--t1-abl-last", action="store_true", help="run T1_ABL 16/32/64 on the last cell")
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
    items = [x.strip() for x in args.cases.split(",") if x.strip()]
    for idx, item in enumerate(items):
        n_s, b_s = item.split(":")
        n, b = int(n_s), int(b_s)
        reps = args.reps if b <= 32 else max(12, args.reps - 4)
        run_cell(dev, trunk, cfg, n, b, reps, out_dir / f"probe_{n}_b{b}.json",
                 t1_abl=(args.t1_abl_last and idx == len(items) - 1))


if __name__ == "__main__":
    main()
