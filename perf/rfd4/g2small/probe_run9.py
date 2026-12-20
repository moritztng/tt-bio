#!/usr/bin/env python3
"""Run 9 probe on Blackhole (13x10 = 130 cores):
1. 100%-accounted V6 per-op breakdown of depth=3 Trunk.__call__ at 128 b64.
2. Blackhole 13x10 minimal_matmul block & fidelity micro-sweep on all 5 token-linear shapes
   (24,24), (96,24), (24,96), (24,192), (24,12) at mt=256 (128 b64 / 256 b32) and mt=128 (256 b16).
3. Realistic depth=3 Trunk.__call__ traced + eager A/B (bracketed V6 -> V7 candidates -> V6_end)
   at 128 b64 and 256 b16, including BH minimal_matmul (HiFi2 & LoFi) and rfd4_attn (HiFi2 & LoFi).
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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
    from tt_bio.rfd4 import attn_fused, trunk as TR
    trimul_tail._CACHE.clear()
    trimul_tail.T1_REFUSED.clear()
    bmm_res._CACHE.clear()
    pair_swiglu_ws._CACHE.clear()
    TR._TOK_MM2D_PC_CACHE.clear()
    TR._TOK_MIN_MM_CFG_CACHE.clear()
    if hasattr(attn_fused, "_FWD_CACHE"):
        attn_fused._FWD_CACHE.clear()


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


V6_EXTRA_LEVERS = (
    "pair_block_lofi",
    "trimul_t2pk",
    "trimul_t2_psig",
    "trimul_ln_fused",
    "trimul_t1b8_near",
    "trimul_t1_lofi",
    "tok_exact_clean",
    "tok_cond_bcast",
    "tok_qkvg_packed",
    "tok_attn_mask_fused",
    "tok_rms_adaln_packed",
    "tok_min_mm_f16",
    "tok_mm2d",
)


def _build_v6_trunk(state_nn, cfg):
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import trunk as TR
    os.environ["TT_BIO_LEVERS"] = ",".join(f"+{x}" for x in V6_EXTRA_LEVERS)
    levs = TR.mode_levers(False)
    tr = TR.Trunk(
        T.WeightScope(dict(state_nn)),
        T.trunk_compute_kernel_config(TR.compute_kernel_config()),
        nlayers=cfg["nlayers"],
        n_heads=cfg["nheads"],
        every_n=cfg["update_pair_repr_every_n"],
        residual_dtype=ttnn.float32,
    )
    return tr, levs


def _make_inputs(dev, cfg, n: int, b: int, pair_res_dtype):
    from tt_bio.rfd4 import trunk as TR
    tok, pair, dc = cfg["token_dim"], cfg["pair_repr_dim"], cfg["dim_cond"]
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(b, n, tok, generator=g)
    z0 = torch.randn(b, n, n, pair, generator=g)
    # Row-constant conditioning across tokens, matching real RFD4 diffusion steps (enables pack_conds_host)
    conds_host = [torch.randn(b, 1, dc, generator=g).expand(b, n, dc).contiguous() for _ in range(3)]
    mask_host = torch.ones(b, n)
    up = lambda t, dt: ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    s = up(s0, ttnn.float32)
    z = up(z0, pair_res_dtype)
    masks = TR.trunk_masks(mask_host, dev, residual_dtype=ttnn.float32)
    return s, z, conds_host, mask_host, masks


def _free_tensors(ts):
    for t in ts:
        if t is None:
            continue
        if isinstance(t, (list, tuple)):
            _free_tensors(t)
        elif isinstance(t, dict):
            _free_tensors(list(t.values()))
        elif hasattr(t, "is_allocated") and t.is_allocated():
            ttnn.deallocate(t)


def run_part1_breakdown(dev, trunk, levs, cfg, n: int, b: int, out_path: Path):
    """100%-accounted V6 per-op breakdown of one depth=3 Trunk.__call__ (3 passes = 1 step)."""
    from tt_bio import (
        bmm_res,
        dit_pair_bias,
        outer_residual,
        pair_recycle,
        pair_swiglu_ws,
        rms_adaln,
        rne_add,
        tenstorrent as T,
        trimul_tail as TT,
    )
    from tt_bio.rfd4 import (
        attn_fused,
        gate_res_fused,
        rope_qkv_fused as rope_qkv,
        swiglu_fused,
        trunk as TR,
    )

    s, z, conds_host, mask_host, masks = _make_inputs(dev, cfg, n, b, trunk.pair_residual_dtype)
    pk = trunk.pack_conds_host(conds_host, mask_host, dev)
    assert pk is not None, "pack_conds_host returned None"
    c_tt, cond_packed = pk
    cs = [c_tt]

    totals = defaultdict(float)
    counts = defaultdict(int)
    active = [False]
    saved = []

    def wrap(mod, attr, label_fn):
        if not hasattr(mod, attr):
            return
        orig = getattr(mod, attr)
        saved.append((mod, attr, orig))

        def wrapped(*a, **kw):
            if not active[0]:
                return orig(*a, **kw)
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = orig(*a, **kw)
            ttnn.synchronize_device(dev)
            dt = 1e3 * (time.perf_counter() - t0)
            lab = label_fn(a, kw, r) if callable(label_fn) else label_fn
            totals[lab] += dt
            counts[lab] += 1
            return r

        setattr(mod, attr, wrapped)

    def _minmm_label(a, kw, r):
        x, w = a[1], a[2]
        x_ps = [int(d) for d in x.padded_shape]
        w_ps = [int(d) for d in w.padded_shape]
        kt = x_ps[-1] // 32
        nt = w_ps[-1] // 32
        mt = math.prod(x_ps[:-1]) // 32
        return f"tok_min_mm({mt}x{kt}x{nt})" if r is not None else "tok_min_mm_DECLINED"

    def _opslin_label(a, kw, r):
        x, w = a[0], a[1]
        x_s = [int(d) for d in x.shape]
        w_s = [int(d) for d in w.shape]
        k = x_s[-1]
        n_ = w_s[-1]
        m = math.prod(x_s[:-1])
        return f"ops.linear({m}x{k}x{n_})"

    try:
        _clear_caches()
        wrap(TT, "fused_in_ln", "T1_fused_in_ln")
        wrap(TT, "fused_in_ln_pairs", "T1_fused_in_ln_pairs")
        wrap(bmm_res, "matmul", "bmm_res")
        wrap(TT, "fused_tail_ln", "T2_fused_tail_ln")
        wrap(TT, "fused_tail_ln_cm", "T2_fused_tail_ln_cm")
        wrap(pair_swiglu_ws, "pair_relu", "pair_relu_lofi")
        wrap(outer_residual, "outer_residual", "outer_residual")
        wrap(TR, "_tok_min_mm_linear", _minmm_label)
        wrap(TR, "_tok_mm2d_linear", "tok_mm2d")
        wrap(TR.ops, "linear", _opslin_label)
        wrap(attn_fused, "pair_bias_attn", "rfd4_attn")
        wrap(rope_qkv, "qkv_qk_rms_heads_packed", "rope_qkv_heads")
        wrap(rope_qkv, "merge_heads_gate", "merge_heads_gate")
        wrap(swiglu_fused, "swiglu_fwd_packed", "swiglu_fused")
        wrap(gate_res_fused, "gate_res_packed", "gate_res_fused")
        wrap(rms_adaln, "rms_adaln_bcast_sep", "rms_adaln_bcast")
        wrap(dit_pair_bias, "rms_pair_bias", "dit_rms_pair_bias")
        wrap(pair_recycle, "pair_recycle", "pair_recycle")
        wrap(rne_add, "residual_dual", "rne_residual_dual")
        wrap(ttnn, "rms_norm", "ttnn_rms_norm")
        wrap(ttnn, "layer_norm", "ttnn_layer_norm")
        if hasattr(TR.Trunk, "_cond_lin"):
            wrap(TR.Trunk, "_cond_lin", "cond_lin")

        with T.lever_scope(levs):
            o = trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)
            ttnn.synchronize_device(dev)
            _free_tensors(o)

            # Uninstrumented eager depth=3 time (3 reps)
            uninst_ms = []
            with clocksample.during(period=0.2) as clk_u:
                for _ in range(3):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)
                    ttnn.synchronize_device(dev)
                    uninst_ms.append(1e3 * (time.perf_counter() - t0))
                    _free_tensors(o)

            # Synced per-op breakdown (2 reps of depth=3)
            step_ms = []
            active[0] = True
            with clocksample.during(period=0.2) as clk_s:
                for _ in range(2):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)
                    ttnn.synchronize_device(dev)
                    step_ms.append(1e3 * (time.perf_counter() - t0))
                    _free_tensors(o)
            active[0] = False

        reps_s = 2.0
        ops_list = sorted(
            [
                {
                    "op": k,
                    "ms_per_step": round(totals[k] / reps_s, 2),
                    "ms_per_pass": round(totals[k] / (reps_s * 3.0), 2),
                    "calls_per_step": counts[k] // 2,
                    "us_per_call": round(1e3 * totals[k] / max(counts[k], 1), 1),
                }
                for k in totals
            ],
            key=lambda x: -x["ms_per_step"],
        )
        total_step = sum(step_ms) / len(step_ms)
        accounted = sum(x["ms_per_step"] for x in ops_list)
        bd = {
            "n": n,
            "batch": b,
            "grid": [int(dev.compute_with_storage_grid_size().x), int(dev.compute_with_storage_grid_size().y)],
            "uninst_eager_ms_per_step": round(statistics.median(uninst_ms), 2),
            "uninst_eager_ms_per_pass": round(statistics.median(uninst_ms) / 3.0, 2),
            "uninst_clk": _clk(clk_u),
            "synced_total_ms_per_step": round(total_step, 2),
            "synced_total_ms_per_pass": round(total_step / 3.0, 2),
            "synced_accounted_ms_per_step": round(accounted, 2),
            "synced_unaccounted_ms_per_step": round(total_step - accounted, 2),
            "synced_clk": _clk(clk_s),
            "ops": ops_list,
        }
        out_path.write_text(json.dumps(bd, indent=2) + "\n")
        print(f"\n=== PART 1: V6 BREAKDOWN n={n} b={b} (eager={bd['uninst_eager_ms_per_step']} ms/step, "
              f"synced={bd['synced_total_ms_per_step']} ms/step, unacct={bd['synced_unaccounted_ms_per_step']} ms) ===",
              flush=True)
        for row in ops_list:
            print(f"  {row['op']:30s} {row['ms_per_step']:7.2f} ms/step ({row['ms_per_pass']:6.2f}/pass) "
                  f"x{row['calls_per_step']:3d} ({row['us_per_call']:7.1f} us/call)", flush=True)
    finally:
        _restore(saved)
        _clear_caches()
        _free_tensors([s, z, c_tt, cond_packed, masks])
        ttnn.synchronize_device(dev)


def run_part2_minmm_sweep(dev, out_path: Path):
    """Blackhole 13x10 minimal_matmul block & fidelity micro-sweep on all 5 token-linear shapes."""
    g = dev.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    print(f"\n=== PART 2: BH {gx}x{gy} minimal_matmul SWEEP ===", flush=True)

    # Candidate configs (mb, kb, nb, sh, sw, f16_acc) per (kt, nt)
    # Key idea: BH has 13 columns, 10 rows (130 cores).
    # For nt=24: nb=2 -> 12 N-blocks on 13 cols (1 wave, 92% cols); WH used nb=4 (6 blocks -> 54% cols idle!).
    # For nt=96: nb=8 -> 12 N-blocks (1 wave!); WH used nb=6 (16 blocks -> 2 waves, 39% waste!).
    # For nt=192: nb=16 -> 12 N-blocks (1 wave!); nb=8 -> 24 N-blocks (2 waves).
    # For nt=12: nb=1 -> 12 N-blocks (1 wave!); nb=2 -> 6 N-blocks.
    # For f16_acc=True, DEST holds 8 tiles (sh*sw <= 8); for f16_acc=False, DEST holds 4 tiles (sh*sw <= 4).
    shape_specs = {
        (24, 24): [
            ("WH_cur", 8, 4, 4, 2, 2, False),
            ("nb2_m8_k4_f32", 8, 4, 2, 2, 2, False),
            ("nb2_m8_k8_f32", 8, 8, 2, 2, 2, False),
            ("nb2_m8_k12_f32", 8, 12, 2, 2, 2, False),
            ("nb2_m8_k24_f32", 8, 24, 2, 2, 2, False),
            ("nb2_m4_k8_f32", 4, 8, 2, 2, 2, False),
            ("nb2_m4_k12_f32", 4, 12, 2, 2, 2, False),
            ("nb2_m4_k24_f32", 4, 24, 2, 2, 2, False),
            ("nb2_m8_k8_f16_4x2", 8, 8, 2, 4, 2, True),
            ("nb2_m8_k12_f16_4x2", 8, 12, 2, 4, 2, True),
            ("nb2_m8_k24_f16_4x2", 8, 24, 2, 4, 2, True),
            ("nb2_m4_k12_f16_4x2", 4, 12, 2, 4, 2, True),
            ("nb2_m4_k24_f16_4x2", 4, 24, 2, 4, 2, True),
            ("nb4_m8_k12_f16_2x4", 8, 12, 4, 2, 4, True),
            ("nb4_m8_k24_f16_2x4", 8, 24, 4, 2, 4, True),
        ],
        (96, 24): [
            ("WH_cur", 8, 4, 4, 2, 2, True),
            ("nb2_m8_k8_f16_4x2", 8, 8, 2, 4, 2, True),
            ("nb2_m8_k12_f16_4x2", 8, 12, 2, 4, 2, True),
            ("nb2_m8_k16_f16_4x2", 8, 16, 2, 4, 2, True),
            ("nb2_m8_k24_f16_4x2", 8, 24, 2, 4, 2, True),
            ("nb2_m4_k12_f16_4x2", 4, 12, 2, 4, 2, True),
            ("nb2_m4_k16_f16_4x2", 4, 16, 2, 4, 2, True),
            ("nb2_m4_k24_f16_4x2", 4, 24, 2, 4, 2, True),
            ("nb2_m8_k12_f32_2x2", 8, 12, 2, 2, 2, False),
            ("nb2_m4_k16_f32_2x2", 4, 16, 2, 2, 2, False),
            ("nb4_m4_k16_f16_2x4", 4, 16, 4, 2, 4, True),
            ("nb4_m8_k16_f16_2x4", 8, 16, 4, 2, 4, True),
        ],
        (24, 96): [
            ("WH_cur", 4, 4, 6, 2, 2, True),
            ("nb8_m4_k4_f16_2x4", 4, 4, 8, 2, 4, True),
            ("nb8_m4_k8_f16_2x4", 4, 8, 8, 2, 4, True),
            ("nb8_m4_k12_f16_2x4", 4, 12, 8, 2, 4, True),
            ("nb8_m4_k24_f16_2x4", 4, 24, 8, 2, 4, True),
            ("nb8_m8_k8_f16_2x4", 8, 8, 8, 2, 4, True),
            ("nb8_m8_k12_f16_2x4", 8, 12, 8, 2, 4, True),
            ("nb8_m8_k24_f16_2x4", 8, 24, 8, 2, 4, True),
            ("nb8_m8_k8_f16_4x2", 8, 8, 8, 4, 2, True),
            ("nb8_m8_k12_f16_4x2", 8, 12, 8, 4, 2, True),
            ("nb8_m4_k8_f16_4x2", 4, 8, 8, 4, 2, True),
            ("nb8_m8_k12_f32_2x2", 8, 12, 8, 2, 2, False),
            ("nb4_m8_k12_f16_2x4", 8, 12, 4, 2, 4, True),
        ],
        (24, 192): [
            ("WH_cur", 4, 4, 8, 2, 2, True),
            ("nb16_m4_k4_f16_2x4", 4, 4, 16, 2, 4, True),
            ("nb16_m4_k8_f16_2x4", 4, 8, 16, 2, 4, True),
            ("nb16_m4_k12_f16_2x4", 4, 12, 16, 2, 4, True),
            ("nb16_m4_k24_f16_2x4", 4, 24, 16, 2, 4, True),
            ("nb16_m8_k8_f16_2x4", 8, 8, 16, 2, 4, True),
            ("nb16_m8_k12_f16_2x4", 8, 12, 16, 2, 4, True),
            ("nb16_m8_k8_f16_4x2", 8, 8, 16, 4, 2, True),
            ("nb8_m8_k8_f16_2x4", 8, 8, 8, 2, 4, True),
            ("nb8_m8_k12_f16_2x4", 8, 12, 8, 2, 4, True),
            ("nb8_m8_k24_f16_2x4", 8, 24, 8, 2, 4, True),
            ("nb8_m4_k12_f16_2x4", 4, 12, 8, 2, 4, True),
            ("nb16_m8_k8_f32_2x2", 8, 8, 16, 2, 2, False),
        ],
        (24, 12): [
            ("nb1_m8_k8_f16_4x1", 8, 8, 1, 4, 1, True),
            ("nb1_m8_k12_f16_4x1", 8, 12, 1, 4, 1, True),
            ("nb1_m8_k24_f16_4x1", 8, 24, 1, 4, 1, True),
            ("nb1_m4_k12_f16_4x1", 4, 12, 1, 4, 1, True),
            ("nb1_m4_k24_f16_4x1", 4, 24, 1, 4, 1, True),
            ("nb1_m8_k12_f32_4x1", 8, 12, 1, 4, 1, False),
            ("nb1_m8_k24_f32_4x1", 8, 24, 1, 4, 1, False),
            ("nb2_m8_k12_f16_4x2", 8, 12, 2, 4, 2, True),
            ("nb2_m8_k24_f16_4x2", 8, 24, 2, 4, 2, True),
        ],
    }

    all_results = {"grid": [gx, gy], "mts": {}}
    best_hifi2 = {}
    best_lofi = {}
    top_names_256 = {}

    for mt in (256, 128):
        mt_res = {}
        for (kt, nt), configs in shape_specs.items():
            if mt == 128 and (kt, nt) in top_names_256:
                keep = top_names_256[(kt, nt)]
                configs = [c for c in configs if c[0] in keep]
            M, K, N = mt * 32, kt * 32, nt * 32
            gen = torch.Generator().manual_seed(42 + kt + nt)
            xh = torch.randn(M, K, generator=gen) * 0.5
            wh = torch.randn(K, N, generator=gen) / math.sqrt(K)
            bh = torch.randn(1, N, generator=gen) * 0.05
            ref_h = (xh.double() @ wh.double() + bh.double()).float()

            x_tt = ttnn.from_torch(xh.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w_tt = ttnn.from_torch(wh.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            b_tt = ttnn.from_torch(bh.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            entries = []
            # Also time ttnn.linear fallback for (24,12) to know exact baseline
            if (kt, nt) == (24, 12):
                ckc_fb = ttnn.WormholeComputeKernelConfig(
                    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                    fp32_dest_acc_en=True, packer_l1_acc=True,
                )
                o = ttnn.linear(x_tt, w_tt, dtype=ttnn.bfloat16, compute_kernel_config=ckc_fb)
                ttnn.synchronize_device(dev)
                ttnn.deallocate(o)
                ts = []
                for _ in range(15):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    o = ttnn.linear(x_tt, w_tt, dtype=ttnn.bfloat16, compute_kernel_config=ckc_fb)
                    ttnn.synchronize_device(dev)
                    ts.append(1e6 * (time.perf_counter() - t0))
                    ttnn.deallocate(o)
                entries.append({"name": "ttnn.linear_HiFi2_fb", "fidelity": "HiFi2",
                                "us_median": round(statistics.median(ts), 1)})

            for fid_name, fid_enum in (("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi)):
                for name, mb, kb, nb, sh, sw, f16 in configs:
                    if mt < mb:
                        continue
                    try:
                        cfg_mm = ttnn.MinimalMatmulConfig(
                            M_block_size=mb, K_block_size=kb, N_block_size=nb,
                            subblock_h=sh, subblock_w=sw,
                            compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
                        )
                        ckc = ttnn.WormholeComputeKernelConfig(
                            math_fidelity=fid_enum, math_approx_mode=False,
                            fp32_dest_acc_en=(not f16), packer_l1_acc=True,
                        )
                        b_arg = None if (kt, nt) == (24, 12) else b_tt
                        o = ttnn.experimental.minimal_matmul(
                            x_tt, w_tt, bias_tensor=b_arg, dtype=ttnn.bfloat16,
                            compute_kernel_config=ckc, config=cfg_mm,
                        )
                        ttnn.synchronize_device(dev)
                        if b_arg is None:
                            ref_cmp = (xh.double() @ wh.double()).float()
                        else:
                            ref_cmp = ref_h
                        err = _rel_rms(ref_cmp, ttnn.to_torch(o).float().cpu())
                        ttnn.deallocate(o)

                        # Trace 10 consecutive ops inside 1 trace to eliminate host sync noise!
                        def run_batch():
                            last = None
                            for _ in range(10):
                                o_i = ttnn.experimental.minimal_matmul(
                                    x_tt, w_tt, bias_tensor=b_arg, dtype=ttnn.bfloat16,
                                    compute_kernel_config=ckc, config=cfg_mm,
                                )
                                if last is not None:
                                    ttnn.deallocate(last)
                                last = o_i
                            return [last]

                        from tt_bio import tenstorrent as T
                        tid, tres = T.capture_trace(dev, run_batch)
                        ttnn.synchronize_device(dev)
                        ts = []
                        with clocksample.during(period=0.2) as clk:
                            for _ in range(6):
                                t0 = time.perf_counter()
                                ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                                ts.append(1e6 * (time.perf_counter() - t0) / 10.0)
                        ttnn.release_trace(dev, tid)
                        _free_tensors(tres)
                        ttnn.synchronize_device(dev)

                        us_med = round(statistics.median(ts), 1)
                        row = {
                            "name": name, "fidelity": fid_name,
                            "spec": [mb, kb, nb, sh, sw, f16],
                            "us_median": us_med,
                            "rel_rms": round(err, 6),
                            "aiclk": clk.summary(),
                        }
                        entries.append(row)
                    except Exception as e:
                        entries.append({
                            "name": name, "fidelity": fid_name,
                            "spec": [mb, kb, nb, sh, sw, f16],
                            "error": str(e)[:180],
                        })

            _free_tensors([x_tt, w_tt, b_tt])
            ttnn.synchronize_device(dev)

            ok_h2 = [e for e in entries if e.get("fidelity") == "HiFi2" and "us_median" in e and "spec" in e]
            ok_lo = [e for e in entries if e.get("fidelity") == "LoFi" and "us_median" in e and "spec" in e]
            ok_h2.sort(key=lambda e: e["us_median"])
            ok_lo.sort(key=lambda e: e["us_median"])
            wh_ref = next((e for e in entries if e["name"] == "WH_cur" and e.get("fidelity") == "HiFi2"), None)
            if mt == 256:
                if ok_h2:
                    best_hifi2[(kt, nt)] = tuple(ok_h2[0]["spec"])
                if ok_lo:
                    best_lofi[(kt, nt)] = tuple(ok_lo[0]["spec"])
                top_names_256[(kt, nt)] = (
                    {"WH_cur"}
                    | {e["name"] for e in ok_h2[:3]}
                    | {e["name"] for e in ok_lo[:3]}
                )

            mt_res[f"{kt}x{nt}"] = {
                "wh_ref": wh_ref,
                "best_hifi2": ok_h2[:3],
                "best_lofi": ok_lo[:3],
                "all": entries,
            }
            wh_s = f"{wh_ref['us_median']:.1f}" if (wh_ref and "us_median" in wh_ref) else "n/a"
            h2_s = f"{ok_h2[0]['name']}={ok_h2[0]['us_median']:.1f}us (err={ok_h2[0]['rel_rms']:.5f})" if ok_h2 else "none"
            lo_s = f"{ok_lo[0]['name']}={ok_lo[0]['us_median']:.1f}us (err={ok_lo[0]['rel_rms']:.5f})" if ok_lo else "none"
            print(f"  mt={mt:3d} ({kt:2d},{nt:3d}): WH={wh_s:>7s} us | best HiFi2: {h2_s} | best LoFi: {lo_s}", flush=True)

        all_results["mts"][str(mt)] = mt_res
        out_path.write_text(json.dumps(all_results, indent=2) + "\n")

    return best_hifi2, best_lofi


def run_part3_trunk_ab(dev, trunk, levs, cfg, best_hifi2: dict, best_lofi: dict, out_path: Path):
    """Bracketed depth=3 Trunk.__call__ traced + eager A/B at 128 b64 and 256 b16."""
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import attn_fused, trunk as TR

    all_ab = {}
    for n, b, reps in ((128, 64, 8), (256, 16, 8)):
        print(f"\n=== PART 3: DEPTH=3 TRUNK A/B n={n} b={b} ===", flush=True)
        s, z, conds_host, mask_host, masks = _make_inputs(dev, cfg, n, b, trunk.pair_residual_dtype)
        pk = trunk.pack_conds_host(conds_host, mask_host, dev)
        assert pk is not None
        c_tt, cond_packed = pk
        cs = [c_tt]

        orig_wh = dict(TR._TOK_MIN_MM_WH)
        orig_minmm = TR._tok_min_mm_linear
        orig_build_fwd = attn_fused._build_fwd

        def make_minmm_patched(table: dict, force_lofi: bool):
            def patched(mod, x, w, bias=None, dtype=None, **kw):
                if force_lofi:
                    ckc = kw.get("compute_kernel_config") or mod.compute_kernel_config
                    kw = dict(kw)
                    kw["compute_kernel_config"] = type(ckc)(
                        math_fidelity=ttnn.MathFidelity.LoFi,
                        math_approx_mode=ckc.math_approx_mode,
                        fp32_dest_acc_en=ckc.fp32_dest_acc_en,
                        packer_l1_acc=ckc.packer_l1_acc,
                    )
                old_tbl = dict(TR._TOK_MIN_MM_WH)
                TR._TOK_MIN_MM_WH.update(table)
                try:
                    return orig_minmm(mod, x, w, bias=bias, dtype=dtype, **kw)
                finally:
                    TR._TOK_MIN_MM_WH.clear()
                    TR._TOK_MIN_MM_WH.update(old_tbl)
            return patched

        def make_attn_patched(fid_enum):
            def patched(*a, **kw):
                orig_ccd = ttnn.ComputeConfigDescriptor

                def ccd_wrap(*ca, **ckw):
                    ckw = dict(ckw)
                    ckw["math_fidelity"] = fid_enum
                    return orig_ccd(*ca, **ckw)

                ttnn.ComputeConfigDescriptor = ccd_wrap
                try:
                    return orig_build_fwd(*a, **kw)
                finally:
                    ttnn.ComputeConfigDescriptor = orig_ccd
            return patched

        cases = [
            ("V6_start", None, False, None),
            ("V7_bh_minmm_HiFi2", best_hifi2, False, None),
            ("V7_bh_minmm_LoFi", best_lofi, True, None),
            ("V7_bh_minmm_HiFi2_attn_HiFi2", best_hifi2, False, ttnn.MathFidelity.HiFi2),
            ("V7_bh_minmm_LoFi_attn_HiFi2", best_lofi, True, ttnn.MathFidelity.HiFi2),
            ("V7_bh_minmm_LoFi_attn_LoFi", best_lofi, True, ttnn.MathFidelity.LoFi),
            ("V6_end", None, False, None),
        ]

        ref_s = None
        rows = []
        for cname, tbl, flofi, afid in cases:
            saved = []
            try:
                _clear_caches()
                if tbl is not None:
                    saved.append((TR, "_tok_min_mm_linear", orig_minmm))
                    TR._tok_min_mm_linear = make_minmm_patched(tbl, flofi)
                if afid is not None:
                    saved.append((attn_fused, "_build_fwd", orig_build_fwd))
                    attn_fused._build_fwd = make_attn_patched(afid)

                def run_one():
                    return trunk(s, z, cs, masks, need_pair=False, cond_packed=cond_packed)

                with T.lever_scope(levs):
                    o0 = run_one()
                    ttnn.synchronize_device(dev)
                    out_s = ttnn.to_torch(o0[0]).float().cpu()
                    _free_tensors(o0)
                    if ref_s is None:
                        ref_s = out_s
                    s_err = _rel_rms(ref_s, out_s)

                    # Eager (3 reps)
                    e_ms = []
                    for _ in range(3):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        o = run_one()
                        ttnn.synchronize_device(dev)
                        e_ms.append(1e3 * (time.perf_counter() - t0))
                        _free_tensors(o)

                    # Traced (reps)
                    tid, tres = T.capture_trace(dev, run_one)
                    ttnn.synchronize_device(dev)
                    t_ms = []
                    with clocksample.during(period=0.2) as clk:
                        for _ in range(reps):
                            t0 = time.perf_counter()
                            ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
                            t_ms.append(1e3 * (time.perf_counter() - t0))
                    ttnn.release_trace(dev, tid)
                    _free_tensors(tres)
                    ttnn.synchronize_device(dev)

                row = {
                    "name": cname,
                    "traced_ms_per_step": round(statistics.median(t_ms), 2),
                    "traced_ms_min": round(min(t_ms), 2),
                    "eager_ms_per_step": round(statistics.median(e_ms), 2),
                    "est_design_s_60steps": round(60.0 * statistics.median(t_ms) / 1e3, 2),
                    "s_rel_rms_vs_V6": round(s_err, 6),
                    "clk": _clk(clk),
                    "load": round(os.getloadavg()[0], 2),
                }
                rows.append(row)
                base_ms = rows[0]["traced_ms_per_step"]
                pct = 100.0 * (base_ms - row["traced_ms_per_step"]) / base_ms
                print(f"  {cname:30s}: traced={row['traced_ms_per_step']:7.2f} ms/step ({pct:+5.2f}%) "
                      f"eager={row['eager_ms_per_step']:7.2f} est60={row['est_design_s_60steps']:5.2f}s "
                      f"s_err={s_err:.5f}", flush=True)
            except Exception as e:
                rows.append({"name": cname, "error": str(e)[:220]})
                print(f"  {cname:30s}: ERROR {e}", flush=True)
            finally:
                _restore(saved)
                _clear_caches()

        _free_tensors([s, z, c_tt, cond_packed, masks])
        ttnn.synchronize_device(dev)
        all_ab[f"{n}_b{b}"] = rows
        out_path.write_text(json.dumps(all_ab, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import network as N

    dev = T.get_device(trace="rfd4")
    state, config = N.load_checkpoint(args.weights)
    cfg = config["nn"]
    state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}
    trunk, levs = _build_v6_trunk(state_nn, cfg)

    run_part1_breakdown(dev, trunk, levs, cfg, 128, 64, out_dir / "breakdown_128_b64_v6.json")
    best_hifi2, best_lofi = run_part2_minmm_sweep(dev, out_dir / "minmm_bh_sweep.json")
    run_part3_trunk_ab(dev, trunk, levs, cfg, best_hifi2, best_lofi, out_dir / "trunk_v7_ab.json")
    print("\n=== RUN 9 COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
