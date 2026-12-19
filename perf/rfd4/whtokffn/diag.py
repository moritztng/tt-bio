#!/usr/bin/env python3
"""Wormhole RFD4 token-track baseline diagnostic & micro-benchmark (rfn-wh-tokffn).

Measures on current HEAD (WH_NORMAL_LEVERS on, row_const_cond=True):
  1. Standalone synced micro-benchmarks at 336 b4 (and 336 b1):
     - Transition baseline (fc_xg + swiglu_fwd_packed + out_proj + gate_res_packed)
     - mm_gate.gated (768->6144->3072, bfp8, HiFi2/LoFi, fp32_acc T/F, pack_sfpu F/T)
     - mm_gres.matmul_gate_add (3072->768 and 768->768, bfp8, HiFi2/LoFi, fp32_acc T/F)
     - Individual token ops: rms_adaln_bcast_sep, ttnn.rms_norm, qkv_qk_rms_heads_packed,
       rfd4_attn (pair_bias_attn), merge_heads_gate, gate_res_packed, swiglu_fwd_packed.
  2. Unsynced site_cost breakdown at 336-in-352 b4 (every token-track sub-op doubled
     inside a real depth-3 trunk call with cond_packed active).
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
    af, bf = a.detach().double(), b.detach().double()
    d = af - bf
    den = float(bf.norm())
    return {
        "max_abs": round(float(d.abs().max()), 6),
        "rel_l2": round(float(d.norm() / den) if den > 0 else float(d.norm()), 6),
    }


def _free(obj):
    if obj is None:
        return
    if isinstance(obj, (tuple, list)):
        for x in obj:
            _free(x)
    elif hasattr(obj, "is_allocated") and obj.is_allocated():
        ttnn.deallocate(obj)


def _time_op(dev, fn, warm: int = 3, reps: int = 20):
    for _ in range(warm):
        out = fn()
        ttnn.synchronize_device(dev)
        _free(out)
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        out = fn()
        ttnn.synchronize_device(dev)
        ts.append(1e6 * (time.perf_counter() - t0))
        _free(out)
    return round(statistics.median(ts), 2)


def _ckc(fid, fp32_acc: bool):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=True,
    )


def _min_mm(x, w, bias, ckc, grid, mb, kb, nb, sh, sw):
    cfg = ttnn.MinimalMatmulConfig(
        M_block_size=mb, K_block_size=kb, N_block_size=nb,
        subblock_h=sh, subblock_w=sw,
        compute_with_storage_grid_size=ttnn.CoreCoord(grid[0], grid[1]),
    )
    return ttnn.experimental.minimal_matmul(
        x, w, bias_tensor=bias, dtype=ttnn.bfloat16, compute_kernel_config=ckc, config=cfg,
    )


def run_micro(dev, batch: int = 4, n: int = 352, real: int = 336):
    from tt_bio import mm_gate, mm_gres, rms_adaln
    from tt_bio.rfd4 import attn_fused, gate_res_fused, rope_qkv_fused, swiglu_fused, trunk as TR

    grid_coord = dev.compute_with_storage_grid_size()
    grid = (int(grid_coord.x), int(grid_coord.y))
    g = torch.Generator().manual_seed(42)
    M = batch * n
    D, H, NH, HD = 768, 3072, 16, 48

    def up(t, dt=ttnn.bfloat16):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

    x_t = torch.randn(batch, n, D, generator=g) * 0.5
    x = up(x_t, ttnn.bfloat16)
    x_fp32 = up(x_t, ttnn.float32)

    out = {"shape": {"batch": batch, "n": n, "real": real, "M": M, "grid": list(grid)}}

    # --- 1. Transition: fc_xg (768->6144) + swiglu vs mm_gate ---
    w1_t = torch.randn(D, H, generator=g) * 0.04  # gate (silu branch)
    w2_t = torch.randn(D, H, generator=g) * 0.04  # value (linear branch)
    # Transition: xg = x @ [w_a | w_g], swiglu(xg) = a * silu(g).
    # mm_gate: silu(x @ W1) * (x @ W2), so W1 = w1_t, W2 = w2_t.
    w_ag = up(torch.cat([w2_t, w1_t], dim=-1), ttnn.bfloat8_b)
    ckc_h2_f32 = _ckc(ttnn.MathFidelity.HiFi2, True)
    ckc_h2_f16 = _ckc(ttnn.MathFidelity.HiFi2, False)
    ckc_lofi_f32 = _ckc(ttnn.MathFidelity.LoFi, True)
    ckc_lofi_f16 = _ckc(ttnn.MathFidelity.LoFi, False)

    mb_up, kb_up, nb_up, sh_up, sw_up, _ = TR._TOK_MIN_MM_WH[(24, 192)]
    xg_ref = _min_mm(x, w_ag, None, ckc_h2_f32, grid, mb_up, kb_up, nb_up, sh_up, sw_up)
    h_ref = swiglu_fused.swiglu_fwd_packed(xg_ref)
    h_ref_t = ttnn.to_torch(h_ref).float()

    fc_xg_us = _time_op(dev, lambda: _min_mm(x, w_ag, None, ckc_h2_f32, grid, mb_up, kb_up, nb_up, sh_up, sw_up))
    swiglu_us = _time_op(dev, lambda: swiglu_fused.swiglu_fwd_packed(xg_ref))
    def _tr_up_base():
        xg = _min_mm(x, w_ag, None, ckc_h2_f32, grid, mb_up, kb_up, nb_up, sh_up, sw_up)
        h = swiglu_fused.swiglu_fwd_packed(xg)
        ttnn.deallocate(xg)
        return h
    tr_base_us = _time_op(dev, _tr_up_base)
    out["transition_up"] = {
        "fc_xg_h2_f32_us": fc_xg_us,
        "swiglu_us": swiglu_us,
        "fc_xg_plus_swiglu_us": tr_base_us,
    }

    mm_gate_res = {}
    for label, ckc, bf16_acc, pack_sfpu in [
        ("h2_f32_math", ckc_h2_f32, False, False),
        ("h2_f16_math", ckc_h2_f16, True, False),
        ("lofi_f32_math", ckc_lofi_f32, False, False),
        ("lofi_f16_math", ckc_lofi_f16, True, False),
        ("h2_f32_pack", ckc_h2_f32, False, True),
        ("h2_f16_pack", ckc_h2_f16, True, True),
        ("lofi_f16_pack", ckc_lofi_f16, True, True),
    ]:
        cfg = mm_gate.config(x, 2 * H, D // 32, grid, bf16_acc=bf16_acc)
        if cfg is None:
            mm_gate_res[label] = {"declined": True}
            continue
        group = (cfg[2] // 2) * 32
        w12 = up(mm_gate.interleave(w1_t, w2_t, group), ttnn.bfloat8_b)
        try:
            y = mm_gate.gated(x, w12, cfg, ckc, grid, out_dtype=ttnn.bfloat16, pack_sfpu=pack_sfpu)
            ttnn.synchronize_device(dev)
            if y is None:
                mm_gate_res[label] = {"declined": True, "cfg": list(cfg)}
            else:
                yt = ttnn.to_torch(y).float()
                d = _diff(yt, h_ref_t)
                ttnn.deallocate(y)
                us = _time_op(dev, lambda w12=w12, cfg=cfg, ckc=ckc, ps=pack_sfpu: mm_gate.gated(
                    x, w12, cfg, ckc, grid, out_dtype=ttnn.bfloat16, pack_sfpu=ps
                ))
                mm_gate_res[label] = {"cfg": list(cfg), "us": us, "diff": d}
        except Exception as exc:
            mm_gate_res[label] = {"error": repr(exc)[:200], "cfg": list(cfg)}
        ttnn.deallocate(w12)
    out["mm_gate"] = mm_gate_res
    out["mm_gate_overlay_ok"] = mm_gate.overlay_ok()

    # --- 2. Out projections + gate_res_packed vs mm_gres ---
    w_tr_out_t = torch.randn(H, D, generator=g) * 0.04
    w_tr_out = up(w_tr_out_t, ttnn.bfloat8_b)
    w_mha_out_t = torch.randn(D, D, generator=g) * 0.04
    w_mha_out = up(w_mha_out_t, ttnn.bfloat8_b)
    b_mha_out = up(torch.randn(1, D, generator=g) * 0.05, ttnn.bfloat16)

    g_1_t = torch.sigmoid(torch.randn(1, 1, D, generator=g))
    g_full = up(g_1_t.expand(batch, n, D), ttnn.bfloat16)
    g_1row = up(g_1_t.expand(1, 32, D), ttnn.bfloat16)
    # Packed cond table like Trunk._all_scale: [1, 1, depth*32, 28*D]
    all_g = up(torch.sigmoid(torch.randn(1, 1, 3 * 32, 28 * D, generator=g)), ttnn.bfloat16)
    all_ad_g = up(torch.sigmoid(torch.randn(1, 1, 3 * 32, 28 * D, generator=g)), ttnn.bfloat16)
    all_ad_b = up(torch.randn(1, 1, 3 * 32, 28 * D, generator=g) * 0.1, ttnn.bfloat16)

    mb_dn, kb_dn, nb_dn, sh_dn, sw_dn, _ = TR._TOK_MIN_MM_WH[(96, 24)]
    mb_o, kb_o, nb_o, sh_o, sw_o, _ = TR._TOK_MIN_MM_WH[(24, 24)]

    tr_out_us = _time_op(dev, lambda: _min_mm(h_ref, w_tr_out, None, ckc_h2_f32, grid, mb_dn, kb_dn, nb_dn, sh_dn, sw_dn))
    mha_out_us = _time_op(dev, lambda: _min_mm(x, w_mha_out, b_mha_out, ckc_h2_f32, grid, mb_o, kb_o, nb_o, sh_o, sw_o))
    t_tmp = _min_mm(h_ref, w_tr_out, None, ckc_h2_f32, grid, mb_dn, kb_dn, nb_dn, sh_dn, sw_dn)
    gate_res_dual_us = _time_op(
        dev,
        lambda: gate_res_fused.gate_res_packed(
            x_fp32, t_tmp, all_g, row_base=0, row_stride=0, col_off=0,
            use_sigmoid=False, res_dtype=ttnn.float32, low_dtype=ttnn.bfloat16,
        ),
    )
    gate_res_single_us = _time_op(
        dev,
        lambda: gate_res_fused.gate_res_packed(
            x_fp32, t_tmp, all_g, row_base=0, row_stride=0, col_off=0,
            use_sigmoid=False, res_dtype=ttnn.float32, low_dtype=None,
        ),
    )
    out["out_and_gres_base"] = {
        "tr_out_3072_768_us": tr_out_us,
        "mha_out_768_768_us": mha_out_us,
        "gate_res_dual_us": gate_res_dual_us,
        "gate_res_single_us": gate_res_single_us,
        "tr_out_plus_gres_dual_us": round(tr_out_us + gate_res_dual_us, 2),
        "mha_out_plus_gres_dual_us": round(mha_out_us + gate_res_dual_us, 2),
    }

    mm_gres_res = {}
    for name, inp, w, b, cfg_base in [
        ("tr_3072_768", h_ref, w_tr_out, None, (mb_dn, kb_dn, nb_dn, sh_dn, sw_dn)),
        ("mha_768_768_nobias", x, w_mha_out, None, (mb_o, kb_o, nb_o, sh_o, sw_o)),
        ("mha_768_768_bias", x, w_mha_out, b_mha_out, (mb_o, kb_o, nb_o, sh_o, sw_o)),
    ]:
        for glabel, g_ten in [("g_full", g_full), ("g_1row", g_1row)]:
            for flabel, ckc in [("h2_f32", ckc_h2_f32), ("lofi_f32", ckc_lofi_f32)]:
                for tr_flag in (True, False):
                    k = f"{name}_{glabel}_{flabel}_tr{int(tr_flag)}"
                    try:
                        y = mm_gres.matmul_gate_add(inp, w, b, g_ten, x_fp32, cfg_base, grid, ckc, transpose=tr_flag)
                        ttnn.synchronize_device(dev)
                        if y is None:
                            mm_gres_res[k] = {"declined": True}
                        else:
                            ttnn.deallocate(y)
                            us = _time_op(
                                dev,
                                lambda inp=inp, w=w, b=b, gt=g_ten, cfg=cfg_base, ckc=ckc, tf=tr_flag:
                                    mm_gres.matmul_gate_add(inp, w, b, gt, x_fp32, cfg, grid, ckc, transpose=tf),
                            )
                            mm_gres_res[k] = {"cfg": list(cfg_base), "us": us}
                    except Exception as exc:
                        mm_gres_res[k] = {"error": repr(exc)[:200], "cfg": list(cfg_base)}
    out["mm_gres"] = mm_gres_res

    # --- 3. Other token ops ---
    node_w = up(torch.ones(D), ttnn.bfloat16)
    rms_norm_us = _time_op(dev, lambda: ttnn.rms_norm(x, weight=node_w, epsilon=1e-5))
    adaln_sep_us = _time_op(
        dev, lambda: rms_adaln.rms_adaln_bcast_sep(
            x, all_ad_g, all_ad_b, 1e-5, row_base=0, row_stride=0, col_off=0, pre_sigmoid=True,
        )
    )
    qkvg = up(torch.randn(batch, n, 4 * D, generator=g) * 0.5, ttnn.bfloat16)
    gq = up(torch.ones(1, D), ttnn.bfloat16)
    gk = up(torch.ones(1, D), ttnn.bfloat16)
    # Mirrors trunk.py's packed qkvg path (packed_chunks=4, gate read in place from qkvg columns 3*kt..).
    qkv = lambda: rope_qkv_fused.qkv_qk_rms_heads_packed(qkvg, gq, gk, NH, 1e-5, packed_chunks=4)
    heads = qkv()
    if heads is None:
        raise RuntimeError("qkv_qk_rms_heads_packed declined at this shape")
    q, k_t, v = heads
    qkv_heads_us = _time_op(dev, qkv)
    bias = up(torch.randn(batch, NH, n, n, generator=g) * 0.1, ttnn.bfloat16)
    attn_kw = dict(n_heads=NH, scale=HD ** -0.5, out_dtype=ttnn.bfloat16)
    attn_res = {}
    for label, kw in [("base", {}), ("stream", {"stream_v2": True}), ("stream_hifi2", {"stream_v2": True, "hifi2": True})]:
        o = attn_fused.pair_bias_attn(q, k_t, v, bias, **attn_kw, **kw)
        if o is None:
            attn_res[label] = {"declined": True}
            continue
        _free(o)
        attn_res[label] = {"us": _time_op(dev, lambda kw=kw: attn_fused.pair_bias_attn(q, k_t, v, bias, **attn_kw, **kw))}
    attn_us = attn_res["base"].get("us")
    attn_out = attn_fused.pair_bias_attn(q, k_t, v, bias, **attn_kw)
    kt = D // 32
    merge = lambda: rope_qkv_fused.merge_heads_gate(
        attn_out, qkvg, gate_sigmoid=True, out_dtype=ttnn.bfloat16, g_row_stride=4 * kt, g_col_off=3 * kt,
    )
    merge_us = _time_op(dev, merge) if merge() is not None else None

    out["other_token_ops_us"] = {
        "rms_adaln_bcast_sep": adaln_sep_us,
        "ttnn_rms_norm": rms_norm_us,
        "qkv_qk_rms_heads_packed": qkv_heads_us,
        "rfd4_attn_pair_bias": attn_us,
        "rfd4_attn_variants": attn_res,
        "merge_heads_gate": merge_us,
    }

    for t in [x, x_fp32, w_ag, xg_ref, h_ref, w_tr_out, w_mha_out, b_mha_out, g_full, g_1row, all_g,
              all_ad_g, all_ad_b, t_tmp, node_w, qkvg, gq, gk, q, k_t, v, bias, attn_out]:
        _free(t)
    gc.collect()
    return out


def run_site_cost(dev, weights: str, n: int = 352, real: int = 336, batch: int = 4, depth: int = 3, reps: int = 2):
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import attn_fused, rope_qkv_fused, swiglu_fused, trunk as TR
    from tt_bio.rfd4 import engine as E, network as N
    from perf.rfd4.e2e.site_cost import Doubler, install

    state, config = N.load_checkpoint(E._resolve_weights(weights))
    cfg = config["nn"]
    state_nn = {k: v.float() for k, v in N._sub(state, "nn.").items()}
    del state

    os.environ.pop("TT_BIO_LEVERS", None)
    trunk = TR.Trunk(
        T.WeightScope(state_nn),
        TR.compute_kernel_config(),
        nlayers=cfg["nlayers"],
        n_heads=cfg["nheads"],
        every_n=cfg["update_pair_repr_every_n"],
        residual_dtype=ttnn.float32,
    )
    g = torch.Generator().manual_seed(0)
    s0 = torch.randn(batch, n, cfg["token_dim"], generator=g)
    z0 = torch.randn(batch, n, n, cfg["pair_repr_dim"], generator=g)
    c0 = [torch.randn(1, 1, cfg["dim_cond"], generator=g).expand(batch, n, -1).contiguous() for _ in range(depth)]
    mask = torch.ones(batch, n)
    mask[:, real:] = 0
    mc = mask[..., None]
    s0 = s0 * mc
    z0 = z0 * (mc[:, :, None] * mc[:, None, :])
    c0 = [c * mc for c in c0]

    def up(t, dt):
        return ttnn.from_torch(t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)

    masks = TR.trunk_masks(mask, dev, residual_dtype=ttnn.float32)
    s = up(s0, ttnn.float32)
    z = up(z0, trunk.pair_dtype(masks))
    packed = trunk.pack_conds_host(c0, mask, dev, padded=(real < n))
    if packed is not None:
        conds, cond_packed = [packed[0]], packed[1]
    else:
        conds, cond_packed = [up(c, ttnn.bfloat16) for c in c0], None

    d = Doubler()
    install(d, TR, T)

    def call(target=None):
        d.target = target
        d.stamp.clear()
        d.calls.clear()
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        so, zo = trunk(s, z, conds, masks, need_pair=False, cond_packed=cond_packed)
        t_disp = time.perf_counter() - t0
        ttnn.synchronize_device(dev)
        ms = 1e3 * (time.perf_counter() - t0)
        ttnn.deallocate(so)
        ttnn.deallocate(zo)
        d.target = None
        return ms, 1e3 * t_disp

    for _ in range(2):
        call()
    walls, disps = zip(*(call() for _ in range(5)))
    calls = dict(d.calls)
    wall = statistics.median(walls)
    disp_med = statistics.median(disps)

    def gain(target):
        call(target)
        diffs = []
        for _ in range(reps):
            base, _ = call()
            dbl, _ = call(target)
            diffs.append(dbl - base)
        return round(statistics.median(diffs), 3), [round(x, 3) for x in diffs]

    sites, failed = {}, {}
    order = ["pair_update", "attn_adaln", "attn", "attn_scale", "transition_adaln", "transition",
             "transition_scale", "token_residual", "bias_read", "bias_mask"]
    for key in order:
        if not calls.get(key):
            continue
        try:
            med, diffs = gain(key)
            sites[key] = {"calls": calls[key], "gain_ms": med, "gains": diffs,
                          "s_per_design": round(med * 0.015, 4)}
        except Exception as exc:
            failed[key] = repr(exc)[:250]
            d.site, d.target, ttnn.deallocate = None, None, d.free

    # Per-token-op unsynced doubling
    op_gains = {}
    orig_rms = ttnn.rms_norm
    orig_min_mm = TR._tok_min_mm_linear
    orig_qkv = rope_qkv_fused.qkv_qk_rms_heads_packed
    orig_attn = attn_fused.pair_bias_attn
    orig_merge = rope_qkv_fused.merge_heads_gate
    orig_swiglu = swiglu_fused.swiglu_fwd_packed

    target_op = [None]
    op_counts = {}

    def _wrap(name, fn):
        def inner(*args, **kwargs):
            op_counts[name] = op_counts.get(name, 0) + 1
            out_r = fn(*args, **kwargs)
            if target_op[0] == name:
                dup = fn(*args, **kwargs)
                _free(dup)
            return out_r
        return inner

    ttnn.rms_norm = _wrap("mha.node_norm", orig_rms)
    rope_qkv_fused.qkv_qk_rms_heads_packed = _wrap("mha.qkv_heads", orig_qkv)
    attn_fused.pair_bias_attn = _wrap("mha.attn", orig_attn)
    rope_qkv_fused.merge_heads_gate = _wrap("mha.merge_heads_gate", orig_merge)
    swiglu_fused.swiglu_fwd_packed = _wrap("tr.swiglu", orig_swiglu)

    def _wrap_mm(mod, x, w, bias=None, dtype=None, **kw):
        in_d, out_d = int(w.shape[0]), int(w.shape[1])
        tag = f"mm.{in_d}x{out_d}"
        op_counts[tag] = op_counts.get(tag, 0) + 1
        r = orig_min_mm(mod, x, w, bias=bias, dtype=dtype, **kw)
        if target_op[0] == tag and r is not None:
            dup = orig_min_mm(mod, x, w, bias=bias, dtype=dtype, **kw)
            ttnn.deallocate(dup)
        return r

    TR._tok_min_mm_linear = _wrap_mm
    op_counts.clear()
    call()
    counts_snap = dict(op_counts)

    for tag in ["mha.node_norm", "mm.768x3072", "mha.qkv_heads", "mha.attn", "mha.merge_heads_gate",
                "mm.768x768", "mm.768x6144", "tr.swiglu", "mm.3072x768"]:
        if not counts_snap.get(tag):
            continue
        target_op[0] = tag
        try:
            call()
            diffs = []
            for _ in range(reps):
                target_op[0] = None
                b_ms, _ = call()
                target_op[0] = tag
                d_ms, _ = call()
                diffs.append(d_ms - b_ms)
            med = statistics.median(diffs)
            op_gains[tag] = {"calls": counts_snap[tag], "gain_ms": round(med, 3),
                             "s_per_design": round(med * 0.015, 4)}
        except Exception as exc:
            op_gains[tag] = {"error": repr(exc)[:200]}
    target_op[0] = None

    ttnn.rms_norm = orig_rms
    TR._tok_min_mm_linear = orig_min_mm
    rope_qkv_fused.qkv_qk_rms_heads_packed = orig_qkv
    attn_fused.pair_bias_attn = orig_attn
    rope_qkv_fused.merge_heads_gate = orig_merge
    swiglu_fused.swiglu_fwd_packed = orig_swiglu

    pair_ms = sites.get("pair_update", {}).get("gain_ms", 0.0)
    return {
        "levers": sorted(trunk._levers),
        "cond_packed": list(cond_packed) if cond_packed else None,
        "wall_ms": round(wall, 3),
        "walls": [round(x, 3) for x in walls],
        "dispatch_ms": round(disp_med, 3),
        "pair_ms": pair_ms,
        "outside_pair_ms": round(wall - pair_ms, 3),
        "outside_pair_s_per_design": round((wall - pair_ms) * 0.015, 4),
        "sites": sites,
        "op_gains": op_gains,
        "failed": failed,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default="nvidia/RFD4-Proteina")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    from tt_bio import tenstorrent as T
    dev = T.get_device(trace="rfd4")
    out = Path(args.out)
    res = {}
    # site_cost first: it decides the row. Each section is isolated and saved as it finishes, so one
    # harness defect costs one section, not the booking.
    sections = [
        ("site_cost_336_b4", lambda: run_site_cost(dev, args.weights)),
        ("micro_336_b4", lambda: run_micro(dev, batch=4, n=352, real=336)),
        ("micro_336_b1", lambda: run_micro(dev, batch=1, n=352, real=336)),
    ]
    try:
        for i, (name, fn) in enumerate(sections, 1):
            print(f"[{i}/{len(sections)}] {name}...", flush=True)
            try:
                res[name] = fn()
            except Exception as exc:
                import traceback
                traceback.print_exc()
                res[name] = {"error": repr(exc)[:400]}
            print(json.dumps(res[name], indent=2), flush=True)
            out.write_text(json.dumps(res, indent=2) + "\n")
            gc.collect()
    finally:
        T.cleanup()


if __name__ == "__main__":
    main()
