#!/usr/bin/env python3
"""Wormhole RFD4 token-track micro-sweep (rfn-wh-token G3, cell c9_micro).

Measures on one Wormhole chip (warm, synced, instrument-off) at BOTH
  - 336 in 352 b4 (B=4, N=352, M=1408)
  - 128 b8        (B=8, N=128, M=1024):

Part A: All 6 token linear shapes x all matmul paths (stock 3D core_grid, stock 3D auto,
        stock 2D reshape, minimal_matmul sweep, pipelined 2D multicast kb=2/4/8, 1D multicast,
        fp32_acc=False, LoFi, L1 output) with float64 rel_l2 vs PyTorch fp64 ref.
Part B: Standalone token kernels:
        - rfd4_attn: unmasked vs HAS_MASK=1 (4D DRAM) vs HAS_MASK=2 (zero-DRAM 1-tile tail)
          with exact real-token parity check against unmasked(bias + mask_scaled)
        - bias_read: dit_pair_bias.rms_pair_bias vs trunk_bias_fused.group_biases
        - rms_adaln: unfused vs rms_adaln (unpacked) vs rms_adaln_packed (with packed linear)
          with exact parity check against fp64 ref and against unpacked rms_adaln.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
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


def _sync(dev):
    ttnn.synchronize_device(dev)


def _time_op(dev, fn, warmup: int = 5, iters: int = 15):
    """Run fn() returning a tensor (or tuple of tensors), deallocate each, return median us."""
    for _ in range(warmup):
        out = fn()
        _free(out)
    _sync(dev)
    us = []
    for _ in range(iters):
        t0 = time.perf_counter()
        out = fn()
        _sync(dev)
        us.append((time.perf_counter() - t0) * 1e6)
        _free(out)
    return round(statistics.median(us), 2), round(min(us), 2)


def _free(obj):
    if obj is None:
        return
    if isinstance(obj, (list, tuple)):
        for x in obj:
            _free(x)
        return
    if hasattr(obj, "is_allocated") and obj.is_allocated():
        ttnn.deallocate(obj)


def _err(tt_out, ref_f64: torch.Tensor, *, slice_real: int | None = None) -> dict:
    got = ttnn.to_torch(tt_out).double()
    ref = ref_f64
    if slice_real is not None:
        got = got[:, :slice_real]
        ref = ref[:, :slice_real]
    diff = got - ref
    denom = float(ref.norm())
    return {
        "max_abs": round(float(diff.abs().max()), 6),
        "rel_l2": round(float(diff.norm() / denom) if denom > 0 else float(diff.norm()), 6),
    }


def _ckc(fid: str, fp32_acc: bool):
    fmap = {
        "hifi4": ttnn.MathFidelity.HiFi4,
        "hifi2": ttnn.MathFidelity.HiFi2,
        "lofi": ttnn.MathFidelity.LoFi,
    }
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fmap[fid],
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
        packer_l1_acc=True,
    )


def _subblock(pm: int, pn: int, cap: int) -> tuple[int, int]:
    best = (1, 1)
    for sh in range(1, min(pm, cap) + 1):
        if pm % sh:
            continue
        for sw in range(1, min(pn, cap // sh) + 1):
            if pn % sw:
                continue
            if sh * sw > best[0] * best[1]:
                best = (sh, sw)
    return best


def _sweep_linear(dev, B: int, N: int, K: int, Out: int, *, w_dtype_name: str, fid: str,
                  with_bias: bool, act: str | None = None, grid_xy: tuple[int, int]):
    gx, gy = grid_xy
    M = B * N
    mt, kt, nt = M // 32, K // 32, Out // 32
    g = torch.Generator().manual_seed(42 + K + Out)
    x_h = torch.randn(B, N, K, generator=g, dtype=torch.bfloat16)
    w_h = torch.randn(K, Out, generator=g, dtype=torch.bfloat16) * (1.0 / math.sqrt(K))
    b_h = torch.randn(Out, generator=g, dtype=torch.bfloat16) * 0.1 if with_bias else None

    ref = x_h.double() @ w_h.double()
    if b_h is not None:
        ref = ref + b_h.double()
    if act == "sigmoid":
        ref = torch.sigmoid(ref)

    w_dt = ttnn.bfloat8_b if w_dtype_name == "bfp8" else ttnn.bfloat16
    x3d = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    x2d = ttnn.reshape(x3d, (M, K))
    x1m = ttnn.reshape(x3d, (1, M, K))
    w_t = ttnn.from_torch(w_h, dtype=w_dt, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_t = (ttnn.from_torch(b_h.reshape(1, Out), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
           if b_h is not None else None)
    b_1d = (ttnn.from_torch(b_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            if b_h is not None else None)

    core_grid = ttnn.CoreGrid(y=gy, x=gx)
    core_coord = ttnn.CoreCoord(gx, gy)
    ckc_f32 = _ckc(fid, True)
    ckc_f16 = _ckc(fid, False)

    res = {}

    def run_cand(name, fn):
        try:
            out = fn()
            _sync(dev)
            out3 = out if len(out.shape) == 3 else ttnn.reshape(out, (B, N, Out))
            e = _err(out3, ref)
            if out3 is not out:
                _free(out3)
            _free(out)
            med, mn = _time_op(dev, fn, warmup=4, iters=12)
            res[name] = {"med_us": med, "min_us": mn, **e}
        except Exception as exc:  # noqa: BLE001
            res[name] = {"err": f"{type(exc).__name__}: {str(exc).splitlines()[0][:120]}"}

    kw_base = {"dtype": ttnn.bfloat16, "compute_kernel_config": ckc_f32}
    if b_1d is not None:
        kw_base["bias"] = b_1d
    if act is not None:
        kw_base["activation"] = act

    # 1. Stock baselines (3D vs 2D, core_grid vs auto)
    run_cand("stock_3d_grid", lambda: ttnn.linear(x3d, w_t, core_grid=core_grid, **kw_base))
    run_cand("stock_3d_auto", lambda: ttnn.linear(x3d, w_t, **kw_base))
    run_cand("stock_2d_grid", lambda: ttnn.linear(x1m, w_t, core_grid=core_grid, **kw_base))
    run_cand("stock_2d_auto", lambda: ttnn.linear(x1m, w_t, **kw_base))
    run_cand("stock_2d_grid_f16acc", lambda: ttnn.linear(
        x1m, w_t, core_grid=core_grid,
        **{**kw_base, "compute_kernel_config": ckc_f16},
    ))

    # 2. minimal_matmul sweep (no activation, or with post-sigmoid if act == "sigmoid")
    min_cfgs = [
        (4, 4, 4, 2, 2),
        (4, 8, 4, 2, 2),
        (4, 4, 6, 2, 2),
        (4, 4, 8, 2, 2),
        (4, 8, 6, 2, 2),
        (4, 8, 8, 2, 2),
        (8, 4, 4, 2, 2),
        (4, 4, 4, 1, 4),
        (4, 4, 8, 4, 1),
        (2, 4, 4, 2, 2),
    ]
    for mb, kb, nb, sh, sw in min_cfgs:
        if kb > kt:
            continue
        mcfg = ttnn.MinimalMatmulConfig(
            M_block_size=mb, K_block_size=kb, N_block_size=nb,
            subblock_h=sh, subblock_w=sw, compute_with_storage_grid_size=core_coord,
        )
        for tag, ccfg in (("f32", ckc_f32), ("f16", ckc_f16)):
            def _make_min(mc=mcfg, cc=ccfg):
                def _fn():
                    kw = {"config": mc, "compute_kernel_config": cc, "dtype": ttnn.bfloat16}
                    if b_t is not None:
                        kw["bias_tensor"] = b_t
                    y = ttnn.experimental.minimal_matmul(x2d, w_t, **kw)
                    if act == "sigmoid":
                        y2 = ttnn.sigmoid(y)
                        ttnn.deallocate(y)
                        return y2
                    return y
                return _fn
            run_cand(f"min_{mb}_{kb}_{nb}_{sh}x{sw}_{tag}", _make_min())

    # 3. Pipelined 2D multicast sweep (kb in 2, 4, 8; transpose_mcast False/True; f32/f16 acc)
    for tm in (False, True):
        r_dim, c_dim = (gx, gy) if tm else (gy, gx)
        pm = math.ceil(mt / r_dim)
        pn = math.ceil(nt / c_dim)
        for tag, ccfg, cap in (("f32", ckc_f32, 4), ("f16", ckc_f16, 8)):
            sh, sw = _subblock(pm, pn, cap)
            for kb in (2, 4, 8):
                if kt % kb != 0:
                    continue
                pc = ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
                    compute_with_storage_grid_size=core_coord,
                    in0_block_w=kb,
                    out_subblock_h=sh,
                    out_subblock_w=sw,
                    out_block_h=pm,
                    out_block_w=pn,
                    per_core_M=pm,
                    per_core_N=pn,
                    transpose_mcast=tm,
                    fused_activation=None,
                    fuse_batch=True,
                )
                def _make_2d(p=pc, cc=ccfg):
                    def _fn():
                        kw = {"program_config": p, "dtype": ttnn.bfloat16, "compute_kernel_config": cc}
                        if b_1d is not None:
                            kw["bias"] = b_1d
                        if act is not None:
                            kw["activation"] = act
                        return ttnn.linear(x1m, w_t, **kw)
                    return _fn
                run_cand(f"mm2d_tm{int(tm)}_kb{kb}_{sh}x{sw}_{tag}", _make_2d())

    # 4. 1D multicast sweep (mcast_in0=True: split N across all cores; mcast_in0=False: split M)
    ncores = gx * gy
    for mcast_in0 in (True, False):
        if mcast_in0:
            pn = math.ceil(nt / ncores)
            pm = mt
        else:
            pm = math.ceil(mt / ncores)
            pn = nt
        sh, sw = _subblock(pm, pn, 4)
        for kb in (2, 4):
            if kt % kb != 0:
                continue
            pc = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
                compute_with_storage_grid_size=core_coord,
                in0_block_w=kb,
                out_subblock_h=sh,
                out_subblock_w=sw,
                out_block_h=pm,
                out_block_w=pn,
                per_core_M=pm,
                per_core_N=pn,
                fuse_batch=True,
                fused_activation=None,
                mcast_in0=mcast_in0,
            )
            def _make_1d(p=pc):
                def _fn():
                    kw = {"program_config": p, "dtype": ttnn.bfloat16, "compute_kernel_config": ckc_f32}
                    if b_1d is not None:
                        kw["bias"] = b_1d
                    if act is not None:
                        kw["activation"] = act
                    return ttnn.linear(x1m, w_t, **kw)
                return _fn
            run_cand(f"mm1d_in0{int(mcast_in0)}_kb{kb}", _make_1d())

    # 5. L1 output check on stock_2d_grid
    run_cand("stock_2d_grid_l1out", lambda: ttnn.linear(
        x1m, w_t, core_grid=core_grid, memory_config=ttnn.L1_MEMORY_CONFIG, **kw_base,
    ))

    _free((x3d, x2d, x1m, w_t, b_t, b_1d))

    # Summarize top 5 fastest valid configs + baseline
    valid = [(k, v) for k, v in res.items() if "med_us" in v]
    valid.sort(key=lambda kv: kv[1]["med_us"])
    base_us = res.get("stock_3d_grid", {}).get("med_us")
    return {
        "shape": [B, N, K, Out],
        "w_dtype": w_dtype_name,
        "fid": fid,
        "bias": with_bias,
        "act": act,
        "base_3d_us": base_us,
        "best_name": valid[0][0] if valid else None,
        "best_us": valid[0][1]["med_us"] if valid else None,
        "speedup": round(base_us / valid[0][1]["med_us"], 3) if (base_us and valid) else None,
        "top8": {k: v for k, v in valid[:8]},
        "all": res,
    }


def _bench_non_linear(dev, grid_xy):
    from tt_bio.rfd4 import attn_fused as AF
    from tt_bio.rfd4 import rope_qkv_fused as RQ
    from tt_bio.rfd4 import swiglu_fused as SG
    from tt_bio.rfd4 import gate_res_fused as GR
    from tt_bio import rms_adaln as RA
    from tt_bio import dit_pair_bias as DPB
    from tt_bio.rfd4 import trunk_bias_fused as TBF

    out = {}
    g = torch.Generator().manual_seed(7)

    # 1. rfd4_attn at 336 in 352 b4 (H=12, D=64) AND 128 b8
    H, D = 12, 64
    scale = D ** -0.5
    for tag, B, N, real in (("336b4", 4, 352, 336), ("128b8", 8, 128, 128)):
        qh = torch.randn(B, N, H * D, generator=g, dtype=torch.bfloat16)
        kh = torch.randn(B, N, H * D, generator=g, dtype=torch.bfloat16)
        vh = torch.randn(B, N, H * D, generator=g, dtype=torch.bfloat16)
        bh = torch.randn(B, H, N, N, generator=g, dtype=torch.bfloat16) * 0.5
        q = ttnn.from_torch(qh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        k = ttnn.from_torch(kh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v = ttnn.from_torch(vh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b = ttnn.from_torch(bh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if real < N:
            m1d = torch.zeros(B, N, dtype=torch.float32)
            m1d[:, :real] = 1.0
            mpair = (m1d[:, :, None] * m1d[:, None, :]).bool()
            am_h = torch.where(mpair, 0.0, -1e4)[:, None].to(torch.bfloat16)
            am_scaled_h = (am_h.float() * (D ** 0.5)).to(torch.bfloat16)
            bh_masked = (bh.float() + am_scaled_h.float()).to(torch.bfloat16)
            bm = ttnn.from_torch(bh_masked, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            am = ttnn.from_torch(am_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ref_t = AF.pair_bias_attn_fwd(q, k, v, bm, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=None)
            _sync(dev)
            ref_h = ttnn.to_torch(ref_t).double()
            _free(ref_t)
            o_m1 = AF.pair_bias_attn_fwd(q, k, v, b, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=am)
            o_m2 = AF.pair_bias_attn_fwd(q, k, v, b, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=real % 32)
            _sync(dev)
            err_m1 = _err(o_m1, ref_h, slice_real=real)
            err_m2 = _err(o_m2, ref_h, slice_real=real)
            _free((o_m1, o_m2))
            u0, _ = _time_op(dev, lambda: AF.pair_bias_attn_fwd(q, k, v, bm, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=None))
            u1, _ = _time_op(dev, lambda: AF.pair_bias_attn_fwd(q, k, v, b, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=am))
            u2, _ = _time_op(dev, lambda: AF.pair_bias_attn_fwd(q, k, v, b, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=real % 32))
            out[f"rfd4_attn_{tag}"] = {
                "unmasked_blk4_us": u0, "unmasked_42_ms": round(u0 * 42 / 1000, 3),
                "mask_4d_us": u1, "mask_4d_42_ms": round(u1 * 42 / 1000, 3), "mask_4d_err_real": err_m1,
                "mask_tail_us": u2, "mask_tail_42_ms": round(u2 * 42 / 1000, 3), "mask_tail_err_real": err_m2,
            }
            _free((bm, am))
        else:
            u0, _ = _time_op(dev, lambda: AF.pair_bias_attn_fwd(q, k, v, b, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16, attn_mask=None))
            out[f"rfd4_attn_{tag}"] = {
                "unmasked_blk4_us": u0, "unmasked_42_ms": round(u0 * 42 / 1000, 3),
            }
        _free((q, k, v, b))

    # 2. bias_read at 336 in 352 b4: dit_pair_bias.rms_pair_bias vs trunk_bias_fused.group_biases
    B, N, real = 4, 352, 336
    m1d = torch.zeros(B, N, dtype=torch.float32)
    m1d[:, :real] = 1.0
    mpair = (m1d[:, :, None] * m1d[:, None, :]).bool()
    am_h = torch.where(mpair, 0.0, -1e4)[:, None].to(torch.bfloat16)
    am_scaled_h = (am_h.float() * (D ** 0.5)).to(torch.bfloat16)
    zb_h = torch.randn(B, N, N, 128, generator=g, dtype=torch.bfloat16)
    wt0 = torch.randn(128, H, generator=g, dtype=torch.bfloat16) * 0.1
    wt1 = torch.randn(128, H, generator=g, dtype=torch.bfloat16) * 0.1
    zb = ttnn.from_torch(zb_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w_dpb = DPB.rms_weight([wt0, wt1], dev)
    w_tbf = ttnn.from_torch(torch.cat([wt0, wt1], dim=1).contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ms_t = ttnn.from_torch(am_scaled_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    br = {}
    try:
        u_dpb, _ = _time_op(dev, lambda: DPB.rms_pair_bias(zb, w_dpb, 1e-5, H, n_out=2, fidelity=ttnn.MathFidelity.HiFi4), warmup=3, iters=10)
        br["dit_pair_bias_us"] = u_dpb
        br["dit_pair_bias_3_ms"] = round(u_dpb * 3 / 1000, 3)
    except Exception as exc:  # noqa: BLE001
        br["dit_pair_bias_err"] = str(exc)[:120]
    try:
        u_tbf_m, _ = _time_op(dev, lambda: TBF.group_biases(zb, w_tbf, H, 2, 1e-5, mask_scaled=ms_t, fidelity=ttnn.MathFidelity.HiFi4), warmup=3, iters=10)
        br["tbf_masked_us"] = u_tbf_m
        br["tbf_masked_3_ms"] = round(u_tbf_m * 3 / 1000, 3)
    except Exception as exc:  # noqa: BLE001
        br["tbf_masked_err"] = str(exc)[:120]
    try:
        u_tbf_u, _ = _time_op(dev, lambda: TBF.group_biases(zb, w_tbf, H, 2, 1e-5, mask_scaled=None, fidelity=ttnn.MathFidelity.HiFi4), warmup=3, iters=10)
        br["tbf_unmasked_us"] = u_tbf_u
        br["tbf_unmasked_3_ms"] = round(u_tbf_u * 3 / 1000, 3)
    except Exception as exc:  # noqa: BLE001
        br["tbf_unmasked_err"] = str(exc)[:120]
    out["bias_read_336b4"] = br
    _free((zb, w_dpb, w_tbf, ms_t))

    # 3. Remaining non-linear token ops at 336 b4 AND 128 b8
    for tag, (bb, nn_) in (("336b4", (4, 352)), ("128b8", (8, 128))):
        xh = torch.randn(bb, nn_, 768, generator=g, dtype=torch.bfloat16)
        gh = torch.randn(bb, nn_, 768, generator=g, dtype=torch.bfloat16)
        bh2 = torch.randn(bb, nn_, 768, generator=g, dtype=torch.bfloat16)
        gbh = torch.cat([gh, bh2], dim=-1).contiguous()
        xf = xh.double()
        rms_ref = xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5)
        ref = rms_ref * torch.sigmoid(gh.double()) + bh2.double()

        xt = ttnn.from_torch(xh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gt = ttnn.from_torch(gh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bt = ttnn.from_torch(bh2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        gbt = ttnn.from_torch(gbh, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        o_unp = RA.rms_adaln(xt, gt, bt, 1e-5)
        o_pk = RA.rms_adaln_packed(xt, gbt, 1e-5)
        _sync(dev)
        o_unp_h = ttnn.to_torch(o_unp)
        o_pk_h = ttnn.to_torch(o_pk)
        bit_exact_vs_unpacked = bool(torch.equal(o_unp_h, o_pk_h))
        e_unp = _err(o_unp, ref)
        e_pk = _err(o_pk, ref)
        _free((o_unp, o_pk))

        u_unp, _ = _time_op(dev, lambda: RA.rms_adaln(xt, gt, bt, 1e-5))
        u_pk, _ = _time_op(dev, lambda: RA.rms_adaln_packed(xt, gbt, 1e-5))
        out[f"rms_adaln_{tag}"] = {
            "unpacked_us": u_unp, "unpacked_84_ms": round(u_unp * 84 / 1000, 3), "err_unp": e_unp,
            "packed_us": u_pk, "packed_84_ms": round(u_pk * 84 / 1000, 3), "err_pk": e_pk,
            "bit_exact_vs_unpacked": bit_exact_vs_unpacked,
        }

        # node_norm (rms_norm), gate_res, swiglu_packed, qkv_qk_rms_heads_packed, merge_heads_gate
        nw = ttnn.from_torch(torch.ones(768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ckc4 = _ckc("hifi4", True)
        u_rn, _ = _time_op(dev, lambda: ttnn.rms_norm(xt, weight=nw, epsilon=1e-5, compute_kernel_config=ckc4))
        u_gr, _ = _time_op(dev, lambda: GR.gate_res_fwd(xt, gt, bt, use_sigmoid=True))

        qkv_t = ttnn.from_torch(torch.randn(bb, nn_, 2304, generator=g, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        qnw = ttnn.from_torch(torch.ones(768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        knw = ttnn.from_torch(torch.ones(768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        u_qkv, _ = _time_op(dev, lambda: RQ.qkv_qk_rms_heads_packed(qkv_t, qnw, knw, H, 1e-5))
        oh_t = ttnn.from_torch(torch.randn(bb, H, nn_, D, generator=g, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        u_mhg, _ = _time_op(dev, lambda: RQ.merge_heads_gate(oh_t, gt, gate_sigmoid=True, out_dtype=ttnn.bfloat16))
        xg_t = ttnn.from_torch(torch.randn(bb, nn_, 4096, generator=g, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        u_sg, _ = _time_op(dev, lambda: SG.swiglu_packed(xg_t))

        out[f"other_nl_{tag}"] = {
            "rms_norm_us": u_rn, "rms_norm_42_ms": round(u_rn * 42 / 1000, 3),
            "gate_res_us": u_gr, "gate_res_84_ms": round(u_gr * 84 / 1000, 3),
            "qkv_heads_pk_us": u_qkv, "qkv_heads_pk_42_ms": round(u_qkv * 42 / 1000, 3),
            "merge_heads_gate_us": u_mhg, "merge_heads_gate_42_ms": round(u_mhg * 42 / 1000, 3),
            "swiglu_pk_us": u_sg, "swiglu_pk_42_ms": round(u_sg * 42 / 1000, 3),
        }
        _free((xt, gt, bt, gbt, nw, qkv_t, qnw, knw, oh_t, xg_t))

    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    dev = ttnn.open_device(device_id=0)
    try:
        gs = dev.compute_with_storage_grid_size()
        grid_xy = (int(gs.x), int(gs.y))
        print(f"WH device open: grid={grid_xy}", flush=True)

        result = {"grid": list(grid_xy), "non_linear": {}, "linears": {}}
        result["non_linear"] = _bench_non_linear(dev, grid_xy)
        print("Non-linear done:", json.dumps(result["non_linear"], indent=2), flush=True)

        shapes = [
            # (tag, K, Out, w_dtype, fid, bias, act, calls_per_trunk)
            ("scale_bf16", 256, 768, "bf16", "hifi4", True, None, 84),
            ("adaln_pk_bf16", 256, 1536, "bf16", "hifi4", True, None, 84),
            ("adaln_pk_bfp8", 256, 1536, "bfp8", "hifi2", True, None, 84),
            ("adaln_pk_lofi", 256, 1536, "bfp8", "lofi", True, None, 84),
            ("attn_768_bfp8", 768, 768, "bfp8", "hifi2", True, None, 84),
            ("attn_768_lofi", 768, 768, "bfp8", "lofi", True, None, 84),
            ("qkv_2304_bfp8", 768, 2304, "bfp8", "hifi2", True, None, 42),
            ("qkv_2304_lofi", 768, 2304, "bfp8", "lofi", True, None, 42),
            ("qkvg_3072_bfp8", 768, 3072, "bfp8", "hifi2", True, None, 42),
            ("qkvg_3072_lofi", 768, 3072, "bfp8", "lofi", True, None, 42),
            ("trans_up_bfp8", 768, 4096, "bfp8", "hifi2", False, None, 42),
            ("trans_up_lofi", 768, 4096, "bfp8", "lofi", False, None, 42),
            ("trans_dn_bfp8", 2048, 768, "bfp8", "hifi2", False, None, 42),
            ("trans_dn_lofi", 2048, 768, "bfp8", "lofi", False, None, 42),
        ]

        for stag, (B, N) in (("336b4", (4, 352)), ("128b8", (8, 128))):
            result["linears"][stag] = {}
            for name, K, Out, wdt, fid, wb, act, ncalls in shapes:
                r = _sweep_linear(dev, B, N, K, Out, w_dtype_name=wdt, fid=fid,
                                  with_bias=wb, act=act, grid_xy=grid_xy)
                r["calls_per_trunk"] = ncalls
                if r["base_3d_us"] and r["best_us"]:
                    r["base_ms_trunk"] = round(r["base_3d_us"] * ncalls / 1000.0, 3)
                    r["best_ms_trunk"] = round(r["best_us"] * ncalls / 1000.0, 3)
                    r["saved_ms_trunk"] = round((r["base_3d_us"] - r["best_us"]) * ncalls / 1000.0, 3)
                result["linears"][stag][name] = r
                print(
                    f"[{stag}] {name:16s} base={r['base_3d_us']}us -> best={r['best_name']} "
                    f"{r['best_us']}us ({r['speedup']}x, save {r.get('saved_ms_trunk')} ms/trunk)",
                    flush=True,
                )
            gc.collect()

        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(result, indent=1))
        print(f"Wrote {args.out}", flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
