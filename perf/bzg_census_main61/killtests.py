#!/usr/bin/env python3
"""Step 2 kill-tests for top unowned trunk ops on main PR #61+.

Modes (run in parallel across chips 16-19):
  opm        OuterProductMean (n_msa=1 padded to 32, S=512, C_m=64, C=D=32, c_z=128):
             materialised vs x[:n_msa] + _small_depth + residual=z + fp64 accuracy + poison test
             + breakdown of A = a @ W and b @ A for custom fused kernel sizing.
  zeros_bias (a) TrunkModule cycle-0 ttnn.zeros + TrunkRecycle(0) vs 1D constant broadcast add
             (bit-exactness + ms/fold saved).
             (b) TriangleAttention._attend_pair skip triangle_bias bf16->bfp8 typecast into
             triatt_sdpa_tail (interleaved A/B over 544 calls + fp64 error).
  s_trans    Transition(s) (swiglu_l1 + _s_residual, [1, 512, 384] -> 1536 -> 384, 256 calls/fold):
             unsynced-inner wall of 256 calls, [fc1|fc2] fused wide linear, and residual breakdown.
  gmv        Real unsynced wall cost of 3,808 calls to ttnn.get_memory_view(dev, L1).
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

import torch
torch.set_grad_enabled(False)
import ttnn
from clocksample import during
import tt_bio.tenstorrent as T


def _sync(dev):
    ttnn.synchronize_device(dev)


def _interleaved(dev, fn_a, fn_b, pairs=6, reps=4, warmup=2):
    for _ in range(warmup):
        fn_a()
        fn_b()
    _sync(dev)
    ta, tb = [], []
    with during(period=0.25) as clk:
        for p in range(pairs):
            order = (0, 1) if p % 2 == 0 else (1, 0)
            res = [0.0, 0.0]
            for idx in order:
                fn = fn_a if idx == 0 else fn_b
                _sync(dev)
                t0 = time.perf_counter()
                for _ in range(reps):
                    fn()
                _sync(dev)
                res[idx] = (time.perf_counter() - t0) / reps
            ta.append(res[0])
            tb.append(res[1])
    return dict(
        a_ms=round(1e3 * statistics.median(ta), 4),
        b_ms=round(1e3 * statistics.median(tb), 4),
        delta_ms=round(1e3 * statistics.median([b - a for a, b in zip(ta, tb)]), 4),
        a_all=[round(1e3 * x, 4) for x in ta],
        b_all=[round(1e3 * x, 4) for x in tb],
        clock=clk.line(),
        aiclk=clk.summary(),
    )


def _ckc(dev):
    base = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    return T.trunk_compute_kernel_config(base)


def _rel_f64(x: torch.Tensor, ref64: torch.Tensor) -> float:
    x64 = x.double()
    return float((x64 - ref64).pow(2).sum().sqrt() / ref64.pow(2).sum().sqrt().clamp_min(1e-12))


def mode_opm(dev, out_path: Path):
    torch.manual_seed(42)
    S_pad, n_msa, I, C_m, C, c_z = 32, 1, 512, 64, 32, 128
    # Realistic trunk magnitudes
    sd = {
        "norm.weight": torch.randn(C_m) * 0.2 + 1.0,
        "norm.bias": torch.randn(C_m) * 0.1,
        "proj_a.weight": torch.randn(C, C_m) * (C_m ** -0.5),
        "proj_b.weight": torch.randn(C, C_m) * (C_m ** -0.5),
        "proj_o.weight": torch.randn(c_z, C * C) * ((C * C) ** -0.5),
        "proj_o.bias": torch.randn(c_z) * 0.05,
    }
    ckc = _ckc(dev)
    opm = T.OuterProductMean(sd, ckc, scale_bias=False)

    # Inputs: m [1, 32, 512, 64] where row 0 is real and rows 1..31 are garbage/poison
    m_t = torch.randn(1, S_pad, I, C_m, dtype=torch.bfloat16)
    m_poison = m_t.clone()
    m_poison[:, n_msa:, :, :] = 7.5
    z_t = torch.randn(1, I, I, c_z, dtype=torch.bfloat16) * 0.5
    mask_t = torch.zeros(S_pad, 1, 1, dtype=torch.bfloat16)
    mask_t[:n_msa] = 1.0

    # Float64 exact reference on the exact bf16 inputs
    m64 = m_t[0, :n_msa].double()
    mu = m64.mean(-1, keepdim=True)
    var = (m64 - mu).pow(2).mean(-1, keepdim=True)
    mn = (m64 - mu) * torch.rsqrt(var + 1e-5) * sd["norm.weight"].bfloat16().double() + sd["norm.bias"].bfloat16().double()
    a64 = mn @ sd["proj_a.weight"].bfloat16().double().t()  # [1, I, 32]
    b64 = mn @ sd["proj_b.weight"].bfloat16().double().t()  # [1, I, 32]
    o64 = torch.einsum("sic,sjd->ijcd", a64, b64).reshape(I, I, C * C) / n_msa
    ref_opm64 = (o64 @ sd["proj_o.weight"].bfloat16().double().t() + sd["proj_o.bias"].bfloat16().double()).unsqueeze(0)
    ref_z64 = z_t.double() + ref_opm64

    up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    m_tt, mp_tt, z_tt, mask_tt = up(m_t), up(m_poison), up(z_t), up(mask_t)

    # 1. Materialised baseline (as MSALayer runs today: opm + add_)
    def run_base():
        z_cur = ttnn.clone(z_tt)
        upd = opm(m_tt, mask_tt, n_msa)
        out = ttnn.add_(z_cur, upd)
        ttnn.deallocate(upd)
        return out

    # 2. Slice m[:, :n_msa] -> hits existing _small_depth + residual=z
    def run_small(m_in=m_tt, use_resid=False):
        z_cur = ttnn.clone(z_tt)
        m_sl = m_in[:, :n_msa, :, :]
        if use_resid:
            out = opm(m_sl, None, n_msa, residual=z_cur)
        else:
            upd = opm(m_sl, None, n_msa)
            out = ttnn.add_(z_cur, upd)
            ttnn.deallocate(upd)
        ttnn.deallocate(m_sl)
        return out

    # Accuracy & poison checks
    o_base = run_base()
    t_base = ttnn.to_torch(o_base)
    ttnn.deallocate(o_base)

    o_sm = run_small(m_tt, False)
    t_sm = ttnn.to_torch(o_sm)
    ttnn.deallocate(o_sm)

    o_smp = run_small(mp_tt, False)
    t_smp = ttnn.to_torch(o_smp)
    ttnn.deallocate(o_smp)

    o_smr = run_small(m_tt, True)
    t_smr = ttnn.to_torch(o_smr)
    ttnn.deallocate(o_smr)

    # Check component breakdown of _small_depth for custom kernel sizing
    m_sl = ttnn.reshape(m_tt[:, :n_msa, :, :], (n_msa, I, C_m))
    # project_ab on 1 row
    def step_proj():
        mc = ttnn.layer_norm(m_sl, weight=opm.norm_weight, bias=opm.norm_bias, epsilon=1e-5, compute_kernel_config=ckc)
        a = ttnn.linear(mc, opm.a_weight, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
        b = ttnn.linear(mc, opm.b_weight, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
        ttnn.deallocate(mc)
        return a, b

    a1, b1 = step_proj()
    w_fold = opm._proj_o_folded(C, C)

    def step_A():
        a_s = ttnn.reshape(a1, (I, C))
        A = ttnn.matmul(a_s, w_fold, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
        ttnn.deallocate(A)

    def step_A_full():
        a_s = ttnn.reshape(a1, (I, C))
        A = ttnn.matmul(a_s, w_fold, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
        A = ttnn.to_layout(A, ttnn.ROW_MAJOR_LAYOUT)
        A = ttnn.reshape(A, (I, C, c_z))
        A = ttnn.to_layout(A, ttnn.TILE_LAYOUT)
        return A

    A_t = step_A_full()
    b_s = ttnn.reshape(b1, (1, I, C))

    def step_bmm():
        b_exp = ttnn.repeat(b_s, (I, 1, 1))
        part = ttnn.reshape(T.batched_matmul(
            ttnn.reshape(b_exp, (1, I, I, C)), ttnn.reshape(A_t, (1, I, C, c_z)), ckc), (I, I, c_z))
        ttnn.deallocate(b_exp)
        ttnn.deallocate(part)

    def _time_one(fn, reps=8):
        for _ in range(2):
            r = fn()
            if isinstance(r, tuple):
                for t in r:
                    ttnn.deallocate(t)
            elif r is not None:
                ttnn.deallocate(r)
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            r = fn()
            if isinstance(r, tuple):
                for t in r:
                    ttnn.deallocate(t)
            elif r is not None:
                ttnn.deallocate(r)
        _sync(dev)
        return round(1e3 * (time.perf_counter() - t0) / reps, 4)

    # Interleaved A/B: baseline vs small_depth (no clone overhead inside A/B)
    def ab_base():
        upd = opm(m_tt, mask_tt, n_msa)
        out = ttnn.add(z_tt, upd)
        ttnn.deallocate(upd)
        ttnn.deallocate(out)

    def ab_small():
        m_s = m_tt[:, :n_msa, :, :]
        upd = opm(m_s, None, n_msa)
        out = ttnn.add_(upd, z_tt)
        ttnn.deallocate(out)
        ttnn.deallocate(m_s)

    ab = _interleaved(dev, ab_base, ab_small, pairs=6, reps=4, warmup=2)

    # Also test n_msa = 2, 4, 8 timings
    depth_ms = {}
    for nm in (1, 2, 4, 8):
        ms_t = up(m_t[:, :nm, :, :].contiguous())
        def _f(t=ms_t, n=nm):
            upd = opm(t, None, n)
            out = ttnn.add_(upd, z_tt)
            ttnn.deallocate(out)
        depth_ms[str(nm)] = _time_one(_f, reps=4)
        ttnn.deallocate(ms_t)

    res = dict(
        mode="opm",
        rel_f64_base=round(_rel_f64(t_base, ref_z64), 6),
        rel_f64_small=round(_rel_f64(t_sm, ref_z64), 6),
        rel_f64_small_resid=round(_rel_f64(t_smr, ref_z64), 6),
        maxdiff_base_vs_small=round(float((t_base.float() - t_sm.float()).abs().max()), 6),
        poison_bit_exact=bool(torch.equal(t_sm, t_smp)),
        ab_base_vs_small=ab,
        projected_16_calls_ms=dict(
            base=round(16 * ab["a_ms"], 2),
            small=round(16 * ab["b_ms"], 2),
            delta=round(16 * ab["delta_ms"], 2),
        ),
        breakdown_ms=dict(
            proj_ab_1row=_time_one(step_proj, reps=10),
            A_matmul=_time_one(step_A, reps=10),
            A_matmul_plus_relayout=_time_one(step_A_full, reps=10),
            repeat_plus_bmm=_time_one(step_bmm, reps=10),
        ),
        small_depth_by_n_msa_ms=depth_ms,
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def mode_zeros_bias(dev, out_path: Path):
    torch.manual_seed(42)
    ckc = _ckc(dev)
    S, c_s, c_z = 512, 384, 128

    # Part A: TrunkModule cycle-0 ttnn.zeros + TrunkRecycle(0) vs 1D constant broadcast add
    s_norm = torch.nn.LayerNorm(c_s)
    z_norm = torch.nn.LayerNorm(c_z)
    s_rec = torch.nn.Linear(c_s, c_s, bias=False)
    z_rec = torch.nn.Linear(c_z, c_z, bias=False)
    # Give non-zero biases so LN(0) = norm_bias is non-trivial
    torch.nn.init.normal_(s_norm.bias, std=0.2)
    torch.nn.init.normal_(z_norm.bias, std=0.2)
    tr = T.TrunkRecycle(s_norm, z_norm, s_rec, z_rec, ckc)

    up = lambda t: ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    s_init = up(torch.randn(1, S, c_s, dtype=torch.bfloat16))
    z_init = up(torch.randn(1, S, S, c_z, dtype=torch.bfloat16))

    # Precompute 1D constant delta for x = 0:
    def _zero_delta(norm_w, norm_b, rec_w, shape_1row):
        z0 = ttnn.zeros(shape_1row, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        zn = ttnn.layer_norm(z0, weight=norm_w, bias=norm_b, epsilon=1e-5, compute_kernel_config=ckc)
        zr = ttnn.linear(zn, rec_w, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN)
        ttnn.deallocate(z0)
        ttnn.deallocate(zn)
        # Slice to [1, ..., 1, C] so it broadcasts across all rows/cols
        sl = [slice(None)] * (len(shape_1row) - 2) + [slice(0, 1), slice(None)]
        # Take row 0 as [1, ..., 1, C] on host -> tile upload once at init
        t = ttnn.to_torch(zr)[tuple(sl)].contiguous()
        ttnn.deallocate(zr)
        return ttnn.from_torch(t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)

    s_zdelta = _zero_delta(tr.s_norm_weight, tr.s_norm_bias, tr.s_recycle_weight, [1, 32, c_s])
    z_zdelta = _zero_delta(tr.z_norm_weight, tr.z_norm_bias, tr.z_recycle_weight, [1, 1, 32, c_z])

    def run_cyc0_base():
        s0 = ttnn.zeros([1, S, c_s], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        z0 = ttnn.zeros([1, S, S, c_z], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        so, zo = tr(s0, z0, s_init, z_init)
        ttnn.deallocate(s0)
        ttnn.deallocate(z0)
        return so, zo

    def run_cyc0_fast():
        so = ttnn.add(s_init, s_zdelta)
        zo = ttnn.add(z_init, z_zdelta)
        return so, zo

    s_a, z_a = run_cyc0_base()
    s_b, z_b = run_cyc0_fast()
    ts_a, tz_a = ttnn.to_torch(s_a), ttnn.to_torch(z_a)
    ts_b, tz_b = ttnn.to_torch(s_b), ttnn.to_torch(z_b)
    for t in (s_a, z_a, s_b, z_b):
        ttnn.deallocate(t)

    def ab_c0_base():
        so, zo = run_cyc0_base()
        ttnn.deallocate(so)
        ttnn.deallocate(zo)

    def ab_c0_fast():
        so, zo = run_cyc0_fast()
        ttnn.deallocate(so)
        ttnn.deallocate(zo)

    ab_c0 = _interleaved(dev, ab_c0_base, ab_c0_fast, pairs=6, reps=4, warmup=2)

    # Part B: TriangleAttention._attend_pair skip triangle_bias bf16->bfp8 typecast into triatt_sdpa_tail
    from tt_bio import triatt_sdpa_tail as ST
    H, DH = 4, 32
    q = ttnn.from_torch(torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.2,
                        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                        memory_config=ttnn.L1_MEMORY_CONFIG)
    k = ttnn.from_torch(torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.2,
                        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    v = ttnn.from_torch(torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.2,
                        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    g = ttnn.from_torch(torch.randn(S, H, S, DH, dtype=torch.bfloat16) * 0.2,
                        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b,
                        memory_config=ttnn.L1_MEMORY_CONFIG)
    b16 = ttnn.from_torch(torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.5,
                          layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                          memory_config=ttnn.L1_MEMORY_CONFIG)
    wo = ttnn.from_torch(torch.randn(H * DH, H * DH, dtype=torch.bfloat16) * 0.1,
                         layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat8_b)
    z_in = ttnn.from_torch(torch.randn(1, S, S, H * DH, dtype=torch.bfloat16) * 0.3,
                           layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    z_out_a = ttnn.allocate_tensor_on_device(z_in.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    z_out_b = ttnn.allocate_tensor_on_device(z_in.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    scale = DH ** -0.5

    # Verify both run and check parity
    b8 = ttnn.typecast(b16, ttnn.bfloat8_b, memory_config=b16.memory_config())
    oa = ST.sdpa_tail(q, k, v, b8, g, wo, z_in, z_out_a, scale)
    ttnn.deallocate(b8)
    ob = ST.sdpa_tail(q, k, v, b16, g, wo, z_in, z_out_b, scale)
    sdpa_ok = (oa is not None) and (ob is not None)
    sdpa_diff = None
    ab_bias = None
    if sdpa_ok:
        ta, tb = ttnn.to_torch(z_out_a), ttnn.to_torch(z_out_b)
        sdpa_diff = dict(
            maxdiff=round(float((ta.float() - tb.float()).abs().max()), 6),
            rel_rms=round(float((ta.double() - tb.double()).pow(2).sum().sqrt()
                                / ta.double().pow(2).sum().sqrt()), 6),
        )
        def run_with_cast():
            b8_ = ttnn.typecast(b16, ttnn.bfloat8_b, memory_config=b16.memory_config())
            ST.sdpa_tail(q, k, v, b8_, g, wo, z_in, z_out_a, scale)
            ttnn.deallocate(b8_)
        def run_no_cast():
            ST.sdpa_tail(q, k, v, b16, g, wo, z_in, z_out_b, scale)
        ab_bias = _interleaved(dev, run_with_cast, run_no_cast, pairs=6, reps=16, warmup=4)

    res = dict(
        mode="zeros_bias",
        cyc0_s_equal=bool(torch.equal(ts_a, ts_b)),
        cyc0_z_equal=bool(torch.equal(tz_a, tz_b)),
        cyc0_s_maxdiff=round(float((ts_a.float() - ts_b.float()).abs().max()), 6),
        cyc0_z_maxdiff=round(float((tz_a.float() - tz_b.float()).abs().max()), 6),
        cyc0_ab=ab_c0,
        sdpa_bf16_mask_ok=sdpa_ok,
        sdpa_bf16_mask_diff=sdpa_diff,
        sdpa_bf16_mask_ab=ab_bias,
        sdpa_bf16_mask_544_delta_ms=round(544 * ab_bias["delta_ms"], 2) if ab_bias else None,
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def mode_s_trans(dev, out_path: Path):
    torch.manual_seed(42)
    S, C, H = 512, 384, 1536
    ckc = _ckc(dev)
    sd = {
        "norm.weight": torch.randn(C) * 0.2 + 1.0,
        "norm.bias": torch.randn(C) * 0.1,
        "fc1.weight": torch.randn(H, C) * (C ** -0.5),
        "fc2.weight": torch.randn(H, C) * (C ** -0.5),
        "fc3.weight": torch.randn(C, H) * (H ** -0.5),
    }
    tr = T.Transition(sd, ckc)
    s_t = torch.randn(1, S, C, dtype=torch.bfloat16) * 0.5
    s_tt = ttnn.from_torch(s_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    # Build fused fc12 weight [C, 2H]
    w12_t = torch.cat([sd["fc1.weight"].t(), sd["fc2.weight"].t()], dim=-1).contiguous()
    w12 = ttnn.from_torch(w12_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=tr.fc1_weight.dtype)

    def run_base_1():
        upd = tr(s_tt)
        out = ttnn.add(s_tt, upd)
        ttnn.deallocate(upd)
        ttnn.deallocate(out)

    # Measure pipelined 256 calls (real unsynced-inner wall for 1 fold!)
    for _ in range(4):
        run_base_1()
    _sync(dev)
    with during(period=0.25) as clk:
        t0 = time.perf_counter()
        for _ in range(256):
            run_base_1()
        _sync(dev)
        wall_256 = time.perf_counter() - t0

    # Measure each component synced
    def _t(fn, reps=32):
        for _ in range(4):
            fn()
        _sync(dev)
        t0 = time.perf_counter()
        for _ in range(reps):
            fn()
        _sync(dev)
        return round(1e3 * (time.perf_counter() - t0) / reps, 4)

    mc = ttnn.L1_MEMORY_CONFIG
    x_norm = ttnn.layer_norm(s_tt, weight=tr.norm_weight, bias=tr.norm_bias, epsilon=1e-5,
                             compute_kernel_config=ckc, memory_config=mc)
    x1 = T._transition_linear("fc1", x_norm, tr.fc1_weight, silu=True,
                              compute_kernel_config=T.silu_ckc(ckc), memory_config=mc, dtype=ttnn.bfloat16)
    x2 = T._transition_linear("fc2", x_norm, tr.fc2_weight,
                              compute_kernel_config=ckc, memory_config=mc, dtype=ttnn.bfloat16)

    # Also test L1-resident s (skipping DRAM roundtrip on _s_residual + layer_norm)
    s_l1 = ttnn.to_memory_config(s_tt, mc)

    def run_l1_s():
        xn = ttnn.layer_norm(s_l1, weight=tr.norm_weight, bias=tr.norm_bias, epsilon=1e-5,
                             compute_kernel_config=ckc, memory_config=mc)
        a = T._transition_linear("fc1", xn, tr.fc1_weight, silu=True,
                                 compute_kernel_config=T.silu_ckc(ckc), memory_config=mc, dtype=ttnn.bfloat16)
        b = T._transition_linear("fc2", xn, tr.fc2_weight,
                                 compute_kernel_config=ckc, memory_config=mc, dtype=ttnn.bfloat16)
        ttnn.deallocate(xn)
        h = ttnn.multiply_(a, b)
        ttnn.deallocate(b)
        y = T._transition_linear("fc3", h, tr.fc3_weight,
                                 compute_kernel_config=ckc, memory_config=mc, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        out = ttnn.add(s_l1, y, memory_config=mc)
        ttnn.deallocate(y)
        ttnn.deallocate(out)

    # Test single wide fc12 vs separate fc1+fc2
    def run_wide_fc12():
        y12 = ttnn.linear(x_norm, w12, compute_kernel_config=ckc, core_grid=T.CORE_GRID_MAIN, memory_config=mc)
        ttnn.deallocate(y12)

    def run_sep_fc1_fc2():
        a = T._transition_linear("fc1", x_norm, tr.fc1_weight, silu=True,
                                 compute_kernel_config=T.silu_ckc(ckc), memory_config=mc, dtype=ttnn.bfloat16)
        b = T._transition_linear("fc2", x_norm, tr.fc2_weight,
                                 compute_kernel_config=ckc, memory_config=mc, dtype=ttnn.bfloat16)
        ttnn.deallocate(a)
        ttnn.deallocate(b)

    ab_s = _interleaved(dev, run_base_1, run_l1_s, pairs=6, reps=32, warmup=4)
    res = dict(
        mode="s_trans",
        fc1_dtype=str(tr.fc1_weight.dtype),
        wall_256_base_ms=round(1e3 * wall_256, 2),
        per_call_base_ms=round(1e3 * wall_256 / 256, 4),
        clock_256=clk.line(),
        ab_dram_vs_l1_s=ab_s,
        ab_256_delta_ms=round(256 * ab_s["delta_ms"], 2),
        components_ms=dict(
            wide_fc12=_t(run_wide_fc12),
            sep_fc1_fc2=_t(run_sep_fc1_fc2),
            fc3=_t(lambda: ttnn.deallocate(T._transition_linear("fc3", x1, tr.fc3_weight,
                                                                compute_kernel_config=ckc,
                                                                memory_config=ttnn.DRAM_MEMORY_CONFIG))),
        ),
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def mode_gmv(dev, out_path: Path):
    # Warm up
    for _ in range(10):
        ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    # 1. Unsynced pure host cost of 3,808 calls
    t0 = time.perf_counter()
    for _ in range(3808):
        ttnn.get_memory_view(dev, ttnn.BufferType.L1)
    dt_bare = time.perf_counter() - t0

    # 2. Interleaved with real device work (does get_memory_view stall the command queue?)
    x = ttnn.from_torch(torch.randn(1, 512, 512, 128, dtype=torch.bfloat16),
                        layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)
    def run_no_gmv():
        for _ in range(32):
            y = ttnn.add(x, x)
            ttnn.deallocate(y)

    def run_with_gmv():
        for _ in range(32):
            ttnn.get_memory_view(dev, ttnn.BufferType.L1)
            ttnn.get_memory_view(dev, ttnn.BufferType.L1)
            ttnn.get_memory_view(dev, ttnn.BufferType.L1)
            ttnn.get_memory_view(dev, ttnn.BufferType.L1)
            y = ttnn.add(x, x)
            ttnn.deallocate(y)

    ab = _interleaved(dev, run_no_gmv, run_with_gmv, pairs=6, reps=4, warmup=2)
    res = dict(
        mode="gmv",
        bare_3808_calls_ms=round(1e3 * dt_bare, 2),
        bare_per_call_us=round(1e6 * dt_bare / 3808, 2),
        pipelined_ab_128_gmv=ab,
        projected_3808_pipelined_ms=round(ab["delta_ms"] * (3808 / 128), 2),
    )
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["opm", "zeros_bias", "s_trans", "gmv"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = T.get_device()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import tt_bio.boltz2 as B2
    with T.levers(B2.BH_LEVERS_NORMAL):
        {"opm": mode_opm, "zeros_bias": mode_zeros_bias, "s_trans": mode_s_trans, "gmv": mode_gmv}[a.mode](dev, out_path)


if __name__ == "__main__":
    main()
