"""Clocked, device-synced, interleaved op-level precision probe for Boltz-2 BH trunk (S=512, c_z=128).
Measures exact ms/call, projected s/fold, and float64 rel-RMS across HiFi3 / HiFi2 / LoFi."""
import json, math, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()

import torch
import ttnn
from tt_bio import (
    tenstorrent as T,
    trimul_tail as TT,
    triatt_ln as TL,
    triatt_sdpa_tail as TST,
    pair_swiglu_ws as WS,
    bmm_res as BR,
    mm_generic as MG,
    boltz2 as B2,
)
import clocksample

dev = T.get_device()
grid = tuple(T.COMPUTE_GRID_MAIN)
S, C, H, DH = 512, 128, 4, 32
REPS = 24
WARM = 4


def rel_rms(got, ref):
    g = got.to(torch.float64)
    r = ref.to(torch.float64)
    return float((g - r).pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12))


def timed_interleaved(fns, reps=REPS, warm=WARM):
    """Interleaved warm synced timing with live AICLK sampling."""
    names = list(fns.keys())
    for k in names:
        for _ in range(warm):
            out = fns[k]()
            if isinstance(out, (tuple, list)):
                for t in out:
                    if t is not None and t.is_allocated():
                        ttnn.deallocate(t)
            elif out is not None and out.is_allocated():
                ttnn.deallocate(out)
        ttnn.synchronize_device(dev)

    times = {k: [] for k in names}
    with clocksample.during(period=0.2) as clk:
        for r in range(reps):
            order = names if r % 2 == 0 else list(reversed(names))
            for k in order:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                out = fns[k]()
                ttnn.synchronize_device(dev)
                dt = (time.perf_counter() - t0) * 1000.0
                times[k].append(dt)
                if isinstance(out, (tuple, list)):
                    for t in out:
                        if t is not None and t.is_allocated():
                            ttnn.deallocate(t)
                elif out is not None:
                    ttnn.deallocate(out)
    return {k: statistics.median(v) for k, v in times.items()}, clk.summary()


def up(t, dtype=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG):
    return ttnn.from_torch(t.to(torch.bfloat16), dtype=dtype, layout=ttnn.TILE_LAYOUT,
                           device=dev, memory_config=mc)


gen = torch.Generator().manual_seed(42)
results = []

with T.levers(B2.BH_LEVERS_NORMAL):
    # ============================================================
    # 1. trimul_t1 (560 calls/fold)
    # ============================================================
    x_t = torch.randn((1, S, S, C), generator=gen) * 0.5
    ln_w_t = torch.randn(C, generator=gen) * 0.2 + 1.0
    ln_b_t = torch.randn(C, generator=gen) * 0.1
    wp_t = torch.randn((2 * C, C), generator=gen) * (1.0 / math.sqrt(C))
    wg_t = torch.randn((2 * C, C), generator=gen) * (1.0 / math.sqrt(C))
    wgo_t = torch.randn((C, C), generator=gen) * (1.0 / math.sqrt(C))
    mask_t = torch.ones((1, S, S))
    # float64 ref
    x64 = x_t.to(torch.float64)
    mu = x64.mean(-1, keepdim=True)
    var = (x64 - mu).pow(2).mean(-1, keepdim=True)
    xn64 = (x64 - mu) / (var + 1e-5).sqrt() * ln_w_t.to(torch.float64) + ln_b_t.to(torch.float64)
    ab64 = (xn64 @ wp_t.to(torch.float64).t()) * torch.sigmoid(xn64 @ wg_t.to(torch.float64).t())
    a64 = ab64[..., :C].permute(0, 3, 1, 2)
    b64 = ab64[..., C:].permute(0, 3, 1, 2)
    g64 = xn64 @ wgo_t.to(torch.float64).t()

    x_d = up(x_t)
    ln_w_d = up(ln_w_t)
    ln_b_d = up(ln_b_t)
    wpT, wgT, wgo = TT.t1_host_weights(wg_t.t(), wp_t.t(), wgo_t.t())
    wpT_d, wgT_d, wgo_d = up(wpT), up(wgT), up(wgo)
    mask_d = up(mask_t)

    TT.set_t1(True)
    t1_fns = {}
    t1_errs = {}
    for name, fid, acc in [
        ("HiFi3_f32", ttnn.MathFidelity.HiFi3, True),
        ("HiFi2_f32", ttnn.MathFidelity.HiFi2, True),
        ("LoFi_f32",  ttnn.MathFidelity.LoFi,  True),
        ("HiFi3_bf16", ttnn.MathFidelity.HiFi3, False),
        ("HiFi2_bf16", ttnn.MathFidelity.HiFi2, False),
    ]:
        ckc = (fid, False, acc, False)
        def mk(c=ckc):
            return lambda: TT.fused_in_ln(x_d, ln_w_d, ln_b_d, wpT_d, wgT_d, wgo_d, c, grid, mask=mask_d)
        t1_fns[name] = mk()
        outs = t1_fns[name]()
        assert outs is not None, f"T1 declined {name}: {TT.T1_WHY}"
        oa, ob, og = [ttnn.to_torch(o) for o in outs]
        t1_errs[name] = round(max(rel_rms(oa, a64), rel_rms(ob, b64), rel_rms(og, g64)), 5)
        for o in outs:
            ttnn.deallocate(o)

    meds, clk = timed_interleaved(t1_fns)
    base = meds["HiFi3_f32"]
    print(f"\n=== 1. trimul_t1 (560 calls/fold) AICLK={clk} ===", flush=True)
    for k, v in meds.items():
        print(f"  {k:12s}: {v:.3f} ms  delta={v-base:+.3f} ms  fold={(v-base)*560/1000:+.3f} s  f64_rel_rms={t1_errs[k]}", flush=True)
    for t in (wpT_d, wgT_d, wgo_d, mask_d, ln_w_d, ln_b_d):
        ttnn.deallocate(t)

    # ============================================================
    # 2. bmm_res auto_l1 (280 outgoing + 280 incoming = 560 calls/fold)
    # ============================================================
    a_t = torch.randn((1, C, S, S), generator=gen) * 0.5
    b_t = torch.randn((1, C, S, S), generator=gen) * 0.5
    for mode, ta, tb in [("out_TB", False, True), ("in_TA", True, False)]:
        a64_m = a_t.to(torch.float64)
        b64_m = b_t.to(torch.float64)
        ref_m = (a64_m.transpose(-1, -2) if ta else a64_m) @ (b64_m.transpose(-1, -2) if tb else b64_m)
        a_l1 = up(a_t, ttnn.bfloat16, ttnn.L1_MEMORY_CONFIG)
        b_dr = up(b_t, ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG)
        # Check free L1 for res_a
        out_l1_share = T._l1_bank_share(a_l1.shape, 1) // 1024 * 1088
        live_free = T._triatt_qkv._free_l1(dev) - out_l1_share
        bm_fns = {}
        bm_errs = {}
        for name, fid in [("HiFi3", ttnn.MathFidelity.HiFi3), ("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi)]:
            cfg = ttnn.WormholeComputeKernelConfig(math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
            def mk(c=cfg, ta_=ta, tb_=tb):
                def fn():
                    o = BR.matmul(a_l1, b_dr, compute_kernel_config=c, transpose_a=ta_, transpose_b=tb_,
                                  budget=live_free, depth=2, tail_split=2, tail_n_split=4, l1_rot=True,
                                  res_a=True, a_chunk_rows=4, a_pace=0 if ta_ else 4, ag_raw=2 if ta_ else None,
                                  b_pace=8 if ta_ else 0, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                    if o is None:
                        sp, dep, ad, ag, bud = ((2, 1, 2, 4, min(580*1024, live_free)) if ta_ else (2, 2, 1, 0, min(602000, live_free)))
                        o = BR.matmul(a_l1, b_dr, compute_kernel_config=c, transpose_a=ta_, transpose_b=tb_,
                                      split=sp, budget=bud, depth=dep, tail_split=4, a_depth=ad, ta_ag=ag,
                                      out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                    return o
                return fn
            bm_fns[name] = mk()
            o = bm_fns[name]()
            assert o is not None, f"bmm_res declined {mode} {name}"
            bm_errs[name] = round(rel_rms(ttnn.to_torch(o), ref_m), 5)
            ttnn.deallocate(o)
        meds, clk = timed_interleaved(bm_fns)
        base = meds["HiFi3"]
        print(f"\n=== 2. bmm_res {mode} (280 calls/fold) AICLK={clk} ===", flush=True)
        for k, v in meds.items():
            print(f"  {k:12s}: {v:.3f} ms  delta={v-base:+.3f} ms  fold={(v-base)*280/1000:+.3f} s  f64_rel_rms={bm_errs[k]}", flush=True)
        ttnn.deallocate(a_l1)
        ttnn.deallocate(b_dr)

    # ============================================================
    # 3. triatt_ln.ln_qkvgb_heads (280 start + 280 end = 560 calls/fold)
    # ============================================================
    w_qkvgb_t = torch.randn((C, 4 * C + 32), generator=gen) * (1.0 / math.sqrt(C))
    ln_w_d = up(ln_w_t)
    ln_b_d = up(ln_b_t)
    w_qkvgb_d = up(w_qkvgb_t)
    for mode, tr in [("start", False), ("end_TR", True)]:
        tl_fns = {}
        tl_errs = {}
        x_use = x64.transpose(1, 2) if tr else x64
        mu_u = x_use.mean(-1, keepdim=True)
        var_u = (x_use - mu_u).pow(2).mean(-1, keepdim=True)
        xn_u = (x_use - mu_u) / (var_u + 1e-5).sqrt() * ln_w_t.to(torch.float64) + ln_b_t.to(torch.float64)
        qkvg_ref = xn_u @ w_qkvgb_t[:, :4*C].to(torch.float64)
        q_ref = qkvg_ref[..., :C].view(S, S, H, DH).permute(0, 2, 1, 3)
        for name, fid in [("HiFi3", ttnn.MathFidelity.HiFi3), ("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi)]:
            ckc = (fid, False, True, False)
            def mk(c=ckc, tr_=tr):
                def fn():
                    out = TL.ln_qkvgb_heads(ttnn.reshape(x_d, (S, S, C)), ln_w_d, ln_b_d, w_qkvgb_d, c, H, DH, H, grid, transposed=tr_, pitch=False, bias_heads=not tr_)
                    return (out[0][0], out[0][1], out[0][2], out[1], out[2]) if out is not None else None
                return fn
            tl_fns[name] = mk()
            outs = tl_fns[name]()
            assert outs is not None, f"triatt_ln declined {mode} {name}: {TL.WHY}"
            tl_errs[name] = round(rel_rms(ttnn.to_torch(outs[0]), q_ref), 5)
            for o in outs:
                ttnn.deallocate(o)
        meds, clk = timed_interleaved(tl_fns)
        base = meds["HiFi3"]
        print(f"\n=== 3. triatt_ln {mode} (280 calls/fold) AICLK={clk} ===", flush=True)
        for k, v in meds.items():
            print(f"  {k:12s}: {v:.3f} ms  delta={v-base:+.3f} ms  fold={(v-base)*280/1000:+.3f} s  f64_rel_rms(q)={tl_errs[k]}", flush=True)
    ttnn.deallocate(w_qkvgb_d)

    # ============================================================
    # 4. triatt_sdpa_tail.sdpa_tail (560 calls/fold, bfp8 q/k/v/g)
    # ============================================================
    q_t = torch.randn((S, H, S, DH), generator=gen) * 0.5
    k_t = torch.randn((S, H, S, DH), generator=gen) * 0.5
    v_t = torch.randn((S, H, S, DH), generator=gen) * 0.5
    g_t = torch.randn((S, H, S, DH), generator=gen) * 0.5
    m_t = torch.randn((1, H, S, S), generator=gen) * 0.3
    wo_t = torch.randn((C, C), generator=gen) * (1.0 / math.sqrt(C))
    z_in_t = torch.randn((1, S, S, C), generator=gen) * 0.5
    q_d, k_d, v_d, g_d = [up(t, ttnn.bfloat8_b) for t in (q_t, k_t, v_t, g_t)]
    m_d, wo_d = up(m_t), up(wo_t)
    zin_d = up(z_in_t)
    zout_d = up(torch.zeros_like(z_in_t))
    # ref for first 16 batch rows to keep host fast
    scale = 1.0 / math.sqrt(DH)
    q64, k64, v64, g64_s, m64 = [t[:16].to(torch.float64) for t in (q_t, k_t, v_t, g_t, m_t.expand(S, -1, -1, -1))]
    att = torch.softmax((q64 @ k64.transpose(-1, -2)) * scale + m64, dim=-1)
    o64 = (att @ v64) * torch.sigmoid(g64_s)
    o64 = o64.permute(0, 2, 1, 3).reshape(16, S, C)
    zref16 = z_in_t[0, :16].to(torch.float64) + o64 @ wo_t.to(torch.float64)

    for mode, out_t in [("start_outT", True), ("plain_outF", False)]:
        st_fns = {}
        st_errs = {}
        for name, fid in [("HiFi2", ttnn.MathFidelity.HiFi2), ("LoFi", ttnn.MathFidelity.LoFi)]:
            ckc = (fid, True, False, False)
            def mk(c=ckc, ot=out_t):
                def fn():
                    TST.sdpa_tail(q_d, k_d, v_d, m_d, g_d, wo_d, zin_d, zout_d, scale, out_t=ot, ckc=c)
                    return None
                return fn
            st_fns[name] = mk()
            st_fns[name]()
            ttnn.synchronize_device(dev)
            got = ttnn.to_torch(zout_d)[0]
            if out_t:
                got = got.transpose(0, 1)
            st_errs[name] = round(rel_rms(got[:16], zref16), 5)
        meds, clk = timed_interleaved(st_fns)
        base = meds["HiFi2"]
        print(f"\n=== 4. triatt_sdpa_tail {mode} (280 calls/fold) AICLK={clk} ===", flush=True)
        for k, v in meds.items():
            print(f"  {k:12s}: {v:.3f} ms  delta={v-base:+.3f} ms  fold={(v-base)*280/1000:+.3f} s  f64_rel_rms={st_errs[k]}", flush=True)
    for t in (q_d, k_d, v_d, g_d, m_d, wo_d, zin_d, zout_d):
        ttnn.deallocate(t)

    # ============================================================
    # 5. pair_swiglu_ws: separate LN vs ws_ln_resid (280 calls/fold)
    # ============================================================
    H_ws = 4 * C
    w1_t = torch.randn((C, H_ws), generator=gen) * (1.0 / math.sqrt(C))
    w2_t = torch.randn((C, H_ws), generator=gen) * (1.0 / math.sqrt(C))
    w3_t = torch.randn((H_ws, C), generator=gen) * (1.0 / math.sqrt(H_ws))
    parts = WS.weights(w1_t, w2_t, w3_t, dev, dtype=ttnn.bfloat8_b)
    assert len(parts) == 1
    w12_d, w3_d = parts[0]
    ln_ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
    x_ws_ref = x_t.to(torch.float64)
    # ref
    ws_ref = x_ws_ref + (torch.nn.functional.silu(xn64 @ w1_t.to(torch.float64)) * (xn64 @ w2_t.to(torch.float64))) @ w3_t.to(torch.float64)

    def run_sep():
        xc = ttnn.clone(x_d)
        xn = ttnn.layer_norm(xc, weight=ln_w_d, bias=ln_b_d, epsilon=1e-5, compute_kernel_config=ln_ckc)
        WS.pair_swiglu(xn, w12_d, w3_d, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=xc)
        ttnn.deallocate(xn)
        return xc

    def run_fused():
        xc = ttnn.clone(x_d)
        WS.pair_swiglu(xc, w12_d, w3_d, ttnn.MathFidelity.HiFi2, silu_poly=3, ln=(ln_w_d, ln_b_d, 1e-5), pack_silu=True, resid=xc)
        return xc

    o_sep = run_sep(); e_sep = round(rel_rms(ttnn.to_torch(o_sep), ws_ref), 5); ttnn.deallocate(o_sep)
    o_fus = run_fused(); e_fus = round(rel_rms(ttnn.to_torch(o_fus), ws_ref), 5); ttnn.deallocate(o_fus)
    meds, clk = timed_interleaved({"sep_LN": run_sep, "ws_ln_resid": run_fused})
    base = meds["sep_LN"]
    print(f"\n=== 5. pair_swiglu_ws (280 calls/fold, incl clone) AICLK={clk} ===", flush=True)
    for k, v in meds.items():
        err = e_sep if k == "sep_LN" else e_fus
        print(f"  {k:12s}: {v:.3f} ms  delta={v-base:+.3f} ms  fold={(v-base)*280/1000:+.3f} s  f64_rel_rms={err}", flush=True)

