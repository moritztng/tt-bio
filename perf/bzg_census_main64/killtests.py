#!/usr/bin/env python3
"""Step 2 kill-tests for #6/#7/#8 unowned targets on main PR #64:
  - --mode abl: real unsynced wall + per-pipe roofline ablations of pair_ln, pair_swiglu_ws, pair_ln_proj_hm
  - --mode stats: real Boltz-2 weight & z-activation statistics + float64 parity of weight-folded LN (FOLD=1 vs FOLD=0)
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
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def run_abl(out_path: Path, S: int = 512, C: int = 128, H: int = 512, heads: int = 16, n_calls: int = 32, reps: int = 5):
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    import tt_bio.pair_ln as PLN
    import tt_bio.pair_swiglu_ws as PWS

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    ckc_h4 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    ckc_h3 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )

    torch.manual_seed(0)
    z_pt = torch.randn(1, S, S, C, dtype=torch.bfloat16)
    g_pt = (1.0 + 0.1 * torch.randn(C)).to(torch.bfloat16)
    b_pt = (0.1 * torch.randn(C)).to(torch.bfloat16)
    w1_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w2_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w3_pt = (torch.randn(H, C) * 0.05).to(torch.bfloat16)
    wpb_pt = (torch.randn(C, heads) * 0.05).to(torch.bfloat16)

    up = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc
    )
    z = up(z_pt)
    g = up(g_pt.reshape(1, 1, 1, C))
    b = up(b_pt.reshape(1, 1, 1, C))
    wpb = up(wpb_pt)
    w12_b8, w3_b8 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat8_b)[0]
    w12_16, w3_16 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat16)[0]
    ckc_args = T._mm_generic.ckc_args(ckc_h3)

    def bench(name, fn):
        for _ in range(4):
            fn()
        ttnn.synchronize_device(dev)
        dts = []
        with during(period=0.2) as clk:
            for _ in range(reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(n_calls):
                    fn()
                ttnn.synchronize_device(dev)
                dts.append((time.perf_counter() - t0) * 1e3 / n_calls)
        med = round(statistics.median(dts), 4)
        print(f"{name:32s} {med:7.4f} ms/call  (all={[round(x,4) for x in dts]}) | {clk.line()}", flush=True)
        return {"ms": med, "all": [round(x, 4) for x in dts], "clock": clk.line(), "aiclk": clk.summary()}

    res = {}

    # 1. Back-to-back 3-op sequence (exact PairformerLayer Transition(z) + APB._pair_bias)
    def seq3():
        xn = PLN.pair_ln(z, g, b, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z)
        ttnn.deallocate(xn)
        hm = PLN.pair_ln_proj_hm(z, g, b, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        ttnn.deallocate(hm)

    res["seq3_total"] = bench("seq3_total (ln+ws+hm)", seq3)

    # 2. pair_ln standalone ablations
    for abl, lbl in [(0, "pair_ln_full"), (1, "pair_ln_df_only"), (2, "pair_ln_comp_only")]:
        PLN.ABL = abl
        def _f():
            y = PLN.pair_ln(z, g, b, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(y)
        res[lbl] = bench(lbl, _f)
    PLN.ABL = 0

    # 3. pair_ln_proj_hm ablations
    for abl, lbl in [(0, "pair_ln_hm_full"), (1, "pair_ln_hm_df_only"), (2, "pair_ln_hm_comp_only")]:
        PLN.ABL = abl
        def _f():
            y = PLN.pair_ln_proj_hm(z, g, b, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
            ttnn.deallocate(y)
        res[lbl] = bench(lbl, _f)
    PLN.ABL = 0

    # 4. pair_swiglu_ws ablations
    x_l1 = PLN.pair_ln(z, g, b, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert x_l1 is not None, "pair_ln declined for x_l1"
    def _ws_defs(extra=(), ln=None, x_in=x_l1, w12=w12_b8, w3=w3_b8, fid=ttnn.MathFidelity.HiFi2):
        defs = [("WS_PACK_SILU", "1"), ("WS_RESID", "1"), ("WS_SILU_LUT2", "1"),
                ("WS_PSILU_NOSTALL", "1"), ("WS_STAGGER", "1"), ("WS_MERGE_RD", "1"), ("WS_RD_PACE", "2")]
        if ln is not None:
            defs += [("WS_LN", "1"), ("WS_RES_X", "1")]
        defs += list(extra)
        return lambda: PWS._run(x_in, w12, w3, fid, tuple(defs), 3, ln, z)

    res["ws_b8_h2_full"] = bench("ws_b8_h2_full", _ws_defs())
    res["ws_bf16_h2_full"] = bench("ws_bf16_h2_full", _ws_defs(w12=w12_16, w3=w3_16))
    res["ws_bf16_h3_full"] = bench("ws_bf16_h3_full", _ws_defs(w12=w12_16, w3=w3_16, fid=ttnn.MathFidelity.HiFi3))
    res["ws_b8_h2_comp_only"] = bench(
        "ws_b8_h2_comp_only",
        _ws_defs([("WS_NO_XREAD", "1"), ("WS_NO_RES", "1"), ("WS_NO_WRITE", "1")]),
    )
    res["ws_bf16_h2_comp_only"] = bench(
        "ws_bf16_h2_comp_only",
        _ws_defs([("WS_NO_XREAD", "1"), ("WS_NO_RES", "1"), ("WS_NO_WRITE", "1")], w12=w12_16, w3=w3_16),
    )
    res["ws_b8_h2_df_only"] = bench(
        "ws_b8_h2_df_only",
        _ws_defs([("WS_NO_FC12", "1"), ("WS_NO_SILU", "1"), ("WS_NO_GATE", "1"), ("WS_NO_FC3", "1")]),
    )
    res["ws_dram_134mb_floor"] = bench(
        "ws_dram_134mb_floor (z R+W)",
        _ws_defs([("WS_NO_FC12", "1"), ("WS_NO_SILU", "1"), ("WS_NO_GATE", "1"), ("WS_NO_FC3", "1"), ("WS_NO_RES", "1")], x_in=z),
    )
    for flag, lbl in [
        ("WS_NO_FC12", "ws_no_fc12"),
        ("WS_NO_SILU", "ws_no_silu"),
        ("WS_NO_GATE", "ws_no_gate"),
        ("WS_NO_FC3", "ws_no_fc3"),
        ("WS_NO_XREAD", "ws_no_xread"),
        ("WS_NO_RES", "ws_no_res"),
        ("WS_NO_WRITE", "ws_no_write"),
    ]:
        res[lbl] = bench(lbl, _ws_defs([(flag, "1")]))

    res["ws_old_ln_resid"] = bench(
        "ws_old_ln_resid (ln_prologue)",
        _ws_defs(ln=(g, b, 1e-5), x_in=z),
    )

    ttnn.deallocate(x_l1)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


def run_stats(out_path: Path):
    """Inspect real Boltz-2 Pairformer z activations + Transition/APB weights and float64 parity of weight-folding."""
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=False)
    _E.set_progress(lambda *x, **k: None)
    T.get_device()

    fixture = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=False, msa_dir="/tmp/bzg_kt_msa", struct_dir="/tmp/bzg_kt_out",
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kt-stats", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model

    # 1. Weight dynamic range across Pairformer layers
    pf = model.pairformer_module.module
    tz_stats = []
    pb_stats = []
    for li, layer in enumerate(pf.blocks):
        tz = layer.transition_z
        g = ttnn.to_torch(tz.norm_weight).float().reshape(-1)
        bt = ttnn.to_torch(tz.norm_bias).float().reshape(-1)
        tz_stats.append((li, float(g.abs().min()), float(g.abs().max()), float(bt.abs().max())))
        apb = layer.attention_pair_bias
        gp = ttnn.to_torch(apb.z_norm_weight).float().reshape(-1)
        bp = ttnn.to_torch(apb.z_norm_bias).float().reshape(-1)
        pb_stats.append((li, float(gp.abs().min()), float(gp.abs().max()), float(bp.abs().max())))

    # 2. Capture real z before transition_z and before APB on layers 0, 15, 31, 47, 63 (pass 0 & 3)
    captured = {}
    orig_call = T.PairformerLayer.__call__
    call_idx = [0]

    def spy(self, s, z, *args, **kw):
        if not self.transform_s:
            return orig_call(self, s, z, *args, **kw)
        idx = call_idx[0]
        call_idx[0] += 1
        # only trunk 64 layers * 4 passes = 256
        li = idx % 64
        ps = idx // 64
        if ps in (0, 3) and li in (0, 15, 31, 47, 63) and idx < 256:
            z_pre = ttnn.to_torch(z).float().reshape(-1, z.shape[-1])
            out_s, out_z = orig_call(self, s, z, *args, **kw)
            z_post = ttnn.to_torch(out_z).float().reshape(-1, out_z.shape[-1])
            captured[(ps, li)] = (z_pre, z_post, self)
            return out_s, out_z
        return orig_call(self, s, z, *args, **kw)

    T.PairformerLayer.__call__ = spy
    batch = to_batch(state.prepare(fixture, method=None, progress=state.pfn)[0], state.torch_device)
    torch.manual_seed(0)
    with state._maybe_ref_bf16():
        # Run trunk only (via model.forward with sampling_steps=1)
        tt_baseline.SAMPLING_STEPS = 1
        model.predict_many([batch])
    T.PairformerLayer.__call__ = orig_call

    # 3. Evaluate FOLD=1 (centered W_c) vs FOLD=0 (z - mean) accuracy against fp64 on real z & weights
    evals = []
    for (ps, li), (z_pre, z_post, layer) in sorted(captured.items()):
        # Sample 4096 rows to keep CPU fp64 fast
        z64 = z_pre[:4096].double()
        mu = z64.mean(dim=-1, keepdim=True)
        std = (z64.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        ratio = (mu.abs() / std).squeeze(-1)

        # Transition_z check: compare fp64 LN(z) @ W1 vs bf16 FOLD=1 and FOLD=0 and 1-pass fp32 var
        tz = layer.transition_z
        g64 = ttnn.to_torch(tz.norm_weight).double().reshape(-1)
        b64 = ttnn.to_torch(tz.norm_bias).double().reshape(-1)
        w1_64 = tz.weights["fc1.weight"].t().double()  # [128, 512]
        ln_ref = ((z64 - mu) / std) * g64 + b64
        y_ref = ln_ref @ w1_64

        # 1-pass fp32 var: E[z^2] - E[z]^2 (using bf16 z inputs, fp32 accum)
        zf32 = z64.to(torch.bfloat16).float()
        m1_32 = zf32.mean(dim=-1, keepdim=True)
        m2_32 = (zf32 * zf32).mean(dim=-1, keepdim=True)
        var_1p = (m2_32 - m1_32 * m1_32).clamp(min=0.0)
        rstd_1p = torch.rsqrt(var_1p + 1e-5)
        ln_1p = ((zf32 - m1_32) * rstd_1p * g64.float() + b64.float()).to(torch.bfloat16).double()
        y_1p_bf16 = ln_1p @ w1_64.to(torch.bfloat16).double()

        # Simulated bf16 FOLD=1: y = ((z_bf16 @ W_c_bf16) * rstd_bf16) + b_W_bf16
        Wg = g64[:, None] * w1_64
        Wc = Wg - Wg.mean(dim=0, keepdim=True)
        bw = b64 @ w1_64
        z_bf = z64.to(torch.bfloat16).double()
        rstd_bf = (1.0 / std).to(torch.bfloat16).double()
        y_f1_bf16 = (z_bf @ Wc.to(torch.bfloat16).double()) * rstd_bf + bw.to(torch.bfloat16).double()
        # FOLD=0: subtract mean first
        zc_bf = (z_bf - mu.to(torch.bfloat16).double()).to(torch.bfloat16).double()
        y_f0_bf16 = (zc_bf @ Wg.to(torch.bfloat16).double()) * rstd_bf + bw.to(torch.bfloat16).double()
        # Stock bf16 LN then bf16 matmul
        y_stock_bf16 = ln_ref.to(torch.bfloat16).double() @ w1_64.to(torch.bfloat16).double()

        rel = lambda a, b: float((a - b).norm() / b.norm())

        # APB pair_bias check on z_post
        zp64 = z_post[:4096].double()
        mup = zp64.mean(dim=-1, keepdim=True)
        stdp = (zp64.var(dim=-1, unbiased=False, keepdim=True) + 1e-5).sqrt()
        ratiop = (mup.abs() / stdp).squeeze(-1)
        apb = layer.attention_pair_bias
        gp64 = ttnn.to_torch(apb.z_norm_weight).double().reshape(-1)
        bp64 = ttnn.to_torch(apb.z_norm_bias).double().reshape(-1)
        wpb64 = ttnn.to_torch(apb.z_weight).double()  # [128, 16]
        lnp_ref = ((zp64 - mup) / stdp) * gp64 + bp64
        pb_ref = lnp_ref @ wpb64
        Wpg = gp64[:, None] * wpb64
        Wpc = Wpg - Wpg.mean(dim=0, keepdim=True)
        bwp = bp64 @ wpb64
        zp_bf = zp64.to(torch.bfloat16).double()
        zpf32 = zp64.to(torch.bfloat16).float()
        mp1 = zpf32.mean(dim=-1, keepdim=True)
        mp2 = (zpf32 * zpf32).mean(dim=-1, keepdim=True)
        rstdp_1p = torch.rsqrt((mp2 - mp1 * mp1).clamp(min=0.0) + 1e-5).double()
        rstdp_bf = (1.0 / stdp).to(torch.bfloat16).double()
        pb_f1 = (zp_bf @ Wpc.to(torch.bfloat16).double()) * rstdp_bf + bwp.to(torch.bfloat16).double()
        pb_f1_1p = (zp_bf @ Wpc.to(torch.bfloat16).double()) * rstdp_1p + bwp.to(torch.bfloat16).double()
        zpc_bf = (zp_bf - mup.to(torch.bfloat16).double()).to(torch.bfloat16).double()
        pb_f0 = (zpc_bf @ Wpg.to(torch.bfloat16).double()) * rstdp_bf + bwp.to(torch.bfloat16).double()
        pb_f0_1p = (zpc_bf @ Wpg.to(torch.bfloat16).double()) * rstdp_1p + bwp.to(torch.bfloat16).double()
        pb_stock = lnp_ref.to(torch.bfloat16).double() @ wpb64.to(torch.bfloat16).double()

        rec = dict(
            pass_idx=ps, layer=li,
            z_mu_over_std_med=round(float(ratio.median()), 3),
            z_mu_over_std_p99=round(float(ratio.quantile(0.99)), 3),
            z_mu_over_std_max=round(float(ratio.max()), 3),
            tz_rel_stock=round(rel(y_stock_bf16, y_ref), 5),
            tz_rel_1p_bf16=round(rel(y_1p_bf16, y_ref), 5),
            tz_rel_f1_bf16=round(rel(y_f1_bf16, y_ref), 5),
            tz_rel_f0_bf16=round(rel(y_f0_bf16, y_ref), 5),
            zp_mu_over_std_med=round(float(ratiop.median()), 3),
            zp_mu_over_std_p99=round(float(ratiop.quantile(0.99)), 3),
            zp_mu_over_std_max=round(float(ratiop.max()), 3),
            pb_rel_stock=round(rel(pb_stock, pb_ref), 5),
            pb_rel_f1_bf16=round(rel(pb_f1, pb_ref), 5),
            pb_rel_f1_1p=round(rel(pb_f1_1p, pb_ref), 5),
            pb_rel_f0_bf16=round(rel(pb_f0, pb_ref), 5),
            pb_rel_f0_1p=round(rel(pb_f0_1p, pb_ref), 5),
        )
        evals.append(rec)
        print(json.dumps(rec), flush=True)

    summary = dict(
        tz_gamma_min=min(x[1] for x in tz_stats),
        tz_gamma_max=max(x[2] for x in tz_stats),
        pb_gamma_min=min(x[1] for x in pb_stats),
        pb_gamma_max=max(x[2] for x in pb_stats),
        evals=evals,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["abl", "stats"], required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.mode == "abl":
        run_abl(Path(a.out))
    else:
        run_stats(Path(a.out))


if __name__ == "__main__":
    main()
