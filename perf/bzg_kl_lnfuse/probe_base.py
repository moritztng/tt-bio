#!/usr/bin/env python3
"""Baseline op timing + float64 accuracy diagnostics for bzg-kl-lnfuse on Galaxy .33 (S=512, C=128).

Measures on current origin/main:
  1. Transition layer_norm (#7, 288/fold): DRAM->L1 vs DRAM->DRAM, plus full Transition vs ws_ln_resid
  2. APB _pair_bias (#9 + #12 + #18, 256/fold + 16 PWA): stage split + triatt_ln.ln_proj (apb_ln) on PR #57
  3. Float64 accuracy diagnostics for ttnn.layer_norm vs ln_prologue / apb_ln on N(0,1) AND large-scale pair N(5,25)
  4. Single-track AttentionPairBias (non-_pair_bias) + Transition(s) (256/fold)
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf"):
    sys.path.insert(0, str(p))


def rel_rms(a, ref):
    d = (a.double() - ref.double())
    return float(d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def max_abs(a, ref):
    return float((a.double() - ref.double()).abs().max())


def time_modes(dev, fns: dict, reps: int = 8, inner: int = 12):
    import ttnn
    from clocksample import during

    names = list(fns.keys())
    # Warmup every mode once
    for k in names:
        fns[k]()
    ttnn.synchronize_device(dev)

    samples = {k: [] for k in names}
    with during(period=0.25) as clk:
        for r in range(reps):
            order = names if r % 2 == 0 else names[::-1]
            for k in order:
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                for _ in range(inner):
                    fns[k]()
                ttnn.synchronize_device(dev)
                dt = (time.perf_counter_ns() - t0) / 1e6 / inner
                samples[k].append(dt)

    med = {k: round(statistics.median(v), 4) for k, v in samples.items()}
    return med, clk.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--C", type=int, default=128)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--inner", type=int, default=12)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    torch.set_grad_enabled(False)
    import tt_bio.boltz2 as boltz2
    import tt_bio.mm_generic as MG
    import tt_bio.pair_swiglu_ws as PWS
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TLN

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    S, C = args.S, args.C
    H_APB = 16
    H_TRANS = 4 * C

    g = torch.Generator().manual_seed(42)
    def rand(*sh):
        return torch.randn(*sh, generator=g, dtype=torch.float32)

    results = {"S": S, "C": C, "grid": list(grid)}

    # --- 1. Accuracy diagnostic: ttnn.layer_norm vs ln_prologue/apb_ln on N(0,1) and N(5,25) ---
    acc = {}
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        base_ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        cfg = T.trunk_compute_kernel_config(base_ckc)
        ln_ckc = T.ln_compute_kernel_config(cfg)

        ln_w_t = (1.0 + 0.2 * rand(C)).bfloat16().float()
        ln_b_t = (0.1 * rand(C)).bfloat16().float()
        zw_t = (rand(C, H_APB) / (C ** 0.5)).bfloat16().float()

        ln_w = ttnn.from_torch(ln_w_t.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ln_b = ttnn.from_torch(ln_b_t.reshape(1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        zw = ttnn.from_torch(zw_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        for dist_name, shift, scale in (("unit", 0.0, 1.0), ("pair_large", 5.0, 25.0)):
            z_t = (shift + scale * rand(1, S, S, C)).bfloat16().float()
            # Float64 reference
            zd = z_t.double()
            mu = zd.mean(dim=-1, keepdim=True)
            var = ((zd - mu) ** 2).mean(dim=-1, keepdim=True)
            zn_ref = (zd - mu) * torch.rsqrt(var + 1e-5) * ln_w_t.double() + ln_b_t.double()
            bias_ref = (zn_ref @ zw_t.double()).permute(0, 3, 1, 2).contiguous()

            z_tt = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                   device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            # ttnn.layer_norm -> L1
            zn_tt, in_l1 = T._l1_layer_norm(z_tt, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                            weight=ln_w, bias=ln_b, epsilon=1e-5,
                                            compute_kernel_config=ln_ckc)
            zb_tt = T._narrow_proj_linear(zn_tt, zw, cfg, zn_tt.dtype, l1_out=in_l1)
            zn_h = ttnn.to_torch(zn_tt).reshape(1, S, S, C)
            ttnn.deallocate(zn_tt)
            y_def_tt = ttnn.permute(zb_tt, (0, 3, 1, 2))
            ttnn.deallocate(zb_tt)
            y_def = ttnn.to_torch(y_def_tt).reshape(1, H_APB, S, S)
            ttnn.deallocate(y_def_tt)

            # apb_ln (triatt_ln.ln_proj)
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                zr = ttnn.reshape(z_tt, (S, S, C))
                zb_apb = TLN.ln_proj(zr, ln_w, ln_b, zw, MG.ckc_args(cfg), grid)
                zb_apb4 = ttnn.reshape(zb_apb, (1, S, S, H_APB))
                y_apb_tt = ttnn.permute(zb_apb4, (0, 3, 1, 2))
                ttnn.deallocate(zb_apb)
                y_apb = ttnn.to_torch(y_apb_tt).reshape(1, H_APB, S, S)
                ttnn.deallocate(y_apb_tt)

                # Also test apb_ln with HiFi4 ckc
                zb_apb4_h4 = TLN.ln_proj(zr, ln_w, ln_b, zw, MG.ckc_args(base_ckc), grid)
                y_apb_h4_tt = ttnn.permute(ttnn.reshape(zb_apb4_h4, (1, S, S, H_APB)), (0, 3, 1, 2))
                ttnn.deallocate(zb_apb4_h4)
                y_apb_h4 = ttnn.to_torch(y_apb_h4_tt).reshape(1, H_APB, S, S)
                ttnn.deallocate(y_apb_h4_tt)

            ttnn.deallocate(z_tt)
            acc[dist_name] = {
                "ttnn_ln_rel64": round(rel_rms(zn_h, zn_ref), 6),
                "ttnn_ln_max64": round(max_abs(zn_h, zn_ref), 6),
                "def_bias_rel64": round(rel_rms(y_def, bias_ref), 6),
                "def_bias_max64": round(max_abs(y_def, bias_ref), 6),
                "apb_ln_h3_rel64": round(rel_rms(y_apb, bias_ref), 6),
                "apb_ln_h3_max64": round(max_abs(y_apb, bias_ref), 6),
                "apb_ln_h3_vs_def_rel": round(rel_rms(y_apb, y_def), 6),
                "apb_ln_h4_rel64": round(rel_rms(y_apb_h4, bias_ref), 6),
                "apb_ln_h4_max64": round(max_abs(y_apb_h4, bias_ref), 6),
                "apb_ln_h4_vs_def_rel": round(rel_rms(y_apb_h4, y_def), 6),
                "apb_ln_in_l1": in_l1,
            }
        results["apb_acc"] = acc
        print("APB_ACC:", json.dumps(acc, indent=2), flush=True)

        # --- 2. APB _pair_bias timing breakdown ---
        z_t = (5.0 + 25.0 * rand(1, S, S, C)).bfloat16().float()
        z_tt = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # Pre-allocate L1 z_norm and L1 zb for isolated stage timings
        zn_l1, _ = T._l1_layer_norm(z_tt, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                    weight=ln_w, bias=ln_b, epsilon=1e-5, compute_kernel_config=ln_ckc)
        zb_l1 = T._narrow_proj_linear(zn_l1, zw, cfg, zn_l1.dtype, l1_out=True)

        def fn_apb_def():
            zn, il = T._l1_layer_norm(z_tt, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                      weight=ln_w, bias=ln_b, epsilon=1e-5, compute_kernel_config=ln_ckc)
            zb = T._narrow_proj_linear(zn, zw, cfg, zn.dtype, l1_out=il)
            ttnn.deallocate(zn)
            o = ttnn.permute(zb, (0, 3, 1, 2))
            ttnn.deallocate(zb)
            ttnn.deallocate(o)

        def fn_apb_ln_only():
            zn, _ = T._l1_layer_norm(z_tt, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                     weight=ln_w, bias=ln_b, epsilon=1e-5, compute_kernel_config=ln_ckc)
            ttnn.deallocate(zn)

        def fn_apb_ln_dram():
            zn = ttnn.layer_norm(z_tt, weight=ln_w, bias=ln_b, epsilon=1e-5,
                                 compute_kernel_config=ln_ckc, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            ttnn.deallocate(zn)

        def fn_apb_proj_only():
            zb = T._narrow_proj_linear(zn_l1, zw, cfg, zn_l1.dtype, l1_out=True)
            ttnn.deallocate(zb)

        def fn_apb_perm_only():
            o = ttnn.permute(zb_l1, (0, 3, 1, 2))
            ttnn.deallocate(o)

        def fn_apb_fused_h3():
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                zr = ttnn.reshape(z_tt, (S, S, C))
                zb = TLN.ln_proj(zr, ln_w, ln_b, zw, MG.ckc_args(cfg), grid)
                o = ttnn.permute(ttnn.reshape(zb, (1, S, S, H_APB)), (0, 3, 1, 2))
                ttnn.deallocate(zb)
                ttnn.deallocate(o)

        def fn_apb_fused_h3_noperm():
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"apb_ln"}):
                zr = ttnn.reshape(z_tt, (S, S, C))
                zb = TLN.ln_proj(zr, ln_w, ln_b, zw, MG.ckc_args(cfg), grid)
                ttnn.deallocate(zb)

        # Free zn_l1/zb_l1 before full-chain timings that need L1!
        med_iso, clk_iso = time_modes(dev, {
            "proj_l1_to_l1": fn_apb_proj_only,
            "perm_l1_to_dram": fn_apb_perm_only,
        }, reps=args.reps, inner=args.inner)
        ttnn.deallocate(zb_l1)
        ttnn.deallocate(zn_l1)

        med_apb, clk_apb = time_modes(dev, {
            "apb_default_3ops": fn_apb_def,
            "apb_l1_ln": fn_apb_ln_only,
            "apb_dram_ln": fn_apb_ln_dram,
            "apb_ln_h3_plus_perm": fn_apb_fused_h3,
            "apb_ln_h3_only": fn_apb_fused_h3_noperm,
        }, reps=args.reps, inner=args.inner)
        results["apb_ms"] = {**med_apb, **med_iso}
        results["apb_clk"] = clk_apb
        print("APB_MS:", json.dumps(results["apb_ms"], indent=2), "CLK:", clk_apb, flush=True)

        # --- 3. Transition (#7 LN + #6 pair_swiglu_ws) vs ws_ln_resid ---
        w1_t = (rand(C, H_TRANS) / (C ** 0.5)).bfloat16().float()
        w2_t = (rand(C, H_TRANS) / (C ** 0.5)).bfloat16().float()
        w3_t = (rand(H_TRANS, C) / (H_TRANS ** 0.5)).bfloat16().float()
        parts_b8 = PWS.weights(w1_t, w2_t, w3_t, dev, dtype=ttnn.bfloat8_b)

        # Accuracy check on Transition: separate LN(L1)+ws vs ws_ln_resid (HiFi2) vs ws_ln_resid (LN_FIDELITY=HiFi4)
        zd = z_t.double()
        mu = zd.mean(dim=-1, keepdim=True)
        var = ((zd - mu) ** 2).mean(dim=-1, keepdim=True)
        xn_ref = (zd - mu) * torch.rsqrt(var + 1e-5) * ln_w_t.double() + ln_b_t.double()
        a1 = xn_ref @ w1_t.double()
        a2 = xn_ref @ w2_t.double()
        tr_ref = zd + ((a1 * torch.sigmoid(a1)) * a2) @ w3_t.double()

        def run_tr_arm(extra_levers=(), extra_defines=()):
            z_c = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                  device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | set(extra_levers)):
                if extra_defines:
                    PWS.pair_swiglu(z_c, *parts_b8[0], ttnn.MathFidelity.HiFi2,
                                    defines=extra_defines, ln=(ln_w, ln_b, 1e-5),
                                    pack_silu=True, resid=z_c)
                    out_t = z_c
                else:
                    out_t = T.ws_swiglu(z_c, ln_w, ln_b, cfg, parts_b8, resid=z_c)
            h = ttnn.to_torch(out_t).reshape(1, S, S, C)
            ttnn.deallocate(z_c)
            return h

        h_sep = run_tr_arm()
        h_wln = run_tr_arm(("ws_ln_resid",))
        h_wln_h4 = run_tr_arm(("ws_ln_resid",), extra_defines=(
            ("LN_FIDELITY", "MathFidelity::HiFi4"), ("LN_RFID", "MathFidelity::HiFi2"), ("LN_BLK", "4")))
        results["trans_acc"] = {
            "sep_rel64": round(rel_rms(h_sep, tr_ref), 6),
            "sep_upd_rel64": round(rel_rms(h_sep - z_t, tr_ref - zd), 6),
            "ws_ln_h2_rel64": round(rel_rms(h_wln, tr_ref), 6),
            "ws_ln_h2_upd_rel64": round(rel_rms(h_wln - z_t, tr_ref - zd), 6),
            "ws_ln_h4_rel64": round(rel_rms(h_wln_h4, tr_ref), 6),
            "ws_ln_h4_upd_rel64": round(rel_rms(h_wln_h4 - z_t, tr_ref - zd), 6),
        }
        print("TRANS_ACC:", json.dumps(results["trans_acc"], indent=2), flush=True)

        # Timing Transition arms (using a scratch resid so z_tt stays finite!)
        z_res = ttnn.from_torch(z_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        # Note: in-place resid over 12 iters on random weights can grow; pass resid_src=z_tt -> out=z_res OR use tiny weights!
        w3_tiny = (w3_t * 1e-3).bfloat16().float()
        parts_b8_t = PWS.weights(w1_t, w2_t, w3_tiny, dev, dtype=ttnn.bfloat8_b)

        def fn_tr_ln_l1():
            xn = ttnn.layer_norm(z_tt, weight=ln_w, bias=ln_b, epsilon=1e-5,
                                 compute_kernel_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(xn)

        def fn_tr_sep():
            T.ws_swiglu(z_res, ln_w, ln_b, cfg, parts_b8_t, resid=z_res)

        def fn_tr_wln_h2():
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"ws_ln_resid"}):
                T.ws_swiglu(z_res, ln_w, ln_b, cfg, parts_b8_t, resid=z_res)

        def fn_tr_wln_h4_blk4():
            PWS.pair_swiglu(z_res, *parts_b8_t[0], ttnn.MathFidelity.HiFi2,
                            defines=(("LN_FIDELITY", "MathFidelity::HiFi4"),
                                     ("LN_RFID", "MathFidelity::HiFi2"),
                                     ("LN_BLK", "4")),
                            ln=(ln_w, ln_b, 1e-5), pack_silu=True, resid=z_res)

        med_tr, clk_tr = time_modes(dev, {
            "tr_ln_l1_only": fn_tr_ln_l1,
            "tr_sep_total": fn_tr_sep,
            "tr_ws_ln_h2_blk1": fn_tr_wln_h2,
            "tr_ws_ln_h4_blk4": fn_tr_wln_h4_blk4,
        }, reps=args.reps, inner=args.inner)
        results["trans_ms"] = med_tr
        results["trans_clk"] = clk_tr
        print("TRANS_MS:", json.dumps(med_tr, indent=2), "CLK:", clk_tr, flush=True)

        ttnn.deallocate(z_res)
        ttnn.deallocate(z_tt)
        for p in (parts_b8, parts_b8_t):
            for a, b in p:
                ttnn.deallocate(a); ttnn.deallocate(b)
        ttnn.deallocate(ln_w); ttnn.deallocate(ln_b); ttnn.deallocate(zw)

    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=2) + "\n")
    print("DONE_PROBE", flush=True)


if __name__ == "__main__":
    main()
