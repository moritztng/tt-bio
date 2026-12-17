#!/usr/bin/env python3
"""Kill-test probe for Pairformer single-track AttentionPairBias (#14,#17,#24,#25,#27,#29,#30,#32,#33,#39,#44)
and Transition(s) (#11,#23,#34,#37,#38) on Galaxy .33 (S=512, C_s=384, H=16, head_dim=24).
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
    d = a.double() - ref.double()
    return float(d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def max_abs(a, ref):
    return float((a.double() - ref.double()).abs().max())


def time_modes(dev, fns: dict, reps: int = 8, inner: int = 20):
    import ttnn
    from clocksample import during

    names = list(fns.keys())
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
                samples[k].append((time.perf_counter_ns() - t0) / 1e6 / inner)

    return {k: round(statistics.median(v), 4) for k, v in samples.items()}, clk.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--Cs", type=int, default=384)
    ap.add_argument("--H", type=int, default=16)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--inner", type=int, default=20)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    torch.set_grad_enabled(False)
    import tt_bio.boltz2 as boltz2
    import tt_bio.tenstorrent as T

    dev = T.get_device()
    S, Cs, H = args.S, args.Cs, args.H
    hd = Cs // H  # 24
    phd = 32      # padded head dim

    g = torch.Generator().manual_seed(123)
    def rand(*sh):
        return torch.randn(*sh, generator=g, dtype=torch.float32)

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        base_ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        cfg = T.trunk_compute_kernel_config(base_ckc)

        # Build AttentionPairBias module matching Boltz-2 Pairformer
        w = {
            "proj_q.weight": (rand(Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "proj_q.bias": (0.1 * rand(Cs)).bfloat16().float(),
            "proj_k.weight": (rand(Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "proj_v.weight": (rand(Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "proj_g.weight": (rand(Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "proj_o.weight": (rand(Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "proj_z.0.weight": (1.0 + 0.1 * rand(128)).bfloat16().float(),
            "proj_z.0.bias": (0.1 * rand(128)).bfloat16().float(),
            "proj_z.1.weight": (rand(H, 128) / (128 ** 0.5)).bfloat16().float(),
        }
        apb = T.AttentionPairBias(hd, H, True, False, w, cfg, scale_pair_bias=True)
        # Ensure cat_w is built (with apb_cat / dit_qkvf)
        cat_w = apb._cat_weights()
        assert cat_w is not None, "cat_w is None"
        g_cat, o_cat = cat_w

        s_t = rand(1, S, Cs).bfloat16().float()
        # Bias already scaled by sqrt(hd) as scale_pair_bias=True produces
        bias_t = (rand(1, H, S, S) * 2.0 * (hd ** 0.5)).bfloat16().float()

        # Float64 reference for single-track APB (given precomputed scaled bias_t)
        sd = s_t.double()
        q_ref = (sd @ w["proj_q.weight"].t().double() + w["proj_q.bias"].double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        k_ref = (sd @ w["proj_k.weight"].t().double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        v_ref = (sd @ w["proj_v.weight"].t().double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        logits_ref = (q_ref @ k_ref.transpose(-2, -1) + bias_t.double()) * (hd ** -0.5)
        probs_ref = torch.softmax(logits_ref, dim=-1)
        o_ref = (probs_ref @ v_ref).permute(0, 2, 1, 3).reshape(1, S, Cs)
        g_ref = torch.sigmoid(sd @ w["proj_g.weight"].t().double())
        out_ref = (o_ref * g_ref) @ w["proj_o.weight"].t().double()

        s_dram = ttnn.from_torch(s_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        s_l1 = ttnn.from_torch(s_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                               device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        bias_dram = ttnn.from_torch(bias_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        bias_l1 = ttnn.from_torch(bias_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                  device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)

        # Arm A: current default unfused path (bias_precomputed=True)
        def run_default(s_in, b_in):
            return apb(s_in, b_in, bias_precomputed=True)

        # Arm B: _sdpa32_fused bf16 (HiFi4 or HiFi3), qkv in L1, o in L1, g in L1, bias in DRAM or L1
        def run_qkvf(s_in, b_in, qkv_l1=True, o_l1=True, g_l1=True, ckc=None):
            mc_q = ttnn.L1_MEMORY_CONFIG if qkv_l1 else ttnn.DRAM_MEMORY_CONFIG
            mc_o = ttnn.L1_MEMORY_CONFIG if o_l1 else None
            mc_g = ttnn.L1_MEMORY_CONFIG if g_l1 else None
            qkv = ttnn.linear(s_in, apb.qkv_weight, bias=apb.qkv_bias,
                              compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                              memory_config=mc_q)
            o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), b_in, hd ** -0.5, H,
                                out_dtype=ttnn.bfloat16, ckc=ckc, memory_config=mc_o)
            ttnn.deallocate(qkv)
            o = ttnn.reshape(o, (1, S, H * phd))
            gv = ttnn.linear(s_in, g_cat, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                             **({"memory_config": mc_g} if mc_g is not None else {}))
            if o_l1 and g_l1:
                o = ttnn.multiply_(o, gv, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
            else:
                o2 = ttnn.multiply(o, gv, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
                ttnn.deallocate(o)
                o = o2
            ttnn.deallocate(gv)
            out = ttnn.linear(o, o_cat, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN)
            ttnn.deallocate(o)
            return out

        # Check accuracy against float64!
        ckc_h3 = (ttnn.MathFidelity.HiFi3, False, True, False)
        y_def = run_default(s_dram, bias_dram)
        y_qkvf_h4 = run_qkvf(s_l1, bias_l1, ckc=T._SDPA32_CKC)
        y_qkvf_h3 = run_qkvf(s_l1, bias_l1, ckc=ckc_h3)
        y_qkvf_h2 = run_qkvf(s_l1, bias_l1, ckc=T._DIT_QKVF_CKC)

        h_def = ttnn.to_torch(y_def).reshape(1, S, Cs)
        h_h4 = ttnn.to_torch(y_qkvf_h4).reshape(1, S, Cs)
        h_h3 = ttnn.to_torch(y_qkvf_h3).reshape(1, S, Cs)
        h_h2 = ttnn.to_torch(y_qkvf_h2).reshape(1, S, Cs)
        for t in (y_def, y_qkvf_h4, y_qkvf_h3, y_qkvf_h2):
            ttnn.deallocate(t)

        acc = {
            "def_rel64": round(rel_rms(h_def, out_ref), 6),
            "def_max64": round(max_abs(h_def, out_ref), 6),
            "qkvf_h4_rel64": round(rel_rms(h_h4, out_ref), 6),
            "qkvf_h4_max64": round(max_abs(h_h4, out_ref), 6),
            "qkvf_h3_rel64": round(rel_rms(h_h3, out_ref), 6),
            "qkvf_h3_max64": round(max_abs(h_h3, out_ref), 6),
            "qkvf_h2_rel64": round(rel_rms(h_h2, out_ref), 6),
            "qkvf_h2_max64": round(max_abs(h_h2, out_ref), 6),
            "h4_vs_def_rel": round(rel_rms(h_h4, h_def), 6),
        }
        print("SINGLE_APB_ACC:", json.dumps(acc, indent=2), flush=True)

        # Also check peaked logits (7XI5s stress test!)
        bias_peak = (rand(1, H, S, S) * 15.0 * (hd ** 0.5)).bfloat16().float()
        logits_pk = (q_ref @ k_ref.transpose(-2, -1) + bias_peak.double()) * (hd ** -0.5)
        o_pk_ref = (torch.softmax(logits_pk, dim=-1) @ v_ref).permute(0, 2, 1, 3).reshape(1, S, Cs)
        out_pk_ref = (o_pk_ref * g_ref) @ w["proj_o.weight"].t().double()
        bpk_l1 = ttnn.from_torch(bias_peak, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                 device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        y_pk_def = run_default(s_dram, bpk_l1)
        y_pk_h4 = run_qkvf(s_l1, bpk_l1, ckc=T._SDPA32_CKC)
        h_pk_def = ttnn.to_torch(y_pk_def).reshape(1, S, Cs)
        h_pk_h4 = ttnn.to_torch(y_pk_h4).reshape(1, S, Cs)
        ttnn.deallocate(y_pk_def); ttnn.deallocate(y_pk_h4); ttnn.deallocate(bpk_l1)
        acc_pk = {
            "pk_def_rel64": round(rel_rms(h_pk_def, out_pk_ref), 6),
            "pk_qkvf_h4_rel64": round(rel_rms(h_pk_h4, out_pk_ref), 6),
            "pk_qkvf_h4_vs_def": round(rel_rms(h_pk_h4, h_pk_def), 6),
        }
        print("SINGLE_APB_PEAK_ACC:", json.dumps(acc_pk, indent=2), flush=True)

        # Timing!
        def t_def_dram():
            o = run_default(s_dram, bias_dram); ttnn.deallocate(o)
        def t_def_bias_l1():
            o = run_default(s_dram, bias_l1); ttnn.deallocate(o)
        def t_qkvf_h4_dram_b():
            o = run_qkvf(s_l1, bias_dram, ckc=T._SDPA32_CKC); ttnn.deallocate(o)
        def t_qkvf_h4_l1_b():
            o = run_qkvf(s_l1, bias_l1, ckc=T._SDPA32_CKC); ttnn.deallocate(o)
        def t_qkvf_h2_l1_b():
            o = run_qkvf(s_l1, bias_l1, ckc=T._DIT_QKVF_CKC); ttnn.deallocate(o)

        med, clk = time_modes(dev, {
            "def_dram": t_def_dram,
            "def_bias_l1": t_def_bias_l1,
            "qkvf_h4_dram_b": t_qkvf_h4_dram_b,
            "qkvf_h4_l1_b": t_qkvf_h4_l1_b,
            "qkvf_h2_l1_b": t_qkvf_h2_l1_b,
        }, reps=args.reps, inner=args.inner)
        print("SINGLE_APB_MS:", json.dumps(med, indent=2), "CLK:", clk, flush=True)

        # Also time single-track Transition(s) + pre_norm_s
        wt = {
            "norm.weight": (1.0 + 0.1 * rand(Cs)).bfloat16().float(),
            "norm.bias": (0.1 * rand(Cs)).bfloat16().float(),
            "fc1.weight": (rand(4 * Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "fc2.weight": (rand(4 * Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "fc3.weight": (rand(Cs, 4 * Cs) / ((4 * Cs) ** 0.5)).bfloat16().float(),
        }
        tr_s = T.Transition(wt, cfg)
        pn_w = ttnn.from_torch((1.0 + 0.1 * rand(Cs)).bfloat16().float().reshape(1, Cs),
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        pn_b = ttnn.from_torch((0.1 * rand(Cs)).bfloat16().float().reshape(1, Cs),
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def t_pre_norm_dram():
            o = ttnn.layer_norm(s_dram, weight=pn_w, bias=pn_b, epsilon=1e-5, compute_kernel_config=cfg)
            ttnn.deallocate(o)
        def t_pre_norm_l1():
            o = ttnn.layer_norm(s_dram, weight=pn_w, bias=pn_b, epsilon=1e-5, compute_kernel_config=cfg,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(o)
        def t_tr_s_dram():
            o = tr_s(s_dram); ttnn.deallocate(o)
        def t_tr_s_l1():
            x = ttnn.layer_norm(s_dram, weight=tr_s.norm_weight, bias=tr_s.norm_bias, epsilon=1e-5,
                                compute_kernel_config=cfg, memory_config=ttnn.L1_MEMORY_CONFIG)
            h1 = ttnn.linear(x, tr_s.fc1_weight, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                             activation="silu", memory_config=ttnn.L1_MEMORY_CONFIG)
            h2 = ttnn.linear(x, tr_s.fc2_weight, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                             memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(x)
            h1 = ttnn.multiply_(h1, h2)
            ttnn.deallocate(h2)
            o = ttnn.linear(h1, tr_s.fc3_weight, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN)
            ttnn.deallocate(h1)
            ttnn.deallocate(o)

        med_s, clk_s = time_modes(dev, {
            "pre_norm_s_dram": t_pre_norm_dram,
            "pre_norm_s_l1": t_pre_norm_l1,
            "tr_s_dram": t_tr_s_dram,
            "tr_s_l1": t_tr_s_l1,
        }, reps=args.reps, inner=args.inner)
        print("SINGLE_TR_MS:", json.dumps(med_s, indent=2), "CLK:", clk_s, flush=True)

        if args.out:
            Path(args.out).write_text(json.dumps({
                "acc": acc, "acc_pk": acc_pk, "apb_ms": med, "apb_clk": clk,
                "tr_ms": med_s, "tr_clk": clk_s,
            }, indent=2) + "\n")
    print("DONE_SINGLE", flush=True)


if __name__ == "__main__":
    main()
