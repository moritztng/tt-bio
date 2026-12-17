#!/usr/bin/env python3
"""Sweep single-track APB (_sdpa32_fused q_chunk=128 vs 256, seq_mask folding, multi-size L1)
and Transition(s) decomposition on Galaxy .33.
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


def time_modes(dev, fns: dict, reps: int = 6, inner: int = 20):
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
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    torch.set_grad_enabled(False)
    from tt_bio import boltz2, tenstorrent as T

    dev = T.get_device()
    S, Cs, H = 512, 384, 16
    hd, phd = Cs // H, 32
    g = torch.Generator().manual_seed(123)
    rand = lambda *sh: torch.randn(*sh, generator=g, dtype=torch.float32)  # noqa: E731

    out_data = {}
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        base_ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        cfg = T.trunk_compute_kernel_config(base_ckc)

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
        g_cat, o_cat = apb._cat_weights()

        s_h = rand(1, S, Cs).bfloat16().float()
        b_h = (rand(1, H, S, S) * 2.0 * (hd ** 0.5)).bfloat16().float()
        # seq_mask for 490 real tokens, 22 masked tokens
        sm_h = torch.zeros(1, 1, 1, S, dtype=torch.float32)
        sm_h[..., 490:] = -1e4
        sm_h = sm_h.bfloat16().float()

        s_l1 = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        s_dr = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        b_l1 = ttnn.from_torch(b_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
        sm_dr = ttnn.from_torch(sm_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

        def run_qkvf(s_in, b_in, extra_levs=(), mask=None):
            with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | set(extra_levs)):
                qkv = ttnn.linear(s_in, apb.qkv_weight, bias=apb.qkv_bias,
                                  compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                                  memory_config=ttnn.L1_MEMORY_CONFIG)
                bm = b_in
                owned = False
                if mask is not None:
                    bm = ttnn.add(b_in, mask, memory_config=b_in.memory_config())
                    owned = True
                o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), bm, hd ** -0.5, H,
                                    out_dtype=ttnn.bfloat16, ckc=T._SDPA32_CKC,
                                    memory_config=ttnn.L1_MEMORY_CONFIG)
                if owned:
                    ttnn.deallocate(bm)
                ttnn.deallocate(qkv)
                o = ttnn.reshape(o, (1, S, H * phd))
                gv = ttnn.linear(s_in, g_cat, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)
                o = ttnn.multiply_(o, gv, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
                ttnn.deallocate(gv)
                out = ttnn.linear(o, o_cat, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN)
                ttnn.deallocate(o)
                return out

        # Check bit-exactness of q_chunk=128 (dit_qsplit) vs q_chunk=256!
        y256 = run_qkvf(s_l1, b_l1)
        y128 = run_qkvf(s_l1, b_l1, extra_levs=("dit_qsplit",))
        h256 = ttnn.to_torch(y256).reshape(1, S, Cs)
        h128 = ttnn.to_torch(y128).reshape(1, S, Cs)
        ttnn.deallocate(y256); ttnn.deallocate(y128)

        # Check masked parity vs float64!
        sd = s_h.double()
        q_r = (sd @ w["proj_q.weight"].t().double() + w["proj_q.bias"].double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        k_r = (sd @ w["proj_k.weight"].t().double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        v_r = (sd @ w["proj_v.weight"].t().double()).view(1, S, H, hd).permute(0, 2, 1, 3)
        lg = (q_r @ k_r.transpose(-2, -1) + b_h.double() + sm_h.double()) * (hd ** -0.5)
        o_r = (torch.softmax(lg, dim=-1) @ v_r).permute(0, 2, 1, 3).reshape(1, S, Cs)
        g_r = torch.sigmoid(sd @ w["proj_g.weight"].t().double())
        ref_m = (o_r * g_r) @ w["proj_o.weight"].t().double()

        ym_q = run_qkvf(s_l1, b_l1, extra_levs=("dit_qsplit",), mask=sm_dr)
        hm_q = ttnn.to_torch(ym_q).reshape(1, S, Cs)
        ttnn.deallocate(ym_q)
        b_copy = ttnn.clone(b_l1)
        ym_d = apb(s_dr, b_copy, seq_mask=sm_dr, bias_precomputed=True)
        hm_d = ttnn.to_torch(ym_d).reshape(1, S, Cs)
        ttnn.deallocate(ym_d); ttnn.deallocate(b_copy)

        out_data["q128_eq_q256"] = bool(torch.equal(h256, h128))
        out_data["q128_maxdiff"] = float((h256 - h128).abs().max())
        out_data["masked_def_rel64"] = round(rel_rms(hm_d[:, :490], ref_m[:, :490]), 6)
        out_data["masked_qkvf_rel64"] = round(rel_rms(hm_q[:, :490], ref_m[:, :490]), 6)
        print("CHECK:", json.dumps(out_data, indent=2), flush=True)

        # Timing q256 vs q128 (with s_l1 vs s_dr)
        med, clk = time_modes(dev, {
            "def_dram": lambda: ttnn.deallocate(apb(s_dr, b_l1, bias_precomputed=True)),
            "qkvf_q256_sl1": lambda: ttnn.deallocate(run_qkvf(s_l1, b_l1)),
            "qkvf_q128_sl1": lambda: ttnn.deallocate(run_qkvf(s_l1, b_l1, extra_levs=("dit_qsplit",))),
            "qkvf_q128_sdr": lambda: ttnn.deallocate(run_qkvf(s_dr, b_l1, extra_levs=("dit_qsplit",))),
            "qkvf_q128_q128": lambda: ttnn.deallocate(run_qkvf(s_l1, b_l1, extra_levs=("dit_q128",))),
        })
        print("APB_S_MS:", json.dumps(med, indent=2), "CLK:", clk, flush=True)
        out_data["apb_s_ms"] = med
        out_data["apb_s_clk"] = clk

        # Decompose Transition(s): why was tr_s_dram 0.0802 vs tr_s_l1 0.0571?
        wt = {
            "norm.weight": (1.0 + 0.1 * rand(Cs)).bfloat16().float(),
            "norm.bias": (0.1 * rand(Cs)).bfloat16().float(),
            "fc1.weight": (rand(4 * Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "fc2.weight": (rand(4 * Cs, Cs) / (Cs ** 0.5)).bfloat16().float(),
            "fc3.weight": (rand(Cs, 4 * Cs) / ((4 * Cs) ** 0.5)).bfloat16().float(),
        }
        tr_b8 = T.Transition(wt, cfg)
        with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) - {"transition_b8"}):
            tr_bf = T.Transition(wt, cfg)

        med_tr, clk_tr = time_modes(dev, {
            "tr_b8_call": lambda: ttnn.deallocate(tr_b8(s_dr)),
            "tr_bf_call": lambda: ttnn.deallocate(tr_bf(s_dr)),
        })
        print("TR_S_MS:", json.dumps(med_tr, indent=2), "CLK:", clk_tr, flush=True)
        out_data["tr_s_ms"] = med_tr
        out_data["tr_s_clk"] = clk_tr

        # Multi-size L1 check for APB (S=256, 320, 384, 448, 512, 768, 1024)
        sz_ok = {}
        for sz in (256, 320, 384, 448, 512, 768, 1024):
            ss = ttnn.from_torch(rand(1, sz, Cs).bfloat16().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            bb = ttnn.from_torch(rand(1, H, sz, sz).bfloat16().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
            if T.sdpa32_chunk(sz) is not None:
                with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"dit_qsplit"}):
                    qkv = ttnn.linear(ss, apb.qkv_weight, bias=apb.qkv_bias, compute_kernel_config=cfg, core_grid=T.CORE_GRID_MAIN, memory_config=ttnn.L1_MEMORY_CONFIG)
                    o = T._sdpa32_fused(ttnn.unsqueeze(qkv, 1), bb, hd ** -0.5, H, out_dtype=ttnn.bfloat16, ckc=T._SDPA32_CKC, memory_config=ttnn.L1_MEMORY_CONFIG)
                    ttnn.deallocate(qkv); ttnn.deallocate(o)
                sz_ok[str(sz)] = "qkvf_l1_ok"
            else:
                o = apb(ss, bb, bias_precomputed=True)
                ttnn.deallocate(o)
                sz_ok[str(sz)] = "unfused_l1_ok"
            ttnn.deallocate(ss); ttnn.deallocate(bb)
        print("MULTI_SIZE_APB:", json.dumps(sz_ok, indent=2), flush=True)
        out_data["multi_size_apb"] = sz_ok

        if args.out:
            Path(args.out).write_text(json.dumps(out_data, indent=2) + "\n")
    print("DONE_SWEEP_APB_S", flush=True)


if __name__ == "__main__":
    main()
