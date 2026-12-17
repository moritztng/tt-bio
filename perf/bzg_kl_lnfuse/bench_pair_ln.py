"""Benchmark + float64 parity + multi-size verification for tt_bio.pair_ln."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf"):
    sys.path.insert(0, str(p))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
from clocksample import during  # noqa: E402
from tt_bio import boltz2  # noqa: E402
from tt_bio import mm_generic as MG  # noqa: E402
from tt_bio import pair_ln as PL  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402


def rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    d = (a.double() - b.double())
    return float(d.pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt().clamp_min(1e-12))


def max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).abs().max())


def ln_ref64(x, g, b, eps=1e-5):
    xd = x.double()
    m = xd.mean(dim=-1, keepdim=True)
    v = (xd - m).pow(2).mean(dim=-1, keepdim=True)
    return (xd - m) * torch.rsqrt(v + eps) * g.double() + b.double()


def time_modes(dev, modes: dict, reps: int = 8, inner: int = 20):
    for fn in modes.values():
        fn()
    ttnn.synchronize_device(dev)
    res = {k: [] for k in modes}
    with during(period=0.25) as clk:
        for _ in range(reps):
            for k, fn in modes.items():
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(inner):
                    fn()
                ttnn.synchronize_device(dev)
                res[k].append((time.perf_counter() - t0) * 1000.0 / inner)
    med = {k: round(sorted(v)[len(v) // 2], 4) for k, v in res.items()}
    return med, clk.summary()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=str, default="")
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--inner", type=int, default=20)
    args = ap.parse_args()

    out_data = {}
    dev = T.get_device()
    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL)):
        grid = tuple(T.COMPUTE_GRID_MAIN)
        cfg_h3 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        ckc_h3 = MG.ckc_args(cfg_h3)
        ckc_h4 = (ttnn.MathFidelity.HiFi4, False, True, False)

        # 1. Multi-size correctness & float64 parity for pair_ln and pair_ln_proj_hm
        parity = {}
        for S in (256, 384, 512, 768):
            g = torch.Generator().manual_seed(S + 17)
            K = 128
            H = 16
            x_h = (torch.randn(1, S, S, K, generator=g) * 5.0 + 2.0).bfloat16().float()
            gm_h = (1.0 + 0.1 * torch.randn(K, generator=g)).bfloat16().float()
            bt_h = (0.1 * torch.randn(K, generator=g)).bfloat16().float()
            w_h = (torch.randn(K, H, generator=g) / (K ** 0.5)).bfloat16().float()

            y_ln_ref = ln_ref64(x_h, gm_h, bt_h)
            y_hm_ref = (y_ln_ref @ w_h.double()).permute(0, 3, 1, 2)

            x_t = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            gm_t = ttnn.from_torch(gm_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            bt_t = ttnn.from_torch(bt_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w_t = ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            # Stock LN
            y_st = ttnn.layer_norm(x_t, weight=gm_t, bias=bt_t, epsilon=1e-5, compute_kernel_config=cfg_h3)
            h_st = ttnn.to_torch(y_st).reshape(1, S, S, K)
            ttnn.deallocate(y_st)

            # pair_ln (L1 if S <= 512 else DRAM)
            mc_ln = ttnn.L1_MEMORY_CONFIG if S <= 512 else ttnn.DRAM_MEMORY_CONFIG
            y_pl = PL.pair_ln(x_t, gm_t, bt_t, grid, memory_config=mc_ln)
            assert y_pl is not None, f"pair_ln declined at S={S}"
            h_pl = ttnn.to_torch(y_pl).reshape(1, S, S, K)
            ttnn.deallocate(y_pl)

            # pair_ln_proj_hm (H=16, rank4=True, L1)
            y_hm = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc_h3, grid,
                                      memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
            assert y_hm is not None, f"pair_ln_proj_hm declined at S={S}"
            h_hm = ttnn.to_torch(y_hm).reshape(1, H, S, S)
            ttnn.deallocate(y_hm)

            # Also test H=8, rank4=False (PWA) at S=512
            pwa_rel = None
            if S == 512:
                w8_h = w_h[:, :8].contiguous()
                w8_t = ttnn.from_torch(w8_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                y8_ref = (y_ln_ref.squeeze(0) @ w8_h.double()).permute(2, 0, 1)
                xr = ttnn.reshape(x_t, (S, S, K))
                y8 = PL.pair_ln_proj_hm(xr, gm_t, bt_t, w8_t, ckc_h3, grid,
                                        memory_config=ttnn.L1_MEMORY_CONFIG, rank4=False)
                assert y8 is not None, "pair_ln_proj_hm PWA declined"
                h8 = ttnn.to_torch(y8).reshape(8, S, S)
                pwa_rel = round(rel_rms(h8, y8_ref), 6)
                ttnn.deallocate(y8); ttnn.deallocate(w8_t)

            parity[str(S)] = {
                "stock_ln_rel64": round(rel_rms(h_st, y_ln_ref), 6),
                "pair_ln_rel64": round(rel_rms(h_pl, y_ln_ref), 6),
                "pair_ln_max64": round(max_abs(h_pl, y_ln_ref), 6),
                "hm16_rel64": round(rel_rms(h_hm, y_hm_ref), 6),
                "hm16_max64": round(max_abs(h_hm, y_hm_ref), 6),
                "pwa8_rel64": pwa_rel,
            }
            for t in (x_t, gm_t, bt_t, w_t):
                ttnn.deallocate(t)
        print("PARITY:", json.dumps(parity, indent=2), flush=True)
        out_data["parity"] = parity

        # 2. Timing sweep at S=512, K=128, H=16
        S, K, H = 512, 128, 16
        g = torch.Generator().manual_seed(42)
        x_t = ttnn.from_torch(torch.randn(1, S, S, K, generator=g).bfloat16().float(),
                              dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        gm_t = ttnn.from_torch((1.0 + 0.1 * torch.randn(1, K, generator=g)).bfloat16().float(),
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        bt_t = ttnn.from_torch((0.1 * torch.randn(1, K, generator=g)).bfloat16().float(),
                               dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w_t = ttnn.from_torch((torch.randn(K, H, generator=g) / (K ** 0.5)).bfloat16().float(),
                              dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        def t_stock_ln_l1():
            o = ttnn.layer_norm(x_t, weight=gm_t, bias=bt_t, epsilon=1e-5, compute_kernel_config=cfg_h3,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(o)

        def make_pln(rp, wb):
            def fn():
                PL.R_PACE = rp
                PL.W_BATCH = wb
                o = PL.pair_ln(x_t, gm_t, bt_t, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(o)
            return fn

        ln_modes = {
            "stock_ln_l1": t_stock_ln_l1,
            "pair_ln_rp0_wb4": make_pln(0, 4),
            "pair_ln_rp1_wb4": make_pln(1, 4),
            "pair_ln_rp2_wb4": make_pln(2, 4),
            "pair_ln_rp4_wb4": make_pln(4, 4),
            "pair_ln_rp1_wb1": make_pln(1, 1),
        }
        med_ln, clk_ln = time_modes(dev, ln_modes, reps=args.reps, inner=args.inner)
        print("PAIR_LN_MS:", json.dumps(med_ln, indent=2), "CLK:", clk_ln, flush=True)
        out_data["pair_ln_ms"] = med_ln
        out_data["pair_ln_clk"] = clk_ln

        def t_apb_def_3ops():
            z, in_l1 = T._l1_layer_norm(x_t, 1.0, T._PAIR_L1_CONSUMER_RESERVE,
                                         weight=gm_t, bias=bt_t, epsilon=1e-5,
                                         compute_kernel_config=T.ln_compute_kernel_config(cfg_h3))
            zb = T._narrow_proj_linear(z, w_t, cfg_h3, z.dtype, l1_out=in_l1)
            ttnn.deallocate(z)
            b = ttnn.permute(zb, (0, 3, 1, 2))
            ttnn.deallocate(zb)
            ttnn.deallocate(b)

        def make_hm(rp, us, mc, ckc):
            def fn():
                PL.R_PACE = rp
                PL.HM_U_STRIDE = us
                PL.W_BATCH = 4
                o = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc, grid, memory_config=mc, rank4=True)
                ttnn.deallocate(o)
            return fn

        hm_modes = {
            "apb_def_3ops": t_apb_def_3ops,
            "hm_l1_rp0_u1_h3": make_hm(0, 1, ttnn.L1_MEMORY_CONFIG, ckc_h3),
            "hm_l1_rp1_u1_h3": make_hm(1, 1, ttnn.L1_MEMORY_CONFIG, ckc_h3),
            "hm_l1_rp1_u17_h3": make_hm(1, 17, ttnn.L1_MEMORY_CONFIG, ckc_h3),
            "hm_l1_rp2_u17_h3": make_hm(2, 17, ttnn.L1_MEMORY_CONFIG, ckc_h3),
            "hm_l1_rp1_u17_h4": make_hm(1, 17, ttnn.L1_MEMORY_CONFIG, ckc_h4),
            "hm_dram_rp1_u17_h3": make_hm(1, 17, ttnn.DRAM_MEMORY_CONFIG, ckc_h3),
        }
        med_hm, clk_hm = time_modes(dev, hm_modes, reps=args.reps, inner=args.inner)
        print("PAIR_LN_HM_MS:", json.dumps(med_hm, indent=2), "CLK:", clk_hm, flush=True)
        out_data["pair_ln_hm_ms"] = med_hm
        out_data["pair_ln_hm_clk"] = clk_hm

        if args.out:
            Path(args.out).write_text(json.dumps(out_data, indent=2) + "\n")
    print("DONE_BENCH_PAIR_LN", flush=True)


if __name__ == "__main__":
    main()
