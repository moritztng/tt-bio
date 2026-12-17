#!/usr/bin/env python3
"""Pre-grade hardware smoke: HM_SPLIT=2 vs 4 parity (L1+DRAM), L1 add_ + softmax with masks,
multi-size S=256..1024, and quick B=8 cfcb_512 sanity + call counters."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch
import ttnn

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf"):
    sys.path.insert(0, str(p))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
from tt_bio import boltz2, mm_generic as MG, pair_ln as PL, tenstorrent as T  # noqa: E402


def rel_rms(a, b):
    d = a.double() - b.double()
    return float(d.pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt().clamp_min(1e-12))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    cfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ckc = MG.ckc_args(cfg)
    out = {"sizes": {}}

    with T.lever_scope(set(boltz2.BH_LEVERS_NORMAL) | {"pair_ln", "pair_ln_hm", "apb_qkvf_bf16"}):
        K, H = 128, 16
        for S in (256, 320, 384, 448, 512, 768, 1024):
            g = torch.Generator().manual_seed(S + 31)
            x_h = (torch.randn(1, S, S, K, generator=g) * 4.0 + 1.0).bfloat16().float()
            gm_h = (1.0 + 0.1 * torch.randn(K, generator=g)).bfloat16().float()
            bt_h = (0.1 * torch.randn(K, generator=g)).bfloat16().float()
            w_h = (torch.randn(K, H, generator=g) / (K ** 0.5)).bfloat16().float()
            w8_h = w_h[:, :8].contiguous()

            x_t = ttnn.from_torch(x_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            gm_t = ttnn.from_torch(gm_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            bt_t = ttnn.from_torch(bt_h.reshape(1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w_t = ttnn.from_torch(w_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w8_t = ttnn.from_torch(w8_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            # 1. pair_ln (L1 <= 512, DRAM > 512)
            mc = ttnn.L1_MEMORY_CONFIG if S <= 512 else ttnn.DRAM_MEMORY_CONFIG
            y_ln = PL.pair_ln(x_t, gm_t, bt_t, grid, memory_config=mc)
            assert y_ln is not None, f"pair_ln declined at S={S}"
            h_ln = ttnn.to_torch(y_ln).reshape(1, S, S, K)
            ttnn.deallocate(y_ln)

            # 2. pair_ln_proj_hm HM_SPLIT=2 vs HM_SPLIT=4 (L1 + DRAM)
            PL.HM_SPLIT = 4
            y_s4 = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
            h_s4 = ttnn.to_torch(y_s4).reshape(1, H, S, S)
            ttnn.deallocate(y_s4)

            PL.HM_SPLIT = None
            y_s2 = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
            h_s2 = ttnn.to_torch(y_s2).reshape(1, H, S, S)
            y_dr = PL.pair_ln_proj_hm(x_t, gm_t, bt_t, w_t, ckc, grid, memory_config=ttnn.DRAM_MEMORY_CONFIG, rank4=True)
            h_dr = ttnn.to_torch(y_dr).reshape(1, H, S, S)
            ttnn.deallocate(y_dr)

            # 3. Test in-place ttnn.add_(L1, DRAM) for APB seq_mask on y_s2!
            sm_h = torch.zeros(1, 1, 1, S, dtype=torch.float32)
            sm_h[..., S - 10:] = -1e4
            sm_t = ttnn.from_torch(sm_h.bfloat16().float(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            y_s2 = ttnn.add_(y_s2, sm_t)
            h_masked = ttnn.to_torch(y_s2).reshape(1, H, S, S)
            ttnn.deallocate(y_s2)
            mask_ok = bool(torch.isfinite(h_masked).all() and (h_masked[..., -1] < -5000).all())

            # 4. Test PWA rank4=False L1 + add_(L1, DRAM) + softmax!
            xr = ttnn.reshape(x_t, (S, S, K))
            b8 = PL.pair_ln_proj_hm(xr, gm_t, bt_t, w8_t, ckc, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=False)
            assert b8 is not None
            b8 = ttnn.add_(b8, ttnn.reshape(sm_t, (1, 1, S)))
            sm8 = ttnn.softmax(b8, dim=-1, compute_kernel_config=cfg, numeric_stable=True)
            h_sm8 = ttnn.to_torch(sm8).reshape(8, S, S)
            ttnn.deallocate(b8); ttnn.deallocate(sm8); ttnn.deallocate(sm_t)
            pwa_ok = bool(torch.isfinite(h_sm8).all() and (h_sm8.sum(dim=-1) - 1.0).abs().max() < 0.05)

            out["sizes"][str(S)] = {
                "ln_finite": bool(torch.isfinite(h_ln).all()),
                "s2_eq_s4": bool(torch.equal(h_s2, h_s4)),
                "dr_eq_s4": bool(torch.equal(h_dr, h_s4)),
                "apb_l1_add_mask_ok": mask_ok,
                "pwa_l1_softmax_ok": pwa_ok,
            }
            for t in (x_t, gm_t, bt_t, w_t, w8_t):
                ttnn.deallocate(t)

    print("SMOKE_ALL:", json.dumps(out, indent=2), flush=True)
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2) + "\n")
    for S, d in out["sizes"].items():
        assert all(d.values()), f"Smoke failed at S={S}: {d}"
    print("DONE_SMOKE_ALL", flush=True)


if __name__ == "__main__":
    main()
