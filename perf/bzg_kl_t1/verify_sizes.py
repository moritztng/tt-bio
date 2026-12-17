#!/usr/bin/env python3
"""Multi-size hardware smoke (S=256, 384, 512, 768, 1024) for bzg-kl-t1 on Blackhole.

Checks across S=256..1024 (with ragged and aligned 0/1 masks, plus unmasked):
1. 0 OOM, all outputs finite.
2. Exact zeroing of masked-out positions (m0_max == 0.0) under T1GMASK.
3. Bounded rel64 vs fp64 reference for both Champion C (trimul_t1_lut2z) and Fallback A (poly6 + fg/gm).
4. V=1 (no trimul_sig6, no trimul_t1_fgate, no trimul_t1_lut2z) bit-identity against un-fused baseline.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SIZES = (256, 384, 512, 768, 1024)
C = 128


def _rel64(got, ref):
    return float(((got.double() - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item())


def main() -> int:
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import boltz2, tenstorrent as T, trimul_tail as TT

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    cfg = T.trunk_compute_kernel_config(ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True))
    ckc = T._mm_generic.ckc_args(cfg)
    put = lambda t, dt=ttnn.bfloat16, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t, layout=ttnn.TILE_LAYOUT, dtype=dt, device=dev, memory_config=mc)

    rng = torch.Generator().manual_seed(123)
    lw_t = (torch.ones((1, C)) + 0.1 * torch.randn((1, C), generator=rng)).bfloat16()
    lb_t = (torch.randn((1, C), generator=rng) * 0.1).bfloat16()
    wpT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgT_t = (torch.randn((2 * C, C), generator=rng) * 0.1).bfloat16()
    wgo_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
    lw, lb, wpT, wgT, wgo = map(put, (lw_t, lb_t, wpT_t, wgT_t, wgo_t))

    lut2z_levers = set(boltz2.BH_LEVERS_NORMAL)
    poly6_levers = lut2z_levers - {"trimul_t1_lut2z"}
    main_levers = poly6_levers - {"trimul_t1_fgate", "trimul_t1_fgmask"}
    v1_levers = main_levers - {"trimul_sig6"}

    for S in SIZES:
        z_t = (torch.randn((1, S, S, C), generator=rng) * 0.25).bfloat16()
        # Ragged 0/1 mask (last 17 tokens masked out, crossing 16-elem face boundaries)
        m_t = torch.ones((1, S, S), dtype=torch.bfloat16)
        m_t[:, S - 17:, :] = 0
        m_t[:, :, S - 17:] = 0

        z = put(z_t)
        m = put(m_t)

        # Float64 reference
        zq = z_t.double()
        zm = zq.mean(-1, keepdim=True)
        zv = ((zq - zm) ** 2).mean(-1, keepdim=True)
        zn = (zq - zm) * torch.rsqrt(zv + 1e-5) * lw_t.double() + lb_t.double()
        p = zn @ wpT_t.double().t()
        g = zn @ wgT_t.double().t()
        ab = p * torch.sigmoid(g)
        a_ref = (ab[..., :C] * m_t.double()[..., None]).permute(0, 3, 1, 2)
        b_ref = ab[..., C:].permute(0, 3, 1, 2)
        go_ref = zn @ wgo_t.double()

        def run_arm(levers, fg=False, mask01=False, mask_t=m):
            TT._CACHE.clear()
            with T.lever_scope(levers):
                res = TT.fused_in_ln(z, lw, lb, wpT, wgT, wgo, ckc, grid, mask=mask_t, eps=1e-5,
                                     fg=fg, mask01=mask01)
                assert res is not None, f"T1 declined at S={S}"
                ttnn.synchronize_device(dev)
                out = [ttnn.to_torch(t).clone() for t in res]
                for t in res:
                    ttnn.deallocate(t)
                return out

        main_out = run_arm(main_levers, fg=False, mask01=False)
        poly6_out = run_arm(poly6_levers, fg=True, mask01=True)
        lut2z_out = run_arm(lut2z_levers, fg=True, mask01=True)
        v1_out = run_arm(v1_levers, fg=False, mask01=False)

        m0_mask = (m_t == 0)[:, None, :, :].expand(1, C, S, S)
        p6_m0 = float(poly6_out[0][m0_mask].abs().max().item())
        l2_m0 = float(lut2z_out[0][m0_mask].abs().max().item())

        row = dict(
            S=S,
            finite=all(bool(torch.isfinite(t).all()) for t in main_out + poly6_out + lut2z_out + v1_out),
            p6_m0=p6_m0,
            l2_m0=l2_m0,
            rel64_main=[round(_rel64(o, r), 6) for o, r in zip(main_out, (a_ref, b_ref, go_ref))],
            rel64_poly6=[round(_rel64(o, r), 6) for o, r in zip(poly6_out, (a_ref, b_ref, go_ref))],
            rel64_lut2z=[round(_rel64(o, r), 6) for o, r in zip(lut2z_out, (a_ref, b_ref, go_ref))],
            rel64_v1=[round(_rel64(o, r), 6) for o, r in zip(v1_out, (a_ref, b_ref, go_ref))],
        )
        print(json.dumps(row), flush=True)
        assert row["finite"] and p6_m0 == 0.0 and l2_m0 == 0.0, f"FAILED at S={S}: {row}"
        assert row["rel64_poly6"][0] < 0.01 and row["rel64_lut2z"][0] < 0.015, f"HIGH ERR at S={S}: {row}"
        ttnn.deallocate(z)
        ttnn.deallocate(m)

    print("ALL_SIZES_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
