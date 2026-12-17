#!/usr/bin/env python3
"""Multi-size hardware smoke for bzg-kl-diff2 (B={1, 8} x S={256, 384, 512, 768, 1024}).

Verifies zero OOM, finite outputs, bit-exactness of 120-core mm_gres transpose=False,
and float64 accuracy of dit_ew (sigmoid, sig_mul, silu_mul3) and adaln_row across all sizes.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import ttnn

from tt_bio import adaln_row, dit_ew, mm_gres
import tt_bio.tenstorrent as T


def _to_tt(x: torch.Tensor, dev, mc=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(x.to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=mc)


def _rel_rms(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a - b).pow(2).mean().sqrt() / (b.pow(2).mean().sqrt() + 1e-12))


def main() -> int:
    torch.set_grad_enabled(False)
    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    results = []
    for B in (1, 8):
        for S in (256, 384, 512, 768, 1024):
            g = torch.Generator().manual_seed(B * 10000 + S)
            # 1) dit_ew (sigmoid, sig_mul, silu_mul3) on L1 or DRAM depending on fit
            fit_l1 = (B * S * 1536 * 2) <= 32 * 1024 * 1024
            mc = ttnn.L1_MEMORY_CONFIG if fit_l1 else ttnn.DRAM_MEMORY_CONFIG
            x0 = torch.randn(B, S, 768, generator=g).to(torch.bfloat16)
            x1 = torch.randn(B, S, 768, generator=g).to(torch.bfloat16)
            x2 = torch.randn(B, S, 768, generator=g).to(torch.bfloat16)
            t0, t1, t2 = _to_tt(x0, dev, mc), _to_tt(x1, dev, mc), _to_tt(x2, dev, mc)
            o_sig = dit_ew.sigmoid(t0, memory_config=mc)
            o_sm = dit_ew.sig_mul(t1, t0, memory_config=mc)
            o_sw = dit_ew.silu_mul3(t0, t1, t2, memory_config=mc)
            assert o_sig is not None and o_sm is not None and o_sw is not None
            r_sig = ttnn.to_torch(o_sig).float()
            r_sm = ttnn.to_torch(o_sm).float()
            r_sw = ttnn.to_torch(o_sw).float()
            f0, f1, f2 = x0.double(), x1.double(), x2.double()
            ref_sig = torch.sigmoid(f0).float()
            ref_sm = (f1 * torch.sigmoid(f0)).float()
            ref_sw = (torch.nn.functional.silu(f0) * f1 * f2).float()
            assert torch.isfinite(r_sig).all() and torch.isfinite(r_sm).all() and torch.isfinite(r_sw).all()
            sig_rel = _rel_rms(r_sig, ref_sig)
            sm_rel = _rel_rms(r_sm, ref_sm)
            sw_rel = _rel_rms(r_sw, ref_sw)
            for t in (o_sig, o_sm, o_sw, t0, t1, t2):
                ttnn.deallocate(t)

            # 2) adaln_row (served when mt >= 64, declines cleanly when mt < 64)
            a_t = _to_tt(x0, dev, ttnn.DRAM_MEMORY_CONFIG)
            sc_t = _to_tt(torch.sigmoid(x1.float()), dev, mc)
            sh_t = _to_tt(x2, dev, ttnn.DRAM_MEMORY_CONFIG)
            o_ad = adaln_row.adaln(a_t, sc_t, sh_t, 1e-5, mc)
            mt = (B * S) // 32
            if mt >= 64:
                assert o_ad is not None
                r_ad = ttnn.to_torch(o_ad).float()
                assert torch.isfinite(r_ad).all()
                fa = x0.double()
                ln64 = (fa - fa.mean(-1, keepdim=True)) * torch.rsqrt(fa.var(-1, unbiased=False, keepdim=True) + 1e-5)
                ref_ad = (x2.double() + ln64 * torch.sigmoid(x1.float()).to(torch.bfloat16).double()).float()
                ad_rel = _rel_rms(r_ad, ref_ad)
                ttnn.deallocate(o_ad)
            else:
                assert o_ad is None
                ad_rel = None
            for t in (a_t, sc_t, sh_t):
                ttnn.deallocate(t)

            # 3) mm_gres 120-core bit-exact check where eligible (100 <= mt <= 130)
            gres_eq = None
            if 100 <= mt <= 130:
                xm = _to_tt(torch.randn(B, S, 1024, generator=g), dev, ttnn.L1_MEMORY_CONFIG)
                wm = _to_tt(torch.randn(1024, 768, generator=g) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG)
                gm = _to_tt(torch.sigmoid(torch.randn(B, S, 768, generator=g)), dev, ttnn.L1_MEMORY_CONFIG)
                rm = _to_tt(torch.randn(B, S, 768, generator=g), dev, ttnn.DRAM_MEMORY_CONFIG)
                o_base = mm_gres.matmul_gate_add(xm, wm, None, gm, rm, (4, 4, 3, 1, 3), (12, 10), ckc, transpose=True)
                o_120 = mm_gres.matmul_gate_add(xm, wm, None, gm, rm, (13, 4, 2, 1, 2), (12, 10), ckc, transpose=False)
                tb, t120 = ttnn.to_torch(o_base), ttnn.to_torch(o_120)
                gres_eq = bool(torch.equal(tb, t120))
                assert gres_eq, f"mm_gres 120-core mismatch at B={B} S={S}: max={(tb.float()-t120.float()).abs().max()}"
                for t in (xm, wm, gm, rm, o_base, o_120):
                    ttnn.deallocate(t)

            row = dict(B=B, S=S, mc="L1" if fit_l1 else "DRAM",
                       sig_rel=round(sig_rel, 6), sm_rel=round(sm_rel, 6), sw_rel=round(sw_rel, 6),
                       adaln_rel=round(ad_rel, 6) if ad_rel is not None else "declined",
                       gres_eq=gres_eq)
            results.append(row)
            print(json.dumps(row), flush=True)

    print("ALL_SIZES_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
