#!/usr/bin/env python3
"""Multi-size hardware smoke for bzg-kl-diff2 Stack A (B={1, 8} x S={256, 384, 512, 768, 1024}).

Verifies zero OOM, finite outputs, and 100% bit-exactness across all sizes for:
  1. ROW_MAJOR bfloat16 [B, N, 3] staging + device `ttnn.tilize_with_zero_padding` vs host-tilized input.
  2. 120-core `mm_gres` `transpose=False` `(13, 4, 2, 1, 2)` vs `transpose=True` `(4, 4, 3, 1, 3)`
     for both token-DiT shapes `(K=1024, N=768)` and `(K=1536, N=768)` where `100 <= mt <= 130`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import torch
import ttnn

from tt_bio import mm_gres
import tt_bio.tenstorrent as T


def _to_tt(x: torch.Tensor, dev, mc=ttnn.L1_MEMORY_CONFIG):
    return ttnn.from_torch(x.to(torch.bfloat16), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16,
                           device=dev, memory_config=mc)


def main() -> int:
    torch.set_grad_enabled(False)
    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    for B in (1, 8):
        for S in (256, 384, 512, 768, 1024):
            g = torch.Generator().manual_seed(B * 10000 + S)
            # 1) ROW_MAJOR [B, N, 3] + tilize_with_zero_padding vs host-tilized TILE_LAYOUT
            n_atoms = S * 8  # realistic ~8 atoms/token, multiple of 32
            r = torch.randn(B, n_atoms, 3, generator=g, dtype=torch.float32) * 10.0
            t_host = ttnn.from_torch(r.float(), layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            t_rm = ttnn.from_torch(r.float().to(torch.bfloat16).contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT,
                                   dtype=ttnn.bfloat16, device=dev)
            t_dev = ttnn.tilize_with_zero_padding(t_rm)
            h_back, d_back = ttnn.to_torch(t_host), ttnn.to_torch(t_dev)
            rm_eq = bool(torch.equal(h_back, d_back))
            assert rm_eq, f"RM tilize mismatch at B={B} S={S}: max={(h_back.float()-d_back.float()).abs().max()}"
            for t in (t_host, t_rm, t_dev):
                ttnn.deallocate(t)

            # 2) mm_gres 120-core bit-exact check for both K=1024 and K=1536 where eligible (100 <= mt <= 130)
            mt = (B * S) // 32
            gres_eq = {}
            if 100 <= mt <= 130:
                for K in (1024, 1536):
                    xm = _to_tt(torch.randn(B, S, K, generator=g), dev, ttnn.L1_MEMORY_CONFIG)
                    wm = _to_tt(torch.randn(K, 768, generator=g) * 0.05, dev, ttnn.DRAM_MEMORY_CONFIG)
                    gm = _to_tt(torch.sigmoid(torch.randn(B, S, 768, generator=g)), dev, ttnn.L1_MEMORY_CONFIG)
                    rm = _to_tt(torch.randn(B, S, 768, generator=g), dev, ttnn.DRAM_MEMORY_CONFIG)
                    o_base = mm_gres.matmul_gate_add(xm, wm, None, gm, rm, (4, 4, 3, 1, 3), (12, 10), ckc,
                                                     transpose=True)
                    o_120 = mm_gres.matmul_gate_add(xm, wm, None, gm, rm, (13, 4, 2, 1, 2), (12, 10), ckc,
                                                    transpose=False)
                    tb, t120 = ttnn.to_torch(o_base), ttnn.to_torch(o_120)
                    eq = bool(torch.equal(tb, t120))
                    assert eq, f"mm_gres 120-core mismatch at B={B} S={S} K={K}: max={(tb.float()-t120.float()).abs().max()}"
                    gres_eq[str(K)] = eq
                    for t in (xm, wm, gm, rm, o_base, o_120):
                        ttnn.deallocate(t)

            row = dict(B=B, S=S, n_atoms=n_atoms, rm_eq=rm_eq, gres_eq=gres_eq or "declined")
            print(json.dumps(row), flush=True)

    print("ALL_SIZES_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
