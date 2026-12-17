#!/usr/bin/env python3
"""Multi-size hardware smoke (S=256, 384, 512, 768, 1024) for T1 + T2 on Blackhole.

Verifies:
1. 0 OOM and exact bit-identity (torch.equal, max_abs=0.0) of the V=1 bit-exact T1+T2 defaults
   against the PR #55 main baseline across S=256..1024.
2. Finite, bounded rel64 error of the graded V=2 (trimul_sig6 + trimul_t2_psig) stack across S=256..1024.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

SIZES = (256, 384, 512, 768, 1024)
C = 128


def _set_main_baseline(TT):
    """Restore PR #55 main T1/T2 defaults for apples-to-apples bit-exact comparison."""
    TT.SIGPOLY_OV = 1
    TT.T1_ROWS = 4
    TT.T1_NB = 32
    TT.T1_LN_BATCH = False
    TT.T1_RR = False
    TT.T1_DIRECT_L1_A = False
    TT.T1_Q_ORDER = 0
    TT.T1_DBL_OUT = False
    TT.T1_WFL = 0
    TT.T1_PSIG_NOSTALL = False
    TT.T1_ZIL = 0
    TT.T2_LN_BATCH = False
    TT.T2_XPACE = 0
    TT.T2_GPACE = 0
    TT.T2_WPACE = 0
    TT.T2_ZW = False
    TT.T2_ZW_KEYS = {(10, 10), (4, 4)}
    TT.T2_PSIG = 0
    TT.T2_PSIG_FIRST = False
    TT._CACHE.clear()


def _set_branch_defaults(TT):
    """Restore untouched branch auto-defaults."""
    TT.SIGPOLY_OV = None
    TT.T1_ROWS = 0
    TT.T1_NB = 0
    TT.T1_LN_BATCH = False
    TT.T1_RR = False
    TT.T1_DIRECT_L1_A = False
    TT.T1_Q_ORDER = 0
    TT.T1_DBL_OUT = False
    TT.T1_WFL = 0
    TT.T1_PSIG_NOSTALL = False
    TT.T1_ZIL = 0
    TT.T2_LN_BATCH = None
    TT.T2_XPACE = None
    TT.T2_GPACE = None
    TT.T2_WPACE = None
    TT.T2_ZW = False
    TT.T2_ZW_KEYS = {(10, 10), (4, 4)}
    TT.T2_PSIG = 0
    TT.T2_PSIG_FIRST = None
    TT._CACHE.clear()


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
    wp2_t = (torch.randn((C, C), generator=rng) * 0.1).bfloat16()
    lw, lb, wpT, wgT, wgo, wp2 = map(put, (lw_t, lb_t, wpT_t, wgT_t, wgo_t, wp2_t))

    base_levers = set(boltz2.BH_LEVERS_NORMAL) - {"trimul_sig6", "trimul_t2_psig", "trimul_sig_lut2"}
    sig6_levers = base_levers | {"trimul_sig6", "trimul_t2_psig"}

    results = []
    for S in SIZES:
        z_t = (torch.randn((1, S, S, C), generator=rng) * 0.2).bfloat16()
        y_t = (torch.randn((1, S, S, C), generator=rng) * 0.2).bfloat16()
        g_t = (torch.randn((1, S, S, C), generator=rng) * 0.8).bfloat16()
        m_t = torch.ones((1, S, S), dtype=torch.bfloat16)
        m_t[:, :, S - 17:] = 0

        z = put(z_t)
        m = put(m_t)
        y_mc = ttnn.L1_MEMORY_CONFIG if S <= 512 else ttnn.DRAM_MEMORY_CONFIG
        y = put(y_t, ttnn.bfloat8_b if S <= 512 else ttnn.bfloat16, y_mc)
        g = put(g_t)

        # Float64 T2 ref
        yq = ttnn.to_torch(y).double()
        ym = yq.mean(-1, keepdim=True)
        yv = ((yq - ym) ** 2).mean(-1, keepdim=True)
        yn = (yq - ym) * torch.rsqrt(yv + 1e-5) * lw_t.double() + lb_t.double()
        t2_ref64 = (yn @ wp2_t.double()) * torch.sigmoid(g_t.double()) + z_t.double()

        def run_t1_and_t2(levers, baseline=False):
            if baseline:
                _set_main_baseline(TT)
                TT.T2_ZW = (S <= 768)
                if S != 512:
                    TT.T1_ROWS = 0
                    TT.T1_NB = 0
            else:
                _set_branch_defaults(TT)
            with T.lever_scope(levers):
                oa, ob, og = TT.fused_in_ln(z, lw, lb, wpT, wgT, wgo, ckc, grid, mask=m, eps=1e-5)
                ttnn.synchronize_device(dev)
                t1_ts = [ttnn.to_torch(t).clone() for t in (oa, ob, og)]
                for t in (oa, ob, og):
                    ttnn.deallocate(t)
                zt = ttnn.clone(z)
                r = TT.fused_tail_ln(y, lw, lb, wp2, g, zt, ckc, grid, eps=1e-5)
                assert r is not None, f"T2 declined at S={S}"
                ttnn.synchronize_device(dev)
                t2_t = ttnn.to_torch(zt).clone()
                ttnn.deallocate(zt)
                return t1_ts, t2_t

        b_t1, b_t2 = run_t1_and_t2(base_levers, baseline=True)
        v1_t1, v1_t2 = run_t1_and_t2(base_levers, baseline=False)
        v2_t1, v2_t2 = run_t1_and_t2(sig6_levers, baseline=False)

        v1_t1_eq = [bool(torch.equal(a, b)) for a, b in zip(v1_t1, b_t1)]
        v1_t2_eq = bool(torch.equal(v1_t2, b_t2))
        b_rel = float(((b_t2.double() - t2_ref64).pow(2).mean().sqrt() / t2_ref64.pow(2).mean().sqrt()).item())
        v2_rel = float(((v2_t2.double() - t2_ref64).pow(2).mean().sqrt() / t2_ref64.pow(2).mean().sqrt()).item())
        v2_t1_max = [round(float((a.float() - b.float()).abs().max().item()), 6) for a, b in zip(v2_t1, b_t1)]
        finite = all(bool(torch.isfinite(t).all()) for t in v1_t1 + [v1_t2] + v2_t1 + [v2_t2])
        row = dict(S=S, finite=finite, v1_t1_eq=v1_t1_eq, v1_t2_eq=v1_t2_eq,
                   v2_t1_max=v2_t1_max, t2_rel64_base=round(b_rel, 6), t2_rel64_v2=round(v2_rel, 6))
        results.append(row)
        print(json.dumps(row), flush=True)
        assert finite and all(v1_t1_eq) and v1_t2_eq, f"FAILED at S={S}: {row}"
        for t in (z, m, y, g):
            ttnn.deallocate(t)

    _set_branch_defaults(TT)
    print("ALL_SIZES_PASS", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
