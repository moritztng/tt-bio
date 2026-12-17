#!/usr/bin/env python3
"""Multi-size bit-exact hardware smoke for triatt_sdpa_tail across S=256..1024, H=4/16, out_t=False/True."""
from __future__ import annotations

import argparse, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as ST

    dev = T.get_device()
    orig_max_s = ST.MAX_S
    ST.MAX_S = 1024
    on_knobs = {
        "TAIL_STREAMING": ST.TAIL_STREAMING,
        "SUBEXP_MATH_TILES": ST.SUBEXP_MATH_TILES,
        "QK_SEED_SRCB": ST.QK_SEED_SRCB,
        "ZT_NCRISC_TILES": ST.ZT_NCRISC_TILES,
        "ZIN_PREFETCH": ST.ZIN_PREFETCH,
        "READ_PACE": ST.READ_PACE,
    }
    off_knobs = {
        "TAIL_STREAMING": 0,
        "SUBEXP_MATH_TILES": 4,
        "QK_SEED_SRCB": 3,
        "ZT_NCRISC_TILES": 0,
        "ZIN_PREFETCH": False,
        "READ_PACE": 0,
    }

    cases = [
        # (S, B, H, out_t, qkv_dtype, l1_qgm)
        (256, 256, 4, True, ttnn.bfloat8_b, True),
        (256, 256, 4, False, ttnn.bfloat8_b, False),
        (384, 384, 4, True, ttnn.bfloat8_b, False),
        (384, 384, 4, False, ttnn.bfloat8_b, False),
        (512, 512, 4, True, ttnn.bfloat8_b, True),
        (512, 512, 4, False, ttnn.bfloat8_b, True),
        (512, 512, 4, True, ttnn.bfloat16, False),
        (768, 768, 4, True, ttnn.bfloat8_b, False),
        (768, 768, 4, False, ttnn.bfloat8_b, False),
        (1024, 1024, 4, True, ttnn.bfloat8_b, False),
        (1024, 1024, 4, False, ttnn.bfloat8_b, False),
        (512, 512, 16, True, ttnn.bfloat8_b, False),
        (512, 512, 16, False, ttnn.bfloat8_b, False),
        (128, 128, 4, True, ttnn.bfloat8_b, False),
    ]

    results = []
    ok = True
    torch.manual_seed(42)
    for S, B, H, out_t, q_dt, l1_qgm in cases:
        DH = 32
        scale = float(DH) ** -0.5
        mc_qgm = ttnn.L1_MEMORY_CONFIG if l1_qgm else ttnn.DRAM_MEMORY_CONFIG
        q_t = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
        k_t = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
        v_t = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
        m_t = torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.5
        g_t = torch.randn(B, H, S, DH, dtype=torch.bfloat16) * 0.5
        wo_t = torch.randn(1, 1, H * DH, H * DH, dtype=torch.bfloat16) * 0.1
        zin_t = torch.randn(1, B, S, H * DH, dtype=torch.bfloat16) * 0.5
        poison = torch.full((1, B, S, H * DH), -99.5, dtype=torch.bfloat16)

        q = ttnn.from_torch(q_t, dtype=q_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_qgm)
        k = ttnn.from_torch(k_t, dtype=q_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        v = ttnn.from_torch(v_t, dtype=q_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        m = ttnn.from_torch(m_t, dtype=q_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_qgm)
        g = ttnn.from_torch(g_t, dtype=q_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_qgm)
        wo = ttnn.from_torch(wo_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        zin = ttnn.from_torch(zin_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        zout_off = ttnn.from_torch(poison, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        zout_on = ttnn.from_torch(poison, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        owned = [q, k, v, m, g, wo, zin, zout_off, zout_on]
        try:
            for k_, v_ in off_knobs.items():
                setattr(ST, k_, v_)
            r_off = ST.sdpa_tail(q, k, v, m, g, wo, zin, zout_off, scale, out_t=out_t)
            ttnn.synchronize_device(dev)
            for k_, v_ in on_knobs.items():
                setattr(ST, k_, v_)
            r_on = ST.sdpa_tail(q, k, v, m, g, wo, zin, zout_on, scale, out_t=out_t)
            ttnn.synchronize_device(dev)
            if r_off is None or r_on is None:
                rec = dict(S=S, H=H, out_t=out_t, dtype=str(q_dt), l1=l1_qgm,
                           declined=(r_off is None, r_on is None), equal=False)
                ok = False
            else:
                t_off = ttnn.to_torch(r_off)
                t_on = ttnn.to_torch(r_on)
                eq = bool(torch.equal(t_off, t_on))
                ma = float((t_off.float() - t_on.float()).abs().max())
                rec = dict(S=S, H=H, out_t=out_t, dtype=str(q_dt), l1=l1_qgm, equal=eq, max_abs=ma)
                if not eq:
                    ok = False
        except Exception as exc:
            rec = dict(S=S, H=H, out_t=out_t, dtype=str(q_dt), l1=l1_qgm, error=str(exc)[:240], equal=False)
            ok = False
        finally:
            for t in owned:
                ttnn.deallocate(t)
            ST._CACHE.clear()
        results.append(rec)
        print(rec, flush=True)

    ST.MAX_S = orig_max_s
    for k_, v_ in on_knobs.items():
        setattr(ST, k_, v_)
    Path(a.out).write_text(json.dumps(dict(ok=ok, on_knobs=on_knobs, results=results,
                                           finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())), indent=1) + "\n")
    print(f"ALL_OK={ok} ({sum(1 for r in results if r.get('equal'))}/{len(results)})", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
