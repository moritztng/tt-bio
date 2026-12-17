#!/usr/bin/env python3
"""Multi-size hardware smoke (S=256..1024, H=4/16, out_t=True/False, bf8/bf16, L1/DRAM) for bzg-kl-sdpa2."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def _f64_ref(q, k, v, m, g, wo, zin, scale: float, out_t: bool, step: int = 8):
    import torch
    B = q.shape[0]
    idx = slice(0, B, step)
    qf, kf, vf = q[idx].double(), k[idx].double(), v[idx].double()
    mf, gf = m.double(), g[idx].double()
    wof = wo.double().reshape(wo.shape[-2], wo.shape[-1])
    zinf = zin.reshape(B, q.shape[2], -1)[idx].double()
    logits = (torch.matmul(qf, kf.transpose(-2, -1)) + mf) * float(scale)
    p = torch.softmax(logits, dim=-1)
    o = torch.matmul(p, vf) * torch.sigmoid(gf)
    y = o.permute(0, 2, 1, 3).reshape(o.shape[0], o.shape[2], -1)
    z = zinf + torch.matmul(y, wof)
    if out_t:
        z = z.transpose(0, 1).contiguous()
    return z, idx


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as ST

    dev = T.get_device()
    sync = lambda: ttnn.synchronize_device(dev)  # noqa: E731

    # Temporarily raise MAX_S to exercise S=768 and S=1024 through sdpa_tail directly (0 OOM, exact parity).
    orig_max_s = ST.MAX_S
    ST.MAX_S = 1024

    cases = [
        # (name, B, H, S, out_t, q_bf8, l1_qgm)
        ("s256_h4_zt_bf8_l1",   256,  4,  256, True,  True,  True),
        ("s256_h4_pl_bf8",      256,  4,  256, False, True,  False),
        ("s320_h4_zt_bf8",      320,  4,  320, True,  True,  False),
        ("s384_h4_zt_bf8",      384,  4,  384, True,  True,  False),
        ("s384_h4_pl_bf16",     384,  4,  384, False, False, False),
        ("s512_h4_zt_bf8_l1",   512,  4,  512, True,  True,  True),
        ("s512_h4_pl_bf8_l1",   512,  4,  512, False, True,  True),
        ("s512_h4_zt_bf16",     512,  4,  512, True,  False, False),
        ("s512_h16_zt_bf8",     512, 16,  512, True,  True,  False),
        ("s768_h4_zt_bf8",      768,  4,  768, True,  True,  False),
        ("s1024_h4_zt_bf8",    1024,  4, 1024, True,  True,  False),
        ("s1024_h4_pl_bf8",    1024,  4, 1024, False, True,  False),
    ]

    ckc_h2 = (ttnn.MathFidelity.HiFi2, True, False, False)
    ckc_lo = (ttnn.MathFidelity.LoFi, True, False, False)
    results = []
    all_ok = True

    def run_variant(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_shape, scale, out_t,
                    zt_var, zin_e, kv_t, exp_c, frecip, ckc):
        ST.ZT_VAR_BLK = zt_var
        ST.ZIN_EARLY = zin_e
        ST.KV_TRID = kv_t
        ST.EXP_CONT = exp_c
        ST.FAST_RECIP = frecip
        poison = torch.full(z_shape, -123.5, dtype=torch.bfloat16)
        z_out = ttnn.from_torch(poison, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        try:
            res = ST.sdpa_tail(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_out, scale, out_t=out_t, ckc=ckc)
            sync()
            assert res is not None, "sdpa_tail declined"
            return ttnn.to_torch(res).clone()
        finally:
            ttnn.deallocate(z_out)
            ST._CACHE.clear()

    try:
        for idx, (name, B, H, S, out_t, q_bf8, l1_qgm) in enumerate(cases):
            torch.manual_seed(100 + idx)
            scale = 32.0 ** -0.5
            q = torch.randn(B, H, S, 32, dtype=torch.bfloat16) * 0.5
            k = torch.randn(B, H, S, 32, dtype=torch.bfloat16) * 0.5
            v = torch.randn(B, H, S, 32, dtype=torch.bfloat16) * 0.5
            m = torch.randn(1, H, S, S, dtype=torch.bfloat16) * 0.25
            g = torch.randn(B, H, S, 32, dtype=torch.bfloat16) * 0.5
            wo = torch.randn(1, 1, H * 32, H * 32, dtype=torch.bfloat16) * 0.1
            zin = torch.randn(1, B, S, H * 32, dtype=torch.bfloat16) * 0.5
            z_shape = (S, B, H * 32) if out_t else (1, B, S, H * 32)

            dt = ttnn.bfloat8_b if q_bf8 else ttnn.bfloat16
            mc_q = ttnn.L1_MEMORY_CONFIG if l1_qgm else ttnn.DRAM_MEMORY_CONFIG
            q_t = ttnn.from_torch(q, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_q)
            k_t = ttnn.from_torch(k, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            v_t = ttnn.from_torch(v, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            m_t = ttnn.from_torch(m, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_q)
            g_t = ttnn.from_torch(g, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc_q)
            wo_t = ttnn.from_torch(wo, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            zin_t = ttnn.from_torch(zin, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

            try:
                ref_legacy = run_variant(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_shape, scale, out_t,
                                         False, False, False, False, 0, ckc_h2)
                got_exact = run_variant(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_shape, scale, out_t,
                                        True, True, True, True, 0, ckc_h2)
                got_h2 = run_variant(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_shape, scale, out_t,
                                     True, True, True, True, 1, ckc_h2)
                got_lo = run_variant(q_t, k_t, v_t, m_t, g_t, wo_t, zin_t, z_shape, scale, out_t,
                                     True, True, True, True, 1, ckc_lo)

                f64, b_idx = _f64_ref(
                    ttnn.to_torch(q_t), ttnn.to_torch(k_t), ttnn.to_torch(v_t),
                    ttnn.to_torch(m_t), ttnn.to_torch(g_t), ttnn.to_torch(wo_t), ttnn.to_torch(zin_t),
                    scale, out_t, step=max(1, B // 32),
                )

                def rel64(t):
                    g3 = t.reshape(t.shape[-3], t.shape[-2], t.shape[-1])
                    sl = (g3[:, b_idx, :] if out_t else g3[b_idx, :, :]).double()
                    return round(float((sl - f64).norm() / f64.norm()), 6)

                exact_eq = bool(torch.equal(got_exact, ref_legacy))
                exact_max = float((got_exact.float() - ref_legacy.float()).abs().max())
                finite_ok = bool(torch.isfinite(got_exact).all() and torch.isfinite(got_h2).all() and torch.isfinite(got_lo).all())
                r_leg, r_h2, r_lo = rel64(ref_legacy), rel64(got_h2), rel64(got_lo)
                ok = exact_eq and finite_ok and (r_h2 <= r_leg + 1e-4) and (r_lo < 0.02)
                all_ok = all_ok and ok
                rec = dict(name=name, B=B, H=H, S=S, out_t=out_t, exact_eq=exact_eq, exact_max=exact_max,
                           finite=finite_ok, rel64_legacy=r_leg, rel64_h2_frecip1=r_h2, rel64_lofi_frecip1=r_lo, ok=ok)
                results.append(rec)
                print(f"[{'PASS' if ok else 'FAIL'}] {name:20s} exact_eq={exact_eq} rel64 leg={r_leg:.6f} h2={r_h2:.6f} lofi={r_lo:.6f}", flush=True)
            finally:
                for t in (q_t, k_t, v_t, m_t, g_t, wo_t, zin_t):
                    ttnn.deallocate(t)
    finally:
        ST.MAX_S = orig_max_s
        ST.ZT_VAR_BLK = True
        ST.ZIN_EARLY = True
        ST.KV_TRID = True
        ST.EXP_CONT = True
        ST.FAST_RECIP = 1

    out_obj = dict(all_ok=all_ok, passed=sum(r["ok"] for r in results), total=len(results), results=results)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(out_obj, indent=2) + "\n")
    print(f"SUMMARY: {out_obj['passed']}/{out_obj['total']} PASS (all_ok={all_ok})", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
