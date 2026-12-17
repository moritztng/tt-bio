"""Hardware verification + tuning sweep for `opm_small` and `TrunkRecycle.z_branch_from_zeros`."""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tt_bio import opm_small
from tt_bio import tenstorrent as T
from tt_bio.perf_harness import clocksample


def _ref_opm(sd, m_live, scale_bias: bool, z0=None):
    x = torch.nn.functional.layer_norm(
        m_live.double(), (m_live.shape[-1],), sd["norm.weight"].double(), sd["norm.bias"].double(), 1e-5
    )
    a = x @ sd["proj_a.weight"].double().t()
    b = x @ sd["proj_b.weight"].double().t()
    o = torch.einsum("sic,sjd->ijcd", a, b).reshape(m_live.shape[1], m_live.shape[1], -1)
    n = float(m_live.shape[0])
    if scale_bias:
        y = (o @ sd["proj_o.weight"].double().t() + sd["proj_o.bias"].double()) / n
    else:
        y = (o / n) @ sd["proj_o.weight"].double().t() + sd["proj_o.bias"].double()
    return (y + z0.double()) if z0 is not None else y


def _rel(a: torch.Tensor, b: torch.Tensor) -> float:
    return float((a.double() - b.double()).pow(2).mean().sqrt() / b.double().pow(2).mean().sqrt().clamp_min(1e-12))


def main():
    out_path = Path(sys.argv[1])
    dev = T.get_device()
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    up = lambda x: ttnn.from_torch(x.contiguous(), layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16)

    cases = []
    for S, R, c_z, sb, use_res, in_place, pad_r in [
        (256, 1, 128, False, True, True, 32),
        (320, 2, 128, False, True, False, 32),
        (384, 4, 128, True, False, False, 32),
        (512, 1, 128, False, True, True, 32),
        (512, 2, 128, False, True, True, 32),
        (512, 4, 128, False, True, True, 32),
        (512, 8, 128, False, True, True, 32),
        (512, 1, 256, True, True, True, 32),
        (768, 1, 128, False, True, True, 32),
        (1024, 1, 128, False, True, True, 32),
    ]:
        torch.manual_seed(S + R * 13 + c_z)
        c_m, C = 64, 32
        sd = {
            "norm.weight": 1.0 + 0.1 * torch.randn(c_m),
            "norm.bias": 0.1 * torch.randn(c_m),
            "proj_a.weight": torch.randn(C, c_m) / (c_m ** 0.5),
            "proj_b.weight": torch.randn(C, c_m) / (c_m ** 0.5),
            "proj_o.weight": torch.randn(c_z, C * C) / C,
            "proj_o.bias": 0.1 * torch.randn(c_z),
        }
        opm = T.OuterProductMean(sd, ckc, scale_bias=sb)
        m_pad = torch.randn(1, pad_r, S, c_m, dtype=torch.bfloat16)
        m_poison = m_pad.clone()
        m_poison[:, R:] = 7.5
        z0_h = torch.randn(1, S, S, c_z, dtype=torch.bfloat16) if use_res else None
        ref = _ref_opm(sd, m_pad[0, :R], sb, z0_h[0] if use_res else None)
        mask_tt = up(T.msa_rows_mask(R, pad_r))

        before = list(opm_small.STATS)
        m_tt = up(m_pad)
        z_tt = up(z0_h) if use_res else None
        z_addr_before = z_tt.buffer_address() if z_tt is not None else None
        y_tt = opm(m_tt, mask_tt, R, residual=z_tt, residual_inplace=in_place)
        ttnn.synchronize_device(dev)
        y_h = ttnn.to_torch(y_tt)[0]
        served = opm_small.STATS[0] - before[0]
        same_buf = (z_addr_before is not None and y_tt.buffer_address() == z_addr_before)

        # Poison test: rows R..pad_r-1 must not affect a single bit
        mp_tt = up(m_poison)
        zp_tt = up(z0_h) if use_res else None
        yp_tt = opm(mp_tt, mask_tt, R, residual=zp_tt, residual_inplace=in_place)
        ttnn.synchronize_device(dev)
        yp_h = ttnn.to_torch(yp_tt)[0]
        poison_eq = bool(torch.equal(y_h, yp_h))

        # Non-inplace must NOT mutate caller residual
        resid_preserved = True
        if use_res and not in_place:
            resid_preserved = bool(torch.equal(ttnn.to_torch(z_tt)[0], z0_h[0]))

        # Compare against stock _small_depth (kernel disabled via monkeypatch)
        orig_elig = opm_small.eligible
        opm_small.eligible = lambda *_a, **_kw: "off"
        try:
            zs_tt = up(z0_h) if use_res else None
            ys_tt = opm(m_tt, mask_tt, R, residual=zs_tt, residual_inplace=in_place)
            ttnn.synchronize_device(dev)
            ys_h = ttnn.to_torch(ys_tt)[0]
        finally:
            opm_small.eligible = orig_elig

        rec = {
            "S": S, "R": R, "c_z": c_z, "scale_bias": sb, "res": use_res, "in_place": in_place,
            "served": served, "same_buf": same_buf, "poison_eq": poison_eq,
            "resid_preserved": resid_preserved,
            "rel_f64_kernel": _rel(y_h, ref),
            "rel_f64_stock_small": _rel(ys_h, ref),
            "rel_kernel_vs_stock": _rel(y_h, ys_h),
            "maxdiff_vs_stock": float((y_h.float() - ys_h.float()).abs().max()),
            "finite": bool(torch.isfinite(y_h).all()),
        }
        cases.append(rec)
        print("CASE", json.dumps(rec), flush=True)
        for t in (m_tt, mp_tt, mask_tt, y_tt, yp_tt, ys_tt):
            try:
                ttnn.deallocate(t)
            except Exception:
                pass
        for t in (z_tt, zp_tt, zs_tt):
            if t is not None:
                try:
                    ttnn.deallocate(t)
                except Exception:
                    pass

    # Timing sweep at S=512, c_z=128, R=1,2,4,8 (comparing r_pace / mcast / stagger + vs baseline)
    torch.manual_seed(42)
    S, c_m, C, c_z = 512, 64, 32, 128
    sd = {
        "norm.weight": 1.0 + 0.1 * torch.randn(c_m), "norm.bias": 0.1 * torch.randn(c_m),
        "proj_a.weight": torch.randn(C, c_m) / (c_m ** 0.5),
        "proj_b.weight": torch.randn(C, c_m) / (c_m ** 0.5),
        "proj_o.weight": torch.randn(c_z, C * C) / C, "proj_o.bias": 0.1 * torch.randn(c_z),
    }
    opm = T.OuterProductMean(sd, ckc, scale_bias=False)
    m_tt = up(torch.randn(1, 32, S, c_m, dtype=torch.bfloat16))
    z_tt = up(torch.randn(1, S, S, c_z, dtype=torch.bfloat16))
    mask1 = up(T.msa_rows_mask(1, 32))

    def bench(fn, reps=32):
        for _ in range(3):
            fn()
        ttnn.synchronize_device(dev)
        with clocksample.during() as clk:
            t0 = time.perf_counter()
            for _ in range(reps):
                fn()
            ttnn.synchronize_device(dev)
            dt = (time.perf_counter() - t0) * 1000.0 / reps
        return {"ms_per_call": round(dt, 4), "fold16_ms": round(dt * 16, 2), "aiclk_med": clk.summary().get("med")}

    sweep = {}
    for rp in (0, 4, 8):
        for mc in (True, False):
            for st in (True, False):
                if rp != 4 and (not mc or not st):
                    continue
                opm_small.R_PACE, opm_small.MCAST, opm_small.STAGGER = rp, mc, st
                opm_small._CACHE.clear()
                k = f"rp{rp}_mc{int(mc)}_st{int(st)}"
                sweep[k] = bench(lambda: opm(m_tt, mask1, 1, residual=z_tt, residual_inplace=True))
                print("SWEEP", k, sweep[k], flush=True)
    opm_small.R_PACE, opm_small.MCAST, opm_small.STAGGER = 4, True, True
    opm_small._CACHE.clear()

    # R=1,2,4,8 full OPM+resid timing
    by_r = {}
    for R in (1, 2, 4, 8):
        mk = up(T.msa_rows_mask(R, 32))
        by_r[f"R{R}"] = bench(lambda mk=mk, R=R: opm(m_tt, mk, R, residual=z_tt, residual_inplace=True))
        ttnn.deallocate(mk)
        print("BY_R", R, by_r[f"R{R}"], flush=True)

    # TrunkRecycle cycle-0 bit-exact check + timing
    torch.manual_seed(7)
    s_norm = torch.nn.LayerNorm(384)
    z_norm = torch.nn.LayerNorm(128)
    s_rec = torch.nn.Linear(384, 384, bias=False)
    z_rec = torch.nn.Linear(128, 128, bias=False)
    tr = T.TrunkRecycle(s_norm, z_norm, s_rec, z_rec, ckc)
    s_init = up(torch.randn(1, 512, 384, dtype=torch.bfloat16))
    z_init = up(torch.randn(1, 512, 512, 128, dtype=torch.bfloat16))
    s0 = ttnn.zeros([1, 512, 384], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    z0 = ttnn.zeros([1, 512, 512, 128], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    sa, za = tr(s0, z0, s_init, z_init)
    sb, zb = tr(s0, None, s_init, z_init)
    ttnn.synchronize_device(dev)
    def run_old():
        s_tmp = ttnn.zeros([1, 512, 384], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        z_tmp = ttnn.zeros([1, 512, 512, 128], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = tr(s_tmp, z_tmp, s_init, z_init)
        ttnn.deallocate(s_tmp)
        ttnn.deallocate(z_tmp)
        _free2(out)

    def run_new():
        s_tmp = ttnn.zeros([1, 512, 384], dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        out = tr(s_tmp, None, s_init, z_init)
        ttnn.deallocate(s_tmp)
        _free2(out)

    cyc0 = {
        "s_bit_exact": bool(torch.equal(ttnn.to_torch(sa), ttnn.to_torch(sb))),
        "z_bit_exact": bool(torch.equal(ttnn.to_torch(za), ttnn.to_torch(zb))),
        "z_maxdiff": float((ttnn.to_torch(za).float() - ttnn.to_torch(zb).float()).abs().max()),
        "old_ms": bench(run_old, reps=8),
        "new_ms": bench(run_new, reps=8),
    }
    print("CYC0", json.dumps(cyc0), flush=True)

    res = {"cases": cases, "sweep": sweep, "by_r": by_r, "cyc0": cyc0}
    out_path.write_text(json.dumps(res, indent=2))
    print("DONE_VERIFY", out_path, flush=True)


def _free2(pair):
    ttnn.deallocate(pair[0])
    ttnn.deallocate(pair[1])


if __name__ == "__main__":
    main()
