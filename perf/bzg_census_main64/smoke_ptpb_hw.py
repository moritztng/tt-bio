#!/usr/bin/env python3
"""Multi-size hardware parity (vs fp64 and stock 3-op), poison, and H>16 smoke for pair_trans_pb."""
import json
import torch
import ttnn
from tt_bio import pair_trans_pb as PTPB, pair_ln as PLN, pair_swiglu_ws as PWS, tenstorrent as T

torch.manual_seed(0)


def ref_fp64(z, w1, w2, w3, gz, bz, gpb=None, bpb=None, wpb=None, resid=True):
    z64 = z.double()
    m = z64.mean(dim=-1, keepdim=True)
    v = ((z64 - m) ** 2).mean(dim=-1, keepdim=True)
    zn = (z64 - m) * torch.rsqrt(v + 1e-5) * gz.double() + bz.double()
    h1 = zn @ w1.double()
    h2 = zn @ w2.double()
    act = (h1 * torch.sigmoid(h1)) * h2
    z_out = act @ w3.double()
    if resid:
        z_out = z_out + z64
    if wpb is None:
        return z_out, None
    mp = z_out.mean(dim=-1, keepdim=True)
    vp = ((z_out - mp) ** 2).mean(dim=-1, keepdim=True)
    zp = (z_out - mp) * torch.rsqrt(vp + 1e-5) * gpb.double() + bpb.double()
    pb = (zp @ wpb.double()).permute(0, 3, 1, 2).contiguous()
    return z_out, pb


def rel_rms(got, ref):
    d = got.double() - ref.double()
    return float(d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))


def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = tuple(dev.compute_with_storage_grid_size().to_list()) if hasattr(dev.compute_with_storage_grid_size(), "to_list") else (12, 10)
        C, H = 128, 512
        w1 = torch.randn(C, H, dtype=torch.bfloat16) * 0.08
        w2 = torch.randn(C, H, dtype=torch.bfloat16) * 0.08
        w3 = torch.randn(H, C, dtype=torch.bfloat16) * 0.05
        gz = torch.randn(C, dtype=torch.bfloat16) * 0.3 + 1.0
        bz = torch.randn(C, dtype=torch.bfloat16) * 0.2
        gpb = torch.randn(C, dtype=torch.bfloat16) * 0.3 + 1.0
        bpb = torch.randn(C, dtype=torch.bfloat16) * 0.2
        wpb16 = torch.randn(C, 16, dtype=torch.bfloat16) * 0.15
        wpb24 = torch.randn(C, 24, dtype=torch.bfloat16) * 0.15

        up = lambda t: ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        w12_d, w3_d = PTPB.weights(w1, w2, w3, dev, dtype=ttnn.bfloat16, half_w1=True)
        gz_d = up(gz.reshape(1, 1, 1, C))
        bz_d = up(bz.reshape(1, 1, 1, C))
        pb_w16 = PTPB.fold_pb_weights(gpb, bpb, wpb16, dev)
        pb_w24 = PTPB.fold_pb_weights(gpb, bpb, wpb24, dev)

        # Stock production baseline (bfp8 HiFi2) at S=256 so thresholds are grounded in live stock error
        gpb_d, bpb_d, wpb16_d = up(gpb.reshape(1, 1, 1, C)), up(bpb.reshape(1, 1, 1, C)), up(wpb16)
        w12_b8, w3_b8 = PWS.weights(w1.float(), w2.float(), w3.float(), dev, dtype=ttnn.bfloat8_b)[0]
        ckc_h3 = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=False)
        ckca = T._mm_generic.ckc_args(ckc_h3)
        z_ref_in = torch.randn(1, 256, 256, C, dtype=torch.bfloat16) * 1.5
        z_ref256, pb_ref256 = ref_fp64(z_ref_in, w1, w2, w3, gz, bz, gpb, bpb, wpb16, resid=True)
        z_sd = up(z_ref_in)
        xn = PLN.pair_ln(z_sd, gz_d, bz_d, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_sd)
        pb_sd = PLN.pair_ln_proj_hm(z_sd, gpb_d, bpb_d, wpb16_d, ckca, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        stock_zr = rel_rms(ttnn.to_torch(z_sd)[:1, :256, :256, :C], z_ref256)
        stock_pr = rel_rms(ttnn.to_torch(pb_sd)[:1, :16, :256, :256], pb_ref256)
        ttnn.deallocate(xn); ttnn.deallocate(z_sd); ttnn.deallocate(pb_sd)
        print(f"STOCK_BASELINE S=256: z_rel64={stock_zr:.6f} pb_rel64={stock_pr:.6f}", flush=True)

        results = []
        cases = [
            (256, 256, 16, True, True, False),
            (256, 256, 24, True, True, False),   # H > 16 tests BroadcastType::COL rstd
            (320, 320, 16, True, True, False),
            (384, 384, 16, True, True, False),
            (512, 512, 16, True, True, False),
            (512, 512, 16, True, True, True),
            (512, 512, 16, False, True, False),
            (512, 512, 0, True, True, False),
            (512, 512, 0, True, False, False),
            (768, 768, 16, True, True, False),
            (768, 768, 16, False, True, True),
            (1024, 1024, 16, False, True, False),
            (300, 300, 0, False, True, False),   # ragged trans-only
        ]
        for s1, s2, nh, pb_l1, resid, lofi in cases:
            use_pb = nh > 0
            wpb_pt = wpb24 if nh == 24 else (wpb16 if nh == 16 else None)
            pb_w = pb_w24 if nh == 24 else (pb_w16 if nh == 16 else None)
            z_pt = torch.randn(1, s1, s2, C, dtype=torch.bfloat16) * 1.5
            z_ref, pb_ref = ref_fp64(z_pt, w1, w2, w3, gz, bz, gpb if use_pb else None, bpb if use_pb else None, wpb_pt, resid=resid)
            z_d = up(z_pt)
            out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid, resid=resid, pb=pb_w, pb_l1=pb_l1, lofi=lofi)
            assert out is not None, f"declined case {(s1, s2, nh, pb_l1, resid, lofi)}"
            if use_pb:
                z_out_d, pb_out_d = out
                z_got = ttnn.to_torch(z_out_d)[:1, :s1, :s2, :C]
                pb_got = ttnn.to_torch(pb_out_d)[:1, :nh, :s1, :s2]
                ttnn.deallocate(pb_out_d)
            else:
                z_out_d = out
                z_got = ttnn.to_torch(z_out_d)[:1, :s1, :s2, :C]
                pb_got = None
            if not resid:
                ttnn.deallocate(z_out_d)
            ttnn.deallocate(z_d)

            assert torch.isfinite(z_got).all(), f"non-finite z on {(s1, s2, nh, lofi)}"
            zr = rel_rms(z_got, z_ref)
            pr = None
            if pb_got is not None:
                assert torch.isfinite(pb_got).all(), f"non-finite pb on {(s1, s2, nh, lofi)}"
                pr = rel_rms(pb_got, pb_ref)
            # Without residual, relative error is on the SwiGLU output alone (~2.5x larger than z+swiglu)
            z_bar = (0.04 if not resid else 0.03) if lofi else (0.025 if not resid else max(0.010, stock_zr * 1.15))
            pb_bar = 0.03 if lofi else max(0.012, stock_pr * 1.25)
            assert zr < z_bar, f"z_rel64={zr:.6f} >= {z_bar:.6f} on {(s1, s2, nh, resid, lofi)}"
            if pr is not None:
                assert pr < pb_bar, f"pb_rel64={pr:.6f} >= {pb_bar:.6f} on {(s1, s2, nh, resid, lofi)}"
            row = {"s1": s1, "s2": s2, "nh": nh, "pb_l1": pb_l1, "resid": resid, "lofi": lofi, "z_rel64": round(zr, 6), "pb_rel64": round(pr, 6) if pr is not None else None}
            results.append(row)
            print("PASS", row, flush=True)

        # Ragged with pb must cleanly decline (return None)
        z_rag = up(torch.randn(1, 300, 300, C, dtype=torch.bfloat16))
        assert PTPB.pair_trans_pb(z_rag, w12_d, w3_d, gz_d, bz_d, grid, resid=True, pb=pb_w16) is None
        ttnn.deallocate(z_rag)
        print("ALL_SMOKE_PASS", json.dumps({"n": len(results), "stats": list(PTPB.STATS), "stock_z": round(stock_zr, 6), "stock_pb": round(stock_pr, 6)}), flush=True)
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
