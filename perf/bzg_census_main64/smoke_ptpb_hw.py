#!/usr/bin/env python3
"""Multi-size hardware parity, poison, and live-hook smoke for pair_trans_pb."""
import os, sys, json, time
import torch
import ttnn
from tt_bio import pair_trans_pb as PTPB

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
    d = (got.double() - ref.double())
    return float(d.pow(2).mean().sqrt() / ref.double().pow(2).mean().sqrt().clamp_min(1e-12))

def main():
    dev = ttnn.open_device(device_id=0)
    try:
        grid = tuple(dev.compute_with_storage_grid_size().to_list()) if hasattr(dev.compute_with_storage_grid_size(), "to_list") else (12, 10)
        C, H, NH = 128, 512, 16
        w1 = torch.randn(C, H, dtype=torch.bfloat16) * 0.08
        w2 = torch.randn(C, H, dtype=torch.bfloat16) * 0.08
        w3 = torch.randn(H, C, dtype=torch.bfloat16) * 0.05
        gz = torch.randn(C, dtype=torch.bfloat16) * 0.3 + 1.0
        bz = torch.randn(C, dtype=torch.bfloat16) * 0.2
        gpb = torch.randn(C, dtype=torch.bfloat16) * 0.3 + 1.0
        bpb = torch.randn(C, dtype=torch.bfloat16) * 0.2
        wpb = torch.randn(C, NH, dtype=torch.bfloat16) * 0.15

        w12_d, w3_d = PTPB.weights(w1, w2, w3, dev, dtype=ttnn.bfloat16, half_w1=True)
        gz_d = ttnn.from_torch(gz.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        bz_d = ttnn.from_torch(bz.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        pb_w = PTPB.fold_pb_weights(gpb, bpb, wpb, dev)

        results = []
        cases = [
            (256, 256, True, True, True, False),
            (320, 320, True, True, True, False),
            (384, 384, True, True, True, False),
            (512, 512, True, True, True, False),
            (512, 512, True, True, True, True),
            (512, 512, True, False, True, False),
            (512, 512, False, True, True, False),
            (512, 512, False, True, False, False),
            (768, 768, True, True, True, False),
            (768, 768, True, False, True, True),
            (1024, 1024, True, False, True, False),
            (300, 300, False, False, True, False),  # ragged trans-only
        ]
        for s1, s2, use_pb, pb_l1, resid, lofi in cases:
            z_pt = torch.randn(1, s1, s2, C, dtype=torch.bfloat16) * 1.5
            z_ref, pb_ref = ref_fp64(z_pt, w1, w2, w3, gz, bz, gpb if use_pb else None, bpb if use_pb else None, wpb if use_pb else None, resid=resid)
            z_d = ttnn.from_torch(z_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
            out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, gz_d, bz_d, grid, resid=resid, pb=pb_w if use_pb else None, pb_l1=pb_l1, lofi=lofi)
            assert out is not None, f"declined case {(s1, s2, use_pb, pb_l1, resid, lofi)}"
            if use_pb:
                z_out_d, pb_out_d = out
                z_got = ttnn.to_torch(z_out_d)[:1, :s1, :s2, :C]
                pb_got = ttnn.to_torch(pb_out_d)[:1, :NH, :s1, :s2]
                ttnn.deallocate(pb_out_d)
            else:
                z_out_d = out
                z_got = ttnn.to_torch(z_out_d)[:1, :s1, :s2, :C]
                pb_got = None
            if not resid:
                ttnn.deallocate(z_out_d)
            ttnn.deallocate(z_d)

            assert torch.isfinite(z_got).all(), f"non-finite z on {(s1, s2, use_pb, lofi)}"
            zr = rel_rms(z_got, z_ref)
            pr = None
            if pb_got is not None:
                assert torch.isfinite(pb_got).all(), f"non-finite pb on {(s1, s2, use_pb, lofi)}"
                pr = rel_rms(pb_got, pb_ref)
            z_bar = 0.015 if lofi else 0.006
            pb_bar = 0.018 if lofi else 0.009
            assert zr < z_bar, f"z_rel64={zr:.6f} >= {z_bar} on {(s1, s2, use_pb, lofi)}"
            if pr is not None:
                assert pr < pb_bar, f"pb_rel64={pr:.6f} >= {pb_bar} on {(s1, s2, use_pb, lofi)}"
            row = {"s1": s1, "s2": s2, "pb": use_pb, "pb_l1": pb_l1, "resid": resid, "lofi": lofi, "z_rel64": round(zr, 6), "pb_rel64": round(pr, 6) if pr is not None else None}
            results.append(row)
            print("PASS", row, flush=True)

        # Ragged with pb=pb_w must cleanly decline (return None)
        z_rag = ttnn.from_torch(torch.randn(1, 300, 300, C, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        assert PTPB.pair_trans_pb(z_rag, w12_d, w3_d, gz_d, bz_d, grid, resid=True, pb=pb_w) is None
        ttnn.deallocate(z_rag)
        print("ALL_SMOKE_PASS", json.dumps({"n": len(results), "stats": list(PTPB.STATS)}), flush=True)
    finally:
        ttnn.close_device(dev)

if __name__ == "__main__":
    main()
