#!/usr/bin/env python3
"""Focused WH C=256 H=1024 N=512 sweep for pair_trans_pb (bfp8 weights, bf16/bfp8 z, HiFi2 only)."""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=512)
    ap.add_argument("--c", type=int, default=256)
    ap.add_argument("--h", type=int, default=1024)
    ap.add_argument("--mu", type=float, default=0.0)
    ap.add_argument("--z-dtype", choices=("bf16", "bfp8"), default="bfp8")
    ap.add_argument("--mode", choices=("fast", "norm_diag"), default="fast")
    ap.add_argument("--try-lofi", action="store_true", help="Also sweep opt-in WH pair_trans_pb LoFi arms")
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import torch
    import ttnn
    from tt_bio import pair_trans_pb as PTPB, tenstorrent as T

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    print(f"GRID={grid} N={args.n} C={args.c} H={args.h} z={args.z_dtype} mu={args.mu}", flush=True)

    torch.manual_seed(42)
    z_pt = torch.randn(1, args.n, args.n, args.c, dtype=torch.float32) * 0.5 + args.mu
    w1_pt = torch.randn(args.c, args.h, dtype=torch.float32) * 0.05
    w2_pt = torch.randn(args.c, args.h, dtype=torch.float32) * 0.05
    w3_pt = torch.randn(args.h, args.c, dtype=torch.float32) * 0.05
    g_pt = torch.ones(args.c, dtype=torch.float32) + 0.1 * torch.randn(args.c)
    b_pt = 0.05 * torch.randn(args.c)

    # float64 reference
    z64 = z_pt.double()
    m = z64.mean(dim=-1, keepdim=True)
    v = ((z64 - m) ** 2).mean(dim=-1, keepdim=True)
    ln = (z64 - m) * torch.rsqrt(v + 1e-5) * g_pt.double() + b_pt.double()
    h = torch.nn.functional.silu(ln @ w1_pt.double()) * (ln @ w2_pt.double())
    ref = (z64 + h @ w3_pt.double()).float()

    z_dt = ttnn.bfloat8_b if args.z_dtype == "bfp8" else ttnn.bfloat16
    z_d = ttnn.from_torch(z_pt, dtype=z_dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w12_d, w3_d = PTPB.weights(w1_pt, w2_pt, w3_pt, dev, dtype=ttnn.bfloat8_b, half_w1=True)
    g_d = ttnn.from_torch(g_pt.view(1, 1, 1, args.c), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b_d = ttnn.from_torch(b_pt.view(1, 1, 1, args.c), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

    base_fid = dict(
        gate_fid="HiFi2", fc1_fid="HiFi2", fc2_fid="HiFi2", fc3_fid="HiFi2", mean_fid="HiFi2",
        ln_fid="HiFi2", ln_rfid="HiFi2", ln_qfid="HiFi2", ln_cfid="HiFi2", ln_gfid="HiFi2",
        b_mode=1, fc3_sep=1, mm2x2_fc3=0, ln1p=4, sq_bf16=1, all_bf16=0, inter_bf16=1, bfp8_precise=True,
    )
    if args.mode == "norm_diag":
        h3 = dict(gate_fid="HiFi3", fc1_fid="HiFi3", fc2_fid="HiFi3", fc3_fid="HiFi3", mean_fid="HiFi3",
                  ln_fid="HiFi3", ln_rfid="HiFi3", ln_qfid="HiFi3", ln_cfid="HiFi3", ln_gfid="HiFi3")
        wh_g = dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0)
        cfgs = [
            ("wh_base_h2_bf16", dict(wh_g)),
            ("sq_fp32_h2", dict(wh_g, sq_bf16=0)),
            ("inter_fp32_h2", dict(wh_g, sq_bf16=0, inter_bf16=0)),
            ("h3_bf16", dict(wh_g, **h3)),
            ("h3_sq_fp32", dict(wh_g, sq_bf16=0, **h3)),
            ("h3_inter_fp32", dict(wh_g, sq_bf16=0, inter_bf16=0, **h3)),
            ("h3_j16_bf16", dict(wh_g, j_chunk=16, **h3)),
            ("h3_c4_bf16", dict(cmp_batch=4, j_chunk=8, rb=4, wb=4, r_pace=2, w_mcast=True, act8=0, **h3)),
        ]
    else:
        # Note: w12 (544 KiB) + w3 (272 KiB) = 816 KiB on WH (1262 KiB usable L1).
        # ln1p=5 drops cb_xc (saves 32K@b2 / 64K@b4) and fuses affine in-DST; fc3_sep=0 drops cb_fc3 (32K@b2 / 64K@b4).
        # b4+fc3s0+ln5+act8=3+z8 fits at 1264 KiB; b4+fc3s1+ln4 exceeds WH L1.
        cfgs = [
            ("wh_base", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0)),
            ("b2_fc3s0_ln4_a0", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0)),
            ("b2_fc3s0_ln5_a0", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0, ln1p=5)),
            ("b2_fc3s0_ln5_2x2", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b2_fc3s0_ln5_m12", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0, ln1p=5, mm2x2_fc12=1)),
            ("b2_fc3s0_ln5_m3", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0, ln1p=5, mm2x2_fc3=1)),
            ("b2_fc3s0_ln5_a1", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=1, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b2_fc3s0_ln5_a2", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=2, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b2_fc3s0_ln5_a3", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b3_fc3s0_ln5_a3", dict(cmp_batch=3, j_chunk=8, rb=3, wb=1, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5)),
            ("b4_fc3s0_ln5_a3", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5)),
            ("b4_fc3s0_ln5_a3_2x2", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b4_fc3s0_ln5_a3_r2", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=2, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b4_fc3s0_ln5_a3_nm", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=1, w_mcast=False, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1)),
            ("b2_fc3s1_ln5_a3", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=3, fc3_sep=1, ln1p=5, mm2x2_fc12=1)),
        ]
        if args.try_lofi:
            lofi_f = dict(fc1_fid="LoFi", fc2_fid="LoFi", fc3_fid="LoFi", gate_fid="LoFi", mean_fid="LoFi")
            lofi_all = dict(lofi_f, ln_fid="LoFi", ln_rfid="LoFi", ln_qfid="LoFi", ln_cfid="LoFi", ln_gfid="LoFi")
            cfgs += [
                ("b2_ln5_a0_lofi_fc", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=0, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1, _lofi=True, **lofi_f)),
                ("b2_ln5_a3_lofi_fc", dict(cmp_batch=2, j_chunk=8, rb=2, wb=2, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1, _lofi=True, **lofi_f)),
                ("b4_ln5_a3_lofi_fc", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1, _lofi=True, **lofi_f)),
                ("b4_ln5_a3_lofi_all", dict(cmp_batch=4, j_chunk=8, rb=4, wb=1, r_pace=1, w_mcast=True, act8=3, fc3_sep=0, ln1p=5, mm2x2_fc3=1, mm2x2_fc12=1, _lofi=True, **lofi_all)),
            ]

    results = []
    prev_wh_lofi = os.environ.get("TT_BIO_WH_PTPB_LOFI")
    for name, c in cfgs:
        kw = dict(base_fid)
        kw.update(c)
        use_lofi = bool(kw.pop("_lofi", False))
        fid_arg = ttnn.MathFidelity.LoFi if use_lofi else ttnn.MathFidelity.HiFi2
        cb_b = PTPB._cb_bytes(
            args.c // 32, args.h // 32, args.c // 32, ttnn.bfloat8_b,
            kw["cmp_batch"], kw["j_chunk"], 0, kw["rb"], kw["wb"],
            kw["b_mode"], kw["fc3_sep"], kw["ln1p"], kw["sq_bf16"], kw["all_bf16"],
            0, True, zdtype=z_dt, act8=kw["act8"], inter_bf16=kw["inter_bf16"],
        )
        if use_lofi:
            os.environ["TT_BIO_WH_PTPB_LOFI"] = "1"
        else:
            os.environ.pop("TT_BIO_WH_PTPB_LOFI", None)
        try:
            # warm
            out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, g_d, b_d, grid, fidelity=fid_arg, eps=1e-5, resid=True, pb=None, lofi=use_lofi, **kw)
            ttnn.synchronize_device(dev)
            ot = ttnn.to_torch(out).float()
            ttnn.deallocate(out)
            fin = bool(torch.isfinite(ot).all().item())
            diff = (ot - ref).abs()
            max_abs = float(diff.max().item()) if fin else float("inf")
            mae = float(diff.mean().item()) if fin else float("inf")
            pcc = float(torch.corrcoef(torch.stack([ot.flatten(), ref.flatten()]))[0, 1].item()) if fin else float("nan")

            times = []
            for _ in range(args.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                out = PTPB.pair_trans_pb(z_d, w12_d, w3_d, g_d, b_d, grid, fidelity=fid_arg, eps=1e-5, resid=True, pb=None, lofi=use_lofi, **kw)
                ttnn.synchronize_device(dev)
                times.append((time.perf_counter() - t0) * 1000.0)
                ttnn.deallocate(out)
            times.sort()
            rec = dict(name=name, ok=True, cb_kib=round(cb_b/1024.0, 1), med_ms=round(times[len(times)//2], 3), min_ms=round(times[0], 3), pcc=round(pcc, 6), mae=round(mae, 5), max_abs=round(max_abs, 5), finite=fin, cfg=c)
        except Exception as e:
            rec = dict(name=name, ok=False, cb_kib=round(cb_b/1024.0, 1), error=str(e)[:200], cfg=c)
        finally:
            if prev_wh_lofi is None:
                os.environ.pop("TT_BIO_WH_PTPB_LOFI", None)
            else:
                os.environ["TT_BIO_WH_PTPB_LOFI"] = prev_wh_lofi
        results.append(rec)
        print(json.dumps(rec), flush=True)

    p = Path(args.out)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(results, indent=2))
    print(f"SAVED {p}", flush=True)


if __name__ == "__main__":
    main()
