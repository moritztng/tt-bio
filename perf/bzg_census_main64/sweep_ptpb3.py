#!/usr/bin/env python3
"""v3 optimization sweep + stage attribution for pair_trans_pb (interleaved fc1/fc2, 1-pass LN1P, fixed PB_FOLD)."""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--ncalls", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    import tt_bio.pair_ln as PLN
    import tt_bio.pair_swiglu_ws as PWS
    import tt_bio.pair_trans_pb as PTPB

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)
    ckc_h3 = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=False,
    )
    ckc_args = T._mm_generic.ckc_args(ckc_h3)

    S, C, H, heads = a.S, 128, 512, 16
    torch.manual_seed(42)
    z_pt = (torch.randn(1, S, S, C) * 2.5 + 0.15).to(torch.bfloat16)
    gz_pt = (1.0 + 0.15 * torch.randn(C)).to(torch.bfloat16)
    bz_pt = (0.1 * torch.randn(C)).to(torch.bfloat16)
    w1_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w2_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w3_pt = (torch.randn(H, C) * 0.05).to(torch.bfloat16)
    gpb_pt = (1.0 + 0.15 * torch.randn(C)).to(torch.bfloat16)
    bpb_pt = (0.1 * torch.randn(C)).to(torch.bfloat16)
    wpb_pt = (torch.randn(C, heads) * 0.05).to(torch.bfloat16)

    z64 = z_pt.double()
    lnz64 = F.layer_norm(z64, (C,), gz_pt.double(), bz_pt.double(), 1e-5)
    h64 = F.silu(lnz64 @ w1_pt.double()) * (lnz64 @ w2_pt.double())
    z_ref = z64 + h64 @ w3_pt.double()
    lnp64 = F.layer_norm(z_ref, (C,), gpb_pt.double(), bpb_pt.double(), 1e-5)
    pb_ref = (lnp64 @ wpb_pt.double()).permute(0, 3, 1, 2).contiguous()

    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    gz, bz = up(gz_pt.reshape(1, 1, 1, C)), up(bz_pt.reshape(1, 1, 1, C))
    gpb, bpb = up(gpb_pt.reshape(1, 1, 1, C)), up(bpb_pt.reshape(1, 1, 1, C))
    wpb = up(wpb_pt)
    wpb_c, bpb_f = PTPB.fold_pb_weights(gpb_pt, bpb_pt, wpb_pt, dev)
    w12_b8, w3_b8 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat8_b)[0]
    w12_16, w3_16 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat16)[0]
    rel = lambda a_, b_: float((a_.double() - b_).norm() / b_.norm())

    def _clk_med(s):
        if not s:
            return 0.0
        if "median" in s:
            return float(s["median"])
        for v in s.values():
            if isinstance(v, dict) and "median" in v:
                return float(v["median"])
        return 0.0

    def bench(name, fn):
        for _ in range(4):
            fn()
        ttnn.synchronize_device(dev)
        dts = []
        with during(period=0.15) as clk:
            for _ in range(a.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(a.ncalls):
                    fn()
                ttnn.synchronize_device(dev)
                dts.append((time.perf_counter() - t0) * 1e3 / a.ncalls)
        med = round(statistics.median(dts), 4)
        s = clk.summary()
        cm = _clk_med(s)
        norm1350 = round(med * (cm / 1350.0), 4) if cm > 0 else med
        print(f"{name:34s} {med:7.4f} ms (@{cm:4.0f} MHz -> {norm1350:7.4f} @1350)", flush=True)
        return {"ms": med, "norm1350": norm1350, "aiclk_med": cm, "aiclk": s, "all": [round(x, 4) for x in dts]}

    res = {}

    # Stock 3-op reference
    z_st = up(z_pt)
    xn = PLN.pair_ln(z_st, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
    PWS.pair_swiglu(xn, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_st)
    ttnn.deallocate(xn)
    pb_st = PLN.pair_ln_proj_hm(z_st, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
    res["stock_acc"] = {
        "z_rel64": round(rel(ttnn.to_torch(z_st), z_ref), 6),
        "pb_rel64": round(rel(ttnn.to_torch(pb_st), pb_ref), 6),
    }
    print(f"STOCK ACC: {res['stock_acc']}", flush=True)
    ttnn.deallocate(pb_st)
    ttnn.deallocate(z_st)

    z_run = up(z_pt)
    def run_stock():
        xn_ = PLN.pair_ln(z_run, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn_, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_run)
        ttnn.deallocate(xn_)
        hm_ = PLN.pair_ln_proj_hm(z_run, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        ttnn.deallocate(hm_)
    res["stock_seq3"] = bench("stock_seq3", run_stock)

    # Test configs
    cases = [
        ("v3_b0_j16_ln1p1_sq0_f3s1_b8", w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=0, FC3_SEP=1)),
        ("v3_b0_j16_ln1p1_sq1_f3s1_b8", w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b0_j16_ln1p2_sq1_f3s1_b8", w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=16, LN1P=2, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b0_j16_ln1p0_sq0_f3s1_b8", w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1)),
        ("v3_b1_ws_ln1p1_sq1_f3s0_b8",  w12_b8, w3_b8, dict(B_MODE=1, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=0)),
        ("v3_b1_ws_ln1p1_sq1_f3s1_b8",  w12_b8, w3_b8, dict(B_MODE=1, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b2_2x2_ln1p1_sq1_f3s1_b8", w12_b8, w3_b8, dict(B_MODE=2, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b0_j16_ln1p1_sq1_f3s0_b8", w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=0)),
        ("v3_b0_j16_ln1p1_sq1_f3s1_16", w12_16, w3_16, dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b1_ws_ln1p1_sq1_f3s1_16",  w12_16, w3_16, dict(B_MODE=1, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1)),
        ("v3_b0_j8_ln1p1_sq1_f3s1_b8",  w12_b8, w3_b8, dict(B_MODE=0, J_CHUNK=8,  LN1P=1, SQ_BF16=1, FC3_SEP=1)),
    ]

    best_name, best_norm, best_kw, best_w = None, 1e9, None, None
    for name, w12_, w3_, kw in cases:
        PTPB.ABL = 0
        PTPB.STAGE_MASK = 63
        PTPB.CMP_BATCH = 4
        PTPB.RB = 4
        PTPB.WB = 4
        PTPB.R_PACE = 1
        PTPB.PB_FOLD = 1
        PTPB.LN_FIDELITY = "HiFi2"
        PTPB.GATE_FID = "HiFi2"
        PTPB.MM2X2_FC3 = 0
        for k, v in kw.items():
            setattr(PTPB, k, v)
        z_t = up(z_pt)
        ret = PTPB.pair_trans_pb(z_t, w12_, w3_, gz, bz, grid, pb=(wpb_c, bpb_f), pb_l1=True)
        if ret is None:
            print(f"{name:34s} DECLINED", flush=True)
            ttnn.deallocate(z_t)
            continue
        z_o, pb_o = ret
        z_ot, pb_ot = ttnn.to_torch(z_o), ttnn.to_torch(pb_o)
        ttnn.deallocate(pb_o)
        ttnn.deallocate(z_t)
        acc = {
            "z_rel64": round(rel(z_ot, z_ref), 6),
            "pb_rel64": round(rel(pb_ot, pb_ref), 6),
            "finite": bool(torch.isfinite(z_ot).all() and torch.isfinite(pb_ot).all()),
        }
        z_b = up(z_pt)
        def _f():
            _, p_ = PTPB.pair_trans_pb(z_b, w12_, w3_, gz, bz, grid, pb=(wpb_c, bpb_f), pb_l1=True)
            ttnn.deallocate(p_)
        rec = bench(name, _f)
        ttnn.deallocate(z_b)
        rec["acc"] = acc
        print(f"   acc={acc}", flush=True)
        res[name] = rec
        if acc["finite"] and acc["z_rel64"] < 0.01 and acc["pb_rel64"] < 0.01 and rec["norm1350"] < best_norm:
            best_name, best_norm, best_kw, best_w = name, rec["norm1350"], kw, (w12_, w3_)

    if best_name is not None:
        print(f"\n=== STAGE ATTRIBUTION (pure comp_only ABL=6 on {best_name}) ===", flush=True)
        for k, v in best_kw.items():
            setattr(PTPB, k, v)
        PTPB.ABL = 6
        w12_, w3_ = best_w
        z_b = up(z_pt)
        for mask, lbl in [
            (0, "stage_empty"),
            (1, "stage_lnz"),
            (14, "stage_swiglu_fc12g"),
            (16, "stage_fc3_resid"),
            (32, "stage_pb_fold"),
            (63, "stage_all_comp_only"),
        ]:
            PTPB.STAGE_MASK = mask
            def _fs():
                _, p_ = PTPB.pair_trans_pb(z_b, w12_, w3_, gz, bz, grid, pb=(wpb_c, bpb_f), pb_l1=True)
                ttnn.deallocate(p_)
            res[lbl] = bench(lbl, _fs)
        PTPB.STAGE_MASK = 63
        PTPB.ABL = 1
        def _fdf():
            _, p_ = PTPB.pair_trans_pb(z_b, w12_, w3_, gz, bz, grid, pb=(wpb_c, bpb_f), pb_l1=True)
            ttnn.deallocate(p_)
        res["best_df_only"] = bench("best_df_only", _fdf)
        PTPB.ABL = 0
        # Also HM=0 (trans only)
        def _fhm0():
            PTPB.pair_trans_pb(z_b, w12_, w3_, gz, bz, grid, pb=None)
        res["best_hm0"] = bench("best_hm0 (trans only)", _fhm0)
        ttnn.deallocate(z_b)

    ttnn.deallocate(z_run)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
