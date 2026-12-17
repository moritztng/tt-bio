#!/usr/bin/env python3
"""Microbenchmark, float64 parity, and ablation sweep for pair_trans_pb vs stock 3-op seq3."""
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
    # Realistic Pairformer z distribution (non-zero mean, moderate std)
    z_pt = (torch.randn(1, S, S, C) * 2.5 + 0.7).to(torch.bfloat16)
    gz_pt = (1.0 + 0.15 * torch.randn(C)).to(torch.bfloat16)
    bz_pt = (0.1 * torch.randn(C)).to(torch.bfloat16)
    w1_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w2_pt = (torch.randn(C, H) * 0.05).to(torch.bfloat16)
    w3_pt = (torch.randn(H, C) * 0.05).to(torch.bfloat16)
    gpb_pt = (1.0 + 0.15 * torch.randn(C)).to(torch.bfloat16)
    bpb_pt = (0.1 * torch.randn(C)).to(torch.bfloat16)
    wpb_pt = (torch.randn(C, heads) * 0.05).to(torch.bfloat16)

    # Exact fp64 reference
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
    w12_b8, w3_b8 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat8_b)[0]
    w12_16, w3_16 = PWS.weights(w1_pt.float(), w2_pt.float(), w3_pt.float(), dev, dtype=ttnn.bfloat16)[0]

    rel = lambda a_, b_: float((a_.double() - b_).norm() / b_.norm())

    # 1. Stock 3-op reference accuracy
    z_st = up(z_pt)
    xn = PLN.pair_ln(z_st, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
    PWS.pair_swiglu(xn, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_st)
    ttnn.deallocate(xn)
    pb_st = PLN.pair_ln_proj_hm(z_st, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
    z_st_t = ttnn.to_torch(z_st)
    pb_st_t = ttnn.to_torch(pb_st)
    ttnn.deallocate(pb_st)
    ttnn.deallocate(z_st)
    stock_acc = {
        "z_rel64": round(rel(z_st_t, z_ref), 6),
        "pb_rel64": round(rel(pb_st_t, pb_ref), 6),
    }
    print(f"STOCK ACC: {stock_acc}", flush=True)

    # 2. Parity check of pair_trans_pb configs
    configs = [
        ("b4_j8_s11_ft1", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b4_j8_s11_ft0", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=0, RB=4, WB=4, R_PACE=1)),
        ("b4_j8_s01_ft1", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=0, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b4_j8_s10_ft1", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=1, FC3_SEP=0, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b4_j8_s00_ft1", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=0, FC3_SEP=0, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b2_j16_s11_ft1", dict(CMP_BATCH=2, J_CHUNK=16, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b2_j16_s10_ft1", dict(CMP_BATCH=2, J_CHUNK=16, FC2_SEP=1, FC3_SEP=0, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b2_j8_s11_ft1", dict(CMP_BATCH=2, J_CHUNK=8, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=1)),
        ("b4_j8_s11_ft1_rp0", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=0)),
        ("b4_j8_s11_ft1_rp2", dict(CMP_BATCH=4, J_CHUNK=8, FC2_SEP=1, FC3_SEP=1, LN_FUSE_TAIL=1, RB=4, WB=4, R_PACE=2)),
    ]

    def bench(name, fn):
        for _ in range(4):
            fn()
        ttnn.synchronize_device(dev)
        dts = []
        with during(period=0.2) as clk:
            for _ in range(a.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(a.ncalls):
                    fn()
                ttnn.synchronize_device(dev)
                dts.append((time.perf_counter() - t0) * 1e3 / a.ncalls)
        med = round(statistics.median(dts), 4)
        print(f"{name:28s} {med:7.4f} ms/call  (all={[round(x,4) for x in dts]}) | {clk.line()}", flush=True)
        return {"ms": med, "all": [round(x, 4) for x in dts], "clock": clk.line(), "aiclk": clk.summary()}

    res = {"S": S, "stock_acc": stock_acc, "configs": {}}

    # Stock 3-op timing
    z_run = up(z_pt)
    def run_stock():
        xn_ = PLN.pair_ln(z_run, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn_, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_run)
        ttnn.deallocate(xn_)
        hm_ = PLN.pair_ln_proj_hm(z_run, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        ttnn.deallocate(hm_)

    res["stock_seq3"] = bench("stock_seq3 (ln+ws+hm)", run_stock)

    # Stock 2-op (Transition only, HM=0)
    def run_stock2():
        xn_ = PLN.pair_ln(z_run, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn_, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_run)
        ttnn.deallocate(xn_)

    res["stock_trans2"] = bench("stock_trans2 (ln+ws)", run_stock2)

    for name, kw in configs:
        for k, v in kw.items():
            setattr(PTPB, k, v)
        PTPB.ABL = 0
        # Parity check first on fresh z
        z_t = up(z_pt)
        ret = PTPB.pair_trans_pb(z_t, w12_16, w3_16, gz, bz, grid, pb=(wpb, gpb, bpb), pb_l1=True)
        assert ret is not None, f"{name} declined!"
        z_o, pb_o = ret
        z_ot = ttnn.to_torch(z_o)
        pb_ot = ttnn.to_torch(pb_o)
        ttnn.deallocate(pb_o)
        ttnn.deallocate(z_t)
        acc = {
            "z_rel64": round(rel(z_ot, z_ref), 6),
            "pb_rel64": round(rel(pb_ot, pb_ref), 6),
            "finite": bool(torch.isfinite(z_ot).all() and torch.isfinite(pb_ot).all()),
        }
        # Timed run (in-place on z_run, reset values not needed for timing but keep finite)
        z_bench = up(z_pt)
        def _f():
            _, p_ = PTPB.pair_trans_pb(z_bench, w12_16, w3_16, gz, bz, grid, pb=(wpb, gpb, bpb), pb_l1=True)
            ttnn.deallocate(p_)
        t_rec = bench(name, _f)
        ttnn.deallocate(z_bench)
        t_rec["acc"] = acc
        print(f"  -> {name} acc={acc}", flush=True)
        res["configs"][name] = t_rec

    # Pick fastest config and run per-pipe ablations + HM=0 timing
    best_name = min(res["configs"], key=lambda k: res["configs"][k]["ms"])
    best_kw = dict(configs)[best_name]
    for k, v in best_kw.items():
        setattr(PTPB, k, v)
    print(f"\n=== BEST: {best_name} ({res['configs'][best_name]['ms']} ms) -> ablations + HM=0 ===", flush=True)
    z_bench = up(z_pt)
    for abl, lbl in [(1, "best_df_only"), (6, "best_comp_only"), (2, "best_no_xread"), (4, "best_no_write")]:
        PTPB.ABL = abl
        def _fa():
            _, p_ = PTPB.pair_trans_pb(z_bench, w12_16, w3_16, gz, bz, grid, pb=(wpb, gpb, bpb), pb_l1=True)
            ttnn.deallocate(p_)
        res[lbl] = bench(lbl, _fa)
    PTPB.ABL = 0
    # HM=0 (Transition only)
    def _fhm0():
        PTPB.pair_trans_pb(z_bench, w12_16, w3_16, gz, bz, grid, pb=None)
    res["best_hm0"] = bench("best_hm0 (trans only)", _fhm0)
    ttnn.deallocate(z_bench)
    ttnn.deallocate(z_run)

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {out_path}", flush=True)


if __name__ == "__main__":
    main()
