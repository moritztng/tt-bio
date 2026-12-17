#!/usr/bin/env python3
"""v4 kill-test: LoFi + bf16 weights vs bfp8 weights + HiFi2 + sub-stage attribution for pair_trans_pb."""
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

    # 1. Stock 3-op baselines: bfp8/bf16 x HiFi2/LoFi
    for sname, w12_, w3_, fid in [
        ("stock_seq3_bfp8_HiFi2", w12_b8, w3_b8, ttnn.MathFidelity.HiFi2),
        ("stock_seq3_bf16_HiFi2", w12_16, w3_16, ttnn.MathFidelity.HiFi2),
        ("stock_seq3_bf16_LoFi",  w12_16, w3_16, ttnn.MathFidelity.LoFi),
        ("stock_seq3_bfp8_LoFi",  w12_b8, w3_b8, ttnn.MathFidelity.LoFi),
    ]:
        z_st = up(z_pt)
        xn = PLN.pair_ln(z_st, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn, w12_, w3_, fid, silu_poly=3, pack_silu=True, resid=z_st)
        ttnn.deallocate(xn)
        pb_st = PLN.pair_ln_proj_hm(z_st, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        acc = {
            "z_rel64": round(rel(ttnn.to_torch(z_st), z_ref), 6),
            "pb_rel64": round(rel(ttnn.to_torch(pb_st), pb_ref), 6),
        }
        ttnn.deallocate(pb_st)
        ttnn.deallocate(z_st)

        z_run = up(z_pt)
        def _run_st(w12_=w12_, w3_=w3_, fid=fid, z_run=z_run):
            xn_ = PLN.pair_ln(z_run, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
            PWS.pair_swiglu(xn_, w12_, w3_, fid, silu_poly=3, pack_silu=True, resid=z_run)
            ttnn.deallocate(xn_)
            hm_ = PLN.pair_ln_proj_hm(z_run, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
            ttnn.deallocate(hm_)
        b = bench(sname, _run_st)
        b.update(acc)
        print(f"  acc {sname}: z_rel64={acc['z_rel64']} pb_rel64={acc['pb_rel64']}", flush=True)
        res[sname] = b
        ttnn.deallocate(z_run)

    # 2. Fused pair_trans_pb: HiFi2 vs LoFi, bf16 vs bfp8, LN1P=0/1, B_MODE=0/1/2, PB_FOLD=0/1
    cases = [
        ("ptpb_bf16_HiFi2_ln1p0_b0", w12_16, w3_16, ttnn.MathFidelity.HiFi2, dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="HiFi2")),
        ("ptpb_bf16_HiFi2_ln1p1_b0", w12_16, w3_16, ttnn.MathFidelity.HiFi2, dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1, PB_FOLD=1, GATE_FID="HiFi2")),
        ("ptpb_bf16_LoFi_ln1p0_b0",  w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_ln1p1_b0",  w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_ln1p0_b1",  w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=1, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_ln1p1_b1",  w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=1, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_ln1p0_b2",  w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=2, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_pbf0_ln1p0",w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=0, GATE_FID="LoFi")),
        ("ptpb_bfp8_LoFi_ln1p0_b0",  w12_b8, w3_b8, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bfp8_LoFi_ln1p1_b0",  w12_b8, w3_b8, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=1, SQ_BF16=1, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
        ("ptpb_bf16_LoFi_trans_only",w12_16, w3_16, ttnn.MathFidelity.LoFi,  dict(B_MODE=0, J_CHUNK=16, LN1P=0, SQ_BF16=0, FC3_SEP=1, PB_FOLD=1, GATE_FID="LoFi")),
    ]
    for name, w12_, w3_, fid, kw in cases:
        PTPB.ABL = 0
        PTPB.STAGE_MASK = 63
        PTPB.CMP_BATCH = 4
        PTPB.RB = 4
        PTPB.WB = 4
        PTPB.R_PACE = 1
        PTPB.LN_FIDELITY = "HiFi2"
        PTPB.MM2X2_FC3 = 0
        for k, v in kw.items():
            setattr(PTPB, k, v)
        PTPB._clear_caches()
        is_to = name.endswith("trans_only")
        pbf = kw["PB_FOLD"]
        pb_arg = None if is_to else ((wpb_c, gpb, bpb_f) if pbf else (wpb, gpb, bpb))

        z_chk = up(z_pt)
        z_o, pb_o = PTPB.pair_trans_pb(z_chk, w12_, w3_, gz, bz, grid, pb=pb_arg, fidelity=fid, hm=(not is_to), resid=True,
                                       pb_memory_config=ttnn.L1_MEMORY_CONFIG)
        zt = ttnn.to_torch(z_o)
        acc = {"z_rel64": round(rel(zt, z_ref), 6), "finite": bool(torch.isfinite(zt).all())}
        if pb_o is not None:
            pbt = ttnn.to_torch(pb_o)
            acc["pb_rel64"] = round(rel(pbt, pb_ref), 6)
            acc["finite"] = acc["finite"] and bool(torch.isfinite(pbt).all())
            ttnn.deallocate(pb_o)
        ttnn.deallocate(z_o)

        z_run = up(z_pt)
        def _run_pt(w12_=w12_, w3_=w3_, fid=fid, pb_arg=pb_arg, is_to=is_to, z_run=z_run):
            _, p_ = PTPB.pair_trans_pb(z_run, w12_, w3_, gz, bz, grid, pb=pb_arg, fidelity=fid, hm=(not is_to), resid=True,
                                       pb_memory_config=ttnn.L1_MEMORY_CONFIG)
            if p_ is not None:
                ttnn.deallocate(p_)
        b = bench(name, _run_pt)
        b.update(acc)
        print(f"  acc {name}: {acc}", flush=True)
        res[name] = b
        ttnn.deallocate(z_run)

    # 3. Sub-stage attribution at LoFi (bf16, ln1p=0, b_mode=0, pb_fold=1)
    PTPB.B_MODE = 0
    PTPB.J_CHUNK = 16
    PTPB.LN1P = 0
    PTPB.SQ_BF16 = 0
    PTPB.FC3_SEP = 1
    PTPB.PB_FOLD = 1
    PTPB.GATE_FID = "LoFi"
    PTPB.LN_FIDELITY = "HiFi2"
    PTPB.ABL = 6
    z_run = up(z_pt)
    for sname, smask in [
        ("lofi_comp_empty", 0),
        ("lofi_comp_lnz", 1),
        ("lofi_comp_fc1", 2),
        ("lofi_comp_fc2", 4),
        ("lofi_comp_gate", 8),
        ("lofi_comp_fc3_resid", 16),
        ("lofi_comp_pb_fold", 32),
        ("lofi_comp_all", 63),
    ]:
        PTPB.STAGE_MASK = smask
        PTPB._clear_caches()
        def _run_s(z_run=z_run):
            _, p_ = PTPB.pair_trans_pb(z_run, w12_16, w3_16, gz, bz, grid, pb=(wpb_c, gpb, bpb_f),
                                       fidelity=ttnn.MathFidelity.LoFi, hm=True, resid=True,
                                       pb_memory_config=ttnn.L1_MEMORY_CONFIG)
            ttnn.deallocate(p_)
        res[sname] = bench(sname, _run_s)
    ttnn.deallocate(z_run)

    Path(a.out).write_text(json.dumps(res, indent=2))
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
