#!/usr/bin/env python3
"""v5 sweep + sub-stage attribution for pair_trans_pb:
Tests W1_HALF 4-instr pipelined SiLU, ALL_BF16 zero-reconfig, rstd_1p_fast (no cb_m1sq, VectorMode::C),
per-matmul fidelity (HiFi2 vs mixed vs LoFi with HiFi3 pb_fold & HiFi2 mean/gate), and FC3_SEP=0/1.
"""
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
    w12_16h, w3_16 = PTPB.weights(w1_pt, w2_pt, w3_pt, dev, dtype=ttnn.bfloat16, half_w1=True)
    w12_b8h, w3_b8h = PTPB.weights(w1_pt, w2_pt, w3_pt, dev, dtype=ttnn.bfloat8_b, half_w1=True)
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
        print(f"{name:38s} {med:7.4f} ms (@{cm:4.0f} MHz -> {norm1350:7.4f} @1350)", flush=True)
        return {"ms": med, "norm1350": norm1350, "aiclk_med": cm, "aiclk": s, "all": [round(x, 4) for x in dts]}

    res = {}

    # 1. Stock 3-op baseline (shipping bfp8 HiFi2)
    z_st = up(z_pt)
    xn = PLN.pair_ln(z_st, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
    PWS.pair_swiglu(xn, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_st)
    ttnn.deallocate(xn)
    pb_st = PLN.pair_ln_proj_hm(z_st, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
    acc_st = {"z_rel64": round(rel(ttnn.to_torch(z_st), z_ref), 6), "pb_rel64": round(rel(ttnn.to_torch(pb_st), pb_ref), 6)}
    ttnn.deallocate(pb_st)
    ttnn.deallocate(z_st)

    z_run = up(z_pt)
    def _run_st():
        xn_ = PLN.pair_ln(z_run, gz, bz, grid, memory_config=ttnn.L1_MEMORY_CONFIG)
        PWS.pair_swiglu(xn_, w12_b8, w3_b8, ttnn.MathFidelity.HiFi2, silu_poly=3, pack_silu=True, resid=z_run)
        ttnn.deallocate(xn_)
        hm_ = PLN.pair_ln_proj_hm(z_run, gpb, bpb, wpb, ckc_args, grid, memory_config=ttnn.L1_MEMORY_CONFIG, rank4=True)
        ttnn.deallocate(hm_)
    b = bench("stock_seq3_bfp8_HiFi2", _run_st)
    b.update(acc_st)
    print(f"  acc stock: {acc_st}", flush=True)
    res["stock_seq3_bfp8_HiFi2"] = b
    ttnn.deallocate(z_run)

    # 2. v5 fused sweep
    cases = [
        # Pure HiFi2 (zero accuracy risk)
        ("v5_H2_b1_ln1_all16_f3s0",  w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_H2_b1_ln1_fp32_f3s0",   w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=0, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_H2_b1_ln2_all16_f3s0",  w12_16h, w3_16, dict(B_MODE=1, LN1P=2, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_H2_b1_ln1_all16_f3s1",  w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=1, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_H2_b0_ln1_all16_f3s0",  w12_16h, w3_16, dict(B_MODE=0, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_H2_b1_ln1_bfp8_f3s0",   w12_b8h, w3_b8h,dict(B_MODE=1, LN1P=1, ALL_BF16=0, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        # Mixed fidelity: HiFi2 fc2/fc3 + LoFi fc1, or LoFi fc1/2/3 + HiFi3 pb + HiFi2 mean/gate
        ("v5_mix_L1_H2_H2_all16",    w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_mix_L1_L2_H2_all16",    w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="LoFi",  FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_LoFi_b1_ln1_all16_f3s0",w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="LoFi",  FC3_FID="LoFi",  GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_LoFi_b1_ln2_all16_f3s0",w12_16h, w3_16, dict(B_MODE=1, LN1P=2, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="LoFi",  FC3_FID="LoFi",  GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_LoFi_b1_ln1_bfp8_f3s0", w12_b8h, w3_b8h,dict(B_MODE=1, LN1P=1, ALL_BF16=0, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="LoFi",  FC3_FID="LoFi",  GATE_FID="HiFi2", PB_FID="HiFi3")),
        # Trans-only (MSA / no pb)
        ("v5_H2_b1_ln1_all16_to",    w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2", GATE_FID="HiFi2", PB_FID="HiFi3")),
        ("v5_LoFi_b1_ln1_all16_to",  w12_16h, w3_16, dict(B_MODE=1, LN1P=1, ALL_BF16=1, FC3_SEP=0, W1_HALF=1, FAST_RSQRT=1, FC1_FID="LoFi",  FC2_FID="LoFi",  FC3_FID="LoFi",  GATE_FID="HiFi2", PB_FID="HiFi3")),
    ]

    for name, w12_, w3_, kw in cases:
        PTPB.ABL = 0
        PTPB.STAGE_MASK = 63
        PTPB.CMP_BATCH = 4
        PTPB.J_CHUNK = 16
        PTPB.RB = 4
        PTPB.WB = 4
        PTPB.R_PACE = 1
        PTPB.PB_FOLD = 1
        PTPB.SQ_BF16 = 1
        PTPB.MEAN_FID = "HiFi2"
        PTPB.LN_FIDELITY = "HiFi2"
        PTPB.MM2X2_FC3 = 0
        for k, v in kw.items():
            setattr(PTPB, k, v)
        PTPB._CACHE.clear()
        is_to = name.endswith("_to")
        pb_arg = None if is_to else (wpb_c, bpb_f)

        z_chk = up(z_pt)
        ret = PTPB.pair_trans_pb(z_chk, w12_, w3_, gz, bz, grid, fidelity=ttnn.MathFidelity.HiFi2, resid=True, pb=pb_arg, pb_l1=True)
        if ret is None:
            print(f"{name:38s} DECLINED", flush=True)
            ttnn.deallocate(z_chk)
            continue
        z_o, pb_o = (ret, None) if is_to else ret
        zt = ttnn.to_torch(z_o)
        acc = {"z_rel64": round(rel(zt, z_ref), 6), "finite": bool(torch.isfinite(zt).all())}
        if pb_o is not None:
            pbt = ttnn.to_torch(pb_o)
            acc["pb_rel64"] = round(rel(pbt, pb_ref), 6)
            acc["finite"] = acc["finite"] and bool(torch.isfinite(pbt).all())
            ttnn.deallocate(pb_o)
        ttnn.deallocate(z_o)

        z_run = up(z_pt)
        def _run_pt(w12_=w12_, w3_=w3_, pb_arg=pb_arg, is_to=is_to, z_run=z_run):
            r_ = PTPB.pair_trans_pb(z_run, w12_, w3_, gz, bz, grid, fidelity=ttnn.MathFidelity.HiFi2, resid=True, pb=pb_arg, pb_l1=True)
            if not is_to:
                ttnn.deallocate(r_[1])
        b = bench(name, _run_pt)
        b.update(acc)
        print(f"  acc {name}: {acc}", flush=True)
        res[name] = b
        ttnn.deallocate(z_run)

    # 3. Sub-stage attribution on v5_H2_b1_ln1_all16_f3s0 and v5_LoFi_b1_ln1_all16_f3s0
    for tag, fids in [
        ("v5_H2", ("HiFi2", "HiFi2", "HiFi2")),
        ("v5_LoFi", ("LoFi", "LoFi", "LoFi")),
    ]:
        PTPB.B_MODE = 1
        PTPB.LN1P = 1
        PTPB.ALL_BF16 = 1
        PTPB.FC3_SEP = 0
        PTPB.W1_HALF = 1
        PTPB.FAST_RSQRT = 1
        PTPB.FC1_FID, PTPB.FC2_FID, PTPB.FC3_FID = fids
        PTPB.GATE_FID = "HiFi2"
        PTPB.PB_FID = "HiFi3"
        PTPB.MEAN_FID = "HiFi2"
        PTPB.ABL = 6
        z_run = up(z_pt)
        for sname, smask in [
            (f"{tag}_comp_empty", 0),
            (f"{tag}_comp_lnz", 1),
            (f"{tag}_comp_swiglu", 14),
            (f"{tag}_comp_fc3_resid", 16),
            (f"{tag}_comp_pb_fold", 32),
            (f"{tag}_comp_all", 63),
        ]:
            PTPB.STAGE_MASK = smask
            PTPB._CACHE.clear()
            def _run_s(z_run=z_run):
                _, p_ = PTPB.pair_trans_pb(z_run, w12_16h, w3_16, gz, bz, grid, fidelity=ttnn.MathFidelity.HiFi2,
                                           resid=True, pb=(wpb_c, bpb_f), pb_l1=True)
                ttnn.deallocate(p_)
            res[sname] = bench(sname, _run_s)
        ttnn.deallocate(z_run)

    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
