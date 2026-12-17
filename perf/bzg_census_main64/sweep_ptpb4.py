"""v4 kill-test: LoFi + bf16 weights vs bfp8 weights + HiFi2 + stage sub-attribution."""
import json
import os
import sys
import time
from pathlib import Path
import torch
import ttnn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from perf.bzg_census_main64.sweep_ptpb3 import (
    _clocksample, _read_clock, _ref_fp64, _rel_err,
)
import tt_bio.pair_ln as pair_ln_mod
import tt_bio.pair_swiglu_ws as swiglu_mod
import tt_bio.pair_trans_pb as ptpb


def bench(dev, fn, n_warm=5, n_rep=25):
    for _ in range(n_warm):
        out = fn()
        if isinstance(out, tuple):
            for t in out:
                if t is not None:
                    ttnn.deallocate(t)
        elif out is not None:
            ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n_rep):
        out = fn()
        if isinstance(out, tuple):
            for t in out:
                if t is not None:
                    ttnn.deallocate(t)
        elif out is not None:
            ttnn.deallocate(out)
    ttnn.synchronize_device(dev)
    dt = (time.perf_counter() - t0) / n_rep * 1000.0
    return dt


def main():
    os.environ["TT_METAL_DISPATCH_CORE_TYPE"] = "eth"
    chip = int(os.environ.get("BZG_CHIP", "16"))
    dev = ttnn.open_device(device_id=0)
    P, C, H, NH = 512, 128, 512, 4
    eps = 1e-5
    torch.manual_seed(42)
    # Realistic trunk pair tensor: mild row mean + heavy-tail outliers like Boltz-2 layer 48.
    z_host = (torch.randn(1, P, P, C) * 1.4 + 0.15 * torch.randn(1, P, P, 1)).to(torch.bfloat16)
    gz_host = (1.0 + 0.1 * torch.randn(C)).to(torch.bfloat16)
    bz_host = (0.05 * torch.randn(C)).to(torch.bfloat16)
    w1_host = (torch.randn(H, C) * (1.0 / C ** 0.5)).to(torch.bfloat16)
    w2_host = (torch.randn(H, C) * (1.0 / C ** 0.5)).to(torch.bfloat16)
    w3_host = (torch.randn(C, H) * (1.0 / H ** 0.5)).to(torch.bfloat16)
    gpb_host = (1.0 + 0.1 * torch.randn(C)).to(torch.bfloat16)
    bpb_host = (0.05 * torch.randn(C)).to(torch.bfloat16)
    wpb_host = (torch.randn(NH, C) * (1.0 / C ** 0.5)).to(torch.bfloat16)

    z_ref, pb_ref = _ref_fp64(z_host, gz_host, bz_host, w1_host, w2_host, w3_host, gpb_host, bpb_host, wpb_host, eps)
    z_tt = ttnn.from_torch(z_host, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    # Stock weights
    gz_st = pair_ln_mod.prep_param(gz_host, dev)
    bz_st = pair_ln_mod.prep_param(bz_host, dev)
    gpb_st = pair_ln_mod.prep_param(gpb_host, dev)
    bpb_st = pair_ln_mod.prep_param(bpb_host, dev)
    wpb_st = pair_ln_mod.prep_weight(wpb_host, dev)
    w12_ws_b8 = swiglu_mod.prep_w12(w1_host, w2_host, dev, dtype=ttnn.bfloat8_b)
    w3_ws_b8 = swiglu_mod.prep_w3(w3_host, dev, dtype=ttnn.bfloat8_b)
    w12_ws_16 = swiglu_mod.prep_w12(w1_host, w2_host, dev, dtype=ttnn.bfloat16)
    w3_ws_16 = swiglu_mod.prep_w3(w3_host, dev, dtype=ttnn.bfloat16)

    # pair_trans_pb weights
    w12_pt_16 = ptpb.prep_w12(w1_host, w2_host, dev, dtype=ttnn.bfloat16)
    w3_pt_16 = ptpb.prep_w3(w3_host, dev, dtype=ttnn.bfloat16)
    w12_pt_b8 = ptpb.prep_w12(w1_host, w2_host, dev, dtype=ttnn.bfloat8_b)
    w3_pt_b8 = ptpb.prep_w3(w3_host, dev, dtype=ttnn.bfloat8_b)
    gz_pt = ptpb.prep_param(gz_host, dev)
    bz_pt = ptpb.prep_param(bz_host, dev)
    gpb_pt = ptpb.prep_param(gpb_host, dev)
    bpb_pt = ptpb.prep_param(bpb_host, dev)
    wpb_pt_fold = ptpb.prep_pb_weight(wpb_host, dev, g_pb=gpb_host, fold=True)
    wpb_pt_raw = ptpb.prep_pb_weight(wpb_host, dev, fold=False)
    bpb_pt_fold = ptpb.prep_pb_bias_fold(wpb_host, bpb_host, dev)

    rows = []

    def record(name, fn, check=True):
        ptpb._CACHE.clear()
        ptpb._BOUND.clear()
        clk_log = f"/tmp/clk_v4_{name}.log"
        cp = _clocksample(chip, clk_log)
        try:
            dt = bench(dev, fn, n_warm=6, n_rep=30)
        finally:
            cp.terminate()
            try:
                cp.wait(timeout=3)
            except Exception:
                cp.kill()
        clk = _read_clock(clk_log)
        dt1350 = dt * (clk / 1350.0) if clk else None
        z_err, pb_err = None, None
        if check:
            out = fn()
            z_o, pb_o = out if isinstance(out, tuple) else (out, None)
            zt = ttnn.to_torch(z_o)
            z_err = _rel_err(zt, z_ref)
            if pb_o is not None:
                pbt = ttnn.to_torch(pb_o)
                pb_err = _rel_err(pbt, pb_ref)
                ttnn.deallocate(pb_o)
            ttnn.deallocate(z_o)
        row = dict(name=name, ms=round(dt, 4), clk=clk, ms1350=round(dt1350, 4) if dt1350 else None,
                   z_rel64=round(z_err, 6) if z_err is not None else None,
                   pb_rel64=round(pb_err, 6) if pb_err is not None else None)
        rows.append(row)
        print(f"{name:34s}  {dt:7.4f} ms  @{clk or 0:4d} MHz  -> {dt1350 or 0:7.4f} ms@1350  z={z_err}  pb={pb_err}", flush=True)

    # 1. Stock baselines
    def run_stock_seq3(w12, w3, fid):
        ln = pair_ln_mod.pair_ln(z_tt, gz_st, bz_st, eps=eps)
        zp = swiglu_mod.pair_swiglu_ws(ln, w12, w3, residual=z_tt, fidelity=fid)
        ttnn.deallocate(ln)
        pb = pair_ln_mod.pair_ln_proj_hm(zp, gpb_st, bpb_st, wpb_st, eps=eps)
        return zp, pb

    record("stock_seq3_bfp8_HiFi2", lambda: run_stock_seq3(w12_ws_b8, w3_ws_b8, ttnn.MathFidelity.HiFi2))
    record("stock_seq3_bf16_HiFi2", lambda: run_stock_seq3(w12_ws_16, w3_ws_16, ttnn.MathFidelity.HiFi2))
    record("stock_seq3_bf16_LoFi", lambda: run_stock_seq3(w12_ws_16, w3_ws_16, ttnn.MathFidelity.LoFi))
    record("stock_seq3_bfp8_LoFi", lambda: run_stock_seq3(w12_ws_b8, w3_ws_b8, ttnn.MathFidelity.LoFi))

    # 2. Fused pair_trans_pb configs: HiFi2 vs LoFi, bf16 vs bfp8, LN1P=0/1, B_MODE=0/1, PB_FOLD=0/1
    configs = [
        ("ptpb_bf16_HiFi2_ln1p0_b0", w12_pt_16, w3_pt_16, ttnn.MathFidelity.HiFi2, 0, 16, 0, 0, 1, 1, "HiFi2"),
        ("ptpb_bf16_HiFi2_ln1p1_b0", w12_pt_16, w3_pt_16, ttnn.MathFidelity.HiFi2, 0, 16, 1, 1, 1, 1, "HiFi2"),
        ("ptpb_bf16_LoFi_ln1p0_b0",  w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  0, 16, 0, 0, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_ln1p1_b0",  w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  0, 16, 1, 1, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_ln1p0_b1",  w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  1,  4, 0, 0, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_ln1p1_b1",  w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  1,  4, 1, 1, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_ln1p0_b2",  w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  2, 16, 0, 0, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_pbf0_ln1p0",w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  0, 16, 0, 0, 1, 0, "LoFi"),
        ("ptpb_bfp8_LoFi_ln1p0_b0",  w12_pt_b8, w3_pt_b8, ttnn.MathFidelity.LoFi,  0, 16, 0, 0, 1, 1, "LoFi"),
        ("ptpb_bfp8_LoFi_ln1p1_b0",  w12_pt_b8, w3_pt_b8, ttnn.MathFidelity.LoFi,  0, 16, 1, 1, 1, 1, "LoFi"),
        ("ptpb_bf16_LoFi_trans_only",w12_pt_16, w3_pt_16, ttnn.MathFidelity.LoFi,  0, 16, 0, 0, 1, 1, "LoFi"),
    ]
    for name, w12, w3, fid, b_mode, j_chunk, ln1p, sq_bf16, fc3_sep, pb_fold, gate_fid in configs:
        ptpb.ABL = 0
        ptpb.STAGE_MASK = 63
        ptpb.B_MODE = b_mode
        ptpb.J_CHUNK = j_chunk
        ptpb.LN1P = ln1p
        ptpb.SQ_BF16 = sq_bf16
        ptpb.FC3_SEP = fc3_sep
        ptpb.PB_FOLD = pb_fold
        ptpb.GATE_FID = gate_fid
        ptpb.R_PACE = 1
        ptpb.W_BATCH = 2
        if name.endswith("trans_only"):
            record(name, lambda w12=w12, w3=w3, fid=fid: ptpb.pair_trans_pb(
                z_tt, w12, w3, gz_pt, bz_pt, eps=eps, fidelity=fid))
        else:
            wpb_u = wpb_pt_fold if pb_fold else wpb_pt_raw
            bpb_u = bpb_pt_fold if pb_fold else bpb_pt
            record(name, lambda w12=w12, w3=w3, fid=fid, wpb_u=wpb_u, bpb_u=bpb_u: ptpb.pair_trans_pb(
                z_tt, w12, w3, gz_pt, bz_pt, w_pb=wpb_u, g_pb=gpb_pt, b_pb=bpb_u,
                eps=eps, fidelity=fid, hm=True))

    # 3. Stage attribution at LoFi (bf16, ln1p=0, b_mode=0, pb_fold=1)
    ptpb.B_MODE = 0
    ptpb.J_CHUNK = 16
    ptpb.LN1P = 0
    ptpb.SQ_BF16 = 0
    ptpb.FC3_SEP = 1
    ptpb.PB_FOLD = 1
    ptpb.GATE_FID = "LoFi"
    ptpb.ABL = 6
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
        ptpb.STAGE_MASK = smask
        record(sname, lambda: ptpb.pair_trans_pb(
            z_tt, w12_pt_16, w3_pt_16, gz_pt, bz_pt,
            w_pb=wpb_pt_fold, g_pb=gpb_pt, b_pb=bpb_pt_fold,
            eps=eps, fidelity=ttnn.MathFidelity.LoFi, hm=True), check=False)

    out_path = os.environ.get("OUT_JSON", "/tmp/sweep_ptpb4.json")
    Path(out_path).write_text(json.dumps(rows, indent=2))
    ttnn.close_device(dev)


if __name__ == "__main__":
    main()
