#!/usr/bin/env python3
"""Per-pipe kill-test on the fused `pair_trans_pb` kernel (the op that replaced `pair_swiglu_ws`).

CENSUSMAIN64 measured the fused kernel at 0.733 ms/call normalized to 1350 MHz against a
134.2 MB/call DRAM roof of 0.31-0.35 ms. This locates the remaining ~0.38 ms/call: which pipe
(DRAM read, DRAM write, LN, fc1, fc2, silu+gate, fc3, pb epilogue) actually holds it, measured
in situ in the production configuration rather than in a standalone bench.

`ABL` bits kill a pipe without changing the rest of the program:
  1 = compute body skipped (reader + writer still move every byte) -> DRAM floor in situ
  2 = reader's `noc_async_read_page` skipped (compute runs on stale L1)
  4 = writer's `noc_async_write_page` skipped
`STAGE_MASK` bits keep a stage: 1 LN, 2 fc1, 4 fc2, 8 silu+gate, 16 fc3, 32 pb epilogue.

Every row carries the AICLK sampled DURING the calls and the board power over the same window,
because this cell is power-capped (state/bzg/POWER.md) and a compute saving under a held 130 W
converts at well under 1:1.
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

# Production wiring (tenstorrent.py `Transition.pair_trans_pb`), v5b winner `H2_ln2_b0_f3s1_2x2_0`.
PROD = dict(B_MODE=0, LN1P=2, ALL_BF16=1, FC3_SEP=1, MM2X2_FC3=0, R_PACE=1,
            FC1_FID="HiFi2", FC2_FID="HiFi2", FC3_FID="HiFi2",
            GATE_FID="HiFi2", PB_FID="HiFi3", MEAN_FID="HiFi2",
            LN_FIDELITY="HiFi2", SQ_BF16=1, W1_HALF=1, FAST_RSQRT=1, PB_FOLD=1,
            CMP_BATCH=4, J_CHUNK=16, RB=4, WB=4)

# (name, ABL, STAGE_MASK, note)
CASES = [
    ("full",          0, 63, "production: everything on"),
    ("df_only",       1, 63, "compute off, both DRAM directions on -> DRAM floor in situ"),
    ("comp_only",     6, 63, "no DRAM read, no DRAM write"),
    ("no_rd",         2, 63, "DRAM read off"),
    ("no_wr",         4, 63, "DRAM write off"),
    ("empty",         7, 63, "no compute, no DRAM -> dispatch + CB plumbing floor"),
    ("no_ln",         0, 62, "LayerNorm off"),
    ("no_fc1",        0, 61, "fc1 off"),
    ("no_fc2",        0, 59, "fc2 off"),
    ("no_silu_gate",  0, 55, "silu + gate off"),
    ("no_fc3",        0, 47, "fc3 off"),
    ("no_pb",         0, 31, "APB pair-bias epilogue off (= trans-only cost)"),
    ("ln_pb_only",    0, 33, "LN + pb epilogue only (whole SwiGLU off)"),
    ("stages_off",    0,  0, "all compute stages off, CB plumbing + DRAM on"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--ncalls", type=int, default=32)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--only", default="", help="comma-separated case names")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    import tt_bio.pair_trans_pb as PTPB

    dev = T.get_device()
    grid = tuple(T.COMPUTE_GRID_MAIN)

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

    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gz, bz = up(gz_pt.reshape(1, 1, 1, C)), up(bz_pt.reshape(1, 1, 1, C))
    wpb_c, bpb_f = PTPB.fold_pb_weights(gpb_pt, bpb_pt, wpb_pt, dev)
    w12, w3 = PTPB.weights(w1_pt, w2_pt, w3_pt, dev, dtype=ttnn.bfloat16, half_w1=bool(PROD["W1_HALF"]))
    rel = lambda x, y: float((x.double() - y).norm() / y.norm())

    def clk_med(s):
        for v in s.values():
            if isinstance(v, dict) and "median" in v:
                return float(v["median"]), float(v["min"]), float(v["max"]), int(v["n"])
        return 0.0, 0.0, 0.0, 0

    res = {"S": S, "ncalls": a.ncalls, "reps": a.reps, "prod": PROD, "cases": {}}
    want = set(x for x in a.only.split(",") if x)

    for name, abl, sm, note in CASES:
        if want and name not in want:
            continue
        for k, v in PROD.items():
            setattr(PTPB, k, v)
        PTPB.ABL, PTPB.STAGE_MASK = abl, sm
        PTPB._CACHE.clear()

        z_run = up(z_pt)
        call = lambda: PTPB.pair_trans_pb(z_run, w12, w3, gz, bz, grid,
                                          fidelity=ttnn.MathFidelity.HiFi2, resid=True,
                                          pb=(wpb_c, bpb_f), pb_l1=True)
        ret = call()
        if ret is None:
            print(f"{name:14s} DECLINED", flush=True)
            ttnn.deallocate(z_run)
            continue
        acc = {}
        if (abl, sm) == (0, 63):
            zt = ttnn.to_torch(ret[0])
            acc = {"z_rel64": round(rel(zt, z_ref), 6), "finite": bool(torch.isfinite(zt).all())}
        ttnn.deallocate(ret[1])

        def once():
            r = call()
            ttnn.deallocate(r[1])

        for _ in range(4):
            once()
        ttnn.synchronize_device(dev)
        dts = []
        with during(period=0.15) as clk:
            for _ in range(a.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(a.ncalls):
                    once()
                ttnn.synchronize_device(dev)
                dts.append((time.perf_counter() - t0) * 1e3 / a.ncalls)
        med = round(statistics.median(dts), 4)
        cm, cmin, cmax, cn = clk_med(clk.summary())
        pw = [w for ws in clk.power.values() for w in ws if w is not None]
        row = {"abl": abl, "stage_mask": sm, "note": note, "ms": med,
               "norm1350": round(med * (cm / 1350.0), 4) if cm > 0 else None,
               "aiclk_med": cm, "aiclk_min": cmin, "aiclk_max": cmax, "aiclk_n": cn,
               "w_mean": round(statistics.mean(pw), 1) if pw else None,
               "w_max": round(max(pw), 1) if pw else None, "w_n": len(pw),
               "mJ_per_call": round(statistics.mean(pw) * med, 2) if pw else None,
               "all": [round(x, 4) for x in dts]}
        row.update(acc)
        res["cases"][name] = row
        print(f"{name:14s} {med:7.4f} ms  @{cm:4.0f} MHz (n={cn})  -> {row['norm1350']} @1350  "
              f"{row['w_mean']} W  {acc}", flush=True)
        ttnn.deallocate(z_run)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")

    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
