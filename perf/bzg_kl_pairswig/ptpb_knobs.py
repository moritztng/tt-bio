#!/usr/bin/env python3
"""Row-tile batching sweep on the fused `pair_trans_pb` kernel.

`ptpb_pipes.py` showed the kernel is compute-bound (compute alone is 94 % of the call, the DRAM pipes
are at their roof) and that dropping any single stage saves far more than that stage's own time, which
is what a serialized per-row-tile chain looks like. The cheapest test of that reading is the batching
knobs the kernel already has: `CMP_BATCH` (row tiles per compute batch) and `J_CHUNK` (hidden chunk),
plus the reader/writer batches `RB` / `WB`. If the chain is per-batch init and reconfig, a wider batch
amortizes it and the time falls without touching a line of kernel code.

Accuracy is checked on every arm (`z_rel64` against the fp64 reference), because a wider batch changes
accumulation order, not just scheduling.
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

from ptpb_pipes import PROD  # noqa: E402  (same production config, one definition)

ENERGY_CASES = [
    # Same math, different schedule: under a held 130 W these should tie if the call is energy-bound.
    ("prod",          dict()),
    ("b2",            dict(CMP_BATCH=2)),
    ("b16_j32",       dict(CMP_BATCH=16, J_CHUNK=32)),
    # Different energy, same schedule: these should move in proportion to J/call.
    ("fc_lofi",       dict(FC1_FID="LoFi", FC2_FID="LoFi", FC3_FID="LoFi")),
    ("fc_hifi3",      dict(FC1_FID="HiFi3", FC2_FID="HiFi3", FC3_FID="HiFi3")),
    ("fc_hifi4",      dict(FC1_FID="HiFi4", FC2_FID="HiFi4", FC3_FID="HiFi4")),
    ("prod_again",    dict()),
]

CASES = [
    ("prod_b4_j16",   dict()),
    ("b2_j16",        dict(CMP_BATCH=2)),
    ("b8_j16",        dict(CMP_BATCH=8)),
    ("b16_j16",       dict(CMP_BATCH=16)),
    ("b4_j8",         dict(J_CHUNK=8)),
    ("b4_j32",        dict(J_CHUNK=32)),
    ("b8_j32",        dict(CMP_BATCH=8, J_CHUNK=32)),
    ("b8_j8",         dict(CMP_BATCH=8, J_CHUNK=8)),
    ("b16_j32",       dict(CMP_BATCH=16, J_CHUNK=32)),
    ("b8_rb8_wb8",    dict(CMP_BATCH=8, RB=8, WB=8)),
    ("b8_j32_rb8wb8", dict(CMP_BATCH=8, J_CHUNK=32, RB=8, WB=8)),
    ("b4_rp0",        dict(R_PACE=0)),
    ("b8_rp2",        dict(CMP_BATCH=8, R_PACE=2)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--ncalls", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=7)
    ap.add_argument("--set", choices=["knobs", "energy"], default="knobs")
    a = ap.parse_args()

    import torch
    import torch.nn.functional as F
    torch.set_grad_enabled(False)
    import ttnn
    import tt_bio.tenstorrent as T
    import tt_bio.pair_trans_pb as PTPB
    sys.path.insert(0, str(HERE))
    from clkproc import Sampler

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
    lnp64 = F.layer_norm(z_ref, (C,), gpb_pt.double(), bpb_pt.double(), 1e-5)
    pb_ref = (lnp64 @ wpb_pt.double()).permute(0, 3, 1, 2).contiguous()

    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    gz, bz = up(gz_pt.reshape(1, 1, 1, C)), up(bz_pt.reshape(1, 1, 1, C))
    wpb_c, bpb_f = PTPB.fold_pb_weights(gpb_pt, bpb_pt, wpb_pt, dev)
    w12, w3 = PTPB.weights(w1_pt, w2_pt, w3_pt, dev, dtype=ttnn.bfloat16, half_w1=bool(PROD["W1_HALF"]))
    rel = lambda x, y: float((x.double() - y).norm() / y.norm())

    res = {"S": S, "ncalls": a.ncalls, "reps": a.reps, "prod": PROD, "cases": {}}
    sampler = Sampler(str(Path(a.out).with_suffix(".clk.tsv")), period=0.05)

    for name, kw in (ENERGY_CASES if a.set == "energy" else CASES):
        for k, v in PROD.items():
            setattr(PTPB, k, v)
        PTPB.ABL, PTPB.STAGE_MASK = 0, 63
        for k, v in kw.items():
            setattr(PTPB, k, v)
        PTPB._CACHE.clear()

        z_run = up(z_pt)
        call = lambda: PTPB.pair_trans_pb(z_run, w12, w3, gz, bz, grid,
                                          fidelity=ttnn.MathFidelity.HiFi2, resid=True,
                                          pb=(wpb_c, bpb_f), pb_l1=True)
        try:
            ret = call()
        except Exception as e:
            print(f"{name:14s} RAISED {type(e).__name__}: {str(e)[:120]}", flush=True)
            res["cases"][name] = {"knobs": kw, "error": f"{type(e).__name__}: {str(e)[:300]}"}
            ttnn.deallocate(z_run)
            Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
            continue
        if ret is None:
            print(f"{name:14s} DECLINED", flush=True)
            res["cases"][name] = {"knobs": kw, "declined": True}
            ttnn.deallocate(z_run)
            continue
        zt, pbt = ttnn.to_torch(ret[0]), ttnn.to_torch(ret[1])
        acc = {"z_rel64": round(rel(zt, z_ref), 6), "pb_rel64": round(rel(pbt, pb_ref), 6),
               "finite": bool(torch.isfinite(zt).all() and torch.isfinite(pbt).all())}
        ttnn.deallocate(ret[1])

        def once():
            r = call()
            ttnn.deallocate(r[1])

        for _ in range(4):
            once()
        ttnn.synchronize_device(dev)
        dts = []
        with sampler as clk:
            w0 = time.time()
            for _ in range(a.reps):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                for _ in range(a.ncalls):
                    once()
                ttnn.synchronize_device(dev)
                dts.append((time.perf_counter() - t0) * 1e3 / a.ncalls)
            win = clk.window(w0, time.time())
        med = round(statistics.median(dts), 4)
        cm = win.get("aiclk_med")
        row = {"knobs": kw, "ms": med, "norm1350": round(med * (cm / 1350.0), 4) if cm else None,
               "mJ_per_call": round(win["w_mean"] * med, 2) if win.get("w_mean") else None,
               "clock_artifact": bool(cm and cm < 1200), "all": [round(x, 4) for x in dts]}
        row.update(win)
        row.update(acc)
        res["cases"][name] = row
        print(f"{name:14s} {med:7.4f} ms  @{cm} MHz (n={win.get('aiclk_n')})  -> {row['norm1350']} @1350  "
              f"{win.get('w_mean')} W  z_rel64={acc['z_rel64']}", flush=True)
        ttnn.deallocate(z_run)
        Path(a.out).write_text(json.dumps(res, indent=2) + "\n")

    Path(a.out).write_text(json.dumps(res, indent=2) + "\n")
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
