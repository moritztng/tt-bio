#!/usr/bin/env python3
"""D3b: `sig_bf16.sigmoid` against ttnn's own sigmoid. (1) bit-identity on every one of the 65536 bfloat16 bit
patterns and on the hoisted conditioning linear's real output (`ttnn.linear(..., activation="sigmoid")`, which on
ttnn's own grid runs the matmul then this same unary pass); (2) synced wall on [1, 512, 36864] bf16 DRAM, the two
hoist sigmoids' shape, interleaved arms, K calls between syncs, AICLK sampled during."""
import argparse, json, statistics as st, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample
from tt_bio import sig_bf16


def bits(t):
    return ttnn.to_torch(t).view(torch.int16)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arms", default="8x2,8x4,4x4,8x8")
    ap.add_argument("--l1", action="store_true", help="also time L1 in / L1 out on a 1/12 slice (SFPU rate)")
    a = ap.parse_args()
    global ARMS
    ARMS = [tuple(int(v) for v in t.split("x")) for t in a.arms.split(",")]
    dev = ttnn.open_device(device_id=0)
    res = {"exact": {}, "cells": []}
    try:
        # (1a) every bfloat16 bit pattern
        allb = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).reshape(1, 256, 256)
        x = ttnn.from_torch(allb, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ref, got = bits(ttnn.sigmoid(x)), bits(sig_bf16.sigmoid(x))
        fin = torch.isfinite(allb.reshape(ref.shape).float())
        res["exact"]["all_bf16_patterns_equal"] = bool(torch.equal(ref, got))
        res["exact"]["all_bf16_finite_mismatch"] = int((ref != got)[fin].sum())
        # (1b) the real hoist linear: [1, 512, 768] x [768, 36864] + bias, HiFi4 fp32 dest, ttnn's own grid
        torch.manual_seed(1)
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        s = ttnn.from_torch(torch.randn(1, 512, 768), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.randn(768, 36864) * 0.05, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.randn(1, 36864) * 0.5, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        fused = bits(ttnn.linear(s, w, bias=b, compute_kernel_config=ckc, activation="sigmoid"))
        y = ttnn.linear(s, w, bias=b, compute_kernel_config=ckc)
        res["exact"]["linear_act_equal"] = bool(torch.equal(fused, bits(sig_bf16.sigmoid(y))))
        res["exact"]["linear_act_vs_ttnn_sigmoid_equal"] = bool(torch.equal(fused, bits(ttnn.sigmoid(y))))
        print(res["exact"], flush=True)
        # (2) timing
        arms = {"ttnn": lambda: ttnn.sigmoid(y), "clone": lambda: ttnn.clone(y)}
        for gran, depth in ARMS:
            arms[f"sig_g{gran}d{depth}"] = (lambda g=gran, d=depth: sig_bf16.sigmoid(y, gran=g, depth=d))
        if a.l1:
            yl = ttnn.from_torch(torch.randn(1, 512, 3072) * 4, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)
            arms["l1_ttnn"] = lambda: ttnn.sigmoid(yl)
            arms["l1_clone"] = lambda: ttnn.clone(yl)
            arms["l1_sig_g8d4"] = lambda: sig_bf16.sigmoid(yl, gran=8, depth=4)
        for f in list(arms.values()) * 2:
            ttnn.deallocate(f())
        ttnn.synchronize_device(dev)
        ts = {k: [] for k in arms}
        with clocksample.during(period=0.2) as clk:
            for _ in range(a.reps):
                for k, f in arms.items():
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    outs = [f() for _ in range(a.k)]
                    ttnn.synchronize_device(dev)
                    ts[k].append((time.perf_counter() - t0) / a.k)
                    for o in outs:
                        ttnn.deallocate(o)
        for k in arms:
            c = {"arm": k, "us": round(1e6 * st.median(ts[k]), 1), "us_min": round(1e6 * min(ts[k]), 1)}
            res["cells"].append(c)
            print(c, flush=True)
        res["aiclk"] = clk.summary()
        print(res["aiclk"], flush=True)
    finally:
        Path(a.out).write_text(json.dumps(res, indent=1))
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
