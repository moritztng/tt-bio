#!/usr/bin/env python3
"""Price D3f: the token DiT's hoisted conditioning linear [M,768]x[768,36864] per 512 rows, at M = 512 x G.

At G = 1 this is the traced step's `dit_shoist` linear (446 us a call in the step profile). If a block of G steps
runs at a lower cost per 512 rows, batching the conditioning across steps (dit_cond_steps, which the schedule
allows) is worth that difference x 3 linears x 200 steps. The sigmoid pass is timed separately: it is
elementwise and does not gain from batching. Synced wall over `--reps` calls after warm-up, AICLK sampled during.
"""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()
import torch  # noqa: E402
import ttnn  # noqa: E402
import clocksample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    try:
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        w = ttnn.from_torch(torch.randn(768, 36864) * 0.03, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.randn(1, 36864) * 0.03, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        res = {"cells": []}
        with clocksample.during(period=0.2) as clk:
            for g in (1, 2, 4):
                x = ttnn.from_torch(torch.randn(1, 512 * g, 768), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=dev)
                for v in ("plain", "bias_sig", "sig_only"):
                    def run():
                        if v == "plain":
                            return ttnn.linear(x, w, compute_kernel_config=ckc)
                        if v == "bias_sig":
                            return ttnn.linear(x, w, bias=b, compute_kernel_config=ckc, activation="sigmoid")
                        y = ttnn.linear(x, w, compute_kernel_config=ckc)
                        ttnn.synchronize_device(dev)
                        t = time.perf_counter()
                        z = ttnn.sigmoid(y)
                        ttnn.synchronize_device(dev)
                        run.t = time.perf_counter() - t
                        ttnn.deallocate(y)
                        return z
                    for _ in range(3):
                        ttnn.deallocate(run())
                    ttnn.synchronize_device(dev)
                    ts = []
                    for _ in range(a.reps):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        o = run()
                        ttnn.synchronize_device(dev)
                        ts.append(run.t if v == "sig_only" else time.perf_counter() - t0)
                        ttnn.deallocate(o)
                    us = 1e6 * st.median(ts)
                    res["cells"].append({"G": g, "v": v, "us": round(us, 1), "us_per_512rows": round(us / g, 1)})
                    print(res["cells"][-1], flush=True)
                ttnn.deallocate(x)
        res["aiclk"] = clk.summary()
        print(res["aiclk"], flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
