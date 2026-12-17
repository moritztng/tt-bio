#!/usr/bin/env python3
"""Price D3b': the hoist's sigmoid as `dit_sigf32` runs it (silu_f32 overlay, approx-mode sigmoid on the fp32
dest) against the shipped `activation="sigmoid"`, on the token DiT conditioning linear [512,768]x[768,36864]
with bias, HiFi4, fp32 dest, on the model's core grid. Synced wall per call, AICLK sampled during, max abs error
of each against a float64 reference on the same bf16 operands."""
import argparse
import json
import statistics as st
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402

ensure_p300_mesh_descriptor()
from tt_bio import metal_overlay  # noqa: E402

metal_overlay.enable(("silu_f32",))
import torch  # noqa: E402
import ttnn  # noqa: E402
import clocksample  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(0)
        ckc = ttnn.types.BlackholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                                      fp32_dest_acc_en=True, packer_l1_acc=True)
        xt = (torch.randn(1, 512, 768)).bfloat16()
        wt = (torch.randn(768, 36864) * 0.05).bfloat16()
        bt = (torch.randn(1, 36864) * 0.5).bfloat16()
        ref = torch.sigmoid(xt.double() @ wt.double() + bt.double())
        x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        grid = ttnn.CoreGrid(y=10, x=11)
        arms = {"ship_sigmoid": "sigmoid", "sigf32": T._SIGMOID_F32}
        res = {"cells": []}
        with clocksample.during(period=0.2) as clk:
            for name, act in arms.items():
                for g in ("grid", "auto"):
                    kw = dict(core_grid=grid) if g == "grid" else {}
                    def run():
                        return ttnn.linear(x, w, bias=b, compute_kernel_config=ckc, activation=act, **kw)
                    o = run()
                    err = (ttnn.to_torch(o).double().reshape(ref.shape) - ref).abs()
                    ttnn.deallocate(o)
                    for _ in range(3):
                        ttnn.deallocate(run())
                    ts = []
                    for _ in range(a.reps):
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        o = run()
                        ttnn.synchronize_device(dev)
                        ts.append(time.perf_counter() - t0)
                        ttnn.deallocate(o)
                    c = {"arm": name, "grid": g, "us": round(1e6 * st.median(ts), 1),
                         "max_err": float(err.max()), "mean_err": float(err.mean())}
                    res["cells"].append(c)
                    print(c, flush=True)
        res["aiclk"] = clk.summary()
        print(res["aiclk"], flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
