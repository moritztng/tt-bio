#!/usr/bin/env python3
"""D3b feasibility: is the hoist's separate sigmoid pass ([512, 36864] bf16, 2 a step, 310 us each in the step
profile) bound by DRAM or by SFPU work? Same shape through ttnn.sigmoid, ttnn.relu (cheap SFPU, same bytes) and
ttnn.clone, DRAM and L1 (a 1/12 slice), K calls between syncs. If sigmoid ~ relu, moving it into consumers saves
its bytes; if sigmoid >> relu, its cost is SFPU cycles and moving it only moves them. AICLK sampled during."""
import argparse, json, statistics as st, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
import clocksample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=15)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    dev = ttnn.open_device(device_id=0)
    try:
        g = dev.compute_with_storage_grid_size()
        res = {"grid": [int(g.x), int(g.y)], "cells": []}
        torch.manual_seed(0)
        with clocksample.during(period=0.2) as clk:
            for cols, mc in ((36864, ttnn.DRAM_MEMORY_CONFIG), (3072, ttnn.DRAM_MEMORY_CONFIG), (3072, ttnn.L1_MEMORY_CONFIG)):
                x = ttnn.from_torch(torch.randn(1, 512, cols) * 2, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                    device=dev, memory_config=mc)
                ops = {"sigmoid": lambda: ttnn.sigmoid(x, memory_config=mc), "relu": lambda: ttnn.relu(x, memory_config=mc),
                       "exp": lambda: ttnn.exp(x, memory_config=mc), "clone": lambda: ttnn.clone(x, memory_config=mc)}
                for _ in range(2):
                    for f in ops.values():
                        ttnn.deallocate(f())
                ttnn.synchronize_device(dev)
                ts = {k: [] for k in ops}
                for _ in range(a.reps):
                    for k, f in ops.items():
                        ttnn.synchronize_device(dev)
                        t0 = time.perf_counter()
                        outs = [f() for _ in range(a.k)]
                        ttnn.synchronize_device(dev)
                        ts[k].append((time.perf_counter() - t0) / a.k)
                        for o in outs:
                            ttnn.deallocate(o)
                for k in ops:
                    c = {"cols": cols, "mem": "L1" if mc == ttnn.L1_MEMORY_CONFIG else "DRAM", "op": k,
                         "us": round(1e6 * st.median(ts[k]), 1), "us_min": round(1e6 * min(ts[k]), 1)}
                    res["cells"].append(c)
                    print(c, flush=True)
                ttnn.deallocate(x)
        res["aiclk"] = clk.summary()
        print(res["aiclk"], flush=True)
        Path(a.out).write_text(json.dumps(res, indent=1))
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    main()
