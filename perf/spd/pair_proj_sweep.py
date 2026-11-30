#!/usr/bin/env python3
"""Per-call time of a pair projection [1,S,S,C] x [C,C] at every token bucket, as the trimul tail calls it.

Mol-1's Pairformer (c_z 320) spends 1.9 s of a 512-token fold in `_trimul_out_proj`, 5.6 s at 544, 2.1 s at 576
and 7.7 s at 640 (artifacts/spd-bet-plancliff/ab/tt). Nothing in the Python plan steps there, so this times the
call alone over the ladder. Arms:

  served   `_pair_proj_linear(l1_out=True)`, the call the tail makes, with the exit it took
  grid     `ttnn.linear(core_grid=...)`, ttnn's own plan
  mm       `minimal_matmul` with no config (a different K fold, so not bit-identical to `served`)
  bw<k>    `ttnn.linear` on `_pair_proj_program_config` at in0_block_w k (1 is ttnn's own K order with a 5-row drain)

Operands are zeros above `--exact-max` tokens (time does not depend on the values) and random at or below it, where
every arm's output is compared with `served`'s and `grid`'s (torch.equal). bf16, DRAM. Median of `--reps` bursts of `--inner` calls
between device syncs. `t0`/`t1` are epoch seconds per cell, to join against the AICLK log the job runner keeps.
"""
import argparse, json, statistics, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import torch  # noqa: E402
import ttnn  # noqa: E402
from tt_bio import tenstorrent as tt  # noqa: E402


def timed(dev, fn, inner, reps):
    for _ in range(2):
        o = fn(); ttnn.synchronize_device(dev); ttnn.deallocate(o)
    ts = []
    for _ in range(reps):
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(inner):
            ttnn.deallocate(fn())
        ttnn.synchronize_device(dev)
        ts.append((time.perf_counter() - t0) / inner)
    return 1e3 * statistics.median(ts), 1e3 * min(ts), 1e3 * max(ts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--sizes", default=",".join(str(s) for s in range(448, 1089, 32)))
    ap.add_argument("--channels", default="320")
    ap.add_argument("--arms", default="served,grid,mm,bw1,bw2,bw5,bw7")
    ap.add_argument("--exact-max", type=int, default=576)
    ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()
    dev = tt.get_device()
    ckc_cls = (ttnn.types.WormholeComputeKernelConfig if dev.arch() == ttnn.Arch.WORMHOLE_B0
               else ttnn.types.BlackholeComputeKernelConfig)
    ckc = ckc_cls(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                  fp32_dest_acc_en=True, packer_l1_acc=True)
    bf16, dram = ttnn.bfloat16, ttnn.DRAM_MEMORY_CONFIG
    res = {"arch": str(dev.arch()), "grid": list(tt.COMPUTE_GRID_MAIN), "inner": a.inner, "reps": a.reps,
           "loadavg": open("/proc/loadavg").read().split()[:3], "cells": []}
    zeros = lambda *shape: ttnn.zeros(shape, dtype=bf16, layout=ttnn.TILE_LAYOUT, device=dev,  # noqa: E731
                                      memory_config=dram)
    arms = {
        "served": lambda x, w: tt._pair_proj_linear(x, w, ckc, bf16, l1_out=True),
        "grid": lambda x, w: ttnn.linear(x, w, memory_config=dram, dtype=bf16, compute_kernel_config=ckc,
                                         core_grid=tt.CORE_GRID_MAIN),
        "mm": lambda x, w: ttnn.experimental.minimal_matmul(x, w, memory_config=dram, dtype=bf16,
                                                            compute_kernel_config=ckc),
    }
    rand = lambda *shape: ttnn.from_torch(torch.randn(*shape, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT,  # noqa: E731
                                          device=dev, memory_config=dram, dtype=bf16)

    def bw(k):
        def fn(x, w):
            S, C = int(x.shape[1]), int(x.shape[-1])
            if (C // 32) % k:
                raise ValueError(f"in0_block_w {k} does not divide {C // 32} K tiles")
            cfg = tt._pair_proj_program_config(S * S // 32, C // 32, int(w.shape[-1]) // 32, k, 2)
            if cfg is None:
                raise ValueError("no plan")
            return ttnn.linear(x, w, memory_config=dram, dtype=bf16, compute_kernel_config=ckc, program_config=cfg)
        return fn
    arms.update({f"bw{k}": bw(k) for k in (1, 2, 5, 7)})
    torch.manual_seed(0)
    for C in map(int, a.channels.split(",")):
        for S in map(int, a.sizes.split(",")):
            exact = S <= a.exact_max
            w = (rand if exact else zeros)(C, C)
            x = (rand if exact else zeros)(1, S, S, C)
            outs = {}
            cfg = tt._pair_proj_config(x, w)
            cell = {"S": S, "C": C, "t0": time.time(),
                    "plan": None if cfg is None else {k: getattr(cfg, k) for k in (
                        "per_core_M", "out_block_h", "out_block_w", "in0_block_w")}}
            for name in a.arms.split(","):
                try:
                    med, lo, hi = timed(dev, lambda: arms[name](x, w), a.inner, a.reps)
                    cell[name] = {"ms": med, "ms_min": lo, "ms_max": hi}
                    if exact:
                        o = arms[name](x, w); got = ttnn.to_torch(o); ttnn.deallocate(o)
                        outs[name] = got
                        for other in ("served", "grid"):
                            if other in outs:
                                cell[name][f"exact_vs_{other}"] = bool(torch.equal(got, outs[other]))
                except Exception as e:                                          # noqa: BLE001
                    cell[name] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            cell["t1"] = time.time()
            cell["latches"] = {k: dict(v) if isinstance(v, dict) else v
                               for k, v in tt.LATCH_STATS.items() if k == "l1_out"}
            print(json.dumps(cell, default=str), flush=True)
            res["cells"].append(cell)
            ttnn.deallocate(x); ttnn.deallocate(w)
            Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
