"""Does the pair tensor's 4D layout cost the projection anything on Blackhole?

`bench_bw.py` timed `ttnn.linear` on the pair tensor as the model holds it, [1, S, S, c_z], and read
68.9 GB/s. `bench_proj.py` timed the mathematically identical matmul on [1, S*S, c_z] and read
227.8 GB/s. Those were separate processes, so this settles it in one: same tensor, same weight, same
compute config, 4D against a reshape to 2D and back, with the reshape itself timed.

A tile-layout reshape that only merges leading dims is a metadata change, so if the flat form wins the
model can have that win by reshaping at the call site.

Run pinned on one Blackhole chip (TT_VISIBLE_DEVICES / TT_BIO_LEASE_CARDS).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import torch

import tt_bio.tenstorrent as T  # noqa: E402
import ttnn  # noqa: E402


def timed(fn, dev, warm=2, reps=5):
    keep = [fn() for _ in range(warm)]
    for o in keep:
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    keep = [fn() for _ in range(reps)]
    ttnn.synchronize_device(dev)
    ms = (time.perf_counter() - t0) * 1000.0 / reps
    for o in keep:
        ttnn.deallocate(o)
    return ms


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--s", type=int, default=512)
    ap.add_argument("--reps", type=int, default=5)
    a = ap.parse_args()

    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
        fp32_dest_acc_en=False, packer_l1_acc=True)
    S = a.s
    rows = []
    torch.manual_seed(0)

    for c_z, N in ((320, 256), (320, 512), (448, 256), (448, 512)):
        z_h = torch.randn(1, S, S, c_z, dtype=torch.bfloat16)
        w_h = torch.randn(c_z, N, dtype=torch.bfloat16) * 0.05
        z = ttnn.from_torch(z_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        w = ttnn.from_torch(w_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        moved = S * S * c_z * 2 + S * S * N * 2

        # Agreement FIRST, while both outputs are live: a check run after the timing loops reads
        # recycled memory and lies (it reported max|d| 7.6 where the true gap is 0.09).
        zf = ttnn.reshape(z, (1, S * S, c_z))
        o4 = ttnn.linear(z, w, compute_kernel_config=ckc)
        of = ttnn.linear(zf, w, compute_kernel_config=ckc)
        t4 = ttnn.to_torch(o4).to(torch.float64).reshape(-1, N)
        tf = ttnn.to_torch(of).to(torch.float64).reshape(-1, N)
        same = bool(torch.equal(t4, tf))
        max_abs = float((t4 - tf).abs().max())
        ttnn.deallocate(o4)
        ttnn.deallocate(of)

        ms4 = timed(lambda: ttnn.linear(z, w, compute_kernel_config=ckc), dev, reps=a.reps)
        ms_flat = timed(lambda: ttnn.linear(zf, w, compute_kernel_config=ckc), dev, reps=a.reps)
        ms_reshape = timed(lambda: ttnn.reshape(z, (1, S * S, c_z)), dev, reps=a.reps)

        r = {"c_z": c_z, "N": N, "ms_4d": round(ms4, 3), "ms_flat": round(ms_flat, 3),
             "ms_reshape": round(ms_reshape, 4),
             "gb_s_4d": round(moved / (ms4 / 1000.0) / 1e9, 1),
             "gb_s_flat": round(moved / (ms_flat / 1000.0) / 1e9, 1),
             "speedup": round(ms4 / ms_flat, 3), "bit_exact": same, "max_abs_diff": max_abs}
        rows.append(r)
        print(f"  c_z={c_z:3d} N={N:3d}  4D {ms4:7.3f} ms ({r['gb_s_4d']:6.1f} GB/s)  "
              f"flat {ms_flat:7.3f} ms ({r['gb_s_flat']:6.1f} GB/s)  reshape {ms_reshape:.4f} ms  "
              f"{r['speedup']:.2f}x  bit_exact={same} max|d|={max_abs:g}", flush=True)
        ttnn.deallocate(z)
        ttnn.deallocate(w)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"S": S, "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
                                 "rows": rows}, indent=1))
    print(f"WROTE {a.out}", flush=True)


if __name__ == "__main__":
    main()
