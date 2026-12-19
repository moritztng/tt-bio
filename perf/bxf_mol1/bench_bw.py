"""Blackhole DRAM-bandwidth ceiling at Mol-1's pair-tensor shapes.

The sub-op profile says Mol-1's trunk is spent in bandwidth passes over the pair tensor, not in the
triangle matmul (trimul: in-LN+proj 3.10 ms, tail-LN+proj 2.14 ms, matmul 1.11 ms a call at c_z=320).
To know how much of that is reclaimable we need the achievable number on this part at these shapes:
a straight copy, a stock LayerNorm, and a stock projection, each priced in GB/s against the bytes it
must move. Everything above that line is kernel inefficiency, not physics.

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

import tt_bio.tenstorrent as T  # noqa: E402  (sets up ttnn env)
import ttnn  # noqa: E402


def timed(fn, dev, warm=2, reps=6):
    for _ in range(warm):
        o = fn()
        if o is not None:
            ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for i in range(reps):
        o = fn()
        if o is not None:
            ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1000.0 / reps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--s", type=int, default=512)
    ap.add_argument("--reps", type=int, default=6)
    a = ap.parse_args()

    dev = T.get_device()
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
        fp32_dest_acc_en=False, packer_l1_acc=True,
    )
    S = a.s
    rows = []
    torch.manual_seed(0)

    for c_z in (320, 448):
        z_h = torch.randn(1, S, S, c_z, dtype=torch.bfloat16)
        z = ttnn.from_torch(z_h, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
        g = ttnn.from_torch(torch.ones(1, c_z, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                            dtype=ttnn.bfloat16, device=dev)
        b = ttnn.from_torch(torch.zeros(1, c_z, dtype=torch.bfloat16), layout=ttnn.TILE_LAYOUT,
                            dtype=ttnn.bfloat16, device=dev)
        zb = S * S * c_z * 2  # bytes of the pair tensor

        def add(name, ms, moved):
            gbs = moved / (ms / 1000.0) / 1e9
            rows.append({"c_z": c_z, "op": name, "ms": round(ms, 3),
                         "bytes_moved": moved, "gb_s": round(gbs, 1)})
            print(f"  c_z={c_z:3d} {name:<28} {ms:7.3f} ms  {moved/1e6:7.1f} MB  {gbs:6.1f} GB/s", flush=True)

        add("clone (read+write)", timed(lambda: ttnn.clone(z), dev, reps=a.reps), 2 * zb)
        add("layer_norm", timed(
            lambda: ttnn.layer_norm(z, weight=g, bias=b, epsilon=1e-5, compute_kernel_config=ckc),
            dev, reps=a.reps), 2 * zb)

        for hidden in (128, 160, 256):
            w = ttnn.from_torch(torch.randn(c_z, 2 * hidden, dtype=torch.bfloat16) * 0.05,
                                layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev)
            moved = zb + S * S * 2 * hidden * 2
            add(f"linear -> 2x{hidden}", timed(
                lambda: ttnn.linear(z, w, compute_kernel_config=ckc), dev, reps=a.reps), moved)
            ttnn.deallocate(w)
        ttnn.deallocate(z)
        ttnn.deallocate(g)
        ttnn.deallocate(b)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"S": S, "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
                                 "rows": rows}, indent=1))
    print(f"WROTE {a.out}")


if __name__ == "__main__":
    main()
