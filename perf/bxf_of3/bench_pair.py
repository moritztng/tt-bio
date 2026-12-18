#!/usr/bin/env python3
"""The achievable DRAM line at OpenFold3's pair shapes, so the trunk's kernel rates have a roof.

The sub-op census puts the Pairformer's time in LN/elementwise passes over the pair tensor
(`fused_in_ln` 239 GB/s, `ln_qkvgb_heads` 204, `fused_tail_ln` 282, `pair_swiglu` 209, `sdpa_tail` 307
logical, fast, c_z=128, N=512). Those numbers only mean something against what this part can do on
these exact shapes. This measures the line: a straight copy, a stock LayerNorm, a stock binary op and
a stock projection, each priced in GB/s over the bytes it must move, on the same card in the same
process. Anything far below the line is kernel inefficiency; anything at it is physics.

Same caveat as bxf-mol1's bench_bw: a copy line flatters a copy and slanders a projection, so each
kernel is read against the row of the same KIND, not against the best row.

    TT_VISIBLE_DEVICES=25 TT_BIO_LEASE_CARDS=25 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/bench_pair.py --out out/pair.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--n", type=int, default=512, help="token axis")
    ap.add_argument("--cz", type=int, default=128)
    ap.add_argument("--reps", type=int, default=10)
    ap.add_argument("--fast", action="store_true")   # accepted, unused: shapes are the same
    a = ap.parse_args()

    tree = (a.tree or Path(__file__).resolve().parents[2]).resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             ensure_p300_mesh_descriptor)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    try:
        ensure_p300_mesh_descriptor()
    except Exception:
        pass

    import torch
    import ttnn
    import clocksample
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1))
    N, C = a.n, a.cz

    def mk(shape, dtype=ttnn.bfloat16):
        return ttnn.from_torch(torch.zeros(*shape, dtype=torch.float32), dtype=dtype,
                               layout=ttnn.TILE_LAYOUT, device=dev)

    def tbytes(t):
        n = 1
        for d in t.padded_shape:
            n *= int(d)
        e = {"BFLOAT16": 2.0, "FLOAT32": 4.0, "BFLOAT8_B": 1088.0 / 1024.0}
        return n * e.get(str(t.dtype).split(".")[-1].upper(), 2.0)

    def timed(fn):
        for _ in range(3):
            o = fn()
            if o is not None:
                ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        t0 = time.perf_counter()
        for _ in range(a.reps):
            o = fn()
            if o is not None:
                ttnn.deallocate(o)
        ttnn.synchronize_device(dev)
        return (time.perf_counter() - t0) * 1000.0 / a.reps

    rows = []

    def row(name, fn, nbytes, flops=0.0):
        ms = timed(fn)
        rows.append({"op": name, "ms": round(ms, 4), "mb": round(nbytes / 1e6, 1),
                     "gb_s": round(nbytes / (ms / 1000.0) / 1e9, 1),
                     "tflop_s": round(flops / (ms / 1000.0) / 1e12, 2) if flops else None})
        print(f"  {name:<34} {ms:8.4f} ms  {nbytes / 1e6:8.1f} MB  {rows[-1]['gb_s']:7.1f} GB/s"
              + (f"  {rows[-1]['tflop_s']:6.2f} TFLOP/s" if flops else ""), flush=True)

    with clocksample.during(period=0.5) as clk:
        z4 = mk((1, N, N, C))
        zf = mk((1, N * N, C))
        w = mk((C, C))
        row("clone [1,N,N,cz] (copy line)", lambda: ttnn.clone(z4), 2 * tbytes(z4))
        row("layer_norm [1,N,N,cz]", lambda: ttnn.layer_norm(z4), 2 * tbytes(z4))
        row("multiply [1,N,N,cz] x same", lambda: ttnn.multiply(z4, z4), 3 * tbytes(z4))
        row("add [1,N,N,cz] + same", lambda: ttnn.add(z4, z4), 3 * tbytes(z4))
        row("sigmoid [1,N,N,cz]", lambda: ttnn.sigmoid(z4), 2 * tbytes(z4))
        row("linear 4D [1,N,N,cz]x[cz,cz]", lambda: ttnn.linear(z4, w),
            2 * tbytes(z4) + tbytes(w), 2.0 * N * N * C * C)
        row("linear flat [1,N*N,cz]x[cz,cz]", lambda: ttnn.linear(zf, w),
            2 * tbytes(zf) + tbytes(w), 2.0 * N * N * C * C)
        z8 = mk((1, N, N, C), ttnn.bfloat8_b)
        row("clone bfp8 [1,N,N,cz]", lambda: ttnn.clone(z8), 2 * tbytes(z8))
    sm = clk.summary()
    node = next(iter(sm.values())) if sm else {}

    out = {"n": N, "cz": C, "card": os.environ.get("TT_VISIBLE_DEVICES", "?"),
           "aiclk": node, "tree": str(tree), "reps": a.reps, "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print(f"\naiclk {node}\nWROTE {a.out}")
    ttnn.close_mesh_device(dev)


if __name__ == "__main__":
    main()
