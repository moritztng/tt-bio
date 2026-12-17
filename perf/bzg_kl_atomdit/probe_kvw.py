#!/usr/bin/env python3
"""Atom window SDPA (`_atom_kvw`) at Boltz-2's served B=8 cfcb_512 shape: measured ms/call and achieved
bandwidth against the stream the kernel really reads, plus a box-split and k-chunk sweep.

Every arm is checked against the first one for bit-exactness; the whole thing is timed traced and the
AICLK is sampled during the sweep.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "perf", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

import torch
import ttnn
from clocksample import during
import tt_bio.tenstorrent as T
from tt_bio import sdpa_generic as SG

TILE = 32


def time_traced(dev, fn, n_ops=10, reps=9):
    fn()
    ttnn.synchronize_device(dev)

    def _body():
        for _ in range(n_ops):
            fn()

    tid, _ = T.capture_trace(dev, _body)
    ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        ttnn.execute_trace(dev, tid, cq_id=0, blocking=True)
        ts.append((time.perf_counter() - t0) * 1000.0 / n_ops)
    ttnn.release_trace(dev, tid)
    return round(statistics.median(ts), 4), round(min(ts), 4)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = T.get_device()
    g = dev.compute_with_storage_grid_size()
    grid = (int(g.x), int(g.y))
    cores = grid[0] * grid[1]

    # Served shape: 4128 atoms -> K = 140 windows of W = 32 queries, Wk = 160 superset keys, H = 4, dh = 32,
    # frame F = 2 * LEAD + K * W.
    B, H, dh = 8, 4, 32
    K, W, L, Wk = 140, T.ATOM_WINDOW, T.ATOM_KVW_LEAD, T.ATOM_KVW_KEYS
    F = 2 * L + K * W
    C = H * dh
    qkv = ttnn.from_torch(torch.randn(B, 1, F, 3 * C, dtype=torch.bfloat16) * 0.2, layout=ttnn.TILE_LAYOUT,
                          dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    bias = ttnn.from_torch(torch.randn(B, H * K, W, Wk, dtype=torch.bfloat16) * 0.1, layout=ttnn.TILE_LAYOUT,
                           dtype=ttnn.bfloat16, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    bias3 = ttnn.reshape(bias, (1, B * H * K, W, Wk))
    scale = dh ** -0.5

    # What the kernel really streams a call: per (sample, head, window) box, q 1 tile, k and v a Wk-row
    # window each (dh wide), the bias W x Wk, and one output tile. The windows overlap, so this is larger
    # than the frame's own bytes -- which is why the census roof reads 2.4x off.
    boxes_n = B * H * K
    t = lambda nt: nt * TILE * TILE * 2
    bytes_box = t(1) + 2 * t((Wk // TILE) * (dh // TILE)) + t((W // TILE) * (Wk // TILE)) + t(1)
    frame_bytes = B * (F * 3 * C) * 2 + B * H * K * W * Wk * 2
    res = {
        "shape": dict(B=B, H=H, dh=dh, K=K, W=W, lead=L, Wk=Wk, F=F),
        "stream_bytes_boxes": boxes_n * bytes_box,
        "stream_bytes_frames": frame_bytes,
        "roof_ms_boxes": round(boxes_n * bytes_box / 435.2e9 * 1e3, 4),
        "roof_ms_frames": round(frame_bytes / 435.2e9 * 1e3, 4),
        "cores": cores,
    }

    rows, ref = [], None
    with during(period=0.5) as clk:
        for name, kc, box_t in (("served_kc160", Wk, None), ("kc32", 32, None), ("kc64", 64, None),
                                ("kc160_boxed", Wk, 1)):
            try:
                bx = None
                if box_t is not None:
                    bs = SG.box_split(B, H * K, 1, cores)
                    bx = bs[1] if bs else None
                out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, K * W, C]), ttnn.bfloat16,
                                                     ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)

                def _run(kc=kc, bx=bx, out=out):
                    SG.sdpa(dev, qkv, qkv, qkv, bias3, out, W, kc, grid, T._ATOM_KVW_CKC, scale,
                            atom_frame=(K, Wk, L, H), **({} if bx is None else {"boxes": bx}))

                _run()
                ttnn.synchronize_device(dev)
                pt = ttnn.to_torch(out)
                if ref is None:
                    ref = pt
                ms = time_traced(dev, _run)
                rows.append(dict(name=name, kc=kc, med_ms=ms[0], min_ms=ms[1],
                                 exact=bool(torch.equal(pt, ref)),
                                 max_abs=round(float((pt.float() - ref.float()).abs().max()), 6),
                                 gbps_boxes=round(boxes_n * bytes_box / (ms[0] * 1e-3) / 1e9, 1)))
                ttnn.deallocate(out)
            except Exception as e:                      # a config the device refuses stays a row
                rows.append(dict(name=name, err=str(e)[:160]))
    res["rows"] = rows
    res["clock"] = clk.summary()
    res["clock_line"] = clk.line()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=1) + "\n")
    print("PROBE_KVW " + json.dumps(res), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
