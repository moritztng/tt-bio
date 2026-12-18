#!/usr/bin/env python3
"""Price packed-shape H2D and D2H for [8, 4480, 3] (215 KB) vs current 35,840-page [8, 4480, 3] RM."""
from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch
import ttnn


def bench(dev, fn, n=100, warm=15):
    for _ in range(warm):
        fn()
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(n):
        t0 = time.perf_counter()
        fn()
        ts.append((time.perf_counter() - t0) * 1e3)
    return dict(med_ms=round(statistics.median(ts), 4), p90_ms=round(sorted(ts)[int(0.9 * len(ts))], 4))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    dev = ttnn.open_device(device_id=0, l1_small_size=131072, trace_region_size=64 << 20)
    try:
        r_f32 = torch.randn(8, 4480, 3, dtype=torch.float32)
        r_bf16 = r_f32.to(torch.bfloat16).contiguous()

        out = {}
        # 1) Current [8, 4480, 3] ROW_MAJOR (35,840 pages of 6 bytes)
        for nm, shp in [
            ("rm_8_4480_3", (8, 4480, 3)),
            ("rm_8_140_96", (8, 140, 96)),
            ("rm_8_35_384", (8, 35, 384)),
            ("rm_1_280_384", (1, 280, 384)),
            ("rm_1_35_3072", (1, 35, 3072)),
            ("rm_1_1_107520", (1, 1, 107520)),
            ("tile_8_140_96", (8, 140, 96)),
            ("tile_8_35_384", (8, 35, 384)),
        ]:
            is_tile = nm.startswith("tile_")
            lay = ttnn.TILE_LAYOUT if is_tile else ttnn.ROW_MAJOR_LAYOUT
            t_in = r_bf16.reshape(shp).contiguous()
            d_in = ttnn.from_torch(t_in, dtype=ttnn.bfloat16, layout=lay, device=dev)
            ttnn.synchronize_device(dev)

            def do_h2d():
                ht = ttnn.from_torch(r_f32.to(torch.bfloat16).reshape(shp), dtype=ttnn.bfloat16, layout=lay)
                ttnn.copy_host_to_device_tensor(ht, d_in, cq_id=0)
                ttnn.synchronize_device(dev)

            def do_h2d_plus_reshape_tile():
                ht = ttnn.from_torch(r_f32.to(torch.bfloat16).reshape(shp), dtype=ttnn.bfloat16, layout=lay)
                ttnn.copy_host_to_device_tensor(ht, d_in, cq_id=0)
                if not is_tile and shp != (8, 4480, 3):
                    v = ttnn.reshape(d_in, (8, 4480, 3))
                    vt = ttnn.to_layout(v, ttnn.TILE_LAYOUT)
                    vt.deallocate(force=True)
                    v.deallocate(force=True)
                ttnn.synchronize_device(dev)

            def do_d2h():
                ht = d_in.cpu(blocking=False, cq_id=0)
                ev = ttnn.record_event(dev, 0)
                ttnn.event_synchronize(ev)
                _ = ttnn.to_torch(ht).reshape(8, 4480, 3)

            res = {"h2d": bench(dev, do_h2d, n=60), "d2h": bench(dev, do_d2h, n=60)}
            if not is_tile and shp in ((8, 35, 384), (1, 35, 3072)):
                res["h2d_plus_reshape_tilize"] = bench(dev, do_h2d_plus_reshape_tile, n=40)
            out[nm] = res
            d_in.deallocate(force=True)

        # Also test device-side reshape + untilize of [8, 4480, 3] TILE -> packed RM -> D2H!
        d_tile = ttnn.from_torch(r_bf16, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        ttnn.synchronize_device(dev)

        def do_d2h_tile_cur():
            ht = d_tile.cpu(blocking=False, cq_id=0)
            ev = ttnn.record_event(dev, 0)
            ttnn.event_synchronize(ev)
            _ = ttnn.to_torch(ht)

        def do_d2h_untilize_pack():
            rm = ttnn.to_layout(d_tile, ttnn.ROW_MAJOR_LAYOUT)
            pk = ttnn.reshape(rm, (1, 35, 3072))
            ht = pk.cpu(blocking=False, cq_id=0)
            ev = ttnn.record_event(dev, 0)
            ttnn.event_synchronize(ev)
            _ = ttnn.to_torch(ht).reshape(8, 4480, 3)
            pk.deallocate(force=True)
            rm.deallocate(force=True)

        out["e2e_d2h_tile_cur"] = bench(dev, do_d2h_tile_cur, n=60)
        out["e2e_d2h_untilize_pack"] = bench(dev, do_d2h_untilize_pack, n=60)
        d_tile.deallocate(force=True)

        Path(a.out).write_text(json.dumps(out, indent=2) + "\n")
        print(json.dumps(out, indent=2), flush=True)
        return 0
    finally:
        ttnn.close_device(dev)


if __name__ == "__main__":
    raise SystemExit(main())
