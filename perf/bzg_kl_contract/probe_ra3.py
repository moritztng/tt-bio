#!/usr/bin/env python3
"""Sweep fine-grained a_pace (1,2,3,4), b_pace (0,4,8), and tail splits on res_a at full clock."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "perf")]

C, N = 128, 512
_CLK_PATH = None


def clk() -> int:
    global _CLK_PATH
    if _CLK_PATH is None:
        from tt_bio.runtime import umd_index_to_dev_node, visible_device_indices
        nodes = umd_index_to_dev_node()
        idx = visible_device_indices(os.environ.get("TT_VISIBLE_DEVICES", ""))[0]
        _CLK_PATH = f"/sys/class/tenstorrent/tenstorrent!{nodes[idx]}/tt_aiclk"
    with open(_CLK_PATH) as f:
        return int(f.read())


def emit(event: str, **kw):
    print(json.dumps(dict(event=event, **kw)), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True, choices=("out", "in"))
    ap.add_argument("--calls", type=int, default=24)
    ap.add_argument("--reps", type=int, default=6)
    args = ap.parse_args()
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import bmm_res as BR, tenstorrent as T

    dev = T.get_device()
    try:
        gen = torch.Generator().manual_seed(42)
        a_t = (torch.randn(1, C, N, N, generator=gen) * 0.25).bfloat16().float()
        b_t = (torch.randn(1, C, N, N, generator=gen) * 0.25).bfloat16().float()
        a = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                            memory_config=ttnn.L1_MEMORY_CONFIG)
        b = ttnn.from_torch(b_t, layout=ttnn.TILE_LAYOUT, dtype=ttnn.bfloat16, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ckc3 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi3, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)

        ta, tb = (False, True) if args.dir == "out" else (True, False)
        base = dict(res_a=True, depth=2, tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)
        if not ta:
            arms = [
                ("main_base", dict(split=2, depth=2, a_depth=1, ta_ag=0, tail_split=4, tail_n_split=1,
                                   budget=602000, split_a=False, l1_rot=False, small_w=False)),
                ("ra_p4_b0", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=4, b_pace=0)),
                ("ra_p2_b0", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=2, b_pace=0)),
                ("ra_p1_b0", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=1, b_pace=0)),
                ("ra_p2_b8", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=2, b_pace=8)),
                ("ra_p2_b4", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=2, b_pace=4)),
                ("ra_p4_b4", dict(**base, out_depth=2, a_chunk_rows=4, a_pace=4, b_pace=4)),
                ("ra_p2_ch0", dict(**base, out_depth=2, a_chunk_rows=0, a_pace=2, b_pace=0)),
                ("ra_p2_tn8tm1", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4, a_pace=2, b_pace=0,
                                      tail_split=1, tail_n_split=8, l1_rot=True, budget=602496)),
                ("ra_p2_tn2tm4", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4, a_pace=2, b_pace=0,
                                      tail_split=4, tail_n_split=2, l1_rot=True, budget=602496)),
            ]
        else:
            arms = [
                ("main_base", dict(split=2, depth=1, a_depth=2, ta_ag=4, tail_split=4, tail_n_split=1,
                                   budget=602000, split_a=False, l1_rot=False, small_w=False)),
                ("ra_r4g4_p0_b0", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=4, a_pace=0, b_pace=0)),
                ("ra_r4g4_p2_b0", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=4, a_pace=2, b_pace=0)),
                ("ra_r4g4_p1_b0", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=4, a_pace=1, b_pace=0)),
                ("ra_r4g2_p0_b0", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=2, a_pace=0, b_pace=0)),
                ("ra_r4g2_p1_b0", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=2, a_pace=1, b_pace=0)),
                ("ra_r4g2_p0_b8", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=2, a_pace=0, b_pace=8)),
                ("ra_r4g2_p0_b4", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=2, a_pace=0, b_pace=4)),
                ("ra_r4g4_p2_b4", dict(**base, out_depth=1, a_raw_tiles=4, ag_raw=4, a_pace=2, b_pace=4)),
                ("ra_r2g2_p0_b4", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=2, ag_raw=2, a_pace=0, b_pace=4,
                                       tail_split=2, tail_n_split=4, l1_rot=True, budget=602000)),
            ]

        ctrl = None
        for name, kw in arms:
            o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                          out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
            ttnn.synchronize_device(dev)
            raw = ttnn.to_torch(o).reshape(1, C, N, N).contiguous()
            ttnn.deallocate(o)
            if ctrl is None:
                ctrl = raw
            assert torch.equal(raw, ctrl), f"MISMATCH {name}"
        emit("all_exact", dir=args.dir, n=len(arms))

        samples = {n: [] for n, _ in arms}
        for rep in range(args.reps + 1):
            for name, kw in (arms if rep % 2 == 0 else arms[::-1]):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                c_mid = 0
                for i in range(args.calls):
                    o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                  out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
                    if i == args.calls // 2:
                        c_mid = clk()
                    ttnn.deallocate(o)
                ttnn.synchronize_device(dev)
                ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                if rep:
                    samples[name].append((ms, c_mid))

        base_rows = samples["main_base"]
        for name, _ in arms:
            rows = samples[name]
            med = statistics.median(r[0] for r in rows)
            delta = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
            emit("summary", dir=args.dir, name=name, ms=round(med, 4),
                 delta=round(delta, 4), mhz=statistics.median(r[1] for r in rows))
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
