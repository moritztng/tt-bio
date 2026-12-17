#!/usr/bin/env python3
"""Per-pipe ablation of res_a (out and in) at [1, 128, 512, 512] with longer bursts so AICLK stabilizes."""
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
    ap.add_argument("--calls", type=int, default=32)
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
        ckc2 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)

        ta, tb = (False, True) if args.dir == "out" else (True, False)
        if not ta:
            kw = dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4,
                      tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)
        else:
            kw = dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=4,
                      tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)

        for label, abl, ckc in (
            ("full_HiFi3", 0, ckc3),
            ("full_HiFi2", 0, ckc2),
            ("no_mm_DM_ONLY", 1, ckc3),
            ("no_wr", 2, ckc3),
            ("no_a", 4, ckc3),
            ("no_b", 8, ckc3),
            ("COMPUTE_ONLY", 2 | 4 | 8, ckc3),
            ("B_ONLY", 1 | 2 | 4, ckc3),
            ("A_ONLY", 1 | 2 | 8, ckc3),
            ("WR_ONLY", 1 | 4 | 8, ckc3),
            ("FLOOR", 1 | 2 | 4 | 8, ckc3),
        ):
            o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                          abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
            ttnn.synchronize_device(dev)
            ttnn.deallocate(o)
            ts = []
            for _ in range(5):
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter_ns()
                c_mid = 0
                for i in range(args.calls):
                    o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                  abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
                    if i == args.calls // 2:
                        c_mid = clk()
                    ttnn.deallocate(o)
                ttnn.synchronize_device(dev)
                ts.append(((time.perf_counter_ns() - t0) / (1e6 * args.calls), c_mid))
            emit("abl", dir=args.dir, label=label,
                 ms=round(statistics.median(x[0] for x in ts), 4),
                 mhz=statistics.median(x[1] for x in ts))
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
