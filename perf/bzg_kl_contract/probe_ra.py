#!/usr/bin/env python3
"""Interleaved A/B probe of bmm_res a-resident kernel (res_a=True) vs main_base and v2 ns=1 at [1, 128, 512, 512]."""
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
    ap.add_argument("--calls", type=int, default=16)
    ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--dirs", default="out,in")
    args = ap.parse_args()
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
    from tt_bio import bmm_res as BR, tenstorrent as T, triatt_qkv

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
        emit("meta", grid=tuple(T.COMPUTE_GRID_MAIN), free_with_a=triatt_qkv._free_l1(dev))

        for direction in args.dirs.split(","):
            ta, tb = (False, True) if direction == "out" else (True, False)
            if not ta:
                arms = [
                    ("main_base", dict(split=2, depth=2, a_depth=1, ta_ag=0, tail_split=4, tail_n_split=1,
                                       budget=602000, split_a=False, l1_rot=False, small_w=False)),
                    ("v2_ns1", dict(split=1, depth=1, a_depth=2, ta_ag=0, tail_split=2, tail_n_split=4,
                                    budget=602000, split_a=True, l1_rot=True, small_w=True)),
                    ("ra_ch4_tn8tm1", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4,
                                           tail_split=1, tail_n_split=8, l1_rot=True, budget=602496)),
                    ("ra_ch4_tn4tm2", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4,
                                           tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_ch8_tn4tm2", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=8,
                                           tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_ch0_tn4tm2", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=0,
                                           tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_ch0_tn8tm1", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=0,
                                           tail_split=1, tail_n_split=8, l1_rot=True, budget=602496)),
                    ("ra_ch4_tn2tm4", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4,
                                           tail_split=4, tail_n_split=2, l1_rot=True, budget=602496)),
                    ("ra_ch4_tn4tm2_od1", dict(res_a=True, depth=2, out_depth=1, a_chunk_rows=4,
                                               tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_ch4_tn4tm2_norot", dict(res_a=True, depth=2, out_depth=2, a_chunk_rows=4,
                                                 tail_split=2, tail_n_split=4, l1_rot=False, budget=602496)),
                ]
            else:
                arms = [
                    ("main_base", dict(split=2, depth=1, a_depth=2, ta_ag=4, tail_split=4, tail_n_split=1,
                                       budget=602000, split_a=False, l1_rot=False, small_w=False)),
                    ("v2_ns1", dict(split=1, depth=1, a_depth=1, ta_ag=16, tail_split=2, tail_n_split=4,
                                    budget=602000, split_a=True, l1_rot=True, small_w=True)),
                    ("ra_r4g4_tn4tm2", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=4,
                                            tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_r4g2_tn4tm2", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=2,
                                            tail_split=2, tail_n_split=4, l1_rot=True, budget=602496)),
                    ("ra_r2g2_tn4tm2", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=2, ag_raw=2,
                                            tail_split=2, tail_n_split=4, l1_rot=True, budget=602000)),
                    ("ra_r4g4_tn8tm1", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=4,
                                            tail_split=1, tail_n_split=8, l1_rot=True, budget=602496)),
                    ("ra_r4g2_tn8tm1", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=2,
                                            tail_split=1, tail_n_split=8, l1_rot=True, budget=602496)),
                    ("ra_r2g2_tn8tm1", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=2, ag_raw=2,
                                            tail_split=1, tail_n_split=8, l1_rot=True, budget=602000)),
                    ("ra_r4g4_tn2tm4", dict(res_a=True, depth=2, out_depth=1, a_raw_tiles=4, ag_raw=4,
                                            tail_split=4, tail_n_split=2, l1_rot=True, budget=602496)),
                ]

            ctrl = None
            live = []
            for name, kw in arms:
                try:
                    o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                  out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **kw)
                    if o is None:
                        emit("declined", dir=direction, name=name)
                        continue
                    ttnn.synchronize_device(dev)
                    raw = ttnn.to_torch(o).reshape(1, C, N, N).contiguous()
                    ttnn.deallocate(o)
                except Exception as exc:
                    emit("skip", dir=direction, name=name, err=str(exc).splitlines()[0][:160])
                    continue
                if ctrl is None:
                    ctrl = raw
                eq = bool(torch.equal(raw, ctrl))
                max_abs = float((raw.float() - ctrl.float()).abs().max())
                emit("check", dir=direction, name=name, eq=eq, max_abs=max_abs)
                assert eq, f"MISMATCH {direction} {name}: max_abs={max_abs}"
                live.append((name, kw))

            samples = {n: [] for n, _ in live}
            for rep in range(args.reps + 1):
                for name, kw in (live if rep % 2 == 0 else live[::-1]):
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
                        samples[name].append((ms, c_mid, os.getloadavg()[0]))

            base_rows = samples["main_base"]
            best = None
            best_ms = 1e9
            for name, kw in live:
                rows = samples[name]
                med = statistics.median(r[0] for r in rows)
                delta = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
                emit("summary", dir=direction, name=name, ms=round(med, 4),
                     delta=round(delta, 4), proj_s_544=round(delta * 544 / 1000, 4),
                     mhz=statistics.median(r[1] for r in rows),
                     max_load=round(max(r[2] for r in rows), 2))
                if med < best_ms:
                    best_ms = med
                    best = (name, kw)

            bname, bkw = best
            emit("best_picked", dir=direction, name=bname, ms=round(best_ms, 4))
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
                              abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **bkw)
                ttnn.synchronize_device(dev)
                ttnn.deallocate(o)
                ts = []
                for _ in range(5):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    c_mid = 0
                    for i in range(args.calls):
                        o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                      abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG, **bkw)
                        if i == args.calls // 2:
                            c_mid = clk()
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(dev)
                    ts.append(((time.perf_counter_ns() - t0) / (1e6 * args.calls), c_mid))
                emit("best_abl", dir=direction, arm=bname, label=label,
                     ms=round(statistics.median(x[0] for x in ts), 4),
                     mhz=statistics.median(x[1] for x in ts))

        ttnn.deallocate(a)
        ttnn.deallocate(b)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
