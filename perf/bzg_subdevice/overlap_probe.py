#!/usr/bin/env python3
"""Can two programs on disjoint ttnn sub-devices of one Blackhole chip run at the same time?

Two sub-devices split the compute grid by columns: SD0 = columns [0, split), SD1 = [split, gx).
Workload A (SD0): a 2D-mcast matmul pinned to SD0's grid (origin 0,0), interleaved DRAM operands.
Workload B (SD1): an SFPU-heavy eltwise chain pinned to SD1 with sub_core_grids.
Each is timed alone, then both issued back to back, eager and traced, on one CQ and on two CQs.
Overlap ratio = t(A+B) / (t(A) + t(B)): 1.0 means serial, max(tA,tB)/(tA+tB) means full overlap.
AICLK is sampled during every timed region (clocksample from perf/).
"""
from __future__ import annotations
import argparse, json, sys, time, threading, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "perf"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", type=int, default=6)
    ap.add_argument("--reps", type=int, default=40)
    ap.add_argument("--n", type=int, default=4096)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    import torch, ttnn
    res = {"split": a.split, "reps": a.reps, "n": a.n, "cells": []}
    import clocksample

    dev = ttnn.open_mesh_device(ttnn.MeshShape(1, 1), trace_region_size=64 << 20, num_command_queues=2)
    g = dev.compute_with_storage_grid_size(); gx, gy = int(g.x), int(g.y)
    res["grid"] = [gx, gy]
    C = lambda x0, x1: ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, 0), ttnn.CoreCoord(x1 - 1, gy - 1))])
    sd0, sd1 = ttnn.SubDevice([C(0, a.split)]), ttnn.SubDevice([C(a.split, gx)])
    mgr = dev.create_sub_device_manager([sd0, sd1], 0)
    dev.load_sub_device_manager(mgr)
    S0, S1 = ttnn.SubDeviceId(0), ttnn.SubDeviceId(1)
    dev.set_sub_device_stall_group([S0, S1])

    n = a.n
    t = lambda: ttnn.from_torch(torch.randn(1, 1, n, n), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    xa, wa, xb = t(), t(), t()
    def mmcfg(cols):
        pn = -(-n // 32 // cols)
        return ttnn.MatmulMultiCoreReuseMultiCastProgramConfig(
            compute_with_storage_grid_size=(cols, gy), in0_block_w=4, out_subblock_h=1,
            out_subblock_w=next(w for w in (4, 2, 1) if pn % w == 0),
            per_core_M=-(-n // 32 // gy), per_core_N=pn, transpose_mcast=False, fused_activation=None)
    pg = mmcfg(a.split)
    ck = ttnn.init_device_compute_kernel_config(dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4)
    subB = C(a.split, gx)

    def A():
        return ttnn.matmul(xa, wa, program_config=pg, compute_kernel_config=ck)

    def B():
        y = ttnn.exp(xb, sub_core_grids=subB)
        for _ in range(3):
            y = ttnn.exp(ttnn.neg(y, sub_core_grids=subB), sub_core_grids=subB)
        return y

    def timed(name, fn):
        ttnn.synchronize_device(dev)
        with clocksample.during(period=0.05) as cs:
            t0 = time.perf_counter(); fn(); ttnn.synchronize_device(dev); dt = time.perf_counter() - t0
        c = cs.summary().get(0)
        res["cells"].append({"name": name, "s": round(dt, 5), "aiclk": c}); print(name, round(dt * 1e3, 2), "ms", c, flush=True)
        return dt

    # warm (program cache)
    for _ in range(2):
        A(); B()
    ttnn.synchronize_device(dev)
    R = a.reps
    for it in range(3):
        ta = timed(f"eager_A_{it}", lambda: [A() for _ in range(R)])
        tb = timed(f"eager_B_{it}", lambda: [B() for _ in range(R)])
        tab = timed(f"eager_AB_interleaved_{it}", lambda: [(A(), B()) for _ in range(R)])
        tser = timed(f"eager_A_then_B_{it}", lambda: ([A() for _ in range(R)], [B() for _ in range(R)]))
    # traced, one CQ
    ttnn.synchronize_device(dev)
    tid_a = ttnn.begin_trace_capture(dev, cq_id=0); [A() for _ in range(R)]; ttnn.end_trace_capture(dev, tid_a, cq_id=0)
    tid_b = ttnn.begin_trace_capture(dev, cq_id=0); [B() for _ in range(R)]; ttnn.end_trace_capture(dev, tid_b, cq_id=0)
    ex = lambda tid, cq=0: ttnn.execute_trace(dev, tid, cq_id=cq, blocking=False)
    for it in range(3):
        timed(f"trace_A_{it}", lambda: ex(tid_a))
        timed(f"trace_B_{it}", lambda: ex(tid_b))
        timed(f"trace_A_B_cq0_{it}", lambda: (ex(tid_a), ex(tid_b)))
    # traced, B on CQ1 (needs its own capture on cq1)
    try:
        tid_b1 = ttnn.begin_trace_capture(dev, cq_id=1); [B() for _ in range(R)]; ttnn.end_trace_capture(dev, tid_b1, cq_id=1)
        for it in range(3):
            timed(f"trace_A_cq0_B_cq1_{it}", lambda: (ex(tid_a, 0), ex(tid_b1, 1)))
    except Exception as e:
        res["cq1_err"] = repr(e)[:400]; print("cq1 err", e)
    # Can an origin-(0,0) op run on the OFFSET half? Load a manager whose only Tensix sub-device is the
    # right half and issue the left-pinned matmul: an op without a core-offset knob cannot serve SD1.
    dev.clear_loaded_sub_device_manager()
    mgr2 = dev.create_sub_device_manager([ttnn.SubDevice([C(a.split, gx)]), ttnn.SubDevice([C(0, a.split)])], 0)
    dev.load_sub_device_manager(mgr2)
    res["grid_with_manager"] = str(dev.compute_with_storage_grid_size())
    try:
        A(); ttnn.synchronize_device(dev); res["origin_op_on_right_sd0"] = "ran (program on columns 0..split, i.e. SD1 of this manager)"
    except Exception as e:
        res["origin_op_on_right_sd0"] = "error: " + repr(e)[:300]
    print("origin op:", res["origin_op_on_right_sd0"], "grid:", res["grid_with_manager"], flush=True)
    # full-grid reference: same matmul on the whole grid (no manager) for the split cost
    dev.clear_loaded_sub_device_manager()
    pgf = mmcfg(gx)
    for _ in range(2): ttnn.matmul(xa, wa, program_config=pgf, compute_kernel_config=ck)
    for it in range(3):
        timed(f"eager_A_fullgrid_{it}", lambda: [ttnn.matmul(xa, wa, program_config=pgf, compute_kernel_config=ck) for _ in range(R)])
    a.out.write_text(json.dumps(res, indent=1))
    ttnn.close_mesh_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
