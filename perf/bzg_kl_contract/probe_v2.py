#!/usr/bin/env python3
"""Interleaved A/B probe of bmm_res v2 (SPLIT_A, L1_ROT, N-split tail, ns=1/2/4) at [1, 128, 512, 512]."""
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
            # (name, sp, dep, ad, ag, tm, tn, bud, split_a, l1_rot, small_w)
            ad_sp = 1 if ta else 2
            arms = [
                ("main_base", 2, 1 if ta else 2, 2 if ta else 1, 4 if ta else 0, 4, 1, 602000, False, False, False),
                ("ns2_l1rot", 2, 1 if ta else 2, 2 if ta else 1, 4 if ta else 0, 4, 1, 602000, False, True, False),
                ("ns2_splitA", 2, 2, ad_sp, 16 if ta else 0, 4, 1, 602000, True, False, True),
                ("ns2_splitA_rot", 2, 2, ad_sp, 16 if ta else 0, 4, 1, 602000, True, True, True),
                ("ns2_splitA_rot_tn2tm2", 2, 2, ad_sp, 16 if ta else 0, 2, 2, 602000, True, True, True),
                ("ns2_splitA_rot_tn2tm1", 2, 2, ad_sp, 16 if ta else 0, 1, 2, 602000, True, True, True),
                ("ns2_d1_splitA_rot_tn2tm2", 2, 1, ad_sp, 16 if ta else 0, 2, 2, 602000, True, True, True),
                ("ns1_splitA_rot_tn4tm2", 1, 1, ad_sp, 16 if ta else 0, 2, 4, 602000, True, True, True),
                ("ns1_splitA_rot_tn4tm1", 1, 1, ad_sp, 16 if ta else 0, 1, 4, 602000, True, True, True),
                ("ns1_splitA_rot_tm8", 1, 1, ad_sp, 16 if ta else 0, 8, 1, 602000, True, True, True),
                ("ns4_splitA_rot_tm2", 4, 2, ad_sp, 16 if ta else 0, 2, 1, 602000, True, True, True),
                ("ns4_splitA_rot_tm1", 4, 2, ad_sp, 16 if ta else 0, 1, 1, 602000, True, True, True),
            ]
            ctrl = None
            live = []
            for spec in arms:
                name, sp, dep, ad, ag, tm, tn, bud, sa, lr, sw = spec
                try:
                    o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                  split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                                  tail_split=tm, tail_n_split=tn, split_a=sa, l1_rot=lr, small_w=sw,
                                  out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                    if o is None:
                        emit("declined", dir=direction, name=name)
                        continue
                    ttnn.synchronize_device(dev)
                    raw = ttnn.to_torch(o).reshape(1, C, N, N).contiguous()
                    ttnn.deallocate(o)
                except Exception as exc:
                    emit("skip", dir=direction, name=name, err=str(exc).splitlines()[0][:140])
                    continue
                if ctrl is None:
                    ctrl = raw
                eq = bool(torch.equal(raw, ctrl))
                max_abs = float((raw.float() - ctrl.float()).abs().max())
                emit("check", dir=direction, name=name, eq=eq, max_abs=max_abs)
                assert eq, f"MISMATCH {direction} {name}: max_abs={max_abs}"
                live.append(spec)

            # Interleaved timed rounds (rep 0 discarded as warmup)
            samples = {s[0]: [] for s in live}
            for rep in range(args.reps + 1):
                for spec in (live if rep % 2 == 0 else live[::-1]):
                    name, sp, dep, ad, ag, tm, tn, bud, sa, lr, sw = spec
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    c_mid = 0
                    for i in range(args.calls):
                        o = BR.matmul(a, b, compute_kernel_config=ckc3, transpose_a=ta, transpose_b=tb,
                                      split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                                      tail_split=tm, tail_n_split=tn, split_a=sa, l1_rot=lr, small_w=sw,
                                      out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                        if i == args.calls // 2:
                            c_mid = clk()
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(dev)
                    ms = (time.perf_counter_ns() - t0) / (1e6 * args.calls)
                    if rep:
                        samples[name].append((ms, c_mid, os.getloadavg()[0]))

            base_rows = samples["main_base"]
            best_spec = None
            best_ms = 1e9
            for spec in live:
                name = spec[0]
                rows = samples[name]
                med = statistics.median(r[0] for r in rows)
                delta = statistics.median(r[0] - b[0] for r, b in zip(rows, base_rows))
                emit("summary", dir=direction, name=name, ms=round(med, 4),
                     delta=round(delta, 4), proj_s_544=round(delta * 544 / 1000, 4),
                     mhz=statistics.median(r[1] for r in rows),
                     max_load=round(max(r[2] for r in rows), 2))
                if med < best_ms:
                    best_ms = med
                    best_spec = spec

            # Per-pipe ablation + HiFi2 check on the winning arm
            name, sp, dep, ad, ag, tm, tn, bud, sa, lr, sw = best_spec
            emit("best_picked", dir=direction, name=name, ms=round(best_ms, 4))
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
                              split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                              tail_split=tm, tail_n_split=tn, split_a=sa, l1_rot=lr, small_w=sw,
                              abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.synchronize_device(dev)
                ttnn.deallocate(o)
                ts = []
                for _ in range(5):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter_ns()
                    c_mid = 0
                    for i in range(args.calls):
                        o = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                      split=sp, depth=dep, a_depth=ad, ta_ag=ag, budget=bud,
                                      tail_split=tm, tail_n_split=tn, split_a=sa, l1_rot=lr, small_w=sw,
                                      abl=abl, out_dtype=ttnn.bfloat8_b, out_memory_config=ttnn.L1_MEMORY_CONFIG)
                        if i == args.calls // 2:
                            c_mid = clk()
                        ttnn.deallocate(o)
                    ttnn.synchronize_device(dev)
                    ts.append(((time.perf_counter_ns() - t0) / (1e6 * args.calls), c_mid))
                emit("best_abl", dir=direction, arm=name, label=label,
                     ms=round(statistics.median(x[0] for x in ts), 4),
                     mhz=statistics.median(x[1] for x in ts))

        ttnn.deallocate(a)
        ttnn.deallocate(b)
    finally:
        ttnn.close_device(dev)
    return 0


if __name__ == "__main__":
    sys.exit(main())
