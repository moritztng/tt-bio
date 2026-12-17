#!/usr/bin/env python3
"""Would a many-box `ln_split.adaln` beat `ttnn.layer_norm` + `addcmul_at` at the served mt=128, D=768?

`ln_split.adaln` fuses LN and the windowed modulate into one program, but its plan gives each core exactly one
(row tile, column group) box and so needs `mt * g <= ncores`: at mt=128 no `g >= 2` fits and it declines, leaving
the fold the two-pass pair (0.068 ms/call at mt=128, `probe_ln_waves`). Generalizing the plan to several boxes a
core is a loop in the existing kernels -- but only worth writing if the program is fast at THIS width. Its own
docstring warns the fp32 intermediates cost ~3x ttnn's a tile and that it pays only on rows of >= 64 tiles; here
kt is 24.

So price it before building it. At D=768 (kt=24) the divisors of 24 give an exact-120-core ladder -- mt=5 g=24
kc=1, mt=10 g=12 kc=2, mt=15 g=8 kc=3, mt=20 g=6 kc=4, mt=30 g=4 kc=6, mt=40 g=3 kc=8, mt=60 g=2 kc=12 -- where
every core always holds exactly one box, so the time is (launch + 2 sync rounds) + kc * per-tile. Fit that line,
then predict the mt=128 g=8 program as L + ceil(128 / (120 // 8)) boxes of kc=3 and compare with the pair.

Each arm is also checked against a float64 reference. `.33` is a shared pod whose load swings, and an untraced
loop there times host dispatch rather than the program (a first run at loadavg 44 read the shipped pair at 0.134
ms where `probe_ln_waves` had measured 0.021 ms for its `layer_norm` at the same mt), so every arm is captured as
one trace of `reps` calls and the replay is timed, with the arms interleaved so drift hits all of them.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

LADDER = [(5, 24), (10, 12), (15, 8), (20, 6), (30, 4), (40, 3), (60, 2)]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--reps", type=int, default=16)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    import tt_bio.tenstorrent as T
    from tt_bio import boltz2 as B2
    from tt_bio import ln_split

    dev = T.get_device()
    D = a.dim
    ncores = T.COMPUTE_GRID_MAIN[0] * T.COMPUTE_GRID_MAIN[1]
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)

    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        grid=list(T.COMPUTE_GRID_MAIN), dim=D, kt=D // 32, reps=a.reps, rounds=a.rounds,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[],
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    torch.manual_seed(0)
    with T.lever_scope(B2.BH_LEVERS_NORMAL), during(period=0.5) as clk:
        for mt, g in LADDER:
            M = mt * 32
            x_t = (torch.randn(1, M, D) * 0.7).to(torch.bfloat16)
            sc_t = (0.5 + 0.2 * torch.randn(1, M, D)).to(torch.bfloat16)
            sh_t = (0.1 * torch.randn(1, M, D)).to(torch.bfloat16)
            x = ttnn.from_torch(x_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            sc = ttnn.from_torch(sc_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            sh = ttnn.from_torch(sh_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)
            win_sc, win_sh = (sc, 0, D, None), (sh, 0, D, None)

            def fused():
                return ln_split.adaln(x, win_sc, win_sh, epsilon=1e-5)

            def pair(mc):
                def f():
                    n = ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ckc, memory_config=mc)
                    o = T._addcmul_at(sh, n, sc, D, z_off=0, memory_config=mc)
                    ttnn.deallocate(n)
                    return o
                return f

            arms = {"adaln": fused, "pair_l1": pair(ttnn.L1_MEMORY_CONFIG),
                    "pair_dram": pair(ttnn.DRAM_MEMORY_CONFIG)}
            xf = x_t.to(torch.float64)
            mu = xf.mean(-1, keepdim=True)
            var = ((xf - mu) ** 2).mean(-1, keepdim=True)
            ref = (xf - mu) / torch.sqrt(var + 1e-5) * sc_t.to(torch.float64) + sh_t.to(torch.float64)

            # Device time, not wall time: .33 is a shared pod and an untraced loop there reads host dispatch, not
            # the program. Each arm is captured as `reps` calls in one trace and the replay is timed.
            res, err, declined, traces = {}, {}, [], {}
            for nm, fn in arms.items():
                o = fn()
                if o is None:
                    declined.append(nm)
                    continue
                got = ttnn.to_torch(o).to(torch.float64)
                err[nm] = round(float((got - ref).pow(2).sum().sqrt() / ref.pow(2).sum().sqrt()), 6)
                ttnn.deallocate(o)
                ttnn.deallocate(fn())
                ttnn.synchronize_device(dev)
                tid = ttnn.begin_trace_capture(dev, cq_id=0)
                keep = [fn() for _ in range(a.reps)]
                ttnn.end_trace_capture(dev, tid, cq_id=0)
                ttnn.synchronize_device(dev)
                traces[nm] = (tid, keep)
            for rnd in range(2 * a.rounds):
                for nm in list(traces) if rnd % 2 == 0 else list(traces)[::-1]:
                    tid, _ = traces[nm]
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    ttnn.synchronize_device(dev)
                    res.setdefault(nm, []).append(1e3 * (time.perf_counter() - t0) / a.reps)
            for nm, (tid, keep) in traces.items():
                ttnn.release_trace(dev, tid)
                for t in keep:
                    ttnn.deallocate(t)
            res = {nm: round(statistics.median(v), 5) for nm, v in res.items()}
            row = dict(mt=mt, M=M, g=g, kc=(D // 32) // g, cores=mt * g, declined=declined, ms=res, rel_l2=err,
                       dram_roof_ms=round(4 * M * D * 2 / 435.2e9 * 1e3, 5), loadavg=round(os.getloadavg()[0], 2))
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
            flush()
            for t in (x, sc, sh):
                ttnn.deallocate(t)

    good = [r for r in out["rows"] if "adaln" in r["ms"]]
    if len(good) >= 2:
        kcs = [r["kc"] for r in good]
        ms = [r["ms"]["adaln"] for r in good]
        n = len(good)
        sx, sy = sum(kcs), sum(ms)
        sxx = sum(k * k for k in kcs)
        sxy = sum(k * m for k, m in zip(kcs, ms))
        slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
        inter = (sy - slope * sx) / n
        groups = ncores // 8
        boxes = math.ceil(128 / groups)
        out["fit"] = dict(per_tile_ms=round(slope, 5), launch_ms=round(inter, 5),
                          pred_mt128_g8_ms=round(inter + boxes * (3 * slope), 5), boxes=boxes, groups=groups,
                          pair_mt128_ms=0.068, note="pair_mt128_ms from probe_ln_waves out/lnwave_c7.json")
    out["clock_line"] = clk.line()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print(json.dumps(out.get("fit", {})), flush=True)
    print(out["clock_line"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
