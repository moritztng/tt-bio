#!/usr/bin/env python3
"""Is the token AdaLN's `layer_norm` a core-wave staircase at B=8?

`ttnn.layer_norm` gives each 32-row tile row to one core. At B=8 S=512 the token stream is mt=128 tile rows
on a 120-core grid, which is two waves for a job 1.067 waves big, and the census reads the call at 33 % of its
DRAM roof. If that is the cause, the cost is flat from mt=121 to mt=240 and steps at each multiple of 120.

Sweeps mt by varying the row count at the served width (768) and times `layer_norm` alone, then the pair the
fold actually runs (`layer_norm` + the windowed `addcmul_at` modulate) so the fusion's ceiling is priced.
"""
from __future__ import annotations

import argparse
import json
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


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dim", type=int, default=768)
    ap.add_argument("--mts", default="60,112,119,120,121,128,132,160,240,241")
    ap.add_argument("--reps", type=int, default=30)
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

    dev = T.get_device()
    D = a.dim
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, packer_l1_acc=True)
    mts = [int(x) for x in a.mts.split(",")]

    out = dict(
        machine=socket.gethostname(), visible=os.environ.get("TT_VISIBLE_DEVICES"),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        grid=list(T.COMPUTE_GRID_MAIN), dim=D, reps=a.reps, rounds=a.rounds,
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), rows=[],
    )
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: out_path.write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    torch.manual_seed(0)
    with T.lever_scope(B2.BH_LEVERS_NORMAL), during(period=0.5) as clk:
        for mt in mts:
            M = mt * 32
            a_t = (torch.randn(1, M, D) * 0.7).to(torch.bfloat16)
            cond = torch.rand(1, M, 2 * D).to(torch.bfloat16)
            x = ttnn.from_torch(a_t, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                memory_config=ttnn.DRAM_MEMORY_CONFIG)
            sc = ttnn.from_torch(cond, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                 memory_config=ttnn.L1_MEMORY_CONFIG)
            sh = ttnn.from_torch(cond, layout=ttnn.TILE_LAYOUT, device=dev, dtype=ttnn.bfloat16,
                                 memory_config=ttnn.DRAM_MEMORY_CONFIG)

            def ln_only():
                return ttnn.layer_norm(x, epsilon=1e-5, compute_kernel_config=ckc,
                                       memory_config=ttnn.L1_MEMORY_CONFIG)

            def ln_mod():
                n = ln_only()
                o = T._addcmul_at(sh, n, sc, D, z_off=0, memory_config=ttnn.L1_MEMORY_CONFIG)
                ttnn.deallocate(n)
                return o

            arms = {"ln": ln_only, "ln_mod": ln_mod}
            res = {}
            declined = None
            for nm, fn in arms.items():
                o = fn()
                if o is None:
                    declined = nm
                    break
                ttnn.deallocate(o)
                ttnn.synchronize_device(dev)
                legs = []
                for _ in range(a.rounds):
                    ttnn.synchronize_device(dev)
                    t0 = time.perf_counter()
                    for _ in range(a.reps):
                        r = fn()
                        ttnn.deallocate(r)
                    ttnn.synchronize_device(dev)
                    legs.append(1e3 * (time.perf_counter() - t0) / a.reps)
                res[nm] = round(statistics.median(legs), 5)
            row = dict(mt=mt, M=M, declined=declined, ms=res,
                       waves=round(mt / (T.COMPUTE_GRID_MAIN[0] * T.COMPUTE_GRID_MAIN[1]), 3),
                       dram_roof_ms=round(2 * M * D * 2 / (435.2e9) * 1e3, 5),
                       loadavg=round(os.getloadavg()[0], 2))
            if "ln" in res and "ln_mod" in res:
                row["mod_ms"] = round(res["ln_mod"] - res["ln"], 5)
            out["rows"].append(row)
            print(json.dumps(row), flush=True)
            flush()
            for t in (x, sc, sh):
                ttnn.deallocate(t)
    out["clock_line"] = clk.line()
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print(out["clock_line"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
