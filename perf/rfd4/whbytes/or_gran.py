#!/usr/bin/env python3
"""outer_residual at 352 against its read / write group size (`outer_residual.GRAN`, tiles a barrier and half a CB).

The site's bytes do not hide under its compute (orabl352: 1.448 ms a call, 0.776 with nothing moved, 0.84 ms of
bytes at a stock op's rate). If the cause is one small group in flight a core, a larger group moves the call. Per
GRAN: the call with all data movement on (DM 0), z reads off (1), writes off (4), nothing moved (7), warm, synced,
median of --reps, AICLK sampled during the calls. Scheduling only: every GRAN returns the same tensor (checked).

    TT_VISIBLE_DEVICES=<chip> python perf/rfd4/whbytes/or_gran.py --out gran.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--c", type=int, default=384)
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--gran", default="4,2,8,12,24")
ap.add_argument("--dm", default="0,1,4,7")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, outer_residual as OR
import clocksample

dev = T.get_device()
gen = torch.Generator().manual_seed(0)
put = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
n = A.n
z = put(torch.randn(1, n, n, A.c, generator=gen) + 3.0 * torch.randn(1, n, n, 1, generator=gen))
pi, pj = put(torch.randn(1, n, A.c, generator=gen)), put(torch.randn(1, n, A.c, generator=gen))


def run():
    r = OR.outer_residual(z, pi, pj)
    assert r is not None, "outer_residual declined"
    return r[0]


def timed():
    last = [run()]
    ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        y = run()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(last.pop())
        last.append(y)
    ttnn.deallocate(last.pop())
    return round(statistics.median(ms), 4)


ref = None
for gran in (int(v) for v in A.gran.split(",")):
    OR.GRAN = gran
    rec = {"cell": "or_gran", "n": n, "c": A.c, "gran": gran, "pj_tiles": bool(getattr(OR, "PJ_TILES", False))}
    with clocksample.during(period=0.5) as clk:
        for dm in (int(v) for v in A.dm.split(",")):
            OR.DM = dm
            rec[f"dm{dm}_ms"] = timed()
        OR.DM = 0
        y = run()
        out = ttnn.to_torch(y)
        ttnn.deallocate(y)
    ref = out if ref is None else ref
    rec["equal_to_first"] = bool(torch.equal(out, ref))
    rec["aiclk"] = clk.summary()
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")
