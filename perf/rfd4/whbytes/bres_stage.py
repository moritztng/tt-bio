#!/usr/bin/env python3
"""Stage cell for RFD4's triangle contraction (`bmm_res`) on one Wormhole chip, and the DRAM roof read with the same clock.

The contraction moves a and b (bfp8) in and x out (bf16 for one design, bfp8 for a batch) in one launch. Each arm is
the real call with stages skipped (`bmm_res.matmul(abl=)`: 1 matmuls, 2 writes, 4 reads of a, 8 reads of b), timed
warm between two syncs, median of --reps, AICLK sampled during the calls. `--cores` reruns the full call and its
I/O-only form on fewer cores (64 gives every core the same number of channels at 256). The roof arms are stock
`ttnn.clone` (one read, one write) and `ttnn.add` (two reads, one write) on tensors of the contraction's size and
formats, so a GB/s from this file carries the launch cost the contraction's own number carries.

    TT_VISIBLE_DEVICES=<chip> python perf/rfd4/whbytes/bres_stage.py --n 352 --batch 1,4 --out bres.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--c", type=int, default=256)
ap.add_argument("--batch", default="1,4")
ap.add_argument("--reps", type=int, default=30)
ap.add_argument("--abl", default="0,1,2,4,8,12,3,13,14,15")
ap.add_argument("--cores", default="64,36")
ap.add_argument("--fid", default="HiFi3")   # what a Wormhole trunk runs (tenstorrent.hifi2_allowed)
ap.add_argument("--ends", default="0,1")    # 0 outgoing (transpose_b), 1 incoming (transpose_a)
ap.add_argument("--roof", action="store_true")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, bmm_res as B, mm_generic as MG
import clocksample

dev = T.get_device()
ints = lambda s: [int(v) for v in s.split(",") if v != ""]  # noqa: E731
ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=getattr(ttnn.MathFidelity, A.fid), fp32_dest_acc_en=True,
                                       packer_l1_acc=True)


def timed(f):
    last = [f()]
    ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        y = f()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        ttnn.deallocate(last.pop())
        last.append(y)
    ttnn.deallocate(last.pop())
    return round(statistics.median(ms), 4), round(min(ms), 4)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def mb(t):
    s = [int(d) for d in t.padded_shape]
    return s[0] * s[1] * s[2] * s[3] / 1024 * MG.tile_bytes(t.dtype) / 1e6


gen = torch.Generator().manual_seed(0)
for batch in ints(A.batch):
    up = lambda dt: ttnn.from_torch(torch.randn(batch, A.c, A.n, A.n, generator=gen), dtype=dt,  # noqa: E731
                                    layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    a, b = up(ttnn.bfloat8_b), up(ttnn.bfloat8_b)
    odt = ttnn.bfloat16 if batch == 1 else ttnn.bfloat8_b
    for end in ints(A.ends):
        kw = dict(compute_kernel_config=ckc, transpose_a=bool(end), transpose_b=not end, out_dtype=odt)
        rec = {"cell": "bres", "n": A.n, "c": A.c, "batch": batch, "ending": end, "fid": A.fid, "out": str(odt)}
        with clocksample.during(period=0.5) as clk:
            for m in ints(A.abl):
                rec[f"abl{m}_ms"], rec[f"abl{m}_min"] = timed(lambda: B.matmul(a, b, abl=m, **kw))
            for k in ints(A.cores):
                for m in (0, 1):
                    rec[f"cores{k}_abl{m}_ms"], _ = timed(lambda: B.matmul(a, b, abl=m, max_cores=k, **kw))
            y = B.matmul(a, b, **kw)
            rec["mb"] = {"a": round(mb(a), 1), "b": round(mb(b), 1), "x": round(mb(y), 1)}
            ttnn.deallocate(y)
        rec["gbs"] = round(sum(rec["mb"].values()) / rec["abl0_ms"], 1)
        rec["aiclk"] = clk.summary()
        emit(rec)
    if A.roof:
        x16, y16 = up(ttnn.bfloat16), up(ttnn.bfloat16)
        rec = {"cell": "roof", "n": A.n, "c": A.c, "batch": batch}
        arms = {"clone_bf16": (lambda: ttnn.clone(x16), 2 * mb(x16)), "clone_bfp8": (lambda: ttnn.clone(a), 2 * mb(a)),
                "add_bf16_xy": (lambda: ttnn.add(x16, y16), 3 * mb(x16)),
                "add_bf16_xx": (lambda: ttnn.add(x16, x16), 3 * mb(x16)),
                "add_bfp8_ab": (lambda: ttnn.add(a, b), 3 * mb(a))}
        with clocksample.during(period=0.5) as clk:
            for name, (f, m) in arms.items():
                ms, mn = timed(f)
                rec[name] = {"ms": ms, "min": mn, "mb": round(m, 1), "gbs": round(m / ms, 1)}
        rec["aiclk"] = clk.summary()
        emit(rec)
        ttnn.deallocate(x16), ttnn.deallocate(y16)
    ttnn.deallocate(a), ttnn.deallocate(b)
