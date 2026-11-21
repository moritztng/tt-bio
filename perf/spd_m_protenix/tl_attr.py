"""Stage attribution of triatt_ln (triangle attention's fused LayerNorm + q/k/v/gate/bias projection).

    TT_VISIBLE_DEVICES=<card> python perf/spd_m_protenix/tl_attr.py [--n 512] [--c 256] [--reps 10]

Protenix-v2's shape: x [N, N, c], 8 heads of 32, weight [c, 4c + 32]. For the starting (plain read) and the ending
(transposed read) variant and each fidelity, times the kernel whole and with triatt_ln.ABL stage skips: 1 the
layer_norm, 2 the projection, 4 the DRAM writes, 8 the DRAM reads of x, or several ORed. A skipped stage makes the
output wrong by design, so this prints time only: ms/call, median of --reps after 3 warm calls. One JSON line per arm.
--b8 0,1 repeats every arm with lever triatt_ln_b8 (bfp8 q, k, v); at ABL 0 each B8 arm also runs on a grid one row
shorter and prints whether its outputs are torch.equal to the full grid's (grid_invariant), and the bf16 arm's
deviation from a float64 reference beside the bfp8 arm's (rel_rms_f64, per output q, k, v, gate, bias), and
whether the bfp8 arm's bf16 outputs (gate, bias) are torch.equal to the bf16 arm's (bf16_rest_exact).
--tr 0 skips the transposed read, which declines on column groups (OpenDDE's c 384).
--share 0,1 repeats every arm with triatt_ln.LN_SHARE (ABL 0 rows print exact_vs_first against the first arm).
--wmc 0,1 repeats every arm with lever triatt_ln_wmc (weights multicast per column group), --heads 1 asks for the
head-pitched q/k/v/g and the head-major bias as the trunk does (pitch, bias_heads), --bias the bias channels.
"""
import argparse, json, os, statistics, sys, time
from pathlib import Path

import torch

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=512)
ap.add_argument("--c", type=int, default=256)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--abl", default="0,1,2,4,8,12,3,7,11,14,13", help="comma list of ABL masks")
ap.add_argument("--fids", default="HiFi3,HiFi2")
ap.add_argument("--b8", default="0", help="comma list: lever triatt_ln_b8 off (0) / on (1)")
ap.add_argument("--tr", default="0,1", help="comma list: plain (0) / transposed (1) read")
ap.add_argument("--stagger", default="1", help="comma list: triatt_ln.STAGGER off (0) / on (1)")
ap.add_argument("--lnblk", default="1", help="comma list: triatt_ln.LN_BLK (1 or 4). With more than one stagger x lnblk "
                "arm, ABL 0 rows print exact_vs_first, torch.equal to the first arm")
ap.add_argument("--share", default="0", help="comma list: triatt_ln.LN_SHARE off (0) / on (1)")
ap.add_argument("--wmc", default="0", help="comma list: lever triatt_ln_wmc off (0) / on (1)")
ap.add_argument("--heads", type=int, default=0, help="1: pitch=True, bias_heads=True, as the trunk calls it")
ap.add_argument("--bias", type=int, default=8)
a = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor  # noqa: E402
ensure_p300_mesh_descriptor()
import ttnn  # noqa: E402
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # perf/ for clocksample
import clocksample  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402
from tt_bio import triatt_ln as TL  # noqa: E402

g = torch.Generator().manual_seed(0)
c, H = a.c, a.c // 32
dev = T.get_device()
up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
x = up(torch.randn(a.n, a.n, c, generator=g))
w = up(torch.randn(c, 4 * c + 32, generator=g) / c ** 0.5)
lw, lb = up(torch.ones(c)), up(torch.zeros(c))
if "1" in a.wmc:   # gamma / beta travel in the multicast too: give them values a misplaced tile would show
    lw, lb = up(1 + 0.1 * torch.randn(c, generator=g)), up(0.1 * torch.randn(c, generator=g))
grid = tuple(T.COMPUTE_GRID_MAIN)


B8 = WMC = False


def run(fid, tr, grid=grid):
    with T.lever_scope(["triatt_ln"] + ["triatt_ln_b8"] * B8 + ["triatt_ln_wmc"] * WMC):
        r = TL.ln_qkvgb_heads(x, lw, lb, w, (fid, False, True, False), H, 32, a.bias, grid, transposed=tr,
                              pitch=bool(a.heads), bias_heads=bool(a.heads))
    assert r is not None, TL.REJECTS
    return r


def free(r):
    (q, k, v), gt, b = r
    for t in (q, k, v, gt, b):
        ttnn.deallocate(t)


def timed(fn):
    for _ in range(3):
        free(fn())
    ttnn.synchronize_device(dev)
    ts = []
    for _ in range(a.reps):
        t0 = time.perf_counter()
        o = fn()
        ttnn.synchronize_device(dev)
        ts.append(time.perf_counter() - t0)
        free(o)
    return round(1e3 * statistics.median(ts), 3)


def host(r):
    (q, k, v), gt, b = r
    return [ttnn.to_torch(t).float() for t in (q, k, v, gt, b)]


def reference(tr):
    """float64 q, k, v, gate (head-major) and bias of layer_norm(x) @ w, as the kernel lays them out."""
    xs = ttnn.to_torch(x).double()
    if tr:
        xs = xs.transpose(0, 1)
    xn = torch.nn.functional.layer_norm(xs, (c,), eps=1e-5)
    y = xn @ ttnn.to_torch(w).double()
    heads = [y[..., i * c:(i + 1) * c].reshape(a.n, a.n, H, 32).permute(0, 2, 1, 3) for i in range(4)]
    return heads + [y[..., 4 * c:4 * c + 8]]


def rel_rms(out, ref):
    o = [t[..., :r.shape[-1]].double().reshape(r.shape) for t, r in zip(out, ref)]
    return [round(float((p - q).pow(2).mean().sqrt() / q.pow(2).mean().sqrt()), 5) for p, q in zip(o, ref)]


small = (grid[0], grid[1] - 1)
for fid in [getattr(ttnn.MathFidelity, f) for f in a.fids.split(",")]:
    for tr in [bool(int(d)) for d in a.tr.split(",")]:
        ref = plain = None
        for b8 in [bool(int(d)) for d in a.b8.split(",")]:
          B8 = b8
          base = None
          arms = [(st, blk, sh, wm) for st in [bool(int(d)) for d in a.stagger.split(",")] for blk in [int(d) for d in a.lnblk.split(",")]
                  for sh in [bool(int(d)) for d in a.share.split(",")] for wm in [bool(int(d)) for d in a.wmc.split(",")]]
          for st, blk, sh, wm in arms:
            TL.STAGGER, TL.LN_BLK, TL.LN_SHARE, WMC = st, blk, sh, wm
            for abl in [int(m) for m in a.abl.split(",")]:
                TL.ABL = abl
                with clocksample.during(period=0.5) as clk:
                    ms = timed(lambda: run(fid, tr))
                row = dict(n=a.n, c=c, card=os.environ.get("TT_VISIBLE_DEVICES"), fid=str(fid), tr=tr, b8=b8,
                           abl=abl, stagger=st, lnblk=blk, share=sh, wmc=wm, ms=ms, aiclk=clk.summary())
                if abl == 0 and len(arms) > 1:
                    r = run(fid, tr)
                    out = host(r)
                    free(r)
                    if base is None:
                        base = out
                    else:
                        row["exact_vs_first"] = all(torch.equal(p, q) for p, q in zip(out, base))
                if abl == 0 and (a.b8 != "0"):
                    if ref is None:
                        ref = reference(tr)
                    r = run(fid, tr)
                    out = host(r)
                    free(r)
                    row["rel_rms_f64"] = rel_rms(out, ref)
                    if not b8:
                        plain = out
                    elif plain is not None:
                        row["bf16_rest_exact"] = all(torch.equal(p, q) for p, q in zip(out[3:], plain[3:]))
                    if b8:
                        r = run(fid, tr, small)
                        row["grid_invariant"] = all(torch.equal(p, q) for p, q in zip(out, host(r)))
                        free(r)
                print(json.dumps(row), flush=True)
TL.ABL = 0
TL.STAGGER, TL.LN_BLK, TL.LN_SHARE = True, 1, False
