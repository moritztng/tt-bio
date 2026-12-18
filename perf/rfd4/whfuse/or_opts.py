"""Screen bit-exact outer_residual knobs at Wormhole RFD4 352 b4 (pair_bf16z + trimul_t1_stats):
  - WRITE_FLUSH (OR_WFL=1)
  - DST2 (2 tiles per fp32 DEST acquire under OR_BF16)
  - LN_BLK=4 (4-tile ln_prologue::stage in forward_stats)
  - EARLY_REL (release cb_z/cb_j and push cb_out before forward_stats; pop cb_out before cb_st wait)
  - DEPTH=6 (buffer 2 full rows of z/j/out)
Checks bit-equality of both out and stats vs baseline and interleaved warm timing + AICLK.

usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whfuse/or_opts.py --n 352 --batch 4 --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, outer_residual as OR
import clocksample

dev = T.get_device()
B, C, n = A.batch, 384, A.n


def up(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f):
    res = f(); ttnn.synchronize_device(dev)
    for t in {id(x): x for x in res}.values():
        ttnn.deallocate(t)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        res = f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in {id(x): x for x in res}.values():
            ttnn.deallocate(t)
    return round(statistics.median(ms), 4)


emit({"start": True, "n": n, "batch": B, "arch": T.arch_name(), "grid": tuple(T.COMPUTE_GRID_MAIN)})

gen = torch.Generator().manual_seed(n * 23 + B)
z = up(torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16))
pi = up(torch.randn(B, n, C, generator=gen).to(torch.bfloat16))
pj = up(torch.randn(B, n, C, generator=gen).to(torch.bfloat16))

KNOBS = ("DEPTH", "WRITE_FLUSH", "DST2", "LN_BLK", "EARLY_REL")
DEF = {k: getattr(OR, k) for k in KNOBS}
ARMS = [
    ("base", {"DEPTH": 2, "WRITE_FLUSH": False, "DST2": False, "LN_BLK": 1, "EARLY_REL": False}),
    ("wfl1", {"DEPTH": 2, "WRITE_FLUSH": True, "DST2": False, "LN_BLK": 1, "EARLY_REL": False}),
    ("dst2", {"DEPTH": 2, "WRITE_FLUSH": False, "DST2": True, "LN_BLK": 1, "EARLY_REL": False}),
    ("ln4", {"DEPTH": 2, "WRITE_FLUSH": False, "DST2": False, "LN_BLK": 4, "EARLY_REL": False}),
    ("erel", {"DEPTH": 2, "WRITE_FLUSH": False, "DST2": False, "LN_BLK": 1, "EARLY_REL": True}),
    ("d6", {"DEPTH": 6, "WRITE_FLUSH": False, "DST2": False, "LN_BLK": 1, "EARLY_REL": False}),
    ("combo_d2", {"DEPTH": 2, "WRITE_FLUSH": True, "DST2": True, "LN_BLK": 4, "EARLY_REL": True}),
    ("combo_d6", {"DEPTH": 6, "WRITE_FLUSH": True, "DST2": True, "LN_BLK": 4, "EARLY_REL": True}),
]

rec = {"op": "outer_residual", "n": n, "batch": B, "stats": True, "bit_equal": {}, "ms": {}}


def make_call(cfg):
    def run():
        for k, v in cfg.items():
            setattr(OR, k, v)
        try:
            res = OR.outer_residual(z, pi, pj, stats_eps=1e-5)
            assert res is not None, f"outer_residual declined: {cfg}"
            return res
        finally:
            for k, v in DEF.items():
                setattr(OR, k, v)
    return run


ref_o = ref_s = None
for name, cfg in ARMS:
    out, _, st = make_call(cfg)()
    ttnn.synchronize_device(dev)
    ho = ttnn.to_torch(out).float()
    hs = ttnn.to_torch(st).float()
    ttnn.deallocate(out); ttnn.deallocate(st)
    if ref_o is None:
        ref_o, ref_s = ho, hs
        rec["bit_equal"][name] = True
    else:
        eq_o = bool(torch.equal(ref_o, ho))
        eq_s = bool(torch.equal(ref_s, hs))
        rec["bit_equal"][name] = eq_o and eq_s
        rec[f"max_abs_{name}"] = [float((ref_o - ho).abs().max()), float((ref_s - hs).abs().max())]

ms = {name: [] for name, _ in ARMS}
with clocksample.during(period=0.5) as clk:
    for r in range(A.rounds):
        order = ARMS if r % 2 == 0 else list(reversed(ARMS))
        for name, cfg in order:
            ms[name].append(timed(make_call(cfg)))

med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
calls_per_design = 7 * 180 / B   # 315 at b4
rec["ms"] = med
rec["ms_rounds"] = ms
rec["aiclk"] = clk.summary()
rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_design / 1e3, 3) for k in med}
emit(rec)

for t in (z, pi, pj):
    ttnn.deallocate(t)
