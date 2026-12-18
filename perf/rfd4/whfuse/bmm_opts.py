"""Screen bit-exact bmm_res (contraction) + permute_back_pk knobs at Wormhole RFD4 352 b4:
  - bmm_res: VAR_OG (4+4+3 instead of 11x1 at NT=11), A_DEPTH=11 (overlap b[c+1] prefetch), OUT_DEPTH=4,
    uneven TAIL_SPLIT=2/3 (split 16 remainder channels of C=1024 across 72 cores).
  - permute_back_pk: WG=4, RR=1 (unmeasured on Wormhole).
Checks bit-equality vs baseline and interleaved warm timing + AICLK.

usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whfuse/bmm_opts.py --n 352 --batch 4 --out f.jsonl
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
from tt_bio import tenstorrent as T, bmm_res as BR, permute_back_pk as PK
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = T.trunk_compute_kernel_config(compute_kernel_config())
grid = tuple(T.COMPUTE_GRID_MAIN)
B, C, n = A.batch, 256, A.n


def up(t, dtype=ttnn.bfloat8_b):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f, free=True):
    out = f(); ttnn.synchronize_device(dev)
    if free and out is not None:
        ttnn.deallocate(out)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        if free and out is not None:
            ttnn.deallocate(out)
    return round(statistics.median(ms), 4)


emit({"start": True, "n": n, "batch": B, "grid": grid, "arch": T.arch_name(), "fidelity": str(ckc.math_fidelity)})

gen = torch.Generator().manual_seed(n * 19 + B)
a = up(torch.randn(B, C, n, n, generator=gen) * 0.2, ttnn.bfloat8_b)
b = up(torch.randn(B, C, n, n, generator=gen) * 0.2, ttnn.bfloat8_b)

BR_KNOBS = ("VAR_OG", "A_DEPTH", "OUT_DEPTH", "TAIL_SPLIT")
BR_DEF = {k: getattr(BR, k) for k in BR_KNOBS}
BR_ARMS = [
    ("base", {"VAR_OG": False, "A_DEPTH": 2, "OUT_DEPTH": 2, "TAIL_SPLIT": 1}),
    ("var_og", {"VAR_OG": True, "A_DEPTH": 2, "OUT_DEPTH": 2, "TAIL_SPLIT": 1}),
    ("ad11", {"VAR_OG": False, "A_DEPTH": 11, "OUT_DEPTH": 2, "TAIL_SPLIT": 1}),
    ("var_og_ad11", {"VAR_OG": True, "A_DEPTH": 11, "OUT_DEPTH": 4, "TAIL_SPLIT": 1}),
    ("var_og_ad11_ts2", {"VAR_OG": True, "A_DEPTH": 11, "OUT_DEPTH": 4, "TAIL_SPLIT": 2}),
    ("var_og_ad11_ts3", {"VAR_OG": True, "A_DEPTH": 11, "OUT_DEPTH": 4, "TAIL_SPLIT": 3}),
]

calls_per_dir = 7 * 180 / B   # 315 tri_out + 315 tri_in per design at b4

for label, ta, tb in (("tri_out", False, True), ("tri_in", True, False)):
    rec = {"op": "bmm_res", "dir": label, "ta": ta, "tb": tb, "n": n, "batch": B, "bit_equal": {}, "ms": {}}

    def make_call(cfg):
        def run():
            for k, v in cfg.items():
                setattr(BR, k, v)
            try:
                out = BR.matmul(a, b, compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                out_dtype=ttnn.bfloat8_b)
                assert out is not None, f"bmm_res declined: {cfg}"
                return out
            finally:
                for k, v in BR_DEF.items():
                    setattr(BR, k, v)
        return run

    ref = None
    for name, cfg in BR_ARMS:
        out = make_call(cfg)()
        ttnn.synchronize_device(dev)
        ht = ttnn.to_torch(out).float()
        ttnn.deallocate(out)
        if ref is None:
            ref = ht
            rec["bit_equal"][name] = True
        else:
            rec["bit_equal"][name] = bool(torch.equal(ref, ht))
            rec[f"max_abs_{name}"] = float((ref - ht).abs().max())

    ms = {name: [] for name, _ in BR_ARMS}
    with clocksample.during(period=0.5) as clk:
        for r in range(A.rounds):
            order = BR_ARMS if r % 2 == 0 else list(reversed(BR_ARMS))
            for name, cfg in order:
                ms[name].append(timed(make_call(cfg)))
    med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
    rec["ms"] = med
    rec["ms_rounds"] = ms
    rec["aiclk"] = clk.summary()
    rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_dir / 1e3, 3) for k in med}
    emit(rec)

# Also screen permute_back_pk (WG=4, RR=1) on the same bfp8 tensor
xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, C]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev,
                                    ttnn.DRAM_MEMORY_CONFIG)
PK_DEF = {"WG": PK.WG, "RR": PK.RR}
PK_ARMS = [
    ("base", {"WG": 1, "RR": 0}),
    ("wg4", {"WG": 4, "RR": 0}),
    ("rr1", {"WG": 1, "RR": 1}),
    ("wg4_rr1", {"WG": 4, "RR": 1}),
]
rec_pk = {"op": "permute_back_pk", "n": n, "batch": B, "bit_equal": {}, "ms": {}}


def make_pk(cfg):
    def run():
        PK.WG, PK.RR = cfg["WG"], cfg["RR"]
        try:
            PK.permute_back_pk(a, xo, grid)
        finally:
            PK.WG, PK.RR = PK_DEF["WG"], PK_DEF["RR"]
    return run


ref = None
for name, cfg in PK_ARMS:
    make_pk(cfg)()
    ttnn.synchronize_device(dev)
    ht = ttnn.to_torch(xo).float()
    if ref is None:
        ref = ht
        rec_pk["bit_equal"][name] = True
    else:
        rec_pk["bit_equal"][name] = bool(torch.equal(ref, ht))
        rec_pk[f"max_abs_{name}"] = float((ref - ht).abs().max())

ms = {name: [] for name, _ in PK_ARMS}
with clocksample.during(period=0.5) as clk:
    for r in range(A.rounds):
        order = PK_ARMS if r % 2 == 0 else list(reversed(PK_ARMS))
        for name, cfg in order:
            ms[name].append(timed(make_pk(cfg), free=False))
med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
rec_pk["ms"] = med
rec_pk["ms_rounds"] = ms
rec_pk["aiclk"] = clk.summary()
rec_pk["saved_s_per_design"] = {k: round((med["base"] - med[k]) * (2 * calls_per_dir) / 1e3, 3) for k in med}
emit(rec_pk)

for t in (a, b, xo):
    ttnn.deallocate(t)
