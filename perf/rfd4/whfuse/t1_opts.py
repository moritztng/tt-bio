"""Screen zero-L1-cost bit-exact T1 knobs on Wormhole RFD4 (352 b4, c_z=384, hidden=256, WH_NORMAL_LEVERS):
T1_LN_BLK=4, T1_PSIG_NOSTALL=1, T1_Q_ORDER=4, T1_WFL=1, T1_ZIL=1, and their combo, for both tri_in (stats=False)
and tri_out (stats=True). Checks bit-equality of (a, b, g_out) vs baseline and interleaved warm timing + AICLK.

usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whfuse/t1_opts.py --n 352 --batch 4 --out f.jsonl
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
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
C, H = 384, 256
B, n = A.batch, A.n


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f):
    out = f(); ttnn.synchronize_device(dev)
    for t in out:
        ttnn.deallocate(t)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in out:
            ttnn.deallocate(t)
    return round(statistics.median(ms), 4)


gen = torch.Generator().manual_seed(352 * 13 + B)
x = up(torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16))
ln_w = up(1 + 0.1 * torch.randn(1, C, generator=gen))
ln_b = up(0.1 * torch.randn(1, C, generator=gen))
wpT = up(torch.randn(2 * H, C, generator=gen) / C ** 0.5, ttnn.bfloat8_b)
wgT = up(torch.randn(2 * H, C, generator=gen) / C ** 0.5, ttnn.bfloat8_b)
wgo = up(torch.randn(C, C, generator=gen) / C ** 0.5, ttnn.bfloat8_b)
mh = torch.ones(B, n, n, dtype=torch.bfloat16)
mh[:, 336:, :] = 0
mh[:, :, 336:] = 0
mask = up(mh)
stats_t = up(torch.cat([torch.randn(B, n, n // 32, 32, generator=gen) * 0.1,
                        torch.ones(B, n, n // 32, 32) * 0.9], dim=-1),
             ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)

emit({"start": True, "n": n, "batch": B, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

KNOBS = ("T1_LN_BLK", "T1_PSIG_NOSTALL", "T1_Q_ORDER", "T1_WFL", "T1_ZIL", "T1_RR", "T1_GATH_WR", "T1_H_OUTER")
DEFAULTS = {k: getattr(TT, k) for k in KNOBS}
ARMS = [
    ("base", {}),
    ("ln_blk4", {"T1_LN_BLK": 4}),
    ("nostall", {"T1_PSIG_NOSTALL": True}),
    ("qo4", {"T1_Q_ORDER": 4}),
    ("wfl1", {"T1_WFL": 1}),
    ("zil1", {"T1_ZIL": 1}),
    ("rr1", {"T1_RR": True}),
    ("gath_wr", {"T1_GATH_WR": True}),
    ("rr_ho", {"T1_RR": True, "T1_H_OUTER": True}),
    ("ln4_nostall", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True}),
    ("all_best", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_Q_ORDER": 4, "T1_WFL": 1, "T1_RR": True, "T1_GATH_WR": True}),
]
levers = frozenset({"pair_bf16z", "pair_batch", "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near",
                    "trimul_t1g8", "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6"})

for use_stats in (False, True):
    st = stats_t if use_stats else None
    rec = {"n": n, "batch": B, "stats": use_stats, "bit_equal": {}, "ms": {}}
    with T.lever_scope(levers):
        TT.set_t1(True)
        TT.T1_C256 = 1

        def make_call(cfg):
            def run():
                for k, v in DEFAULTS.items():
                    setattr(TT, k, cfg.get(k, v))
                try:
                    out = TT.fused_in_ln(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=mask,
                                         b8=True, g8=True, fg=True, sp=True, stats=st, mask01=True, b8_near=True)
                    assert out is not None, f"T1 declined: {TT.REJECTS}"
                    return out
                finally:
                    for k, v in DEFAULTS.items():
                        setattr(TT, k, v)
            return run

        ref = None
        for name, cfg in ARMS:
            out = make_call(cfg)()
            ttnn.synchronize_device(dev)
            ht = [ttnn.to_torch(t) for t in out]
            for t in out:
                ttnn.deallocate(t)
            if ref is None:
                ref = ht
                rec["bit_equal"][name] = True
            else:
                rec["bit_equal"][name] = all(torch.equal(a, b) for a, b in zip(ref, ht))
                rec[f"max_abs_{name}"] = [round(float((a.float() - b.float()).abs().max()), 6) for a, b in zip(ref, ht)]

        ms = {name: [] for name, _ in ARMS}
        with clocksample.during(period=0.5) as clk:
            for r in range(A.rounds):
                order = ARMS if r % 2 == 0 else list(reversed(ARMS))
                for name, cfg in order:
                    ms[name].append(timed(make_call(cfg)))
        med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
        rec["ms"] = med
        rec["ms_rounds"] = ms
        rec["aiclk"] = clk.summary()
        calls_per_dir = 7 * 180 / B
        rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * calls_per_dir / 1e3, 3) for k in med}
        rec["rejects"] = {str(k): v for k, v in TT.REJECTS.items()}
    emit(rec)
