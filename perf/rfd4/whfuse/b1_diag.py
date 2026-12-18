"""Fast (~60 s) Wormhole 352 b1 diagnostic under exact WH_NORMAL_LEVERS (`trimul_sig6` + `trimul_gin_hifi2` ON):
isolates every bit-exact default + trimul_ln_fused at b1:
1. permute_back_pk: WG=1 vs WG=2 vs WG=4 (bf16 at b1)
2. T2 (with trimul_sig6!): base vs sbw4 vs sbw4+pf vs sbw4+pf+blk4 + seq(WG=1/4)
3. T1 (with trimul_sig6 + trimul_gin_hifi2!): tri_in (stats=False) & tri_out (stats=True):
   base vs ln_blk4 vs nostall vs ln4_nostall vs f1_stats
4. Cost of ttnn.get_memory_view(dev, L1) drain per call (x 2520 calls/design).

usage: TT_VISIBLE_DEVICES=<chip> timeout 300 python perf/rfd4/whfuse/b1_diag.py --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--reps", type=int, default=12)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, permute_back_pk as PK, mm_generic as MG
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
n, B, C, H = A.n, 1, 384, 256


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f, dealloc=False):
    out = f(); ttnn.synchronize_device(dev)
    if dealloc:
        for t in out:
            ttnn.deallocate(t)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        out = f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        if dealloc:
            for t in out:
                ttnn.deallocate(t)
    return round(statistics.median(ms), 4)


emit({"start": True, "n": n, "batch": B, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

gen = torch.Generator().manual_seed(352 * 17 + 1)
x = (torch.randn(B, n, n, H, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
zh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
gh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
wh = (torch.randn(H, C, generator=gen) / H ** 0.5).to(torch.bfloat16)
gam2 = (1 + 0.1 * torch.randn(1, H, generator=gen)).to(torch.bfloat16)
bet2 = (0.1 * torch.randn(1, H, generator=gen)).to(torch.bfloat16)

xcm = up(x.permute(0, 3, 1, 2), ttnn.bfloat16)
xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, H]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
g = up(gh, ttnn.bfloat8_b)
w = up(wh)
gamma2, beta2 = up(gam2), up(bet2)
zt = up(zh)

# 1. permute_back_pk WG=1 vs WG=2 vs WG=4 + T2 (WITH real WH_NORMAL_LEVERS including trimul_sig6!)
t2_levers = WH_NORMAL_LEVERS - {"trimul_ln_fused", "trimul_t2pk"}
T2_KNOBS = ("T2_SBW", "T2_PSIG_FIRST", "T2_LN_BATCH", "T2_LN_BLK", "T2_LN_FUSED")
T2_DEF = {k: getattr(TT, k) for k in T2_KNOBS}
PK_DEF = PK.WG

with T.lever_scope(t2_levers):
    TT.set_t2(True)

    def pk_call(wg):
        def run():
            PK.WG = wg
            try:
                PK.permute_back_pk(xcm, xo, grid)
            finally:
                PK.WG = PK_DEF
        return run

    def t2_call(cfg, wg=None, extra_mv=False):
        def run():
            for k, v in T2_DEF.items():
                setattr(TT, k, cfg.get(k, v))
            if wg is not None:
                PK.WG = wg
            try:
                if wg is not None:
                    PK.permute_back_pk(xcm, xo, grid)
                if extra_mv:
                    ttnn.get_memory_view(dev, ttnn.BufferType.L1)
                r = TT.fused_tail_ln(xo, gamma2, beta2, w, g, zt, ckc, grid, stream16=True, stats=None)
                assert r is not None
                return r
            finally:
                PK.WG = PK_DEF
                for k, v in T2_DEF.items():
                    setattr(TT, k, v)
        return run

    pk_call(1)(); ttnn.synchronize_device(dev)
    ARMS = [
        ("pk_wg1", pk_call(1)),
        ("pk_wg2", pk_call(2)),
        ("pk_wg4", pk_call(4)),
        ("t2_base", t2_call({"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0})),
        ("t2_sbw4", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0})),
        ("t2_sbw4_pf", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0})),
        ("t2_sbw4_pf_blk4", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0})),
        ("seq_base_wg1", t2_call({"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0}, wg=1)),
        ("seq_best_wg1", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, wg=1)),
        ("seq_best_wg4", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, wg=4)),
        ("seq_best_wg4_mv", t2_call({"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, wg=4, extra_mv=True)),
    ]
    res = {k: [] for k, _ in ARMS}
    with clocksample.during(period=0.5) as clk:
        for r in range(A.rounds):
            for k, fn in (ARMS if r % 2 == 0 else list(reversed(ARMS))):
                res[k].append(timed(fn))
    med = {k: round(statistics.median(v), 4) for k, v in res.items()}
    emit({
        "kind": "t2_b1_sig6",
        "ms": med,
        "ms_rounds": res,
        "saved_s_vs_t2_base": {k: round((med["t2_base"] - med[k]) * 2.52, 3) for k in med if k.startswith("t2_")},
        "saved_s_vs_seq_base": {k: round((med["seq_base_wg1"] - med[k]) * 2.52, 3) for k in med if k.startswith("seq_")},
        "saved_s_pk_vs_wg1": {k: round((med["pk_wg1"] - med[k]) * 2.52, 3) for k in med if k.startswith("pk_")},
        "aiclk": clk.summary(),
    })

for t in (xcm, xo, g, w, gamma2, beta2, zt):
    ttnn.deallocate(t)

# 2. T1 at 352 b1 WITH exact WH_NORMAL_LEVERS (trimul_gin_hifi2 + trimul_sig6 ON!), stats=False and stats=True
x1 = up(zh)
ln_w1 = up(1 + 0.1 * torch.randn(1, C, generator=gen))
ln_b1 = up(0.1 * torch.randn(1, C, generator=gen))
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

T1_KNOBS = ("T1_LN_BLK", "T1_PSIG_NOSTALL", "T1_LN_FUSED")
T1_DEF = {k: getattr(TT, k) for k in T1_KNOBS}

with T.lever_scope(WH_NORMAL_LEVERS):
    TT.set_t1(True)
    TT.T1_C256 = 1
    ckc_t1 = (ttnn.MathFidelity.HiFi2,) + ckc[1:]
    for use_stats in (False, True):
        st = stats_t if use_stats else None

        def t1_call(cfg):
            def run():
                for k, v in T1_DEF.items():
                    setattr(TT, k, cfg.get(k, v))
                try:
                    out = TT.fused_in_ln(x1, ln_w1, ln_b1, wpT, wgT, wgo, ckc_t1, grid, mask=mask,
                                         b8=True, g8=True, fg=True, sp=True, stats=st, mask01=True, b8_near=True)
                    assert out is not None
                    return out
                finally:
                    for k, v in T1_DEF.items():
                        setattr(TT, k, v)
            return run

        ARMS = [
            ("base", {"T1_LN_BLK": 1, "T1_PSIG_NOSTALL": False, "T1_LN_FUSED": 0}),
            ("ln_blk4", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": False, "T1_LN_FUSED": 0}),
            ("nostall", {"T1_LN_BLK": 1, "T1_PSIG_NOSTALL": True, "T1_LN_FUSED": 0}),
            ("ln4_nostall", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_FUSED": 0}),
        ]
        if not use_stats:
            ARMS.append(("f1_stats", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_FUSED": 1}))
            ARMS.append(("f1_base_ns0", {"T1_LN_BLK": 1, "T1_PSIG_NOSTALL": False, "T1_LN_FUSED": 1}))
        res = {k: [] for k, _ in ARMS}
        with clocksample.during(period=0.5) as clk:
            for r in range(A.rounds):
                for k, fn in (ARMS if r % 2 == 0 else list(reversed(ARMS))):
                    res[k].append(timed(t1_call(fn), dealloc=True))
        med = {k: round(statistics.median(v), 4) for k, v in res.items()}
        emit({
            "kind": "t1_b1_real",
            "stats": use_stats,
            "ms": med,
            "ms_rounds": res,
            "saved_s_per_design": {k: round((med["base"] - med[k]) * 1.26, 3) for k in med},
            "aiclk": clk.summary(),
        })
