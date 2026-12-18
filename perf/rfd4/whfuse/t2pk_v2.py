"""Screen T2PK v2 (Mb=2 + T2_LN_BATCH + T2_ZW + b1 whole fit with T2PK_IN=1) vs seq_base and seq_best (WG=4 + SBW=4 +
PSIG_FIRST + LN_BATCH + T2_ZW) at Wormhole RFD4 352 b4 and b1 (production stats=False).
Checks bit-equality vs seq_base and interleaved warm timing + AICLK.

usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whfuse/t2pk_v2.py --n 352 --batches 4,1 --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batches", default="4,1")
ap.add_argument("--reps", type=int, default=15)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, permute_back_pk as PK, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)
K, N = 256, 384


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def timed(f):
    f(); ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


emit({"start": True, "n": A.n, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})
levers = frozenset({"pair_bf16z", "pair_tail", "pair_batch", "trimul_t2_psig", "trimul_tail_hifi2", "trimul_t2pk"})
KNOBS = ("T2_SBW", "T2_PSIG_FIRST", "T2_LN_BATCH", "T2_LN_BLK", "T2_ZW", "T2PK_MB", "T2PK_IN")
DEFAULTS = {k: getattr(TT, k) for k in KNOBS}
PK_WG_DEF = PK.WG

for B in [int(v) for v in A.batches.split(",") if v]:
    n = A.n
    rec = {"n": n, "batch": B, "stats": False, "bit_equal": {}, "ms": {}}
    gen = torch.Generator().manual_seed(n * 7 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    xdt = ttnn.bfloat16 if B == 1 else ttnn.bfloat8_b
    d = {"xcm": up(x.permute(0, 3, 1, 2), xdt), "g": up(torch.randn(B, n, n, N, generator=gen), ttnn.bfloat8_b),
         "w": up(torch.randn(K, N, generator=gen) / K ** 0.5),
         "gamma": up(1 + 0.1 * torch.randn(1, K, generator=gen)), "beta": up(0.1 * torch.randn(1, K, generator=gen))}
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    def run_arm(z, cfg, use_pk=False, wg=1):
        for k, v in DEFAULTS.items():
            setattr(TT, k, cfg.get(k, v))
        PK.WG = wg
        try:
            if not use_pk:
                PK.permute_back_pk(d["xcm"], xo, grid)
            r = TT.fused_tail_ln(xo, d["gamma"], d["beta"], d["w"], d["g"], z, ckc, grid, stream16=True, stats=None,
                                 xcm=d["xcm"] if use_pk else None)
            assert r is not None, f"T2 declined ({cfg}, pk={use_pk}): {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
            return r
        finally:
            PK.WG = PK_WG_DEF
            for k, v in DEFAULTS.items():
                setattr(TT, k, v)

    if B == 4:
        ARMS = [
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_ZW": False}, False, 1),
            ("seq_best", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_ZW": False}, False, 4),
            ("seq_best_zw", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_ZW": True}, False, 4),
            ("pk_mb2_blk4", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_lnb", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_lnb_zw", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_ZW": True, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_lnb_zw_in1", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_ZW": True, "T2PK_MB": 2, "T2PK_IN": 1}, True, 1),
        ]
    else:
        ARMS = [
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_ZW": False}, False, 1),
            ("seq_best", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_ZW": False}, False, 4),
            ("seq_best_zw", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_ZW": True}, False, 4),
            ("pk_b1", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_ZW": False, "T2PK_MB": 1, "T2PK_IN": 1}, True, 1),
            ("pk_b1_zw", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_ZW": True, "T2PK_MB": 1, "T2PK_IN": 1}, True, 1),
        ]

    with T.lever_scope(levers):
        ref = None
        for name, cfg, use_pk, wg in ARMS:
            z = up(zh)
            run_arm(z, cfg, use_pk=use_pk, wg=wg)
            ttnn.synchronize_device(dev)
            ht = ttnn.to_torch(z).float()
            ttnn.deallocate(z)
            if ref is None:
                ref = ht
                rec["bit_equal"][name] = True
            else:
                rec["bit_equal"][name] = bool(torch.equal(ref, ht))
                rec[f"max_abs_{name}"] = float((ref - ht).abs().max())

        zt = up(zh)
        res = {name: [] for name, *_ in ARMS}
        with clocksample.during(period=0.5) as clk:
            for r in range(A.rounds):
                order = ARMS if r % 2 == 0 else list(reversed(ARMS))
                for name, cfg, use_pk, wg in order:
                    res[name].append(timed(lambda cfg=cfg, use_pk=use_pk, wg=wg: run_arm(zt, cfg, use_pk=use_pk, wg=wg)))
        med = {name: round(statistics.median(v), 4) for name, v in res.items()}
        rec["ms"] = med
        rec["ms_rounds"] = res
        rec["aiclk"] = clk.summary()
        calls_per_design = 14 * 180 / B
        rec["saved_s_vs_seq_base"] = {k: round((med["seq_base"] - med[k]) * calls_per_design / 1e3, 3) for k in med}
        rec["saved_s_vs_seq_best"] = {k: round((med["seq_best"] - med[k]) * calls_per_design / 1e3, 3) for k in med}
        ttnn.deallocate(zt)
    for t in list(d.values()) + [xo]:
        ttnn.deallocate(t)
    emit(rec)
