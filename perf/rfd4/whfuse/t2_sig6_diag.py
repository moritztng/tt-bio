"""Wormhole 352 b1 + b4 T2/T2PK screen under EXACT WH_NORMAL_LEVERS (trimul_sig6 + trimul_t2_psig ON).

Screens SBW (1/2/4) x T2_PSIG_FIRST (False/True) x T2_LN_BATCH/BLK/FUSED (0/1/2/3) with bit-equality and fp64 parity
at both b1 (plain T2 + permute_back_pk) and b4 (T2PK Mb=2), interleaved across rounds.

usage: TT_VISIBLE_DEVICES=<chip> timeout 260 python perf/rfd4/whfuse/t2_sig6_diag.py --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, permute_back_pk as PK, mm_generic as MG
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config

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

T2_KNOBS = ("T2_SBW", "T2_PSIG_FIRST", "T2_LN_BATCH", "T2_LN_BLK", "T2_LN_FUSED", "T2PK_MB", "T2PK_IN")
T2_DEF = {k: getattr(TT, k) for k in T2_KNOBS}
PK_DEF = PK.WG

for B in (1, 4):
    n = A.n
    gen = torch.Generator().manual_seed(n * 19 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    wh = (torch.randn(K, N, generator=gen) / K ** 0.5).to(torch.bfloat16)
    gamh = (1 + 0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)
    beth = (0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)

    x64 = x.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64) + beth.to(torch.float64)
    ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))

    xdt = ttnn.bfloat16 if B == 1 else ttnn.bfloat8_b
    xcm = up(x.permute(0, 3, 1, 2), xdt)
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    g = up(gh, ttnn.bfloat8_b)
    w = up(wh)
    gamma, beta = up(gamh), up(beth)
    PK.permute_back_pk(xcm, xo, grid)
    ttnn.synchronize_device(dev)

    def run_arm(z, cfg, use_pk=False, wg=None):
        for k, v in T2_DEF.items():
            setattr(TT, k, cfg.get(k, v))
        if wg is not None:
            PK.WG = wg
        try:
            if not use_pk and wg is not None:
                PK.permute_back_pk(xcm, xo, grid)
            r = TT.fused_tail_ln(xo, gamma, beta, w, g, z, ckc, grid, stream16=True, stats=None,
                                 xcm=xcm if use_pk else None)
            assert r is not None, f"T2 declined ({cfg}, pk={use_pk}): {dict(TT.T2PK_WHY)} {dict(TT.REJECTS)}"
            return r
        finally:
            PK.WG = PK_DEF
            for k, v in T2_DEF.items():
                setattr(TT, k, v)

    if B == 1:
        ARMS = [
            ("t2_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0}, False, None),
            ("t2_blk4", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, None),
            ("t2_sbw2_blk4", {"T2_SBW": 2, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, None),
            ("t2_sbw4_blk4", {"T2_SBW": 4, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, None),
            ("t2_pf1_blk4", {"T2_SBW": 1, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, None),
            ("t2_pf2_blk4", {"T2_SBW": 2, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, None),
            ("t2_lnb_s1", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0}, False, None),
            ("t2_lnf1_s1", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 1}, False, None),
            ("t2_lnf2_s1", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 2}, False, None),
            ("t2_lnf3_s1", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3}, False, None),
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0}, False, 1),
            ("seq_blk4_wg4", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0}, False, 4),
            ("seq_lnf1_wg4", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 1}, False, 4),
        ]
    else:
        ARMS = [
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0}, False, 1),
            ("pk_s4_pf1_lnb", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s4_pf0_lnb", {"T2_SBW": 4, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s2_pf0_lnb", {"T2_SBW": 2, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s1_pf0_lnb", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s4_pf1_f3", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s4_pf0_f3", {"T2_SBW": 4, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s2_pf0_f3", {"T2_SBW": 2, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s1_pf0_f3", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
            ("pk_s1_pf1_f3", {"T2_SBW": 1, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2PK_MB": 2, "T2PK_IN": 2}, True, None),
        ]

    with T.lever_scope(WH_NORMAL_LEVERS):
        TT.set_t2(True)
        parity = {}
        ref_t = None
        for name, cfg, use_pk, wg in ARMS:
            z = up(zh)
            run_arm(z, cfg, use_pk=use_pk, wg=wg)
            ttnn.synchronize_device(dev)
            ht = ttnn.to_torch(z).float()
            ttnn.deallocate(z)
            if ref_t is None:
                ref_t = ht
            err64 = (ht.double() - ref64).pow(2).mean().sqrt().item() / ref64.pow(2).mean().sqrt().item()
            parity[name] = {
                "bit_equal": bool(torch.equal(ref_t, ht)),
                "max_abs": round(float((ref_t - ht).abs().max()), 6),
                "rel_rms_fp64": round(err64, 6),
            }

        zt = up(zh)
        res = {name: [] for name, *_ in ARMS}
        for r in range(A.rounds):
            order = ARMS if r % 2 == 0 else list(reversed(ARMS))
            for name, cfg, use_pk, wg in order:
                res[name].append(timed(lambda c=cfg, p=use_pk, w_=wg: run_arm(zt, c, use_pk=p, wg=w_)))
        ttnn.deallocate(zt)
        med = {k: round(statistics.median(v), 4) for k, v in res.items()}
        calls_per_design = 14 * 180 / B
        base_k = ARMS[0][0]
        rec = {
            "kind": f"t2_sig6_b{B}",
            "n": n,
            "batch": B,
            "sigpoly": TT._sigpoly(True),
            "ms": med,
            "ms_rounds": res,
            "saved_s_vs_base": {k: round((med[base_k] - med[k]) * calls_per_design / 1e3, 3) for k in med},
            "parity": parity,
        }
        if B == 1:
            rec["saved_s_vs_seq_base"] = {k: round((med["seq_base"] - med[k]) * calls_per_design / 1e3, 3)
                                          for k in med if k.startswith("seq_")}
        emit(rec)

    for t in (xcm, xo, g, w, gamma, beta):
        ttnn.deallocate(t)
