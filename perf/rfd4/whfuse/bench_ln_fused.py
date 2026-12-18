"""Screen T2_LN_FUSED (T2 + T2PK at 352 b4 & b1) and T1_LN_FUSED + T1_LN_BATCH=2 (tri_in & tri_out at 352 b4 & b1).

Reports median warm ms, s/design saved vs main default, bit_equal/max_abs vs stock, rel_rms vs float64, and AICLK.
usage: TT_VISIBLE_DEVICES=<chip> timeout 600 python perf/rfd4/whfuse/bench_ln_fused.py --n 352 --out f.jsonl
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
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
grid = tuple(T.COMPUTE_GRID_MAIN)


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        with open(A.out, "a") as f:
            f.write(line + "\n")


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


def timed_t2(f):
    f(); ttnn.synchronize_device(dev)
    ms = []
    for _ in range(A.reps):
        t0 = time.perf_counter()
        f(); ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
    return round(statistics.median(ms), 4)


def timed_t1(f):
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


emit({"start": True, "n": A.n, "grid": grid, "arch": T.arch_name(), "ckc": [str(c) for c in ckc]})

# ---------- Part 1: T2 + T2PK (352 b4 and b1) ----------
K, N = 256, 384
T2_LEVERS = frozenset({"pair_bf16z", "pair_tail", "pair_batch", "trimul_t2_psig", "trimul_tail_hifi2", "trimul_t2pk"})
T2_KNOBS = ("T2_SBW", "T2_PSIG_FIRST", "T2_LN_BATCH", "T2_LN_BLK", "T2_LN_FUSED", "T2_ZW", "T2PK_MB", "T2PK_IN")
T2_DEF = {k: getattr(TT, k) for k in T2_KNOBS}
PK_WG_DEF = PK.WG

for B in (4, 1):
    n = A.n
    gen = torch.Generator().manual_seed(n * 7 + B)
    x = (torch.randn(B, n, n, K, generator=gen) * 2 + torch.randn(B, n, n, 1, generator=gen)).to(torch.bfloat16)
    zh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    gh = torch.randn(B, n, n, N, generator=gen).to(torch.bfloat16)
    wh = (torch.randn(K, N, generator=gen) / K ** 0.5).to(torch.bfloat16)
    gamh = (1 + 0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)
    beth = (0.1 * torch.randn(1, K, generator=gen)).to(torch.bfloat16)
    # fp64 reference
    x64 = x.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64) + beth.to(torch.float64)
    ref64 = zh.to(torch.float64) + (xn64 @ wh.to(torch.float64)) * torch.sigmoid(gh.to(torch.float64))

    xdt = ttnn.bfloat16 if B == 1 else ttnn.bfloat8_b
    d = {"xcm": up(x.permute(0, 3, 1, 2), xdt), "g": up(gh, ttnn.bfloat8_b), "w": up(wh),
         "gamma": up(gamh), "beta": up(beth)}
    xo = ttnn.allocate_tensor_on_device(ttnn.Shape([B, n, n, K]), xdt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)

    def run_t2(z, cfg, use_pk=False, wg=1):
        for k, v in T2_DEF.items():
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
            for k, v in T2_DEF.items():
                setattr(TT, k, v)

    if B == 4:
        ARMS = [
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2_ZW": False}, False, 1),
            ("seq_best", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2_ZW": False}, False, 4),
            ("seq_f1", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 1, "T2_ZW": False}, False, 4),
            ("seq_f2", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 2, "T2_ZW": False}, False, 4),
            ("seq_f3", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2_ZW": False}, False, 4),
            ("pk_mb2_lnb", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_f1", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 1, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_f2", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 2, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
            ("pk_mb2_f3", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 3, "T2_ZW": False, "T2PK_MB": 2, "T2PK_IN": 2}, True, 1),
        ]
    else:
        ARMS = [
            ("seq_base", {"T2_SBW": 1, "T2_PSIG_FIRST": False, "T2_LN_BATCH": False, "T2_LN_BLK": 1, "T2_LN_FUSED": 0, "T2_ZW": False}, False, 1),
            ("seq_best", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": False, "T2_LN_BLK": 4, "T2_LN_FUSED": 0, "T2_ZW": False}, False, 4),
            ("seq_f1", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 1, "T2_ZW": False}, False, 4),
            ("seq_f2", {"T2_SBW": 4, "T2_PSIG_FIRST": True, "T2_LN_BATCH": True, "T2_LN_BLK": 1, "T2_LN_FUSED": 2, "T2_ZW": False}, False, 4),
        ]

    rec = {"kind": "t2", "n": n, "batch": B, "parity": {}, "ms": {}}
    with T.lever_scope(T2_LEVERS):
        TT.set_t2(True)
        ref = None
        for name, cfg, use_pk, wg in ARMS:
            z = up(zh)
            run_t2(z, cfg, use_pk=use_pk, wg=wg)
            ttnn.synchronize_device(dev)
            ht = ttnn.to_torch(z)
            ttnn.deallocate(z)
            if ref is None:
                ref = ht
            diff = (ref.float() - ht.float()).abs()
            mx = float(diff.max())
            p = {
                "bit_equal": bool(torch.equal(ref, ht)),
                "max_abs": round(mx, 6),
                "rel_rms_fp64": rel_rms(ht, ref64),
            }
            if mx > 0.1:
                idx = int(diff.argmax())
                coords = list(torch.unravel_index(torch.tensor(idx), diff.shape))
                coords = [int(c) for c in coords]
                p["worst"] = {"coords": coords, "ref": float(ref[tuple(coords)]), "ht": float(ht[tuple(coords)]),
                              "gt_0p1": int((diff > 0.1).sum())}
            rec["parity"][name] = p
        z = up(zh)
        ms = {name: [] for name, *_ in ARMS}
        with clocksample.during(period=0.2) as clk:
            for r in range(A.rounds):
                order = ARMS if r % 2 == 0 else list(reversed(ARMS))
                for name, cfg, use_pk, wg in order:
                    ms[name].append(timed_t2(lambda c=cfg, p=use_pk, w=wg: run_t2(z, c, use_pk=p, wg=w)))
        ttnn.deallocate(z)
        med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
        rec["ms"] = med
        rec["ms_rounds"] = ms
        rec["aiclk"] = clk.summary()
        cpd = 14 * 180 / B
        rec["saved_s_per_design"] = {k: round((med["seq_base"] - med[k]) * cpd / 1e3, 3) for k in med}
    for t in list(d.values()) + [xo]:
        ttnn.deallocate(t)
    emit(rec)

# ---------- Part 2: T1 (352 b4 tri_in & tri_out, and 352 b1 tri_in) ----------
C, H = 384, 256
T1_LEVERS = frozenset({"pair_bf16z", "pair_batch", "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near",
                       "trimul_t1g8", "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6"})
T1_KNOBS = ("T1_LN_BLK", "T1_PSIG_NOSTALL", "T1_LN_BATCH", "T1_LN_FUSED", "T1_RR", "T1_H_OUTER", "T1_GATH_WR")
T1_DEF = {k: getattr(TT, k) for k in T1_KNOBS}

for B, stats_list in ((4, (False, True)), (1, (False,))):
    n = A.n
    gen = torch.Generator().manual_seed(n * 13 + B)
    xh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
    gamh = (1 + 0.1 * torch.randn(1, C, generator=gen)).to(torch.bfloat16)
    beth = (0.1 * torch.randn(1, C, generator=gen)).to(torch.bfloat16)
    wph = (torch.randn(2 * H, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
    wgh = (torch.randn(2 * H, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
    wgoh = (torch.randn(C, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
    mh = torch.ones(B, n, n, dtype=torch.bfloat16)
    mh[:, 336:, :] = 0
    mh[:, :, 336:] = 0

    # fp64 reference
    x64 = xh.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64) + beth.to(torch.float64)
    g64 = xn64 @ wgoh.to(torch.float64)
    ab64 = (xn64 @ wph.T.to(torch.float64)) * torch.sigmoid(xn64 @ wgh.T.to(torch.float64))
    a64 = (ab64[..., :H] * mh.unsqueeze(-1).to(torch.float64)).permute(0, 3, 1, 2).contiguous()
    b64 = ab64[..., H:].permute(0, 3, 1, 2).contiguous()

    x = up(xh)
    ln_w, ln_b = up(gamh), up(beth)
    wpT, wgT, wgo = up(wph, ttnn.bfloat8_b), up(wgh, ttnn.bfloat8_b), up(wgoh, ttnn.bfloat8_b)
    mask = up(mh)
    # Exact row stats of xh (in float32) for stats=True
    xf = xh.float()
    mu_f = xf.mean(dim=-1)
    rstd_f = torch.rsqrt(((xf - mu_f.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
    stats_t = up(torch.cat([mu_f.view(B, n, n // 32, 32), rstd_f.view(B, n, n // 32, 32)], dim=-1),
                 ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)

    for use_stats in stats_list:
        st = stats_t if use_stats else None
        if not use_stats:
            ARMS = [
                ("base", {"T1_LN_BLK": 1, "T1_PSIG_NOSTALL": False, "T1_LN_BATCH": False, "T1_LN_FUSED": 0, "T1_RR": False, "T1_H_OUTER": False}),
                ("ln4_ns", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 0, "T1_RR": False, "T1_H_OUTER": False}),
                ("f1_stats", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 1, "T1_RR": False, "T1_H_OUTER": False}),
                ("f2_p4", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 2, "T1_RR": False, "T1_H_OUTER": False}),
                ("f3_both", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 3, "T1_RR": False, "T1_H_OUTER": False}),
                ("f1_rr_ho", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 1, "T1_RR": True, "T1_H_OUTER": True}),
            ]
        else:
            ARMS = [
                ("base", {"T1_LN_BLK": 1, "T1_PSIG_NOSTALL": False, "T1_LN_BATCH": False, "T1_LN_FUSED": 0, "T1_RR": False, "T1_H_OUTER": False}),
                ("ln4_ns", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 0, "T1_RR": False, "T1_H_OUTER": False}),
                ("f2_st", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 2, "T1_RR": False, "T1_H_OUTER": False}),
                ("f2_st_rr", {"T1_LN_BLK": 4, "T1_PSIG_NOSTALL": True, "T1_LN_BATCH": False, "T1_LN_FUSED": 2, "T1_RR": True, "T1_H_OUTER": True}),
            ]

        rec = {"kind": "t1", "n": n, "batch": B, "stats": use_stats, "parity": {}, "ms": {}}
        with T.lever_scope(T1_LEVERS):
            TT.set_t1(True)
            TT.T1_C256 = 1

            def make_call(cfg):
                def run():
                    for k, v in T1_DEF.items():
                        setattr(TT, k, cfg.get(k, v))
                    try:
                        out = TT.fused_in_ln(x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=mask,
                                             b8=True, g8=True, fg=True, sp=True, stats=st, mask01=True, b8_near=True)
                        assert out is not None, f"T1 declined ({cfg}): {TT.REJECTS}"
                        return out
                    finally:
                        for k, v in T1_DEF.items():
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
                rec["parity"][name] = {
                    "bit_equal": all(torch.equal(a, b) for a, b in zip(ref, ht)),
                    "max_abs": [round(float((a.float() - b.float()).abs().max()), 6) for a, b in zip(ref, ht)],
                    "rel_rms_fp64": [rel_rms(ht[0], a64), rel_rms(ht[1], b64), rel_rms(ht[2], g64)],
                }

            ms = {name: [] for name, _ in ARMS}
            with clocksample.during(period=0.5) as clk:
                for r in range(A.rounds):
                    order = ARMS if r % 2 == 0 else list(reversed(ARMS))
                    for name, cfg in order:
                        ms[name].append(timed_t1(make_call(cfg)))
            med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
            rec["ms"] = med
            rec["ms_rounds"] = ms
            rec["aiclk"] = clk.summary()
            cpd = 7 * 180 / B
            rec["saved_s_per_design"] = {k: round((med["base"] - med[k]) * cpd / 1e3, 3) for k in med}
        emit(rec)

    for t in (x, ln_w, ln_b, wpT, wgT, wgo, mask, stats_t):
        ttnn.deallocate(t)
