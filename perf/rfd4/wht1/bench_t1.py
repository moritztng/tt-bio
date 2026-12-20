"""Screen T1 compute & LN levers on Wormhole (exact WH_NORMAL_LEVERS HiFi2 baseline).

Tests 352 b4 and 352 b1, both tri_in (stats=False) and tri_out (stats=True):
  --stage compute   : trimul_t1_lofi, t1_ln_nogb, T1_XN8, T1_LN_BATCH, T1_PSIG_NOSTALL
  --stage dataflow  : WFL, Q_ORDER, ZIL, ZPRE, FGD, NB, GATH_WR, B8_IL16, plus ABL stage breakdown on the winner.

Usage:
  TT_VISIBLE_DEVICES=<chip> timeout 300 python perf/rfd4/wht1/bench_t1.py --stage compute --out f.jsonl
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batches", default="4,1")
ap.add_argument("--stage", choices=("compute", "dataflow"), default="compute")
ap.add_argument("--leg", choices=("both", "in", "out"), default="both",
                help="in = tri_in (computes its own LN stats), out = tri_out (mean/rstd forwarded)")
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--base-cfg", default="{}", help="JSON overrides for dataflow/abl base arm")
ap.add_argument("--arms", help="comma-separated arm names or name prefixes to keep (default: all of the stage)")
ap.add_argument("--prof", action="store_true",
                help="after timing, run each arm once more with T1_PROF on and record per-RISC stage cycles")
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_h2 = (ttnn.MathFidelity.HiFi2,) + ckc_base[1:]
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)


def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def emit(rec):
    line = json.dumps(rec)
    print(line, flush=True)
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        with open(A.out, "a") as f:
            f.write(line + "\n")


PROF_K = ("total", "wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar", "gout_wait", "gout_wr",
          "z_resv", "z_issue", "z_bar", "mask", "fin", "tiles", "units")


def prof_arm(call):
    """One warm call with the T1PROF counters on (gather.hpp): per RISC (reader, writer) the median and max over the
    active cores of each counter, wall-clock cycles, plus each stage's share of the median core's total."""
    pt = ttnn.from_torch(torch.zeros(512, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                         device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    TT.T1_PROF = pt
    try:
        for _ in range(2):   # the first call compiles the counted program
            for t in call():
                ttnn.deallocate(t)
            ttnn.synchronize_device(dev)
        h = ttnn.to_torch(pt).to(torch.int64) & 0xFFFFFFFF
    finally:
        TT.T1_PROF = None
        ttnn.deallocate(pt)
    out = {}
    for risc, nm in ((0, "reader"), (1, "writer")):
        rows = h[risc::2]
        rows = rows[rows[:, 0] > 0]
        if not len(rows):
            continue
        med = rows.median(dim=0).values
        out[nm] = {"cores": len(rows),
                   "median": {k: int(med[i]) for i, k in enumerate(PROF_K)},
                   "max": {k: int(rows[:, i].max()) for i, k in enumerate(PROF_K)},
                   "share": {k: round(float(med[i]) / float(med[0]), 4) for i, k in enumerate(PROF_K[1:14], 1)}}
    return out


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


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


C, H = 384, 256
T1_LEVERS = frozenset({
    "pair_bf16z", "pair_batch", "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near",
    "trimul_t1g8", "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6",
    "trimul_ln_fused", "trimul_gin_hifi2",
})
KNOBS = (
    "T1_LN_BLK", "T1_PSIG_NOSTALL", "T1_LN_BATCH", "T1_LN_FUSED", "T1_LN_HIFI4", "T1_LN_NO_GB",
    "T1_XN8", "T1_RR", "T1_H_OUTER", "T1_GATH_WR", "T1_WFL", "T1_Q_ORDER", "T1_ZIL", "T1_ZPRE",
    "T1_FGD", "T1_NB", "T1_ROWS", "T1_B8_IL16", "T1_ABL", "T1_WPAIR",
)
DEF = {k: getattr(TT, k) for k in KNOBS}

emit({"start": True, "stage": A.stage, "n": A.n, "grid": grid, "arch": T.arch_name(),
      "ckc_h2": [str(c) for c in ckc_h2], "ckc_lo": [str(c) for c in ckc_lo]})

batches = [int(b) for b in A.batches.split(",") if b]
for B in batches:
    n = A.n
    gen = torch.Generator().manual_seed(n * 13 + B)
    xh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
    # RFD4 checkpoint: gamma in ~0.84..2.21, zero bias
    gamh = (1.3 + 0.3 * torch.randn(C, generator=gen)).clamp(0.5, 2.5).to(torch.bfloat16)
    beth = torch.zeros(C, dtype=torch.bfloat16)
    # Match TriangleMultiplication shapes: g_in_t / p_in_t [K, 2*H], g_out_t [K, C]
    g_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
    p_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
    g_out_t = (torch.randn(C, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
    mh = torch.ones(B, n, n, dtype=torch.bfloat16)
    mh[:, 336:, :] = 0
    mh[:, :, 336:] = 0

    # Exact fp64 reference
    x64 = xh.to(torch.float64)
    mu64 = x64.mean(dim=-1, keepdim=True)
    var64 = ((x64 - mu64) ** 2).mean(dim=-1, keepdim=True)
    xn64 = (x64 - mu64) * torch.rsqrt(var64 + 1e-5) * gamh.to(torch.float64).view(1, 1, 1, C)
    g64 = xn64 @ g_out_t.to(torch.float64)
    ab64 = (xn64 @ p_in_t.to(torch.float64)) * torch.sigmoid(xn64 @ g_in_t.to(torch.float64))
    a64 = (ab64[..., :H] * mh.unsqueeze(-1).to(torch.float64)).permute(0, 3, 1, 2).contiguous()
    b64 = ab64[..., H:].permute(0, 3, 1, 2).contiguous()

    # Stock vs gamma-folded host weights
    wp_raw, wg_raw, wgo_raw = TT.t1_host_weights(g_in_t, p_in_t, g_out_t)
    wp_fld, wg_fld, wgo_fld = TT.t1_host_weights(g_in_t, p_in_t, g_out_t, ln_w=gamh)

    x = up(xh)
    ln_w, ln_b = up(gamh.view(1, C)), up(beth.view(1, C))
    w_raw = (up(wp_raw, ttnn.bfloat8_b), up(wg_raw, ttnn.bfloat8_b), up(wgo_raw, ttnn.bfloat8_b))
    w_fld = (up(wp_fld, ttnn.bfloat8_b), up(wg_fld, ttnn.bfloat8_b), up(wgo_fld, ttnn.bfloat8_b))
    mask = up(mh)

    xf = xh.float()
    mu_f = xf.mean(dim=-1)
    rstd_f = torch.rsqrt(((xf - mu_f.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
    stats_t = up(torch.cat([mu_f.view(B, n, n // 32, 32), rstd_f.view(B, n, n // 32, 32)], dim=-1),
                 ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)

    legs = {"both": (False, True), "in": (False,), "out": (True,)}[A.leg]
    for use_stats in legs:
        st = stats_t if use_stats else None
        if A.stage == "compute":
            if not use_stats:
                ARMS = [
                    ("base_h2",            {"lofi": False}),
                    ("lofi",               {"lofi": True}),
                    ("nogb",               {"lofi": False, "no_gb": 1}),
                    ("lofi_nogb",          {"lofi": True,  "no_gb": 1}),
                    ("lofi_nogb_ns",       {"lofi": True,  "no_gb": 1, "T1_PSIG_NOSTALL": True}),
                    ("lofi_nogb_xn8",      {"lofi": True,  "no_gb": 1, "xn8": True}),
                ]
                if B == 1:   # batched LN only fits inside L1 at b1 (b4 352 declines on t1:l1)
                    ARMS += [
                        ("lofi_nogb_xn8_mb2", {"lofi": True, "no_gb": 1, "xn8": True, "T1_LN_BATCH": 2}),
                        ("lofi_nogb_xn8_mb4", {"lofi": True, "no_gb": 1, "xn8": True, "T1_LN_BATCH": 4}),
                    ]
            else:
                ARMS = [
                    ("base_h2",            {"lofi": False}),
                    ("lofi",               {"lofi": True}),
                    ("nogb",               {"lofi": False, "no_gb": 1}),
                    ("lofi_nogb",          {"lofi": True,  "no_gb": 1}),
                    ("lofi_nogb_ns",       {"lofi": True,  "no_gb": 1, "T1_PSIG_NOSTALL": True}),
                    ("lofi_nogb_xn8",      {"lofi": True,  "no_gb": 1, "xn8": True}),
                    ("lofi_nogb_xn8_mb2",  {"lofi": True,  "no_gb": 1, "xn8": True, "T1_LN_BATCH": 2}),
                ]
        else:
            bc = json.loads(A.base_cfg)
            ARMS = [
                ("base",       dict(bc)),
                ("wfl1",       {**bc, "T1_WFL": 1}),
                ("qo1",        {**bc, "T1_Q_ORDER": 1}),
                ("qo2",        {**bc, "T1_Q_ORDER": 2}),
                ("qo4",        {**bc, "T1_Q_ORDER": 4}),
                ("gwr",        {**bc, "T1_GATH_WR": True}),
                ("zil1",       {**bc, "T1_ZIL": 1}),
                ("zpre1_zil1", {**bc, "T1_ZPRE": 1, "T1_ZIL": 1}),
                ("fgd4",       {**bc, "T1_FGD": 4}),
                ("nb4",        {**bc, "T1_NB": 4}),
                ("nb16",       {**bc, "T1_NB": 16}),
                ("ho",         {**bc, "T1_H_OUTER": True}),
                ("il16",       {**bc, "T1_ROWS": 16, "T1_B8_IL16": 1}),
                ("abl_ln",     {**bc, "T1_ABL": 1}),
                ("abl_gout",   {**bc, "T1_ABL": 2}),
                ("abl_abmm",   {**bc, "T1_ABL": 4}),
                ("abl_zrd",    {**bc, "T1_ABL": 16}),
                ("abl_gath",   {**bc, "T1_ABL": 32}),
                ("abl_wr",     {**bc, "T1_ABL": 64}),
                ("abl_alldm",  {**bc, "T1_ABL": 112}),
                ("abl_allcmp", {**bc, "T1_ABL": 15}),
                # write-pattern probes (gather.hpp, wrong bytes, timing only): a / b as one 512 B write a tile a
                # face pair, or one whole 1088 B tile a face pair, instead of two 128 B writes an item
                ("abl_wpair",       {**bc, "T1_ABL": 16384}),
                ("abl_wtile",       {**bc, "T1_ABL": 32768}),
                ("abl_wpair_noexp", {**bc, "T1_WPAIR": 1, "T1_ABL": 65536}),
                ("abl_wquad",       {**bc, "T1_ABL": 131072}),
                # real, bit-exact pair-combined mantissa hold (gather.hpp T1_WPAIR)
                ("wpair1",          {**bc, "T1_WPAIR": 1}),
                ("wpair2",          {**bc, "T1_WPAIR": 2}),
            ]

        if A.arms:
            keep = tuple(a for a in A.arms.split(",") if a)
            ARMS = [(nm, cfg) for nm, cfg in ARMS if nm.startswith(keep)]
            assert ARMS, f"--arms {A.arms} selected no arm of stage {A.stage}"
        rec = {"kind": "t1", "stage": A.stage, "n": n, "batch": B, "stats": use_stats, "parity": {}, "ms": {}}
        with T.lever_scope(T1_LEVERS):
            TT.set_t1(True)
            TT.T1_C256 = 1

            def make_call(cfg):
                def run():
                    for k, v in DEF.items():
                        setattr(TT, k, cfg.get(k, v))
                    try:
                        no_gb = int(cfg.get("no_gb", 0))
                        xn8 = bool(cfg.get("xn8", False))
                        ckc = ckc_lo if cfg.get("lofi", False) else ckc_h2
                        wpT, wgT, wgo = w_fld if no_gb else w_raw
                        out = TT.fused_in_ln(
                            x, ln_w, ln_b, wpT, wgT, wgo, ckc, grid, mask=mask,
                            b8=True, g8=True, fg=True, sp=True, stats=st,
                            mask01=True, b8_near=True, no_gb=no_gb, xn8=xn8)
                        assert out is not None, f"T1 declined ({cfg}): {TT.REJECTS}"
                        return out
                    finally:
                        for k, v in DEF.items():
                            setattr(TT, k, v)
                return run

            ref = None
            ok_arms = []
            for name, cfg in ARMS:
                try:
                    out = make_call(cfg)()
                    ttnn.synchronize_device(dev)
                    ht = [ttnn.to_torch(t) for t in out]
                    for t in out:
                        ttnn.deallocate(t)
                    if not name.startswith("abl_"):
                        if ref is None:
                            ref = ht
                        rec["parity"][name] = {
                            "bit_equal": all(torch.equal(a, b) for a, b in zip(ref, ht)),
                            "max_abs": [round(float((a.float() - b.float()).abs().max()), 6) for a, b in zip(ref, ht)],
                            "rel_rms_fp64": [rel_rms(ht[0], a64), rel_rms(ht[1], b64), rel_rms(ht[2], g64)],
                        }
                    ok_arms.append((name, cfg))
                except Exception as exc:
                    rec["parity"][name] = {"error": str(exc)[:200]}

            ms = {name: [] for name, _ in ok_arms}
            clks = []
            for r in range(A.rounds):
                order = ok_arms if r % 2 == 0 else list(reversed(ok_arms))
                for name, cfg in order:
                    ms[name].append(timed_t1(make_call(cfg)))
                    rd = clocksample.spot()      # between arms, so the GIL is ours (see clocksample.spot)
                    if rd and rd[0][0] is not None:
                        clks.append(rd[0][0])
            med = {name: round(statistics.median(v), 4) for name, v in ms.items()}
            rec["ms"] = med
            rec["ms_rounds"] = ms
            srt = sorted(clks)
            rec["aiclk"] = ({"min": srt[0], "median": srt[len(srt) // 2], "max": srt[-1], "n": len(srt)}
                            if srt else {})
            rec["clock_artifact"] = bool(srt) and clocksample.is_clock_artifact(srt[len(srt) // 2])
            base_k = ok_arms[0][0]
            cpd = 7 * 180 / B
            rec["saved_s_per_design"] = {k: round((med[base_k] - med[k]) * cpd / 1e3, 3) for k in med}
            if A.prof:
                rec["prof"] = {}
                for name, cfg in ok_arms:
                    try:
                        rec["prof"][name] = prof_arm(make_call(cfg))
                    except Exception as exc:
                        rec["prof"][name] = {"error": str(exc)[:300]}
            rec["total_s_per_design"] = {k: round(med[k] * cpd / 1e3, 3) for k in med}
        emit(rec)

    for t in (x, ln_w, ln_b, *w_raw, *w_fld, mask, stats_t):
        ttnn.deallocate(t)
