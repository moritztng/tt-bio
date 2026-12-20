"""Diagnose WH T1 read/write exposure on top of trimul_t1_wpair (T1_WPAIR=2) on bfloat8_b x.

Logs exact _build_t1 defines and CB sizes for every arm (no silent fallback), checks bit-exact parity
on all non-ablation arms, times counterbalanced rounds with AICLK sampled, and records per-RISC T1_PROF
cycle counters on key arms for both tri_in (stats=False) and tri_out (stats=True).
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--rounds", type=int, default=3)
ap.add_argument("--prof", action="store_true")
ap.add_argument("--arms", help="comma-separated arm names to run")
ap.add_argument("--out", required=True)
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import WH_NORMAL_LEVERS, compute_kernel_config
import clocksample

dev = T.get_device()
l1 = T._l1_bank_bytes()
unres = int(ttnn.get_max_worker_l1_unreserved_size())

PROF_K = ("total", "wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar", "gout_wait", "gout_wr",
          "z_resv", "z_issue", "z_bar", "mask", "fin", "tiles", "units")

def prof_arm(call):
    pt = ttnn.from_torch(torch.zeros(512, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                         device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    TT.T1_PROF = pt
    try:
        for _ in range(2):
            out = call()
            ttnn.synchronize_device(dev)
            for t in out:
                ttnn.deallocate(t)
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
        out[nm] = {
            "cores": len(rows),
            "median": {k: int(med[i]) for i, k in enumerate(PROF_K)},
            "max": {k: int(rows[:, i].max()) for i, k in enumerate(PROF_K)},
            "share": {k: round(float(med[i]) / max(1.0, float(med[0])), 4) for i, k in enumerate(PROF_K[1:14], 1)},
        }
    return out

INTEREST = ("WPAIR", "PAIR4", "GOUT_FL", "ZPIPE", "GATH_WR", "LN_FUSED", "NO_GB", "ABL", "ZPRE", "ZIL", "Q_ORDER")
builds = []
orig_build = TT._build_t1
def spy_build(*args, **kwargs):
    res = orig_build(*args, **kwargs)
    cb_bytes = sum(int(c.total_size) for c in res["cbs"])
    defs = lambda k: [d for d in res["kernels"][k].defines if any(t in d[0] for t in INTEREST)]
    info = {
        "x_dtype": str(args[0].dtype),
        "il": args[11], "nb": args[12], "b8": args[13], "split": args[17], "fg": args[19],
        "stats": args[22] is not None, "gm": args[23],
        "no_gb": kwargs.get("no_gb", 0), "xn8": kwargs.get("xn8", False),
        "wpair": kwargs.get("wpair", 0),
        "cb_bytes": cb_bytes, "fits_085": cb_bytes <= 0.85 * l1,
        "rd_def": defs(0), "wr_def": defs(1),
    }
    builds.append(info)
    return res

TT._build_t1 = spy_build

ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)
B, n, C, H = A.batch, A.n, 384, 256

def up(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=layout, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)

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

gen = torch.Generator().manual_seed(n * 13 + B)
xh = torch.randn(B, n, n, C, generator=gen).to(torch.bfloat16)
gamh = (1.3 + 0.3 * torch.randn(C, generator=gen)).clamp(0.5, 2.5).to(torch.bfloat16)
beth = torch.zeros(C, dtype=torch.bfloat16)
g_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
p_in_t = (torch.randn(C, 2 * H, generator=gen) / C ** 0.5).to(torch.bfloat16)
g_out_t = (torch.randn(C, C, generator=gen) / C ** 0.5).to(torch.bfloat16)
mh = torch.ones(B, n, n, dtype=torch.bfloat16)
mh[:, 336:, :] = 0
mh[:, :, 336:] = 0

wp_fld, wg_fld, wgo_fld = TT.t1_host_weights(g_in_t, p_in_t, g_out_t, ln_w=gamh)
w_fld = (up(wp_fld, ttnn.bfloat8_b), up(wg_fld, ttnn.bfloat8_b), up(wgo_fld, ttnn.bfloat8_b))
ln_w, ln_b = up(gamh.view(1, C)), up(beth.view(1, C))
mask = up(mh)
xf = xh.float()
mu_f = xf.mean(dim=-1)
rstd_f = torch.rsqrt(((xf - mu_f.unsqueeze(-1)) ** 2).mean(dim=-1) + 1e-5)
stats_t = up(torch.cat([mu_f.view(B, n, n // 32, 32), rstd_f.view(B, n, n // 32, 32)], dim=-1),
             ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
x_bfp8 = up(xh, ttnn.bfloat8_b)

LEVS = WH_NORMAL_LEVERS | {"trimul_t1_wpair"}
KNOBS = ("T1_WPAIR", "T1_WPAIR_OP", "T1_WPAIR_TRID", "T1_PAIR4", "T1_ZPIPE", "T1_GOUT_FL", "T1_GATH_WR",
         "T1_ZPRE", "T1_ZIL", "T1_Q_ORDER", "T1_ALLOW_PAIR4_L1", "T1_ABL")
DEF = {k: getattr(TT, k) for k in KNOBS}

ALL_ARMS = [
    ("base",            {}),
    ("gwr_p4",          {"T1_GATH_WR": 1, "T1_PAIR4": 1}),
    ("gwr2_p4",         {"T1_GATH_WR": 2, "T1_PAIR4": 1}),
    ("gwr_p4_wtrid",    {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1}),
    ("gwr2_p4_wtrid",   {"T1_GATH_WR": 2, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1}),
    ("gwr_p4_pp4",      {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_GOUT_FL": 4}),
    ("gwr_p4_pp5",      {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_GOUT_FL": 5}),
    ("gwr2_p4_wt_pp5",  {"T1_GATH_WR": 2, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1, "T1_GOUT_FL": 5}),
    ("gwr_p4_zil1",     {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_ZIL": 1}),
    ("gwr_p4_qo2",      {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_Q_ORDER": 2}),
    ("gwr_p4_qo4",      {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_Q_ORDER": 4}),
    ("gwr2_wt_pp5_z1",  {"T1_GATH_WR": 2, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1, "T1_GOUT_FL": 5, "T1_ZIL": 1}),
    ("gwr3_p4",         {"T1_GATH_WR": 3, "T1_PAIR4": 1}),
    ("gwr3_p4_wt_pp5",  {"T1_GATH_WR": 3, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1, "T1_GOUT_FL": 5}),
    ("gwr_p4_wop",      {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_WPAIR_TRID": 1, "T1_WPAIR_OP": 1}),
    ("gwr_p4_abl_wr",   {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_ABL": 64}),
    ("gwr_p4_abl_zrd",  {"T1_GATH_WR": 1, "T1_PAIR4": 1, "T1_ABL": 16}),
]
if A.arms:
    keep = set(A.arms.split(","))
    ARMS = [a for a in ALL_ARMS if a[0] in keep]
else:
    ARMS = ALL_ARMS
PROF_ARMS = {"base", "gout_trid", "zpipe1", "combo_rw", "abl_zrd", "abl_wr", "abl_noexp"}

out_p = Path(A.out)
out_p.parent.mkdir(parents=True, exist_ok=True)
with open(out_p, "w") as fout:
    hdr = {"l1_bank_bytes": l1, "l1_gate_085": int(0.85 * l1), "max_unreserved": unres,
           "arch": T.arch_name(), "grid": list(grid), "x": "bfp8", "batch": B, "n": n}
    fout.write(json.dumps(hdr) + "\n")
    print(json.dumps(hdr), flush=True)
    for use_stats in (False, True):
        st = stats_t if use_stats else None
        with T.lever_scope(LEVS):
            TT.set_t1(True)
            def make_call(cfg):
                def run():
                    for k, v in DEF.items():
                        setattr(TT, k, cfg.get(k, v))
                    TT.T1_WPAIR = 2
                    try:
                        out = TT.fused_in_ln(
                            x_bfp8, ln_w, ln_b, *w_fld, ckc_lo, grid, mask=mask,
                            b8=True, g8=True, fg=True, sp=True, stats=st,
                            mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True)
                        assert out is not None, f"T1 declined ({cfg}): {TT.REJECTS}"
                        return out
                    finally:
                        for k, v in DEF.items():
                            setattr(TT, k, v)
                return run

            ref = None
            parity = {}
            arm_builds = {}
            ok_arms = []
            for nm, cfg in ARMS:
                builds.clear()
                TT._CACHE.clear()
                try:
                    out = make_call(cfg)()
                    ttnn.synchronize_device(dev)
                    ht = [ttnn.to_torch(t) for t in out]
                    for t in out:
                        ttnn.deallocate(t)
                    arm_builds[nm] = list(builds)
                    if not nm.startswith("abl_"):
                        if ref is None:
                            ref = ht
                        parity[nm] = all(torch.equal(a, b) for a, b in zip(ref, ht))
                    ok_arms.append((nm, cfg))
                except Exception as exc:
                    parity[nm] = f"ERR: {exc}"
            ms = {nm: [] for nm, _ in ok_arms}
            clks = []
            for r in range(A.rounds):
                order = ok_arms if r % 2 == 0 else list(reversed(ok_arms))
                for nm, cfg in order:
                    ms[nm].append(timed_t1(make_call(cfg)))
                    rd = clocksample.spot()
                    if rd and rd[0][0] is not None:
                        clks.append(rd[0][0])
            med = {nm: round(statistics.median(v), 4) for nm, v in ms.items()}
            srt = sorted(clks)
            cpd = 7 * 180 / B
            prof = {}
            if A.prof:
                for nm, cfg in ok_arms:
                    if nm in PROF_ARMS:
                        try:
                            prof[nm] = prof_arm(make_call(cfg))
                        except Exception as exc:
                            prof[nm] = {"error": str(exc)[:250]}
            rec = {
                "stats": use_stats, "leg": "tri_out" if use_stats else "tri_in",
                "ms": med, "ms_rounds": ms,
                "saved_s_per_design": {k: round((med["base"] - med[k]) * cpd / 1e3, 3) for k in med},
                "parity": parity,
                "aiclk": {"min": srt[0], "median": srt[len(srt)//2], "max": srt[-1], "n": len(srt)} if srt else {},
                "builds": arm_builds,
                "prof": prof,
            }
            line = json.dumps(rec)
            print(line, flush=True)
            fout.write(line + "\n")
            fout.flush()
