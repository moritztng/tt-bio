"""Stage-by-stage T1_PROF + T1_ABL diagnostic for T1OR (`trimul_t1_or`) vs tri_out and tri_in.

Usage:
  TT_VISIBLE_DEVICES=<chip> timeout 300 python perf/rfd4/wh_t1_or/prof_t1_or.py --out prof.json
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=352)
ap.add_argument("--batch", type=int, default=4)
ap.add_argument("--reps", type=int, default=8)
ap.add_argument("--out")
A = ap.parse_args()

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import outer_residual as OR, tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

dev = T.get_device()
ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
grid = tuple(T.COMPUTE_GRID_MAIN)
B, S, C, H = A.batch, A.n, 384, 256
EPS = 1e-5
PROF_K = ("total", "wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar", "gout_wait", "gout_wr",
          "z_resv", "z_issue", "z_bar", "mask", "fin", "tiles", "units")
INTEREST = ("WPAIR", "PAIR4", "GOUT_FL", "ZPIPE", "GATH_WR", "LN_FUSED", "LN_BATCH", "NO_GB", "ABL", "ZPRE", "ZIL", "T1OR", "RB", "Q_ORDER")

builds = {}
cur_tag = None
orig_build = TT._build_t1


def spy_build(*args, **kwargs):
    res = orig_build(*args, **kwargs)
    cb_bytes = sum(int(c.total_size) for c in res["cbs"])
    defs = lambda k: [d for d in res["kernels"][k].defines if any(t in d[0] for t in INTEREST)]
    if cur_tag is not None:
        builds[cur_tag] = {
            "il": args[11], "nb": args[12], "b8": args[13], "split": args[17], "fg": args[19],
            "stats": args[22] is not None, "gm": args[23],
            "no_gb": kwargs.get("no_gb", 0), "xn8": kwargs.get("xn8", False),
            "wpair": kwargs.get("wpair", 0), "pair4": kwargs.get("pair4", None),
            "t1_or": kwargs.get("outer_res", None) is not None,
            "cb_bytes": cb_bytes,
            "rd_def": defs(0), "wr_def": defs(1), "cp_def": defs(2),
        }
    return res


TT._build_t1 = spy_build


def up(t, dtype=ttnn.bfloat16):
    return ttnn.from_torch(t.contiguous(), dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def timed(fn, reps=A.reps):
    outs = fn()
    ttnn.synchronize_device(dev)
    for t in outs:
        ttnn.deallocate(t)
    ms = []
    for _ in range(reps):
        t0 = time.perf_counter()
        outs = fn()
        ttnn.synchronize_device(dev)
        ms.append((time.perf_counter() - t0) * 1e3)
        for t in outs:
            ttnn.deallocate(t)
    return round(statistics.median(ms), 4), [round(x, 4) for x in ms]


def prof_arm(fn):
    pt = ttnn.from_torch(torch.zeros(512, 16, dtype=torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
                         device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    TT.T1_PROF = pt
    try:
        for _ in range(2):
            out = fn()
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
        }
    return out


def main():
    global cur_tag
    gen = torch.Generator().manual_seed(1234)
    g_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    p_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    g_out = (torch.randn(C, C, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    gamma = (1.0 + 0.25 * torch.randn(C, generator=gen)).to(torch.bfloat16)
    ln_b = torch.zeros(C, dtype=torch.bfloat16)
    wpT, wgT, wgo = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)
    d_wp, d_wg, d_wgo = up(wpT, ttnn.bfloat8_b), up(wgT, ttnn.bfloat8_b), up(wgo, ttnn.bfloat8_b)
    d_lnw, d_lnb = up(gamma.view(1, 1, 1, C)), up(ln_b.view(1, 1, 1, C))
    valid = torch.ones(B, S, S, dtype=torch.bfloat16)
    d_mask = up(valid)
    z_t = (0.5 * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
    pi_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
    pj_t = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
    d_z, d_pi, d_pj = up(z_t, ttnn.bfloat8_b), up(pi_t), up(pj_t)

    levers = frozenset({
        "pair_bf16z", "pair_bfp8z", "pair_batch", "trimul_t1", "trimul_t1w8",
        "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8", "trimul_t1_fgate",
        "trimul_t1_fgmask", "trimul_t1_psig", "trimul_sig6", "trimul_ln_fused",
        "trimul_t1_lofi", "t1_ln_nogb", "trimul_t1_xn8", "trimul_t1_wpair",
        "trimul_t1_gwrp4", "trimul_t1split", "trimul_t1_stats",
    })
    res = {}
    with T.levers(levers):
        def run_or():
            zo, _, st = OR.outer_residual(d_z, d_pi, d_pj, stats_eps=EPS)
            return [zo, st]

        zo0, _, st0 = OR.outer_residual(d_z, d_pi, d_pj, stats_eps=EPS)
        ttnn.synchronize_device(dev)

        def run_tri_out():
            return TT.fused_in_ln(
                zo0, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid,
                mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True, stats=st0,
                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
            )

        def run_tri_in():
            return TT.fused_in_ln(
                zo0, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid,
                mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True, stats=None,
                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
            )

        def run_t1or():
            return TT.fused_in_ln_or(
                d_z, d_lnw, d_lnb, d_wp, d_wg, d_wgo, ckc_lo, grid, d_pi, d_pj,
                mask=d_mask, eps=EPS, b8=True, g8=True, fg=True, sp=True,
                mask01=True, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
            )

        spot_b = clocksample.spot()
        arms = [
            ("outer_res", run_or, 0, False),
            ("tri_out", run_tri_out, 0, True),
            ("tri_out_abl64", run_tri_out, 64, False),
            ("tri_in", run_tri_in, 0, True),
            ("tri_in_abl64", run_tri_in, 64, False),
            ("t1or", run_t1or, 0, True),
            ("t1or_abl64", run_t1or, 64, False),
            ("t1or_abl16", run_t1or, 16, False),
            ("t1or_abl2", run_t1or, 2, False),
            ("t1or_abl4", run_t1or, 4, False),
        ]
        for tag, fn, abl, do_prof in arms:
            cur_tag = tag
            old_abl = TT.T1_ABL
            TT.T1_ABL = abl
            try:
                med, all_ms = timed(fn)
                prof = prof_arm(fn) if do_prof else None
            finally:
                TT.T1_ABL = old_abl
            res[tag] = {"ms": med, "all_ms": all_ms, "prof": prof, "build": builds.get(tag)}
            print(f"{tag:16s} {med:7.4f} ms", flush=True)
        spot_a = clocksample.spot()
        ttnn.deallocate(zo0); ttnn.deallocate(st0)

    out = {"shape": [B, S, S, C], "aiclk_spot": {"before": spot_b, "after": spot_a}, "arms": res}
    if A.out:
        Path(A.out).parent.mkdir(parents=True, exist_ok=True)
        Path(A.out).write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
