"""Standalone Blackhole parity + interleaved timing screen for T1OR v2 and trimul_t1_stats fallback.

Compares across 512 b4, 256 b32, 128 b128 (all with in-fold AICLK sampling via clocksample):
  base           = outer_residual(z, pi, pj) + fused_in_ln(z_or)           (BH_NORMAL_LEVERS stats=None)
  v1..v2_*       = fused_in_ln_or(z, ..., pi, pj) across rb/pj_dbl/xc_bfp8/wr_mode/zo_op/pfid/qfid/no_pre
  fb_stats_sf4   = outer_residual(z, pi, pj, stats_eps=1e-5, OR_STATS_FAST=4) + fused_in_ln(..., stats=stats)
  fb_stats_sf4wp = outer_residual(..., stats_eps=1e-5, sf4+gran12+acc4+wfl1+fpj1) + fused_in_ln(..., stats=stats)

Usage:
  TT_VISIBLE_DEVICES=<chip> python perf/rfd4/bh_t1_or/screen_bh_t1_or.py --out screen.json
"""
import argparse, json, statistics, sys, time, traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch, ttnn
from tt_bio import outer_residual as OR, tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

C, H, EPS = 384, 256, 1e-5
BH_PAIR_WS_SD = {"512x4": 11.0307, "256x32": 2.8168, "128x128": 0.7631}
CALLS_PER_DESIGN = {"512x4": 21 * 60 / 4, "256x32": 21 * 60 / 32, "128x128": 21 * 60 / 128}

ARMS = [
    ("base", "base", {}),
    ("v1", "or", dict(rb=1, pj_dbl=0, xc_bfp8=0, wr_mode=0, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_rb2", "or", dict(rb=2, pj_dbl=0, xc_bfp8=0, wr_mode=0, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_pjdbl", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=0, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_wrm1", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=1, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_wrm2", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=2, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_wrm2_op", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=2, zo_op=1, pfid=4, qfid=4, no_pre=0)),
    ("v2_xcb8", "or", dict(rb=2, pj_dbl=1, xc_bfp8=1, wr_mode=2, zo_op=0, pfid=4, qfid=4, no_pre=0)),
    ("v2_xcb8_op", "or", dict(rb=2, pj_dbl=1, xc_bfp8=1, wr_mode=2, zo_op=1, pfid=4, qfid=4, no_pre=0)),
    ("v2_p2", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=2, zo_op=0, pfid=2, qfid=4, no_pre=0)),
    ("v2_xcb8_p2", "or", dict(rb=2, pj_dbl=1, xc_bfp8=1, wr_mode=2, zo_op=0, pfid=2, qfid=4, no_pre=0)),
    ("v2_xcb8_p0q0", "or", dict(rb=2, pj_dbl=1, xc_bfp8=1, wr_mode=2, zo_op=0, pfid=0, qfid=0, no_pre=0)),
    ("v2_nopre", "or", dict(rb=2, pj_dbl=1, xc_bfp8=0, wr_mode=2, zo_op=0, pfid=4, qfid=4, no_pre=1)),
    ("fb_stats_sf4", "stats", dict(stats_fast=4, gran=4, acc4=0, wfl=0, fast_pj=0)),
    ("fb_stats_sf4wp", "stats", dict(stats_fast=4, gran=12, acc4=1, wfl=1, fast_pj=1)),
]

BASE_LEVERS = frozenset({
    "pair_bf16z", "pair_bfp8z", "pair_batch", "pair_write_res", "pair_tail",
    "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8",
    "trimul_t1_fgate", "trimul_t1_psig", "trimul_t1_lofi", "t1_ln_nogb",
    "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4", "trimul_ln_fused",
})


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


_CLK_PATHS = None


def sample_clk():
    global _CLK_PATHS
    try:
        if _CLK_PATHS is None:
            _CLK_PATHS = clocksample._sysfs_paths()
        rows = clocksample._sysfs_reading(_CLK_PATHS)
        if rows:
            return int(rows[0][0])
    except Exception:
        pass
    return 0


def apply_cfg(kind, cfg):
    # Reset OR and T1_OR knobs to clean defaults before setting arm config.
    TT.T1_OR_RB = 0
    TT.T1_OR_PJ_DBL = -1
    TT.T1_OR_XC_BFP8 = 0
    TT.T1_OR_WR_MODE = 2
    TT.T1_OR_ZO_OP = 0
    TT.T1_OR_PFID = 4
    TT.T1_OR_QFID = 4
    TT.T1_OR_NO_PRE = 0
    OR._STATS_FAST_ENV = ""
    OR._GRAN_ENV = None
    OR._WFL_ENV = None
    OR._ACC4_ENV = None
    OR._FAST_PJ_ENV = None
    OR.STATS_FAST = 0
    OR.GRAN = 4
    OR.WRITE_FLUSH = False
    OR.ACC4 = False
    OR.FAST_PJ = False
    if kind == "or":
        TT.T1_OR_RB = cfg["rb"]
        TT.T1_OR_PJ_DBL = cfg["pj_dbl"]
        TT.T1_OR_XC_BFP8 = cfg["xc_bfp8"]
        TT.T1_OR_WR_MODE = cfg["wr_mode"]
        TT.T1_OR_ZO_OP = cfg["zo_op"]
        TT.T1_OR_PFID = cfg["pfid"]
        TT.T1_OR_QFID = cfg["qfid"]
        TT.T1_OR_NO_PRE = cfg["no_pre"]
    elif kind == "stats":
        OR._STATS_FAST_ENV = str(cfg["stats_fast"])
        OR._GRAN_ENV = str(cfg["gran"])
        OR._WFL_ENV = str(int(bool(cfg["wfl"])))
        OR._ACC4_ENV = str(int(bool(cfg["acc4"])))
        OR._FAST_PJ_ENV = str(int(bool(cfg["fast_pj"])))
        OR.STATS_FAST = cfg["stats_fast"]
        OR.GRAN = cfg["gran"]
        OR.WRITE_FLUSH = bool(cfg["wfl"])
        OR.ACC4 = bool(cfg["acc4"])
        OR.FAST_PJ = bool(cfg["fast_pj"])


def make_inputs(dev, B, S, mean=0.0, std=0.5, seed=1234):
    gen = torch.Generator().manual_seed(seed)
    g_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    p_in = (torch.randn(C, 2 * H, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    g_out = (torch.randn(C, C, generator=gen) * (C ** -0.5)).to(torch.bfloat16)
    gamma = (1.0 + 0.25 * torch.randn(C, generator=gen)).to(torch.bfloat16)
    ln_b = torch.zeros(C, dtype=torch.bfloat16)
    z = (mean + std * torch.randn(B, S, S, C, generator=gen)).to(torch.bfloat16)
    pi = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)
    pj = (0.3 * torch.randn(B, S, C, generator=gen)).to(torch.bfloat16)

    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    wpT, wgT, wgo = TT.t1_host_weights(g_in, p_in, g_out, ln_w=gamma)
    tensors = dict(
        z=up(z, ttnn.bfloat8_b), pi=up(pi), pj=up(pj),
        wp=up(wpT, ttnn.bfloat8_b), wg=up(wgT, ttnn.bfloat8_b), wgo=up(wgo, ttnn.bfloat8_b),
        lnw=up(gamma.view(1, 1, 1, C)), lnb=up(ln_b.view(1, 1, 1, C)),
    )
    host = dict(z=z, pi=pi, pj=pj, g_in=g_in, p_in=p_in, g_out=g_out, gamma=gamma)
    return tensors, host


def fp64_ref(host):
    z64 = host["z"].double() + host["pj"].double().unsqueeze(2) * host["pi"].double().unsqueeze(1)
    m = z64.mean(-1, keepdim=True)
    r = torch.rsqrt((z64 - m).pow(2).mean(-1, keepdim=True) + EPS)
    xn = (z64 - m) * r * host["gamma"].double()
    p = xn @ host["p_in"].double()
    g = torch.sigmoid(xn @ host["g_in"].double())
    ab = p * g
    a = ab[..., :H].permute(0, 3, 1, 2).contiguous()
    b = ab[..., H:].permute(0, 3, 1, 2).contiguous()
    go = xn @ host["g_out"].double()
    return dict(z_out=z64, a=a, b=b, g_out=go)


def run_arm(name, kind, cfg, t, ckc_lo, grid):
    apply_cfg(kind, cfg)
    if kind == "base":
        _, z_out = OR.outer_residual(t["z"], t["pi"], t["pj"], stats_eps=None)
        outs = TT.fused_in_ln(
            z_out, t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True, mask01=False,
            b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
        )
        assert outs is not None, "base fused_in_ln returned None"
        return [outs[0], outs[1], outs[2], z_out], []
    elif kind == "stats":
        _, z_out, st = OR.outer_residual(t["z"], t["pi"], t["pj"], stats_eps=EPS)
        outs = TT.fused_in_ln(
            z_out, t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True, mask01=False,
            b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True, stats=st,
        )
        assert outs is not None, "stats fused_in_ln returned None"
        return [outs[0], outs[1], outs[2], z_out], [st]
    else:
        outs = TT.fused_in_ln_or(
            t["z"], t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            t["pi"], t["pj"], mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True,
            mask01=False, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=True,
        )
        assert outs is not None, f"{name} fused_in_ln_or returned None (declined)"
        return outs, []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x4,256x32,128x128")
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--burst", type=int, default=3)
    ap.add_argument("--out", required=True)
    A = ap.parse_args()

    dev = T.get_device()
    ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
    ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
    grid = tuple(T.COMPUTE_GRID_MAIN)

    orig_build = TT._build_t1
    last_build = {}

    def spy(*args, **kwargs):
        res = orig_build(*args, **kwargs)
        last_build["cb_bytes"] = sum(int(c.total_size) for c in res["cbs"])
        last_build["rd_def"] = [d for d in res["kernels"][0].defines if "T1OR" in d[0] or "PAIR4" in d[0] or "WPAIR" in d[0] or "GATH_WR" in d[0]]
        last_build["wr_def"] = [d for d in res["kernels"][1].defines if "T1OR" in d[0] or "GOUT_FL" in d[0]]
        last_build["cp_def"] = [d for d in res["kernels"][2].defines if "T1OR" in d[0]]
        return res

    TT._build_t1 = spy

    report = {"grid": list(grid), "bank_bytes": T._l1_bank_bytes(), "parity": {}, "shapes": {}, "winner": None}

    with T.levers(BASE_LEVERS):
        # 1. Parity on 512 b4 for zero_mean and nonzero_mean (base + every arm)
        ok_arms = []
        t0_z, h0_z = make_inputs(dev, 4, 512, mean=0.0, std=0.5, seed=1234)
        t0_m, h0_m = make_inputs(dev, 4, 512, mean=3.5, std=0.25, seed=5678)
        ref_z = fp64_ref(h0_z)
        ref_m = fp64_ref(h0_m)
        z_in_z = ttnn.to_torch(t0_z["z"]).float()
        z_in_m = ttnn.to_torch(t0_m["z"]).float()

        base_outs = {}
        for name, kind, cfg in ARMS:
            try:
                pinfo = {"kind": kind, "cfg": cfg, "ok": True}
                for case, t, ref, zin in (("zero_mean", t0_z, ref_z, z_in_z), ("nonzero_mean", t0_m, ref_m, z_in_m)):
                    last_build.clear()
                    outs, extra = run_arm(name, kind, cfg, t, ckc_lo, grid)
                    ttnn.synchronize_device(dev)
                    got = {k: ttnn.to_torch(outs[i]).float() for i, k in enumerate(("a", "b", "g_out", "z_out"))}
                    z_after = ttnn.to_torch(t["z"]).float()
                    mutated = bool((z_after != zin).any())
                    finite = all(bool(torch.isfinite(v).all()) for v in got.values())
                    cinfo = {
                        "finite": finite,
                        "input_mutated": mutated,
                        "rel_rms": {k: rel_rms(got[k], ref[k]) for k in ("z_out", "a", "b", "g_out")},
                    }
                    if name == "base":
                        base_outs[case] = got
                    else:
                        cinfo["vs_base_max"] = {k: round(float((got[k] - base_outs[case][k]).abs().max()), 5)
                                                for k in ("z_out", "a", "b", "g_out")}
                    if last_build:
                        cinfo["cb_bytes"] = last_build.get("cb_bytes")
                        cinfo["defs"] = {"rd": last_build.get("rd_def"), "wr": last_build.get("wr_def"), "cp": last_build.get("cp_def")}
                    pinfo[case] = cinfo
                    if not finite or mutated:
                        pinfo["ok"] = False
                    for o in outs + extra:
                        ttnn.deallocate(o)
                # Strict parity check vs base (must stay within reasonable margin of base rel_rms)
                if pinfo["ok"] and name != "base":
                    for case in ("zero_mean", "nonzero_mean"):
                        for k in ("z_out", "a", "b", "g_out"):
                            b_r = report["parity"]["base"][case]["rel_rms"][k]
                            c_r = pinfo[case]["rel_rms"][k]
                            if c_r > max(b_r * 1.5, b_r + 0.015):
                                pinfo["ok"] = False
                                pinfo["fail_reason"] = f"{case}.{k} rel_rms {c_r} > base {b_r}"
                if name == "base" and not pinfo["ok"]:
                    report["parity"][name] = pinfo
                    raise RuntimeError(f"base parity failed: {pinfo}")
                report["parity"][name] = pinfo
                print(json.dumps({"parity": name, "ok": pinfo["ok"],
                                  "z_r": pinfo["zero_mean"]["rel_rms"],
                                  "m_r": pinfo["nonzero_mean"]["rel_rms"],
                                  "cb": pinfo["zero_mean"].get("cb_bytes")}), flush=True)
                if pinfo["ok"]:
                    ok_arms.append((name, kind, cfg))
            except Exception as e:
                report["parity"][name] = {"kind": kind, "cfg": cfg, "ok": False, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps({"parity": name, "ok": False, "error": str(e)}), flush=True)
                traceback.print_exc(limit=3)

        for t in list(t0_z.values()) + list(t0_m.values()):
            ttnn.deallocate(t)

        # 2. Interleaved timing across shapes
        for stag in [s.strip() for s in A.shapes.split(",") if s.strip()]:
            n_s, b_s = stag.split("x")
            S, B = int(n_s), int(b_s)
            t, _ = make_inputs(dev, B, S, mean=0.0, std=0.5, seed=1234)
            # Warm every eligible arm
            live_arms = []
            for name, kind, cfg in ok_arms:
                try:
                    outs, extra = run_arm(name, kind, cfg, t, ckc_lo, grid)
                    ttnn.synchronize_device(dev)
                    for o in outs + extra:
                        ttnn.deallocate(o)
                    live_arms.append((name, kind, cfg))
                except Exception as e:
                    print(json.dumps({"shape": stag, "warm_fail": name, "error": str(e)}), flush=True)

            times = {name: [] for name, _, _ in live_arms}
            clks = {name: [] for name, _, _ in live_arms}
            for rnd in range(A.rounds):
                order = live_arms if (rnd % 2 == 0) else list(reversed(live_arms))
                for name, kind, cfg in order:
                    # Run a short back-to-back burst so AICLK ramps and sample mid-burst.
                    ttnn.synchronize_device(dev)
                    ts = time.perf_counter()
                    rc = []
                    pending = []
                    for bi in range(A.burst):
                        outs, extra = run_arm(name, kind, cfg, t, ckc_lo, grid)
                        if bi == A.burst // 2:
                            rc.append(sample_clk())
                        pending.extend(outs + extra)
                    ttnn.synchronize_device(dev)
                    ms = ((time.perf_counter() - ts) * 1e3) / A.burst
                    rc.append(sample_clk())
                    for o in pending:
                        ttnn.deallocate(o)
                    times[name].append(ms)
                    clks[name].append(rc)
            for ten in t.values():
                ttnn.deallocate(ten)

            if "base" not in times or not times["base"]:
                print(json.dumps({"shape": stag, "error": "base arm missing"}), flush=True)
                continue
            base_med = statistics.median(times["base"])
            cpd = CALLS_PER_DESIGN[stag]
            ref_sd = BH_PAIR_WS_SD[stag]
            srep = {}
            for name, kind, cfg in live_arms:
                med = statistics.median(times[name])
                all_c = [c for pair in clks[name] for c in pair if c > 0]
                c_med = statistics.median(all_c) if all_c else 0
                d_ms = base_med - med
                d_sd = d_ms * 1e-3 * cpd
                pct = (d_sd / ref_sd) * 100.0
                srep[name] = {
                    "kind": kind,
                    "med_ms": round(med, 4),
                    "delta_ms": round(d_ms, 4),
                    "delta_s_per_d": round(d_sd, 4),
                    "pct_whole_design": round(pct, 2),
                    "aiclk_med": int(c_med),
                    "aiclk_min": int(min(all_c)) if all_c else 0,
                    "samples_ms": [round(x, 4) for x in times[name]],
                }
            report["shapes"][stag] = srep
            print(f"\n=== {stag} (base={base_med:.4f} ms, ref={ref_sd:.4f} s/d @1350) ===", flush=True)
            for name, v in sorted(srep.items(), key=lambda kv: kv[1]["med_ms"]):
                print(f"  {name:16s} {v['med_ms']:7.4f} ms  d={v['delta_ms']:+7.4f} ms  ({v['delta_s_per_d']:+6.4f} s/d, {v['pct_whole_design']:+5.2f}%)  clk={v['aiclk_med']}/{v['aiclk_min']}", flush=True)

    # Pick winner on 512x4 (if any OR or stats arm clearly wins)
    if "512x4" in report["shapes"]:
        s512 = report["shapes"]["512x4"]
        or_cands = [(n, v) for n, v in s512.items() if v["kind"] == "or" and v["aiclk_med"] >= 1200]
        st_cands = [(n, v) for n, v in s512.items() if v["kind"] == "stats" and v["aiclk_med"] >= 1200]
        best_or = max(or_cands, key=lambda kv: kv[1]["delta_ms"], default=None)
        best_st = max(st_cands, key=lambda kv: kv[1]["delta_ms"], default=None)
        if best_or and best_or[1]["delta_ms"] >= 0.35:
            report["winner"] = {"arm": best_or[0], "kind": "or", "cfg": report["parity"][best_or[0]]["cfg"],
                                "delta_512_ms": best_or[1]["delta_ms"], "pct_512": best_or[1]["pct_whole_design"]}
        elif best_st and best_st[1]["delta_ms"] >= 0.25:
            report["winner"] = {"arm": best_st[0], "kind": "stats", "cfg": report["parity"][best_st[0]]["cfg"],
                                "delta_512_ms": best_st[1]["delta_ms"], "pct_512": best_st[1]["pct_whole_design"]}
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"\nWINNER: {report['winner']}", flush=True)


if __name__ == "__main__":
    main()
