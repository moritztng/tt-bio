"""Blackhole tri_t1 micro-screen, T1_PROF, and T1_ABL attribution for rfn-bh-t1-sweep.

Measures BOTH:
  - leg=in  : plain tri_in (BH_NORMAL_LEVERS 56-lever baseline)
  - leg=out : tri_out with T1OR v2 (v2_rb2_p0q0, pending BH default promotion)

Part 1 (--abl):  T1_ABL stage-by-stage timing + T1_PROF reader/writer cycle breakdown on 512x4 (and 256x32).
Part 2 (--screen): fp64 parity (zero_mean + nonzero_mean on 512x4) and interleaved timing across 512x4, 256x32, 128x128
                   with in-fold AICLK sampling during every burst.

Usage:
  TT_VISIBLE_DEVICES=<chip> python perf/rfd4/bh_t1_sweep/screen_bh_t1.py --out out.json
"""
import argparse
import json
import statistics
import sys
import time
import traceback
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config
import clocksample

C, H, EPS = 384, 256, 1e-5
BH_PAIR_WS_SD = {"512x4": 11.0307, "256x32": 2.8168, "128x128": 0.7631}
CALLS_PER_DESIGN = {"512x4": 21 * 60 / 4, "256x32": 21 * 60 / 32, "128x128": 21 * 60 / 128}
# Total (42 calls) for whole-design % estimates when an arm applies to both tri_in and tri_out.
CALLS_BOTH = {"512x4": 42 * 60 / 4, "256x32": 42 * 60 / 32, "128x128": 42 * 60 / 128}

BASE_LEVERS = frozenset({
    "pair_bf16z", "pair_bfp8z", "pair_batch", "pair_write_res", "pair_tail",
    "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8",
    "trimul_t1_fgate", "trimul_t1_psig", "trimul_t1_lofi", "t1_ln_nogb",
    "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4", "trimul_ln_fused",
})

PROF_K = ("total", "wait_src", "gath", "gath_bar", "wr_flush", "wr_issue", "wr_bar",
          "gout_wait", "gout_wr", "z_resv", "z_issue", "z_bar", "mask", "fin", "tiles", "units")

# Each arm overrides defaults relative to exact BH56 baseline (tri_in) or BH57 T1OR v2_rb2_p0q0 (tri_out).
IN_ARMS = [
    ("base", {}),
    ("nostall", dict(nostall=True)),
    ("p4_0", dict(pair4=0)),
    ("nostall_p4_0", dict(nostall=True, pair4=0)),
    ("nostall_p4_0_lnb2", dict(nostall=True, pair4=0, ln_batch=2)),
    ("nostall_p4_0_fgd4", dict(nostall=True, pair4=0, fgd=4)),
    ("lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("lut2z_ns_p4_0", dict(sigpoly=4, nostall=True, pair4=0)),
    ("lut2z_ns_lnb2", dict(sigpoly=4, nostall=True, ln_batch=2)),
    ("lut2z_ns_p4_0_lnb2", dict(sigpoly=4, nostall=True, pair4=0, ln_batch=2)),
    ("lut2z_ns_fgd4", dict(sigpoly=4, nostall=True, fgd=4)),
    ("lut2z_ns_p4_0_fgd4", dict(sigpoly=4, nostall=True, pair4=0, fgd=4)),
    ("lut2z_ns_p4_0_lnb2_fgd4", dict(sigpoly=4, nostall=True, pair4=0, ln_batch=2, fgd=4)),
    ("lut2z_ns_gfl3", dict(sigpoly=4, nostall=True, gout_fl=3)),
    ("lut2z_ns_gfl4", dict(sigpoly=4, nostall=True, gout_fl=4)),
    ("lut2z_ns_gfl5", dict(sigpoly=4, nostall=True, gout_fl=5)),
    ("lut2z_ns_wtrid", dict(sigpoly=4, nostall=True, wpair_trid=1)),
    ("lut2z_ns_qo2", dict(sigpoly=4, nostall=True, q_order=2)),
    ("lut2z_ns_qo4", dict(sigpoly=4, nostall=True, q_order=4)),
    ("lut2z_ns_zp3", dict(sigpoly=4, nostall=True, zpre=3)),
    ("lut2z_ns_zil1", dict(sigpoly=4, nostall=True, zil=1)),
    ("lut2z_ns_wfl1", dict(sigpoly=4, nostall=True, wfl=1)),
    ("lut2z_ns_zpipe2", dict(sigpoly=4, nostall=True, zpipe=2)),
]

OUT_ARMS = [
    ("or_base", {}),
    ("or_nostall", dict(nostall=True)),
    ("or_p4_0", dict(pair4=0)),
    ("or_nostall_p4_0", dict(nostall=True, pair4=0)),
    ("or_lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("or_lut2z_ns_p4_0", dict(sigpoly=4, nostall=True, pair4=0)),
    ("or_lut2z_ns_xcb8", dict(sigpoly=4, nostall=True, or_xc_bfp8=1)),
    ("or_lut2z_ns_p4_0_xcb8", dict(sigpoly=4, nostall=True, pair4=0, or_xc_bfp8=1)),
    ("or_lut2z_ns_wrm1", dict(sigpoly=4, nostall=True, or_wr_mode=1)),
    ("or_lut2z_ns_wrm2", dict(sigpoly=4, nostall=True, or_wr_mode=2)),
    ("or_lut2z_ns_wrm2_op", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_p4_0_fgd4", dict(sigpoly=4, nostall=True, pair4=0, fgd=4)),
    ("or_lut2z_ns_wtrid", dict(sigpoly=4, nostall=True, wpair_trid=1)),
    ("or_lut2z_ns_gfl3", dict(sigpoly=4, nostall=True, gout_fl=3)),
    ("or_lut2z_ns_pjdbl", dict(sigpoly=4, nostall=True, or_pj_dbl=1)),
    ("or_lut2z_ns_qo4", dict(sigpoly=4, nostall=True, q_order=4)),
    ("or_lut2z_ns_wfl1", dict(sigpoly=4, nostall=True, wfl=1)),
]

ABL_BITS = [
    ("full", 0),
    ("no_ln", 1),
    ("no_gout_mm", 2),
    ("no_ab_mm", 4),
    ("no_sigmoid", 512),
    ("no_z_read", 16),
    ("no_gather", 32),
    ("no_writes", 64),
]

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


def rel_rms(a, ref64):
    d = a.to(torch.float64) - ref64
    return round(float(torch.sqrt((d * d).mean()) / torch.sqrt((ref64 * ref64).mean()).clamp(min=1e-12)), 6)


def reset_knobs():
    TT.SIGPOLY_OV = None
    TT.T1_PSIG_NOSTALL = False
    TT.T1_PSIG_FIRST = True
    TT.T1_LN_BATCH = False
    TT.T1_FGD = 2
    TT.T1_ZPRE = 2
    TT.T1_ZIL = 0
    TT.T1_WFL = 0
    TT.T1_Q_ORDER = 0
    TT.T1_GOUT_FL = 0
    TT.T1_ZPIPE = 0
    TT.T1_WPAIR_TRID = 0
    TT.T1_WPAIR_OP = 0
    TT.T1_WPAIR = 2
    TT.T1_PAIR4 = 1
    TT.T1_GATH_WR = 2
    TT.T1_GATH_CPU = 0
    TT.T1_ABL = 0
    TT.T1_PROF = None
    TT.T1_OR_RB = 2
    TT.T1_OR_PJ_DBL = 0
    TT.T1_OR_XC_BFP8 = 0
    TT.T1_OR_WR_MODE = 0
    TT.T1_OR_ZO_OP = 0
    TT.T1_OR_PFID = 0
    TT.T1_OR_QFID = 0
    TT.T1_OR_NO_PRE = 0
    TT.T1_LN_RFID = None
    TT.T1_LN_QFID = None
    TT.T1_LN_CFID = None


def apply_cfg(cfg):
    reset_knobs()
    if "sigpoly" in cfg:
        TT.SIGPOLY_OV = int(cfg["sigpoly"])
    if "nostall" in cfg:
        TT.T1_PSIG_NOSTALL = bool(cfg["nostall"])
    if "ln_batch" in cfg:
        TT.T1_LN_BATCH = cfg["ln_batch"]
    if "ln_rfid" in cfg:
        TT.T1_LN_RFID = int(cfg["ln_rfid"])
    if "ln_qfid" in cfg:
        TT.T1_LN_QFID = int(cfg["ln_qfid"])
    if "ln_cfid" in cfg:
        TT.T1_LN_CFID = int(cfg["ln_cfid"])
    if "fgd" in cfg:
        TT.T1_FGD = int(cfg["fgd"])
    if "zpre" in cfg:
        TT.T1_ZPRE = int(cfg["zpre"])
    if "zil" in cfg:
        TT.T1_ZIL = int(cfg["zil"])
    if "wfl" in cfg:
        TT.T1_WFL = int(cfg["wfl"])
    if "q_order" in cfg:
        TT.T1_Q_ORDER = int(cfg["q_order"])
    if "gout_fl" in cfg:
        TT.T1_GOUT_FL = int(cfg["gout_fl"])
    if "zpipe" in cfg:
        TT.T1_ZPIPE = int(cfg["zpipe"])
    if "wpair_trid" in cfg:
        TT.T1_WPAIR_TRID = int(cfg["wpair_trid"])
    if "pair4" in cfg:
        TT.T1_PAIR4 = int(cfg["pair4"])
    if "or_xc_bfp8" in cfg:
        TT.T1_OR_XC_BFP8 = int(cfg["or_xc_bfp8"])
    if "or_wr_mode" in cfg:
        TT.T1_OR_WR_MODE = int(cfg["or_wr_mode"])
    if "or_zo_op" in cfg:
        TT.T1_OR_ZO_OP = int(cfg["or_zo_op"])
    if "or_pj_dbl" in cfg:
        TT.T1_OR_PJ_DBL = int(cfg["or_pj_dbl"])
    if "gath_cpu" in cfg:
        TT.T1_GATH_CPU = int(cfg["gath_cpu"])
    if "abl" in cfg:
        TT.T1_ABL = int(cfg["abl"])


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


def fp64_ref(host, use_or):
    z64 = host["z"].double()
    if use_or:
        z64 = z64 + host["pj"].double().unsqueeze(2) * host["pi"].double().unsqueeze(1)
    m = z64.mean(-1, keepdim=True)
    r = torch.rsqrt((z64 - m).pow(2).mean(-1, keepdim=True) + EPS)
    xn = (z64 - m) * r * host["gamma"].double()
    p = xn @ host["p_in"].double()
    g = torch.sigmoid(xn @ host["g_in"].double())
    ab = p * g
    a = ab[..., :H].permute(0, 3, 1, 2).contiguous()
    b = ab[..., H:].permute(0, 3, 1, 2).contiguous()
    go = xn @ host["g_out"].double()
    out = dict(a=a, b=b, g_out=go)
    if use_or:
        out["z_out"] = z64
    return out


def run_call(leg, cfg, t, ckc_lo, grid):
    apply_cfg(cfg)
    # Note: pass gwrp4=False when pair4=0 so trimul_tail does not re-enable want_pair4;
    # TT.T1_GATH_WR=2 and TT.T1_WPAIR=2 remain active via reset_knobs().
    p4_on = bool(cfg.get("pair4", 1))
    if leg == "in":
        outs = TT.fused_in_ln(
            t["z"], t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True, mask01=False,
            b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=p4_on,
        )
        assert outs is not None, f"in {cfg} declined"
        return list(outs)
    else:
        outs = TT.fused_in_ln_or(
            t["z"], t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            t["pi"], t["pj"], mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True,
            mask01=False, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=p4_on,
        )
        assert outs is not None, f"out {cfg} declined"
        return list(outs)


def run_call_keep_prof(leg, cfg, t, ckc_lo, grid, pt):
    apply_cfg(cfg)
    TT.T1_PROF = pt
    p4_on = bool(cfg.get("pair4", 1))
    if leg == "in":
        outs = TT.fused_in_ln(
            t["z"], t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True, mask01=False,
            b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=p4_on,
        )
    else:
        outs = TT.fused_in_ln_or(
            t["z"], t["lnw"], t["lnb"], t["wp"], t["wg"], t["wgo"], ckc_lo, grid,
            t["pi"], t["pj"], mask=None, eps=EPS, b8=True, g8=True, fg=True, sp=True,
            mask01=False, b8_near=True, no_gb=1, xn8=True, wpair=True, gwrp4=p4_on,
        )
    assert outs is not None, f"{leg} prof {cfg} declined"
    return list(outs)


def profile_cfg(dev, leg, cfg, t, ckc_lo, grid):
    pt = ttnn.from_torch(torch.zeros(512, 16, dtype=torch.int32), dtype=ttnn.uint32,
                         layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    try:
        for _ in range(2):
            outs = run_call_keep_prof(leg, cfg, t, ckc_lo, grid, pt)
            ttnn.synchronize_device(dev)
            for o in outs:
                ttnn.deallocate(o)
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
            "share": {k: round(float(med[i]) / max(float(med[0]), 1.0), 4) for i, k in enumerate(PROF_K[1:14], 1)},
        }
    return out


def time_burst(dev, leg, cfg, t, ckc_lo, grid, burst):
    ttnn.synchronize_device(dev)
    ts = time.perf_counter()
    rc = []
    pending = []
    for bi in range(burst):
        outs = run_call(leg, cfg, t, ckc_lo, grid)
        if bi == burst // 2:
            rc.append(sample_clk())
        pending.extend(outs)
    ttnn.synchronize_device(dev)
    ms = ((time.perf_counter() - ts) * 1e3) / burst
    rc.append(sample_clk())
    for o in pending:
        ttnn.deallocate(o)
    return ms, rc


def screen_leg(dev, leg, arms, shapes, rounds, burst, ckc_lo, grid, last_build, do_prof=False):
    use_or = (leg == "out")
    keys = ("a", "b", "g_out", "z_out") if use_or else ("a", "b", "g_out")
    rep = {"leg": leg, "parity": {}, "shapes": {}, "prof": {}}

    # 1. Parity on 512x4 (zero_mean and nonzero_mean)
    t0_z, h0_z = make_inputs(dev, 4, 512, mean=0.0, std=0.5, seed=1234)
    t0_m, h0_m = make_inputs(dev, 4, 512, mean=3.5, std=0.25, seed=5678)
    ref_z, ref_m = fp64_ref(h0_z, use_or), fp64_ref(h0_m, use_or)
    base_got = {}
    ok_arms = []
    for name, cfg in arms:
        try:
            pinfo = {"cfg": cfg, "ok": True}
            for case, t, ref in (("zero_mean", t0_z, ref_z), ("nonzero_mean", t0_m, ref_m)):
                last_build.clear()
                outs = run_call(leg, cfg, t, ckc_lo, grid)
                ttnn.synchronize_device(dev)
                got = {k: ttnn.to_torch(outs[i]).float() for i, k in enumerate(keys)}
                finite = all(bool(torch.isfinite(v).all()) for v in got.values())
                cinfo = {
                    "finite": finite,
                    "rel_rms": {k: rel_rms(got[k], ref[k]) for k in keys},
                }
                if name in ("base", "or_base"):
                    base_got[case] = got
                else:
                    cinfo["vs_base_max"] = {k: round(float((got[k] - base_got[case][k]).abs().max()), 6) for k in keys}
                if last_build:
                    cinfo["cb_bytes"] = last_build.get("cb_bytes")
                    cinfo["sigpoly"] = last_build.get("sigpoly")
                    cinfo["defs"] = last_build.get("defs")
                pinfo[case] = cinfo
                if not finite:
                    pinfo["ok"] = False
                for o in outs:
                    ttnn.deallocate(o)
            if pinfo["ok"] and name not in ("base", "or_base"):
                b_name = "or_base" if use_or else "base"
                for case in ("zero_mean", "nonzero_mean"):
                    for k in keys:
                        br = rep["parity"][b_name][case]["rel_rms"][k]
                        cr = pinfo[case]["rel_rms"][k]
                        if cr > max(br * 1.5, br + 0.015):
                            pinfo["ok"] = False
                            pinfo["fail_reason"] = f"{case}.{k} rel_rms {cr} > base {br}"
            rep["parity"][name] = pinfo
            if pinfo["ok"]:
                ok_arms.append((name, cfg))
            print(json.dumps({
                "leg": leg, "parity": name, "ok": pinfo["ok"],
                "cb": pinfo["zero_mean"].get("cb_bytes"),
                "sp": pinfo["zero_mean"].get("sigpoly"),
                "z_a": pinfo["zero_mean"]["rel_rms"]["a"],
                "m_a": pinfo["nonzero_mean"]["rel_rms"]["a"],
                "maxd": pinfo["zero_mean"].get("vs_base_max", {}).get("a"),
            }), flush=True)
        except Exception as e:
            rep["parity"][name] = {"cfg": cfg, "ok": False, "error": f"{type(e).__name__}: {e}"}
            print(json.dumps({"leg": leg, "parity": name, "ok": False, "error": str(e)}), flush=True)
            traceback.print_exc(limit=2)

    for t in list(t0_z.values()) + list(t0_m.values()):
        ttnn.deallocate(t)

    # 2. Interleaved timing across shapes
    b_name = "or_base" if use_or else "base"
    for stag in shapes:
        n_s, b_s = stag.split("x")
        S, B = int(n_s), int(b_s)
        t, _ = make_inputs(dev, B, S, mean=0.0, std=0.5, seed=1234)
        live_arms = []
        for name, cfg in ok_arms:
            try:
                outs = run_call(leg, cfg, t, ckc_lo, grid)
                ttnn.synchronize_device(dev)
                for o in outs:
                    ttnn.deallocate(o)
                live_arms.append((name, cfg))
            except Exception as e:
                print(json.dumps({"leg": leg, "shape": stag, "warm_fail": name, "error": str(e)}), flush=True)

        times = {name: [] for name, _ in live_arms}
        clks = {name: [] for name, _ in live_arms}
        for rnd in range(rounds):
            order = live_arms if (rnd % 2 == 0) else list(reversed(live_arms))
            for name, cfg in order:
                ms, rc = time_burst(dev, leg, cfg, t, ckc_lo, grid, burst)
                times[name].append(ms)
                clks[name].append(rc)

        if do_prof and stag in ("512x4", "256x32"):
            for pname in (b_name, "lut2z_ns" if leg == "in" else "or_lut2z_ns"):
                pcfg = dict(live_arms).get(pname)
                if pcfg is not None:
                    try:
                        rep["prof"][f"{stag}:{pname}"] = profile_cfg(dev, leg, pcfg, t, ckc_lo, grid)
                    except Exception as e:
                        rep["prof"][f"{stag}:{pname}"] = {"error": str(e)}

        for ten in t.values():
            ttnn.deallocate(ten)

        if b_name not in times or not times[b_name]:
            continue
        base_med = statistics.median(times[b_name])
        base_clks = [c for pair in clks[b_name] for c in pair if c > 0]
        base_clk = statistics.median(base_clks) if base_clks else 1350
        base_1350 = base_med * base_clk / 1350.0
        cpd = CALLS_PER_DESIGN[stag]
        cpd_b = CALLS_BOTH[stag]
        ref_sd = BH_PAIR_WS_SD[stag]
        srep = {}
        for name, _ in live_arms:
            med = statistics.median(times[name])
            all_c = [c for pair in clks[name] for c in pair if c > 0]
            c_med = statistics.median(all_c) if all_c else 0
            ms_1350 = med * c_med / 1350.0 if c_med else med
            d_ms = base_med - med
            d_1350 = base_1350 - ms_1350
            d_sd = d_1350 * 1e-3 * cpd
            pct_leg = (d_sd / ref_sd) * 100.0
            pct_both = (d_1350 * 1e-3 * cpd_b / ref_sd) * 100.0
            srep[name] = {
                "med_ms": round(med, 4),
                "ms_1350": round(ms_1350, 4),
                "delta_ms": round(d_ms, 4),
                "delta_1350_ms": round(d_1350, 4),
                "pct_leg_1350": round(pct_leg, 2),
                "pct_if_both_1350": round(pct_both, 2),
                "aiclk_med": int(c_med),
                "aiclk_min": int(min(all_c)) if all_c else 0,
                "samples_ms": [round(x, 4) for x in times[name]],
            }
        rep["shapes"][stag] = srep
        print(f"\n=== leg={leg} {stag} (base={base_med:.4f} ms @ {int(base_clk)} MHz = {base_1350:.4f} @1350) ===", flush=True)
        for name, v in sorted(srep.items(), key=lambda kv: kv[1]["ms_1350"]):
            print(f"  {name:26s} {v['med_ms']:7.4f} ms (@1350 {v['ms_1350']:7.4f})  d1350={v['delta_1350_ms']:+7.4f} ms  "
                  f"leg={v['pct_leg_1350']:+5.2f}%  both={v['pct_if_both_1350']:+5.2f}%  clk={v['aiclk_med']}/{v['aiclk_min']}",
                  flush=True)
    return rep


def run_abl(dev, shapes, rounds, burst, ckc_lo, grid):
    out = {}
    for stag in shapes:
        n_s, b_s = stag.split("x")
        S, B = int(n_s), int(b_s)
        t, _ = make_inputs(dev, B, S, mean=0.0, std=0.5, seed=1234)
        for label, bit in ABL_BITS:
            outs = run_call("in", {"abl": bit}, t, ckc_lo, grid)
            ttnn.synchronize_device(dev)
            for o in outs:
                ttnn.deallocate(o)
        times = {label: [] for label, _ in ABL_BITS}
        clks = {label: [] for label, _ in ABL_BITS}
        for rnd in range(rounds):
            order = ABL_BITS if (rnd % 2 == 0) else list(reversed(ABL_BITS))
            for label, bit in order:
                ms, rc = time_burst(dev, "in", {"abl": bit}, t, ckc_lo, grid, burst)
                times[label].append(ms)
                clks[label].append(rc)
        for ten in t.values():
            ttnn.deallocate(ten)
        base_med = statistics.median(times["full"])
        base_clks = [c for p in clks["full"] for c in p if c > 0]
        base_clk = statistics.median(base_clks) if base_clks else 1350
        base_1350 = base_med * base_clk / 1350.0
        srep = {}
        print(f"\n=== T1_ABL {stag} (full={base_med:.4f} ms @ {int(base_clk)} MHz = {base_1350:.4f} @1350) ===", flush=True)
        for label, bit in ABL_BITS:
            med = statistics.median(times[label])
            all_c = [c for p in clks[label] for c in p if c > 0]
            c_med = statistics.median(all_c) if all_c else 0
            ms_1350 = med * c_med / 1350.0 if c_med else med
            d_1350 = base_1350 - ms_1350
            srep[label] = {
                "bit": bit, "med_ms": round(med, 4), "ms_1350": round(ms_1350, 4),
                "saved_1350_ms": round(d_1350, 4), "aiclk_med": int(c_med),
                "pct_of_t1": round(d_1350 / base_1350 * 100.0, 2),
            }
            print(f"  {label:14s} (bit={bit:4d})  {med:7.4f} ms (@1350 {ms_1350:7.4f})  saved={d_1350:+7.4f} ms ({d_1350/base_1350*100:+5.2f}%)  clk={int(c_med)}", flush=True)
        out[stag] = srep
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x4,256x32,128x128")
    ap.add_argument("--abl-shapes", default="512x4")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--burst", type=int, default=4)
    ap.add_argument("--legs", default="in,out")
    ap.add_argument("--no-abl", action="store_true")
    ap.add_argument("--no-prof", action="store_true")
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
        last_build["sigpoly"] = int(res["kernels"][2].compile_time_args[4])
        last_build["defs"] = {
            "rd": [d for d in res["kernels"][0].defines if d[0] in ("T1_WPAIR", "T1_PAIR4", "T1_GATH_WR", "T1_Q_ORDER", "T1_ZPIPE", "T1ZPRE", "T1ZIL", "T1WFL", "T1_WPAIR_TRID", "T1_GOUT_FL", "T1OR")],
            "cp": [d for d in res["kernels"][2].defines if d[0] in ("T1_PSIG", "T1_PSIG_NOSTALL", "T1_PSIG_FIRST", "T1_LN_BATCH", "T1_LN_FUSED", "T1_LN_NO_GB", "LN_FIDELITY", "T1OR", "T1OR_XC_BFP8", "T1OR_LN_BATCH")],
            "wr": [d for d in res["kernels"][1].defines if d[0] in ("T1_GOUT_FL", "T1_WPAIR_TRID", "T1OR_WR_MODE", "T1OR_ZO_OP")],
        }
        return res

    TT._build_t1 = spy
    shapes = [s.strip() for s in A.shapes.split(",") if s.strip()]
    abl_shapes = [s.strip() for s in A.abl_shapes.split(",") if s.strip()]
    legs = [l.strip() for l in A.legs.split(",") if l.strip()]

    report = {"grid": list(grid), "bank_bytes": T._l1_bank_bytes(), "abl": {}, "legs": {}}
    with T.levers(BASE_LEVERS):
        if not A.no_abl:
            report["abl"] = run_abl(dev, abl_shapes, rounds=3, burst=A.burst, ckc_lo=ckc_lo, grid=grid)
        for leg in legs:
            arms = IN_ARMS if leg == "in" else OUT_ARMS
            report["legs"][leg] = screen_leg(
                dev, leg, arms, shapes, A.rounds, A.burst, ckc_lo, grid, last_build, do_prof=not A.no_prof)

    reset_knobs()
    Path(A.out).parent.mkdir(parents=True, exist_ok=True)
    Path(A.out).write_text(json.dumps(report, indent=2) + "\n")
    print(f"WROTE {A.out}", flush=True)


if __name__ == "__main__":
    main()
