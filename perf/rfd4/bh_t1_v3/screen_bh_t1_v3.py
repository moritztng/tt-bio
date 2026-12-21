"""Blackhole tri_t1 v3 Stage-1 micro-screen against true BH 69 base_sp2 (with trimul_sig6).

Fixes screen_bh_t1.py's BASE_LEVERS omission of trimul_sig6 (sigpoly=1 vs trunk sigpoly=2).
Uses BH-FLOOR3.md whole-design warm fair_fast.py denominators (@1350):
  512x4: 10.210 s/d, 256x32: 2.718 s/d, 128x128: 0.725 s/d.

Usage:
  TT_VISIBLE_DEVICES=<chip> python perf/rfd4/bh_t1_v3/screen_bh_t1_v3.py --out out.json
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))
sys.path.append(str(Path(__file__).resolve().parents[1] / "bh_t1_sweep"))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config

from screen_bh_t1 import (
    C, EPS, H, CALLS_PER_DESIGN,
    fp64_ref, make_inputs, rel_rms, sample_clk,
)

# Exact BH 69 trunk levers relevant to tri_t1: MUST include trimul_sig6 (sigpoly=2)!
BASE_LEVERS_SP2 = frozenset({
    "pair_bf16z", "pair_bfp8z", "pair_batch", "pair_write_res", "pair_tail",
    "trimul_t1", "trimul_t1w8", "trimul_t1b8", "trimul_t1b8_near", "trimul_t1g8",
    "trimul_t1_fgate", "trimul_t1_psig", "trimul_t1_lofi", "t1_ln_nogb",
    "trimul_t1_xn8", "trimul_t1_wpair", "trimul_t1_gwrp4", "trimul_ln_fused",
    "trimul_sig6",
})

# BH-FLOOR3.md whole-design warm fair_fast.py s/d @1350 denominators.
BH69_SD_1350 = {
    "512x4": 10.210,
    "256x32": 2.718,
    "128x128": 0.725,
}

C4_PIPE = dict(pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)

IN_ARMS = [
    ("base_sp2", {}),
    ("c4_sp2", dict(**C4_PIPE)),
    ("lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("lut2z_ns_c4", dict(sigpoly=4, nostall=True, **C4_PIPE)),
    ("lut2z_ns_c4_zp4", dict(sigpoly=4, nostall=True, **{**C4_PIPE, "zpre": 4})),
    ("lut2z_ns_c4_fgd6", dict(sigpoly=4, nostall=True, **{**C4_PIPE, "fgd": 6})),
    ("lut2z_ns_c4_zpipe2", dict(sigpoly=4, nostall=True, **C4_PIPE, zpipe=2)),
    ("lut2z_ns_c4_zpipe1", dict(sigpoly=4, nostall=True, **C4_PIPE, zpipe=1)),
    ("lut2z_ns_c4_gfl5", dict(sigpoly=4, nostall=True, **{**C4_PIPE, "gout_fl": 5})),
    ("lut2z_ns_c4_wpair_op1", dict(sigpoly=4, nostall=True, **C4_PIPE, wpair_op=1)),
    ("lut2z_ns_c4_wpair_op2", dict(sigpoly=4, nostall=True, **C4_PIPE, wpair_op=2)),
    ("lut2z_ns_c4_qo4", dict(sigpoly=4, nostall=True, **{**C4_PIPE, "q_order": 4})),
    ("lut2z_ns_c4_r4q2c2", dict(sigpoly=4, nostall=True, **C4_PIPE, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
    ("lut2z_ns_c4_r4q0c0", dict(sigpoly=4, nostall=True, **C4_PIPE, ln_rfid=4, ln_qfid=0, ln_cfid=0)),
    ("lut2z_ns_c4_r2q0c0", dict(sigpoly=4, nostall=True, **C4_PIPE, ln_rfid=2, ln_qfid=0, ln_cfid=0)),
    ("lut2z_ns_c4_r0q0c0", dict(sigpoly=4, nostall=True, **C4_PIPE, ln_rfid=0, ln_qfid=0, ln_cfid=0)),
]

OR_WR2 = dict(or_wr_mode=2, or_zo_op=1)
OR_OVLP = dict(or_drop_eps=1, or_fast_copy=1, or_ovlp=1)
OR_P40 = dict(pair4=0, fgd=4, q_order=2, wfl=1, wpair_trid=1)

OUT_ARMS = [
    ("or_base_sp2", {}),
    ("or_lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("or_lut2z_ns_wfl1_trid1", dict(sigpoly=4, nostall=True, wfl=1, wpair_trid=1)),
    ("or_wrm2_op_sp2", dict(**OR_WR2)),
    ("or_lut2z_ns_wrm2_op", dict(sigpoly=4, nostall=True, **OR_WR2)),
    ("or_lut2z_ns_wrm2_op_wtrid", dict(sigpoly=4, nostall=True, **OR_WR2, wfl=1, wpair_trid=1)),
    ("or_lut2z_ns_ovlp_pd0", dict(sigpoly=4, nostall=True, **OR_WR2, **OR_OVLP, or_pre_defer=0)),
    ("or_lut2z_ns_ovlp_pd1", dict(sigpoly=4, nostall=True, **OR_WR2, **OR_OVLP, or_pre_defer=1)),
    ("or_lut2z_ns_ovlp_pd3", dict(sigpoly=4, nostall=True, **OR_WR2, **OR_OVLP, or_pre_defer=3)),
    ("or_lut2z_ns_xc8_mb2", dict(sigpoly=4, nostall=True, or_xc_bfp8=1, or_ln_mb=2)),
    ("or_lut2z_ns_xc8_mb2_wrm2", dict(sigpoly=4, nostall=True, or_xc_bfp8=1, or_ln_mb=2, **OR_WR2, wfl=1, wpair_trid=1)),
    ("or_lut2z_ns_xc8_mb2_ovlp", dict(sigpoly=4, nostall=True, or_xc_bfp8=1, or_ln_mb=2, **OR_WR2, **OR_OVLP, wfl=1, wpair_trid=1)),
    ("or_lut2z_ns_p40_fgd4", dict(sigpoly=4, nostall=True, **OR_P40)),
    ("or_lut2z_ns_p40_wrm2_ovlp", dict(sigpoly=4, nostall=True, **OR_P40, **OR_WR2, **OR_OVLP)),
    ("or_lut2z_ns_wrm2_r4q2c2", dict(sigpoly=4, nostall=True, **OR_WR2, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
    ("or_lut2z_ns_wrm2_r4q0c0", dict(sigpoly=4, nostall=True, **OR_WR2, ln_rfid=4, ln_qfid=0, ln_cfid=0)),
    ("or_lut2z_ns_wrm2_r2q0c0", dict(sigpoly=4, nostall=True, **OR_WR2, ln_rfid=2, ln_qfid=0, ln_cfid=0)),
    ("or_lut2z_ns_xc8_mb2_r4q2c2", dict(sigpoly=4, nostall=True, or_xc_bfp8=1, or_ln_mb=2, **OR_WR2, **OR_OVLP, wfl=1, wpair_trid=1, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
    ("or_lut2z_ns_p40_xc8_r4q2c2", dict(sigpoly=4, nostall=True, **OR_P40, or_xc_bfp8=1, or_ln_mb=2, **OR_WR2, **OR_OVLP, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
]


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
    TT.T1_OR_DROP_EPS = 0
    TT.T1_OR_FAST_COPY = 0
    TT.T1_OR_OVLP = 0
    TT.T1_OR_PRE_DEFER = 0
    TT.T1_OR_LN_MB = 0
    TT.T1_LN_RFID = None
    TT.T1_LN_QFID = None
    TT.T1_LN_CFID = None


def apply_cfg(cfg):
    reset_knobs()
    if "sigpoly" in cfg:
        TT.SIGPOLY_OV = int(cfg["sigpoly"])
    if "nostall" in cfg:
        TT.T1_PSIG_NOSTALL = bool(cfg["nostall"])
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
    if "wpair_op" in cfg:
        TT.T1_WPAIR_OP = int(cfg["wpair_op"])
    if "pair4" in cfg:
        TT.T1_PAIR4 = int(cfg["pair4"])
    if "or_xc_bfp8" in cfg:
        TT.T1_OR_XC_BFP8 = int(cfg["or_xc_bfp8"])
    if "or_wr_mode" in cfg:
        TT.T1_OR_WR_MODE = int(cfg["or_wr_mode"])
    if "or_zo_op" in cfg:
        TT.T1_OR_ZO_OP = int(cfg["or_zo_op"])
    if "or_drop_eps" in cfg:
        TT.T1_OR_DROP_EPS = int(cfg["or_drop_eps"])
    if "or_fast_copy" in cfg:
        TT.T1_OR_FAST_COPY = int(cfg["or_fast_copy"])
    if "or_ovlp" in cfg:
        TT.T1_OR_OVLP = int(cfg["or_ovlp"])
    if "or_pre_defer" in cfg:
        TT.T1_OR_PRE_DEFER = int(cfg["or_pre_defer"])
    if "or_ln_mb" in cfg:
        TT.T1_OR_LN_MB = int(cfg["or_ln_mb"])


def run_call(leg, cfg, t, ckc_lo, grid):
    apply_cfg(cfg)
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
    assert outs is not None, f"{leg} {cfg} declined"
    return list(outs)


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


def _is_fatal_hang(err_str):
    return ("TIMEOUT: device timeout" in err_str) or ("unrecoverable" in err_str)


def screen_leg(dev, leg, arms, shapes, rounds, burst, ckc_lo, grid, last_build, on_update=None):
    use_or = (leg == "out")
    keys = ("a", "b", "g_out", "z_out") if use_or else ("a", "b", "g_out")
    b_name = "or_base_sp2" if use_or else "base_sp2"
    rep = {"leg": leg, "parity": {}, "shapes": {}, "aborted_hang": False}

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
                cinfo = {"finite": finite, "rel_rms": {k: rel_rms(got[k], ref[k]) for k in keys}}
                if name == b_name:
                    base_got[case] = got
                else:
                    cinfo["vs_base_max"] = {k: round(float((got[k] - base_got[case][k]).abs().max()), 6) for k in keys}
                if last_build:
                    cinfo.update(last_build)
                pinfo[case] = cinfo
                if not finite:
                    pinfo["ok"] = False
                for o in outs:
                    ttnn.deallocate(o)
            rep["parity"][name] = pinfo
            if pinfo["ok"]:
                ok_arms.append((name, cfg))
            print(json.dumps({
                "leg": leg, "parity": name, "ok": pinfo["ok"],
                "cb": pinfo["zero_mean"].get("cb_bytes"),
                "sp": pinfo["zero_mean"].get("sigpoly"),
                "p4": pinfo["zero_mean"].get("pair4"),
                "z_a": pinfo["zero_mean"]["rel_rms"]["a"],
                "m_a": pinfo["nonzero_mean"]["rel_rms"]["a"],
                "maxd": pinfo["zero_mean"].get("vs_base_max", {}).get("a"),
            }), flush=True)
            if on_update is not None:
                on_update(rep)
        except Exception as e:
            es = f"{type(e).__name__}: {e}"
            rep["parity"][name] = {"cfg": cfg, "ok": False, "error": es}
            print(json.dumps({"leg": leg, "parity": name, "ok": False, "error": str(e)}), flush=True)
            if on_update is not None:
                on_update(rep)
            if _is_fatal_hang(es):
                rep["aborted_hang"] = True
                return rep

    for ten in list(t0_z.values()) + list(t0_m.values()):
        ttnn.deallocate(ten)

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
                es = str(e)
                print(json.dumps({"leg": leg, "shape": stag, "warm_fail": name, "error": es}), flush=True)
                if _is_fatal_hang(es):
                    rep["aborted_hang"] = True
                    return rep

        times = {name: [] for name, _ in live_arms}
        clks = {name: [] for name, _ in live_arms}
        for rnd in range(rounds):
            order = live_arms if (rnd % 2 == 0) else list(reversed(live_arms))
            for name, cfg in order:
                ms, rc = time_burst(dev, leg, cfg, t, ckc_lo, grid, burst)
                times[name].append(ms)
                clks[name].append(rc)

        for ten in t.values():
            ttnn.deallocate(ten)

        if b_name not in times or not times[b_name]:
            continue
        base_med = statistics.median(times[b_name])
        base_clks = [c for pair in clks[b_name] for c in pair if c > 0]
        base_clk = statistics.median(base_clks) if base_clks else 1350
        base_1350 = base_med * base_clk / 1350.0
        cpd = CALLS_PER_DESIGN[stag]
        ref_sd = BH69_SD_1350[stag]
        srep = {}
        for name, _ in live_arms:
            med = statistics.median(times[name])
            all_c = [c for pair in clks[name] for c in pair if c > 0]
            c_med = statistics.median(all_c) if all_c else 0
            ms_1350 = med * c_med / 1350.0 if c_med else med
            d_1350 = base_1350 - ms_1350
            srep[name] = {
                "med_ms": round(med, 4),
                "ms_1350": round(ms_1350, 4),
                "delta_1350_ms": round(d_1350, 4),
                "pct_leg_1350": round((d_1350 * 1e-3 * cpd / ref_sd) * 100.0, 2),
                "aiclk_med": int(c_med),
                "aiclk_min": int(min(all_c)) if all_c else 0,
                "samples_ms": [round(x, 4) for x in times[name]],
            }
        rep["shapes"][stag] = srep
        print(f"\n=== leg={leg} {stag} (base_sp2={base_med:.4f} ms @ {int(base_clk)} MHz = {base_1350:.4f} @1350) ===", flush=True)
        for name, v in sorted(srep.items(), key=lambda kv: kv[1]["ms_1350"]):
            print(f"  {name:30s} {v['med_ms']:7.4f} ms (@1350 {v['ms_1350']:7.4f})  d1350={v['delta_1350_ms']:+7.4f} ms  "
                  f"leg={v['pct_leg_1350']:+5.2f}%  clk={v['aiclk_med']}/{v['aiclk_min']}", flush=True)
        if on_update is not None:
            on_update(rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x4,256x32,128x128")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--burst", type=int, default=4)
    ap.add_argument("--legs", default="in,out")
    ap.add_argument("--only", default="", help="comma-separated arm filter (always keeps base)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    legs = [l.strip() for l in args.legs.split(",") if l.strip()]
    only = {s.strip() for s in args.only.split(",") if s.strip()}

    dev = T.get_device()
    ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
    ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
    grid = tuple(T.COMPUTE_GRID_MAIN)

    orig_build = TT._build_t1
    last_build = {}

    def spy(*a, **kw):
        res = orig_build(*a, **kw)
        last_build["cb_bytes"] = sum(int(c.total_size) for c in res["cbs"])
        last_build["sigpoly"] = int(res["kernels"][2].compile_time_args[4])
        last_build["pair4"] = any(d[0] == "T1_PAIR4" for d in res["kernels"][0].defines)
        return res

    TT._build_t1 = spy

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "grid": list(grid),
        "bank_bytes": T._l1_bank_bytes(),
        "base_levers_has_sig6": "trimul_sig6" in BASE_LEVERS_SP2,
        "bh69_sd_1350": BH69_SD_1350,
        "legs": {},
        "combined": {},
    }

    def flush():
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with T.levers(BASE_LEVERS_SP2):
            for leg in legs:
                all_arms = IN_ARMS if leg == "in" else OUT_ARMS
                b_name = "or_base_sp2" if leg == "out" else "base_sp2"
                arms = [a for a in all_arms if (not only or a[0] == b_name or a[0] in only)]

                def _upd(r, _leg=leg):
                    report["legs"][_leg] = r
                    flush()

                report["legs"][leg] = screen_leg(
                    dev, leg, arms, shapes, args.rounds, args.burst, ckc_lo, grid, last_build, on_update=_upd
                )
                flush()
                if report["legs"][leg].get("aborted_hang"):
                    print(f"ABORTING remaining legs after hang on leg={leg}", flush=True)
                    break

        if "in" in report["legs"] and "out" in report["legs"]:
            print("\n=== COMBINED BEST vs base_sp2 (@1350, BH69 fair_fast denominators) ===", flush=True)
            for stag in shapes:
                si = report["legs"]["in"].get("shapes", {}).get(stag, {})
                so = report["legs"]["out"].get("shapes", {}).get(stag, {})
                if not si or not so:
                    continue
                bi = max(si.items(), key=lambda kv: kv[1]["pct_leg_1350"])
                bo = max(so.items(), key=lambda kv: kv[1]["pct_leg_1350"])
                tot = round(bi[1]["pct_leg_1350"] + bo[1]["pct_leg_1350"], 2)
                report["combined"][stag] = {
                    "in_best": bi[0], "in_pct": bi[1]["pct_leg_1350"],
                    "out_best": bo[0], "out_pct": bo[1]["pct_leg_1350"],
                    "total_pct_1350": tot,
                }
                print(f"  {stag}: in={bi[0]} ({bi[1]['pct_leg_1350']:+.2f}%) + out={bo[0]} ({bo[1]['pct_leg_1350']:+.2f}%) = {tot:+.2f}%", flush=True)
    finally:
        reset_knobs()
        TT._build_t1 = orig_build
        flush()
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
