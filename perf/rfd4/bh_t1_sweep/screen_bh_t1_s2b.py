"""Blackhole tri_t1 Stage-2b screen: complete leg=out (T1OR v2 + WH-ported ovlp/fast_copy/drop_eps)
plus missing pair4=1 write-pipeline and r4q2c2 combos on leg=in.

Runs --legs out,in by default (leg=out first, no zpre=3 on out, no T1_GATH_CPU).
"""
import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parents[3]))
sys.path.append(str(Path(__file__).resolve().parents[2]))

from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
import torch
import ttnn
from tt_bio import tenstorrent as T, trimul_tail as TT, mm_generic as MG
from tt_bio.rfd4.trunk import compute_kernel_config

from screen_bh_t1 import (
    BASE_LEVERS, CALLS_BOTH, CALLS_PER_DESIGN,
    C, EPS, H, apply_cfg as _base_apply_cfg, fp64_ref, make_inputs, rel_rms,
    reset_knobs as _base_reset_knobs, run_call, time_burst,
)
from screen_bh_t1_fast import BH_REF_SD

# No zpre=3 on OUT_ARMS (hung T1OR in Stage 1b). All arms keep BH T1OR v2 base (rb=2, pj_dbl=0, xc_bfp8=0).
OUT_ARMS = [
    ("or_base", {}),
    ("or_lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("or_lut2z_ns_p40", dict(sigpoly=4, nostall=True, pair4=0)),
    ("or_lut2z_ns_zil1", dict(sigpoly=4, nostall=True, zil=1)),
    ("or_lut2z_ns_fgd4", dict(sigpoly=4, nostall=True, fgd=4)),
    ("or_lut2z_ns_wrm2_op", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_wfl1_trid1", dict(sigpoly=4, nostall=True, wfl=1, wpair_trid=1)),
    ("or_lut2z_ns_p40_fgd4_qo2", dict(sigpoly=4, nostall=True, pair4=0, fgd=4, q_order=2)),
    ("or_lut2z_ns_ovlp", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1, or_drop_eps=1, or_fast_copy=1, or_ovlp=1)),
    ("or_lut2z_ns_wrm2_op_r4q2c2", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
]

IN_ARMS = [
    ("base", {}),
    ("lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("lut2z_ns_c4", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)),
    ("lut2z_ns_c4_r4q2c2", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
    ("lut2z_ns_p1_pipe", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)),
    ("lut2z_ns_p1_fgd4_z2_pipe", dict(sigpoly=4, nostall=True, fgd=4, zpre=2, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)),
]


def reset_knobs():
    _base_reset_knobs()
    TT.T1_OR_DROP_EPS = 0
    TT.T1_OR_FAST_COPY = 0
    TT.T1_OR_OVLP = 0
    TT.T1_OR_PRE_DEFER = 0
    TT.T1_OR_LN_MB = 0


def apply_cfg(cfg):
    reset_knobs()
    _base_apply_cfg(cfg)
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


def _run_call(leg, cfg, t, ckc_lo, grid):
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


def _time_burst(dev, leg, cfg, t, ckc_lo, grid, burst):
    import screen_bh_t1 as _s1
    orig = _s1.run_call
    _s1.run_call = _run_call
    try:
        return time_burst(dev, leg, cfg, t, ckc_lo, grid, burst)
    finally:
        _s1.run_call = orig


def _is_fatal_hang(err_str):
    return ("TIMEOUT: device timeout" in err_str) or ("unrecoverable" in err_str)


def screen_leg_s2b(dev, leg, arms, shapes, rounds, burst, ckc_lo, grid, last_build, on_update=None):
    use_or = (leg == "out")
    keys = ("a", "b", "g_out", "z_out") if use_or else ("a", "b", "g_out")
    b_name = "or_base" if use_or else "base"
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
                outs = _run_call(leg, cfg, t, ckc_lo, grid)
                ttnn.synchronize_device(dev)
                got = {k: ttnn.to_torch(outs[i]).float() for i, k in enumerate(keys)}
                finite = all(bool(torch.isfinite(v).all()) for v in got.values())
                cinfo = {"finite": finite, "rel_rms": {k: rel_rms(got[k], ref[k]) for k in keys}}
                if name == b_name:
                    base_got[case] = got
                else:
                    cinfo["vs_base_max"] = {k: round(float((got[k] - base_got[case][k]).abs().max()), 6) for k in keys}
                if last_build:
                    cinfo["cb_bytes"] = last_build.get("cb_bytes")
                    cinfo["sigpoly"] = last_build.get("sigpoly")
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
                outs = _run_call(leg, cfg, t, ckc_lo, grid)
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
                ms, rc = _time_burst(dev, leg, cfg, t, ckc_lo, grid, burst)
                times[name].append(ms)
                clks[name].append(rc)

        for ten in t.values():
            ttnn.deallocate(ten)

        base_med = statistics.median(times[b_name])
        base_clks = [c for pair in clks[b_name] for c in pair if c > 0]
        base_clk = statistics.median(base_clks) if base_clks else 1350
        base_1350 = base_med * base_clk / 1350.0
        cpd = CALLS_PER_DESIGN[stag]
        cpd_b = CALLS_BOTH[stag]
        ref_sd = BH_REF_SD[stag]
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
                "pct_if_both_1350": round((d_1350 * 1e-3 * cpd_b / ref_sd) * 100.0, 2),
                "aiclk_med": int(c_med),
                "aiclk_min": int(min(all_c)) if all_c else 0,
            }
        rep["shapes"][stag] = srep
        print(f"\n=== leg={leg} {stag} (base={base_med:.4f} ms @ {int(base_clk)} MHz = {base_1350:.4f} @1350) ===", flush=True)
        for name, v in sorted(srep.items(), key=lambda kv: kv[1]["ms_1350"]):
            print(f"  {name:28s} {v['med_ms']:7.4f} ms (@1350 {v['ms_1350']:7.4f})  d1350={v['delta_1350_ms']:+7.4f} ms  "
                  f"leg={v['pct_leg_1350']:+5.2f}%  both={v['pct_if_both_1350']:+5.2f}%  clk={v['aiclk_med']}/{v['aiclk_min']}",
                  flush=True)
        if on_update is not None:
            on_update(rep)
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x4,256x32,128x128")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--burst", type=int, default=4)
    ap.add_argument("--legs", default="out,in")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    shapes = [s.strip() for s in args.shapes.split(",") if s.strip()]
    legs = [s.strip() for s in args.legs.split(",") if s.strip()]

    dev = T.get_device()
    ckc_base = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
    ckc_lo = (ttnn.MathFidelity.LoFi,) + ckc_base[1:]
    grid = tuple(T.COMPUTE_GRID_MAIN)
    if grid != (11, 10):
        print(f"WARN: grid={grid} != (11, 10)", flush=True)

    orig_build = TT._build_t1
    last_build = {}

    def spy(*a, **kw):
        res = orig_build(*a, **kw)
        last_build["cb_bytes"] = sum(int(c.total_size) for c in res["cbs"])
        last_build["sigpoly"] = int(res["kernels"][2].compile_time_args[4])
        return res

    TT._build_t1 = spy

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    report = {"grid": list(grid), "bank_bytes": T._l1_bank_bytes(), "legs": {}, "combined": {}}

    def flush():
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with T.levers(BASE_LEVERS):
            for leg in legs:
                arms = IN_ARMS if leg == "in" else OUT_ARMS

                def _upd(r, _leg=leg):
                    report["legs"][_leg] = r
                    flush()

                report["legs"][leg] = screen_leg_s2b(
                    dev, leg, arms, shapes, args.rounds, args.burst, ckc_lo, grid, last_build, on_update=_upd
                )
                flush()
                if report["legs"][leg].get("aborted_hang"):
                    print(f"ABORTING remaining legs after hang on leg={leg}", flush=True)
                    break
        if "in" in report["legs"] and "out" in report["legs"]:
            print("\n=== COMBINED BEST (in + out @1350) ===", flush=True)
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
