"""Blackhole tri_t1 Stage-2 screen: T1_GATH_CPU (1/2/3), c4 knob isolation, ln_rfid=4 q/c fid, and leg=out (no zpre=3)."""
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

from screen_bh_t1 import (
    BASE_LEVERS, CALLS_BOTH, CALLS_PER_DESIGN,
    C, EPS, H, apply_cfg, fp64_ref, make_inputs, rel_rms, reset_knobs,
    run_call, time_burst,
)
from screen_bh_t1_fast import BH_REF_SD, run_post_abl

IN_ARMS = [
    ("base", {}),
    ("lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("lut2z_ns_fgd4", dict(sigpoly=4, nostall=True, fgd=4)),
    ("lut2z_ns_qo2", dict(sigpoly=4, nostall=True, q_order=2)),
    ("lut2z_ns_fgd4_qo2", dict(sigpoly=4, nostall=True, fgd=4, q_order=2)),
    ("lut2z_ns_p40_fgd4_qo2", dict(sigpoly=4, nostall=True, pair4=0, fgd=4, q_order=2)),
    ("lut2z_ns_c4", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)),
    ("lut2z_ns_gcpu1", dict(sigpoly=4, nostall=True, gath_cpu=1)),
    ("lut2z_ns_gcpu2", dict(sigpoly=4, nostall=True, gath_cpu=2)),
    ("lut2z_ns_gcpu3", dict(sigpoly=4, nostall=True, gath_cpu=3)),
    ("lut2z_ns_fgd4_qo2_gc1", dict(sigpoly=4, nostall=True, fgd=4, q_order=2, gath_cpu=1)),
    ("lut2z_ns_p40_fgd4_qo2_gc1", dict(sigpoly=4, nostall=True, pair4=0, fgd=4, q_order=2, gath_cpu=1)),
    ("lut2z_ns_c4_gc1", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2, gath_cpu=1)),
    ("lut2z_ns_ln_r4_q2c2", dict(sigpoly=4, nostall=True, ln_rfid=4, ln_qfid=2, ln_cfid=2)),
    ("lut2z_ns_ln_r4_q0c0", dict(sigpoly=4, nostall=True, ln_rfid=4, ln_qfid=0, ln_cfid=0)),
    ("lut2z_ns_c4_gc1_r4q0c0", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2, gath_cpu=1, ln_rfid=4, ln_qfid=0, ln_cfid=0)),
]

# NOTE: zpre=3 intentionally excluded from OUT_ARMS (hung T1OR in Stage 1b).
OUT_ARMS = [
    ("or_base", {}),
    ("or_lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("or_lut2z_ns_p4_0", dict(sigpoly=4, nostall=True, pair4=0)),
    ("or_lut2z_ns_zil1", dict(sigpoly=4, nostall=True, zil=1)),
    ("or_lut2z_ns_fgd4", dict(sigpoly=4, nostall=True, fgd=4)),
    ("or_lut2z_ns_qo2", dict(sigpoly=4, nostall=True, q_order=2)),
    ("or_lut2z_ns_p40_fgd4_qo2", dict(sigpoly=4, nostall=True, pair4=0, fgd=4, q_order=2)),
    ("or_lut2z_ns_gcpu1", dict(sigpoly=4, nostall=True, gath_cpu=1)),
    ("or_lut2z_ns_gcpu2", dict(sigpoly=4, nostall=True, gath_cpu=2)),
    ("or_lut2z_ns_gcpu3", dict(sigpoly=4, nostall=True, gath_cpu=3)),
    ("or_lut2z_ns_wrm2", dict(sigpoly=4, nostall=True, or_wr_mode=2)),
    ("or_lut2z_ns_wrm2_op", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_xcb8", dict(sigpoly=4, nostall=True, or_xc_bfp8=1)),
    ("or_lut2z_ns_gc1_wrm2_op", dict(sigpoly=4, nostall=True, gath_cpu=1, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_p40_fgd4_qo2_gc1", dict(sigpoly=4, nostall=True, pair4=0, fgd=4, q_order=2, gath_cpu=1)),
    ("or_lut2z_ns_gc1_wrm2_op_c0", dict(sigpoly=4, nostall=True, gath_cpu=1, or_wr_mode=2, or_zo_op=1, ln_rfid=4, ln_cfid=0)),
]


def _is_fatal_hang(err_str):
    return ("TIMEOUT: device timeout" in err_str) or ("unrecoverable" in err_str)


def screen_leg_s2(dev, leg, arms, shapes, rounds, burst, ckc_lo, grid, last_build, on_update=None):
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
    ap.add_argument("--legs", default="in,out")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-post-abl", action="store_true")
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
    report = {"grid": list(grid), "bank_bytes": T._l1_bank_bytes(), "legs": {}, "post_abl": {}}

    def flush():
        out_path.write_text(json.dumps(report, indent=2) + "\n")

    try:
        with T.levers(BASE_LEVERS):
            for leg in legs:
                arms = IN_ARMS if leg == "in" else OUT_ARMS
                def _upd(r, _leg=leg):
                    report["legs"][_leg] = r
                    flush()
                report["legs"][leg] = screen_leg_s2(dev, leg, arms, shapes, args.rounds, args.burst, ckc_lo, grid, last_build, on_update=_upd)
                flush()
                if report["legs"][leg].get("aborted_hang"):
                    print(f"ABORTING remaining legs after hang on leg={leg}", flush=True)
                    break
            if not args.no_post_abl and not any(v.get("aborted_hang") for v in report["legs"].values()):
                for leg in legs:
                    if leg not in report["legs"]:
                        continue
                    p_name = "lut2z_ns_gcpu1" if leg == "in" else "or_lut2z_ns_gcpu1"
                    p_ok = report["legs"][leg].get("parity", {}).get(p_name, {}).get("ok", False)
                    if p_ok:
                        report["post_abl"][leg] = run_post_abl(
                            dev, leg, ["512x4"], dict(sigpoly=4, nostall=True, gath_cpu=1),
                            args.rounds, args.burst, ckc_lo, grid,
                        )
                        flush()
    finally:
        reset_knobs()
        TT._build_t1 = orig_build
        flush()
    print(f"WROTE {args.out}", flush=True)


if __name__ == "__main__":
    main()
