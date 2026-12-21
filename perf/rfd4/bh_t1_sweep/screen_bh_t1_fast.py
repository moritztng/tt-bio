"""Fast Blackhole tri_t1 Stage-1b screen (no T1_PROF hang, includes combos + post-lut2z ABL).

Measures:
  1. leg=in  (plain tri_in) on 512x4, 256x32, 128x128
  2. leg=out (T1OR v2 rb=2, pj0, xc0) on 512x4, 256x32, 128x128
  3. Post-lut2z_ns T1_ABL on 512x4 (in & out)
  4. Quick ln_batch=2 test on tri_in (bypassing stale default-arg L1 check in t1_eligible)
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

from screen_bh_t1 import (
    BASE_LEVERS, BH_PAIR_WS_SD, CALLS_BOTH, CALLS_PER_DESIGN,
    C, EPS, H, apply_cfg, fp64_ref, make_inputs, rel_rms, reset_knobs,
    run_call, sample_clk, time_burst,
)

# Clean BH_61 reference s/d @1350 from state/rfn/BH-FLOOR2.md.
BH_REF_SD = {"512x4": 10.6547, "256x32": 2.6330, "128x128": 0.6866}

IN_ARMS = [
    ("base", {}),
    ("lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("lut2z_ns_p4_0", dict(sigpoly=4, nostall=True, pair4=0)),
    ("lut2z_ns_zil1", dict(sigpoly=4, nostall=True, zil=1)),
    ("lut2z_ns_zp3", dict(sigpoly=4, nostall=True, zpre=3)),
    ("lut2z_ns_wfl1", dict(sigpoly=4, nostall=True, wfl=1)),
    ("lut2z_ns_wtrid", dict(sigpoly=4, nostall=True, wpair_trid=1)),
    ("lut2z_ns_gfl4", dict(sigpoly=4, nostall=True, gout_fl=4)),
    ("lut2z_ns_ln_r0", dict(sigpoly=4, nostall=True, ln_rfid=0)),
    ("lut2z_ns_ln_q0c0", dict(sigpoly=4, nostall=True, ln_rfid=0, ln_qfid=0, ln_cfid=0)),
    ("lut2z_ns_ln_q2c2", dict(sigpoly=4, nostall=True, ln_rfid=0, ln_qfid=2, ln_cfid=2)),
    ("lut2z_ns_lnb2", dict(sigpoly=4, nostall=True, ln_batch=2)),
    ("lut2z_ns_p4_0_lnb2", dict(sigpoly=4, nostall=True, pair4=0, ln_batch=2)),
    ("lut2z_ns_c1", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1, gout_fl=4)),
    ("lut2z_ns_c2", dict(sigpoly=4, nostall=True, pair4=0, zil=1, wfl=1, wpair_trid=1, gout_fl=4)),
    ("lut2z_ns_c3", dict(sigpoly=4, nostall=True, pair4=0, zil=1, wfl=1, wpair_trid=1, gout_fl=4, ln_rfid=0, ln_qfid=0, ln_cfid=0)),
    ("lut2z_ns_c4", dict(sigpoly=4, nostall=True, pair4=0, zpre=3, fgd=4, wfl=1, wpair_trid=1, gout_fl=4, q_order=2)),
    ("lut2z_ns_c5", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1, gout_fl=4, ln_rfid=0, ln_qfid=0, ln_cfid=0)),
]

OUT_ARMS = [
    ("or_base", {}),
    ("or_lut2z_ns", dict(sigpoly=4, nostall=True)),
    ("or_lut2z_ns_p4_0", dict(sigpoly=4, nostall=True, pair4=0)),
    ("or_lut2z_ns_zil1", dict(sigpoly=4, nostall=True, zil=1)),
    ("or_lut2z_ns_zp3", dict(sigpoly=4, nostall=True, zpre=3)),
    ("or_lut2z_ns_xcb8", dict(sigpoly=4, nostall=True, or_xc_bfp8=1)),
    ("or_lut2z_ns_p4_0_xcb8", dict(sigpoly=4, nostall=True, pair4=0, or_xc_bfp8=1)),
    ("or_lut2z_ns_wrm2", dict(sigpoly=4, nostall=True, or_wr_mode=2)),
    ("or_lut2z_ns_wrm2_op", dict(sigpoly=4, nostall=True, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_wfl1", dict(sigpoly=4, nostall=True, wfl=1)),
    ("or_lut2z_ns_wtrid", dict(sigpoly=4, nostall=True, wpair_trid=1)),
    ("or_lut2z_ns_ln_r0", dict(sigpoly=4, nostall=True, ln_rfid=0)),
    ("or_lut2z_ns_ln_r0c0", dict(sigpoly=4, nostall=True, ln_rfid=0, ln_cfid=0)),
    ("or_lut2z_ns_c1", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1)),
    ("or_lut2z_ns_c2", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1, or_wr_mode=2, or_zo_op=1)),
    ("or_lut2z_ns_c3", dict(sigpoly=4, nostall=True, zil=1, wfl=1, wpair_trid=1, or_wr_mode=2, or_zo_op=1, ln_rfid=0, ln_cfid=0)),
    ("or_lut2z_ns_c4", dict(sigpoly=4, nostall=True, pair4=0, or_xc_bfp8=1, zil=1, wfl=1, wpair_trid=1, or_wr_mode=2, or_zo_op=1, ln_rfid=0, ln_cfid=0)),
    ("or_lut2z_ns_c5", dict(sigpoly=4, nostall=True, or_xc_bfp8=1, zil=1, wfl=1, wpair_trid=1, or_wr_mode=2, or_zo_op=1, ln_rfid=0, ln_cfid=0)),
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


def run_post_abl(dev, leg, shapes, base_cfg, rounds, burst, ckc_lo, grid):
    out = {}
    for stag in shapes:
        n_s, b_s = stag.split("x")
        S, B = int(n_s), int(b_s)
        t, _ = make_inputs(dev, B, S, mean=0.0, std=0.5, seed=1234)
        live = []
        for label, bit in ABL_BITS:
            try:
                cfg = dict(base_cfg, abl=bit)
                outs = run_call(leg, cfg, t, ckc_lo, grid)
                ttnn.synchronize_device(dev)
                for o in outs:
                    ttnn.deallocate(o)
                live.append((label, bit))
            except Exception as e:
                print(f"  ABL {leg} {label} fail: {e}", flush=True)
        times = {l: [] for l, _ in live}
        clks = {l: [] for l, _ in live}
        for rnd in range(rounds):
            order = live if (rnd % 2 == 0) else list(reversed(live))
            for label, bit in order:
                ms, rc = time_burst(dev, leg, dict(base_cfg, abl=bit), t, ckc_lo, grid, burst)
                times[label].append(ms)
                clks[label].append(rc)
        for ten in t.values():
            ttnn.deallocate(ten)
        base_med = statistics.median(times["full"])
        base_clks = [c for p in clks["full"] for c in p if c > 0]
        base_clk = statistics.median(base_clks) if base_clks else 1350
        base_1350 = base_med * base_clk / 1350.0
        srep = {}
        print(f"\n=== POST-LUT2Z ABL leg={leg} {stag} (full={base_med:.4f} ms @ {int(base_clk)} MHz = {base_1350:.4f} @1350) ===", flush=True)
        for label, bit in live:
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


def screen_leg_fast(dev, leg, arms, shapes, rounds, burst, ckc_lo, grid, last_build, on_update=None):
    use_or = (leg == "out")
    keys = ("a", "b", "g_out", "z_out") if use_or else ("a", "b", "g_out")
    b_name = "or_base" if use_or else "base"
    rep = {"leg": leg, "parity": {}, "shapes": {}}

    # Temporarily bypass t1_eligible's stale default-arg L1 check for ln_batch=2 probe ONLY
    orig_elig = TT.t1_eligible
    def elig_probe(*args, **kwargs):
        if TT.T1_LN_BATCH:
            saved = TT.T1_LN_BATCH
            TT.T1_LN_BATCH = False
            try:
                return orig_elig(*args, **kwargs)
            finally:
                TT.T1_LN_BATCH = saved
        return orig_elig(*args, **kwargs)

    TT.t1_eligible = elig_probe
    try:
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
            except Exception as e:
                rep["parity"][name] = {"cfg": cfg, "ok": False, "error": f"{type(e).__name__}: {e}"}
                print(json.dumps({"leg": leg, "parity": name, "ok": False, "error": str(e)}), flush=True)

        for ten in list(t0_z.values()) + list(t0_m.values()):
            ttnn.deallocate(ten)

        # 2. Interleaved timing across shapes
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
                print(f"  {name:24s} {v['med_ms']:7.4f} ms (@1350 {v['ms_1350']:7.4f})  d1350={v['delta_1350_ms']:+7.4f} ms  "
                      f"leg={v['pct_leg_1350']:+5.2f}%  both={v['pct_if_both_1350']:+5.2f}%  clk={v['aiclk_med']}/{v['aiclk_min']}",
                      flush=True)
            if on_update is not None:
                on_update(rep)
    finally:
        TT.t1_eligible = orig_elig
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", default="512x4,256x32,128x128")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--burst", type=int, default=4)
    ap.add_argument("--legs", default="in,out")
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
        return res
    TT._build_t1 = spy

    shapes = [s.strip() for s in A.shapes.split(",") if s.strip()]
    legs = [l.strip() for l in A.legs.split(",") if l.strip()]
    report = {"grid": list(grid), "bank_bytes": T._l1_bank_bytes(), "legs": {}, "post_abl": {}}
    out_p = Path(A.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    def flush_report():
        out_p.write_text(json.dumps(report, indent=2) + "\n")
    with T.levers(BASE_LEVERS):
        for leg in legs:
            arms = IN_ARMS if leg == "in" else OUT_ARMS
            def _upd(leg_rep, _leg=leg):
                report["legs"][_leg] = leg_rep
                flush_report()
            report["legs"][leg] = screen_leg_fast(dev, leg, arms, shapes, A.rounds, A.burst, ckc_lo, grid, last_build, on_update=_upd)
            flush_report()
            report["post_abl"][leg] = run_post_abl(dev, leg, ["512x4"], dict(sigpoly=4, nostall=True), rounds=3, burst=A.burst, ckc_lo=ckc_lo, grid=grid)
            flush_report()

    reset_knobs()
    flush_report()
    print(f"WROTE {A.out}", flush=True)


if __name__ == "__main__":
    main()
