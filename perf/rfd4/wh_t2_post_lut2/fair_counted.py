"""Run perf/rfd4/fair/run.py with optional `--fast` and print WH `trimul_t2pk` + `t2_wh_h3_m4` telemetry."""
import atexit
import json
import runpy
import sys

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

args = sys.argv[1:]
fast = False
clean = []
for a in args:
    if a == "--fast":
        fast = True
    else:
        clean.append(a)
if fast:
    from tt_bio.tenstorrent import set_fast_mode
    set_fast_mode(True)

from tt_bio import trimul_tail as TT  # noqa: E402

counts = {
    "fused_called": 0,
    "fused_served": 0,
    "no_gb_calls": 0,
    "bf16_z_calls": 0,
    "bfp8_z_calls": 0,
    "bf16_z_no_gb_calls": 0,
    "retile_calls": 0,
    "sigpoly_counts": {},
    "mm_fid_counts": {},
    "builds": [],
}

_orig_fused = TT.fused_tail_ln
_orig_build = TT._build_t2


def _counted_fused(x, ln_w, ln_b, wp, g, resid, *a, **k):
    counts["fused_called"] += 1
    zdt = str(getattr(resid, "dtype", "?"))
    no_gb = bool(k.get("no_gb", False))
    xcm = k.get("xcm")
    if "BFLOAT16" in zdt:
        counts["bf16_z_calls"] += 1
        if no_gb:
            counts["bf16_z_no_gb_calls"] += 1
    elif "BFLOAT8_B" in zdt:
        counts["bfp8_z_calls"] += 1
    if no_gb:
        counts["no_gb_calls"] += 1
    if xcm is not None:
        counts["retile_calls"] += 1
    sp = str(TT._sigpoly(True, t2=True, resid=resid, retile=xcm is not None))
    counts["sigpoly_counts"][sp] = counts["sigpoly_counts"].get(sp, 0) + 1
    kt, nt = int(wp.shape[-2]) // 32, int(wp.shape[-1]) // 32
    mf = str(TT.t2_mm_fid(kt, nt, False, resid=resid, retile=xcm))
    counts["mm_fid_counts"][mf] = counts["mm_fid_counts"].get(mf, 0) + 1
    out = _orig_fused(x, ln_w, ln_b, wp, g, resid, *a, **k)
    if out is not None:
        counts["fused_served"] += 1
    return out


def _counted_build(*a, **k):
    resid = a[5]
    retile = k.get("retile")
    kt, nt = int(a[3].shape[-2]) // 32, int(a[3].shape[-1]) // 32
    counts["builds"].append({
        "mb": int(a[8][0]),
        "sbw": int(a[8][4]),
        "ln_batch": bool(k.get("ln_batch", False)),
        "ln_fused": int(k.get("ln_fused", 0)),
        "retile_in": k.get("retile_in"),
        "retile_batch": bool(k.get("retile_batch", False)),
        "rt_alias": bool(k.get("rt_alias", False)),
        "drop_var": bool(k.get("drop_var", False)),
        "mr_alias": bool(k.get("mr_alias", False)),
        "xc_p_alias": bool(k.get("xc_p_alias", False)),
        "no_gb": bool(k.get("no_gb", False)),
        "pace": list(k.get("pace", (0, 0, 0))),
        "zdt": str(getattr(resid, "dtype", "?")),
        "sigpoly": int(TT._sigpoly(True, t2=True, resid=resid, retile=retile is not None)),
        "mm_fid": str(TT.t2_mm_fid(kt, nt, False, resid=resid, retile=retile)),
    })
    return _orig_build(*a, **k)


TT.fused_tail_ln = _counted_fused
TT._build_t2 = _counted_build
atexit.register(lambda: print("T2_POST_LUT2_COUNTS " + json.dumps(counts, sort_keys=True), flush=True))

sys.argv = ["perf/rfd4/fair/run.py"] + clean
runpy.run_path("perf/rfd4/fair/run.py", run_name="__main__")
