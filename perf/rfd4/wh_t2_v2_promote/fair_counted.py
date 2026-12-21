"""Run perf/rfd4/fair/run.py with optional `--fast` and print WH `trimul_t2pk` + `t2_sig_lut2` telemetry."""
import atexit
import json
import runpy
import sys
from pathlib import Path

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
    "builds": [],
}

_orig_fused = TT.fused_tail_ln
_orig_build = TT._build_t2


def _counted_fused(x, ln_w, ln_b, wp, g, resid, *a, **k):
    counts["fused_called"] += 1
    zdt = str(getattr(resid, "dtype", "?"))
    no_gb = bool(k.get("no_gb", False))
    retile = k.get("xcm") is not None
    if "BFLOAT16" in zdt:
        counts["bf16_z_calls"] += 1
        if no_gb:
            counts["bf16_z_no_gb_calls"] += 1
    elif "BFLOAT8_B" in zdt:
        counts["bfp8_z_calls"] += 1
    if no_gb:
        counts["no_gb_calls"] += 1
    if retile:
        counts["retile_calls"] += 1
    sp = str(TT._sigpoly(True, t2=True, resid=resid, retile=retile))
    counts["sigpoly_counts"][sp] = counts["sigpoly_counts"].get(sp, 0) + 1
    out = _orig_fused(x, ln_w, ln_b, wp, g, resid, *a, **k)
    if out is not None:
        counts["fused_served"] += 1
    return out


def _counted_build(*a, **k):
    resid = a[5]
    retile = k.get("retile_in") is not None
    counts["builds"].append({
        "mb": int(a[8][0]),
        "sbw": int(a[8][4]),
        "ln_batch": bool(k.get("ln_batch", False)),
        "ln_fused": int(k.get("ln_fused", 0)),
        "retile_in": k.get("retile_in"),
        "retile_batch": bool(k.get("retile_batch", False)),
        "rt_alias": bool(k.get("rt_alias", False)),
        "mr_alias": bool(k.get("mr_alias", False)),
        "xc_p_alias": bool(k.get("xc_p_alias", False)),
        "no_gb": bool(k.get("no_gb", False)),
        "zdt": str(getattr(resid, "dtype", "?")),
        "sigpoly": int(TT._sigpoly(True, t2=True, resid=resid, retile=retile)),
        "mm_fid": str(TT.t2_mm_fid(int(a[3].shape[-2]) // 32, int(a[3].shape[-1]) // 32, False)),
    })
    return _orig_build(*a, **k)


TT.fused_tail_ln = _counted_fused
TT._build_t2 = _counted_build


def _dump():
    print("T2_V2_COUNTS", json.dumps(counts, sort_keys=True), flush=True)


atexit.register(_dump)
print(f"WH_T2_V2_PROMOTE_MODE fast={int(fast)}", flush=True)
sys.argv = [str(Path(__file__).resolve().parents[1] / "fair" / "run.py")] + clean
runpy.run_path(sys.argv[0], run_name="__main__")
