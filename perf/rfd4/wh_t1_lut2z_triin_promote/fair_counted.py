"""Run perf/rfd4/fair/run.py with optional `--fast` and T1 build/sigpoly telemetry."""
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

from tt_bio import outer_residual as OR, trimul_tail as TT  # noqa: E402

or_counts = {"called": 0, "served": 0, "declined": 0}
_orig_or = OR.outer_residual


def _counted_or(*a, **k):
    or_counts["called"] += 1
    out = _orig_or(*a, **k)
    or_counts["declined" if out is None else "served"] += 1
    return out


OR.outer_residual = _counted_or

t1_builds = []
_orig_build_t1 = TT._build_t1


def _counted_build_t1(x, *a, **kw):
    opts = kw.get("opts")
    outer_res = kw.get("outer_res")
    sigpoly_ov = kw.get("sigpoly_ov")
    sp_sig = TT._sigpoly(True, allow_lut2z=True) if sigpoly_ov is None else int(sigpoly_ov)
    entry = _orig_build_t1(x, *a, **kw)
    t1_builds.append({
        "shape": [int(d) for d in x.shape],
        "dtype": str(x.dtype),
        "t1_or": outer_res is not None,
        "sp_sig": sp_sig,
        "nostall": bool(opts[6]) if opts and len(opts) >= 7 else None,
        "fgd": int(opts[10]) if opts and len(opts) >= 11 else None,
        "pair4": bool(kw.get("pair4")),
        "wpair": int(kw.get("wpair") or 0),
        "stats": a[11] is not None if len(a) > 11 else False,
    })
    return entry


TT._build_t1 = _counted_build_t1


def _report():
    print(f"WH_T1_LUT2Z_TRIIN_PROMOTE_MODE fast={int(fast)}", flush=True)
    print(
        "T1_LUT2Z_PROMOTE_COUNTS "
        + json.dumps(
            {
                "t1_or_stats": list(TT.T1_OR_STATS),
                "t1_stats": list(TT.T1_STATS),
                "or_counts": or_counts,
                "t1_builds": t1_builds,
            },
            sort_keys=True,
        ),
        flush=True,
    )


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
