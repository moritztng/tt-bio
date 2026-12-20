"""Run perf/rfd4/fair/run.py with optional `--fast` and print combined WH promotion telemetry.

Logs:
- `TOKBLOCK_COUNTS MM_GRES=[r,d] GATE_RES=n POST_RMS=n MM_GATE=[r,d]`
- `OR_COUNTS stats_off=n stats_on=n seen=[...]`
- `T1_BUILD_SUMMARY total=n pair4_true=n pair4_false=n gwr2=n`
"""
import atexit
import json
import runpy
import sys
from pathlib import Path

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

# Strip `--fast` before passing argv to fair/run.py.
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

from tt_bio import mm_gate  # noqa: E402
from tt_bio import mm_gres  # noqa: E402
from tt_bio import outer_residual as OR  # noqa: E402
from tt_bio import rms_adaln as ra  # noqa: E402
from tt_bio import trimul_tail as TT  # noqa: E402
from tt_bio.rfd4 import gate_res_fused as gr  # noqa: E402

gr_calls = [0]
_orig_gr = gr.gate_res_packed


def _counted_gr(*a, **k):
    gr_calls[0] += 1
    return _orig_gr(*a, **k)


post_rms = [0]
_orig_ra = ra.rms_adaln_bcast_sep


def _counted_ra(*a, **k):
    out = _orig_ra(*a, **k)
    post_rms[0] += bool(k.get("post_rms")) and out is not None
    return out


or_counts = {"stats_off": 0, "stats_on": 0, "builds": []}
_orig_or_build = OR._build


def _counted_or_build(z, pi, pj4, out, lo, device, stats=None, eps=None, params=None):
    p = params if params is not None else OR._resolve_params(stats is not None)
    key = "stats_on" if stats is not None else "stats_off"
    or_counts[key] += 1
    or_counts["builds"].append({
        "stats": stats is not None,
        "dtype": str(z.dtype),
        "shape": [int(d) for d in z.shape],
        **p,
    })
    return _orig_or_build(z, pi, pj4, out, lo, device, stats=stats, eps=eps, params=params)


t1_counts = {"total": 0, "pair4_true": 0, "pair4_false": 0, "wpair": {}}
_orig_build_t1 = TT._build_t1


def _counted_build_t1(*a, **k):
    t1_counts["total"] += 1
    wp = int(k.get("wpair", 0) or 0)
    t1_counts["wpair"][str(wp)] = t1_counts["wpair"].get(str(wp), 0) + 1
    p4 = bool(k.get("pair4", False))
    t1_counts["pair4_true" if p4 else "pair4_false"] += 1
    return _orig_build_t1(*a, **k)


gr.gate_res_packed = _counted_gr
ra.rms_adaln_bcast_sep = _counted_ra
OR._build = _counted_or_build
TT._build_t1 = _counted_build_t1


def _report():
    print(f"WH_PROMOTE_MODE fast={int(fast)}", flush=True)
    print(
        f"TOKBLOCK_COUNTS MM_GRES={mm_gres.STATS} GATE_RES={gr_calls[0]} POST_RMS={post_rms[0]} MM_GATE={mm_gate.STATS}",
        flush=True,
    )
    print(f"OR_COUNTS {json.dumps(or_counts, sort_keys=True)}", flush=True)
    print(f"T1_BUILD_SUMMARY {json.dumps(t1_counts, sort_keys=True)}", flush=True)


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
