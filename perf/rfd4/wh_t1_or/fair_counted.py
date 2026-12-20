"""Run perf/rfd4/fair/run.py with optional `--fast` and print T1OR invocation telemetry."""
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


def _report():
    print(f"WH_T1_OR_MODE fast={int(fast)}", flush=True)
    print(
        "T1_OR_COUNTS "
        + json.dumps(
            {
                "t1_or_stats": list(TT.T1_OR_STATS),
                "t1_stats": list(TT.T1_STATS),
                "or_counts": or_counts,
            },
            sort_keys=True,
        ),
        flush=True,
    )


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
