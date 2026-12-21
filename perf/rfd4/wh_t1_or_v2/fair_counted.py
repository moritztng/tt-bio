"""Run perf/rfd4/fair/run.py with optional `--fast`, `--cfg-json`, and T1OR invocation telemetry."""
import atexit
import json
import runpy
import sys
from pathlib import Path

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

args = sys.argv[1:]
fast = False
cfg_json = None
clean = []
i = 0
while i < len(args):
    a = args[i]
    if a == "--fast":
        fast = True
    elif a == "--cfg-json":
        i += 1
        cfg_json = args[i]
    else:
        clean.append(a)
    i += 1

if fast:
    from tt_bio.tenstorrent import set_fast_mode
    set_fast_mode(True)

from tt_bio import outer_residual as OR, trimul_tail as TT  # noqa: E402

applied_cfg = {}
if cfg_json:
    applied_cfg = json.loads(cfg_json)
    for k, v in applied_cfg.items():
        if not hasattr(TT, k):
            raise ValueError(f"Unknown trimul_tail knob: {k}")
        setattr(TT, k, v)

or_counts = {"called": 0, "served": 0, "declined": 0}
_orig_or = OR.outer_residual


def _counted_or(*a, **k):
    or_counts["called"] += 1
    out = _orig_or(*a, **k)
    or_counts["declined" if out is None else "served"] += 1
    return out


OR.outer_residual = _counted_or


def _report():
    print(f"WH_T1_OR_V2_MODE fast={int(fast)} cfg={json.dumps(applied_cfg, sort_keys=True)}", flush=True)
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
