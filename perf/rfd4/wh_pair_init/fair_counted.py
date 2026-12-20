"""Run perf/rfd4/fair/run.py with optional `--fast` and print `rfd4_pair_init` invocation telemetry.

Logs:
- `WH_PAIR_INIT_MODE fast=<0|1>`
- `PAIR_INIT_COUNTS {"called": ..., "served": ..., "declined": ..., "dtypes": ..., "shapes": ..., "has_mask": ...}`
"""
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

from tt_bio import rfd4_pair_init as PI  # noqa: E402
from tt_bio.rfd4 import pair as PAIR  # noqa: E402

counts = {
    "called": 0,
    "served": 0,
    "declined": 0,
    "dtypes": {},
    "shapes": {},
    "has_mask": {"true": 0, "false": 0},
    "palette_fallback_to_proj": 0,
}

_orig_pair_init = PI.rfd4_pair_init


def _counted_pair_init(*a, **k):
    counts["called"] += 1
    out = _orig_pair_init(*a, **k)
    if out is None:
        counts["declined"] += 1
    else:
        counts["served"] += 1
        dt = str(k.get("out_dtype", getattr(out, "dtype", "?")))
        counts["dtypes"][dt] = counts["dtypes"].get(dt, 0) + 1
        sh = "x".join(str(int(d)) for d in out.shape)
        counts["shapes"][sh] = counts["shapes"].get(sh, 0) + 1
        mk = "true" if k.get("has_mask", True) else "false"
        counts["has_mask"][mk] += 1
    return out


_orig_build_const = PAIR.PairSplit._build_constant


def _counted_build_const(self, batch, parts=None):
    c = _orig_build_const(self, batch, parts=parts)
    if self.use_rfd4_pair_init and c.palette is None:
        counts["palette_fallback_to_proj"] += 1
    return c


PI.rfd4_pair_init = _counted_pair_init
PAIR.PairSplit._build_constant = _counted_build_const


def _report():
    print(f"WH_PAIR_INIT_MODE fast={int(fast)}", flush=True)
    print(f"PAIR_INIT_COUNTS {json.dumps(counts, sort_keys=True)}", flush=True)


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
