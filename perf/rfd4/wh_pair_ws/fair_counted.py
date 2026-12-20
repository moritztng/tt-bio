"""Run perf/rfd4/fair/run.py with optional `--fast` and print `pair_block_lofi_h2` invocation telemetry.

Logs:
- `WH_PAIR_WS_MODE fast=<0|1>`
- `PAIR_WS_COUNTS {"called": ..., "lofi_h2": ..., "other": ..., "pb": ..., "fidelities": ..., "aux_fidelities": ..., "dtypes": ..., "shapes": ...}`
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

from tt_bio import pair_swiglu_ws as W  # noqa: E402

counts = {
    "called": 0,
    "lofi_h2": 0,
    "other": 0,
    "pb": 0,
    "act8": 0,
    "fidelities": {},
    "aux_fidelities": {},
    "dtypes": {},
    "shapes": {},
}

_orig_pair_relu = W.pair_relu


def _counted_pair_relu(x, *a, **k):
    counts["called"] += 1
    if k.get("ln_pb_fast"):
        counts["lofi_h2"] += 1
    else:
        counts["other"] += 1
    if k.get("pb") is not None:
        counts["pb"] += 1
    if k.get("act8"):
        counts["act8"] += 1
    fid = str(k.get("fidelity", "?"))
    counts["fidelities"][fid] = counts["fidelities"].get(fid, 0) + 1
    afid = str(k.get("aux_fidelity", "None"))
    counts["aux_fidelities"][afid] = counts["aux_fidelities"].get(afid, 0) + 1
    dt = str(getattr(x, "dtype", "?"))
    counts["dtypes"][dt] = counts["dtypes"].get(dt, 0) + 1
    sh = "x".join(str(int(d)) for d in x.shape)
    counts["shapes"][sh] = counts["shapes"].get(sh, 0) + 1
    return _orig_pair_relu(x, *a, **k)


W.pair_relu = _counted_pair_relu


def _report():
    print(f"WH_PAIR_WS_MODE fast={int(fast)}", flush=True)
    print(f"PAIR_WS_COUNTS {json.dumps(counts, sort_keys=True)}", flush=True)


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
