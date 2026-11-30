#!/usr/bin/env python3
"""Run a harness and list every `ttnn.linear` that ttnn plans itself, with the drain block ttnn picks for it.

    python perf/spd/linear_drain_census.py perf/of3_4xpd/xmodel_ab.py --model mol1 --size 544 ...

`ttnn.linear(core_grid=...)` on a tall operand drains ceil(m_tiles / cores) rows a core in the largest divisor pair
of (rows, n_tiles) that fits L1. Where the row count has no small factor that is a column of 1-tile-wide blocks, 5x
slow per call (perf/spd/pair_proj_sweep.py). `_pair_proj_linear` no longer takes that plan; this finds who else does.
Per operand signature: calls, synced seconds, and the drain block as `tt_bio.tenstorrent._ttnn_1d_drain` prices it
for bf16 operands. A signature whose drain is `h x 1` or `1 x w` with seconds worth having is the next call site.
"""
import atexit, collections, json, runpy, sys, time
from math import prod
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
import ttnn  # noqa: E402
from tt_bio import tenstorrent as tt  # noqa: E402

SIG = collections.OrderedDict()
_linear = ttnn.linear
T16 = 2048


def _drain(xs, ws):
    gx, gy = tt.COMPUTE_GRID_MAIN
    rows = prod(xs[:-1])
    if len(ws) != 2 or not tt._ttnn_1d_tall(rows, ws[1]):
        return None
    per_core = -(-(rows // 32) // (gx * gy))
    h, w = tt._ttnn_1d_drain(per_core, ws[1] // 32, lambda h, w: 2 * h * T16 + 2 * w * T16 + h * w * 3 * T16,
                             tt._matmul_cb_budget())
    return [per_core, h, w]


def linear(x, w, *args, **kw):
    if kw.get("program_config") is not None or not hasattr(x, "padded_shape"):
        return _linear(x, w, *args, **kw)
    xs, ws = [int(d) for d in x.padded_shape], [int(d) for d in w.padded_shape]
    key = json.dumps([xs, ws, str(x.dtype).split(".")[-1], str(w.dtype).split(".")[-1]])
    dev = x.device()
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    out = _linear(x, w, *args, **kw)
    ttnn.synchronize_device(dev)
    s = SIG.setdefault(key, {"calls": 0, "s": 0.0, "rows_h_w": _drain(xs, ws)})
    s["calls"] += 1
    s["s"] += time.perf_counter() - t0
    return out


@atexit.register
def _dump():
    for key, s in sorted(SIG.items(), key=lambda kv: -kv[1]["s"]):
        x, w, xd, wd = json.loads(key)
        print("LINEAR_DRAIN", json.dumps({"x": x, "w": w, "dtypes": [xd, wd], **s,
                                          "ms_per_call": round(1e3 * s["s"] / s["calls"], 3)}), flush=True)


ttnn.linear = linear
sys.argv = sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
