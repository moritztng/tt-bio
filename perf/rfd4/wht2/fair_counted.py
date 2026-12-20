"""Run perf/rfd4/fair/run.py and print T2PK build/call telemetry for rfn-wh-t2."""
import atexit
import json
import os
import runpy
import sys
from pathlib import Path

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

from tt_bio import trimul_tail as TT  # noqa: E402

counts = {"calls": 0, "builds": []}
_orig_fused = TT.fused_tail_ln
_orig_build = TT._build_t2


def _counted_fused(*a, **k):
    r = _orig_fused(*a, **k)
    if r is not None:
        counts["calls"] += 1
    return r


def _counted_build(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg=None, moved=None, ex=None, fold=False,
                   rot=False, copy=None, stats=None, ln_batch=False, pace=(0, 0, 0), retile=None, retile_in=None,
                   ln_fused=0, ln_blk=1, no_gb=False, retile_batch=False):
    counts["builds"].append({
        "z_dtype": str(resid.dtype),
        "x_dtype": str(x.dtype),
        "mb": int(block[0]),
        "sbw": int(block[4]),
        "ln_batch": bool(ln_batch),
        "ln_fused": int(ln_fused),
        "retile": retile is not None,
        "retile_batch": bool(retile_batch),
        "no_gb": bool(no_gb),
        "mmfid": str(TT.t2_mm_fid(int(wp.shape[-2]) // 32, int(wp.shape[-1]) // 32, wg is not None)),
        "shape": "x".join(str(int(d)) for d in resid.padded_shape),
    })
    return _orig_build(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, wg=wg, moved=moved, ex=ex, fold=fold,
                       rot=rot, copy=copy, stats=stats, ln_batch=ln_batch, pace=pace, retile=retile,
                       retile_in=retile_in, ln_fused=ln_fused, ln_blk=ln_blk, no_gb=no_gb,
                       retile_batch=retile_batch)


TT.fused_tail_ln = _counted_fused
TT._build_t2 = _counted_build


def _report():
    print(f"WH_T2_ENV levers={os.environ.get('TT_BIO_LEVERS', '')}", flush=True)
    print(f"WH_T2_COUNTS {json.dumps(counts, sort_keys=True)}", flush=True)


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *sys.argv[1:]]
runpy.run_path(str(run), run_name="__main__")
