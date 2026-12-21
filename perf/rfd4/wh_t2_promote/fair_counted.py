"""Run perf/rfd4/fair/run.py with optional `--fast` and print WH `trimul_t2pk` promotion telemetry.

Logs:
- `WH_T2_PROMOTE_MODE fast=<0|1>`
- `T2_PROMOTE_COUNTS {...}`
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

from tt_bio import trimul_tail as TT  # noqa: E402

counts = {
    "fused_called": 0,
    "fused_served": 0,
    "no_gb_calls": 0,
    "bf16_z_calls": 0,
    "bfp8_z_calls": 0,
    "bf16_z_no_gb_calls": 0,
    "retile_calls": 0,
    "builds": [],
}

_orig_fused = TT.fused_tail_ln
_orig_build = TT._build_t2


def _counted_fused(x, ln_w, ln_b, wp, g, resid, *a, **k):
    counts["fused_called"] += 1
    zdt = str(getattr(resid, "dtype", "?"))
    no_gb = bool(k.get("no_gb", False))
    if "BFLOAT16" in zdt:
        counts["bf16_z_calls"] += 1
        if no_gb:
            counts["bf16_z_no_gb_calls"] += 1
    elif "BFLOAT8_B" in zdt:
        counts["bfp8_z_calls"] += 1
    if no_gb:
        counts["no_gb_calls"] += 1
    if k.get("xcm") is not None:
        counts["retile_calls"] += 1
    out = _orig_fused(x, ln_w, ln_b, wp, g, resid, *a, **k)
    if out is not None:
        counts["fused_served"] += 1
    return out


def _counted_build(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, *a, **k):
    kt, nt = int(wp.shape[-2]) // 32, int(wp.shape[-1]) // 32
    counts["builds"].append({
        "kt": kt,
        "nt": nt,
        "mb": int(block[0]),
        "sbw": int(block[4]),
        "z_dtype": str(getattr(resid, "dtype", "?")),
        "x_dtype": str(getattr(x, "dtype", "?")),
        "g_dtype": str(getattr(g, "dtype", "?")),
        "retile": k.get("retile") is not None,
        "retile_batch": bool(k.get("retile_batch", False)),
        "ln_batch": bool(k.get("ln_batch", False)),
        "ln_fused": int(k.get("ln_fused", 0)),
        "no_gb": bool(k.get("no_gb", False)),
        "mm_fid": str(TT.t2_mm_fid(kt, nt, a[0] is not None if a else k.get("wg") is not None)),
    })
    return _orig_build(x, ln_w, ln_b, wp, g, resid, grid, ckc, block, eps, *a, **k)


TT.fused_tail_ln = _counted_fused
TT._build_t2 = _counted_build


def _report():
    print(f"WH_T2_PROMOTE_MODE fast={int(fast)}", flush=True)
    print(f"T2_PROMOTE_COUNTS {json.dumps(counts, sort_keys=True)}", flush=True)


atexit.register(_report)
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *clean]
runpy.run_path(str(run), run_name="__main__")
