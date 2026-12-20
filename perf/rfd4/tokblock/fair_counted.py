"""Run perf/rfd4/fair/run.py in this process and print how many token programs the fused path took.

`MM_GRES [runs, declines]` counts mm_gres epilogue programs, `GATE_RES` the gate_res_packed calls it
replaces, `POST_RMS` the adaLN programs that ran the attention's node_norm too (`tok_adaln_node_norm`).
An arm with a lever on and zero runs did not measure the lever."""
import atexit
import runpy
import sys
from pathlib import Path

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

from tt_bio import mm_gate  # noqa: E402
from tt_bio import mm_gres  # noqa: E402
from tt_bio import rms_adaln as ra  # noqa: E402
from tt_bio.rfd4 import gate_res_fused as gr  # noqa: E402
from tt_bio.rfd4 import qkvg_mm_rms as qkvg_rms  # noqa: E402

calls = [0]
_orig = gr.gate_res_packed


def _counted(*a, **k):
    calls[0] += 1
    return _orig(*a, **k)


post = [0]
_orig_ra = ra.rms_adaln_bcast_sep


def _counted_ra(*a, **k):
    out = _orig_ra(*a, **k)
    post[0] += bool(k.get("post_rms")) and out is not None
    return out


gr.gate_res_packed = _counted
ra.rms_adaln_bcast_sep = _counted_ra
atexit.register(lambda: print(
    f"TOKBLOCK_COUNTS MM_GRES={mm_gres.STATS} GATE_RES={calls[0]} POST_RMS={post[0]} MM_GATE={mm_gate.STATS} QKVG_RMS={qkvg_rms.STATS}",
    flush=True,
))
run = Path(__file__).resolve().parents[1] / "fair" / "run.py"
sys.argv = [str(run), *sys.argv[1:]]
runpy.run_path(str(run), run_name="__main__")
