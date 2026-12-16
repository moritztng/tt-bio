#!/usr/bin/env python3
"""triatt_ln kill-tests and writer levers for the Neon advisory (artifacts/agent-arch/triatt-ln-advice.md).

perf/bzg_pipe_sdpa/sweep.py with its own LN table: the same captured cfcb_512 calls (start plain, end TR), replayed
per config, torch.equal against the default. `clamp4` cuts whole units and caps every core at 4 (64 rows) and skips the rest: its
output is incomplete by design and only its time counts (Proposal 2's premise). ABL configs skip stages (timing only).
Outputs are poisoned before each compared call (`poisoned_build`), so an unwritten row fails torch.equal.

    TT_VISIBLE_DEVICES=22 python3 perf/bzg_pilot_neon_adv/sweep.py --kernels ln --out out/k_c22.json
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bzg_pipe_sdpa"))
import sweep as S  # noqa: E402
import tt_bio.triatt_ln as TL  # noqa: E402

_split = TL.split_rows
_build = TL._build


def poisoned_build(x, w, ln_w, ln_b, outs, *a, **k):
    """Fill the outputs with 1e4 before the first (uncached) call of each config, the one the sweep compares: replay
    outputs reuse the freed buffers of the previous call, so a row the kernel skips would otherwise read as equal."""
    import ttnn
    for o in outs:
        f = ttnn.full(o.shape, 1e4, dtype=o.dtype, layout=ttnn.TILE_LAYOUT, device=o.device(), memory_config=o.memory_config())
        ttnn.copy(f, o)
        ttnn.deallocate(f)
    return _build(x, w, ln_w, ln_b, outs, *a, **k)


TL._build = poisoned_build


def clamp4(m, ncores):
    return [(r0, min(n, 4)) for r0, n in _split(m, ncores)]


S.LN = {
    "default": {},
    "clamp4": {"SPLIT": 16, "split_rows": clamp4},
    "whole": {"SPLIT": 16},
    "split2": {"SPLIT": 2},
    "split4": {"SPLIT": 4},
    "split8": {"SPLIT": 8},
    "bgl1": {"BIAS_L1": True},
    "wb4": {"OUT_ROWS": 8, "WB": 4},
    "wb4_bgl1": {"OUT_ROWS": 8, "WB": 4, "BIAS_L1": True},
    "wb8_bgl1": {"OUT_ROWS": 16, "WB": 8, "BIAS_L1": True},
    "split2_bgl1": {"SPLIT": 2, "BIAS_L1": True},
    "split2_wb4_bgl1": {"SPLIT": 2, "OUT_ROWS": 8, "WB": 4, "BIAS_L1": True},
    "wb4_bgl1_clamp4": {"SPLIT": 16, "OUT_ROWS": 8, "WB": 4, "BIAS_L1": True, "split_rows": clamp4},
    "abl1": {"ABL": 1},
    "abl2": {"ABL": 2},
    "abl3": {"ABL": 3},
    "abl12": {"ABL": 12},
    "wb4_bgl1_abl3": {"OUT_ROWS": 8, "WB": 4, "BIAS_L1": True, "ABL": 3},
}

if __name__ == "__main__":
    raise SystemExit(S.main())
