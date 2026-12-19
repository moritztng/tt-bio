#!/usr/bin/env python3
"""Host-only: what ring depths does `pair_swiglu_hsplit` get at a given c_z?

`_hs_plan` returns (dx, dp, dr), the c_0 ring, fp32 partial ring and raw-x depths in row tiles.
Depth 2 is read-ahead; depth 1 means that ring is single-buffered and the core waits on its
neighbour every row tile. Opens no device: `_hs_plan` and `hidden_chunks` are arithmetic over the
L1 budget, so this answers the double-buffering question without a card.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import ttnn  # noqa: E402
from tt_bio import pair_swiglu_ws as W  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--cz", default="160,320,448,480,640")
ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "bfloat8_b"])
a = ap.parse_args()
dt = getattr(ttnn, a.dtype)

print(f"{'c_z':>5} {'kt':>3} {'chunks':>14} {'dx':>3} {'dp':>3} {'dr':>3} {'budget_kB':>10}")
for cz in [int(x) for x in a.cz.split(",")]:
    kt = ct = cz // 32
    nh = 4 * cz // 32
    sizes = W.hidden_chunks(kt, nh, ct, dt)
    plan = W._hs_plan(kt, sizes[0], ct, dt)  # h is in TILES (hsplit_eligible: w3.shape[0] // 32)
    budget = W._ln_budget(t1=True)
    if plan is None:
        print(f"{cz:>5} {kt:>3} {str(sizes):>14} {'-':>3} {'-':>3} {'-':>3} {budget // 1024:>10}  "
              f"NOT ELIGIBLE")
        continue
    dx, dp, dr = plan
    flag = "" if (dx, dp, dr) == (2, 2, 2) else "  <- single-buffered ring"
    print(f"{cz:>5} {kt:>3} {str(sizes):>14} {dx:>3} {dp:>3} {dr:>3} {budget // 1024:>10}{flag}")
