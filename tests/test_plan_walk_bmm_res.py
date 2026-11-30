"""`bmm_res` column blocks over every 32-token bucket: fewest blocks that fit, never a divisor-only plan.

Before 0b3d2d98a the block count had to divide the tile count, so 736 tokens (23 tiles, prime) took 23 one-column
blocks and the trimul call ran 4.7x slow; 928 and 992 the same. No bench read those buckets. This walks the plan the
way `perf/spd/plan_walk.py` prints it, on a Wormhole Galaxy chip's numbers, with no device.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("ttnn")
_spec = importlib.util.spec_from_file_location(
    "plan_walk", Path(__file__).resolve().parents[1] / "perf/spd/plan_walk.py")
PW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PW)
from tt_bio import bmm_res  # noqa: E402

BUCKETS = range(64, 2048 + 1, 32)


@pytest.mark.parametrize("transpose_a", [False, True])
def test_blocks_are_the_fewest_that_cover_and_never_fall_with_size(transpose_a):
    with PW.part("wh"):
        prev = 0
        for n in BUCKETS:
            nt = n // 32
            ns, depth = bmm_res._plan(nt, nt, PW.BF16, PW.BF16, transpose_a=transpose_a)
            if not ns:
                continue                      # past the size b[c] fits at any split: the caller takes the stock op
            nb = bmm_res._nb(nt, ns)
            assert (ns - 1) * nb < nt <= ns * nb, (n, ns, nb)          # no block is redundant
            assert ns >= prev, f"{n} tokens plans {ns} blocks after {prev} at a smaller size"
            # a wider block would not fit: this is the fewest
            assert ns == 1 or bmm_res._plan(nt, nt, PW.BF16, PW.BF16, transpose_a=transpose_a, split=ns - 1)[0] in (0, ns), n
            prev = ns


def test_no_bucket_is_flagged():
    with PW.part("wh"):
        rows = PW.walk("bmm_res", PW.PLANNERS["bmm_res"], 64, 1536, 1.3)
    assert [r["tokens"] for r in rows if r["flag"]] == [], [r for r in rows if r["flag"]]
