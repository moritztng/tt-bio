"""A pair projection's DRAM plan over every 32-token bucket: never ttnn's own drain block.

`ttnn.linear(core_grid=...)` drains ceil(m_tiles / cores) rows a core in the largest divisor pair that fits, so a row
count with no small factor gets 1-tile-wide blocks: 129 x 1 at 544 tokens, 89 x 1 at 640, 107 x 1 at 992. Mol-1's
c_z 448 projections took that plan on Wormhole and a 544-token fold ran 1.1x slow. No bench read those buckets.
This walks `_pair_proj_dram_config` on both parts' numbers with no device.
"""
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("ttnn")
_spec = importlib.util.spec_from_file_location(
    "plan_walk", Path(__file__).resolve().parents[1] / "perf/spd/plan_walk.py")
PW = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(PW)
T = PW.T

BUCKETS = range(64, 2048 + 1, 32)
WIDTHS = (64, 128, 256, 320, 384, 448)      # every c_z a served model projects


@pytest.mark.parametrize("part", ["wh", "bh"])
@pytest.mark.parametrize("c", WIDTHS)
def test_every_bucket_gets_a_five_row_drain(part, c):
    with PW.part(part):
        gx, gy = T.COMPUTE_GRID_MAIN
        for n in BUCKETS:
            m_tiles, kt = n * n // 32, c // 32
            x, w = PW._Pair(1, n, n, c), PW._Pair(c, c)
            cfg = T._pair_proj_dram_config(x, w)
            if m_tiles < gx * gy:
                continue                      # fewer tile rows than cores: ttnn's plan, one block a core
            assert cfg is not None, (part, c, n)
            assert cfg.out_block_h == 5 and cfg.per_core_M % 5 == 0, (part, c, n, cfg)
            assert cfg.out_block_w == kt and kt % cfg.in0_block_w == 0, (part, c, n, cfg)
            assert -(-m_tiles // cfg.per_core_M) <= gx * gy, (part, c, n, cfg)
            if T._pair_proj_config(x, w) is None:
                assert cfg.in0_block_w == 1, (part, c, n, cfg)      # ttnn's K order: the result is ttnn's bit for bit


@pytest.mark.parametrize("part", ["wh", "bh"])
def test_no_bucket_is_flagged(part):
    with PW.part(part):
        for c in (128, 256, 320, 384, 448):
            rows = PW.walk(f"pair_proj_c{c}", PW.PLANNERS[f"pair_proj_c{c}"], 64, 2048, 1.3)
            assert [r["tokens"] for r in rows if r["flag"]] == [], (c, [r for r in rows if r["flag"]])


def test_ttnn_drain_is_what_this_replaces():
    """The cliff itself, so the reason for the plan stays readable: ttnn's drain at Mol-1's width on Wormhole."""
    with PW.part("wh"):
        plan = {n: PW._ttnn_drain(448)(n)[0] for n in (512, 544, 576, 640, 992)}
    assert plan[544].endswith("129x1") and plan[640].endswith("89x1") and plan[992].endswith("107x1"), plan
    assert plan[512].endswith("19x7") and plan[576].endswith("12x14"), plan
