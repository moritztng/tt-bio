"""T1's route over every 32-token bucket, per served model: never over a quarter of the part's DRAM, and on Wormhole
never declined on the chunking threshold at a size the pair has been measured unchunked.

Until 2026-11-30 the Wormhole threshold sat at 1088 tokens, so every model declined T1 on "chunking" from 1120 whatever
its byte cap, and the cap rows priced a route nothing reached. Walked the way `perf/spd/plan_walk.py` prints it, with
no device.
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

T1_ROWS = sorted(k for k in PW.PLANNERS if k.startswith("t1_"))
C_Z = {"t1_opendde": 384, "t1_mol1_448": 448, "t1_mol1_320": 320, "t1_protenix_v2": 256, "t1_openfold3": 128}


def test_every_served_model_has_a_row():
    assert T1_ROWS == sorted(C_Z)


@pytest.mark.parametrize("part", ["wh", "bh"])
@pytest.mark.parametrize("row", T1_ROWS)
def test_t1_never_routes_over_a_quarter_of_dram(part, row):
    with PW.part(part) as p:
        fn, _ = PW.PLANNERS[row]
        for n in range(64, 2048 + 1, 32):
            plan, _, declines = fn(n)
            if not declines:
                assert 3 * C_Z[row] * n * n * 2 <= p["dram"] // 4, (n, plan)


def test_wormhole_threshold_is_the_measured_size_and_blackhole_keeps_its_baseline():
    with PW.part("wh"):
        assert T.SEQ_LEN_MORE_CHUNKING == T._UNCHUNKED_MEASURED[0]
    with PW.part("bh"):
        assert T.SEQ_LEN_MORE_CHUNKING == 1536


@pytest.mark.parametrize("row", T1_ROWS)
def test_no_chunking_decline_at_or_below_the_threshold_and_the_cap_binds_first_where_it_should(row):
    with PW.part("wh") as p:
        fn, _ = PW.PLANNERS[row]
        for n in range(64, T.SEQ_LEN_MORE_CHUNKING + 1, 32):
            plan, _, declines = fn(n)
            assert "chunking" not in plan, (n, plan)
            assert declines == (3 * C_Z[row] * n * n * 2 > p["dram"] // 4), (n, plan)   # DRAM/4 is the only cap that binds here
