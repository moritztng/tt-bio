"""T1's route over every 32-token bucket, per served model: never over its share of the part's DRAM, and never
declined on the chunking threshold below the ladder top (1536 tokens).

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
C_Z = {"t1_opendde": 384, "t1_mol1_448": 448, "t1_mol1_320": 320, "t1_protenix_v2": 256, "t1_openfold3": 128,
       "t1_boltz2": 128, "t1_rf3": 128}


def test_every_served_model_has_a_row():
    assert T1_ROWS == sorted(C_Z)


@pytest.mark.parametrize("part", ["wh", "bh"])
@pytest.mark.parametrize("row", T1_ROWS)
def test_t1_never_routes_over_its_dram_share(part, row):
    with PW.part(part) as p:
        fn, _ = PW.PLANNERS[row]
        for n in range(64, 2048 + 1, 32):
            plan, _, declines = fn(n)
            if not declines:
                assert 3 * C_Z[row] * n * n * 2 <= p["dram"] // T.T1_DRAM_DEN, (n, plan)


def test_both_parts_keep_the_pair_unchunked_to_1536():
    for part in ("wh", "bh"):
        with PW.part(part):
            assert T.SEQ_LEN_MORE_CHUNKING == 1536


@pytest.mark.parametrize("part", ["wh", "bh"])
@pytest.mark.parametrize("row", T1_ROWS)
def test_only_the_byte_cap_declines_t1_up_to_the_ladder_top(part, row):
    with PW.part(part):
        fn, top = PW.PLANNERS[row]
        for n in range(64, top + 1, 32):
            assert "chunking" not in fn(n)[0], n


# The rule's whole point, read off the WH falsifier: c_z 256 and c_z 128 keep T1 to the ladder top on both parts, and on
# Blackhole every served model does.
@pytest.mark.parametrize("part,row", [(p, r) for p in ("wh", "bh") for r in T1_ROWS
                                      if p == "bh" or C_Z[r] <= 256])
def test_t1_serves_to_the_ladder_top(part, row):
    with PW.part(part):
        fn, top = PW.PLANNERS[row]
        assert not [n for n in range(1120, top + 1, 32) if fn(n)[2]]
