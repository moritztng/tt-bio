"""Card-free checks of the triangle probe and its timing acceptance rules."""
from types import SimpleNamespace

import pytest

from perf.bzg_astra import fold, placement


def pairs():
    return [
        dict(tag=f"warm{i}-{side}", fold_s=123 if i == 0 else (3 if side == "on" else 4),
             aiclk=dict(n=3, min=1300, max=1350), loadavg=["8.5"], cif_sha256={"output": "same"})
        for i in range(6) for side in (("off", "on") if i % 2 else ("on", "off"))
    ]


def test_interleaved_fold_validation():
    rows = pairs()
    rows[0]["aiclk"]["n"] = 0
    assert fold.validate_pairs(rows, "b+xy")["saved_s"] == [1] * 5
    with pytest.raises(ValueError):
        fold.validate_pairs(rows[:-1], "b+xy")
    for record in rows:
        if record["tag"].endswith("-on"):
            record["cif_sha256"]["output"] = "changed"
    with pytest.raises(ValueError):
        fold.validate_pairs(rows, "b+xy")
    assert fold.validate_pairs(rows, "fg_b+xy")["median_saved_s"] == 1
    rows[-1]["cif_sha256"]["output"] = "unstable"
    with pytest.raises(ValueError):
        fold.validate_pairs(rows, "fg_b+xy")


@pytest.mark.parametrize("bad", [{"loadavg": ["10.0"]}, {"aiclk": dict(n=0, min=None, max=None)},
                                 {"aiclk": dict(n=5, min=1299, max=1350)}])
def test_one_bad_fold_voids_the_leg(bad):
    rows = pairs()
    rows[3].update(bad)
    with pytest.raises(ValueError, match="void fold"):
        fold.validate_pairs(rows, "b+xy")


def test_schedule_switches_and_counts():
    engine = SimpleNamespace(set_trimul_subblock=lambda subblock: None)
    tt = SimpleNamespace(t1_dm=lambda *args: (8, True), T1_STATS=[560], T2_STATS=[560],
                         T1_FG_STATS=[0, 560], T1_MC_STATS=[560])
    arm = "split8_n8_mc_b+xy"
    placement.select(engine, tt, arm)
    assert (tt.T1_ROWS, tt.T1_SPLIT, tt.T1_NB, tt.T1_MCAST, tt.T1_FG) == (8, 1, 8, 1, False)
    assert (tt.T1_L1_OUTPUT, tt.T1_L1_BACK) == ("b", "xy")
    placement.verify_dispatch(tt, (0,) * 5, arm, 560)
    tt.T1_MC_STATS[0] -= 1
    with pytest.raises(RuntimeError):
        placement.verify_dispatch(tt, (0,) * 5, arm, 560)
    placement.select(engine, tt, "dram")
    assert not any((tt.T1_ROWS, tt.T1_SPLIT, tt.T1_NB, tt.T1_MCAST, tt.T1_FG, tt.T1_L1_OUTPUT, tt.T1_L1_BACK))
