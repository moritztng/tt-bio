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
    assert (tt.T1_MCAST, tt.T1_SPLIT) == (1, 1)
    assert not any((tt.T1_ROWS, tt.T1_NB, tt.T1_FG, tt.T1_L1_OUTPUT, tt.T1_L1_BACK))
    placement.select(engine, tt, "bres_a+xy")
    assert (tt.T1_L1_OUTPUT, tt.T1_L1_BACK, tt.T1_GMASK, tt.T1_PSIG_FIRST, tt.T2_ZW) == ("a", "xy", False, True, True)


def test_gate_precision_is_scoped_to_one_schedule():
    engine = SimpleNamespace(set_trimul_subblock=lambda subblock: None)
    tt = SimpleNamespace(t1_dm=lambda *args: (8, True), T1_STATS=[560], T2_STATS=[560],
                         T1_FG_STATS=[0, 0], T1_MC_STATS=[560])
    for prefix, fg, gather, psig in [("fg_", True, False, 1), ("gm_", False, True, 1),
                                     ("ps_", False, False, 1), ("", False, False, 0)]:
        arm = prefix + "split8_n8_mc_b+xy"
        placement.select(engine, tt, arm)
        assert (tt.T1_FG, tt.T1_GMASK, tt.T1_PSIG) == (fg, gather, psig)
        assert (tt.T1_ROWS, tt.T1_NB, tt.T1_SPLIT, tt.T1_MCAST) == (8, 8, 1, 1)
    placement.select(engine, tt, "dram")
    tt.T1_FG_STATS[1] = 560
    placement.verify_dispatch(tt, (0,) * 5, "dram", 560)


def test_grade_partitions_cover_the_512_set():
    from perf.bzg_astra.grade_run import shard_inputs
    names = [name for i in range(3) for name in shard_inputs(i)]
    assert len(names) == len(set(names)) == 11


@pytest.mark.parametrize("register", [False, True])
def test_grade_only_records_a_verified_512_dispatch(register):
    from perf.bzg_astra import grade_run
    tt = SimpleNamespace(**dict.fromkeys(grade_run.KNOBS, 0), T1_FG_KEYS=set(), T1_STATS=[0], T2_STATS=[0],
                         T1_MC_STATS=[0], T1_FG_STATS=[0, 0], t1_dm=lambda *args: (8, True))
    tt.T1_SPLIT = {(12, 16, 12): 1}
    recorded = []

    class Triangle:
        mask01 = False

        def __call__(self, x, skip=False):
            if tt.T1_L1_OUTPUT != "b":
                return "stock"
            assert self.mask01 == register
            if not skip:
                tt.T1_STATS[0] += 1
                tt.T2_STATS[0] += 1
                tt.T1_MC_STATS[0] += 1
                tt.T1_FG_STATS[0] += register
                tt.T1_FG_STATS[1] += 1
            return "checked"

    engine = SimpleNamespace(TriangleMultiplication=Triangle, LEVERS=(), _TRIMUL_SUBBLOCK=None,
                             set_trimul_subblock=lambda sub: None, lever=lambda k: k in engine.LEVERS,
                             _latch=lambda *event: recorded.append(event))
    arm = ("fg_" if register else "") + "split8_n8_mc_b+xy"
    spec = grade_run.install(engine, tt, arm)
    module = Triangle()
    assert module(SimpleNamespace(shape=(5, 512, 512, 128))) == "stock"
    x = SimpleNamespace(shape=(1, 512, 512, 128))
    assert module(x) == "checked"
    with pytest.raises(RuntimeError):
        module(x, skip=True)
    assert recorded == [(spec.split(":")[0], "served")]
    assert not module.mask01 and not tt.T1_L1_OUTPUT and tt.T1_SPLIT == {(12, 16, 12): 1}


@pytest.mark.parametrize("schedule", placement.FOUR_ROW)
def test_four_row_pipeline_resets_between_arms(schedule):
    engine = SimpleNamespace(set_trimul_subblock=lambda subblock: None)
    tt = SimpleNamespace()
    tt.t1_dm = lambda *args: (tt.T1_NB, True)
    arm = f"{schedule}_b+xy"
    assert arm in placement.ARMS
    placement.select(engine, tt, arm)
    assert (tt.T1_ROWS, tt.T1_SPLIT, tt.T1_MCAST, tt.T1_PSIG) == (4, 1, 1, 1)
    assert (tt.T1_NB, tt.T1_WFL, tt.T1_ZPRE, tt.T1_LN_BLK) == placement.FOUR_ROW[schedule]
    assert (tt.T1_L1_OUTPUT, tt.T1_L1_BACK) == ("b", "xy")
    placement.select(engine, tt, "dram")
    assert (tt.T1_NB, tt.T1_WFL, tt.T1_ZPRE, tt.T1_LN_BLK) == (0, 0, 2, 1)
    assert (tt.T1_ROWS, tt.T1_SPLIT, tt.T1_MCAST, tt.T1_PSIG) == (0, 1, 1, 0)
