"""Unit checks for the Wormhole RFD4 defaults `pws_fcr_mm` and `t1_exp_swar`.

Both read sites sit in kernels every other model shares (`pair_swiglu_ws.pair_relu`,
`trimul_tail`'s T1), and the grade behind them covers RFD4 on Wormhole only, so what these pin is
the scope: in RFD4's Wormhole sets, out of the Blackhole and arch-neutral ones, and overridable by
the env var in both directions.
"""
import os

import pytest

from tt_bio import pair_swiglu_ws as W, tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R


def test_levers_are_wh_rfd4_defaults_only():
    assert R.WH_PWS_T1_LEVERS == frozenset({"pws_fcr_mm", "t1_exp_swar"})
    for n in R.WH_PWS_T1_LEVERS:
        assert n in T.LEVERS
        assert n in T.UNGRADED_LEVERS
        assert n in R.TRAIN_DROPS
        assert n in R.WH_NORMAL_LEVERS
        assert n in R.WH_FAST_LEVERS
        for s in (R.NORMAL_LEVERS, R.FAST_LEVERS, R.BH_NORMAL_LEVERS, R.BH_FAST_LEVERS):
            assert n not in s


@pytest.fixture
def clean_env():
    names = ["TT_BIO_T1_EXP_SWAR"] + ["TT_BIO_PWS_" + f for f in
                                      ("LN_FCR", "B1_MM", "B3_MM", "PB_FCR", "PB_FCR_1NR", "PB_FCR_NC")]
    saved = {n: os.environ.pop(n, None) for n in names}
    try:
        yield names
    finally:
        for n, v in saved.items():
            if v is None:
                os.environ.pop(n, None)
            else:
                os.environ[n] = v


def _flags():
    return [W._pws_fcr_mm(f) for f in ("LN_FCR", "B1_MM", "B3_MM", "PB_FCR", "PB_FCR_1NR", "PB_FCR_NC")] \
        + [TT._t1_exp_swar()]


def test_off_without_the_levers(clean_env):
    assert not any(_flags())


def test_on_under_the_wormhole_set(clean_env):
    with T.lever_scope(R.WH_NORMAL_LEVERS):
        assert all(_flags())


def test_env_overrides_the_lever_both_ways(clean_env):
    names = clean_env
    for n in names:
        os.environ[n] = "1"
    assert all(_flags())
    for n in names:
        os.environ[n] = "0"
    with T.lever_scope(R.WH_NORMAL_LEVERS):
        assert not any(_flags())


def test_t1_exp_swar_program_cache_key_reads_the_predicate():
    """The define and the `_t1_launches` cache key must read one predicate: keyed on the raw env var
    while the define came from the lever, a defaulted-on run would reuse a program built without it."""
    src = open(TT.__file__).read()
    assert src.count('os.environ.get("TT_BIO_T1_EXP_SWAR"') == 0
    assert src.count("_t1_exp_swar()") == 3    # the definition and the two read sites
