"""Card-free unit tests for opt-in Blackhole lever `t2_bh_v3`."""
import pytest

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R

BH_BANK = 1_461_760
PK_LIMIT = int(0.91 * BH_BANK)  # 1,330,201 B


def test_t2_bh_v3_strictly_opt_in():
    assert "t2_bh_v3" in T.LEVERS
    assert "t2_bh_v3" in T.UNGRADED_LEVERS
    assert "t2_bh_v3" in R.TRAIN_DROPS
    for name, s in (
        ("T.NORMAL_LEVERS", T.NORMAL_LEVERS),
        ("T.FAST_LEVERS", T.FAST_LEVERS),
        ("R.NORMAL_LEVERS", R.NORMAL_LEVERS),
        ("R.FAST_LEVERS", R.FAST_LEVERS),
        ("R.BH_NORMAL_LEVERS", R.BH_NORMAL_LEVERS),
        ("R.BH_FAST_LEVERS", R.BH_FAST_LEVERS),
        ("R.WH_NORMAL_LEVERS", R.WH_NORMAL_LEVERS),
        ("R.WH_FAST_LEVERS", R.WH_FAST_LEVERS),
    ):
        assert "t2_bh_v3" not in s, f"t2_bh_v3 must not be in {name}"


def test_t2_bh_v3_cb_budget_and_pk_in(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    b8 = ttnn.bfloat8_b
    cb_pk4 = TT._t2pk_cb_bytes(
        8, 12, 4, b8, b8, b8,
        psig=2, ln_batch=True, pk_in=4, no_gb=True, ln_fused=1,
        rt_alias=True, drop_var=True, mr_alias=True, xc_p_alias=True,
    )
    assert cb_pk4 == 1_228_800
    assert cb_pk4 <= PK_LIMIT

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(R.BH_NORMAL_LEVERS | {"t2_bh_v3"}):
        assert TT._t2pk_ins(True, 16, bh_v3=True) == (4, 2, 1)
        assert TT._t2pk_ins(True, 8, bh_v3=True) == (4, 2, 1)
        assert TT._t2pk_ins(True, 4, bh_v3=True) == (4, 2, 1)
    with T.lever_scope(R.BH_NORMAL_LEVERS):
        assert TT._t2pk_ins(True, 16, bh_v3=False) == (2, 1)
        assert TT._t2pk_ins(True, 8, bh_v3=False) == (1,)

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.lever_scope(R.BH_NORMAL_LEVERS):
        assert TT._t2pk_ins(True, 16, bh_v3=False) == (1,)


def test_t2_bh_v3_guards(monkeypatch):
    ttnn = pytest.importorskip("ttnn")

    class _FakeT:
        def __init__(self, dtype, shape=(4, 512, 512, 384)):
            self.dtype = dtype
            self.shape = shape

        def memory_config(self):
            return ttnn.DRAM_MEMORY_CONFIG

    z8 = _FakeT(ttnn.bfloat8_b)
    z16 = _FakeT(ttnn.bfloat16)
    g8 = _FakeT(ttnn.bfloat8_b)
    xcm = _FakeT(ttnn.bfloat8_b, (4, 256, 16, 16))

    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(R.BH_NORMAL_LEVERS | {"t2_bh_v3"}):
        assert TT._t2_bh_v3_ok(resid=z8, retile=xcm) is True
        assert TT._t2_bh_v3_ok(resid=z16, retile=xcm) is False
        assert TT._t2_bh_v3_ok(resid=z8, retile=None) is False
        assert TT._t2_pace(8, 12, xcm, g8, None, psig=2, retile=xcm, resid=z8) == (4, 0, 0)
        assert TT._t2_pace(8, 12, xcm, g8, None, psig=2, retile=xcm, resid=z16) == (0, 0, 0)

    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.lever_scope(R.WH_NORMAL_LEVERS | {"t2_bh_v3"}):
        assert TT._t2_bh_v3_ok(resid=z8, retile=xcm) is False
        # WH retains its promoted t2_wh_h3_m4 pacing (0, 4, 4); t2_bh_v3 does not alter it.
        assert TT._t2_pace(8, 12, xcm, g8, None, psig=2, retile=xcm, resid=z8) == (0, 4, 4)
