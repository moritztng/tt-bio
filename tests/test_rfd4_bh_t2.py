"""Card-free unit tests for rfn-bh-t2 (`t2_pk_mb4`, BH L1 budgets, CB aliasing, var drop)."""
import pathlib

import pytest

from tt_bio import tenstorrent as T, trimul_tail as TT
from tt_bio.rfd4 import trunk as R

ROOT = pathlib.Path(__file__).resolve().parents[1]
BH_BANK = 1_461_760
PK_LIMIT = int(0.91 * BH_BANK)  # 1,330,201 B


def test_bh_t2_levers_promoted_and_isolated():
    expected_bh_t2 = frozenset({"t2_ln_nogb", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"})
    assert R.BH_T2_LEVERS == expected_bh_t2
    for name in ("t2_ln_nogb", "t2_retile_batch", "t2_sbw4", "t2_lofi", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name not in R.NORMAL_LEVERS
        assert name not in R.FAST_LEVERS
    for name in expected_bh_t2:
        assert name in R.BH_NORMAL_LEVERS
        assert name in R.BH_FAST_LEVERS
    for name in ("t2_retile_batch", "t2_sbw4", "t2_lofi"):
        assert name not in R.BH_NORMAL_LEVERS
        assert name not in R.BH_FAST_LEVERS
    for name in ("t2_lofi", "t2_pk_mb4", "t2_rt_alias", "t2_pk_in1"):
        assert name not in R.WH_NORMAL_LEVERS
        assert name not in R.WH_FAST_LEVERS


def test_bh_t2pk_l1_budgets():
    ttnn = pytest.importorskip("ttnn")
    b8, b16 = ttnn.bfloat8_b, ttnn.bfloat16

    base = TT._t2pk_cb_bytes(8, 12, 2, b8, b8, b8, psig=2, ln_batch=True, pk_in=2)
    m2_nogb = TT._t2pk_cb_bytes(8, 12, 2, b8, b8, b8, psig=2, ln_batch=True, pk_in=2, no_gb=True, ln_fused=1)
    m4_pk1_lnb0 = TT._t2pk_cb_bytes(8, 12, 4, b8, b8, b8, psig=2, ln_batch=False, pk_in=1, no_gb=True, ln_fused=0)
    m4_pk1_lnb1_raw = TT._t2pk_cb_bytes(8, 12, 4, b8, b8, b8, psig=2, ln_batch=True, pk_in=1, no_gb=True, ln_fused=1)
    m4_pk1_lnb1_alias = TT._t2pk_cb_bytes(
        8, 12, 4, b8, b8, b8, psig=2, ln_batch=True, pk_in=1, no_gb=True, ln_fused=1, rt_alias=True, drop_var=True)
    m4_pk2_lnb1_alias = TT._t2pk_cb_bytes(
        8, 12, 4, b8, b8, b8, psig=2, ln_batch=True, pk_in=2, no_gb=True, ln_fused=1, rt_alias=True, drop_var=True)

    assert base == 1_158_144
    assert m2_nogb == 1_068_032
    assert m4_pk1_lnb0 == 1_300_480
    assert m4_pk1_lnb0 <= PK_LIMIT
    assert m4_pk1_lnb1_raw == 1_419_264
    assert m4_pk1_lnb1_raw > PK_LIMIT
    assert m4_pk1_lnb1_alias == 1_271_808
    assert m4_pk1_lnb1_alias <= PK_LIMIT
    assert m4_pk2_lnb1_alias == 1_306_624
    assert m4_pk2_lnb1_alias <= PK_LIMIT


def test_bh_t2_rt_alias_kernel_invariants():
    compute = (ROOT / "tt_bio/kernels/trimul_tail_res/compute_ln.cpp").read_text()
    # The RT alias guard follows the WH T2_RT_ALIAS_SPLIT branch, so it may be an #elif.
    assert ("#if defined(T2_RT_ALIAS) && T2_RT_ALIAS" in compute
            or "#elif defined(T2_RT_ALIAS) && T2_RT_ALIAS" in compute)
    assert "constexpr uint32_t cb_tz = tt::CBIndex::c_28;" in compute
    # The RT alias wrap pads are Wormhole only: on Blackhole, OpenDDE v2 --fast (RT alias without XC_P alias) hangs.
    assert "elif rt_alias and is_wormhole():" in (ROOT / "tt_bio/trimul_tail.py").read_text()
    # Inside layer_norm_block_batched under T2_LN_FUSED & 1, cb_var must not be used.
    start = compute.index("ALWI void layer_norm_block_batched()")
    fused_start = compute.index("#if defined(T2_LN_FUSED) && (T2_LN_FUSED & 1)", start)
    fused_end = compute.index("#else", fused_start)
    assert "cb_var" not in compute[fused_start:fused_end]


def test_bh_t2_ln_batch_on_skip_room(monkeypatch):
    monkeypatch.setattr(TT, "T2_LN_BATCH", None)
    monkeypatch.setattr(TT, "T2_LN_FUSED", None)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(R.BH_NORMAL_LEVERS):
        # Conservative bf16 non-retile estimate refuses Mb=4 at BH bank size.
        assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, PK_LIMIT, psig=2, batch=4, check_room=True) is False
        # Skipping that estimate lets exact _t2pk_cb_bytes decide (m4_pk1_lnb1_nogb_rt_alias fits).
        assert TT._t2_ln_batch_on(8, 12, 4, False, False, None, 0, None, PK_LIMIT, psig=2, batch=4, check_room=False) is True
        # Without the retile<=8 override, OLD_56 m2_pk2 keeps ln_batch=True everywhere.
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, PK_LIMIT, psig=2, batch=32, check_room=True) is True
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, PK_LIMIT, psig=2, batch=128, check_room=True) is True


def test_bh_t2_shape_gate_retile_gt_8(monkeypatch):
    ttnn = pytest.importorskip("ttnn")

    class _Dummy:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.dtype = dtype

    monkeypatch.setattr(TT, "T2_LN_NO_GB", 0)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(R.BH_NORMAL_LEVERS - {"t2_pk_all"}):
        for retile in (4, 8):
            assert TT._t2_bh_retile_ok(retile) is False
            assert TT.t2_nogb_enabled(_Dummy((4, retile * 32, retile * 32, 256), ttnn.bfloat8_b)) is False
        for retile in (11, 16):
            assert TT._t2_bh_retile_ok(retile) is True
            assert TT.t2_nogb_enabled(_Dummy((4, retile * 32, retile * 32, 256), ttnn.bfloat8_b)) is True
        # Explicit bench knob bypasses the default promotion shape gate.
        assert TT._t2_bh_retile_ok(4, forced=1) is True
        assert TT._t2_bh_retile_ok(8, forced=1) is True
        monkeypatch.setattr(TT, "T2_LN_NO_GB", 1)
        assert TT.t2_nogb_enabled(_Dummy((4, 128, 128, 256), ttnn.bfloat8_b)) is True
        monkeypatch.setattr(TT, "T2_LN_NO_GB", 0)
    with T.lever_scope(R.BH_NORMAL_LEVERS):
        for retile in (4, 8):
            assert TT._t2_bh_retile_ok(retile) is True
            assert TT.t2_nogb_enabled(_Dummy((4, retile * 32, retile * 32, 256), ttnn.bfloat8_b)) is True
            assert TT._t2_bh_v2_hi_ok(retile) is False
            assert TT._t2pk_ins(True, retile) == (1,)
        for retile in (11, 16):
            assert TT._t2_bh_retile_ok(retile) is True
            assert TT.t2_nogb_enabled(_Dummy((4, retile * 32, retile * 32, 256), ttnn.bfloat8_b)) is True
            assert TT._t2_bh_v2_hi_ok(retile) is True
            assert TT._t2pk_ins(True, retile) == (2, 1)
    assert R.BH_T2_V2_LEVERS == frozenset({"t2_pk_all", "t2_pk_in2", "t2_z8_fpu"})
    assert R.BH_T2_V2_LEVERS <= R.BH_NORMAL_LEVERS
    assert R.BH_T2_V2_LEVERS <= R.BH_FAST_LEVERS
    assert R.BH_T2_V2_LEVERS <= R.TRAIN_DROPS
    assert R.BH_T2_V2_LEVERS <= T.UNGRADED_LEVERS
    assert not (R.BH_T2_V2_LEVERS & R.WH_NORMAL_LEVERS)
    assert not (R.BH_T2_V2_LEVERS & R.WH_FAST_LEVERS)
    assert not (R.BH_T2_V2_LEVERS & R.NORMAL_LEVERS)
    assert not (R.BH_T2_V2_LEVERS & R.FAST_LEVERS)
    # Wormhole is unaffected by the BH retile>8 gate and never enables BH v2 hi levers.
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    with T.lever_scope(R.WH_NORMAL_LEVERS):
        assert TT._t2_bh_retile_ok(4) is True
        assert TT._t2_bh_retile_ok(8) is True
        assert TT._t2_bh_v2_hi_ok(16) is False
        assert TT.t2_nogb_enabled(_Dummy((4, 128, 128, 256), ttnn.bfloat8_b)) is True
        assert TT.t2_nogb_enabled(_Dummy((4, 128, 128, 256), ttnn.bfloat16)) is False
