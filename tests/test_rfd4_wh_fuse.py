"""Card-free unit tests for rfn-wh-fuse levers (`trimul_t2pk`, `trimul_ln_fused`) and WH T1/T2 auto-dispatch."""
import pytest

import tt_bio.tenstorrent as T
import tt_bio.trimul_tail as TT


def test_wh_fuse_levers_registered_and_scoped():
    from tt_bio.rfd4 import trunk as TR
    for name in ("trimul_t2pk", "trimul_ln_fused"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name not in TR.NORMAL_LEVERS
        assert name not in TR.FAST_LEVERS
        assert name in TR.WH_NORMAL_LEVERS
        assert name in TR.WH_FAST_LEVERS


@pytest.mark.parametrize("wormhole", [True, False])
def test_t1_and_t2_bitexact_wh_defaults(monkeypatch, wormhole):
    monkeypatch.setattr(T, "is_wormhole", lambda: wormhole)
    monkeypatch.setattr(TT, "T1_LN_BLK", None)
    monkeypatch.setattr(TT, "T1_PSIG_NOSTALL", None)
    monkeypatch.setattr(TT, "T2_LN_BLK", None)
    assert TT._t1_ln_blk() == (4 if wormhole else 1)
    assert TT._t1_psig_nostall() is wormhole
    assert TT._t2_ln_blk() == (4 if wormhole else 1)


def test_t1_ln_fused_auto_dispatch(monkeypatch):
    monkeypatch.setattr(TT, "T1_LN_FUSED", None)
    with T.lever_scope(frozenset()):
        assert TT._t1_ln_fused(B=4, stats=None) == 0
        assert TT._t1_ln_fused(B=4, stats=object()) == 0
    with T.lever_scope(frozenset({"trimul_ln_fused"})):
        assert TT._t1_ln_fused(B=4, stats=None) == 3
        assert TT._t1_ln_fused(B=1, stats=None) == 1
        assert TT._t1_ln_fused(B=4, stats=object()) == 2
        assert TT._t1_ln_fused(B=1, stats=object()) == 0
        assert TT._t1_ln_fused(B=4, stats=None, ln1=2) == 0


def test_t2_ln_fused_and_batch_auto_dispatch(monkeypatch):
    monkeypatch.setattr(TT, "T2_LN_FUSED", None)
    monkeypatch.setattr(TT, "T2_LN_BATCH", None)
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    room = 1_395_424
    # On WH (8, 12), ln_batch activates for batch >= 2 and stays off at batch 1.
    assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=4) is True
    assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=1) is False
    # Blackhole stays gated at kt <= 4 (untouched for RFD4 (8, 12)).
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=4) is False

    with T.lever_scope(frozenset()):
        assert TT._t2_ln_fused(True, 11, False, False, None, 0, None) == 0
    with T.lever_scope(frozenset({"trimul_ln_fused"})):
        assert TT._t2_ln_fused(True, 11, False, False, None, 0, None) == 3   # T2PK + ln_batch
        assert TT._t2_ln_fused(True, None, False, False, None, 0, None) == 1  # seq + ln_batch
        assert TT._t2_ln_fused(False, None, False, False, None, 0, None) == 0


def test_t2pk_l1_accounting_352_b4_fits_wormhole():
    ttnn = pytest.importorskip("ttnn")
    wh_limit = int(0.91 * 1_499_136)
    cb_bytes = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2,
        xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=True, stats=False, pk_in=2,
    )
    assert cb_bytes <= wh_limit, f"352 b4 T2PK Mb=2 + ln_batch CB bytes {cb_bytes} > WH limit {wh_limit}"
