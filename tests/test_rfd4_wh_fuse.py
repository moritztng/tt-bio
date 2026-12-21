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
    monkeypatch.setattr(TT, "T1_PSIG_NOSTALL", False)
    monkeypatch.setattr(TT, "T2_LN_BLK", None)
    monkeypatch.setattr(TT, "T2_PSIG_FIRST", None)
    assert TT._t1_ln_blk() == (4 if wormhole else 1)
    assert TT._t1_psig_nostall() is False
    assert TT._t2_ln_blk() == (4 if wormhole else 1)
    # T2_PSIG_FIRST: always on BH; on WH only under T2PK (retile is not None) so non-PK b1 avoids the sig6 stall.
    assert TT._t2_psig_first(2, None) is (not wormhole)
    assert TT._t2_psig_first(2, object()) is True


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
    # On WH (8, 12), ln_batch activates for batch >= 2 unconditionally, and at batch 1 only under trimul_ln_fused.
    with T.lever_scope(frozenset()):
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=4) is True
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=1) is False
    with T.lever_scope(frozenset({"trimul_ln_fused"})):
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=1) is True
    # Blackhole stays gated at kt <= 4 by default, and enables (8, 12) under trimul_ln_fused (Run 8 noenv PASS).
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    with T.lever_scope(frozenset()):
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=4) is False
    with T.lever_scope(frozenset({"trimul_ln_fused"})):
        assert TT._t2_ln_batch_on(8, 12, 2, False, False, None, 0, None, room, psig=2, batch=4) is True

    with T.lever_scope(frozenset()):
        assert TT._t2_ln_fused(True, 11, False, False, None, 0, None) == 0
    with T.lever_scope(frozenset({"trimul_ln_fused"})):
        assert TT._t2_ln_fused(True, 11, False, False, None, 0, None) == 3   # T2PK + ln_batch
        assert TT._t2_ln_fused(True, None, False, False, None, 0, None) == 1  # seq + ln_batch
        assert TT._t2_ln_fused(False, None, False, False, None, 0, None) == 0
    # Forced T2_LN_FUSED must still return 0 when L1 cap rejected ln_batch (w4b-t2pk-diag: 1592608 B > 1499136 B).
    monkeypatch.setattr(TT, "T2_LN_FUSED", 3)
    assert TT._t2_ln_fused(False, 16, False, False, None, 0, None) == 0
    assert TT._t2_ln_fused(True, 16, False, False, None, 0, None) == 3


def test_t2pk_l1_accounting_352_b4_fits_wormhole():
    ttnn = pytest.importorskip("ttnn")
    wh_limit = int(0.91 * 1_499_136)
    cb_bytes = TT._t2pk_cb_bytes(
        kt=8, nt=12, Mb=2,
        xdt=ttnn.bfloat8_b, gdt=ttnn.bfloat8_b, zdt=ttnn.bfloat16,
        psig=2, ln_batch=True, stats=False, pk_in=2,
    )
    assert cb_bytes <= wh_limit, f"352 b4 T2PK Mb=2 + ln_batch CB bytes {cb_bytes} > WH limit {wh_limit}"


def test_t2pk_preflight_avoids_memory_view_and_gates_shapes(monkeypatch):
    ttnn = pytest.importorskip("ttnn")

    class FakeTensor:
        def __init__(self, shape, dtype):
            self.shape = shape
            self.padded_shape = shape
            self.dtype = dtype
            self.layout = ttnn.TILE_LAYOUT

        def memory_config(self):
            return ttnn.DRAM_MEMORY_CONFIG

    monkeypatch.setattr(T, "_l1_bank_bytes", lambda: 1_499_136)
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(TT, "T2PK_MB", None)
    monkeypatch.setattr(TT, "_cb_room", lambda _tt: (_ for _ in ()).throw(AssertionError("must not call _cb_room")))

    with T.lever_scope(frozenset({"trimul_t2pk", "trimul_t2_psig", "trimul_sig6"})):
        # 352 b4 bfp8 x -> passes preflight
        xcm4 = FakeTensor([4, 256, 352, 352], ttnn.bfloat8_b)
        x4 = FakeTensor([4, 352, 352, 256], ttnn.bfloat8_b)
        g4 = FakeTensor([4, 352, 352, 384], ttnn.bfloat8_b)
        z4 = FakeTensor([4, 352, 352, 384], ttnn.bfloat16)
        assert TT.t2pk_preflight(xcm4, x4, 8, 12, (8, 9), g4, z4) is None
        # 352 b1 bf16 x -> declines on balance in pure host check (no get_memory_view)
        xcm1 = FakeTensor([1, 256, 352, 352], ttnn.bfloat16)
        x1 = FakeTensor([1, 352, 352, 256], ttnn.bfloat16)
        g1 = FakeTensor([1, 352, 352, 384], ttnn.bfloat8_b)
        z1 = FakeTensor([1, 352, 352, 384], ttnn.bfloat16)
        assert TT.t2pk_preflight(xcm1, x1, 8, 12, (8, 9), g1, z1) == "balance"
        # 512 b1 bf16 x (256 units, bal=0.889) -> declines on l1 in pure host check
        xcm5 = FakeTensor([1, 256, 512, 512], ttnn.bfloat16)
        x5 = FakeTensor([1, 512, 512, 256], ttnn.bfloat16)
        g5 = FakeTensor([1, 512, 512, 384], ttnn.bfloat8_b)
        z5 = FakeTensor([1, 512, 512, 384], ttnn.bfloat16)
        assert TT.t2pk_preflight(xcm5, x5, 8, 12, (8, 9), g5, z5) == "l1"


def test_x8t_out_admits_stream32_for_rfd4_and_refuses_bare_update():
    """`_x8t_out` must stay True for RFD4's `stream32` pair stream (add_to_input=False) so `pair_x8t`
    and `trimul_t2pk` both engage, while still refusing callers that add the update themselves (OF3 conf)."""
    from types import SimpleNamespace
    tri = T.TriangleMultiplication.__new__(T.TriangleMultiplication)
    tri.out_p_weight = SimpleNamespace(shape=(256, 384))
    tri.p_out_bias = None
    with T.lever_scope(frozenset({"pair_x8t"})):
        assert tri._x8t_out(add_to_input=True, stream32=None) is True
        assert tri._x8t_out(add_to_input=False, stream32=object()) is True
        assert tri._x8t_out(add_to_input=False, stream32=None) is False
        tri.p_out_bias = object()
        assert tri._x8t_out(add_to_input=False, stream32=object()) is False

