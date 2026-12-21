"""Card-free unit tests for tt_bio.pair_ln and Blackhole-only guards."""
from __future__ import annotations

import types

import ttnn

from tt_bio import pair_ln as PL
from tt_bio import tenstorrent as T


def test_split_rows_covers_all_rows_aligned():
    for m, ncores, step in ((8192, 120, 1), (8192, 120, 2), (8192, 120, 4), (2048, 120, 2), (18432, 110, 4)):
        splits = PL._split_rows(m, ncores, step)
        assert len(splits) == ncores
        assert sum(n for _, n in splits) == m
        assert all(r0 % step == 0 and n % step == 0 for r0, n in splits)
        cur = 0
        for r0, n in splits:
            assert r0 == cur
            cur += n
        assert cur == m
        ns = [n for _, n in splits]
        assert max(ns) - min(ns) <= step


def test_hm_step_l1_vs_dram(monkeypatch):
    monkeypatch.setattr(PL, "HM_SPLIT", None)
    l1_out = types.SimpleNamespace(memory_config=lambda: ttnn.L1_MEMORY_CONFIG)
    dr_out = types.SimpleNamespace(memory_config=lambda: ttnn.DRAM_MEMORY_CONFIG)
    assert PL._hm_step(l1_out, 16, 8192) == 2
    assert PL._hm_step(dr_out, 16, 8192) == 4
    assert PL._hm_step(l1_out, 0, 8192) == 1


def test_u_stride_coprime():
    for n_units in (128, 512, 1152, 2048):
        s = PL._u_stride(n_units, 17)
        import math
        assert math.gcd(s, n_units) == 1
    assert PL._u_stride(512, 1) == 1


def test_cb_bytes_within_blackhole_l1():
    # S=512 K=128 (kt=4), CMP_BATCH=4, RB=4, WB=4
    assert PL._cb_bytes(4, 0, 4, 0, 4, 4) < 400_000
    assert PL._cb_bytes(4, 1, 4, 16, 4, 4) < 450_000


def test_pair_ln_declines_when_taping(monkeypatch):
    from tt_bio import ops
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    monkeypatch.setattr(ops, "taping", lambda: True)
    assert PL.pair_ln(None, None, None, (8, 9)) is None
    assert PL.pair_ln_proj_hm(None, None, None, None, None, (8, 9)) is None


def test_levers_registered_and_boltz2_bh_normal_only():
    import tt_bio.boltz2 as B

    for name in ("pair_ln", "pair_ln_hm", "apb_qkvf_bf16"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name in B.BH_LEVERS_NORMAL
        assert name not in B.WH_LEVERS_NORMAL
        assert name not in B.WH_LEVERS_FAST
