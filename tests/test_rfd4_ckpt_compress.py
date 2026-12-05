"""CPU unit tests for RFD4 pair checkpoint planning, sublayer scheduling, and TraceScratch auto-hole."""
from __future__ import annotations

from types import SimpleNamespace

import pytest


def test_parse_pair_ckpt_spec_defaults_and_explicit(monkeypatch):
    from tt_bio.rfd4.trunk_ckpt import PairCkptPlan, parse_pair_ckpt_spec

    monkeypatch.delenv("TT_BIO_PAIR_CKPT", raising=False)

    # mbs=4 default: sublayer-split + biases/write/trans live + partial live tris
    p4 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=4)
    assert isinstance(p4, PairCkptPlan)
    assert p4.split_pu is True
    assert p4.pair_full_groups == 0
    assert p4.trans_live == 7
    assert p4.tri_live > 0

    # mbs=6 default: sublayer-split, compact trans live, tris checkpointed
    p6 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=6)
    assert p6.split_pu is True
    assert p6.tri_live == 0

    # mbs=8 default: minimal retained DRAM with sublayer-split
    p8 = parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=8)
    assert p8.split_pu is True
    assert p8.trans_live == 0 and p8.tri_live == 0

    # pair:K preserves pair_full_groups=K
    pk = parse_pair_ckpt_spec("pair:3", n_groups=8, n_pu=7, micro_bs=4)
    assert pk.pair_full_groups == 3
    assert pk.split_pu is True

    # Explicit key=value spec
    pe = parse_pair_ckpt_spec("pair:biases=1,write=0,trans=5,tri=6,ctrans=1,ctri=1", n_groups=8, n_pu=7, micro_bs=4)
    assert pe.biases_live is True
    assert pe.write_live is False
    assert pe.trans_live == 5
    assert pe.tri_live == 6
    assert pe.compress_trans is True
    assert pe.compress_tri is True

    # Legacy opt-out returns None so trunk.py runs the original monolithic pair loop
    monkeypatch.setenv("TT_BIO_PAIR_CKPT", "legacy")
    assert parse_pair_ckpt_spec("pair", n_groups=8, n_pu=7, micro_bs=4) is None

    with pytest.raises(ValueError):
        parse_pair_ckpt_spec("pair:bogus=1", n_groups=8, n_pu=7, micro_bs=4)


def test_spmd_tracer_auto_hole_sizing(monkeypatch):
    import sys
    import types
    from tt_bio.train.spmd_trace import SPMDMeshTracer

    fake_ttnn = types.SimpleNamespace(
        BufferType=types.SimpleNamespace(DRAM="DRAM"),
        get_memory_view=lambda dev, bt: types.SimpleNamespace(
            largest_contiguous_bytes_free_per_bank=2433 << 20,
        ),
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake_ttnn)

    # Default 1850 MiB/bank at mbs=4 expands up to 2176 MiB/bank (2433 - 224 = 2209 -> floor64 = 2176)
    tr4 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr4._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr4.hole_per_bank == 2176 << 20

    # Default at mbs=6 leaves 320 MiB/bank outside -> 2048 MiB/bank
    tr6 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr6._tune_hole_for_win_pair(SimpleNamespace(shape=(6, 256, 256, 384)))
    assert tr6.hole_per_bank == 2048 << 20

    # Default at mbs=8 leaves 384 MiB/bank outside -> 1920 MiB/bank
    tr8 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1850 << 20)
    tr8._tune_hole_for_win_pair(SimpleNamespace(shape=(8, 256, 256, 384)))
    assert tr8.hole_per_bank == 1920 << 20

    # Explicit user --trace-hole-mib is never overridden
    tr_exp = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1984 << 20)
    tr_exp._tune_hole_for_win_pair(SimpleNamespace(shape=(4, 256, 256, 384)))
    assert tr_exp.hole_per_bank == 1984 << 20

    # mbs=1 untouched
    tr1 = SPMDMeshTracer(object(), enabled=True, hole_per_bank=1600 << 20)
    tr1._tune_hole_for_win_pair(SimpleNamespace(shape=(1, 256, 256, 384)))
    assert tr1.hole_per_bank == 1600 << 20
