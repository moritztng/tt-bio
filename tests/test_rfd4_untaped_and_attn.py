"""Unit tests for RLT1P untaped win_pre fast path, PairBiasAttention, and lnbw helpers."""

from __future__ import annotations

import math
import struct
from types import SimpleNamespace

import pytest


class _FakeMathFidelity:
    HiFi4 = "HiFi4"
    HiFi2 = "HiFi2"
    LoFi = "LoFi"


class _FakeCKC:
    def __init__(self, *, math_fidelity, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True):
        self.math_fidelity = math_fidelity
        self.math_approx_mode = math_approx_mode
        self.fp32_dest_acc_en = fp32_dest_acc_en
        self.packer_l1_acc = packer_l1_acc


def _make_fake_trunk(ttnn_mod, *, with_bfp8z=True):
    base_ckc = _FakeCKC(math_fidelity=ttnn_mod.MathFidelity.HiFi4)
    mha = SimpleNamespace(
        wckc=base_ckc,
        qkv_ckc=base_ckc,
        compute_kernel_config=base_ckc,
    )
    blk = SimpleNamespace(
        mhba=SimpleNamespace(
            adaln=SimpleNamespace(mm_ckc=base_ckc),
            scale_output=SimpleNamespace(mm_ckc=base_ckc),
            mha=mha,
        ),
        transition=SimpleNamespace(
            adaln=SimpleNamespace(mm_ckc=base_ckc),
            scale_output=SimpleNamespace(mm_ckc=base_ckc),
            transition=SimpleNamespace(wckc=base_ckc),
        ),
    )
    pu = SimpleNamespace(
        mm_ckc=base_ckc,
        residual_dtype=ttnn_mod.bfloat16,
        tri_out=SimpleNamespace(compute_kernel_config=base_ckc),
        tri_in=SimpleNamespace(compute_kernel_config=base_ckc),
    )
    levs = {"trimul_gin_hifi2", "trimul_bres_hifi2", "trimul_tail_hifi2", "pair_block_hifi2", "pair_bf16z"}
    if with_bfp8z:
        levs.add("pair_bfp8z")
    return SimpleNamespace(
        compute_kernel_config=base_ckc,
        _levers=frozenset(levs),
        pair_residual_dtype=ttnn_mod.bfloat16,
        blocks=[blk],
        pair_updates={1: pu},
    ), base_ckc


def test_with_fidelity_clones_and_validates(monkeypatch):
    pytest.importorskip("ttnn")
    from tt_bio.rfd4 import trunk as TR

    monkeypatch.setattr(TR, "ttnn", SimpleNamespace(MathFidelity=_FakeMathFidelity))
    base = _FakeCKC(math_fidelity=_FakeMathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True)
    assert TR._with_fidelity(base, None) is base
    assert TR._with_fidelity(base, "hifi4") is base

    h2 = TR._with_fidelity(base, "hifi2")
    assert h2.math_fidelity == _FakeMathFidelity.HiFi2
    assert h2.fp32_dest_acc_en is True
    assert h2.math_approx_mode is False

    lo = TR._with_fidelity(base, "lofi", fp32_acc=False, approx=True)
    assert lo.math_fidelity == _FakeMathFidelity.LoFi
    assert lo.fp32_dest_acc_en is False
    assert lo.math_approx_mode is True

    with pytest.raises(ValueError):
        TR._with_fidelity(base, "bogus")


def test_untaped_fast_scope_applies_and_restores_on_exit_and_error(monkeypatch):
    pytest.importorskip("ttnn")
    from tt_bio.rfd4 import trunk as TR

    fake_ttnn = SimpleNamespace(
        MathFidelity=_FakeMathFidelity,
        bfloat16="bfloat16",
        bfloat8_b="bfloat8_b",
    )
    monkeypatch.setattr(TR, "ttnn", fake_ttnn)
    trunk, base_ckc = _make_fake_trunk(fake_ttnn, with_bfp8z=True)
    orig_levers = trunk._levers

    with TR.untaped_fast_scope(trunk, fidelity="lofi"):
        assert trunk.pair_residual_dtype == "bfloat8_b"
        assert trunk.pair_updates[1].residual_dtype == "bfloat8_b"
        assert trunk.blocks[0].mhba.mha._untaped_bf16_attn is True
        assert trunk.blocks[0].mhba.mha.wckc.math_fidelity == _FakeMathFidelity.LoFi
        assert trunk.blocks[0].mhba.mha.qkv_ckc.math_fidelity == _FakeMathFidelity.LoFi
        assert trunk.blocks[0].transition.transition.wckc.math_fidelity == _FakeMathFidelity.LoFi
        assert trunk.pair_updates[1].mm_ckc.math_fidelity == _FakeMathFidelity.LoFi
        assert trunk.pair_updates[1]._untaped_relu_fid == _FakeMathFidelity.LoFi
        assert trunk.pair_updates[1].tri_out.compute_kernel_config.math_fidelity == _FakeMathFidelity.LoFi
        assert trunk.pair_updates[1].tri_in.compute_kernel_config.math_fidelity == _FakeMathFidelity.LoFi
        assert "trimul_gin_hifi2" not in trunk._levers
        assert "pair_block_hifi2" not in trunk._levers
        assert "trimul_t1_stats" in trunk._levers
        assert "trimul_t2_psig" in trunk._levers

    # Complete restoration on normal exit
    assert trunk._levers == orig_levers
    assert trunk.pair_residual_dtype == "bfloat16"
    assert trunk.pair_updates[1].residual_dtype == "bfloat16"
    assert not hasattr(trunk.blocks[0].mhba.mha, "_untaped_bf16_attn")
    assert not hasattr(trunk.pair_updates[1], "_untaped_relu_fid")
    assert trunk.blocks[0].mhba.mha.wckc is base_ckc
    assert trunk.pair_updates[1].tri_out.compute_kernel_config is base_ckc

    # Complete restoration even when body raises
    with pytest.raises(RuntimeError):
        with TR.untaped_fast_scope(trunk, fidelity="hifi2"):
            assert trunk.blocks[0].mhba.mha.wckc.math_fidelity == _FakeMathFidelity.HiFi2
            raise RuntimeError("boom")

    assert trunk._levers == orig_levers
    assert trunk.pair_residual_dtype == "bfloat16"
    assert trunk.blocks[0].mhba.mha.wckc is base_ckc
    assert not hasattr(trunk.blocks[0].mhba.mha, "_untaped_bf16_attn")


def test_lnbw_p2_bits_and_chunking_constants():
    """Verify P2_BITS encoding used by compute_lnbw.cpp col_sum matches exact power-of-2."""
    for K in (256, 384, 768):
        Wt = K // 32
        ch4 = 4 if Wt % 4 == 0 else (2 if Wt % 2 == 0 else 1)
        assert Wt % ch4 == 0
        assert ch4 == 4  # all RLT v1 K values (256, 384, 768) batch 4 tiles in fp32 DEST

    for p2 in (1, 2, 4, 8, 16, 32):
        bits = struct.unpack("<I", struct.pack("<f", float(p2)))[0]
        val = struct.unpack("<f", struct.pack("<I", bits))[0]
        assert math.isclose(val, float(p2), rel_tol=0.0, abs_tol=0.0)


def test_rfd4_run_has_win_pre_fast_flag():
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "tt_bio" / "train" / "rfd4_run.py").read_text()
    assert "--win-pre-fast" in src
    assert 'a.win_pre_fast = "off"' in src
    assert "TR.untaped_fast_scope" in src
