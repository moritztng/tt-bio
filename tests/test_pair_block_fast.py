"""Card-free unit tests for `pair_block_fast` and `pair_block_lofi` lever wiring and `pair_relu` defines."""
from types import SimpleNamespace

import pytest
import torch
import ttnn

import tt_bio.pair_swiglu_ws as W
import tt_bio.tenstorrent as T
from tt_bio.rfd4 import trunk as TR


def _fake_tensor(shape=(4, 352, 352, 384), dtype=ttnn.bfloat16):
    return SimpleNamespace(
        shape=shape,
        padded_shape=shape,
        dtype=dtype,
        device=lambda: None,
    )


def test_pair_block_fast_and_lofi_lever_sets(monkeypatch):
    for name in ("pair_block_fast", "pair_block_lofi", "pair_block_lofi_h2"):
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in TR.TRAIN_DROPS
        assert name not in T.NORMAL_LEVERS
        assert name not in T.FAST_LEVERS
        assert name not in TR.NORMAL_LEVERS
        assert name not in TR.FAST_LEVERS
    assert "pair_block_fast" not in TR.WH_NORMAL_LEVERS
    assert "pair_block_fast" not in TR.WH_FAST_LEVERS
    for name in ("pair_block_lofi", "pair_block_lofi_h2"):
        assert name in TR.WH_NORMAL_LEVERS
        assert name in TR.WH_FAST_LEVERS
        assert name not in TR.BH_NORMAL_LEVERS or name == "pair_block_lofi"
        assert name not in TR.BH_FAST_LEVERS or name == "pair_block_lofi"
    assert "pair_block_lofi_h2" not in TR.BH_NORMAL_LEVERS
    assert "pair_block_lofi_h2" not in TR.BH_FAST_LEVERS
    monkeypatch.delenv("TT_BIO_LEVERS", raising=False)
    monkeypatch.setattr(T, "is_wormhole", lambda: True)
    for fast in (False, True):
        monkeypatch.setattr(T, "_FAST_MODE", fast)
        for name in ("pair_block_lofi", "pair_block_lofi_h2"):
            assert name in TR.mode_levers(training=False)
            assert name not in TR.mode_levers(training=True)
    monkeypatch.setattr(T, "is_wormhole", lambda: False)
    for fast in (False, True):
        monkeypatch.setattr(T, "_FAST_MODE", fast)
        assert "pair_block_lofi_h2" not in TR.mode_levers(training=False)
        assert "pair_block_lofi_h2" not in TR.mode_levers(training=True)


def test_pair_relu_default_defines_unchanged(monkeypatch):
    seen = []

    def fake_run(x, w1, w2, fidelity, defines, silu_poly, ln, resid, bias=None, resid_src=None, pb=None):
        seen.append((fidelity, dict(defines), pb is not None, resid_src is not None))
        return resid if resid is not None else x

    monkeypatch.setattr(W, "_run", fake_run)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **kw: _fake_tensor())
    monkeypatch.setattr(T, "is_wormhole", lambda: True)

    x = _fake_tensor()
    ln = (object(), object(), 1e-5)
    pb = (object(), 1e-5, 16, 2)

    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.HiFi2, ln=ln, resid=x, pb=pb)
    fid, d, has_pb, _ = seen[-1]
    assert fid == ttnn.MathFidelity.HiFi2 and has_pb
    assert d["WS_RESID"] == "1" and d["WS_RES32"] == "1" and d["WS_RES_NOCOPY"] == "1"
    for k in ("WS_RES_X", "WS_PACK_RELU", "LN_BLK", "LN_NO_GB", "LN_MMRED", "LN_FAST_VAR",
              "LN_FAST_MEAN", "WS_PB_SQ1", "WS_ACT8", "LN_FIDELITY", "WS_PB_FID"):
        assert k not in d

    # No residual, no pb: empty defines
    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.HiFi4, ln=ln)
    assert seen[-1][1] == {}


def test_pair_relu_fast_and_lofi_defines(monkeypatch):
    seen = []

    def fake_run(x, w1, w2, fidelity, defines, silu_poly, ln, resid, bias=None, resid_src=None, pb=None):
        seen.append((fidelity, dict(defines)))
        return resid if resid is not None else x

    monkeypatch.setattr(W, "_run", fake_run)
    monkeypatch.setattr(ttnn, "allocate_tensor_on_device", lambda *a, **kw: _fake_tensor())
    monkeypatch.setattr(T, "is_wormhole", lambda: True)

    x = _fake_tensor()
    ln = (object(), object(), 1e-5)
    pb = (object(), 1e-5, 16, 2)

    # pair_block_fast with pb
    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.HiFi2, ln=ln, resid=x, pb=pb,
                fast=True, folded=True)
    fid, d = seen[-1]
    assert fid == ttnn.MathFidelity.HiFi2
    assert d["WS_RESID"] == "1" and d["WS_RES_X"] == "1"
    assert "WS_RES32" not in d and "WS_RES_NOCOPY" not in d
    assert d["WS_PACK_RELU"] == "1" and d["WS_PB_SQ1"] == "1"
    assert d["LN_BLK"] == "4" and d["LN_NO_GB"] == "1" and d["LN_MMRED"] == "1"
    assert d["LN_FAST_VAR"] == "1" and d["LN_FAST_MEAN"] == "1"
    assert "WS_ACT8" not in d and "LN_FIDELITY" not in d and "WS_PB_FID" not in d

    # pair_block_lofi with pb (LoFi fc1/fc3, HiFi4 LN/PB, WS_ACT8)
    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.LoFi, ln=ln, resid=x, pb=pb,
                fast=True, folded=True, act8=True, aux_fidelity=ttnn.MathFidelity.HiFi4)
    fid, d = seen[-1]
    assert fid == ttnn.MathFidelity.LoFi
    assert d["WS_ACT8"] == "1"
    assert d["LN_FIDELITY"] == "MathFidelity::HiFi4"
    assert d["WS_PB_FID"] == "MathFidelity::HiFi4"
    assert "LN_FUSE_RSTD" not in d and "WS_PB_NO_ZB_PACK" not in d

    # pair_block_lofi_h2 with pb on bf16 and bfp8 pair streams
    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.LoFi, ln=ln, resid=x, pb=pb,
                fast=True, folded=True, act8=True, aux_fidelity=ttnn.MathFidelity.HiFi2, ln_pb_fast=True)
    fid, d = seen[-1]
    assert fid == ttnn.MathFidelity.LoFi
    assert d["LN_FIDELITY"] == "MathFidelity::HiFi2" and d["WS_PB_FID"] == "MathFidelity::HiFi2"
    assert d["LN_FUSE_RSTD"] == "1" and d["WS_FC1_SRCAREG"] == "1"
    assert d["WS_PB_NO_ZB_PACK"] == "1" and d["WS_PB_NO_RECFG"] == "1"
    assert "WS_PB_MIN_RECFG" not in d

    x8 = _fake_tensor(dtype=ttnn.bfloat8_b)
    W.pair_relu(x8, None, None, None, None, fidelity=ttnn.MathFidelity.LoFi, ln=ln, resid=x8, pb=pb,
                fast=True, folded=True, act8=True, aux_fidelity=ttnn.MathFidelity.HiFi2, ln_pb_fast=True)
    _, d = seen[-1]
    assert d["WS_Z8"] == "1" and d["WS_PB_MIN_RECFG"] == "1"
    assert "WS_PB_NO_RECFG" not in d

    # Separate float32 residual stream must NOT use WS_RES_X
    r32 = _fake_tensor(dtype=ttnn.float32)
    W.pair_relu(x, None, None, None, None, fidelity=ttnn.MathFidelity.HiFi2, ln=ln, resid=r32,
                fast=True, folded=True)
    _, d = seen[-1]
    assert d["WS_RESID"] == "1" and d["WS_RES32"] == "1"
    assert "WS_RES_X" not in d and "WS_RES_NOCOPY" not in d
    assert d["LN_NO_GB"] == "1" and d["WS_PACK_RELU"] == "1"


def test_relu_weights_folded_algebraic_identity(monkeypatch):
    captured = {}

    def fake_relu_weights(w1, b1, w2, b2, device, dtype=ttnn.bfloat16):
        captured["w1"], captured["b1"], captured["w2"], captured["b2"] = w1, b1, w2, b2
        return w1, b1, w2, b2

    monkeypatch.setattr(W, "relu_weights", fake_relu_weights)
    g = torch.Generator().manual_seed(7)
    x = torch.randn(16, 384, generator=g, dtype=torch.float64)
    w1 = torch.randn(384, 768, generator=g, dtype=torch.float64)
    b1 = torch.randn(768, generator=g, dtype=torch.float64)
    w2 = torch.randn(768, 384, generator=g, dtype=torch.float64)
    b2 = torch.randn(384, generator=g, dtype=torch.float64)
    ln_w = torch.randn(384, generator=g, dtype=torch.float64)
    ln_b = torch.randn(384, generator=g, dtype=torch.float64)

    W.relu_weights_folded(w1.float(), b1.float(), w2.float(), b2.float(), ln_w.float(), ln_b.float(), None)
    ref = torch.nn.functional.layer_norm(x, (384,), ln_w, ln_b, 1e-5) @ w1 + b1
    xn0 = torch.nn.functional.layer_norm(x, (384,), None, None, 1e-5)
    got = xn0 @ captured["w1"].double() + captured["b1"].double()
    rel = ((got - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert rel < 1e-6
