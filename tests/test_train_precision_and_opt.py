"""CPU unit tests for training math fidelity, selective BFP8 config, and NS/SPMD opt flags."""
from __future__ import annotations

import sys
import types
import pytest


def _ensure_fake_ttnn(monkeypatch):
    """Install a minimal ttnn stub if ttnn is unavailable in a CPU-only test env."""
    if "ttnn" in sys.modules:
        return sys.modules["ttnn"]
    try:
        import ttnn  # noqa: F401
        return ttnn
    except ImportError:
        pass

    class _FakeFidelity:
        HiFi4 = "HiFi4"
        HiFi3 = "HiFi3"
        HiFi2 = "HiFi2"
        LoFi = "LoFi"

    class _FakeCKC:
        def __init__(self, math_fidelity="HiFi4", math_approx_mode=False,
                     fp32_dest_acc_en=True, packer_l1_acc=True):
            self.math_fidelity = math_fidelity
            self.math_approx_mode = math_approx_mode
            self.fp32_dest_acc_en = fp32_dest_acc_en
            self.packer_l1_acc = packer_l1_acc

    import importlib.machinery

    class _FakeTTNN(types.ModuleType):
        def __getattr__(self, name):
            if name.startswith("__"):
                raise AttributeError(name)
            cls = type(name, (), {"__init__": lambda self, *a, **k: None})
            setattr(self, name, cls)
            return cls

    stub = _FakeTTNN("ttnn")
    stub.__spec__ = importlib.machinery.ModuleSpec("ttnn", None)
    stub.float32 = "f32"
    stub.bfloat16 = "bf16"
    stub.bfloat8_b = "bfp8"
    stub.bfloat4_b = "bfp4"
    stub.uint32 = "u32"
    stub.int32 = "i32"
    stub.uint16 = "u16"
    stub.TILE_LAYOUT = "TILE"
    stub.ROW_MAJOR_LAYOUT = "RM"
    stub.TILE_SIZE = 32
    stub.MathFidelity = _FakeFidelity
    stub.WormholeComputeKernelConfig = _FakeCKC
    stub.Tensor = type("FakeTensor", (), {})
    stub.DeviceComputeKernelConfig = object
    stub.DRAM_MEMORY_CONFIG = "DRAM"
    stub.L1_MEMORY_CONFIG = "L1"
    stub.UnaryOpType = types.SimpleNamespace(RELU="RELU", SILU="SILU", SIGMOID="SIGMOID")
    stub.CoreGrid = lambda y=1, x=1: types.SimpleNamespace(y=y, x=x)
    stub.NOC = types.SimpleNamespace(NOC_0="NOC_0", NOC_1="NOC_1")
    stub.DataFormat = types.SimpleNamespace(Float32="Float32", Float16_b="Float16_b", Bfp8_b="Bfp8_b")
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    import tt_bio.metal_overlay as _mo
    monkeypatch.setattr(_mo, "enable", lambda names: None)
    return stub


def test_autograd_bw_matmul_fidelity_state_and_validation(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio import autograd as ag

    prev = ag.get_matmul_bw_fidelity()
    try:
        assert ag.set_matmul_bw_fidelity("hifi2") == prev
        assert ag.get_matmul_bw_fidelity() == "hifi2"
        assert ag.set_matmul_bw_fidelity("lofi") == "hifi2"
        assert ag.get_matmul_bw_fidelity() == "lofi"
        assert ag.set_matmul_bw_fidelity("hifi4") == "lofi"
        assert ag.get_matmul_bw_fidelity() is None
        assert ag.set_matmul_bw_fidelity(None) is None
        with pytest.raises(ValueError, match="unknown matmul backward fidelity"):
            ag.set_matmul_bw_fidelity("bogus")
    finally:
        ag.set_matmul_bw_fidelity(prev)


def test_autograd_bw_matmul_config_preserves_fp32(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio import autograd as ag

    bf16_t = types.SimpleNamespace(dtype=ttnn.bfloat16)
    bfp8_t = types.SimpleNamespace(dtype=ttnn.bfloat8_b)
    fp32_t = types.SimpleNamespace(dtype=ttnn.float32)

    prev = ag.get_matmul_bw_fidelity()
    try:
        ag.set_matmul_bw_fidelity("hifi4")
        assert ag.bw_matmul_config(bf16_t, bf16_t).math_fidelity == ttnn.MathFidelity.HiFi4

        ag.set_matmul_bw_fidelity("hifi2")
        cfg_bf = ag.bw_matmul_config(bf16_t, bfp8_t)
        assert cfg_bf.math_fidelity == ttnn.MathFidelity.HiFi2
        assert cfg_bf.fp32_dest_acc_en is True
        assert cfg_bf.packer_l1_acc is True
        # Float32 operands (attn_fp32) must always stay on precise_config (HiFi4).
        assert ag.bw_matmul_config(fp32_t, bf16_t).math_fidelity == ttnn.MathFidelity.HiFi4
        assert ag.bw_matmul_config(bf16_t, fp32_t).math_fidelity == ttnn.MathFidelity.HiFi4

        ag.set_matmul_bw_fidelity("lofi")
        assert ag.bw_matmul_config(bf16_t, bf16_t).math_fidelity == ttnn.MathFidelity.LoFi
        assert ag.bw_matmul_config(fp32_t, fp32_t).math_fidelity == ttnn.MathFidelity.HiFi4
    finally:
        ag.set_matmul_bw_fidelity(prev)


def test_trunk_with_fidelity_preserves_acc_flags(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import trunk as TR

    base = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    assert TR._with_fidelity(base, None) is base
    assert TR._with_fidelity(base, "hifi4") is base
    c2 = TR._with_fidelity(base, "hifi2")
    assert c2.math_fidelity == ttnn.MathFidelity.HiFi2
    assert c2.fp32_dest_acc_en is True and c2.packer_l1_acc is True and c2.math_approx_mode is False
    cl = TR._with_fidelity(base, "lofi")
    assert cl.math_fidelity == ttnn.MathFidelity.LoFi
    assert cl.fp32_dest_acc_en is True and cl.packer_l1_acc is True
    with pytest.raises(ValueError, match="unknown matmul fidelity"):
        TR._with_fidelity(base, "hifi99")


def test_newton_schulz_mode_validation(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio.train.device_optim import newton_schulz_device

    with pytest.raises(ValueError, match="unknown newton_schulz_device mode"):
        newton_schulz_device(None, mode="invalid_mode")
    with pytest.raises(ValueError, match="below 100"):
        newton_schulz_device(None, steps=100, mode="bf16_lofi")
