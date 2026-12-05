# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU unit tests for `tt_bio.rfd4.pair_precision` and `#22+#29` TriMul BMM composition."""
from __future__ import annotations

import importlib.machinery
import sys
import types

import pytest


def _ensure_fake_ttnn(monkeypatch):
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
        def __init__(
            self,
            math_fidelity="HiFi4",
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        ):
            self.math_fidelity = math_fidelity
            self.math_approx_mode = math_approx_mode
            self.fp32_dest_acc_en = fp32_dest_acc_en
            self.packer_l1_acc = packer_l1_acc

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
    stub.DRAM_MEMORY_CONFIG = types.SimpleNamespace(
        buffer_type="DRAM", memory_layout="INTERLEAVED"
    )
    stub.L1_MEMORY_CONFIG = types.SimpleNamespace(
        buffer_type="L1", memory_layout="INTERLEAVED"
    )
    stub.UnaryOpType = types.SimpleNamespace(RELU="RELU", SILU="SILU", SIGMOID="SIGMOID")
    stub.CoreGrid = lambda y=1, x=1: types.SimpleNamespace(y=y, x=x)
    stub.NOC = types.SimpleNamespace(NOC_0="NOC_0", NOC_1="NOC_1")
    stub.DataFormat = types.SimpleNamespace(
        Float32="Float32", Float16_b="Float16_b", Bfp8_b="Bfp8_b"
    )
    stub.BufferType = types.SimpleNamespace(DRAM="DRAM", L1="L1")
    stub.TensorMemoryLayout = types.SimpleNamespace(INTERLEAVED="INTERLEAVED")
    monkeypatch.setitem(sys.modules, "ttnn", stub)
    import tt_bio.metal_overlay as _mo

    monkeypatch.setattr(_mo, "enable", lambda names: None)
    return stub


def _fake_tensor(ttnn, shape, dtype, buf_type=None):
    mc = types.SimpleNamespace(
        buffer_type=buf_type if buf_type is not None else ttnn.BufferType.DRAM,
        memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
    )
    return types.SimpleNamespace(
        shape=shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, memory_config=lambda: mc
    )


def test_resolve_policy_presets_and_validation(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import pair_precision as PP

    # Legacy stock modes must NOT install hooks
    for bfp8 in ("none", "mlp", "mlp_act", "trunk", "trunk_act"):
        p = PP.resolve_policy(train_fidelity="hifi2", train_bfp8=bfp8)
        assert not p.needs_hooks
        assert p.base_train_bfp8 == bfp8
        assert p.base_train_fidelity == "hifi2"
        assert p.trimul_bmm == "off"

    # Extended presets activate hooks cleanly
    p_bmm = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm")
    assert p_bmm.needs_hooks
    assert p_bmm.base_train_bfp8 == "mlp_act"
    assert p_bmm.trimul_bmm == "bfp8_hifi2"
    assert p_bmm.trimul_proj_bfp8 == "off"
    assert p_bmm.pair_trans_bfp8 == "w"

    p_bmm16 = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm_bf16")
    assert p_bmm16.needs_hooks
    assert p_bmm16.trimul_bmm == "bf16"

    p_dc8 = PP.resolve_policy(
        train_fidelity="hifi2", train_bfp8="pair_bmm", trimul_bmm="bfp8_dc_hifi2"
    )
    assert p_dc8.needs_hooks
    assert p_dc8.trimul_bmm == "bfp8_dc_hifi2"

    p_pair = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair")
    assert p_pair.needs_hooks
    assert p_pair.trimul_proj_bfp8 == "w"
    assert p_pair.pair_trans_bfp8 == "w"
    assert p_pair.trimul_bmm == "bfp8_hifi2"

    p_wa = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_wa")
    assert p_wa.trimul_proj_bfp8 == "wa"
    assert p_wa.pair_trans_bfp8 == "wa"

    p_all = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_all")
    assert p_all.trimul_proj_bfp8 == "wa"
    assert p_all.pair_trans_bfp8 == "all"
    assert p_all.attn_go_bfp8 is True

    # Split forward/backward fidelity presets
    p_dw = PP.resolve_policy(train_fidelity="hifi2_dw_lofi", train_bfp8="mlp_act")
    assert p_dw.needs_hooks
    assert p_dw.trunk_fidelity == "hifi2"
    assert p_dw.bwd_dx_fidelity == "hifi2"
    assert p_dw.bwd_dw_fidelity == "lofi"

    p_bwd = PP.resolve_policy(train_fidelity="hifi2_bwd_lofi", train_bfp8="mlp_act")
    assert p_bwd.bwd_dx_fidelity == "lofi"
    assert p_bwd.bwd_dw_fidelity == "lofi"

    p_pl = PP.resolve_policy(train_fidelity="hifi2_pair_lofi", train_bfp8="mlp_act")
    assert p_pl.pair_bwd_dx_fidelity == "lofi"
    assert p_pl.pair_bwd_dw_fidelity == "lofi"
    assert p_pl.bwd_dx_fidelity == "hifi2"

    p_b8l = PP.resolve_policy(train_fidelity="hifi2_bfp8_lofi", train_bfp8="pair_bmm")
    assert p_b8l.bfp8_pair_lofi is True

    with pytest.raises(ValueError):
        PP.resolve_policy(train_fidelity="bogus")
    with pytest.raises(ValueError):
        PP.resolve_policy(train_bfp8="bogus")
    with pytest.raises(ValueError):
        PP.resolve_policy(trimul_bmm="bogus")


def test_select_ckc_fp32_guard_and_bfp8_pair_lofi(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import pair_precision as PP

    ckc_h4 = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi4)
    a16 = _fake_tensor(ttnn, (262144, 384), ttnn.bfloat16)
    b16 = _fake_tensor(ttnn, (384, 1024), ttnn.bfloat16)
    a8 = _fake_tensor(ttnn, (262144, 384), ttnn.bfloat8_b)
    b8 = _fake_tensor(ttnn, (384, 1024), ttnn.bfloat8_b)
    af32 = _fake_tensor(ttnn, (262144, 384), ttnn.float32)

    # fp32 operand MUST NEVER be downgraded
    assert PP._has_fp32(af32, b16) is True
    assert PP._select_ckc(ckc_h4, af32, b16, fid="lofi", bfp8_pair_lofi=True) is ckc_h4

    # bfp8_pair_lofi only fires when BOTH operands are bfloat8_b
    c_mixed = PP._select_ckc(ckc_h4, a16, b8, fid="hifi2", bfp8_pair_lofi=True)
    assert c_mixed.math_fidelity == ttnn.MathFidelity.HiFi2
    c_both8 = PP._select_ckc(ckc_h4, a8, b8, fid="hifi2", bfp8_pair_lofi=True)
    assert c_both8.math_fidelity == ttnn.MathFidelity.LoFi

    # _is_pair_2d cleanly distinguishes pair [B*N*N, C] from trunk [B*N, C]
    assert PP._is_pair_2d(_fake_tensor(ttnn, (65536, 128), ttnn.bfloat16)) is True
    assert PP._is_pair_2d(_fake_tensor(ttnn, (262144, 384), ttnn.bfloat16)) is True
    assert PP._is_pair_2d(_fake_tensor(ttnn, (1024, 768), ttnn.bfloat16)) is False
    assert PP._is_pair_2d(_fake_tensor(ttnn, (4, 256, 256, 128), ttnn.bfloat16)) is False


def test_trimul_bmm_fused_v2_composition_eligibility(monkeypatch):
    ttnn = _ensure_fake_ttnn(monkeypatch)
    from tt_bio.rfd4 import trimul_bmm_fused as TBF

    monkeypatch.setattr(TBF, "ENABLED", True)
    # #29 trimul_in_proj_gout produces [B, N, N, 4*C + Cz] = [4, 256, 256, 1408]
    gp_gout = _fake_tensor(ttnn, (4, 256, 256, 1408), ttnn.bfloat16)
    assert TBF.eligible_pack_bfp8(gp_gout, 256) is True

    # Mixed dc=bf16 (direct from #29 trimul_back_ln_bw) + a,b=bfp8 must be eligible
    dc16 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat16)
    a8 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat8_b)
    b8 = _fake_tensor(ttnn, (4, 256, 256, 256), ttnn.bfloat8_b)
    assert TBF.eligible_bmm_bwd(dc16, a8, b8, incoming=False, out_dtype=ttnn.bfloat16) is True
    assert TBF.eligible_bmm_bwd(dc16, a8, b8, incoming=True, out_dtype=ttnn.bfloat16) is True
    # Mismatched a vs b dtypes still declined
    assert TBF.eligible_bmm_bwd(dc16, dc16, b8, incoming=False) is False


def test_precision_scope_install_and_clean_restore(monkeypatch):
    _ensure_fake_ttnn(monkeypatch)
    from tt_bio import autograd as ag
    from tt_bio import tenstorrent as T
    from tt_bio.rfd4 import pair_precision as PP
    from tt_bio.rfd4 import pair_transition as PT
    from tt_bio.rfd4 import trunk as TR

    PP.uninstall()
    orig_mul = T.TriangleMultiplication._multiply
    orig_init = T.TriangleMultiplication.__init__
    orig_gp = T.TriangleMultiplication._gp_in_chunks
    orig_attn = TR.PairBiasAttention.__init__
    orig_pt = PT.pair_transition
    orig_dx = ag._mmvjp_dx
    orig_dw = ag._mmvjp_dw

    pol = PP.resolve_policy(train_fidelity="hifi2", train_bfp8="pair_bmm")
    with PP.precision_scope(pol):
        assert PP.active_policy() == pol
        assert T.TriangleMultiplication._multiply is not orig_mul
        assert T.TriangleMultiplication.__init__ is not orig_init
        assert ag._mmvjp_dx is not orig_dx

    assert PP.active_policy() is None
    assert T.TriangleMultiplication._multiply is orig_mul
    assert T.TriangleMultiplication.__init__ is orig_init
    assert T.TriangleMultiplication._gp_in_chunks is orig_gp
    assert TR.PairBiasAttention.__init__ is orig_attn
    assert PT.pair_transition is orig_pt
    assert ag._mmvjp_dx is orig_dx
    assert ag._mmvjp_dw is orig_dw
