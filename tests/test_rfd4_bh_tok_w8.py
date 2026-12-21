"""Card-free unit tests for opt-in Blackhole token-track W8/bfp8/LoFi levers."""
from types import SimpleNamespace

import pytest
import ttnn

from tt_bio import tenstorrent as T
from tt_bio.rfd4 import attn_fused as AF
from tt_bio.rfd4 import rope_qkv_fused as RQF
from tt_bio.rfd4 import swiglu_fused as SF
from tt_bio.rfd4 import trunk as R


NEW_LEVERS = (
    "tok_mmgate_lofi_b8",
    "tok_mmgres_bh_opt",
    "tok_qkvg_bh_opt",
    "tok_adaln_b8",
)


def _fake_tensor(shape, dtype, *, sharded=False, grid=(11, 10)):
    mem = SimpleNamespace(
        memory_layout=(
            ttnn.TensorMemoryLayout.HEIGHT_SHARDED
            if sharded
            else ttnn.TensorMemoryLayout.INTERLEAVED
        ),
        buffer_type=ttnn.BufferType.DRAM,
    )
    vol = 1
    for d in shape:
        vol *= d
    dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=grid[0], y=grid[1]),
    )
    return SimpleNamespace(
        shape=tuple(shape),
        padded_shape=tuple(shape),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        is_sharded=lambda: sharded,
        memory_config=lambda: mem,
        volume=lambda: vol,
        device=lambda: dev,
    )


def test_bh_tok_w8_levers_are_bh_default_only():
    for name in NEW_LEVERS:
        assert name in T.LEVERS
        assert name in T.UNGRADED_LEVERS
        assert name in R.TRAIN_DROPS
        assert name in R.BH_TOK_W8_LEVERS
        assert name in R.BH_NORMAL_LEVERS
        assert name in R.BH_FAST_LEVERS
        for s in (
            R.WH_NORMAL_LEVERS,
            R.WH_FAST_LEVERS,
            R.NORMAL_LEVERS,
            R.FAST_LEVERS,
            T.FAST_LEVERS,
        ):
            assert name not in s


def test_rope_qkv_eligible_bfloat8_only_packed_no_cos():
    q = _fake_tensor((64, 128, 3072), ttnn.bfloat8_b)
    k = _fake_tensor((64, 128, 768), ttnn.bfloat8_b)
    v = _fake_tensor((64, 128, 768), ttnn.bfloat8_b)
    g = _fake_tensor((1, 768), ttnn.bfloat16)
    cos = _fake_tensor((64, 128, 64), ttnn.bfloat16)

    assert RQF.eligible_qkv_fwd(q, None, None, g, g, None, None, n_heads=12, packed=True, packed_chunks=4)
    assert not RQF.eligible_qkv_fwd(q, None, None, g, g, cos, cos, n_heads=12, packed=True, packed_chunks=4)
    q_u = _fake_tensor((64, 128, 768), ttnn.bfloat8_b)
    assert not RQF.eligible_qkv_fwd(q_u, k, v, g, g, None, None, n_heads=12, packed=False)


def test_attn_eligible_bfloat8_qkv_requires_bf16_or_f32_bias_and_out():
    q = _fake_tensor((64, 12, 128, 64), ttnn.bfloat8_b)
    k = _fake_tensor((64, 12, 128, 64), ttnn.bfloat8_b)
    v = _fake_tensor((64, 12, 128, 64), ttnn.bfloat8_b)
    bias = _fake_tensor((64, 12, 128, 128), ttnn.bfloat16)
    assert AF.eligible_fwd(q, k, v, bias, n_heads=12, out_dtype=ttnn.bfloat16)
    assert not AF.eligible_fwd(q, k, v, bias, n_heads=12, out_dtype=ttnn.bfloat8_b)
    assert not AF.eligible_fwd(q, k, v, bias, n_heads=12)
    bias_b8 = _fake_tensor((64, 12, 128, 128), ttnn.bfloat8_b)
    assert not AF.eligible_fwd(q, k, v, bias_b8, n_heads=12, out_dtype=ttnn.bfloat16)


def test_swiglu_fc_mm_gate_plan_switches_lofi_on_bh(monkeypatch):
    class _CKC:
        def __init__(self, math_fidelity, math_approx_mode, fp32_dest_acc_en, packer_l1_acc):
            self.math_fidelity = math_fidelity
            self.math_approx_mode = math_approx_mode
            self.fp32_dest_acc_en = fp32_dest_acc_en
            self.packer_l1_acc = packer_l1_acc

    x_b8 = _fake_tensor((64, 128, 768), ttnn.bfloat8_b, grid=(11, 10))
    w12 = _fake_tensor((768, 6144), ttnn.bfloat8_b, grid=(11, 10))
    base_ckc = _CKC(ttnn.MathFidelity.HiFi2, False, True, True)

    monkeypatch.setattr(T, "lever", lambda name: False)
    assert SF._fc_mm_gate_plan(x_b8, w12, base_ckc) is None

    monkeypatch.setattr(T, "lever", lambda name: name == "tok_mmgate_lofi_b8")
    plan = SF._fc_mm_gate_plan(x_b8, w12, base_ckc)
    assert plan is not None
    cfg, grid, ckc, rfd4_sfpu, gate_group = plan
    assert grid == (11, 10)
    assert cfg == (4, 12, 6, 4, 1)
    assert ckc.math_fidelity == ttnn.MathFidelity.LoFi
    assert ckc.fp32_dest_acc_en is True
    assert rfd4_sfpu is True
    assert gate_group == 2
