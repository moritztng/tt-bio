# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for TriangleMultiplication fused kernels (tt_bio.trimul_fused).

CPU tests verify eligibility gates, decline paths, env toggles, and the
``taped_ttnn.enabled_kernels() == {}`` default contract. Device parity tests
run when ``TT_BIO_TEST_DEVICE=1``.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import ttnn

import tt_bio.autograd as A
import tt_bio.taped_ttnn as TT
import tt_bio.trimul_fused as TF


def _fake_tensor(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mem_layout=ttnn.TensorMemoryLayout.INTERLEAVED,
                 buf_type=ttnn.BufferType.DRAM):
    mc = SimpleNamespace(memory_layout=mem_layout, buffer_type=buf_type)
    return SimpleNamespace(shape=shape, dtype=dtype, layout=layout, memory_config=lambda: mc)


def test_enabled_kernels_default_empty():
    """Taped custom kernels must not be armed globally by default."""
    assert TT.enabled_kernels() == {}


def test_taped_kernels_registered():
    for name in ("trimul_gated_move", "trimul_move_back", "trimul_out_gate", "trimul_in_proj_gout"):
        assert name in TT._KERNELS


def test_eligible_gated_move_shapes_and_flags(monkeypatch):
    dram = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    l1 = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1)

    monkeypatch.setattr(TF, "FUSED", True)
    # Standard mbs=4 [4, 256, 256, 512] and fused-gout [4, 256, 256, 640]
    assert TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, dram)
    assert TF.eligible_gated_move(_fake_tensor((4, 256, 256, 640)), 128, dram)
    assert TF.eligible_gated_move(_fake_tensor((1, 256, 256, 512)), 128, dram)
    # Non-tile-aligned or wrong buffer type or too narrow must decline
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 384)), 128, dram)
    assert not TF.eligible_gated_move(_fake_tensor((4, 250, 250, 512)), 128, dram)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, l1)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512), layout=ttnn.ROW_MAJOR_LAYOUT), 128, dram)

    monkeypatch.setattr(TF, "FUSED", False)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, dram)


def test_eligible_move_back_and_fwd(monkeypatch):
    dram = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    monkeypatch.setattr(TF, "FUSED", True)
    assert TF.eligible_move_back(_fake_tensor((4, 128, 256, 256)), dram)
    assert TF.eligible_move_fwd(_fake_tensor((4, 256, 256, 128)), dram)
    assert not TF.eligible_move_back(_fake_tensor((4, 128, 256, 224)), dram)
    assert not TF.eligible_move_fwd(_fake_tensor((4, 256, 224, 128)), dram)
    monkeypatch.setattr(TF, "FUSED", False)
    assert not TF.eligible_move_back(_fake_tensor((4, 128, 256, 256)), dram)
    assert not TF.eligible_move_fwd(_fake_tensor((4, 256, 256, 128)), dram)


def test_eligible_out_gate_and_bw(monkeypatch):
    monkeypatch.setattr(TF, "FUSED", True)
    monkeypatch.setattr(TF, "FUSED_GOUT", True)
    p = _fake_tensor((4, 256, 256, 128))
    xw = _fake_tensor((4, 256, 256, 640))
    d_bf16 = _fake_tensor((4, 256, 256, 128), dtype=ttnn.bfloat16)
    d_fp32 = _fake_tensor((4, 256, 256, 128), dtype=ttnn.float32)

    assert TF.eligible_out_gate(p, xw, 512)
    assert not TF.eligible_out_gate(p, xw, 544)  # 544 + 128 > 640
    assert not TF.eligible_out_gate(p, xw, 500)  # not tile-aligned
    assert TF.eligible_out_gate_bw(d_bf16, p, xw, 512)
    assert TF.eligible_out_gate_bw(d_fp32, p, xw, 512)

    monkeypatch.setattr(TF, "FUSED_GOUT", False)
    assert not TF.eligible_out_gate(p, xw, 512)
    assert not TF.eligible_out_gate_bw(d_bf16, p, xw, 512)


def test_declines_under_tape_when_unarmed(monkeypatch):
    """When tape is active and kernels are NOT armed, eligible_* must decline."""
    dram = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    monkeypatch.setattr(TF, "FUSED", True)
    monkeypatch.setattr(TF, "FUSED_GOUT", True)
    xw = A.Tensor(_fake_tensor((4, 256, 256, 640)), requires_grad=True)
    p = A.Tensor(_fake_tensor((4, 256, 256, 128)), requires_grad=True)
    x_c = A.Tensor(_fake_tensor((4, 128, 256, 256)), requires_grad=True)
    with A.tape():
        assert TT.enabled_kernels() == {}
        assert not TF.eligible_gated_move(xw, 128, dram)
        assert not TF.eligible_move_back(x_c, dram)
        assert not TF.eligible_out_gate(p, xw, 512)


@pytest.mark.skipif(os.environ.get("TT_BIO_TEST_DEVICE") != "1", reason="set TT_BIO_TEST_DEVICE=1 for device parity")
def test_device_trimul_fused_parity():
    import torch
    import tt_bio.tenstorrent as T
    from tt_bio.tenstorrent import TriangleMultiplication

    def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.double().flatten(), b.double().flatten()
        af, bf = af - af.mean(), bf - bf.mean()
        return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))

    dev = ttnn.open_device(device_id=0)
    try:
        T.get_device = lambda: dev
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        torch.manual_seed(0)
        B, N, C = 4, 256, 128
        sd = {
            "norm_in.weight": torch.ones(C), "norm_in.bias": torch.zeros(C),
            "p_in.weight": torch.randn(2 * C, C) * 0.02, "g_in.weight": torch.randn(2 * C, C) * 0.02,
            "norm_out.weight": torch.ones(C), "norm_out.bias": torch.zeros(C),
            "p_out.weight": torch.randn(C, C) * 0.02, "g_out.weight": torch.randn(C, C) * 0.02,
        }
        x_pt = torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.1
        g_pt = torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.1

        for ending in (False, True):
            res = {}
            for mode, (fused, fgout) in (
                ("base", (False, False)),
                ("fused", (True, False)),
                ("fused_gout", (True, True)),
            ):
                TF.FUSED = fused
                TF.FUSED_GOUT = fgout
                tm = TriangleMultiplication(ending, sd, ckc)
                gp = tm._gp_in_chunks(C, 1)[0]
                gp_key = next(iter(tm._gp_cache))
                tm._gp_cache[gp_key] = [A.Tensor(gp, requires_grad=True)]
                params = [tm._gp_cache[gp_key][0]]
                for attr in ("in_norm_weight", "in_norm_bias", "out_norm_weight",
                             "out_norm_bias", "out_p_weight", "g_out_weight"):
                    t = A.Tensor(getattr(tm, attr), requires_grad=True)
                    setattr(tm, attr, t)
                    params.append(t)
                x = A.Tensor(ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
                             requires_grad=True)
                g = ttnn.from_torch(g_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                with A.tape():
                    y = tm(x)
                    y.backward(g)
                assert TT.enabled_kernels() == {}
                res[mode] = (
                    ttnn.to_torch(y.value),
                    ttnn.to_torch(x.grad),
                    [ttnn.to_torch(p.grad) for p in params],
                )
            for mode in ("fused", "fused_gout"):
                assert torch.equal(res["base"][0], res[mode][0])
                assert pcc(res["base"][1], res[mode][1]) >= 0.9999
                for g0, g1 in zip(res["base"][2], res[mode][2]):
                    assert not torch.isnan(g1).any()
                    assert pcc(g0, g1) >= 0.9999
    finally:
        TF.FUSED = True
        TF.FUSED_GOUT = True
        ttnn.close_device(dev)
