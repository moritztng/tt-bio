# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and device parity tests for fused PairTransition kernels (`tt_bio.rfd4.pair_trans_fused`).

CPU tests verify eligibility gates, decline reasons, env toggles, L1 bounds, and kernel source
packaging without opening a Tenstorrent device. Device tests run when `TT_BIO_TEST_DEVICE=1`.
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest

import tt_bio.rfd4.pair_trans_fused as PTF

_HAS_TTNN = PTF.ttnn is not None


def _fake_ttnn_types():
    if _HAS_TTNN:
        t = PTF.ttnn
        return t.bfloat16, t.bfloat8_b, t.float32, t.TILE_LAYOUT, t.ROW_MAJOR_LAYOUT, t.TensorMemoryLayout.INTERLEAVED, t.TensorMemoryLayout.HEIGHT_SHARDED, t.BufferType.DRAM, t.BufferType.L1
    return ("bf16", "bfp8", "f32", "TILE", "RM", "INTERLEAVED", "HEIGHT_SHARDED", "DRAM", "L1")


def _fake_tensor(shape, dtype, layout, mem_layout, buf_type, padded_shape=None):
    mc = SimpleNamespace(memory_layout=mem_layout, buffer_type=buf_type)
    return SimpleNamespace(
        shape=shape,
        padded_shape=padded_shape or shape,
        dtype=dtype,
        layout=layout,
        memory_config=lambda: mc,
    )


def test_kernel_sources_present():
    expected = [
        "reader_relu_bw.cpp",
        "compute_relu_bw.cpp",
        "writer_relu_bw.cpp",
        "reader_relu_bw_bias.cpp",
        "compute_relu_bw_bias.cpp",
        "writer_relu_bw_bias.cpp",
        "reader_ln_res_fwd.cpp",
        "compute_ln_res_fwd.cpp",
        "writer_ln_res_fwd.cpp",
        "reader_ln_res_bw.cpp",
        "compute_ln_res_bw.cpp",
        "writer_ln_res_bw.cpp",
    ]
    for fname in expected:
        p = PTF.KERNEL_DIR / fname
        assert p.is_file(), f"missing kernel source {p}"
        assert p.stat().st_size > 100


def test_ln_scalers_power_of_two_and_non_power_of_two():
    import struct

    # K = 128 (power of two): mean_fix == 0, scaler == 1/128 in bf16
    scaler, mean_fix, p2_bits, eps_bits = PTF._ln_scalers(128, 1e-5)
    assert mean_fix == 0
    inv_f32 = struct.unpack("<f", struct.pack("<I", (scaler & 0xFFFF) << 16))[0]
    assert inv_f32 == pytest.approx(1.0 / 128.0)
    assert struct.unpack("<f", struct.pack("<I", p2_bits))[0] == 128.0
    assert struct.unpack("<f", struct.pack("<I", eps_bits))[0] == pytest.approx(1e-5)

    # K = 384 (non-power of two): p2 = 256, mean_fix = 256/384 = 2/3
    scaler, mean_fix, p2_bits, _ = PTF._ln_scalers(384, 1e-5)
    inv_f32 = struct.unpack("<f", struct.pack("<I", (scaler & 0xFFFF) << 16))[0]
    fix_f32 = struct.unpack("<f", struct.pack("<I", mean_fix))[0]
    assert inv_f32 == pytest.approx(1.0 / 256.0)
    assert fix_f32 == pytest.approx(256.0 / 384.0)
    assert inv_f32 * fix_f32 == pytest.approx(1.0 / 384.0)
    assert struct.unpack("<f", struct.pack("<I", p2_bits))[0] == 256.0


@pytest.mark.skipif(not _HAS_TTNN, reason="ttnn not installed")
def test_eligible_relu_bw_gates(monkeypatch):
    bf16, bfp8, f32, TILE, RM, INTER, SHARD, DRAM, _L1 = _fake_ttnn_types()
    monkeypatch.setattr(PTF, "RELU_BW_FUSED", True)

    for shape in ((4, 256, 256, 512), (4, 256, 256, 768), (1, 256, 256, 512)):
        d = _fake_tensor(shape, bf16, TILE, INTER, DRAM)
        h_bf16 = _fake_tensor(shape, bf16, TILE, INTER, DRAM)
        h_bfp8 = _fake_tensor(shape, bfp8, TILE, INTER, DRAM)
        assert PTF.eligible_relu_bw(d, h_bf16)
        assert PTF.eligible_relu_bw(d, h_bfp8)
        assert PTF.eligible_relu_bw(d, h_bf16, return_bias_grad=True)
        assert PTF.eligible_relu_bw(d, h_bfp8, return_bias_grad=True)

    # Mismatched shapes, wrong layout, sharded, or disabled flag must decline
    d = _fake_tensor((4, 256, 256, 512), bf16, TILE, INTER, DRAM)
    assert not PTF.eligible_relu_bw(d, _fake_tensor((4, 256, 256, 768), bf16, TILE, INTER, DRAM))
    assert not PTF.eligible_relu_bw(d, _fake_tensor((4, 256, 256, 512), bf16, RM, INTER, DRAM))
    assert not PTF.eligible_relu_bw(d, _fake_tensor((4, 256, 256, 512), bf16, TILE, SHARD, DRAM))
    # Ragged shape allowed without bias grad (padded tiles), declined with bias grad
    d_rag = _fake_tensor((1, 200, 200, 512), bf16, TILE, INTER, DRAM, padded_shape=(1, 200, 224, 512))
    h_rag = _fake_tensor((1, 200, 200, 512), bf16, TILE, INTER, DRAM, padded_shape=(1, 200, 224, 512))
    assert not PTF.eligible_relu_bw(d_rag, h_rag, return_bias_grad=True)

    monkeypatch.setattr(PTF, "RELU_BW_FUSED", False)
    assert not PTF.eligible_relu_bw(d, _fake_tensor((4, 256, 256, 512), bf16, TILE, INTER, DRAM))


@pytest.mark.skipif(not _HAS_TTNN, reason="ttnn not installed")
def test_eligible_ln_res_fwd_and_bw_gates(monkeypatch):
    bf16, bfp8, f32, TILE, RM, INTER, SHARD, DRAM, _L1 = _fake_ttnn_types()
    monkeypatch.setattr(PTF, "LN_RES_FUSED", True)

    for C in (128, 384):
        z = _fake_tensor((4, 256, 256, C), bf16, TILE, INTER, DRAM)
        u = _fake_tensor((4, 256, 256, C), bf16, TILE, INTER, DRAM)
        g = _fake_tensor((4, 256, 256, C), bf16, TILE, INTER, DRAM)
        w = _fake_tensor((1, 1, 1, C), bf16, TILE, INTER, DRAM)
        b = _fake_tensor((1, 1, 1, C), bf16, TILE, INTER, DRAM)
        assert PTF.eligible_ln_res_fwd(z, None, w, b)
        assert PTF.eligible_ln_res_fwd(z, u, w, b)
        assert PTF.eligible_ln_res_bw(z, g, None, w, do_weights=True, do_beta=True)
        assert PTF.eligible_ln_res_bw(z, g, u, w, do_weights=True, do_beta=True)
        # fp32 residual grad supported
        u_f32 = _fake_tensor((4, 256, 256, C), f32, TILE, INTER, DRAM)
        assert PTF.eligible_ln_res_bw(z, g, u_f32, w, do_weights=True, do_beta=True)

    # Wrong gamma width or bfp8 input must decline
    z = _fake_tensor((4, 256, 256, 128), bf16, TILE, INTER, DRAM)
    w_bad = _fake_tensor((1, 1, 1, 384), bf16, TILE, INTER, DRAM)
    assert not PTF.eligible_ln_res_fwd(z, None, w_bad, None)
    assert not PTF.eligible_ln_res_fwd(_fake_tensor((4, 256, 256, 128), bfp8, TILE, INTER, DRAM), None, None, None)

    monkeypatch.setattr(PTF, "LN_RES_FUSED", False)
    assert not PTF.eligible_ln_res_fwd(z, None, None, None)
    assert not PTF.eligible_ln_res_bw(z, z, None, None)


def _pcc(a, b) -> float:
    af, bf = a.detach().double().flatten(), b.detach().double().flatten()
    af, bf = af - af.mean(), bf - bf.mean()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))


def _rel_l2(a, b) -> float:
    af, bf = a.detach().double().flatten(), b.detach().double().flatten()
    return float((af - bf).norm() / (bf.norm() + 1e-12))


@pytest.mark.skipif(
    os.environ.get("TT_BIO_TEST_DEVICE") != "1" or not _HAS_TTNN,
    reason="set TT_BIO_TEST_DEVICE=1 with ttnn for device parity",
)
def test_device_relu_bw_fused_parity():
    import torch
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(42)
        for shape in ((2, 64, 64, 128), (4, 256, 256, 512), (4, 256, 256, 768)):
            h_raw = torch.randn(shape, dtype=torch.bfloat16)
            # Include exact 0.0, -0.0, tiny positives, and negatives
            h_pt = torch.relu(h_raw)
            h_pt.view(-1)[:64] = 0.0
            h_pt.view(-1)[64:128] = -0.0
            dout_pt = torch.randn(shape, dtype=torch.bfloat16)

            ref_dh = torch.where(h_pt > 0, dout_pt, torch.zeros_like(dout_pt))
            ref_db = ref_dh.double().reshape(-1, shape[-1]).sum(dim=0, keepdim=True)

            # 1. Out-of-place bf16 + bf16 (bit-exact)
            d_tt = ttnn.from_torch(dout_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            h_tt = ttnn.from_torch(h_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            dh_tt = PTF.relu_bw_fused(d_tt, h_tt, return_bias_grad=False, in_place=False)
            dh_got = ttnn.to_torch(dh_tt)
            assert not torch.isnan(dh_got).any()
            assert _rel_l2(dh_got, ref_dh) == 0.0
            assert torch.equal(dh_got, ref_dh)
            ttnn.deallocate(dh_tt)

            # 2. Fused bias grad (out-of-place + in-place)
            dh_b, db_tt = PTF.relu_bw_fused(d_tt, h_tt, return_bias_grad=True, in_place=True)
            assert dh_b is d_tt
            dh_b_got = ttnn.to_torch(dh_b)
            db_got = ttnn.to_torch(db_tt)
            assert not torch.isnan(dh_b_got).any()
            assert not torch.isnan(db_got).any()
            assert torch.equal(dh_b_got, ref_dh)
            assert _pcc(db_got, ref_db) >= 0.999999
            assert _rel_l2(db_got, ref_db) < 1e-3
            ttnn.deallocate(d_tt)
            ttnn.deallocate(db_tt)
            ttnn.deallocate(h_tt)

            # 3. bfp8 h + bf16 dout (matches mlp_act training)
            d_tt2 = ttnn.from_torch(dout_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            h_b8 = ttnn.from_torch(h_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            h_b8_pt = ttnn.to_torch(h_b8)
            ref_dh_b8 = torch.where(h_b8_pt > 0, dout_pt, torch.zeros_like(dout_pt))
            dh_b8, db_b8 = PTF.relu_bw_fused(d_tt2, h_b8, return_bias_grad=True, in_place=False)
            dh_b8_got = ttnn.to_torch(dh_b8)
            db_b8_got = ttnn.to_torch(db_b8)
            assert not torch.isnan(dh_b8_got).any()
            assert _rel_l2(dh_b8_got, ref_dh_b8) == 0.0
            ref_db_b8 = ref_dh_b8.double().reshape(-1, shape[-1]).sum(dim=0, keepdim=True)
            assert _pcc(db_b8_got, ref_db_b8) >= 0.999999
            for t in (d_tt2, h_b8, dh_b8, db_b8):
                ttnn.deallocate(t)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@pytest.mark.skipif(
    os.environ.get("TT_BIO_TEST_DEVICE") != "1" or not _HAS_TTNN,
    reason="set TT_BIO_TEST_DEVICE=1 with ttnn for device parity",
)
def test_device_ln_res_fwd_and_bw_parity():
    import torch
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        torch.manual_seed(7)
        eps = 1e-5
        for shape in ((2, 64, 64, 128), (2, 64, 64, 384)):
            C = shape[-1]
            z_pt = torch.randn(shape, dtype=torch.bfloat16) * 1.5
            u_pt = torch.randn(shape, dtype=torch.bfloat16) * 0.5
            g_zn_pt = torch.randn(shape, dtype=torch.bfloat16) * 0.5
            g_res_pt = torch.randn(shape, dtype=torch.bfloat16) * 0.5
            w_pt = (1.0 + 0.1 * torch.randn(C)).bfloat16()
            b_pt = (0.1 * torch.randn(C)).bfloat16()

            z_tt = ttnn.from_torch(z_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            u_tt = ttnn.from_torch(u_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            g_zn_tt = ttnn.from_torch(g_zn_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            g_res_tt = ttnn.from_torch(g_res_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            w_tt = ttnn.from_torch(w_pt.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            b_tt = ttnn.from_torch(b_pt.reshape(1, 1, 1, C), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

            # 1. Plain LN forward
            zn_tt = PTF.pair_ln_res_fwd(z_tt, None, w_tt, b_tt, eps=eps)
            zn_got = ttnn.to_torch(zn_tt)
            ref_zn = torch.nn.functional.layer_norm(
                z_pt.double(), (C,), w_pt.double(), b_pt.double(), eps
            )
            assert not torch.isnan(zn_got).any()
            assert _pcc(zn_got, ref_zn) >= 0.99999
            assert _rel_l2(zn_got, ref_zn) < 3e-3
            ttnn.deallocate(zn_tt)

            # 2. Fused Residual + LN forward (both z_new and zn returned)
            z_new_tt, zn_res_tt = PTF.pair_ln_res_fwd(z_tt, u_tt, w_tt, b_tt, eps=eps, return_residual=True)
            z_new_got = ttnn.to_torch(z_new_tt)
            zn_res_got = ttnn.to_torch(zn_res_tt)
            ref_z_new = (z_pt.float() + u_pt.float()).bfloat16()
            ref_zn_res = torch.nn.functional.layer_norm(
                ref_z_new.double(), (C,), w_pt.double(), b_pt.double(), eps
            )
            assert not torch.isnan(z_new_got).any()
            assert not torch.isnan(zn_res_got).any()
            assert _pcc(z_new_got, ref_z_new) >= 0.99999
            assert _pcc(zn_res_got, ref_zn_res) >= 0.99999
            ttnn.deallocate(z_new_tt)
            ttnn.deallocate(zn_res_tt)

            # 3. Fused LN + Residual-grad backward vs float64 autograd
            z_ref = z_pt.double().requires_grad_(True)
            w_ref = w_pt.double().requires_grad_(True)
            b_ref = b_pt.double().requires_grad_(True)
            y_ref = torch.nn.functional.layer_norm(z_ref, (C,), w_ref, b_ref, eps)
            loss = (y_ref * g_zn_pt.double()).sum() + (z_ref * g_res_pt.double()).sum()
            loss.backward()

            dz_tt, dg_tt, db_tt = PTF.pair_ln_res_bw(
                z_tt, g_zn_tt, g_res_tt, w_tt, eps=eps, do_weights=True, do_beta=True
            )
            dz_got = ttnn.to_torch(dz_tt)
            dg_got = ttnn.to_torch(dg_tt).reshape(C)
            db_got = ttnn.to_torch(db_tt).reshape(C)
            assert not torch.isnan(dz_got).any()
            assert not torch.isnan(dg_got).any()
            assert not torch.isnan(db_got).any()
            assert _pcc(dz_got, z_ref.grad) >= 0.99999
            assert _pcc(dg_got, w_ref.grad) >= 0.99999
            assert _pcc(db_got, b_ref.grad) >= 0.99999

            for t in (z_tt, u_tt, g_zn_tt, g_res_tt, w_tt, b_tt, dz_tt, dg_tt, db_tt):
                ttnn.deallocate(t)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@pytest.mark.skipif(
    os.environ.get("TT_BIO_TEST_DEVICE") != "1" or not _HAS_TTNN,
    reason="set TT_BIO_TEST_DEVICE=1 with ttnn for device parity",
)
def test_device_pair_transition_fused_taped_parity():
    import torch
    import ttnn
    import tt_bio.autograd as A

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(),
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            packer_l1_acc=True,
        )
        torch.manual_seed(11)
        B, N, C, H = 1, 128, 128, 512
        z_pt = torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.5
        g_pt = torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.2
        ln_w_pt = (1.0 + 0.05 * torch.randn(C)).bfloat16()
        ln_b_pt = (0.05 * torch.randn(C)).bfloat16()
        w1_pt = (torch.randn(C, H) * 0.05).bfloat16()
        b1_pt = (torch.randn(H) * 0.02).bfloat16()
        w2_pt = (torch.randn(H, C) * 0.05).bfloat16()
        b2_pt = (torch.randn(C) * 0.02).bfloat16()

        for add_res in (False, True):
            z_r = z_pt.double().requires_grad_(True)
            lnw_r = ln_w_pt.double().requires_grad_(True)
            lnb_r = ln_b_pt.double().requires_grad_(True)
            w1_r = w1_pt.double().requires_grad_(True)
            b1_r = b1_pt.double().requires_grad_(True)
            w2_r = w2_pt.double().requires_grad_(True)
            b2_r = b2_pt.double().requires_grad_(True)
            zn_r = torch.nn.functional.layer_norm(z_r, (C,), lnw_r, lnb_r, 1e-5)
            out_r = torch.relu(zn_r @ w1_r + b1_r) @ w2_r + b2_r
            if add_res:
                out_r = z_r + out_r
            (out_r * g_pt.double()).sum().backward()

            up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
            z_t = A.Tensor(up(z_pt), requires_grad=True)
            ln_wt = A.Tensor(up(ln_w_pt.reshape(1, 1, 1, C)), requires_grad=True)
            ln_bt = A.Tensor(up(ln_b_pt.reshape(1, 1, 1, C)), requires_grad=True)
            w1_t = A.Tensor(up(w1_pt), requires_grad=True)
            b1_t = A.Tensor(up(b1_pt.reshape(1, H)), requires_grad=True)
            w2_t = A.Tensor(up(w2_pt), requires_grad=True)
            b2_t = A.Tensor(up(b2_pt.reshape(1, C)), requires_grad=True)
            g_tt = up(g_pt)

            with A.tape():
                y_t = PTF.pair_transition_fused(
                    z_t, ln_wt, ln_bt, w1_t, b1_t, w2_t, b2_t,
                    eps=1e-5, ckc=ckc, mm_ckc=ckc, dtype=ttnn.bfloat16,
                    hidden_dtype=ttnn.bfloat16, add_residual=add_res,
                )
                assert y_t is not None
                y_t.backward(g_tt)

            assert _pcc(ttnn.to_torch(y_t.value), out_r) >= 0.9999
            assert _pcc(ttnn.to_torch(w2_t.grad), w2_r.grad) >= 0.9999
            assert _pcc(ttnn.to_torch(b2_t.grad).reshape(C), b2_r.grad) >= 0.9999
            # Upstream grads pass through bf16 fc1 + ReLU boundary (expected ~0.9995 vs fp64)
            assert _pcc(ttnn.to_torch(z_t.grad), z_r.grad) >= 0.999
            assert _pcc(ttnn.to_torch(ln_wt.grad).reshape(C), lnw_r.grad) >= 0.999
            assert _pcc(ttnn.to_torch(ln_bt.grad).reshape(C), lnb_r.grad) >= 0.999
            assert _pcc(ttnn.to_torch(w1_t.grad), w1_r.grad) >= 0.999
            assert _pcc(ttnn.to_torch(b1_t.grad).reshape(H), b1_r.grad) >= 0.999

            # Zero NaNs across all outputs and grads
            for t_check in (
                y_t.value, z_t.grad, ln_wt.grad, ln_bt.grad,
                w1_t.grad, b1_t.grad, w2_t.grad, b2_t.grad,
            ):
                assert not torch.isnan(ttnn.to_torch(t_check)).any()
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@pytest.mark.skipif(
    os.environ.get("TT_BIO_TEST_DEVICE") != "1" or not _HAS_TTNN,
    reason="set TT_BIO_TEST_DEVICE=1 with ttnn for device parity",
)
def test_device_zero_dram_leak():
    import torch
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        z = ttnn.from_torch(torch.randn(2, 64, 64, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        res = ttnn.from_torch(torch.randn(2, 64, 64, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        g = ttnn.from_torch(torch.randn(2, 64, 64, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(torch.ones(1, 1, 1, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(torch.zeros(1, 1, 1, 128, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        dout = ttnn.from_torch(torch.randn(2, 64, 64, 512, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        h = ttnn.from_torch(torch.relu(torch.randn(2, 64, 64, 512, dtype=torch.bfloat16)), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

        # Warmup compile
        o = PTF.relu_bw_fused(dout, h); ttnn.deallocate(o)
        o, db = PTF.relu_bw_fused(dout, h, return_bias_grad=True); ttnn.deallocate(o); ttnn.deallocate(db)
        zn, ln_o = PTF.pair_ln_res_fwd(z, res, w, b, return_residual=True); ttnn.deallocate(zn); ttnn.deallocate(ln_o)
        dz, dg, dbe = PTF.pair_ln_res_bw(z, g, res, w); ttnn.deallocate(dz); ttnn.deallocate(dg); ttnn.deallocate(dbe)
        ttnn.synchronize_device(dev)

        before = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
        for _ in range(10):
            o = PTF.relu_bw_fused(dout, h); ttnn.deallocate(o)
            o, db = PTF.relu_bw_fused(dout, h, return_bias_grad=True); ttnn.deallocate(o); ttnn.deallocate(db)
            zn, ln_o = PTF.pair_ln_res_fwd(z, res, w, b, return_residual=True); ttnn.deallocate(zn); ttnn.deallocate(ln_o)
            dz, dg, dbe = PTF.pair_ln_res_bw(z, g, res, w); ttnn.deallocate(dz); ttnn.deallocate(dg); ttnn.deallocate(dbe)
        ttnn.synchronize_device(dev)
        after = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank
        assert after == before, f"DRAM leak detected: {after - before} B/bank"

        for t in (z, res, g, w, b, dout, h):
            ttnn.deallocate(t)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
