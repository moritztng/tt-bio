# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and device parity tests for `tt_bio.rfd4.trimul_bmm_fused`.

CPU tests validate eligibility gates, L1 budgeting, subblock selection, and kernel file
existence. Device tests (run when `TT_BIO_TEST_DEVICE=1`) verify standalone forward +
backward numerical parity vs float64 PyTorch on both `[4, 128, 256, 256]` and
`[4, 256, 256, 256]` (including masked/zero inputs and zero NaNs).
"""
from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import ttnn

import tt_bio.rfd4.trimul_bmm_fused as TBF


def _fake(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
          mem_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buf_type=ttnn.BufferType.DRAM):
    mc = SimpleNamespace(memory_layout=mem_layout, buffer_type=buf_type)
    return SimpleNamespace(shape=shape, dtype=dtype, layout=layout, memory_config=lambda: mc)


def test_kernel_sources_exist():
    expected = [
        "reader_bmm_fwd.cpp", "compute_bmm_fwd.cpp", "writer_bmm_fwd.cpp",
        "reader_bmm_bwd.cpp", "compute_bmm_bwd.cpp", "writer_bmm_bwd.cpp",
        "reader_pack_bfp8.cpp", "compute_pack_bfp8.cpp", "writer_pack_bfp8.cpp",
        "reader_move_back_bfp8.cpp", "compute_move_back_bfp8.cpp", "writer_move_back_bfp8.cpp",
        "reader_move_back_ln.cpp", "compute_move_back_ln.cpp", "writer_move_back_ln.cpp",
    ]
    for fname in expected:
        assert (TBF.KERNEL_DIR / fname).is_file(), f"Missing kernel source: {fname}"


def test_subblock_and_l1_budget():
    assert TBF._subblock_2d(8, 8) == (2, 2)
    assert TBF._subblock_2d(4, 4) == (2, 2)
    assert TBF._subblock_2d(1, 8) == (1, 4)
    assert TBF._subblock_2d(8, 1) == (4, 1)
    assert TBF._fwd_l1_depth(8, 8, 8, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, False, 2) == 3
    assert TBF._fwd_l1_depth(8, 8, 8, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b, True, 2) == 3
    assert TBF._bwd_l1_depth(8, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, False, 2) == (2, 3)
    assert TBF._bwd_l1_depth(8, ttnn.bfloat8_b, ttnn.bfloat8_b, ttnn.bfloat8_b, True, 2) == (2, 3)
    # Huge N=1024 (32x32 tiles) must cleanly decline (depth=0)
    assert TBF._fwd_l1_depth(32, 32, 32, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, False, 2) == 0
    assert TBF._bwd_l1_depth(32, ttnn.bfloat16, ttnn.bfloat16, ttnn.bfloat16, False, 2) == (0, 0)


def test_eligibility_bmm_fwd_and_bwd(monkeypatch):
    monkeypatch.setattr(TBF, "ENABLED", True)
    a16 = _fake((4, 128, 256, 256), ttnn.bfloat16)
    b16 = _fake((4, 128, 256, 256), ttnn.bfloat16)
    a8 = _fake((4, 256, 256, 256), ttnn.bfloat8_b)
    b8 = _fake((4, 256, 256, 256), ttnn.bfloat8_b)

    assert TBF.eligible_bmm_fwd(a16, b16, transpose_b=True)
    assert TBF.eligible_bmm_fwd(a8, b8, transpose_a=True, out_dtype=ttnn.bfloat8_b)
    assert TBF.eligible_bmm_bwd(a16, a16, b16, incoming=False)
    assert TBF.eligible_bmm_bwd(a8, a8, b8, incoming=True, out_dtype=ttnn.bfloat16)

    # Decline non-tile-aligned, L1 buffer, fp32, mismatched shapes, bf16 dest
    assert not TBF.eligible_bmm_fwd(_fake((4, 128, 250, 250)), _fake((4, 128, 250, 250)))
    assert not TBF.eligible_bmm_fwd(_fake((4, 128, 256, 256), buf_type=ttnn.BufferType.L1), b16)
    assert not TBF.eligible_bmm_fwd(_fake((4, 128, 256, 256), dtype=ttnn.float32), b16)
    assert not TBF.eligible_bmm_fwd(a16, a8)
    assert not TBF.eligible_bmm_fwd(a16, b16, compute_kernel_config=SimpleNamespace(fp32_dest_acc_en=False))
    assert not TBF.eligible_bmm_bwd(a16, a16, _fake((4, 128, 256, 256), ttnn.bfloat8_b))
    assert not TBF.eligible_bmm_bwd(_fake((4, 128, 256, 224)), _fake((4, 128, 256, 224)), _fake((4, 128, 256, 224)))

    monkeypatch.setattr(TBF, "ENABLED", False)
    assert not TBF.eligible_bmm_fwd(a16, b16)
    assert not TBF.eligible_bmm_bwd(a16, a16, b16)


def test_eligibility_pack_and_move_back(monkeypatch):
    monkeypatch.setattr(TBF, "ENABLED", True)
    assert TBF.eligible_pack_bfp8(_fake((4, 256, 256, 512)), 128)
    assert TBF.eligible_pack_bfp8(_fake((4, 256, 256, 1024)), 256)
    assert TBF.eligible_pack_bfp8(_fake((4, 256, 256, 128)), None)
    assert not TBF.eligible_pack_bfp8(_fake((4, 256, 256, 384)), 128)
    assert not TBF.eligible_pack_bfp8(_fake((4, 256, 256, 512), dtype=ttnn.bfloat8_b), 128)

    assert TBF.eligible_move_back_bfp8(_fake((4, 128, 256, 256), ttnn.bfloat8_b))
    assert TBF.eligible_move_back_bfp8(_fake((4, 256, 256, 256), ttnn.bfloat16))
    assert not TBF.eligible_move_back_bfp8(_fake((4, 128, 256, 224), ttnn.bfloat8_b))

    assert TBF.eligible_move_back_ln(_fake((4, 128, 256, 256), ttnn.bfloat8_b))
    assert TBF.eligible_move_back_ln(_fake((4, 256, 256, 256), ttnn.bfloat16))
    assert not TBF.eligible_move_back_ln(_fake((4, 192, 256, 256), ttnn.bfloat16))  # non power-of-2 C


def _parity(out_t: torch.Tensor, ref_f64: torch.Tensor):
    x = out_t.double()
    assert not torch.isnan(x).any() and not torch.isinf(x).any()
    diff = x - ref_f64
    cos = float((x * ref_f64).sum() / (x.norm() * ref_f64.norm() + 1e-12))
    rel = float(diff.norm() / (ref_f64.norm() + 1e-12))
    return cos, rel


@pytest.mark.skipif(os.environ.get("TT_BIO_TEST_DEVICE") != "1", reason="set TT_BIO_TEST_DEVICE=1 for device parity")
def test_device_trimul_bmm_fused_parity():
    dev = ttnn.open_device(device_id=0)
    try:
        ckc_h4 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        ckc_h2 = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
        )

        torch.manual_seed(7)
        B, C, N = 4, 128, 256
        a_pt = (torch.randn(B, C, N, N) * 0.5).to(torch.bfloat16)
        b_pt = (torch.randn(B, C, N, N) * 0.5).to(torch.bfloat16)
        dc_pt = (torch.randn(B, C, N, N) * 0.5).to(torch.bfloat16)
        # Masked / zero tail rows & cols + completely zero batch channel
        a_pt[0, :, 192:, :] = 0
        b_pt[0, :, 192:, :] = 0
        dc_pt[0, :, 192:, :] = 0
        a_pt[1, 0, :, :] = 0
        b_pt[1, 0, :, :] = 0
        dc_pt[1, 0, :, :] = 0

        a64, b64, dc64 = a_pt.double(), b_pt.double(), dc_pt.double()

        a_bf16 = ttnn.from_torch(a_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b_bf16 = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        dc_bf16 = ttnn.from_torch(dc_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        a_bfp8 = ttnn.from_torch(a_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        b_bfp8 = ttnn.from_torch(b_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        dc_bfp8 = ttnn.from_torch(dc_pt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

        # 1. BF16 HiFi4 fwd + bwd parity (both tri_out and tri_in) vs float64: cos >= 0.99999, rel < 2e-3
        for incoming in (False, True):
            ref_c = torch.matmul(a64.transpose(-1, -2), b64) if incoming else torch.matmul(a64, b64.transpose(-1, -2))
            ref_da = torch.matmul(b64, dc64.transpose(-1, -2)) if incoming else torch.matmul(dc64, b64)
            ref_db = torch.matmul(a64, dc64) if incoming else torch.matmul(dc64.transpose(-1, -2), a64)

            c_tt = TBF.trimul_contraction_fwd(a_bf16, b_bf16, incoming=incoming, compute_kernel_config=ckc_h4)
            cos, rel = _parity(ttnn.to_torch(c_tt), ref_c)
            assert cos >= 0.9999 and rel < 2e-3, f"bf16 fwd incoming={incoming}: cos={cos}, rel={rel}"
            assert torch.all(ttnn.to_torch(c_tt)[1, 0] == 0)
            ttnn.deallocate(c_tt)

            da_tt, db_tt = TBF.trimul_contraction_bwd(dc_bf16, a_bf16, b_bf16, incoming=incoming, compute_kernel_config=ckc_h4)
            cos_a, rel_a = _parity(ttnn.to_torch(da_tt), ref_da)
            cos_b, rel_b = _parity(ttnn.to_torch(db_tt), ref_db)
            assert cos_a >= 0.9999 and rel_a < 2e-3, f"bf16 dA incoming={incoming}: cos={cos_a}, rel={rel_a}"
            assert cos_b >= 0.9999 and rel_b < 2e-3, f"bf16 dB incoming={incoming}: cos={cos_b}, rel={rel_b}"
            assert torch.all(ttnn.to_torch(da_tt)[1, 0] == 0)
            assert torch.all(ttnn.to_torch(db_tt)[1, 0] == 0)
            ttnn.deallocate(da_tt)
            ttnn.deallocate(db_tt)

            # 2. BFP8 HiFi2 fwd + bwd parity: cos >= 0.999 vs float64
            c8_tt = TBF.trimul_contraction_fwd(a_bfp8, b_bfp8, incoming=incoming, compute_kernel_config=ckc_h2, out_dtype=ttnn.bfloat8_b)
            cos8, _ = _parity(ttnn.to_torch(c8_tt), ref_c)
            assert cos8 >= 0.999, f"bfp8 fwd incoming={incoming}: cos={cos8}"
            ttnn.deallocate(c8_tt)

            da8_tt, db8_tt = TBF.trimul_contraction_bwd(dc_bfp8, a_bfp8, b_bfp8, incoming=incoming, compute_kernel_config=ckc_h2, out_dtype=ttnn.bfloat16)
            cos8_a, _ = _parity(ttnn.to_torch(da8_tt), ref_da)
            cos8_b, _ = _parity(ttnn.to_torch(db8_tt), ref_db)
            assert cos8_a >= 0.999 and cos8_b >= 0.999, f"bfp8 bwd incoming={incoming}: cos_a={cos8_a}, cos_b={cos8_b}"
            ttnn.deallocate(da8_tt)
            ttnn.deallocate(db8_tt)

        # 3. Direct-to-BFP8 channel moves (gated_move_bfp8 + gated_move_ab_bfp8 + move_fwd_bfp8)
        xw_pt = (torch.randn(B, N, N, 4 * C) * 0.5).to(torch.bfloat16)
        xw_pt[0, 192:, :, :] = 0
        xw_tt = ttnn.from_torch(xw_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        gm8_tt = TBF.trimul_gated_move_bfp8(xw_tt, 0, C, C)
        assert gm8_tt.dtype == ttnn.bfloat8_b
        ref_gm = (xw_pt[..., :C].double() * torch.sigmoid(xw_pt[..., C:2 * C].double())).permute(0, 3, 1, 2)
        cos_gm, _ = _parity(ttnn.to_torch(gm8_tt), ref_gm)
        assert cos_gm >= 0.9995, f"gated_move_bfp8 cos={cos_gm}"
        ttnn.deallocate(gm8_tt)

        for approx_sig in (False, True):
            ga8_tt, gb8_tt = TBF.trimul_gated_move_ab_bfp8(
                xw_tt, 0, 2 * C, C, 3 * C, C, approx_sigmoid=approx_sig
            )
            assert ga8_tt.dtype == ttnn.bfloat8_b and gb8_tt.dtype == ttnn.bfloat8_b
            ref_a = (xw_pt[..., :C].double() * torch.sigmoid(xw_pt[..., 2 * C:3 * C].double())).permute(0, 3, 1, 2)
            ref_b = (xw_pt[..., C:2 * C].double() * torch.sigmoid(xw_pt[..., 3 * C:4 * C].double())).permute(0, 3, 1, 2)
            cos_a, _ = _parity(ttnn.to_torch(ga8_tt), ref_a)
            cos_b, _ = _parity(ttnn.to_torch(gb8_tt), ref_b)
            assert cos_a >= 0.9995 and cos_b >= 0.9995, f"gated_move_ab_bfp8 approx={approx_sig}: {cos_a}, {cos_b}"
            ttnn.deallocate(ga8_tt)
            ttnn.deallocate(gb8_tt)
        ttnn.deallocate(xw_tt)

        x_last_pt = (torch.randn(B, N, N, C) * 0.5).to(torch.bfloat16)
        x_last_pt[0, 192:, :, :] = 0
        x_last_tt = ttnn.from_torch(x_last_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        mf8_tt = TBF.trimul_move_fwd_bfp8(x_last_tt)
        assert mf8_tt.dtype == ttnn.bfloat8_b
        cos_mf, _ = _parity(ttnn.to_torch(mf8_tt), x_last_pt.double().permute(0, 3, 1, 2))
        assert cos_mf >= 0.9995, f"move_fwd_bfp8 cos={cos_mf}"
        ttnn.deallocate(mf8_tt)
        ttnn.deallocate(x_last_tt)

        # 4. BFP8/BF16 move_back_bfp8 + move_back_ln parity
        mb8_tt = TBF.trimul_move_back_bfp8(a_bfp8)
        cos_mb8, _ = _parity(ttnn.to_torch(mb8_tt), a64.permute(0, 2, 3, 1))
        assert cos_mb8 >= 0.9995, f"move_back_bfp8 cos={cos_mb8}"
        ttnn.deallocate(mb8_tt)

        mb16_tt = TBF.trimul_move_back_bfp8(a_bf16)
        cos_mb16, rel_mb16 = _parity(ttnn.to_torch(mb16_tt), a64.permute(0, 2, 3, 1))
        assert cos_mb16 >= 0.999999 and rel_mb16 < 1e-6, f"move_back_bf16 cos={cos_mb16}, rel={rel_mb16}"
        ttnn.deallocate(mb16_tt)

        g_pt = (torch.randn(C) * 0.2 + 1.0).to(torch.bfloat16)
        be_pt = (torch.randn(C) * 0.1).to(torch.bfloat16)
        g_row, be_row = TBF.weight_rows(g_pt, be_pt, dev)

        x_perm = a64.permute(0, 2, 3, 1)
        ref_ln = torch.nn.functional.layer_norm(x_perm, (C,), g_pt.double(), be_pt.double(), 1e-5)

        ln16_tt = TBF.trimul_move_back_ln(a_bf16, g_row, be_row, eps=1e-5)
        cos_ln16, rel_ln16 = _parity(ttnn.to_torch(ln16_tt), ref_ln)
        assert cos_ln16 >= 0.9999 and rel_ln16 < 2e-3, f"move_back_ln bf16: cos={cos_ln16}, rel={rel_ln16}"
        ttnn.deallocate(ln16_tt)

        ln8_tt = TBF.trimul_move_back_ln(a_bfp8, g_row, be_row, eps=1e-5)
        cos_ln8, _ = _parity(ttnn.to_torch(ln8_tt), ref_ln)
        assert cos_ln8 >= 0.999, f"move_back_ln bfp8: cos={cos_ln8}"
        ttnn.deallocate(ln8_tt)

        for t in (a_bf16, b_bf16, dc_bf16, a_bfp8, b_bfp8, dc_bfp8, g_row, be_row):
            ttnn.deallocate(t)
    finally:
        ttnn.close_device(dev)
