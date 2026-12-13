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
    for name in (
        "trimul_gated_move",
        "trimul_move_back",
        "trimul_out_gate",
        "trimul_in_proj_gout",
        "trimul_in_proj_gout_pg",
        "trimul_back_ln",
    ):
        assert name in TT._KERNELS


def test_eligible_gated_move_shapes_and_flags(monkeypatch):
    dram = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    l1 = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1)

    monkeypatch.setattr(TF, "FUSED", True)
    # Standard mbs=4 [4, 256, 256, 512] and fused-gout [4, 256, 256, 640]
    assert TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, dram)
    assert TF.eligible_gated_move(_fake_tensor((4, 256, 256, 640)), 128, dram)
    assert TF.eligible_gated_move(_fake_tensor((1, 256, 256, 512)), 128, dram)
    # Optional pair mask [B, N, N]
    mask_ok = _fake_tensor((4, 256, 256))
    mask_bad_shape = _fake_tensor((4, 1, 256, 256))
    mask_bad_dt = _fake_tensor((4, 256, 256), dtype=ttnn.float32)
    assert TF.eligible_gated_move(_fake_tensor((4, 256, 256, 640)), 128, dram, mask=mask_ok)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 640)), 128, dram, mask=mask_bad_shape)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 640)), 128, dram, mask=mask_bad_dt)
    assert TF.eligible_gated_move_bw(_fake_tensor((4, 128, 256, 256)), _fake_tensor((4, 256, 256, 640)), mask=mask_ok)
    assert not TF.eligible_gated_move_bw(
        _fake_tensor((4, 128, 256, 256)), _fake_tensor((4, 256, 256, 640)), mask=mask_bad_shape
    )
    # Non-tile-aligned or wrong buffer type or too narrow must decline
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 384)), 128, dram)
    assert not TF.eligible_gated_move(_fake_tensor((4, 250, 250, 512)), 128, dram)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, l1)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512), layout=ttnn.ROW_MAJOR_LAYOUT), 128, dram)

    monkeypatch.setattr(TF, "FUSED", False)
    assert not TF.eligible_gated_move(_fake_tensor((4, 256, 256, 512)), 128, dram)


def test_eligible_in_proj_gout_pg_and_back_ln(monkeypatch):
    dram = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.DRAM)
    l1 = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED, buffer_type=ttnn.BufferType.L1)
    monkeypatch.setattr(TF, "FUSED", True)
    monkeypatch.setattr(TF, "FUSED_GOUT", True)
    monkeypatch.setattr(TF, "FUSED_BACK_LN", True)

    x_in = _fake_tensor((4, 256, 256, 128))
    p_in = _fake_tensor((128, 256))
    g_in = _fake_tensor((128, 256))
    g_out = _fake_tensor((128, 128))
    assert TF.eligible_in_proj_gout_pg(x_in, p_in, g_in, g_out)
    assert not TF.eligible_in_proj_gout_pg(x_in, _fake_tensor((128, 128)), g_in, g_out)

    x_c = _fake_tensor((4, 128, 256, 256))
    dy = _fake_tensor((4, 256, 256, 128))
    gamma = _fake_tensor((1, 128))
    beta = _fake_tensor((1, 128))
    assert TF.eligible_back_ln(x_c, gamma, beta, dram)
    assert not TF.eligible_back_ln(x_c, gamma, beta, l1)
    assert not TF.eligible_back_ln(x_c, None, beta, dram)
    assert not TF.eligible_back_ln(_fake_tensor((4, 384, 256, 256)), _fake_tensor((1, 384)), _fake_tensor((1, 384)), dram)
    assert TF.eligible_back_ln_bw(dy, x_c, gamma)
    assert not TF.eligible_back_ln_bw(dy, x_c, None)

    monkeypatch.setattr(TF, "FUSED_BACK_LN", False)
    assert not TF.eligible_back_ln(x_c, gamma, beta, dram)
    assert not TF.eligible_back_ln_bw(dy, x_c, gamma)


def test_v4_defaults_and_dev_key():
    """Verify v4 defaults (single-NOC move_back, dual-NOC back_ln, MeshDevice key, no top-level autograd import)."""
    import ast
    from pathlib import Path

    assert TF.BACK_SPLIT is False
    assert TF._BACK_LN_BRISC_ROWS == 8
    assert TF._BACK_LN_WRITER_NOC_WRITE == 1

    # _dev_key must handle both single-chip devices (id()) and MeshDevice (get_device_ids()).
    single = SimpleNamespace(id=lambda: 3)
    mesh = SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])
    assert TF._dev_key(single) == TF._dev_key(single)
    assert TF._dev_key(mesh) == TF._dev_key(mesh)
    assert TF._dev_key(single) != TF._dev_key(mesh)

    # trimul_fused must not import tt_bio.autograd at top level (lazy inside taped wrappers only).
    tree = ast.parse(Path(TF.__file__).read_text())
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "autograd" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            assert not (node.module and "autograd" in node.module)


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
    monkeypatch.setattr(TF, "FUSED_BACK_LN", True)
    xw = A.Tensor(_fake_tensor((4, 256, 256, 640)), requires_grad=True)
    p = A.Tensor(_fake_tensor((4, 256, 256, 128)), requires_grad=True)
    x_c = A.Tensor(_fake_tensor((4, 128, 256, 256)), requires_grad=True)
    gamma = A.Tensor(_fake_tensor((1, 128)), requires_grad=True)
    beta = A.Tensor(_fake_tensor((1, 128)), requires_grad=True)
    with A.tape():
        assert TT.enabled_kernels() == {}
        assert not TF.eligible_gated_move(xw, 128, dram)
        assert not TF.eligible_move_back(x_c, dram)
        assert not TF.eligible_out_gate(p, xw, 512)
        assert not TF.eligible_back_ln(x_c, gamma, beta, dram)
        assert not TF.eligible_in_proj_gout_pg(
            p, A.Tensor(_fake_tensor((128, 256)), requires_grad=True),
            A.Tensor(_fake_tensor((128, 256)), requires_grad=True),
            A.Tensor(_fake_tensor((128, 128)), requires_grad=True),
        )


def test_no_top_level_autograd_import():
    """trimul_fused must not import tt_bio.autograd at module top level."""
    import ast
    from pathlib import Path

    src = Path(TF.__file__).read_text()
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "autograd" not in alias.name
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "autograd" not in mod
            for alias in node.names:
                assert alias.name != "autograd"


def test_row_major_core_split_coverage():
    """Row-major _split / _row_ranges / _iter_cores must partition units cleanly."""
    fake_dev = SimpleNamespace(
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=12, y=10)
    )
    for units in (1, 5, 12, 17, 24, 119, 120, 121, 256, 512, 1024, 4096):
        n_cores, all_c, c1, c2, w1, w2 = TF._split(fake_dev, units)
        assert n_cores == min(units, 120)
        coords = list(TF._iter_cores(c1, w1, c2, w2))
        assert len(coords) == n_cores
        assert sum(w for _, _, w in coords) == units
        # Strict row-major order: linear index cy * 12 + cx is strictly 0..n_cores-1
        lin = [cy * 12 + cx for cx, cy, _ in coords]
        assert lin == list(range(n_cores))
        # all_c covers the exact same coordinates
        all_lin = sorted(
            cy * 12 + cx
            for cr in all_c.ranges()
            for cy in range(cr.start.y, cr.end.y + 1)
            for cx in range(cr.start.x, cr.end.x + 1)
        )
        assert all_lin == list(range(n_cores))


def test_dev_key_single_and_mesh():
    """_dev_key returns distinct hashable keys for single Device and MeshDevice."""
    single0 = SimpleNamespace(id=lambda: 0)
    single1 = SimpleNamespace(id=lambda: 1)
    mesh_a = SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])
    mesh_b = SimpleNamespace(get_device_ids=lambda: [4, 5, 6, 7])
    fallback = object()
    keys = [TF._dev_key(d) for d in (single0, single1, mesh_a, mesh_b, fallback)]
    assert len(set(keys)) == 5
    assert TF._dev_key(mesh_a) == (0, 1, 2, 3)
    assert TF._dev_key(single1) == 1


@pytest.mark.skipif(os.environ.get("TT_BIO_TEST_DEVICE") != "1", reason="set TT_BIO_TEST_DEVICE=1 for device parity")
def test_device_trimul_fused_parity():
    import torch
    import tt_bio.tenstorrent as T
    from tt_bio.tenstorrent import TriangleMultiplication

    def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.double().flatten(), b.double().flatten()
        af, bf = af - af.mean(), bf - bf.mean()
        return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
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
        rm = (torch.arange(N)[None, :] < torch.tensor([[192], [224], [160], [256]])).float()
        cm = (torch.arange(N)[None, :] < torch.tensor([[160], [192], [224], [128]])).float()
        mask_pt = (rm[:, :, None] * cm[:, None, :]).to(torch.bfloat16)

        for ending in (False, True):
            # 1) Legacy _gp_cache path with FUSED_BACK_LN=False (bit-exact forward)
            res = {}
            for mode, (fused, fgout, back_ln) in (
                ("base", (False, False, False)),
                ("fused", (True, False, False)),
                ("fused_gout", (True, True, False)),
                ("fused_all", (True, True, True)),
            ):
                TF.FUSED = fused
                TF.FUSED_GOUT = fgout
                TF.FUSED_BACK_LN = back_ln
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
            assert pcc(res["base"][0], res["fused_all"][0]) >= 0.9999
            assert pcc(res["base"][1], res["fused_all"][1]) >= 0.9999
            for g0, g1 in zip(res["base"][2], res["fused_all"][2]):
                assert not torch.isnan(g1).any()
                assert pcc(g0, g1) >= 0.9999

            # 2) Live RFD4 training path: train_in_proj() + real ag._PARAMS + asymmetric pair_mask
            for use_mask in (False, True):
                res_pg = {}
                for mode, (fused, fgout, back_ln, fmask) in (
                    ("base", (False, False, False, False)),
                    ("v2", (True, True, True, True)),
                ):
                    TF.FUSED = fused
                    TF.FUSED_GOUT = fgout
                    TF.FUSED_BACK_LN = back_ln
                    TF.FUSED_MASK = fmask
                    tm = TriangleMultiplication(ending, sd, ckc)
                    tm.train_in_proj()
                    params = []
                    reg = {}
                    for attr in ("in_norm_weight", "in_norm_bias", "p_in_weight", "g_in_weight",
                                 "out_norm_weight", "out_norm_bias", "out_p_weight", "g_out_weight"):
                        raw = getattr(tm, attr)
                        t = A.Tensor(raw, requires_grad=True)
                        reg[id(raw)] = t
                        params.append(t)
                    x = A.Tensor(ttnn.from_torch(x_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
                                 requires_grad=True)
                    g = ttnn.from_torch(g_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                    mk = (ttnn.from_torch(mask_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
                          if use_mask else None)
                    prev_params = A._PARAMS
                    A._PARAMS = reg
                    try:
                        with A.tape():
                            y = tm(x, mk)
                            # Exercise caller-freed mask (e.g. `_per_design` deallocating `mk`
                            # right after forward returns, before backward runs).
                            if mk is not None:
                                ttnn.deallocate(mk)
                                mk = None
                            y.backward(g)
                    finally:
                        A._PARAMS = prev_params
                    assert TT.enabled_kernels() == {}
                    res_pg[mode] = (
                        ttnn.to_torch(y.value),
                        ttnn.to_torch(x.grad),
                        [ttnn.to_torch(p.grad) for p in params],
                    )
                assert pcc(res_pg["base"][0], res_pg["v2"][0]) >= 0.9999
                assert pcc(res_pg["base"][1], res_pg["v2"][1]) >= 0.9999
                for g0, g1 in zip(res_pg["base"][2], res_pg["v2"][2]):
                    assert not torch.isnan(g1).any()
                    assert pcc(g0, g1) >= 0.9999
    finally:
        TF.FUSED = True
        TF.FUSED_GOUT = True
        TF.FUSED_BACK_LN = True
        TF.FUSED_MASK = True
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@pytest.mark.skipif(os.environ.get("TT_BIO_TEST_DEVICE") != "1", reason="set TT_BIO_TEST_DEVICE=1 for device parity")
def test_device_trimul_v3_kernels_fp64_parity_and_dram_leak():
    """Verify fp64 parity across production pair shapes (Cz=384, H=256) and small shapes,
    plus 0 B/bank steady-state DRAM leak across repeated kernel invocations."""
    import torch

    def pcc(a: torch.Tensor, b: torch.Tensor) -> float:
        af, bf = a.double().flatten(), b.double().flatten()
        af, bf = af - af.mean(), bf - bf.mean()
        return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-12))

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        def dram_per_bank() -> int:
            ttnn.synchronize_device(dev)
            return int(ttnn.get_memory_view(dev, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)

        def to_dev(t: torch.Tensor, dtype=ttnn.bfloat16):
            return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)

        torch.manual_seed(7)
        for B, N, Cz, H in ((1, 64, 64, 64), (4, 256, 384, 256)):
            # 1) out_gate fwd + bw (packed slab + unpacked, bf16 & fp32 dy)
            p_pt = (torch.randn(B, N, N, Cz) * 0.25).to(torch.bfloat16)
            xw_pt = (torch.randn(B, N, N, 4 * H + Cz) * 0.25).to(torch.bfloat16)
            dy_pt = (torch.randn(B, N, N, Cz) * 0.25).to(torch.bfloat16)
            g_off = 4 * H

            p_d, xw_d, dy_d = to_dev(p_pt), to_dev(xw_pt), to_dev(dy_pt)
            y_d = TF.trimul_out_gate(p_d, xw_d, g_off)
            y_got = ttnn.to_torch(y_d)

            pf, gf, dyf = p_pt.double(), xw_pt[..., g_off:g_off + Cz].double(), dy_pt.double()
            sig_ref = torch.sigmoid(gf)
            y_ref = pf * sig_ref
            dp_ref = dyf * sig_ref
            dg_ref = dyf * pf * sig_ref * (1.0 - sig_ref)
            assert not torch.isnan(y_got).any()
            assert pcc(y_ref, y_got) >= 0.99998

            # Packed out_gate_bw into grad_slab
            slab_d = to_dev(torch.zeros(B, N, N, 4 * H + Cz, dtype=torch.bfloat16))
            dp_d, _ = TF.trimul_out_gate_bw(dy_d, p_d, xw_d, g_off, out_dg_slab=slab_d)
            dp_got = ttnn.to_torch(dp_d)
            dg_got = ttnn.to_torch(slab_d)[..., g_off:g_off + Cz]
            assert not torch.isnan(dp_got).any() and not torch.isnan(dg_got).any()
            assert pcc(dp_ref, dp_got) >= 0.99998
            assert pcc(dg_ref, dg_got) >= 0.99998

            # fp32 dy path for out_gate_bw (unpacked)
            dy32_d = to_dev(dy_pt.float(), dtype=ttnn.float32)
            dp32_d, dg32_d = TF.trimul_out_gate_bw(dy32_d, p_d, xw_d, g_off)
            assert pcc(dp_ref, ttnn.to_torch(dp32_d)) >= 0.99998
            assert pcc(dg_ref, ttnn.to_torch(dg32_d)) >= 0.99998
            for t in (y_d, dp_d, dp32_d, dg32_d, dy32_d, p_d, dy_d):
                ttnn.deallocate(t)

            # 2) gated_move fwd + bw (masked & unmasked, packed slab, bf16 & fp32 da)
            rm = (torch.arange(N)[None, :] < torch.randint(N // 2, N + 1, (B, 1))).float()
            cm = (torch.arange(N)[None, :] < torch.randint(N // 2, N + 1, (B, 1))).float()
            mk_pt = (rm[:, :, None] * cm[:, None, :]).to(torch.bfloat16)
            mk_d = to_dev(mk_pt)
            da_pt = (torch.randn(B, H, N, N) * 0.25).to(torch.bfloat16)
            da_d = to_dev(da_pt)
            da32_d = to_dev(da_pt.float(), dtype=ttnn.float32)

            for use_mask in (False, True):
                mk_arg = mk_d if use_mask else None
                a_d = TF.trimul_gated_move(xw_d, 0, 2 * H, H, mask=mk_arg)
                a_got = ttnn.to_torch(a_d)
                p0 = xw_pt[..., 0:H].double()
                g0 = xw_pt[..., 2 * H:3 * H].double()
                s0 = torch.sigmoid(g0)
                m0 = mk_pt.double().unsqueeze(-1) if use_mask else 1.0
                a_ref = (p0 * s0 * m0).permute(0, 3, 1, 2)
                assert not torch.isnan(a_got).any()
                assert pcc(a_ref, a_got) >= 0.99998

                da_bh = da_pt.double().permute(0, 2, 3, 1)
                dp0_ref = da_bh * s0 * m0
                dg0_ref = da_bh * p0 * s0 * (1.0 - s0) * m0

                # Packed bf16 da
                TF.trimul_gated_move_bw(da_d, xw_d, 0, 2 * H, out=slab_d, mask=mk_arg)
                slab_got = ttnn.to_torch(slab_d)
                assert pcc(dp0_ref, slab_got[..., 0:H]) >= 0.99998
                assert pcc(dg0_ref, slab_got[..., 2 * H:3 * H]) >= 0.99998

                # Unpacked fp32 da (exercises fp32_dest_acc_en=True path)
                dp_u, dg_u = TF.trimul_gated_move_bw(da32_d, xw_d, 0, 2 * H, mask=mk_arg)
                assert pcc(dp0_ref, ttnn.to_torch(dp_u)) >= 0.99998
                assert pcc(dg0_ref, ttnn.to_torch(dg_u)) >= 0.99998
                for t in (a_d, dp_u, dg_u):
                    ttnn.deallocate(t)

            for t in (xw_d, slab_d, mk_d, da_d, da32_d):
                ttnn.deallocate(t)

            # 3) back_ln fwd + bw (do_weights=True and False)
            xb_pt = (torch.randn(B, H, N, N) * 0.25).to(torch.bfloat16)
            dyb_pt = (torch.randn(B, N, N, H) * 0.25).to(torch.bfloat16)
            gam_pt = (1.0 + 0.1 * torch.randn(1, H)).to(torch.bfloat16)
            bet_pt = (0.1 * torch.randn(1, H)).to(torch.bfloat16)
            xb_d, dyb_d, gam_d, bet_d = to_dev(xb_pt), to_dev(dyb_pt), to_dev(gam_pt), to_dev(bet_pt)

            yb_d = TF.trimul_back_ln(xb_d, gam_d, bet_d, eps=1e-5)
            xf = xb_pt.double().permute(0, 2, 3, 1)
            mu = xf.mean(dim=-1, keepdim=True)
            var = ((xf - mu) ** 2).mean(dim=-1, keepdim=True)
            rstd = torch.rsqrt(var + 1e-5)
            xhat = (xf - mu) * rstd
            yb_ref = xhat * gam_pt.double() + bet_pt.double()
            assert pcc(yb_ref, ttnn.to_torch(yb_d)) >= 0.99998

            dybf = dyb_pt.double()
            gdy = dybf * gam_pt.double()
            dx_ref = (
                rstd * (gdy - gdy.mean(dim=-1, keepdim=True) - xhat * (gdy * xhat).mean(dim=-1, keepdim=True))
            ).permute(0, 3, 1, 2)
            dg_ref = (dybf * xhat).sum(dim=(0, 1, 2), keepdim=False).unsqueeze(0)
            db_ref = dybf.sum(dim=(0, 1, 2), keepdim=False).unsqueeze(0)

            dx_d, dgam_d, dbet_d = TF.trimul_back_ln_bw(dyb_d, xb_d, gam_d, eps=1e-5, do_weights=True)
            assert tuple(dgam_d.shape) == (1, H) and dgam_d.dtype == ttnn.float32
            assert tuple(dbet_d.shape) == (1, H) and dbet_d.dtype == ttnn.float32
            assert pcc(dx_ref, ttnn.to_torch(dx_d)) >= 0.99998
            assert pcc(dg_ref, ttnn.to_torch(dgam_d)) >= 0.99998
            assert pcc(db_ref, ttnn.to_torch(dbet_d)) >= 0.99998

            dx_nw, dgam_nw, dbet_nw = TF.trimul_back_ln_bw(dyb_d, xb_d, gam_d, eps=1e-5, do_weights=False)
            assert dgam_nw is None and dbet_nw is None
            assert pcc(dx_ref, ttnn.to_torch(dx_nw)) >= 0.99998

            mb_d = TF.trimul_move_back(xb_d)
            assert torch.equal(ttnn.to_torch(mb_d), xb_pt.permute(0, 2, 3, 1))

            for t in (yb_d, dx_d, dgam_d, dbet_d, dx_nw, mb_d, xb_d, dyb_d, gam_d, bet_d):
                ttnn.deallocate(t)

        # 3b) L1 semaphore tree reduction edge shapes: 2-core 1-row (N=32, C=256),
        #     non-pow2 C=96 1-row (N=64), and B=1 full multi-row (N=256, C=256).
        for B, N, H in ((1, 32, 256), (1, 64, 96), (1, 256, 256)):
            xb_pt = (torch.randn(B, H, N, N) * 0.25).to(torch.bfloat16)
            dyb_pt = (torch.randn(B, N, N, H) * 0.25).to(torch.bfloat16)
            gam_pt = (1.0 + 0.1 * torch.randn(1, H)).to(torch.bfloat16)
            bet_pt = (0.1 * torch.randn(1, H)).to(torch.bfloat16)
            xb_d, dyb_d, gam_d, bet_d = to_dev(xb_pt), to_dev(dyb_pt), to_dev(gam_pt), to_dev(bet_pt)
            yb_d = TF.trimul_back_ln(xb_d, gam_d, bet_d, eps=1e-5)
            dx_d, dgam_d, dbet_d = TF.trimul_back_ln_bw(dyb_d, xb_d, gam_d, eps=1e-5, do_weights=True)
            xf = xb_pt.double().permute(0, 2, 3, 1)
            mu = xf.mean(dim=-1, keepdim=True)
            rstd = torch.rsqrt(((xf - mu) ** 2).mean(dim=-1, keepdim=True) + 1e-5)
            xhat = (xf - mu) * rstd
            yb_ref = xhat * gam_pt.double() + bet_pt.double()
            dybf = dyb_pt.double()
            gdy = dybf * gam_pt.double()
            dx_ref = (
                rstd * (gdy - gdy.mean(dim=-1, keepdim=True) - xhat * (gdy * xhat).mean(dim=-1, keepdim=True))
            ).permute(0, 3, 1, 2)
            dg_ref = (dybf * xhat).sum(dim=(0, 1, 2), keepdim=False).unsqueeze(0)
            db_ref = dybf.sum(dim=(0, 1, 2), keepdim=False).unsqueeze(0)
            assert pcc(yb_ref, ttnn.to_torch(yb_d)) >= 0.99998
            assert pcc(dx_ref, ttnn.to_torch(dx_d)) >= 0.99998
            assert pcc(dg_ref, ttnn.to_torch(dgam_d)) >= 0.99998
            assert pcc(db_ref, ttnn.to_torch(dbet_d)) >= 0.99998
            for t in (yb_d, dx_d, dgam_d, dbet_d, xb_d, dyb_d, gam_d, bet_d):
                ttnn.deallocate(t)

        # 4) Steady-state 0 B/bank DRAM leak check across 15 iterations (warmed up first)
        B, N, Cz, H = 2, 128, 128, 128
        p_d = to_dev(torch.randn(B, N, N, Cz, dtype=torch.bfloat16))
        xw_d = to_dev(torch.randn(B, N, N, 4 * H + Cz, dtype=torch.bfloat16))
        slab_d = to_dev(torch.zeros(B, N, N, 4 * H + Cz, dtype=torch.bfloat16))
        dy_d = to_dev(torch.randn(B, N, N, Cz, dtype=torch.bfloat16))
        da_d = to_dev(torch.randn(B, H, N, N, dtype=torch.bfloat16))
        mk_d = to_dev(torch.ones(B, N, N, dtype=torch.bfloat16))
        xb_d = to_dev(torch.randn(B, H, N, N, dtype=torch.bfloat16))
        gam_d = to_dev(torch.ones(1, H, dtype=torch.bfloat16))
        bet_d = to_dev(torch.zeros(1, H, dtype=torch.bfloat16))
        try:
            def _cycle():
                y = TF.trimul_out_gate(p_d, xw_d, 4 * H)
                dp, _ = TF.trimul_out_gate_bw(dy_d, p_d, xw_d, 4 * H, out_dg_slab=slab_d)
                a = TF.trimul_gated_move(xw_d, 0, 2 * H, H, mask=mk_d)
                TF.trimul_gated_move_bw(da_d, xw_d, 0, 2 * H, out=slab_d, mask=mk_d)
                mb = TF.trimul_move_back(xb_d)
                yb = TF.trimul_back_ln(xb_d, gam_d, bet_d)
                dx, dg, db = TF.trimul_back_ln_bw(dy_d, xb_d, gam_d, do_weights=True)
                for t in (y, dp, a, mb, yb, dx, dg, db):
                    ttnn.deallocate(t)

            _cycle()  # warm program caches
            base_bytes = dram_per_bank()
            for _ in range(15):
                _cycle()
            assert dram_per_bank() == base_bytes
        finally:
            for t in (p_d, xw_d, slab_d, dy_d, da_d, mk_d, xb_d, gam_d, bet_d):
                ttnn.deallocate(t)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
