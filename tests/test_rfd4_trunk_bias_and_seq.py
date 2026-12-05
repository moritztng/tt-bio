# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""CPU and Blackhole device tests for `tt_bio.rfd4.trunk_bias_fused` and `trunk.py` wiring."""

from __future__ import annotations

import math
from types import SimpleNamespace
import pytest

try:
    import torch
except ImportError:  # pragma: no cover - bare CPU env without torch
    torch = None

from tt_bio.rfd4 import trunk_bias_fused as TBF


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double()
    bf = b.detach().double()
    denom = float(bf.norm())
    return float((af - bf).norm() / denom) if denom > 0 else float((af - bf).norm())


def _cos(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    denom = float(af.norm() * bf.norm())
    if denom == 0.0:
        return 1.0 if float(af.norm()) == 0.0 and float(bf.norm()) == 0.0 else 0.0
    return float(torch.dot(af, bf) / denom)


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run, no hardware required)
# ---------------------------------------------------------------------------

def test_cpu_default_flags_and_kernel_files():
    assert isinstance(TBF.MRES_FUSED, bool)
    assert isinstance(TBF.GB_FUSED, bool)
    assert isinstance(TBF.SEQ_MM_FUSED, bool)
    assert isinstance(TBF.OPM_FUSED, bool)
    assert isinstance(TBF.ADALN_PACKED_FUSED, bool)

    expected_kernels = (
        "rne_helper.hpp",
        "reader_mres_fwd.cpp",
        "compute_mres_fwd.cpp",
        "writer_mres_fwd.cpp",
        "reader_mres_bw.cpp",
        "compute_mres_bw.cpp",
        "writer_mres_bw.cpp",
        "reader_opm_fwd.cpp",
        "compute_opm_fwd.cpp",
        "writer_opm_fwd.cpp",
        "reader_opm_bw.cpp",
        "compute_opm_bw.cpp",
        "writer_opm_bw.cpp",
        "reader_gb_fwd.cpp",
        "compute_gb_fwd.cpp",
        "writer_gb_fwd.cpp",
        "reader_gb_bw.cpp",
        "compute_gb_bw.cpp",
        "writer_gb_bw.cpp",
        "reader_adaln_fwd.cpp",
        "compute_adaln_fwd.cpp",
        "writer_adaln_fwd.cpp",
        "reader_adaln_bw.cpp",
        "compute_adaln_bw.cpp",
        "writer_adaln_bw.cpp",
    )
    for name in expected_kernels:
        assert (TBF._KDIR / name).is_file(), f"missing kernel {name}"


def test_cpu_dev_key_and_helpers():
    class _SingleDev:
        def id(self):
            return 7

    class _MeshDev:
        def get_device_ids(self):
            return [0, 1, 2, 3]

    assert TBF._dev_key(_SingleDev()) == ("dev", 7)
    assert TBF._dev_key(_MeshDev()) == ("mesh", (0, 1, 2, 3))
    obj = object()
    assert TBF._dev_key(obj) == ("id", id(obj))
    assert TBF._choose_gran(12, 4) == 4
    assert TBF._choose_gran(6, 4) == 2
    assert TBF._choose_gran(5, 4) == 1
    assert TBF._f32_bits(1.0) == 0x3F800000
    assert TBF._f32_bits(1e-5) == 0x3727C5AC


def test_cpu_eligibility_guards_reject_invalid_shapes_and_layouts(monkeypatch):
    if TBF.ttnn is None:
        fake_ttnn = SimpleNamespace(
            TILE_LAYOUT="TILE",
            ROW_MAJOR_LAYOUT="RM",
            bfloat16="bf16",
            float32="fp32",
            bfloat8_b="bfp8",
            TensorMemoryLayout=SimpleNamespace(INTERLEAVED="INTERLEAVED", HEIGHT_SHARDED="SHARDED"),
            BufferType=SimpleNamespace(DRAM="DRAM", L1="L1"),
            layer_norm=lambda *a, **k: None,
        )
        monkeypatch.setattr(TBF, "ttnn", fake_ttnn)
    ttnn = TBF.ttnn

    fake_dev = SimpleNamespace(
        id=lambda: 99999,
        compute_with_storage_grid_size=lambda: SimpleNamespace(x=12, y=10),
    )

    def _mk(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
            ml=ttnn.TensorMemoryLayout.INTERLEAVED, bt=ttnn.BufferType.DRAM):
        mc = SimpleNamespace(memory_layout=ml, buffer_type=bt)
        padded = list(shape)
        if len(padded) >= 1:
            padded[-1] = ((padded[-1] + 31) // 32) * 32
        if len(padded) >= 2:
            padded[-2] = ((padded[-2] + 31) // 32) * 32
        return SimpleNamespace(
            shape=shape,
            padded_shape=tuple(padded),
            dtype=dtype,
            layout=layout,
            memory_config=lambda: mc,
            device=lambda: fake_dev,
        )

    # MRES guards
    x3 = _mk((4, 256, 768), dtype=ttnn.float32)
    u3 = _mk((4, 256, 768), dtype=ttnn.bfloat16)
    m3 = _mk((4, 256, 1), dtype=ttnn.bfloat16)
    assert TBF.can_fuse_mres(x3, u3, m3, low=ttnn.bfloat16)
    assert not TBF.can_fuse_mres(x3, u3, None)
    assert not TBF.can_fuse_mres(x3, u3, _mk((4, 256, 2)))
    assert not TBF.can_fuse_mres(_mk((4, 256, 768), layout=ttnn.ROW_MAJOR_LAYOUT), u3, m3)

    x4 = _mk((4, 256, 256, 384), dtype=ttnn.float32)
    u4 = _mk((4, 256, 256, 384), dtype=ttnn.bfloat16)
    m4 = _mk((4, 256, 256, 1), dtype=ttnn.bfloat16)
    assert TBF.can_fuse_mres(x4, u4, m4, low=ttnn.bfloat16)
    assert not TBF.can_fuse_mres(x4, _mk((4, 256, 256, 384), dtype=ttnn.bfloat8_b), m4)

    # GB fwd/bw guards
    zb = _mk((4, 256, 256, 384))
    w = _mk((384, 24))
    ms = _mk((4, 1, 256, 256))
    g0 = _mk((4, 12, 256, 256))
    g1 = _mk((4, 12, 256, 256))
    assert TBF.can_fuse_gb_fwd(zb, w, 12, 2, ms)
    assert TBF.can_fuse_gb_fwd(zb, _mk((384, 12)), 12, 1, None)
    assert not TBF.can_fuse_gb_fwd(zb, w, 12, 3, None)
    assert not TBF.can_fuse_gb_fwd(zb, _mk((384, 36)), 18, 2, None)
    assert not TBF.can_fuse_gb_fwd(zb, w, 12, 2, _mk((4, 2, 256, 256)))
    assert TBF.can_fuse_gb_bw(zb, w, g0, g1, split_r=8)
    assert TBF.can_fuse_gb_bw(zb, w, g0, g1, split_r=16)
    assert not TBF.can_fuse_gb_bw(zb, w, g0, g1, split_r=3)

    # OPM guards
    xij = _mk((4, 256, 768))
    pi = _mk((4, 256, 384))
    pj = _mk((4, 256, 384))
    assert TBF.can_fuse_opm(xij, None, m3)
    assert TBF.can_fuse_opm(pi, pj, None)
    assert not TBF.can_fuse_opm(_mk((4, 250, 768)), None, None)

    # AdaLN packed guards
    gb = _mk((4, 256, 1536))
    gbias = _mk((768,))
    assert TBF.can_fuse_adaln_packed(u3, gb, gbias, m3)
    assert not TBF.can_fuse_adaln_packed(u3, _mk((4, 256, 1024)), gbias, m3)


# ---------------------------------------------------------------------------
# Blackhole device tests (run on real TT hardware)
# ---------------------------------------------------------------------------

def _get_device():
    if TBF.ttnn is None:
        pytest.skip("ttnn not installed")
    from tt_bio import tenstorrent as TT
    dev = TT.get_device()
    if dev is None:
        pytest.skip("no TT device available")
    return dev


def _up(t, dev, dtype):
    ttnn = TBF.ttnn
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


def _dram_bytes(dev) -> int:
    ttnn = TBF.ttnn
    if hasattr(dev, "get_memory_view"):
        return int(dev.get_memory_view(ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
    if hasattr(dev, "get_devices"):
        return int(dev.get_devices()[0].get_memory_view(ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
    return 0


@pytest.mark.device
def test_device_mres_fwd_bwd_exact_and_zero_leak():
    dev = _get_device()
    ttnn = TBF.ttnn
    from tt_bio import tenstorrent as TT

    torch.manual_seed(0)
    B, N, C = 2, 128, 384
    x = torch.randn(B, N, C, dtype=torch.float32)
    u = torch.randn(B, N, C, dtype=torch.bfloat16)
    mask = torch.zeros(B, N, 1, dtype=torch.bfloat16)
    mask[:, :91, :] = 1.0  # ragged non-32-aligned length

    tx = _up(x, dev, dtype=ttnn.float32)
    tu = _up(u, dev, dtype=ttnn.bfloat16)
    tm = _up(mask, dev, dtype=ttnn.bfloat16)

    out_f32, out_bf16 = TBF.masked_residual_dual_fwd(tx, tu, tm, dual=True)
    y32 = TT.download(out_f32)
    y16 = TT.download(out_bf16)

    ref32 = x + (u.float() * mask.float())
    ref16 = ref32.to(torch.bfloat16)
    assert torch.equal(y32, ref32)
    assert torch.equal(y16, ref16)

    # Backward parity (fp32 + bf16 upstream grads)
    gx = torch.randn(B, N, C, dtype=torch.float32)
    glow = torch.randn(B, N, C, dtype=torch.bfloat16)
    tgx = _up(gx, dev, dtype=ttnn.float32)
    tglow = _up(glow, dev, dtype=ttnn.bfloat16)
    dx, du = TBF.masked_residual_dual_bw(tgx, tglow, tm, dx_dtype=ttnn.float32)
    dx_h, du_h = TT.download(dx), TT.download(du)
    ref_dx = gx + glow.float()
    ref_du = (ref_dx * mask.float()).to(torch.bfloat16)
    assert torch.equal(dx_h, ref_dx)
    assert torch.equal(du_h, ref_du)
    # Ragged padded rows must have exact zero du
    assert (du_h[:, 91:, :] == 0).all()

    # Replay bit-identity + 15-iter flat DRAM check
    for t in (out_f32, out_bf16, dx, du):
        ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    o1, l1 = TBF.masked_residual_dual_fwd(tx, tu, tm, dual=True)
    o2, l2 = TBF.masked_residual_dual_fwd(tx, tu, tm, dual=True)
    assert torch.equal(TT.download(o1), TT.download(o2))
    assert torch.equal(TT.download(l1), TT.download(l2))
    for t in (o1, l1, o2, l2):
        ttnn.deallocate(t)
    ttnn.synchronize_device(dev)

    dram0 = _dram_bytes(dev)
    for _ in range(15):
        a, b = TBF.masked_residual_dual_fwd(tx, tu, tm, dual=True)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
    ttnn.synchronize_device(dev)
    dram1 = _dram_bytes(dev)
    assert dram1 == dram0, f"DRAM leak: {dram1 - dram0} B/bank"

    for t in (tx, tu, tm, tgx, tglow):
        ttnn.deallocate(t)


@pytest.mark.device
@pytest.mark.parametrize("masked", [False, True])
def test_device_gb_fwd_bwd_parity_and_zero_leak(masked: bool):
    dev = _get_device()
    ttnn = TBF.ttnn
    from tt_bio import tenstorrent as TT

    torch.manual_seed(1)
    B, N, C, H, n_out = 2, 128, 384, 12, 2
    eps = 1e-5
    zb = torch.randn(B, N, N, C, dtype=torch.bfloat16)
    w = (torch.randn(C, H * n_out, dtype=torch.float32) * (1.0 / math.sqrt(C))).to(torch.bfloat16)
    g0 = torch.randn(B, H, N, N, dtype=torch.bfloat16)
    g1 = torch.randn(B, H, N, N, dtype=torch.bfloat16)
    if masked:
        m = torch.zeros(B, 1, N, N, dtype=torch.bfloat16)
        m[:, :, :91, :91] = 1.0
        ms = ((1.0 - m.float()) * (-1e4)).to(torch.bfloat16)
    else:
        ms = None

    tz = _up(zb, dev, dtype=ttnn.bfloat16)
    tw = _up(w, dev, dtype=ttnn.bfloat16)
    tms = _up(ms, dev, dtype=ttnn.bfloat16) if ms is not None else None
    tg0 = _up(g0, dev, dtype=ttnn.bfloat16)
    tg1 = _up(g1, dev, dtype=ttnn.bfloat16)

    # fp64 reference
    z64 = zb.double().detach().requires_grad_(True)
    w64 = w.double().detach().requires_grad_(True)
    rms = torch.rsqrt((z64 * z64).mean(dim=-1, keepdim=True) + eps)
    proj = (z64 * rms) @ w64
    y = proj.permute(0, 3, 1, 2)
    y0_ref = y[:, :H] + (ms.double() if ms is not None else 0.0)
    y1_ref = y[:, H:] + (ms.double() if ms is not None else 0.0)
    (y0_ref * g0.double() + y1_ref * g1.double()).sum().backward()

    outs = TBF.group_biases_fwd(tz, tw, eps, H, n_out=n_out, mask_scaled=tms)
    y0_h, y1_h = TT.download(outs[0]), TT.download(outs[1])
    assert _rel_l2(y0_h, y0_ref) < 2e-3
    assert _rel_l2(y1_h, y1_ref) < 2e-3

    dz, dw = TBF.group_biases_bw(tz, tw, tg0, tg1, eps, need_dz=True, need_dw=True, split_r=8)
    dz_h, dw_h = TT.download(dz), TT.download(dw)
    assert _cos(dz_h, z64.grad) > 0.9999
    assert _cos(dw_h, w64.grad) > 0.9999
    assert _rel_l2(dz_h, z64.grad) < 6e-3
    assert _rel_l2(dw_h, w64.grad) < 6e-3

    # Replay bit-identity + DRAM leak check
    for t in (*outs, dz, dw):
        ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    dz1, dw1 = TBF.group_biases_bw(tz, tw, tg0, tg1, eps, need_dz=True, need_dw=True, split_r=8)
    dz2, dw2 = TBF.group_biases_bw(tz, tw, tg0, tg1, eps, need_dz=True, need_dw=True, split_r=8)
    assert torch.equal(TT.download(dz1), TT.download(dz2))
    assert torch.equal(TT.download(dw1), TT.download(dw2))
    for t in (dz1, dw1, dz2, dw2):
        ttnn.deallocate(t)
    ttnn.synchronize_device(dev)

    dram0 = _dram_bytes(dev)
    for _ in range(15):
        o = TBF.group_biases_fwd(tz, tw, eps, H, n_out=n_out, mask_scaled=tms)
        d_z, d_w = TBF.group_biases_bw(tz, tw, tg0, tg1, eps, need_dz=True, need_dw=True, split_r=8)
        for t in (*o, d_z, d_w):
            ttnn.deallocate(t)
    ttnn.synchronize_device(dev)
    dram1 = _dram_bytes(dev)
    assert dram1 == dram0, f"DRAM leak: {dram1 - dram0} B/bank"

    for t in (tz, tw, tg0, tg1):
        ttnn.deallocate(t)
    if tms is not None:
        ttnn.deallocate(tms)


@pytest.mark.device
def test_device_opm_and_adaln_packed_standalone_parity():
    dev = _get_device()
    ttnn = TBF.ttnn
    from tt_bio import tenstorrent as TT

    torch.manual_seed(2)
    B, N, C = 1, 128, 384
    xij = torch.randn(B, N, 2 * C, dtype=torch.bfloat16)
    m = torch.zeros(B, N, 1, dtype=torch.bfloat16)
    m[:, :91, :] = 1.0
    g = torch.randn(B, N, N, C, dtype=torch.bfloat16)

    txij = _up(xij, dev, dtype=ttnn.bfloat16)
    tm = _up(m, dev, dtype=ttnn.bfloat16)
    tg = _up(g, dev, dtype=ttnn.bfloat16)

    out = TBF.pair_outer_hadamard_fwd(txij, None, tm)
    out_h = TT.download(out)
    pi64 = xij[:, :, :C].double().detach().requires_grad_(True)
    pj64 = xij[:, :, C:].double().detach().requires_grad_(True)
    m64 = m.double()
    ref_out = (pj64 * m64).unsqueeze(2) * (pi64 * m64).unsqueeze(1)
    assert _rel_l2(out_h, ref_out) < 5e-3
    assert (out_h[:, 91:, :, :] == 0).all() and (out_h[:, :, 91:, :] == 0).all()

    (ref_out * g.double()).sum().backward()
    dxij, _ = TBF.pair_outer_hadamard_bw(tg, txij, None, tm)
    dxij_h = TT.download(dxij)
    ref_dxij = torch.cat([pi64.grad, pj64.grad], dim=-1)
    assert _cos(dxij_h, ref_dxij) > 0.9999
    assert (dxij_h[:, 91:, :] == 0).all()

    # AdaLN packed fwd + bw
    C2 = 768
    x = torch.randn(B, N, C2, dtype=torch.bfloat16)
    gb = torch.randn(B, N, 2 * C2, dtype=torch.bfloat16)
    gamma_b = torch.randn(C2, dtype=torch.bfloat16)
    gy = torch.randn(B, N, C2, dtype=torch.bfloat16)
    tx = _up(x, dev, dtype=ttnn.bfloat16)
    tgb = _up(gb, dev, dtype=ttnn.bfloat16)
    tgbias = _up(gamma_b, dev, dtype=ttnn.bfloat16)
    tgy = _up(gy, dev, dtype=ttnn.bfloat16)

    x64 = x.double().detach().requires_grad_(True)
    gb64 = gb.double().detach().requires_grad_(True)
    b64 = gamma_b.double().detach().requires_grad_(True)
    xn = x64 * torch.rsqrt((x64 * x64).mean(dim=-1, keepdim=True) + 1e-5)
    y_ref = (xn * torch.sigmoid(gb64[..., :C2] + b64) + gb64[..., C2:]) * m64
    (y_ref * gy.double()).sum().backward()

    ya = TBF.rms_adaln_packed_fwd(tx, tgb, tgbias, tm, 1e-5)
    assert _rel_l2(TT.download(ya), y_ref) < 3e-3
    assert (TT.download(ya)[:, 91:, :] == 0).all()
    dx_a, dgb_a, db_a = TBF.rms_adaln_packed_bw(tgy, tx, tgb, tgbias, tm, 1e-5)
    assert _cos(TT.download(dx_a), x64.grad) > 0.9999
    assert _cos(TT.download(dgb_a), gb64.grad) > 0.9999
    assert _cos(TT.download(db_a), b64.grad) > 0.9999

    for t in (txij, tm, tg, out, dxij, tx, tgb, tgbias, tgy, ya, dx_a, dgb_a, db_a):
        ttnn.deallocate(t)


@pytest.mark.device
def test_device_seq_linear_taped_parity_and_zero_leak():
    dev = _get_device()
    ttnn = TBF.ttnn
    from tt_bio import autograd as ag, tenstorrent as TT

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    for K, C, xdt, wdt in (
        (768, 6144, ttnn.bfloat16, ttnn.bfloat16),
        (3072, 768, ttnn.bfloat16, ttnn.bfloat16),
        (3072, 768, ttnn.bfloat8_b, ttnn.bfloat8_b),
    ):
        torch.manual_seed(3)
        B, N = 4, 256
        x = torch.randn(B, N, K, dtype=torch.bfloat16)
        w = (torch.randn(K, C, dtype=torch.float32) * (1.0 / math.sqrt(K))).to(torch.bfloat16)
        gy = torch.randn(B, N, C, dtype=torch.bfloat16)

        x64 = x.double().detach().requires_grad_(True)
        w64 = w.double().detach().requires_grad_(True)
        y_ref = x64 @ w64
        (y_ref * gy.double()).sum().backward()

        tx_v = _up(x, dev, dtype=xdt)
        tw_v = _up(w, dev, dtype=wdt)
        tgy_v = _up(gy, dev, dtype=ttnn.bfloat16)

        with ag.tape():
            tx = ag.Tensor(tx_v, requires_grad=True)
            tw = ag.Tensor(tw_v, requires_grad=True)
            y = TBF.seq_linear(tx, tw, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
            assert y is not None
            y_h = TT.download(y.value)
            ag.backward([y], [tgy_v])
            dx_h = TT.download(tx.grad)
            dw_h = TT.download(tw.grad)

        bar = 0.998 if xdt == ttnn.bfloat8_b else 0.9999
        assert _cos(y_h, y_ref) > bar
        assert _cos(dx_h, x64.grad) > bar
        assert _cos(dw_h, w64.grad) > bar
        assert not torch.isnan(dx_h).any()
        assert not torch.isnan(dw_h).any()

        # Steady-state 15-iter flat DRAM check on taped fwd+bwd
        ttnn.synchronize_device(dev)
        dram0 = _dram_bytes(dev)
        for _ in range(15):
            with ag.tape():
                tx = ag.Tensor(tx_v, requires_grad=True)
                tw = ag.Tensor(tw_v, requires_grad=True)
                y = TBF.seq_linear(tx, tw, dtype=ttnn.bfloat16, compute_kernel_config=ckc)
                assert y is not None
                ag.backward([y], [tgy_v])
                ttnn.deallocate(y.value)
                ttnn.deallocate(tx.grad)
                ttnn.deallocate(tw.grad)
        ttnn.synchronize_device(dev)
        dram1 = _dram_bytes(dev)
        assert dram1 == dram0, f"DRAM leak ({K}->{C}, {xdt}): {dram1 - dram0} B/bank"

        for t in (tx_v, tw_v, tgy_v):
            ttnn.deallocate(t)
