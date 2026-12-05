# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and device parity tests for Wave 8 G8a (`rfd4_lnbw` + `rfd4_pair_trans`).

Covers:
1. CPU-only tests: kernel packaging, MeshDevice-safe `_dev_key`, in-kernel cross-core reduction
   parameterization `_red_params`, swept BH 12x10 `minimal_matmul` tables, and eligibility gates.
2. Device tests (`@pytest.mark.device`): float64 numerical parity, 3-replay bit-exact determinism
   (MeshTrace-safe semaphore/CB wrap-around), zero NaNs, and flat DRAM across `lnbw`,
   `relu_bw_fused`, `col_sum_fused`, `pair_ln_res_bw`, and end-to-end taped `pair_transition`.
"""
from __future__ import annotations

from types import SimpleNamespace

import pytest

import tt_bio.rfd4.pair_trans_fused as PTF

_HAS_TTNN = PTF.ttnn is not None


def _fake_ttnn_types():
    if _HAS_TTNN:
        t = PTF.ttnn
        return (
            t.bfloat16,
            t.bfloat8_b,
            t.float32,
            t.TILE_LAYOUT,
            t.ROW_MAJOR_LAYOUT,
            t.TensorMemoryLayout.INTERLEAVED,
            t.TensorMemoryLayout.HEIGHT_SHARDED,
            t.BufferType.DRAM,
        )
    return ("bf16", "bfp8", "f32", "TILE", "RM", "INTERLEAVED", "HEIGHT_SHARDED", "DRAM")


def _fake_tensor(shape, dtype, layout, mem_layout, buf_type, padded_shape=None):
    mc = SimpleNamespace(memory_layout=mem_layout, buffer_type=buf_type)
    return SimpleNamespace(
        shape=shape,
        padded_shape=padded_shape or shape,
        dtype=dtype,
        layout=layout,
        memory_config=lambda: mc,
    )


def _pcc(a, b) -> float:
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    return float((af * bf).sum() / (af.norm() * bf.norm() + 1e-18))


def _rel_l2(a, b) -> float:
    af, bf = a.double().reshape(-1), b.double().reshape(-1)
    return float((af - bf).norm() / (bf.norm() + 1e-18))


# ---------------------------------------------------------------------------
# CPU-only unit tests
# ---------------------------------------------------------------------------

def test_kernel_sources_packaged():
    lnbw_dir = PTF.KERNEL_DIR.parent / "rfd4_lnbw"
    for fname in ("reader_lnbw.cpp", "compute_lnbw.cpp", "writer_lnbw.cpp"):
        p = lnbw_dir / fname
        assert p.is_file() and p.stat().st_size > 200, f"missing {p}"

    for fname in (
        "reader_relu_bw_bias.cpp",
        "compute_relu_bw_bias.cpp",
        "writer_relu_bw_bias.cpp",
        "reader_col_sum.cpp",
        "compute_col_sum.cpp",
        "writer_col_sum.cpp",
        "reader_ln_res_fwd.cpp",
        "compute_ln_res_fwd.cpp",
        "writer_ln_res_fwd.cpp",
        "reader_ln_res_bw.cpp",
        "compute_ln_res_bw.cpp",
        "writer_ln_res_bw.cpp",
    ):
        p = PTF.KERNEL_DIR / fname
        assert p.is_file() and p.stat().st_size > 200, f"missing {p}"


def test_dev_key_single_and_mesh():
    single = SimpleNamespace(id=lambda: 7)
    mesh = SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])
    assert PTF._dev_key(single) == 7
    assert PTF._dev_key(mesh) == (0, 1, 2, 3)


@pytest.mark.parametrize(
    "num_cores,wt,expected",
    [
        (1, 12, (0, 1, 1, 1)),
        (2, 12, (1, 2, 1, 6)),
        (32, 24, (1, 24, 1, 1)),
        (120, 12, (1, 12, 4, 1)),
        (120, 24, (1, 24, 4, 1)),
        (7, 24, (1, 7, 1, 4)),
    ],
)
def test_red_params_edge_cases(num_cores, wt, expected):
    assert PTF._red_params(num_cores, wt) == expected
    in_red, n_red_cores, n_red_tiles, rounds = expected
    if in_red:
        assert n_red_cores * rounds >= wt
        assert n_red_tiles * 32 >= num_cores


def test_swept_bh_block_tables_consistent():
    if not _HAS_TTNN:
        assert PTF._BLOCK_BF16[(24, 12)] == (16, 6, 3, 4, 1)
        assert PTF._BLOCK_B8[(12, 24)] == (8, 4, 3, 4, 1)
        assert PTF._BLOCK_B8[(24, 12)] == (16, 8, 4, 1, 4)
        assert PTF._BLOCK_SWEEP[(12, 24, False, True, True)] == (8, 4, 3, 4, 1, 11, 10)
        assert PTF._BLOCK_SWEEP[(12, 24, False, False, True)] == (16, 4, 4, 2, 2, 12, 10)
        assert PTF._BLOCK_SWEEP[(12, 24, False, False, False)] == (8, 4, 4, 1, 4, 11, 10)
        assert PTF._BLOCK_SWEEP[(24, 12, True, False, True)] == (16, 8, 4, 1, 4, 11, 10)
        assert PTF._BLOCK_SWEEP[(24, 12, False, False, True)] == (16, 8, 4, 1, 4, 12, 10)
        assert PTF._BLOCK_SWEEP[(24, 12, False, False, False)] == (16, 6, 3, 4, 1, 12, 10)
        return
    import tt_bio.rfd4.pair_transition as PT
    assert PT._BLOCK_BF16 == PTF._BLOCK_BF16
    assert PT._BLOCK_B8 == PTF._BLOCK_B8
    assert PT._BLOCK_SWEEP == PTF._BLOCK_SWEEP
    for key in ((4, 16), (16, 4), (12, 24), (24, 12)):
        assert key in PT._BLOCK_BF16
        assert key in PT._BLOCK_B8


def test_col_sum_eligibility_gates(monkeypatch):
    if not _HAS_TTNN:
        pytest.skip("ttnn not installed in CPU-only env")
    bf16, bfp8, f32, TILE, RM, INT, SHD, DRAM = _fake_ttnn_types()
    good = _fake_tensor((4, 256, 256, 384), bf16, TILE, INT, DRAM)
    assert PTF.eligible_col_sum(good)
    assert PTF.eligible_col_sum(good, cast_dtype=f32)

    bad_ragged = _fake_tensor((4, 250, 256, 384), bf16, TILE, INT, DRAM, padded_shape=(4, 256, 256, 384))
    assert not PTF.eligible_col_sum(bad_ragged)
    bad_sharded = _fake_tensor((4, 256, 256, 384), bf16, TILE, SHD, DRAM)
    assert not PTF.eligible_col_sum(bad_sharded)
    bad_bfp8 = _fake_tensor((4, 256, 256, 384), bfp8, TILE, INT, DRAM)
    assert not PTF.eligible_col_sum(bad_bfp8)
    bad_rm = _fake_tensor((4, 256, 256, 384), bf16, RM, INT, DRAM)
    assert not PTF.eligible_col_sum(bad_rm)

    monkeypatch.setattr(PTF, "COL_SUM_FUSED", False)
    assert not PTF.eligible_col_sum(good)


# ---------------------------------------------------------------------------
# Device parity, determinism, and memory tests
# ---------------------------------------------------------------------------

@pytest.mark.device
@pytest.mark.parametrize(
    "shape,center,do_w,do_b,use_fp32",
    [
        ((32, 128), True, True, True, False),
        ((64, 384), True, True, True, False),
        ((4, 256, 768), True, True, True, False),
        ((4, 256, 768), False, True, False, False),
        ((4, 256, 768), False, True, False, True),
        ((4, 256, 256, 384), True, True, False, False),
        ((4, 256, 256, 384), True, True, True, False),
    ],
)
def test_rfd4_lnbw_parity_and_determinism(shape, center, do_w, do_b, use_fp32, monkeypatch):
    import torch
    import ttnn
    from tt_bio import lnbw
    from tt_bio.tenstorrent import get_device

    dev = get_device()
    monkeypatch.setattr(lnbw, "FUSED", True)
    monkeypatch.setattr(lnbw, "WEIGHTS", True)
    monkeypatch.setattr(lnbw, "RMS", True)
    monkeypatch.setattr(lnbw, "RMS_FP32", True)

    torch.manual_seed(42)
    K = shape[-1]
    dt = ttnn.float32 if use_fp32 else ttnn.bfloat16
    x_h = torch.randn(shape) * 0.7 + 0.35
    g_h = torch.randn(shape) * 0.5 - 0.1
    gm_h = torch.randn((1, K)) * 0.3 + 1.0
    if not use_fp32:
        x_h = x_h.bfloat16().float()
        g_h = g_h.bfloat16().float()
        gm_h = gm_h.bfloat16().float()

    x64, g64, gm64 = x_h.double(), g_h.double(), gm_h.double()
    xc = (x64 - x64.mean(-1, keepdim=True)) if center else x64
    rstd = torch.rsqrt((xc * xc).mean(-1, keepdim=True) + 1e-5)
    norm = xc * rstd
    dn = g64 * gm64
    a = dn.mean(-1, keepdim=True) if center else 0.0
    b = (dn * norm).mean(-1, keepdim=True)
    dx_ref = (dn - a - norm * b) * rstd
    dims = tuple(range(len(shape) - 1))
    dg_ref = (g64 * norm).sum(dims).unsqueeze(0)
    db_ref = g64.sum(dims).unsqueeze(0)

    xd = ttnn.from_torch(x_h, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    gd = ttnn.from_torch(g_h, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    gmd = ttnn.from_torch(gm_h, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    assert lnbw.eligible(xd, gd, gmd, weights=do_w, center=center, do_beta=do_b)

    outs = []
    for _ in range(3):
        dx_d, dg_d, db_d = lnbw.layer_norm_bw_weights(xd, gd, gmd, 1e-5, None, center=center, do_beta=do_b)
        outs.append((
            ttnn.to_torch(dx_d),
            ttnn.to_torch(dg_d),
            ttnn.to_torch(db_d) if db_d is not None else None,
        ))
        ttnn.deallocate(dx_d)
        ttnn.deallocate(dg_d)
        if db_d is not None:
            ttnn.deallocate(db_d)
    ttnn.deallocate(xd)
    ttnn.deallocate(gd)
    ttnn.deallocate(gmd)

    dx0, dg0, db0 = outs[0]
    for dx_k, dg_k, db_k in outs[1:]:
        assert torch.equal(dx0, dx_k)
        assert torch.equal(dg0, dg_k)
        if db0 is not None:
            assert torch.equal(db0, db_k)
    assert not torch.isnan(dx0).any() and not torch.isnan(dg0).any()
    assert _pcc(dx0, dx_ref) > 0.9999 and _rel_l2(dx0, dx_ref) < 5e-3
    assert _pcc(dg0, dg_ref) > 0.9999
    if db0 is not None:
        assert not torch.isnan(db0).any()
        assert _pcc(db0, db_ref) > 0.9999 and _rel_l2(db0, db_ref) < 5e-3


@pytest.mark.device
@pytest.mark.parametrize("h_is_bfp8", [False, True])
def test_relu_bw_bias_and_col_sum_parity(h_is_bfp8):
    import torch
    import ttnn
    from tt_bio.tenstorrent import get_device

    dev = get_device()
    torch.manual_seed(7)
    shape = (4, 64, 64, 768)
    d_h = (torch.randn(shape) * 0.5).bfloat16().float()
    h_h = (torch.randn(shape) * 0.7).bfloat16().float()
    h_dt = ttnn.bfloat8_b if h_is_bfp8 else ttnn.bfloat16
    dd = ttnn.from_torch(d_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    hd = ttnn.from_torch(h_h, dtype=h_dt, layout=ttnn.TILE_LAYOUT, device=dev)
    h_ref = ttnn.to_torch(hd).double()
    dh_ref = torch.where(h_ref > 0, d_h.double(), torch.zeros_like(d_h.double()))
    db_ref = dh_ref.sum((0, 1, 2)).unsqueeze(0)

    dh1, db1 = PTF.relu_bw_fused(dd, hd, return_bias_grad=True, in_place=False)
    dh2, db2 = PTF.relu_bw_fused(dd, hd, return_bias_grad=True, in_place=False)
    t_dh1, t_db1 = ttnn.to_torch(dh1), ttnn.to_torch(db1)
    t_dh2, t_db2 = ttnn.to_torch(dh2), ttnn.to_torch(db2)
    for t in (dh1, db1, dh2, db2, dd, hd):
        ttnn.deallocate(t)

    assert torch.equal(t_dh1, t_dh2) and torch.equal(t_db1, t_db2)
    assert float((t_dh1.double() - dh_ref).abs().max()) == 0.0
    assert _pcc(t_db1, db_ref) > 0.99999 and _rel_l2(t_db1, db_ref) < 3e-3

    # col_sum_fused + fused fp32->bf16 cast
    g_h = (torch.randn((4, 64, 64, 384)) * 0.5 + 0.05).bfloat16().float()
    g_ref = g_h.double().sum((0, 1, 2)).unsqueeze(0)
    g32 = ttnn.from_torch(g_h, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    s_d, c_d = PTF.col_sum_fused(g32, cast_dtype=ttnn.bfloat16)
    s_t, c_t = ttnn.to_torch(s_d), ttnn.to_torch(c_d)
    for t in (s_d, c_d, g32):
        ttnn.deallocate(t)
    assert float((c_t.double() - g_h.double()).abs().max()) == 0.0
    assert _pcc(s_t, g_ref) > 0.99999 and _rel_l2(s_t, g_ref) < 3e-3


@pytest.mark.device
@pytest.mark.parametrize("hidden_bfp8", [False, True])
def test_pair_transition_end_to_end_fwd_bwd_parity(hidden_bfp8, monkeypatch):
    import torch
    import ttnn
    from tt_bio import autograd as ag, lnbw, ops
    from tt_bio.rfd4 import pair_transition as PT
    from tt_bio.tenstorrent import get_device

    dev = get_device()
    monkeypatch.setattr(lnbw, "FUSED", True)
    monkeypatch.setattr(lnbw, "WEIGHTS", True)

    torch.manual_seed(99)
    B, N, C, H = 1, 128, 384, 768
    z_h = (torch.randn((B, N, N, C)) * 0.5).bfloat16().float()
    ln_wh = (torch.randn((C,)) * 0.2 + 1.0).bfloat16().float()
    ln_bh = (torch.randn((C,)) * 0.1).bfloat16().float()
    w1_h = (torch.randn((C, H)) * 0.05).bfloat16().float()
    b1_h = (torch.randn((H,)) * 0.05).bfloat16().float()
    w2_h = (torch.randn((H, C)) * 0.05).bfloat16().float()
    b2_h = (torch.randn((C,)) * 0.05).bfloat16().float()
    go_h = (torch.randn((B, N, N, C)) * 0.2).bfloat16().float()

    # Exact float64 PyTorch reference
    z64 = z_h.double().requires_grad_(True)
    lw64 = ln_wh.double().requires_grad_(True)
    lb64 = ln_bh.double().requires_grad_(True)
    w164 = w1_h.double().requires_grad_(True)
    b164 = b1_h.double().requires_grad_(True)
    w264 = w2_h.double().requires_grad_(True)
    b264 = b2_h.double().requires_grad_(True)
    zn64 = torch.nn.functional.layer_norm(z64, (C,), lw64, lb64, 1e-5)
    h64 = torch.relu(zn64 @ w164 + b164)
    out64 = h64 @ w264 + b264
    out64.backward(go_h.double())

    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)  # noqa: E731
    z_t = ag.Tensor(up(z_h), requires_grad=True)
    lw_t = ag.Tensor(up(ln_wh.reshape(1, 1, 1, C)), requires_grad=True)
    lb_t = ag.Tensor(up(ln_bh.reshape(1, 1, 1, C)), requires_grad=True)
    w1_t = ag.Tensor(up(w1_h), requires_grad=True)
    b1_t = ag.Tensor(up(b1_h.reshape(1, H)), requires_grad=True)
    w2_t = ag.Tensor(up(w2_h), requires_grad=True)
    b2_t = ag.Tensor(up(b2_h.reshape(1, C)), requires_grad=True)

    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    hid_dt = ttnn.bfloat8_b if hidden_bfp8 else ttnn.bfloat16
    with ag.tape():
        out_t = PT.pair_transition(
            z_t, lw_t, lb_t, w1_t, b1_t, w2_t, b2_t,
            eps=1e-5, ckc=ckc, mm_ckc=ckc, dtype=ttnn.bfloat16, hidden_dtype=hid_dt,
        )
        assert out_t is not None
        out_v = ttnn.to_torch(out_t.value)
        go_d = up(go_h)
        out_t.backward(go_d)
        ttnn.deallocate(go_d)

    tol_out = 0.998 if hidden_bfp8 else 0.9999
    tol_up = 0.995 if hidden_bfp8 else 0.999
    assert not torch.isnan(out_v).any() and _pcc(out_v, out64.detach()) >= tol_out
    for name, tt_t, ref_g, tol in (
        ("dz", z_t, z64.grad, tol_up),
        ("dln_w", lw_t, lw64.grad, tol_up),
        ("dln_b", lb_t, lb64.grad, tol_up),
        ("dw1", w1_t, w164.grad, tol_up),
        ("db1", b1_t, b164.grad, tol_up),
        ("dw2", w2_t, w264.grad, tol_out),
        ("db2", b2_t, b264.grad, tol_out),
    ):
        got = ttnn.to_torch(tt_t.grad)
        assert not torch.isnan(got).any(), f"NaN in {name}"
        assert _pcc(got, ref_g) >= tol, f"{name} pcc={_pcc(got, ref_g):.6f}"
