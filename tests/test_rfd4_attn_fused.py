"""Tests for fused RFD4 PairBiasAttention forward and backward kernels (`tt_bio.rfd4.attn_fused`)."""

from __future__ import annotations

import os
import pytest
import torch

from tt_bio.rfd4 import attn_fused as AF


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = af.norm() * bf.norm()
    if denom == 0:
        return 1.0 if af.norm() == 0 and bf.norm() == 0 else 0.0
    return float((af @ bf) / denom)


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    diff = (a.detach().double() - b.detach().double()).norm()
    ref = b.detach().double().norm()
    return float(diff / ref) if ref > 0 else float(diff)


def _ref_pair_bias_attn(q, k, v, bias, *, n_heads: int, scale: float, g_out):
    """Exact float64 reference matching `(Q @ K^T + bias) * scale` convention."""
    bnhd = q.ndim == 3
    if bnhd:
        B, N, HD = q.shape
        H, D = n_heads, HD // n_heads
        q64 = q.double().view(B, N, H, D).permute(0, 2, 1, 3).detach().requires_grad_(True)
        k64 = k.double().view(B, N, H, D).permute(0, 2, 1, 3).detach().requires_grad_(True)
        v64 = v.double().view(B, N, H, D).permute(0, 2, 1, 3).detach().requires_grad_(True)
        g64 = g_out.double().view(B, N, H, D).permute(0, 2, 1, 3)
    else:
        q64 = q.double().detach().requires_grad_(True)
        k64 = k.double().detach().requires_grad_(True)
        v64 = v.double().detach().requires_grad_(True)
        g64 = g_out.double()
    b64 = bias.double().detach().requires_grad_(True)

    scores = (torch.matmul(q64, k64.transpose(-2, -1)) + b64) * scale
    probs = torch.softmax(scores, dim=-1)
    out = torch.matmul(probs, v64)
    (out * g64).sum().backward()

    if bnhd:
        out_r = out.permute(0, 2, 1, 3).reshape(B, N, HD)
        dq_r = q64.grad.permute(0, 2, 1, 3).reshape(B, N, HD)
        dk_r = k64.grad.permute(0, 2, 1, 3).reshape(B, N, HD)
        dv_r = v64.grad.permute(0, 2, 1, 3).reshape(B, N, HD)
    else:
        out_r, dq_r, dk_r, dv_r = out, q64.grad, k64.grad, v64.grad
    return out_r, dq_r, dk_r, dv_r, b64.grad


def test_cpu_qt_planner_and_l1_budget():
    # B=4, H=12, N=256 (Nt=8), D=64 (Dt=2), 120 BH cores -> Qt=4 gives 96 units (1 round)
    assert AF.choose_fwd_qt(4, 12, 8, 2, 120, 1_340_000, 4096, 2048, 2048) == 4
    # B=1, H=12, Nt=8, 120 cores -> Qt=1 gives 96 units (1 round)
    assert AF.choose_fwd_qt(1, 12, 8, 2, 120, 1_340_000, 4096, 2048, 2048) == 1
    # B=8, H=12, Nt=8, 120 cores -> Qt=8 gives 96 units (1 round)
    assert AF.choose_fwd_qt(8, 12, 8, 2, 120, 1_340_000, 4096, 2048, 2048) == 8
    # Backward L1 footprint fits Blackhole budget at N=256, D=64, fp32
    assert AF._bw_cb_bytes(8, 2, 4096, 4096, 2048) < 1_340_000
    assert AF._blk_for(8) == 4
    assert AF._blk_for(6) == 3
    assert AF._largest_subblock(8, 8) in ((2, 2), (1, 4))


def test_cpu_kernel_files_exist():
    for name in ("reader_fwd.cpp", "compute_fwd.cpp", "writer_fwd.cpp",
                 "reader_bw.cpp", "compute_bw.cpp", "writer_bw.cpp"):
        assert (AF.KERNEL_DIR / name).is_file(), f"missing kernel {name}"


def test_cpu_dev_key_and_ref_layout():
    class _Single:
        def id(self):
            return 3

    class _Mesh:
        def get_device_ids(self):
            return [0, 1, 2, 3]

    assert AF._dev_key(_Single()) == ("dev", 3)
    assert AF._dev_key(_Mesh()) == ("mesh", (0, 1, 2, 3))
    obj = object()
    assert AF._dev_key(obj) == ("id", id(obj))
    assert AF._f32_bits(0.125) == 0x3E000000

    # Verify [B, N, H*D] and [B, H, N, D] reference conventions agree bit-exactly.
    g = torch.Generator().manual_seed(7)
    B, H, N, D = 2, 4, 16, 8
    q = torch.randn(B, N, H * D, generator=g)
    k = torch.randn(B, N, H * D, generator=g)
    v = torch.randn(B, N, H * D, generator=g)
    bias = torch.randn(B, H, N, N, generator=g)
    go = torch.randn(B, N, H * D, generator=g)
    o1, dq1, dk1, dv1, db1 = _ref_pair_bias_attn(q, k, v, bias, n_heads=H, scale=D ** -0.5, g_out=go)
    qh = q.view(B, N, H, D).permute(0, 2, 1, 3)
    kh = k.view(B, N, H, D).permute(0, 2, 1, 3)
    vh = v.view(B, N, H, D).permute(0, 2, 1, 3)
    gh = go.view(B, N, H, D).permute(0, 2, 1, 3)
    o2, dq2, dk2, dv2, db2 = _ref_pair_bias_attn(qh, kh, vh, bias, n_heads=H, scale=D ** -0.5, g_out=gh)
    assert torch.equal(o1, o2.permute(0, 2, 1, 3).reshape(B, N, H * D))
    assert torch.equal(dq1, dq2.permute(0, 2, 1, 3).reshape(B, N, H * D))
    assert torch.equal(dk1, dk2.permute(0, 2, 1, 3).reshape(B, N, H * D))
    assert torch.equal(dv1, dv2.permute(0, 2, 1, 3).reshape(B, N, H * D))
    assert torch.equal(db1, db2)


@pytest.fixture(scope="module")
def tt_device():
    if os.environ.get("TT_BIO_TEST_DEVICE") == "0":
        pytest.skip("TT_BIO_TEST_DEVICE=0")
    if not os.path.exists("/dev/tenstorrent"):
        pytest.skip("no Tenstorrent device")
    try:
        import ttnn
    except ImportError:
        pytest.skip("ttnn not installed")
    from tt_bio import tenstorrent as T
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    prev = getattr(T, "_device", None)
    T._device = dev
    try:
        yield dev
    finally:
        T._device = prev
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@pytest.mark.parametrize("B,masked,bnhd,out_bf16,neg_inf", [
    (4, False, True, True, -1e4),
    (4, True, True, True, -1e4),
    (4, True, True, False, -1e9),
    (1, True, True, True, -1e9),
    (2, False, False, False, -1e4),
])
def test_device_fwd_bw_parity(tt_device, B, masked, bnhd, out_bf16, neg_inf):
    import ttnn
    dev = tt_device
    H, N, D = 12, 256, 64
    scale = D ** -0.5
    g = torch.Generator().manual_seed(42 + B * 7 + int(masked) * 3 + int(bnhd))
    shape_q = (B, N, H * D) if bnhd else (B, H, N, D)
    q_pt = torch.randn(shape_q, generator=g, dtype=torch.float32) * 0.5
    k_pt = torch.randn(shape_q, generator=g, dtype=torch.float32) * 0.5
    v_pt = torch.randn(shape_q, generator=g, dtype=torch.float32) * 0.5
    bias_pt = (torch.randn((B, H, N, N), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    if masked:
        lens = [173, 199, 128, 225][:B]
        mask_val = torch.tensor(neg_inf, dtype=torch.bfloat16)
        for bi, L in enumerate(lens):
            bias_pt[bi, :, :, L:] = mask_val
    g_pt = torch.randn(shape_q, generator=g, dtype=torch.float32) * 0.5
    if out_bf16:
        g_pt = g_pt.to(torch.bfloat16)

    out_ref, dq_ref, dk_ref, dv_ref, db_ref = _ref_pair_bias_attn(
        q_pt, k_pt, v_pt, bias_pt.float(), n_heads=H, scale=scale, g_out=g_pt.float(),
    )

    q_tt = ttnn.from_torch(q_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    k_tt = ttnn.from_torch(k_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    v_tt = ttnn.from_torch(v_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    b_tt = ttnn.from_torch(bias_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    g_tt = ttnn.from_torch(
        g_pt, dtype=ttnn.bfloat16 if out_bf16 else ttnn.float32,
        layout=ttnn.TILE_LAYOUT, device=dev,
    )

    out_tt = AF.pair_bias_attn_fwd(
        q_tt, k_tt, v_tt, b_tt, n_heads=H, scale=scale,
        out_dtype=ttnn.bfloat16 if out_bf16 else ttnn.float32,
    )
    assert out_tt is not None
    dq_tt, dk_tt, dv_tt, db_tt = AF.pair_bias_attn_bw(
        q_tt, k_tt, v_tt, b_tt, g_tt, n_heads=H, scale=scale,
    )
    ttnn.synchronize_device(dev)

    out_got = ttnn.to_torch(out_tt).float()
    dq_got = ttnn.to_torch(dq_tt).float()
    dk_got = ttnn.to_torch(dk_tt).float()
    dv_got = ttnn.to_torch(dv_tt).float()
    db_got = ttnn.to_torch(db_tt).float()

    for t in (q_tt, k_tt, v_tt, b_tt, g_tt, out_tt, dq_tt, dk_tt, dv_tt, db_tt):
        ttnn.deallocate(t)

    for nm, t in (("out", out_got), ("dq", dq_got), ("dk", dk_got), ("dv", dv_got), ("db", db_got)):
        assert torch.isfinite(t).all(), f"NaN/Inf in {nm}"

    # Matches Blackhole FPU fp32-acc / bf16-bias accuracy (stock SDPA is ~2.1e-3..2.5e-3 rel_l2).
    assert _rel_l2(out_got, out_ref) < 3.5e-3, f"out rel_l2={_rel_l2(out_got, out_ref)}"
    assert _pcc(out_got, out_ref) >= 0.99999, f"out pcc={_pcc(out_got, out_ref)}"

    for nm, got, ref in (("dq", dq_got, dq_ref), ("dk", dk_got, dk_ref), ("dv", dv_got, dv_ref)):
        rl = _rel_l2(got, ref)
        pc = _pcc(got, ref)
        assert rl < 5.0e-3, f"{nm} rel_l2={rl}"
        assert pc >= 0.99999, f"{nm} pcc={pc}"

    assert _rel_l2(db_got, db_ref) < 4.5e-3, f"db rel_l2={_rel_l2(db_got, db_ref)}"
    assert _pcc(db_got, db_ref) >= 0.99999, f"db pcc={_pcc(db_got, db_ref)}"


def test_device_all_masked_row_no_nan(tt_device):
    """Verify an all-masked query row (-1e9 across all keys) produces zero NaNs/Infs."""
    import ttnn
    dev = tt_device
    B, H, N, D = 1, 12, 256, 64
    scale = D ** -0.5
    g = torch.Generator().manual_seed(77)
    q_tt = ttnn.from_torch(torch.randn((B, N, H * D), generator=g) * 0.5, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    k_tt = ttnn.from_torch(torch.randn((B, N, H * D), generator=g) * 0.5, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    v_tt = ttnn.from_torch(torch.randn((B, N, H * D), generator=g) * 0.5, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
    b_pt = (torch.randn((B, H, N, N), generator=g) * 0.3).to(torch.bfloat16)
    b_pt[0, :, -1, :] = torch.tensor(-1e9, dtype=torch.bfloat16)
    b_tt = ttnn.from_torch(b_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    g_tt = ttnn.from_torch((torch.randn((B, N, H * D), generator=g) * 0.5).to(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    out_tt = AF.pair_bias_attn_fwd(q_tt, k_tt, v_tt, b_tt, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16)
    dq_tt, dk_tt, dv_tt, db_tt = AF.pair_bias_attn_bw(q_tt, k_tt, v_tt, b_tt, g_tt, n_heads=H, scale=scale)
    ttnn.synchronize_device(dev)
    for t in (out_tt, dq_tt, dk_tt, dv_tt, db_tt):
        assert torch.isfinite(ttnn.to_torch(t).float()).all()
    for t in (q_tt, k_tt, v_tt, b_tt, g_tt, out_tt, dq_tt, dk_tt, dv_tt, db_tt):
        ttnn.deallocate(t)


def test_device_taped_autograd_parity(tt_device):
    """Verify `AF.pair_bias_attn` end-to-end under `ag.tape()` on a masked batch."""
    import ttnn
    from tt_bio import autograd as ag

    dev = tt_device
    B, H, N, D = 4, 12, 256, 64
    scale = D ** -0.5
    g = torch.Generator().manual_seed(123)
    q_pt = torch.randn((B, N, H * D), generator=g, dtype=torch.float32) * 0.4
    k_pt = torch.randn((B, N, H * D), generator=g, dtype=torch.float32) * 0.4
    v_pt = torch.randn((B, N, H * D), generator=g, dtype=torch.float32) * 0.4
    bias_pt = (torch.randn((B, H, N, N), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    for bi, L in enumerate((160, 211, 144, 240)):
        bias_pt[bi, :, :, L:] = torch.tensor(-1e9, dtype=torch.bfloat16)
    g_pt = (torch.randn((B, N, H * D), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)

    out_ref, dq_ref, dk_ref, dv_ref, db_ref = _ref_pair_bias_attn(
        q_pt, k_pt, v_pt, bias_pt.float(), n_heads=H, scale=scale, g_out=g_pt.float(),
    )

    with ag.tape():
        q_t = ag.Tensor(ttnn.from_torch(q_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev), requires_grad=True)
        k_t = ag.Tensor(ttnn.from_torch(k_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev), requires_grad=True)
        v_t = ag.Tensor(ttnn.from_torch(v_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev), requires_grad=True)
        b_t = ag.Tensor(ttnn.from_torch(bias_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev), requires_grad=True)
        seed = ttnn.from_torch(g_pt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        s0 = list(AF.STATS)
        out_t = AF.pair_bias_attn(q_t, k_t, v_t, b_t, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16)
        assert isinstance(out_t, ag.Tensor)
        ag.backward([out_t], [seed])
        ttnn.synchronize_device(dev)

        assert AF.STATS[0] == s0[0] + 1
        assert AF.STATS[2] == s0[2] + 1

        out_got = ttnn.to_torch(out_t.value).float()
        dq_got = ttnn.to_torch(q_t.grad).float()
        dk_got = ttnn.to_torch(k_t.grad).float()
        dv_got = ttnn.to_torch(v_t.grad).float()
        db_got = ttnn.to_torch(b_t.grad).float()

        assert _pcc(out_got, out_ref) >= 0.99999
        for nm, got, ref in (("dq", dq_got, dq_ref), ("dk", dk_got, dk_ref), ("dv", dv_got, dv_ref)):
            assert _rel_l2(got, ref) < 5.0e-3, f"{nm} rel_l2={_rel_l2(got, ref)}"
            assert _pcc(got, ref) >= 0.99999, f"{nm} pcc={_pcc(got, ref)}"
        assert _pcc(db_got, db_ref) >= 0.99999
