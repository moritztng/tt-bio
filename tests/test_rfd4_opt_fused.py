"""Unit + Blackhole device parity/determinism tests for fused RFD4 optimizer kernels."""
from __future__ import annotations

import os
import struct
from pathlib import Path

import pytest
import torch

from tt_bio.rfd4 import opt_fused


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run, no TT device needed)
# ---------------------------------------------------------------------------

def test_kernel_sources_exist_and_packaged():
    expected = {
        "reader_adamw_ema.cpp",
        "compute_adamw_ema.cpp",
        "writer_adamw_ema.cpp",
        "reader_muon_ema.cpp",
        "compute_muon_ema.cpp",
        "writer_muon_ema.cpp",
        "reader_muon_mom.cpp",
        "compute_muon_mom.cpp",
        "writer_muon_mom.cpp",
        "reader_sq_norm.cpp",
        "compute_sq_norm.cpp",
        "writer_sq_norm.cpp",
    }
    found = {p.name for p in opt_fused.KERNEL_DIR.glob("*.cpp")}
    assert expected.issubset(found), f"missing kernel sources: {expected - found}"

    # Verify pyproject.toml recursive kernel glob covers tt_bio/kernels/rfd4_opt_fused/*.cpp.
    pyproject = (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert "kernels/**/*.cpp" in pyproject


def test_f32_bits_and_tile_dims():
    assert opt_fused._f32_bits(1.0) == 0x3F800000
    assert opt_fused._f32_bits(0.0) == 0x00000000
    assert opt_fused._f32_bits(-0.5) == struct.unpack("<I", struct.pack("<f", -0.5))[0]

    assert opt_fused._tile_dims((1024,)) == (1, 1, 32, 1, 32)
    assert opt_fused._tile_dims((50, 70)) == (1, 2, 3, 18, 6)
    assert opt_fused._tile_dims((14, 1024, 1024)) == (14, 32, 32, 32, 32)
    assert opt_fused._tile_dims((2, 3, 64, 96)) == (6, 2, 3, 32, 32)


@pytest.mark.parametrize(
    "k_out,tiles_per_out",
    [
        (1, 1),
        (1, 17),
        (1, 1000),
        (14, 1024),
        (28, 32),
        (130, 4),
        (200, 3),
        (64, 1),
    ],
)
def test_plan_sq_norm_cores_exact_partition(k_out, tiles_per_out):
    gx, gy = 13, 10
    used, peers, assigns = opt_fused._plan_sq_norm_cores(gx, gy, k_out, tiles_per_out)
    assert 1 <= used <= gx * gy
    assert len(assigns) == used

    covered = []
    out_slices = set()
    for cx, cy, ng, first_tile, tpg, first_out, peer_idx, lx, ly in assigns:
        assert 0 <= cx < gx and 0 <= cy < gy
        assert ng >= 1 and tpg >= 1
        for g in range(ng):
            s = first_out + g
            out_slices.add(s)
            t0 = first_tile + g * tpg
            covered.extend(range(t0, t0 + tpg))
        if peers == 1:
            assert peer_idx == 0 and (lx, ly) == (cx, cy)
        else:
            assert ng == 1 and 0 <= peer_idx < peers

    assert out_slices == set(range(k_out))
    assert sorted(covered) == list(range(k_out * tiles_per_out))


def test_adamw_ema_ref_matches_torch_adamw_10_steps():
    torch.manual_seed(0)
    p0 = torch.randn(64, 128, dtype=torch.float64)
    p_torch = torch.nn.Parameter(p0.clone())
    lr, beta1, beta2, eps, wd, ema_decay = 3e-4, 0.9, 0.999, 1e-8, 0.01, 0.99
    opt = torch.optim.AdamW([p_torch], lr=lr, betas=(beta1, beta2), eps=eps, weight_decay=wd)

    p = p0.clone()
    m = torch.zeros_like(p)
    v = torch.zeros_like(p)
    ema = p0.clone()

    for step in range(1, 11):
        g = torch.randn_like(p0) * 0.5
        p_torch.grad = g.clone()
        opt.step()
        p, m, v, ema = opt_fused.adamw_ema_ref(
            p, g, m, v, ema,
            lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, ema_decay=ema_decay,
            step=step, dtype=torch.float64,
        )
    # torch.optim.AdamW applies p *= (1 - lr*wd) then p -= lr * ratio (identical up to 1e-16 in f64)
    assert (p - p_torch.detach()).abs().max().item() < 1e-12
    assert torch.isfinite(ema).all()


def test_muon_ref_matches_device_optim_formula():
    torch.manual_seed(1)
    p = torch.randn(32, 64, dtype=torch.float64)
    g = torch.randn(32, 64, dtype=torch.float64)
    m = torch.randn(32, 64, dtype=torch.float64)
    ema = torch.randn(32, 64, dtype=torch.float64)

    m_new, u_out = opt_fused.muon_momentum_ref(g, m, momentum=0.95, nesterov=True, grad_scale=0.7)
    g_eff = g * 0.7
    m_exp = m + 0.05 * (g_eff - m)
    u_exp = m_exp - 0.05 * (m_exp - g_eff)
    assert torch.allclose(m_new, m_exp, atol=1e-14, rtol=0)
    assert torch.allclose(u_out, u_exp, atol=1e-14, rtol=0)

    p_new, ema_new = opt_fused.muon_ema_ref(p, u_out, ema, lr=1e-3, wd=0.1, ema_decay=0.999, lr_ratio=1.6)
    p_exp = p * (1.0 - 1e-4) - (1.6e-3) * u_out
    ema_exp = ema + 0.001 * (p_exp - ema)
    assert torch.allclose(p_new, p_exp, atol=1e-14, rtol=0)
    assert torch.allclose(ema_new, ema_exp, atol=1e-14, rtol=0)


# ---------------------------------------------------------------------------
# Blackhole device tests (skipped automatically on CPU-only hosts unless enabled)
# ---------------------------------------------------------------------------

def _tt_device_available() -> bool:
    if os.environ.get("TT_BIO_RUN_DEVICE_TESTS", "0") != "1":
        return False
    try:
        import ttnn  # noqa: F401
        return True
    except Exception:
        return False


@pytest.fixture(scope="module")
def bh_device():
    if not _tt_device_available():
        pytest.skip("set TT_BIO_RUN_DEVICE_TESTS=1 on a TT host to run device tests")
    import ttnn

    opt_fused.clear_cache()
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    yield dev
    opt_fused.clear_cache()
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod._close_device_locked(dev)


def _to_dev(arr: torch.Tensor, dev, dtype=None):
    import ttnn

    dt = ttnn.float32 if dtype is None else dtype
    t_dt = torch.float32 if dt == ttnn.float32 else torch.bfloat16
    return ttnn.from_torch(
        arr.to(t_dt).contiguous(),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _from_dev(t) -> torch.Tensor:
    import ttnn

    return ttnn.to_torch(t).to(torch.float32)


@pytest.mark.parametrize("shape", [(4, 128, 256), (3, 50, 70), (1, 1, 384)])
@pytest.mark.parametrize("wd", [0.0, 0.01])
@pytest.mark.parametrize("use_scalars", [False, True])
def test_device_adamw_ema_10_step_parity_and_determinism(bh_device, shape, wd, use_scalars):
    import ttnn

    torch.manual_seed(42)
    p0 = torch.randn(shape, dtype=torch.float32) * 0.5
    m0 = torch.randn(shape, dtype=torch.float32) * 0.05
    v0 = torch.rand(shape, dtype=torch.float32) * 0.05 + 1e-4
    e0 = p0.clone() + torch.randn(shape, dtype=torch.float32) * 0.01
    grads = [torch.randn(shape, dtype=torch.float32) * 0.3 for _ in range(10)]

    beta1, beta2, eps, ema_decay = 0.9, 0.999, 1e-8, 0.99

    def _run_once():
        p_d = _to_dev(p0, bh_device)
        m_d = _to_dev(m0, bh_device)
        v_d = _to_dev(v0, bh_device)
        e_d = _to_dev(e0, bh_device)
        bf_d = _to_dev(torch.zeros_like(p0), bh_device, dtype=ttnn.bfloat16)

        for step_idx, g_h in enumerate(grads, start=1):
            lr = 1e-3 * (0.95 ** (step_idx - 1))
            grad_scale = 0.75 if (step_idx % 2 == 0) else 1.0
            bc1 = 1.0 - (beta1 ** step_idx)
            bc2 = 1.0 - (beta2 ** step_idx)
            g_d = _to_dev(g_h, bh_device)
            sc_d = None
            if use_scalars:
                sc_vec = torch.tensor(
                    [0.0, 0.0, grad_scale, 1.0 / bc1, 1.0 / bc2, lr],
                    dtype=torch.float32,
                ).reshape(-1, 1, 1)
                sc_d = _to_dev(sc_vec, bh_device)

            opt_fused.adamw_ema_fused(
                p_d, g_d, m_d, v_d, e_d,
                lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, ema_decay=ema_decay,
                grad_scale=grad_scale, step=step_idx, bf16_shadow=bf_d,
                scalars=sc_d, scalar_indices=(2, 3, 4, 5) if use_scalars else None,
            )
            ttnn.deallocate(g_d)
            if sc_d is not None:
                ttnn.deallocate(sc_d)

        ttnn.synchronize_device(bh_device)
        out = (_from_dev(p_d), _from_dev(m_d), _from_dev(v_d), _from_dev(e_d), ttnn.to_torch(bf_d))
        for t in (p_d, m_d, v_d, e_d, bf_d):
            ttnn.deallocate(t)
        return out

    # Reference in float64
    p_r, m_r, v_r, e_r = p0.double(), m0.double(), v0.double(), e0.double()
    for step_idx, g_h in enumerate(grads, start=1):
        lr = 1e-3 * (0.95 ** (step_idx - 1))
        grad_scale = 0.75 if (step_idx % 2 == 0) else 1.0
        p_r, m_r, v_r, e_r = opt_fused.adamw_ema_ref(
            p_r, g_h.double(), m_r, v_r, e_r,
            lr=lr, beta1=beta1, beta2=beta2, eps=eps, wd=wd, ema_decay=ema_decay,
            grad_scale=grad_scale, step=step_idx, dtype=torch.float64,
        )

    r1 = _run_once()
    r2 = _run_once()

    for a, b in zip(r1, r2):
        assert torch.equal(a, b), "adamw_ema_fused must be bit-exact deterministic across runs"

    p_got, m_got, v_got, e_got, bf_got = r1
    for name, got, ref in (("p", p_got, p_r), ("m", m_got, m_r), ("v", v_got, v_r), ("ema", e_got, e_r)):
        assert torch.isfinite(got).all(), f"NaN/Inf in {name}"
        err = (got.double() - ref).abs().max().item()
        assert err < 1e-6, f"{name} max_abs={err:.3e} >= 1e-6 (shape={shape}, wd={wd}, sc={use_scalars})"

    # Bit-exact RNE bf16 shadow vs torch bfloat16 cast of updated fp32 master
    assert torch.equal(bf_got, p_got.to(torch.bfloat16)), "bf16_shadow must match RNE cast of p_new"


@pytest.mark.parametrize("shape", [(4, 128, 256), (3, 50, 70)])
@pytest.mark.parametrize("use_scalars", [False, True])
def test_device_muon_mom_and_ema_10_step_parity(bh_device, shape, use_scalars):
    import ttnn

    torch.manual_seed(7)
    p0 = torch.randn(shape, dtype=torch.float32) * 0.5
    m0 = torch.randn(shape, dtype=torch.float32) * 0.05
    e0 = p0.clone() + torch.randn(shape, dtype=torch.float32) * 0.01
    grads = [torch.randn(shape, dtype=torch.float32) * 0.3 for _ in range(10)]
    updates = [torch.randn(shape, dtype=torch.float32) * 0.2 for _ in range(10)]

    momentum, wd, ema_decay, lr_ratio = 0.95, 0.1, 0.99, 1.6

    def _run_once():
        p_d = _to_dev(p0, bh_device)
        m_d = _to_dev(m0, bh_device)
        e_d = _to_dev(e0, bh_device)
        bf_d = _to_dev(torch.zeros_like(p0), bh_device, dtype=ttnn.bfloat16)
        u_last = None
        for step_idx, (g_h, u_h) in enumerate(zip(grads, updates), start=1):
            lr = 1e-3 * (0.95 ** (step_idx - 1))
            grad_scale = 0.8 if (step_idx % 2 == 0) else 1.0
            g_d = _to_dev(g_h, bh_device)
            u_in_d = _to_dev(u_h, bh_device)
            sc_d = None
            if use_scalars:
                sc_vec = torch.tensor(
                    [grad_scale, 1.0 - lr * wd, -lr * lr_ratio],
                    dtype=torch.float32,
                ).reshape(-1, 1, 1)
                sc_d = _to_dev(sc_vec, bh_device)

            u_out_d = opt_fused.muon_momentum_fused(
                g_d, m_d, momentum=momentum, nesterov=True, grad_scale=grad_scale,
                scalars=sc_d, clip_idx=0,
            )
            opt_fused.muon_ema_fused(
                p_d, u_in_d, e_d, lr=lr, wd=wd, ema_decay=ema_decay, lr_ratio=lr_ratio,
                bf16_shadow=bf_d, scalars=sc_d, scalar_indices=(1, 2) if use_scalars else None,
            )
            if u_last is not None:
                ttnn.deallocate(u_last)
            u_last = u_out_d
            ttnn.deallocate(g_d)
            ttnn.deallocate(u_in_d)
            if sc_d is not None:
                ttnn.deallocate(sc_d)

        ttnn.synchronize_device(bh_device)
        out = (_from_dev(p_d), _from_dev(m_d), _from_dev(u_last), _from_dev(e_d), ttnn.to_torch(bf_d))
        for t in (p_d, m_d, u_last, e_d, bf_d):
            ttnn.deallocate(t)
        return out

    p_r, m_r, e_r = p0.double(), m0.double(), e0.double()
    u_r = None
    for step_idx, (g_h, u_h) in enumerate(zip(grads, updates), start=1):
        lr = 1e-3 * (0.95 ** (step_idx - 1))
        grad_scale = 0.8 if (step_idx % 2 == 0) else 1.0
        m_r, u_r = opt_fused.muon_momentum_ref(
            g_h.double(), m_r, momentum=momentum, nesterov=True, grad_scale=grad_scale, dtype=torch.float64,
        )
        p_r, e_r = opt_fused.muon_ema_ref(
            p_r, u_h.double(), e_r, lr=lr, wd=wd, ema_decay=ema_decay, lr_ratio=lr_ratio, dtype=torch.float64,
        )

    r1 = _run_once()
    r2 = _run_once()
    for a, b in zip(r1, r2):
        assert torch.equal(a, b), "muon fused kernels must be bit-exact deterministic"

    p_got, m_got, u_got, e_got, bf_got = r1
    for name, got, ref in (("p", p_got, p_r), ("m", m_got, m_r), ("u", u_got, u_r), ("ema", e_got, e_r)):
        assert torch.isfinite(got).all(), f"NaN/Inf in {name}"
        err = (got.double() - ref).abs().max().item()
        assert err < 1e-6, f"{name} max_abs={err:.3e} >= 1e-6"
    assert torch.equal(bf_got, p_got.to(torch.bfloat16))


@pytest.mark.parametrize(
    "shape,per_slice",
    [
        ((14, 256, 256), False),
        ((14, 256, 256), True),
        ((5, 50, 70), False),
        ((5, 50, 70), True),
        ((1, 1, 384), True),
        ((160, 32, 32), True),
    ],
)
def test_device_sq_norm_fused_exact_and_tail_masked(bh_device, shape, per_slice):
    import ttnn

    torch.manual_seed(99)
    g_h = torch.randn(shape, dtype=torch.float32) * 1.5
    g_d = _to_dev(g_h, bh_device)

    out1_d = opt_fused.sq_norm_fused(g_d, per_slice=per_slice)
    out2_d = opt_fused.sq_norm_fused(g_d, per_slice=per_slice)
    ttnn.synchronize_device(bh_device)

    got1 = _from_dev(out1_d)
    got2 = _from_dev(out2_d)
    ttnn.deallocate(g_d)
    ttnn.deallocate(out1_d)
    ttnn.deallocate(out2_d)

    assert torch.equal(got1, got2), "sq_norm_fused must be bit-exact deterministic"
    ref = opt_fused.sq_norm_ref(g_h, per_slice=per_slice)
    assert tuple(got1.shape) == tuple(ref.shape)
    rel = ((got1.double() - ref).abs() / ref.clamp(min=1e-12)).max().item()
    assert rel < 1e-6, f"sq_norm_fused rel_err={rel:.3e} >= 1e-6 (shape={shape}, per_slice={per_slice})"


@pytest.mark.parametrize("per_slice", [False, True])
def test_device_sq_norm_dirty_padded_tail(bh_device, per_slice):
    import ttnn

    torch.manual_seed(11)
    g_h = torch.randn(5, 50, 70, dtype=torch.float32)
    g_d = _to_dev(g_h, bh_device)
    g_dirty = ttnn.add(g_d, 100.0)  # pollutes padded tile tails with 100.0
    out_d = opt_fused.sq_norm_fused(g_dirty, per_slice=per_slice)
    ttnn.synchronize_device(bh_device)
    got = _from_dev(out_d)
    ttnn.deallocate(out_d)
    ttnn.deallocate(g_dirty)
    ttnn.deallocate(g_d)

    ref = opt_fused.sq_norm_ref(g_h + 100.0, per_slice=per_slice)
    rel = ((got.double() - ref).abs() / ref.clamp(min=1e-12)).max().item()
    assert rel < 1e-6, f"dirty tail leaked into sq_norm: rel={rel:.3e}"


@pytest.mark.parametrize("has_ema", [False, True])
@pytest.mark.parametrize("has_bf16", [False, True])
def test_device_optional_ema_bf16_and_nesterov_false(bh_device, has_ema, has_bf16):
    import ttnn

    torch.manual_seed(19)
    p0 = torch.randn(2, 64, 64, dtype=torch.float32) * 0.5
    g0 = torch.randn(2, 64, 64, dtype=torch.float32) * 0.2
    m0 = torch.randn(2, 64, 64, dtype=torch.float32) * 0.1
    v0 = torch.rand(2, 64, 64, dtype=torch.float32) * 0.1 + 1e-4
    e0 = p0.clone() + 0.05

    p_d, g_d, m_d, v_d = _to_dev(p0, bh_device), _to_dev(g0, bh_device), _to_dev(m0, bh_device), _to_dev(v0, bh_device)
    e_d = _to_dev(e0, bh_device) if has_ema else None
    bf_d = _to_dev(torch.zeros_like(p0), bh_device, dtype=ttnn.bfloat16) if has_bf16 else None
    opt_fused.adamw_ema_fused(p_d, g_d, m_d, v_d, e_d, lr=1e-3, wd=0.01, step=3, bf16_shadow=bf_d)
    ttnn.synchronize_device(bh_device)
    pr, _, _, er = opt_fused.adamw_ema_ref(p0, g0, m0, v0, e0 if has_ema else None, lr=1e-3, wd=0.01, step=3)
    assert (_from_dev(p_d).double() - pr).abs().max().item() < 1e-6
    if has_ema:
        assert (_from_dev(e_d).double() - er).abs().max().item() < 1e-6
    if has_bf16:
        assert torch.equal(ttnn.to_torch(bf_d), _from_dev(p_d).to(torch.bfloat16))
    for t in (p_d, g_d, m_d, v_d, e_d, bf_d):
        if t is not None:
            ttnn.deallocate(t)

    p_d, u_d = _to_dev(p0, bh_device), _to_dev(g0, bh_device)
    e_d = _to_dev(e0, bh_device) if has_ema else None
    bf_d = _to_dev(torch.zeros_like(p0), bh_device, dtype=ttnn.bfloat16) if has_bf16 else None
    opt_fused.muon_ema_fused(p_d, u_d, e_d, lr=1e-3, wd=0.1, bf16_shadow=bf_d)
    ttnn.synchronize_device(bh_device)
    pr, er = opt_fused.muon_ema_ref(p0, g0, e0 if has_ema else None, lr=1e-3, wd=0.1)
    assert (_from_dev(p_d).double() - pr).abs().max().item() < 1e-6
    if has_ema:
        assert (_from_dev(e_d).double() - er).abs().max().item() < 1e-6
    if has_bf16:
        assert torch.equal(ttnn.to_torch(bf_d), _from_dev(p_d).to(torch.bfloat16))
    for t in (p_d, u_d, e_d, bf_d):
        if t is not None:
            ttnn.deallocate(t)

    g_d, m_d = _to_dev(g0, bh_device), _to_dev(m0, bh_device)
    u_d = opt_fused.muon_momentum_fused(g_d, m_d, momentum=0.95, nesterov=False, grad_scale=0.5)
    ttnn.synchronize_device(bh_device)
    mr, ur = opt_fused.muon_momentum_ref(g0, m0, momentum=0.95, nesterov=False, grad_scale=0.5)
    assert (_from_dev(m_d).double() - mr).abs().max().item() < 1e-6
    assert (_from_dev(u_d).double() - ur).abs().max().item() < 1e-6
    for t in (g_d, m_d, u_d):
        ttnn.deallocate(t)


def test_device_zero_dram_leak_50_iters(bh_device):
    import ttnn

    shape = (4, 512, 512)
    p_d = _to_dev(torch.randn(shape, dtype=torch.float32) * 0.5, bh_device)
    g_d = _to_dev(torch.randn(shape, dtype=torch.float32) * 0.2, bh_device)
    m_d = _to_dev(torch.randn(shape, dtype=torch.float32) * 0.1, bh_device)
    v_d = _to_dev(torch.rand(shape, dtype=torch.float32) * 0.1 + 1e-4, bh_device)
    e_d = _to_dev(torch.randn(shape, dtype=torch.float32) * 0.5, bh_device)
    bf_d = _to_dev(torch.zeros(shape, dtype=torch.bfloat16), bh_device, dtype=ttnn.bfloat16)
    sq_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, 1]), ttnn.float32, ttnn.TILE_LAYOUT, bh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    opt_fused.adamw_ema_fused(p_d, g_d, m_d, v_d, e_d, lr=1e-3, wd=0.01, step=1, bf16_shadow=bf_d)
    opt_fused.muon_ema_fused(p_d, g_d, e_d, lr=1e-3, wd=0.1, bf16_shadow=bf_d)
    opt_fused.muon_momentum_fused(g_d, m_d, u_out=v_d, momentum=0.95, nesterov=True, grad_scale=0.8)
    opt_fused.sq_norm_fused(g_d, per_slice=False, out=sq_out)
    ttnn.synchronize_device(bh_device)

    probe0 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, bh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    addr0 = probe0.buffer_address()
    ttnn.deallocate(probe0)

    for _ in range(50):
        opt_fused.adamw_ema_fused(p_d, g_d, m_d, v_d, e_d, lr=1e-3, wd=0.01, step=2, bf16_shadow=bf_d)
        opt_fused.muon_ema_fused(p_d, g_d, e_d, lr=1e-3, wd=0.1, bf16_shadow=bf_d)
        opt_fused.muon_momentum_fused(g_d, m_d, u_out=v_d, momentum=0.95, nesterov=True, grad_scale=0.8)
        opt_fused.sq_norm_fused(g_d, per_slice=False, out=sq_out)
    ttnn.synchronize_device(bh_device)

    probe1 = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 32, 32]), ttnn.float32, ttnn.TILE_LAYOUT, bh_device, ttnn.DRAM_MEMORY_CONFIG
    )
    addr1 = probe1.buffer_address()
    ttnn.deallocate(probe1)
    for t in (p_d, g_d, m_d, v_d, e_d, bf_d, sq_out):
        ttnn.deallocate(t)
    assert addr0 == addr1, f"DRAM leak detected: {addr0} -> {addr1}"

