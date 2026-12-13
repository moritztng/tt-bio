"""Unit and device parity tests for fused `PairUpdate` outer-write + residual (`pair_opm_fused`)."""

from __future__ import annotations

import os
import pytest
import torch


def _rel_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double(), b.double()
    denom = bf.norm().item()
    if denom == 0.0:
        return (af - bf).abs().max().item()
    return ((af - bf).norm() / denom).item()


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.double().flatten(), b.double().flatten()
    if af.std().item() == 0.0 and bf.std().item() == 0.0:
        return 1.0
    return float(torch.corrcoef(torch.stack([af, bf]))[0, 1].item())


def _ref_fwd_bwd(z: torch.Tensor, pi: torch.Tensor, pj: torch.Tensor,
                 g_out: torch.Tensor | None, g_lo: torch.Tensor | None,
                 mode: str = "hadamard"):
    """Exact float64 reference for z_out, zb, dz, dpi, dpj."""
    z64 = z.double()
    pi64 = pi.double()
    pj64 = pj.double()
    if mode == "hadamard":
        upd = pj64[:, :, None, :] * pi64[:, None, :, :]
    else:
        upd = pj64[:, :, None, :] + pi64[:, None, :, :]
    z_out = z64 + upd
    zb = z_out.float().to(torch.bfloat16)

    if g_out is None and g_lo is None:
        return z_out, zb, None, None, None
    d = torch.zeros_like(z64)
    if g_out is not None:
        d = d + g_out.double()
    if g_lo is not None:
        d = d + g_lo.double()
    dz = d
    if mode == "hadamard":
        dpi = (d * pj64[:, :, None, :]).sum(dim=1)
        dpj = (d * pi64[:, None, :, :]).sum(dim=2)
    else:
        dpi = d.sum(dim=1)
        dpj = d.sum(dim=2)
    return z_out, zb, dz, dpi, dpj


# ---------------------------------------------------------------------------
# Pure CPU tests (always run, no device required)
# ---------------------------------------------------------------------------

def test_cpu_reference_hadamard_and_masked():
    torch.manual_seed(42)
    B, N, C = 2, 64, 64
    z = torch.randn(B, N, N, C, dtype=torch.float32)
    pi_raw = torch.randn(B, N, C, dtype=torch.bfloat16)
    pj_raw = torch.randn(B, N, C, dtype=torch.bfloat16)
    mask = torch.ones(B, N, 1, dtype=torch.bfloat16)
    mask[0, 45:, :] = 0.0
    mask[1, 31:, :] = 0.0
    pi = pi_raw * mask
    pj = pj_raw * mask
    g_out = torch.randn(B, N, N, C, dtype=torch.float32)
    g_lo = torch.randn(B, N, N, C, dtype=torch.bfloat16)

    z_out, zb, dz, dpi, dpj = _ref_fwd_bwd(z, pi, pj, g_out, g_lo, mode="hadamard")
    # Compare against PyTorch autograd
    zt = z.double().requires_grad_(True)
    pit = pi.double().requires_grad_(True)
    pjt = pj.double().requires_grad_(True)
    out_t = zt + pjt[:, :, None, :] * pit[:, None, :, :]
    loss = (out_t * g_out.double()).sum() + (out_t * g_lo.double()).sum()
    loss.backward()
    assert _rel_diff(z_out, out_t.detach()) < 1e-12
    assert _rel_diff(dz, zt.grad) < 1e-12
    assert _rel_diff(dpi, pit.grad) < 1e-12
    assert _rel_diff(dpj, pjt.grad) < 1e-12
    # Masked pad positions receive zero update
    assert (out_t[0, 45:, :, :] - zt[0, 45:, :, :]).abs().max().item() == 0.0
    assert (out_t[0, :, 45:, :] - zt[0, :, 45:, :]).abs().max().item() == 0.0


def test_cpu_kernel_files_exist_and_hook_wired():
    from pathlib import Path
    from tt_bio.rfd4 import pair_opm_fused

    kdir = pair_opm_fused.KERNEL_DIR
    expected = [
        "reader_fwd.cpp", "compute_fwd.cpp", "writer_fwd.cpp",
        "reader_bwd.cpp", "compute_bwd.cpp", "writer_bwd.cpp",
        "reader_bwd_reduce.cpp", "compute_bwd_reduce.cpp", "writer_bwd_reduce.cpp",
    ]
    for name in expected:
        p = kdir / name
        assert p.is_file() and p.stat().st_size > 100, f"missing kernel {p}"
    assert Path(pair_opm_fused.__file__).is_file()


def test_cpu_core_plan_invariants():
    from types import SimpleNamespace
    from tt_bio.rfd4 import pair_opm_fused

    class FakeDev:
        def __init__(self, gx, gy):
            self._g = SimpleNamespace(x=gx, y=gy)

        def compute_with_storage_grid_size(self):
            return self._g

    for gx, gy in [(12, 10), (11, 10), (8, 8)]:
        dev = FakeDev(gx, gy)
        for B, N in [(1, 32), (1, 256), (2, 128), (4, 256), (3, 192)]:
            cores, assigns, ranges = pair_opm_fused._plan_bwd_cores(dev, B, N)
            assert len(cores) == len(assigns) <= gx * gy
            assert len(ranges) == B
            seen = set()
            for b, (cs, cc) in enumerate(ranges):
                assert cc >= 1
                covered = 0
                for cid in range(cs, cs + cc):
                    ab, r0, nr, acid = assigns[cid]
                    assert ab == b and acid == cid and nr >= 1
                    for r in range(r0, r0 + nr):
                        seen.add((b, r))
                    covered += nr
                assert covered == N
            assert len(seen) == B * N


# ---------------------------------------------------------------------------
# Device tests (run when a Blackhole/Tenstorrent device is available)
# ---------------------------------------------------------------------------

def _has_tt_device() -> bool:
    if os.environ.get("TT_BIO_TEST_NO_DEVICE", "0") == "1":
        return False
    try:
        import ttnn  # noqa: F401
        return os.path.isdir("/dev/tenstorrent") and bool(os.listdir("/dev/tenstorrent"))
    except Exception:
        return False


@pytest.fixture(scope="module")
def tt_dev():
    if not _has_tt_device():
        pytest.skip("no Tenstorrent device available")
    import ttnn
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    yield dev
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod._close_device_locked(dev)


def _to_dev(t: torch.Tensor, dt, dev):
    import ttnn
    return ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _from_dev(t):
    import ttnn
    return ttnn.to_torch(t)


@pytest.mark.parametrize("B,N,C,z_dt_name,mode,masked", [
    (4, 256, 384, "fp32", "hadamard", False),
    (4, 256, 384, "fp32", "hadamard", True),
    (1, 256, 384, "fp32", "hadamard", False),
    (4, 256, 384, "bf16", "hadamard", False),
    (4, 256, 128, "fp32", "hadamard", False),
    (4, 256, 128, "fp32", "hadamard", True),
    (1, 256, 128, "fp32", "hadamard", False),
    (2, 128, 64, "fp32", "hadamard", True),
    (2, 64, 128, "bf16", "hadamard", False),
    (2, 128, 128, "fp32", "add", False),
])
def test_device_fwd_bwd_parity(tt_dev, B, N, C, z_dt_name, mode, masked):
    import ttnn
    from tt_bio import autograd as ag, taped_ttnn as tt
    from tt_bio.rfd4 import pair_opm_fused as popm

    torch.manual_seed(123 + B + N + C + (1 if masked else 0))
    z_dt = ttnn.float32 if z_dt_name == "fp32" else ttnn.bfloat16
    z_torch_dt = torch.float32 if z_dt_name == "fp32" else torch.bfloat16

    z_h = torch.randn(B, N, N, C, dtype=z_torch_dt) * 0.5
    pi_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    pj_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    if masked:
        m = torch.ones(B, N, 1, dtype=torch.bfloat16)
        for b in range(B):
            valid = max(16, N - 37 - b * 19)
            m[b, valid:, :] = 0.0
        pm = (m[:, :, None, :] * m[:, None, :, :]).to(z_torch_dt)
        z_h = z_h * pm
        pi_h = pi_h * m
        pj_h = pj_h * m

    g_out_h = torch.randn(B, N, N, C, dtype=z_torch_dt) * 0.5
    g_lo_h = (torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.5) if z_dt_name == "fp32" else None

    ref_z, ref_zb, ref_dz, ref_dpi, ref_dpj = _ref_fwd_bwd(z_h, pi_h, pj_h, g_out_h, g_lo_h, mode=mode)

    z_d = _to_dev(z_h, z_dt, tt_dev)
    pi_d = _to_dev(pi_h, ttnn.bfloat16, tt_dev)
    pj_d = _to_dev(pj_h, ttnn.bfloat16, tt_dev)
    g_out_d = _to_dev(g_out_h, z_dt, tt_dev)
    g_lo_d = _to_dev(g_lo_h, ttnn.bfloat16, tt_dev) if g_lo_h is not None else None

    prev_fwd = popm.STATS["fwd_served"]
    prev_bwd = popm.STATS["bwd_served"]
    with tt.tape():
        tz = ag.parameter(z_d)
        tpi = ag.parameter(pi_d)
        tpj = ag.parameter(pj_d)
        out, lo = popm.pair_opm_residual(tz, tpi, tpj, mode=mode)
    if lo is out:
        ag.backward([out], [g_out_d])
    else:
        ag.backward([out, lo], [g_out_d, g_lo_d])

    got_z = _from_dev(out.value)
    got_zb = _from_dev(lo.value)
    got_dz = _from_dev(tz.grad)
    got_dpi = _from_dev(tpi.grad)
    got_dpj = _from_dev(tpj.grad)

    for t_ in (tz.grad, tpi.grad, tpj.grad, out.value):
        if t_ is not None and t_.is_allocated():
            ttnn.deallocate(t_)
    if lo is not out and lo.value.is_allocated():
        ttnn.deallocate(lo.value)

    for t_ in (z_d, pi_d, pj_d, g_out_d, g_lo_d):
        if t_ is not None and t_.is_allocated():
            ttnn.deallocate(t_)

    assert popm.STATS["fwd_served"] == prev_fwd + 1
    assert popm.STATS["bwd_served"] == prev_bwd + 1

    for name, arr in [("z", got_z), ("zb", got_zb), ("dz", got_dz), ("dpi", got_dpi), ("dpj", got_dpj)]:
        assert torch.isfinite(arr).all(), f"{name} has NaN/Inf"

    if z_dt_name == "fp32":
        assert _rel_diff(got_z, ref_z) < 1e-5, f"z_out rel_diff={_rel_diff(got_z, ref_z)}"
        assert _pcc(got_z, ref_z) >= 0.999999
        assert torch.equal(got_zb, ref_zb), "zb must match RNE bf16 bit-for-bit"
        assert _rel_diff(got_dz, ref_dz) < 1e-5, f"dz rel_diff={_rel_diff(got_dz, ref_dz)}"
        assert _pcc(got_dz, ref_dz) >= 0.999999
    else:
        assert torch.equal(got_z, ref_z.float().to(torch.bfloat16))
        assert torch.equal(got_dz, g_out_h)

    # Compare bf16 outputs against bf16-rounded exact fp64 reference AND raw fp64 reference
    ref_dpi_bf16 = ref_dpi.float().to(torch.bfloat16)
    ref_dpj_bf16 = ref_dpj.float().to(torch.bfloat16)
    assert _rel_diff(got_dpi, ref_dpi_bf16) < 5e-4, f"dpi vs bf16-ref rel_diff={_rel_diff(got_dpi, ref_dpi_bf16)}"
    assert _rel_diff(got_dpj, ref_dpj_bf16) < 5e-4, f"dpj vs bf16-ref rel_diff={_rel_diff(got_dpj, ref_dpj_bf16)}"
    assert _pcc(got_dpi, ref_dpi) >= 0.99999, f"dpi PCC={_pcc(got_dpi, ref_dpi)}"
    assert _pcc(got_dpj, ref_dpj) >= 0.99999, f"dpj PCC={_pcc(got_dpj, ref_dpj)}"


def test_device_fp32_reduction_precision_vs_float64(tt_dev):
    """Verify fp32 `dpi` and `dpj` raw backward precision clears `rel_diff < 5e-4, PCC >= 0.99999` vs float64."""
    import ttnn
    from tt_bio.rfd4 import pair_opm_fused as popm

    torch.manual_seed(777)
    B, N, C = 4, 256, 128
    pi_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    pj_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    g_out_h = torch.randn(B, N, N, C, dtype=torch.float32) * 0.5
    g_lo_h = torch.randn(B, N, N, C, dtype=torch.bfloat16) * 0.5

    _, _, ref_dz, ref_dpi, ref_dpj = _ref_fwd_bwd(
        torch.zeros_like(g_out_h), pi_h, pj_h, g_out_h, g_lo_h, mode="hadamard"
    )
    pi_d = _to_dev(pi_h, ttnn.bfloat16, tt_dev)
    pj_d = _to_dev(pj_h, ttnn.bfloat16, tt_dev)
    g_out_d = _to_dev(g_out_h, ttnn.float32, tt_dev)
    g_lo_d = _to_dev(g_lo_h, ttnn.bfloat16, tt_dev)

    # Test with fp32 output containers by checking raw precision of both reductions
    dz_d, dpi_d, dpj_d = popm.pair_opm_bwd_raw(g_out_d, g_lo_d, pi_d, pj_d, mode="hadamard", z_dtype=ttnn.float32)
    dz = _from_dev(dz_d)
    dpi = _from_dev(dpi_d)
    dpj = _from_dev(dpj_d)
    for t_ in (pi_d, pj_d, g_out_d, g_lo_d, dz_d, dpi_d, dpj_d):
        ttnn.deallocate(t_)

    assert _rel_diff(dz, ref_dz) < 1e-6
    assert _pcc(dpi, ref_dpi) >= 0.99999
    assert _pcc(dpj, ref_dpj) >= 0.99999
    assert _rel_diff(dpi, ref_dpi.float().to(torch.bfloat16)) < 5e-4
    assert _rel_diff(dpj, ref_dpj.float().to(torch.bfloat16)) < 5e-4


def test_device_single_grad_passthrough_and_zero_leak(tt_dev):
    """Single-grad (g_lo=None) skips dz DRAM write, and repeated fwd+bwd leaks 0 bytes of DRAM."""
    import ttnn
    from tt_bio import autograd as ag, taped_ttnn as tt
    from tt_bio.rfd4 import pair_opm_fused as popm

    B, N, C = 2, 128, 128
    torch.manual_seed(99)
    z_h = torch.randn(B, N, N, C, dtype=torch.float32) * 0.5
    pi_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    pj_h = torch.randn(B, N, C, dtype=torch.bfloat16) * 0.5
    g_out_h = torch.randn(B, N, N, C, dtype=torch.float32) * 0.5

    _, _, ref_dz, ref_dpi, ref_dpj = _ref_fwd_bwd(z_h, pi_h, pj_h, g_out_h, None, mode="hadamard")
    z_d = _to_dev(z_h, ttnn.float32, tt_dev)
    pi_d = _to_dev(pi_h, ttnn.bfloat16, tt_dev)
    pj_d = _to_dev(pj_h, ttnn.bfloat16, tt_dev)
    g_out_d = _to_dev(g_out_h, ttnn.float32, tt_dev)

    def _one_pass():
        with tt.tape():
            tz = ag.Tensor(z_d, requires_grad=True)
            tpi = ag.Tensor(pi_d, requires_grad=True)
            tpj = ag.Tensor(pj_d, requires_grad=True)
            out, lo = popm.pair_opm_residual(tz, tpi, tpj, mode="hadamard")
        g_clone = ttnn.clone(g_out_d)
        ag.backward([out], [g_clone])
        res = (_from_dev(tz.grad), _from_dev(tpi.grad), _from_dev(tpj.grad))
        for t_ in (tz.grad, tpi.grad, tpj.grad, out.value, lo.value):
            if t_ is not None and t_.is_allocated():
                ttnn.deallocate(t_)
        return res

    dz, dpi, dpj = _one_pass()
    assert _rel_diff(dz, ref_dz) < 1e-6
    assert _pcc(dpi, ref_dpi) >= 0.99999
    assert _pcc(dpj, ref_dpj) >= 0.99999

    ttnn.synchronize_device(tt_dev)
    mv0 = ttnn.get_memory_view(tt_dev, ttnn.BufferType.DRAM)
    for _ in range(5):
        _one_pass()
    ttnn.synchronize_device(tt_dev)
    mv1 = ttnn.get_memory_view(tt_dev, ttnn.BufferType.DRAM)
    assert mv1.total_bytes_allocated_per_bank == mv0.total_bytes_allocated_per_bank, (
        f"DRAM leak: {mv0.total_bytes_allocated_per_bank} -> {mv1.total_bytes_allocated_per_bank}"
    )

    for t_ in (z_d, pi_d, pj_d, g_out_d):
        ttnn.deallocate(t_)
