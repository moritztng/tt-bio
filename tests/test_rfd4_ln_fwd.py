# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Unit and Blackhole device tests for `tt_bio.rfd4.ln_fwd_fused`."""
from __future__ import annotations

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:  # pragma: no cover - bare CPU test envs without torch
    torch = None

from tt_bio.rfd4 import ln_fwd_fused as LNF


def _pcc(a, b) -> float:
    a = a.reshape(-1).double()
    b = b.reshape(-1).double()
    a = a - a.mean()
    b = b - b.mean()
    denom = float(a.norm() * b.norm())
    if denom == 0.0:
        return 1.0 if float((a - b).abs().max()) == 0.0 else 0.0
    return float((a * b).sum() / denom)


def _ref_ln(
    x,
    w,
    b,
    eps: float = 1e-5,
    *,
    rms: bool = False,
    res_in=None,
):
    z = x.double() if res_in is None else (x.double() + res_in.double())
    if rms:
        mean = None
        var = (z * z).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = z * rstd
    else:
        mean = z.mean(dim=-1, keepdim=True)
        xc = z - mean
        var = (xc * xc).mean(dim=-1, keepdim=True)
        rstd = torch.rsqrt(var + eps)
        y = xc * rstd
    if w is not None:
        y = y * w.double()
    if b is not None:
        y = y + b.double()
    return y, z, rstd, mean


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run, no TT device required)
# ---------------------------------------------------------------------------


def test_kernel_sources_present():
    for name in ("reader_ln_fwd.cpp", "compute_ln_fwd.cpp", "writer_ln_fwd.cpp"):
        p = LNF.KERNEL_DIR / name
        assert p.is_file(), f"missing kernel source: {p}"
        assert p.stat().st_size > 500


def test_no_top_level_autograd_import():
    code = (
        "import sys; import tt_bio.rfd4.ln_fwd_fused; "
        "assert 'tt_bio.rfd4.autograd' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert res.returncode == 0, res.stderr


def test_ln_scalers_exact_power_of_two_and_non_pow2():
    import struct

    for K in (32, 64, 128, 256, 384, 512, 768, 1024):
        scaler, mean_fix, eps_bits = LNF._ln_scalers(K, 1e-5)
        inv_bf16 = scaler & 0xFFFF
        assert (scaler >> 16) == inv_bf16
        inv_f32 = struct.unpack("<f", struct.pack("<I", inv_bf16 << 16))[0]
        if K & (K - 1) == 0:
            assert mean_fix == 0
            assert inv_f32 == pytest.approx(1.0 / K, rel=0, abs=0)
        else:
            fix_f32 = struct.unpack("<f", struct.pack("<I", mean_fix))[0]
            assert inv_f32 * fix_f32 == pytest.approx(1.0 / K, rel=1e-6)
        eps_f32 = struct.unpack("<f", struct.pack("<I", eps_bits))[0]
        assert eps_f32 == pytest.approx(1e-5, rel=1e-6)


def test_dev_key_single_and_mesh_device():
    single = SimpleNamespace(id=lambda: 7)
    mesh = SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])
    other = object()
    assert LNF._dev_key(single) == 7
    assert LNF._dev_key(mesh) == (0, 1, 2, 3)
    assert LNF._dev_key(other) == id(other)
    assert hash(LNF._dev_key(mesh)) is not None


def test_row_major_split_coverage_and_balance():
    if LNF.ttnn is None:
        pytest.skip("ttnn not installed")
    gs = SimpleNamespace(x=12, y=10)
    for units in (1, 7, 12, 13, 32, 119, 120, 121, 512, 8192):
        nc, crs, cores = LNF._row_major_split(gs, units)
        assert nc == min(units, 120)
        assert len(cores) == nc
        assert sum(c[3] for c in cores) == units
        assert crs.num_cores() == nc
        # Verify contiguous non-overlapping [first, first+nrows) and balance <= 1
        cur = 0
        counts = []
        for idx, (cx, cy, first, nrows, cidx) in enumerate(cores):
            assert cidx == idx
            assert (cx, cy) == (idx % 12, idx // 12)
            assert first == cur
            cur += nrows
            counts.append(nrows)
        assert cur == units
        assert max(counts) - min(counts) <= 1


def test_eligible_ln_fwd_gates():
    if LNF.ttnn is None:
        pytest.skip("ttnn not installed")
    ttnn = LNF.ttnn
    mc_inter = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED)
    mc_sharded = SimpleNamespace(memory_layout=ttnn.TensorMemoryLayout.HEIGHT_SHARDED)

    def fake_t(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, mc=mc_inter, padded=None):
        return SimpleNamespace(
            shape=shape,
            padded_shape=shape if padded is None else padded,
            dtype=dtype,
            layout=layout,
            memory_config=lambda: mc,
        )

    LNF.reset_stats()
    assert LNF.eligible_ln_fwd(fake_t((4, 256, 256, 384)))
    assert LNF.eligible_ln_fwd(
        fake_t((1, 200, 200, 256), padded=(1, 200, 224, 256)),
        weight=fake_t((1, 1, 1, 256)),
        bias=fake_t((1, 1, 1, 256)),
        out_dtype=ttnn.bfloat8_b,
        res_in=fake_t((1, 200, 200, 256), padded=(1, 200, 224, 256)),
        out_rstd=True,
        out_mean=True,
    )
    # Reject non-tile-aligned K, row-major, sharded, mismatched weight, oversized K
    assert not LNF.eligible_ln_fwd(fake_t((4, 64, 48), padded=(4, 64, 64)))
    assert not LNF.eligible_ln_fwd(fake_t((4, 64, 384), layout=ttnn.ROW_MAJOR_LAYOUT))
    assert not LNF.eligible_ln_fwd(fake_t((4, 64, 384), mc=mc_sharded))
    assert not LNF.eligible_ln_fwd(fake_t((4, 64, 384)), weight=fake_t((1, 1, 1, 256)))
    assert not LNF.eligible_ln_fwd(fake_t((4, 64, 384)), res_in=fake_t((4, 64, 256)))
    assert not LNF.eligible_ln_fwd(fake_t((1, 32, 32768), dtype=ttnn.float32))
    assert LNF.STATS["declined:shape"] >= 1
    assert LNF.STATS["declined:x"] >= 2
    assert LNF.STATS["declined:weight"] >= 1
    assert LNF.STATS["declined:res_in"] >= 1
    assert LNF.STATS["declined:l1"] >= 1


# ---------------------------------------------------------------------------
# Device tests (opt-in via TT_BIO_TEST_DEVICE=1)
# ---------------------------------------------------------------------------

_RUN_DEVICE = os.environ.get("TT_BIO_TEST_DEVICE", "0") == "1"


@pytest.fixture(scope="module")
def device():
    if not _RUN_DEVICE:
        pytest.skip("set TT_BIO_TEST_DEVICE=1 to run Blackhole/Wormhole device tests")
    ttnn = LNF.ttnn
    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    dev.enable_program_cache()
    yield dev
    LNF.clear_cache()
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod._close_device_locked(dev)


def _to_dev(t, dtype, dev):
    return LNF.ttnn.from_torch(
        t,
        dtype=dtype,
        layout=LNF.ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=LNF.ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize(
    "shape,dtype_name,rms,with_w,with_b,out_dtype_name",
    [
        # Core RFD4 shapes (bf16 -> bf16 & bf16 -> bfp8)
        ((4, 256, 256, 384), "bf16", False, True, True, "bf16"),
        ((4, 256, 256, 384), "bf16", False, True, True, "bfp8"),
        ((4, 256, 256, 384), "bf16", True, True, False, "bf16"),
        ((4, 256, 256, 384), "bf16", True, True, False, "bfp8"),
        ((1, 256, 256, 384), "bf16", False, True, True, "bf16"),
        ((4, 256, 256, 256), "bf16", False, True, True, "bf16"),
        ((4, 256, 256, 256), "bf16", True, True, False, "bfp8"),
        ((4, 256, 768), "bf16", False, True, True, "bf16"),
        ((4, 256, 768), "bf16", True, True, False, "bf16"),
        # fp32 precision paths
        ((1, 128, 128, 384), "fp32", False, True, True, "fp32"),
        ((1, 128, 128, 384), "fp32", True, True, False, "fp32"),
        ((4, 256, 768), "fp32", False, True, True, "fp32"),
        # Optional parameter permutations (no weight / no bias / bias-only)
        ((2, 64, 64, 384), "bf16", False, False, False, "bf16"),
        ((2, 64, 64, 384), "bf16", False, True, False, "bf16"),
        ((2, 64, 64, 384), "bf16", False, False, True, "bf16"),
        ((2, 64, 64, 384), "bf16", True, False, False, "bf16"),
        # Ragged rows (non-multiple-of-32 sequence dim)
        ((1, 200, 200, 256), "bf16", False, True, True, "bf16"),
        ((1, 200, 200, 256), "bf16", True, True, False, "bf16"),
    ],
)
def test_device_parity_and_edge_rows(device, shape, dtype_name, rms, with_w, with_b, out_dtype_name):
    ttnn = LNF.ttnn
    dt_map = {"bf16": ttnn.bfloat16, "fp32": ttnn.float32, "bfp8": ttnn.bfloat8_b}
    torch_dt = torch.float32 if dtype_name == "fp32" else torch.bfloat16
    in_dt = dt_map[dtype_name]
    out_dt = dt_map[out_dtype_name]

    torch.manual_seed(42)
    K = shape[-1]
    xp = (torch.randn(shape, dtype=torch_dt) * 2.0 + 0.5).contiguous()
    # Inject adversarial rows: exact zero row + large +50 offset row
    flat = xp.reshape(-1, K)
    flat[0] = 0.0
    flat[1] = torch.randn(K, dtype=torch_dt) + 50.0
    wp = (torch.randn(K, dtype=torch_dt) * 0.5 + 1.0).reshape(1, 1, 1, K) if with_w else None
    bp = (torch.randn(K, dtype=torch_dt) * 0.3).reshape(1, 1, 1, K) if with_b else None

    y_ref, _, rstd_ref, mean_ref = _ref_ln(xp, wp, bp, eps=1e-5, rms=rms)

    xt = _to_dev(xp, in_dt, device)
    wt = _to_dev(wp, in_dt, device) if wp is not None else None
    bt = _to_dev(bp, in_dt, device) if bp is not None else None

    LNF.reset_stats()
    res = LNF.ln_fwd_fused(
        xt,
        weight=wt,
        bias=bt,
        eps=1e-5,
        out_dtype=out_dt,
        rms=rms,
        out_rstd=True,
        out_mean=not rms,
    )
    if rms:
        yt, rstd_t = res
        mean_t = None
    else:
        yt, rstd_t, mean_t = res

    assert LNF.STATS["rms_fwd_served" if rms else "ln_fwd_served"] == 1
    yo = ttnn.to_torch(yt)
    rstd_o = ttnn.to_torch(rstd_t)
    mean_o = ttnn.to_torch(mean_t) if mean_t is not None else None

    assert not torch.isnan(yo).any(), "NaN in output"
    assert not torch.isinf(yo).any(), "Inf in output"
    assert not torch.isnan(rstd_o).any(), "NaN in rstd"

    min_pcc = 0.9999 if out_dtype_name == "bfp8" else (0.999999 if dtype_name == "fp32" else 0.99999)
    assert _pcc(yo, y_ref) >= min_pcc, f"y_pcc={_pcc(yo, y_ref):.7f} < {min_pcc}"
    assert _pcc(rstd_o, rstd_ref) >= 0.99999, f"rstd_pcc={_pcc(rstd_o, rstd_ref):.7f}"
    rstd_rel = float(((rstd_o.double() - rstd_ref).abs() / rstd_ref.clamp(min=1e-6)).max())
    assert rstd_rel <= (1.5e-3 if dtype_name == "fp32" else 5e-3), f"rstd_max_rel={rstd_rel:.6f}"
    if mean_o is not None:
        assert _pcc(mean_o, mean_ref) >= 0.99999, f"mean_pcc={_pcc(mean_o, mean_ref):.7f}"

    for t in (xt, wt, bt, yt, rstd_t, mean_t):
        if t is not None:
            ttnn.deallocate(t)


@pytest.mark.parametrize("dtype_name,rms,ret_res", [
    ("bf16", False, True),
    ("bf16", False, False),
    ("bf16", True, True),
    ("fp32", False, True),
])
def test_device_fused_residual_add(device, dtype_name, rms, ret_res):
    ttnn = LNF.ttnn
    in_dt = ttnn.float32 if dtype_name == "fp32" else ttnn.bfloat16
    torch_dt = torch.float32 if dtype_name == "fp32" else torch.bfloat16

    torch.manual_seed(7)
    shape = (2, 64, 64, 384)
    K = shape[-1]
    xp = torch.randn(shape, dtype=torch_dt) * 1.5
    rp = torch.randn(shape, dtype=torch_dt) * 1.5 + 0.25
    wp = (torch.randn(K, dtype=torch_dt) * 0.5 + 1.0).reshape(1, 1, 1, K)
    bp = (torch.randn(K, dtype=torch_dt) * 0.2).reshape(1, 1, 1, K) if not rms else None

    y_ref, z_ref, rstd_ref, _ = _ref_ln(xp, wp, bp, eps=1e-5, rms=rms, res_in=rp)

    xt = _to_dev(xp, in_dt, device)
    rt = _to_dev(rp, in_dt, device)
    wt = _to_dev(wp, in_dt, device)
    bt = _to_dev(bp, in_dt, device) if bp is not None else None

    out = LNF.ln_fwd_fused(
        xt, weight=wt, bias=bt, eps=1e-5, rms=rms,
        res_in=rt, return_residual=ret_res, out_rstd=True,
    )
    if ret_res:
        yt, zt, rstd_t = out
        zo = ttnn.to_torch(zt)
        assert _pcc(zo, z_ref) >= (0.999999 if dtype_name == "fp32" else 0.99999)
    else:
        yt, rstd_t = out
        zt = None
    yo = ttnn.to_torch(yt)
    rstd_o = ttnn.to_torch(rstd_t)
    assert not torch.isnan(yo).any()
    min_pcc = 0.999999 if dtype_name == "fp32" else 0.99999
    assert _pcc(yo, y_ref) >= min_pcc, f"y_pcc={_pcc(yo, y_ref):.7f}"
    rstd_rel = float(((rstd_o.double() - rstd_ref).abs() / rstd_ref.clamp(min=1e-6)).max())
    assert rstd_rel <= (1.5e-3 if dtype_name == "fp32" else 5e-3), f"rstd_max_rel={rstd_rel:.6f}"
    assert _pcc(rstd_o, rstd_ref) >= (0.999999 if dtype_name == "fp32" else 0.9998)

    for t in (xt, rt, wt, bt, yt, zt, rstd_t):
        if t is not None:
            ttnn.deallocate(t)


def test_device_zero_dram_leak_steady_state(device):
    ttnn = LNF.ttnn
    shape = (2, 128, 128, 384)
    K = shape[-1]
    xt = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    rt = ttnn.zeros(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    wt = ttnn.ones((1, 1, 1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)
    bt = ttnn.zeros((1, 1, 1, K), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    def _dram_used():
        st = ttnn.get_memory_view(device, ttnn.BufferType.DRAM)
        return int(st.total_bytes_allocated_per_bank)

    # Warmup 2 iterations to populate caches
    for _ in range(2):
        y, z, rstd, mean = LNF.ln_fwd_fused(
            xt, wt, bt, res_in=rt, return_residual=True, out_rstd=True, out_mean=True,
        )
        for t in (y, z, rstd, mean):
            ttnn.deallocate(t)
    ttnn.synchronize_device(device)
    base = _dram_used()

    for _ in range(15):
        y, z, rstd, mean = LNF.ln_fwd_fused(
            xt, wt, bt, res_in=rt, return_residual=True, out_rstd=True, out_mean=True,
        )
        for t in (y, z, rstd, mean):
            ttnn.deallocate(t)
    ttnn.synchronize_device(device)
    after = _dram_used()
    assert after == base, f"DRAM leak: {after - base} B/bank over 15 iterations"

    for t in (xt, rt, wt, bt):
        ttnn.deallocate(t)


def test_device_exact_fp32_rel_l2_vs_fp64(device):
    """Verify bf16 LN, RMS, and RES+LN clear stock ttnn precision (`rel_l2 <= 1.9e-3` vs fp64)."""
    ttnn = LNF.ttnn
    torch.manual_seed(123)
    shape = (4, 256, 256, 384)
    K = shape[-1]
    xp = (torch.randn(shape, dtype=torch.bfloat16) * 2.0 + 0.5).contiguous()
    rp = (torch.randn(shape, dtype=torch.bfloat16) * 1.5 - 0.25).contiguous()
    wp = (torch.randn(K, dtype=torch.bfloat16) * 0.5 + 1.0).reshape(1, 1, 1, K)
    bp = (torch.randn(K, dtype=torch.bfloat16) * 0.3).reshape(1, 1, 1, K)

    def _rel_l2(a, b) -> float:
        a, b = a.double(), b.double()
        return float((a - b).norm() / b.norm().clamp(min=1e-12))

    y_ln_ref, _, _, _ = _ref_ln(xp, wp, bp, eps=1e-5, rms=False)
    y_rms_ref, _, _, _ = _ref_ln(xp, wp, None, eps=1e-5, rms=True)
    y_resln_ref, _, _, _ = _ref_ln(xp, wp, bp, eps=1e-5, rms=False, res_in=rp)

    xt = _to_dev(xp, ttnn.bfloat16, device)
    rt = _to_dev(rp, ttnn.bfloat16, device)
    wt = _to_dev(wp, ttnn.bfloat16, device)
    bt = _to_dev(bp, ttnn.bfloat16, device)

    yln_t = LNF.ln_fwd_fused(xt, weight=wt, bias=bt, eps=1e-5, out_dtype=ttnn.bfloat16, rms=False)
    yrms_t = LNF.ln_fwd_fused(xt, weight=wt, eps=1e-5, out_dtype=ttnn.bfloat16, rms=True)
    yres_t, zres_t = LNF.ln_fwd_fused(
        xt, weight=wt, bias=bt, eps=1e-5, out_dtype=ttnn.bfloat16, rms=False, res_in=rt, return_residual=True
    )

    rel_ln = _rel_l2(ttnn.to_torch(yln_t), y_ln_ref)
    rel_rms = _rel_l2(ttnn.to_torch(yrms_t), y_rms_ref)
    rel_res = _rel_l2(ttnn.to_torch(yres_t), y_resln_ref)

    for t in (xt, rt, wt, bt, yln_t, yrms_t, yres_t, zres_t):
        ttnn.deallocate(t)

    assert rel_ln <= 1.9e-3, f"LN bf16 rel_l2={rel_ln:.6e} > 1.9e-3"
    assert rel_rms <= 1.9e-3, f"RMS bf16 rel_l2={rel_rms:.6e} > 1.9e-3"
    assert rel_res <= 1.9e-3, f"RES+LN bf16 rel_l2={rel_res:.6e} > 1.9e-3"

