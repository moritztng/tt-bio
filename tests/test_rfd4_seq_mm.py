# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU & Blackhole device tests for `tt_bio.rfd4.seq_mm` (M=1024 / M=256 sequence linears)."""
from __future__ import annotations

import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import pytest

from tt_bio.rfd4 import seq_mm

DEVICE_TESTS = os.environ.get("TT_BIO_TEST_DEVICE") == "1"
requires_device = pytest.mark.skipif(
    not DEVICE_TESTS, reason="Set TT_BIO_TEST_DEVICE=1 to run Tenstorrent device tests"
)

ALL_M1024_SHAPES = (
    (1024, 256, 768),
    (1024, 256, 1536),
    (1024, 768, 768),
    (1024, 768, 1536),
    (1024, 768, 2048),
    (1024, 768, 2304),
    (1024, 768, 4096),
    (1024, 2048, 768),
)

ALL_M256_SHAPES = (
    (256, 256, 768),
    (256, 768, 768),
    (256, 768, 4096),
    (256, 2048, 768),
)

# Real RFD4 14-layer TrunkBlock (A=4 => 56 block passes/step) call counts:
#   (M, C_in, C_out, total_calls, biased_calls, is_mlp_act)
TRUNK_STEP_CALLS = (
    (1024, 256, 768, 336, 224, False),   # AdaLN gamma/beta + AdaScale
    (1024, 768, 768, 284, 280, False),   # PairBiasAttn q/k/v/g/out + s_proj
    (1024, 768, 4096, 56, 0, True),      # Packed SwiGLU fc_xg
    (1024, 2048, 768, 56, 0, True),      # SwiGLU fc2 (bfp8 act in mlp_act)
)


# ---------------------------------------------------------------------------
# CPU-only tests (no Tenstorrent device required)
# ---------------------------------------------------------------------------

def test_zero_top_level_autograd_import():
    """Importing `tt_bio.rfd4.seq_mm` must never pull in `tt_bio.autograd` at import time."""
    code = (
        "import sys; import tt_bio.rfd4.seq_mm as m; "
        "assert 'tt_bio.autograd' not in sys.modules, 'autograd imported eagerly'; "
        "assert hasattr(m, 'seq_mm_fwd') and hasattr(m, 'seq_mm_dx') and hasattr(m, 'seq_mm_dw')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stderr: {proc.stderr}\nstdout: {proc.stdout}"


def test_kernel_sources_packaged():
    """Verify all C++ seq_dw kernel sources exist and match pyproject.toml package-data globs."""
    expected = ("reader_seq_dw.cpp", "writer_seq_dw.cpp", "compute_seq_dw.cpp")
    for fname in expected:
        p = seq_mm.KERNEL_DIR / fname
        assert p.is_file(), f"missing kernel source: {p}"
        assert p.stat().st_size > 500
    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    txt = pyproject.read_text(encoding="utf-8")
    assert "kernels/**/*.cpp" in txt


def test_eligible_shape_boundaries(monkeypatch):
    for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES:
        assert seq_mm.eligible_shape(m, c1, c2, op="fwd")
        assert seq_mm.eligible_shape(m, c2, c1, op="dx")
        assert seq_mm.eligible_shape(m, c1, c2, op="dw")

    # Reject non-tile-aligned dimensions
    assert not seq_mm.eligible_shape(1000, 768, 768, op="fwd")
    assert not seq_mm.eligible_shape(1024, 770, 768, op="fwd")
    assert not seq_mm.eligible_shape(1024, 768, 770, op="fwd")

    # Reject out-of-range M (pair shapes M=262144 belong to pair_mm, tiny M<256 skipped)
    assert not seq_mm.eligible_shape(128, 768, 768, op="fwd")
    assert not seq_mm.eligible_shape(262144, 256, 256, op="fwd")

    # Reject tiny grids (< 8x8)
    assert not seq_mm.eligible_shape(1024, 768, 768, op="fwd", grid=(4, 4))

    # Reject unknown op
    assert not seq_mm.eligible_shape(1024, 768, 768, op="unknown")

    # Master switch off disables eligibility
    monkeypatch.setattr(seq_mm, "SEQ_MM_ENABLED", False)
    assert not seq_mm.eligible_shape(1024, 768, 768, op="fwd")


def test_dev_key_single_and_mesh():
    class FakeDevice:
        def __init__(self, did: int):
            self._id = did

        def id(self) -> int:
            return self._id

    class FakeMeshDevice:
        def __init__(self, ids):
            self._ids = ids

        def get_device_ids(self):
            return list(self._ids)

    k_single_0 = seq_mm._dev_key(FakeDevice(0))
    k_single_1 = seq_mm._dev_key(FakeDevice(1))
    k_mesh_01 = seq_mm._dev_key(FakeMeshDevice([0, 1]))
    k_mesh_01_b = seq_mm._dev_key(FakeMeshDevice([0, 1]))

    assert k_single_0 != k_single_1
    assert k_mesh_01 == k_mesh_01_b
    assert k_mesh_01 != k_single_0
    assert hash(k_single_0) is not None and hash(k_mesh_01) is not None


def test_dw_param_picker_l1_budget():
    extra = ((1024, 768, 3072), (1024, 768, 6144), (1024, 3072, 768), (256, 768, 6144), (256, 3072, 768))
    for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES + extra:
        kt, mt, nt = m // 32, c1 // 32, c2 // 32
        for x_tb in (2048, 1088):
            for has_db in (False, True):
                params = seq_mm._pick_seq_dw_params(mt, kt, nt, 12, 10, x_tb, 2048, has_db)
                assert params is not None, f"no seq_dw params for {(m, c1, c2, x_tb, has_db)}"
                sw, gx, gy, kb, pm_max, pn_max = params
                assert 1 <= gx <= 12 and 1 <= gy <= 10
                assert kt % kb == 0
                dbuf = 2 if (kt // kb) > 1 else 1
                l1 = (
                    dbuf * pm_max * kb * x_tb
                    + dbuf * pn_max * kb * 2048
                    + pm_max * kb * 2048
                    + pm_max * pn_max * 4096
                    + ((2048 + pn_max * 4096) if has_db else 0)
                )
                assert l1 <= seq_mm._L1_LIMIT, f"L1 {l1} > {seq_mm._L1_LIMIT} for {(m, c1, c2)}"

        # Synthesized 2D fp32 transpose_a dW must never exceed L1 budget (regression test for 3072->768 OOM)
        spec = seq_mm._synthesize_2d_spec(mt, kt, nt, 12, 10, fp32_out=True, transpose_a=True)
        if spec is not None:
            _, gx, gy, pm, pn, bw, _, _ = spec
            assert (3 * pm * bw + 2 * pn * bw) * 2048 + 2 * pm * pn * 4096 <= 1_150_000


def test_stats_reset_and_cache_clear():
    seq_mm.reset_stats()
    seq_mm.SEQ_MM_STATS["fwd_2d"] += 3
    assert seq_mm.STATS["fwd_2d"] == 3
    seq_mm.reset_stats()
    assert sum(seq_mm.SEQ_MM_STATS.values()) == 0
    seq_mm._PC_CACHE[("dummy",)] = 1
    seq_mm.clear_cache()
    assert len(seq_mm._PC_CACHE) == 0 and len(seq_mm._PD_CACHE) == 0


# ---------------------------------------------------------------------------
# Device helpers & fixtures (run with TT_BIO_TEST_DEVICE=1 on BH chip 0)
# ---------------------------------------------------------------------------

def _pcc(a, b) -> float:
    import torch

    af = a.double().flatten()
    bf = b.double().flatten()
    va = af - af.mean()
    vb = bf - bf.mean()
    denom = float(va.norm() * vb.norm())
    if denom == 0.0:
        return 1.0 if float((af - bf).abs().max()) < 1e-4 else 0.0
    return float((va * vb).sum() / denom)


def _dram_used_per_bank(dev) -> int:
    import ttnn

    st = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return int(st.total_bytes_allocated_per_bank)


@pytest.fixture(scope="module")
def bh_device():
    import torch
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
    # Warm Blackhole AICLK to 1350 MHz before any measurements
    wa = ttnn.from_torch(
        torch.randn(1024, 1024, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    wb = ttnn.from_torch(
        torch.randn(1024, 1024, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
    )
    for _ in range(60):
        wc = ttnn.matmul(wa, wb)
        ttnn.deallocate(wc)
    ttnn.synchronize_device(dev)
    ttnn.deallocate(wa)
    ttnn.deallocate(wb)
    try:
        yield dev
    finally:
        seq_mm.clear_cache()
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


@requires_device
def test_device_fwd_parity_hifi4_and_fast(bh_device):
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cc_h2 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    seq_mm.reset_stats()

    for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES:
        torch.manual_seed(100 + c1 + c2)
        b_dim = m // 256
        xt = torch.randn(b_dim, 256, c1, dtype=torch.bfloat16) * 0.5
        wt = torch.randn(c1, c2, dtype=torch.bfloat16) * 0.5
        bt = torch.randn(1, c2, dtype=torch.bfloat16) * 0.25

        ref_nb = xt.double() @ wt.double()
        ref_b = ref_nb + bt.double()

        x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        b = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        # Pure bf16 HiFi4: no bias + with bias
        y_nb = seq_mm.seq_mm_fwd(x, w, compute_kernel_config=cc_h4)
        y_b = seq_mm.seq_mm_fwd(x, w, bias=b, compute_kernel_config=cc_h4)
        ttnn.synchronize_device(dev)

        yn_t = ttnn.to_torch(y_nb)
        yb_t = ttnn.to_torch(y_b)
        assert tuple(yn_t.shape) == (b_dim, 256, c2)
        assert tuple(yb_t.shape) == (b_dim, 256, c2)
        assert int(torch.isnan(yn_t).sum()) == 0 and int(torch.isnan(yb_t).sum()) == 0
        assert _pcc(yn_t, ref_nb) >= 0.99999, f"fwd h4 nb {(m, c1, c2)} PCC={_pcc(yn_t, ref_nb)}"
        assert _pcc(yb_t, ref_b) >= 0.99999, f"fwd h4 b {(m, c1, c2)} PCC={_pcc(yb_t, ref_b)}"

        ttnn.deallocate(y_nb)
        ttnn.deallocate(y_b)

        # Opt-in bfp8w / bfp8xw HiFi2 on M=1024 real shapes
        if m == 1024 and (c1, c2) in ((256, 768), (768, 768), (768, 4096), (2048, 768)):
            w8 = ttnn.from_torch(wt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            x8 = ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            y_w8 = seq_mm.seq_mm_fwd(x, w8, bias=b, compute_kernel_config=cc_h2)
            y_xw8 = seq_mm.seq_mm_fwd(x8, w8, bias=b, compute_kernel_config=cc_h2)
            ttnn.synchronize_device(dev)
            yw8_t = ttnn.to_torch(y_w8)
            yxw8_t = ttnn.to_torch(y_xw8)
            assert int(torch.isnan(yw8_t).sum()) == 0 and int(torch.isnan(yxw8_t).sum()) == 0
            assert _pcc(yw8_t, ref_b) >= 0.9995, f"fwd bfp8w {(m, c1, c2)} PCC={_pcc(yw8_t, ref_b)}"
            assert _pcc(yxw8_t, ref_b) >= 0.9990, f"fwd bfp8xw {(m, c1, c2)} PCC={_pcc(yxw8_t, ref_b)}"
            ttnn.deallocate(w8)
            ttnn.deallocate(x8)
            ttnn.deallocate(y_w8)
            ttnn.deallocate(y_xw8)

        ttnn.deallocate(x)
        ttnn.deallocate(w)
        ttnn.deallocate(b)

    assert seq_mm.SEQ_MM_STATS["fwd_fallback"] == 0


@requires_device
def test_device_dx_parity_hifi4_and_fast(bh_device):
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cc_h2 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    seq_mm.reset_stats()

    for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES:
        torch.manual_seed(200 + c1 + c2)
        b_dim = m // 256
        gt = torch.randn(b_dim, 256, c2, dtype=torch.bfloat16) * 0.5
        wt = torch.randn(c1, c2, dtype=torch.bfloat16) * 0.5
        ref_dx = gt.double() @ wt.double().T

        g = ttnn.from_torch(gt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        w = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        dx = seq_mm.seq_mm_dx(g, w, compute_kernel_config=cc_h4)
        ttnn.synchronize_device(dev)
        dx_t = ttnn.to_torch(dx)
        assert tuple(dx_t.shape) == (b_dim, 256, c1)
        assert int(torch.isnan(dx_t).sum()) == 0
        assert _pcc(dx_t, ref_dx) >= 0.99999, f"dx h4 {(m, c1, c2)} PCC={_pcc(dx_t, ref_dx)}"
        ttnn.deallocate(dx)

        if m == 1024 and (c1, c2) in ((256, 768), (768, 768), (768, 4096), (2048, 768)):
            w8 = ttnn.from_torch(wt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
            dx2 = seq_mm.seq_mm_dx(g, w8, compute_kernel_config=cc_h2)
            ttnn.synchronize_device(dev)
            dx2_t = ttnn.to_torch(dx2)
            assert int(torch.isnan(dx2_t).sum()) == 0
            assert _pcc(dx2_t, ref_dx) >= 0.9995, f"dx bfp8w {(m, c1, c2)} PCC={_pcc(dx2_t, ref_dx)}"
            ttnn.deallocate(w8)
            ttnn.deallocate(dx2)

        ttnn.deallocate(g)
        ttnn.deallocate(w)

    assert seq_mm.SEQ_MM_STATS["dx_fallback"] == 0


@requires_device
def test_device_dw_and_fused_db_parity(bh_device):
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cc_h2 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    seq_mm.reset_stats()

    for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES:
        torch.manual_seed(300 + c1 + c2)
        b_dim = m // 256
        xt = torch.randn(b_dim, 256, c1, dtype=torch.bfloat16) * 0.5
        gt = torch.randn(b_dim, 256, c2, dtype=torch.bfloat16) * 0.5
        ref_dw = xt.reshape(m, c1).double().T @ gt.reshape(m, c2).double()
        ref_db = gt.reshape(m, c2).double().sum(dim=0)

        x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        g = ttnn.from_torch(gt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

        # Auto dW only + C++ fused dW+db with (1, c2) AND (c2,) bias_shape
        dw_auto = seq_mm.seq_mm_dw(x, g, compute_kernel_config=cc_h4, return_db=False)
        dw_cpp, db_2d = seq_mm.seq_mm_dw(
            x, g, compute_kernel_config=cc_h4, return_db=True, bias_shape=(1, c2), backend="cpp"
        )
        dw_cpp2, db_1d = seq_mm.seq_mm_dw(
            x, g, compute_kernel_config=cc_h4, return_db=True, bias_shape=(c2,), backend="cpp"
        )
        ttnn.synchronize_device(dev)

        assert dw_auto.dtype == ttnn.float32 and dw_cpp.dtype == ttnn.float32
        assert db_2d.dtype == ttnn.float32 and db_1d.dtype == ttnn.float32

        dw_a_t = ttnn.to_torch(dw_auto)
        dw_c_t = ttnn.to_torch(dw_cpp)
        db2_t = ttnn.to_torch(db_2d)
        db1_t = ttnn.to_torch(db_1d)
        assert tuple(db2_t.shape) == (1, c2)
        assert tuple(db1_t.shape) == (c2,)
        assert int(torch.isnan(dw_a_t).sum()) == 0
        assert int(torch.isnan(dw_c_t).sum()) == 0
        assert int(torch.isnan(db2_t).sum()) == 0
        assert int(torch.isnan(db1_t).sum()) == 0

        assert _pcc(dw_a_t, ref_dw) >= 0.99999, f"dw auto h4 {(m, c1, c2)} PCC={_pcc(dw_a_t, ref_dw)}"
        assert _pcc(dw_c_t, ref_dw) >= 0.99999, f"dw cpp h4 {(m, c1, c2)} PCC={_pcc(dw_c_t, ref_dw)}"
        assert _pcc(db2_t.squeeze(0), ref_db) >= 0.999999
        assert _pcc(db1_t, ref_db) >= 0.999999

        ttnn.deallocate(dw_auto)
        ttnn.deallocate(dw_cpp)
        ttnn.deallocate(db_2d)
        ttnn.deallocate(dw_cpp2)
        ttnn.deallocate(db_1d)

        # Mixed bfp8_b x + bf16 g (native lossless transpose in C++ seq_dw, zero typecast)
        x8 = ttnn.from_torch(xt, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
        dw_m, db_m = seq_mm.seq_mm_dw(x8, g, compute_kernel_config=cc_h2, return_db=True)
        ttnn.synchronize_device(dev)
        dw_m_t = ttnn.to_torch(dw_m)
        db_m_t = ttnn.to_torch(db_m)
        assert int(torch.isnan(dw_m_t).sum()) == 0 and int(torch.isnan(db_m_t).sum()) == 0
        assert _pcc(dw_m_t, ref_dw) >= 0.9999, f"dw bfp8x {(m, c1, c2)} PCC={_pcc(dw_m_t, ref_dw)}"
        assert _pcc(db_m_t.squeeze(0), ref_db) >= 0.999999
        ttnn.deallocate(x8)
        ttnn.deallocate(dw_m)
        ttnn.deallocate(db_m)

        ttnn.deallocate(x)
        ttnn.deallocate(g)

    assert seq_mm.SEQ_MM_STATS["dw_fallback"] == 0


@requires_device
def test_device_ragged_and_zero_rows(bh_device):
    """Verify exact behavior on zero-padded/ragged sequence rows and all-zero inputs."""
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    torch.manual_seed(999)
    # Ragged mask: rows 0..172 active per batch element, rows 173..255 zeroed
    xt = torch.randn(4, 256, 768, dtype=torch.bfloat16) * 0.5
    gt = torch.randn(4, 256, 768, dtype=torch.bfloat16) * 0.5
    wt = torch.randn(768, 768, dtype=torch.bfloat16) * 0.5
    bt = torch.randn(1, 768, dtype=torch.bfloat16) * 0.25
    xt[:, 173:, :] = 0.0
    gt[:, 173:, :] = 0.0

    x = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    g = ttnn.from_torch(gt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    y = seq_mm.seq_mm_fwd(x, w, bias=b, compute_kernel_config=cc_h4)
    dx = seq_mm.seq_mm_dx(g, w, compute_kernel_config=cc_h4)
    dw, db = seq_mm.seq_mm_dw(x, g, compute_kernel_config=cc_h4, return_db=True)
    ttnn.synchronize_device(dev)

    y_t, dx_t, dw_t, db_t = ttnn.to_torch(y), ttnn.to_torch(dx), ttnn.to_torch(dw), ttnn.to_torch(db)
    assert _pcc(y_t, xt.double() @ wt.double() + bt.double()) >= 0.99999
    assert _pcc(dx_t, gt.double() @ wt.double().T) >= 0.99999
    assert float(dx_t[:, 173:, :].abs().max()) == 0.0
    assert _pcc(dw_t, xt.reshape(1024, 768).double().T @ gt.reshape(1024, 768).double()) >= 0.99999
    assert _pcc(db_t.squeeze(0), gt.reshape(1024, 768).double().sum(dim=0)) >= 0.999999

    for t in (x, g, w, b, y, dx, dw, db):
        ttnn.deallocate(t)

    # All-zero inputs must yield exact zero with 0 NaNs
    xz = ttnn.from_torch(torch.zeros(4, 256, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    gz = ttnn.from_torch(torch.zeros(4, 256, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    dwz, dbz = seq_mm.seq_mm_dw(xz, gz, compute_kernel_config=cc_h4, return_db=True)
    ttnn.synchronize_device(dev)
    assert float(ttnn.to_torch(dwz).abs().max()) == 0.0
    assert float(ttnn.to_torch(dbz).abs().max()) == 0.0
    for t in (xz, gz, dwz, dbz):
        ttnn.deallocate(t)


@requires_device
def test_device_dram_leak_steady_state(bh_device):
    """Assert 0 B/bank steady-state DRAM leak across 15 iterations of fwd, dX, and dW+db."""
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cc_h2 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )

    x = ttnn.from_torch(torch.randn(4, 256, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    x8 = ttnn.from_torch(torch.randn(4, 256, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    w = ttnn.from_torch(torch.randn(768, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    b = ttnn.from_torch(torch.randn(1, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    g = ttnn.from_torch(torch.randn(4, 256, 768, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)

    dram_at_5 = None
    for it in range(15):
        y = seq_mm.seq_mm_fwd(x, w, bias=b, compute_kernel_config=cc_h4)
        dx = seq_mm.seq_mm_dx(g, w, compute_kernel_config=cc_h4)
        dw, db = seq_mm.seq_mm_dw(x, g, compute_kernel_config=cc_h4, return_db=True)
        dw8, db8 = seq_mm.seq_mm_dw(x8, g, compute_kernel_config=cc_h2, return_db=True)
        ttnn.synchronize_device(dev)
        for out in (y, dx, dw, db, dw8, db8):
            ttnn.deallocate(out)
        if it == 4:
            dram_at_5 = _dram_used_per_bank(dev)

    dram_at_15 = _dram_used_per_bank(dev)
    for t in (x, x8, w, b, g):
        ttnn.deallocate(t)
    assert dram_at_15 - dram_at_5 == 0, f"DRAM leak: {dram_at_15 - dram_at_5} B/bank over 10 steady iters"


@requires_device
def test_device_interleaved_2x2_ab_benchmark(bh_device):
    """2x2 interleaved synced traced A/B (A1/B1/A2/B2) across all TrunkBlock shapes & modes."""
    import torch
    import ttnn

    dev = bh_device
    cc_h4 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cc_h2 = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        packer_l1_acc=True,
    )
    cg = ttnn.CoreGrid(y=10, x=12)

    def _trace_2x2(fn_a, fn_b, unroll=10, reps=30):
        # Capture both A and B traces once, then run interleaved A1, B1, A2, B2!
        fn_a()
        fn_b()
        ttnn.synchronize_device(dev)

        tid_a = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(unroll):
            fn_a()
        ttnn.end_trace_capture(dev, tid_a, cq_id=0)

        tid_b = ttnn.begin_trace_capture(dev, cq_id=0)
        for _ in range(unroll):
            fn_b()
        ttnn.end_trace_capture(dev, tid_b, cq_id=0)
        ttnn.synchronize_device(dev)

        def _measure(tid):
            for _ in range(3):
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
            ttnn.synchronize_device(dev)
            ts = []
            for _ in range(reps):
                t0 = time.perf_counter()
                ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                ttnn.synchronize_device(dev)
                ts.append((time.perf_counter() - t0) * 1e6 / unroll)
            return statistics.median(ts)

        a1 = _measure(tid_a)
        b1 = _measure(tid_b)
        a2 = _measure(tid_a)
        b2 = _measure(tid_b)
        ttnn.release_trace(dev, tid_a)
        ttnn.release_trace(dev, tid_b)
        return 0.5 * (a1 + a2), 0.5 * (b1 + b2)

    for mode_name, use_h2 in (("bf16_hifi4", False), ("hifi2_mlp_act", True)):
        cc = cc_h2 if use_h2 else cc_h4
        base_step_us = {"fwd": 0.0, "dx": 0.0, "dw_db": 0.0}
        opt_step_us = {"fwd": 0.0, "dx": 0.0, "dw_db": 0.0}
        print(f"\n=== 2x2 INTERLEAVED A/B ({mode_name}) ===", flush=True)

        # Benchmark all M=1024 shapes (real TrunkBlock step shapes + packed variants) + M=256 no-regression
        for m, c1, c2 in ALL_M1024_SHAPES + ALL_M256_SHAPES:
            b_dim = m // 256
            is_mlp_act = use_h2 and (c1, c2) in ((768, 4096), (2048, 768))
            x_dt = ttnn.bfloat8_b if (is_mlp_act and c1 == 2048) else ttnn.bfloat16
            w_dt = ttnn.bfloat8_b if use_h2 else ttnn.bfloat16

            x = ttnn.from_torch(torch.randn(b_dim, 256, c1, dtype=torch.bfloat16), dtype=x_dt, layout=ttnn.TILE_LAYOUT, device=dev)
            w = ttnn.from_torch(torch.randn(c1, c2, dtype=torch.bfloat16), dtype=w_dt, layout=ttnn.TILE_LAYOUT, device=dev)
            b = ttnn.from_torch(torch.randn(1, c2, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            g = ttnn.from_torch(torch.randn(b_dim, 256, c2, dtype=torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
            x2 = ttnn.reshape(x, (m, c1))
            g2 = ttnn.reshape(g, (m, c2))

            # FWD (with bias when biased shape, else no bias)
            has_b = (c1, c2) in ((256, 768), (256, 1536), (768, 768), (768, 1536), (768, 2304))
            def fn_fwd_a():
                o = ttnn.linear(x, w, bias=(b if has_b else None), compute_kernel_config=cc, core_grid=cg)
                ttnn.deallocate(o)
            def fn_fwd_b():
                o = seq_mm.seq_mm_fwd(x, w, bias=(b if has_b else None), compute_kernel_config=cc)
                ttnn.deallocate(o)
            fa, fb = _trace_2x2(fn_fwd_a, fn_fwd_b)

            # DX
            def fn_dx_a():
                o = ttnn.matmul(g2, w, transpose_b=True, compute_kernel_config=cc, core_grid=cg)
                ttnn.deallocate(o)
            def fn_dx_b():
                o = seq_mm.seq_mm_dx(g2, w, compute_kernel_config=cc)
                ttnn.deallocate(o)
            xa, xb = _trace_2x2(fn_dx_a, fn_dx_b)

            # DW (unbiased)
            def fn_dw_a():
                if x2.dtype != g2.dtype:
                    gc = ttnn.typecast(g2, x2.dtype)
                    o = ttnn.matmul(x2, gc, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cc, core_grid=cg)
                    ttnn.deallocate(gc)
                else:
                    o = ttnn.matmul(x2, g2, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cc, core_grid=cg)
                ttnn.deallocate(o)
            def fn_dw_b():
                o = seq_mm.seq_mm_dw(x2, g2, compute_kernel_config=cc, return_db=False)
                ttnn.deallocate(o)
            wa, wb = _trace_2x2(fn_dw_a, fn_dw_b)

            # DW + DB (biased)
            def fn_dwdb_a():
                if x2.dtype != g2.dtype:
                    gc = ttnn.typecast(g2, x2.dtype)
                    o = ttnn.matmul(x2, gc, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cc, core_grid=cg)
                    ttnn.deallocate(gc)
                else:
                    o = ttnn.matmul(x2, g2, transpose_a=True, dtype=ttnn.float32, compute_kernel_config=cc, core_grid=cg)
                db_t = ttnn.sum(g2, dim=0)
                ttnn.deallocate(o)
                ttnn.deallocate(db_t)
            def fn_dwdb_b():
                o, db_t = seq_mm.seq_mm_dw(x2, g2, compute_kernel_config=cc, return_db=True)
                ttnn.deallocate(o)
                ttnn.deallocate(db_t)
            dba, dbb = _trace_2x2(fn_dwdb_a, fn_dwdb_b)

            print(
                f"  M={m:4d} {c1:4d}->{c2:4d} | fwd {fa:5.1f}->{fb:5.1f} ({fa/fb:4.2f}x) "
                f"| dx {xa:5.1f}->{xb:5.1f} ({xa/xb:4.2f}x) "
                f"| dw {wa:5.1f}->{wb:5.1f} ({wa/wb:4.2f}x) "
                f"| dw+db {dba:5.1f}->{dbb:5.1f} ({dba/dbb:4.2f}x)",
                flush=True,
            )

            # Accumulate real 14-layer A=4 TrunkBlock step totals
            for rm, rc1, rc2, n_tot, n_bias, _ in TRUNK_STEP_CALLS:
                if (m, c1, c2) == (rm, rc1, rc2):
                    base_step_us["fwd"] += n_tot * fa
                    opt_step_us["fwd"] += n_tot * fb
                    base_step_us["dx"] += n_tot * xa
                    opt_step_us["dx"] += n_tot * xb
                    base_step_us["dw_db"] += (n_tot - n_bias) * wa + n_bias * dba
                    opt_step_us["dw_db"] += (n_tot - n_bias) * wb + n_bias * dbb

            for t in (x, w, b, g):
                ttnn.deallocate(t)

        tot_base = sum(base_step_us.values()) / 1000.0
        tot_opt = sum(opt_step_us.values()) / 1000.0
        saved = tot_base - tot_opt
        print(
            f"  >> TOTAL A=4 (14 layers) {mode_name}: "
            f"fwd {base_step_us['fwd']/1e3:.2f}->{opt_step_us['fwd']/1e3:.2f} ms | "
            f"dx {base_step_us['dx']/1e3:.2f}->{opt_step_us['dx']/1e3:.2f} ms | "
            f"dw+db {base_step_us['dw_db']/1e3:.2f}->{opt_step_us['dw_db']/1e3:.2f} ms | "
            f"ALL {tot_base:.2f}->{tot_opt:.2f} ms (saved {saved:.2f} ms/step, {tot_base/tot_opt:.2f}x)",
            flush=True,
        )
        assert tot_opt < tot_base * 0.85, f"expected >=15% step savings in {mode_name}"
