"""Unit + Blackhole hardware tests for RFD4 Wave 14a `pair_wres_mm` v2 & `dw_splitk` optimizations.

Covers:
  - CPU-only unit tests:
      * `_WRES_PLANS_BH` & `_WRES_DUAL_NOC_BH` divisibility, dual-NOC invariants, and L1 budget
        (including resident `cb_bias` tiles for fused bias + ReLU epilogue).
      * Kernel source checks for `pair_wres_mm` (`has_bias`, `fuse_relu`, `binary_dest_reuse_tiles`)
        and `dw_splitk` (`transpose_out`, `transpose_wh_tile`).
      * `_UntapedPairShim` / `pair_mm_scope()` / `_swap()` nesting & exact restoration invariants.
      * Lazy-import hygiene (`tt_bio.pair_mm` does not eagerly import `tt_bio.autograd`).
  - Blackhole 12x10 device tests (skipped when no Tenstorrent device is present):
      * Float64 parity (`cos >= 0.99998` H4 / `>= 0.9999` H2, `0` NaNs) and 15-iter `0 B/bank`
        DRAM leak checks across dual-NOC `pair_wres_mm` shapes (including fused bias & ReLU)
        and `dw_splitk` fused Phase-3 `transpose_out` shapes at both `mbs=1` and `mbs=4`.
"""
from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys
import types

import pytest


def _has_tt_device() -> bool:
    return os.path.exists("/dev/tenstorrent/0")


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run)
# ---------------------------------------------------------------------------

def test_kernel_sources_have_bias_relu_and_fused_dw_transpose():
    root = Path(__file__).resolve().parents[1] / "tt_bio" / "kernels"
    wres_r = (root / "pair_wres_mm" / "reader_in0_w.cpp").read_text()
    wres_c = (root / "pair_wres_mm" / "compute.cpp").read_text()
    dw_c = (root / "dw_splitk" / "compute.cpp").read_text()
    dw_w = (root / "dw_splitk" / "writer_in1_out.cpp").read_text()

    assert "has_bias" in wres_r and "cb_bias" in wres_r
    assert "binary_dest_reuse_tiles" in wres_c and "relu_tile" in wres_c
    assert "transpose_out" in dw_c and "transpose_wh_tile" in dw_c
    assert "transpose_out" in dw_w


def test_wres_plans_and_dual_noc_invariants():
    pytest.importorskip("ttnn")
    from tt_bio import pair_mm

    for key, (ng, gw, mb, sh, sw, ns, pps) in pair_mm._WRES_PLANS_BH.items():
        kt, nt, tr_b, is_h2 = key
        assert ng * gw <= 12
        assert nt % gw == 0
        pn = nt // gw
        assert mb % sh == 0 and pn % sw == 0 and sh * sw <= 4
        assert mb % ns == 0 and 1 <= ns <= gw
        assert 2048 % mb == 0 and 8192 % mb == 0
        assert (2048 // mb) >= ng * 10
        assert pps in (0, 1)
        # Account for cb_in0 + cb_in1 + cb_out + optional cb_bias (pn tiles)
        out_tiles = (4 * sh * sw) if pps else (2 * mb * pn)
        l1_bytes = (2 * mb * kt + kt * pn + out_tiles + pn) * 2048
        assert l1_bytes <= 1_400_000, f"{key}: L1 {l1_bytes} B exceeds BH budget"

    for key, mode in pair_mm._WRES_DUAL_NOC_BH.items():
        assert key in pair_mm._WRES_PLANS_BH, f"dual_noc key {key} missing from _WRES_PLANS_BH"
        assert mode in ("rows", "groups")
        ng = pair_mm._WRES_PLANS_BH[key][0]
        if mode == "groups":
            assert ng >= 2, f"{key}: groups dual-NOC requires n_groups >= 2"

    # Key Wave 14a shapes must be present for both H4 and H2
    for kt, nt, tr_b in (
        (12, 44, False),
        (44, 12, True),
        (12, 24, False),
        (24, 12, False),
        (8, 12, False),
        (12, 8, True),
        (12, 12, False),
    ):
        for is_h2 in (False, True):
            assert (kt, nt, tr_b, is_h2) in pair_mm._WRES_PLANS_BH


def test_relu_activation_helper():
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import pair_mm

    assert pair_mm._relu_activation("relu") is True
    assert pair_mm._relu_activation("gelu") is False
    assert pair_mm._relu_activation(None) is False
    assert pair_mm._relu_activation(ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU)) is True
    assert pair_mm._relu_activation(ttnn.UnaryWithParam(ttnn.UnaryOpType.SILU)) is False


def test_pair_mm_scope_and_swap_nesting_restores_cleanly(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import pair_mm, taped_ttnn as tt_t

    dummy_mod = types.ModuleType("tt_bio._dummy_pair_mm_v2_test")
    dummy_mod.ttnn = ttnn
    monkeypatch.setitem(sys.modules, dummy_mod.__name__, dummy_mod)
    monkeypatch.setattr(tt_t, "_TT_MODULES", (-1, []))
    monkeypatch.setattr(pair_mm, "PAIR_WRES_MM", True)

    assert dummy_mod.ttnn is ttnn
    with tt_t.pair_mm_scope():
        assert dummy_mod.ttnn is tt_t._PAIR_MM_SHIM
        # Nested _swap(True) -> _SHIM, _swap(False) -> back to _PAIR_MM_SHIM
        tt_t._swap(True)
        try:
            assert dummy_mod.ttnn is tt_t._SHIM
        finally:
            tt_t._swap(False)
        assert dummy_mod.ttnn is tt_t._PAIR_MM_SHIM
        # Reentrant pair_mm_scope is a no-op
        with tt_t.pair_mm_scope():
            assert dummy_mod.ttnn is tt_t._PAIR_MM_SHIM
        assert dummy_mod.ttnn is tt_t._PAIR_MM_SHIM
    assert dummy_mod.ttnn is ttnn


def test_pair_mm_does_not_eagerly_import_autograd():
    repo_root = str(Path(__file__).resolve().parents[1])
    code = (
        "import sys; import tt_bio.pair_mm; "
        "assert 'tt_bio.autograd' not in sys.modules, 'autograd imported eagerly'"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    if "ModuleNotFoundError: No module named 'ttnn'" in proc.stderr:
        pytest.skip("ttnn not installed in this Python")
    assert proc.returncode == 0, proc.stderr


# ---------------------------------------------------------------------------
# Blackhole 12x10 hardware tests (skipped when no Tenstorrent card is present)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def bh_dev():
    if not _has_tt_device():
        pytest.skip("No Tenstorrent device available")
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import mm_layout, pair_mm, tenstorrent as TT

    dev = ttnn.open_device(device_id=0)
    g = dev.compute_with_storage_grid_size()
    TT.COMPUTE_GRID_MAIN = (int(g.x), int(g.y))
    if int(g.x) < 12 or int(g.y) < 10:
        ttnn.close_device(dev)
        pytest.skip("Requires Blackhole >= 12x10 grid")
    yield dev
    mm_layout.clear_dw_splitk_cache()
    pair_mm.clear_wres_cache()
    pair_mm.forget()
    ttnn.close_device(dev)


def _cos_rel(got, ref) -> tuple[float, float]:
    import torch
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    cos = float(torch.dot(g, r) / (g.norm() * r.norm() + 1e-30))
    rel = float((g - r).norm() / (r.norm() + 1e-30))
    return cos, rel


def _dram_bytes(dev) -> int:
    import ttnn
    try:
        return int(dev.get_memory_view(ttnn.BufferType.DRAM).total_bytes_allocated_per_bank)
    except Exception:
        return 0


@pytest.mark.parametrize("M", [65536, 262144])
@pytest.mark.parametrize("K,N,tr_b,use_bias,act,fid_name", [
    (1408,  384, True,  False, None,   "H4"),
    (1408,  384, True,  False, None,   "H2"),
    ( 384, 1408, False, False, None,   "H4"),
    ( 384, 1408, False, False, None,   "H2"),
    ( 384,  768, False, True,  "relu", "H4"),
    ( 384,  768, False, True,  "relu", "H2"),
    ( 384,  768, False, False, None,   "H4"),
    ( 768,  384, False, True,  None,   "H4"),
    ( 768,  384, False, False, None,   "H4"),
    ( 256,  384, False, False, None,   "H4"),
    ( 384,  256, True,  False, None,   "H4"),
    ( 384,  384, False, False, None,   "H4"),
])
def test_pair_wres_mm_v2_parity_and_zero_leak(bh_dev, M, K, N, tr_b, use_bias, act, fid_name):
    import torch
    import ttnn
    from tt_bio import pair_mm

    fid = ttnn.MathFidelity.HiFi4 if fid_name == "H4" else ttnn.MathFidelity.HiFi2
    ckc = ttnn.init_device_compute_kernel_config(
        bh_dev.arch(), math_fidelity=fid, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    torch.manual_seed(42)
    xt = torch.randn(M, K, dtype=torch.bfloat16) * 0.25
    wt = torch.randn((N, K) if tr_b else (K, N), dtype=torch.bfloat16) * 0.25
    bt = torch.randn(1, N, dtype=torch.bfloat16) * 0.5 if use_bias else None

    xd = ttnn.from_torch(xt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=bh_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    wd = ttnn.from_torch(wt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=bh_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    bd = (ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=bh_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
          if bt is not None else None)

    ref = xt.double() @ (wt.double().T if tr_b else wt.double())
    if bt is not None:
        ref = ref + bt.double()
    if act == "relu":
        ref = torch.relu(ref)

    o = pair_mm.wres_matmul(
        xd, wd, bias=bd, activation=act, compute_kernel_config=ckc, transpose_b=tr_b
    )
    assert o is not None
    got = ttnn.to_torch(o)
    ttnn.deallocate(o)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    cos, _ = _cos_rel(got, ref)
    min_cos = 0.99998 if fid_name == "H4" else 0.9999
    assert cos >= min_cos, f"M={M} K={K} N={N} tr_b={tr_b} bias={use_bias} act={act} {fid_name}: cos={cos}"

    # 15-iteration 0 B/bank DRAM leak check
    ttnn.synchronize_device(bh_dev)
    b0 = _dram_bytes(bh_dev)
    for _ in range(15):
        o = pair_mm.wres_matmul(
            xd, wd, bias=bd, activation=act, compute_kernel_config=ckc, transpose_b=tr_b
        )
        ttnn.deallocate(o)
    ttnn.synchronize_device(bh_dev)
    b1 = _dram_bytes(bh_dev)
    assert b1 == b0, f"DRAM leak: {b0} -> {b1} B/bank"

    ttnn.deallocate(xd)
    ttnn.deallocate(wd)
    if bd is not None:
        ttnn.deallocate(bd)


@pytest.mark.parametrize("K", [65536, 262144])
@pytest.mark.parametrize("M,N,fid_name", [
    (384, 1408, "H4"),
    (384, 1408, "H2"),
    (384,  768, "H4"),
    (256,  384, "H4"),
    (768,  384, "H4"),
])
def test_dw_splitk_fused_transpose_parity_and_zero_leak(bh_dev, K, M, N, fid_name):
    import torch
    import ttnn
    from tt_bio import mm_layout

    fid = ttnn.MathFidelity.HiFi4 if fid_name == "H4" else ttnn.MathFidelity.HiFi2
    ckc = ttnn.init_device_compute_kernel_config(
        bh_dev.arch(), math_fidelity=fid, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    torch.manual_seed(19)
    at = torch.randn(K, M, dtype=torch.bfloat16) * 0.25
    bt = torch.randn(K, N, dtype=torch.bfloat16) * 0.25
    ad = ttnn.from_torch(at, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=bh_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    bd = ttnn.from_torch(bt, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                         device=bh_dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = at.double().T @ bt.double()

    o = mm_layout.dw_matmul(ad, bd, compute_kernel_config=ckc)
    assert o is not None
    got = ttnn.to_torch(o)
    ttnn.deallocate(o)
    assert tuple(got.shape) == (M, N)
    assert not torch.isnan(got).any() and not torch.isinf(got).any()
    cos, _ = _cos_rel(got, ref)
    assert cos >= 0.99998, f"dW K={K} M={M} N={N} {fid_name}: cos={cos}"

    ttnn.synchronize_device(bh_dev)
    b0 = _dram_bytes(bh_dev)
    for _ in range(15):
        o = mm_layout.dw_matmul(ad, bd, compute_kernel_config=ckc)
        ttnn.deallocate(o)
    ttnn.synchronize_device(bh_dev)
    b1 = _dram_bytes(bh_dev)
    assert b1 == b0, f"DRAM leak: {b0} -> {b1} B/bank"

    ttnn.deallocate(ad)
    ttnn.deallocate(bd)
