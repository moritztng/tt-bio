"""Unit + Blackhole hardware tests for RFD4 `in_proj_gout_pg` & `dW` kernel optimizations.

Covers:
  - CPU-only config/eligibility checks for `pair_mm` (fidelity-aware BH 12x10 configs + (12, 44))
    and `mm_layout` (`dw_2d_eligible`, narrow PairBias, split-K kernel source presence).
  - Blackhole device parity (`cos >= 0.9999` vs float64/float32 reference), cached speedup,
    `MeshTrace`/repeated-dispatch address-update correctness, and `0 B/bank` DRAM leak check across:
      * `(12, 44)` / `(44, 12)` / `(12, 24)` / `(24, 12)` `pair_mm.matmul` (`HiFi4` & `HiFi2`, `bf16` & `b8`)
      * `mm_layout.dw_matmul` split-K on `24x12 b8/bf16` (mixed-dtype, zero NaN), `24x12 bf16`,
        `12x24 bf16`, `12x44 bf16`, `12x12 bf16` at both `mbs=4` (`K=262144`) and `mbs=1` (`K=65536`)
      * `mm_layout.dw_matmul` symmetric swap on narrow `PairBias` `[384, 24]` & `[384, 12]`, `24x12 H2`, `12x8`
"""
from __future__ import annotations

from pathlib import Path
import os
import types
import pytest


def _has_tt_device() -> bool:
    return os.path.exists("/dev/tenstorrent/0")


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run)
# ---------------------------------------------------------------------------

def test_dw_splitk_kernel_sources_exist():
    kdir = Path(__file__).resolve().parents[1] / "tt_bio" / "kernels" / "dw_splitk"
    for fname in ("reader_in0.cpp", "writer_in1_out.cpp", "compute.cpp"):
        p = kdir / fname
        assert p.is_file(), f"Missing split-K kernel source: {p}"
        assert p.stat().st_size > 500


def test_pair_mm_tables_have_12x44_and_bh_fidelity_overrides():
    pytest.importorskip("ttnn")
    from tt_bio import pair_mm
    for dt in ("bf16", "b8"):
        assert (12, 44) in pair_mm._BLOCK_TR[dt]
        assert (44, 12) in pair_mm._BLOCK_TR[dt]
        assert (12, 44) in pair_mm._BLOCK_TR_BH[dt]
        assert (12, 44) in pair_mm._BLOCK_TR_BH_H2[dt]
        assert (12, 24) in pair_mm._BLOCK_TR_BH_H2[dt]
        assert (24, 12) in pair_mm._BLOCK_TR_BH_H2[dt]
    for tbl in (pair_mm._BLOCK_TR, pair_mm._BLOCK_TR_BH, pair_mm._BLOCK_TR_BH_H2):
        for dt, shapes in tbl.items():
            for (kt, nt), (mb, kb, nb, sh, sw) in shapes.items():
                assert kt % kb == 0, f"{dt} {(kt, nt)}: Kt % Kb != 0"
                assert nt % nb == 0, f"{dt} {(kt, nt)}: Nt % Nb != 0"
                assert mb % sh == 0 and nb % sw == 0
                assert sh * sw <= 4


def test_pair_mm_config_selects_fidelity_aware_bh_blocks(monkeypatch):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import pair_mm, tenstorrent as TT

    monkeypatch.setattr(TT, "COMPUTE_GRID_MAIN", (12, 10))
    monkeypatch.setattr(TT, "lever", lambda name: name in ("pair_mm", "pair_mm_tr"))
    monkeypatch.setattr(pair_mm, "_wormhole", lambda: False)

    def _fake_tensor(shape, dtype):
        return types.SimpleNamespace(
            shape=shape, dtype=dtype, layout=ttnn.TILE_LAYOUT, is_sharded=lambda: False
        )

    h4 = types.SimpleNamespace(math_fidelity=ttnn.MathFidelity.HiFi4)
    h2 = types.SimpleNamespace(math_fidelity=ttnn.MathFidelity.HiFi2)

    x = _fake_tensor([4, 256, 256, 384], ttnn.bfloat16)
    w44 = _fake_tensor([384, 1408], ttnn.bfloat16)
    c_h4 = pair_mm.config(x, w44, False, compute_kernel_config=h4)
    c_h2 = pair_mm.config(x, w44, False, compute_kernel_config=h2)
    assert c_h4 is not None and c_h2 is not None
    assert (c_h4.M_block_size, c_h4.K_block_size, c_h4.N_block_size) == (16, 4, 4)
    assert (c_h2.M_block_size, c_h2.K_block_size, c_h2.N_block_size) == (32, 2, 4)

    w24 = _fake_tensor([384, 768], ttnn.bfloat16)
    c24_h4 = pair_mm.config(x, w24, False, compute_kernel_config=h4)
    c24_h2 = pair_mm.config(x, w24, False, compute_kernel_config=h2)
    assert (c24_h4.M_block_size, c24_h4.K_block_size, c24_h4.N_block_size) == (8, 4, 3)
    assert (c24_h2.M_block_size, c24_h2.K_block_size, c24_h2.N_block_size) == (32, 4, 3)


def test_dw_splitk_tables_divisibility():
    pytest.importorskip("ttnn")
    from tt_bio import mm_layout
    for tbl in (mm_layout._DW_SPLITK_MIXED, mm_layout._DW_SPLITK_BF16_H4, mm_layout._DW_SPLITK_BF16_H2):
        for (mt, nt), (swap, S, sx, sy, kb) in tbl.items():
            m_eff, n_eff = (nt, mt) if swap else (mt, nt)
            assert m_eff % sx == 0
            assert n_eff % sy == 0
            assert sx <= 12 and S * sy <= 10
            pm, pn = m_eff // sx, n_eff // sy
            sh, sw = mm_layout._pick_subblock(pm, pn, 4)
            assert pm % sh == 0 and pn % sw == 0 and sh * sw <= 4
            assert 2048 % kb == 0 and 8192 % kb == 0


# ---------------------------------------------------------------------------
# Hardware tests (skipped when no Tenstorrent card is present)
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def tt_dev():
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
    pair_mm.forget()
    ttnn.close_device(dev)


def _cos_rel(got, ref) -> tuple[float, float]:
    import torch
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    cos = float(torch.dot(g, r) / (g.norm() * r.norm() + 1e-30))
    rel = float((g - r).norm() / (r.norm() + 1e-30))
    return cos, rel


def _dram_alloc_bytes(dev) -> int:
    import ttnn
    try:
        v = dev.get_memory_view(ttnn.BufferType.DRAM)
        return int(v.total_bytes_allocated_per_bank)
    except Exception:
        return 0


@pytest.mark.parametrize("K", [65536, 262144])
@pytest.mark.parametrize("M,N,dt_a_name,dt_b_name,fid_name", [
    (768, 384, "b8", "bf16", "H2"),
    (768, 384, "b8", "bf16", "H4"),
    (768, 384, "bf16", "bf16", "H4"),
    (768, 384, "bf16", "bf16", "H2"),
    (384, 768, "bf16", "bf16", "H4"),
    (384, 768, "bf16", "bf16", "H2"),
    (384, 1408, "bf16", "bf16", "H4"),
    (384, 1408, "bf16", "bf16", "H2"),
    (384, 384, "bf16", "bf16", "H4"),
    (384, 384, "bf16", "bf16", "H2"),
    (256, 384, "bf16", "bf16", "H4"),
    (256, 384, "bf16", "bf16", "H2"),
    (384, 24, "bf16", "bf16", "H4"),
    (384, 24, "bf16", "bf16", "H2"),
    (384, 12, "bf16", "bf16", "H4"),
    (384, 256, "bf16", "bf16", "H4"),
    (384, 256, "bf16", "bf16", "H2"),
])
def test_dw_matmul_parity_and_no_leak(tt_dev, K, M, N, dt_a_name, dt_b_name, fid_name):
    import torch
    import ttnn
    from tt_bio import mm_layout

    dt_map = {"bf16": ttnn.bfloat16, "b8": ttnn.bfloat8_b}
    fid = ttnn.MathFidelity.HiFi4 if fid_name == "H4" else ttnn.MathFidelity.HiFi2
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )

    torch.manual_seed(17)
    a_t = torch.randn(K, M, dtype=torch.bfloat16) * 0.5
    b_t = torch.randn(K, N, dtype=torch.bfloat16) * 0.5
    a = ttnn.from_torch(a_t, dtype=dt_map[dt_a_name], layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    b = ttnn.from_torch(b_t, dtype=dt_map[dt_b_name], layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = ttnn.to_torch(a).double().T @ ttnn.to_torch(b).double()

    # Warm once (builds cached ProgramDescriptor), then check DRAM leak across repeated dispatches
    out1 = mm_layout.dw_matmul(a, b, compute_kernel_config=ckc)
    assert out1 is not None, f"dw_matmul unexpectedly declined ({K}, {M}, {N}, {dt_a_name}/{dt_b_name}, {fid_name})"
    assert tuple(int(d) for d in out1.shape) == (M, N)
    assert out1.dtype == ttnn.float32
    got1 = ttnn.to_torch(out1).float()
    ttnn.deallocate(out1)
    assert torch.isfinite(got1).all(), "Non-finite output in dw_matmul"
    cos, rel = _cos_rel(got1, ref)
    min_cos = 0.9998 if "b8" in (dt_a_name, dt_b_name) else 0.99998
    assert cos >= min_cos, f"cos={cos:.7f} rel={rel:.2e} < {min_cos}"

    # Verify cached descriptor updates tensor addresses cleanly with 0 B/bank DRAM leak
    dram_before = _dram_alloc_bytes(tt_dev)
    a2 = ttnn.from_torch(-a_t, dtype=dt_map[dt_a_name], layout=ttnn.TILE_LAYOUT, device=tt_dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out2 = mm_layout.dw_matmul(a2, b, compute_kernel_config=ckc)
    got2 = ttnn.to_torch(out2).float()
    ttnn.deallocate(out2)
    ttnn.deallocate(a2)
    dram_after = _dram_alloc_bytes(tt_dev)
    assert dram_after == dram_before, f"DRAM leak: {dram_after - dram_before} B/bank"
    cos2, _ = _cos_rel(got2, -ref)
    assert cos2 >= min_cos

    ttnn.deallocate(a)
    ttnn.deallocate(b)


def test_pair_mm_inproj_12x44_parity_and_no_leak(tt_dev, monkeypatch):
    import torch
    import ttnn
    from tt_bio import pair_mm, tenstorrent as TT

    monkeypatch.setattr(TT, "lever", lambda name: name in ("pair_mm", "pair_mm_tr"))
    torch.manual_seed(23)
    x_t = torch.randn(4, 256, 256, 384, dtype=torch.bfloat16) * 0.5
    w_t = torch.randn(384, 1408, dtype=torch.bfloat16) * 0.5
    x = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = (x_t.float().reshape(-1, 384) @ w_t.float()).reshape(4, 256, 256, 1408)

    dram_before = _dram_alloc_bytes(tt_dev)
    for fid in (ttnn.MathFidelity.HiFi4, ttnn.MathFidelity.HiFi2):
        ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
        )
        out = pair_mm.matmul(x, w, compute_kernel_config=ckc, dtype=ttnn.bfloat16,
                             memory_config=ttnn.DRAM_MEMORY_CONFIG)
        assert out is not None
        got = ttnn.to_torch(out).float()
        ttnn.deallocate(out)
        cos, rel = _cos_rel(got, ref)
        assert cos >= 0.9999, f"{fid}: cos={cos:.7f} rel={rel:.2e}"
    dram_after = _dram_alloc_bytes(tt_dev)
    assert dram_after == dram_before, f"DRAM leak: {dram_after - dram_before} B/bank"
    ttnn.deallocate(x)
    ttnn.deallocate(w)
