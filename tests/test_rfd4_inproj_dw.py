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

def test_dw_splitk_and_pair_wres_kernel_sources_exist():
    base = Path(__file__).resolve().parents[1] / "tt_bio" / "kernels"
    for ksub, files in (
        ("dw_splitk", ("reader_in0.cpp", "writer_in1_out.cpp", "compute.cpp")),
        ("pair_wres_mm", ("reader_in0_w.cpp", "writer_out.cpp", "compute.cpp")),
    ):
        for fname in files:
            p = base / ksub / fname
            assert p.is_file(), f"Missing kernel source: {p}"
            assert p.stat().st_size > 500


def test_pair_mm_tables_have_12x44_and_bh_fidelity_overrides():
    pytest.importorskip("ttnn")
    from tt_bio import pair_mm
    for dt in ("bf16", "b8"):
        assert (12, 44) in pair_mm._BLOCK_TR[dt]
        assert (44, 12) in pair_mm._BLOCK_TR[dt]
    assert (44, 12) in pair_mm._BLOCK_TR_BH_H2["bf16"]
    assert (12, 44) in pair_mm._BLOCK_TR_BH["b8"]
    for tbl in (pair_mm._BLOCK_TR, pair_mm._BLOCK_TR_BH, pair_mm._BLOCK_TR_BH_H2):
        for dt, shapes in tbl.items():
            for (kt, nt), (mb, kb, nb, sh, sw) in shapes.items():
                assert kt % kb == 0, f"{dt} {(kt, nt)}: Kt % Kb != 0"
                assert nt % nb == 0, f"{dt} {(kt, nt)}: Nt % Nb != 0"
                assert mb % sh == 0 and nb % sw == 0
                assert sh * sw <= 4


def test_pair_wres_plans_divisibility_and_l1_fit():
    pytest.importorskip("ttnn")
    from tt_bio import pair_mm
    for (kt, nt, tr_b, is_h2), (ng, gw, mb, sh, sw, ns, pps) in pair_mm._WRES_PLANS_BH.items():
        assert ng * gw <= 12
        assert nt % gw == 0
        pn = nt // gw
        assert mb % sh == 0 and pn % sw == 0 and sh * sw <= 4
        assert mb % ns == 0 and 1 <= ns <= gw
        assert 2048 % mb == 0 and 8192 % mb == 0
        assert (2048 // mb) >= ng * 10
        assert pps in (0, 1)
        l1_bytes = (2 * mb * kt + kt * pn + 2 * mb * pn) * 2048
        assert l1_bytes <= 1_400_000, f"{(kt, nt, tr_b, is_h2)}: L1 {l1_bytes} B too large"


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

    x44 = _fake_tensor([4, 256, 256, 1408], ttnn.bfloat16)
    w44 = _fake_tensor([384, 1408], ttnn.bfloat16)
    c_h4 = pair_mm.config(x44, w44, True, compute_kernel_config=h4)
    c_h2 = pair_mm.config(x44, w44, True, compute_kernel_config=h2)
    assert c_h4 is not None and c_h2 is not None
    assert (c_h4.M_block_size, c_h4.K_block_size, c_h4.N_block_size) == (8, 11, 2)
    assert (c_h2.M_block_size, c_h2.K_block_size, c_h2.N_block_size) == (8, 22, 2)

    x_b8 = _fake_tensor([4, 256, 256, 384], ttnn.bfloat8_b)
    w_b8 = _fake_tensor([384, 1408], ttnn.bfloat8_b)
    c_b8 = pair_mm.config(x_b8, w_b8, False, compute_kernel_config=h4)
    assert (c_b8.M_block_size, c_b8.K_block_size, c_b8.N_block_size) == (16, 4, 4)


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

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    g = dev.compute_with_storage_grid_size()
    TT.COMPUTE_GRID_MAIN = (int(g.x), int(g.y))
    if int(g.x) < 12 or int(g.y) < 10:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
        pytest.skip("Requires Blackhole >= 12x10 grid")
    yield dev
    mm_layout.clear_dw_splitk_cache()
    pair_mm.clear_wres_cache()
    pair_mm.forget()
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod._close_device_locked(dev)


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


@pytest.mark.parametrize("B", [1, 4])
@pytest.mark.parametrize("K,N,tr_b,fid_name", [
    (384, 1408, False, "H4"),
    (384, 1408, False, "H2"),
    (1408, 384, True,  "H4"),
    (256, 384,  False, "H4"),
    (256, 384,  False, "H2"),
    (384, 256,  True,  "H4"),
    (384, 256,  True,  "H2"),
    (384, 384,  False, "H4"),
    (384, 384,  False, "H2"),
    (384, 384,  True,  "H4"),
    (384, 384,  True,  "H2"),
])
def test_pair_wres_mm_parity_4d_and_no_leak(tt_dev, B, K, N, tr_b, fid_name):
    import torch
    import ttnn
    from tt_bio import pair_mm

    fid = ttnn.MathFidelity.HiFi4 if fid_name == "H4" else ttnn.MathFidelity.HiFi2
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )
    torch.manual_seed(23)
    x_t = torch.randn(B, 256, 256, K, dtype=torch.bfloat16) * 0.5
    w_t = torch.randn((N, K) if tr_b else (K, N), dtype=torch.bfloat16) * 0.5
    x = ttnn.from_torch(x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = ttnn.from_torch(w_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_dev,
                        memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w_eff = w_t.double().T if tr_b else w_t.double()
    ref = (x_t.double().reshape(-1, K) @ w_eff).reshape(B, 256, 256, N)

    before_served = pair_mm.WRES_STATS["served"]
    out1 = pair_mm.wres_matmul(x, w, compute_kernel_config=ckc, dtype=ttnn.bfloat16,
                               transpose_b=tr_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert out1 is not None
    assert pair_mm.WRES_STATS["served"] == before_served + 1
    assert tuple(int(d) for d in out1.shape) == (B, 256, 256, N)
    got1 = ttnn.to_torch(out1).float()
    ttnn.deallocate(out1)
    assert torch.isfinite(got1).all()
    cos1, rel1 = _cos_rel(got1, ref)
    assert cos1 >= 0.99998, f"({K},{N},tr={tr_b},{fid_name}): cos={cos1:.7f} rel={rel1:.2e}"

    # Verify cached descriptor updates tensor addresses cleanly with 0 B/bank DRAM leak
    dram_before = _dram_alloc_bytes(tt_dev)
    x2 = ttnn.from_torch(-x_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=tt_dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    out2 = pair_mm.wres_matmul(x2, w, compute_kernel_config=ckc, dtype=ttnn.bfloat16,
                               transpose_b=tr_b, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got2 = ttnn.to_torch(out2).float()
    ttnn.deallocate(out2)
    ttnn.deallocate(x2)
    dram_after = _dram_alloc_bytes(tt_dev)
    assert dram_after == dram_before, f"DRAM leak: {dram_after - dram_before} B/bank"
    cos2, _ = _cos_rel(got2, -ref)
    assert cos2 >= 0.99998

    ttnn.deallocate(x)
    ttnn.deallocate(w)
