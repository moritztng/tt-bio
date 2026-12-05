"""Unit + optional device tests for RFD4 optimizer/CCL kernels, SPMD fast paths, and AEHalf."""
from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tt_bio.rfd4 import opt_fused


REPO_ROOT = Path(__file__).resolve().parent.parent


# ---------------------------------------------------------------------------
# CPU-only unit tests (always run, no TT device needed)
# ---------------------------------------------------------------------------

def test_new_kernel_sources_exist_and_packaged():
    expected = {
        "reader_tree_reduce_dim1.cpp",
        "compute_tree_reduce_dim1.cpp",
        "writer_tree_reduce_dim1.cpp",
        "tile_pack_unpack.cpp",
    }
    found = {p.name for p in opt_fused.KERNEL_DIR.glob("*.cpp")}
    assert expected.issubset(found), f"missing kernel sources: {expected - found}"

    pyproject = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
    assert "kernels/**/*.cpp" in pyproject


@pytest.mark.parametrize("n_slices", [1, 2, 3, 4, 5, 8])
def test_tree_reduce_dim1_ref_exact_halving_tree(n_slices: int):
    g = torch.Generator().manual_seed(42 + n_slices)
    # Mix large and tiny magnitudes so non-associativity of IEEE-754 fp32 is exercised.
    x = torch.randn(1, n_slices, 64, 96, generator=g, dtype=torch.float32)
    x[:, 0] *= 1e4
    x[:, -1] *= 1e-3

    got = opt_fused.tree_reduce_dim1_ref(x)
    assert tuple(got.shape) == (1, 1, 64, 96)
    assert got.dtype == torch.float32

    # Explicit halving tree matching ccl._tree_reduce_dim_tt & compute_tree_reduce_dim1.cpp:
    # pair i with i + half at each level.
    cur = x.clone()
    while cur.shape[1] > 1:
        n = cur.shape[1]
        half = n // 2
        s = cur[:, :half] + cur[:, half : 2 * half]
        if n % 2 == 1:
            s = torch.cat([s, cur[:, 2 * half :]], dim=1)
        cur = s
    assert torch.equal(got, cur), "tree_reduce_dim1_ref must match IEEE-754 halving tree bit-for-bit"


def test_tile_count_and_ccl_dtype_validation():
    class _FakeT:
        def __init__(self, shape):
            self.shape = shape

    assert opt_fused._tile_count(_FakeT([64, 96])) == 6
    assert opt_fused._tile_count(_FakeT([1, 1, 32, 32])) == 1
    assert opt_fused._tile_count(_FakeT([14, 1024, 1024])) == 14 * 32 * 32
    assert opt_fused._tile_count(_FakeT([50, 70])) == 2 * 3
    assert opt_fused._tile_count(_FakeT([1024])) == 32

    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    fake_dev = SimpleNamespace(shape=(1, 1))
    fake_opt = SimpleNamespace(
        muon=None, shapes={}, muon_names=frozenset(),
        buckets=[], master={}, _muon_buckets=[], _adam_buckets=[],
    )
    with pytest.raises(ValueError, match="ccl_dtype"):
        SPMDZero1Step(fake_opt, fake_dev, {}, ccl_dtype="invalid_dtype")

    for mode in ("exact_fp32", "native_fp32", "bf16"):
        step = SPMDZero1Step(fake_opt, fake_dev, {}, ccl_dtype=mode)
        assert step.ccl_dtype == mode


def test_spmd_direct_ag_unpack_check_and_fallback(monkeypatch):
    """Verify _can_unpack_width_groups_fast guards direct scatter and falls back cleanly."""
    from tt_bio.train.spmd_rfd4 import SPMDZero1Step

    step = object.__new__(SPMDZero1Step)
    step.muon_plan = None
    step.muon_sharder = None
    assert step._can_unpack_width_groups_fast([], {}) is False

    slot = SimpleNamespace(m=64, k_shard=1, slot_off=0, names=["w0", "w1"])
    wg = SimpleNamespace(cols=128, row_block_h=64, buckets=[slot])
    step.muon_plan = SimpleNamespace(width_groups=[wg])
    step.muon_sharder = SimpleNamespace()

    t_full = SimpleNamespace(shape=(1, 1, 128, 128))
    t_w0 = SimpleNamespace(shape=(64, 128))
    t_w1 = SimpleNamespace(shape=(64, 128))
    t_bad = SimpleNamespace(shape=(32, 128))

    monkeypatch.setattr(opt_fused, "tile_pack_unpack_eligible", lambda full, dsts: len(dsts) == 2)
    assert step._can_unpack_width_groups_fast([t_full], {"w0": t_w0, "w1": t_w1}) is True
    assert step._can_unpack_width_groups_fast([t_full], {"w0": t_w0, "w1": t_bad}) is False
    assert step._can_unpack_width_groups_fast([t_full], {"w0": t_w0}) is False


def test_ae_split_swiglu_numerical_equivalence():
    """Split w1a/w1g with fused SILU matches single-projection chunked SwiGLU."""
    torch.manual_seed(0)
    x = torch.randn(4, 32, 256, dtype=torch.float32)
    w1_full = torch.randn(256, 512, dtype=torch.float32)  # [in, 2 * hidden]
    w2 = torch.randn(256, 256, dtype=torch.float32)

    h_ref = x @ w1_full
    a_ref, g_ref = h_ref.chunk(2, dim=-1)
    y_ref = (a_ref * torch.nn.functional.silu(g_ref)) @ w2

    w1a = w1_full[:, :256].contiguous()
    w1g = w1_full[:, 256:].contiguous()
    y_split = ((x @ w1a) * torch.nn.functional.silu(x @ w1g)) @ w2

    max_abs = float((y_ref - y_split).abs().max().item())
    assert max_abs < 1e-5, f"split SwiGLU mismatch: {max_abs}"


def test_no_eager_ttnn_in_opt_and_no_private_strings():
    """Owned files must keep ttnn/autograd lazy in opt/spmd and contain zero private references."""
    lazy_ttnn = [
        REPO_ROOT / "tt_bio" / "rfd4" / "opt_fused.py",
        REPO_ROOT / "tt_bio" / "train" / "spmd_rfd4.py",
    ]
    all_owned = lazy_ttnn + [REPO_ROOT / "tt_bio" / "rfd4" / "autoencoder.py"]
    forbidden_tokens = (
        "pop" + "vax",
        "rlt1-" + "runner",
        "rlt_fast_" + "loader",
        "run_rlt1_" + "train",
    )

    for path in all_owned:
        src = path.read_text(encoding="utf-8")
        low = src.lower()
        for tok in forbidden_tokens:
            assert tok not in low, f"unexpected private token {tok!r} in {path}"

    for path in lazy_ttnn:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name != "ttnn", f"top-level import ttnn in {path}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert mod != "ttnn" and not mod.startswith("ttnn."), f"top-level from ttnn in {path}"
                assert "autograd" not in mod, f"top-level autograd import in {path}"


# ---------------------------------------------------------------------------
# Optional Tenstorrent device tests (skipped automatically if no TT device)
# ---------------------------------------------------------------------------

def _open_tt_device():
    try:
        import ttnn
    except Exception:
        pytest.skip("ttnn unavailable")
    if not os.path.exists("/dev/tenstorrent/0"):
        pytest.skip("no /dev/tenstorrent/0 device")
    return ttnn, ttnn.open_device(device_id=0)


@pytest.mark.parametrize("n_slices", [2, 4, 8])
def test_device_tree_reduce_dim1_bit_exact(n_slices: int):
    ttnn, dev = _open_tt_device()
    try:
        g = torch.Generator().manual_seed(100 + n_slices)
        x_pt = torch.randn(1, n_slices, 128, 128, generator=g, dtype=torch.float32)
        x_pt[:, 0] *= 1e3
        x_pt[:, -1] *= 1e-3
        ref = opt_fused.tree_reduce_dim1_ref(x_pt)

        x_tt = ttnn.from_torch(x_pt, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        assert opt_fused.tree_reduce_dim1_eligible(x_tt)
        y_tt = opt_fused.tree_reduce_dim1_f32(x_tt)
        y_pt = ttnn.to_torch(y_tt).to(torch.float32)

        assert torch.equal(y_pt, ref), f"max_diff={(y_pt - ref).abs().max().item()}"
        ttnn.deallocate(x_tt)
        ttnn.deallocate(y_tt)
    finally:
        ttnn.close_device(dev)


def test_device_tile_pack_unpack_roundtrip_bit_exact():
    ttnn, dev = _open_tt_device()
    try:
        torch.manual_seed(7)
        shapes = [(64, 128), (96, 128), (32, 128)]
        srcs_pt = [torch.randn(*s, dtype=torch.float32) for s in shapes]
        srcs_tt = [
            ttnn.from_torch(t, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
            for t in srcs_pt
        ]
        packed = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, 224, 128]),
            ttnn.float32,
            ttnn.TILE_LAYOUT,
            dev,
            ttnn.DRAM_MEMORY_CONFIG,
        )
        wt = 128 // 32
        entries = []
        off = 0
        for s, t in zip(shapes, srcs_tt):
            nt = (s[0] // 32) * wt
            entries.append((t, off, nt))
            off += nt
        entries.append((None, off, wt))  # 32-row zero tail

        assert opt_fused.tile_pack_unpack_eligible(packed, srcs_tt)
        opt_fused.gather_pack_tiles_f32(entries, packed)

        packed_pt = ttnn.to_torch(packed).to(torch.float32)
        assert torch.equal(packed_pt[0, 0, :64], srcs_pt[0])
        assert torch.equal(packed_pt[0, 0, 64:160], srcs_pt[1])
        assert torch.equal(packed_pt[0, 0, 160:192], srcs_pt[2])
        assert torch.equal(packed_pt[0, 0, 192:224], torch.zeros(32, 128, dtype=torch.float32))

        dsts_tt = [
            ttnn.allocate_tensor_on_device(
                ttnn.Shape(list(s)), ttnn.float32, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
            )
            for s in shapes
        ]
        scatter_entries = []
        off = 0
        for s, d in zip(shapes, dsts_tt):
            nt = (s[0] // 32) * wt
            scatter_entries.append((d, off, nt))
            off += nt
        opt_fused.scatter_unpack_tiles_f32(packed, scatter_entries)

        for ref, d in zip(srcs_pt, dsts_tt):
            got = ttnn.to_torch(d).to(torch.float32)
            assert torch.equal(got, ref)
            ttnn.deallocate(d)
        for s in srcs_tt:
            ttnn.deallocate(s)
        ttnn.deallocate(packed)
    finally:
        ttnn.close_device(dev)
