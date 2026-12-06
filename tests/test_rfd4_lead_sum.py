"""CPU contract tests and on-device Blackhole parity + zero-DRAM-leak tests
for `tt_bio.lead_sum` (`lead_sum` 2D + `sum_leading`) and `tt_bio/kernels/rne_add/*`.

Run CPU tests with `pytest tests/test_rfd4_lead_sum.py`, or run the full on-device
suite directly with `python3 tests/test_rfd4_lead_sum.py` (or
`TT_BIO_TEST_DEVICE=1 pytest tests/test_rfd4_lead_sum.py`).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path
from types import SimpleNamespace

try:
    import pytest
except ImportError:  # pragma: no cover - standalone container run without pytest
    pytest = None  # type: ignore[assignment]

try:
    import torch
except ImportError:  # pragma: no cover - bare system python without torch
    torch = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_ROOT = REPO_ROOT / "tt_bio" / "kernels"

EXPECTED_KERNEL_FILES = {
    "lead_sum": (
        "reader_lead_sum.cpp",
        "compute_lead_sum.cpp",
        "reader_lead_sum_2d.cpp",
        "compute_lead_sum_2d.cpp",
        "writer_lead_sum_2d.cpp",
    ),
    "rne_add": (
        "reader_rne_add.cpp",
        "compute_rne_add.cpp",
        "writer_rne_add.cpp",
    ),
}


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.double().reshape(-1)
    bf = b.double().reshape(-1)
    af = af - af.mean()
    bf = bf - bf.mean()
    denom = af.norm() * bf.norm()
    if float(denom) == 0.0:
        return 1.0 if torch.allclose(a.double(), b.double()) else 0.0
    return float((af @ bf) / denom)


# ---------------------------------------------------------------------------
# CPU contract & unit tests (never open a TT device)
# ---------------------------------------------------------------------------

def test_expected_kernel_files_exist() -> None:
    for subdir, names in EXPECTED_KERNEL_FILES.items():
        for name in names:
            p = KERNELS_ROOT / subdir / name
            assert p.is_file(), f"missing kernel source: {p}"


def test_lead_sum_has_no_top_level_autograd_import() -> None:
    src = (REPO_ROOT / "tt_bio" / "lead_sum.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    for node in tree.body:
        if isinstance(node, ast.Import):
            for alias in node.names:
                assert "autograd" not in alias.name, f"top-level autograd import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert "autograd" not in mod, f"top-level autograd import from: {mod}"
            for alias in node.names:
                assert alias.name != "autograd", "top-level `from ... import autograd`"


def test_dev_key_handles_single_and_mesh_device() -> None:
    from tt_bio import lead_sum as ls

    single = SimpleNamespace(id=lambda: 7)
    mesh = SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])
    fallback = object()

    assert ls._dev_key(single) == 7
    assert ls._dev_key(mesh) == (0, 1, 2, 3)
    assert isinstance(ls._dev_key(fallback), int)
    assert ls._dev_key(single) != ls._dev_key(mesh)


def test_choose_p_invariants() -> None:
    from tt_bio import lead_sum as ls

    cases = [
        (1, 24, 120),
        (4, 24, 120),
        (8, 24, 120),
        (32, 24, 120),
        (32, 64, 120),
        (120, 12, 120),
        (120, 16, 120),
        (120, 24, 120),
        (2048, 12, 120),
        (2048, 1, 120),
        (16, 128, 120),
    ]
    for rows, T, n_grid in cases:
        P = ls._choose_p(rows, T, n_grid)
        assert 1 <= P <= ls._MAX_P
        if P > 1:
            assert P * T <= n_grid
            assert rows // P >= 2
    # Small rows with ample columns avoid Phase-2 semaphore overhead.
    assert ls._choose_p(8, 24, 120) == 1
    # Hot 2D cases fan out across the full 12x10 grid.
    assert ls._choose_p(120, 12, 120) == 10
    assert ls._choose_p(32, 24, 120) == 5
    assert ls._choose_p(2048, 12, 120) == 10


def test_pack_u8_lut_roundtrip() -> None:
    from tt_bio import lead_sum as ls

    vals = [1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14]
    words = ls._pack_u8_lut(vals)
    assert len(words) == 4
    unpacked = [(words[i >> 2] >> ((i & 3) * 8)) & 0xFF for i in range(len(vals))]
    assert unpacked == vals


def test_rne_add_kernel_optimizations_present() -> None:
    comp = (KERNELS_ROOT / "rne_add" / "compute_rne_add.cpp").read_text(encoding="utf-8")
    writ = (KERNELS_ROOT / "rne_add" / "writer_rne_add.cpp").read_text(encoding="utf-8")
    assert "add_rne_bf16_fused" in comp
    assert "noc_async_writes_flushed();" in writ
    assert "noc_async_write_barrier();" in writ


# ---------------------------------------------------------------------------
# On-device Blackhole parity & zero-DRAM-leak tests
# ---------------------------------------------------------------------------

def _device_tests_enabled() -> bool:
    return os.environ.get("TT_BIO_TEST_DEVICE", "0") == "1"


def _run_device_suite(dev) -> None:
    import ttnn
    import tt_bio.lead_sum as ls
    import tt_bio.rne_add as ra

    ls.clear_cache()
    ls.reset_stats()

    def to_dev(t: torch.Tensor, dt):
        return ttnn.from_torch(
            t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    torch.manual_seed(1234)

    # 1. lead_sum(x, pairwise=False) vs float64 PyTorch across hot + edge shapes
    for shp in [
        (120, 1, 384),
        (120, 1, 512),
        (120, 1, 768),
        (32, 1, 768),
        (8, 1, 768),
        (27, 4, 288, 288),
        (16, 1, 4096),  # T=128 > 120 cores (num_out=2 on some cores)
    ]:
        xt = torch.randn(*shp, dtype=torch.float32)
        x = to_dev(xt, ttnn.float32)
        y = ls.lead_sum(x, pairwise=False)
        got = ttnn.to_torch(y).float()
        ref = xt.double().sum(dim=0, keepdim=True)
        assert not torch.isnan(got).any() and not torch.isinf(got).any(), f"NaN/Inf in lead_sum {shp}"
        pcc = _pcc(got, ref)
        rel = float((got.double() - ref).norm() / ref.norm().clamp_min(1e-12))
        assert pcc >= 0.999999 and rel < 1e-5, f"lead_sum {shp}: pcc={pcc} rel={rel}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)

    # 2. lead_sum(x, pairwise=True) bit-exact halving tree parity
    for G in (8, 32, 64):
        xt = torch.randn(G, 1, 256, dtype=torch.float32)
        x = to_dev(xt, ttnn.float32)
        assert ls.pair_eligible(x)
        y = ls.lead_sum(x, pairwise=True)
        got = ttnn.to_torch(y).float()
        cur = xt.clone()
        while cur.shape[0] > 1:
            half = cur.shape[0] // 2
            cur = cur[:half] + cur[half:]
        assert torch.equal(got, cur), f"pairwise=True mismatch for G={G}"
        ttnn.deallocate(y)
        ttnn.deallocate(x)

    # 3. sum_leading vs float64 PyTorch across hot, ragged, rows=1, T>120, all dtypes & out_shapes
    sl_cases = [
        ((4, 256, 768), (768,), ttnn.bfloat16, ttnn.bfloat16),
        ((4, 256, 768), (1, 768), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 768), (768,), ttnn.float32, ttnn.float32),
        ((4, 256, 768), (768,), ttnn.float32, ttnn.bfloat16),
        ((4, 256, 256, 384), (384,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 256, 384), (1, 1, 1, 384), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 256, 384), (384,), ttnn.float32, ttnn.float32),
        ((1, 256, 768), (768,), ttnn.bfloat16, ttnn.bfloat16),
        ((1, 256, 256, 384), (384,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 128), (128,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 256), (256,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 384), (384,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 1408), (1408,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 2048), (2048,), ttnn.bfloat16, ttnn.float32),
        ((4, 256, 4096), (4096,), ttnn.bfloat16, ttnn.float32),  # T=128 > 120
        ((1, 32, 768), (768,), ttnn.bfloat16, ttnn.float32),     # rows=1
        ((3, 50, 768), (768,), ttnn.bfloat16, ttnn.float32),     # ragged H>32, rem=18
        ((3, 45, 384), (384,), ttnn.float32, ttnn.float32),      # ragged H>32, rem=13
        ((2, 13, 256), (256,), ttnn.bfloat16, ttnn.bfloat16),    # ragged H<16, rem=13
        ((1, 1, 384), (384,), ttnn.bfloat16, ttnn.float32),      # ragged H=1, rows=1
    ]
    for shp, oshp, idt, odt in sl_cases:
        tdt = torch.bfloat16 if idt == ttnn.bfloat16 else torch.float32
        xt = torch.randn(*shp, dtype=tdt)
        x = to_dev(xt, idt)
        assert ls.sum_leading_eligible(x, oshp, out_dtype=odt), f"ineligible: {shp} {oshp}"
        y = ls.sum_leading(x, oshp, out_dtype=odt)
        got = ttnn.to_torch(y)
        assert tuple(got.shape) == oshp, f"shape mismatch: {got.shape} vs {oshp}"
        ref = xt.double().reshape(-1, shp[-1]).sum(dim=0).reshape(oshp)
        assert not torch.isnan(got).any() and not torch.isinf(got).any(), f"NaN/Inf in sum_leading {shp}"
        pcc = _pcc(got, ref)
        min_pcc = 0.999999 if odt == ttnn.float32 else 0.99999
        assert pcc >= min_pcc, f"sum_leading {shp} {idt}->{odt}: pcc={pcc} < {min_pcc}"
        # Verify non-row-0 tile padding is exact 0.0 via 2D broadcast add with zeros.
        z = to_dev(torch.zeros(32, shp[-1], dtype=torch.float32 if odt == ttnn.float32 else torch.bfloat16), odt)
        bcast = ttnn.add(z, y)
        b_t = ttnn.to_torch(bcast)
        assert torch.allclose(b_t, got.reshape(1, -1).expand(32, -1), atol=0.0, rtol=0.0), (
            f"non-zero padding leaked into broadcast for {shp} {oshp}"
        )
        ttnn.deallocate(bcast)
        ttnn.deallocate(z)
        ttnn.deallocate(y)
        ttnn.deallocate(x)

    # 4. rne_add bit-exact parity (random, 256x ratio, and real half-ULP ties)
    n = 4 * 64 * 128
    base = torch.randint(0, 64, (n,), dtype=torch.int32)
    signs = torch.where(torch.randint(0, 2, (n,)) == 0, 1.0, -1.0)
    cases = [
        ("rand", torch.randn(4, 64, 128, dtype=torch.bfloat16), torch.randn(4, 64, 128, dtype=torch.bfloat16)),
        ("256x", torch.randn(4, 64, 128, dtype=torch.bfloat16) * 256.0, torch.randn(4, 64, 128, dtype=torch.bfloat16)),
        (
            "ties",
            (signs * (1.0 + base.float() * (2.0 ** -7))).to(torch.bfloat16).reshape(4, 64, 128),
            (signs * (2.0 ** -8)).to(torch.bfloat16).reshape(4, 64, 128),
        ),
    ]
    for name, a_bf, b_bf in cases:
        da, db = to_dev(a_bf, ttnn.bfloat16), to_dev(b_bf, ttnn.bfloat16)
        o_rne = ra.rne_add(da, db)
        assert torch.equal(ttnn.to_torch(o_rne), (a_bf.double() + b_bf.double()).to(torch.bfloat16)), f"rne_add {name}"
        ttnn.deallocate(o_rne)

        m_bf = (torch.randint(0, 2, (64, 128)).float() * 1.25).to(torch.bfloat16)
        dm = to_dev(m_bf, ttnn.bfloat16)
        o_msk = ra.rne_add_masked(da, db, dm)
        ref_msk = (a_bf.double() + (b_bf.double() * m_bf.double()).to(torch.bfloat16).double()).to(torch.bfloat16)
        assert torch.equal(ttnn.to_torch(o_msk), ref_msk), f"rne_add_masked {name}"
        ttnn.deallocate(o_msk)
        ttnn.deallocate(dm)

        a_f32 = a_bf.float() + (0.0 if name == "ties" else torch.randn_like(a_bf.float()) * 1e-4)
        da32 = to_dev(a_f32, ttnn.float32)
        o32, o16 = ra.residual_dual(da32, db)
        r32 = a_f32 + b_bf.float()
        r16 = r32.to(torch.bfloat16)
        assert torch.equal(ttnn.to_torch(o32), r32), f"residual_dual f32 {name}"
        assert torch.equal(ttnn.to_torch(o16), r16), f"residual_dual bf16 {name}"
        ttnn.deallocate(o32)
        ttnn.deallocate(o16)

        ow = ra.widen_add(da32, db)
        ornd = ra.round_add(da32, db)
        assert torch.equal(ttnn.to_torch(ow), r32), f"widen_add {name}"
        assert torch.equal(ttnn.to_torch(ornd), r16), f"round_add {name}"
        ttnn.deallocate(ow)
        ttnn.deallocate(ornd)
        ttnn.deallocate(da32)
        ttnn.deallocate(da)
        ttnn.deallocate(db)

    # 5. 15-iteration steady-state 0 B/bank DRAM leak check via ttnn.get_memory_view
    x_ls = to_dev(torch.randn(120, 1, 384, dtype=torch.float32), ttnn.float32)
    x_sl_p = to_dev(torch.randn(4, 256, 768, dtype=torch.bfloat16), ttnn.bfloat16)
    x_sl_1 = to_dev(torch.randn(1, 256, 768, dtype=torch.bfloat16), ttnn.bfloat16)
    a_du = to_dev(torch.randn(4, 256, 768, dtype=torch.float32), ttnn.float32)
    b_du = to_dev(torch.randn(4, 256, 768, dtype=torch.bfloat16), ttnn.bfloat16)

    def _one_iter():
        y1 = ls.lead_sum(x_ls)
        y2 = ls.sum_leading(x_sl_p, (768,), out_dtype=ttnn.bfloat16)
        y3 = ls.sum_leading(x_sl_1, (768,), out_dtype=ttnn.bfloat16)
        d32, d16 = ra.residual_dual(a_du, b_du)
        ttnn.synchronize_device(dev)
        ttnn.deallocate(y1)
        ttnn.deallocate(y2)
        ttnn.deallocate(y3)
        ttnn.deallocate(d32)
        ttnn.deallocate(d16)

    # Warmup (populates caches & allocates any steady-state buffers)
    for _ in range(3):
        _one_iter()
    ttnn.synchronize_device(dev)
    mv0 = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    used0 = int(mv0.total_bytes_allocated_per_bank)

    for _ in range(15):
        _one_iter()
    ttnn.synchronize_device(dev)
    mv1 = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    used1 = int(mv1.total_bytes_allocated_per_bank)
    assert used1 == used0, f"DRAM leak over 15 iters: {used1 - used0} B/bank ({used0} -> {used1})"

    for t in (x_ls, x_sl_p, x_sl_1, a_du, b_du):
        ttnn.deallocate(t)


if pytest is not None:
    @pytest.mark.skipif(not _device_tests_enabled(), reason="set TT_BIO_TEST_DEVICE=1 for on-device test")
    def test_device_parity_and_zero_dram_leak() -> None:
        import ttnn

        from tt_bio.main import ensure_p300_mesh_descriptor
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod.cleanup()
        ensure_p300_mesh_descriptor()
        dev = ttnn.open_device(device_id=0)
        try:
            _run_device_suite(dev)
        finally:
            from tt_bio import tenstorrent as _tt_mod
            _tt_mod._close_device_locked(dev)


if __name__ == "__main__":
    test_expected_kernel_files_exist()
    test_lead_sum_has_no_top_level_autograd_import()
    test_dev_key_handles_single_and_mesh_device()
    test_choose_p_invariants()
    test_pack_u8_lut_roundtrip()
    test_rne_add_kernel_optimizations_present()
    print("CPU contract tests: PASS", flush=True)

    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        _run_device_suite(dev)
        print("Device parity + 15-iter 0 B/bank DRAM leak suite: PASS", flush=True)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
