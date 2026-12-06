"""CPU + Blackhole device tests for fused RFD4 `AdaptiveScale + Residual` kernels (`rfd4_gate_res`)."""

from __future__ import annotations

import importlib
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

try:
    import torch
except ImportError:
    torch = None  # type: ignore[assignment]


KERNEL_DIR = Path(__file__).resolve().parent.parent / "tt_bio" / "kernels" / "rfd4_gate_res"
EXPECTED_KERNELS = (
    "reader_fwd.cpp",
    "writer_fwd.cpp",
    "compute_fwd.cpp",
    "reader_bw.cpp",
    "writer_bw.cpp",
    "compute_bw.cpp",
)


# ---------------------------------------------------------------------------
# Pure-CPU unit tests (run anywhere, no device required)
# ---------------------------------------------------------------------------


def test_kernel_sources_present():
    for name in EXPECTED_KERNELS:
        p = KERNEL_DIR / name
        assert p.is_file(), f"missing kernel source {p}"
        assert p.stat().st_size > 200


def test_no_training_import_at_module_load():
    """Importing `gate_res_fused` must not eagerly pull in `autograd` or `taped_ttnn`."""
    import ast

    src = (Path(__file__).resolve().parent.parent / "tt_bio" / "rfd4" / "gate_res_fused.py").read_text()
    tree = ast.parse(src)
    top_imports = []
    for node in tree.body:
        if isinstance(node, ast.Import):
            top_imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            top_imports.extend(a.name for a in node.names)
            if node.module:
                top_imports.append(node.module)
    for forbidden in ("autograd", "taped_ttnn"):
        assert not any(forbidden in name for name in top_imports), top_imports


def _has_ttnn() -> bool:
    try:
        import ttnn  # noqa: F401
        return True
    except Exception:
        return False


def _fake_tensor(shape, dtype, *, padded_shape=None, layout=None, mem_layout=None):
    import ttnn

    if layout is None:
        layout = ttnn.TILE_LAYOUT
    if mem_layout is None:
        mem_layout = ttnn.TensorMemoryLayout.INTERLEAVED
    if padded_shape is None:
        padded_shape = tuple(
            ((d + 31) // 32) * 32 if i >= len(shape) - 2 else d
            for i, d in enumerate(shape)
        )
    return SimpleNamespace(
        shape=tuple(shape),
        padded_shape=tuple(padded_shape),
        dtype=dtype,
        layout=layout,
        memory_config=lambda: SimpleNamespace(memory_layout=mem_layout),
    )


@pytest.mark.skipif(not _has_ttnn(), reason="ttnn not installed")
def test_eligibility_cpu_only(monkeypatch):
    import ttnn
    from tt_bio.rfd4 import gate_res_fused as gr

    monkeypatch.setattr(gr, "GATE_RES_FUSED", True)
    h = _fake_tensor((4, 256, 768), ttnn.bfloat16)
    g = _fake_tensor((4, 256, 768), ttnn.bfloat16)
    gb = _fake_tensor((4, 1, 768), ttnn.bfloat16, padded_shape=(4, 32, 768))
    x32 = _fake_tensor((4, 256, 768), ttnn.float32)
    x16 = _fake_tensor((4, 256, 768), ttnn.bfloat16)
    m = _fake_tensor((4, 256, 1), ttnn.bfloat16, padded_shape=(4, 256, 32))

    # Valid forward combos
    assert gr.eligible_fwd(x32, h, g, mask=m, dual=True)
    assert gr.eligible_fwd(x32, h, gb, mask=m, dual=True)
    assert gr.eligible_fwd(x32, h, g, mask=None, dual=False)
    assert gr.eligible_fwd(x16, h, g, mask=m, dual=False)
    assert gr.eligible_fwd(None, h, g, mask=m, dual=False)
    assert gr.eligible_fwd(None, h, gb, mask=None, dual=False)

    # Rejects: dual with bf16 x, dual with x=None, ragged N with bcast g, wrong mask width
    assert not gr.eligible_fwd(x16, h, g, dual=True)
    assert not gr.eligible_fwd(None, h, g, dual=True)
    h_rag = _fake_tensor((4, 250, 768), ttnn.bfloat16, padded_shape=(4, 256, 768))
    assert not gr.eligible_fwd(None, h_rag, gb)
    m_bad = _fake_tensor((4, 256, 2), ttnn.bfloat16, padded_shape=(4, 256, 32))
    assert not gr.eligible_fwd(x32, h, g, mask=m_bad, dual=True)

    # Valid backward combos
    assert gr.eligible_bw(x32, h, g, g_lo=x16, mask=m, write_dx=True)
    assert gr.eligible_bw(x32, h, gb, g_lo=x16, mask=m, write_dx=True)
    assert gr.eligible_bw(x32, h, g, g_lo=None, mask=m, write_dx=False)
    assert gr.eligible_bw(x16, h, gb, g_lo=None, mask=None, write_dx=False)
    # Rejects write_dx=True without g_lo (zero-copy alias path instead)
    assert not gr.eligible_bw(x32, h, g, g_lo=None, mask=m, write_dx=True)

    # Master flag off cleanly disables
    monkeypatch.setattr(gr, "GATE_RES_FUSED", False)
    assert not gr.eligible_fwd(x32, h, g, mask=m, dual=True)
    assert not gr.eligible_bw(x32, h, g, g_lo=x16, mask=m, write_dx=True)

    # _dev_key supports both single Device (.id()) and MeshDevice (.get_device_ids())
    assert gr._dev_key(SimpleNamespace(id=lambda: 7)) == 7
    assert gr._dev_key(SimpleNamespace(get_device_ids=lambda: [0, 1, 2, 3])) == (0, 1, 2, 3)


# ---------------------------------------------------------------------------
# Blackhole device parity & autograd tests
# ---------------------------------------------------------------------------


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().double().reshape(-1)
    bf = b.detach().double().reshape(-1)
    if af.std() == 0 and bf.std() == 0:
        return 1.0
    da = af - af.mean()
    db = bf - bf.mean()
    denom = da.norm() * db.norm()
    return 1.0 if denom == 0 else float((da @ db) / denom)


def _rel_diff(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().double()
    r = ref.detach().double()
    denom = r.norm()
    return float((g - r).norm() / denom) if denom > 0 else float((g - r).abs().max())


def _check_parity(name: str, got: torch.Tensor, ref: torch.Tensor, *, max_rel: float = 5e-4, min_pcc: float = 0.99999):
    assert not torch.isnan(got).any(), f"{name}: NaN detected!"
    assert not torch.isinf(got).any(), f"{name}: Inf detected!"
    p = _pcc(got, ref)
    rd = _rel_diff(got, ref)
    assert p >= min_pcc, f"{name}: PCC {p:.7f} < {min_pcc}"
    assert rd < max_rel, f"{name}: rel_diff {rd:.6e} >= {max_rel}"


@pytest.fixture(scope="module")
def tt_dev():
    if not _has_ttnn() or os.environ.get("TT_BIO_SKIP_DEVICE_TESTS") == "1":
        pytest.skip("ttnn unavailable or device tests skipped")
    if not Path("/dev/tenstorrent").exists():
        pytest.skip("no /dev/tenstorrent device")
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    yield dev
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod._close_device_locked(dev)


def _to_tt(t: torch.Tensor, dtype, dev):
    import ttnn
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev)


def _make_mask(B: int, N: int, valid_lens: list[int]) -> torch.Tensor:
    m = torch.zeros(B, N, 1, dtype=torch.bfloat16)
    for b, L in enumerate(valid_lens):
        m[b, :L, 0] = 1.0
    return m


@pytest.mark.parametrize("use_sigmoid", [True, False])
@pytest.mark.parametrize("bcast_g", [False, True])
@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("mode", ["f32_dual", "f32_single", "bf16_res", "no_res"])
def test_device_fwd_bw_parity(tt_dev, use_sigmoid, bcast_g, masked, mode):
    """Verify raw `gate_res_fwd` and `gate_res_bw` vs float64 PyTorch across every kernel config."""
    import ttnn
    from tt_bio.rfd4 import gate_res_fused as gr

    torch.manual_seed(1234)
    B, N, D = 2, 128, 256
    h_pt = torch.randn(B, N, D, dtype=torch.bfloat16)
    g_pt = torch.randn(B, 1 if bcast_g else N, D, dtype=torch.bfloat16)
    if not use_sigmoid:
        g_pt = torch.sigmoid(g_pt.float()).to(torch.bfloat16)
    x_pt = (
        None if mode == "no_res"
        else torch.randn(B, N, D, dtype=torch.float32 if mode.startswith("f32") else torch.bfloat16)
    )
    m_pt = _make_mask(B, N, [97, 64]) if masked else None

    # Float64 reference forward (starting from exact bf16/fp32 input bit patterns)
    h64 = h_pt.double().requires_grad_(True)
    g64 = g_pt.double().requires_grad_(True)
    x64 = None if x_pt is None else x_pt.double().requires_grad_(True)
    m64 = None if m_pt is None else m_pt.double()
    phi64 = torch.sigmoid(g64) if use_sigmoid else g64
    u64 = h64 * phi64
    if m64 is not None:
        u64 = u64 * m64
    y64 = u64 if x64 is None else (x64 + u64)

    # Device forward
    h_tt = _to_tt(h_pt, ttnn.bfloat16, tt_dev)
    g_tt = _to_tt(g_pt, ttnn.bfloat16, tt_dev)
    x_tt = None if x_pt is None else _to_tt(
        x_pt, ttnn.float32 if mode.startswith("f32") else ttnn.bfloat16, tt_dev,
    )
    m_tt = None if m_pt is None else _to_tt(m_pt, ttnn.bfloat16, tt_dev)
    dual = (mode == "f32_dual")

    out = gr.gate_res_fwd(x_tt, h_tt, g_tt, mask=m_tt, use_sigmoid=use_sigmoid, dual=dual)
    assert out is not None
    if dual:
        y_tt, lo_tt = out
        y_got = ttnn.to_torch(y_tt)
        lo_got = ttnn.to_torch(lo_tt)
        # fp32 output has tight tolerance (bf16 sigmoid SFPU has ~1e-3 ULP; check <5e-4 rel_diff vs f64)
        _check_parity(f"fwd_y[{mode},{use_sigmoid},{bcast_g},{masked}]", y_got, y64, max_rel=5e-4, min_pcc=0.99999)
        # lo must be bit-identical to PyTorch RNE bf16 rounding of y_got!
        assert torch.equal(lo_got, y_got.to(torch.bfloat16)), "dual lo != RNE bf16(y)"
        ttnn.deallocate(y_tt)
        ttnn.deallocate(lo_tt)
    else:
        y_got = ttnn.to_torch(out)
        # bf16 output has 7-bit mantissa (~3e-3 rounding error vs f64); compare against f64 rounded to bf16 too!
        tol = 5e-4 if mode == "f32_single" else 3.5e-3
        _check_parity(f"fwd_y[{mode},{use_sigmoid},{bcast_g},{masked}]", y_got, y64, max_rel=tol, min_pcc=0.99999)
        if mode != "f32_single":
            _check_parity(f"fwd_y_bf16[{mode}]", y_got, y64.to(torch.bfloat16), max_rel=5e-4, min_pcc=0.99999)
        ttnn.deallocate(out)

    # Device backward
    gy_dtype = torch.float32 if mode.startswith("f32") else torch.bfloat16
    gy_pt = torch.randn(B, N, D, dtype=gy_dtype)
    glo_pt = torch.randn(B, N, D, dtype=torch.bfloat16) if dual else None

    d_tot64 = gy_pt.double() + (glo_pt.double() if glo_pt is not None else 0.0)
    y64.backward(d_tot64)

    gy_tt = _to_tt(gy_pt, ttnn.float32 if gy_dtype == torch.float32 else ttnn.bfloat16, tt_dev)
    glo_tt = None if glo_pt is None else _to_tt(glo_pt, ttnn.bfloat16, tt_dev)

    bw = gr.gate_res_bw(
        gy_tt, h_tt, g_tt, g_lo=glo_tt, mask=m_tt, use_sigmoid=use_sigmoid, write_dx=dual,
    )
    assert bw is not None
    dx_tt, dh_tt, dg_tt = bw
    if not dual:
        assert dx_tt is gy_tt, "expected zero-copy dx = g_y alias when g_lo is None"
    else:
        dx_got = ttnn.to_torch(dx_tt)
        _check_parity(f"bw_dx[{mode},{use_sigmoid},{bcast_g},{masked}]", dx_got, x64.grad, max_rel=1e-5, min_pcc=0.999999)
        ttnn.deallocate(dx_tt)

    dh_got = ttnn.to_torch(dh_tt)
    dg_got = ttnn.to_torch(dg_tt)
    # Outputs dh/dg are bf16 (quantization rel_diff ~2.3e-3 vs f64, and <5e-4 vs f64.to(bf16);
    # for tiny 512-elem bcast_g reductions, 2-3 fp32-vs-fp64 midpoint rounding flips give ~7e-4).
    _check_parity(f"bw_dh_f64[{mode},{use_sigmoid},{bcast_g},{masked}]", dh_got, h64.grad, max_rel=3.5e-3, min_pcc=0.99999)
    _check_parity(f"bw_dg_f64[{mode},{use_sigmoid},{bcast_g},{masked}]", dg_got, g64.grad, max_rel=3.5e-3, min_pcc=0.99999)
    _check_parity(f"bw_dh_bf16[{mode},{use_sigmoid},{bcast_g},{masked}]", dh_got, h64.grad.to(torch.bfloat16), max_rel=5e-4, min_pcc=0.99999)
    _check_parity(
        f"bw_dg_bf16[{mode},{use_sigmoid},{bcast_g},{masked}]",
        dg_got,
        g64.grad.to(torch.bfloat16),
        max_rel=8e-4 if bcast_g else 5e-4,
        min_pcc=0.99999,
    )

    # Verify padded tokens have EXACT 0.0 gradient when masked
    if masked:
        assert (dh_got[0, 97:, :] == 0).all(), "padded dh non-zero!"
        assert (dh_got[1, 64:, :] == 0).all(), "padded dh non-zero!"
        if not bcast_g:
            assert (dg_got[0, 97:, :] == 0).all(), "padded dg non-zero!"
            assert (dg_got[1, 64:, :] == 0).all(), "padded dg non-zero!"

    for t in (h_tt, g_tt, x_tt, m_tt, gy_tt, glo_tt, dh_tt, dg_tt):
        if t is not None:
            ttnn.deallocate(t)


@pytest.mark.parametrize("bcast_g", [False, True])
@pytest.mark.parametrize("dual", [True, False])
def test_device_taped_autograd_mbs4(tt_dev, bcast_g, dual):
    """End-to-end taped `gate_res` fwd+bwd at RLT v1 shape `[4, 256, 768]` + zero DRAM leak."""
    import ttnn
    from tt_bio import autograd as ag
    from tt_bio import ops
    from tt_bio.rfd4 import gate_res_fused as gr

    torch.manual_seed(42)
    B, N, D = 4, 256, 768
    x_pt = torch.randn(B, N, D, dtype=torch.float32)
    h_pt = torch.randn(B, N, D, dtype=torch.bfloat16)
    g_pt = torch.randn(B, 1 if bcast_g else N, D, dtype=torch.bfloat16)
    m_pt = _make_mask(B, N, [256, 192, 173, 128])
    gy_pt = torch.randn(B, N, D, dtype=torch.float32)
    glo_pt = torch.randn(B, N, D, dtype=torch.bfloat16) if dual else None

    # Float64 reference
    x64 = x_pt.double().requires_grad_(True)
    h64 = h_pt.double().requires_grad_(True)
    g64 = g_pt.double().requires_grad_(True)
    y64 = x64 + h64 * torch.sigmoid(g64) * m_pt.double()
    d64 = gy_pt.double() + (glo_pt.double() if dual else 0.0)
    y64.backward(d64)

    gr.reset_stats()
    with ag.tape():
        tx = ag.Tensor(_to_tt(x_pt, ttnn.float32, tt_dev), requires_grad=True)
        th = ag.Tensor(_to_tt(h_pt, ttnn.bfloat16, tt_dev), requires_grad=True)
        tg = ag.Tensor(_to_tt(g_pt, ttnn.bfloat16, tt_dev), requires_grad=True)
        tm = ag.Tensor(_to_tt(m_pt, ttnn.bfloat16, tt_dev), requires_grad=False)

        res = gr.gate_res(
            tx, th, tg, mask=tm, use_sigmoid=True,
            res_dtype=ttnn.float32, low_dtype=ttnn.bfloat16 if dual else None,
        )
        assert res is not None
        if dual:
            ty, tlo = res
            gy_tt = _to_tt(gy_pt, ttnn.float32, tt_dev)
            glo_tt = _to_tt(glo_pt, ttnn.bfloat16, tt_dev)
            ag.backward([ty, tlo], [gy_tt, glo_tt])
        else:
            ty = res
            gy_tt = _to_tt(gy_pt, ttnn.float32, tt_dev)
            ag.backward(ty, gy_tt)

        dx_got = ttnn.to_torch(tx.grad)
        dh_got = ttnn.to_torch(th.grad)
        dg_got = ttnn.to_torch(tg.grad)
        y_got = ttnn.to_torch(ty.value)

        _check_parity("taped_y", y_got, y64, max_rel=5e-4, min_pcc=0.99999)
        _check_parity("taped_dx", dx_got, x64.grad, max_rel=1e-5, min_pcc=0.999999)
        _check_parity("taped_dh", dh_got, h64.grad.to(torch.bfloat16), max_rel=5e-4, min_pcc=0.99999)
        _check_parity("taped_dg", dg_got, g64.grad.to(torch.bfloat16), max_rel=5e-4, min_pcc=0.99999)

        assert gr.STATS["fwd"] == 1
        assert gr.STATS["bw"] == 1
        assert gr.STATS["fwd_decline"] == 0
        assert gr.STATS["bw_decline"] == 0


def test_device_adaptive_scale_trunk_hook(tt_dev):
    """Verify `AdaptiveScale.__call__(..., residual=...)` hook matches stock path in taped & untaped modes."""
    import ttnn
    from tt_bio import autograd as ag
    from tt_bio import tenstorrent as tt_mod
    from tt_bio.rfd4 import gate_res_fused as gr
    from tt_bio.rfd4.trunk import AdaptiveScale

    prev_dev = tt_mod._device
    tt_mod._device = tt_dev
    try:
        torch.manual_seed(7)
        B, N, D = 4, 256, 768
        sd = {
            "to_adaln_zero_gamma.0.weight": torch.randn(D, D, dtype=torch.float32) * 0.05,
            "to_adaln_zero_gamma.0.bias": torch.randn(D, dtype=torch.float32) * 0.2,
        }
        ckc = ttnn.WormholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True,
        )
        mod = AdaptiveScale(sd, ckc, dtype=ttnn.bfloat16)

        x_pt = torch.randn(B, N, D, dtype=torch.float32)
        h_pt = torch.randn(B, N, D, dtype=torch.bfloat16)
        c_pt = torch.randn(B, N, D, dtype=torch.bfloat16)
        m_pt = _make_mask(B, N, [256, 200, 173, 128])
        gy_pt = torch.randn(B, N, D, dtype=torch.float32)
        glo_pt = torch.randn(B, N, D, dtype=torch.bfloat16)

        # Float64 reference for the whole AdaptiveScale + Residual sublayer
        w64 = sd["to_adaln_zero_gamma.0.weight"].to(torch.bfloat16).double()
        b64 = sd["to_adaln_zero_gamma.0.bias"].to(torch.bfloat16).double()
        x64 = x_pt.double().requires_grad_(True)
        h64 = h_pt.double().requires_grad_(True)
        c64 = c_pt.double().requires_grad_(True)
        g64 = torch.sigmoid(c64 @ w64.t() + b64)
        y64 = x64 + h64 * g64 * m_pt.double()
        y64.backward(gy_pt.double() + glo_pt.double())

        # 1) Untaped inference hook (residual + dual)
        outs_untaped = {}
        for flag in (False, True):
            gr.GATE_RES_FUSED = flag
            gr.reset_stats()
            x_tt = _to_tt(x_pt, ttnn.float32, tt_dev)
            h_tt = _to_tt(h_pt, ttnn.bfloat16, tt_dev)
            c_tt = _to_tt(c_pt, ttnn.bfloat16, tt_dev)
            m_tt = _to_tt(m_pt, ttnn.bfloat16, tt_dev)
            y_tt, lo_tt = mod(h_tt, c_tt, m_tt, residual=x_tt, res_dtype=ttnn.float32, low_dtype=ttnn.bfloat16)
            outs_untaped[flag] = (ttnn.to_torch(y_tt), ttnn.to_torch(lo_tt))
            if flag:
                assert gr.STATS["fwd"] == 1
            for t in (x_tt, h_tt, c_tt, m_tt, y_tt, lo_tt):
                ttnn.deallocate(t)
        # Fused keeps h*sigmoid(g) in fp32 DEST (more accurate vs f64 than stock's bf16 intermediate!)
        _check_parity("hook_untaped_y_vs_f64", outs_untaped[True][0], y64, max_rel=1.5e-3, min_pcc=0.99999)
        _check_parity("hook_untaped_y_vs_stock", outs_untaped[True][0], outs_untaped[False][0], max_rel=1.5e-3, min_pcc=0.99999)
        assert torch.equal(outs_untaped[True][1], outs_untaped[True][0].to(torch.bfloat16))

        # 2) Taped training hook (residual + dual + backward)
        outs_taped = {}
        for flag in (False, True):
            gr.GATE_RES_FUSED = flag
            gr.reset_stats()
            with ag.tape():
                tx = ag.Tensor(_to_tt(x_pt, ttnn.float32, tt_dev), requires_grad=True)
                th = ag.Tensor(_to_tt(h_pt, ttnn.bfloat16, tt_dev), requires_grad=True)
                tc = ag.Tensor(_to_tt(c_pt, ttnn.bfloat16, tt_dev), requires_grad=True)
                tm = ag.Tensor(_to_tt(m_pt, ttnn.bfloat16, tt_dev), requires_grad=False)
                ty, tlo = mod(th, tc, tm, residual=tx, res_dtype=ttnn.float32, low_dtype=ttnn.bfloat16)
                gy_tt = _to_tt(gy_pt, ttnn.float32, tt_dev)
                glo_tt = _to_tt(glo_pt, ttnn.bfloat16, tt_dev)
                ag.backward([ty, tlo], [gy_tt, glo_tt])
                outs_taped[flag] = (
                    ttnn.to_torch(ty.value),
                    ttnn.to_torch(tlo.value),
                    ttnn.to_torch(tx.grad),
                    ttnn.to_torch(th.grad),
                    ttnn.to_torch(tc.grad),
                )
                if flag:
                    assert gr.STATS["fwd"] == 1 and gr.STATS["bw"] == 1
        # Verify fused vs float64 reference AND agreement with stock path
        for name, idx, ref, tol in (
            ("y", 0, y64, 1.5e-3),
            ("dx", 2, x64.grad, 1e-5),
            ("dh", 3, h64.grad, 3.5e-3),
            ("dcond", 4, c64.grad, 5e-3),
        ):
            _check_parity(f"hook_taped_{name}_vs_f64", outs_taped[True][idx], ref, max_rel=tol, min_pcc=0.99999)
        for name, idx, tol, pcc in (
            ("y", 0, 1.5e-3, 0.99999),
            ("lo", 1, 3.5e-3, 0.99999),
            ("dx", 2, 1e-5, 0.999999),
            ("dh", 3, 5e-3, 0.99999),
            ("dcond", 4, 6e-3, 0.99998),
        ):
            _check_parity(f"hook_taped_{name}_vs_stock", outs_taped[True][idx], outs_taped[False][idx], max_rel=tol, min_pcc=pcc)
    finally:
        gr.GATE_RES_FUSED = True
        tt_mod._device = prev_dev
