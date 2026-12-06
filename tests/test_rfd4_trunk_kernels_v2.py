"""CPU contract tests and on-device Blackhole v2 parity + zero-DRAM-leak tests
for all five upgraded RFD4 trunk C++ kernel families:

  1. `tt_bio.rms_adaln` (`tt_bio/kernels/rms_adaln/*`)
  2. `tt_bio.rfd4.attn_fused` (`tt_bio/kernels/rfd4_attn/*`)
  3. `tt_bio.rfd4.gate_res_fused` (`tt_bio/kernels/rfd4_gate_res/*`)
  4. `tt_bio.rfd4.swiglu_fused` (`tt_bio/kernels/rfd4_swiglu/*`)
  5. `tt_bio.rfd4.rope_qkv_fused` (`tt_bio/kernels/rfd4_rope_qkv/*`)

Run CPU tests with `pytest tests/test_rfd4_trunk_kernels_v2.py`, or run the full
on-device suite directly with `python3 tests/test_rfd4_trunk_kernels_v2.py` (or
`TT_BIO_TEST_DEVICE=1 pytest tests/test_rfd4_trunk_kernels_v2.py`).
"""

from __future__ import annotations

import ast
import os
from pathlib import Path

try:
    import pytest
except ImportError:  # pragma: no cover - standalone container run without pytest
    pytest = None  # type: ignore[assignment]

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
KERNELS_ROOT = REPO_ROOT / "tt_bio" / "kernels"

EXPECTED_KERNEL_FILES: dict[str, tuple[str, ...]] = {
    "rms_adaln": (
        "rms_adaln_sfpu.hpp",
        "reader_fwd.cpp",
        "compute_fwd.cpp",
        "writer_fwd.cpp",
        "reader_bw.cpp",
        "compute_bw.cpp",
        "writer_bw.cpp",
    ),
    "rfd4_attn": (
        "attn_sfpu.hpp",
        "reader_fwd.cpp",
        "compute_fwd.cpp",
        "writer_fwd.cpp",
        "reader_bw.cpp",
        "compute_bw.cpp",
        "writer_bw.cpp",
    ),
    "rfd4_gate_res": (
        "gate_res_sfpu.hpp",
        "reader_fwd.cpp",
        "compute_fwd.cpp",
        "writer_fwd.cpp",
        "reader_bw.cpp",
        "compute_bw.cpp",
        "writer_bw.cpp",
    ),
    "rfd4_swiglu": (
        "swiglu_sfpu.hpp",
        "work_slice.hpp",
        "reader_fwd.cpp",
        "compute_fwd.cpp",
        "writer_fwd.cpp",
        "reader_bw.cpp",
        "compute_bw.cpp",
        "writer_bw.cpp",
    ),
    "rfd4_rope_qkv": (
        "rope_qkv_sfpu.hpp",
        "reader_qkv_fwd.cpp",
        "compute_qkv_fwd.cpp",
        "writer_qkv_fwd.cpp",
        "reader_qkv_bw.cpp",
        "compute_qkv_bw.cpp",
        "writer_qkv_bw.cpp",
        "reader_dual_sum.cpp",
        "compute_dual_sum.cpp",
        "writer_dual_sum.cpp",
        "reader_merge_gate_fwd.cpp",
        "compute_merge_gate_fwd.cpp",
        "writer_merge_gate_fwd.cpp",
        "reader_merge_gate_bw.cpp",
        "compute_merge_gate_bw.cpp",
        "writer_merge_gate_bw.cpp",
    ),
}

HOST_MODULES: tuple[Path, ...] = (
    REPO_ROOT / "tt_bio" / "rms_adaln.py",
    REPO_ROOT / "tt_bio" / "rfd4" / "attn_fused.py",
    REPO_ROOT / "tt_bio" / "rfd4" / "gate_res_fused.py",
    REPO_ROOT / "tt_bio" / "rfd4" / "swiglu_fused.py",
    REPO_ROOT / "tt_bio" / "rfd4" / "rope_qkv_fused.py",
)


def _pcc(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    gc = g - g.mean()
    rc = r - r.mean()
    denom = float(gc.norm() * rc.norm())
    if denom == 0.0:
        return 1.0 if float(gc.norm()) == 0.0 and float(rc.norm()) == 0.0 else 0.0
    return float((gc * rc).sum() / denom)


def _assert_finite(name: str, t: torch.Tensor) -> None:
    assert torch.isfinite(t).all(), f"{name} contains NaN/Inf"


# ---------------------------------------------------------------------------
# Pure-CPU contract tests
# ---------------------------------------------------------------------------


def test_all_v2_kernel_sources_and_headers_packaged():
    pyproject = (REPO_ROOT / "pyproject.toml").read_text()
    assert "kernels/**/*.cpp" in pyproject
    assert "kernels/**/*.hpp" in pyproject
    for fam, files in EXPECTED_KERNEL_FILES.items():
        fam_dir = KERNELS_ROOT / fam
        assert fam_dir.is_dir(), f"missing kernel directory {fam_dir}"
        for fname in files:
            p = fam_dir / fname
            assert p.is_file() and p.stat().st_size > 200, f"missing/empty kernel source {p}"


def test_no_eager_autograd_import_in_v2_host_modules():
    for path in HOST_MODULES:
        tree = ast.parse(path.read_text())
        top_imports: list[str] = []
        for node in tree.body:
            if isinstance(node, ast.Import):
                top_imports.extend(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top_imports.append(node.module)
                top_imports.extend(a.name for a in node.names)
        for forbidden in ("autograd", "taped_ttnn"):
            assert not any(forbidden in name for name in top_imports), (path, top_imports)


def test_minimax_exp_sigmoid_precision_float64():
    """Verify the degree-6 minimax exp(-|g|) + 1-NR sigmoid used in gate_res_sfpu.hpp / rope_qkv_sfpu.hpp."""
    g = torch.cat([
        torch.linspace(-88.0, 88.0, 20001, dtype=torch.float32),
        torch.tensor([0.0, -0.0, -1e-6, 1e-6, -10.0, 10.0, -40.0, 40.0, -88.0, 88.0], dtype=torch.float32),
    ])
    ax = torch.clamp(g.abs(), max=88.0)
    k = torch.floor(ax * (1.4426950408889634) + 0.5)
    r = ax - k * 0.6931471824645996
    p = torch.full_like(r, 0.0013888889)
    p = p * r + (-0.0083333338)
    p = p * r + 0.0416666679
    p = p * r + (-0.1666666716)
    p = p * r + 0.5
    p = p * r + (-1.0)
    p = p * r + 1.0
    e = torch.ldexp(p, (-k).to(torch.int32))
    denom = 1.0 + e
    # 1-NR reciprocal starting from fp32 approximation
    y0 = 1.0 / denom
    y = y0 * (2.0 - denom * y0)
    sig = torch.where(g < 0.0, e * y, y)
    ref = torch.sigmoid(g.double()).float()
    _assert_finite("minimax_sigmoid", sig)
    max_err = (sig - ref).abs().max().item()
    assert max_err < 2e-6, f"minimax sigmoid max_err={max_err}"


# ---------------------------------------------------------------------------
# On-device Blackhole parity & zero-DRAM-leak tests
# ---------------------------------------------------------------------------


def _device_tests_enabled() -> bool:
    if os.environ.get("TT_BIO_TEST_DEVICE", "0") != "1":
        return False
    try:
        import ttnn  # noqa: F401
        return True
    except Exception:
        return False


def _to_tt(dev, x: torch.Tensor, dtype):
    import ttnn
    return ttnn.from_torch(
        x.to(torch.bfloat16 if dtype == ttnn.bfloat16 else torch.float32),
        dtype=dtype,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _from_tt(t) -> torch.Tensor:
    import ttnn
    return ttnn.to_torch(t).float()


def _dram_used_bytes(dev) -> int:
    import ttnn
    mv = ttnn.get_memory_view(dev, ttnn.BufferType.DRAM)
    return int(mv.total_bytes_allocated_per_bank)


def _run_device_rms_adaln(dev) -> None:
    import ttnn
    from tt_bio import rms_adaln as RA

    torch.manual_seed(101)
    for B, N, D in ((4, 256, 768), (1, 256, 768), (2, 130, 768)):
        x_t = torch.randn(B, N, D, dtype=torch.bfloat16)
        g_t = torch.randn(B, N, D, dtype=torch.bfloat16) * 2.0
        b_t = torch.randn(B, N, D, dtype=torch.bfloat16) * 0.2
        dy_t = torch.randn(B, N, D, dtype=torch.bfloat16)
        # Zero-masked tail rows must produce exact zeros
        x_t[:, -17:, :] = 0.0
        b_t[:, -17:, :] = 0.0
        dy_t[:, -17:, :] = 0.0

        # Reference in float64: rms_norm(x, eps) * sigmoid(g_pre) + beta
        x64 = x_t.double().requires_grad_(True)
        g64 = g_t.double().requires_grad_(True)
        b64 = b_t.double().requires_grad_(True)
        rstd = torch.rsqrt(x64.pow(2).mean(dim=-1, keepdim=True) + 1e-5)
        y64 = (x64 * rstd) * torch.sigmoid(g64) + b64
        (y64 * dy_t.double()).sum().backward()

        tx = _to_tt(dev, x_t, ttnn.bfloat16)
        tg = _to_tt(dev, g_t, ttnn.bfloat16)
        tb = _to_tt(dev, b_t, ttnn.bfloat16)
        tdy = _to_tt(dev, dy_t, ttnn.bfloat16)

        y = RA.rms_adaln(tx, tg, tb, eps=1e-5)
        dx, dg = RA.rms_adaln_bw(tdy, tx, tg, eps=1e-5)
        assert y is not None and dx is not None
        yg, dxg, dgg = _from_tt(y)[:B, :N, :D], _from_tt(dx)[:B, :N, :D], _from_tt(dg)[:B, :N, :D]
        for nm, got, ref in (
            ("rms_adaln.y", yg, y64.detach()),
            ("rms_adaln.dx", dxg, x64.grad),
            ("rms_adaln.dg", dgg, g64.grad),
        ):
            _assert_finite(nm, got)
            pcc = _pcc(got, ref)
            assert pcc >= 0.99999, f"{nm} B={B} N={N} PCC={pcc:.8f}"
        assert yg[:, -17:, :].abs().max().item() == 0.0
        assert dxg[:, -17:, :].abs().max().item() == 0.0
        assert dgg[:, -17:, :].abs().max().item() == 0.0

        for t in (tx, tg, tb, tdy, y, dx, dg):
            ttnn.deallocate(t)


def _run_device_attn(dev) -> None:
    import ttnn
    from tt_bio.rfd4 import attn_fused as AF

    torch.manual_seed(202)
    for B, N, H, Dh, qdt in ((4, 256, 12, 64, ttnn.float32), (4, 256, 12, 64, ttnn.bfloat16), (1, 256, 12, 64, ttnn.float32)):
        scale = Dh ** -0.5
        q_t = torch.randn(B, H, N, Dh, dtype=torch.bfloat16 if qdt == ttnn.bfloat16 else torch.float32) * 0.5
        k_t = torch.randn(B, H, N, Dh, dtype=q_t.dtype) * 0.5
        v_t = torch.randn(B, H, N, Dh, dtype=q_t.dtype) * 0.5
        bias_t = torch.randn(B, H, N, N, dtype=torch.bfloat16) * 0.3
        bias_t[:, :, :, -16:] = -1e4
        do_t = torch.randn(B, H, N, Dh, dtype=torch.bfloat16)

        q64 = q_t.double().requires_grad_(True)
        k64 = k_t.double().requires_grad_(True)
        v64 = v_t.double().requires_grad_(True)
        b64 = bias_t.double().requires_grad_(True)
        scores = (torch.matmul(q64, k64.transpose(-2, -1)) + b64) * scale
        probs = torch.softmax(scores, dim=-1)
        out64 = torch.matmul(probs, v64)
        (out64 * do_t.double()).sum().backward()

        tq, tk, tv = _to_tt(dev, q_t, qdt), _to_tt(dev, k_t, qdt), _to_tt(dev, v_t, qdt)
        tb = _to_tt(dev, bias_t, ttnn.bfloat16)
        tdo = _to_tt(dev, do_t, ttnn.bfloat16)

        out = AF.pair_bias_attn_fwd(tq, tk, tv, tb, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16)
        og = _from_tt(out)
        _assert_finite("attn.out", og)
        assert _pcc(og, out64.detach()) >= 0.99999, f"attn.out B={B} dt={qdt} PCC={_pcc(og, out64.detach()):.8f}"
        ttnn.deallocate(out)

        if qdt == ttnn.float32:
            dq, dk, dv, db = AF.pair_bias_attn_bw(tq, tk, tv, tb, tdo, n_heads=H, scale=scale)
            for nm, got_t, ref, bar in (
                ("attn.dq", dq, q64.grad, 0.999999),
                ("attn.dk", dk, k64.grad, 0.999999),
                ("attn.dv", dv, v64.grad, 0.999999),
                ("attn.db", db, b64.grad, 0.99999),
            ):
                g = _from_tt(got_t)
                _assert_finite(nm, g)
                pcc = _pcc(g, ref)
                assert pcc >= bar, f"{nm} B={B} PCC={pcc:.8f} < {bar}"
                ttnn.deallocate(got_t)

        for t in (tq, tk, tv, tb, tdo):
            ttnn.deallocate(t)


def _run_device_gate_res(dev) -> None:
    import ttnn
    from tt_bio.rfd4 import gate_res_fused as GR

    torch.manual_seed(303)
    for B, N, D in ((4, 256, 768), (1, 256, 768)):
        for apply_sig in (True, False):
            for bcast_g in (False, True):
                x_t = torch.randn(B, N, D, dtype=torch.float32)
                h_t = torch.randn(B, N, D, dtype=torch.bfloat16)
                g_t = torch.randn(B, 1 if bcast_g else N, D, dtype=torch.bfloat16) * 2.0
                m_t = torch.ones(B, N, 1, dtype=torch.bfloat16)
                m_t[:, -19:, :] = 0.0
                gy_t = torch.randn(B, N, D, dtype=torch.float32)
                glo_t = torch.randn(B, N, D, dtype=torch.bfloat16)

                x64 = x_t.double().requires_grad_(True)
                h64 = h_t.double().requires_grad_(True)
                g64 = g_t.double().requires_grad_(True)
                m64 = m_t.double()
                gv = torch.sigmoid(g64) if apply_sig else g64
                y64 = x64 + h64 * gv * m64
                loss = (y64 * (gy_t.double() + glo_t.double())).sum()
                loss.backward()

                tx = _to_tt(dev, x_t, ttnn.float32)
                th = _to_tt(dev, h_t, ttnn.bfloat16)
                tg = _to_tt(dev, g_t, ttnn.bfloat16)
                tm = _to_tt(dev, m_t, ttnn.bfloat16)
                tgy = _to_tt(dev, gy_t, ttnn.float32)
                tglo = _to_tt(dev, glo_t, ttnn.bfloat16)

                y_hi, y_lo = GR.gate_res_fwd(tx, th, tg, mask=tm, use_sigmoid=apply_sig, dual=True)
                dx, dh, dg = GR.gate_res_bw(tgy, th, tg, g_lo=tglo, mask=tm, use_sigmoid=apply_sig, write_dx=True)
                for nm, got_t, ref, bar in (
                    ("gate_res.y_hi", y_hi, y64.detach(), 0.999999),
                    ("gate_res.y_lo", y_lo, y64.detach(), 0.99999),
                    ("gate_res.dh", dh, h64.grad, 0.99999),
                    ("gate_res.dg", dg, g64.grad, 0.99999),
                    ("gate_res.dx", dx, x64.grad, 0.999999),
                ):
                    g = _from_tt(got_t)
                    _assert_finite(nm, g)
                    pcc = _pcc(g, ref)
                    assert pcc >= bar, f"{nm} B={B} sig={apply_sig} bc={bcast_g} PCC={pcc:.8f}"
                    ttnn.deallocate(got_t)
                for t in (tx, th, tg, tm, tgy, tglo):
                    ttnn.deallocate(t)


def _run_device_swiglu(dev) -> None:
    import ttnn
    from tt_bio.rfd4 import swiglu_fused as SW

    torch.manual_seed(404)
    for B, N, H in ((4, 256, 2048), (1, 256, 2048), (2, 128, 3072)):
        xg_t = torch.randn(B, N, 2 * H, dtype=torch.bfloat16)
        dh_t = torch.randn(B, N, H, dtype=torch.bfloat16)
        xg64 = xg_t.double().requires_grad_(True)
        a64, g64 = xg64[..., :H], xg64[..., H:]
        y64 = a64 * torch.nn.functional.silu(g64)
        (y64 * dh_t.double()).sum().backward()

        txg = _to_tt(dev, xg_t, ttnn.bfloat16)
        tdh = _to_tt(dev, dh_t, ttnn.bfloat16)
        y = SW.swiglu_fwd_packed(txg)
        dxg = SW.swiglu_bw_packed(tdh, txg)
        for nm, got_t, ref in (("swiglu.y", y, y64.detach()), ("swiglu.dxg", dxg, xg64.grad)):
            g = _from_tt(got_t)
            _assert_finite(nm, g)
            pcc = _pcc(g, ref)
            assert pcc >= 0.99999, f"{nm} B={B} H={H} PCC={pcc:.8f}"
            ttnn.deallocate(got_t)
        ttnn.deallocate(txg)
        ttnn.deallocate(tdh)


def _run_device_rope_qkv(dev) -> None:
    import ttnn
    from tt_bio.rfd4 import rope_qkv_fused as RQ

    torch.manual_seed(505)
    for B, N, H, Dh in ((4, 256, 12, 64), (1, 256, 12, 64), (6, 256, 12, 64)):
        D = H * Dh
        q_t = torch.randn(B, N, D, dtype=torch.float32) * 0.5
        k_t = torch.randn(B, N, D, dtype=torch.float32) * 0.5
        v_t = torch.randn(B, N, D, dtype=torch.float32) * 0.5
        qg_t = torch.randn(1, D, dtype=torch.float32) * 0.3 + 1.0
        kg_t = torch.randn(1, D, dtype=torch.float32) * 0.3 + 1.0
        dqh_t = torch.randn(B, H, N, Dh, dtype=torch.float32)
        dkh_t = torch.randn(B, H, N, Dh, dtype=torch.float32)
        dvh_t = torch.randn(B, H, N, Dh, dtype=torch.float32)

        q64 = q_t.double().requires_grad_(True)
        k64 = k_t.double().requires_grad_(True)
        v64 = v_t.double().requires_grad_(True)
        qg64 = qg_t.double().requires_grad_(True)
        kg64 = kg_t.double().requires_grad_(True)
        qn = q64 * torch.rsqrt(q64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * qg64
        kn = k64 * torch.rsqrt(k64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * kg64
        qh64 = qn.view(B, N, H, Dh).permute(0, 2, 1, 3)
        kh64 = kn.view(B, N, H, Dh).permute(0, 2, 1, 3)
        vh64 = v64.view(B, N, H, Dh).permute(0, 2, 1, 3)
        ((qh64 * dqh_t.double()).sum() + (kh64 * dkh_t.double()).sum() + (vh64 * dvh_t.double()).sum()).backward()

        tq, tk, tv = _to_tt(dev, q_t, ttnn.float32), _to_tt(dev, k_t, ttnn.float32), _to_tt(dev, v_t, ttnn.float32)
        tqg, tkg = _to_tt(dev, qg_t, ttnn.float32), _to_tt(dev, kg_t, ttnn.float32)
        tdq, tdk, tdv = _to_tt(dev, dqh_t, ttnn.float32), _to_tt(dev, dkh_t, ttnn.float32), _to_tt(dev, dvh_t, ttnn.float32)

        qh, kh, vh = RQ.qkv_heads_fwd_raw(tq, tk, tv, tqg, tkg, n_heads=H, eps=1e-5)
        dq_o, dk_o, dv_o, dqg_o, dkg_o = RQ.qkv_heads_bw_raw(tdq, tdk, tdv, tq, tk, tqg, tkg, eps=1e-5, need_w_grad=True)
        for nm, got_t, ref in (
            ("qkv.qh", qh, qh64.detach()),
            ("qkv.kh", kh, kh64.detach()),
            ("qkv.vh", vh, vh64.detach()),
            ("qkv.dq", dq_o, q64.grad),
            ("qkv.dk", dk_o, k64.grad),
            ("qkv.dv", dv_o, v64.grad),
            ("qkv.dqg", dqg_o, qg64.grad),
            ("qkv.dkg", dkg_o, kg64.grad),
        ):
            g = _from_tt(got_t)
            _assert_finite(nm, g)
            pcc = _pcc(g, ref)
            assert pcc >= 0.999999, f"{nm} B={B} PCC={pcc:.8f}"
            ttnn.deallocate(got_t)
        for t in (tq, tk, tv, tqg, tkg, tdq, tdk, tdv):
            ttnn.deallocate(t)

    # bf16 QK-RMS + RoPE + merge_gate parity
    B, N, H, Dh = 4, 256, 12, 64
    D = H * Dh
    q_b = torch.randn(B, N, D, dtype=torch.bfloat16)
    k_b = torch.randn(B, N, D, dtype=torch.bfloat16)
    v_b = torch.randn(B, N, D, dtype=torch.bfloat16)
    qg_b = torch.randn(1, D, dtype=torch.bfloat16) * 0.3 + 1.0
    kg_b = torch.randn(1, D, dtype=torch.bfloat16) * 0.3 + 1.0
    angles = torch.randn(1, 1, N, 32, dtype=torch.float32)
    cos_t = torch.cat([angles.cos(), angles.cos()], dim=-1)
    sin_t = torch.cat([angles.sin(), angles.sin()], dim=-1)
    tq, tk, tv = _to_tt(dev, q_b, ttnn.bfloat16), _to_tt(dev, k_b, ttnn.bfloat16), _to_tt(dev, v_b, ttnn.bfloat16)
    tqg, tkg = _to_tt(dev, qg_b, ttnn.bfloat16), _to_tt(dev, kg_b, ttnn.bfloat16)
    tcos, tsin = _to_tt(dev, cos_t, ttnn.float32), _to_tt(dev, sin_t, ttnn.float32)

    # bf16 QK-RMS without RoPE
    qh, kh, vh = RQ.qkv_heads_fwd_raw(tq, tk, tv, tqg, tkg, n_heads=H, eps=1e-5)
    q64, k64 = q_b.double(), k_b.double()
    qn = (q64 * torch.rsqrt(q64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * qg_b.double()).view(B, N, H, Dh).permute(0, 2, 1, 3)
    kn = (k64 * torch.rsqrt(k64.pow(2).mean(dim=-1, keepdim=True) + 1e-5) * kg_b.double()).view(B, N, H, Dh).permute(0, 2, 1, 3)
    assert _pcc(_from_tt(qh), qn) >= 0.99999
    assert _pcc(_from_tt(kh), kn) >= 0.99999
    for t in (qh, kh, vh):
        ttnn.deallocate(t)

    # bf16 QK-RMS + RoPE
    qh_r, kh_r, vh_r = RQ.qkv_heads_fwd_raw(tq, tk, tv, tqg, tkg, tcos, tsin, n_heads=H, eps=1e-5)
    c64, s64 = cos_t.double()[..., :32], sin_t.double()[..., :32]
    q_rope_ref = torch.cat([qn[..., :32] * c64 - qn[..., 32:] * s64, qn[..., 32:] * c64 + qn[..., :32] * s64], dim=-1)
    assert _pcc(_from_tt(qh_r), q_rope_ref) >= 0.99999
    for t in (qh_r, kh_r, vh_r, tq, tk, tv, tqg, tkg, tcos, tsin):
        ttnn.deallocate(t)

    # merge_gate fwd + bw (bf16 + sigmoid)
    o_b = torch.randn(B, H, N, Dh, dtype=torch.bfloat16)
    g_b = torch.randn(B, N, D, dtype=torch.bfloat16) * 2.0
    dy_b = torch.randn(B, N, D, dtype=torch.bfloat16)
    o64 = o_b.double().requires_grad_(True)
    g64 = g_b.double().requires_grad_(True)
    y64 = o64.permute(0, 2, 1, 3).reshape(B, N, D) * torch.sigmoid(g64)
    (y64 * dy_b.double()).sum().backward()
    to_, tg_, tdy_ = _to_tt(dev, o_b, ttnn.bfloat16), _to_tt(dev, g_b, ttnn.bfloat16), _to_tt(dev, dy_b, ttnn.bfloat16)
    ym = RQ.merge_heads_gate_fwd_raw(to_, tg_, gate_sigmoid=True, out_dtype=ttnn.bfloat16)
    do_o, dg_o = RQ.merge_heads_gate_bw_raw(tdy_, to_, tg_, gate_sigmoid=True)
    assert _pcc(_from_tt(ym), y64.detach()) >= 0.99999
    assert _pcc(_from_tt(do_o), o64.grad) >= 0.99999
    assert _pcc(_from_tt(dg_o), g64.grad) >= 0.99999
    for t in (to_, tg_, tdy_, ym, do_o, dg_o):
        ttnn.deallocate(t)


def _run_device_zero_dram_leak(dev, iters: int = 15) -> None:
    """Verify steady-state 0 B/bank DRAM leak across 15 iterations of all 5 kernel families."""
    import ttnn
    from tt_bio import rms_adaln as RA
    from tt_bio.rfd4 import attn_fused as AF
    from tt_bio.rfd4 import gate_res_fused as GR
    from tt_bio.rfd4 import rope_qkv_fused as RQ
    from tt_bio.rfd4 import swiglu_fused as SW

    B, N, D, H, Dh, Hff = 4, 256, 768, 12, 64, 2048
    scale = Dh ** -0.5

    # Allocate persistent inputs once
    x_bf = _to_tt(dev, torch.randn(B, N, D, dtype=torch.bfloat16), ttnn.bfloat16)
    s_bf = _to_tt(dev, torch.randn(B, N, D, dtype=torch.bfloat16), ttnn.bfloat16)
    b_bf = _to_tt(dev, torch.randn(B, N, D, dtype=torch.bfloat16), ttnn.bfloat16)
    m_bf = _to_tt(dev, torch.ones(B, N, 1, dtype=torch.bfloat16), ttnn.bfloat16)
    x_f32 = _to_tt(dev, torch.randn(B, N, D, dtype=torch.float32), ttnn.float32)
    q_f32 = _to_tt(dev, torch.randn(B, H, N, Dh, dtype=torch.float32), ttnn.float32)
    k_f32 = _to_tt(dev, torch.randn(B, H, N, Dh, dtype=torch.float32), ttnn.float32)
    v_f32 = _to_tt(dev, torch.randn(B, H, N, Dh, dtype=torch.float32), ttnn.float32)
    bias_bf = _to_tt(dev, torch.randn(B, H, N, N, dtype=torch.bfloat16), ttnn.bfloat16)
    do_bf = _to_tt(dev, torch.randn(B, H, N, Dh, dtype=torch.bfloat16), ttnn.bfloat16)
    xg_bf = _to_tt(dev, torch.randn(B, N, 2 * Hff, dtype=torch.bfloat16), ttnn.bfloat16)
    dh_bf = _to_tt(dev, torch.randn(B, N, Hff, dtype=torch.bfloat16), ttnn.bfloat16)
    q3_f32 = _to_tt(dev, torch.randn(B, N, D, dtype=torch.float32), ttnn.float32)
    k3_f32 = _to_tt(dev, torch.randn(B, N, D, dtype=torch.float32), ttnn.float32)
    v3_f32 = _to_tt(dev, torch.randn(B, N, D, dtype=torch.float32), ttnn.float32)
    qg_f32 = _to_tt(dev, torch.ones(1, D, dtype=torch.float32), ttnn.float32)
    kg_f32 = _to_tt(dev, torch.ones(1, D, dtype=torch.float32), ttnn.float32)

    def one_step():
        y = RA.rms_adaln(x_bf, s_bf, b_bf, eps=1e-5)
        dx, dg = RA.rms_adaln_bw(x_bf, x_bf, s_bf, eps=1e-5)
        for t in (y, dx, dg):
            ttnn.deallocate(t)

        ao = AF.pair_bias_attn_fwd(q_f32, k_f32, v_f32, bias_bf, n_heads=H, scale=scale, out_dtype=ttnn.bfloat16)
        adq, adk, adv, adb = AF.pair_bias_attn_bw(q_f32, k_f32, v_f32, bias_bf, do_bf, n_heads=H, scale=scale)
        for t in (ao, adq, adk, adv, adb):
            ttnn.deallocate(t)

        gy_hi, gy_lo = GR.gate_res_fwd(x_f32, x_bf, s_bf, mask=m_bf, use_sigmoid=True, dual=True)
        gdh, gdg, gdx = GR.gate_res_bw(x_f32, x_bf, s_bf, g_lo=b_bf, mask=m_bf, use_sigmoid=True, write_dx=True)
        for t in (gy_hi, gy_lo, gdh, gdg, gdx):
            ttnn.deallocate(t)

        sy = SW.swiglu_fwd_packed(xg_bf)
        sd = SW.swiglu_bw_packed(dh_bf, xg_bf)
        for t in (sy, sd):
            ttnn.deallocate(t)

        qh, kh, vh = RQ.qkv_heads_fwd_raw(q3_f32, k3_f32, v3_f32, qg_f32, kg_f32, n_heads=H, eps=1e-5)
        rdq, rdk, rdv, rdqg, rdkg = RQ.qkv_heads_bw_raw(q_f32, k_f32, v_f32, q3_f32, k3_f32, qg_f32, kg_f32, eps=1e-5, need_w_grad=True)
        mg = RQ.merge_heads_gate_fwd_raw(do_bf, s_bf, gate_sigmoid=True, out_dtype=ttnn.bfloat16)
        mgo, mgg = RQ.merge_heads_gate_bw_raw(x_bf, do_bf, s_bf, gate_sigmoid=True)
        for t in (qh, kh, vh, rdq, rdk, rdv, rdqg, rdkg, mg, mgo, mgg):
            ttnn.deallocate(t)

    # Warmup 2 iterations (compiles kernels & populates caches)
    for _ in range(2):
        one_step()
    ttnn.synchronize_device(dev)
    dram_before = _dram_used_bytes(dev)

    for _ in range(iters):
        one_step()
    ttnn.synchronize_device(dev)
    dram_after = _dram_used_bytes(dev)
    assert dram_after == dram_before, f"DRAM leak across {iters} iters: {dram_after - dram_before} B/bank"

    for t in (x_bf, s_bf, b_bf, m_bf, x_f32, q_f32, k_f32, v_f32, bias_bf, do_bf, xg_bf, dh_bf, q3_f32, k3_f32, v3_f32, qg_f32, kg_f32):
        ttnn.deallocate(t)


def test_device_all_five_v2_families_parity_and_zero_leak():
    if pytest is not None and not _device_tests_enabled():
        pytest.skip("Set TT_BIO_TEST_DEVICE=1 on a Tenstorrent host to run device parity & leak checks")
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        _run_device_rms_adaln(dev)
        _run_device_attn(dev)
        _run_device_gate_res(dev)
        _run_device_swiglu(dev)
        _run_device_rope_qkv(dev)
        _run_device_zero_dram_leak(dev, iters=15)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)


if __name__ == "__main__":
    test_all_v2_kernel_sources_and_headers_packaged()
    test_no_eager_autograd_import_in_v2_host_modules()
    test_minimax_exp_sigmoid_precision_float64()
    print("CPU contract tests PASSED", flush=True)
    import ttnn

    from tt_bio.main import ensure_p300_mesh_descriptor
    from tt_bio import tenstorrent as _tt_mod
    _tt_mod.cleanup()
    ensure_p300_mesh_descriptor()
    dev = ttnn.open_device(device_id=0)
    try:
        _run_device_rms_adaln(dev)
        print("1/6 rms_adaln float64 parity PASSED", flush=True)
        _run_device_attn(dev)
        print("2/6 rfd4_attn float64 parity PASSED", flush=True)
        _run_device_gate_res(dev)
        print("3/6 rfd4_gate_res float64 parity PASSED", flush=True)
        _run_device_swiglu(dev)
        print("4/6 rfd4_swiglu float64 parity PASSED", flush=True)
        _run_device_rope_qkv(dev)
        print("5/6 rfd4_rope_qkv float64 parity PASSED", flush=True)
        _run_device_zero_dram_leak(dev, iters=15)
        print("6/6 steady-state 15-iter 0 B/bank DRAM leak check PASSED", flush=True)
    finally:
        from tt_bio import tenstorrent as _tt_mod
        _tt_mod._close_device_locked(dev)
    print("ALL V2 TRUNK KERNEL TESTS PASSED", flush=True)
