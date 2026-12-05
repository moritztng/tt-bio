"""Tests for fused RFD4 QKV/RoPE Head-Split and Output Head-Merge Blackhole C++ kernels."""

from __future__ import annotations

import math
import pathlib
import struct
import sys

import pytest
import torch

KERNEL_DIR = pathlib.Path(__file__).resolve().parent.parent / "tt_bio" / "kernels" / "rfd4_rope_qkv"
EXPECTED_KERNELS = (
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
)


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    g, r = got.detach().double(), ref.detach().double()
    denom = float(r.norm())
    return float((g - r).norm()) / (denom + 1e-30)


def _pcc(got: torch.Tensor, ref: torch.Tensor) -> float:
    g = got.detach().double().reshape(-1)
    r = ref.detach().double().reshape(-1)
    gc = g - g.mean()
    rc = r - r.mean()
    return float((gc * rc).sum() / (gc.norm() * rc.norm() + 1e-30))


def _neox_rope_ref(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, N, 64], cos/sin: [1, 1, N, 64] with cos[..., :32] == cos[..., 32:]
    a, b = x[..., :32], x[..., 32:]
    c, s = cos[..., :32], sin[..., :32]
    return torch.cat([a * c - b * s, b * c + a * s], dim=-1)


def _rms_norm_ref(x: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    rstd = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return x * rstd * w


# --------------------------------------------------------------------------- Pure-CPU tests

def test_kernel_sources_exist_and_packaged():
    for name in EXPECTED_KERNELS:
        p = KERNEL_DIR / name
        assert p.is_file() and p.stat().st_size > 100, f"missing kernel source {p}"
    pyproject = (KERNEL_DIR.parents[2] / "pyproject.toml").read_text()
    assert '"kernels/**/*.cpp"' in pyproject


def test_scaler_and_fix_math_cpu():
    for k in (192, 384, 512, 768, 1024, 1536):
        p2 = 1 << (k.bit_length() - 1)
        inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
        inv_f = struct.unpack("<f", struct.pack("<I", inv << 16))[0]
        mean_fix = 1.0 if p2 == k else struct.unpack("<f", struct.pack("<f", p2 / k))[0]
        assert math.isclose(inv_f * mean_fix, 1.0 / k, rel_tol=1e-6), (k, inv_f, mean_fix)


def test_import_does_not_pull_autograd():
    ttnn = pytest.importorskip("ttnn")
    assert ttnn is not None
    had_ag = "tt_bio.autograd" in sys.modules
    import tt_bio.rfd4.rope_qkv_fused as rqkv

    assert rqkv.KERNEL_DIR == KERNEL_DIR
    if not had_ag:
        assert "tt_bio.autograd" not in sys.modules


# --------------------------------------------------------------------------- Device tests

@pytest.fixture(scope="module")
def device():
    ttnn = pytest.importorskip("ttnn")
    dev = ttnn.open_device(device_id=0)
    try:
        yield dev
    finally:
        ttnn.close_device(dev)


def _to_tt(ttnn, t: torch.Tensor, dt, dev):
    return ttnn.from_torch(
        t.contiguous(), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _to_torch(ttnn, t) -> torch.Tensor:
    return ttnn.to_torch(t)


def _make_rope_tables(N: int, dtype=torch.float32):
    pos = torch.arange(N, dtype=torch.float64)[:, None]
    inv = 1.0 / (10000.0 ** (torch.arange(0, 32, dtype=torch.float64)[None, :] / 32.0))
    ang = pos * inv
    c = torch.cos(ang).to(dtype)
    s = torch.sin(ang).to(dtype)
    cos = torch.cat([c, c], dim=-1)[None, None, :, :].contiguous()
    sin = torch.cat([s, s], dim=-1)[None, None, :, :].contiguous()
    return cos, sin


@pytest.mark.parametrize("B,N,H,D,masked", [
    (4, 256, 12, 64, False),
    (4, 256, 12, 64, True),
    (6, 256, 12, 64, True),
])
def test_qkv_qk_rms_heads_fp32_fwd_bwd_parity(device, B, N, H, D, masked):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import autograd as ag
    from tt_bio.rfd4 import rope_qkv_fused as rqkv

    C = H * D
    eps = 1e-5
    torch.manual_seed(17 + B + int(masked))
    q_ref = torch.randn(B, N, C, dtype=torch.float32)
    k_ref = torch.randn(B, N, C, dtype=torch.float32)
    v_ref = torch.randn(B, N, C, dtype=torch.float32)
    if masked:
        # Zero out trailing tokens (padded residues in RLT v1 batches) to test eps stability & zero NaNs
        q_ref[:, 192:, :] = 0.0
        k_ref[:, 192:, :] = 0.0
        v_ref[:, 192:, :] = 0.0
    qnw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))
    knw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))
    dqh_ref = torch.randn(B, H, N, D, dtype=torch.float32)
    dkh_ref = torch.randn(B, H, N, D, dtype=torch.float32)
    dvh_ref = torch.randn(B, H, N, D, dtype=torch.float32)

    # Float64 reference forward + backward
    q64 = q_ref.double().requires_grad_(True)
    k64 = k_ref.double().requires_grad_(True)
    v64 = v_ref.double().requires_grad_(True)
    qnw64 = qnw_ref.double().requires_grad_(True)
    knw64 = knw_ref.double().requires_grad_(True)
    qh64 = _rms_norm_ref(q64, qnw64, eps).view(B, N, H, D).permute(0, 2, 1, 3)
    kh64 = _rms_norm_ref(k64, knw64, eps).view(B, N, H, D).permute(0, 2, 1, 3)
    vh64 = v64.view(B, N, H, D).permute(0, 2, 1, 3)
    loss64 = (qh64 * dqh_ref.double()).sum() + (kh64 * dkh_ref.double()).sum() + (vh64 * dvh_ref.double()).sum()
    loss64.backward()

    # Taped device forward + backward
    with ag.tape():
        q_t = ag.Tensor(_to_tt(ttnn, q_ref, ttnn.float32, device), requires_grad=True)
        k_t = ag.Tensor(_to_tt(ttnn, k_ref, ttnn.float32, device), requires_grad=True)
        v_t = ag.Tensor(_to_tt(ttnn, v_ref, ttnn.float32, device), requires_grad=True)
        qnw_t = ag.Tensor(_to_tt(ttnn, qnw_ref, ttnn.float32, device), requires_grad=True)
        knw_t = ag.Tensor(_to_tt(ttnn, knw_ref, ttnn.float32, device), requires_grad=True)
        res = rqkv.qkv_qk_rms_heads(q_t, k_t, v_t, qnw_t, knw_t, H, eps)
        assert res is not None
        qh_t, kh_t, vh_t = res

        qh_got = _to_torch(ttnn, qh_t.value)
        kh_got = _to_torch(ttnn, kh_t.value)
        vh_got = _to_torch(ttnn, vh_t.value)

        seeds = [
            _to_tt(ttnn, dqh_ref, ttnn.float32, device),
            _to_tt(ttnn, dkh_ref, ttnn.float32, device),
            _to_tt(ttnn, dvh_ref, ttnn.float32, device),
        ]
        ag.backward([qh_t, kh_t, vh_t], seeds)

        dq_got = _to_torch(ttnn, q_t.grad)
        dk_got = _to_torch(ttnn, k_t.grad)
        dv_got = _to_torch(ttnn, v_t.grad)
        dqnw_got = _to_torch(ttnn, qnw_t.grad).reshape(-1)[:C]
        dknw_got = _to_torch(ttnn, knw_t.grad).reshape(-1)[:C]

    for name, got, ref in [
        ("Q_h", qh_got, qh64),
        ("K_h", kh_got, kh64),
        ("V_h", vh_got, vh64),
        ("dq", dq_got, q64.grad),
        ("dk", dk_got, k64.grad),
        ("dv", dv_got, v64.grad),
        ("dqnw", dqnw_got, qnw64.grad),
        ("dknw", dknw_got, knw64.grad),
    ]:
        assert not torch.isnan(got).any() and not torch.isinf(got).any(), f"{name} has NaN/Inf"
        rd = _rel_l2(got, ref)
        pc = _pcc(got, ref)
        assert rd < 5e-4, f"{name} rel_diff={rd:.3e} >= 5e-4"
        assert pc >= 0.99999, f"{name} pcc={pc:.7f} < 0.99999"


def test_qkv_qk_rms_heads_bf16_mixed_gamma_untaped(device):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio.rfd4 import rope_qkv_fused as rqkv

    B, N, H, D = 4, 256, 12, 64
    C = H * D
    eps = 1e-5
    torch.manual_seed(99)
    q_ref = torch.randn(B, N, C, dtype=torch.bfloat16)
    k_ref = torch.randn(B, N, C, dtype=torch.bfloat16)
    v_ref = torch.randn(B, N, C, dtype=torch.bfloat16)
    qnw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))
    knw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))

    res = rqkv.qkv_qk_rms_heads(
        _to_tt(ttnn, q_ref, ttnn.bfloat16, device),
        _to_tt(ttnn, k_ref, ttnn.bfloat16, device),
        _to_tt(ttnn, v_ref, ttnn.bfloat16, device),
        _to_tt(ttnn, qnw_ref, ttnn.float32, device),
        _to_tt(ttnn, knw_ref, ttnn.float32, device),
        H, eps,
    )
    assert res is not None
    qh, kh, vh = (_to_torch(ttnn, t) for t in res)
    qh64 = _rms_norm_ref(q_ref.double(), qnw_ref.double(), eps).view(B, N, H, D).permute(0, 2, 1, 3)
    kh64 = _rms_norm_ref(k_ref.double(), knw_ref.double(), eps).view(B, N, H, D).permute(0, 2, 1, 3)
    vh64 = v_ref.double().view(B, N, H, D).permute(0, 2, 1, 3)
    assert _pcc(qh, qh64) >= 0.9999
    assert _pcc(kh, kh64) >= 0.9999
    assert _rel_l2(vh, vh64) == 0.0


@pytest.mark.parametrize("do_rms", [False, True])
def test_rope_qkv_packed_and_rms_rope_fwd_bwd_parity(device, do_rms):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import autograd as ag
    from tt_bio.rfd4 import rope_qkv_fused as rqkv

    B, N, H, D = 4, 256, 12, 64
    C = H * D
    eps = 1e-5
    torch.manual_seed(303 + int(do_rms))
    cos_t, sin_t = _make_rope_tables(N, torch.float32)
    dqh_ref = torch.randn(B, H, N, D, dtype=torch.float32)
    dkh_ref = torch.randn(B, H, N, D, dtype=torch.float32)
    dvh_ref = torch.randn(B, H, N, D, dtype=torch.float32)

    cos_dev = _to_tt(ttnn, cos_t, ttnn.float32, device)
    sin_dev = _to_tt(ttnn, sin_t, ttnn.float32, device)

    if not do_rms:
        qkv_ref = torch.randn(B, N, 3 * C, dtype=torch.float32)
        qkv_ref[:, 224:, :] = 0.0
        qkv64 = qkv_ref.double().requires_grad_(True)
        q0, k0, v0 = qkv64.chunk(3, dim=-1)
        qh64 = _neox_rope_ref(q0.view(B, N, H, D).permute(0, 2, 1, 3), cos_t.double(), sin_t.double())
        kh64 = _neox_rope_ref(k0.view(B, N, H, D).permute(0, 2, 1, 3), cos_t.double(), sin_t.double())
        vh64 = v0.view(B, N, H, D).permute(0, 2, 1, 3)
        loss64 = (qh64 * dqh_ref.double()).sum() + (kh64 * dkh_ref.double()).sum() + (vh64 * dvh_ref.double()).sum()
        loss64.backward()

        with ag.tape():
            qkv_dev = ag.Tensor(_to_tt(ttnn, qkv_ref, ttnn.float32, device), requires_grad=True)
            res = rqkv.rope_qkv_fwd_packed(qkv_dev, cos_dev, sin_dev, H)
            assert res is not None
            qh_t, kh_t, vh_t = res
            qh_got = _to_torch(ttnn, qh_t.value)
            kh_got = _to_torch(ttnn, kh_t.value)
            vh_got = _to_torch(ttnn, vh_t.value)
            ag.backward(
                [qh_t, kh_t, vh_t],
                [_to_tt(ttnn, x, ttnn.float32, device) for x in (dqh_ref, dkh_ref, dvh_ref)],
            )
            dqkv_got = _to_torch(ttnn, qkv_dev.grad)

        for name, got, ref in [
            ("Q_rope", qh_got, qh64),
            ("K_rope", kh_got, kh64),
            ("V", vh_got, vh64),
            ("dqkv", dqkv_got, qkv64.grad),
        ]:
            assert not torch.isnan(got).any()
            assert _rel_l2(got, ref) < 5e-4, f"{name} rel={_rel_l2(got, ref):.3e}"
            assert _pcc(got, ref) >= 0.99999, f"{name} pcc={_pcc(got, ref):.7f}"
    else:
        q_ref = torch.randn(B, N, C, dtype=torch.float32)
        k_ref = torch.randn(B, N, C, dtype=torch.float32)
        v_ref = torch.randn(B, N, C, dtype=torch.float32)
        qnw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))
        knw_ref = (1.0 + 0.1 * torch.randn(C, dtype=torch.float32))
        q64 = q_ref.double().requires_grad_(True)
        k64 = k_ref.double().requires_grad_(True)
        v64 = v_ref.double().requires_grad_(True)
        qnw64 = qnw_ref.double().requires_grad_(True)
        knw64 = knw_ref.double().requires_grad_(True)
        qh64 = _neox_rope_ref(_rms_norm_ref(q64, qnw64, eps).view(B, N, H, D).permute(0, 2, 1, 3), cos_t.double(), sin_t.double())
        kh64 = _neox_rope_ref(_rms_norm_ref(k64, knw64, eps).view(B, N, H, D).permute(0, 2, 1, 3), cos_t.double(), sin_t.double())
        vh64 = v64.view(B, N, H, D).permute(0, 2, 1, 3)
        loss64 = (qh64 * dqh_ref.double()).sum() + (kh64 * dkh_ref.double()).sum() + (vh64 * dvh_ref.double()).sum()
        loss64.backward()

        with ag.tape():
            q_t = ag.Tensor(_to_tt(ttnn, q_ref, ttnn.float32, device), requires_grad=True)
            k_t = ag.Tensor(_to_tt(ttnn, k_ref, ttnn.float32, device), requires_grad=True)
            v_t = ag.Tensor(_to_tt(ttnn, v_ref, ttnn.float32, device), requires_grad=True)
            qnw_t = ag.Tensor(_to_tt(ttnn, qnw_ref, ttnn.float32, device), requires_grad=True)
            knw_t = ag.Tensor(_to_tt(ttnn, knw_ref, ttnn.float32, device), requires_grad=True)
            qh_t, kh_t, vh_t = rqkv.qkv_qk_rms_heads(
                q_t, k_t, v_t, qnw_t, knw_t, H, eps, cos=cos_dev, sin=sin_dev
            )
            qh_got = _to_torch(ttnn, qh_t.value)
            kh_got = _to_torch(ttnn, kh_t.value)
            ag.backward(
                [qh_t, kh_t, vh_t],
                [_to_tt(ttnn, x, ttnn.float32, device) for x in (dqh_ref, dkh_ref, dvh_ref)],
            )
            dq_got = _to_torch(ttnn, q_t.grad)
            dk_got = _to_torch(ttnn, k_t.grad)
            dqnw_got = _to_torch(ttnn, qnw_t.grad).reshape(-1)[:C]
            dknw_got = _to_torch(ttnn, knw_t.grad).reshape(-1)[:C]

        for name, got, ref in [
            ("Q_rms_rope", qh_got, qh64),
            ("K_rms_rope", kh_got, kh64),
            ("dq", dq_got, q64.grad),
            ("dk", dk_got, k64.grad),
            ("dqnw", dqnw_got, qnw64.grad),
            ("dknw", dknw_got, knw64.grad),
        ]:
            assert not torch.isnan(got).any()
            assert _rel_l2(got, ref) < 5e-4, f"{name} rel={_rel_l2(got, ref):.3e}"
            assert _pcc(got, ref) >= 0.99999, f"{name} pcc={_pcc(got, ref):.7f}"


@pytest.mark.parametrize("gate_sigmoid,o_dt_name", [
    (True, "float32"),
    (False, "float32"),
    (True, "bfloat16"),
])
def test_merge_heads_gate_fwd_bwd_parity(device, gate_sigmoid, o_dt_name):
    ttnn = pytest.importorskip("ttnn")
    from tt_bio import autograd as ag
    from tt_bio.rfd4 import rope_qkv_fused as rqkv

    B, N, H, D = 4, 256, 12, 64
    C = H * D
    o_tt_dt = ttnn.float32 if o_dt_name == "float32" else ttnn.bfloat16
    o_pt_dt = torch.float32 if o_dt_name == "float32" else torch.bfloat16

    torch.manual_seed(77 + int(gate_sigmoid))
    o_ref = torch.randn(B, H, N, D, dtype=o_pt_dt)
    g_ref = torch.randn(B, N, C, dtype=torch.bfloat16)
    dg_ref = torch.randn(B, N, C, dtype=torch.bfloat16)

    o64 = o_ref.double().requires_grad_(True)
    g64 = g_ref.double().requires_grad_(True)
    om64 = o64.permute(0, 2, 1, 3).reshape(B, N, C)
    y64 = om64 * (torch.sigmoid(g64) if gate_sigmoid else g64)
    (y64 * dg_ref.double()).sum().backward()

    with ag.tape():
        o_t = ag.Tensor(_to_tt(ttnn, o_ref, o_tt_dt, device), requires_grad=True)
        g_t = ag.Tensor(_to_tt(ttnn, g_ref, ttnn.bfloat16, device), requires_grad=True)
        y_t = rqkv.merge_heads_gate(o_t, g_t, gate_sigmoid=gate_sigmoid, out_dtype=ttnn.bfloat16)
        assert y_t is not None
        y_got = _to_torch(ttnn, y_t.value)
        ag.backward([y_t], [_to_tt(ttnn, dg_ref, ttnn.bfloat16, device)])
        do_got = _to_torch(ttnn, o_t.grad)
        dg_got = _to_torch(ttnn, g_t.grad)

    assert not torch.isnan(y_got).any() and not torch.isnan(do_got).any() and not torch.isnan(dg_got).any()
    # bf16 output quantization floor is ~2.5e-3 rel_l2, PCC >= 0.99999
    assert _pcc(y_got, y64) >= 0.99998, f"y pcc={_pcc(y_got, y64):.7f}"
    assert _pcc(do_got, o64.grad) >= 0.99999, f"do pcc={_pcc(do_got, o64.grad):.7f}"
    assert _pcc(dg_got, g64.grad) >= 0.99998, f"dg pcc={_pcc(dg_got, g64.grad):.7f}"
    if o_dt_name == "float32":
        assert _rel_l2(do_got, o64.grad) < 5e-4, f"do rel={_rel_l2(do_got, o64.grad):.3e}"
