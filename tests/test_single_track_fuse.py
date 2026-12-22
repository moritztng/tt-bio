"""Parity and decline-guard tests for tt_bio.single_track_fuse (8x12 [1,512,384] kernels)."""
import os
import pytest
import torch
import torch.nn.functional as F

if os.environ.get("TT_BIO_DEVICE_TESTS") != "1":
    pytest.skip("device test: set TT_BIO_DEVICE_TESTS=1", allow_module_level=True)

import ttnn
from tt_bio import single_track_fuse as stf, tenstorrent as T


def _pcc(a: torch.Tensor, b: torch.Tensor) -> float:
    x = a.double().reshape(-1)
    y = b.double().reshape(-1)
    x = x - x.mean()
    y = y - y.mean()
    return float((x * y).sum() / (x.norm() * y.norm() + 1e-30))


@pytest.fixture(scope="module")
def dev():
    T.ensure_p300_mesh_descriptor()
    d = ttnn.open_device(device_id=0)
    yield d
    T._close_device_locked(d)


def _ckc(fid=ttnn.MathFidelity.HiFi2):
    return ttnn.WormholeComputeKernelConfig(
        math_fidelity=fid, math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True
    )


@pytest.mark.parametrize("w_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
@pytest.mark.parametrize("fid", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4])
def test_qkvg_384_parity(dev, w_dtype, fid):
    torch.manual_seed(42)
    s_h = torch.randn(1, 512, 384, dtype=torch.bfloat16)
    lw_h = torch.randn(384, dtype=torch.bfloat16)
    lb_h = torch.randn(384, dtype=torch.bfloat16)
    wq_h = torch.randn(384, 1536, dtype=torch.float32) * 0.05
    bq_h = torch.randn(1536, dtype=torch.float32) * 0.05
    wg_h = torch.randn(384, 512, dtype=torch.float32) * 0.05

    sn = F.layer_norm(s_h.double(), (384,), lw_h.double(), lb_h.double(), eps=1e-5)
    q_ref = sn @ wq_h.double() + bq_h.double()
    g_ref = sn @ wg_h.double()

    s_d = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    lw_d = ttnn.from_torch(lw_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    lb_d = ttnn.from_torch(lb_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    wq_d = ttnn.from_torch(wq_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    bq_d = ttnn.from_torch(bq_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    wg_d = ttnn.from_torch(wg_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)

    res = stf.apb_single_qkvg_384(s_d, lw_d, lb_d, wq_d, bq_d, wg_d, _ckc(fid))
    assert res is not None
    q_out = ttnn.to_torch(res[0])
    g_out = ttnn.to_torch(res[1])
    assert torch.isfinite(q_out).all() and torch.isfinite(g_out).all()
    bar = 0.9995 if w_dtype == ttnn.bfloat16 else 0.998
    assert _pcc(q_out, q_ref) >= bar
    assert _pcc(g_out, g_ref) >= bar


@pytest.mark.parametrize("has_resid", [True, False])
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_gres_384_parity(dev, has_resid, w_dtype):
    torch.manual_seed(43)
    o_h = torch.randn(1, 512, 512, dtype=torch.bfloat16)
    g_h = torch.randn(1, 512, 512, dtype=torch.bfloat16)
    wo_h = torch.randn(512, 384, dtype=torch.float32) * 0.05
    r_h = torch.randn(1, 512, 384, dtype=torch.bfloat16)

    ref = (o_h.double() * torch.sigmoid(g_h.double())) @ wo_h.double()
    if has_resid:
        ref = ref + r_h.double()

    o_d = ttnn.from_torch(o_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    g_d = ttnn.from_torch(g_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    wo_d = ttnn.from_torch(wo_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    r_d = ttnn.from_torch(r_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) if has_resid else None

    res = stf.apb_single_gres_384(o_d, g_d, wo_d, r_d, _ckc(ttnn.MathFidelity.HiFi2))
    assert res is not None
    out = ttnn.to_torch(res)
    assert torch.isfinite(out).all()
    bar = 0.9995 if w_dtype == ttnn.bfloat16 else 0.998
    assert _pcc(out, ref) >= bar


@pytest.mark.parametrize("has_resid", [True, False])
@pytest.mark.parametrize("w_dtype", [ttnn.bfloat8_b, ttnn.bfloat16])
def test_swiglu_384_parity(dev, has_resid, w_dtype):
    torch.manual_seed(44)
    s_h = torch.randn(1, 512, 384, dtype=torch.bfloat16)
    lw_h = torch.randn(384, dtype=torch.bfloat16)
    lb_h = torch.randn(384, dtype=torch.bfloat16)
    w1_h = torch.randn(384, 1536, dtype=torch.float32) * 0.05
    w2_h = torch.randn(384, 1536, dtype=torch.float32) * 0.05
    w3_h = torch.randn(1536, 384, dtype=torch.float32) * 0.05
    r_h = torch.randn(1, 512, 384, dtype=torch.bfloat16)

    sn = F.layer_norm(s_h.double(), (384,), lw_h.double(), lb_h.double(), eps=1e-5)
    ref = (F.silu(sn @ w1_h.double()) * (sn @ w2_h.double())) @ w3_h.double()
    if has_resid:
        ref = ref + r_h.double()

    w12_h = stf.interleave_w12_384(w1_h, w2_h)
    s_d = ttnn.from_torch(s_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    lw_d = ttnn.from_torch(lw_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    lb_d = ttnn.from_torch(lb_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    w12_d = ttnn.from_torch(w12_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    w3_d = ttnn.from_torch(w3_h, dtype=w_dtype, layout=ttnn.TILE_LAYOUT, device=dev)
    r_d = ttnn.from_torch(r_h, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev) if has_resid else None

    res = stf.trans_single_swiglu_384(s_d, lw_d, lb_d, w12_d, w3_d, r_d, _ckc(ttnn.MathFidelity.HiFi2))
    assert res is not None
    out = ttnn.to_torch(res)
    assert torch.isfinite(out).all()
    bar = 0.9995 if w_dtype == ttnn.bfloat16 else 0.998
    assert _pcc(out, ref) >= bar


def test_ragged_declines(dev):
    s_bad = ttnn.zeros((1, 256, 384), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    lw = ttnn.zeros((384,), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    wq = ttnn.zeros((384, 1536), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    bq = ttnn.zeros((1536,), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    wg = ttnn.zeros((384, 512), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)
    assert stf.apb_single_qkvg_384(s_bad, lw, lw, wq, bq, wg, _ckc()) is None
