"""CPU contract tests and on-device Blackhole parity/leak/microbench tests for fused RFD4 SwiGLU.

Covers:
  - Package data globs (`pyproject.toml`) include all `tt_bio/kernels/rfd4_swiglu/*` sources.
  - Eligibility gates (shape alignment, dtype, layout, sharding, `SWIGLU_FUSED` / `SWIGLU_PACKED_W12`).
  - Pure-Python reference check of the cancellation-free `dsilu` identity over [-88, 88].
  - On-device standalone fwd + bwd parity (packed & split, bf16 & fp32 cotangent, masked/zero rows,
    ragged token lengths, extreme gate magnitudes) against float64 PyTorch (`rel_diff < 1e-3`,
    `PCC >= 0.99995`, `0` NaNs).
  - Full taped `Transition` and `TrunkBlock` forward + backward parity (input + all weight grads)
    and zero DRAM leak across repeated steps.
"""
from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from tt_bio.rfd4 import swiglu_fused as SW


# ---------------------------------------------------------------------------
# CPU tests (no device required)
# ---------------------------------------------------------------------------

def test_kernel_sources_exist_and_packaged():
    kdir = SW.KERNEL_DIR
    expected = {
        "swiglu_sfpu.hpp",
        "work_slice.hpp",
        "reader_fwd.cpp",
        "writer_fwd.cpp",
        "compute_fwd.cpp",
        "reader_bw.cpp",
        "writer_bw.cpp",
        "compute_bw.cpp",
    }
    found = {p.name for p in kdir.iterdir() if p.is_file()}
    assert expected.issubset(found), f"Missing kernel files: {expected - found}"

    pyproject = Path(__file__).resolve().parent.parent / "pyproject.toml"
    text = pyproject.read_text()
    assert "kernels/**/*.cpp" in text and "kernels/**/*.hpp" in text


def test_cancellation_free_dsilu_math_float64():
    """Verify the kernel's cancellation-free silu/dsilu algebra matches exact float64 over [-88, 88]."""
    g = torch.cat([
        torch.linspace(-88.0, 88.0, 20001, dtype=torch.float64),
        torch.tensor([0.0, -0.0, -1e-6, 1e-6, -20.0, 20.0, -88.0, 88.0], dtype=torch.float64),
    ])
    g_req = g.clone().requires_grad_(True)
    ref_silu = torch.nn.functional.silu(g_req)
    ref_dsilu = torch.autograd.grad(ref_silu.sum(), g_req)[0]

    e = torch.exp(-g.abs())
    y = 1.0 / (1.0 + e)
    s = torch.where(g < 0.0, e * y, y)
    om = torch.where(g < 0.0, y, e * y)
    silu = g * s
    dsilu = s + silu * om

    assert not torch.isnan(silu).any() and not torch.isnan(dsilu).any()
    assert not torch.isinf(silu).any() and not torch.isinf(dsilu).any()
    assert (silu - ref_silu.detach()).abs().max().item() < 1e-13
    assert (dsilu - ref_dsilu).abs().max().item() < 1e-13


def test_eligibility_gates_cpu(monkeypatch):
    import ttnn

    def fake_tensor(shape, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, interleaved=True):
        mc = SimpleNamespace(
            memory_layout=ttnn.TensorMemoryLayout.INTERLEAVED if interleaved else ttnn.TensorMemoryLayout.HEIGHT_SHARDED
        )
        return SimpleNamespace(shape=shape, dtype=dtype, layout=layout, memory_config=lambda: mc)

    monkeypatch.setattr(SW, "SWIGLU_FUSED", True)
    monkeypatch.setattr(SW, "SWIGLU_PACKED_W12", True)

    assert SW.packed_w12_eligible(ttnn.bfloat16, 2048)
    assert not SW.packed_w12_eligible(ttnn.float32, 2048)
    assert not SW.packed_w12_eligible(ttnn.bfloat16, 48)

    xg_ok = fake_tensor((4, 256, 4096))
    d_ok = fake_tensor((4, 256, 2048))
    d_fp32 = fake_tensor((4, 256, 2048), dtype=ttnn.float32)
    a_ok = fake_tensor((4, 256, 2048))
    g_ok = fake_tensor((4, 256, 2048))

    assert SW.eligible_fwd_packed(xg_ok)
    assert not SW.eligible_fwd_packed(fake_tensor((4, 256, 4096), dtype=ttnn.float32))
    assert not SW.eligible_fwd_packed(fake_tensor((4, 256, 96)))  # not divisible by 64
    assert not SW.eligible_fwd_packed(fake_tensor((4, 256, 4096), interleaved=False))
    assert not SW.eligible_fwd_packed(fake_tensor((4, 256, 4096), layout=ttnn.ROW_MAJOR_LAYOUT))

    assert SW.eligible_bw_packed(d_ok, xg_ok)
    assert SW.eligible_bw_packed(d_fp32, xg_ok)
    assert not SW.eligible_bw_packed(fake_tensor((4, 256, 1024)), xg_ok)

    assert SW.eligible_fwd_split(a_ok, g_ok)
    assert not SW.eligible_fwd_split(a_ok, fake_tensor((4, 256, 1024)))
    assert SW.eligible_bw_split(d_ok, a_ok, g_ok)
    assert SW.eligible_bw_split(d_fp32, a_ok, g_ok)

    monkeypatch.setattr(SW, "SWIGLU_FUSED", False)
    assert not SW.packed_w12_eligible(ttnn.bfloat16, 2048)
    assert not SW.eligible_fwd_packed(xg_ok)
    assert not SW.eligible_bw_packed(d_ok, xg_ok)
    assert not SW.eligible_fwd_split(a_ok, g_ok)
    assert not SW.eligible_bw_split(d_ok, a_ok, g_ok)


# ---------------------------------------------------------------------------
# Device parity & DRAM-leak tests
# ---------------------------------------------------------------------------

def _metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    assert not torch.isnan(g).any(), "NaN in device output"
    assert not torch.isinf(g).any(), "Inf in device output"
    rel_l2 = ((g - r).pow(2).sum().sqrt() / r.pow(2).sum().sqrt().clamp_min(1e-12)).item()
    pcc = torch.corrcoef(torch.stack([g, r]))[0, 1].item()
    return rel_l2, pcc


def _open_dev():
    import os
    from tt_bio import tenstorrent as T
    if os.environ.get("TT_BIO_DIRECT_OPEN") == "1":
        if T._device is None:
            T._device = T._open_and_init_device(0)
        return T._device
    return T.get_device()


def _to_dev(t: torch.Tensor, dev, dtype=None):
    import ttnn
    dt = ttnn.bfloat16 if dtype is None else dtype
    return ttnn.from_torch(
        t.to(torch.float32).contiguous(),
        dtype=dt,
        layout=ttnn.TILE_LAYOUT,
        device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.device
@pytest.mark.parametrize("shape", [(1, 256, 2048), (4, 256, 2048), (1, 100, 256)], ids=["mbs1", "mbs4", "ragged100"])
@pytest.mark.parametrize("d_dtype", ["bf16", "fp32"])
def test_standalone_swiglu_packed_and_split_parity(shape, d_dtype):
    import ttnn
    dev = _open_dev()
    b, n, h = shape
    gen = torch.Generator().manual_seed(42 + b * 7 + n)
    a = torch.randn(b, n, h, generator=gen, dtype=torch.bfloat16)
    g = torch.randn(b, n, h, generator=gen, dtype=torch.bfloat16) * 2.5
    # Exercise zero/masked rows and extreme gate magnitudes.
    if n >= 64:
        a[:, -16:, :] = 0.0
        g[:, -16:, :] = 0.0
        g[:, 0, :32] = torch.linspace(-60.0, 60.0, 32, dtype=torch.bfloat16)
    d_raw = torch.randn(b, n, h, generator=gen, dtype=torch.float32 if d_dtype == "fp32" else torch.bfloat16)
    if n >= 64:
        d_raw[:, -16:, :] = 0.0

    # Float64 reference on exact bf16 inputs.
    a64 = a.double().requires_grad_(True)
    g64 = g.double().requires_grad_(True)
    h_ref = a64 * torch.nn.functional.silu(g64)
    da_ref, dg_ref = torch.autograd.grad(h_ref, (a64, g64), grad_outputs=d_raw.double())
    h_ref = h_ref.detach()

    xg = torch.cat([a, g], dim=-1)
    xg_dev = _to_dev(xg, dev, ttnn.bfloat16)
    a_dev = _to_dev(a, dev, ttnn.bfloat16)
    g_dev = _to_dev(g, dev, ttnn.bfloat16)
    dt = ttnn.float32 if d_dtype == "fp32" else ttnn.bfloat16
    d_dev = _to_dev(d_raw, dev, dt)

    # Packed fwd + bwd
    h_p = SW.swiglu_fwd_packed(xg_dev)
    dxg_p = SW.swiglu_bw_packed(d_dev, xg_dev)
    h_p_host = ttnn.to_torch(h_p)[:b, :n, :h]
    dxg_host = ttnn.to_torch(dxg_p)[:b, :n, : 2 * h]
    da_p_host, dg_p_host = dxg_host[..., :h], dxg_host[..., h:]

    # Split fwd + bwd
    h_s = SW.swiglu_fwd_split(a_dev, g_dev)
    da_s, dg_s = SW.swiglu_bw_split(d_dev, a_dev, g_dev)
    h_s_host = ttnn.to_torch(h_s)[:b, :n, :h]
    da_s_host = ttnn.to_torch(da_s)[:b, :n, :h]
    dg_s_host = ttnn.to_torch(dg_s)[:b, :n, :h]

    # Packed and split must be bit-identical!
    assert torch.equal(h_p_host, h_s_host)
    assert torch.equal(da_p_host, da_s_host)
    assert torch.equal(dg_p_host, dg_s_host)

    # Check exact zeros on masked rows.
    if n >= 64:
        assert h_p_host[:, -16:, :].abs().max().item() == 0.0
        assert da_p_host[:, -16:, :].abs().max().item() == 0.0
        assert dg_p_host[:, -16:, :].abs().max().item() == 0.0

    # Strict parity vs float64 reference (and exact <=1 ULP vs bf16-rounded float64).
    for name, got, ref in (("fwd", h_p_host, h_ref), ("da", da_p_host, da_ref), ("dg", dg_p_host, dg_ref)):
        rel64, pcc = _metrics(got, ref)
        assert pcc >= 0.99995, f"{shape} {d_dtype} {name}: pcc={pcc:.7f} < 0.99995"
        if got.dtype == torch.bfloat16:
            ref_bf = ref.to(torch.bfloat16)
            rel_bf, _ = _metrics(got, ref_bf)
            floor_rel, _ = _metrics(ref_bf, ref)
            u_g = got.view(torch.int16).to(torch.int32)
            u_r = ref_bf.view(torch.int16).to(torch.int32)
            u_g = torch.where(u_g < 0, -0x8000 - u_g, u_g)
            u_r = torch.where(u_r < 0, -0x8000 - u_r, u_r)
            max_ulp = int((u_g - u_r).abs().max().item())
            assert rel_bf < 1e-3, f"{shape} {d_dtype} {name}: rel_bf={rel_bf:.3e} >= 1e-3"
            assert rel64 <= max(1e-3, 1.05 * floor_rel), f"{shape} {d_dtype} {name}: rel64={rel64:.3e} vs floor={floor_rel:.3e}"
            assert max_ulp <= 1, f"{shape} {d_dtype} {name}: max_ulp={max_ulp} > 1"
        else:
            assert rel64 < 1e-4, f"{shape} {d_dtype} {name}: rel64={rel64:.3e} >= 1e-4"

    for t in (xg_dev, a_dev, g_dev, d_dev, h_p, dxg_p, h_s, da_s, dg_s):
        ttnn.deallocate(t)


@pytest.mark.device
def test_transition_and_trunk_block_taped_parity_and_no_dram_leak():
    import ttnn
    from tt_bio import autograd as ag, tenstorrent as T
    from tt_bio.rfd4 import trunk as TR
    from tt_bio.train.folds import Folds
    import rfd4_reference as REF

    dev = _open_dev()
    ckc = TR.compute_kernel_config()
    b, n, d, dp, dc, heads = 2, 128, 768, 384, 256, 12
    w = REF.block_weights(d, dp, dc, heads, seed=7)
    x, z, cond, mask = REF.block_inputs(b, n, d, dp, dc, lengths=[96, 128], seed=8)
    g_out = torch.randn(b, n, d, generator=torch.Generator().manual_seed(9), dtype=torch.bfloat16)

    # 1. Transition taped forward + backward parity (fused packed vs float64 reference).
    tr_w = {k[len("transition.transition."):]: v for k, v in w.items() if k.startswith("transition.transition.")}
    folds = Folds(tr_w)
    with folds.recording() as leaves:
        mod = TR.Transition(T.WeightScope(leaves), ckc, dtype=ttnn.bfloat16)
    assert mod.fc_xg is not None
    for _p, _o, _k, t in T.walk_device_weights(mod):
        ag.parameter(t)

    x_dev = _to_dev(x.bfloat16(), dev)
    go_dev = _to_dev(g_out, dev)

    with ag.tape():
        xt = ag.Tensor(x_dev, requires_grad=True)
        yt = mod(xt)
    ag.backward(yt, go_dev)
    y_got = ttnn.to_torch(yt.value).double()
    dx_got = ttnn.to_torch(xt.grad).double()
    ttnn.deallocate(xt.grad); xt.grad = None
    ttnn.deallocate(yt.value)
    folds.tape_backward()

    # PyTorch float64 reference on bf16 inputs & weights.
    x_ref = x.bfloat16().double().requires_grad_(True)
    w_sw_ref = tr_w["swish_linear.0.weight"].bfloat16().double().requires_grad_(True)
    w_out_ref = tr_w["linear_out.weight"].bfloat16().double().requires_grad_(True)
    xg_ref = x_ref @ w_sw_ref.t()
    a_r, g_r = xg_ref.chunk(2, dim=-1)
    y_ref = (a_r * torch.nn.functional.silu(g_r)) @ w_out_ref.t()
    dx_ref, dw_sw_ref, dw_out_ref = torch.autograd.grad(
        y_ref, (x_ref, w_sw_ref, w_out_ref), grad_outputs=g_out.double()
    )

    for name, got, ref in (
        ("Transition.y", y_got, y_ref.detach()),
        ("Transition.dx", dx_got, dx_ref),
        ("Transition.dW_sw", folds.leaves["swish_linear.0.weight"].grad, dw_sw_ref),
        ("Transition.dW_out", folds.leaves["linear_out.weight"].grad, dw_out_ref),
    ):
        rel, pcc = _metrics(got, ref)
        assert rel < 1e-2, f"{name}: rel_l2={rel:.3e}"
        assert pcc >= 0.99995, f"{name}: pcc={pcc:.7f}"

    # 1b. DeviceFolds (on-card tape_backward + refold) parity on packed Transition.
    from tt_bio.train.folds import DeviceFolds
    dfolds = DeviceFolds(tr_w, dev)
    with dfolds.recording() as dleaves:
        dmod = TR.Transition(T.WeightScope(dleaves), ckc, dtype=ttnn.bfloat16)
    dfolds.bind(dmod)
    for _p, _o, _k, t in T.walk_device_weights(dmod):
        ag.parameter(t)
    dev_masters = {
        k: ttnn.from_torch(v.detach().float().contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        for k, v in dfolds.leaves.items()
    }
    with ag.tape():
        xt = ag.Tensor(x_dev, requires_grad=True)
        yt = dmod(xt)
    ag.backward(yt, go_dev)
    ttnn.deallocate(xt.grad); xt.grad = None
    ttnn.deallocate(yt.value)
    dev_grads, idle = dfolds.tape_backward(dev_masters)
    assert not idle, f"DeviceFolds idle handles: {idle}"
    for k, ref in (("swish_linear.0.weight", dw_sw_ref), ("linear_out.weight", dw_out_ref)):
        g_host = ttnn.to_torch(dev_grads[k])[: ref.shape[0], : ref.shape[1]].double()
        rel, pcc = _metrics(g_host, ref)
        assert rel < 1e-2 and pcc >= 0.99995, f"DeviceFolds.{k}: rel={rel:.3e} pcc={pcc:.7f}"
        ttnn.deallocate(dev_grads[k])
    dfolds.refold(dev_masters)
    for t in dev_masters.values():
        ttnn.deallocate(t)

    # 2. Repeated TrunkBlock taped forward + backward: verify 0 NaNs and no DRAM leak.
    pair = mask[:, :, None] * mask[:, None, :]
    bias_mask = torch.where(pair.bool(), 0.0, REF.NEG_INF)[:, None]
    blk_folds = Folds(w)
    with blk_folds.recording() as leaves:
        blk = TR.TrunkBlock(T.WeightScope(leaves), ckc, heads, dtype=ttnn.bfloat16)
    for _p, _o, _k, t in T.walk_device_weights(blk):
        ag.parameter(t)

    zt = _to_dev(z.bfloat16(), dev)
    ct = _to_dev(cond.bfloat16(), dev)
    mt = _to_dev(mask[..., None].bfloat16(), dev)
    bt = _to_dev(bias_mask.bfloat16(), dev)

    def _dram_used():
        ttnn.synchronize_device(dev)
        return sum(int(v) for v in dev.get_memory_view(ttnn.BufferType.DRAM).values()) if hasattr(dev, "get_memory_view") else 0

    dram_hist = []
    for step in range(4):
        for p in blk_folds.leaves.values():
            p.grad = None
        with ag.tape():
            xt = ag.Tensor(x_dev, requires_grad=True)
            yt = blk(xt, zt, ct, mt, bt)
        ag.backward(yt, go_dev)
        y_h = ttnn.to_torch(yt.value)
        assert not torch.isnan(y_h).any() and not torch.isinf(y_h).any()
        if xt.grad is not None:
            ttnn.deallocate(xt.grad)
            xt.grad = None
        ttnn.deallocate(yt.value)
        blk_folds.tape_backward()
        dram_hist.append(_dram_used())

    # Steps 1..3 must show flat DRAM (no leak across iterations).
    assert dram_hist[-1] == dram_hist[1], f"DRAM grew across steps: {dram_hist}"
    for t in (x_dev, go_dev, zt, ct, mt, bt):
        ttnn.deallocate(t)
