"""Device tests and microbench for RFD3 120-core dit_mcast DiT kernels (`RFD3_DIT_MCAST_T`, `RFD3_DIT_MCAST_O`)."""
import time

import pytest
import torch
import torch.nn.functional as F

import ttnn
from tt_bio import dit_mcast as DM
from tt_bio.addcmul_at import addcmul_at
from tt_bio.tenstorrent import get_device

pytestmark = pytest.mark.device


@pytest.fixture
def device():
    return get_device()


def _to_tt(t, dev, dtype=ttnn.bfloat16):
    return ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


def _require_12x10(dev):
    gs = dev.compute_with_storage_grid_size()
    if int(gs.x) < 12 or int(gs.y) < 10:
        pytest.skip(f"needs 12x10 grid (p150a), got {gs.x}x{gs.y}")


def _bench(dev, fn, n=30):
    y = fn()
    ttnn.deallocate(y)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(n):
        y = fn()
        ttnn.deallocate(y)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / n


def test_rfd3_fc12g_b2a_10x12_accuracy_and_perf(device):
    _require_12x10(device)
    torch.manual_seed(0)
    M, K, H, N = 704, 768, 1536, 768
    a = torch.randn(1, M, K, dtype=torch.bfloat16) * 0.5
    resid = torch.randn(1, M, N, dtype=torch.bfloat16) * 0.5
    gates_wide = torch.sigmoid(torch.randn(1, M, 2 * 18 * N, dtype=torch.bfloat16))
    w1 = torch.randn(K, H, dtype=torch.bfloat16) * (K ** -0.5)
    w2 = torch.randn(K, H, dtype=torch.bfloat16) * (K ** -0.5)
    w3 = torch.randn(H, N, dtype=torch.bfloat16) * (H ** -0.5)
    w12 = DM.interleave_w2_8x12(w1.contiguous(), w2.contiguous())

    at = _to_tt(a, device)
    rt = _to_tt(resid, device)
    gt = _to_tt(gates_wide, device)
    w1t, w2t, w3t, w12t = _to_tt(w1, device), _to_tt(w2, device), _to_tt(w3, device), _to_tt(w12, device)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    off = 3 * N
    gate_win = (gt, off, N, None)

    ref64 = resid.double() + (
        (F.silu(a.double() @ w1.double()) * (a.double() @ w2.double())) @ w3.double()
    ) * gates_wide[..., off:off + N].double()

    def run_split():
        left = ttnn.linear(at, w1t, activation="silu", compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        right = ttnn.linear(at, w2t, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        h = ttnn.multiply(left, right)
        ttnn.deallocate(left)
        ttnn.deallocate(right)
        upd = ttnn.linear(h, w3t, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        ttnn.deallocate(h)
        out = addcmul_at(rt, upd, gt, N, z_off=off)
        if out is None:
            out = ttnn.add(rt, ttnn.multiply(upd, gt[..., off:off + N]))
        ttnn.deallocate(upd)
        return out

    def run_fused():
        return DM.fc12g_b2a_10x12(
            at, w12t, w3t, gate_win, rt, ckc,
            exact_partials=True, sig_gate=False, two_prod=True,
        )

    out_split = run_split()
    out_fused = run_fused()
    assert out_fused is not None, "fc12g_b2a_10x12 returned None"
    got_split = ttnn.to_torch(out_split).double()
    got_fused = ttnn.to_torch(out_fused).double()

    err_split = (got_split - ref64).abs().max().item()
    err_fused = (got_fused - ref64).abs().max().item()
    pcc = torch.corrcoef(torch.stack([got_fused.flatten(), ref64.flatten()]))[0, 1].item()
    assert pcc > 0.9999, f"PCC={pcc} err_fused={err_fused} err_split={err_split}"
    assert err_fused <= max(err_split * 2.0, 2e-2), f"err_fused={err_fused} vs err_split={err_split}"

    us_split = _bench(device, run_split)
    us_fused = _bench(device, run_fused)
    print(f"\nRFD3 fc12g_b2a_10x12 ({M},{K},{H}->{N}): pcc={pcc:.6f} err_fused={err_fused:.5f} err_split={err_split:.5f} | "
          f"split={us_split:.1f} us  fused={us_fused:.1f} us  save={us_split - us_fused:.1f} us")


def test_rfd3_matmul_gate_add_10x12_accuracy_and_perf(device):
    _require_12x10(device)
    torch.manual_seed(0)
    M, K, N = 704, 1024, 768
    o = torch.randn(1, M, K, dtype=torch.bfloat16) * 0.5
    gg = torch.randn(1, M, K, dtype=torch.bfloat16)
    resid = torch.randn(1, M, N, dtype=torch.bfloat16) * 0.5
    gates_wide = torch.sigmoid(torch.randn(1, M, 2 * 18 * N, dtype=torch.bfloat16))
    w_o = torch.randn(K, N, dtype=torch.bfloat16) * (K ** -0.5)

    ot = _to_tt(o, device)
    ggt = _to_tt(gg, device)
    rt = _to_tt(resid, device)
    gt = _to_tt(gates_wide, device)
    wot = _to_tt(w_o, device)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    off = 2 * N
    gate_win = (gt, off, N, None)

    ref64 = resid.double() + (
        (o.double() * torch.sigmoid(gg.double())) @ w_o.double()
    ) * gates_wide[..., off:off + N].double()

    def run_split():
        og = ttnn.multiply(ot, ggt, input_tensor_b_activations=[ttnn.UnaryOpType.SIGMOID])
        upd = ttnn.linear(og, wot, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        ttnn.deallocate(og)
        out = addcmul_at(rt, upd, gt, N, z_off=off)
        if out is None:
            out = ttnn.add(rt, ttnn.multiply(upd, gt[..., off:off + N]))
        ttnn.deallocate(upd)
        return out

    def run_fused():
        return DM.matmul_gate_add_10x12(
            ot, wot, gate_win, rt, ckc,
            sig_gate=False, in_gate=ggt, in_gate_presig=False,
        )

    out_split = run_split()
    out_fused = run_fused()
    assert out_fused is not None, "matmul_gate_add_10x12 returned None"
    got_split = ttnn.to_torch(out_split).double()
    got_fused = ttnn.to_torch(out_fused).double()

    err_split = (got_split - ref64).abs().max().item()
    err_fused = (got_fused - ref64).abs().max().item()
    pcc = torch.corrcoef(torch.stack([got_fused.flatten(), ref64.flatten()]))[0, 1].item()
    assert pcc > 0.9999, f"PCC={pcc} err_fused={err_fused} err_split={err_split}"
    assert err_fused <= max(err_split * 2.0, 2e-2), f"err_fused={err_fused} vs err_split={err_split}"

    us_split = _bench(device, run_split)
    us_fused = _bench(device, run_fused)
    print(f"\nRFD3 matmul_gate_add_10x12 ({M},{K}->{N}): pcc={pcc:.6f} err_fused={err_fused:.5f} err_split={err_split:.5f} | "
          f"split={us_split:.1f} us  fused={us_fused:.1f} us  save={us_split - us_fused:.1f} us")
