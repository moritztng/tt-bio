"""Device tests and microbench for RFD3 fused mm_gate SwiGLU transition (`RFD3_DIT_MMG`)."""
import time

import pytest
import torch
import torch.nn.functional as F

import ttnn
from tt_bio import mm_gate as MG
from tt_bio.rfd4 import swiglu_fused as SW
from tt_bio.tenstorrent import get_device

pytestmark = pytest.mark.device


@pytest.fixture
def device():
    return get_device()


def _to_tt(t, dev):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize("M,K,H", [
    (704, 768, 1536),   # DiT block
    (6080, 128, 256),   # Atom encoder/decoder block (6051 atoms padded to 32)
])
def test_rfd3_mm_gate_accuracy_and_perf(device, M, K, H):
    torch.manual_seed(0)
    x = torch.randn(1, M, K, dtype=torch.bfloat16) * 0.5
    w1 = torch.randn(K, H, dtype=torch.bfloat16) * (K ** -0.5)
    w2 = torch.randn(K, H, dtype=torch.bfloat16) * (K ** -0.5)
    w12_packed = torch.cat([w2, w1], dim=1).contiguous()
    w12_inter = MG.interleave(w1.contiguous(), w2.contiguous(), 32)

    xt = _to_tt(x, device)
    w1t, w2t = _to_tt(w1, device), _to_tt(w2, device)
    w12pt, w12it = _to_tt(w12_packed, device), _to_tt(w12_inter, device)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )

    plan = SW._fc_mm_gate_plan(xt, w12it, ckc)
    assert plan is not None, f"_fc_mm_gate_plan declined ({M}, {K}, {H})"
    cfg, grid, p_ckc, rfd4_sfpu, gate_group = plan

    # Accuracy vs float64
    ref64 = F.silu(x.double() @ w1.double()) * (x.double() @ w2.double())
    out_mmg = MG.gated(
        xt, w12it, cfg, p_ckc, grid, out_dtype=ttnn.bfloat16,
        pair_interleave=True, rfd4_sfpu=rfd4_sfpu, gate_group=gate_group,
    )
    assert out_mmg is not None, "mm_gate.gated returned None"
    got_mmg = ttnn.to_torch(out_mmg).double()

    left = ttnn.linear(xt, w1t, activation="silu", compute_kernel_config=ckc, dtype=ttnn.bfloat16)
    right = ttnn.linear(xt, w2t, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
    got_split = ttnn.to_torch(ttnn.multiply(left, right)).double()

    err_split = (got_split - ref64).abs().max().item()
    err_mmg = (got_mmg - ref64).abs().max().item()
    pcc = torch.corrcoef(torch.stack([got_mmg.flatten(), ref64.flatten()]))[0, 1].item()
    assert pcc > 0.9999, f"PCC={pcc} err_mmg={err_mmg} err_split={err_split}"
    assert err_mmg <= max(err_split * 2.0, 2e-2), f"err_mmg={err_mmg} vs err_split={err_split}"

    def _bench(fn, n=20):
        fn()
        ttnn.synchronize_device(device)
        t0 = time.perf_counter()
        for _ in range(n):
            y = fn()
            ttnn.deallocate(y)
        ttnn.synchronize_device(device)
        return (time.perf_counter() - t0) * 1e6 / n

    def run_split():
        a = ttnn.linear(xt, w1t, activation="silu", compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        b = ttnn.linear(xt, w2t, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        c = ttnn.multiply(a, b)
        ttnn.deallocate(a)
        ttnn.deallocate(b)
        return c

    def run_dsw():
        xg = ttnn.linear(xt, w12pt, compute_kernel_config=ckc, dtype=ttnn.bfloat16)
        h = SW.swiglu_fwd_packed(xg)
        ttnn.deallocate(xg)
        return h

    def run_mmg():
        return MG.gated(
            xt, w12it, cfg, p_ckc, grid, out_dtype=ttnn.bfloat16,
            pair_interleave=True, rfd4_sfpu=rfd4_sfpu, gate_group=gate_group,
        )

    us_split = _bench(run_split)
    us_dsw = _bench(run_dsw)
    us_mmg = _bench(run_mmg)
    print(f"\n({M},{K},{H}) grid={grid} cfg={cfg} pcc={pcc:.6f} err_mmg={err_mmg:.5f} err_split={err_split:.5f} | "
          f"split={us_split:.1f} us  dsw={us_dsw:.1f} us  mmg={us_mmg:.1f} us")
