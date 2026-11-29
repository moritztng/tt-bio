"""`bmm_res` on a batch [B, C, M, K] @ [B, C, K, N] returns, design by design, the bits of the same call on one design.

RFD4 runs its triangle multiplication on a sample batch as one call (`pair_batch`). The kernel used to decline any
leading dimension but 1, so a batch fell back to ttnn.matmul: 14.7 ms a call at 4 designs of 352 tokens on a Wormhole
chip against 4 x 1.06 ms for the same designs one at a time.

Run: TT_VISIBLE_DEVICES=<card> python3 -m pytest tests/test_bmm_res_batch_hw.py
"""
import pytest
import torch
import ttnn

from tt_bio import bmm_res
from tt_bio import tenstorrent as T


@pytest.mark.parametrize("ta,tb,out_dtype", [(False, False, ttnn.bfloat16), (True, False, ttnn.bfloat16),
                                             (False, True, ttnn.bfloat16), (True, False, ttnn.bfloat8_b)])
def test_batched_call_is_the_per_design_call(ta, tb, out_dtype):
    dev = T.get_device()
    B, C, n = 3, 40, 352
    g = torch.Generator().manual_seed(n + 2 * ta + tb)
    a = torch.randn(B, C, n, n, generator=g).to(torch.bfloat16)
    b = (torch.randn(B, C, n, n, generator=g) * n ** -0.5).to(torch.bfloat16)
    up = lambda t: ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                                   memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ckc = ttnn.WormholeComputeKernelConfig(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                                           fp32_dest_acc_en=True, packer_l1_acc=False)
    run = lambda x, y: bmm_res.matmul(up(x), up(y), compute_kernel_config=ckc, transpose_a=ta, transpose_b=tb,
                                      out_dtype=out_dtype)
    out = run(a, b)
    assert out is not None and list(out.shape) == [B, C, n, n]
    got = ttnn.to_torch(out)
    for i in range(B):
        assert torch.equal(got[i:i + 1], ttnn.to_torch(run(a[i:i + 1], b[i:i + 1]))), f"design {i}"
    a64, b64 = a.double(), b.double()
    r64 = (a64.transpose(-1, -2) if ta else a64) @ (b64.transpose(-1, -2) if tb else b64)
    rel = ((got.double() - r64).pow(2).mean().sqrt() / r64.pow(2).mean().sqrt()).item()
    print(f"ta {ta} tb {tb} {out_dtype}: rel rms vs float64 {rel:.5f}")
    # HiFi2 measures 4.4e-3 (bf16 out) and 8.3e-3 (bfp8 out) on a Wormhole chip; a wrong page order is O(1).
    assert rel < (2e-2 if out_dtype == ttnn.bfloat8_b else 1e-2)
