"""Parity & trace tests for sig_bf16 in-place L1 and dit_cond_l1_b1 chunked L1 conditioning."""
import pytest
import torch
import ttnn
from tt_bio.main import ensure_p300_mesh_descriptor
ensure_p300_mesh_descriptor()
from tt_bio import tenstorrent as T
from tt_bio import sig_bf16 as SB
from tt_bio import ln_split as LS
from tt_bio import mm_gres as MG


def test_sig_bf16_inplace_l1_matches_all_bf16_bits():
    dev = T.get_device()
    bits = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16)
    x_h = bits.reshape(1, 256, 256)
    x_ref = ttnn.from_torch(x_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
    ref = ttnn.to_torch(ttnn.sigmoid(x_ref))
    ttnn.deallocate(x_ref)

    x_l1 = ttnn.from_torch(x_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.L1_MEMORY_CONFIG)
    got_t = SB.sigmoid(x_l1, in_place=True, depth=8)
    assert got_t is x_l1
    got = ttnn.to_torch(got_t)
    ttnn.deallocate(x_l1)
    fin = torch.isfinite(ref)
    assert torch.equal(got[fin], ref[fin])


@pytest.mark.parametrize("fidelity", [ttnn.MathFidelity.HiFi2, ttnn.MathFidelity.HiFi4])
def test_dit_cond_l1_b1_chunked_1d_matches_hoisted_dram_bit_exact(fidelity):
    if T.is_wormhole():   # the 1D mcast grid reaches column 10; serving gates the lever off Wormhole too
        pytest.skip("dit_cond_l1_b1 is Blackhole-only")
    dev = T.get_device()
    g = torch.Generator().manual_seed(123)
    M, D, G = 512, 768, 8
    N_ALL = 24 * 2 * D
    N_C = G * 2 * D
    to_d = lambda t, mc=ttnn.DRAM_MEMORY_CONFIG: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc)
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=fidelity, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True)

    s_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    a_h = torch.randn(1, M, D, generator=g).to(torch.bfloat16)
    o_h = torch.randn(1, M, 1024, generator=g).to(torch.bfloat16)
    w_sc_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_sc_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)
    w_sh_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    w_so_h = (torch.randn(D, N_ALL, generator=g) * 0.02).to(torch.bfloat16)
    b_so_h = (torch.randn(N_ALL, generator=g) * 0.1).to(torch.bfloat16)
    w_o_h = (torch.randn(1024, D, generator=g) * 0.02).to(torch.bfloat16)

    s = to_d(s_h); a_d = to_d(a_h); a_l = to_d(a_h, ttnn.L1_MEMORY_CONFIG)
    o_l = to_d(o_h, ttnn.L1_MEMORY_CONFIG); w_o = to_d(w_o_h)

    # Shipped DRAM hoisted reference
    s_hat_d = ttnn.layer_norm(s, epsilon=1e-5, compute_kernel_config=ckc)
    sc_d = ttnn.linear(s_hat_d, to_d(w_sc_h), bias=to_d(b_sc_h), compute_kernel_config=ckc)
    sh_d = ttnn.linear(s_hat_d, to_d(w_sh_h), compute_kernel_config=ckc)
    so_d = SB.sigmoid(ttnn.linear(s, to_d(w_so_h), bias=to_d(b_so_h), compute_kernel_config=ckc))

    # Chunked 1D mcast L1 candidate (chunk 1 = layers 8..15)
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    pn_1d = -(-((G * 2 * D) // 32) // (gx * gy))
    s_hat_l = ttnn.layer_norm(s, epsilon=1e-5, compute_kernel_config=ckc, memory_config=ttnn.L1_MEMORY_CONFIG)
    assert torch.equal(ttnn.to_torch(s_hat_l), ttnn.to_torch(s_hat_d))
    cfg = ttnn.MatmulMultiCoreReuseMultiCast1DProgramConfig(
        compute_with_storage_grid_size=ttnn.CoreCoord(gx, gy),
        in0_block_w=2, out_subblock_h=1, out_subblock_w=pn_1d if pn_1d <= 4 else 2,
        per_core_M=M // 32, per_core_N=pn_1d, fuse_batch=True, mcast_in0=True)
    mc = ttnn.L1_MEMORY_CONFIG
    sl = slice(N_C, 2 * N_C)
    sc_l = ttnn.linear(s_hat_l, to_d(w_sc_h[:, sl]), bias=to_d(b_sc_h[sl]), compute_kernel_config=ckc, program_config=cfg, memory_config=mc)
    sh_l = ttnn.linear(s_hat_l, to_d(w_sh_h[:, sl]), compute_kernel_config=ckc, program_config=cfg, memory_config=mc)
    so_l = SB.sigmoid(ttnn.linear(s, to_d(w_so_h[:, sl]), bias=to_d(b_so_h[sl]), compute_kernel_config=ckc, program_config=cfg, memory_config=mc), in_place=True, depth=8)

    assert torch.equal(ttnn.to_torch(sc_l), ttnn.to_torch(sc_d)[:, :, sl])
    assert torch.equal(ttnn.to_torch(sh_l), ttnn.to_torch(sh_d)[:, :, sl])
    assert torch.equal(ttnn.to_torch(so_l), ttnn.to_torch(so_d)[:, :, sl])

    # Consumers (adaln + mm_gres) on layer 9 (loc=1 in chunk 1, global offset 18*D)
    ref_ln = LS.adaln(a_d, (sc_d, 18 * D, D, None), (sh_d, 18 * D, D, None), 1e-5, sig_w=True)
    got_ln = LS.adaln(a_l, (sc_l, 2 * D, D, None), (sh_l, 2 * D, D, None), 1e-5, sig_w=True, memory_config=mc, fast=True)
    assert torch.equal(ttnn.to_torch(got_ln), ttnn.to_torch(ref_ln))

    ref_gr = MG.matmul_gate_add(o_l, w_o, None, (so_d, 18 * D, D, None), a_d, (4, 4, 3, 1, 3), (11, 10), ckc, transpose=True)
    got_gr = MG.matmul_gate_add(o_l, w_o, None, (so_l, 2 * D, D, None), a_l, (2, 4, 3, 1, 3), (8, 8), ckc, memory_config=mc, transpose=True)
    assert torch.equal(ttnn.to_torch(got_gr), ttnn.to_torch(ref_gr))
