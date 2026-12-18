"""Bit-exact tests for `sig_bf16.sigmoid` (all 65,536 bf16 bit patterns + hoist shape + declines)
and `dit_sdpa_rd` (`NO_Q_SUBBLOCK_PUSH` + `READER_BARRIER_T=8` on L1 QKV).

Run: TT_VISIBLE_DEVICES=<card> python3 -m pytest tests/test_sig_bf16.py
"""
import glob

import pytest
import torch
import ttnn

from tt_bio import sdpa_generic as SG
from tt_bio import sig_bf16
from tt_bio import tenstorrent as T

pytestmark = pytest.mark.skipif(not glob.glob("/dev/tenstorrent/*"), reason="needs a Tenstorrent device")


def test_sig_bf16_matches_ttnn_sigmoid_all_bf16_patterns():
    dev = T.get_device()
    u16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).reshape(64, 1024)
    dx = ttnn.from_torch(u16, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ref = ttnn.to_torch(ttnn.sigmoid(dx)).view(torch.uint16)
    got_t = sig_bf16.sigmoid(dx)
    assert got_t is not None
    got = ttnn.to_torch(got_t).view(torch.uint16)
    assert torch.equal(got, ref)


@pytest.mark.parametrize("shape", [(1, 32, 32), (1, 64, 96), (1, 512, 3072)])
def test_sig_bf16_shapes_and_declines(shape):
    dev = T.get_device()
    g = torch.Generator().manual_seed(sum(shape))
    x = (torch.randn(*shape, generator=g) * 5).to(torch.bfloat16)
    dx = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                         memory_config=ttnn.DRAM_MEMORY_CONFIG)
    got = sig_bf16.sigmoid(dx)
    assert got is not None
    assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(ttnn.sigmoid(dx)))

    f32 = ttnn.from_torch(x.float(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
    assert sig_bf16.sigmoid(f32) is None


def test_dit_sdpa_rd_bit_exact_on_l1_qkv():
    dev = T.get_device()
    g = torch.Generator().manual_seed(42)
    B, H, N, DH = 1, 16, 512, 64
    qkv = (torch.randn(B, 1, N, 3 * H * DH, generator=g) * 0.5).to(torch.bfloat16)
    mask = (torch.randn(B, H, N, N, generator=g) * 0.5).to(torch.bfloat16)
    dqkv = ttnn.from_torch(qkv, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.L1_MEMORY_CONFIG)
    dmask = ttnn.from_torch(mask, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
    ckc = (ttnn.MathFidelity.HiFi4, False, True, False)
    grid = (dev.compute_with_storage_grid_size().x, dev.compute_with_storage_grid_size().y)
    out_ref = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, N, H * DH]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                             ttnn.DRAM_MEMORY_CONFIG)
    out_rd = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, N, H * DH]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev,
                                            ttnn.DRAM_MEMORY_CONFIG)
    SG.sdpa(dev, dqkv, dqkv, dqkv, dmask, out_ref, 128, 256, grid, ckc, DH ** -0.5, qkv_fused=H)
    SG.sdpa(dev, dqkv, dqkv, dqkv, dmask, out_rd, 128, 256, grid, ckc, DH ** -0.5, qkv_fused=H,
            defines_extra={"NO_Q_SUBBLOCK_PUSH": "1", "READER_BARRIER_T": "8"})
    assert torch.equal(ttnn.to_torch(out_rd), ttnn.to_torch(out_ref))
