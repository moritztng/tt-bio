"""Unit & device parity tests for `dit_sdpa_gate` (fusing `dit_ew_f32.mul_sigmoid_inplace` into `_sdpa32_fused`)."""
import os
import pytest
import torch

from tt_bio.main import ensure_p300_mesh_descriptor

pytest.importorskip("ttnn")
import ttnn  # noqa: E402
from tt_bio import sdpa_generic as SG  # noqa: E402
from tt_bio import dit_ew_f32 as EW  # noqa: E402
from tt_bio import tenstorrent as T  # noqa: E402


def test_dit_gate_kernels_patch_every_site(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    wd = SG.qkv_fused_kernel_dir() / "dataflow"
    writer = (wd / "writer_interleaved.cpp").read_text()
    assert writer.count("#ifdef DIT_GATE_FUSED") == 3
    cd = SG.dit_gate_compute_dir() / "compute"
    common = (cd / "compute_common.hpp").read_text()
    assert common.count("#ifdef DIT_GATE_FUSED") == 2
    assert (cd / "dit_ew_sfpu.hpp").exists()


@pytest.mark.parametrize("B,M", [(1, 512), (5, 512)])
def test_dit_sdpa_gate_bit_exact(B, M):
    if not os.environ.get("TT_VISIBLE_DEVICES"):
        pytest.skip("set TT_VISIBLE_DEVICES=<card> to run device parity test")
    ensure_p300_mesh_descriptor()
    dev = T.get_device()
    if dev.arch() == ttnn.Arch.WORMHOLE_B0:
        pytest.skip("dit_sdpa_gate is Blackhole-only")

    gen = torch.Generator().manual_seed(123 + B)
    qkv_h = (torch.randn(B, M, 3072, generator=gen) * 0.6).to(torch.bfloat16)
    g_h = (torch.randn(B, M, 1024, generator=gen) * 1.5).to(torch.bfloat16)
    z_h = (torch.randn(1, 16, M, M, generator=gen) * 0.5).to(torch.bfloat16)

    qkv_d = ttnn.from_torch(qkv_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                            device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    g_d = ttnn.from_torch(g_h.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                          device=dev, memory_config=ttnn.L1_MEMORY_CONFIG)
    z_d = ttnn.from_torch(z_h.contiguous(), dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT, device=dev)

    base_levers = ("dit_qsplit", "dit_sdpa_rd", "dit_qbox", "dit_act_l1", "dit_ew_f32")
    with T.levers(base_levers):
        o_ref = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                memory_config=ttnn.L1_MEMORY_CONFIG)
        o_ref = ttnn.reshape(o_ref, (B, M, 1024))
        EW.mul_sigmoid_inplace(o_ref, g_d)
        ref_h = ttnn.to_torch(o_ref).to(torch.bfloat16)
        ttnn.deallocate(o_ref)

    with T.levers(base_levers + ("dit_sdpa_gate",)):
        o_fused = T._sdpa32_fused(ttnn.unsqueeze(qkv_d, 1), z_d, 64 ** -0.5, 16,
                                  out_dtype=ttnn.bfloat16, ckc=T._DIT_QKVF_CKC,
                                  memory_config=ttnn.L1_MEMORY_CONFIG, dit_gate=g_d)
        o_fused = ttnn.reshape(o_fused, (B, M, 1024))
        fused_h = ttnn.to_torch(o_fused).to(torch.bfloat16)
        ttnn.deallocate(o_fused)

    for t in (qkv_d, g_d, z_d):
        ttnn.deallocate(t)
    assert torch.equal(fused_h, ref_h), (
        f"B={B} M={M}: max_diff={(fused_h.float() - ref_h.float()).abs().max().item()}, "
        f"mismatches={(fused_h != ref_h).sum().item()}"
    )
