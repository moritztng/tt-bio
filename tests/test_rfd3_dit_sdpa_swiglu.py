"""Device tests for RFD3 DiT sdpa_generic (merged_out + kv_resident + mask_preload) and packed SwiGLU."""
import pytest
import torch
import torch.nn.functional as F

import ttnn
from tt_bio import sdpa_generic as SG
from tt_bio.rfd4 import swiglu_fused as SW
from tt_bio.tenstorrent import fused_sdpa, _sdpa_program_config, get_device


pytestmark = pytest.mark.device


@pytest.fixture
def device():
    return get_device()


def _to_tt(t, dev, mem=None):
    return ttnn.from_torch(
        t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
        memory_config=mem or ttnn.DRAM_MEMORY_CONFIG,
    )


def test_dit_sdpa_generic_merged_kv_resident(device):
    torch.manual_seed(0)
    B, H, N, D = 1, 16, 704, 64
    scale = 48.0 ** -0.5
    q = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    k = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    v = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    bias = torch.randn(B, H, N, N, dtype=torch.bfloat16) * 0.5
    # Pre-scaled mask matching dit_pair_bias (multiplied by 1/scale so SDPA computes (QK^T + mask) * scale)
    mask = (bias.float() / scale).to(torch.bfloat16)

    qt, kt, vt, mt = (_to_tt(x, device) for x in (q, k, v, mask))
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    ref_sdpa = fused_sdpa(
        qt, kt, vt, attn_mask=mt, scale=scale,
        program_config=_sdpa_program_config(64, 352), compute_kernel_config=ckc,
    )
    ref_merged = ttnn.experimental.nlp_concat_heads(ref_sdpa)
    ref_h = ttnn.to_torch(ref_merged)

    g = device.compute_with_storage_grid_size()
    bs = SG.box_split(B, H, N // 64, g.x * g.y)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, 1, N, H * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    kv0 = list(SG.KV_RESIDENT_BUILDS)
    SG.sdpa(
        device, qt, kt, vt, mt, out, 64, 352, (g.x, g.y),
        (ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, False),
        scale, merged_out=True, boxes=bs[1] if bs is not None else None,
        kv_resident=True, mask_preload=False,
    )
    got_h = ttnn.to_torch(out)
    assert SG.KV_RESIDENT_BUILDS[0] > kv0[0], f"kv_resident declined: {SG.KV_RESIDENT_BUILDS}"
    assert torch.equal(got_h, ref_h), f"maxabs={(got_h.float() - ref_h.float()).abs().max().item()}"

    # mask_preload: verify accuracy against float64 reference
    out_mp = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, 1, N, H * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    SG.sdpa(
        device, qt, kt, vt, mt, out_mp, 64, 352, (g.x, g.y),
        (ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, False),
        scale, merged_out=True, boxes=bs[1] if bs is not None else None,
        kv_resident=True, mask_preload=True,
    )
    got_mp = ttnn.to_torch(out_mp)
    scores64 = torch.matmul(q.double(), k.double().transpose(-2, -1)) * scale + (mask.double() * scale)
    ref64 = torch.matmul(torch.softmax(scores64, dim=-1), v.double()).permute(0, 2, 1, 3).reshape(B, 1, N, H * D)
    err_ref = (ref_h.double() - ref64).abs().max().item()
    err_mp = (got_mp.double() - ref64).abs().max().item()
    assert err_mp <= max(err_ref * 1.5, 2e-2), f"mask_preload err {err_mp} vs stock {err_ref}"


@pytest.mark.parametrize("mem_name", ["dram", "l1"])
def test_dit_swiglu_packed(device, mem_name):
    torch.manual_seed(1)
    B, N, H = 1, 704, 1536
    xg = torch.randn(B, N, 2 * H, dtype=torch.bfloat16)
    mem = ttnn.L1_MEMORY_CONFIG if mem_name == "l1" else ttnn.DRAM_MEMORY_CONFIG
    xgt = _to_tt(xg, device, mem=mem)
    assert SW.eligible_fwd_packed(xgt)
    out = SW.swiglu_fwd_packed(xgt)
    got = ttnn.to_torch(out).double()
    a64, g64 = xg[..., :H].double(), xg[..., H:].double()
    ref64 = a64 * F.silu(g64)
    maxabs = (got - ref64).abs().max().item()
    assert maxabs < 5e-2, f"swiglu_fwd_packed {mem_name} maxabs={maxabs}"


def test_atom_sdpa_css_merged_mask_preload(device):
    torch.manual_seed(2)
    B, H, N, D = 1, 4, 256, 32
    chunk = 64
    scale = D ** -0.5
    q = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    k = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    v = torch.randn(B, H, N, D, dtype=torch.bfloat16)
    nq = N // chunk
    occ = torch.zeros(nq, nq, dtype=torch.bool)
    for i in range(nq):
        occ[i, i] = True
        if i + 1 < nq:
            occ[i, i + 1] = True
    mask = torch.full((B, H, N, N), -1e4, dtype=torch.bfloat16)
    for i in range(nq):
        for j in range(nq):
            if occ[i, j]:
                mask[:, :, i * chunk:(i + 1) * chunk, j * chunk:(j + 1) * chunk] = (
                    torch.randn(B, H, chunk, chunk, dtype=torch.bfloat16) * 0.5
                )

    qt, kt, vt, mt = (_to_tt(x, device) for x in (q, k, v, mask))
    rows, counts = SG.css_lists(occ)
    lists_dev = ttnn.from_torch(
        rows.reshape(1, 1, nq, -1), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    ckc = ttnn.WormholeComputeKernelConfig(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
        fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    g = device.compute_with_storage_grid_size()
    o_ref = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, H, N, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    SG.sdpa(
        device, qt, kt, vt, mt, o_ref, chunk, chunk, (g.x, g.y),
        (ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, False),
        scale, css=(lists_dev, counts),
    )
    ref_h = ttnn.to_torch(ttnn.experimental.nlp_concat_heads(o_ref))

    o_mp = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, 1, N, H * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    SG.sdpa(
        device, qt, kt, vt, mt, o_mp, chunk, chunk, (g.x, g.y),
        (ckc.math_fidelity, ckc.math_approx_mode, ckc.fp32_dest_acc_en, False),
        scale, css=(lists_dev, counts), merged_out=True, mask_preload=True,
    )
    got_h = ttnn.to_torch(o_mp)

    scores64 = torch.matmul(q.double(), k.double().transpose(-2, -1)) * scale + (mask.double() * scale)
    ref64 = torch.matmul(torch.softmax(scores64, dim=-1), v.double()).permute(0, 2, 1, 3).reshape(B, 1, N, H * D)
    err_ref = (ref_h.double() - ref64).abs().max().item()
    err_mp = (got_h.double() - ref64).abs().max().item()
    assert err_mp <= max(err_ref * 1.5, 2e-2), f"css mask_preload err {err_mp} vs stock {err_ref}"
