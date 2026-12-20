"""Device parity tests for fused Blackhole `opm_prologue` kernel vs float64 reference."""
from __future__ import annotations

import math
import pytest
import torch
import ttnn

from tt_bio import opm_prologue as OP
from tt_bio.tenstorrent import get_device, is_wormhole, msa_rows_mask, OuterProductMean, precision_levers


def _f64_prologue(x, g, be, wa, wb, ba, bb, mask, scale):
    xd = x.double()
    mean = xd.mean(dim=-1, keepdim=True)
    var = ((xd - mean) ** 2).mean(dim=-1, keepdim=True)
    xn = (xd - mean) * torch.rsqrt(var + 1e-5) * g.double() + be.double()
    a = xn @ wa.double()
    b = xn @ wb.double()
    if ba is not None:
        a = a + ba.double()
    if bb is not None:
        b = b + bb.double()
    if mask is not None:
        a = a * mask.double()
    a = a * float(scale)
    # Transposed layouts: a (I, 32, S), b (I*32, S)
    a_t = a.permute(1, 2, 0).contiguous()
    b_t = b.permute(1, 2, 0).reshape(-1, x.shape[0]).contiguous()
    return a_t, b_t


def _metrics(got: torch.Tensor, ref: torch.Tensor):
    g = got.double().reshape(-1)
    r = ref.double().reshape(-1)
    diff = (g - r).abs()
    max_abs = float(diff.max().item())
    rel_rms = float((diff.pow(2).mean().sqrt() / (r.pow(2).mean().sqrt() + 1e-12)).item())
    cos = float(torch.nn.functional.cosine_similarity(g.unsqueeze(0), r.unsqueeze(0)).item())
    g0 = g - g.mean()
    r0 = r - r.mean()
    pcc = float(((g0 * r0).sum() / (g0.norm() * r0.norm() + 1e-12)).item())
    return max_abs, rel_rms, cos, pcc


def _to_tt(t: torch.Tensor, dev):
    return ttnn.from_torch(
        t.to(torch.bfloat16).contiguous(),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


@pytest.mark.parametrize("S,I,c_m,mask_kind,chunk_sz,with_bias,scale", [
    (64, 64, 64, None, 64, False, 1.0),
    (64, 64, 64, "row_bin", 64, False, 1.0 / 48.0),
    (64, 64, 64, "row_float", 64, True, 0.25),
    (64, 64, 64, "tok", 64, False, 1.0 / 64.0),
    (77, 64, 64, "row_bin", 77, False, 1.0 / 50.0),
    (1037, 512, 64, "row_bin", 512, False, 1.0 / 900.0),
    (1024, 512, 64, "row_bin", 512, False, 1.0 / 800.0),
    (4096, 512, 64, "row_bin", 512, False, 1.0 / 3500.0),
])
def test_opm_prologue_parity(S, I, c_m, mask_kind, chunk_sz, with_bias, scale):
    dev = get_device()
    if is_wormhole():
        pytest.skip("opm_prologue is Blackhole-only")

    gen = torch.Generator().manual_seed(1234 + S + I)
    x = torch.randn(S, I, c_m, generator=gen, dtype=torch.bfloat16)
    g = (1.0 + 0.2 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
    be = (0.1 * torch.randn(c_m, generator=gen)).to(torch.bfloat16)
    wa = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)
    wb = (torch.randn(c_m, 32, generator=gen) / math.sqrt(c_m)).to(torch.bfloat16)
    ba = (0.05 * torch.randn(32, generator=gen)).to(torch.bfloat16) if with_bias else None
    bb = (0.05 * torch.randn(32, generator=gen)).to(torch.bfloat16) if with_bias else None

    if mask_kind is None:
        mask = None
    elif mask_kind == "row_bin":
        n_valid = max(1, int(S * 0.8))
        mask = msa_rows_mask(n_valid, S).to(torch.bfloat16)
    elif mask_kind == "row_float":
        mask = torch.rand(S, 1, 1, generator=gen).to(torch.bfloat16)
    elif mask_kind == "tok":
        mask = (torch.rand(S, I, 1, generator=gen) > 0.2).to(torch.bfloat16)
    else:
        raise ValueError(mask_kind)

    a_ref, b_ref = _f64_prologue(x, g, be, wa, wb, ba, bb, mask, scale)

    g_tt = _to_tt(g.reshape(1, c_m), dev)
    be_tt = _to_tt(be.reshape(1, c_m), dev)
    wa_tt = _to_tt(wa, dev)
    wb_tt = _to_tt(wb, dev)
    ba_tt = _to_tt(ba.reshape(1, 32), dev) if ba is not None else None
    bb_tt = _to_tt(bb.reshape(1, 32), dev) if bb is not None else None
    w_ab, bias_ab = OP.prepare_weights(g_tt, be_tt, wa_tt, wb_tt, ba_tt, bb_tt)

    chunks_tt = []
    for s0 in range(0, S, chunk_sz):
        s1 = min(S, s0 + chunk_sz)
        xc_tt = _to_tt(x[s0:s1], dev)
        mc_tt = _to_tt(mask[s0:s1], dev) if mask is not None else None
        chunks_tt.append((xc_tt, mc_tt))

    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    res = OP.run_all(chunks_tt, S, I, w_ab, bias_ab, scale=scale, compute_kernel_config=ckc)
    assert res is not None
    a_tt, b_tt = res
    ttnn.synchronize_device(dev)

    a_got = ttnn.to_torch(a_tt)
    b_got = ttnn.to_torch(b_tt)

    assert tuple(a_got.shape) == (I, 32, S)
    assert tuple(b_got.shape) == (I * 32, S)

    a_max, a_rel, a_cos, a_pcc = _metrics(a_got, a_ref)
    b_max, b_rel, b_cos, b_pcc = _metrics(b_got, b_ref)
    print(f"\n[S={S},I={I},mask={mask_kind}] a: max={a_max:.5f} rel={a_rel:.5f} cos={a_cos:.6f} pcc={a_pcc:.6f} | "
          f"b: max={b_max:.5f} rel={b_rel:.5f} cos={b_cos:.6f} pcc={b_pcc:.6f}")

    assert a_pcc >= 0.9998 and a_rel <= 0.015, f"a parity fail: max={a_max} rel={a_rel} pcc={a_pcc}"
    assert b_pcc >= 0.9998 and b_rel <= 0.015, f"b parity fail: max={b_max} rel={b_rel} pcc={b_pcc}"

    # Verify padded tail columns are exact zero when S % 32 != 0
    if S % 32 != 0:
        a_pad = ttnn.to_torch(a_tt.cpu(), mesh_composer=None) if False else None
        # Check via full padded tensor slice using a matmul with ones on padded columns
        st = (S + 31) // 32
        probe = torch.zeros(st * 32, 32, dtype=torch.bfloat16)
        probe[S:, :] = 1.0
        probe_tt = _to_tt(probe, dev)
        tail_a = ttnn.to_torch(ttnn.matmul(ttnn.reshape(a_tt, (I * 32, S)), probe_tt))
        tail_b = ttnn.to_torch(ttnn.matmul(b_tt, probe_tt))
        ttnn.deallocate(probe_tt)
        assert float(tail_a.abs().max().item()) == 0.0, f"non-zero padded tail in a: {tail_a.abs().max()}"
        assert float(tail_b.abs().max().item()) == 0.0, f"non-zero padded tail in b: {tail_b.abs().max()}"

    for xc_tt, mc_tt in chunks_tt:
        ttnn.deallocate(xc_tt)
        if mc_tt is not None:
            ttnn.deallocate(mc_tt)
    for t in (g_tt, be_tt, wa_tt, wb_tt, w_ab, bias_ab, a_tt, b_tt):
        ttnn.deallocate(t)
    if ba_tt is not None:
        ttnn.deallocate(ba_tt)
    if bb_tt is not None:
        ttnn.deallocate(bb_tt)


def test_outer_product_mean_with_opm_prologue_and_stack():
    dev = get_device()
    if is_wormhole():
        pytest.skip("opm_prologue is Blackhole-only")

    S, I, c_m, c_z = 1024, 512, 64, 448
    n_valid = 800
    gen = torch.Generator().manual_seed(777)
    x = torch.randn(1, S, I, c_m, generator=gen, dtype=torch.bfloat16)
    z0 = torch.randn(1, I, I, c_z, generator=gen, dtype=torch.bfloat16)
    mask = msa_rows_mask(n_valid, S).to(torch.bfloat16)

    sd = {
        "norm.weight": (1.0 + 0.1 * torch.randn(c_m, generator=gen)),
        "norm.bias": (0.05 * torch.randn(c_m, generator=gen)),
        "proj_a.weight": torch.randn(32, c_m, generator=gen) / math.sqrt(c_m),
        "proj_b.weight": torch.randn(32, c_m, generator=gen) / math.sqrt(c_m),
        "proj_o.weight": torch.randn(c_z, 1024, generator=gen) / math.sqrt(1024),
        "proj_o.bias": 0.05 * torch.randn(c_z, generator=gen),
    }
    ckc = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
        math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True,
    )
    opm = OuterProductMean(sd, ckc, scale_bias=True)

    # Chunked inputs (512-row chunks as in Mol-1)
    chunks = [_to_tt(x[:, s:s + 512], dev) for s in range(0, S, 512)]
    mask_tt = _to_tt(mask, dev)
    z_a = _to_tt(z0, dev)
    z_b = _to_tt(z0, dev)
    z_c = _to_tt(z0, dev)

    with precision_levers({"opm_jd"}):
        out_base = opm(chunks, mask_tt, float(n_valid), residual=z_a)
    with precision_levers({"opm_jd", "opm_prologue"}):
        out_pro = opm(chunks, mask_tt, float(n_valid), residual=z_b)
    with precision_levers({"opm_jd", "opm_prologue", "opm_fused_chunked"}):
        out_stk = opm(chunks, mask_tt, float(n_valid), residual=z_c)
    ttnn.synchronize_device(dev)

    ref = ttnn.to_torch(out_base)
    got_p = ttnn.to_torch(out_pro)
    got_s = ttnn.to_torch(out_stk)

    _, rel_p, _, pcc_p = _metrics(got_p, ref)
    _, rel_s, _, pcc_s = _metrics(got_s, ref)
    print(f"\n[OPM E2E] prologue: rel={rel_p:.5f} pcc={pcc_p:.6f} | stack: rel={rel_s:.5f} pcc={pcc_s:.6f}")
    assert pcc_p >= 0.9999 and rel_p <= 0.01
    assert pcc_s >= 0.9999 and rel_s <= 0.01

    for t in chunks + [mask_tt, out_base, out_pro, out_stk]:
        ttnn.deallocate(t)
