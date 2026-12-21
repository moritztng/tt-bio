"""`ln_split.adaln` (the token DiT's AdaLN as one kernel, scale and shift read as column windows) against float64
and against the route it replaces, `ttnn.layer_norm` then `addcmul_at` on the same windows.

Run: TT_VISIBLE_DEVICES=<card> python3 -m pytest tests/test_ln_split_adaln.py
"""
import glob

import pytest
import torch
import ttnn

from tt_bio import ln_split as LS
from tt_bio import tenstorrent as T
from tt_bio.addcmul_at import addcmul_at

EPS = 1e-5
pytestmark = pytest.mark.skipif(not glob.glob("/dev/tenstorrent/*"), reason="needs a Tenstorrent device")


def _dev(t, dev):
    return ttnn.from_torch(t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.DRAM_MEMORY_CONFIG)


def _rel_rms(a, b):
    return ((a - b).pow(2).mean().sqrt() / b.pow(2).mean().sqrt()).item()


# (samples, tokens, channels, stacked steps or None, window offsets in tiles of the scale and shift tensors)
@pytest.mark.parametrize("b,n,c,steps,offs", [(1, 544, 768, None, (24, 0)), (1, 544, 768, 3, (48, 24)),
                                              (2, 256, 768, 2, (0, 72)), (4, 512, 768, None, (24, 0)), (1, 128, 384, None, (12, 0))])
def test_adaln_matches_float64_and_the_two_op_route(b, n, c, steps, offs):
    dev = T.get_device()
    g = torch.Generator().manual_seed(n + c + b)
    a = (torch.randn(b, n, c, generator=g) * 3 + torch.randn(b, 1, c, generator=g)).to(torch.bfloat16)
    lead = steps or 1
    row = None if steps is None else steps - 1
    width = 4 * c
    sc = torch.sigmoid(torch.randn(lead, n, width, generator=g)).to(torch.bfloat16)
    sh = (torch.randn(lead, n, width, generator=g) / 2).to(torch.bfloat16)
    o_sc, o_sh = offs[0] * 32, offs[1] * 32
    r = row or 0

    d = torch.float64
    ref = (sh[r, :, o_sh:o_sh + c].to(d) + torch.nn.functional.layer_norm(a.to(d), (c,), eps=EPS)
           * sc[r, :, o_sc:o_sc + c].to(d))

    da, dsc, dsh = _dev(a, dev), _dev(sc, dev), _dev(sh, dev)
    out = LS.adaln(da, (dsc, o_sc, c, row), (dsh, o_sh, c, row), EPS)
    assert out is not None
    got = ttnn.to_torch(out).to(d)

    ln = ttnn.layer_norm(da, epsilon=EPS)
    two = ttnn.to_torch(addcmul_at(dsh, ln, dsc, c, x_off=o_sh, z_off=o_sc, x_row=row, z_row=row)).to(d)

    e_got, e_two = _rel_rms(got, ref), _rel_rms(two, ref)
    assert e_got < 1e-2, (e_got, e_two)
    # The norm stays fp32 into the modulation, one rounding fewer than the route it replaces.
    assert e_got <= e_two * 1.05, (e_got, e_two)


@pytest.mark.parametrize("b,n,c,offs", [(1, 512, 768, (24, 0)), (1, 128, 384, (12, 0))])
def test_adaln_sig_w_is_bit_exact_against_separate_sigmoid(b, n, c, offs):
    dev = T.get_device()
    g = torch.Generator().manual_seed(700 + n + c)
    a = (torch.randn(b, n, c, generator=g) * 3 + torch.randn(b, 1, c, generator=g)).to(torch.bfloat16)
    width = 4 * c
    raw_sc = (torch.randn(1, n, width, generator=g) * 4).to(torch.bfloat16)
    sh = (torch.randn(1, n, width, generator=g) / 2).to(torch.bfloat16)
    o_sc, o_sh = offs[0] * 32, offs[1] * 32

    da, dsc, dsh = _dev(a, dev), _dev(raw_sc, dev), _dev(sh, dev)
    assert LS.can_adaln(da)
    sig_sc = ttnn.sigmoid(dsc)
    ref = LS.adaln(da, (sig_sc, o_sc, c, None), (dsh, o_sh, c, None), EPS, sig_w=False)
    got = LS.adaln(da, (dsc, o_sc, c, None), (dsh, o_sh, c, None), EPS, sig_w=True)
    assert ref is not None and got is not None
    assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(ref))


def test_adaln_l1_fast_is_bit_exact_against_dram_default():
    dev = T.get_device()
    g = torch.Generator().manual_seed(999)
    a = (torch.randn(1, 512, 768, generator=g) * 3 + torch.randn(1, 1, 768, generator=g)).to(torch.bfloat16)
    raw_sc = (torch.randn(1, 512, 4 * 768, generator=g) * 4).to(torch.bfloat16)
    sh = (torch.randn(1, 512, 4 * 768, generator=g) / 2).to(torch.bfloat16)
    da_d = _dev(a, dev)
    da_l = ttnn.from_torch(a.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                           memory_config=ttnn.L1_MEMORY_CONFIG)
    dsc, dsh = _dev(raw_sc, dev), _dev(sh, dev)
    assert LS.can_adaln(da_l)
    ref = LS.adaln(da_d, (dsc, 768, 768, None), (dsh, 0, 768, None), EPS, sig_w=True)
    got = LS.adaln(da_l, (dsc, 768, 768, None), (dsh, 0, 768, None), EPS, sig_w=True,
                   memory_config=ttnn.L1_MEMORY_CONFIG, fast=True)
    assert ref is not None and got is not None
    assert got.memory_config() == ttnn.L1_MEMORY_CONFIG
    assert torch.equal(ttnn.to_torch(got), ttnn.to_torch(ref))
