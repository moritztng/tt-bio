"""T1's folded gate on a masked call (`trimul_tail.t1_fgate` with `mask01`): `a` is the unmasked call's `a` with the
mask's zeros stored into it, bit for bit, and `b` and `g_out` are the unmasked call's.

The folded gate has no room for a mask multiply, so a padded RFD4 call used to fall back to the p / g round trip
through L1. With a 0/1 mask the gathers zero `a` instead (kernels/trimul_in_t1/gather.hpp GM): a face row the mask
zeroes whole is read from the mask tile, one it zeroes in part is fixed value by value. The three masks below reach
both: a pad of 16 (whole face rows only, RFD4's 336 in 352), a pad of 21 and a random mask (both partial).

Run: TT_VISIBLE_DEVICES=<card> python3 -m pytest tests/test_trimul_t1_fgmask_hw.py
"""
import pytest
import torch
import ttnn

from tt_bio import mm_generic as MG
from tt_bio import tenstorrent as T
from tt_bio import trimul_tail as TT
from tt_bio.af2 import compute_kernel_config

C, H, N = 384, 256, 160   # RFD4's key, the smallest pair T1 takes


def _mask(kind, B, g):
    if kind == "random":
        return (torch.rand(B, N, N, generator=g) > 0.3).to(torch.bfloat16)
    tok = torch.zeros(B, N)
    tok[:, :N - int(kind)] = 1
    return (tok[:, :, None] * tok[:, None, :]).to(torch.bfloat16)


@pytest.mark.parametrize("kind,B,b8,split", [("16", 1, False, True), ("21", 1, False, True), ("random", 1, False, True),
                                             ("16", 2, False, True), ("random", 2, True, True),
                                             ("21", 1, True, True), ("random", 1, False, False)])
def test_masked_fgate_is_the_unmasked_fgate_with_zeros(kind, B, b8, split):
    dev = T.get_device()
    g = torch.Generator().manual_seed(7 + B)
    up = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(  # noqa: E731
        t.to(torch.bfloat16), dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    w = {"g_in": torch.randn(2 * H, C, generator=g) / C ** 0.5, "p_in": torch.randn(2 * H, C, generator=g) / C ** 0.5,
         "g_out": torch.randn(C, C, generator=g) / C ** 0.5,
         "gamma": 1 + 0.1 * torch.randn(C, generator=g), "beta": 0.1 * torch.randn(C, generator=g)}
    w = {k: v.to(torch.bfloat16) for k, v in w.items()}
    wpT, wgT, wgo = (up(t, ttnn.bfloat8_b) for t in TT.t1_host_weights(w["g_in"].t(), w["p_in"].t(), w["g_out"].t()))
    z = (torch.randn(B, N, N, C, generator=g) * 2 + torch.randn(B, N, N, 1, generator=g)).to(torch.bfloat16)
    m = _mask(kind, B, g)
    dz, dm, gamma, beta = up(z), up(m), up(w["gamma"]), up(w["beta"])
    ckc = MG.ckc_args(T.trunk_compute_kernel_config(compute_kernel_config()))
    grid = tuple(T.COMPUTE_GRID_MAIN)
    prev = TT.set_t1(True), TT.T1_PSIG, TT.T1_C256
    TT.T1_PSIG = TT.T1_C256 = 1
    try:
        run = lambda mask: TT.fused_in_ln(dz, gamma, beta, wpT, wgT, wgo, ckc, grid, mask=mask, b8=b8, fg=True,  # noqa: E731
                                          sp=split, mask01=True)
        ref, got = run(None), run(dm)
        assert ref is not None and got is not None, TT.REJECTS
        # both calls ran the folded gate, the masked one with its mask
        assert sum(k[0] == "t1" and k[22] for k in TT._CACHE) >= 2 and any(
            k[0] == "t1" and k[22] and k[7] for k in TT._CACHE), "the folded gate declined"
        a_ref, b_ref, g_ref = (ttnn.to_torch(t).float() for t in ref)
        a, b, go = (ttnn.to_torch(t).float() for t in got)
    finally:
        TT.set_t1(prev[0])
        TT.T1_PSIG, TT.T1_C256 = prev[1:]
    keep = m.float()[:, None]                       # [B, 1, N, N] over a's [B, C, N, N]
    assert torch.equal(a, a_ref * keep), f"a: {(a != a_ref * keep).sum().item()} values differ"
    assert torch.equal(b, b_ref) and torch.equal(go, g_ref)
    assert a_ref.abs().mean() > 0.05 and (a == 0).float().mean() < 0.9   # the reference is not empty
    # and it is the model's a: float64 on the bf16 inputs
    d = torch.float64
    zn = torch.nn.functional.layer_norm(z.to(d), (C,), w["gamma"].to(d), w["beta"].to(d), 1e-5)
    r64 = ((zn @ w["p_in"].to(d).t())[..., :H] * torch.sigmoid((zn @ w["g_in"].to(d).t())[..., :H])
           * m.to(d)[..., None]).permute(0, 3, 1, 2)
    rel = ((a.double() - r64).pow(2).mean().sqrt() / r64.pow(2).mean().sqrt()).item()
    print(f"mask {kind} B {B} b8 {b8} split {split}: a rel rms vs float64 {rel:.4f}")
    assert rel < 0.05   # bfp8 weights and a: about 0.01-0.02; a wrong row or face is O(1)
