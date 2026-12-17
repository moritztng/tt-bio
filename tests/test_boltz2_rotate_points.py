"""`boltz2.rotate_points` is `torch.bmm(x, R)` on a faster path: bit-identical, same layout (no card needed)."""
import torch

from tt_bio.boltz2 import rotate_points, weighted_rigid_align


def _case(b, n, seed):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(b, n, 3, generator=g) * 10
    r = torch.linalg.qr(torch.randn(b, 3, 3, generator=g))[0]
    return x, r


def test_bit_identical_to_bmm_at_served_and_odd_shapes():
    for b, n, seed in ((8, 4128, 0), (1, 4117, 1), (5, 37, 2), (8, 1, 3)):
        x, r = _case(b, n, seed)
        for th in (1, 2):
            torch.set_num_threads(th)
            got = rotate_points(x, r)
            assert torch.equal(got, torch.bmm(x, r))
            assert got.is_contiguous() and got.shape == (b, n, 3)


def test_transposed_rotation_view_and_fallbacks():
    x, r = _case(8, 4128, 4)
    rt = r.transpose(1, 2)              # weighted_rigid_align passes a transposed view
    assert torch.equal(rotate_points(x, rt), torch.bmm(x, rt))
    y = torch.randn(2, 6, 4)            # not 3-wide: plain bmm
    w = torch.randn(2, 4, 4)
    assert torch.equal(rotate_points(y, w), torch.bmm(y, w))


def test_rigid_align_unchanged():
    g = torch.Generator().manual_seed(5)
    t = torch.randn(8, 4128, 3, generator=g) * 10
    p = t + torch.randn(8, 4128, 3, generator=g)
    m = torch.ones(8, 4128)
    m[:, 4100:] = 0
    got = weighted_rigid_align(t, p, m, m)
    # the einsum route (the reference the bmm fast path was checked against) on the same inputs
    w = (m * m).unsqueeze(-1)
    ws = w.sum(dim=-2, keepdim=True)
    tc = t - (t * w).sum(dim=-2, keepdim=True) / ws
    pc_ = (p * w).sum(dim=-2, keepdim=True) / ws
    pc = p - pc_
    cov = torch.einsum("... n i, ... n j -> ... i j", w * pc, tc)
    u, _, v = torch.linalg.svd(cov)
    v = v.mH
    vt = v.transpose(1, 2)
    us = u.clone()
    us[:, :, -1] *= torch.det(torch.bmm(u, vt)).unsqueeze(-1)
    rot = torch.bmm(us, vt)
    ref = torch.einsum("... n i, ... j i -> ... n j", tc, rot) + pc_
    assert (got - ref).abs().max() < 1e-4
