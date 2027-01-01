"""Parity and microbench of the RFD3 DiT transition on the 8x8 fused program (RFD3_DIT_MCAST_T8).

The gate window is read from the stack's wide hoisted gate tensor, either pre-sigmoided bf16 or raw bfp8 logits with
the sigmoid in the kernel (the deferred form RFD3_DIT_SHOIST_B8 produces). Also runs as a script, so a grid cell can
check parity before it spends time on folds.
"""
import time

import pytest
import torch
import ttnn

from tt_bio import dit_mcast as DM
from tt_bio.addcmul_at import addcmul_at
from tt_bio.rfd3 import model as M
from tt_bio.tenstorrent import get_device

ROWS, DIM, HID, WIN = 704, 768, 1536, 35      # the page fixture's token bucket; WIN = last block's transition gate


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])


def _us(dev, fn, warm=3, reps=30):
    for _ in range(warm):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / reps


@pytest.mark.parametrize("sig", [False, True])
def test_transition_parity(sig):
    dev = get_device()
    gs = dev.compute_with_storage_grid_size()
    if int(gs.x) < 8 or int(gs.y) < 8:
        pytest.skip("needs an 8x8 grid")
    ck = M._default_compute_kernel_config()
    torch.manual_seed(0)
    x, r = torch.randn(1, ROWS, DIM), torch.randn(1, ROWS, DIM)
    h = torch.randn(1, ROWS, 36 * DIM) * 2 if sig else torch.rand(1, ROWS, 36 * DIM)
    w1, w2, w3 = torch.randn(DIM, HID) * 0.05, torch.randn(DIM, HID) * 0.05, torch.randn(HID, DIM) * 0.05
    off = WIN * DIM
    g = h[..., off:off + DIM]
    upd = (torch.nn.functional.silu(x @ w1) * (x @ w2)) @ w3
    ref = r + (torch.sigmoid(g) if sig else g) * upd

    def up(t, dt):
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    bf16, b8 = ttnn.bfloat16, ttnn.bfloat8_b
    tx, tr, th = up(x, bf16), up(r, bf16), up(h, b8 if sig else bf16)
    wm, w3b = up(DM.interleave_w2_8x8(w1, w2), b8), up(w3, b8)
    t1, t2, t3 = up(w1, bf16), up(w2, bf16), up(w3, bf16)

    def fused():
        out = DM.fc12g_b2a_w2_8x8(tx, wm, w3b, (th, off, DIM, None), tr, ck, exact_partials=True, sig_gate=sig,
                                  mul_fpu=True, m_valid_tiles=ROWS // 32)
        assert out is not None, "fused transition declined"
        return out

    def chain():
        grid = M.BATCH_INVARIANT_GRID
        a = ttnn.linear(tx, t1, compute_kernel_config=ck, dtype=bf16, core_grid=grid, activation="silu")
        b = ttnn.linear(tx, t2, compute_kernel_config=ck, dtype=bf16, core_grid=grid)
        m = ttnn.multiply(a, b)
        u = ttnn.linear(m, t3, compute_kernel_config=ck, dtype=bf16, core_grid=grid)
        out = addcmul_at(tr, u, th, DIM, z_off=off, sig_z=sig)
        for t in (a, b, m, u):
            ttnn.deallocate(t)
        assert out is not None, "addcmul_at declined"
        return out

    got = {}
    for name, fn in (("fused", fused), ("chain", chain)):
        o = fn()
        y = ttnn.to_torch(o).float()
        ttnn.deallocate(o)
        # grade the update, not the residual that dominates the output; the last rows are the partial M chunk
        got[name] = (_pcc(ref - r, y - r), _pcc((ref - r)[:, 512:], (y - r)[:, 512:]))
    print("PARITY sig=%s fused pcc %.6f tail %.6f | chain %.6f tail %.6f | us fused %.1f chain %.1f" % (
        sig, *got["fused"], *got["chain"], _us(dev, fused), _us(dev, chain)), flush=True)
    for t in (tx, tr, th, wm, w3b, t1, t2, t3):
        ttnn.deallocate(t)
    assert min(got["fused"]) > 0.999, got


if __name__ == "__main__":
    for s in (False, True):
        test_transition_parity(s)
