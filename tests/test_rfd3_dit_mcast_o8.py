"""Parity and microbench of the RFD3 DiT o_proj + gate + residual on dit_mcast.matmul_gate_add_8x8, against the
default linear + addcmul_at chain, with the gate read from the wide hoisted tensor (bfp8 logits, deferred sigmoid).
Also runs as a script, so a grid cell can price the op without a fold.
"""
import time

import pytest
import torch
import ttnn

from tt_bio import dit_mcast as DM
from tt_bio.addcmul_at import addcmul_at
from tt_bio.rfd3 import model as M
from tt_bio.tenstorrent import get_device

KDIM, DIM, WIN = 1024, 768, 34      # WIN = last block's attention gate


def _pcc(a, b):
    return float(torch.corrcoef(torch.stack([a.flatten(), b.flatten()]))[0, 1])


def _us(dev, fn, warm=3, reps=50):
    for _ in range(warm):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        ttnn.deallocate(fn())
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / reps


@pytest.mark.parametrize("rows", [704, 512])
@pytest.mark.parametrize("w_b8", [True, False])
def test_o_proj_parity(w_b8, rows):
    dev = get_device()
    gs = dev.compute_with_storage_grid_size()
    if int(gs.x) < 8 or int(gs.y) < 8:
        pytest.skip("needs an 8x8 grid")
    ck = M._default_compute_kernel_config()
    torch.manual_seed(0)
    x, r, h = torch.randn(1, rows, KDIM), torch.randn(1, rows, DIM), torch.randn(1, rows, 36 * DIM) * 2
    wt, off = torch.randn(KDIM, DIM) * 0.05, WIN * DIM
    ref = torch.sigmoid(h[..., off:off + DIM]) * (x @ wt)

    def up(t, dt):
        return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=dev)
    bf16, b8 = ttnn.bfloat16, ttnn.bfloat8_b
    tx, tr, th, tw = up(x, bf16), up(r, bf16), up(h, b8), up(wt, bf16)
    tf = up(wt, b8) if w_b8 else tw
    mt = rows // 32

    def fused():
        out = DM.matmul_gate_add_8x8(tx, tf, (th, off, DIM, None), tr, ck, sig_gate=True,
                                     m_valid_tiles=mt if mt % 16 else None)
        assert out is not None, "fused o_proj declined"
        return out

    def chain():
        u = M._tuned_linear(tx, tw, ckc=ck, dtype=bf16, core_grid=M.BATCH_INVARIANT_GRID)      # as the model
        out = addcmul_at(tr, u, th, DIM, z_off=off, sig_z=True)
        ttnn.deallocate(u)
        assert out is not None, "addcmul_at declined"
        return out

    got = {}
    for name, fn in (("fused", fused), ("chain", chain)):
        o = fn()
        got[name] = _pcc(ref, ttnn.to_torch(o).float() - r)      # the update, not the residual that dominates
        ttnn.deallocate(o)
    us = [(_us(dev, fused), _us(dev, chain)) for _ in range(3)]   # interleaved, so drift shows
    print("OPROJ %d w_b8=%s pcc fused %.6f chain %.6f | us fused/chain %s" % (
        rows, w_b8, got["fused"], got["chain"], " ".join("%.1f/%.1f" % p for p in us)), flush=True)
    for t in {id(t): t for t in (tx, tr, th, tw, tf)}.values():
        ttnn.deallocate(t)
    assert got["fused"] > 0.999, got


if __name__ == "__main__":
    for n in (704, 512):
        for b in (True, False):
            test_o_proj_parity(b, n)
