"""Bit-exact parity + microbench for pack_atoms_tiled (direct dual-RISC TILE-to-TILE gather)."""

import time
import torch
import ttnn

from tt_bio import pack_atoms_tiled as PAT
from tt_bio.tenstorrent import get_device


def _ref_pack(q_dev, pack_idx_dev, tokens, atoms):
    batch, length, channels = q_dev.shape
    q = ttnn.to_layout(q_dev, ttnn.ROW_MAJOR_LAYOUT)
    q = ttnn.pad(q, [[0, 0], [0, 1], [0, 0]], 0.0)
    q = ttnn.reshape(q, (batch * (length + 1), channels))
    packed = ttnn.embedding(
        pack_idx_dev, q, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    packed = ttnn.reshape(packed, (batch, tokens, atoms, channels))
    return ttnn.to_layout(packed, ttnn.TILE_LAYOUT)


def _ref_unpack(q_dev, unpack_idx_dev, length):
    batch, tokens, atoms, channels = q_dev.shape
    q = ttnn.to_layout(q_dev, ttnn.ROW_MAJOR_LAYOUT)
    q = ttnn.reshape(q, (batch * tokens * atoms, channels))
    unpacked = ttnn.embedding(
        unpack_idx_dev, q, layout=ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG
    )
    unpacked = ttnn.reshape(unpacked, (batch, length, channels))
    return ttnn.to_layout(unpacked, ttnn.TILE_LAYOUT)


def _bench(dev, fn, warm=5, reps=50):
    for _ in range(warm):
        o = fn()
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    t0 = time.perf_counter()
    for _ in range(reps):
        o = fn()
        ttnn.deallocate(o)
    ttnn.synchronize_device(dev)
    return (time.perf_counter() - t0) * 1e6 / reps


def test_pack_atoms_tiled():
    dev = get_device()
    print(f"arch={dev.arch()} grid={dev.compute_with_storage_grid_size()}")
    torch.manual_seed(0)
    # RFD3 R4-like dimensions: B=1, T=685, A=23 (<=32), L=6051, C=128
    for B, T, A, L, C in [(1, 685, 23, 6051, 128), (1, 100, 35, 2000, 128), (1, 685, 14, 6051, 128)]:
        counts = torch.randint(1, A + 1, (T,))
        if counts.sum().item() < L:
            counts = torch.full((T,), A)
        valid = torch.arange(A).unsqueeze(0) < counts.unsqueeze(1)
        # Trim valid to exactly L True entries
        flat_true = valid.flatten().nonzero(as_tuple=False).squeeze(1)[:L]
        valid = torch.zeros(T, A, dtype=torch.bool)
        valid.view(-1)[flat_true] = True
        padded = torch.full((T, A), L, dtype=torch.int64)
        padded[valid] = torch.arange(L)
        pack_idx = padded.reshape(-1)
        unpack_idx = valid.flatten().nonzero(as_tuple=False).squeeze(1)

        q_t = torch.randn(B, L, C, dtype=torch.bfloat16)
        q_dev = ttnn.from_torch(q_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev)
        p_dev = ttnn.from_torch(pack_idx.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
        u_dev = ttnn.from_torch(unpack_idx.to(torch.int32), dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)

        assert PAT.eligible(q_dev, p_dev)
        ref_p = _ref_pack(q_dev, p_dev, T, A)
        got_p = PAT.pack_atoms(q_dev, p_dev, T, A)
        ref_pt = ttnn.to_torch(ref_p)
        got_pt = ttnn.to_torch(got_p)
        assert torch.equal(ref_pt, got_pt), f"pack mismatch B={B} T={T} A={A} L={L}: max={float((ref_pt-got_pt).abs().max())}"

        ref_u = _ref_unpack(ref_p, u_dev, L)
        got_u = PAT.unpack_atoms(got_p, u_dev, L)
        ref_ut = ttnn.to_torch(ref_u)
        got_ut = ttnn.to_torch(got_u)
        assert torch.equal(ref_ut, got_ut), f"unpack mismatch B={B} T={T} A={A} L={L}: max={float((ref_ut-got_ut).abs().max())}"
        assert torch.equal(q_t, got_ut), f"roundtrip mismatch!"

        rp_us = _bench(dev, lambda: _ref_pack(q_dev, p_dev, T, A))
        gp_us = _bench(dev, lambda: PAT.pack_atoms(q_dev, p_dev, T, A))
        ru_us = _bench(dev, lambda: _ref_unpack(ref_p, u_dev, L))
        gu_us = _bench(dev, lambda: PAT.unpack_atoms(got_p, u_dev, L))
        print(f"[B={B} T={T} A={A} L={L} C={C}] EXACT! pack {rp_us:.1f}->{gp_us:.1f}us ({rp_us/gp_us:.1f}x) | unpack {ru_us:.1f}->{gu_us:.1f}us ({ru_us/gu_us:.1f}x) | x4={4*(gp_us+gu_us)/1000:.3f}ms vs {4*(rp_us+ru_us)/1000:.3f}ms")


if __name__ == "__main__":
    test_pack_atoms_tiled()
