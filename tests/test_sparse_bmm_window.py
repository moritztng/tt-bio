"""The block-sparse atom<->token matmul is only exact if its host-computed K window is, so these check
the window against the dense product's own non-zero support. Host only: no device is opened.

The load-bearing one is `test_window_covers_every_non_zero_tile`: a window that misses one non-zero K tile
drops that atom's contribution silently and the fold still returns a plausible structure.
"""
from __future__ import annotations

import torch

from tt_bio.sparse_bmm import K_CHUNK, TILE, window_starts


def _atom_to_token(B: int, M: int, K: int, per_token: int, seed: int = 0) -> torch.Tensor:
    """Dense `[B, M, K]` map where token row `m` owns `per_token` consecutive atoms, as a real fold's
    atom_to_token does (contiguous, monotone, one chain)."""
    g = torch.Generator().manual_seed(seed)
    w = torch.zeros(B, M, K)
    for b in range(B):
        for m in range(M):
            lo = min(m * per_token, max(0, K - per_token))
            w[b, m, lo:lo + per_token] = torch.rand(per_token, generator=g)
    return w


def _tile_support(w: torch.Tensor):
    """`[B * Mt, Kt]` bool of which K tiles a row actually needs."""
    B, M, K = w.shape
    Mt, Kt = M // TILE, K // TILE
    return (w != 0).view(B, Mt, TILE, Kt, TILE).any(dim=4).any(dim=2).view(B * Mt, Kt)


def test_window_covers_every_non_zero_tile():
    w = _atom_to_token(2, 128, 1024, per_token=12)
    starts, k_span = window_starts(w)
    assert starts is not None and 0 < k_span < w.shape[2] // TILE
    nz = _tile_support(w)
    for row in range(nz.shape[0]):
        s = int(starts[0, row])
        assert 0 <= s <= nz.shape[1] - k_span
        assert not nz[row, :s].any(), f"row {row} needs a tile before its window"
        assert not nz[row, s + k_span:].any(), f"row {row} needs a tile after its window"


def test_window_covers_a_scattered_multi_chain_map():
    """Two chains plus a ligand block: the span is set by the widest row, every row still covered."""
    w = torch.zeros(1, 64, 512)
    w[0, 0, 0:40] = 1.0
    w[0, 1, 300:305] = 1.0
    w[0, 40, 100:260] = 1.0  # widest row drives k_span
    starts, k_span = window_starts(w)
    assert starts is not None
    nz = _tile_support(w)
    for row in range(nz.shape[0]):
        s = int(starts[0, row])
        assert not nz[row, :s].any() and not nz[row, s + k_span:].any()


def test_windowed_product_equals_the_dense_product():
    """Dropping the out-of-window K tiles drops only exact zeros, so the two products agree to float64
    round-off (they differ at all only because torch reduces over a different number of terms)."""
    w = _atom_to_token(2, 96, 768, per_token=9, seed=3).double()
    x = torch.randn(2, 768, 128, dtype=torch.float64)
    starts, k_span = window_starts(w)
    assert starts is not None
    B, M, K = w.shape
    Mt = M // TILE
    dense = w @ x
    windowed = torch.zeros_like(dense)
    for b in range(B):
        for mt in range(Mt):
            s = int(starts[0, b * Mt + mt]) * TILE
            rows = slice(mt * TILE, (mt + 1) * TILE)
            cols = slice(s, s + k_span * TILE)
            windowed[b, rows] = w[b, rows, cols] @ x[b, cols]
    assert torch.allclose(dense, windowed, rtol=0.0, atol=1e-12)


def test_a_dense_or_unaligned_map_declines_instead_of_truncating():
    assert window_starts(torch.ones(1, 64, 128)) == (None, 0)          # every tile non-zero: no window to take
    assert window_starts(torch.ones(64, 128)) == (None, 0)             # not [B, M, K]
    assert window_starts(torch.zeros(1, 70, 128)) == (None, 0)         # M not tile-aligned
    assert window_starts(torch.zeros(1, 64, 100)) == (None, 0)         # K not tile-aligned


def test_an_all_zero_row_gets_a_valid_in_range_start():
    """Padded token rows carry no atoms at all; their start still has to address a real tile."""
    w = _atom_to_token(1, 128, 512, per_token=4)
    w[0, 64:] = 0.0
    starts, k_span = window_starts(w)
    assert starts is not None
    Kt = w.shape[2] // TILE
    assert int(starts.min()) >= 0 and int(starts.max()) <= Kt - k_span


def test_starts_buffer_is_padded_to_the_readers_eight_word_alignment():
    w = _atom_to_token(1, 160, 512, per_token=4)  # B * Mt = 5, not a multiple of 8
    starts, _ = window_starts(w)
    assert starts.shape[0] == 1 and starts.shape[1] % 8 == 0 and starts.shape[1] >= 5
    assert starts.dtype == torch.int32


def test_the_window_is_a_whole_number_of_reader_chunks():
    """The reader pushes K_CHUNK tiles at a time into CBs that never wrap mid-push, so an odd span corrupts the
    next row (9LV4_512: 4032 atoms, a2t span 9, inf on every row). The span rounds up and stays in range."""
    w = torch.zeros(1, 64, 1024)
    w[0, :32, :32] = 1.0                      # first row tile: one K tile
    w[0, 40, 160:448] = 1.0                   # second row tile: K tiles 5..13, span 9
    starts, k_span = window_starts(w)
    assert starts is not None and k_span % K_CHUNK == 0 and k_span == 10
    nz = _tile_support(w)
    for row, s in enumerate(starts[0, :nz.shape[0]].tolist()):
        assert 0 <= s <= nz.shape[1] - k_span
        assert not nz[row, :s].any() and not nz[row, s + k_span:].any()
