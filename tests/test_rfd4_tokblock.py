"""Card-free unit tests for rfn-tokblock levers (tok_out_mm_gres, tok_adaln_node_norm, tok_fc_mm_gate)."""
import pytest
import torch

MG = pytest.importorskip("tt_bio.mm_gate")
T = pytest.importorskip("tt_bio.tenstorrent")


def test_tokblock_levers_registered_and_ungraded():
    for name in ("tok_out_mm_gres", "tok_adaln_node_norm", "tok_fc_mm_gate"):
        assert name in T.UNGRADED_LEVERS, f"{name} must stay in UNGRADED_LEVERS until graded"
        assert T.parse_levers(f"+{name}", frozenset()) == {name}


def test_mm_gate_layout_pair_avoids_block_padding():
    # BH 11x10 and 13x10 at 128 b64 (rows=8192, n2=6144): pairwise n_align=2 minimizes padded tiles/core.
    lay11 = MG.layout_pair(8192, 6144, (11, 10))
    assert lay11 == (False, 18, 26)  # 468 tiles/core vs 480 for transpose=True (95.5% of ideal 446.8)
    lay13 = MG.layout_pair(8192, 6144, (13, 10))
    assert lay13 == (True, 20, 20)   # 400 tiles/core vs 416 for transpose=False (94.5% of ideal 378.1)
    # WH 8x9 at 336 b4 (rows=1408, n2=6144): exact 24 N-tiles/core, zero padding.
    lay8 = MG.layout_pair(1408, 6144, (8, 9))
    assert lay8 == (False, 24, 5)


def test_mm_gate_interleave_1tile_pairs():
    g = torch.arange(32 * 64, dtype=torch.float32).reshape(32, 64)
    a = -g - 1.0
    w12 = MG.interleave(g, a, 32)
    assert w12.shape == (32, 128)
    assert torch.equal(w12[:, 0:32], g[:, 0:32])
    assert torch.equal(w12[:, 32:64], a[:, 0:32])
    assert torch.equal(w12[:, 64:96], g[:, 32:64])
    assert torch.equal(w12[:, 96:128], a[:, 32:64])
