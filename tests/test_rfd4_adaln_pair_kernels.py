"""CPU unit tests for fused RMS-AdaLN and PairUpdate / TriangleMultiplication fixes."""

from __future__ import annotations

import types
import torch

import tt_bio.ops as ops
import tt_bio.rms_adaln as rms_adaln
import tt_bio.taped_ttnn as taped_ttnn
from tt_bio.tenstorrent import TriangleMultiplication


class _FakeTensor:
    def __init__(self, shape, dtype, layout, *, padded_shape=None, sharded=False):
        self.shape = shape
        self.padded_shape = padded_shape or shape
        self.dtype = dtype
        self.layout = layout
        self._sharded = sharded

    def is_sharded(self):
        return self._sharded


def test_gp_fused_order_and_cache_share_across_chunk_group_factorizations():
    """`(64, 2)` (prewarm batch=1) and `(32, 4)` (un-checkpointed batch=4) must share one cached tensor."""
    import tt_bio.tenstorrent as TT

    torch.manual_seed(0)
    c_in, c_out = 128, 128
    g_in = torch.randn(c_in, 2 * c_out)
    p_in = torch.randn(c_in, 2 * c_out)

    tm = object.__new__(TriangleMultiplication)
    tm._gp_cache = {}
    tm.c_h = c_out
    tm.g_in_weight = None
    tm._g_in_t = g_in
    tm._p_in_t = p_in
    tm.device = None

    t_64_2 = tm._gp_fused_order((g_in, p_in), 64, 2)
    t_32_4 = tm._gp_fused_order((g_in, p_in), 32, 4)
    assert len(t_64_2) == len(t_32_4) == 1
    assert torch.equal(t_64_2[0], t_32_4[0])

    # Verify TriangleMultiplication._gp_in_chunks hits the same cache entry for (64, 2) and (32, 4)
    uploads = []
    orig_from_torch = TT.ttnn.from_torch
    try:
        def _fake_from_torch(t, **_kw):
            tok = object()
            uploads.append((tuple(t.shape), tok))
            return tok

        TT.ttnn.from_torch = _fake_from_torch
        chunks_64_2 = tm._gp_in_chunks(64, 2)
        chunks_32_4 = tm._gp_in_chunks(32, 4)
        assert chunks_64_2 is chunks_32_4
        assert len(uploads) == 1
    finally:
        TT.ttnn.from_torch = orig_from_torch


def test_rms_adaln_eligibility_and_tape_contract():
    """rms_adaln accepts valid tile-aligned shapes, declines under untrusted tape, and keeps default kernels empty."""
    import ttnn

    bf16 = ttnn.bfloat16
    f32 = ttnn.float32
    tile = ttnn.TILE_LAYOUT
    row = ttnn.ROW_MAJOR_LAYOUT

    x = _FakeTensor((4, 256, 768), bf16, tile)
    g = _FakeTensor((4, 256, 768), bf16, tile)
    b = _FakeTensor((4, 256, 768), bf16, tile)
    d_bf16 = _FakeTensor((4, 256, 768), bf16, tile)
    d_f32 = _FakeTensor((4, 256, 768), f32, tile)

    # Default-off safety contract until masked-protein consensus bug is fixed
    assert rms_adaln.RMS_ADALN_FUSED is False
    assert rms_adaln.eligible_fwd(x, g, b) is False
    assert rms_adaln.eligible_bw(d_bf16, x, g) is False

    orig_fused = rms_adaln.RMS_ADALN_FUSED
    try:
        rms_adaln.RMS_ADALN_FUSED = True
        assert rms_adaln.eligible_fwd(x, g, b) is True
        assert rms_adaln.eligible_bw(d_bf16, x, g) is True
        assert rms_adaln.eligible_bw(d_f32, x, g) is True

        # Reject wrong layout, sharded, mismatched shape, non-tile-multiple, oversized KT
        assert rms_adaln.eligible_fwd(_FakeTensor((4, 256, 768), bf16, row), g, b) is False
        assert rms_adaln.eligible_fwd(_FakeTensor((4, 256, 768), bf16, tile, sharded=True), g, b) is False
        assert rms_adaln.eligible_fwd(x, _FakeTensor((1, 256, 768), bf16, tile), b) is False
        assert rms_adaln.eligible_fwd(_FakeTensor((4, 256, 770), bf16, tile, padded_shape=(4, 256, 800)), g, b) is False
        assert rms_adaln.eligible_fwd(_FakeTensor((1, 32, 4096), bf16, tile),
                                      _FakeTensor((1, 32, 4096), bf16, tile),
                                      _FakeTensor((1, 32, 4096), bf16, tile)) is False
        assert rms_adaln.eligible_bw(_FakeTensor((4, 256, 768), ttnn.bfloat8_b, tile), x, g) is False

        # Tape registration & default-off contract
        assert "rms_adaln" in taped_ttnn.KERNELS
        assert not taped_ttnn.enabled_kernels()

        # Under an open tape without rms_adaln enabled, eligible_fwd must decline
        orig_taping = ops.taping
        orig_recording = ops.recording
        try:
            ops.taping = lambda: True
            ops.recording = lambda: True
            assert rms_adaln.eligible_fwd(x, g, b) is False
        finally:
            ops.taping = orig_taping
            ops.recording = orig_recording
    finally:
        rms_adaln.RMS_ADALN_FUSED = orig_fused
