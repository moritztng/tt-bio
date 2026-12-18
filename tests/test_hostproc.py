"""Card-free unit tests for tt_bio.hostproc (memfd zero-copy ring + compact pred IPC)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import torch

from tt_bio.hostproc import (
    _ArenaSlot,
    _compact_pred,
    _create_memfd,
    _pack_batches_into_slot,
    _unpack_batches_from_slot,
)


def test_arena_pack_unpack_bit_exact_and_empty_and_grow():
    fd = _create_memfd("test_hostproc", 4096)
    slot = _ArenaSlot(fd, 4096)
    try:
        batches = [
            {
                "f32": torch.randn(1, 64, 32, dtype=torch.float32),
                "i64": torch.randint(-100, 100, (1, 128, 16), dtype=torch.int64),
                "bf16": torch.randn(1, 16, 16, dtype=torch.bfloat16),
                "flag": torch.tensor([[True, False, True]], dtype=torch.bool),
                "noncontig": torch.arange(24, dtype=torch.int64).view(4, 6).t(),
                "empty": torch.empty((1, 2, 0), dtype=torch.int64),
                "meta_val": 42,
                "record": ["should_be_skipped"],
            },
            {
                "f32": torch.randn(1, 32, 32, dtype=torch.float32),
                "u8": torch.randint(0, 255, (1, 33), dtype=torch.uint8),
            },
        ]
        arena_size, manifests = _pack_batches_into_slot(slot, batches)
        assert arena_size > 4096  # grew cleanly
        out = _unpack_batches_from_slot(slot, arena_size, manifests)
        assert len(out) == 2
        assert "record" not in out[0]
        assert out[0]["meta_val"] == 42
        for orig, got in zip(batches, out):
            for k, v in orig.items():
                if k == "record":
                    continue
                if isinstance(v, torch.Tensor):
                    assert got[k].dtype == v.dtype
                    assert got[k].shape == v.shape
                    if v.numel() > 0:
                        assert torch.equal(got[k], v)
        del out
    finally:
        slot.close()


def test_compact_pred_filters_large_optional_tensors():
    pred = {
        "exception": False,
        "coords": torch.randn(1, 10, 3),
        "masks": torch.ones(1, 10),
        "token_masks": torch.ones(1, 4),
        "plddt": torch.rand(1, 4),
        "confidence_score": torch.tensor([0.9]),
        "complex_plddt": torch.tensor([0.85]),
        "pae": torch.randn(1, 4, 4),
        "pde": torch.randn(1, 4, 4),
        "s": torch.randn(1, 4, 384),
        "z": torch.randn(1, 4, 4, 128),
    }
    c0 = _compact_pred(pred, write_pae=False, write_pde=False, write_embeddings=False)
    assert set(c0.keys()) == {"exception", "coords", "masks", "plddt", "confidence_score", "complex_plddt"}
    c1 = _compact_pred(pred, write_pae=True, write_pde=False, write_embeddings=True)
    assert {"pae", "pde", "token_masks", "s", "z"}.issubset(c1.keys())
