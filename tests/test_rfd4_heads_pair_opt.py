"""CPU unit tests for RFD4 heads/loss and pair-builder optimizations."""
from __future__ import annotations

import numpy as np
import torch

from tt_bio.train import rfd4_objective as RO
from tt_bio.train.rfd4_heads import _small_npy_dict, _terms_torch_f64


def test_terms_torch_f64_matches_ro_terms():
    g = torch.Generator().manual_seed(42)
    B, N = 8, 64
    batch = {
        "padding_mask": torch.ones(B, N, dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros(B, N, dtype=torch.bool),
        "supports_local_latent": torch.ones(B, N, dtype=torch.bool),
        "is_resolved_mask": (torch.rand(B, N, generator=g) > 0.15),
        "loss_weight": torch.rand(B, N, generator=g),
        "x_1": {
            "bb_ca": torch.randn(B, N, 3, generator=g),
            "local_latents": torch.randn(B, N, 32, generator=g),
        },
        "x_t": {
            "bb_ca": torch.randn(B, N, 3, generator=g),
            "local_latents": torch.randn(B, N, 32, generator=g),
        },
        "t": {
            "bb_ca": torch.rand(B, generator=g),
            "local_latents": torch.rand(B, generator=g),
        },
        "residue_type": torch.randint(0, 147, (B, N), generator=g),
        "condition_sequence_1_residue": torch.where(torch.rand(B, N, generator=g) > 0.2, 0, 5),
        "tetrahedral_vertices": torch.full((B, N, 4), -1, dtype=torch.int64),
    }
    batch["padding_mask"][:, 48:] = False
    batch["is_in_context_conditioning"][:, :4] = True
    # Exercise zero-active-tokens edge case on one example
    batch["padding_mask"][0, :] = False

    v_ca = torch.randn(B, N, 3, generator=g, dtype=torch.float32)
    v_ll = torch.randn(B, N, 32, generator=g, dtype=torch.float32)
    seq = torch.randn(B, N, 147, generator=g, dtype=torch.float32)

    ref = RO.terms(
        _small_npy_dict(batch),
        {
            "v_bb_ca": v_ca.double().numpy(),
            "v_local_latents": v_ll.double().numpy(),
            "sequence_logits": seq.double().numpy(),
        },
        sequence_weight=1.0,
        signed_volume_weight=0.0,
    )
    got = _terms_torch_f64(batch, v_ca.double(), v_ll.double(), seq, sequence_weight=1.0, signed_volume_weight=0.0)

    for k in ("bb_ca", "local_latents"):
        np.testing.assert_allclose(got[k][0].numpy(), ref[k][0], rtol=1e-13, atol=1e-13)
        for gk, gv in ref[k][1].items():
            np.testing.assert_allclose(got[k][1][gk].numpy(), gv, rtol=1e-13, atol=1e-13)

    # Sequence loss uses float32 log_softmax/exp with float64 loss reduction (agrees to ~1e-7)
    np.testing.assert_allclose(
        got["sequence_prediction"][0].numpy(), ref["sequence_prediction"][0], rtol=1e-6, atol=1e-7,
    )
    np.testing.assert_allclose(
        got["sequence_prediction"][1]["sequence_logits"].numpy(),
        ref["sequence_prediction"][1]["sequence_logits"].astype(np.float32),
        rtol=1e-5,
        atol=1e-6,
    )
