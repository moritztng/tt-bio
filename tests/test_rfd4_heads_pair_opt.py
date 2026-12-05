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


def test_prepare_heads_loss_host_tensors_matches_ro_exact():
    """Verify prepare_heads_loss_host_tensors + on-device algebra match RO.terms & RO.insertion_loss."""
    from tt_bio.train.rfd4_heads_device import (
        can_use_device_heads_loss,
        prepare_heads_loss_host_tensors,
    )

    assert not can_use_device_heads_loss(None)

    g = torch.Generator().manual_seed(123)
    B, N_tok, N_pad = 6, 48, 64
    batch = {
        "padding_mask": torch.ones(B, N_tok, dtype=torch.bool),
        "is_in_context_conditioning": torch.zeros(B, N_tok, dtype=torch.bool),
        "supports_local_latent": torch.ones(B, N_tok, dtype=torch.bool),
        "is_resolved_mask": (torch.rand(B, N_tok, generator=g) > 0.2),
        "loss_weight": torch.rand(B, N_tok, generator=g),
        "x_1": {
            "bb_ca": torch.randn(B, N_tok, 3, generator=g),
            "local_latents": torch.randn(B, N_tok, 32, generator=g),
        },
        "x_t": {
            "bb_ca": torch.randn(B, N_tok, 3, generator=g),
            "local_latents": torch.randn(B, N_tok, 32, generator=g),
        },
        "t": {
            "bb_ca": torch.rand(B, generator=g).clamp(0.05, 0.95),
            "local_latents": torch.rand(B, generator=g).clamp(0.05, 0.95),
        },
        "residue_type": torch.randint(0, 147, (B, N_tok), generator=g),
        "condition_sequence_1_residue": torch.where(torch.rand(B, N_tok, generator=g) > 0.25, 0, 3),
        "tetrahedral_vertices": torch.full((B, N_tok, 4), -1, dtype=torch.int64),
        "insertion_source_idx": torch.full((B, N_tok), -1, dtype=torch.int64),
    }
    batch["padding_mask"][:, 40:] = False
    batch["padding_mask"][0, :] = False  # zero-active-tokens edge case
    # Mixed insertion: active on even examples >= 2, inactive on odd + 0
    for bi in (2, 4):
        batch["insertion_source_idx"][bi, 34:38] = torch.tensor([1, 5, 10, 20], dtype=torch.int64)

    weights = {
        "bb_ca": 1.0,
        "local_latents": 1.25,
        "sequence_prediction": 0.75,
        "insertion_prediction": 1.5,
        "signed_volume": 0.0,
    }
    prep = prepare_heads_loss_host_tensors(batch, N_pad, run_seq=True, weights=weights)
    assert prep["had_ins"] is True
    assert prep["dx_ca"].shape == (B, N_pad, 3)
    assert prep["dx_ll"].shape == (B, N_pad, 32)
    assert prep["packed_tok"].shape == (B, 12 * N_pad, 1)
    assert prep["ins_key_ok"].shape == (B, 1, N_pad)

    # Simulate the exact on-device fp32 formulas on zero-padded [B, N_pad, *] head outputs.
    v_ca = torch.zeros(B, N_pad, 3, dtype=torch.float32)
    v_ll = torch.zeros(B, N_pad, 32, dtype=torch.float32)
    seq = torch.zeros(B, N_pad, 147, dtype=torch.float32)
    ins = torch.zeros(B, N_pad, N_pad, dtype=torch.float32)
    v_ca[:, :N_tok] = torch.randn(B, N_tok, 3, generator=g)
    v_ll[:, :N_tok] = torch.randn(B, N_tok, 32, generator=g)
    seq[:, :N_tok] = torch.randn(B, N_tok, 147, generator=g)
    ins[:, :N_tok, :N_tok] = torch.randn(B, N_tok, N_tok, generator=g)

    packed = prep["packed_tok"]
    slot = lambda i: packed[:, i * N_pad:(i + 1) * N_pad, :]

    # bb_ca & local_latents FM loss + grad
    err_ca = prep["dx_ca"] - v_ca * slot(0)
    loss_ca = (err_ca * err_ca * slot(1)).sum(dim=-1).double().sum(dim=1).numpy()
    d_ca = (err_ca * slot(2))[:, :N_tok].numpy()

    err_ll = prep["dx_ll"] - v_ll * slot(3)
    loss_ll = (err_ll * err_ll * slot(4)).sum(dim=-1).double().sum(dim=1).numpy()
    d_ll = (err_ll * slot(5))[:, :N_tok].numpy()

    # sequence_prediction CE loss + grad
    m_seq = seq.max(dim=-1, keepdim=True).values
    zs_seq = seq - m_seq
    ez_seq = zs_seq.exp()
    se_seq = ez_seq.sum(dim=-1, keepdim=True)
    p_seq = ez_seq / se_seq
    oh_seq = (slot(6) == torch.arange(147, dtype=torch.float32).reshape(1, 1, 147)).to(torch.float32)
    ce_seq = se_seq.log() - (zs_seq * oh_seq).sum(dim=-1, keepdim=True)
    loss_seq = (ce_seq * slot(7)).double().sum(dim=(1, 2)).numpy()
    d_seq = ((p_seq - oh_seq) * slot(8))[:, :N_tok].numpy()

    # insertion_prediction CE loss + grad
    kok = prep["ins_key_ok"]
    zm_ins = ins * kok + (kok - 1.0) * 1e9
    m_ins = zm_ins.max(dim=-1, keepdim=True).values
    zs_ins = zm_ins - m_ins
    ez_ins = zs_ins.exp()
    se_ins = ez_ins.sum(dim=-1, keepdim=True)
    p_ins = ez_ins / se_ins
    oh_ins = (slot(9) == torch.arange(N_pad, dtype=torch.float32).reshape(1, 1, N_pad)).to(torch.float32)
    ce_ins = se_ins.log() - (zs_ins * oh_ins).sum(dim=-1, keepdim=True)
    loss_ins = (ce_ins * slot(10)).double().sum(dim=(1, 2)).numpy()
    dz_ins = ((p_ins - oh_ins) * slot(11) * kok)[:, :N_tok, :N_tok].numpy()

    ref = RO.terms(
        _small_npy_dict(batch),
        {
            "v_bb_ca": v_ca[:, :N_tok].double().numpy(),
            "v_local_latents": v_ll[:, :N_tok].double().numpy(),
            "sequence_logits": seq[:, :N_tok].double().numpy(),
            "insertion_logits": ins[:, :N_tok, :N_tok].double().numpy(),
        },
        sequence_weight=1.0,
        signed_volume_weight=0.0,
    )
    np.testing.assert_allclose(loss_ca, ref["bb_ca"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(d_ca, ref["bb_ca"][1]["v_bb_ca"] * weights["bb_ca"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(loss_ll, ref["local_latents"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        d_ll, ref["local_latents"][1]["v_local_latents"] * weights["local_latents"], rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(loss_seq, ref["sequence_prediction"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        d_seq, ref["sequence_prediction"][1]["sequence_logits"] * weights["sequence_prediction"], rtol=1e-5, atol=1e-6,
    )
    np.testing.assert_allclose(loss_ins, ref["insertion_prediction"][0], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        dz_ins, ref["insertion_prediction"][1]["insertion_logits"] * weights["insertion_prediction"], rtol=1e-5, atol=1e-6,
    )
    # Verify padded tail tokens have zero gradient
    assert float((err_ca * slot(2))[:, N_tok:].abs().max()) == 0.0
    assert float(((p_seq - oh_seq) * slot(8))[:, N_tok:].abs().max()) == 0.0
    assert float(((p_ins - oh_ins) * slot(11) * kok)[:, N_tok:, :].abs().max()) == 0.0
    assert float(((p_ins - oh_ins) * slot(11) * kok)[:, :, N_tok:].abs().max()) == 0.0
