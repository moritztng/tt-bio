"""Unit tests for the BioEmu-2 port (featurization, 32-token bucketing, sampler, mmCIF)."""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch

from tt_bio.bioemu2.data import (
    ATOM_WINDOW_W,
    featurize_chains,
    write_cif,
)
from tt_bio.bioemu2.reference import BioMoaReference
from tt_bio.bioemu2.sampler import (
    augment_coordinates,
    compute_random_augmentation,
    edm_sample_schedule,
    sample_edm,
    weighted_rigid_align,
)
from tt_bio.bioemu2.weights import BioEmu2Config
from tt_bio.token_axis import TOKEN_BUCKET


def _tiny_cfg() -> BioEmu2Config:
    # s_input_dim = token_s(32) + 33 + 33 + 1 + 4 = 103
    return BioEmu2Config(
        token_s=32,
        token_z=16,
        s_input_dim=103,
        msa_s=16,
        msa_blocks=1,
        num_blocks=2,
        atom_s=16,
        atom_z=8,
        a_s=32,
        a_z=16,
        atoms_per_window_queries=32,
        atoms_per_window_keys=128,
        atom_attention_heads=2,
        token_attention_heads=4,
        dim_fourier=16,
        diffusion_transformer_depth=2,
        conditioning_transition_layers=1,
        use_lns=False,
    )


def test_featurize_protein_pads_to_token_bucket_and_atom_window():
    sf = featurize_chains(
        [{"type": "protein", "id": "A", "sequence": "GYDPETGTWG"}],
    )
    feats = sf.feats
    assert sf.num_tokens == 10
    assert sf.padded_tokens == TOKEN_BUCKET
    assert feats["token_pad_mask"].shape == (1, TOKEN_BUCKET)
    assert int(feats["token_pad_mask"].sum().item()) == 10
    assert feats["atom_pad_mask"].shape[1] % ATOM_WINDOW_W == 0
    assert int(feats["atom_pad_mask"].sum().item()) == sf.num_atoms
    real_a = sf.num_atoms
    assert int(feats["token_idx_at_atom"][0, :real_a].max().item()) == 9


def test_featurize_multichain_protein_rna_dna():
    sf = featurize_chains([
        {"type": "protein", "id": "A", "sequence": "ACDEF"},
        {"type": "rna", "id": "B", "sequence": "ACGU"},
        {"type": "dna", "id": "C", "sequence": "ACGT"},
    ])
    assert sf.num_tokens == 13
    assert sf.padded_tokens == TOKEN_BUCKET
    assert list(sf.feats["asym_id"][0, :13].tolist()) == [0] * 5 + [1] * 4 + [2] * 4


def test_featurize_a3m_deletion_scaling():
    a3m_text = ">q\nGYDP\n>h1\nGaaY-P\n"
    sf = featurize_chains(
        [{"type": "protein", "id": "A", "sequence": "GYDP"}],
        msa_by_chain={"A": a3m_text},
    )
    assert sf.feats["msa"].shape == (1, 2, TOKEN_BUCKET, 33)
    # BioEmu-2 upstream msa/features.py uses pi/2 * arctan(d / 3).
    expected_del = (math.pi / 2.0) * math.atan(2.0 / 3.0)
    assert abs(float(sf.feats["deletion_value"][0, 1, 1].item()) - expected_del) < 1e-6
    assert float(sf.feats["has_deletion"][0, 1, 1].item()) == 1.0


def test_token_bucketing_invariance_on_reference():
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = BioMoaReference(cfg).eval()

    sf_u = featurize_chains(
        [{"type": "protein", "id": "A", "sequence": "GYDPETGTWG"}],
        pad_tokens_to=1,
    )
    sf_p = featurize_chains(
        [{"type": "protein", "id": "A", "sequence": "GYDPETGTWG"}],
        pad_tokens_to=TOKEN_BUCKET,
    )
    t_real = sf_u.num_tokens
    a_real = sf_u.num_atoms

    with torch.no_grad():
        tr_u = model.compute_trunk_embeddings(sf_u.feats, num_steps_recycle=1)
        tr_p = model.compute_trunk_embeddings(sf_p.feats, num_steps_recycle=1)

        assert float((tr_u.s_inputs - tr_p.s_inputs[:, :t_real]).abs().max()) < 1e-5
        assert float((tr_u.single - tr_p.single[:, :t_real]).abs().max()) < 1e-4
        assert float((tr_u.pair - tr_p.pair[:, :t_real, :t_real]).abs().max()) < 1e-4

        ctx_u = model.compute_static_context(sf_u.feats, tr_u)
        ctx_p = model.compute_static_context(sf_p.feats, tr_p)
        gen = torch.Generator().manual_seed(7)
        x_base = torch.randn(1, sf_u.padded_atoms, 3, generator=gen)
        x_pad = torch.zeros(1, sf_p.padded_atoms, 3)
        x_pad[:, :a_real] = x_base[:, :a_real]
        sigma = torch.tensor([1.5])
        d_u, _ = model.denoise(ctx_u, tr_u, x_base, sigma)
        d_p, _ = model.denoise(ctx_p, tr_p, x_pad, sigma)
        assert float((d_u[:, :a_real] - d_p[:, :a_real]).abs().max()) < 1e-4


def test_edm_schedule_and_kabsch_alignment():
    sched = edm_sample_schedule(num_steps=20)
    assert sched.shape == (21,)
    assert float(sched[-1]) == 0.0
    assert float(sched[0]) > float(sched[1]) > float(sched[-2]) > 0.0

    # Kabsch alignment recovers a known rigid transform to fp32 machine precision.
    gen = torch.Generator().manual_seed(123)
    src = torch.randn(2, 32, 3, generator=gen)
    mask = torch.ones(2, 32)
    rot, trans = compute_random_augmentation(2, generator=gen)
    dst = augment_coordinates(src, rot, trans, atom_mask=mask)
    aligned = weighted_rigid_align(dst, src, atom_mask=mask)
    assert float((aligned - src).abs().max()) < 1e-4


def test_sample_edm_and_write_cif(tmp_path: Path):
    torch.manual_seed(0)
    cfg = _tiny_cfg()
    model = BioMoaReference(cfg).eval()
    sf = featurize_chains([{"type": "protein", "id": "A", "sequence": "GYDPETGTWG"}])
    with torch.no_grad():
        trunk = model.compute_trunk_embeddings(sf.feats, num_steps_recycle=0)
        ctx = model.compute_static_context(sf.feats, trunk)
        coords = sample_edm(
            denoise_fn=lambda x, s: model.denoise(ctx, trunk, x, s)[0],
            atom_mask=sf.feats["atom_pad_mask"],
            multiplicity=2,
            num_steps=3,
            seed=11,
        )
    assert coords.shape == (2, sf.padded_atoms, 3)
    assert torch.isfinite(coords).all()

    out_cif = tmp_path / "out.cif"
    write_cif(coords[0], sf, out_cif)
    lines = out_cif.read_text().splitlines()
    atom_lines = [ln for ln in lines if ln.startswith("ATOM ")]
    assert len(atom_lines) == sf.num_atoms


def test_featurize_rejects_empty_chains():
    with pytest.raises(ValueError):
        featurize_chains([])


def test_build_atom_token_matrices_exact_parity():
    from tt_bio.bioemu2.reference import (
        broadcast_tokens_to_atoms,
        build_atom_token_matrices,
        gather_center_tokens_from_atomic,
    )

    sf = featurize_chains([{"type": "protein", "id": "A", "sequence": "GYDPETGTWG"}])
    feats = sf.feats
    atom_to_token_ids = feats["token_idx_at_atom"]
    is_padded_atom = ~feats["atom_pad_mask"].bool()
    token_center_atom_index = feats["token_center_atom_index"]
    token_pad_mask = feats["token_pad_mask"].bool()
    T = int(token_pad_mask.shape[1])
    N = int(atom_to_token_ids.shape[1])

    bcast, gather = build_atom_token_matrices(
        atom_to_token_ids, is_padded_atom, token_center_atom_index, token_pad_mask, T
    )
    assert bcast.shape == (1, N, T)
    assert gather.shape == (1, T, N)

    torch.manual_seed(7)
    s = torch.randn(1, T, 64)
    q = torch.randn(1, N, 32)
    ref_s2q = broadcast_tokens_to_atoms(s, atom_to_token_ids, is_padded_atom, 1)
    ref_q2s = gather_center_tokens_from_atomic(q, token_center_atom_index, token_pad_mask, 1)
    assert torch.equal(torch.matmul(bcast, s), ref_s2q)
    assert torch.equal(torch.matmul(gather, q), ref_q2s)
