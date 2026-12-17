"""Boltz-2 features are a pure function of (input, seed). Host-only, no card.

`ref_pos` is the reference conformer of every residue, randomly roto-translated during
featurization. That draw used to come from the global torch RNG, so the features -- and the
whole fold -- depended on what else the process had drawn. Cross-fold batching featurizes
several targets on a prefetch thread while another fold draws its diffusion noise, and the
first width-8 block of a fresh process then folded differently on every chip
(state/bzg/FIRSTBLOCK.md). These pin the draw to the fold seed instead.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest
import torch

import tt_bio.main as tmain
from tt_bio.boltz2 import center_random_augmentation

SEQ = "GRCTKSIPPICFPD"   # SFTI-1, small enough to featurize in a test


def test_an_explicit_generator_ignores_the_global_rng():
    x = torch.arange(30, dtype=torch.float32).reshape(1, 10, 3)
    m = torch.ones(1, 10)

    def once():
        return center_random_augmentation(x, m, generator=torch.Generator().manual_seed(7))

    a = once()
    torch.manual_seed(1234)
    torch.randn(5)                      # anything else in the process drawing
    assert torch.equal(a, once())

    torch.manual_seed(99)
    b = center_random_augmentation(x, m, generator=torch.Generator().manual_seed(8))
    assert not torch.equal(a, b)        # a different seed still moves it

    # The control: off the global RNG, which is what featurization used to do, two calls in one
    # process give two different conformers.
    assert not torch.equal(center_random_augmentation(x, m), center_random_augmentation(x, m))


def test_the_generator_stream_is_the_globally_seeded_one():
    """Seeding a private generator with s gives the stream `seed_everything(s)` would have, so
    pinning the draw does not change what a seeded fold featurized before."""
    x = torch.arange(30, dtype=torch.float32).reshape(1, 10, 3)
    m = torch.ones(1, 10)
    torch.manual_seed(3)
    want = center_random_augmentation(x, m)
    got = center_random_augmentation(x, m, generator=torch.Generator().manual_seed(3))
    assert torch.equal(want, got)


@pytest.mark.skipif(not os.path.exists(os.path.expanduser("~/.boltz/mols")),
                    reason="needs the bundled CCD mol library (~/.boltz/mols)")
def test_features_repeat_whatever_the_process_drew_before(tmp_path):
    pytest.importorskip("numba")        # the Boltz-2 featurizer's dependency
    from tt_bio.data.featurizer import Boltz2Featurizer
    from tt_bio.data.mol import load_canonicals
    from tt_bio.data.tokenize import Boltz2Tokenizer

    path = tmp_path / "t.yaml"
    path.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                    f"      sequence: {SEQ}\n      msa: empty\n")
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    mol_dir = Path("~/.boltz/mols").expanduser()
    ccd, tok, feat = load_canonicals(mol_dir), Boltz2Tokenizer(), Boltz2Featurizer()

    def featurise(seed):
        feats, _ = tmain.prepare_features(
            path, ccd, mol_dir, msa_dir, tok, feat, False, None, "greedy", None, None, None,
            8192, single_sequence=True, seed=seed)
        return feats["ref_pos"]

    torch.manual_seed(11)
    a = featurise(0)
    torch.manual_seed(77)
    torch.randn(1000)                   # a fold's noise, drawn between the two
    b = featurise(0)
    assert torch.equal(a, b), "same input and seed must give the same reference conformers"
    assert not torch.equal(a, featurise(1)), "a different seed must still move them"
