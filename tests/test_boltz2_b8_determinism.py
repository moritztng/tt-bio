"""A B=8 Boltz-2 fold must not depend on the process or the card that ran it. Host-only, no card.

Cross-fold batching (``Boltz2.predict_many``) featurizes the next block of targets on a prefetch
thread while the current block draws its 200 diffusion noise steps. That only gives a repeatable
fold if featurization neither reads nor advances the global torch RNG: otherwise the sampler's
noise depends on how the two interleaved, and a fresh process -- which starts from torch's
entropy seed -- folds differently every time (state/bzg/FIRSTBLOCK.md, state/bzg/B8DET.md).

`test_boltz2_ref_pos_determinism` pins the draw itself. These pin the two properties the batched
serving loop needs on top of it: featurization leaves the global stream alone, and features built
on a prefetch thread beside a fold's draws are the ones built alone.
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch

import tt_bio.main as tmain

SEQ = "GRCTKSIPPICFPD"   # SFTI-1, small enough to featurize in a test
MOLS = Path("~/.boltz/mols").expanduser()
needs_ccd = pytest.mark.skipif(not MOLS.exists(),
                               reason="needs the bundled CCD mol library (~/.boltz/mols)")


@pytest.fixture
def featurise(tmp_path):
    """`prepare_features(seed)` -> ref_pos, on a one-chain single-sequence input."""
    pytest.importorskip("numba")        # the Boltz-2 featurizer's dependency
    from tt_bio.data.featurizer import Boltz2Featurizer
    from tt_bio.data.mol import load_canonicals
    from tt_bio.data.tokenize import Boltz2Tokenizer

    path = tmp_path / "t.yaml"
    path.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                    f"      sequence: {SEQ}\n      msa: empty\n")
    msa_dir = tmp_path / "msa"
    msa_dir.mkdir()
    ccd, tok, feat = load_canonicals(MOLS), Boltz2Tokenizer(), Boltz2Featurizer()

    def run(seed=0):
        feats, _ = tmain.prepare_features(
            path, ccd, MOLS, msa_dir, tok, feat, False, None, "greedy", None, None, None,
            8192, single_sequence=True, seed=seed)
        return feats["ref_pos"]

    return run


@needs_ccd
def test_featurization_leaves_the_global_rng_where_it_found_it(featurise):
    """The invariant the batched path rests on: a fold's noise is a function of its seed, however
    many targets were featurized between the seeding and the fold."""
    torch.manual_seed(5)
    before = torch.get_rng_state()
    featurise(0)
    assert torch.equal(before, torch.get_rng_state())

    # Control: with the conformer draw back on the global RNG (what main did before the fix) the
    # same call advances the stream, so the sampler's noise moves with the prefetch.
    from tt_bio.data.featurizer import Boltz2Featurizer
    plain = Boltz2Featurizer.process
    Boltz2Featurizer.process = (
        lambda self, *a, **kw: plain(self, *a, **{**kw, "conformer_gen": None}))
    try:
        torch.manual_seed(5)
        before = torch.get_rng_state()
        featurise(0)
        assert not torch.equal(before, torch.get_rng_state())
    finally:
        Boltz2Featurizer.process = plain


@needs_ccd
def test_features_built_on_a_prefetch_thread_beside_a_fold_are_the_ones_built_alone(featurise):
    """The serving loop in miniature: the next block's features are built on a host thread while
    this block's sampler draws. Neither side may see the other."""
    alone = featurise(0)

    with ThreadPoolExecutor(1) as pool:
        torch.manual_seed(123)
        fut = pool.submit(featurise, 0)
        noise = [torch.randn(4096) for _ in range(200)]    # the fold drawing beside it
        beside = fut.result()

    assert torch.equal(alone, beside)

    # And the fold's own draws are untouched by the featurization that ran beside them.
    torch.manual_seed(123)
    assert all(torch.equal(a, b) for a, b in zip(noise, [torch.randn(4096) for _ in range(200)]))
