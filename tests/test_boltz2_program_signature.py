"""`Boltz2.program_signature` keys the program cache Boltz-2 keeps across same-shape folds.

`forward` clears the device program cache only when this signature changes (ttnn 0.68.0 can hand
a program compiled for one shape to another, tt-metal #45821), so the signature has to change
whenever any device shape or program can: every feature shape, the sample axis, the step count,
the lever set and which model (structure or affinity) is folding. Runs with no card.
"""
import types

import pytest
import torch

pytest.importorskip("tt_bio.tenstorrent")
boltz2 = pytest.importorskip("tt_bio.boltz2")


def _feats(tokens=512, atoms=4096, msa=1024, templates=1, batch=1):
    return {
        "token_pad_mask": torch.ones(batch, tokens),
        "atom_pad_mask": torch.ones(batch, atoms),
        "msa": torch.zeros(batch, msa, tokens, dtype=torch.long),
        "template_restype": torch.zeros(batch, templates, tokens, 33),
        "asym_id": torch.zeros(batch, tokens, dtype=torch.long),
    }


def _sig(feats=None, levers=frozenset({"a"}), affinity=False, **kw):
    model = types.SimpleNamespace(_levers=levers, affinity_prediction=affinity)
    return boltz2.Boltz2.program_signature(model, _feats() if feats is None else feats, **kw)


def test_same_fold_same_signature():
    assert _sig() == _sig()
    # Values do not key programs, only shapes: a different complex of the same shape stays warm.
    other = _feats()
    other["asym_id"][:, 300:] = 1
    assert _sig(other) == _sig()


@pytest.mark.parametrize("change", [
    dict(feats=_feats(tokens=515)),
    dict(feats=_feats(atoms=4100)),
    dict(feats=_feats(msa=512)),
    dict(feats=_feats(templates=4)),
    dict(feats=_feats(batch=2)),
    dict(levers=frozenset({"a", "b"})),
    dict(affinity=True),
    dict(num_sampling_steps=50),
    dict(diffusion_samples=5),
    dict(max_parallel_samples=2),
    dict(run_confidence_sequentially=True),
])
def test_every_program_input_changes_the_signature(change):
    assert _sig(**change) != _sig()
