"""Card-free parity tests for Boltz-2 host fast paths (`write.py`, `tokenize.py`, `featurizer.py`)."""
from __future__ import annotations

import io
import numpy as np
import pytest
import torch
import ihm.format
import modelcif.dumper as mcd

from tt_bio.data import const
from tt_bio.data import write as W
from tt_bio.data.tokenize import compute_frame
from tt_bio.data.featurizer import augment_conformers
from tt_bio.data.types import AtomV2, BondV2, Chain, Coords, Ensemble, Residue, StructureV2


def test_cif_format_helpers_match_ihm_repr():
    writer = ihm.format.CifWriter(io.StringIO())
    strings = [
        "",
        "CA",
        "C1'",
        'O2"',
        "has space",
        "_leading",
        "global_x",
        "[bracket",
        "]bracket",
        "data_foo",
        "save_foo",
        "loop_",
        "stop_",
        "?",
        ".",
        "ALA",
        "ATP",
    ]
    for s in strings:
        assert W._cif_str(s) == writer._repr(s), f"mismatch on {s!r}"

    floats = [0.0, -0.0, 1e-6, -5e-4, 9.99e-4, 1e-3, -1e-3, 0.12345, 99.9999, 100.0]
    for v in floats:
        assert W._cif_float(v) == writer._repr(v), f"mismatch on {v!r}"


def _build_mixed_structure() -> StructureV2:
    """Minimal protein + RNA (C1') + ligand (HETATM) StructureV2 with an absent atom."""
    atoms_list = [
        # Chain 0 (protein, ALA, 4 atoms, one absent)
        ("N", (0.0, 0.0, 0.0), True, 0.0, 0.9),
        ("CA", (1.45, 0.0, 0.0), True, 0.0, 0.9),
        ("C", (2.0, 1.4, 0.0), True, 0.0, 0.9),
        ("CB", (1.9, -0.8, 1.2), False, 0.0, 0.9),
        # Chain 1 (RNA, A, 2 atoms including prime-quoted C1')
        ("P", (10.0, 0.0, 0.0), True, 0.0, 0.8),
        ("C1'", (11.2, 1.1, -0.3), True, 0.0, 0.8),
        # Chain 2 (ligand, ATP, 2 atoms including ambiguous atom key)
        ("PG", (-5.0, 2.0, 1.0), True, 0.0, 0.7),
        ("O1G", (-6.1, 2.3, 0.8), True, 0.0, 0.7),
    ]
    atoms = np.array(atoms_list, dtype=AtomV2)
    coords = np.array([(a[1],) for a in atoms_list], dtype=Coords)
    residues = np.array(
        [
            ("ALA", const.token_ids["ALA"], 0, 0, 4, 1, 1, True, False),
            ("A", const.token_ids["A"], 0, 4, 2, 5, 5, True, False),
            ("ATP", const.token_ids["UNK"], 0, 6, 2, 6, 6, True, False),
        ],
        dtype=Residue,
    )
    chains = np.array(
        [
            ("A", const.chain_type_ids["PROTEIN"], 0, 0, 0, 0, 4, 0, 1, 0),
            ("B", const.chain_type_ids["RNA"], 1, 0, 1, 4, 2, 1, 1, 0),
            ("C", const.chain_type_ids["NONPOLYMER"], 2, 0, 2, 6, 2, 2, 1, 0),
        ],
        dtype=Chain,
    )
    bonds = np.zeros(0, dtype=BondV2)
    interfaces = np.zeros(0, dtype=[("chain_1", np.dtype("i4")), ("chain_2", np.dtype("i4"))])
    ensemble = np.array([(0, len(atoms))], dtype=Ensemble)
    mask = np.ones(len(chains), dtype=bool)
    return StructureV2(
        atoms=atoms,
        bonds=bonds,
        residues=residues,
        chains=chains,
        interfaces=interfaces,
        mask=mask,
        coords=coords,
        ensemble=ensemble,
    )


@pytest.mark.parametrize("with_plddt", [False, True])
def test_fast_to_mmcif_byte_identical_to_stock(monkeypatch, with_plddt):
    struct = _build_mixed_structure()
    # 1 protein res + 1 RNA res + 2 ligand atoms = 4 plddt entries (incl. tiny float for %.3g)
    plddts = torch.tensor([0.91234, 1e-6, 0.0, 0.7789]) if with_plddt else None

    fast_cif = W.to_mmcif(struct, plddts=plddts, boltz2=True)
    monkeypatch.setattr(W, "_FastModelCIFVariant", mcd.ModelCIFVariant)
    stock_cif = W.to_mmcif(struct, plddts=plddts, boltz2=True)

    assert fast_cif == stock_cif
    assert "\"C1'\"" in fast_cif
    assert "HETATM" in fast_cif


def test_compute_frame_matches_numpy_reference():
    rng = np.random.default_rng(123)
    for _ in range(100):
        n, ca, c = rng.standard_normal((3, 3))
        rot, t = compute_frame(n, ca, c)
        v1 = c - ca
        v2 = n - ca
        e1 = v1 / (np.linalg.norm(v1) + 1e-10)
        u2 = v2 - e1 * np.dot(e1.T, v2)
        e2 = u2 / (np.linalg.norm(u2) + 1e-10)
        e3 = np.cross(e1, e2)
        rot_ref = np.column_stack([e1, e2, e3])
        np.testing.assert_allclose(rot, rot_ref, rtol=0.0, atol=1e-14)
        assert np.array_equal(t, ca)


def test_augment_conformers_deterministic_small_and_large():
    g1 = torch.Generator().manual_seed(7)
    g2 = torch.Generator().manual_seed(7)
    # 3 small conformers (sizes 4, 7, 3) + 1 large conformer (size 40) + trailing uid=last (unmodified)
    uids = torch.tensor([0] * 4 + [1] * 7 + [2] * 3 + [3] * 40 + [4] * 2, dtype=torch.long)
    # Interleave order so sorting is exercised
    perm = torch.randperm(len(uids), generator=torch.Generator().manual_seed(11))
    uids = uids[perm]
    ref1 = torch.randn(len(uids), 3, generator=torch.Generator().manual_seed(3))
    ref2 = ref1.clone()
    mask = torch.ones(len(uids), dtype=torch.bool)
    mask[0] = False
    augment_conformers(ref1, mask, uids, g1)
    augment_conformers(ref2, mask, uids, g2)
    assert torch.equal(ref1, ref2)
    # Last uid group must remain untouched
    last_mask = uids == int(uids.max())
    orig = torch.randn(len(uids), 3, generator=torch.Generator().manual_seed(3))
    assert torch.equal(ref1[last_mask], orig[last_mask])
