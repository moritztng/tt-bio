"""Host featurization builds a polymer from per-type tables; it must equal the per-residue build.

`structure_with_ref_mols_from_sequence` used to slice, relabel and bond every residue on its own and
`featurize_reference_conformers_of3` to read and place every reference conformer on its own. Both now
share what a residue type fixes. The reference below is the per-residue code, and the comparison is
bitwise, RNG streams included, because every one of these arrays is a model input.
"""
import random

import numpy as np
import pytest

pytest.importorskip("biotite")
torch = pytest.importorskip("torch")
import biotite.structure as struc  # noqa: E402

from tt_bio._vendor.openfold3.core.data.pipelines.featurization import conformer as F  # noqa: E402
from tt_bio._vendor.openfold3.core.data.primitives.structure import query as Q  # noqa: E402
from tt_bio._vendor.openfold3.core.data.resources.residues import (  # noqa: E402
    DNA_RESTYPE_1TO3, MOLECULE_TYPE_TO_LEAVING_ATOMS, MOLECULE_TYPE_TO_UKNOWN_RESIDUES_3,
    PROTEIN_RESTYPE_1TO3, RNA_RESTYPE_1TO3, MoleculeType)
from tt_bio._vendor.openfold3.core.model.structure.augmentation import (  # noqa: E402
    centre_random_augmentation)

ONE_TO_THREE = {MoleculeType.PROTEIN: PROTEIN_RESTYPE_1TO3, MoleculeType.RNA: RNA_RESTYPE_1TO3,
                MoleculeType.DNA: DNA_RESTYPE_1TO3}
CASES = {
    "protein": ("ACDEFGHIKLMNPQRSTVWYXAAG", MoleculeType.PROTEIN, "A", None),
    "modified": ("GSMKYTAAG", MoleculeType.PROTEIN, "LONGID", {2: "SEP", 3: "MSE", 7: "ALA"}),
    "rna": ("ACGUNGGA", MoleculeType.RNA, "R", None),
    "dna": ("ACGTNGGA", MoleculeType.DNA, "D", {4: "5CM"}),
}


def per_residue_structure(sequence, poly_type, chain_id, modified):
    arrays = []
    for res_id, one in enumerate(sequence, start=1):
        leaving = MOLECULE_TYPE_TO_LEAVING_ATOMS[poly_type]
        name = ONE_TO_THREE[poly_type].get(one, MOLECULE_TYPE_TO_UKNOWN_RESIDUES_3[poly_type])
        if modified and res_id in modified:
            name = modified[res_id]
            own = Q.get_leaving_atoms(name)
            leaving = own if len(own) else leaving
        arr = Q.atom_array_from_ccd_code(name, chain_id, res_id, poly_type)
        arrays.append(arr[~np.isin(arr.atom_name, leaving)])
    out = struc.concatenate(arrays)
    out.bonds = struc.connect_via_residue_names(out)
    out.coord[:] = 0.0
    return out


def per_conformer_features(mols):
    pos, used, names, charge = [], [], [], []
    for ref in mols:
        conf, p, u = ref.mol.GetConformer(), [], []
        for atom, keep in zip(ref.mol.GetAtoms(), ref.in_crop_mask, strict=True):
            if keep:
                c = conf.GetAtomPosition(atom.GetIdx())
                p.append((c.x, c.y, c.z))
                u.append(int(atom.GetBoolProp("annot_used_atom_mask")))
                names.append([ord(x) - 32 for x in atom.GetProp("annot_atom_name").ljust(4)])
                charge.append(atom.GetFormalCharge())
        p, u = torch.tensor(p, dtype=torch.float32), torch.tensor(u, dtype=torch.int32)
        pos.append(centre_random_augmentation(p, u) if u.any() else p)
        used.append(u)
    return {"ref_pos": torch.cat(pos), "ref_mask": torch.cat(used),
            "ref_charge": torch.tensor(charge, dtype=torch.float32),
            "ref_atom_name_chars": torch.nn.functional.one_hot(torch.tensor(names), 64).int()}


@pytest.mark.parametrize("case", CASES)
def test_structure_equals_the_per_residue_build(case):
    want, got = per_residue_structure(*CASES[case]), Q.structure_with_ref_mols_from_sequence(*CASES[case]).atom_array
    assert set(want.get_annotation_categories()) == set(got.get_annotation_categories())
    for k in want.get_annotation_categories():
        a, b = want.get_annotation(k), got.get_annotation(k)
        assert a.dtype == b.dtype and np.array_equal(a, b), k
    assert np.array_equal(want.coord, got.coord)
    assert np.array_equal(want.bonds.as_array(), got.bonds.as_array())


@pytest.mark.parametrize("case", CASES)
def test_conformer_features_equal_the_per_conformer_ones(case):
    random.seed(3)
    mols = Q.structure_with_ref_mols_from_sequence(*CASES[case]).processed_reference_mols
    mols[1].mol.GetAtomWithIdx(0).SetBoolProp("annot_used_atom_mask", False)   # a partly used one
    mols[1].type_key = None
    torch.manual_seed(5)
    want, after = per_conformer_features(mols), torch.rand(1)
    torch.manual_seed(5)
    got = F.featurize_reference_conformers_of3(mols, add_ref_space_uid_to_perm=False)
    assert torch.equal(after, torch.rand(1))
    for k, v in want.items():
        assert v.dtype == got[k].dtype and torch.equal(v, got[k]), k


def test_type_tables_are_not_handed_out():
    """A caller edits its structure in place; the next build must not see that."""
    first = Q.structure_with_ref_mols_from_sequence("GAG", MoleculeType.PROTEIN, "A").atom_array
    first.atom_name[:] = "XX"
    first.bonds.add_bond(0, 5, 1)
    again = Q.structure_with_ref_mols_from_sequence("GAG", MoleculeType.PROTEIN, "A").atom_array
    want = per_residue_structure("GAG", MoleculeType.PROTEIN, "A", None)
    assert np.array_equal(again.atom_name, want.atom_name)
    assert np.array_equal(again.bonds.as_array(), want.bonds.as_array())
