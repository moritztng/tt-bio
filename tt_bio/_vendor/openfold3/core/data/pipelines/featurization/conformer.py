# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Conformer featurization pipeline."""

import logging

import numpy as np
import torch
import torch.nn.functional as F

from tt_bio._vendor.openfold3.core.data.pipelines.sample_processing.conformer import (
    ProcessedReferenceMolecule,
)
from tt_bio._vendor.openfold3.core.data.primitives.quality_control.logging_utils import (
    log_runtime_memory,
)
from tt_bio._vendor.openfold3.core.data.primitives.structure.component import PERIODIC_TABLE
from tt_bio._vendor.openfold3.core.utils.rigid_utils import quat_to_rot

logger = logging.getLogger(__name__)


_TYPE_COLUMNS: dict = {}  # ProcessedReferenceMolecule.type_key -> its _atom_columns


def _atom_columns(processed_mol: ProcessedReferenceMolecule):
    """Per-atom (element index, charge, name characters, used mask) of a reference mol.

    Reading them costs several RDKit calls per atom; a polymer residue's depend on its type
    alone (``type_key``), so they are read once per type.
    """
    columns = _TYPE_COLUMNS.get(processed_mol.type_key)
    if columns is not None:
        return columns
    element, charge, chars, used = [], [], [], []
    for atom in processed_mol.mol.GetAtoms():
        # Atom elements (0-indexed); unknown atom type goes to the last bin (118)
        symbol = atom.GetSymbol()
        element.append(118 if symbol == "R" else PERIODIC_TABLE.GetAtomicNumber(symbol) - 1)
        # TODO: check whether pdbeccdutils sets this correctly for charged amino
        # acids
        charge.append(atom.GetFormalCharge())
        chars.append([ord(c) - 32 for c in atom.GetProp("annot_atom_name").ljust(4)])
        used.append(atom.GetBoolProp("annot_used_atom_mask"))
    columns = (np.array(element, np.int64), np.array(charge, np.float32),
               np.array(chars, np.int64), np.array(used, np.int32))
    if processed_mol.type_key is not None:
        _TYPE_COLUMNS[processed_mol.type_key] = columns
    return columns


def _augment_each(
    pos: list[np.ndarray], mask: list[np.ndarray]
) -> tuple[torch.Tensor, torch.Tensor]:
    """``centre_random_augmentation`` of every conformer, concatenated over atoms.

    Bit-equal to calling it per conformer: the draws stay one call each, in conformer order
    (torch's small draws are not a prefix of one large draw), and the arithmetic is batched
    over the conformers of equal atom count, which leaves each one's reductions as they were.
    A conformer without a used atom (all NaN) is passed through and draws nothing.
    """
    sizes = np.array([len(m) for m in mask])
    starts = np.cumsum(sizes) - sizes
    move = np.array([bool(m.any()) for m in mask])
    x = torch.from_numpy(np.concatenate(pos))
    m = torch.from_numpy(np.concatenate(mask))
    draws = [(torch.randn(4), torch.randn(3)) for _ in range(int(move.sum()))]
    if not draws:
        return x, m
    quat, trans = (torch.stack(d) for d in zip(*draws))
    rots = quat_to_rot(quat / torch.linalg.norm(quat, dim=-1, keepdim=True))
    draw_of = np.cumsum(move) - 1
    for n in np.unique(sizes[move]):
        which = np.flatnonzero(move & (sizes == n))
        rows = torch.from_numpy(starts[which][:, None] + np.arange(n))
        k = torch.from_numpy(draw_of[which])
        xl, atom_mask = x[rows], m[rows][..., None]
        mean = torch.sum(xl * atom_mask, dim=-2, keepdim=True) / torch.sum(
            atom_mask, dim=-2, keepdim=True)
        x[rows] = ((xl - mean) @ rots[k].transpose(-1, -2) + trans[k][:, None, :]) * atom_mask
    return x, m


@log_runtime_memory(runtime_dict_key="runtime-ref-conf-feat")
def featurize_reference_conformers_of3(
    processed_ref_mol_list: list[ProcessedReferenceMolecule],
    add_ref_space_uid_to_perm: bool = True,
) -> dict[str, torch.Tensor | dict[str, torch.Tensor]]:
    """AF3 pipeline for creating reference conformer features.

    This function creates all conformer features as outlined in Table 5 of the
    AlphaFold3 SI under the "ref_" prefix.

    NOTE: We implement the "ref_space_uid" feature slightly differently by simply making
    it a unique identifier for each conformer instance, which we believe is the purpose
    of this feature, but making no explicit attempt to base this on (chain_id,
    residue_id) pairs. The output between those strategies should be equivalent except
    for cases like the monomers of glycans, which may have different residue IDs if not
    accounted for, but will still get one reference conformer for the entire linked
    glycan and a single corresponding ref_space_uid in our implementation.

    Args:
        processed_ref_mol_list (list[ProcessedReferenceMolecule]):
            List of RDKit Mol objects corresponding to each reference conformer
            instance.
        add_ref_space_uid_to_perm (bool):
            Whether to add the ref_space_uid_to_perm mapping to the features. This is
            only required in training.

    Returns:
        dict[str, torch.Tensor]:
            Dictionary of reference conformer features:
                - ref_pos:
                    Reference atomic positions (torch.float32)
                - ref_mask:
                    Mask for used atoms (torch.int32)
                - ref_element:
                    One-hot encoded atomic numbers (torch.int32)
                - ref_charge:
                    Atomic charges (torch.float32)
                - ref_atom_name_chars:
                    One-hot encoded atom names (torch.int32)
                - ref_space_uid:
                    Unique identifier for each conformer instance (torch.int32)
                - ref_space_uid_to_perm:
                    Mapping of each unique conformer instance to its symmetry-equivalent
                    permutations, dict of tensors (torch.int32)
    """
    ref_pos = []
    ref_mask = []
    ref_element = []
    ref_charge = []
    ref_atom_name_chars = []
    ref_space_uid = []  # deviation from SI! see docstring

    if add_ref_space_uid_to_perm:
        ref_space_uid_to_perm = {}

    for mol_idx, processed_mol in enumerate(processed_ref_mol_list):
        permutations = processed_mol.permutations

        # Featurize the parts of the molecule that ended up in the selected crop
        crop = np.asarray(processed_mol.in_crop_mask) != 0
        element, charge, chars, used = _atom_columns(processed_mol)
        ref_element.append(element[crop])
        ref_charge.append(charge[crop])
        ref_atom_name_chars.append(chars[crop])
        # ID for each unique conformer instance
        ref_space_uid.append(np.full(int(crop.sum()), mol_idx, np.int32))

        # Coordinates, before each conformer's joint random translation & rotation
        positions = processed_mol.mol.GetConformer().GetPositions()
        ref_pos.append(positions[crop].astype(np.float32))
        ref_mask.append(used[crop])

        # Append mapping of each unique conformer instance to its permutations
        if add_ref_space_uid_to_perm:
            ref_space_uid_to_perm[mol_idx] = torch.tensor(
                permutations, dtype=torch.int32
            )

    ref_pos, ref_mask = _augment_each(ref_pos, ref_mask)

    # DISCREPANCY TO SI: We set the maximum atomic number to 118, not 128, which is the
    # largest known atomic number, and add an additional bin for unknown elements
    ref_element = F.one_hot(torch.from_numpy(np.concatenate(ref_element)), 119).to(torch.int32)

    ref_charge = torch.from_numpy(np.concatenate(ref_charge))
    ref_atom_name_chars = F.one_hot(torch.from_numpy(np.concatenate(ref_atom_name_chars)), 64).to(
        torch.int32
    )
    ref_space_uid = torch.from_numpy(np.concatenate(ref_space_uid))

    output_features = {
        "ref_pos": ref_pos,
        "ref_mask": ref_mask,
        "ref_element": ref_element,
        "ref_charge": ref_charge,
        "ref_atom_name_chars": ref_atom_name_chars,
        "ref_space_uid": ref_space_uid,
    }

    if add_ref_space_uid_to_perm:
        output_features["ref_space_uid_to_perm"] = ref_space_uid_to_perm

    return output_features
