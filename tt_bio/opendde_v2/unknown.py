"""OpenDDE v2's rule for unknown polymer residues (protein X, RNA N, DNA DN).

OpenDDE v2's featurizer reduces an unknown residue to its backbone and hides its identity
from the sequence-side inputs: the residue keeps only the backbone atoms (protein N, CA,
C, O; nucleic P..C1'), in that order, on a fixed idealized reference with zero charge and
the backbone atom (CA / C1') as its distogram representative. Its MSA columns become gap
below the query, which itself shows the unknown id; its profile is recounted over those
masked columns; its deletion features become 0; and its template features carry no
identity or geometry. ``sanitize_unknown_residues`` applies the same rule to the dict
``protenix_data.build_complex_features`` returns, before the structural-token features
are derived from it.
"""

from __future__ import annotations

import torch

from tt_bio.protenix_data import MSA_GAP_IDX

UNK_PROTEIN, UNK_RNA, UNK_DNA = 20, 25, 30          # STD_RESIDUES of UNK / N / DN
_MOL_TYPE = {UNK_PROTEIN: 0, UNK_RNA: 1, UNK_DNA: 2}  # MOL_TYPE_IDS protein / rna / dna

_PROTEIN_REF = torch.tensor([[-1.458, 0.000, 0.000], [0.000, 0.000, 0.000],
                             [0.551, 1.424, 0.000], [0.014, 2.501, 0.000]])
_RNA_NAMES = ("P", "OP1", "OP2", "O5'", "C5'", "C4'", "O4'", "C3'", "O3'", "C2'", "O2'", "C1'")
# centred CCD ideal coordinates of components N / DN, in the order of the names
_RNA_REF = torch.tensor([
    [3.474, -0.068, 0.000], [3.591, -0.575, 1.385], [3.916, 1.480, -0.044],
    [1.948, -0.205, -0.494], [0.846, 0.357, 0.220], [-0.456, 0.043, -0.521],
    [-0.708, -1.371, -0.488], [-1.639, 0.735, 0.183], [-2.288, 1.645, -0.708],
    [-2.591, -0.427, 0.558], [-3.954, -0.067, 0.326], [-2.139, -1.543, -0.418]])
_DNA_REF = torch.tensor([
    [3.087, -0.053, -0.045], [3.231, -0.634, 1.309], [3.505, 1.501, -0.009],
    [1.557, -0.187, -0.527], [0.455, 0.317, 0.231], [-0.851, 0.023, -0.510],
    [-1.078, -1.390, -0.553], [-2.036, 0.665, 0.243], [-2.436, 1.885, -0.383],
    [-3.141, -0.418, 0.101], [-2.291, -1.713, 0.146]])

# restype -> (atom names in order, reference coordinates, distogram representative)
BACKBONE = {
    UNK_PROTEIN: (("N", "CA", "C", "O"), _PROTEIN_REF - _PROTEIN_REF.mean(0), "CA"),
    UNK_RNA: (_RNA_NAMES, _RNA_REF, "C1'"),
    UNK_DNA: (tuple(n for n in _RNA_NAMES if n != "O2'"), _DNA_REF, "C1'"),
}


def atom_names(feats: dict) -> list[str]:
    """Decode ``ref_atom_name_chars`` (4 one-hot characters, ord - 32) back to names."""
    codes = feats["ref_atom_name_chars"].reshape(-1, 4, 64).argmax(-1) + 32
    return ["".join(map(chr, row)).strip() for row in codes.tolist()]


def unknown_token_mask(feats: dict) -> torch.Tensor:
    """(n_token,) True on a protein UNK / RNA N / DNA DN residue token. Upstream reads the
    residue name, not the parent type, so a residue tokenized per atom (a modified residue
    without a parent, like the one-atom NH2 cap, or a ligand) never counts: its tokens carry
    one atom each, while an unknown residue is one token over all its atoms."""
    rt = feats["restype"].argmax(-1)
    mt = feats["mol_type"]
    residue_token = torch.bincount(feats["atom_to_token_idx"], minlength=rt.shape[0]) > 1
    mask = torch.zeros_like(rt, dtype=torch.bool)
    for r, m in _MOL_TYPE.items():
        mask |= (rt == r) & (mt == m)
    return mask & residue_token


def sanitize_unknown_residues(feats: dict) -> dict:
    """Apply the unknown-residue rule in place (and return ``feats``); a no-op without one."""
    mask = unknown_token_mask(feats)
    if not mask.any():
        return feats
    rt = feats["restype"].argmax(-1)
    names = atom_names(feats)
    a2t = feats["atom_to_token_idx"]
    n_atom = a2t.shape[0]
    atom_keys = [k for k, v in feats.items() if torch.is_tensor(v) and v.dim() > 0 and v.shape[0] == n_atom
                 and (k.startswith(("ref_", "atom_")) or k == "distogram_rep_atom_mask")]
    order, fixes = [], []
    a = 0
    while a < n_atom:
        t = int(a2t[a])
        b = a
        while b < n_atom and int(a2t[b]) == t:
            b += 1
        if not mask[t]:
            order.extend(range(a, b))
        else:
            spec_names, ref, rep = BACKBONE[int(rt[t])]
            have = {names[i]: i for i in range(a, b)}
            missing = [n for n in spec_names if n not in have]
            if missing:
                raise ValueError(f"unknown residue at token {t} lacks backbone atom(s) {missing}")
            fixes.append((len(order), spec_names, ref, rep))
            order.extend(have[n] for n in spec_names)
        a = b
    idx = torch.tensor(order, dtype=torch.long)
    for k in atom_keys:
        feats[k] = feats[k][idx].clone()
    for start, spec_names, ref, rep in fixes:
        sl = slice(start, start + len(spec_names))
        feats["ref_pos"][sl] = ref.to(feats["ref_pos"].dtype)
        feats["ref_charge"][sl] = 0
        feats["ref_mask"][sl] = 1
        if "distogram_rep_atom_mask" in feats:
            rep_mask = torch.zeros(len(spec_names), dtype=feats["distogram_rep_atom_mask"].dtype)
            rep_mask[spec_names.index(rep)] = 1
            feats["distogram_rep_atom_mask"][sl] = rep_mask
        if int(rt[int(feats["atom_to_token_idx"][start])]) == UNK_PROTEIN:
            feats["atom_to_tokatom_idx"][sl] = torch.arange(4, dtype=feats["atom_to_tokatom_idx"].dtype)
    mask_sequence_features(feats, mask, torch.where(mask, rt, torch.zeros_like(rt)))
    return feats


def mask_sequence_features(feats: dict, mask: torch.Tensor, unknown_id: torch.Tensor) -> None:
    """Hide the identity of the masked tokens from the MSA, profile, deletion and template
    features (upstream sanitize_masked_external_features)."""
    msa = feats["msa"].clone()
    weight = feats["msa_mask"].float() if "msa_mask" in feats else torch.ones(msa.shape)
    msa[:, mask] = MSA_GAP_IDX
    msa[0, mask] = unknown_id[mask].to(msa.dtype)
    feats["msa"] = msa
    one_hot = torch.nn.functional.one_hot(msa[:, mask].long(), MSA_GAP_IDX + 1).float()
    w = weight[:, mask]
    profile = feats["profile"].clone()
    profile[mask] = ((one_hot * w[..., None]).sum(0) / w.sum(0).clamp_min(1.0)[:, None]).to(profile.dtype)
    feats["profile"] = profile
    for k in ("has_deletion", "deletion_value"):
        if k in feats:
            v = feats[k].clone(); v[:, mask] = 0; feats[k] = v
    if "deletion_mean" in feats:
        v = feats["deletion_mean"].clone(); v[mask] = 0; feats["deletion_mean"] = v
    for k in ("template_restype", "template_aatype"):
        if k in feats:
            v = feats[k].clone(); v[:, mask & (unknown_id == UNK_PROTEIN)] = UNK_PROTEIN; feats[k] = v
    for k in ("template_all_atom_mask", "template_all_atom_positions", "template_atom_mask",
              "template_atom_positions"):
        if k in feats:
            v = feats[k].clone(); v[:, mask] = 0; feats[k] = v
    for k in ("template_pseudo_beta_mask", "template_backbone_frame_mask", "template_distogram",
              "template_unit_vector"):
        if k in feats:
            v = feats[k].clone(); v[:, mask, ...] = 0; v[:, :, mask, ...] = 0; feats[k] = v
    if "template_token_mask" in feats:
        v = feats["template_token_mask"].clone(); v[:, mask] = False; feats["template_token_mask"] = v
