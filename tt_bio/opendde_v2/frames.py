"""The frame and representative-atom keys the model's structural branch and confidence head read.

Upstream (featurizer.get_token_frame, AF3 SI 4.3.2) gives each token a frame: a standard multi-atom polymer
token uses its residue's N/CA/C (protein) or C1'/C3'/C4' (nucleic); any other token takes its centre atom as b
and the two nearest reference-conformer atoms of its ref_space_uid as a and c, invalid when one is masked or the
three are within 25 degrees of colinear. Structural sidechain/base tokens inherit their backbone twin's frame.
The PAE / distogram representative of a token is its centre atom: residue level CA / C1' / the atom; structural
level by the tokenizer's preference lists. ``frame_features`` builds all of them from a tt-bio feature dict
that already carries the structural-token features.
"""
from __future__ import annotations

import numpy as np
import torch

from .unknown import atom_names

_PURINE = {21, 22, 26, 27}       # A G DA DG restype ids
_PYRIMIDINE = {23, 24, 28, 29}   # C U DC DT
_BB_PREF = {1: ("CA", "N", "C"), 2: ("CB",), 3: ("C4'", "C4*", "C1'", "C1*"), 5: ("C4'", "C4*", "C1'", "C1*")}
_BASE_PREF = {"pur": ("N9", "C4", "C8", "N7", "C5"), "pyr": ("N1", "C2", "C6", "C5", "C4"),
              "other": ("C1'", "C1*", "N9", "N1")}
_FRAME = {0: ("N", "CA", "C"), 1: ("C1'", "C3'", "C4'"), 2: ("C1'", "C3'", "C4'")}


def _choose(idx, names, pref):
    for p in pref:
        for a in idx:
            if names[a] == p:
                return a
    return idx[0]


def _groups(owner, n):
    out = [[] for _ in range(n)]
    for a, t in enumerate(owner):
        out[t].append(a)
    return out


def _lig_frame(b, uid, pos, mask):
    same = np.where(uid == uid[b])[0]
    if len(same) < 3:
        return 0, [-1, b, -1]
    d = np.linalg.norm(pos[same] - pos[b], axis=-1)
    order = np.argsort(d, kind="stable")
    order = [o for o in order if same[o] != b][:2]
    a, c = int(same[order[0]]), int(same[order[1]])
    fr = [a, b, c]
    if not all(mask[i] for i in fr):
        return 0, fr
    v1, v2 = pos[b] - pos[a], pos[c] - pos[b]
    if np.isclose(np.linalg.norm(v1), 0) or np.isclose(np.linalg.norm(v2), 0):
        return 0, fr
    ba, bc = pos[a] - pos[b], pos[c] - pos[b]
    th = np.degrees(np.arccos(np.clip(ba @ bc / (np.linalg.norm(ba) * np.linalg.norm(bc)), -1.0, 1.0)))
    return (0 if th <= 25 or th >= 155 else 1), fr


def _frame(idx, centre, std, mt, names, uid, pos, mask):
    if std and len(idx) > 1:
        want = _FRAME.get(mt, ())
        have = {names[a]: a for a in idx}
        if not want or any(n not in have for n in want):
            return 0, [-1, -1, -1]
        return 1, [have[n] for n in want]
    return _lig_frame(centre, uid, pos, mask)


def frame_features(feats: dict) -> dict:
    names = atom_names(feats)
    a2t = feats["atom_to_token_idx"].long().tolist()
    n_tok = int(feats["restype"].shape[0])
    n_atom = len(a2t)
    mt = feats["mol_type"].long().tolist()
    rt = feats["restype"].argmax(-1).tolist()
    key = (feats["asym_id"] * (1 << 20) + feats["residue_index"]).tolist()
    whole = {k: key.count(k) == 1 for k in set(key)}
    std = [mt[t] != 3 and whole[key[t]] for t in range(n_tok)]
    pos = feats["ref_pos"].double().numpy()
    mask = feats["ref_mask"].bool().numpy()
    uid = feats["ref_space_uid"].numpy()

    res_atoms = _groups(a2t, n_tok)
    centre = [(_choose(idx, names, ("CA",) if mt[t] == 0 else ("C1'",)) if std[t] and len(idx) > 1 else idx[0])
              for t, idx in enumerate(res_atoms)]
    hf, fi = zip(*[_frame(idx, centre[t], std[t], mt[t], names, uid, pos, mask) for t, idx in enumerate(res_atoms)])
    rep = torch.zeros(n_atom, dtype=torch.long)
    rep[centre] = 1

    s2t = feats["atom_to_structural_token_idx"].long().tolist()
    parent = feats["parent_residue_idx"].long().tolist()
    role = feats["subtoken_role_id"].long().tolist()
    s_atoms = _groups(s2t, len(parent))
    s_centre = []
    for s, idx in enumerate(s_atoms):
        r, p = role[s], parent[s]
        if r in _BB_PREF:
            s_centre.append(_choose(idx, names, _BB_PREF[r]))
        elif r in (4, 6):
            kind = "pur" if rt[p] in _PURINE else "pyr" if rt[p] in _PYRIMIDINE else "other"
            s_centre.append(_choose(idx, names, _BASE_PREF[kind]))
        else:                                    # whole residue / atom token keeps the residue's centre
            s_centre.append(centre[p] if centre[p] in idx else idx[0])
    s_hf, s_fi = [], []
    for s, idx in enumerate(s_atoms):
        h, f = _frame(idx, s_centre[s], std[parent[s]], mt[parent[s]], names, uid, pos, mask)
        s_hf.append(h); s_fi.append(f)
    bb = {parent[s]: (s_hf[s], s_fi[s]) for s in range(len(parent)) if role[s] in (1, 3, 5)}
    for s in range(len(parent)):
        if role[s] in (2, 4, 6):
            s_hf[s], s_fi[s] = bb.get(parent[s], (0, [-1, -1, -1]))
    s_rep = torch.zeros(n_atom, dtype=torch.long)
    s_rep[s_centre] = 1
    atom_mt = torch.tensor([mt[t] for t in a2t], dtype=torch.long)
    return {
        "has_frame": torch.tensor(hf, dtype=torch.long),
        "frame_atom_index": torch.tensor(fi, dtype=torch.long),
        "pae_rep_atom_mask": rep, "plddt_m_rep_atom_mask": rep.clone(),
        "structural_has_frame": torch.tensor(s_hf, dtype=torch.long),
        "structural_frame_atom_index": torch.tensor(s_fi, dtype=torch.long),
        "structural_distogram_rep_atom_mask": s_rep, "structural_pae_rep_atom_mask": s_rep.clone(),
        "is_protein": (atom_mt == 0).long(), "is_rna": (atom_mt == 1).long(),
        "is_dna": (atom_mt == 2).long(), "is_ligand": (atom_mt == 3).long(),
    }
