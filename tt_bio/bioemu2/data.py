"""All-atom featurization, MSA encoding, and mmCIF/PDB output for BioEmu-2."""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from tt_bio.token_axis import TOKEN_BUCKET

NUM_TOKENS = 33
ATOM_WINDOW_W = 32

# Token vocabulary matching microsoft/bioemu2 (bioemu2/data_interface/const.py)
PROT_1TO3: dict[str, str] = {
    "A": "ALA", "R": "ARG", "N": "ASN", "D": "ASP", "C": "CYS",
    "Q": "GLN", "E": "GLU", "G": "GLY", "H": "HIS", "I": "ILE",
    "L": "LEU", "K": "LYS", "M": "MET", "F": "PHE", "P": "PRO",
    "S": "SER", "T": "THR", "W": "TRP", "Y": "TYR", "V": "VAL",
}
PROT_LETTER_TO_TOKEN: dict[str, int] = {
    "A": 2, "R": 3, "N": 4, "D": 5, "C": 6,
    "Q": 7, "E": 8, "G": 9, "H": 10, "I": 11,
    "L": 12, "K": 13, "M": 14, "F": 15, "P": 16,
    "S": 17, "T": 18, "W": 19, "Y": 20, "V": 21,
    "X": 22,
}
RNA_LETTER_TO_TOKEN: dict[str, int] = {"A": 23, "G": 24, "C": 25, "U": 26, "N": 27}
DNA_LETTER_TO_TOKEN: dict[str, int] = {"A": 28, "G": 29, "C": 30, "T": 31, "N": 32}

METHOD_TYPE_IDS: dict[str, int] = {
    "equilibrium": 4,   # "md"
    "md": 4,
    "structure": 7,     # "non-md"
    "non-md": 7,
    "x-ray diffraction": 0,
    "electron microscopy": 1,
    "solution nmr": 2,
    "other": 3,
    "afdb": 5,
}

# Periodic table symbol lookup for CIF output
_Z_TO_SYM = {
    1: "H", 5: "B", 6: "C", 7: "N", 8: "O", 9: "F", 11: "Na", 12: "Mg",
    14: "Si", 15: "P", 16: "S", 17: "Cl", 19: "K", 20: "Ca", 25: "Mn",
    26: "Fe", 27: "Co", 28: "Ni", 29: "Cu", 30: "Zn", 34: "Se", 35: "Br", 53: "I",
}


@lru_cache(maxsize=1)
def _load_polymer_templates() -> dict[str, dict[str, Any]]:
    path = Path(__file__).resolve().parent / "polymer_templates.json"
    with open(path) as f:
        return json.load(f)


def encode_atom_name(name: str) -> list[int]:
    s = name.ljust(4)[:4]
    return [max(0, min(63, ord(c) - 32)) for c in s]


def decode_atom_name(enc: list[int]) -> str:
    return "".join(chr(int(x) + 32) for x in enc).strip()


def _ceil_mult(n: int, m: int) -> int:
    return ((n + m - 1) // m) * m if n > 0 else m


@dataclass
class BioEmu2SystemFeatures:
    """Featurized molecular system ready for BioMoaReference or BioEmu2Device."""

    feats: dict[str, Tensor]
    num_tokens: int
    num_atoms: int
    padded_tokens: int
    padded_atoms: int
    # Metadata for CIF/PDB output (length = num_atoms)
    atom_names: list[str]
    atom_elements: list[str]
    atom_res_names: list[str]
    atom_res_ids: list[int]
    atom_chain_ids: list[str]
    atom_is_het: list[bool]


def _parse_a3m(a3m_text: str, seq_len: int, max_seqs: int = 512) -> tuple[np.ndarray, np.ndarray]:
    """Parse an A3M string into ``(msa_tokens [S, L], deletion_counts [S, L])``."""
    seqs: list[list[int]] = []
    dels: list[list[float]] = []
    cur: list[str] = []
    for line in a3m_text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if cur:
                _append_a3m_seq("".join(cur), seq_len, seqs, dels)
                if len(seqs) >= max_seqs:
                    break
                cur = []
        else:
            cur.append(line)
    if cur and len(seqs) < max_seqs:
        _append_a3m_seq("".join(cur), seq_len, seqs, dels)
    if not seqs:
        return np.zeros((0, seq_len), dtype=np.int64), np.zeros((0, seq_len), dtype=np.float32)
    return np.asarray(seqs, dtype=np.int64), np.asarray(dels, dtype=np.float32)


def _append_a3m_seq(raw: str, seq_len: int, seqs: list[list[int]], dels: list[list[float]]) -> None:
    toks: list[int] = []
    dl: list[float] = []
    ins = 0
    for ch in raw:
        if ch.islower():
            ins += 1
        elif ch == "-":
            toks.append(1)  # GAP
            dl.append(float(ins))
            ins = 0
        else:
            toks.append(PROT_LETTER_TO_TOKEN.get(ch.upper(), 22))
            dl.append(float(ins))
            ins = 0
    if len(toks) == seq_len:
        seqs.append(toks)
        dels.append(dl)


def _featurize_ligand_smiles(smiles: str, res_name: str = "LIG") -> dict[str, Any]:
    """Build per-atom features for a small-molecule ligand from SMILES via RDKit."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid ligand SMILES: {smiles!r}")
    mol_h = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = 42
    rc = AllChem.EmbedMolecule(mol_h, params)
    if rc == 0:
        try:
            AllChem.UFFOptimizeMolecule(mol_h)
        except Exception:
            pass
    mol = Chem.RemoveAllHs(mol_h)
    conf = mol.GetConformer() if mol.GetNumConformers() > 0 else None

    name_enc: list[list[int]] = []
    elems: list[int] = []
    coords: list[list[float]] = []
    charges: list[float] = []
    atom_names: list[str] = []
    counts: dict[str, int] = {}
    for i, atom in enumerate(mol.GetAtoms()):
        sym = atom.GetSymbol().upper()
        counts[sym] = counts.get(sym, 0) + 1
        aname = f"{sym}{counts[sym]}"[:4]
        atom_names.append(aname)
        name_enc.append(encode_atom_name(aname))
        elems.append(int(atom.GetAtomicNum()))
        charges.append(float(atom.GetFormalCharge()))
        if conf is not None:
            p = conf.GetAtomPosition(i)
            coords.append([float(p.x), float(p.y), float(p.z)])
        else:
            coords.append([0.0, 0.0, 0.0])

    # Center reference conformer
    c_arr = np.asarray(coords, dtype=np.float32)
    if len(c_arr) > 0:
        c_arr = c_arr - c_arr.mean(axis=0, keepdims=True)

    b0, b1 = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        b0.extend([i, j])
        b1.extend([j, i])

    return {
        "name_encoding": name_enc,
        "element": elems,
        "template_coords": c_arr.tolist(),
        "charge": charges,
        "bond_index": [b0, b1],
        "atom_names": atom_names,
        "res_name": res_name,
    }


def featurize_chains(
    chains: list[dict[str, Any]],
    *,
    mode: str = "equilibrium",
    msa_by_chain: dict[str, str] | None = None,
    max_msa_seqs: int = 512,
    pad_tokens_to: int = TOKEN_BUCKET,
) -> BioEmu2SystemFeatures:
    """Featurize protein/RNA/DNA/ligand chains into BioEmu-2 model tensors.

    Pads the token axis to a multiple of ``pad_tokens_to`` (default 32, ``TOKEN_BUCKET``)
    and the atom axis to a multiple of 32 (``ATOM_WINDOW_W``).
    """
    templates = _load_polymer_templates()
    if not chains:
        raise ValueError("chains must be non-empty")
    mode_key = mode.lower()
    if mode_key not in METHOD_TYPE_IDS:
        raise ValueError(f"Unknown BioEmu-2 mode {mode!r}; expected 'equilibrium' or 'structure'.")
    method_id = METHOD_TYPE_IDS[mode_key]

    name_encodings: list[list[int]] = []
    elements: list[int] = []
    template_coords: list[list[float]] = []
    charges: list[float] = []
    atom_to_token: list[int] = []
    atom_res_uid: list[int] = []

    res_types: list[int] = []
    token_center_atom: list[int] = []
    asym_ids: list[int] = []
    entity_ids: list[int] = []
    residue_indices: list[int] = []
    sym_ids: list[int] = []

    token_bond_pairs: list[tuple[int, int]] = []

    atom_names: list[str] = []
    atom_elements: list[str] = []
    atom_res_names: list[str] = []
    atom_res_ids: list[int] = []
    atom_chain_ids: list[str] = []
    atom_is_het: list[bool] = []

    # Track entities for entity_id / sym_id
    entity_key_to_id: dict[tuple[str, str], int] = {}
    entity_sym_count: dict[int, int] = {}
    chain_token_spans: dict[str, tuple[int, int, str]] = {}

    global_res_uid = 0
    for asym_idx, ch in enumerate(chains):
        kind = str(ch.get("type", "protein")).lower()
        cid = str(ch.get("id", chr(ord("A") + asym_idx)))
        seq = str(ch.get("sequence", "") or ch.get("smiles", ""))
        ekey = (kind, seq)
        if ekey not in entity_key_to_id:
            entity_key_to_id[ekey] = len(entity_key_to_id)
        eid = entity_key_to_id[ekey]
        sid = entity_sym_count.get(eid, 0)
        entity_sym_count[eid] = sid + 1

        tok_start = len(res_types)
        if kind == "protein":
            for r_idx, aa in enumerate(seq):
                aa_u = aa.upper()
                res3 = PROT_1TO3.get(aa_u, "UNK_PROT")
                tpl = templates[res3]
                tok_id = len(res_types)
                atom_start = len(elements)
                n_a = len(tpl["element"])
                # Drop OXT for non-C-terminal residues if present (templates already omit OXT)
                ca_local = 0
                for j in range(n_a):
                    aname = decode_atom_name(tpl["name_encoding"][j])
                    if aname == "CA":
                        ca_local = j
                    name_encodings.append(tpl["name_encoding"][j])
                    elements.append(tpl["element"][j])
                    template_coords.append(tpl["template_coords"][j])
                    charges.append(tpl["charge"][j])
                    atom_to_token.append(tok_id)
                    atom_res_uid.append(global_res_uid)
                    atom_names.append(aname)
                    atom_elements.append(_Z_TO_SYM.get(tpl["element"][j], "C"))
                    atom_res_names.append(res3 if res3 != "UNK_PROT" else "UNK")
                    atom_res_ids.append(r_idx + 1)
                    atom_chain_ids.append(cid)
                    atom_is_het.append(False)
                res_types.append(PROT_LETTER_TO_TOKEN.get(aa_u, 22))
                token_center_atom.append(atom_start + ca_local)
                asym_ids.append(asym_idx)
                entity_ids.append(eid)
                residue_indices.append(r_idx)
                sym_ids.append(sid)
                if r_idx > 0:
                    token_bond_pairs.append((tok_id - 1, tok_id))
                global_res_uid += 1
        elif kind in ("rna", "dna"):
            lmap = RNA_LETTER_TO_TOKEN if kind == "rna" else DNA_LETTER_TO_TOKEN
            unk_t = 27 if kind == "rna" else 32
            for r_idx, base in enumerate(seq):
                bu = base.upper()
                tkey = (f"D{bu}" if kind == "dna" else bu)
                if tkey not in templates:
                    tkey = "DN" if kind == "dna" else "N"
                tpl = templates[tkey]
                tok_id = len(res_types)
                atom_start = len(elements)
                c1_local = 0
                for j in range(len(tpl["element"])):
                    aname = decode_atom_name(tpl["name_encoding"][j])
                    if aname == "C1'":
                        c1_local = j
                    name_encodings.append(tpl["name_encoding"][j])
                    elements.append(tpl["element"][j])
                    template_coords.append(tpl["template_coords"][j])
                    charges.append(tpl["charge"][j])
                    atom_to_token.append(tok_id)
                    atom_res_uid.append(global_res_uid)
                    atom_names.append(aname)
                    atom_elements.append(_Z_TO_SYM.get(tpl["element"][j], "C"))
                    atom_res_names.append(tkey)
                    atom_res_ids.append(r_idx + 1)
                    atom_chain_ids.append(cid)
                    atom_is_het.append(False)
                res_types.append(lmap.get(bu, unk_t))
                token_center_atom.append(atom_start + c1_local)
                asym_ids.append(asym_idx)
                entity_ids.append(eid)
                residue_indices.append(r_idx)
                sym_ids.append(sid)
                if r_idx > 0:
                    token_bond_pairs.append((tok_id - 1, tok_id))
                global_res_uid += 1
        elif kind == "ligand":
            lig = _featurize_ligand_smiles(seq, res_name=str(ch.get("name", "LIG"))[:3])
            tok_base = len(res_types)
            for j in range(len(lig["element"])):
                tok_id = len(res_types)
                atom_idx = len(elements)
                name_encodings.append(lig["name_encoding"][j])
                elements.append(lig["element"][j])
                template_coords.append(lig["template_coords"][j])
                charges.append(lig["charge"][j])
                atom_to_token.append(tok_id)
                atom_res_uid.append(global_res_uid)
                atom_names.append(lig["atom_names"][j])
                atom_elements.append(_Z_TO_SYM.get(lig["element"][j], "C"))
                atom_res_names.append(lig["res_name"])
                atom_res_ids.append(1)
                atom_chain_ids.append(cid)
                atom_is_het.append(True)
                res_types.append(22)  # UNK_PROT for non-polymer atoms
                token_center_atom.append(atom_idx)
                asym_ids.append(asym_idx)
                entity_ids.append(eid)
                residue_indices.append(0)
                sym_ids.append(sid)
            for bi, bj in zip(lig["bond_index"][0], lig["bond_index"][1]):
                token_bond_pairs.append((tok_base + bi, tok_base + bj))
            global_res_uid += 1
        else:
            raise ValueError(f"Unsupported chain type {kind!r}")

        chain_token_spans[cid] = (tok_start, len(res_types), kind)

    num_tokens = len(res_types)
    num_atoms = len(elements)
    T_pad = _ceil_mult(num_tokens, pad_tokens_to)
    N_pad = _ceil_mult(num_atoms, ATOM_WINDOW_W)

    # Build MSA features (at least 1 row = query sequence)
    msa_rows: list[np.ndarray] = [np.array(res_types, dtype=np.int64)]
    del_rows: list[np.ndarray] = [np.zeros(num_tokens, dtype=np.float32)]
    if msa_by_chain:
        for cid, a3m in msa_by_chain.items():
            if cid not in chain_token_spans or not a3m:
                continue
            s0, s1, kind = chain_token_spans[cid]
            if kind != "protein":
                continue
            m_arr, d_arr = _parse_a3m(a3m, s1 - s0, max_seqs=max_msa_seqs)
            # Skip row 0 if it duplicates query
            start_r = 1 if len(m_arr) > 0 else 0
            for r in range(start_r, len(m_arr)):
                row_m = np.ones(num_tokens, dtype=np.int64)  # GAP elsewhere
                row_d = np.zeros(num_tokens, dtype=np.float32)
                row_m[s0:s1] = m_arr[r]
                row_d[s0:s1] = d_arr[r]
                msa_rows.append(row_m)
                del_rows.append(row_d)
                if len(msa_rows) >= max_msa_seqs:
                    break

    S_msa = len(msa_rows)
    msa_idx = torch.zeros((1, S_msa, T_pad), dtype=torch.long)
    msa_idx[0, :, :num_tokens] = torch.from_numpy(np.stack(msa_rows, axis=0))
    del_raw = torch.zeros((1, S_msa, T_pad), dtype=torch.float32)
    del_raw[0, :, :num_tokens] = torch.from_numpy(np.stack(del_rows, axis=0))

    msa_oh = torch.nn.functional.one_hot(msa_idx, num_classes=NUM_TOKENS).float()
    msa_mask = torch.zeros((1, S_msa, T_pad), dtype=torch.float32)
    msa_mask[0, :, :num_tokens] = 1.0
    profile = msa_oh.mean(dim=1)  # (1, T_pad, 33)
    profile[:, num_tokens:, :] = 0.0
    has_deletion = (del_raw > 0).float()
    # Match BioEmu-2 upstream msa/features.py: pi/2 * arctan(d / 3)
    deletion_value = (math.pi / 2.0) * torch.atan(del_raw / 3.0)
    deletion_mean = deletion_value.mean(dim=1)
    msa_paired = torch.zeros((1, S_msa, T_pad), dtype=torch.float32)

    # Padded token tensors
    res_type_t = torch.zeros((1, T_pad), dtype=torch.long)
    res_type_t[0, :num_tokens] = torch.tensor(res_types, dtype=torch.long)
    token_pad_mask = torch.zeros((1, T_pad), dtype=torch.bool)
    token_pad_mask[0, :num_tokens] = True
    token_center_t = torch.zeros((1, T_pad), dtype=torch.long)
    token_center_t[0, :num_tokens] = torch.tensor(token_center_atom, dtype=torch.long)
    asym_t = torch.zeros((1, T_pad), dtype=torch.long)
    asym_t[0, :num_tokens] = torch.tensor(asym_ids, dtype=torch.long)
    entity_t = torch.zeros((1, T_pad), dtype=torch.long)
    entity_t[0, :num_tokens] = torch.tensor(entity_ids, dtype=torch.long)
    res_idx_t = torch.full((1, T_pad), -1, dtype=torch.long)
    res_idx_t[0, :num_tokens] = torch.tensor(residue_indices, dtype=torch.long)
    sym_t = torch.zeros((1, T_pad), dtype=torch.long)
    sym_t[0, :num_tokens] = torch.tensor(sym_ids, dtype=torch.long)
    method_t = torch.zeros((1, T_pad), dtype=torch.long)
    method_t[0, :num_tokens] = method_id

    token_bonds = torch.zeros((1, T_pad, T_pad, 1), dtype=torch.float32)
    for ti, tj in token_bond_pairs:
        token_bonds[0, ti, tj, 0] = 1.0
        token_bonds[0, tj, ti, 0] = 1.0

    cc = torch.zeros((1, T_pad, T_pad, 5), dtype=torch.long)
    cc[0, :num_tokens, :num_tokens, 0] = 1  # UNSPECIFIED
    ct = torch.zeros((1, T_pad, T_pad), dtype=torch.float32)

    # Padded atom tensors
    tcoords_t = torch.zeros((1, N_pad, 3), dtype=torch.float32)
    tcoords_t[0, :num_atoms] = torch.tensor(template_coords, dtype=torch.float32)
    charge_t = torch.zeros((1, N_pad), dtype=torch.float32)
    charge_t[0, :num_atoms] = torch.tensor(charges, dtype=torch.float32)
    elem_t = torch.zeros((1, N_pad), dtype=torch.long)
    elem_t[0, :num_atoms] = torch.tensor(elements, dtype=torch.long)
    name_t = torch.zeros((1, N_pad, 4), dtype=torch.long)
    name_t[0, :num_atoms] = torch.tensor(name_encodings, dtype=torch.long)
    uid_t = torch.full((1, N_pad), -1, dtype=torch.long)
    uid_t[0, :num_atoms] = torch.tensor(atom_res_uid, dtype=torch.long)
    a2t_t = torch.zeros((1, N_pad), dtype=torch.long)
    a2t_t[0, :num_atoms] = torch.tensor(atom_to_token, dtype=torch.long)
    atom_pad_mask = torch.zeros((1, N_pad), dtype=torch.bool)
    atom_pad_mask[0, :num_atoms] = True

    feats: dict[str, Tensor] = {
        "res_type": res_type_t,
        "profile": profile,
        "deletion_mean": deletion_mean,
        "pocket_feature": torch.zeros((1, T_pad), dtype=torch.long),
        "template_coords": tcoords_t,
        "charge": charge_t,
        "element": elem_t,
        "name_encoding": name_t,
        "ref_space_uid": uid_t,
        "atom_pad_mask": atom_pad_mask,
        "atom_mask": atom_pad_mask.clone(),
        "token_idx_at_atom": a2t_t,
        "token_pad_mask": token_pad_mask,
        "token_center_atom_index": token_center_t,
        "asym_id": asym_t,
        "entity_id": entity_t,
        "residue_index": res_idx_t,
        "sym_id": sym_t,
        "token_bonds": token_bonds,
        "contact_conditioning": cc,
        "contact_threshold": ct,
        "method_feature": method_t,
        "msa": msa_oh,
        "msa_mask": msa_mask,
        "has_deletion": has_deletion,
        "deletion_value": deletion_value,
        "msa_paired": msa_paired,
        "coords_cond": torch.zeros((1, N_pad, 3), dtype=torch.float32),
        "is_dynamics_conditioned": torch.zeros((1, 1), dtype=torch.bool),
        "dt": torch.zeros((1, 1), dtype=torch.float32),
    }

    return BioEmu2SystemFeatures(
        feats=feats,
        num_tokens=num_tokens,
        num_atoms=num_atoms,
        padded_tokens=T_pad,
        padded_atoms=N_pad,
        atom_names=atom_names,
        atom_elements=atom_elements,
        atom_res_names=atom_res_names,
        atom_res_ids=atom_res_ids,
        atom_chain_ids=atom_chain_ids,
        atom_is_het=atom_is_het,
    )


def write_cif(coords: Tensor | np.ndarray, sys_feats: BioEmu2SystemFeatures, path: Path) -> None:
    """Write a single all-atom sample (or multi-model ensemble if 3D) as mmCIF."""
    arr = coords.detach().cpu().numpy() if isinstance(coords, Tensor) else np.asarray(coords)
    if arr.ndim == 2:
        arr = arr[None, :, :]
    n_models = arr.shape[0]
    n_atoms = sys_feats.num_atoms

    lines = [
        "data_bioemu2",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.auth_atom_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    serial = 1
    for m_idx in range(n_models):
        c = arr[m_idx]
        for i in range(n_atoms):
            grp = "HETATM" if sys_feats.atom_is_het[i] else "ATOM"
            aname = sys_feats.atom_names[i]
            aname_q = f'"{aname}"' if "'" in aname else aname
            rname = sys_feats.atom_res_names[i]
            cid = sys_feats.atom_chain_ids[i]
            rid = sys_feats.atom_res_ids[i]
            elem = sys_feats.atom_elements[i]
            x, y, z = float(c[i, 0]), float(c[i, 1]), float(c[i, 2])
            lines.append(
                f"{grp} {serial} {elem} {aname_q} . {rname} {cid} 1 {rid} ? "
                f"{x:.3f} {y:.3f} {z:.3f} 1.00 0.00 {rid} {rname} {cid} {aname_q} {m_idx + 1}"
            )
            serial += 1
    lines.append("#")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
