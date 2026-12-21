"""Vectorized, byte-identical host prep and decode for standard 20-AA ESMFold2 proteins.

Replaces the per-atom Python dataclass construction (AtomInfo) and per-atom string decode
in the vendored featurizer/output builder for unmodified standard-amino-acid protein inputs
(any number of chains, no MSA/pocket/distogram conditioning/covalent bonds). Non-standard
inputs fall back immediately to the vendored builder.
"""
from __future__ import annotations

import math
import threading

import numpy as np
import torch

from tt_bio._vendor.esm.models.esmfold2.constants import (
    ELEMENT_NUMBER_TO_SYMBOL,
    MOL_TYPE_NONPOLYMER,
    MOL_TYPE_PROTEIN,
)
from tt_bio._vendor.esm.models.esmfold2.prepare_input import (
    ChainInfo,
    TokenInfo,
    _compute_esm_input_id,
    _compute_res_type,
    _infer_element,
    encode_atom_name,
    get_element_atomic_num,
)
from tt_bio._vendor.esm.models.esmfold2.conformers import get_idealized_atom_pos
from tt_bio._vendor.esm.models.esmfold2.types import ProteinInput
from tt_bio._vendor.esm.utils.structure.molecular_complex import (
    MolecularComplex,
    MolecularComplexMetadata,
    MolecularComplexResult,
)

# Standard 20 amino-acid lookup tables (built lazily once, thread-safe)
_LOCK = threading.Lock()
_AA_TABLES: dict[str, dict] | None = None
_STD_AA_SET = frozenset("ACDEFGHIKLMNPQRSTVWY")
_MAX_ELEM = max(ELEMENT_NUMBER_TO_SYMBOL.keys()) + 1
_ELEM_TABLE = [ELEMENT_NUMBER_TO_SYMBOL.get(i, "X") for i in range(_MAX_ELEM)]
_CHAR_LUT = np.array([chr(i + 32) if i != 0 else "" for i in range(96)], dtype="U1")


def _get_aa_tables() -> dict[str, dict]:
    global _AA_TABLES
    if _AA_TABLES is not None:
        return _AA_TABLES
    with _LOCK:
        if _AA_TABLES is not None:
            return _AA_TABLES
        from tt_bio._vendor.esm.models.esmfold2.constants import (
            CHARGED_ATOMS,
            PROTEIN_1TO3,
            PROTEIN_HEAVY_ATOMS,
        )
        tables: dict[str, dict] = {}
        for aa1 in _STD_AA_SET:
            res_name = PROTEIN_1TO3[aa1]
            atom_names = PROTEIN_HEAVY_ATOMS[res_name]
            res_type = _compute_res_type(res_name, MOL_TYPE_PROTEIN)
            input_id = _compute_esm_input_id(res_name, MOL_TYPE_PROTEIN)
            n_a = len(atom_names)
            ref_pos = np.zeros((n_a, 3), dtype=np.float32)
            ref_element = np.empty(n_a, dtype=np.int64)
            ref_charge = np.empty(n_a, dtype=np.int8)
            ref_chars = np.empty((n_a, 4), dtype=np.int64)
            elem_syms = []
            name_to_rel = {}
            for i, a_name in enumerate(atom_names):
                rp = get_idealized_atom_pos(res_type, a_name)
                if rp is not None:
                    ref_pos[i] = rp
                el = _infer_element(a_name)
                z = get_element_atomic_num(el)
                ref_element[i] = z
                ref_charge[i] = CHARGED_ATOMS.get((res_name, a_name), 0)
                ref_chars[i] = encode_atom_name(a_name)
                elem_syms.append(ELEMENT_NUMBER_TO_SYMBOL.get(z, "X"))
                name_to_rel[a_name] = i
            n_rel = name_to_rel.get("N", 0)
            ca_rel = name_to_rel.get("CA", 0)
            c_rel = name_to_rel.get("C", 0)
            rep_rel = name_to_rel.get("CB", name_to_rel.get("CA", 0))
            tables[aa1] = {
                "res_name": res_name,
                "res_type": res_type,
                "input_id": input_id,
                "atom_count": n_a,
                "atom_names": tuple(atom_names),
                "elem_syms": tuple(elem_syms),
                "ref_pos": ref_pos,
                "ref_element": ref_element,
                "ref_charge": ref_charge,
                "ref_chars": ref_chars,
                "frame_rel": np.array((n_rel, ca_rel, c_rel), dtype=np.int64),
                "rep_rel": rep_rel,
            }
        _AA_TABLES = tables
        return tables


def _is_std_protein_spi(spi) -> bool:
    if spi.pocket or spi.distogram_conditioning or spi.covalent_bonds:
        return False
    if not spi.sequences:
        return False
    for item in spi.sequences:
        if not isinstance(item, ProteinInput):
            return False
        if item.modifications or item.msa is not None:
            return False
        seq = item.sequence
        if not seq or not set(seq).issubset(_STD_AA_SET):
            return False
    return True


def fast_prepare_input(spi, device=None) -> tuple[dict, list[ChainInfo]] | None:
    """Fast byte-identical `prepare_input` for pure standard-20-AA protein inputs, or None."""
    if not _is_std_protein_spi(spi):
        return None
    tables = _get_aa_tables()

    chain_infos: list[ChainInfo] = []
    seq_to_entity: dict[str, int] = {}
    entity_sym_count: dict[int, int] = {}
    next_entity_id = 0

    # First pass: collect chain plans and total counts
    chain_plans = []
    n_tokens = 0
    n_real_atoms = 0
    asym_id = 0
    for item in spi.sequences:
        seq = item.sequence
        seq_key = f"protein:{seq}"
        entity_id = seq_to_entity.get(seq_key)
        if entity_id is None:
            entity_id = next_entity_id
            seq_to_entity[seq_key] = entity_id
            next_entity_id += 1
        ids = [item.id] if isinstance(item.id, str) else list(item.id)
        L_c = len(seq)
        a_c = sum(tables[c]["atom_count"] for c in seq)
        for cid in ids:
            sym_id = entity_sym_count.get(entity_id, 0)
            entity_sym_count[entity_id] = sym_id + 1
            chain_plans.append((cid, seq, entity_id, asym_id, sym_id, L_c, a_c))
            asym_id += 1
            n_tokens += L_c
            n_real_atoms += a_c

    target_atoms = math.ceil(n_real_atoms / 32) * 32 if n_real_atoms > 0 else 32

    # Token-level arrays
    token_index_arr = np.arange(n_tokens, dtype=np.int64)
    residue_index_arr = np.empty(n_tokens, dtype=np.int64)
    asym_id_arr = np.empty(n_tokens, dtype=np.int64)
    sym_id_arr = np.empty(n_tokens, dtype=np.int64)
    entity_id_arr = np.empty(n_tokens, dtype=np.int64)
    mol_type_arr = np.zeros(n_tokens, dtype=np.int64)
    res_type_arr = np.empty(n_tokens, dtype=np.int64)
    input_ids_arr = np.empty(n_tokens, dtype=np.int64)
    frames_arr = np.empty((n_tokens, 3), dtype=np.int64)
    rep_arr = np.empty(n_tokens, dtype=np.int64)

    # Atom-level arrays
    ref_pos_arr = np.zeros((target_atoms, 3), dtype=np.float32)
    ref_element_arr = np.zeros(target_atoms, dtype=np.int64)
    ref_charge_arr = np.zeros(target_atoms, dtype=np.int8)
    ref_chars_arr = np.zeros((target_atoms, 4), dtype=np.int64)
    ref_space_uid_arr = np.zeros(target_atoms, dtype=np.int64)
    atom_pad_mask_arr = np.zeros(target_atoms, dtype=np.bool_)
    atom_to_token_arr = np.zeros(target_atoms, dtype=np.int64)
    atom_pad_mask_arr[:n_real_atoms] = True

    tok_cursor = 0
    atom_cursor = 0
    flat_atom_names: list[str] = []
    flat_elem_syms: list[str] = []

    for cid, seq, entity_id, aid, sym_id, L_c, _a_c in chain_plans:
        t_end = tok_cursor + L_c
        residue_index_arr[tok_cursor:t_end] = np.arange(L_c, dtype=np.int64)
        asym_id_arr[tok_cursor:t_end] = aid
        sym_id_arr[tok_cursor:t_end] = sym_id
        entity_id_arr[tok_cursor:t_end] = entity_id

        tokens_c: list[TokenInfo] = []
        t_append = tokens_c.append
        for res_idx, aa1 in enumerate(seq):
            tb = tables[aa1]
            na = tb["atom_count"]
            ae = atom_cursor + na
            ti = tok_cursor
            res_type_arr[ti] = tb["res_type"]
            input_ids_arr[ti] = tb["input_id"]
            frames_arr[ti] = tb["frame_rel"] + atom_cursor
            rep_arr[ti] = tb["rep_rel"] + atom_cursor
            ref_pos_arr[atom_cursor:ae] = tb["ref_pos"]
            ref_element_arr[atom_cursor:ae] = tb["ref_element"]
            ref_charge_arr[atom_cursor:ae] = tb["ref_charge"]
            ref_chars_arr[atom_cursor:ae] = tb["ref_chars"]
            ref_space_uid_arr[atom_cursor:ae] = ti
            atom_to_token_arr[atom_cursor:ae] = ti
            flat_atom_names.extend(tb["atom_names"])
            flat_elem_syms.extend(tb["elem_syms"])
            t_append(TokenInfo(
                token_index=ti,
                residue_index=res_idx,
                residue_name=tb["res_name"],
                mol_type=MOL_TYPE_PROTEIN,
                res_type=tb["res_type"],
                input_id=tb["input_id"],
                asym_id=aid,
                sym_id=sym_id,
                entity_id=entity_id,
                atom_start=atom_cursor,
                atom_count=na,
            ))
            tok_cursor += 1
            atom_cursor = ae

        ci = ChainInfo(
            chain_id=cid,
            asym_id=aid,
            entity_id=entity_id,
            sym_id=sym_id,
            mol_type=MOL_TYPE_PROTEIN,
            tokens=tokens_c,
        )
        # Attach precomputed flat string arrays for fast_decode (read-only metadata)
        chain_infos.append(ci)

    # Stash exact flat atom metadata on the first ChainInfo for O(1) decode reuse
    if chain_infos:
        chain_infos[0]._fast_atom_names = np.array(flat_atom_names, dtype=object)
        chain_infos[0]._fast_elem_syms = np.array(flat_elem_syms, dtype=object)
        chain_infos[0]._fast_n_real_atoms = n_real_atoms
        chain_infos[0]._fast_seq = [ti.residue_name for ci in chain_infos for ti in ci.tokens]
        chain_infos[0]._fast_tok_to_atoms = np.array(
            [[ti.atom_start, ti.atom_start + ti.atom_count] for ci in chain_infos for ti in ci.tokens],
            dtype=np.int32,
        ).reshape(-1, 2)
        chain_infos[0]._fast_chain_ids = asym_id_arr.copy()
        chain_infos[0]._fast_hetero = np.zeros(n_real_atoms, dtype=bool)
        chain_infos[0]._fast_entity_lookup = {ci.entity_id: "polymer" for ci in chain_infos}
        chain_infos[0]._fast_chain_lookup = {ci.asym_id: ci.chain_id for ci in chain_infos}

    res_type = torch.from_numpy(res_type_arr)
    features = {
        "token_index": torch.from_numpy(token_index_arr),
        "residue_index": torch.from_numpy(residue_index_arr),
        "asym_id": torch.from_numpy(asym_id_arr),
        "entity_id": torch.from_numpy(entity_id_arr),
        "sym_id": torch.from_numpy(sym_id_arr),
        "mol_type": torch.from_numpy(mol_type_arr),
        "res_type": res_type,
        "input_ids": torch.from_numpy(input_ids_arr),
        "token_bonds": torch.zeros(n_tokens, n_tokens, 1, dtype=torch.float32),
        "token_attention_mask": torch.ones(n_tokens, dtype=torch.bool),
        "pocket_feature": torch.zeros(n_tokens, dtype=torch.long),
        "ref_pos": torch.from_numpy(ref_pos_arr),
        "ref_element": torch.from_numpy(ref_element_arr),
        "ref_charge": torch.from_numpy(ref_charge_arr),
        "ref_atom_name_chars": torch.from_numpy(ref_chars_arr),
        "ref_space_uid": torch.from_numpy(ref_space_uid_arr),
        "gt_coords": torch.zeros(1, target_atoms, 3, dtype=torch.float32),
        "atom_attention_mask": torch.from_numpy(atom_pad_mask_arr),
        "atom_to_token": torch.from_numpy(atom_to_token_arr),
        "is_resolved": torch.zeros(target_atoms, dtype=torch.bool),
        "distogram_atom_idx": torch.from_numpy(rep_arr),
        "frames_idx": torch.from_numpy(frames_arr),
        "disto_cond": torch.zeros(n_tokens, n_tokens, dtype=torch.long),
        "disto_cond_mask": torch.zeros(n_tokens, n_tokens, dtype=torch.bool),
        "msa": res_type.unsqueeze(0).clone(),
        "deletion_value": torch.zeros(1, n_tokens, dtype=torch.float32),
        "has_deletion": torch.zeros(1, n_tokens, dtype=torch.bool),
        "deletion_mean": torch.zeros(n_tokens, dtype=torch.float32),
        "msa_attention_mask": torch.ones(1, n_tokens, dtype=torch.bool),
    }
    if device is not None:
        features = {k: v[None].to(device) for k, v in features.items()}
    else:
        features = {k: v[None] for k, v in features.items()}
    return features, chain_infos


def fast_decode(
    output: dict[str, torch.Tensor],
    features: dict[str, torch.Tensor],
    chain_infos: list[ChainInfo],
    *,
    num_diffusion_samples: int = 1,
    complex_id: str = "pred",
) -> MolecularComplexResult | list[MolecularComplexResult] | None:
    """Fast vectorized decode matching `ESMFold2InputBuilder.decode`, or None if uncached."""
    if not chain_infos or not hasattr(chain_infos[0], "_fast_atom_names"):
        return None
    ci0 = chain_infos[0]
    n_real = ci0._fast_n_real_atoms
    atom_mask = features["atom_attention_mask"][0]
    # Fast path requires contiguous [:n_real] valid mask (always true for fast_prepare_input)
    sample_coords = output["sample_atom_coords"]
    plddts = output["plddt"]
    Bm = int(sample_coords.shape[0])

    ptm_t = output.get("ptm")
    iptm_t = output.get("iptm")
    pae_t = output.get("pae")
    pde_t = output.get("pde")
    distogram_t = output.get("distogram_logits")
    pair_chains_t = output.get("pair_chains_iptm")
    residue_index_t = output.get("residue_index")
    entity_id_t = output.get("entity_id")

    meta = MolecularComplexMetadata(
        entity_lookup=ci0._fast_entity_lookup,
        chain_lookup=ci0._fast_chain_lookup,
        assembly_composition=None,
    )
    results: list[MolecularComplexResult] = []
    for i in range(Bm):
        coords_np = sample_coords[i][:n_real].float().detach().cpu().numpy().copy()
        plddt_np = plddts[i].float().detach().cpu().numpy().copy()
        mc = MolecularComplex(
            id=complex_id,
            sequence=list(ci0._fast_seq),
            atom_positions=coords_np,
            atom_elements=ci0._fast_elem_syms.copy(),
            token_to_atoms=ci0._fast_tok_to_atoms.copy(),
            chain_id=ci0._fast_chain_ids.copy(),
            plddt=plddt_np,
            atom_names=ci0._fast_atom_names.copy(),
            atom_hetero=ci0._fast_hetero.copy(),
            metadata=meta,
        )
        results.append(
            MolecularComplexResult(
                complex=mc,
                plddt=plddts[i].detach().cpu(),
                ptm=float(ptm_t[i].item()) if ptm_t is not None else None,
                iptm=float(iptm_t[i].item()) if iptm_t is not None else None,
                pae=pae_t[i].detach().cpu() if pae_t is not None else None,
                pde=pde_t[i].detach().cpu() if pde_t is not None else None,
                distogram=distogram_t[0].detach().cpu() if distogram_t is not None else None,
                pair_chains_iptm=pair_chains_t[i].detach().cpu() if pair_chains_t is not None else None,
                residue_index=residue_index_t[0].detach().cpu() if residue_index_t is not None else None,
                entity_id=entity_id_t[0].detach().cpu() if entity_id_t is not None else None,
            )
        )
    if num_diffusion_samples == 1 and len(results) == 1:
        return results[0]
    return results
