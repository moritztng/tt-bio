"""Protenix / Mol-1 confidence outputs in upstream's exact form.

A port of ``mol/model/sample_confidence.py`` and ``mol/runner/dumper.py`` (Mol-1 @ e6e64866, both unchanged from
Protenix @ bd54a05): the summary-confidence and full-data dicts computed from the confidence head's logits, the
ranking, and the file layout

    <out_dir>/<job>/seed_<s>/predictions/<job>_sample_<k>.cif
                                         <job>_summary_confidence_sample_<k>.json
                                         <job>_full_data_sample_<k>.json      (need_atom_confidence)

where k is the sample's rank by ``ranking_score`` within the seed, 0 = best.

This is upstream's contract, not the family rule in ``tt_bio.ranking``: ``ranking_score`` is AF3's
0.8 ipTM + 0.2 pTM + 0.5 disorder - 100 has_clash for every target, including monomers, and every ``chain_pair_*``
diagonal is 0.0. A run given upstream JSON input reports this, so its files read the same as upstream's.
"""
from __future__ import annotations

import functools
import json
import shutil
from pathlib import Path

import numpy as np
import torch

# mol/config/base.py: loss.{plddt,pde,pae,distogram}, metrics.clash
PLDDT_BINS = (0.0, 1.0, 50)
PDE_BINS = PAE_BINS = (0.0, 32.0, 64)
DISTOGRAM_BINS = (2.3125, 21.6875, 64)
AF3_CLASH_THRESHOLD = 1.1


def bin_centers(min_bin, max_bin, no_bins):
    w = (max_bin - min_bin) / no_bins
    return torch.linspace(min_bin, max_bin - w, no_bins) + 0.5 * w


def logits_to_score(logits, bins, return_prob=False):
    prob = torch.softmax(logits, dim=-1)
    score = prob @ bin_centers(*bins).to(logits.device)
    return (score, prob) if return_prob else score


def contact_probs(distogram_logits, thres=8.0, grid=None):
    """[N_tok, N_tok, n_bins] distogram logits -> P(distance < 8 A), upstream ``compute_contact_prob``.

    grid None: Protenix / Mol-1, bins whose centre on DISTOGRAM_BINS is below thres. grid (first, last, n):
    OpenDDE's rule on its own grid, bins whose top edge (n - 1 breaks, then +inf) is at most thres
    (opendde/model/sample_confidence.py, utils.py distogram_bin_tops)."""
    prob = torch.softmax(distogram_logits, dim=-1)
    if grid is None:
        return prob[..., :int((bin_centers(*DISTOGRAM_BINS) < thres).sum())].sum(-1)
    if prob.shape[-1] != grid[2]:
        raise ValueError(f"distogram has {prob.shape[-1]} bins, its grid {grid[2]}")
    tops = torch.cat([torch.linspace(grid[0], grid[1], grid[2] - 1), torch.tensor([float("inf")])])
    return prob[..., tops.to(prob.device) <= thres].sum(-1)


def _norm(n):
    return 1.24 * (max(n, 19) - 15) ** (1 / 3) - 1.8


def _tm_weight(n, bins):
    return 1 / (1 + (bin_centers(*bins) / _norm(n)) ** 2)


def _pair_tm(pae_prob, n, bins=PAE_BINS):
    return pae_prob @ _tm_weight(n, bins).to(device=pae_prob.device, dtype=pae_prob.dtype)


def calculate_ptm(pae_prob, has_frame, token_mask=None, _tt=None):
    has_frame = has_frame.bool()
    if token_mask is not None:
        m = token_mask.bool()
        if not bool(m.all()):
            pae_prob, has_frame = pae_prob[..., m, :, :][..., :, m, :], has_frame[m]
            _tt = None
    if has_frame.sum() == 0:
        return torch.zeros(pae_prob.shape[:-3])
    tt = _pair_tm(pae_prob, has_frame.shape[-1], PAE_BINS) if _tt is None else _tt
    return tt.mean(-1)[..., has_frame].max(-1).values


def calculate_iptm(pae_prob, has_frame, asym_id, token_mask=None, eps=1e-8, _tt=None):
    has_frame = has_frame.bool()
    if token_mask is not None:
        m = token_mask.bool()
        if not bool(m.all()):
            pae_prob, has_frame, asym_id = pae_prob[..., m, :, :][..., :, m, :], has_frame[m], asym_id[m]
            _tt = None
    if has_frame.sum() == 0:
        return torch.zeros(pae_prob.shape[:-3])
    tt = _pair_tm(pae_prob, has_frame.shape[-1], PAE_BINS) if _tt is None else _tt
    diff = asym_id[None, :] != asym_id[:, None]
    iptm = (tt * diff).sum(-1) / (eps + diff.sum(-1))
    return iptm[..., has_frame].max(-1).values


def _dense(asym_id):
    """asym ids renumbered 0..n_chain-1 in sorted order (upstream remaps the same way)."""
    asym_id = asym_id.long()
    return torch.unique(asym_id, return_inverse=True)[1]


def chain_ptm(pae_prob, has_frame, asym_id, token_is_ligand, _tt=None):
    has_frame, a = has_frame.bool(), _dense(asym_id)
    n = int(a.max()) + 1
    B = pae_prob.shape[:-3]
    if n == 1:
        p = calculate_ptm(pae_prob, has_frame, _tt=_tt)
        return {"chain_ptm": p.unsqueeze(-1),
                "chain_iptm": torch.zeros(B + (1,)),
                "chain_pair_iptm": torch.zeros(B + (1, 1)),
                "chain_pair_iptm_global": torch.zeros(B + (1, 1))}
    masks = [a == c for c in range(n)]
    is_lig = [token_is_ligand[m].sum() >= m.sum() // 2 for m in masks]
    # calculate_iptm over the tokens of chains i and j, from each row's PAE probabilities summed over every chain's
    # columns: only the inter-chain blocks count there, and gathering the pair block per chain pair cost ~3 s a fold
    # at 1024 tokens (11 chains). Equal to it up to float summation order.
    col = torch.zeros(pae_prob.shape[:-2] + (n, pae_prob.shape[-1])).index_add_(-2, a, pae_prob.float())
    size = torch.stack([m.sum() for m in masks])
    pair = torch.zeros(B + (n, n))
    for i in range(n):
        for j in range(i + 1, n):
            f = (masks[i] | masks[j]) & has_frame
            if not f.any():
                continue
            w = _tm_weight(int(size[i] + size[j]), PAE_BINS)
            row = torch.where(masks[i], col[..., j, :] @ w / (1e-8 + size[j]), col[..., i, :] @ w / (1e-8 + size[i]))
            pair[:, i, j] = pair[:, j, i] = row[..., f].max(-1).values
    cptm = torch.zeros(B + (n,))
    for c in range(n):
        cptm[:, c] = calculate_ptm(pae_prob, has_frame, token_mask=masks[c], _tt=_tt)
    framed = [bool((masks[i] & has_frame).any()) for i in range(n)]
    ciptm = torch.zeros(B + (n,))
    for c in range(n):
        vals = [pair[:, i, j] for i in range(n) for j in range(n) if (i == c or j == c) and i != j and framed[i]]
        if vals:
            ciptm[:, c] = torch.stack(vals, -1).mean(-1)
    glob = torch.zeros(B + (n, n))
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            glob[:, i, j] = (ciptm[:, i] if is_lig[i] else ciptm[:, j] if is_lig[j]
                             else (ciptm[:, i] + ciptm[:, j]) * 0.5)
    return {"chain_ptm": cptm, "chain_iptm": ciptm, "chain_pair_iptm": pair, "chain_pair_iptm_global": glob}


def chain_gpde(pde, contact, asym_id, eps=1e-8):
    a = _dense(asym_id)
    n = int(a.max()) + 1
    B = pde.shape[:-2]

    def g(m1, m2):
        c, p = contact[..., m1, :][..., m2], pde[..., m1, :][..., m2]
        return (p * c).sum((-1, -2)) / (c.sum((-1, -2)) + eps)

    cg = torch.zeros(B + (n,))
    for c in range(n):
        cg[..., c] = g(a == c, a == c)
    pg = torch.zeros(B + (n, n))
    for i in range(n):
        for j in range(i + 1, n):
            pg[..., i, j] = pg[..., j, i] = g(a == i, a == j)
    return {"chain_gpde": cg, "chain_pair_gpde": pg}


def chain_plddt(atom_plddt, asym_id, atom_to_token_idx):
    a = _dense(asym_id)
    n = int(a.max()) + 1
    B = atom_plddt.shape[:-1]
    sub = lambda tm: atom_plddt[:, tm[atom_to_token_idx]].mean(-1)
    cp = torch.zeros(B + (n,))
    for c in range(n):
        cp[:, c] = sub(a == c)
    pp = torch.zeros(B + (n, n))
    for i in range(n):
        for j in range(n):
            if i != j:
                pp[:, i, j] = sub((a == i) | (a == j))
    return {"chain_plddt": cp, "chain_pair_plddt": pp}


def has_clash(coords, asym_id, atom_to_token_idx, atom_is_polymer, threshold=AF3_CLASH_THRESHOLD):
    """[N_s, N_atom, 3] -> [N_s] bool. AF3 clash: two polymer chains with > 100 atom pairs closer than 1.1 A, or
    more than half of the smaller chain's atom count. Ligand chains never count. As upstream wires it, DNA and RNA
    count as polymer and a chain's type comes from its atoms' polymer flag."""
    a = _dense(asym_id)
    n = int(a.max()) + 1
    masks = [(a == c)[atom_to_token_idx] for c in range(n)]
    poly = []
    for m in masks:
        t = atom_is_polymer[m].long().unique()
        assert len(t) == 1, "a chain mixes polymer and ligand atoms"
        poly.append(bool(t[0]))
    out = torch.zeros(coords.shape[0], dtype=torch.bool)
    for s in range(coords.shape[0]):
        for i in range(n):
            for j in range(i + 1, n):
                if not (poly[i] and poly[j]):
                    continue
                total = int((torch.cdist(coords[s][masks[i]], coords[s][masks[j]]) < threshold).sum())
                rel = total / min(int(masks[i].sum()), int(masks[j].sum()))
                out[s] |= total > 100 or rel > 0.5
    return out


_FRAME_ATOMS = {0: ("N", "CA", "C"), 1: ("C1'", "C3'", "C4'"), 2: ("C1'", "C3'", "C4'")}   # MOL_TYPE_IDS


def token_frames(feats) -> torch.Tensor:
    """Per-token ``has_frame`` as upstream's ``Featurizer.get_token_frame`` builds it (AF3 SI 4.3.2), from tt-bio's
    features: a multi-atom polymer token has a frame iff it has N/CA/C (protein) or C1'/C3'/C4' (nucleic); a
    single-atom token (ligand, ion, modified-residue atom) takes its two nearest reference-conformer atoms of the
    same ref_space_uid and has a frame unless one is masked or the three are within 25 degrees of colinear."""
    a2t = feats["atom_to_token_idx"].long()
    n_tok = int(feats["restype"].shape[0])
    names = ["".join(chr(int(c) + 32) for c in row).strip() for row in feats["ref_atom_name_chars"].argmax(-1).tolist()]
    pos = feats["ref_pos"].double().cpu().numpy()
    mask = feats["ref_mask"].bool().cpu().numpy()
    uid = feats["ref_space_uid"].cpu().numpy()
    mol_type = feats["mol_type"].long().tolist()
    out = torch.zeros(n_tok, dtype=torch.long)
    atoms = [[] for _ in range(n_tok)]
    for i, t in enumerate(a2t.tolist()):
        atoms[t].append(i)
    for t, idx in enumerate(atoms):
        if len(idx) > 1:
            req = _FRAME_ATOMS.get(mol_type[t])
            out[t] = int(bool(req) and all(n in {names[i] for i in idx} for n in req))
            continue
        b = idx[0]
        same = np.where(uid == uid[b])[0]
        if len(same) < 3:
            continue
        d = np.linalg.norm(pos[same] - pos[b], axis=-1)
        a, c = same[np.argsort(d, kind="stable")[1:3]]
        if not (mask[a] and mask[b] and mask[c]):
            continue
        ab, bc = pos[b] - pos[a], pos[c] - pos[b]
        if np.isclose(np.linalg.norm(ab), 0) or np.isclose(np.linalg.norm(bc), 0):
            continue
        theta = np.degrees(np.arccos(np.clip(ab @ bc / (np.linalg.norm(ab) * np.linalg.norm(bc)), -1.0, 1.0)))
        out[t] = int(25 < theta < 155)
    return out


def summarize(pae_logits, plddt_logits, pde_logits, contact, token_asym_id, token_has_frame, coords,
              atom_to_token_idx, atom_is_polymer, n_recycle,
              *, pae_prob=None, atom_plddt=None, token_pair_pae=None, token_pair_pde=None):
    """Upstream ``compute_full_data_and_summary`` for N_s samples: lists of per-sample summary and full-data dicts.

    pae/pde logits [N_s, N_tok, N_tok, 64], plddt logits [N_s, N_atom, 50], contact [N_tok, N_tok] or
    [N_s, N_tok, N_tok], coords [N_s, N_atom, 3]. Computed per sample, in float32, like upstream. Full data is
    always built (upstream's model calls this with return_full_data=True): it carries the B-factors.
    Optional keyword tensors reuse already-computed float32 softmax/expected scores from the confidence head."""
    n_s = coords.shape[0] if pae_logits is None else pae_logits.shape[0]
    if contact.dim() == 2:
        contact = contact.unsqueeze(0).expand(n_s, -1, -1)
    atom_to_token_idx = atom_to_token_idx.long()
    atom_is_polymer = atom_is_polymer.long()
    tok_lig = torch.zeros_like(token_asym_id.long()).scatter_add(0, atom_to_token_idx, 1 - atom_is_polymer) > 0
    summaries, fulls = [], []
    has_any_frame = bool(token_has_frame.bool().any())
    for i in range(n_s):
        fd = {
            "atom_plddt": (logits_to_score(plddt_logits[i:i + 1].float(), PLDDT_BINS)
                           if atom_plddt is None else atom_plddt[i:i + 1].float()),
            "token_pair_pde": (logits_to_score(pde_logits[i:i + 1].float(), PDE_BINS)
                               if token_pair_pde is None else token_pair_pde[i:i + 1].float()),
            "contact_probs": contact[i].float().clone(),
        }
        if pae_prob is None or token_pair_pae is None:
            fd["token_pair_pae"], pp = logits_to_score(pae_logits[i:i + 1].float(), PAE_BINS, return_prob=True)
        else:
            fd["token_pair_pae"], pp = token_pair_pae[i:i + 1].float(), pae_prob[i:i + 1].float()
        tt = _pair_tm(pp, int(token_has_frame.shape[-1]), PAE_BINS) if has_any_frame else None
        sm = {"plddt": fd["atom_plddt"].mean(-1) * 100,
              "gpde": (fd["token_pair_pde"] * fd["contact_probs"]).sum((-1, -2)) / fd["contact_probs"].sum((-1, -2)),
              "ptm": calculate_ptm(pp, token_has_frame, _tt=tt),
              "iptm": calculate_iptm(pp, token_has_frame, token_asym_id, _tt=tt)}
        sm.update(chain_gpde(fd["token_pair_pde"], fd["contact_probs"], token_asym_id))
        sm.update(chain_ptm(pp, token_has_frame, token_asym_id, tok_lig, _tt=tt))
        sm.update(chain_plddt(fd["atom_plddt"], token_asym_id, atom_to_token_idx))
        sm["has_clash"] = has_clash(coords[i:i + 1].float(), token_asym_id, atom_to_token_idx, atom_is_polymer)
        sm["disorder"] = torch.zeros_like(sm["ptm"])
        sm["ranking_score"] = 0.8 * sm["iptm"] + 0.2 * sm["ptm"] + 0.5 * sm["disorder"] - 100 * sm["has_clash"]
        s = {k: v[0] for k, v in sm.items()}
        s["num_recycles"] = torch.tensor(n_recycle)
        summaries.append(s)
        f = {k: v[0] for k, v in fd.items() if k != "contact_probs"}
        f.update(contact_probs=fd["contact_probs"], token_has_frame=token_has_frame.clone(),
                 token_asym_id=token_asym_id.clone(), atom_to_token_idx=atom_to_token_idx.clone())
        fulls.append(f)
    return summaries, fulls


def rank_of(summaries):
    """Sample index -> output number k, by ranking_score descending (upstream's argsort of argsort)."""
    v = torch.tensor([float(s["ranking_score"]) for s in summaries])
    return [int(r) for r in torch.argsort(torch.argsort(v, descending=True, stable=True), stable=True)]


def _jsonable(d, round2=False):
    out = {}
    for k, v in d.items():
        if isinstance(v, torch.Tensor):
            v = v.float().cpu().numpy() if v.dtype == torch.bfloat16 else v.cpu().numpy()
        if round2 and isinstance(v, np.ndarray):
            v = np.round(v, 2)
            if v.dtype.kind == "f":  # float32 3.14 prints as 3.140000104904175; the same 2 decimals as float64 print short
                v = np.round(v.astype(np.float64), 2)
        out[k] = v.tolist() if isinstance(v, np.ndarray) else v
    return out


def predictions_dir(out_dir, job, seed) -> Path:
    return Path(out_dir) / job / f"seed_{seed}" / "predictions"


#: where a worker writes the layout inside its job output dir, so it ships with the job's other outputs; `land`
#: moves it to its upstream place beside the structures dir once those are written
SHIPPED = "upstream_layout"


def land(struct_dir) -> None:
    """Move a job's shipped layout from ``struct_dir/SHIPPED`` to ``<struct_dir's parent>/<job>/seed_<s>/...``."""
    src = Path(struct_dir) / SHIPPED
    if not src.is_dir():
        return
    for p in sorted(src.rglob("*")):
        if p.is_file():
            t = Path(struct_dir).parent / p.relative_to(src)
            t.parent.mkdir(parents=True, exist_ok=True)
            p.replace(t)
    shutil.rmtree(src, ignore_errors=True)


def write(out_dir, job, seed, summaries, fulls, write_structure=None, need_atom_confidence=False):
    """Write one seed's confidence files (and structures via ``write_structure(sample_idx, path, b_factor)``,
    b_factor = atom pLDDT x 100 rounded to 2 decimals) under upstream's names. Summary values are written
    unrounded, as upstream's ``DataDumper``. Full-data arrays (only with need_atom_confidence) hold upstream's
    names, keys and 2-decimal values, printed short and without spaces: upstream prints float32 digits, three
    times the bytes, on matrices that grow with N_tok squared. Returns the rank of each sample."""
    d = predictions_dir(out_dir, job, seed)
    d.mkdir(parents=True, exist_ok=True)
    ranks = rank_of(summaries)
    for i, k in enumerate(ranks):
        if write_structure is not None:
            bf = np.round(fulls[i]["atom_plddt"].float().cpu().numpy() * 100.0, 2)
            write_structure(i, d / f"{job}_sample_{k}.cif", bf)
        with open(d / f"{job}_summary_confidence_sample_{k}.json", "w") as fh:
            json.dump(_jsonable(summaries[i]), fh, indent=4)
        if need_atom_confidence:
            with open(d / f"{job}_full_data_sample_{k}.json", "w") as fh:
                json.dump(_jsonable(fulls[i], round2=True), fh, separators=(",", ":"))
    return ranks


# mmCIF: upstream's CIFWriter (tt_bio/_vendor/mol1/data_utils.py), fed the annotations upstream's atom array carries
POLY_TYPES = {"protein": "polypeptide(L)", "dna": "polydeoxyribonucleotide", "rna": "polyribonucleotide"}
_BACKBONE = {"protein": ("C", "N"), "dna": ("O3'", "P"), "rna": ("O3'", "P")}
_CHEM_COMP = ("type", "name", "pdbx_synonyms", "formula", "formula_weight")


def _cif_writer():
    from tt_bio._vendor.mol1.data_utils import STD_RESIDUES, CIFWriter, pdbx
    from tt_bio.protenix_data import chem_comp_table

    class _Writer(CIFWriter):
        def _get_chem_comp_block(self):
            # upstream's CIFWriter._get_chem_comp_block, reading the reduced table instead of components.cif
            table, chem_comp = chem_comp_table(), {k: [] for k in ("id", "type", "mon_nstd_flag", *_CHEM_COMP[1:])}
            for ccd in np.unique(self.atom_array.res_name):
                row = dict(zip(_CHEM_COMP, table.get(ccd, ["?"] * 5)))
                if ccd not in table:
                    flag = "n"
                elif ccd in STD_RESIDUES and ccd not in ("N", "DN", "UNK"):
                    flag = "y"
                else:
                    flag = "." if row["type"] == "non-polymer" else "n"
                for k, v in (("id", ccd), ("mon_nstd_flag", flag), *row.items()):
                    chem_comp[k].append(v)
            return pdbx.CIFCategory(chem_comp)

    return _Writer


def write_cif(arr, path, entry_id: str, chains, entities, bonds=()) -> None:
    """``arr`` (tt_bio.main.protenix_atom_array) written as upstream's mmCIF: _entry, _chem_comp, _entity,
    _entity_poly, _entity_poly_seq, _struct_conn and _atom_site with label_entity_id.

    chains: main._read_bio_chains output (cid, seq, spec, mol_type, mods). entities: chain ids per input `sequences`
    entry (tt_bio.tfg.features.entity_groups), upstream's entity rule: the copies of one entry share an entity, two
    entries never do. bonds: the input's covalent bonds as ((chain, residue, atom), (chain, residue, atom)).
    Struct_conn lists them plus every backbone link biotite does not count canonical (e.g. into a modified residue),
    as upstream's does."""
    from biotite.structure import BondList, BondType

    arr = arr.copy()
    entity_of = {c: str(e) for e, ids in enumerate(entities, 1) for c in ids}
    mol_type = {c[0]: c[3] for c in chains}
    arr.set_annotation("label_entity_id", np.array([entity_of[c] for c in arr.chain_id]))
    arr.set_annotation("label_asym_id", arr.chain_id.copy())
    arr.hetero = np.array([mol_type[c] == "ligand" for c in arr.chain_id])   # a modified residue stays ATOM
    # upstream names each SMILES/file ligand entry l01, l02, ... in input order (json_parser.add_entity_atom_array).
    # The writer's fallback "LIG" is a real CCD code, so a reader that resolves it (OpenStructure) bonds the
    # ligand as that compound and cannot match it to the reference.
    seq = {c[0]: str(c[1]) for c in chains}
    free = [ids for ids in entities if mol_type[ids[0]] == "ligand" and not seq[ids[0]].upper().startswith("CCD_")]
    for n, ids in enumerate(free, 1):
        arr.res_name[np.isin(arr.chain_id, ids)] = f"l{n:02d}"
    at = {(c, int(r), n): i for i, (c, r, n) in enumerate(zip(arr.chain_id, arr.res_id, arr.atom_name))}
    # upstream's bond list order: the polymer links in atom order, then the input's bonds in input order
    pairs = [(i, at[(c, r + 1, link[1])]) for (c, r, n), i in at.items()
             if (link := _BACKBONE.get(mol_type[c])) and n == link[0] and (c, r + 1, link[1]) in at]
    bonds = [(tuple(a), tuple(b)) for a, b in bonds]
    pairs += [(at[a], at[b]) for a, b in bonds if a in at and b in at]
    rows = [(i, j, BondType.SINGLE) for i, j in dict.fromkeys(tuple(sorted(p)) for p in pairs)]
    arr.bonds = BondList(len(arr), np.array(rows, dtype=np.int64).reshape(-1, 3))
    poly = {entity_of[ids[0]]: POLY_TYPES[mol_type[ids[0]]] for ids in entities if mol_type[ids[0]] in POLY_TYPES}
    _cif_writer()(arr, poly).save_to_cif(str(path), entry_id=entry_id)
