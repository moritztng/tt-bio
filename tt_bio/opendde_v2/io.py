"""OpenDDE v2 input features: one input file -> the feature dict the model reads, built by the OpenDDE path
(protenix_data residue tokens + opendde_data structural tokens) plus the ``distance_constraint`` pair tensor.
Card-free, so parity against upstream's featurizer runs on CPU."""
from __future__ import annotations

from pathlib import Path

import torch


def read_distance_constraint(path):
    """The input's top-level ``distance_constraint:`` block, or None (upstream's JSON field unchanged)."""
    path = Path(path)
    if path.suffix.lower() not in (".yml", ".yaml"):
        return None
    import yaml
    return (yaml.safe_load(path.read_text()) or {}).get("distance_constraint")


# the dtypes upstream's data_type_transform leaves these in (tt-bio builds them float; the values are equal)
_UPSTREAM_INT = ("ref_element", "ref_charge", "ref_atom_name_chars", "ref_mask", "distogram_rep_atom_mask")


def opendde_v2_features(feats: dict, *, upstream_dtypes: bool = False) -> dict:
    """OpenDDE v2's additions to a build_complex_features dict, in place: the unknown-residue rule
    (tt_bio.opendde_v2.unknown) and, with dummy templates, the template provenance keys its template
    embedder reads (distinct negative visibility ids, no visible token: no two dummy slots share a
    frame). ``upstream_dtypes`` casts the integer-valued atom features to upstream's int64."""
    from .unknown import sanitize_unknown_residues

    sanitize_unknown_residues(feats)
    if "template_visibility_id" not in feats and "template_aatype" in feats:
        t, n = feats["template_aatype"].shape
        if "template_distogram" not in feats or not feats["template_distogram"].any():
            feats["template_visibility_id"] = -1 - torch.arange(t * n, dtype=torch.long).reshape(t, n)
            feats["template_token_mask"] = torch.zeros(t, n, dtype=torch.bool)
    if "msa" in feats and "msa_mask" not in feats:   # upstream's inference MSA is never padded: all rows valid
        feats["msa_mask"] = torch.ones(feats["msa"].shape, dtype=torch.bool)
    from tt_bio.opendde_data import build_structural_token_features

    from .frames import frame_features
    feats.update(build_structural_token_features(feats))
    feats.update(frame_features(feats))           # frames / representative atoms the structural branch reads
    if upstream_dtypes:
        for k in _UPSTREAM_INT:
            if k in feats:
                feats[k] = feats[k].round().long()
    return feats


def features_from_yaml(path, *, mol_dir=None, conformer_table=None, msa_dir=None,
                       use_rna_msa: bool = False, template_root=None) -> dict:
    """Single-sequence features for one YAML input, the way the worker builds them, flattened like upstream's dict
    (``constraint_feature.distance`` when the input has a distance_constraint). ``conformer_table`` is upstream's own
    reference conformers (protenix_data.load_conformer_table of its CCD pickle), as Mol-1 reads them."""
    from tt_bio.main import _read_bio_bonds, _read_bio_chains
    from tt_bio.protenix_data import build_complex_features
    from tt_bio.protenix_json import sidecar
    from tt_bio.tfg.features import entity_groups

    from .constraint import distance_constraint_feature

    path = Path(path)
    chains = _read_bio_chains(path)
    bonds = _read_bio_bonds(path, chains)
    if msa_dir is None:                          # single sequence
        specs, paired = [(s, None, mt) for _c, s, _sp, mt, _m in chains], None
    else:                                        # the worker's own resolution (input-pinned a3m, then the cache)
        from tt_bio.worker import _build_chain_specs, _paired_a3ms
        specs = _build_chain_specs(chains, Path(msa_dir), {}, protein_only=False)
        paired = _paired_a3ms(path, chains, Path(msa_dir), {})
    feats = build_complex_features(specs, mol_dir=mol_dir, paired_a3ms=paired,
                                   chain_ids=[c for c, *_r in chains], bonds=bonds,
                                   modifications=[m for *_x, m in chains],
                                   conformer_table=conformer_table, template_all_gap=True)
    side = sidecar(path)
    if side and msa_dir is not None:             # a staged JSON's own alignments, built as upstream builds them
        from tt_bio.protenix_msa import features_from_sidecar
        from tt_bio.worker import _with_searched
        feats.update(features_from_sidecar(feats, chains, _with_searched(side, chains, specs, paired),
                                           use_rna_msa=use_rna_msa))
    if side and template_root is not None and side.get("templates"):
        # the job's templatesPath hits, featurized by upstream's hit featurizer (mmCIFs, release dates under the root)
        from tt_bio import protenix_templates_json as ptj
        feats.update(ptj.features_from_sidecar(feats, chains, side, True,
                                               featurizer=ptj.hit_featurizer(str(template_root), fetch_remote=False)))
    opendde_v2_features(feats, upstream_dtypes=True)
    spec = read_distance_constraint(path)
    if spec is not None:
        feats["constraint_feature.distance"] = distance_constraint_feature(spec, feats, chains, entity_groups(path))
    return feats
