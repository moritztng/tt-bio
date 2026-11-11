"""OpenDDE-v2 input features: one input file -> the feature dict the model reads, built by the OpenDDE path
(protenix_data residue tokens + opendde_data structural tokens) plus the ``distance_constraint`` pair tensor.
Card-free, so parity against upstream's featurizer runs on CPU."""
from __future__ import annotations

from pathlib import Path


def read_distance_constraint(path):
    """The input's top-level ``distance_constraint:`` block, or None (upstream's JSON field unchanged)."""
    path = Path(path)
    if path.suffix.lower() not in (".yml", ".yaml"):
        return None
    import yaml
    return (yaml.safe_load(path.read_text()) or {}).get("distance_constraint")


def features_from_yaml(path, *, mol_dir=None, conformer_table=None) -> dict:
    """Single-sequence features for one YAML input, the way the worker builds them, flattened like upstream's dict
    (``constraint_feature.distance`` when the input has a distance_constraint). ``conformer_table`` is upstream's own
    reference conformers (protenix_data.load_conformer_table of its CCD pickle), as Mol-1 reads them."""
    from tt_bio.main import _read_bio_bonds, _read_bio_chains
    from tt_bio.opendde_data import build_structural_token_features
    from tt_bio.protenix_data import build_complex_features
    from tt_bio.tfg.features import entity_groups

    from .constraint import distance_constraint_feature
    from .unknown import sanitize_unknown_residues

    path = Path(path)
    chains = _read_bio_chains(path)
    bonds = _read_bio_bonds(path, chains)
    feats = build_complex_features([(s, None, mt) for _c, s, _sp, mt, _m in chains], mol_dir=mol_dir,
                                   chain_ids=[c for c, *_r in chains], bonds=bonds,
                                   modifications=[m for *_x, m in chains],
                                   conformer_table=conformer_table, template_all_gap=True)
    sanitize_unknown_residues(feats)
    feats.update(build_structural_token_features(feats))
    spec = read_distance_constraint(path)
    if spec is not None:
        feats["constraint_feature.distance"] = distance_constraint_feature(spec, feats, chains, entity_groups(path))
    return feats
