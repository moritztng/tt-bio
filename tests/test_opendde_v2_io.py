"""Card-free checks of OpenDDE-v2's input path: the distance_constraint tensor and its selectors, and the JSON -> YAML
staging that carries it. Feature parity against upstream's own featurizer is perf/opendde-v2/io_parity.py."""
import json
import os

import pytest
import torch

from tt_bio.opendde-v2.constraint import (MAX_DISTANCE_ANGSTROM, ConstraintInputError, build_distance_constraint_tensor,
                                       distance_constraint_feature)


def test_pair_is_symmetric_and_overlaps_intersect():
    t = build_distance_constraint_tensor(4, pair_constraints=[([0], [2, 3], 0.0, 12.0), ([0], [2], 4.0, 9.0)])
    assert torch.equal(t[..., 0], t[..., 0].T) and t[0, 2, 0] == 1 and t[2, 0, 0] == 1
    assert t[0, 2, 1] == 4.0 / MAX_DISTANCE_ANGSTROM and t[0, 2, 2] == 9.0 / MAX_DISTANCE_ANGSTROM
    assert t[0, 3, 1] == 0 and t[0, 3, 2] == 12.0 / MAX_DISTANCE_ANGSTROM
    assert t[1].abs().sum() == 0 and t[..., 3:].abs().sum() == 0


def test_site_is_directed_source_to_site():
    t = build_distance_constraint_tensor(5, site_constraints=[([3, 4], [0, 1], 10.0)])
    assert t[3:, :2, 3].eq(1).all() and t[:2, 3:, 3].eq(0).all()
    assert torch.allclose(t[3:, :2, 4], torch.full((2, 2), 10.0 / 32.0))


@pytest.mark.parametrize("kw,msg", [
    ({"pair_constraints": [([0], [1], 5.0, 4.0)]}, "less than or equal"),
    ({"pair_constraints": [([0], [1], 0.0, 40.0)]}, "must lie within"),
    ({"pair_constraints": [([0], [1], 0.0, 6.0), ([0], [1], 7.0, 9.0)]}, "empty distance intersection"),
    ({"site_constraints": [([0, 1], [1], 8.0)]}, "disjoint"),
    ({"site_constraints": [([0], [2], 8.0), ([1], [2], 8.0)]}, "multiple independent"),
    ({"pair_constraints": [([0], [9], 0.0, 6.0)]}, "outside"),
])
def test_upstream_refusals(kw, msg):
    with pytest.raises(ConstraintInputError, match=msg):
        build_distance_constraint_tensor(4, **kw)


def test_pair_on_one_token_is_refused():
    with pytest.raises(ValueError, match="must not target a token itself"):
        build_distance_constraint_tensor(3, pair_constraints=[([1], [1], 0.0, 6.0)])


_MOL_DIR = os.path.expanduser("~/.boltz/mols")


@pytest.mark.skipif(not os.path.exists(_MOL_DIR), reason="needs bundled CCD mol library (~/.boltz/mols)")
def test_selectors_follow_entity_copy_position(tmp_path):
    """A JSON job with a homodimer and a ligand, staged to YAML: entity/copy/positions pick upstream's tokens."""
    from tt_bio import protenix_json
    from tt_bio.opendde-v2.io import features_from_yaml

    job = {"name": "dc", "sequences": [{"proteinChain": {"sequence": "MKTAYIAK", "count": 2}},
                                       {"ligand": {"ligand": "CCD_ATP", "count": 1}}],
           "distance_constraint": {
               "site": [{"source": [{"entity": 2}], "site": [{"entity": 1, "copy": 1, "positions": [3, 4]}],
                         "max_distance": 10.0}],
               "pair": [{"left": [{"entity": 1, "copy": 2, "positions": [8]}],
                         "right": [{"entity": 1, "copy": 1, "positions": [1]}], "max_distance": 9.0}]}}
    src = tmp_path / "in.json"
    src.write_text(json.dumps([job]))
    yaml_path = next(protenix_json.stage(src, tmp_path / "staged").glob("*.yaml"))
    f = features_from_yaml(yaml_path, mol_dir=_MOL_DIR)
    t = f["constraint_feature.distance"]
    lig = (f["asym_id"] == 2).nonzero().flatten()
    assert t.shape == (16 + lig.numel(),) * 2 + (5,)
    assert t[lig][:, [2, 3], 3].eq(1).all() and t[..., 3].sum() == lig.numel() * 2
    assert t[15, 0, 0] == 1 and t[0, 15, 0] == 1 and t[..., 0].sum() == 2


def test_distance_constraint_needs_pair_or_site():
    with pytest.raises(ValueError, match="pair and/or site"):
        distance_constraint_feature({"contact": []}, {}, [])
