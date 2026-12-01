"""Card-free checks of OpenDDE v2's input path: the distance_constraint tensor and its selectors, and the JSON -> YAML
staging that carries it. Feature parity against upstream's own featurizer is perf/opendde_v2/io_parity.py."""
import json
import os

import pytest
import torch

from tt_bio.opendde_v2.constraint import (MAX_DISTANCE_ANGSTROM, ConstraintInputError, build_distance_constraint_tensor,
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
    from tt_bio.opendde_v2.io import features_from_yaml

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


@pytest.mark.skipif(not os.path.exists(_MOL_DIR), reason="needs bundled CCD mol library (~/.boltz/mols)")
def test_unknown_residues_reduce_to_backbone_with_identity_hidden(tmp_path):
    """Protein X / RNA N / DNA DN keep only their backbone atoms on the fixed reference, CA / C1' as the
    distogram atom, no charge; template identity of X is UNK, as the drop's featurizer builds them."""
    from tt_bio import protenix_json
    from tt_bio.opendde_v2.io import features_from_yaml
    from tt_bio.opendde_v2.unknown import BACKBONE, UNK_DNA, UNK_PROTEIN, UNK_RNA, atom_names

    job = {"name": "unk", "sequences": [{"proteinChain": {"sequence": "MKXAY", "count": 1}},
                                        {"rnaSequence": {"sequence": "AUNG", "count": 1}},
                                        {"dnaSequence": {"sequence": "ATNC", "count": 1}}]}
    src = tmp_path / "in.json"
    src.write_text(json.dumps([job]))
    yaml_path = next(protenix_json.stage(src, tmp_path / "staged").glob("*.yaml"))
    f = features_from_yaml(yaml_path, mol_dir=_MOL_DIR)
    names = atom_names(f)
    rt = f["restype"].argmax(-1)
    for unk in (UNK_PROTEIN, UNK_RNA, UNK_DNA):
        (tok,) = (rt == unk).nonzero().flatten().tolist()
        atoms = (f["atom_to_token_idx"] == tok).nonzero().flatten()
        spec, ref, rep = BACKBONE[unk]
        assert tuple(names[a] for a in atoms) == spec
        assert torch.allclose(f["ref_pos"][atoms], ref)
        assert f["ref_charge"][atoms].eq(0).all()
        assert f["distogram_rep_atom_mask"][atoms].tolist() == [int(n == rep) for n in spec]
        assert f["msa"][0, tok] == unk
    x = (rt == UNK_PROTEIN).nonzero().item()
    assert f["template_aatype"][:, x].eq(UNK_PROTEIN).all()
    assert f["template_aatype"][:, x + 1].eq(31).all()
    assert f["template_visibility_id"].unique().numel() == f["template_visibility_id"].numel()


@pytest.mark.skipif(not os.path.exists(_MOL_DIR), reason="needs bundled CCD mol library (~/.boltz/mols)")
def test_one_atom_cap_without_parent_is_not_an_unknown_residue(tmp_path):
    """An NH2 C-terminal cap has no CCD parent, so its single atom token is restype UNK; upstream keys the rule on the
    residue name and leaves it alone (FoldBench 7y37 was refused with 'lacks backbone atom(s)')."""
    from tt_bio import protenix_json
    from tt_bio.opendde_v2.io import features_from_yaml
    from tt_bio.opendde_v2.unknown import UNK_PROTEIN, atom_names, unknown_token_mask

    job = {"name": "cap", "sequences": [{"proteinChain": {
        "sequence": "XPPGXPGX", "count": 1,
        "modifications": [{"ptmPosition": 1, "ptmType": "CCD_ACE"}, {"ptmPosition": 8, "ptmType": "CCD_NH2"}]}}]}
    src = tmp_path / "in.json"
    src.write_text(json.dumps([job]))
    yaml_path = next(protenix_json.stage(src, tmp_path / "staged").glob("*.yaml"))
    f = features_from_yaml(yaml_path, mol_dir=_MOL_DIR)
    rt = f["restype"].argmax(-1)
    (x,) = unknown_token_mask(f).nonzero().flatten().tolist()   # only the X at position 5 is an unknown residue
    assert rt[x] == UNK_PROTEIN and f["residue_index"][x] == 5
    names = atom_names(f)
    nh2 = (f["residue_index"][f["atom_to_token_idx"]] == 8).nonzero().flatten().tolist()
    assert [names[a] for a in nh2] == ["N"]
    assert not f["template_token_mask"].any()


@pytest.mark.skipif(not os.path.exists(_MOL_DIR), reason="needs bundled CCD mol library (~/.boltz/mols)")
def test_the_all_features_example_featurizes():
    """examples/opendde_v2_all_features.yaml reaches every input feature and builds the full opendde-v2 dict card-free."""
    from pathlib import Path

    from tt_bio.opendde_v2.io import features_from_yaml
    from tt_bio.opendde_v2.unknown import UNK_DNA, UNK_PROTEIN, UNK_RNA

    f = features_from_yaml(Path(__file__).parents[1] / "examples" / "opendde_v2_all_features.yaml", mol_dir=_MOL_DIR)
    rt = f["restype"].argmax(-1)
    assert int((rt == UNK_PROTEIN).sum()) >= 2 and (rt == UNK_RNA).any() and (rt == UNK_DNA).any()
    t = f["constraint_feature.distance"]
    assert t.shape[-1] == 5 and t[..., 0].sum() == 2 and t[..., 3].sum() > 0
    assert f["token_bonds"].sum() > 0
    for k in ("has_frame", "frame_atom_index", "structural_has_frame", "structural_frame_atom_index",
              "pae_rep_atom_mask", "structural_distogram_rep_atom_mask", "template_visibility_id", "msa_mask"):
        assert k in f


def test_an_alias_names_the_results_dir_the_engine_writes():
    # The engine canonicalizes the id before it writes; a server that globs for the alias's folder
    # found none and graded a finished fold as failed (JapanFold dark smoke, 2026-11-11).
    from tt_bio.main import MODEL_ALIASES, predict_results_dir_name
    for alias, model in MODEL_ALIASES.items():
        assert predict_results_dir_name(alias, "x") == predict_results_dir_name(model, "x") != "results_x"
