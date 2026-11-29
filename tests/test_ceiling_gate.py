"""scripts/ceiling_gate.py: the legs come from the ceiling table, and a leg needs two folds."""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import ceiling_gate as cg
from tt_bio import size_limits as sl


def test_legs_follow_the_published_table():
    run, gaps = cg.legs("wormhole_b0")
    row = sl.CEILINGS["boltz2"]["wormhole_b0"]
    assert ("boltz2", "normal", row.residues, row.msa_rows) in run
    assert {l[0] for l in run} <= set(cg.HARNESS_MODELS)
    assert not {l[0] for l in gaps} & set(cg.HARNESS_MODELS)
    for model, mode, n, depth in run + gaps:    # every row walked with an alignment has both modes
        assert n == sl.ceiling(model, "wormhole_b0", fast=mode == "fast").residues and depth


def test_fixture_has_the_asked_shape(tmp_path):
    cg.write_fixture(tmp_path, 700, 64)
    lines = (tmp_path / "ceiling_700.a3m").read_text().split("\n")
    rows = lines[1::2]
    assert len(rows) == 64 and {len(r) for r in rows} == {700}
    assert f"sequence: {rows[0]}\n" in (tmp_path / "ceiling_700.yaml").read_text()
    assert rows[1] != rows[0]


def test_one_fold_is_not_a_pass(tmp_path):
    fold = {"fold_s": 1.0, "cif_sha256": {"a.cif": "x"}, "aiclk": {"median": 1000}}
    r = tmp_path / "result.json"
    assert not cg.verdict(r)[0]
    r.write_text(json.dumps({"cold": fold, "folds": []}))
    assert cg.verdict(r) == (False, "1 of 2 folds finished")
    r.write_text(json.dumps({"cold": fold, "folds": [dict(fold, cif_sha256={})]}))
    assert not cg.verdict(r)[0]
    r.write_text(json.dumps({"cold": fold, "folds": [fold]}))
    assert cg.verdict(r)[0]


def test_roster_is_the_runnable_models_not_held():
    runnable = {leg[0] for arch in ("wormhole_b0", "blackhole") for leg in cg.legs(arch)[0]}
    assert set(cg.roster()) == runnable - set(cg.HELD) and "boltz2" in cg.roster()
    assert set(cg.HELD) <= runnable       # a held model that no longer has a leg is a stale entry
