"""The DiffDock release-gate leg is wired, and its committed reference is complete.

Card-free. The leg itself needs a Blackhole chip; what is checked here is everything that can
go stale without one: the fixture a gate host unpacks, the reference numbers the bar is read
from, and the three places a leg has to be named to reach the benchmarks page.
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
DATA = REPO / "tests" / "data" / "diffdock_gate"


def _module(name: str, rel: str):
    spec = importlib.util.spec_from_file_location(name, REPO / rel)
    mod = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(name, mod)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def reference():
    path = DATA / "reference.json"
    assert path.is_file(), "the committed upstream reference is the leg's whole bar"
    return json.loads(path.read_text())


def test_every_gate_complex_carries_its_fixture_and_its_floor(reference):
    gr = _module("dfd_gate_reference", "scripts/diffdock_port/gate_reference.py")
    assert set(reference["complexes"]) == set(gr.COMPLEXES)
    for cid, cell in reference["complexes"].items():
        for name in (f"{cid}_ligand.sdf", f"{cid}_ligands.sdf", f"{cid}_protein.pdb.gz"):
            assert (DATA / cid / name).is_file(), f"{cid}: {name} missing, the gate host has no PoseBusters"
        assert set(cell["poses"]) == {str(s) for s in gr.SEEDS}
        for rel in cell["poses"].values():
            poses = sorted((DATA / rel).glob("rank*_confidence*.sdf"))
            assert len(poses) == cell["n_poses"], f"{cid}: {rel} is not a full upstream ensemble"
        # A floor at 0 would make the bar unsatisfiable, and one past MAX_FLOOR_A means upstream's
        # seeds found different pockets, which makes it vacuous (7NUT_GLP: 37.6 A).
        assert 0.1 <= cell["ensemble_floor_A"] <= gr.MAX_FLOOR_A
        assert cell["ensemble_floor_A"] == max(cell["per_seed_A"].values())
        assert cell["upstream_rank1_crystal_A"] >= 0.0


def test_the_leg_is_registered_everywhere_the_page_reads():
    fpg = _module("dfd_full_parity_gate", "scripts/full_parity_gate.py")
    leg = fpg.LEGS_BY_ID["diffdock-pb2"]
    assert leg.kind == "diffdock_pose" and leg.kind in fpg.DELEGATED_KINDS
    gp = _module("dfd_gate_parity", "perf/bmk/gate_parity.py")
    assert any(leg.id.startswith(p) for p in gp.LEGS["diffdock"])


@pytest.mark.skipif(importlib.util.find_spec("spyrmsd") is None,
                    reason="spyrmsd not installed (tt-bio[eval])")
def test_the_ensemble_statistic_is_symmetric_and_zero_on_a_set_against_itself():
    """The bar is read by this one function on both sides, so its two properties matter: it is
    symmetric, and a set compared with itself reads 0 (anything else would be a floor of its own).
    """
    rg = _module("dfd_release_gate", "scripts/release_gate.py")
    cid = "7BJJ_TVW"
    a = rg._diffdock_gate_ensemble(DATA / cid / "upstream_seed42")
    b = rg._diffdock_gate_ensemble(DATA / cid / "upstream_seed43")
    assert rg._diffdock_gate_set_distance(a, a) == (pytest.approx(0.0, abs=1e-6),
                                                    pytest.approx(0.0, abs=1e-6))
    assert rg._diffdock_gate_set_distance(a, b) == pytest.approx(
        rg._diffdock_gate_set_distance(b, a), abs=1e-6)


@pytest.mark.skipif(importlib.util.find_spec("spyrmsd") is None,
                    reason="spyrmsd not installed (tt-bio[eval])")
def test_upstream_graded_as_the_device_lands_inside_its_own_floor(reference):
    """The grading path the card run takes, end to end on committed poses. An upstream seed read
    against all four (itself included) can only sit at or under the floor built from the other
    three, and so can the median of four of them. This also pins the reference.json keys the
    grader reads."""
    rg = _module("dfd_release_gate", "scripts/release_gate.py")
    for cid, meta in reference["complexes"].items():
        dirs = {s: DATA / cid / f"upstream_seed{s}" for s in reference["seeds"]}
        cell = rg._diffdock_gate_cell(reference, cid, dirs)
        assert 0.0 < cell["vs_upstream_A"] and cell["over_floor"] <= 1.0
        assert set(cell["per_seed"]) == {str(s) for s in reference["seeds"]}
        assert cell["crystal_A"] == pytest.approx(cell["upstream_crystal_A"], abs=1e-3)
        assert cell["per_seed"]["42"]["crystal_A"] == pytest.approx(
            meta["upstream_rank1_crystal_A"], abs=0.01)


def test_the_verdict_reads_a_miss_as_a_gap_and_no_data_as_an_error():
    fpg = _module("dfd_full_parity_gate", "scripts/full_parity_gate.py")
    cell = {"floor_A": 2.0, "upstream_crystal_A": 1.0, "vs_upstream_A": 0.5,
            "vs_upstream_median_nn_A": 0.4, "crystal_A": 1.1, "over_floor": 0.25}
    v, detail = fpg._diffdock_pose_verdict({"gate": True, "complexes": {"7BJJ_TVW": cell}})
    assert v == "PASS" and "floor 2.0" in detail
    miss = dict(cell, vs_upstream_A=9.0, over_floor=4.5)
    assert fpg._diffdock_pose_verdict({"gate": False, "complexes": {"7BJJ_TVW": miss}})[0] == "GAP"
    assert fpg._diffdock_pose_verdict({"gate": False, "complexes": {}, "error": "x"})[0] == "ERROR"
    # the 60-character table cell must name the complex that missed, not the first by name
    two = {"7BJJ_TVW": cell, "7NB4_U6Q": dict(cell, over_floor=1.04)}
    v, detail = fpg._diffdock_pose_verdict({"gate": False, "complexes": two})
    assert v == "GAP" and detail[:60].startswith("worst 7NB4_U6Q 1.04x floor")
