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
        assert (DATA / cell["pose"]).is_file(), f"{cid}: upstream's rank-1 pose is the reference"
        # A floor at 0 would make the bar unsatisfiable, and one past MAX_FLOOR_A means upstream's
        # two seeds found different pockets, which makes it vacuous (7NUT_GLP: 37.6 A).
        assert 0.1 <= cell["upstream_seed_floor_A"] <= gr.MAX_FLOOR_A
        assert cell["upstream_rank1_crystal_A"] >= 0.0


def test_the_leg_is_registered_everywhere_the_page_reads():
    fpg = _module("dfd_full_parity_gate", "scripts/full_parity_gate.py")
    leg = fpg.LEGS_BY_ID["diffdock-pb2"]
    assert leg.kind == "diffdock_pose" and leg.kind in fpg.DELEGATED_KINDS
    gp = _module("dfd_gate_parity", "perf/bmk/gate_parity.py")
    assert any(leg.id.startswith(p) for p in gp.LEGS["diffdock"])


def test_the_verdict_reads_a_miss_as_a_gap_and_no_data_as_an_error():
    fpg = _module("dfd_full_parity_gate", "scripts/full_parity_gate.py")
    cell = {"floor_A": 2.0, "upstream_crystal_A": 1.0, "vs_upstream_A": 0.5,
            "crystal_A": 1.1, "over_floor": 0.25}
    v, detail = fpg._diffdock_pose_verdict({"gate": True, "complexes": {"7BJJ_TVW": cell}})
    assert v == "PASS" and "floor 2.0" in detail
    miss = dict(cell, vs_upstream_A=9.0, over_floor=4.5)
    assert fpg._diffdock_pose_verdict({"gate": False, "complexes": {"7BJJ_TVW": miss}})[0] == "GAP"
    assert fpg._diffdock_pose_verdict({"gate": False, "complexes": {}, "error": "x"})[0] == "ERROR"
