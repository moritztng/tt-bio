"""The staged OpenDDE-v2 release surfaces apply cleanly to this tree, once, and name only measured numbers. Card-free."""
import importlib.util
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "docs/opendde-v2/release"
spec = importlib.util.spec_from_file_location("apply_surfaces", REL / "apply_surfaces.py")
aps = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aps)
CFG = json.loads((REL / "surfaces.json").read_text())

# The JapanFold and coworker anchors live in other repos; these lines are copied from them verbatim.
JF_SKILL = ("  Predict 3D biomolecular structures and binding affinity (Boltz-2, ESMFold-2,\n"
            "  OpenFold3, OpenBind-0, RoseTTAFold3, OpenDDE, Mol-1), score a binder you\n"
            "  binding constraints from this input format), and the OpenDDE family, `opendde`\n"
            "  (general protein-complex checkpoint) and `opendde-abag` (antibody-antigen\n"
            "  checkpoint), both protein-only with MSA on by default, no affinity, and `mol1`\n")
JF_CHANGELOG = "# Changelog\n\nChanges a caller can see.\n\n## 2026-11-10: ligands\n\n- one\n"
SW = 'FAMILIES = {\n    "opendde": ("OpenDDE", r"OpenDDE"), "rf3": ("RoseTTAFold3", r"RoseTTAFold-?3"),\n}\n'


def trees(tmp, registered=True):
    t, j, c = tmp / "tt", tmp / "jf", tmp / "cw"
    for f in ("README.md", "CHANGELOG.md", "NOTICE", "tt_bio/capabilities.py"):
        (t / f).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / f, t / f)
    cap = t / "tt_bio/capabilities.py"
    if registered:
        with open(cap, "a") as fh:
            fh.write('\n_PUBLIC = {"opendde-v2": None}\n')
    else:  # the live file registers the id; the negative control takes it out
        cap.write_text(cap.read_text().replace('"opendde-v2":', '"unregistered-id":'))
    (t / "docs").mkdir()
    for p, text in ((j / "clients/skill/SKILL.md", JF_SKILL), (j / "pages/docs/changelog.md", JF_CHANGELOG),
                    (c / "scripts/surface_watch.py", SW)):
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    (c / "state/biodeck/src").mkdir(parents=True)
    (c / "state/biodeck/src/extra_cells.json").write_text("{}\n")
    return {"ttbio": t, "japanfold": j, "coworker": c}


def snapshot(ts):
    return {p: p.read_text() for t in ts.values() for p in sorted(t.rglob("*")) if p.is_file()}


def test_applies_once_then_changes_nothing(tmp_path):
    ts = trees(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    changed, blocked, _ = aps.run(CFG, ts, state, apply=True, root=ROOT)
    assert not blocked, blocked
    assert len(changed) == 9, changed
    first = snapshot(ts)
    changed, blocked, _ = aps.run(CFG, ts, state, apply=True, root=ROOT)
    assert changed == [] and not blocked
    assert snapshot(ts) == first
    readme = (ts["ttbio"] / "README.md").read_text()
    assert readme.count("`opendde-v2`") >= 2 and "{" not in (ts["ttbio"] / "docs/opendde-v2.md").read_text()
    changelog = (ts["ttbio"] / "CHANGELOG.md").read_text()
    assert changelog.index("OpenDDE v2 (`--model opendde-v2`)") < changelog.index("## [0.")
    notice = (ts["ttbio"] / "NOTICE").read_text()
    assert notice.index("OpenDDE and OpenDDE v2") < notice.index("\nNot included")
    assert "OpenDDE, OpenDDE v2, Mol-1)" in (ts["japanfold"] / "clients/skill/SKILL.md").read_text()
    compile((ts["coworker"] / "scripts/surface_watch.py").read_text(), "surface_watch.py", "exec")


def test_unregistered_id_blocks_and_no_verdict_means_no_number(tmp_path):
    ts = trees(tmp_path, registered=False)
    changed, blocked, notes = aps.run(CFG, ts, tmp_path, apply=False, root=ROOT)
    assert [b for b in blocked if b.startswith("ttbio/capabilities")], blocked
    assert any("VERDICT" in n for n in notes)
    assert "x as many" not in aps.fields(CFG, tmp_path)["perf_sentence"]


def test_passing_verdict_fills_the_number_and_the_deck_cell(tmp_path):
    ts = trees(tmp_path)
    state = tmp_path / "state"
    state.mkdir()
    sizes = {s: {"b200": {}, "galaxy_wh": {"ratio": r}} for s, r in (("256", 3.41), ("512", 3.12), ("1024", 3.05))}
    (state / "VERDICT.json").write_text(json.dumps({"verdict": "PASS", "bar": 3.0, "sizes": sizes, "written": "t"}))
    changed, blocked, notes = aps.run(CFG, ts, state, apply=True, root=ROOT)
    assert not blocked and not any("VERDICT" in n for n in notes)
    assert "3.0x to 3.4x" in (ts["ttbio"] / "README.md").read_text()
    cells = json.loads((ts["coworker"] / "state/biodeck/src/extra_cells.json").read_text())
    assert cells["opendde-v2.galaxy_wh"]["ratio_by_tokens"]["512"] == 3.12
