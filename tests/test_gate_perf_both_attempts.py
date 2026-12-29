"""gate_fanout.py judges a rerun perf leg per model on both attempts. The fixtures are the two real
`perf wh` logs of rel-e35f49f5b (2026-12-29): g110 read esmc-600m and pxdesign slow, g108 esmfold2-fast."""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate_fanout", REPO / "scripts" / "gate_fanout.py")
gf = importlib.util.module_from_spec(spec)
sys.modules["gate_fanout"] = gf
spec.loader.exec_module(gf)

LOGS = REPO / "tests" / "fixtures" / "gate_perf_both_attempts"
G110 = (LOGS / "rel-e35f49f5b_wh_g110.txt").read_text()
G108 = (LOGS / "rel-e35f49f5b_wh_g108.txt").read_text()
FLAPPED = ["esmfold2-fast -6.9% then -15.3%", "esmc-600m -33.3% then +8.9%", "pxdesign -17.2% then -2.7%"]


def _row(text, model, current, delta, verdict):
    """`text` with one table row's current, delta and verdict replaced, in perf_regression.py's columns."""
    lines = text.splitlines(keepends=True)
    i, = [i for i, ln in enumerate(lines) if gf.PERF_ROW.search(ln) and ln[:16].strip() == model]
    lines[i] = f"{lines[i][:43]}{current:>11}{delta:>10}{verdict:>10}\n"
    return "".join(lines)


def _gate(tmp_path, monkeypatch, *attempts):
    """The recorded perf result and VERDICT.md of a gate whose perf leg prints `attempts`, (log, rc) each."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(gf, "LOCAL_BLOCKS", tmp_path / "pc-state")
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    left = list(attempts)

    def fake_run(host, card, leg, rdir, f):
        text, rc = left.pop(0)
        f.write(text)
        return rc
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    host = gf.Host("g", {"arch": "wh", "card_type": "tt-galaxy-wh-l", "root": str(tmp_path)}, "c" * 40)
    host.read_lend = lambda: None
    host.marked_bad = lambda card: None
    host.card_dead = lambda card: None
    ledger = gf.Ledger(tmp_path / "ledger")
    ex = gf.make_executor("c" * 40, tmp_path, ledger, {("perf", "wh"): "k"}, "o")
    leg = gf.Leg("perf", ["PY"], "perf", timed=True)
    res, = gf.Gate({"wh": [leg]}, [(host, 1)], {("g", 1)}, ex, tmp_path).run()
    assert not left
    ok = gf.write_verdict(tmp_path, "c" * 40, ["wh"], [res])
    assert ok == (res["verdict"] == "PASS") == (ledger.get("k") is not None)
    return res, (tmp_path / "VERDICT.md").read_text()


def test_the_real_tables_are_read_whole():
    a, b = gf.perf_table(G110), gf.perf_table(G108)
    assert len(a) == len(b) == 22 and a.keys() == b.keys()
    assert a["esmc-300m-single"] == ("PASS", "+16.5%")     # its name runs into the metric column
    assert {m for m, (s, _) in a.items() if s != "PASS"} == {"esmc-600m", "pxdesign"}
    assert {m for m, (s, _) in b.items() if s != "PASS"} == {"esmfold2-fast"}


def test_disjoint_regressions_pass_and_are_reported_as_flapped(tmp_path, monkeypatch, capsys):
    res, md = _gate(tmp_path, monkeypatch, (G110, 1), (G108, 1))
    assert (res["verdict"], res["flapped"]) == ("PASS", FLAPPED)
    assert "FLAPPED: " in md and f"- perf wh: {', '.join(FLAPPED)}" in md
    note = f"perf wh judged on both attempts (perf.log, perf.1.log): PASS; flapped: {', '.join(FLAPPED)}"
    assert note in capsys.readouterr().out and note in Path(res["log"]).read_text()
    assert json.loads((tmp_path / "verdict.json").read_text())["results"][0]["flapped"] == FLAPPED


def test_a_clean_rerun_passes_and_still_names_what_flapped(tmp_path, monkeypatch):
    clean = _row(G108, "esmfold2-fast", "2.6", "-1.0%", "PASS")
    res, _ = _gate(tmp_path, monkeypatch, (G110, 1), (clean, 0))
    assert (res["verdict"], res["flapped"]) == ("PASS", FLAPPED[1:])


def test_the_same_model_twice_fails(tmp_path, monkeypatch):
    again = _row(G108, "esmc-600m", "45", "-28.7%", "FAIL")
    res, md = _gate(tmp_path, monkeypatch, (G110, 1), (again, 1))
    assert res["verdict"] == "FAIL" and "# Gate cccccccccccc: FAIL" in md
    assert res["flapped"] == [FLAPPED[0], FLAPPED[2]]
    assert "failed: esmc-600m -33.3% then -28.7%" in Path(res["log"]).read_text()


@pytest.mark.parametrize("current,verdict,state", [("FAILED", "FAIL", "UNMEASURED"),
                                                   ("2.05", "NO BASELINE", "NO BASELINE")])
def test_a_model_the_last_attempt_did_not_grade_fails(tmp_path, monkeypatch, current, verdict, state):
    last = _row(G108, "af2ig", current, "n/a", verdict)
    res, _ = _gate(tmp_path, monkeypatch, (G110, 1), (last, 1))
    assert res["verdict"] == "FAIL"
    assert f"failed: af2ig PASS then {state}" in Path(res["log"]).read_text()


def test_a_measure_failure_only_in_the_first_attempt_does_not_fail(tmp_path, monkeypatch):
    first = _row(G110, "af2ig", "FAILED", "n/a", "FAIL")
    assert _gate(tmp_path, monkeypatch, (first, 1), (G108, 1))[0]["verdict"] == "PASS"


def test_a_regression_is_not_excused_by_a_first_attempt_that_never_measured_the_model(tmp_path, monkeypatch):
    first = _row(G110, "esmfold2-fast", "FAILED", "n/a", "FAIL")
    assert _gate(tmp_path, monkeypatch, (first, 1), (G108, 1))[0]["verdict"] == "FAIL"


@pytest.mark.parametrize("first", ["", "##LEG-START 5\nTraceback\n", G110[:G110.index("pxdesign        designs/s")]],
                         ids=["empty", "no-table", "cut-table"])
def test_an_unreadable_first_table_leaves_the_last_verdict(tmp_path, monkeypatch, first):
    res, md = _gate(tmp_path, monkeypatch, (first, 1), (G108, 1))
    assert res["verdict"] == "FAIL" and "flapped" not in res and "FLAPPED" not in md


@pytest.mark.parametrize("last,rc", [("##LEG-START 5\nTraceback\n", 1), (G108, 124)], ids=["no-table", "timeout"])
def test_a_rerun_that_failed_for_another_reason_fails(tmp_path, monkeypatch, last, rc):
    assert _gate(tmp_path, monkeypatch, (G110, 1), (last, rc))[0]["verdict"] == "FAIL"
