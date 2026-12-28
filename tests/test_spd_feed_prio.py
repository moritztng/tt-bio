"""perf/spd/feed.py clamps an out-of-range grid prio into 3-8 instead of dropping the experiment."""
import importlib.util
from pathlib import Path

import pytest

yaml = pytest.importorskip("yaml")
_spec = importlib.util.spec_from_file_location("spd_feed", Path(__file__).resolve().parents[1] / "perf/spd/feed.py")
feed = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(feed)


def _grid(tmp_path, prio):
    exp = {"name": "x", "arch": "wh", "prio": prio, "axes": {"n": [1]}, "done": ["/o/{n}"], "command": "echo {n}"}
    (tmp_path / "r.yaml").write_text(yaml.safe_dump({"row": "spd-r", "tier": "red", "experiments": [exp]}))
    logs = []
    return feed.cells(tmp_path, log=logs.append), logs


@pytest.mark.parametrize("prio,want", [(2, 3), (0, 3), (5, 5), (9, 8)])
def test_prio_clamped(tmp_path, prio, want):
    cells, _ = _grid(tmp_path, prio)
    assert [c["name"].split("-")[0] for c in cells] == [str(want)]


def test_non_numeric_prio_skipped(tmp_path):
    cells, logs = _grid(tmp_path, "high")
    assert cells == [] and "not a number" in logs[0]


def _fail(dur, rc="1", tail=""):
    return {"at": 1, "dur": dur, "rc": rc, "host": "qb1", "tail": tail}


def test_bringup_fails_are_not_the_cells():
    assert feed.own_fails([_fail(244), _fail(244, tail="RuntimeError: device bring-up failed the local-dispatch check")]) == []
    assert feed.own_fails([_fail(30, tail="_DispatchProbeTimeout: no result")]) == []


def test_real_fast_fails_still_count():
    fs = [_fail(50, tail="Traceback ... ValueError"), _fail(52, tail="Traceback ... ValueError")]
    own = feed.own_fails(fs)
    assert len(own) == 2 and sum(f["dur"] < feed.FAST_S for f in own) == 2


def test_orphan_ledger_entries_go_lost():
    P = {"qb1": {}, "qb2": {}}
    st = {"qb1": {"jobs": {"live-job": {}}}}
    ledger = {
        "kept": {"state": "queued", "host": "qb1", "name": "a"},
        "live": {"state": "running", "host": "qb1", "name": "live-job"},
        "gone": {"state": "queued", "host": "qb1", "name": "ghost"},
        "dark": {"state": "queued", "host": "zz", "name": "x"},
        "unprobed": {"state": "queued", "host": "qb2", "name": "y"},
        "done": {"state": "done", "host": "qb1", "name": "ghost2"},
    }
    feed.orphans_lost(ledger, {"kept"}, st, P)
    got = {k: v["state"] for k, v in ledger.items()}
    assert got == {"kept": "queued", "live": "running", "gone": "lost", "dark": "lost", "unprobed": "queued", "done": "done"}
