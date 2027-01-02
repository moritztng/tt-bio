"""perf/spd/feed.py clamps an out-of-range grid prio into 3-8 instead of dropping the experiment."""
import importlib.util
import json
import os
import subprocess
import sys
import time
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


# The lend rule as ~/spd/galaxy/pool.sh has it (the names PROBE lifts), cut to what CI can run without the coworker repo.
POOL_SH = r"""#!/usr/bin/env bash
P=~/spd/pool
LEND_SKIP='(^|[-_])(openbind|openfold3|of3)'
RESERVE_ALSO=$(grep -vm1 '^#' $P/RESERVE_ALSO 2>/dev/null)
COLUMN='^2-spd-(orchestrator|deepcell|upperserved)-wh[0-9a-f]{9}-'
column_fits() { [[ $1 =~ $COLUMN ]] && { ! grep -qs '"by": "rel_wholebox"' $LEND/reserve || ! runs_here "$COLUMN"; }; }
runs_here() { find $P/running -name '*.sh' -mmin -300 2>/dev/null |
  while read -r j; do [ -e "$j.end" ] || { j=${j##*/}; echo "${j#*-c*-}"; }; done | grep -qE -- "$1"; }
lend_fits() { local b; b=$(basename "$1")
  if [ -n "$3" ]; then { [[ $b =~ $LEND_SKIP ]] || [[ $b == 0-* ]] || [[ -n $RESERVE_ALSO && $b =~ $RESERVE_ALSO ]] || column_fits "$b"; } \
    && [ $(($2 + $(job_cap "$1"))) -le $3 ]
  else ! [[ $b =~ $LEND_SKIP ]] && { [[ $b != 0-* ]] || [ $(job_cap "$1") -le 7200 ]; }; fi
}
"""


class Box:
    """A lend box under tmp_path: the real PROBE text runs against it, PLACE and WITHDRAW are recorded."""

    def __init__(self, tmp_path, chips, reserve_also="", pool_sh=POOL_SH):
        self.home = tmp_path / "box"
        lend = self.home / "japanfold/state/agent/lend"
        for d in (lend, self.home / "spd/pool/queue", self.home / "spd/pool/running", self.home / "spd/galaxy"):
            d.mkdir(parents=True)
        (self.home / "spd/galaxy/pool.sh").write_text(pool_sh)
        if reserve_also:
            (self.home / "spd/pool/RESERVE_ALSO").write_text(f"# dated\n{reserve_also}\n")
        for umd, hours in enumerate(chips):   # hours left on the reserve, None for a plain lend
            until = None if hours is None else int(time.time() + hours * 3600)
            (lend / f"{umd}.lent").write_text(json.dumps({"lent_at": 1, "recall_at": None, "reserved_until": until}))

    def probe(self, payload):
        r = subprocess.run([sys.executable, "-c", feed.PROBE], input=json.dumps(payload) + "\n", capture_output=True,
                           text=True, env=dict(os.environ, HOME=str(self.home)), check=True)
        return json.loads(r.stdout.splitlines()[-1])


def _feed(tmp_path, monkeypatch, box, name="x", cap=3600, n=4):
    """One feed pass over one lend box and a grid of `n` prio-3 cells: (names placed, reserved log lines, all lines)."""
    grids = tmp_path / "state/spd/grids"
    grids.mkdir(parents=True, exist_ok=True)
    exp = {"name": name, "prio": 3, "cap": cap, "axes": {"n": list(range(n))}, "done": ["/nonexistent/{n}"], "command": "echo {n}"}
    (grids / "r.yaml").write_text(yaml.safe_dump({"row": "spd-r", "experiments": [exp]}))
    placed = []

    def remote(ssh, script, payload, timeout=120):
        if script == feed.PROBE:
            return box.probe(payload)
        placed.extend(j["name"] for j in payload.get("jobs", []))

    monkeypatch.setattr(feed, "remote", remote)
    monkeypatch.setattr(feed, "pools", lambda root: {"112": {"name": "112", "ssh": "x", "kind": "galaxy", "arch": "wh", "lend": True}})
    monkeypatch.setattr(feed, "donors", lambda root: [])
    feed.main(["--root", str(tmp_path)])
    log = (tmp_path / "state/spd/feed/feed.log").read_text().splitlines()
    return placed, [m for m in log if " reserved " in m], log


def test_reserved_chips_refusing_a_cell_give_it_no_room(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, [4, 4]))
    assert placed == []
    assert len(said) == 1 and "4 cell(s)" in said[0] and "112 RESERVE_ALSO unset" in said[0]


def test_reserve_also_admits_the_cell(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, [4, 4], reserve_also="^3-spd-r-"))
    assert len(placed) == 4 and said == []


def test_reserve_too_short_for_the_cap(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, [1, 1], reserve_also="^3-spd-r-"), cap=7200)
    assert placed == [] and len(said) == 1


def test_room_counts_only_the_chips_that_admit_the_cell(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, [None, 4]))
    assert len(placed) == 2 and said == []   # depth 2 x the one plain chip


def test_openfold3_cell_has_room_on_reserved_chips_only(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, [None, 4]), name="openfold3")
    assert len(placed) == 2 and said == []
    placed, said, _ = _feed(tmp_path / "p", monkeypatch, Box(tmp_path / "p", [None, None]), name="openfold3")
    assert placed == [] and said == []   # refused by plain chips, not by a reserve


def test_empty_lend_pool_still_seeds(tmp_path, monkeypatch):
    placed, said, _ = _feed(tmp_path, monkeypatch, Box(tmp_path, []))
    assert len(placed) == 4 and said == []


def test_unreadable_rule_keeps_the_old_count_and_says_so(tmp_path, monkeypatch):
    placed, _, log = _feed(tmp_path, monkeypatch, Box(tmp_path, [4, 4], pool_sh="# no rule here\n"))
    assert len(placed) == 4 and any("lend rule unread" in m and "LEND_SKIP" in m for m in log)


@pytest.mark.parametrize("also,moved", [("", False), ("^3-spd-r-", True)])
def test_steal_needs_an_idle_chip_that_admits_the_cell(tmp_path, monkeypatch, also, moved):
    name = "3-spd-r-f-x-0.sh"
    c = {"name": name, "key": "spd-r/x/0", "cap": 3600, "body": "", "arch": "wh", "hosts": [], "requires": [], "done": []}
    # chip 0 is plain and busy, chip 1 reserved and idle
    box = Box(tmp_path, [None, 4], reserve_also=also)
    (box.home / "spd/pool/running/1-c0-3-other.sh").write_text("")
    b = box.probe({"kind": "galaxy", "lend": True, "paths": [], "sweep": False, "cells": [[name, 3600]]})
    assert [x["idle"] for x in b["chips"]] == [False, True] and b["free"] == 1
    b["fits"] = {u: set(v) for u, v in b["fits"].items()}
    a = {"jobs": {name: {"state": "queued", "age": feed.STEAL_S}}, "queued": 1}
    logs = []
    P = {n: {"kind": "galaxy", "arch": "wh", "name": n} for n in ("a", "b")}
    feed.steal([c], {}, {"a": a, "b": b}, P, "now", True, logs.append)
    assert bool(logs) == moved
