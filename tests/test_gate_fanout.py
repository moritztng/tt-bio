"""gate_fanout.py: leg split, result keys, reuse, scheduling and verdict, all card-free."""
import importlib.util
import json
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("gate_fanout", REPO / "scripts" / "gate_fanout.py")
gf = importlib.util.module_from_spec(spec)
sys.modules["gate_fanout"] = gf
spec.loader.exec_module(gf)

ROSTER = {"parity": ["esmc-300m", "boltzgen", "capacity"],
          "rg": ["boltz2", "boltzgen", "opendde-abag", "capacity", "nesso1", "rf3-1024aa",
                 "l1-budget", "size-ladder"],
          "ladder": ["boltz2", "rf3"], "capacity": ["boltz2"], "ceiling": ["boltz2"], "ux": ["boltz2"]}


@pytest.fixture(autouse=True)
def _no_real_bad_marks(tmp_path, monkeypatch):
    """Keep the bad-chip, feed-booking and lend checks off this machine's real ~/spd and ~/.coworker."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(gf, "LOCAL_BLOCKS", tmp_path / "pc-state")
    monkeypatch.setattr(gf, "BAD_MARKS", (f"{tmp_path}/locks/chip{{card}}.BAD",
                                          f"{tmp_path}/host-state/cardblock-{{host}}-{{card}}"))
    monkeypatch.setattr(gf, "CHIP_RECOVER", tmp_path / "no-chip-recover.py")
    monkeypatch.setattr(gf, "TT_CLASS", tmp_path / "no-tt-class")


def _legs():
    return gf.build_legs(ROSTER, ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"], 2)


def test_every_arm_becomes_a_leg_and_duplicates_of_parity_are_dropped():
    names = [lg.name for lg in _legs()]
    assert "rg:boltz2" in names and "rg:l1-budget" in names
    # covered by the parity gate's in-process call of the same release_gate runner
    for arm in gf.PARITY_COVERS_RG:
        assert f"rg:{arm}" not in names
    assert "rg:size-ladder" not in names
    assert {"ladder:boltz2", "ladder:rf3", "capacity:boltz2", "ceiling:boltz2", "ux:boltz2", "perf"} <= set(names)
    assert {"check", "packaging_smoke", "pytest_cpu"} <= set(names)


def test_pytest_shards_cover_every_file_exactly_once():
    shards = [lg for lg in _legs() if lg.family == "pytest_device"]
    files = [a for lg in shards for a in lg.argv if a.startswith("tests/") and a != gf.STALE_TEST]
    assert sorted(files) == ["tests/test_a.py", "tests/test_b.py", "tests/test_c.py"]


def test_pytest_leaves_the_abb3_staleness_test_to_record_abb3_only_when_the_gate_runs_it():
    for abb3 in (False, True):
        legs = gf.build_legs(ROSTER, ["tests/test_a.py"], 1, record_abb3=abb3)
        assert any(lg.name == gf.ABB3_LEG for lg in legs) is abb3
        assert all((gf.STALE_TEST in lg.argv) is abb3 for lg in legs if lg.family in gf.PYTEST)


def test_only_perf_is_timed_and_card_free_legs_take_no_card():
    legs = _legs()
    assert [lg.name for lg in legs if lg.timed] == ["perf"]
    assert {lg.name for lg in legs if not lg.card} == set(gf.CARD_FREE)


def test_select_globs():
    assert [lg.name for lg in gf.select(_legs(), ["rg:*"])] == ["rg:boltz2", "rg:l1-budget"]
    names = [lg.name for lg in gf.select(_legs(), ["!ladder:*", "!rg:l1-*"])]
    assert "rg:boltz2" in names and "perf" in names
    assert not [n for n in names if n.startswith("ladder:") or n == "rg:l1-budget"]


def test_select_rejects_a_pattern_that_matches_nothing():
    with pytest.raises(SystemExit, match="rg:nope"):
        gf.select(_legs(), ["rg:*", "rg:nope"])


def test_record_lever_legs_splice_into_a_copy_and_are_only_built_on_request():
    assert not [lg for lg in _legs() if lg.family == "record"]
    legs = [lg for lg in gf.build_legs(ROSTER, [], 1, "SDPA_FUSED_PADDED") if lg.family == "record"]
    assert [lg.name for lg in legs] == ["record:boltz2", "record:rf3"]
    h = gf.Host("h", {"arch": "wh", "card_type": "w", "lock": "/l{card}", "root": "/r"}, "a" * 40)
    cmd = h.command(legs[0], 3, "/o")
    assert "cp -r --no-preserve=mode docs/size_ladder_baseline.json docs/size_ladder_baseline.d /o/ && " in cmd
    assert "--size-ladder-baseline /o/size_ladder_baseline.json" in cmd
    assert "--size-ladder-record-lever SDPA_FUSED_PADDED" in cmd


def test_record_full_re_records_a_refused_model_and_splices_the_rest():
    legs = {lg.name: lg for lg in gf.build_legs(ROSTER, [], 1, "SDPA_FUSED_PADDED", "rf3")
            if lg.family == "record"}
    assert "--size-ladder-record" in legs["record:rf3"].argv
    assert "--size-ladder-record-lever" not in legs["record:rf3"].argv
    assert "--size-ladder-record-lever" in legs["record:boltz2"].argv
    only = [lg.name for lg in gf.build_legs(ROSTER, [], 1, "", "rf3") if lg.family == "record"]
    assert only == ["record:rf3"]
    with pytest.raises(SystemExit):
        gf.build_legs(ROSTER, [], 1, "", "nope")


def test_key_moves_with_code_env_card_and_argv_not_with_markdown(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], check=True,
                              capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.email", "t@t"), git("config", "user.name", "t")
    (tmp_path / "a.py").write_text("x = 1\n")
    (tmp_path / "README.md").write_text("one\n")
    git("add", "."), git("commit", "-qm", "1")
    c1 = gf.content_hash("HEAD", tmp_path)
    (tmp_path / "README.md").write_text("two\n")
    git("commit", "-qam", "2")
    assert gf.content_hash("HEAD", tmp_path) == c1          # docs-only commit: same key
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "t"\nversion = "0.1.0"\n')
    git("add", "."), git("commit", "-qm", "3")
    c3 = gf.content_hash("HEAD", tmp_path)
    assert c3 != c1
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "t"\nversion = "0.2.0"\n')
    git("commit", "-qam", "4")
    assert gf.content_hash("HEAD", tmp_path) == c3          # release version bump: same key
    (tmp_path / "pyproject.toml").write_text('[project]\nname = "t"\nversion = "0.2.0"\ndeps = 1\n')
    git("commit", "-qam", "5")
    assert gf.content_hash("HEAD", tmp_path) != c3          # any other pyproject change: new key
    (tmp_path / "a.py").write_text("x = 2\n")
    git("commit", "-qam", "6")
    assert gf.content_hash("HEAD", tmp_path) != c1          # code change: new key
    c6 = gf.content_hash("HEAD", tmp_path)
    perf = tmp_path / "perf"
    perf.mkdir()
    (perf / "gate.txt").write_text("RECORDED-AT: abcdef1 scripts/x.py\n1.0 s\n")
    git("add", "."), git("commit", "-qm", "7")
    assert gf.content_hash("HEAD", tmp_path) == c6          # a re-recorded measurement: same key
    (perf / "data.txt").write_text("fixture\n")
    git("add", "."), git("commit", "-qm", "8")
    assert gf.content_hash("HEAD", tmp_path) != c6          # any other perf/ file: new key
    c8, l8 = gf.content_hash("HEAD", tmp_path), gf.baseline_hash("HEAD", "ladder", tmp_path)
    b8, o8 = (gf.baseline_hash("HEAD", "ladder", tmp_path, model=m) for m in ("boltz2", "other"))
    p8 = gf.baseline_hash("HEAD", "perf", tmp_path)
    (tmp_path / "docs" / "size_ladder_baseline.d").mkdir(parents=True)
    (tmp_path / "docs" / "size_ladder_baseline.d" / "boltz2.json").write_text("{}\n")
    git("add", "."), git("commit", "-qm", "9")
    assert gf.content_hash("HEAD", tmp_path) == c8          # a re-recorded baseline: same code key,
    assert gf.baseline_hash("HEAD", "ladder", tmp_path) != l8  # a new key for the ladder legs only
    assert gf.baseline_hash("HEAD", "perf", tmp_path) == p8
    assert gf.baseline_hash("HEAD", "ladder", tmp_path, model="boltz2") != b8   # that model's leg reruns,
    assert gf.baseline_hash("HEAD", "ladder", tmp_path, model="other") == o8    # another model's does not
    assert gf.content_hash("HEAD", tmp_path, baselines=True) != c8
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts" / "gate_fanout.py").write_text("# runner fix\n")
    git("add", "."), git("commit", "-qm", "10")
    assert gf.content_hash("HEAD", tmp_path) == c8          # a fix to this runner: same key
    (tmp_path / "scripts" / "flock_first.sh").write_text("# how a leg waits for its card\n")
    git("add", "."), git("commit", "-qm", "10b")
    assert gf.content_hash("HEAD", tmp_path) == c8          # so is a fix to the card wait,
    assert gf.content_hash("HEAD", tmp_path, runner=gf.RUNNER_FILES_0) != c8  # once part of the key

    (tmp_path / "tests").mkdir()
    (tmp_path / "tests" / "test_only_pytest.py").write_text("def test_a(): pass\n")
    (tmp_path / "tests" / "test_loaded.py").write_text("def test_b(): pass\n")
    (tmp_path / "scripts" / "gate.py").write_text("load('tests/test_loaded.py')\n"
                                                  "# covered by tests/test_only_pytest.py\n")
    (tmp_path / "scripts" / "run.sh").write_text("pytest tests/test_only_pytest.py\n")
    git("add", "."), git("commit", "-qm", "11")
    c11 = gf.content_hash("HEAD", tmp_path)
    t11 = gf.tests_hash("HEAD", "pytest_device", tmp_path)
    assert gf.test_only("HEAD", tmp_path) == {"tests/test_only_pytest.py"}
    assert gf.tests_hash("HEAD", "parity", tmp_path) == ""
    (tmp_path / "tests" / "test_only_pytest.py").write_text("def test_a(): assert 1\n")
    git("commit", "-qam", "12")
    assert gf.content_hash("HEAD", tmp_path) == c11         # a test fix: same code key,
    assert gf.tests_hash("HEAD", "pytest_device", tmp_path) != t11  # the pytest legs rerun
    assert gf.content_hash("HEAD", tmp_path, tests=True) != gf.content_hash("HEAD~", tmp_path, tests=True)
    (tmp_path / "tests" / "test_loaded.py").write_text("def test_b(): assert 1\n")
    git("commit", "-qam", "13")
    assert gf.content_hash("HEAD", tmp_path) != c11         # a test a gate script loads is code

    leg = _legs()[3]
    k = gf.leg_key(c1, "env", "p150a", leg)
    assert k == gf.leg_key(c1, "env", "p150a", leg, "", "")   # an empty input keeps the old key
    assert k == gf.leg_key(c1, "env", "p150a", leg)
    assert k != gf.leg_key(c1, "env2", "p150a", leg)
    assert k != gf.leg_key(c1, "env", "tt-galaxy-wh-l", leg)
    other = gf.Leg(leg.name, leg.argv + ["--seeds", "1"], leg.family)
    assert k != gf.leg_key(c1, "env", "p150a", other)


def test_a_ladder_key_sees_only_its_own_card_types_rows(tmp_path):
    def git(*a):
        subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True)
    frag = tmp_path / "docs" / "size_ladder_baseline.d" / "nesso1.json"
    frag.parent.mkdir(parents=True)

    def write(cards):
        frag.write_text(json.dumps({"cards": cards}))
        git("add", "."), git("commit", "-qm", "x")
    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    bh = {"p150a": {"host_threads": 2, "models": {"nesso1": {"256": 1}}}}
    write({**bh, "wh": {"host_threads": 2, "models": {"nesso1": {"256": 2}}}})
    key = lambda cards, model="nesso1": gf.baseline_hash("HEAD", "ladder", tmp_path, model=model, cards=cards)
    b1, w1, blob1 = key(("p150a", "p300c")), key(("wh",)), gf.baseline_hash("HEAD", "ladder", tmp_path, model="nesso1")
    write({**bh, "wh": {"host_threads": 2, "models": {"nesso1": {"256": 3}}}})       # a WH re-record
    assert key(("p150a", "p300c")) == b1                                             # BH legs reuse
    assert key(("wh",)) != w1                                                        # WH legs rerun
    assert gf.baseline_hash("HEAD", "ladder", tmp_path, model="nesso1") != blob1     # the blob moved
    write({"p150a": {"host_threads": 4, "models": bh["p150a"]["models"]}, "wh": {}})
    assert key(("p150a", "p300c")) != b1                                             # the cap is read too


def test_a_commit_with_the_same_dependencies_installs_the_last_gated_resolution(tmp_path):
    led = gf.Ledger(tmp_path)
    assert led.pins("a" * 40, "spec1") is None                  # nothing recorded: resolve from PyPI
    led.save_pins("a" * 40, "spec1", {"venv": "beartype==0.23.0\n"})
    led.save_pins("a" * 40, "spec1", {"venv": "beartype==0.23.1\n"})   # the first resolution stays
    assert led.pins("b" * 40, "spec1") == {"venv": "beartype==0.23.0\n"}
    assert led.pins("b" * 40, "spec2") is None                  # a dependency changed: resolve again
    assert led.pins("a" * 40, "spec2") == {"venv": "beartype==0.23.0\n"}   # its own, whatever the spec
    assert not led.shas()                                       # the pins are not ledger rows


def test_dep_spec_changes_when_gate_host_prep_changes(tmp_path):
    r = tmp_path / "repo"
    r.mkdir()
    git = lambda *a: subprocess.run(["git", "-C", str(r), *a], check=True, capture_output=True, text=True).stdout.strip()
    git("init", "-q")
    git("config", "user.name", "t")
    git("config", "user.email", "t@t")
    (r / "pyproject.toml").write_text('name = "tt-bio"\nversion = "0.1.0"\n')
    (r / "scripts").mkdir()
    (r / "scripts" / "gate_host_prep.sh").write_text('"$UV" pip install "$WHL[tenstorrent,test]"\n')
    git("add", ".")
    git("commit", "-q", "-m", "a")
    s1 = git("rev-parse", "HEAD")
    (r / "pyproject.toml").write_text('name = "tt-bio"\nversion = "0.2.0"\n')
    git("commit", "-q", "-am", "bump version only")
    s2 = git("rev-parse", "HEAD")
    (r / "scripts" / "gate_host_prep.sh").write_text('"$UV" pip install "$WHL[tenstorrent,test,eval]"\n')
    git("commit", "-q", "-am", "add eval extra")
    s3 = git("rev-parse", "HEAD")
    assert gf.dep_spec(s1, r) == gf.dep_spec(s2, r)
    assert gf.dep_spec(s2, r) != gf.dep_spec(s3, r)


def test_env_hash_ignores_order_only():
    a = {"python": "3.12.1", "dists": ["ttnn==0.68.0", "torch==2.13.0"]}
    b = {"python": "3.12.1", "dists": ["ttnn==0.68.0", "torch==2.13.0"]}
    c = {"python": "3.12.1", "dists": ["ttnn==0.67.4", "torch==2.13.0"]}
    assert gf.env_hash(a) == gf.env_hash(b) != gf.env_hash(c)


def test_parity_blocked_is_not_a_failure_but_a_scored_gap_is():
    leg = next(lg for lg in _legs() if lg.family == "parity")
    blocked = {"legs": [{"verdict": "BLOCKED-REF-REGEN-NEEDED"}]}
    assert gf.classify(leg, 1, blocked) == "BLOCKED"
    assert gf.classify(leg, 1, {"legs": [{"verdict": "GAP"}]}) == "FAIL"
    assert gf.classify(leg, 0, {"legs": [{"verdict": "PASS"}]}) == "PASS"
    assert gf.classify(leg, 1, None) == "FAIL"


def test_capacity_size_guard_refusal_passes_only_when_the_baseline_records_it():
    leg = next(lg for lg in _legs() if lg.family == "capacity")
    refused = {"model": "opendde", "verdict": "FAIL", "mechanism": "size_guard"}
    report = {"counts": {"fail_like": 1}, "coverage_gaps": [], "results": [refused]}
    recorded = {"opendde": {"verdict": "FAIL", "mechanism": "size_guard"}}
    assert gf.classify(leg, 1, report, recorded) == "PASS"
    assert gf.classify(leg, 1, report, {}) == "FAIL"
    assert gf.classify(leg, 1, report, None) == "FAIL"
    oom = {**refused, "mechanism": "dram_oom"}
    assert gf.classify(leg, 1, {**report, "results": [oom]}, recorded) == "FAIL"
    assert gf.classify(leg, 1, {**report, "coverage_gaps": ["x"]}, recorded) == "FAIL"


def test_a_dropped_ssh_connection_is_not_a_leg_result():
    assert gf.SSH_LOST.search("# leg\nssh: connect to host 192.168.178.70 port 22: No route to host\n")
    assert gf.SSH_LOST.search("Timeout, server 192.168.178.70 not responding.\n")
    # the keepalive timeout lands on the leg's half-written line (rel-72875f231 pytest_device:1/4 bh)
    assert gf.SSH_LOST.search("....... [ 79%]\n.......Timeout, server tt-quietbox not responding.\n")
    assert gf.SSH_LOST.search("ssh_dispatch_run_fatal: Connection to 192.168.178.70 port 22: Broken pipe\n")
    assert gf.SSH_LOST.search("cannot queue /q/0-x.sh:\nConnection closed by UNKNOWN port 65535\n")
    assert not gf.SSH_LOST.search("FAILED tests/test_x.py::test_ssh_connect_to_host\n")


def test_a_full_disk_is_not_a_leg_result():
    assert gf.DISK_FULL.search("mkdir: cannot create directory '/x': No space left on device\n")
    assert gf.DISK_FULL.search("OSError: [Errno 28] No space left on device: '/tmp/x'\n")
    assert not gf.DISK_FULL.search("RuntimeError: Out of Memory: Not enough space to allocate\n")


def test_a_refused_card_reset_is_matched_from_release_gates_own_words():
    assert gf.CARD_STUCK.search((REPO / "scripts/release_gate.py").read_text())


def test_a_record_leg_returns_the_entry_it_recorded_not_the_staged_copy():
    staged = {"cards": {"p150a": {"recorded": "old", "models": {"m": 1}},
                        "p300c": {"recorded": "old", "models": {"m": 2}}}}
    written = {"cards": {"p150a": {"recorded": "x", "models": {}},
                         "p300c": {"recorded": "new", "host_threads": 5, "models": {"m": 3}}}}
    frag = json.loads(gf.record_fragment(json.dumps(staged), json.dumps(written), "p300c", "m"))
    assert frag["cards"]["p300c"] == written["cards"]["p300c"]
    assert frag["cards"]["p150a"] == staged["cards"]["p150a"]
    assert gf.record_fragment(json.dumps(staged), json.dumps(written), "p150a", "m") is None
    # A model's first record has no old file; an empty or absent new entry still fails.
    first = json.loads(gf.record_fragment("", json.dumps({"format": 1, **written}), "p300c", "m"))
    assert first == {"format": 1, "cards": {"p300c": written["cards"]["p300c"]}}
    assert gf.record_fragment("", json.dumps(written), "p150a", "m") is None
    assert gf.record_fragment("", json.dumps({"cards": {}}), "p300c", "m") is None


def test_a_contended_card_is_not_a_leg_result():
    assert gf.CONTENDED.search("[pxdesign] measurement error: design [pxdesign] rep 2/3 exited 75 after 123s: "
                               "device contention, nothing ran: physical card 3 on tt-quietbox is in use\n")
    assert gf.CONTENDED.search("waited 120s. Refusing to open it concurrently (would wedge)\n")
    assert gf.CONTENDED.search("tt-quietbox2:1 is leased by worker:some-row (pid 2262127). Nothing was "
                               "measured. Wait for the card, or point --workers at a free one; do NOT reset it.\n")
    assert gf.CONTENDED.search("# esmfold2-cocrystal: device contention, nothing ran: tt_bio.device_lease.DeviceInUseError\n")
    assert not gf.CONTENDED.search("GATE FAIL — regressed beyond ±15%: boltzgen\n")


def test_a_ladder_group_no_board_of_an_arch_walks_is_not_planned_there():
    roster = {"rungs": {"tt-galaxy-wh-l": {"v": [256, 1536], "m": [256, 1152]},
                        "p150a": {"v": [], "m": [256, 1152]}, "*": {"v": [], "m": [256]}}}
    wh_only = gf.Leg("ladder:v@256-768", [], "ladder", rungs=(256,))
    p150a_only = gf.Leg("ladder:m@1152-1280", [], "ladder", rungs=(1152,))
    assert gf.arch_walks(roster, {"tt-galaxy-wh-l"}, wh_only)
    assert not gf.arch_walks(roster, {"p150a", "p300c"}, wh_only)
    # qb2's p300c alone does not walk it, but hosts.json lists a p150a: still owed when that is dark.
    assert gf.arch_walks(roster, {"p150a", "p300c"}, p150a_only)
    assert gf.arch_walks({}, {"p150a"}, gf.Leg("ladder:v", [], "ladder"))


def _host(name, arch, tmp_path):
    return gf.Host(name, {"arch": arch, "card_type": arch, "root": str(tmp_path)}, "f" * 40)


def test_scheduler_runs_every_leg_once_per_arch_and_timed_legs_alone(tmp_path):
    bh, wh = _host("qb1", "bh", tmp_path), _host("g", "wh", tmp_path)
    legs = [lg for lg in _legs() if lg.card]
    todo = {"bh": list(legs), "wh": list(legs)}
    live = {"bh": set(), "wh": set()}
    mu = threading.Lock()
    violations = []

    def execute(host, card, leg):
        with mu:
            if leg.timed and live[host.arch]:
                violations.append(("timed leg started beside", set(live[host.arch])))
            if any(n == "perf" for n in live[host.arch]):
                violations.append(("leg started beside timed", leg.name))
            if gf.out_group(leg.name) in {gf.out_group(n) for n in live[host.arch]}:
                violations.append(("leg started beside its output dir's other writer", leg.name))
            live[host.arch].add(leg.name)
        time.sleep(0.01)
        with mu:
            live[host.arch].discard(leg.name)
        return {"leg": leg.name, "arch": host.arch, "verdict": "PASS", "worker": f"{host.name}:{card}"}

    workers = [(bh, 0), (bh, 1), (bh, 3), (wh, 5), (wh, 6)]
    res = gf.Gate(todo, workers, {("qb1", 3), ("g", 6)}, execute, tmp_path).run()
    assert not violations
    got = sorted((r["leg"], r["arch"]) for r in res)
    assert got == sorted((lg.name, a) for lg in legs for a in ("bh", "wh"))
    perf = [r for r in res if r["leg"] == "perf"]
    assert {r["worker"] for r in perf} == {"qb1:3", "g:6"}
    assert (tmp_path / "results.jsonl").read_text().count("\n") == len(res)


def test_a_models_fast_arm_shares_its_output_dir():
    assert gf.out_group("rg:esmfold2-fast") == gf.out_group("rg:esmfold2")
    assert gf.out_group("rg:esmfold2") != gf.out_group("ux:esmfold2")
    assert gf.out_group("rg:protenix-v1") == gf.out_group("rg:protenix-v2")
    assert gf.out_group("rg:opendde") != gf.out_group("rg:opendde-abag")


def test_legs_sharing_an_output_dir_never_overlap_on_one_host(tmp_path):
    host = _host("g", "wh", tmp_path)
    legs = [gf.Leg(n, [], "rg") for n in ("rg:esmfold2", "rg:esmfold2-fast", "rg:boltz2")]
    spans = {}

    def execute(h, card, leg):
        t0 = time.monotonic()
        time.sleep(0.05)
        spans[leg.name] = (t0, time.monotonic())
        return {"leg": leg.name, "arch": h.arch, "verdict": "PASS", "worker": f"g:{card}"}

    res = gf.Gate({"wh": legs}, [(host, 0), (host, 1), (host, 2)], set(), execute, tmp_path).run()
    assert len(res) == 3
    (a0, a1), (b0, b1) = spans["rg:esmfold2"], spans["rg:esmfold2-fast"]
    assert a1 <= b0 or b1 <= a0


def test_verdict_counts_reused_and_blocked_as_pass_and_fails_on_any_fail(tmp_path):
    rows = [{"leg": "rg:boltz2", "arch": "bh", "verdict": "PASS", "wall_s": 600, "worker": "qb1:0"},
            {"leg": "rg:boltz2", "arch": "wh", "verdict": "REUSED", "evidence": "g:5 x"},
            {"leg": "parity:x", "arch": "bh", "verdict": "BLOCKED", "wall_s": 1, "worker": "qb1:1"},
            {"leg": "parity:x", "arch": "wh", "verdict": "PASS", "wall_s": 1, "worker": "g:6"},
            {"leg": "check", "arch": "any", "verdict": "PASS", "wall_s": 9, "worker": "qb1:None"}]
    assert gf.write_verdict(tmp_path, "a" * 40, ["bh", "wh"], rows)
    md = (tmp_path / "VERDICT.md").read_text()
    assert md.startswith("# Gate aaaaaaaaaaaa: PASS") and "REUSED (g:5 x)" in md
    rows.append({"leg": "ux:boltz2", "arch": "wh", "verdict": "FAIL", "wall_s": 1, "worker": "g:5"})
    assert not gf.write_verdict(tmp_path, "a" * 40, ["bh", "wh"], rows)
    assert json.loads((tmp_path / "verdict.json").read_text())["pass"] is False


def test_ledger_roundtrip_and_history_takes_the_latest_wall(tmp_path):
    led = gf.Ledger(tmp_path / "l")
    assert led.get("k") is None
    led.put("k", {"verdict": "PASS", "leg": "ux:boltz2", "wall_s": 100, "ended": "2026-10-09T01:00:00Z"})
    led.put("j", {"verdict": "PASS", "leg": "ux:boltz2", "wall_s": 300, "ended": "2026-10-09T02:00:00Z"})
    assert led.get("k")["wall_s"] == 100
    assert led.history() == {"ux:boltz2": 300}
    led.put("w", {"verdict": "PASS", "leg": "ladder:opendde", "arch": "wh", "wall_s": 14231, "ended": "2026-10-09T01:00:00Z"})
    led.put("b", {"verdict": "PASS", "leg": "ladder:opendde", "arch": "bh", "wall_s": 4342, "ended": "2026-10-09T03:00:00Z"})
    assert led.history("wh")["ladder:opendde"] == 14231 and led.history("bh")["ladder:opendde"] == 4342
    assert led.history()["ladder:opendde"] == 4342 and led.history("wh")["ux:boltz2"] == 300  # no arch: every arch


def test_a_first_host_takes_its_card_through_flock_first():
    h = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": "/r", "first": True,
                        "lock": "/l/card{card}.lock"}, "a" * 40)
    leg = next(lg for lg in _legs() if lg.family == "parity")
    assert "bash scripts/flock_first.sh /l/card3.lock env " in h.command(leg, 3, "/t/out/x")


def test_flock_first_runs_ahead_of_a_waiter_and_continues_it_after_the_grace(tmp_path):
    """A holder, then a foreign waiter, then the gate leg: the gate leg runs second, the waiter
    is stopped meanwhile and continued once the grace passes with the card free."""
    lock, order = tmp_path / "card.lock", tmp_path / "order"
    lock.touch()
    holder = subprocess.Popen(["flock", str(lock), "sleep", "3"])
    time.sleep(0.3)
    foreign = subprocess.Popen(["flock", str(lock), "sh", "-c", f"echo foreign >> {order}"])
    time.sleep(0.3)
    gate = subprocess.Popen(["bash", str(REPO / "scripts" / "flock_first.sh"), str(lock),
                             "sh", "-c", f"echo gate >> {order}"], env={"FLOCK_FIRST_GRACE": "1", "PATH": "/usr/bin:/bin"})
    time.sleep(1.5)
    assert Path(f"{lock}.gate-stopped").read_text().split() == [str(foreign.pid)]
    assert gate.wait(10) == 0 and holder.wait(10) == 0 and foreign.wait(15) == 0
    assert order.read_text().split() == ["gate", "foreign"]
    assert Path(f"{lock}.gate-stopped").read_text() == ""


def test_flock_first_never_stops_another_gates_wait(tmp_path):
    """Two gates on one card stopping each other's waits would both stay frozen."""
    lock = tmp_path / "card.lock"
    lock.touch()
    holder = subprocess.Popen(["flock", str(lock), "sleep", "3"])
    time.sleep(0.3)
    other = subprocess.Popen(["bash", "-c", f'exec -a gate_fanout-wait flock -w 20 {lock} true'])
    time.sleep(0.3)
    gate = subprocess.Popen(["bash", str(REPO / "scripts" / "flock_first.sh"), str(lock), "true"],
                            env={"FLOCK_FIRST_GRACE": "1", "PATH": "/usr/bin:/bin"})
    time.sleep(1.5)
    assert not Path(f"{lock}.gate-stopped").exists() or Path(f"{lock}.gate-stopped").read_text() == ""
    assert holder.wait(10) == 0 and gate.wait(10) == 0 and other.wait(20) == 0

def test_flock_first_continues_its_waiters_when_the_leg_is_sigkilled(tmp_path):
    """A leg killed by SIGKILL or a timeout runs no exit trap; its waiters must not stay stopped."""
    lock = tmp_path / "card.lock"
    lock.touch()
    holder = subprocess.Popen(["flock", str(lock), "sleep", "2"])
    time.sleep(0.3)
    foreign = subprocess.Popen(["flock", str(lock), "true"])
    time.sleep(0.3)
    gate = subprocess.Popen(["bash", str(REPO / "scripts" / "flock_first.sh"), str(lock), "sleep", "60"],
                            env={"FLOCK_FIRST_GRACE": "1", "PATH": "/usr/bin:/bin"}, start_new_session=True)
    time.sleep(3)
    os.killpg(gate.pid, signal.SIGKILL)
    gate.wait(5)                                  # a zombie still answers kill -0
    assert holder.wait(10) == 0 and foreign.wait(15) == 0


def test_flock_first_continues_its_waiters_while_an_ordinary_waiter_holds_the_card(tmp_path):
    """qb1 10-10: a process that queued after the stop pass took the card during the grace, the
    reaper read that as a gate leg and left 64 waiters stopped for up to 9 h."""
    lock = tmp_path / "card.lock"
    lock.touch()
    holder = subprocess.Popen(["flock", str(lock), "sleep", "2"])
    time.sleep(0.3)
    foreign = subprocess.Popen(["flock", str(lock), "true"])
    time.sleep(0.3)
    assert subprocess.run(["bash", str(REPO / "scripts" / "flock_first.sh"), str(lock), "true"],
                          env={"FLOCK_FIRST_GRACE": "1", "PATH": "/usr/bin:/bin"}).returncode == 0
    late = subprocess.Popen(["flock", str(lock), "sleep", "3"])
    assert holder.wait(10) == 0 and late.wait(10) == 0 and foreign.wait(15) == 0


def test_flock_first_frees_the_card_when_its_leg_ends(tmp_path):
    """The grace keeps paused waiters paused; it must not keep the card locked."""
    lock = tmp_path / "card.lock"
    lock.touch()
    assert subprocess.run(["bash", str(REPO / "scripts" / "flock_first.sh"), str(lock), "true"],
                          env={"FLOCK_FIRST_GRACE": "5", "PATH": "/usr/bin:/bin"}).returncode == 0
    assert subprocess.run(["flock", "-n", str(lock), "true"]).returncode == 0

def test_an_ab_pass_rerecords_only_the_cells_the_reference_measured():
    old = {"note": "seed 0.6.2", "date": "2026-08-01", "value": 1.0}
    tree = {"cards": {"p150a": {"machines": {"qb1": {"note": "seed 0.6.2", "date": "2026-08-01",
                                                     "models": {"boltz2": old, "nesso1": old}}}},
                      "tt-galaxy-wh-l": {"machines": {"g": {"note": "wh seed", "models": {"x": old}}}}}}
    ab = {"note": "A/B reference for /r/trees/x, same card and session", "date": "2026-10-10", "value": 2.0}
    ref = {"cards": {"p150a": {"machines": {"qb1": {**ab, "models": {"boltz2": ab}},
                                            "pc": {"note": "pc", "models": {"boltz2": old}}}}}}
    out = json.loads(gf.rerecorded(json.dumps(tree), json.dumps(ref), "re-recorded"))
    qb1 = out["cards"]["p150a"]["machines"]["qb1"]
    assert qb1["models"]["boltz2"]["value"] == 2.0 and qb1["models"]["boltz2"]["note"] == "re-recorded"
    assert qb1["models"]["nesso1"] == old and qb1["note"] == "re-recorded" and qb1["date"] == "2026-10-10"
    assert "pc" not in out["cards"]["p150a"]["machines"]
    assert out["cards"]["tt-galaxy-wh-l"] == tree["cards"]["tt-galaxy-wh-l"]


def test_perf_against_runs_the_timed_leg_against_the_last_release_tree():
    h = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": "/r", "perf_against": "v0.13.1",
                        "lock": "/l/card{card}.lock"}, "a" * 40)
    perf = next(lg for lg in _legs() if lg.family == "perf")
    assert h.leg(perf).argv[-2:] == ["--against", "/r/trees/v0.13.1"]
    ladder = next(lg for lg in _legs() if lg.family == "ladder")
    gf.ladder_ab.cache_clear()
    assert "--size-ladder-against" not in h.leg(ladder).argv   # "a" * 40 is no commit with the flag
    h = gf.Host("qb1", {**h.cfg}, gf._commit("HEAD", gf.REPO))
    assert h.leg(ladder).argv[-2:] == ["--size-ladder-against", "/r/trees/v0.13.1"]
    assert "--against" not in h.leg(next(lg for lg in _legs() if lg.family == "parity")).argv


def test_a_dropped_ssh_handshake_is_retried_not_recorded(monkeypatch):
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        err = "kex_exchange_identification: Connection closed by remote host" if len(calls) < 3 else ""
        return subprocess.CompletedProcess(argv, 255 if err else 0, "ok", err)
    monkeypatch.setattr(gf.subprocess, "run", run)
    monkeypatch.setattr(gf.time, "sleep", lambda s: None)
    h = gf.Host("g108", {"ssh": "10.0.0.8", "arch": "wh", "card_type": "x", "root": "/r"}, "a" * 40)
    assert h.ssh("true", capture_output=True).returncode == 0 and len(calls) == 3


def test_an_ssh_timeout_is_retried_and_never_raises(monkeypatch):
    """qb1 off the LAN timed out a report fetch; the exception killed the worker thread and four
    BH parity legs were never recorded (rel-59c374cf7-b, 10-10)."""
    calls = []

    def run(argv, **kw):
        calls.append(argv)
        if len(calls) < 3:
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        return subprocess.CompletedProcess(argv, 0, "{}", "")
    monkeypatch.setattr(gf.subprocess, "run", run)
    monkeypatch.setattr(gf.time, "sleep", lambda s: None)
    h = gf.Host("qb1", {"ssh": "qb1", "arch": "bh", "card_type": "p", "root": "/r"}, "a" * 40)
    assert h.ssh("cat r", capture_output=True, timeout=1).stdout == "{}" and len(calls) == 3
    calls.clear()

    def dark(argv, **kw):
        calls.append(argv)
        raise subprocess.TimeoutExpired(argv, 1)
    monkeypatch.setattr(gf.subprocess, "run", dark)
    assert h.ssh("cat r", capture_output=True, timeout=1).returncode == 255 and len(calls) == 6


def test_every_family_has_a_budget_and_an_expectation():
    for lg in _legs():
        assert lg.budget > 0 and lg.family in gf.EXPECT


def test_a_leg_known_to_need_longer_than_its_budget_gets_more_and_a_resume_after_a_timeout_does_too():
    hist = {"record:rf3@tt-galaxy-wh-l": 3000, "ladder:opendde": 15087}
    prior = [{"leg": "record:rf3@tt-galaxy-wh-l", "rc": gf.TIMED_OUT, "wall_s": 14442},
             {"leg": "record:boltz2@p150a", "rc": 1, "wall_s": 20000}]   # a failure, not a timeout
    known = gf.known_walls(hist, prior)
    assert known == {"record:rf3@tt-galaxy-wh-l": 14442, "ladder:opendde": 15087}
    leg = gf.Leg("record:rf3@tt-galaxy-wh-l", [], "record", known_s=known["record:rf3@tt-galaxy-wh-l"])
    assert leg.budget == round(gf.BUDGET_X * 14442) > gf.BUDGET["record"]
    assert gf.Leg("record:nesso1@p300c", [], "record", known_s=249).budget == gf.BUDGET["record"]


def test_command_pins_card_under_its_flock_and_substitutes_placeholders(tmp_path):
    h = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": "/r",
                        "lock": "/l/card{card}.lock", "env": {"ESM_ROOT": "/esm"},
                        "pythonpath_extra": ["/bc2"]}, "a" * 40)
    leg = next(lg for lg in _legs() if lg.family == "parity")
    cmd = h.command(leg, 2, "/t/out/x")
    assert "flock /l/card2.lock" in cmd and "TT_VISIBLE_DEVICES=2" in cmd
    assert "PYTHONPATH=/r/trees/aaaaaaaaaaaa:/bc2" in cmd and "ESM_ROOT=/esm" in cmd
    assert "localhost:2" in cmd and "/t/out/x/report.json" in cmd
    assert "RELEASE_GATE_SIZE_WORKDIR=/t/out/x/sizegate-work" in cmd
    assert "/r/venv-aaaaaaaaaaaa/bin/python scripts/full_parity_gate.py" in cmd
    toks = shlex.split(h.command(next(lg for lg in _legs() if lg.name == "pytest_cpu"), None, "/t/out/y"))
    free = toks[toks.index("setsid") + 4]          # setsid -w bash -c <attempt>
    assert "flock" not in free and "TT_VISIBLE_DEVICES='' " in free
    assert "/r/venv312-aaaaaaaaaaaa/bin/python -m pytest" in free
    bc2 = h.command(next(lg for lg in _legs() if lg.family == "bc2"), 1, "/t/out/z")
    assert "PYTHONPATH=/bc2 " in bc2 and "/r/trees" not in bc2.split("&&")[-1].split("bash -c")[0]


def test_a_rerun_ends_the_attempt_it_replaces(tmp_path):
    """A dropped connection leaves the remote attempt waiting on the card; the rerun must end
    it, leg and all, or the leg runs twice into one directory."""
    tree = tmp_path / "trees" / ("a" * 12)
    (tree / "scripts").mkdir(parents=True)
    (tree / "scripts" / "flock_first.sh").write_text((REPO / "scripts" / "flock_first.sh").read_text())
    h = gf.Host("h", {"arch": "bh", "card_type": "p", "root": str(tmp_path), "first": True,
                      "lock": str(tmp_path / "card{card}.lock")}, "a" * 40)
    out = tmp_path / "out"
    cmd = h.command(gf.Leg("x", ["sleep", "57"], "parity"), 0, str(out))
    first = subprocess.Popen(["bash", "-c", cmd])
    pidf = out / "attempt.pid"
    deadline = time.time() + 20
    while not (pidf.exists() and subprocess.run(["pgrep", "-s", pidf.read_text().strip(), "-x", "sleep"],
                                                 capture_output=True).returncode == 0):
        assert time.time() < deadline
        time.sleep(0.1)
    sid1 = pidf.read_text().strip()
    second = subprocess.Popen(["bash", "-c", cmd])
    try:
        assert first.wait(timeout=20) != 0
        assert subprocess.run(["pgrep", "-s", sid1], capture_output=True).returncode == 1
        while pidf.read_text().strip() == sid1:
            assert time.time() < deadline + 20
            time.sleep(0.1)
        assert second.poll() is None
    finally:
        subprocess.run(["pkill", "-TERM", "-s", pidf.read_text().strip()])
        second.wait(timeout=20)


def test_a_seeding_host_adds_its_flags_to_the_key_and_reports_seeded_not_pass(tmp_path):
    seed = ["--update-baseline", "--note", "seed tt-galaxy-wh-l"]
    wh = gf.Host("g", {"arch": "wh", "card_type": "w", "root": "/r", "lock": "/l{card}",
                       "args": {"perf": seed}}, "a" * 40)
    bh = gf.Host("q", {"arch": "bh", "card_type": "p", "root": "/r", "lock": "/l{card}"}, "a" * 40)
    perf = next(lg for lg in _legs() if lg.name == "perf")
    assert wh.seeding(perf) and not bh.seeding(perf)
    assert "--update-baseline" in wh.command(perf, 5, "/o") and "--update-baseline" not in bh.command(perf, 3, "/o")
    assert gf.leg_key("c", "e", "w", wh.leg(perf)) != gf.leg_key("c", "e", "w", perf)
    ux = next(lg for lg in _legs() if lg.family == "ux")
    assert wh.leg(ux) is ux
    rows = [{"leg": "perf", "arch": "wh", "verdict": "SEEDED", "wall_s": 60, "worker": "g:5",
             "card_type": "w", "seeded": "/o/seeded/wh/perf_baselines.json"},
            {"leg": "perf", "arch": "bh", "verdict": "PASS", "wall_s": 60, "worker": "q:3"}]
    assert gf.write_verdict(tmp_path, "a" * 40, ["bh", "wh"], rows)
    md = (tmp_path / "VERDICT.md").read_text()
    assert "SEEDED 1 min g:5" in md and "/o/seeded/wh/perf_baselines.json" in md


def test_a_pool_leg_is_one_job_file_that_runs_on_the_chip_the_pool_picks(tmp_path, monkeypatch):
    """The pool, not the runner, chooses the chip: the job reads $CHIP for the card, its flock and
    the leg's own arguments, and the runner takes the exit code and log from what the job left."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    queue = tmp_path / "queue"
    queue.mkdir()
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 5, "row": "spd-shipflow"}}, sha)
    leg = gf.Leg("ux:x", ["PY", "-c", "import os, sys; print('card', os.environ['TT_VISIBLE_DEVICES'], "
                          "sys.argv[1]); sys.exit(3)", "localhost:{CARD}"], "ux")

    def pool():  # what the pool runner does: start the job on chip 7
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        assert jobs[0].name == "5-spd-shipflow-run1-ux_x.sh"
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    log = tmp_path / "leg.log"
    with open(log, "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "ux_x"), f)
    t.join()
    assert rc == 3
    text = log.read_text()
    assert "##CHIP 7" in text and "card 7 localhost:7" in text and "##LEG-START" in text
    assert (tmp_path / "chip7.lock").exists()
    assert gf.parse_workers("g:pool,g:pool", {"g": h}) == [(h, "pool"), (h, "pool")]


def test_a_pool_leg_whose_host_rebooted_under_it_is_reported_not_waited_for(tmp_path, monkeypatch):
    """g114 rebooted under five legs on 2026-10-11 and their runners waited for an exit code that
    could not come. The job notes the boot id it started under; a new one and no rc ends the wait."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    boot = tmp_path / "boot_id"
    boot.write_text("first\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    queue.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("ux:x", ["PY", "-c", "pass"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"

    def pool():  # starts the job's first line only (it dies with the host), then the host reboots
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        first = next(l for l in jobs[0].read_text().splitlines() if l.startswith("mkdir"))
        subprocess.run(["bash", "-c", first], check=True)
        assert (rdir / "boot").read_text() == "first\n"
        boot.write_text("second\n")
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    assert rc == 1 and gf.REBOOTED in (tmp_path / "leg.log").read_text()


def test_a_pool_leg_that_left_the_queue_and_went_quiet_past_its_cap_is_lost(tmp_path, monkeypatch):
    """rel-f9b8ca9e9 (10-23): 17 WH jobs died with no exit code under the same boot and the runner
    polled them for 12 h. A started job whose log is quiet past budget + timeout's -k has nobody left."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    boot = tmp_path / "boot_id"
    boot.write_text("first\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    queue.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("ux:x", ["PY", "-c", "pass"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"

    def pool():  # starts the job, which dies before its rc line, and drops it from the queue
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        first = next(l for l in jobs[0].read_text().splitlines() if l.startswith("mkdir"))
        subprocess.run(["bash", "-c", first], check=True)
        jobs[0].unlink()
        (rdir / "leg.log").write_text("##CHIP 3\n")
        old = time.time() - leg.budget - 3600
        os.utime(rdir / "leg.log", (old, old))
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    assert rc == 1 and gf.VANISHED in (tmp_path / "leg.log").read_text()


def _vanish_setup(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    boot = tmp_path / "boot_id"
    boot.write_text("first\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    queue.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("ux:x", ["PY", "-c", "pass"], "ux")
    return queue, h, leg, tmp_path / "o" / "run1" / "wh" / "ux_x"


def test_a_pool_job_that_vanished_before_starting_is_queued_again(tmp_path, monkeypatch):
    """rel-146231960 (12-28): a retry vanished from the queue unstarted and the runner waited 5 h."""
    queue, h, leg, rdir = _vanish_setup(tmp_path, monkeypatch)
    seen = []

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        jobs[0].unlink()            # lost without ever starting
        seen.append("lost")
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        first = next(l for l in jobs[0].read_text().splitlines() if l.startswith("mkdir"))
        subprocess.run(["bash", "-c", first], check=True)
        jobs[0].unlink()
        (rdir / "leg.log").write_text("ok\n")
        (rdir / "rc").write_text("0\n")
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    log = (tmp_path / "leg.log").read_text()
    assert rc == 0 and seen == ["lost"] and "queueing it again" in log and log.count("# queued") == 1


@pytest.mark.parametrize("leftover", ["running", "lent"])
def test_a_retry_that_vanished_is_not_hidden_by_the_last_attempts_leftovers(tmp_path, monkeypatch, leftover):
    """The pool keeps every attempt in running/, so attempt 1 of rel-146231960's leg was still there
    when its retry vanished; a taken-back attempt leaves <job>.lent the same way."""
    queue, h, leg, rdir = _vanish_setup(tmp_path, monkeypatch)
    name = "0-gate-run1-ux_x"
    if leftover == "running":
        old = tmp_path / "running" / f"1228T0516Z-c21-{name}.sh"
        old.parent.mkdir()
        old.write_text("")
        (old.parent / f"{old.name}.end").write_text("stale\n")
    else:
        old = queue / f"{name}.sh.lent"
        old.write_text("")
    os.utime(old, (time.time() - 3600,) * 2)
    stop, seen = threading.Event(), []

    def pool():
        while not stop.is_set():
            for j in queue.glob("*.sh"):
                seen.append(j.name)
                j.unlink()
            time.sleep(0.01)
    t = threading.Thread(target=pool)
    t.start()
    rcs = []
    with open(tmp_path / "leg.log", "w") as f:
        runner = threading.Thread(target=lambda: rcs.append(gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)),
                                  daemon=True)
        runner.start()
        runner.join(20)
        stop.set()
        t.join()
    assert rcs == [gf.WITHDRAWN] and seen == [f"{name}.sh"] * (gf.LOST_JOB_TRIES + 1)


def test_a_started_job_the_pool_closed_before_it_wrote_its_boot_is_queued_again(tmp_path, monkeypatch):
    """rel-fa07df96b (01-01): the pool moved three legs to running/, their wrappers never wrote boot, and the pool
    marked them `stale`. The running/ entry read as a start, so neither the loss nor the cap ever fired."""
    queue, h, leg, rdir = _vanish_setup(tmp_path, monkeypatch)
    running = tmp_path / "running"
    running.mkdir()
    stop, seen = threading.Event(), []

    def pool():
        while not stop.is_set():
            for j in queue.glob("*.sh"):
                seen.append(j.name)
                entry = running / f"0101T1530Z-c{len(seen)}-{j.name}"
                j.rename(entry)
                entry.touch()
                (running / f"{entry.name}.end").write_text("stale\n")
            time.sleep(0.01)
    t = threading.Thread(target=pool)
    t.start()
    rcs = []
    with open(tmp_path / "leg.log", "w") as f:
        runner = threading.Thread(target=lambda: rcs.append(gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)),
                                  daemon=True)
        runner.start()
        runner.join(20)
        stop.set()
        t.join()
    assert rcs == [gf.WITHDRAWN] and len(seen) == gf.LOST_JOB_TRIES + 1


def test_a_pool_job_that_keeps_vanishing_is_taken_back_for_another_worker(tmp_path, monkeypatch):
    queue, h, leg, rdir = _vanish_setup(tmp_path, monkeypatch)
    stop = threading.Event()

    def pool():
        while not stop.is_set():
            for j in queue.glob("*.sh"):
                j.unlink()
            time.sleep(0.01)
    t = threading.Thread(target=pool)
    t.start()
    try:
        with open(tmp_path / "leg.log", "w") as f:
            rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    finally:
        stop.set()
        t.join()
    assert rc == gf.WITHDRAWN and not gf.QUEUED and "taken back" in (tmp_path / "leg.log").read_text()


def test_a_pool_leg_sigkilled_by_recall_reads_pool_end_as_given_back(tmp_path, monkeypatch):
    """rel-2887809f9 (12-05): capacity:opendde got SIGKILLed on recall (`137 recall` in pool running/*.end),
    never wrote rdir/rc, and `# requeue: no` kept it out of queue/. Reading pool .end reports GIVEN_BACK
    immediately instead of waiting leg.budget + 900."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    monkeypatch.setattr(gf, "REQUEUE_GRACE_S", 0)
    boot = tmp_path / "boot_id"
    boot.write_text("first\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    running = tmp_path / "running"
    queue.mkdir()
    running.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("capacity:opendde", ["PY", "-c", "pass"], "capacity")
    rdir = tmp_path / "o" / "run1" / "wh" / "capacity_opendde"

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        job = jobs[0]
        first = next(l for l in job.read_text().splitlines() if l.startswith("mkdir"))
        subprocess.run(["bash", "-c", first], check=True)
        run_sh = running / f"1205T1023Z-c0-{job.name}"
        job.rename(run_sh)
        (rdir / "leg.log").write_text("##CHIP 0\n")
        (running / f"{run_sh.name}.end").write_text("137 recall\n")
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    log = (tmp_path / "leg.log").read_text()
    assert rc == 1 and gf.GIVEN_BACK in log and "137 recall" in log


def test_a_pool_leg_marked_stale_in_pool_end_reads_as_vanished_and_ignores_prior_end(tmp_path, monkeypatch):
    """An older .end from a prior attempt of the same leg must not fire while the retry is live;
    once the retry's own .end appears with `stale` and no rc, run_in_pool reports VANISHED."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    monkeypatch.setattr(gf, "REQUEUE_GRACE_S", 0)
    boot = tmp_path / "boot_id"
    boot.write_text("first\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    running = tmp_path / "running"
    queue.mkdir()
    running.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("ux:x", ["PY", "-c", "pass"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"
    old_sh = running / "1205T0900Z-c1-0-gate-run1-ux_x.sh"
    old_sh.write_text("#!/bin/bash\n")
    old_end = running / f"{old_sh.name}.end"
    old_end.write_text("137 recall\n")
    old_t = time.time() - 600
    os.utime(old_sh, (old_t, old_t))
    os.utime(old_end, (old_t, old_t))

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        job = jobs[0]
        first = next(l for l in job.read_text().splitlines() if l.startswith("mkdir"))
        subprocess.run(["bash", "-c", first], check=True)
        run_sh = running / f"1205T1023Z-c2-{job.name}"
        job.rename(run_sh)
        (rdir / "leg.log").write_text("##CHIP 2\n")
        time.sleep(0.25)  # stay alive across several polls while old_end exists
        (running / f"{run_sh.name}.end").write_text("stale\n")
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    log = (tmp_path / "leg.log").read_text()
    assert rc == 1 and gf.VANISHED in log and "stale" in log and gf.GIVEN_BACK not in log


def test_a_pool_leg_requeued_after_a_reboot_waits_for_its_new_run(tmp_path, monkeypatch):
    """The retry after a reboot queues into the same rdir. The last run's boot file must not read
    as this run having started under another boot: rel-5e250928a recorded nine WH legs FAIL that way
    within seconds (10-16 11:01Z) and the pool later ran their jobs for nobody."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    boot = tmp_path / "boot_id"
    boot.write_text("second\n")
    monkeypatch.setattr(gf, "BOOT_ID", str(boot))
    queue = tmp_path / "queue"
    queue.mkdir()
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    leg = gf.Leg("ux:x", ["PY", "-c", "import sys; sys.exit(4)"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"
    rdir.mkdir(parents=True)
    (rdir / "boot").write_text("first\n")       # the run the reboot killed

    def pool():  # the pool is busy for a while, then starts the job
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        time.sleep(0.3)
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    assert rc == 4 and gf.REBOOTED not in (tmp_path / "leg.log").read_text()


def test_a_pool_leg_whose_chip_was_recalled_waits_for_the_requeued_run(tmp_path, monkeypatch):
    """The agent recalls a lent chip by SIGINTing the job, which still writes an rc, and the pool copies the
    job back into the queue. rel-f2fd17ff3 (10-22 21:22Z) recorded ladder:openbind FAIL from that attempt
    while the rerun on chip 28 went unread. A queued job no older than the rc is a requeue: wait for the rerun."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    monkeypatch.setattr(gf, "REQUEUE_GRACE_S", 2)
    queue = tmp_path / "queue"
    queue.mkdir()
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    seen = tmp_path / "first-attempt"
    leg = gf.Leg("ux:x", ["PY", "-c", f"import os, sys; p = {str(seen)!r}; "
                          "sys.exit(0) if os.path.exists(p) else (open(p, 'w').close(), sys.exit(1))"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"

    # The requeued job stays queued until run_in_pool has seen it: a fixed 1 s hold against a 0.5 s grace
    # failed under load (rel-8812d72f2 pytest_device:1/4 bh, qb1 load 11).
    def pool():  # first attempt is recalled (rc 1) and requeued; the rerun passes
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        job = jobs[0]
        running = tmp_path / job.name
        os.replace(job, running)
        env = {"CHIP": "7", "PATH": "/usr/bin:/bin"}
        subprocess.run(["bash", str(running)], env=env)
        shutil.copy(running, f"{job}.tmp")
        os.replace(f"{job}.tmp", job)
        deadline = time.time() + 60
        while f"# {gf.REQUEUED}:" not in (tmp_path / "leg.log").read_text() and time.time() < deadline:
            time.sleep(0.05)
        os.replace(job, running)
        subprocess.run(["bash", str(running)], env=env, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    assert rc == 0 and f"# {gf.REQUEUED}:" in (tmp_path / "leg.log").read_text()


def test_a_pool_leg_reads_a_boot_file_caught_mid_write_as_not_started(tmp_path, monkeypatch):
    """The job writes its boot id with `cat > boot`, so a poll can find the file empty. That read printed no line,
    the next field slid into its place and the leg FAILed as rebooted (rel-eb6700ab1 pytest_cpu)."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    queue = tmp_path / "queue"
    queue.mkdir()
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    leg = gf.Leg("ux:x", ["PY", "-c", "pass"], "ux")
    rdir = tmp_path / "o" / "run1" / "wh" / "ux_x"

    def pool():  # the job's `>` has created boot and not yet written it, for several polls
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        running = tmp_path / jobs[0].name
        os.replace(jobs[0], running)
        (rdir / "boot").write_text("")
        time.sleep(0.5)
        subprocess.run(["bash", str(running)], env={"CHIP": "7", "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(rdir), f)
    t.join()
    log = (tmp_path / "leg.log").read_text()
    assert rc == 0 and gf.REBOOTED not in log, log


def test_a_pool_leg_notes_a_give_back_that_stopped_it(tmp_path, monkeypatch):
    """glx_elastic SIGINTs a lent box's pool jobs and touches the pool's RETURNED (.107, 10-16 07:34Z,
    14 WH legs recorded FAIL). A job whose leg ended after that touch says so in its log."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    pool_dir = tmp_path / "pool"
    queue = pool_dir / "queue"
    queue.mkdir(parents=True)
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    # the leg itself stands in for the give-back: RETURNED is touched while it runs, then it dies on SIGINT
    leg = gf.Leg("ux:x", ["PY", "-c", f"import pathlib, sys, time; time.sleep(1.1); "
                          f"pathlib.Path({str(pool_dir / 'RETURNED')!r}).touch(); sys.exit(130)"], "ux")

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "ux_x"), f)
    t.join()
    assert rc == 130 and gf.GIVEN_BACK in (tmp_path / "leg.log").read_text()


def test_a_pool_leg_notes_a_recall_of_its_chip(tmp_path, monkeypatch):
    """A JapanFold agent that lent the leg's chip to the pool takes it back for its users and touches
    lend/<chip>.recalled (jf-shared-chips). The leg says it was given back, so it reruns, and its job
    tells the pool not to requeue it too."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    queue = tmp_path / "pool" / "queue"
    queue.mkdir(parents=True)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    leg = gf.Leg("ux:x", ["PY", "-c", f"import pathlib, sys, time; time.sleep(1.1); "
                          f"pathlib.Path({str(lend / '7.recalled')!r}).touch(); sys.exit(130)"], "ux")

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        assert "\n# requeue: no\n" in jobs[0].read_text()
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "HOME": str(tmp_path),
                                                    "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "ux_x"), f)
    t.join()
    assert rc == 130 and gf.GIVEN_BACK in (tmp_path / "leg.log").read_text()


@pytest.mark.parametrize("rc, given_back", [(130, True), (1, False)])
def test_a_recall_just_before_the_start_still_reads_as_a_give_back(tmp_path, monkeypatch, rc, given_back):
    """.108, 11-19 15:41:58Z: the agent recalled chip 10, the pool started ux:saprot-35m on it a second later and
    the SIGINT killed it at rc 130. The recall predates `boot`; a signal exit still reads as given back, a plain
    failure does not."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    queue = tmp_path / "pool" / "queue"
    queue.mkdir(parents=True)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    recalled = lend / "7.recalled"
    recalled.touch()
    os.utime(recalled, (time.time() - 5, time.time() - 5))
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    leg = gf.Leg("ux:x", ["PY", "-c", f"import sys; sys.exit({rc})"], "ux")

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "HOME": str(tmp_path),
                                                    "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        got = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "ux_x"), f)
    t.join()
    assert got == rc and (gf.GIVEN_BACK in (tmp_path / "leg.log").read_text()) == given_back


def test_a_recalled_legs_straggling_child_does_not_overwrite_the_give_back_note(tmp_path, monkeypatch):
    """A recalled fold's child outlives the SIGINT (the agent SIGTERMs it seconds later) and still holds the
    leg's log. Opened with `>`, its last line overwrote the give-back note at the shared offset and the
    leg read as a FAIL (rel-cc3cbaf09 parity:opendde-abag wh, .110 chip 18, 10-28)."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    queue = tmp_path / "pool" / "queue"
    queue.mkdir(parents=True)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    sha = "b" * 40
    (tmp_path / "trees" / sha[:12]).mkdir(parents=True)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, sha)
    straggler = "tt-bio worker was stopped by SIGTERM while running job x.yaml and the fold did not finish " * 2
    leg = gf.Leg("ux:x", ["PY", "-c", f"import pathlib, subprocess, sys, time; time.sleep(1.1); "
                          f"subprocess.Popen(['sh', '-c', 'sleep 0.5; echo {straggler}']); "
                          f"pathlib.Path({str(lend / '7.recalled')!r}).touch(); sys.exit(130)"], "ux")

    def pool():
        while not (jobs := list(queue.glob("*.sh"))):
            time.sleep(0.02)
        subprocess.run(["bash", str(jobs[0])], env={"CHIP": "7", "HOME": str(tmp_path),
                                                    "PATH": "/usr/bin:/bin"}, check=True)
    t = threading.Thread(target=pool)
    t.start()
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "ux_x"), f)
    t.join()
    text = (tmp_path / "leg.log").read_text()
    assert rc == 130 and gf.GIVEN_BACK in text and straggler.strip() in text


def test_a_pool_leg_stopped_by_a_give_back_runs_again(tmp_path, monkeypatch):
    calls, backs = [], 6     # a recall measures nothing, so no number of them is a verdict

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        if len(calls) <= backs:
            f.write(f"##LEG-START 5\ncensus fold exited -2\n##{gf.GIVEN_BACK}\n")
            return 1
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_in_pool", fake_run)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": "/r"}, "c" * 40)
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ux:x", "wh"): "k"}, "o")
    assert ex(h, gf.POOL, gf.Leg("ux:x", ["PY"], "ux"))["verdict"] == "PASS"
    assert len(calls) == backs + 1


@pytest.mark.parametrize("card", [gf.POOL, 2])
def test_a_leg_that_died_opening_its_chip_runs_again(tmp_path, monkeypatch, card):
    calls, deaths = [], gf.INIT_FAILED_TRIES

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        if len(calls) <= deaths:
            f.write("##LEG-START 5\nDevice 0 init: failed to initialize FW! Try resetting the board.\n")
            return 1
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_in_pool", fake_run)
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": "/r"}, "c" * 40)
    h.card_dead = lambda c: None   # the probe read the card alive (11-11: another job held its flock)
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ux:x", "wh"): "k"}, "o")
    assert ex(h, card, gf.Leg("ux:x", ["PY"], "ux"))["verdict"] == "PASS"
    assert len(calls) == gf.INIT_FAILED_TRIES + 1
    calls.clear()
    monkeypatch.setattr(gf, "INIT_FAILED_TRIES", 0)   # out of tries: the init failure is the leg's result
    assert ex(h, card, gf.Leg("ux:x", ["PY"], "ux"))["verdict"] == "FAIL"
    assert gf.INIT_FAILED.search("TT_FATAL: Read unexpected run_mailbox value from core (x=25,y=17)")


@pytest.mark.parametrize("err, source", [
    ("device bring-up failed the local-dispatch check", "tt_bio/tenstorrent.py"),
    ("failed to initialize FW", None),                           # tt-metal's words
    ("Every leg landing there would fail or hang", "scripts/capacity_gate.py")])
def test_a_card_that_fails_bringup_is_retired_only_once_the_tree_ran_elsewhere(tmp_path, monkeypatch, err, source):
    """qb1:3, 2026-12-29: 40 legs of three gates failed bring-up on one card, whose probe read it alive. qb1:2,
    12-30: four legs failed on a card an spd job had hung, every probe skipped because the card read booked."""
    if source:   # the script still says it; adjacent f-strings are joined first
        assert err in re.sub(r'"\s*f"', "", (REPO / source).read_text())
    calls = []

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        f.write("##LEG-START 5\n" + (f"RuntimeError: {err} (likely a remote-only init)\n" if card == 3 else "ok\n"))
        return int(card == 3)
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    h = gf.Host("g", {"arch": "bh", "card_type": "p", "root": "/r"}, "c" * 40)
    h.card_dead = lambda c: None   # another gate held the card's flock, so the probe could not look
    leg = gf.Leg("ux:x", ["PY"], "ux")
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ux:x", "bh"): "k"}, "o")
    assert ex(h, 3, leg)["verdict"] == "FAIL"    # nothing passed yet: it may be the tree
    assert len(calls) == gf.INIT_FAILED_TRIES + 1
    assert ex(h, 1, leg)["verdict"] == "PASS"
    with pytest.raises(gf.CardDead) as e:
        ex(h, 3, leg)
    assert err in e.value.why


def test_the_legs_of_a_card_that_never_opens_run_on_another_card(tmp_path, monkeypatch):
    """rel-889148ac8: every leg handed to the hung qb1:2 recorded FAIL, and the card was handed the next one."""
    started, passed, reported = threading.Event(), threading.Event(), []

    def fake_run(host, card, leg, rdir, f):
        if card == 2:
            started.set()
            assert passed.wait(20)
            time.sleep(0.2)          # card 1's pass is recorded before this leg ends
            f.write("##LEG-START 5\nDevice 0 init: failed to initialize FW! Try resetting the board.\n")
            return 1
        assert started.wait(20)
        passed.set()
        time.sleep(0.05)
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    monkeypatch.setattr(gf, "report_dead_card", lambda h, card, why: reported.append(card))
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    h = _host("qb1", "bh", tmp_path)
    h.card_dead = lambda c: None
    legs = [gf.Leg(f"ux:m{i}", ["PY"], "ux") for i in range(6)]
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {(lg.name, "bh"): "k" for lg in legs}, "o")
    res = gf.Gate({"bh": list(legs)}, [(h, 1), (h, 2)], set(), ex, tmp_path).run()
    assert sorted(r["leg"] for r in res) == sorted(lg.name for lg in legs)
    assert {r["verdict"] for r in res} == {"PASS"}
    assert reported and set(reported) == {2}


def test_a_leased_card_is_not_read_as_a_card_that_cannot_open():
    for text in ("card 1 is leased by row x. Nothing was measured. Wait for the card",
                 "card 1 is leased by x, so this gate must not reset it. Nothing was measured here"):
        assert not gf.INIT_FAILED.search(text)


def test_a_leg_refused_for_host_load_starts_again_instead_of_failing(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "LOAD_RETRY_S", 0)
    calls = []

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        if len(calls) < 3:
            f.write("PREFLIGHT - " + gf.LOAD_REFUSAL + " 1-min loadavg 131.89\n")
            return 1
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": "/r"}, "c" * 40)
    leg = gf.Leg("ux:x", ["PY"], "ux")
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ux:x", "wh"): "k"}, "o")
    res = ex(h, 3, leg)
    assert len(calls) == 3 and res["verdict"] == "PASS"


def test_a_leg_that_met_another_process_on_its_card_runs_again(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "CONTENDED_RETRY_S", 0)
    calls = []

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        if len(calls) == 1:
            f.write("##LEG-START 5\n[pxdesign] measurement error: device contention, nothing ran\n")
            return 1
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    h = gf.Host("q", {"arch": "bh", "card_type": "p", "root": "/r"}, "c" * 40)
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("perf", "bh"): "k"}, "o")
    res = ex(h, 3, gf.Leg("perf", ["PY"], "perf", timed=True))
    assert len(calls) == 2 and res["verdict"] == "PASS"


def test_a_leg_that_reports_its_card_unresettable_retires_the_card_without_a_probe(tmp_path, monkeypatch):
    """qb2:1, 10-13: ladder:opendde stopped on a refused reset, the probe passed, and the next leg
    on that card died at its first open."""
    def fake_run(host, card, leg, rdir, f):
        f.write("##LEG-START 5\nrelease gate stopping: a fold timed out and its card could not be "
                "reset (refused).\n")
        return 1
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    monkeypatch.setattr(gf.Host, "card_dead", lambda self, card: pytest.fail("probed"))
    h = gf.Host("q", {"arch": "bh", "card_type": "p", "root": "/r"}, "c" * 40)
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ladder:m", "bh"): "k"}, "o")
    with pytest.raises(gf.CardDead) as e:
        ex(h, 1, gf.Leg("ladder:m", ["PY"], "ladder"))
    assert "could not be reset" in e.value.why


@pytest.mark.parametrize("answers", [True, False])
def test_a_leg_on_a_host_that_stays_dark_goes_back_on_the_queue(tmp_path, monkeypatch, answers):
    """rel-72875f231, 11-12: qb1 went dark and its legs retried there for hours while qb2 idled."""
    monkeypatch.setattr(gf, "SSH_LOST_RETRY_S", 0)
    calls = []

    def fake_run(host, card, leg, rdir, f):
        calls.append(card)
        if len(calls) <= gf.HOST_DARK_TRIES:
            f.write("##LEG-START 5\n....Timeout, server q not responding.\n" if len(calls) == 1
                    else "ssh: connect to host 192.168.178.70 port 22: No route to host\n")
            return 255
        f.write("##LEG-START 5\nok\n")
        return 0
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    monkeypatch.setattr(gf.Host, "answers", lambda self: answers)
    h = gf.Host("q", {"arch": "bh", "card_type": "p", "root": "/r"}, "c" * 40)
    h.card_dead = lambda c: None
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("ux:x", "bh"): "k"}, "o")
    if answers:     # a host that answers again only dropped the connection: the leg runs there again
        assert ex(h, 1, gf.Leg("ux:x", ["PY"], "ux"))["verdict"] == "PASS"
        return
    with pytest.raises(gf.CardDead) as e:
        ex(h, 1, gf.Leg("ux:x", ["PY"], "ux"))
    assert len(calls) == gf.HOST_DARK_TRIES and "does not answer ssh" in e.value.why
    assert e.value.res["verdict"] == "FAIL" and e.value.res["worker"] == "q:1"


def test_a_second_run_of_a_leg_keeps_the_first_runs_log(tmp_path, monkeypatch):
    def fake_run(host, card, leg, rdir, f):
        f.write("##LEG-START 5\nrun\n")
        return 1
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    h = gf.Host("q", {"arch": "bh", "card_type": "p", "root": "/r"}, "c" * 40)
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {("perf", "bh"): "k"}, "o")
    first = ex(h, 1, gf.Leg("perf", ["PY"], "perf", timed=True))["log"]
    second = ex(h, 1, gf.Leg("perf", ["PY"], "perf", timed=True))["log"]
    assert first != second and Path(first).exists() and Path(second).name == "perf.1.log"


def test_a_lever_an_imported_module_registers_is_owed_by_a_baseline_without_its_row(tmp_path):
    """SDPA_FUSED_PADDED reached main with no size-ladder row; the WH gate learned it after 40 min
    per ladder model. The baseline already says which modules each model's fold imports."""
    levers = [("A", "tt_bio.tenstorrent", "", "", ""), ("B", "tt_bio.tenstorrent", "", "", ""),
              ("C", "tt_bio.esmc", "", "", "")]
    base = {"cards": {"w": {"models": {
        "m": {"levers": {"256": {"A": {"resolved": "True"}, "C": {"resolved": "not-imported"}}}},
        "n": {"levers": {"256": {"A": {"resolved": "not-imported"}, "C": {"resolved": "not-imported"}}}},
        "x": {"levers": {"256": {"A": {"resolved": "True"}}}}}}}}
    (tmp_path / "size_ladder_baseline.d").mkdir()
    (tmp_path / "size_ladder_baseline.json").write_text(json.dumps(base))
    assert gf.owed_levers(tmp_path, levers, ["m", "n"]) == {"w": {"m": ["B"]}}
    rows = base["cards"]["w"]["models"]["m"]["levers"]["256"]
    rows["B"] = {"resolved": "True"}
    (tmp_path / "size_ladder_baseline.d" / "m.json").write_text(json.dumps(
        {"cards": {"w": {"models": {"m": {"levers": {"256": rows}}}}}}))
    assert gf.owed_levers(tmp_path, levers, ["m", "n"]) == {}        # the fragment overrides


def test_an_owed_ladder_leg_fails_the_verdict_and_names_the_record_command(tmp_path):
    results = [{"leg": "ladder:m", "arch": "wh", "verdict": "OWED", "owed": ["B"], "card_type": "w"},
               {"leg": "perf", "arch": "wh", "verdict": "PASS", "wall_s": 60, "worker": "h:1"}]
    assert not gf.write_verdict(tmp_path, "a" * 40, ["wh"], results)
    text = (tmp_path / "VERDICT.md").read_text()
    assert "| ladder:m | OWED B |" in text and "--record-lever B" in text


def test_a_ladder_leg_runs_only_on_a_host_timing_it_at_its_baselines_cap(tmp_path):
    """rel-19d30971f: four p150a ladders were folded for 30-80 min each on qb1 at --host-threads 8
    against baselines timed uncapped, and each failed "re-record at this cap" at the end. The cap
    is in the baseline, so the plan knows it before folding, and a host at another cap (qb2 at 5,
    keyed as p150a but timed against its own p300c rows) must not take the leg."""
    base = {"cards": {"p": {"host_threads": None, "models": {"m": {}, "n": {}}},
                      "c": {"host_threads": 5, "models": {"m": {}}}}}
    (tmp_path / "size_ladder_baseline.d").mkdir()
    (tmp_path / "size_ladder_baseline.json").write_text(json.dumps(base))
    (tmp_path / "size_ladder_baseline.d" / "n.json").write_text(json.dumps(
        {"cards": {"p": {"host_threads": 8, "models": {"n": {}}}}}))
    roster = {"caps": gf.ladder_caps(tmp_path, ["m", "n"])}
    assert roster["caps"] == {"p": {"m": None, "n": 8}, "c": {"m": 5}}   # the fragment wins

    def host(card_type, cap):
        cfg = {"arch": "bh", "card_type": card_type, "root": "/r"}
        if cap:
            cfg["args"] = {"ladder": ["--host-threads", str(cap)]}
        return gf.Host(card_type + str(cap), cfg, "f" * 40)
    m, n, rec = (gf.Leg("ladder:m", [], "ladder"), gf.Leg("ladder:n", [], "ladder"),
                 gf.Leg("record:m", [], "record"))
    assert host("p", 8).ladder_cap == 8 and host("p", None).ladder_cap is None
    assert gf.cap_fits(roster, host("p", 8), n) and not gf.cap_fits(roster, host("p", 8), m)
    assert gf.cap_fits(roster, host("p", None), m) and gf.cap_fits(roster, host("c", 5), m)
    assert gf.cap_fits(roster, host("p", 8), rec)                     # a record sets the cap
    assert gf.cap_fits(roster, host("c", 5), n)                       # no row: the leg says so
    results = [{"leg": "ladder:m", "arch": "bh", "verdict": "OWED", "owed": [gf.CAP_OWED]}]
    assert not gf.write_verdict(tmp_path, "a" * 40, ["bh"], results)
    text = (tmp_path / "VERDICT.md").read_text()
    assert "--record-full m" in text and "--record-lever" not in text


def test_a_rung_group_is_owed_when_the_host_with_the_cap_does_not_walk_it():
    """rel-b940fdc2a (12-31): the p150a baselines of openbind and openfold3 had no cap, qb1 runs at 8, and qb2 (p300c
    at 5) matched its own baseline but walks no rung past 1024. The plan must owe those groups, not queue them."""
    roster = {"caps": {"p150a": {"m": None, "n": 8}, "p300c": {"m": 5, "n": 5}},
              "rungs": {"p150a": {"m": [256, 1152], "n": [256, 1152]}, "p300c": {"m": [256], "n": [256]}}}

    def host(card_type, cap):
        return gf.Host(card_type, {"arch": "bh", "card_type": card_type, "root": "/r",
                                   "args": {"ladder": ["--host-threads", str(cap)]}}, "f" * 40)
    workers = [(host("p150a", 8), 0), (host("p300c", 5), 0)]

    def leg(model, *rungs):
        lg = gf.Leg(f"ladder:{model}@{rungs[0]}-{rungs[-1]}", [], "ladder")
        lg.rungs = rungs
        return lg
    assert gf.cap_granted(roster, workers, "bh", leg("m", 256))         # qb2 walks it at its cap
    assert not gf.cap_granted(roster, workers, "bh", leg("m", 1152))    # only the p150a walks it, at another cap
    assert gf.cap_granted(roster, workers, "bh", leg("n", 1152))
    assert not gf.cap_granted(roster, workers, "wh", leg("n", 256))


def test_a_gate_never_hands_a_ladder_leg_to_a_host_at_another_cap(tmp_path):
    roster = {"caps": {"bh": {"m": 8}}}
    off, on = _host("qb2", "bh", tmp_path), _host("qb1", "bh", tmp_path)
    on.cfg["args"] = {"ladder": ["--host-threads", "8"]}
    ran = []

    def execute(host, card, leg):
        ran.append(host.name)
        return {"leg": leg.name, "arch": host.arch, "verdict": "PASS"}
    gf.Gate({"bh": [gf.Leg("ladder:m", [], "ladder")]}, [(off, 0), (on, 0)], set(), execute,
            tmp_path, roster=roster).run()
    assert ran == ["qb1"]


def test_a_booked_card_does_not_wait_for_a_leg_it_can_never_run(tmp_path):
    """rel-29b99eae8 (12-31): four ladders recorded at a cap no host granted kept qb2's two booked
    cards polling until another row's window ended, hours after the last leg had run."""
    host = _host("qb2", "bh", tmp_path)
    host.cfg["yield"] = True
    host.lend = (time.time(), None, False, None, None, None)
    host.booked = ((time.time() - 60, time.time() + 3600, frozenset({0})),)
    gate = gf.Gate({"bh": [gf.Leg("ladder:m", [], "ladder")]}, [(host, 0)], set(),
                   lambda *a: pytest.fail("ran"), tmp_path, roster={"caps": {"bh": {"m": 8}}})
    assert not gate._lent_out(host, 0)
    gate.roster = {}
    assert gate._lent_out(host, 0)


def test_only_a_ladder_leg_owes_levers_and_a_bare_leg_name_does_not_crash_the_plan():
    roster = {"owed": {"w": {"m": ["B"]}}}
    assert gf.owed_by(roster, "w", gf.Leg("ladder:m", ["PY"], "ladder")) == ["B"]
    assert gf.owed_by(roster, "w", gf.Leg("ladder:n", ["PY"], "ladder")) == []
    assert gf.owed_by(roster, "w", gf.Leg("perf", ["PY"], "perf")) == []
    assert gf.owed_by(roster, "w", gf.Leg("check", ["PY"], "check")) == []
    assert gf.owed_by({}, "w", gf.Leg("ladder:m", ["PY"], "ladder")) == []


def test_splice_takes_only_the_fragments_card_type(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "splice", Path(__file__).resolve().parent.parent / "scripts" / "splice_ladder_fragments.py")
    sp = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sp)
    base = tmp_path / "base"
    base.mkdir()
    (base / "m.json").write_text(json.dumps({"rungs": [1, 2, 3], "cards": {"wh": {"v": 1}, "bh": {"v": 2}}}))
    frag = tmp_path / "rec" / "wh"
    frag.mkdir(parents=True)
    (frag / "m.json").write_text(json.dumps({"rungs": [1], "cards": {"wh": {"v": 9}, "bh": {"v": 0}}}))
    assert sp.splice([tmp_path / "rec"], base) == [("m", "wh")]
    got = json.loads((base / "m.json").read_text())
    assert got == {"rungs": [1, 2, 3], "cards": {"wh": {"v": 9}, "bh": {"v": 2}}}
    assert sp.splice([tmp_path / "rec"], base) == []          # idempotent


def _key(name):
    return gf.sha256(name)


def _runner(host, legs, ledger, me, tmp_path, ran, mu, verdict="PASS"):
    """A Gate over `legs` on one bh card whose ledger claims as runner `me`."""
    ledger.ME = me
    keys = {(lg.name, "bh"): _key(lg.name) for lg in legs}

    def execute(h, card, leg):
        with mu:
            ran.append((me["pid"], leg.name))
        time.sleep(0.02)
        res = {"leg": leg.name, "arch": "bh", "verdict": verdict, "worker": f"{h.name}:{card}",
               "ended": "t", "sha": "f" * 40, "log": "l", "key": keys[(leg.name, "bh")]}
        if verdict in gf.OK:
            ledger.put(res["key"], res)
        return res

    out = tmp_path / str(me["pid"])
    out.mkdir()
    return gf.Gate({"bh": list(legs)}, [(host, 0)], set(), execute, out, ledger, keys)


def test_a_second_runner_joins_a_gate_and_no_leg_runs_twice(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    legs = [lg for lg in _legs() if lg.card and not lg.timed and lg.family != "record"][:12]
    host = _host("qb1", "bh", tmp_path)
    ran, mu = [], threading.Lock()
    a = _runner(host, legs, gf.Ledger(tmp_path / "ledger"), {"host": "pc", "pid": 1}, tmp_path, ran, mu)
    b = _runner(host, legs[::-1], gf.Ledger(tmp_path / "ledger"), {"host": "pc", "pid": 2}, tmp_path, ran, mu)
    ts = [threading.Thread(target=g.run) for g in (a, b)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=30)
    assert sorted(n for _, n in ran) == sorted(lg.name for lg in legs)
    assert {p for p, _ in ran} == {1, 2}
    for g in (a, b):
        assert sorted(r["leg"] for r in g.results) == sorted(lg.name for lg in legs)
        assert all(r["verdict"] in ("PASS", "REUSED") for r in g.results)
    assert not list((tmp_path / "ledger").glob("*.claim"))


def test_a_leg_its_holder_left_without_a_pass_runs_again_and_a_dead_holder_is_dropped(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    legs = [lg for lg in _legs() if lg.card and not lg.timed and lg.family != "record"][:2]
    host = _host("qb1", "bh", tmp_path)
    ledger = gf.Ledger(tmp_path / "ledger")
    me = {"host": gf.socket.gethostname(), "pid": os.getpid()}
    held, dead = (_key(lg.name) for lg in legs)
    (ledger.path / f"{held}.claim").write_text(json.dumps({"host": "elsewhere", "pid": 7}))
    (ledger.path / f"{dead}.claim").write_text(json.dumps({"host": me["host"], "pid": 2 ** 22 + 12345}))
    ran, mu = [], threading.Lock()
    g = _runner(host, legs, ledger, me, tmp_path, ran, mu)
    t = threading.Thread(target=g.run)
    t.start()
    time.sleep(0.3)
    assert [n for _, n in ran] == [legs[1].name]      # the dead holder's leg ran, the live one waits
    (ledger.path / f"{held}.claim").unlink()           # the holder stopped without a row
    t.join(timeout=10)
    assert sorted(n for _, n in ran) == sorted(lg.name for lg in legs)
    assert all(r["verdict"] == "PASS" for r in g.results)


def test_a_host_keyed_as_another_card_type_keeps_its_own_for_the_record():
    h = gf.Host("qb2", {"arch": "bh", "card_type": "p300c", "key_card_type": "p150a", "root": "/r"}, "f" * 40)
    assert (h.cfg["card_type"], h.key_card_type) == ("p300c", "p150a")
    assert gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": "/r"}, "f" * 40).key_card_type == "p150a"


def _pool_host(name, tmp_path, lend_at=None, paused=False, skip=None):
    h = gf.Host(name, {"arch": "wh", "card_type": "wh", "root": str(tmp_path),
                       "pool": {"queue": str(tmp_path / name / "queue")}}, "f" * 40)
    h.lend = (time.time(), lend_at, paused, skip, None, None)      # fresh, so no ssh
    return h


def test_a_pool_leg_skips_the_load_ceiling_and_a_flock_leg_keeps_it(tmp_path):
    """A busy pool holds its Galaxy above the QuietBox load ceiling by itself; its legs must not
    refuse on it. The flag stays out of the leg's key, so pool evidence keeps matching."""
    pool = _pool_host("g114", tmp_path)
    pool.cfg["lock"] = "/l/chip{card}.lock"
    flock = gf.Host("qb1", {"arch": "bh", "card_type": "p", "root": "/r", "lock": "/l{card}"}, "a" * 40)
    for fam in ("parity", "rg", "ladder"):
        leg = next(lg for lg in _legs() if lg.family == fam)
        assert "--load-ceiling 0" in pool.command(leg, gf.POOL_CARD, "/o")
        assert "--load-ceiling" not in flock.command(leg, 3, "/o")
        assert pool.leg(leg) is leg
    perf = next(lg for lg in _legs() if lg.name == "perf")
    assert "--load-ceiling" not in pool.command(perf, gf.POOL_CARD, "/o")


def test_a_lent_pool_takes_no_leg_the_lend_would_hold_and_another_host_runs_it(tmp_path):
    lent = _pool_host("g114", tmp_path, lend_at=int(time.time()) + 3600)
    free = _pool_host("g107", tmp_path)
    short, long_ = gf.Leg("check", [], "check", card=True), gf.Leg("capacity:opendde", [], "capacity")
    assert short.budget < 3600 < long_.budget

    def execute(h, card, leg):
        return {"leg": leg.name, "arch": h.arch, "verdict": "PASS", "worker": h.name}

    res = gf.Gate({"wh": [long_, short]}, [(lent, gf.POOL), (free, gf.POOL)], set(), execute, tmp_path).run()
    assert {r["leg"]: r["worker"] for r in res}["capacity:opendde"] == "g107"
    assert len(res) == 2
    assert _pool_host("p", tmp_path, paused=True).lent(short) and not free.lent(gf.Leg("x", [], "check", known_s=10 ** 6))


def test_a_leg_held_by_a_lend_is_reused_once_another_runner_passes_it(tmp_path, monkeypatch):
    """rel-9b16e86a7, 10-18: the WH legs passed on .103 under a sibling runner while this runner's
    only WH host stayed lent, and the gate waited 17 h on legs the ledger already held."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    lent = _pool_host("g108", tmp_path, paused=True)
    leg = gf.Leg("ux:esmfold2-fast", [], "ux", card=True)
    ledger = gf.Ledger(tmp_path / "ledger")
    keys = {(leg.name, "wh"): _key(leg.name)}
    g = gf.Gate({"wh": [leg]}, [(lent, gf.POOL)], set(), lambda *a: pytest.fail("ran"), tmp_path, ledger, keys)
    t = threading.Thread(target=g.run, daemon=True)
    t.start()
    time.sleep(0.2)
    assert t.is_alive() and not g.results
    ledger.put(_key(leg.name), {"leg": leg.name, "verdict": "PASS", "worker": "g103:pool", "sha": "f" * 40,
                                  "ended": "t", "log": "l"})
    t.join(timeout=10)
    assert not t.is_alive()
    assert [(r["leg"], r["verdict"]) for r in g.results] == [(leg.name, "REUSED")]


def test_card_free_legs_run_on_a_free_host_when_the_first_one_is_lent(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)      # the lent worker's last wait, 30 s of this suite
    lent = _pool_host("g107", tmp_path, paused=True)
    free = _pool_host("g114", tmp_path)
    workers = [(lent, gf.POOL), (free, gf.POOL)]
    assert gf.cardfree(workers + [(free, gf.POOL)], "wh") == [(lent, None), (free, None)]

    def execute(h, card, leg):
        return {"leg": leg.name, "arch": "any", "verdict": "PASS", "worker": h.name}

    legs = [gf.Leg(n, [], n) for n in ("check", "packaging_smoke", "pytest_cpu")]
    res = gf.Gate({"any": legs}, workers + gf.cardfree(workers, "wh"), set(), execute, tmp_path).run()
    assert sorted(r["leg"] for r in res) == ["check", "packaging_smoke", "pytest_cpu"]
    assert {r["worker"] for r in res} == {"g114"}


def test_a_leg_queued_before_the_lend_was_booked_is_taken_back(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    monkeypatch.setattr(gf, "LEND_READ_S", 0)
    lend = tmp_path / "LEND-AT"
    monkeypatch.setattr(gf, "LEND_AT", str(lend))
    queue = tmp_path / "queue"
    queue.mkdir()
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(queue), "prio": 0}}, "b" * 40)
    leg = gf.Leg("capacity:opendde", ["PY", "-c", "pass"], "capacity")
    lend.write_text(str(int(time.time()) + 600))
    with open(tmp_path / "leg.log", "w") as f:
        rc = gf.run_in_pool(h, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "capacity_opendde"), f)
    assert rc == gf.WITHDRAWN
    assert [p.name for p in queue.iterdir()] == ["0-gate-run1-capacity_opendde.sh.lent"]

    lend.unlink()                # the lend ended
    tries = []

    def execute(host, card, lg):
        tries.append(host.name)
        if len(tries) == 1:
            return None          # what execute returns for a withdrawn leg
        return {"leg": lg.name, "arch": host.arch, "verdict": "PASS", "worker": host.name}

    res = gf.Gate({"wh": [leg]}, [(_pool_host("a", tmp_path), gf.POOL)], set(), execute, tmp_path).run()
    assert len(tries) == 2 and len(res) == 1


def test_end_attempt_stops_the_leg_it_started_and_nothing_else(tmp_path):
    """A stopped runner ends each remote leg it started (10-11: a stopped gate left 86 processes
    on 23 cards). It ends only its own attempt: a pid file whose process is not that leg's is left."""
    out = str(tmp_path / "leg")
    os.makedirs(out)
    mark = f"GATE_ATTEMPT={out}"
    attempt = f"echo $$ > {shlex.quote(out + '/attempt.pid')}; exec sleep 60"
    leg = subprocess.Popen(["bash", "-c", f"env {shlex.quote(mark)} setsid -w bash -c {shlex.quote(attempt)}"])
    for _ in range(50):
        if Path(out, "attempt.pid").exists():
            break
        time.sleep(0.1)
    stranger = subprocess.Popen(["sleep", "60"])
    other = str(tmp_path / "other")
    os.makedirs(other)
    Path(other, "attempt.pid").write_text(f"{stranger.pid}\n")
    subprocess.run(["bash", "-c", gf.Host.end_attempt(out) + "; " + gf.Host.end_attempt(other)], check=True)
    assert leg.wait(10) != 0
    assert stranger.poll() is None
    stranger.kill()


def test_one_runner_per_out(tmp_path):
    held = gf.hold_out(tmp_path / "g")
    with pytest.raises(SystemExit, match="another gate_fanout.py"):
        gf.hold_out(tmp_path / "g")
    held.close()
    gf.hold_out(tmp_path / "g").close()


def test_a_pass_is_reused_on_a_commit_that_changed_nothing_the_leg_read(tmp_path):
    """gate_reads.py records what a leg's Python read; a later commit reuses the PASS when none of
    it changed, and any non-Python file change keys every leg anew."""
    repo = tmp_path / "repo"
    repo.mkdir()

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True,
                              text=True).stdout.strip()

    def commit(files, msg):
        for name, body in files.items():
            (repo / name).parent.mkdir(parents=True, exist_ok=True)
            (repo / name).write_text(body)
        git("add", "."), git("commit", "-qm", msg)
        return git("rev-parse", "HEAD")
    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    a = commit({"m/a.py": "1", "m/b.py": "1", "k/x.cpp": "1", "pyproject.toml": 'version = "1"\n'}, "a")
    b = commit({"m/b.py": "2", "pyproject.toml": 'version = "2"\n'}, "b: a file the leg never read")
    c = commit({"m/new.py": "1"}, "c: a module added where the leg listed")
    d = commit({"m/a.py": "2"}, "d: a file the leg read")
    assert gf.reads_match(a, b, ["m/a.py", "gone.json"], repo)
    assert not gf.reads_match(a, c, ["m/a.py", "dir:m"], repo)
    assert gf.reads_match(a, c, ["m/a.py"], repo)                  # import-system listings are not kept
    assert not gf.reads_match(a, d, ["m/a.py"], repo)
    assert gf.reads_match(a, b, ["m/a.py", "pyproject.toml"], repo)  # a release's version bump
    f = commit({"pyproject.toml": 'version = "2"\ndependencies = ["x"]\n'}, "f: a dependency")
    assert not gf.reads_match(a, f, ["pyproject.toml"], repo)
    assert not gf.reads_match(a, c, ["dir:/m/"], repo) and gf.reads_match(c, d, ["dir:m", "dir:", "dir:none"], repo)
    # Thousands of ledger rows sit on a few hundred commits: a second row on a pair must not start git again
    # (the 0.63.3 gate planned for over 25 min, 2026-12-30).
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gf.subprocess, "run", lambda *x, **k: pytest.fail("git ran again for a known pair"))
        assert not gf.reads_match(a, c, ["dir:m"], repo) and gf.reads_match(a, c, ["m/a.py", "k/x.cpp"], repo)
    for _ in range(2):
        with pytest.raises(subprocess.CalledProcessError):
            gf.reads_match("0" * 40, a, ["m/a.py"], repo)          # a commit this clone does not have
    np = [gf.content_hash(s, repo, python=False) for s in (a, b, d)]
    assert np[0] == np[1] == np[2]                                 # .py and the version line only
    e = commit({"k/x.cpp": "2"}, "e")
    assert gf.content_hash(e, repo, python=False) != np[0]
    f = commit({"k/fix.json": "1"}, "f: a fixture only Python reads")
    assert gf.content_hash(f, repo, python=False) != gf.content_hash(e, repo, python=False)
    assert gf.content_hash(f, repo, **gf.SCOPES[0]) == gf.content_hash(e, repo, **gf.SCOPES[0])

    # A perf note and CI's build pins are read by no leg's non-Python reader: the scope holds, and a
    # row filed under the scope that still keyed them counts at the later commit (scopes_at).
    g = commit({"perf/note.txt": "1", ".github/pins.txt": "1"}, "g: a note and CI pins")
    h = commit({"perf/note.txt": "2", ".github/pins.txt": "2"}, "h: both change")
    i = commit({"k/x.cpp": "3"}, "i: a kernel")
    assert gf.content_hash(g, repo, **gf.SCOPES[0]) == gf.content_hash(h, repo, **gf.SCOPES[0])
    assert gf.content_hash(g, repo, **gf.SCOPES[2]) != gf.content_hash(h, repo, **gf.SCOPES[2])
    now, olds = gf.scopes_at(h, {g, i, "0" * 40}, repo)
    assert now == gf.content_hash(h, repo, **gf.SCOPES[0])
    assert gf.content_hash(g, repo, **gf.SCOPES[2]) in olds and gf.content_hash(h, repo, **gf.SCOPES[2]) in olds
    assert gf.content_hash(i, repo, **gf.SCOPES[2]) not in olds    # a kernel change keys every leg anew

    # Website HTML and perf shell harnesses are read by no gate leg either: SCOPES[0] holds across
    # them, while SCOPES[1] still keyed them and a C++ kernel change still invalidates SCOPES[0].
    j = commit({"site/index.html": "v1", "perf/bxf/run.sh": "echo 1"}, "j: site and perf harness")
    k = commit({"site/index.html": "v2", "perf/bxf/run.sh": "echo 2"}, "k: both change")
    assert gf.content_hash(j, repo, **gf.SCOPES[0]) == gf.content_hash(k, repo, **gf.SCOPES[0])
    assert gf.content_hash(j, repo, **gf.SCOPES[1]) != gf.content_hash(k, repo, **gf.SCOPES[1])
    assert gf.content_hash(i, repo, **gf.SCOPES[0]) != gf.content_hash(h, repo, **gf.SCOPES[0])

    led = gf.Ledger(tmp_path / "led")
    row = {"leg": "parity:m", "verdict": "PASS", "sha": a, "ended": "1", "worker": "h:0", "log": "l",
           "scope": "s", "reads": ["m/a.py"]}
    led.put("k1", row)
    led.put("k2", {**row, "verdict": "FAIL", "reads": []})
    assert led.read_hit("s", b, repo)["sha"] == a
    assert gf.Ledger(tmp_path / "led").read_hit("s", d, repo) is None
    assert led.read_hit("other", b, repo) is None


def test_gate_reads_records_reads_of_every_python_process_but_not_writes(tmp_path):
    tree, out = tmp_path / "tree", tmp_path / "reads"
    (tree / "pkg").mkdir(parents=True)
    (tree / "pkg" / "__init__.py").write_text("")
    (tree / "pkg" / "m.py").write_text("X = 1\n")
    (tree / "data.json").write_text("{}")
    (tree / "main.py").write_text(
        "import gate_reads, os, subprocess, sys\n"
        "import pkg.m\n"
        "open('data.json').read(); open('out.txt', 'w').write('x'); os.listdir('pkg')\n"
        "subprocess.run([sys.executable, '-c', 'import gate_reads; open(\"pkg/m.py\").read()'], check=True)\n"
        "if os.fork() == 0:\n"
        "    open('pkg/__init__.py').read(); os._exit(0)\n"
        "os.wait()\n")
    env = {**os.environ, "GATE_READS": str(out), "GATE_TREE": str(tree),
           "PYTHONPATH": f"{REPO / 'scripts'}:{tree}", "PYTHONDONTWRITEBYTECODE": "1"}
    subprocess.run([sys.executable, "main.py"], cwd=tree, env=env, check=True, timeout=60)
    files = list(out.glob("*.txt"))
    seen = {ln for f in files for ln in f.read_text().split("\n") if ln}
    assert len(files) == 3                                          # parent, subprocess, fork
    # main.py itself is seen only where a venv's .pth installed the hook before the interpreter read
    # the script (a gate venv); here the script's own import installs it after
    assert seen - {"main.py"} == {"pkg/__init__.py", "pkg/m.py", "data.json", "dir:pkg"}


def test_perf_against_last_is_the_newest_release_tag(tmp_path):
    def git(*a):
        return subprocess.run(["git", "-C", str(tmp_path), *a], check=True, capture_output=True, text=True)
    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    git("commit", "-q", "--allow-empty", "-m", "a")
    for tag in ("v0.9.0", "v0.15.1", "v0.15.0", "nightly"):
        git("tag", tag)
    assert gf.last_tag(tmp_path) == "v0.15.1"


def test_prepare_fetches_only_perf_against_tag_without_silencing_errors(monkeypatch):
    import types
    cmds = []

    def fake_ssh(self, cmd, **kw):
        cmds.append(cmd)
        if "worktree add" in cmd:
            return types.SimpleNamespace(returncode=0, stdout="", stderr="")
        return types.SimpleNamespace(returncode=0, stdout="ok", stderr="")

    h = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": "/r", "perf_against": "v0.63.0",
                        "lock": "/l/card{card}.lock"}, "a" * 40)
    monkeypatch.setattr(gf.Host, "ssh", fake_ssh)
    h.prepare()
    prep = cmds[0]
    assert "fetch -q --tags origin" not in prep
    assert "rev-parse -q --verify v0.63.0^{commit}" in prep
    assert "fetch origin tag v0.63.0" in prep


def test_a_dead_card_is_retired_and_its_leg_runs_on_another_card(tmp_path):
    host = _host("qb2", "bh", tmp_path)
    legs = [gf.Leg(f"ux:m{i}", [], "ux") for i in range(6)]
    ran = []

    def execute(h, card, leg):
        time.sleep(0.01)
        res = {"leg": leg.name, "arch": h.arch, "verdict": "PASS", "worker": f"qb2:{card}"}
        if card == 1:
            raise gf.CardDead({**res, "verdict": "FAIL"}, "TT_THROW: failed to initialize FW")
        ran.append((card, leg.name))
        return res

    res = gf.Gate({"bh": list(legs)}, [(host, 0), (host, 1)], set(), execute, tmp_path).run()
    assert sorted(r["leg"] for r in res) == sorted(lg.name for lg in legs)
    assert {r["verdict"] for r in res} == {"PASS"}
    assert {c for c, _ in ran} == {0}


@pytest.mark.parametrize("deaths, rejoins", [(1, True), (9, False)])
def test_a_dead_card_rejoins_once_its_mark_clears_but_not_forever(tmp_path, monkeypatch, deaths, rejoins):
    """rel-e9cf3b8df, 12-29: qb2:0 was recovered 3 min after it was retired and idled for the rest of the run."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    host = _host("qb2", "bh", tmp_path)
    mark = gf.LOCAL_BLOCKS / "cardblock-qb2-1"
    mark.parent.mkdir(exist_ok=True)
    monkeypatch.setattr(gf, "report_dead_card", lambda h, card, why: (
        mark.touch(), threading.Timer(0.05, mark.unlink).start()))
    ran, died = [], []

    def execute(h, card, leg):
        time.sleep(0.05)
        res = {"leg": leg.name, "arch": h.arch, "verdict": "PASS", "worker": f"qb2:{card}"}
        if card == 1 and len(died) < deaths:
            died.append(leg.name)
            raise gf.CardDead({**res, "verdict": "FAIL"}, "device bring-up failed the local-dispatch check")
        ran.append(card)
        return res

    legs = [gf.Leg(f"ux:m{i}", [], "ux") for i in range(30)]
    res = gf.Gate({"bh": list(legs)}, [(host, 0), (host, 1)], set(), execute, tmp_path).run()
    assert sorted(r["leg"] for r in res) == sorted(lg.name for lg in legs)
    assert {r["verdict"] for r in res} == {"PASS"}
    assert (1 in ran) == rejoins
    assert len(died) == (1 if rejoins else 1 + gf.CARD_REJOINS)


def test_a_retired_card_is_handed_to_chip_recover_as_dirty(tmp_path, monkeypatch):
    hook = tmp_path / "chip_recover.py"
    hook.write_text("import sys, pathlib; pathlib.Path(sys.argv[0]).with_suffix('.args').write_text(' '.join(sys.argv[1:]))\n")
    monkeypatch.setattr(gf, "CHIP_RECOVER", hook)
    gf.report_dead_card("qb2", 3, "tail\nCARD_OPEN")
    assert hook.with_suffix(".args").read_text() == "release qb2 3 --holder release-gate --dead CARD_OPEN"
    gf.report_dead_card("qb2", 3, "")              # an empty reason still hands the card off
    assert hook.with_suffix(".args").read_text().endswith("--dead ?")


def test_a_leg_that_kills_two_cards_is_recorded_as_it_ran(tmp_path):
    host = _host("qb2", "bh", tmp_path)
    killed = []

    def execute(h, card, leg):
        killed.append(card)
        raise gf.CardDead({"leg": leg.name, "arch": h.arch, "verdict": "FAIL",
                           "worker": f"qb2:{card}"}, "ARC core (8, 0) failed to start.")

    res = gf.Gate({"bh": [gf.Leg("ux:killer", [], "ux")]}, [(host, 0), (host, 1), (host, 2)], set(),
                  execute, tmp_path).run()
    assert [r["verdict"] for r in res] == ["FAIL"] and len(killed) == 2


def test_a_leg_no_card_is_left_to_run_is_unrun_and_fails_the_gate(tmp_path):
    host = _host("qb2", "bh", tmp_path)

    def execute(h, card, leg):
        raise gf.CardDead({"leg": leg.name, "arch": h.arch, "verdict": "FAIL",
                           "worker": f"qb2:{card}"}, "TT_THROW: failed to initialize FW")

    legs = [gf.Leg("ux:a", [], "ux"), gf.Leg("ux:b", [], "ux")]
    res = gf.Gate({"bh": legs}, [(host, 0)], set(), execute, tmp_path).run()
    assert {r["leg"]: r["verdict"] for r in res} == {"ux:a": "UNRUN", "ux:b": "UNRUN"}
    assert not gf.write_verdict(tmp_path, "f" * 40, ["bh"], res)


def test_the_card_probe_reads_dead_only_when_it_ran_and_did_not_dispatch(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "CARD_PROBE_GAP_S", 0)
    host = gf.Host("qb2", {"arch": "bh", "card_type": "p300c", "root": str(tmp_path),
                           "lock": "/tmp/chip{card}.lock"}, "f" * 40)
    seen = []

    def fake(stdout):
        def ssh(cmd, **kw):
            seen.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, stdout, "")
        return ssh

    host.ssh = fake("CARD_PROBE_START\nCARD_OPEN\nCARD_HEALTHY\n")
    assert host.card_dead(1) is None
    assert "TT_VISIBLE_DEVICES=1" in seen[-1] and "flock -w" in seen[-1] and "/tmp/chip1.lock" in seen[-1]
    host.ssh = fake("")                                       # never got the flock
    assert host.card_dead(1) is None
    host.ssh = fake("CARD_PROBE_START\nTT_THROW: Device 0 init: failed to initialize FW!\n")
    assert "failed to initialize FW" in host.card_dead(1)
    assert len(seen) == 1 + 1 + gf.CARD_PROBE_TRIES
    outs = iter(["CARD_PROBE_START\nRuntimeError: lease held\n", "CARD_PROBE_START\nCARD_OPEN\nCARD_HEALTHY\n"])
    host.ssh = lambda cmd, **kw: subprocess.CompletedProcess(cmd, 0, next(outs), "")
    assert host.card_dead(1) is None              # a failed leg's workers let go: not dead

    # With a booker configured, probe_card checks `book.py active <card>` both before flock and inside it
    # (ignoring bare held:unbooked inside flock, because the probe itself holds the flock by then).
    booked = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": str(tmp_path),
                              "lock": "/tmp/card{card}.lock", "book": "perf/spd/book.py"}, "f" * 40)
    bseen = []
    booked.ssh = lambda cmd, **kw: (bseen.append(cmd), subprocess.CompletedProcess(cmd, 0, "", ""))[1]
    assert booked.card_dead(1) is None
    assert len(bseen) == 1
    assert "python3 perf/spd/book.py active 1" in bseen[0]
    assert '!= held:unbooked' in bseen[0]
    assert bseen[0].index("active 1") < bseen[0].index("flock -w") < bseen[0].index("CARD_PROBE_START")


SHARED = [256, 512, 640, 768, 896, 1024]
RUNGS = {"p150a": {"boltz2": SHARED + [1152, 1280, 1408, 1536], "rf3": SHARED + [1088, 1152, 1280, 1408, 1536]},
         "tt-galaxy-wh-l": {"boltz2": SHARED + [1280, 1536], "rf3": SHARED + [1088, 1280, 1536]},
         "*": {"boltz2": SHARED, "rf3": SHARED + [1088]}}


def test_a_ladder_runs_as_rung_groups_that_keep_the_exponent_rungs_together():
    legs = {lg.name: lg for lg in gf.build_legs({**ROSTER, "rungs": RUNGS}, [], 1) if lg.family == "ladder"}
    assert sorted(legs) == ["ladder:boltz2@1152-1280", "ladder:boltz2@1408-1536", "ladder:boltz2@256-768",
                            "ladder:boltz2@896-1024", "ladder:rf3@1152-1280", "ladder:rf3@1408-1536",
                            "ladder:rf3@256-768", "ladder:rf3@896-1088"]
    a = legs["ladder:boltz2@256-768"]
    assert a.rungs == (256, 512, 640, 768)
    assert a.argv[-3:] == ["--size-ladder-part", "--size-ladder-rungs", "256,512,640,768"]
    assert gf.ladder_model(a.name) == "boltz2" and gf.out_group(a.name) == a.name
    # a tree whose roster carries no rungs keeps one leg per model
    assert [lg.name for lg in gf.build_legs(ROSTER, [], 1) if lg.family == "ladder"] == ["ladder:boltz2", "ladder:rf3"]


def test_a_rung_group_goes_only_to_a_card_whose_ladder_walks_it(tmp_path):
    roster = {"rungs": RUNGS}
    legs = {lg.name: lg for lg in gf.build_legs({**ROSTER, **roster}, [], 1) if lg.family == "ladder"}

    def host(ct):
        return gf.Host(ct, {"arch": "bh", "card_type": ct, "root": "/r"}, "f" * 40)

    p300c, p150a, wh = host("p300c"), host("p150a"), host("tt-galaxy-wh-l")
    assert gf.rungs_fit(roster, p300c, legs["ladder:boltz2@896-1024"])
    assert not gf.rungs_fit(roster, p300c, legs["ladder:boltz2@1408-1536"])
    assert gf.rungs_fit(roster, p150a, legs["ladder:boltz2@1408-1536"])
    assert gf.rungs_fit(roster, wh, legs["ladder:boltz2@1408-1536"])       # 1536
    assert gf.rungs_fit(roster, wh, legs["ladder:boltz2@1152-1280"])        # 1280
    assert not gf.rungs_fit(roster, p300c, legs["ladder:rf3@1152-1280"])
    assert gf.rungs_fit(roster, p300c, gf.Leg("rg:x", [], "rg"))



def test_record_abb3_leg_only_with_its_flag_and_only_on_p300c():
    assert gf.ABB3_LEG not in [lg.name for lg in gf.build_legs(ROSTER, [], 1)]
    leg = {lg.name: lg for lg in gf.build_legs(ROSTER, [], 1, record_abb3=True)}[gf.ABB3_LEG]
    assert leg.family == "record" and leg.workdir and leg.card_types == ("p300c",)

    class H:
        def __init__(self, ct):
            self.cfg = {"card_type": ct}
    assert gf.type_fits(H("p300c"), leg) and not gf.type_fits(H("p150a"), leg)
    assert gf.type_fits(H("p150a"), gf.Leg("x", [], "rg"))


MODEL_REC = """# The model gate.
RECORDED-AT: {sha} scripts/abb3_port/model_gate.py
#
=== raw ===
{rows}"""
STEP_REC = """# The step gate.
RECORDED-AT: {sha} scripts/abb3_port/step_gate.py
#
== --micro 8 ==
TT_FATAL: Out of Memory: Not enough space to allocate 100663296 B DRAM buffer
== default: --micro 4 ==
{step}"""
ARM = "  ok   frames  1.0e-02  0.0e+00\n  {v} angles  {a}  0.0e+00\n  grad on   atom14 positions: max 0.2 A\n"
STEP = ("  taped device parameters: 500\n  step   1  19.7 s  loss 4.9937\n  step  10  19.0 s  loss {l10}\n"
        "STEP: median 19.379 s over 10 COMPLETE steps\n"
        "CLOCK: AICLK during the run: card 0 min 1343 median 1350 max 1350 MHz over 80\n"
        "DRAM: peak 30981 MB of the card's 32640 MB\n")


def _abb3_tree(tmp_path, arms, step, step_rc=0, oom=True):
    """A tree whose abb3 gate scripts print canned output, and its committed records."""
    (tmp_path / "scripts/abb3_port").mkdir(parents=True)
    (tmp_path / "perf/abb3_port").mkdir(parents=True)
    (tmp_path / "out").mkdir()
    (tmp_path / "arms.json").write_text(json.dumps(arms))
    (tmp_path / "scripts/abb3_port/model_gate.py").write_text(
        "import json, sys\nfrom pathlib import Path\n"
        "a = json.loads((Path(__file__).parents[2] / 'arms.json').read_text())[sys.argv[4] + '/' + sys.argv[2]]\n"
        "print(a); sys.exit('FAIL' in a)\n")
    (tmp_path / "scripts/abb3_port/step_gate.py").write_text(
        "import sys\n"
        f"if '--micro' in sys.argv:\n    print({'TT_FATAL: Out of Memory: Not enough space to allocate 67108864 B' if oom else 'ok'!r}); sys.exit({int(oom)})\n"
        f"print({step!r}); sys.exit({step_rc})\n")
    return tmp_path


def _abb3_run(tree, sha="b" * 40):
    return subprocess.run([sys.executable, "-c", gf.ABB3_RECORD, str(tree / "out"), sha, "qb2:3", "p300c",
                           str(gf.ABB3_LOSS_TOL), *gf.ABB3_FILES], cwd=tree, capture_output=True, text=True)


def _abb3_commit(tree, arms, step):
    order = [arms[f"{s}/{t}"] for s in ("0.05", "0.3") for t in ("64", "256")]
    (tree / gf.ABB3_FILES[0]).write_text(MODEL_REC.format(sha="a" * 40, rows="".join(order)))
    (tree / gf.ABB3_FILES[1]).write_text(STEP_REC.format(sha="a" * 40, step=step))


ARMS = {f"{s}/{t}": ARM.format(v="ok  ", a="1.5e-02") for s in ("0.05", "0.3") for t in ("64", "256")}
ARMS["0.3/256"] = ARM.format(v="FAIL", a="5.11e-02")


def test_record_abb3_rerecords_when_every_row_matches(tmp_path):
    tree = _abb3_tree(tmp_path, ARMS, STEP.format(l10="4.9911"))
    _abb3_commit(tree, ARMS, STEP.format(l10="4.9910"))   # a last-digit loss move is within tolerance
    r = _abb3_run(tree)
    assert r.returncode == 0, r.stderr
    model = (tree / "out/model_gate_qb1c3.txt").read_text()
    step = (tree / "out/step_gate_default_qb1c3.txt").read_text()
    assert f"RECORDED-AT: {'b' * 40} scripts/abb3_port/model_gate.py" in model and "a" * 40 not in model
    assert "identical to the aaaaaaaaa record, which still FAILs angles at 5.11e-02 (sigma 0.3, 256 tokens)" \
        in " ".join(ln.lstrip("# ") for ln in model.splitlines())
    assert model.index("RE-RECORDED") < model.index("=== raw ===")
    flat = " ".join(ln.lstrip("# ") for ln in step.splitlines())
    assert "Losses 4.9937 / 4.9911 at steps 1, 10, 500 taped parameters and the 30981 MB DRAM peak" in flat
    assert "67,108,864 B request" in flat and "AICLK median 1350 (min 1343)" in flat
    assert (tree / "out/model_gate.txt").exists() and (tree / "out/step_gate_micro8.txt").exists()


@pytest.mark.parametrize("change", ["row", "loss", "peak", "fits"])
def test_record_abb3_fails_on_any_difference(tmp_path, change):
    arms, step, oom = dict(ARMS), STEP.format(l10="4.9911"), True
    committed = dict(ARMS)
    if change == "row":
        arms["0.05/64"] = ARM.format(v="ok  ", a="1.6e-02")
    elif change == "loss":
        step = STEP.format(l10="4.9921")
    elif change == "peak":
        step = step.replace("30981", "31002")
    else:
        oom = False
    tree = _abb3_tree(tmp_path, arms, step, oom=oom)
    _abb3_commit(tree, committed, STEP.format(l10="4.9911"))
    r = _abb3_run(tree)
    assert r.returncode != 0 and "abb3 records do not match" in r.stderr
    assert not (tree / "out/model_gate_qb1c3.txt").exists()


def test_a_record_runs_once_per_card_type_the_gate_holds():
    legs = {lg.name: lg for lg in gf.build_legs(ROSTER, [], 1, "", "rf3", record_cards=("p150a", "p300c"))
            if lg.family == "record"}
    assert sorted(legs) == ["record:rf3@p150a", "record:rf3@p300c"]
    assert legs["record:rf3@p300c"].card_types == ("p300c",)
    assert gf.ladder_model("record:rf3@p300c") == "rf3"
    qb1 = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "lock": "/l{card}", "root": "/r"}, "a" * 40)
    assert gf.type_fits(qb1, legs["record:rf3@p150a"]) and not gf.type_fits(qb1, legs["record:rf3@p300c"])


def test_a_chip_marked_bad_by_any_of_the_three_marks_is_reported(tmp_path):
    h = _host("qb2", "bh", tmp_path)
    assert h.marked_bad(0) is None
    for mark in (tmp_path / "locks" / "chip0.BAD", tmp_path / "host-state" / "cardblock-qb2-0",
                 tmp_path / "pc-state" / "cardblock-qb2-0"):
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.touch()
        assert h.marked_bad(0) == str(mark) and h.marked_bad(1) is None
        mark.unlink()
    (tmp_path / "host-state" / "cardblock-qb2-0.cleared-2026-10-14").touch()
    assert h.marked_bad(0) is None


def test_a_worker_on_a_chip_marked_bad_runs_no_leg_and_its_legs_run_elsewhere(tmp_path):
    """rec-c2b4b898e, 10-14: qb2:0 carried chip0.BAD and a cardblock, gate.json still listed it,
    and protenix-v2 ran (and deadlocked) there."""
    (tmp_path / "locks").mkdir()
    (tmp_path / "locks" / "chip0.BAD").touch()
    h = _host("qb2", "bh", tmp_path)
    legs = [lg for lg in _legs() if lg.card]
    ran = []

    def execute(host, card, leg):
        ran.append(card)
        return {"leg": leg.name, "arch": "bh", "verdict": "PASS", "worker": f"qb2:{card}"}

    res = gf.Gate({"bh": list(legs)}, [(h, 0), (h, 1)], {("qb2", 1)}, execute, tmp_path).run()
    assert set(ran) == {1} and len(res) == len(legs)


def test_a_chip_blocked_while_its_leg_waits_in_the_flock_runs_nothing_and_requeues(tmp_path):
    """rel-87c21ded8 bh/pytest_device_0-4, 12-19: queued on qb1 node 0 at 03:30Z, the cardblock landed at 03:49Z
    while the leg sat in the card's flock, and it exec'd on the dirty chip at 04:31Z. The leg must read the marks
    after it gets the flock, run nothing, and come back to the worker as a requeue (execute returns None)."""
    import fcntl
    h = gf.Host("qb1", {"arch": "bh", "card_type": "p150a", "root": str(tmp_path),
                        "lock": str(tmp_path / "card{card}.lock")}, "a" * 40)
    (tmp_path / "trees" / ("a" * 12)).mkdir(parents=True)
    ran = tmp_path / "ran"
    leg = gf.Leg("pytest_device_0-4", ["touch", str(ran)], "parity")
    out = tmp_path / "out"
    with open(tmp_path / "card0.lock", "w") as held:
        fcntl.flock(held, fcntl.LOCK_EX)
        p = subprocess.Popen(["bash", "-c", h.command(leg, 0, str(out))], stdout=subprocess.PIPE, text=True)
        time.sleep(1)
        (tmp_path / "host-state").mkdir()
        (tmp_path / "host-state" / "cardblock-qb1-0").touch()
    text, _ = p.communicate(timeout=30)
    assert p.returncode == gf.CARD_BLOCKED_RC and gf.CARD_BLOCKED in text and not ran.exists()
    assert "##LEG-START" not in text

    (tmp_path / "host-state" / "cardblock-qb1-0").unlink()
    p = subprocess.run(["bash", "-c", h.command(leg, 0, str(tmp_path / "out2"))], capture_output=True, text=True)
    assert p.returncode == 0 and ran.exists()

    def run(host, card, leg, rdir, f):
        f.write(f"{gf.CARD_BLOCKED} /x/cardblock-qb1-0\n")
        return gf.CARD_BLOCKED_RC
    old = gf.run_over_ssh
    gf.run_over_ssh = run
    try:
        assert gf.make_executor("a" * 40, tmp_path / "gate", None, {}, "o")(h, 0, leg) is None
    finally:
        gf.run_over_ssh = old


def test_a_serving_galaxy_that_lends_no_chip_reads_as_paused(tmp_path, monkeypatch):
    """pool.sh starts nothing on a JapanFold-serving box with no chip lent, so its legs go elsewhere, but only once
    none has been lent for NONE_LENT_S: one read between two lends is the agent recalling a chip, not a lent box."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    (stub / "systemctl").chmod(0o755)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    (lend / "0.lent").write_text('{"node": "0", "recall_at": 1792800000}')
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")

    h = gf.Host("g110", {"arch": "wh", "card_type": "wh", "root": str(tmp_path), "ssh": "localhost",
                         "pool": {"queue": str(tmp_path / "pool" / "queue")}}, "f" * 40)

    def paused(ago=0):
        h.lend = (float("-inf"),) + h.lend[1:]
        h.read_lend()
        if ago and h.lend[4] is not None:
            h.lend = h.lend[:4] + (h.lend[4] - ago,) + h.lend[5:]
        return h.lent(gf.Leg("ux:opendde", [], "ux"))

    assert not paused()                               # every chip recalled, at one read
    assert not paused()                               # still within NONE_LENT_S: the first read is kept
    assert paused(gf.NONE_LENT_S)                     # none lent for NONE_LENT_S
    (lend / "1.lent").write_text('{"node": "1", "recall_at": null}')
    assert not paused()                               # one chip lent: the pool can start a leg
    (lend / "1.lent").unlink()
    assert not paused()                               # a lend in between restarts the clock
    (stub / "systemctl").write_text("#!/bin/sh\nexit 3\n")
    assert not paused(gf.NONE_LENT_S)                 # no agent: an SPD box, its own pool rules


def _serving_box(tmp_path, monkeypatch, recalled_ago=None, job="2-row-a.sh"):
    """A serving box with no chip lent, on a host clock an hour ahead of the runner's, so a job queued now has
    waited an hour there (a file's ctime cannot be set)."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    (stub / "date").write_text(f"#!/bin/sh\necho $(($({shutil.which('date')} +%s) + 3600))\n")
    for f in stub.iterdir():
        f.chmod(0o755)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    if recalled_ago is not None:
        (lend / "0.recalled").write_text("0 pool\n")
        at = time.time() + 3600 - recalled_ago
        os.utime(lend / "0.recalled", (at, at))
    (tmp_path / "spd" / "galaxy").mkdir(parents=True)
    (tmp_path / "spd" / "galaxy" / "pool.sh").write_text("#!/bin/bash\nLEND_SKIP='(^|[-_])(openbind|openfold3|of3)'\n")
    (tmp_path / "pool" / "queue").mkdir(parents=True)
    if job:
        (tmp_path / "pool" / "queue" / job).write_text("")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    return gf.Host("g107", {"arch": "wh", "card_type": "wh", "root": str(tmp_path), "ssh": "localhost",
                            "pool": {"queue": str(tmp_path / "pool" / "queue")}}, "f" * 40)


def _paused(h):
    h.lend = (float("-inf"),) + h.lend[1:]
    h.read_lend()
    return h.lent(gf.Leg("ux:opendde", [], "ux"))


def test_a_box_that_stopped_lending_long_ago_is_paused_on_the_first_read(tmp_path, monkeypatch):
    """.107 on 2026-12-30 lent nothing from 09:02Z, and every new gate still queued WH legs there for 30 min."""
    h = _serving_box(tmp_path, monkeypatch, recalled_ago=5400)
    assert _paused(h)
    assert h.lend[1] is None                             # the age is not a LEND-AT
    lent = tmp_path / "japanfold" / "state" / "agent" / "lend" / "1.lent"
    lent.write_text('{"node": "1", "recall_at": null}')
    assert not _paused(h)
    lent.unlink()
    assert not _paused(h)                                # seen lending: the clock restarts now, not at old evidence


def test_a_box_that_lent_a_chip_minutes_ago_keeps_the_rest_of_the_half_hour(tmp_path, monkeypatch):
    h = _serving_box(tmp_path, monkeypatch, recalled_ago=600)
    assert not _paused(h)
    assert abs(time.time() - h.lend[4] - 600) < 30
    h.lend = h.lend[:4] + (h.lend[4] - (gf.NONE_LENT_S - 600),) + h.lend[5:]
    assert _paused(h)


def test_a_pool_job_that_ran_lately_counts_as_a_lend(tmp_path, monkeypatch):
    h = _serving_box(tmp_path, monkeypatch, recalled_ago=5400)
    (tmp_path / "pool" / "running").mkdir()
    at = time.time() + 3600 - 600
    os.utime(tmp_path / "pool" / "running", (at, at))
    assert not _paused(h)
    assert abs(time.time() - h.lend[4] - 600) < 30


def test_a_box_being_drained_for_the_pool_is_not_seeded_as_paused(tmp_path, monkeypatch):
    h = _serving_box(tmp_path, monkeypatch, recalled_ago=5400)
    (tmp_path / "glx").mkdir()
    (tmp_path / "glx" / "LENDING").write_text("rel since 1794200760\n")
    assert not _paused(h) and h.lend[4] is None


@pytest.mark.parametrize("why", ["no stamp", "unreadable lend dir", "empty queue", "only LEND_SKIP jobs"])
def test_a_box_without_evidence_starts_the_no_chip_clock_at_the_read(tmp_path, monkeypatch, why):
    """Old stamps with nothing waiting are a healthy idle box: the agent lends only for queued jobs."""
    h = _serving_box(tmp_path, monkeypatch, recalled_ago=None if why == "no stamp" else 5400,
                     job={"empty queue": None, "only LEND_SKIP jobs": "2-row-openfold3.sh"}.get(why, "2-row-a.sh"))
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    if why == "unreadable lend dir":
        lend.chmod(0)
    try:
        assert not _paused(h)
        assert abs(time.time() - h.lend[4]) < 30
    finally:
        lend.chmod(0o755)


def test_a_box_glx_elastic_is_draining_for_the_pool_keeps_its_legs(tmp_path, monkeypatch):
    """While glx_elastic drains a box it lends to a pool borrower, the agent is still up and lends no chip. That box is
    about to run every pool job, so it is neither paused nor in lend mode. rel-cc61bed92 (11-09): .110's drain for the
    gate read as "no chip lent" and both whole-box legs were taken back to a serving box 6 min before the lend landed."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    (stub / "systemctl").chmod(0o755)
    (tmp_path / "japanfold" / "state" / "agent" / "lend").mkdir(parents=True)
    (tmp_path / "spd" / "galaxy").mkdir(parents=True)
    (tmp_path / "spd" / "galaxy" / "pool.sh").write_text("#!/bin/bash\nLEND_SKIP='(^|[-_])(openbind|openfold3|of3)'\n")
    (tmp_path / "glx").mkdir()
    (tmp_path / "glx" / "LENDING").write_text("rel since 1794200760\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    h = gf.Host("g110", {"arch": "wh", "card_type": "wh", "root": str(tmp_path), "ssh": "localhost",
                         "pool": {"queue": str(tmp_path / "pool" / "queue")}}, "f" * 40)

    def lent(leg, ago=0):
        h.lend = (float("-inf"),) + h.lend[1:]
        h.read_lend()
        if ago and h.lend[4] is not None:
            h.lend = h.lend[:4] + (h.lend[4] - ago,) + h.lend[5:]
        return h.lent(gf.Leg(leg, [], leg.split(":")[0]))

    assert not lent("ladder:opendde", gf.NONE_LENT_S) and not lent("ladder:openfold3")
    (tmp_path / "glx" / "LENDING").unlink()              # lend abandoned: the box serves again
    assert lent("ladder:openfold3")                       # lend mode skips OF3 again at once
    assert not lent("ladder:opendde")                     # and the no-chip clock starts over
    assert lent("ladder:opendde", gf.NONE_LENT_S)


def test_lend_mode_holds_no_leg_its_pool_skips(tmp_path, monkeypatch):
    """A serving box with chips lent never starts a LEND_SKIP job (OpenFold3 family), so for those legs it reads as
    paused and only they go elsewhere. rel-f4177cee0: 16 WH OF3-family legs sat 38 h in .107's lend-mode queue."""
    stub = tmp_path / "bin"
    stub.mkdir()
    (stub / "systemctl").write_text("#!/bin/sh\nexit 0\n")
    (stub / "systemctl").chmod(0o755)
    lend = tmp_path / "japanfold" / "state" / "agent" / "lend"
    lend.mkdir(parents=True)
    (lend / "1.lent").write_text('{"node": "1", "recall_at": null}')
    (tmp_path / "spd" / "galaxy").mkdir(parents=True)
    (tmp_path / "spd" / "galaxy" / "pool.sh").write_text("#!/bin/bash\nLEND_SKIP='(^|[-_])(openbind|openfold3|of3)'\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("PATH", f"{stub}:{os.environ['PATH']}")
    h = gf.Host("g107", {"arch": "wh", "card_type": "wh", "root": str(tmp_path), "ssh": "localhost",
                         "pool": {"queue": str(tmp_path / "pool" / "queue")}}, "f" * 40)
    h.read_lend()
    assert h.lent(gf.Leg("capacity:openbind", [], "capacity")) and h.lent(gf.Leg("parity:openfold3-8hel-msa", [], "parity"))
    assert not h.lent(gf.Leg("ladder:opendde", [], "ladder")) and not h.lent(gf.Leg("perf", [], "perf"))
    # a reserved chip starts a LEND_SKIP leg whose cap ends before the reservation, as pool.sh does (rel-1cf560aa6)
    (lend / "2.lent").write_text('{"node": "2", "recall_at": null, "reserved_until": %d.0}' % (time.time() + 3600))
    h.lend = (float("-inf"),) + h.lend[1:]
    h.read_lend()
    assert not h.lent(gf.Leg("parity:openfold3-8hel-msa", [], "parity", known_s=600))
    assert h.lent(gf.Leg("ladder:openfold3", [], "ladder", known_s=7200))     # outlasts the reservation
    assert h.lend[1] is None                                                   # the reservation is not a LEND-AT
    (stub / "systemctl").write_text("#!/bin/sh\nexit 3\n")
    h.lend = (float("-inf"),) + h.lend[1:]
    h.read_lend()
    assert not h.lent(gf.Leg("capacity:openbind", [], "capacity"))   # no agent: an SPD box runs every job


def test_a_pool_job_declares_its_expected_wall_as_its_cap_so_a_reserved_lend_can_start_it(tmp_path):
    """pool.sh starts a LEND_SKIP job on a reserved chip (at most 2 h) only when `now + cap` ends before the
    reservation. The cap it read off `timeout 14400` never fit, so f4177cee0's WH OF3 ladders sat queued (11-02)."""
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(tmp_path / "queue"), "prio": 0, "row": "spd-shipflow"}}, "b" * 40)
    leg = gf.Leg("ladder:openfold3", ["PY", "-c", "pass"], "ladder")
    job = gf.pool_job(h, leg, str(tmp_path / "r"), "0-spd-shipflow-x-ladder_openfold3")
    assert "timeout" in job and f"\n# cap: {gf.BUDGET['ladder']}\n" in job   # unknown wall: no reserve fits it
    leg.known_s = 3900
    assert "\n# cap: 3900\n" in gf.pool_job(h, leg, str(tmp_path / "r"), "x")


def _work_repo(tmp_path):
    """A repo whose release_gate.py holds the constants a wall depends on. commit(**changes) -> its sha."""
    repo = tmp_path / "repo"
    (repo / "scripts").mkdir(parents=True)
    consts = {"DEFAULT_ARMS": ("rf3", "rf3-warm"), "RF3_WARM_SIZES": (640, 768), "RF3_FLOOR": 0.5,
              "SIZE_LADDER_RUNGS": (256, 512), "UNRELATED": 1}

    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], check=True, capture_output=True, text=True).stdout.strip()

    def commit(note="", **changes):
        consts.update(changes)
        (repo / "scripts" / "release_gate.py").write_text(
            f"# {note}\n" + "".join(f"{k} = {v!r}\n" for k, v in consts.items()))
        git("add", "."), git("commit", "-qm", "x", "--allow-empty")
        return git("rev-parse", "HEAD")
    git("init", "-q"), git("config", "user.email", "t@t"), git("config", "user.name", "t")
    return repo, commit


def _caps(tmp_path, repo, sha, walls, prior=()):
    """{leg: (its pool job's `# cap:`, leg)} at `sha` for a ledger holding one pass of each of `walls`."""
    led = gf.Ledger(tmp_path / "ledger")
    for i, (name, (at, wall)) in enumerate(walls.items()):
        led.put(f"k{i}", {"leg": name, "arch": "wh", "sha": at, "wall_s": wall, "ended": "1"})
    legs = [gf.Leg(n, ["PY", "-c", "pass"], n.split(":")[0]) for n in walls]
    gf.set_walls(legs, led, "wh", list(prior), sha, repo)
    h = gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "ssh": "localhost",
                      "lock": str(tmp_path / "chip{card}.lock"), "python": sys.executable,
                      "pool": {"queue": str(tmp_path / "queue"), "prio": 0, "row": "spd-shipflow"}}, "b" * 40)
    cap = lambda lg: int(re.search(r"\n# cap: (\d+)\n", gf.pool_job(h, lg, str(tmp_path / "r"), "x"))[1])
    return {lg.name: (cap(lg), lg) for lg in legs}


def test_a_wall_from_a_different_ladder_is_not_the_cap(tmp_path):
    """rg:rf3-warm grew two sizes and was capped by the 154 s of its shorter self: the pool would have killed
    it at 492 s (e3d73c731c, 12-31). The same holds for a ladder leg whose rungs changed."""
    repo, commit = _work_repo(tmp_path)
    old = commit()
    new = commit(RF3_WARM_SIZES=(640, 768, 1536), SIZE_LADDER_RUNGS=(256, 512, 1024))
    long = gf.BUDGET["ladder"]                                  # a stale wall that outlasts the flat budget
    walls = {"rg:rf3-warm": (old, 154), "ladder:rf3": (old, 4000), "ladder:boltz2": (old, long),
             "ladder:opendde": ("0" * 40, 900)}                 # a commit this clone does not have
    stopped = {"leg": "rg:rf3-warm", "sha": old, "rc": gf.TIMED_OUT, "wall_s": 200}
    got = _caps(tmp_path, repo, new, walls, [stopped])
    assert got["rg:rf3-warm"][0] == gf.BUDGET["rg"]
    assert got["ladder:rf3"][0] == got["ladder:opendde"][0] == gf.BUDGET["ladder"]
    assert got["ladder:boltz2"][0] == got["ladder:boltz2"][1].budget == round(gf.BUDGET_X * long)


def test_an_unchanged_leg_keeps_its_known_wall(tmp_path):
    repo, commit = _work_repo(tmp_path)
    old = commit()
    edited = commit("a comment", UNRELATED=2)
    walls = {"rg:rf3": (old, 600), "rg:rf3-warm": (old, 154), "ladder:rf3": (old, 4000), "ux:boltz2": ("0" * 40, 30)}
    got = _caps(tmp_path, repo, edited, walls)
    assert {n: c for n, (c, _) in got.items()} == {n: w for n, (_, w) in walls.items()}
    # RF3_WARM_* is rg:rf3-warm's work, not rg:rf3's
    got = _caps(tmp_path, repo, commit(RF3_WARM_SIZES=(640,)), walls)
    assert got["rg:rf3"][0] == 600 and got["rg:rf3-warm"][0] == gf.BUDGET["rg"]
    # an older pass of today's work beats a newer pass of different work
    led = gf.Ledger(tmp_path / "ledger")
    led.put("newer", {"leg": "rg:rf3-warm", "arch": "wh", "sha": commit(RF3_WARM_SIZES=(96,)), "wall_s": 9,
                      "ended": "2"})
    leg = gf.Leg("rg:rf3-warm", [], "rg")
    gf.set_walls([leg], led, "wh", [], edited, repo)
    assert leg.expect_s == 154 and not leg.stale


def test_a_chip_whose_mark_clears_mid_gate_rejoins_it(tmp_path, monkeypatch):
    """11-17: qb2:2 and :3 were cleared at 14:58Z, the gate ran WH legs until 20:23Z, and every BH leg
    ended UNRUN because a worker that saw a mark once left for good. A benched chip waits while any
    other worker runs, and rejoins when its mark goes."""
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.05)
    (tmp_path / "locks").mkdir()
    mark = tmp_path / "locks" / "chip0.BAD"
    mark.touch()
    h = _host("qb2", "bh", tmp_path)
    legs = [lg for lg in _legs() if lg.card]
    ran = []

    def execute(host, card, leg):
        ran.append(card)
        if card == 1:                  # the other chip holds the gate open, then the mark clears
            mark.unlink(missing_ok=True)
            time.sleep(0.5)
        return {"leg": leg.name, "arch": "bh", "verdict": "PASS", "worker": f"qb2:{card}"}

    res = gf.Gate({"bh": list(legs)}, [(h, 0), (h, 1)], set(), execute, tmp_path).run()
    assert 0 in ran and len(res) == len(legs)


def test_no_leg_starts_into_a_whole_box_window(tmp_path, monkeypatch):
    """A feed window booking every card of a box is a timed whole-box run (11-29): from
    QUIET_LEAD_S before it to its end no leg starts on that host, nor earlier if it is expected to still run then. A
    window on some of the cards, or one already over, holds nothing."""
    now = int(time.time())
    dev = tmp_path / "dev"
    for n in ("0", "1", "by-id"):
        (dev / n).mkdir(parents=True)
    (tmp_path / "spd" / "feed").mkdir(parents=True)
    (tmp_path / "spd" / "feed" / "windows.tsv").write_text(
        f"{now - 7200}\t{now - 3600}\tover\t0,1\twhole box, over\n"
        f"{now + 600}\t{now + 900}\tone-card\t0\tone card\n"
        f"{now + 3600}\t{now + 7200}\tretime\t0,1\twhole box\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(gf, "QUIET", gf.QUIET.replace("/dev/tenstorrent", str(dev)))
    h = _host("qb2", "bh", tmp_path)
    h.read_lend()
    assert h.quiet == ((now + 3600, now + 7200),)
    short, long = gf.Leg("a", [], "check", known_s=600), gf.Leg("b", [], "check", known_s=3000)
    assert not h.lent(short) and h.lent(long)       # 3000 s reaches the 900 s lead of a window 3600 s out
    h.quiet = ((now - 10, now + 60),)
    assert h.lent(short)
    h.quiet = ((now - 100, now - 10),)
    assert not h.lent(short)
    pool = _pool_host("g111", tmp_path)             # a pool host reads the same record, and LEND-AT stays clean
    pool.lend = (float("-inf"),) + pool.lend[1:]
    pool.read_lend()
    assert pool.quiet == ((now + 3600, now + 7200),) and pool.lend[1] is None


def test_a_yield_host_starts_a_leg_only_in_the_gap_before_its_cards_next_booking(tmp_path, monkeypatch):
    """qb2's chips 0-2 went to a tier-B grade on 11-29 and every leg's `book.py take` pushed its lanes later (14-19 h).
    On a `"yield"` host a leg starts on a card only if it ends before that card's next window of another row; a
    gate's own booking, a feed job's, a window on another card or one over holds nothing, and a host without the key takes as before."""
    now = int(time.time())
    (tmp_path / "spd" / "feed").mkdir(parents=True)
    (tmp_path / "spd" / "feed" / "windows.tsv").write_text(
        f"{now - 7200}\t{now - 3600}\tgrade-old\t0,1,2\tover\n"
        f"{now - 60}\t{now + 900}\trelease:spd_qb2_chip2:77\t2\ta gate leg\n"
        f"{now - 60}\t{now + 6300}\tfeed:8-row-f-seeds-qb2-x\t2\tspd-feed\n"
        f"{now - 60}\t{now + 3600}\tgrade-c0\t0\trunning\n"
        f"{now + 1800}\t{now + 9000}\tgrade-c1\t1\tin 30 min\n")
    monkeypatch.setenv("HOME", str(tmp_path))
    for n in "0123":
        (tmp_path / "dev" / n).mkdir(parents=True)
    monkeypatch.setattr(gf, "QUIET", gf.QUIET.replace("/dev/tenstorrent", str(tmp_path / "dev")))
    h = _host("qb2", "bh", tmp_path)
    h.cfg["yield"] = True
    h.read_lend()
    assert h.booked == ((now - 60, now + 3600, frozenset({0})), (now + 1800, now + 9000, frozenset({1})))
    short, long = gf.Leg("a", [], "check", known_s=600), gf.Leg("b", [], "check", known_s=3000)
    assert h.lent(short, 0) and h.lent(long, 0)             # the window runs
    assert not h.lent(short, 1) and h.lent(long, 1)         # 600 s fits the 1800 s gap, 3000 s does not
    assert not h.lent(short, 2) and not h.lent(long, 2)     # only a gate leg's own booking and a feed job there
    assert not h.lent(long, gf.POOL) and not h.lent(long)
    del h.cfg["yield"]
    assert not h.lent(long, 0)


def _timed_gate(tmp_path, monkeypatch, loads, execute, benched=()):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    hosts = [_host(n, "wh", tmp_path) for n in loads]
    for h in hosts:
        h.read_lend = lambda h=h: setattr(h, "lend", (time.time(),) + h.lend[1:]) or setattr(h, "load", loads[h.name])
        h.marked_bad = lambda card, h=h: "mark" if h.name in benched else None
    workers = [(h, c) for h in hosts for c in (0, 1)]
    todo = {"wh": [gf.Leg("rg:boltz2", [], "rg"), gf.Leg("perf", [], "perf", timed=True)]}
    return gf.Gate(todo, workers, {(h.name, 1) for h in hosts}, execute, tmp_path).run()


def test_the_timed_leg_runs_on_the_least_loaded_timed_host(tmp_path, monkeypatch):
    # rel-69dab5fb8 (11-29): perf wh went to g112 at 24/64 and read boltz2 -20.9 % with g107 at 11/64
    res = _timed_gate(tmp_path, monkeypatch, {"g103": 0.63, "g107": 0.17, "g112": 0.41}, lambda host, card, leg: {
        "leg": leg.name, "arch": "wh", "verdict": "PASS", "worker": f"{host.name}:{card}"})
    assert [r["worker"] for r in res if r["leg"] == "perf"] == ["g107:1"]


def test_a_timed_leg_does_not_wait_for_a_quieter_host_whose_chip_is_benched(tmp_path, monkeypatch):
    res = _timed_gate(tmp_path, monkeypatch, {"g103": 0.63, "g107": 0.17}, lambda host, card, leg: {
        "leg": leg.name, "arch": "wh", "verdict": "PASS", "worker": f"{host.name}:{card}"}, benched={"g107"})
    assert [r["worker"] for r in res if r["leg"] == "perf"] == ["g103:1"]


def test_a_timed_card_stays_for_a_leg_refused_just_before_its_rival_was_benched(tmp_path, monkeypatch):
    # rel-e84edcc7f (11-29): _take read g107 as quieter, g107's card was benched, the next read said
    # nobody was quieter and nothing was held back, so g103:1 left and perf wh was recorded UNRUN
    reads = iter([False])
    monkeypatch.setattr(gf.Gate, "_quietest", lambda self, host, rivals, lg: next(reads, True))
    res = _timed_gate(tmp_path, monkeypatch, {"g103": 0.63}, lambda host, card, leg: {
        "leg": leg.name, "arch": "wh", "verdict": "PASS", "worker": f"{host.name}:{card}"})
    assert [r["worker"] for r in res if r["leg"] == "perf"] == ["g103:1"]


@pytest.mark.parametrize("second", ["PASS", "FAIL"])
def test_a_timed_fail_runs_once_more_before_it_is_recorded(tmp_path, monkeypatch, capsys, second):
    loads = {"g107": 0.17, "g112": 0.41}
    ran = []

    def execute(host, card, leg):
        if leg.timed:
            ran.append(host.name)
            loads["g107"], loads["g112"] = 0.5, 0.1     # the first host fills up, the rerun moves
            host.lend = (float("-inf"),) + host.lend[1:]
        return {"leg": leg.name, "arch": "wh", "worker": f"{host.name}:{card}", "log": "perf.log",
                "verdict": "PASS" if not leg.timed else ("FAIL", second)[len(ran) - 1]}

    res = _timed_gate(tmp_path, monkeypatch, loads, execute)
    assert ran == ["g107", "g112"]
    assert [(r["verdict"], r["worker"]) for r in res if r["leg"] == "perf"] == [(second, "g112:1")]
    assert "perf wh read FAIL on g107:1 at load 0.17 per core" in capsys.readouterr().out


def test_host_env_expands_card_placeholder_in_command_and_probe():
    host = gf.Host("g33", {"ssh": "g33", "arch": "bh", "card_type": "p150a", "root": "/r",
                           "lock": "/r/lock_{card}.lock",
                           "env": {"TT_METAL_CACHE": "/r/mc-c{CARD}"}}, "a" * 40)
    leg = gf.Leg("parity:m", ["PY", "scripts/full_parity_gate.py", "--leg", "m"], "parity")
    cmd = host.command(leg, 7, "/r/out")
    assert "TT_METAL_CACHE=/r/mc-c7" in cmd
    assert 'mkdir -p "$TT_METAL_CACHE"' in cmd
    seen = []
    host.ssh = lambda c, **kw: (seen.append(c), subprocess.CompletedProcess([], 0, "CARD_PROBE_START\nCARD_HEALTHY\n", ""))[1]
    assert host.probe_card(7) is None
    assert "TT_METAL_CACHE=/r/mc-c7" in seen[0]
    assert "mkdir -p /r/mc-c7" in seen[0]



def test_flock_first_leaves_the_card_to_a_due_booking(tmp_path):
    """A booker that says rc 9 holds the leg off the lock and frees the waiters; any other failure does not."""
    lock, says, log = tmp_path / "spd_qbX_card2.lock", tmp_path / "rc", tmp_path / "log"
    book = tmp_path / "book.py"
    book.write_text(f"import sys\nif sys.argv[1] == 'turn': sys.exit(int(open({str(says)!r}).read()))\nprint(1, 2)\n")
    says.write_text("9")
    env = {**os.environ, "FLOCK_FIRST_ASK": "1", "FLOCK_FIRST_GRACE": "0"}
    leg = subprocess.Popen(["bash", str(REPO / "scripts" / "flock_first.sh"), "--book", str(book), "600", str(lock),
                            "sh", "-c", f"echo leg >> {log}"], env=env)
    time.sleep(1)
    subprocess.run(["flock", str(lock), "sh", "-c", f"echo lane >> {log}"], check=True, timeout=10)
    assert leg.poll() is None and log.read_text() == "lane\n"
    says.write_text("1")   # a crash of the booker exits 1: the release goes on
    assert leg.wait(timeout=20) == 0 and log.read_text() == "lane\nleg\n"


#: What record:openfold3@p300c printed on qb2:2, 12-31 17:54Z, once release_gate passed the sentence on.
_HUNG_LEG = ("    FAIL census fold exited 1: \u2717 7bz5: TT_THROW @ system_memory_manager.cpp:663: tt::exception / "
             "tt-bio worker tt-quietbox2:tt2: its chip stopped answering (device timeout) and needs a reset "
             "(tt-smi -r) before its next use; exiting\n")


def _leg_on_a_booked_card(tmp_path, monkeypatch, output, leg=None):
    """Run one failing leg that prints `output` on a card whose probe cannot look: booked, so no stdout."""
    def fake_run(host, card, leg, rdir, f):
        f.write("##LEG-START 5\n" + output)
        return 1
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    monkeypatch.setattr(gf, "CARD_PROBE_GAP_S", 0)
    h = gf.Host("g", {"arch": "bh", "card_type": "p", "root": "/r", "book": "/b/book.py"}, "c" * 40)
    h.ssh = lambda *a, **kw: subprocess.CompletedProcess(a, 0, "", "")
    assert h.card_dead(2) is None
    leg = leg or gf.Leg("record:openfold3", ["PY"], "record")
    ex = gf.make_executor("c" * 40, tmp_path, gf.Ledger(tmp_path / "l"), {(leg.name, "bh"): "k"}, "o")
    return ex(h, 2, leg)


@pytest.mark.parametrize("output", [_HUNG_LEG, "  TIMEOUT: device timeout in fetch queue wait, potential hang detected\n"],
                         ids=["worker", "tt_metal"])
def test_a_device_timeout_in_the_leg_marks_the_card_dead(tmp_path, monkeypatch, output):
    with pytest.raises(gf.CardDead) as e:
        _leg_on_a_booked_card(tmp_path, monkeypatch, output)
    assert output.strip() == e.value.why.strip()   # the whole line, for chip_recover's --dead reason


@pytest.mark.parametrize("output", [
    "\u2717 x: TT_THROW @ bank_manager.cpp:439: tt::exception\n  Out of Memory: Not enough space to allocate\n",
    "TT_THROW: Statically allocated circular buffers on core range [(x=0,y=0)] clash with L1 buffers\n",
    "ValueError: residue index out of range\n",
    "\u2717 7bz5: TT_THROW @ system_memory_manager.cpp:663: tt::exception\n",
])
def test_an_ordinary_fold_failure_does_not_mark_the_card(tmp_path, monkeypatch, output):
    assert _leg_on_a_booked_card(tmp_path, monkeypatch, output)["verdict"] == "FAIL"


@pytest.mark.parametrize("output, leg", [
    # A tree that breaks bring-up times out on every card: nothing else has passed, so no card is retired.
    ("RuntimeError: device bring-up failed the local-dispatch check\nTIMEOUT: device timeout\n", None),
    # pytest quotes the source of a failing test, and some tests raise these words themselves.
    ('E   raise RuntimeError("TIMEOUT: device timeout in fetch queue wait")\n',
     gf.Leg("pytest_device:0/4", ["PY"], "pytest_device")),
])
def test_a_quoted_or_bringup_timeout_is_left_to_the_probe(tmp_path, monkeypatch, output, leg):
    assert _leg_on_a_booked_card(tmp_path, monkeypatch, output, leg)["verdict"] == "FAIL"


# A leg that exits 0 without measuring anything is UNRUN, never PASS.
NO_WEIGHTS_SUMMARY = ("  0 pass, 0 fail, 0 inconclusive, 0 skipped, 0 no-weights, 0 unmeasured of 0 cells\n"
                      "  0 pass, 0 fail, 0 inconclusive, 0 skipped, 1 no-weights, 0 unmeasured of 1 cells\n")


def _report(verdict, **kw):
    return {"results": [{"model": "opendde-v2", "verdict": verdict, **kw}]}


def _run_leg(tmp_path, leg, output, report=None, ledger=None, rc=0):
    """execute() on a fake host whose leg prints `output`, writes `report` and exits `rc`."""
    host = _host("qb2", "bh", tmp_path)
    host.ssh = lambda cmd, **kw: subprocess.CompletedProcess(
        cmd, 0 if report and "report.json" in cmd else 1, json.dumps(report or {}), "")

    def run(h, card, lg, rdir, f):
        f.write(output)
        return rc
    ledger = ledger or gf.Ledger(tmp_path / "ledger")
    ex = gf.make_executor("c" * 40, tmp_path, ledger, {(leg.name, "bh"): "k", (leg.name, "any"): "k"}, "o")
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gf, "run_over_ssh", run)
        return ex(host, 0, leg)


@pytest.mark.parametrize("name, family, output, report, why", [
    ("capacity:opendde-v2", "capacity", NO_WEIGHTS_SUMMARY, _report("NO_WEIGHTS"), "NO_WEIGHTS"),
    ("capacity:opendde-v2", "capacity", NO_WEIGHTS_SUMMARY, None, "1 no-weights"),
    ("capacity:opendde-abag", "capacity", "", _report("CONTENDED"), "CONTENDED"),
    ("capacity:protenix-v2", "capacity", "", _report("CARD_DIRTY"), "CARD_DIRTY"),
    ("capacity:rfd3", "capacity", "", _report("SKIPPED", reason="design"), "SKIPPED: design"),
    ("capacity:rfd3", "capacity", "", {"results": []}, "no cell"),
    ("ux:opendde-v2", "ux", "\n[opendde-v2] SKIP \u2014 checkpoint absent at /x\n", None, "SKIP"),
    ("rg:opendde-v2-dsdna", "rg", "opendde-v2-dsdna   -   -   SKIP (checkpoint absent)\n", None, "SKIP ("),
    ("ceiling:mol1", "ceiling", "nothing to fold: no such ceiling was walked with an alignment on blackhole\n",
     None, "nothing to fold"),
    ("parity:af2ig", "parity", "", {"legs": [{"verdict": "GAP", "error": "no Tenstorrent card"}]},
     "no Tenstorrent card"),
    ("pytest_device:0/4", "pytest_device", "12 skipped, 3 warnings in 4.20s\n", None, "no test"),
])
def test_a_leg_that_measured_nothing_is_unrun_and_not_recorded(tmp_path, name, family, output, report, why):
    ledger = gf.Ledger(tmp_path / "ledger")
    res = _run_leg(tmp_path, gf.Leg(name, ["PY"], family, workdir=report is not None), output, report, ledger)
    assert res["verdict"] == "UNRUN" and why in res["why"]
    assert not list(ledger.path.glob("*.json"))
    assert not gf.write_verdict(tmp_path, "c" * 40, ["bh"], [res])
    assert res["why"] in (tmp_path / "VERDICT.md").read_text()


@pytest.mark.parametrize("name, family, output, report, rc", [
    ("capacity:boltz2", "capacity", "1 pass, 0 fail", _report("PASS"), 0),
    # mol1 on Wormhole: the size guard refuses the bar on a row measured to fail there (measured_cap).
    ("capacity:mol1", "capacity", "", _report("FAIL", mechanism="size_guard"), 0),
    ("ux:boltz2", "ux", "[boltz2] PASS\n", None, 0),
    ("rg:boltz2", "rg", "boltz2  1.2  0.9  PASS\n", None, 0),
    ("ceiling:boltz2", "ceiling", "PASS boltz2 fast on blackhole: 1024 x 8 rows\n", None, 0),
    ("parity:x", "parity", "", {"legs": [{"verdict": "PASS"}]}, 0),
    ("pytest_device:0/4", "pytest_device", "5 passed, 12 skipped in 4.20s\n", None, 0),
])
def test_a_measured_leg_still_passes(tmp_path, name, family, output, report, rc):
    res = _run_leg(tmp_path, gf.Leg(name, ["PY"], family, workdir=report is not None), output, report, rc=rc)
    assert res["verdict"] == "PASS" and "why" not in res


def test_a_ledger_row_whose_log_measured_nothing_is_never_reused(tmp_path):
    (tmp_path / "bad.log").write_text(NO_WEIGHTS_SUMMARY)
    ledger = gf.Ledger(tmp_path / "ledger")
    leg = gf.Leg("capacity:opendde-v2", ["PY"], "capacity")
    row = {"leg": leg.name, "arch": "bh", "verdict": "PASS", "log": str(tmp_path / "bad.log"), "sha": "a" * 40,
           "worker": "qb2:0", "ended": "2027-01-01", "scope": "s", "reads": ["x.py"]}
    ledger.put("k", row)
    assert ledger.get("k") is None
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gf, "reads_match", lambda *a: True)
        assert ledger.read_hit("s", "b" * 40) is None
    ran = []

    def execute(host, card, lg):
        ran.append(lg.name)
        return {"leg": lg.name, "arch": "bh", "verdict": "UNRUN", "worker": "qb2:0"}
    res = gf.Gate({"bh": [leg]}, [(_host("qb2", "bh", tmp_path), 0)], set(), execute, tmp_path, ledger,
                  {(leg.name, "bh"): "k"}).run()
    assert ran == [leg.name] and [r["verdict"] for r in res] == ["UNRUN"]
    # a row whose log shows a fold is reused as before
    (tmp_path / "bad.log").write_text("1 pass, 0 fail, 0 inconclusive, 0 skipped, 0 no-weights, "
                                      "0 unmeasured of 1 cells\n")
    assert ledger.get("k") == row


def test_a_leg_goes_to_the_host_that_holds_its_weights_and_says_so_when_none_does(tmp_path):
    qb1, qb2 = _host("qb1", "bh", tmp_path), _host("qb2", "bh", tmp_path)
    roster = {"missing": {"qb2": {"opendde-v2": "/c/opendde_v2_rc_bf16.pt"}}}
    legs = [gf.Leg(n, ["PY"], n.split(":")[0]) for n in
            ("capacity:opendde-v2", "ux:opendde-v2", "rg:opendde-v2-dsdna", "capacity:opendde")]
    where = {}

    def execute(host, card, lg):
        where[lg.name] = host.name
        return {"leg": lg.name, "arch": "bh", "verdict": "PASS", "worker": host.name}
    gf.Gate({"bh": legs[:3]}, [(qb2, 0), (qb1, 0)], set(), execute, tmp_path, roster=roster).run()
    assert where == {lg.name: "qb1" for lg in legs[:3]}
    assert gf.no_holder(roster, [(qb1, 0), (qb2, 0)], "bh", legs[0]) is None
    assert "opendde-v2 weights are not on qb2" in gf.no_holder(roster, [(qb2, 0)], "bh", legs[0])
    assert gf.no_holder(roster, [(qb2, 0)], "bh", legs[3]) is None      # opendde is not opendde-v2


def test_a_leg_with_nothing_to_measure_by_design_is_listed_not_passed(tmp_path):
    roster = {"not_gated": {"bh": {"ceiling:mol1": "no blackhole ceiling was walked"}}}
    leg = gf.Leg("ceiling:mol1", ["PY"], "ceiling")
    assert gf.not_gated(roster, "bh", leg) and not gf.not_gated(roster, "wh", leg)
    assert gf.write_verdict(tmp_path, "a" * 40, ["bh"], [], {"ceiling:mol1@bh": "no blackhole ceiling was walked"})
    assert "Not gated" in (tmp_path / "VERDICT.md").read_text()


#: rel-c8d4fa46b parity:esmc-6b wh: the hang is in the scorer's own log, leg.log only has the summary
_SCORER_HUNG = "TIMEOUT: device timeout, potential hang detected, the device is unrecoverable"
_NO_REPORT = "##LEG-START 5\nscorer returned no report (see log)\n"


def _attempt(rdir, verdict, log_line=_SCORER_HUNG, stale=False):
    """What one attempt leaves in its work dir; `stale`: the log is an earlier attempt's."""
    rdir = Path(rdir)
    (rdir / "logs").mkdir(parents=True, exist_ok=True)
    now = time.time()
    for name, text, at in (("attempt.pid", "1\n", now - 100),
                           ("logs/esmc-6b.log", log_line + "\n", now - 200 if stale else now - 50),
                           ("report.json", json.dumps({"legs": [{"verdict": verdict}]}), now - 50)):
        (rdir / name).write_text(text)
        os.utime(rdir / name, (at, at))


def _hung_host(tmp_path):
    return gf.Host("g", {"arch": "wh", "card_type": "w", "root": str(tmp_path), "lock": str(tmp_path / "c{card}.lock"),
                         "pool": {"queue": str(tmp_path / "pool" / "queue")}}, "c" * 40)


def _parity_leg():
    return gf.Leg("parity:esmc-6b", ["PY"], "parity", workdir=True)


def _scorer_run(tmp_path, monkeypatch, attempts, card=gf.POOL, withdraw=()):
    """execute() a parity leg whose attempts (chip, rc, verdict, log kwargs) run in turn on a local host.
    Returns the host, the leg, each attempt's pool job and execute() itself."""
    host = _hung_host(tmp_path)
    leg, jobs, todo = _parity_leg(), [], list(attempts)

    def fake_run(h, c, lg, rdir, f):
        jobs.append(gf.pool_job(h, lg, rdir, "n"))
        if len(jobs) - 1 in withdraw:
            return gf.WITHDRAWN
        chip, rc, verdict, kw = todo.pop(0)
        _attempt(rdir, verdict, **kw)
        f.write(f"##CHIP {chip}\n{_NO_REPORT}")
        return rc
    monkeypatch.setattr(gf, "run_in_pool", fake_run)
    monkeypatch.setattr(gf, "run_over_ssh", fake_run)
    ex = gf.make_executor("c" * 40, tmp_path / "out", gf.Ledger(tmp_path / "l"), {(leg.name, "wh"): "k"}, "o")
    return host, leg, jobs, lambda: ex(host, card, leg)


def _allowed_chips(job):
    m = re.search(r"^# chips: (.*)$", job, re.M)
    return None if m is None else [int(c) for c in m[1].split()]


@pytest.mark.parametrize("hung", [0, 10])
def test_a_pool_leg_whose_scorer_hung_runs_once_more_off_that_chip(tmp_path, monkeypatch, capsys, hung):
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [(hung, 1, "ERROR", {}), (3, 0, "PASS", {})])
    res = run()
    assert res["verdict"] == "PASS" and res["worker"] == "g:pool/3"
    assert [_allowed_chips(j) for j in jobs] == [None, [c for c in range(gf.POOL_CHIPS) if c != hung]]
    assert f"chip {hung} of g hung" in capsys.readouterr().out
    first = (tmp_path / "out" / "logs" / "wh" / "parity_esmc-6b.log").read_text()
    assert f"##CHIP {hung}" in first and _SCORER_HUNG in first


def test_a_second_hang_on_another_chip_is_a_fail(tmp_path, monkeypatch):
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [(10, 1, "ERROR", {}), (3, 1, "ERROR", {})])
    assert run()["verdict"] == "FAIL" and len(jobs) == 2


def test_a_rerun_that_was_withdrawn_is_still_the_only_rerun(tmp_path, monkeypatch):
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [(10, 1, "ERROR", {}), (3, 1, "ERROR", {})],
                                       withdraw={1})
    assert run() is None
    assert run()["verdict"] == "FAIL" and len(jobs) == 3
    assert 10 not in _allowed_chips(jobs[2])


@pytest.mark.parametrize("attempt", [(10, 1, "DRIFT", {}), (10, 1, "FAIL", {}),
                                     (10, 1, "ERROR", {"stale": True}),
                                     (10, 1, "ERROR", {"log_line": "ValueError: residue index out of range"})],
                         ids=["drift", "fail", "an earlier attempt's log", "no hang"])
def test_a_scored_or_unhung_pool_leg_is_not_run_again(tmp_path, monkeypatch, attempt):
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [attempt])
    assert run()["verdict"] == "FAIL" and len(jobs) == 1


def test_a_hang_only_in_the_scorer_log_retires_a_named_card(tmp_path, monkeypatch):
    monkeypatch.setattr(gf.Host, "card_dead", lambda self, card: None)
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [(2, 1, "ERROR", {})], card=2)
    with pytest.raises(gf.CardDead) as e:
        run()
    assert e.value.why == _SCORER_HUNG


def test_a_bring_up_failure_in_the_scorer_log_keeps_the_bring_up_guard(tmp_path, monkeypatch):
    monkeypatch.setattr(gf.Host, "card_dead", lambda self, card: None)
    both = "device bring-up failed the local-dispatch check\n" + _SCORER_HUNG
    host, leg, jobs, run = _scorer_run(tmp_path, monkeypatch, [(2, 1, "ERROR", {"log_line": both})], card=2)
    assert run()["verdict"] == "FAIL"      # no other card of the run opened: the tree may be what broke


def test_a_rerun_no_other_chip_takes_is_given_up(tmp_path, monkeypatch):
    monkeypatch.setattr(gf, "POOL_POLL_S", 0.01)
    monkeypatch.setattr(gf, "RERUN_QUEUE_S", 0)
    queue = tmp_path / "pool" / "queue"
    queue.mkdir(parents=True)
    host = _hung_host(tmp_path)
    monkeypatch.setattr(host, "read_lend", lambda: None)
    leg = _parity_leg()
    leg.hung["wh"] = ("g", 10)
    with open(tmp_path / "log", "w") as f:
        assert gf.run_in_pool(host, gf.POOL, leg, str(tmp_path / "o" / "run1" / "wh" / "parity_x"), f) == 1
    assert "hung chip 10" in (tmp_path / "log").read_text() and not list(queue.glob("*.sh"))
