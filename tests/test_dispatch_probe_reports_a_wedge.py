"""A chip that opens and never dispatches is reported by the open that found it.

qb2 chip 1, 2026-11-29: a fold wedged the chip at 16:46Z and for 3.4 h every open on it passed
bring-up and died in `_assert_local_dispatch`, ended by `exit_if_stuck`. Eight opens, three
campaigns. The chip's heartbeat, clock and power read healthy throughout, so nothing took it
out of the pool until a person wrote the block by hand. `exit_if_stuck` exits from a C thread,
so the only evidence that can survive is one written before the probe and withdrawn after it:
`device_lease.dispatch_probe_record`, one file per /dev/tenstorrent node.

Host-only. The ttnn calls are replaced and the records live in a temp directory.
"""
import json
import os
import subprocess
import sys
import time

import pytest

T = pytest.importorskip("tt_bio.tenstorrent")
from tt_bio import device_lease as dl

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NODE = 1


@pytest.fixture
def probe(monkeypatch):
    monkeypatch.setattr(T, "_close_device_locked", lambda d: None)
    monkeypatch.setattr(T, "_probe_node", lambda: NODE)
    monkeypatch.setattr(T.ttnn, "from_torch", lambda *a, **k: "T")
    monkeypatch.setattr(T.ttnn, "add", lambda *a, **k: "T")
    monkeypatch.setattr(T.ttnn, "synchronize_device", lambda d: None)
    return dl.DISPATCH_PROBE_RECORD.format(node=NODE)


def _record(path):
    with open(path) as f:
        return json.load(f)


# One open in its own process. MODE: `block` sits in a C call no signal reaches, the way
# synchronize_device does on a wedged chip; `sleep` is a probe still running; `pass` answers.
OPEN = r"""
import os, re, sys, time
sys.path.insert(0, os.environ["REPO"])
from tt_bio import device_lease as dl, tenstorrent as T
dl.DISPATCH_PROBE_RECORD = os.environ["RECORD"]
T._probe_node = lambda: 1
T._close_device_locked = lambda d: None
T.ttnn.from_torch = lambda *a, **k: "t"
T.ttnn.add = lambda *a, **k: "t"
T.ttnn.synchronize_device = {"block": lambda d: re.match(r"(a+)+$", "a" * 40 + "b"),
                             "sleep": lambda d: time.sleep(60),
                             "pass": lambda d: None}[os.environ["MODE"]]
T._assert_local_dispatch(object(), timeout_s=float(os.environ.get("TIMEOUT", "1")))
print("returned")
"""


def _open(tmp_path, mode, **kw):
    env = dict(os.environ, REPO=REPO, MODE=mode, RECORD=str(tmp_path / "dispatch-probe.{node}"),
               TT_BIO_LEASE_HOLDER="worker:probe-test", **kw)
    return subprocess.Popen([sys.executable, "-c", OPEN], env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.PIPE, text=True)


def _wait_for(path, timeout=60):
    end = time.time() + timeout
    while not os.path.exists(path):
        assert time.time() < end, f"{path} never appeared"
        time.sleep(0.01)


def test_a_passing_probe_leaves_no_record(probe):
    seen = []
    T.ttnn.synchronize_device = lambda d: seen.append(_record(probe))
    T._assert_local_dispatch(object(), timeout_s=5)
    assert seen[0]["pid"] == os.getpid() and seen[0]["node"] == NODE and "dead" not in seen[0]
    assert not os.path.exists(probe), "a chip that answered owes nothing"


def test_a_probe_that_raises_is_not_a_wedge(probe, monkeypatch):
    def boom(d):
        raise RuntimeError("only remote devices")
    monkeypatch.setattr(T.ttnn, "synchronize_device", boom)
    with pytest.raises(RuntimeError, match="failed the local-dispatch check"):
        T._assert_local_dispatch(object(), timeout_s=5)
    assert not os.path.exists(probe), "a remote-only bring-up answered; it must not mark the chip"


def test_a_process_ended_in_the_probe_leaves_its_record(probe, tmp_path):
    """The 11-29 case end to end: blocked in native code, ended by exit_if_stuck, rc 1."""
    p = _open(tmp_path, "block")
    out, err = p.communicate(timeout=120)
    assert p.returncode == 1 and "returned" not in out, (p.returncode, out, err)
    rec = _record(probe)
    assert rec["pid"] == p.pid and rec["node"] == NODE and rec["holder"] == "worker:probe-test"
    assert not dl._pid_alive(rec["pid"]), "the record names a process that is gone: the wedge"


def test_a_killed_process_leaves_its_record(probe, tmp_path):
    p = _open(tmp_path, "sleep", TIMEOUT="0")
    _wait_for(probe)
    p.kill()
    p.wait()
    assert _record(probe)["pid"] == p.pid and not dl._pid_alive(p.pid)


def test_a_live_probe_is_not_misread_and_a_second_opener_does_not_convict_it(probe, tmp_path):
    p = _open(tmp_path, "sleep", TIMEOUT="0")
    try:
        _wait_for(probe)
        rec = _record(probe)
        assert rec["pid"] == p.pid and dl._pid_alive(rec["pid"]) and "dead" not in rec
        seen = []
        T.ttnn.synchronize_device = lambda d: seen.append(_record(probe))
        T._assert_local_dispatch(object(), timeout_s=5)
        assert seen[0]["pid"] == os.getpid() and "dead" not in seen[0]
    finally:
        p.kill()
        p.wait()


def test_a_retry_cannot_hide_the_first_death_and_only_a_pass_withdraws_it(probe, tmp_path, monkeypatch):
    p = _open(tmp_path, "sleep", TIMEOUT="0")
    _wait_for(probe)
    p.kill()
    p.wait()
    seen = []
    monkeypatch.setattr(T.ttnn, "synchronize_device", lambda d: seen.append(_record(probe)))
    T._assert_local_dispatch(object(), timeout_s=5)             # the next opener, mid-probe
    assert seen[0]["pid"] == os.getpid() and f"pid {p.pid}" in seen[0]["dead"]
    assert not os.path.exists(probe), "it passed: the chip dispatches again"

    p = _open(tmp_path, "sleep", TIMEOUT="0")
    _wait_for(probe)
    p.kill()
    p.wait()

    def boom(d):
        raise RuntimeError("only remote devices")
    monkeypatch.setattr(T.ttnn, "synchronize_device", boom)
    with pytest.raises(RuntimeError):
        T._assert_local_dispatch(object(), timeout_s=5)
    assert f"pid {p.pid}" in _record(probe)["dead"], "a raise answers for itself, not for the death before it"


def test_a_probe_that_times_out_is_a_wedge_even_though_the_process_lives(probe, monkeypatch):
    monkeypatch.setattr(T.ttnn, "synchronize_device", lambda d: time.sleep(600))
    with pytest.raises(RuntimeError, match="failed the local-dispatch check"):
        T._assert_local_dispatch(object(), timeout_s=1)
    assert "no result from the bring-up dispatch" in _record(probe)["dead"]


def test_no_node_no_record(probe, monkeypatch, tmp_path):
    monkeypatch.setattr(T, "_probe_node", lambda: None)
    T._assert_local_dispatch(object(), timeout_s=5)
    assert list(tmp_path.iterdir()) == []


def test_the_node_is_the_dev_node_not_the_umd_index(monkeypatch):
    from tt_bio import runtime as rt
    monkeypatch.setenv("TT_VISIBLE_DEVICES", "1")
    monkeypatch.setattr(rt, "umd_index_to_dev_node", lambda: {0: 2, 1: 3})
    monkeypatch.setattr(rt, "visible_device_indices", lambda v: [1])
    assert T._probe_node() == 3
    monkeypatch.setattr(rt, "umd_index_to_dev_node", lambda: {})
    assert T._probe_node() is None, "a host with no such chip records nothing"


def test_a_healthy_open_pays_nothing_measurable(probe):
    t = time.perf_counter()
    for _ in range(200):
        with dl.dispatch_probe_record(NODE):
            pass
    assert (time.perf_counter() - t) / 200 < 2e-3
