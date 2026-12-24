"""tt_bio.host_prefetch: the one host-prefetch mechanism and its per-model hook table.

No card. The hook table is pinned (LAW 1219u): adding or dropping a model from the prefetch is a
decision the bxf-hostlap census made per model, not a side effect of an edit."""
from pathlib import Path

import pytest
import torch

from tt_bio import host_prefetch
from tt_bio.worker import _prefetch_hook


def test_hook_table_is_the_census_verdict():
    for m in ("mol1", "protenix-v1", "protenix-v2"):
        assert _prefetch_hook(m) == "tt_bio.worker:protenix_host_inputs"
    for m in ("opendde", "opendde-abag", "opendde-v2"):
        assert _prefetch_hook(m) == "tt_bio.worker:opendde_host_inputs"
    for m in ("openfold3", "openbind"):         # the lane the mechanism was first measured on
        assert _prefetch_hook(m) == "tt_bio.worker:openfold3_host_inputs"
    # measured too small to pay (state/bxf/HOSTLAP.md): 0.026 s and 0.09 s/design
    for m in ("esmfold2-fast", "esmfold2", "rfd4-proteina", "boltz2", None):
        assert _prefetch_hook(m) is None


def test_hooks_resolve_to_the_inline_functions():
    from tt_bio import worker
    assert host_prefetch.resolve("tt_bio.worker:protenix_host_inputs") is worker.protenix_host_inputs
    assert host_prefetch.resolve("tt_bio.worker:opendde_host_inputs") is worker.opendde_host_inputs
    assert host_prefetch.resolve("tt_bio.worker:openfold3_host_inputs") is worker.openfold3_host_inputs


def echo_hook(path: Path, cfg: dict, **kw):
    if cfg.get("boom"):
        raise RuntimeError("boom")
    g = torch.Generator().manual_seed(int(cfg["seed"]))
    return {"name": path.name, "x": torch.randn(64, 32, generator=g)}, [cfg["seed"]]


HOOK = f"{__name__}:echo_hook"


@pytest.fixture
def pool():
    p = host_prefetch.HostPrefetch(threads=1)
    yield p
    p.close()


def test_round_trip_is_the_inline_result(pool, tmp_path):
    pool.submit("j1", HOOK, tmp_path / "a.yaml", {"seed": 7})
    out = pool.take("j1", HOOK, timeout=120)
    ref = echo_hook(tmp_path / "a.yaml", {"seed": 7})
    assert out[0]["name"] == "a.yaml" and out[1] == [7]
    assert torch.equal(out[0]["x"], ref[0]["x"])


def test_miss_failure_and_wrong_hook_fall_back(pool, tmp_path):
    assert pool.take("never", HOOK) is None                  # not submitted
    pool.submit("bad", HOOK, tmp_path / "b.yaml", {"seed": 1, "boom": True})
    assert pool.take("bad", HOOK, timeout=120) is None        # raised in the child
    pool.submit("j2", HOOK, tmp_path / "c.yaml", {"seed": 2})
    assert pool.take("j2", "tt_bio.worker:opendde_host_inputs") is None   # built by another hook


def test_disabled_by_env(monkeypatch):
    monkeypatch.setenv("TT_BIO_PREFETCH", "0")
    assert not host_prefetch.enabled()
    monkeypatch.delenv("TT_BIO_PREFETCH")
    assert host_prefetch.enabled()


def test_host_inputs_works_on_uninitialized_worker_state(tmp_path):
    """Stubs built with `object.__new__(_WorkerState)` skip `__init__`; prefetch state is optional."""
    from tt_bio.worker import _WorkerState

    state = object.__new__(_WorkerState)
    cfg = {"model": "openfold3", "job_id": "stub-1"}
    calls = []

    def build(path, c, **kw):
        calls.append((path, c["job_id"], kw))
        return "inline"

    assert state._host_inputs(tmp_path / "x.yaml", cfg, build, start_next=True, extra=1) == "inline"
    assert state._host_inputs(tmp_path / "x.yaml", cfg, build, start_next=False) == "inline"
    assert state.collect_ahead() is None
    assert calls == [
        (tmp_path / "x.yaml", "stub-1", {"extra": 1}),
        (tmp_path / "x.yaml", "stub-1", {}),
    ]


def test_close_terminates_kills_and_closes_queues():
    events = []

    class FakeQueue:
        def __init__(self, name):
            self.name = name

        def put(self, val):
            events.append((self.name, "put", val))

        def close(self):
            events.append((self.name, "close"))

        def cancel_join_thread(self):
            events.append((self.name, "cancel_join_thread"))

    class HungProc:
        def is_alive(self):
            return True

        def join(self, timeout=None):
            events.append(("proc", "join", timeout))

        def terminate(self):
            events.append(("proc", "terminate"))

        def kill(self):
            events.append(("proc", "kill"))

    p = host_prefetch.HostPrefetch(threads=1)
    p._proc = HungProc()
    p._req = FakeQueue("req")
    p._resp = FakeQueue("resp")
    p._inflight = {"j": HOOK}
    p._done = {"k": (HOOK, None)}
    p.close()
    assert events == [
        ("req", "put", host_prefetch._STOP),
        ("proc", "join", 10),
        ("proc", "terminate"),
        ("proc", "join", 5),
        ("proc", "kill"),
        ("proc", "join", 5),
        ("req", "close"),
        ("req", "cancel_join_thread"),
        ("resp", "close"),
        ("resp", "cancel_join_thread"),
    ]
    assert p._proc is None and p._req is None and p._resp is None
    assert p._inflight == {} and p._done == {}


def test_mark_fds_cloexec_clears_inheritable_on_tracker_fd(monkeypatch):
    import fcntl
    import multiprocessing.resource_tracker as rt
    import os

    r, w = os.pipe()
    try:
        os.set_inheritable(w, True)
        monkeypatch.setattr(rt._resource_tracker, "_fd", w)
        host_prefetch._mark_fds_cloexec()
        assert bool(fcntl.fcntl(w, fcntl.F_GETFD) & fcntl.FD_CLOEXEC)
    finally:
        os.close(r)
        os.close(w)
