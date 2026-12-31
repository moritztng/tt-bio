"""The host prefetch leases a chip's next job while the chip folds this one, so its host work runs beside the fold.

The worker loop leases one job at a time, so without this the next job does not exist on the worker until the
fold is over, and the prefetch child has nothing to featurise. The lookahead lease names the job being folded
in ``finishing`` (else the controller would take it back as abandoned) and the run whose model the chip holds.
"""

import time

from tt_bio import host_controller as H
from tt_bio import worker as W

CFG = {"model": "openfold3"}
WARM = H.run_config_hash(CFG)


def _worker(i, warm=None):
    return {"worker_id": i, "host": "h", "accelerator": "tenstorrent", "device_id": 0,
            "label": i, "model": None, "warm": warm}


def _run(store, run_id, n, model="openfold3", owner="o"):
    store.create_run({"run_id": run_id, "data": "d", "out_dir": "o", "result_dir": "r", "owner": owner,
                      "config": CFG if model == "openfold3" else {"model": model},
                      "jobs": [{"id": f"{run_id}-{k}", "name": f"t{k}.yaml"} for k in range(n)]})


def _row(store, job_id):
    with store._connect() as conn:
        return conn.execute("SELECT worker_id, status, lease_until FROM jobs WHERE job_id=?",
                            (job_id,)).fetchone()


def test_a_lookahead_lease_keeps_the_folding_job_and_takes_the_next(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 2)
    first = store.lease({"worker": _worker("a", WARM)})["jobs"][0]["id"]
    nxt = store.lease({"worker": _worker("a", WARM), "finishing": [first], "run_id": "r"})["jobs"][0]["id"]
    assert nxt != first
    assert _row(store, first)["lease_until"] > 0 and _row(store, nxt)["worker_id"] == "a"
    assert store.lease({"worker": _worker("b")})["jobs"] == []


def test_a_lookahead_lease_takes_only_its_own_run(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 1)
    first = store.lease({"worker": _worker("a", WARM)})["jobs"][0]["id"]
    _run(store, "other", 1, model="boltz2", owner="p")
    got = store.lease({"worker": _worker("a", WARM), "finishing": [first], "run_id": "r"})
    assert got["jobs"] == []
    assert _row(store, "other-0")["status"] == "pending"       # left for a chip that can start it


def test_the_loop_runs_the_lookahead_lease_instead_of_asking_again():
    """`collect_ahead` hands back what the fold's lookahead leased, and nothing once it is taken."""
    state = W._WorkerState.__new__(W._WorkerState)
    state._ahead, state._prefetch, state._prefetch_dirs, state.model, state.run_id = None, None, {}, None, "r"
    got = {"run_id": "r", "config": {"model": "openfold3"}, "jobs": []}
    calls = []
    state.lease_ahead = lambda: calls.append(1) or got
    state._prefetch_next({"model": "openfold3"}, W._prefetch_hook("openfold3"))
    assert state.lease_ahead is None                   # one lookahead per fold
    assert state.collect_ahead() is None               # an empty lease is not a job
    assert calls == [1] and state._ahead is None

    got["jobs"] = [{"id": "j1", "name": "t.yaml"}]
    got["run_id"] = "other"                            # another run: held, never prefetched
    state.lease_ahead = lambda: got
    state._prefetch_next({"model": "openfold3"}, W._prefetch_hook("openfold3"))
    assert state.collect_ahead() is got
    assert state._prefetch is None
    assert state.collect_ahead() is None


def test_a_failed_lookahead_lease_costs_nothing():
    state = W._WorkerState.__new__(W._WorkerState)
    state._ahead, state._prefetch, state._prefetch_dirs, state.model, state.run_id = None, None, {}, None, "r"

    def boom():
        raise ConnectionError("controller restarting")
    state.lease_ahead = boom
    state._prefetch_next({"model": "openfold3"}, W._prefetch_hook("openfold3"))
    assert state.collect_ahead() is None


def test_a_cold_asker_gets_no_lookahead(tmp_path):
    """A lookahead only takes what the asker's loaded weights can prepare."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 2)
    first = store.lease({"worker": _worker("a")})["jobs"][0]["id"]
    assert store.lease({"worker": _worker("a"), "finishing": [first], "run_id": "r"})["jobs"] == []


def test_a_lookahead_never_takes_a_job_a_warm_idle_chip_can_start_now(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 2)
    first = store.lease({"worker": _worker("a", WARM)})["jobs"][0]["id"]
    with store._write() as conn:                       # chip b: same weights, nothing running
        store._upsert_worker(conn, _worker("b", WARM), time.time())
    ahead = store.lease({"worker": _worker("a", WARM), "finishing": [first], "run_id": "r"})
    assert ahead["jobs"] == []
    assert store.lease({"worker": _worker("b", WARM)})["jobs"][0]["id"] != first


def test_a_held_job_survives_its_worker_being_killed(tmp_path):
    """SIGKILL mid-fold: no heartbeat, no completion. Both the folding job and the job held for
    after it come back to the queue once the lease lapses, and another chip folds them. The held
    job spent one of its MAX_LEASES attempts without running, so the default of two still leaves it
    a whole worker."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 2)
    first = store.lease({"worker": _worker("a", WARM)})["jobs"][0]["id"]
    held = store.lease({"worker": _worker("a", WARM), "finishing": [first], "run_id": "r"})["jobs"][0]["id"]
    with store._write() as conn:                       # worker a is gone: its leases lapse
        conn.execute("UPDATE jobs SET lease_until=? WHERE worker_id='a'", (time.time() - 1,))
    got = [store.lease({"worker": _worker("b", WARM)})["jobs"][0]["id"]]
    got.append(store.lease({"worker": _worker("b", WARM), "finishing": got})["jobs"][0]["id"])
    assert sorted(got) == sorted([first, held])
    for j in (first, held):
        assert _row(store, j)["status"] == "running" and _row(store, j)["worker_id"] == "b"
