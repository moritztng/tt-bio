"""A cold worker leaves a run's jobs to the busy workers that hold its weights when they clear
them sooner than it can load (host_controller.ControllerStore._load_pays).

The case: a 20-shard ESMC embed on a JapanFold Galaxy (2026-12-19). Five warm chips ran a shard
each in 1.6 s while fifteen cold chips each loaded for 7-12 s to run the other fifteen.
"""
import pytest

from tt_bio import host_controller as H

EMBED = {"model": "esmc-600m", "fast": False}
FOLD = {"model": "opendde-v2", "fast": False}


def _worker(i, warm=None):
    return {"worker_id": i, "host": "h", "accelerator": "tenstorrent", "device_id": i,
            "label": i, "model": None, "warm": warm}


def _run(store, run_id, config, n):
    store.create_run({"run_id": run_id, "data": "d", "out_dir": "o", "result_dir": "r",
                      "owner": "o", "config": config,
                      "jobs": [{"id": f"{run_id}-{i}", "name": f"{i}.yaml"} for i in range(n)]})


def _take(store, worker):
    got = store.lease({"worker": worker})
    return [j["id"] for j in got.get("jobs") or []], got.get("run_id")


def _finish(store, worker_id, run_id, job_id, load_s, runtime_s):
    store.complete_job({"run_id": run_id, "worker_id": worker_id,
                        "result": {"id": job_id, "status": "ok", "load_s": load_s, "runtime_s": runtime_s}})


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(H.time, "time", lambda: now[0])
    return now


def _measured(store, clock, config, job_s, load_s):
    """One cold job (a load) and one warm job of ``config`` done on worker w0, which stays warm."""
    _run(store, "m", config, 2)
    warm = H.run_config_hash(config)
    (j,), _ = _take(store, _worker("w0"))
    _finish(store, "w0", "m", j, load_s, job_s)
    (j,), _ = _take(store, _worker("w0", warm=warm))
    _finish(store, "w0", "m", j, 0.4, job_s - 0.4)
    clock[0] += 60          # w0 falls silent: it holds the weights but is not an idle warm worker
    return warm


def test_a_cold_chip_leaves_short_jobs_to_the_busy_warm_ones(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    warm = _measured(store, clock, EMBED, job_s=1.6, load_s=10.0)
    _run(store, "embed", EMBED, 20)
    for w in ("a", "b", "c", "d", "e"):            # five warm chips, each now on a shard
        assert _take(store, _worker(w, warm=warm))[1] == "embed"
    clock[0] += 0.5
    assert _take(store, _worker("cold")) == ([], None)   # 15 x 1.6 s <= 5 x 10 s: no load


def test_a_cold_chip_still_loads_for_long_jobs(tmp_path, clock):
    """A 45 s fold does not wait behind a 6 s load: two pending on one busy chip, load."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    warm = _measured(store, clock, FOLD, job_s=45.0, load_s=6.0)
    _run(store, "fold", FOLD, 3)
    assert _take(store, _worker("a", warm=warm))[1] == "fold"
    clock[0] += 0.5
    assert _take(store, _worker("cold"))[1] == "fold"


def test_a_cold_chip_loads_when_the_warm_ones_stop_taking_jobs(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    warm = _measured(store, clock, EMBED, job_s=1.6, load_s=10.0)
    _run(store, "embed", EMBED, 4)
    assert _take(store, _worker("a", warm=warm))[1] == "embed"
    clock[0] += 0.5
    assert _take(store, _worker("cold"))[1] is None
    clock[0] += 10.0                                    # no warm chip started one for a load's time
    assert _take(store, _worker("cold"))[1] == "embed"


def test_before_it_has_measured_a_cold_chip_leases_as_before(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "embed", EMBED, 4)
    warm = H.run_config_hash(EMBED)
    assert _take(store, _worker("a", warm=warm))[1] == "embed"
    assert _take(store, _worker("cold"))[1] == "embed"


def test_a_failed_job_teaches_nothing(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "m", EMBED, 1)
    (j,), _ = _take(store, _worker("w0"))
    store.complete_job({"run_id": "m", "worker_id": "w0",
                        "result": {"id": j, "status": "failed", "load_s": 30.0, "runtime_s": 0.1}})
    assert H.run_config_hash(EMBED) not in store._costs
