"""A worker writing job N's outputs while its chip folds job N+1 keeps job N leased.

The controller re-queues every job still leased to a worker that asks for more work (an abandoned lease). The
worker's finisher thread breaks that premise for one job at a time, so it names that job in ``finishing``; without
the exemption the job would expire and a second chip would fold it again.
"""
from pathlib import Path

from tt_bio import host_controller as H
from tt_bio import worker as W


def _worker(i):
    return {"worker_id": i, "host": "h", "accelerator": "tenstorrent", "device_id": 0,
            "label": i, "model": None, "warm": None}


def _run(store, run_id, n):
    store.create_run({"run_id": run_id, "data": "d", "out_dir": "o", "result_dir": "r", "owner": "o",
                      "config": {"model": "opendde-v2"},
                      "jobs": [{"id": f"{run_id}-{k}", "name": "t.yaml"} for k in range(n)]})


def _leased(store, job_id):
    with store._connect() as conn:
        return conn.execute("SELECT worker_id, lease_until FROM jobs WHERE job_id=?", (job_id,)).fetchone()


def test_a_finishing_job_stays_leased_and_is_not_served_twice(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 2)
    first = store.lease({"worker": _worker("a")})["jobs"][0]["id"]
    second = store.lease({"worker": _worker("a"), "finishing": [first]})["jobs"][0]["id"]
    assert second != first
    assert _leased(store, first)["lease_until"] > 0
    assert store.lease({"worker": _worker("b")})["jobs"] == []     # nobody else gets the finishing job


def test_an_unnamed_job_is_still_reclaimed(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "r", 1)
    first = store.lease({"worker": _worker("a")})["jobs"][0]["id"]
    assert store.lease({"worker": _worker("a")})["jobs"][0]["id"] == first   # abandoned, so served again


class _Client:
    def __init__(self):
        self.done = []

    def event(self, *a, **k):
        pass

    def complete(self, run_id, worker_id, row, event, outputs=None):
        self.done.append(row)


class _State:
    def __init__(self, log):
        self.log = log

    def fold_one(self, path, cfg):
        self.log.append("fold")

        def finish():
            self.log.append("finish")
            Path(cfg["struct_dir"], "x.cif").write_text("x")
            return {"plddt": 0.9}, None, {"record": type("R", (), {"affinity": False})}
        return finish


def _job(cfg_model):
    log, client = [], _Client()
    cfg = {"model": cfg_model}
    settle = W._execute_job(_State(log), {"id": "j", "name": "t.yaml", "input_b64": "eA=="}, cfg, "r", client,
                            "w", {}, None)
    return settle, log, client


def test_a_fold_hands_back_its_settle_unsent(monkeypatch):
    monkeypatch.setattr(W, "stage_input", lambda job, path: path.write_text("x"))
    settle, log, client = _job("opendde-v2")
    assert log == ["fold"] and client.done == [] and callable(settle)
    settle()
    assert log == ["fold", "finish"] and client.done[0]["status"] == "ok"


def test_only_host_finishing_models_settle_on_the_finisher_thread():
    assert W._finishes_on_host({"model": "opendde-v2"}) and W._finishes_on_host({"model": "protenix-v2"})
    # Boltz-2's affinity leg runs on the chip after the structure, so it settles in line.
    assert not W._finishes_on_host({"model": "boltz2"}) and not W._finishes_on_host({"model": "esmfold2"})
