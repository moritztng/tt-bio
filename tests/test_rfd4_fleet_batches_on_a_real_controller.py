"""A batched RFD4 run against the engine's own controller: what a chip leases is the batch.

`tests/test_rfd4_fleet.py` scripts the controller. This starts a real `ControllerServer` and
workers that lease and complete the way `tt_bio/worker.py` does, with a sleep for the design,
so the two facts a bill rests on are observed and not assumed: a batch of designs is ONE lease
(a meter that bills lease intervals bills its chip-seconds once, for all of them), and a batch
that fails takes only its own designs with it.
"""
import base64
import json
import threading
import time

import pytest

from tt_bio.host_controller import ControllerClient, ControllerServer
from tt_bio.rfd4 import fleet
from tt_bio.rfd4 import io as rfd4_io


def _worker(url, wid, leases, fail_first_of, stop):
    client = ControllerClient(url, timeout=15.0)
    me = {"worker_id": wid, "host": "test", "accelerator": "cpu", "device_id": wid[-1], "label": wid}
    while not stop.is_set():
        got = client.lease(me, 1)
        for job in got.get("jobs") or []:
            p = json.loads(base64.b64decode(job["input_b64"]))
            leases.append((wid, job["id"], p["first"], p["count"]))
            time.sleep(0.3)
            if p["first"] == fail_first_of:
                row = {"id": job["id"], "status": "failed", "name": p["stem"], "error": "chip fault"}
                client.complete(got["run_id"], wid, row,
                                {"event": "done", "name": job["id"], "status": "failed", "row": row})
                continue
            names = [f"{p['stem']}_{p['first'] + i}" for i in range(p["count"])]
            row = {"id": job["id"], "status": "ok", "name": p["stem"], "names": names,
                   "tokens": 336, "runtime_s": 0.3, "example_id": p["example_id"]}
            client.complete(got["run_id"], wid, row,
                            {"event": "done", "name": job["id"], "status": "ok", "row": row},
                            outputs={f"{n}_generated.cif": base64.b64encode(b"data_x\n").decode()
                                     for n in names})
        if not got.get("jobs"):
            time.sleep(0.05)


@pytest.fixture
def box(tmp_path, monkeypatch):
    """A controller with 4 workers online, and a one-design spec of 336 tokens."""
    server = ControllerServer(0, tmp_path / "controller.sqlite3")
    server.serve_in_background()
    url = f"http://127.0.0.1:{server.port}"
    cif = tmp_path / "a.cif"
    cif.write_text("data_a\n")
    monkeypatch.setattr(rfd4_io, "prepare_examples",
                        lambda spec, out_dir, **kw: [rfd4_io.DesignInput("a", cif)])
    monkeypatch.setattr(fleet, "_tokens", lambda cif, seed: 336)
    leases, stop, threads = [], threading.Event(), []

    def start(fail_first_of=None):
        for i in range(4):
            t = threading.Thread(target=_worker, args=(url, f"w{i}", leases, fail_first_of, stop),
                                 daemon=True)
            t.start()
            threads.append(t)
        deadline = time.time() + 10
        while ControllerClient(url).cluster().get("online_workers", 0) < 4 and time.time() < deadline:
            time.sleep(0.05)
        return url

    spec = tmp_path / "spec.yaml"
    spec.write_text("a: {}\n")
    try:
        yield start, spec, tmp_path / "out", leases
    finally:
        stop.set()
        for t in threads:
            t.join(timeout=5)
        server.shutdown()


def test_four_designs_on_two_granted_chips_are_two_leases(box):
    start, spec, out, leases = box
    rows = fleet.design_via_controller(spec, out, controller_url=start(), num_designs=4, chips=2,
                                       verbose=False)
    assert sorted((first, count) for _, _, first, count in leases) == [(0, 2), (2, 2)]
    assert [r["name"] for r in rows] == ["a_0", "a_1", "a_2", "a_3"]
    assert all((out / f"a_{i}_generated.cif").exists() for i in range(4))


def test_designs_are_listed_in_run_order_whichever_chip_finishes_first(box, monkeypatch):
    start, spec, out, leases = box
    nap = time.sleep
    # The batch holding designs 0 and 1 is the slow one, so it completes last.
    monkeypatch.setattr(time, "sleep", lambda s: nap(1.0 if s == 0.3 and leases[-1][2] == 0 else s))
    rows = fleet.design_via_controller(spec, out, controller_url=start(), num_designs=4, chips=2,
                                       verbose=False)
    assert [r["name"] for r in rows] == ["a_0", "a_1", "a_2", "a_3"]
    assert [r["name"] for r in json.loads((out / "metrics.json").read_text())] == \
        ["a_0", "a_1", "a_2", "a_3"]


def test_four_designs_on_four_granted_chips_stay_one_a_chip(box):
    start, spec, out, leases = box
    fleet.design_via_controller(spec, out, controller_url=start(), num_designs=4, chips=4,
                                verbose=False)
    assert sorted(count for *_, count in leases) == [1, 1, 1, 1]
    assert len({wid for wid, *_ in leases}) == 4          # in parallel, nobody waits


def test_a_batch_that_fails_takes_only_its_own_designs(box):
    start, spec, out, leases = box
    rows = fleet.design_via_controller(spec, out, controller_url=start(fail_first_of=2),
                                       num_designs=4, chips=2, verbose=False)
    assert [r["name"] for r in rows] == ["a_0", "a_1"]
    assert len(leases) == 2                               # the failed batch is not run again
