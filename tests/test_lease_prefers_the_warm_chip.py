"""A worker is handed the work its resident weights already serve.

The controller ranks a waiting job by (the owner's fair share, whether this worker would have
to reload for it, age). "Would have to reload" is the same key the worker's own reload
decision uses, run_config_hash, which it reports as ``warm``. It used to be the model name,
which missed Boltz-2 entirely: its run config carries no ``model`` key, so its runs were
stored as model None and a worker holding Boltz-2 never matched them.
"""
import time

import pytest

from tt_bio import host_controller as H

BOLTZ2 = {"conf_kwargs": {"x": 1}, "aff_kwargs": {}, "fast": False}   # as main.predict builds it
PROTENIX = {"model": "protenix-v2", "fast": False}


def _worker(i, warm=None):
    return {"worker_id": i, "host": "h", "accelerator": "tenstorrent", "device_id": i,
            "label": i, "model": None, "warm": warm}


def _run(store, run_id, config, owner="o"):
    store.create_run({"run_id": run_id, "data": "d", "out_dir": "o", "result_dir": "r",
                      "owner": owner, "config": config,
                      "jobs": [{"id": f"{run_id}-1", "name": "t.yaml"}]})


def _next(store, worker):
    return store.lease({"worker": worker}).get("run_id")


def test_a_warm_boltz2_worker_takes_boltz2_over_an_older_job(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "protenix", PROTENIX)
    time.sleep(0.01)
    _run(store, "boltz", BOLTZ2)
    assert _next(store, _worker("a", warm=H.run_config_hash(BOLTZ2))) == "boltz"


def test_a_cold_worker_takes_the_oldest(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "protenix", PROTENIX)
    time.sleep(0.01)
    _run(store, "boltz", BOLTZ2)
    assert _next(store, _worker("a")) == "protenix"


def test_fast_is_a_different_warm_model(tmp_path):
    """--fast loads other weights under the same name, so it is not warm for the plain run."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "plain", PROTENIX)
    time.sleep(0.01)
    _run(store, "fast", {**PROTENIX, "fast": True})
    assert _next(store, _worker("a", warm=H.run_config_hash({**PROTENIX, "fast": True}))) == "fast"


def test_fairness_still_outranks_a_warm_model(tmp_path):
    """An owner already on a chip waits behind one who has none, warm or not."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "mine", BOLTZ2, owner="busy")
    store.create_run({"run_id": "mine2", "data": "d", "out_dir": "o", "result_dir": "r",
                      "owner": "busy", "config": BOLTZ2,
                      "jobs": [{"id": "m2", "name": "t.yaml"}]})
    assert _next(store, _worker("x")) == "mine"                   # busy now holds a chip
    _run(store, "theirs", PROTENIX, owner="idle")
    assert _next(store, _worker("a", warm=H.run_config_hash(BOLTZ2))) == "theirs"


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(H.time, "time", lambda: now[0])
    return now


WARM = H.run_config_hash(BOLTZ2)


def test_a_cold_worker_leaves_the_job_to_an_idle_warm_one(tmp_path, clock):
    """The case that reloaded production 31 times in 35: many idle chips, one of them warm."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    store.heartbeat({"worker": _worker("warm", warm=WARM)})     # idle, polling
    _run(store, "boltz", BOLTZ2)
    clock[0] += 0.5
    assert _next(store, _worker("cold")) is None
    assert _next(store, _worker("warm", warm=WARM)) == "boltz"


def test_a_busy_warm_worker_does_not_hold_the_job_back(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "first", BOLTZ2)
    assert _next(store, _worker("warm", warm=WARM)) == "first"   # now busy
    _run(store, "second", BOLTZ2)
    assert _next(store, _worker("cold")) == "second"


def test_a_silent_warm_worker_does_not_hold_the_job_back(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    store.heartbeat({"worker": _worker("warm", warm=WARM)})
    _run(store, "boltz", BOLTZ2)
    clock[0] += H.IDLE_WARM_S + 1                               # it stopped polling
    assert _next(store, _worker("cold")) == "boltz"


def test_a_cold_worker_still_takes_work_no_idle_chip_is_warm_for(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    store.heartbeat({"worker": _worker("warm", warm=WARM)})
    _run(store, "boltz", BOLTZ2)
    _run(store, "protenix", PROTENIX)
    assert _next(store, _worker("cold")) == "protenix"
    assert _next(store, _worker("warm", warm=WARM)) == "boltz"


def test_the_worker_reloads_on_exactly_the_key_it_reports():
    from tt_bio.worker import _WorkerState

    state = object.__new__(_WorkerState)
    state.model, state.config_hash = object(), H.run_config_hash(BOLTZ2)
    assert state.configured_for(BOLTZ2)
    assert not state.configured_for({**BOLTZ2, "fast": True})


# A design run names its weights by engine and recipe. Every design config used to hash alike
# and a worker holding the RFD4 engine reported nothing, so RFD4 shards went to the first free
# chip and each chip coming from another model rebuilt the engine inside the customer's lease.
RFD4 = {"kind": "design", "engine": "rfd4"}


def test_design_engines_and_recipes_hash_apart_and_predict_hashes_do_not_move():
    hashes = {H.run_config_hash(c) for c in (
        RFD4, {**RFD4, "recipe": "high/flat"}, {**RFD4, "fast": True},
        {"kind": "design", "engine": "rfd3"}, {"kind": "dock", "engine": "diffdock"}, BOLTZ2)}
    assert len(hashes) == 6
    # Per-design arguments are not weights.
    assert H.run_config_hash({**RFD4, "nsteps": 60}) == H.run_config_hash(RFD4)
    # The keys a predict config never carries leave its hash where a deployed worker has it.
    assert H.run_config_hash(BOLTZ2) == H.run_config_hash({**BOLTZ2, "kind": None, "engine": None})


def test_a_worker_holding_the_rfd4_engine_takes_rfd4_over_an_older_job(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "boltz", BOLTZ2)
    time.sleep(0.01)
    _run(store, "design", RFD4)
    assert _next(store, _worker("a", warm=H.run_config_hash(RFD4))) == "design"


def test_a_cold_worker_leaves_an_rfd4_shard_to_an_idle_chip_that_holds_the_engine(tmp_path):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    warm = H.run_config_hash(RFD4)
    store.heartbeat({"worker": _worker("warm", warm=warm)})
    _run(store, "design", RFD4)
    assert _next(store, _worker("cold", warm=H.run_config_hash(BOLTZ2))) is None
    assert _next(store, _worker("warm", warm=warm)) == "design"


def test_a_chip_holding_the_rfd4_engine_is_not_kept_from_a_fold_job(tmp_path):
    """Affinity only orders the queue. A chip warm for RFD4 takes a fold job the moment no idle
    chip holds that fold model, so a fold job never waits on a chip that is free."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    _run(store, "fold", BOLTZ2)
    assert _next(store, _worker("d", warm=H.run_config_hash(RFD4))) == "fold"


def test_boltz2_per_run_predict_and_steering_args_share_one_warm_hash():
    """Boltz-2 options rebound in bind_run must not force a weight reload."""
    base = {
        "conf_kwargs": {
            "predict_args": {"recycling_steps": 3, "sampling_steps": 200,
                             "diffusion_samples": 1, "max_parallel_samples": 5},
            "steering_args": {"fk_steering": False, "physical_guidance_update": False,
                              "contact_guidance_update": True},
            "use_tenstorrent": True, "trace": False, "diffusion_trace": None,
        },
        "aff_kwargs": {
            "predict_args": {"recycling_steps": 5, "sampling_steps": 200,
                             "diffusion_samples": 1, "max_parallel_samples": 1},
            "steering_args": {"fk_steering": False, "physical_guidance_update": False,
                              "contact_guidance_update": False},
            "use_tenstorrent": True, "trace": False, "diffusion_trace": None,
        },
        "fast": False,
    }
    variant = {
        "conf_kwargs": {
            "predict_args": {"recycling_steps": 6, "sampling_steps": 100,
                             "diffusion_samples": 5, "max_parallel_samples": 2,
                             "need_z": True, "keys_dict_out": ["pdistogram"]},
            "steering_args": {"fk_steering": True, "physical_guidance_update": True,
                              "contact_guidance_update": True},
            "use_tenstorrent": True, "trace": False, "diffusion_trace": None,
        },
        "aff_kwargs": {
            "predict_args": {"recycling_steps": 5, "sampling_steps": 50,
                             "diffusion_samples": 3, "max_parallel_samples": 1},
            "steering_args": {"fk_steering": False, "physical_guidance_update": False,
                              "contact_guidance_update": False},
            "use_tenstorrent": True, "trace": False, "diffusion_trace": None,
        },
        "fast": False,
    }
    assert H.run_config_hash(base) == H.run_config_hash(variant)
    # Constructor/device config still changes the hash.
    assert H.run_config_hash(base) != H.run_config_hash({**base, "fast": True})
    assert H.run_config_hash(base) != H.run_config_hash({
        **base, "conf_kwargs": {**base["conf_kwargs"], "diffusion_trace": True},
    })
    assert H.run_config_hash(base) != H.run_config_hash({
        **base, "conf_kwargs": {**base["conf_kwargs"], "trace": True},
    })


def test_bind_run_rebinds_boltz2_predict_and_steering_args():
    """A resident Boltz-2 model refreshes predict_args and steering_args without leaking keys."""
    from types import SimpleNamespace
    from tt_bio.worker import _WorkerState, _rebind_boltz_runtime_args

    def _cfg(samples, recycles, steering, write_pae, write_emb):
        return {
            "conf_kwargs": {
                "predict_args": {"recycling_steps": recycles, "sampling_steps": 200,
                                 "diffusion_samples": samples, "max_parallel_samples": 5},
                "steering_args": {"fk_steering": steering, "physical_guidance_update": steering,
                                  "contact_guidance_update": True},
            },
            "write_pae": write_pae, "write_embeddings": write_emb, "heads": [],
            "msa_dir": "/tmp", "use_msa_server": False, "msa_server_url": "",
            "msa_pairing_strategy": "greedy", "msa_server_username": None,
            "msa_server_password": None, "api_key_value": None, "max_msa_seqs": 1024,
            "single_sequence": True, "seed": 0,
        }

    model = SimpleNamespace(predict_args={}, steering_args={})
    state = object.__new__(_WorkerState)
    state.model_id = "boltz2"
    state.model = model
    state._ccd = state._tokenizer = state._featurizer = state._mol_dir = None

    cfg_b = _cfg(5, 6, True, True, True)
    state.bind_run("run-b", cfg_b)
    assert model.predict_args["diffusion_samples"] == 5
    assert model.predict_args["recycling_steps"] == 6
    assert model.predict_args["need_z"] is True
    assert model.predict_args["keys_dict_out"] == ["pdistogram"]
    assert model.steering_args["fk_steering"] is True
    # Input config dict was not mutated in place.
    assert "keys_dict_out" not in cfg_b["conf_kwargs"]["predict_args"]
    assert "need_z" not in cfg_b["conf_kwargs"]["predict_args"]

    cfg_a = _cfg(1, 3, False, False, False)
    state.bind_run("run-a", cfg_a)
    assert model.predict_args["diffusion_samples"] == 1
    assert model.predict_args["recycling_steps"] == 3
    assert model.predict_args["need_z"] is False
    assert "keys_dict_out" not in model.predict_args
    assert model.steering_args["fk_steering"] is False

    aff_model = SimpleNamespace(predict_args={"sampling_steps": 200}, steering_args={})
    _rebind_boltz_runtime_args(aff_model, {
        "predict_args": {"sampling_steps": 50, "diffusion_samples": 3},
        "steering_args": {"fk_steering": False},
    })
    assert aff_model.predict_args == {"sampling_steps": 50, "diffusion_samples": 3}
    assert aff_model.steering_args == {"fk_steering": False}


def test_a_cold_load_takes_an_empty_or_redundant_worker_before_a_last_copy(tmp_path, clock):
    """On prod 12-20, 36 of 40 last-copy evictions had an idle None or duplicate chip beside them."""
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    of3 = {"model": "openfold3", "fast": False}
    odde = {"model": "opendde-v2", "fast": False}
    h_of3, h_odde = H.run_config_hash(of3), H.run_config_hash(odde)
    # Idle singleton (openfold3) vs idle empty chip: empty takes the Boltz-2 load.
    store.heartbeat({"worker": _worker("empty", warm=None)})
    store.heartbeat({"worker": _worker("of3", warm=h_of3)})
    _run(store, "boltz", BOLTZ2)
    clock[0] += 0.5
    assert _next(store, _worker("of3", warm=h_of3)) is None
    assert _next(store, _worker("empty", warm=None)) == "boltz"

    # No empty chip left: singleton yields to a duplicated model (opendde-v2 x2).
    store.heartbeat({"worker": _worker("o1", warm=h_odde)})
    store.heartbeat({"worker": _worker("o2", warm=h_odde)})
    _run(store, "protenix", PROTENIX)
    clock[0] += 0.5
    assert _next(store, _worker("of3", warm=h_of3)) is None
    assert _next(store, _worker("o1", warm=h_odde)) == "protenix"
    # Once opendde-v2 is down to 1 copy, equal singletons do not wait on each other.
    _run(store, "rfd4", RFD4)
    clock[0] += 0.5
    assert _next(store, _worker("of3", warm=h_of3)) == "rfd4"


def test_a_singleton_never_yields_its_own_warm_work(tmp_path, clock):
    store = H.ControllerStore(tmp_path / "c.sqlite3")
    of3 = {"model": "openfold3", "fast": False}
    h_of3 = H.run_config_hash(of3)
    store.heartbeat({"worker": _worker("empty", warm=None)})
    _run(store, "boltz", BOLTZ2)
    _run(store, "openfold", of3)
    clock[0] += 0.5
    assert _next(store, _worker("of3", warm=h_of3)) == "openfold"

