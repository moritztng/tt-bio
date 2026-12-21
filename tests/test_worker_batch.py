"""Unit tests for unified cross-fold worker batching (`tt_bio/worker.py`)."""
from __future__ import annotations

import base64
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest
import torch

from tt_bio import worker as W
from tt_bio.host_controller import ControllerClient, ControllerServer, ControllerStore, run_config_hash


def _worker(wid: str, *, warm: str | None = None, model: str | None = None) -> dict:
    return {
        "worker_id": wid,
        "host": "test",
        "accelerator": "tenstorrent",
        "device_id": wid,
        "label": wid,
        "model": model,
        "warm": warm,
    }


def _b64(text: str) -> str:
    return base64.b64encode(text.encode()).decode("ascii")


def _make_jobs(names: list[str], payload: str = ">A\nACDE\n") -> list[dict]:
    return [{"id": n, "name": f"{n}.fasta", "input_b64": _b64(payload)} for n in names]


def _base_cfg(model: str, **extra) -> dict:
    cfg = {
        "model": model,
        "diffusion_samples": 1,
        "sampling_steps": 20,
        "recycling_steps": 2,
        "output_format": "cif",
        "write_pae": False,
        "write_pde": False,
        "write_embeddings": False,
        "seed": 42,
    }
    cfg.update(extra)
    return cfg


def test_worker_batch_cap_tiers_and_switches(monkeypatch):
    monkeypatch.delenv("TT_BIO_WORKER_BATCH", raising=False)
    monkeypatch.delenv("TT_BIO_ESMFOLD2_WH_BATCH", raising=False)

    assert W.worker_batch_cap("openfold3", 512, is_wh=True) == 4
    assert W.worker_batch_cap("openfold3", 768, is_wh=True) == 2
    assert W.worker_batch_cap("openfold3", 1024, is_wh=True) == 1
    assert W.worker_batch_cap("mol1", 256, is_wh=True) == 4
    assert W.worker_batch_cap("mol1", 512, is_wh=True) == 1
    assert W.worker_batch_cap("mol1", 512, is_wh=False) == 6
    assert W.worker_batch_cap("opendde-v2", 512, is_wh=True) == 4
    assert W.worker_batch_cap("opendde-v2", 1024, is_wh=True) == 1
    assert W.worker_batch_cap("opendde-v2", 1024, is_wh=False) == 2
    assert W.worker_batch_cap("opendde-v2", 1280, is_wh=True) == 1
    assert W.worker_batch_cap("boltz2", 512, is_wh=True) == 4
    assert W.worker_batch_cap("boltz2", 512, is_wh=False) == 8
    assert W.worker_batch_cap("esmfold2-fast", 512, is_wh=False) == 6
    # ESMFold2 batching is default-on on Wormhole (verified across 256/512/768); allow opt-out.
    assert W.worker_batch_cap("esmfold2-fast", 512, is_wh=True) == 4
    assert W.worker_batch_cap("esmfold2", 768, is_wh=True) == 2
    monkeypatch.setenv("TT_BIO_ESMFOLD2_WH_BATCH", "0")
    assert W.worker_batch_cap("esmfold2-fast", 512, is_wh=True) == 1
    assert W.worker_lease_batch_size("esmfold2-fast", _base_cfg("esmfold2-fast"), is_wh=True) == 1
    monkeypatch.delenv("TT_BIO_ESMFOLD2_WH_BATCH", raising=False)

    monkeypatch.setenv("TT_BIO_WORKER_BATCH", "0")
    assert W.worker_batch_cap("openfold3", 256, is_wh=False) == 1
    assert W.worker_batch_cap("mol1", 256, is_wh=True) == 1


def test_worker_lease_batch_size_and_cfg_guards(monkeypatch):
    monkeypatch.delenv("TT_BIO_WORKER_BATCH", raising=False)
    monkeypatch.delenv("TT_BIO_ESMFOLD2_WH_BATCH", raising=False)

    cfg = _base_cfg("mol1")
    # Cold worker always requests 1.
    assert W.worker_lease_batch_size(None, cfg, is_wh=True) == 1
    assert W.worker_lease_batch_size("mol1", cfg, is_wh=True) == 4
    assert W.worker_lease_batch_size("mol1", cfg, is_wh=False) == 6

    # Non-batchable configs return 1.
    assert W.worker_lease_batch_size("mol1", _base_cfg("mol1", diffusion_samples=5), is_wh=True) == 1
    assert W.worker_lease_batch_size("mol1", _base_cfg("mol1", heads=["h"]), is_wh=True) == 1
    assert W.worker_lease_batch_size("opendde-v2", _base_cfg("opendde-v2", trunk_cache="/tmp/x"), is_wh=True) == 1
    assert W.worker_lease_batch_size("opendde-v2", _base_cfg("opendde-v2", use_tfg_guidance=True), is_wh=True) == 1
    assert W.worker_lease_batch_size("rf3", _base_cfg("rf3"), is_wh=True) == 1
    assert W.worker_lease_batch_size("boltz2", _base_cfg("boltz2"), accelerator="cpu", is_wh=True) == 1

    # Boltz-2 steering / affinity guards.
    m_aff = types.SimpleNamespace(affinity_prediction=True, use_tenstorrent=True, skip_run_structure=False)
    m_ok = types.SimpleNamespace(affinity_prediction=False, use_tenstorrent=True, skip_run_structure=False,
                               steering_args={"fk_steering": False, "physical_guidance_update": False})
    m_fk = types.SimpleNamespace(affinity_prediction=False, use_tenstorrent=True, skip_run_structure=False,
                               steering_args={"fk_steering": True, "physical_guidance_update": False})
    assert W.worker_lease_batch_size("boltz2", _base_cfg("boltz2"), m_aff, is_wh=True) == 1
    assert W.worker_lease_batch_size("boltz2", _base_cfg("boltz2"), m_fk, is_wh=True) == 1
    assert W.worker_lease_batch_size("boltz2", _base_cfg("boltz2"), m_ok, is_wh=True) == 4


def test_batch_chunks_fifo_and_sentinels():
    items = [
        ("a1", (100, 32), 32),
        ("b1", (200, 64), 64),
        ("s1", None, -1),
        ("a2", (100, 32), 32),
        ("a3", (100, 32), 32),
        ("b2", (200, 64), 64),
    ]
    got = W._batch_chunks(items, lambda tok: 2 if tok <= 32 else 4)
    assert got == [["a1", "a2"], ["a3"], ["b1", "b2"], ["s1"]]


def _create_run(store: ControllerStore, run_id: str, owner: str, cfg: dict, jobs: list[dict]) -> None:
    store.create_run({
        "run_id": run_id,
        "data": "/tmp/in",
        "out_dir": "/tmp/out",
        "result_dir": "/tmp/res",
        "owner": owner,
        "config": cfg,
        "jobs": jobs,
    })


def test_controller_fair_batch_splitting(tmp_path):
    store = ControllerStore(tmp_path / "c.sqlite3", lease_s=60)
    cfg = _base_cfg("mol1")
    h = run_config_hash(cfg)

    # Register 4 warm mol1 workers and 2 unrelated warm boltz2 workers.
    other_h = run_config_hash(_base_cfg("boltz2"))
    for i in range(4):
        store.heartbeat({"worker": _worker(f"m{i}", warm=h, model="mol1")})
    for i in range(2):
        store.heartbeat({"worker": _worker(f"b{i}", warm=other_h, model="boltz2")})

    # 1 job -> returns 1 immediately.
    _create_run(store, "r1", "u", cfg, _make_jobs(["j0"]))
    got = store.lease({"worker": _worker("m0", warm=h, model="mol1"), "batch_size": 4})
    assert [j["id"] for j in got["jobs"]] == ["j0"]
    store.complete_job({"run_id": "r1", "worker_id": "m0", "result": {"id": "j0", "status": "ok"}})

    # 4 jobs, 4 warm mol1 workers -> 1 per worker (lowest burst latency, no stealing).
    _create_run(store, "r4", "u", cfg, _make_jobs([f"j{i}" for i in range(4)]))
    counts = [len(store.lease({"worker": _worker(f"m{i}", warm=h, model="mol1"), "batch_size": 4})["jobs"])
              for i in range(4)]
    assert counts == [1, 1, 1, 1]
    for i in range(4):
        store.complete_job({"run_id": "r4", "worker_id": f"m{i}", "result": {"id": f"j{i}", "status": "ok"}})

    # 16 jobs, 4 warm mol1 workers (unrelated boltz2 workers do not dilute) -> 4 each.
    _create_run(store, "r16", "u", cfg, _make_jobs([f"k{i:02d}" for i in range(16)]))
    counts = [len(store.lease({"worker": _worker(f"m{i}", warm=h, model="mol1"), "batch_size": 4})["jobs"])
              for i in range(4)]
    assert counts == [4, 4, 4, 4]


class _FakeState:
    def __init__(self, model_id: str, fail_on_batch: bool = False, poison_id: str | None = None):
        self.model_id = model_id
        self.accelerator = "tenstorrent"
        self.torch_device = torch.device("cpu")
        self.pfn = None
        self.model = types.SimpleNamespace(
            _levers=(), affinity_prediction=False, use_tenstorrent=True, skip_run_structure=False,
            steering_args={"fk_steering": False, "physical_guidance_update": False},
            fold=lambda feats, **kw: (torch.zeros(1, 4, 3), lambda: [{"plddt": 0.9}]),
        )
        import contextlib
        self._maybe_ref_bf16 = contextlib.nullcontext
        self.fail_on_batch = fail_on_batch
        self.poison_id = poison_id
        self.batch_calls: list[list[str]] = []
        self.single_calls: list[str] = []
        self.prep_calls: list[str] = []

    def _ok(self, job_id: str):
        return ({"plddt": 0.9, "job_id": job_id}, None, {"record": types.SimpleNamespace(affinity=False)})

    def _protenix_emit(self, p, c, feats, chains, chain_specs, coords, confs):
        self.single_calls.append(c["job_id"])
        return self._ok(c["job_id"])

    def _protenix_inputs(self, path: Path, cfg: dict):
        self.prep_calls.append(cfg["job_id"])
        text = path.read_text()
        if "CORRUPT" in text:
            raise ValueError("corrupt yaml")
        n_tok = 64 if "LONG" in text else 32
        feats = {"ref_pos": torch.zeros(n_tok * 4, 3), "atom_to_token_idx": torch.arange(n_tok)}
        return feats, [], []

    def _fold_protenix_family_batch(self, items, cfg):
        ids = [c["job_id"] for _p, c, _pr in items]
        self.batch_calls.append(ids)
        if self.fail_on_batch:
            raise RuntimeError("DRAM OOM at B=4")
        return [self._ok(jid) for jid in ids]

    def _opendde_inputs(self, path: Path, cfg: dict):
        self.prep_calls.append(cfg["job_id"])
        n_tok = 32
        feats = {"ref_pos": torch.zeros(n_tok * 4, 3), "atom_to_token_idx": torch.arange(n_tok)}
        return feats, [], [], []

    def _fold_opendde_batch(self, items, cfg):
        ids = [c["job_id"] for _p, c, _pr in items]
        self.batch_calls.append(ids)
        return [self._ok(jid) for jid in ids]

    def _esmfold2_inputs(self, path: Path, cfg: dict):
        self.prep_calls.append(cfg["job_id"])
        return [("A", "ACDE" * 8, None, "protein", None)], None

    def _fold_esmfold2_batch(self, items, cfg):
        ids = [c["job_id"] for _p, c, _pr in items]
        self.batch_calls.append(ids)
        return [self._ok(jid) for jid in ids]

    def prepare(self, path: Path, method=None, progress=None):
        return {"record": types.SimpleNamespace(affinity=False)}, None

    def _fold_boltz2_batch(self, items, cfg):
        ids = [c["job_id"] for _p, c, _pr in items]
        self.batch_calls.append(ids)
        return [self._ok(jid) for jid in ids]

    def fold_one(self, path: Path, cfg: dict):
        jid = cfg["job_id"]
        self.single_calls.append(jid)
        if jid == self.poison_id:
            raise RuntimeError(f"bad target {jid}")
        return lambda: self._ok(jid)

    def predict_one(self, path: Path, cfg: dict):
        return self.fold_one(path, cfg)()


def _run_batch_on_server(tmp_path: Path, model_id: str, jobs: list[dict],
                         state: _FakeState, monkeypatch):
    srv = ControllerServer(0, tmp_path / "srv.sqlite3", lease_s=60)
    srv.serve_in_background()
    try:
        client = ControllerClient(f"http://127.0.0.1:{srv.port}")
        cfg = _base_cfg(model_id)
        _create_run(srv.store, "r1", "u", cfg, jobs)
        lease = client.lease(_worker("w0"), batch_size=len(jobs))
        meta = {"dev": "0", "worker": "w0", "host": "h", "accelerator": "tenstorrent", "label": "w0"}
        monkeypatch.setattr(W, "_is_wormhole_safe", lambda: True)
        monkeypatch.setattr(W, "_chip_hung", lambda exc=None: False)
        monkeypatch.setattr(W, "_protenix_trace", lambda cfg: False)
        if model_id == "opendde-v2":
            fake_od = types.SimpleNamespace(
                build_structural_token_features=lambda f: {"parent_residue_idx": torch.zeros(int(f["atom_to_token_idx"].max()) + 1)})
            monkeypatch.setitem(sys.modules, "tt_bio.opendde_data", fake_od)
        if model_id in ("mol1", "opendde-v2"):
            fake_px = types.SimpleNamespace(bucketed_width=lambda n: ((n + 31) // 32) * 32)
            monkeypatch.setitem(sys.modules, "tt_bio.protenix", fake_px)
        if model_id == "esmfold2-fast":
            fake_er = types.SimpleNamespace(_bucket_len=lambda n: ((n + 31) // 32) * 32, build_spi=lambda c, b: object())
            monkeypatch.setitem(sys.modules, "tt_bio.esmfold2_runtime", fake_er)
        if model_id == "boltz2":
            fake_main = types.SimpleNamespace(
                OF3_FAMILY=("openfold3", "openfold3-preview2", "openbind"),
                PROTENIX_FAMILY=("protenix", "protenix-v2", "mol1"),
                to_batch=lambda f, dev: {
                    "token_pad_mask": torch.ones(1, 32),
                    "atom_pad_mask": torch.ones(1, 128),
                })
            monkeypatch.setitem(sys.modules, "tt_bio.main", fake_main)
        if model_id == "openfold3":
            monkeypatch.setattr(
                W, "openfold3_host_inputs",
                lambda p, c, model_name, levers: types.SimpleNamespace(
                    aux={"n_token": 32, "NP": 128, "nb": 4}))
            monkeypatch.setattr(
                W, "openfold3_device_fold_many",
                lambda model, hosts, **kw: [object() for _ in hosts])
            monkeypatch.setattr(
                W, "_openfold3_emit_result",
                lambda p, c, h, r, m: state._ok(c["job_id"]))

        W._execute_leased_batch(state, lease["jobs"], cfg, "r1", client, "w0", meta, 0.0)
        rows = {r["id"]: r for r in srv.store.results("r1")}
        return rows
    finally:
        srv.shutdown()


@pytest.mark.parametrize("model_id", ["openfold3", "mol1", "opendde-v2", "esmfold2-fast", "boltz2"])
def test_execute_leased_batch_all_families(tmp_path, monkeypatch, model_id):
    monkeypatch.setenv("TT_BIO_ESMFOLD2_WH_BATCH", "1")
    jobs = _make_jobs(["a", "b", "c"])
    state = _FakeState(model_id)
    rows = _run_batch_on_server(tmp_path, model_id, jobs, state, monkeypatch)
    assert set(rows.keys()) == {"a", "b", "c"}
    assert all(r["status"] == "ok" for r in rows.values())
    if model_id != "openfold3":
        assert state.batch_calls == [["a", "b", "c"]]
    assert state.single_calls == []


def test_execute_leased_batch_mixed_buckets_and_prep_isolation(tmp_path, monkeypatch):
    jobs = [
        {"id": "s1", "name": "s1.fasta", "input_b64": _b64(">A\nACDE\n")},
        {"id": "bad", "name": "bad.fasta", "input_b64": _b64("CORRUPT")},
        {"id": "l1", "name": "l1.fasta", "input_b64": _b64("LONG")},
        {"id": "s2", "name": "s2.fasta", "input_b64": _b64(">A\nACDE\n")},
    ]
    state = _FakeState("mol1")
    # Short bucket runs batched [s1, s2]; corrupt fails alone; long runs singleton without double prep.
    rows = _run_batch_on_server(tmp_path, "mol1", jobs, state, monkeypatch)
    assert rows["bad"]["status"] == "failed"
    assert "corrupt yaml" in rows["bad"]["error"]
    assert rows["s1"]["status"] == "ok"
    assert rows["s2"]["status"] == "ok"
    assert rows["l1"]["status"] == "ok"
    assert len(state.batch_calls) == 1
    assert set(state.batch_calls[0]) == {"s1", "s2"}
    assert set(state.prep_calls) == {"s1", "bad", "l1", "s2"}
    assert state.single_calls == ["l1"]


def test_execute_leased_batch_oom_falls_back_to_isolated_b1(tmp_path, monkeypatch):
    jobs = _make_jobs(["a", "poison", "c"])
    state = _FakeState("mol1", fail_on_batch=True, poison_id="poison")
    rows = _run_batch_on_server(tmp_path, "mol1", jobs, state, monkeypatch)
    assert len(state.batch_calls) == 1
    assert set(state.batch_calls[0]) == {"a", "poison", "c"}
    assert set(state.single_calls) == {"a", "poison", "c"}
    assert rows["a"]["status"] == "ok"
    assert rows["c"]["status"] == "ok"
    assert rows["poison"]["status"] == "failed"
    assert "bad target poison" in rows["poison"]["error"]


def test_conf_batch_list_normalizes_all_fold_many_shapes():
    # OpenDDE.fold_many(confidence_later=True) returns a single zero-arg callable.
    assert W._conf_batch_list(lambda: [{"a": 1}, {"b": 2}], 2) == [[{"a": 1}], [{"b": 2}]]
    # Protenix.fold_many(confidence_later=True) returns per-member zero-arg callables.
    assert W._conf_batch_list([lambda: [{"a": 1}], lambda: {"b": 2}], 2) == [[{"a": 1}], [{"b": 2}]]
    # Non-deferred fold_many returns dicts directly.
    assert W._conf_batch_list([{"a": 1}, {"b": 2}], 2) == [[{"a": 1}], [{"b": 2}]]
    with pytest.raises(RuntimeError):
        W._conf_batch_list([{"a": 1}], 2)


def test_free_merged_conds_preserves_merged_and_aliases():
    pytest.importorskip("ttnn")
    from tt_bio import protenix

    class _FakeTensor:
        def __init__(self, addr: int):
            self.addr = addr
            self.freed = False

        def is_allocated(self):
            return not self.freed

        def buffer_address(self):
            return self.addr

    shared = _FakeTensor(1)
    replaced_a = _FakeTensor(2)
    replaced_b = _FakeTensor(3)
    aliased_to_merged = _FakeTensor(1)
    merged = {"dit_z": shared, "p_dev": _FakeTensor(10)}
    conds = [
        {"dit_z": shared, "p_dev": replaced_a},
        {"dit_z": aliased_to_merged, "p_dev": replaced_b},
    ]

    freed = []

    def _fake_free(obj, seen=None):
        freed.append(obj)

    with patch("tt_bio.protenix.ttnn.Tensor", _FakeTensor), \
         patch("tt_bio.esmc._free_ttnn_tensors", side_effect=_fake_free):
        protenix._free_merged_conds(merged, conds)

    assert freed == [replaced_a, replaced_b]
