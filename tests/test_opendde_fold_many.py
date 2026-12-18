"""Card-free unit tests for OpenDDE.fold_many and worker.predict_many / fold_many routing."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def _fake_opendde():
    from tt_bio.opendde import OpenDDE
    m = OpenDDE.__new__(OpenDDE)
    m._levers = frozenset()
    m.dev = "fake-dev"
    calls = {"trunk": [], "atom_cond": [], "dit_biases": [], "merge": [], "edm": [], "conf": []}

    class _FakeDiff:
        device_dit = True

        def _atom_cond(self, cond, *, terms=True):
            calls["atom_cond"].append((cond["tag"], terms))
            cond["c_la_dev"] = "cla-" + cond["tag"]

        def _dit_block_biases(self, dit_z, extra):
            calls["dit_biases"].append((dit_z, extra is not None))
            return [f"bias-{dit_z}"]

    class _FakeProtenix:
        diffusion = _FakeDiff()

        def _confidence_start(self, s_inputs, z_trunk, NT):
            return f"zbase-{NT}"

        def _confidences(self, s_inputs, s_trunk, z_trunk, z_base, coords, feats,
                         keep_logits=False, distogram=False, later=False):
            calls["conf"].append((feats["tag"], keep_logits, distogram, later, float(coords[0][0, 0])))
            res = [{"plddt": 0.8 + 0.01 * feats["id"], "tag": feats["tag"]}]
            return (lambda r=res: r) if later else res

    m._protenix = _FakeProtenix()

    def _trunk_cond(feats, *, n_cycles=2, seed=None, progress_fn=None,
                    return_confidence=False, trunk_cache=None, early_conf=True):
        calls["trunk"].append((feats["tag"], n_cycles, seed, early_conf))
        N, Nw = feats["N"], feats["Nw"]
        cond = {
            "tag": feats["tag"],
            "c_l": torch.zeros(N, 128),
            "s_inputs": torch.zeros(Nw, 449),
            "dit_z": "dz-" + feats["tag"],
            "structural_pair_attn_bias": torch.zeros(Nw, Nw),
        }
        aux = {
            "N": N, "NT": feats["NT"], "Nw": Nw,
            "s_inputs": "si", "s_trunk": "st", "z_trunk": "zt",
            "z_base": None, "feats": dict(feats, placed=True),
        }
        return cond, aux

    m._trunk_cond = _trunk_cond
    return m, calls


def test_opendde_fold_many_merges_and_runs_per_member_confidence():
    m, calls = _fake_opendde()
    f0 = {"tag": "t0", "id": 0, "N": 64, "NT": 8, "Nw": 16}
    f1 = {"tag": "t1", "id": 1, "N": 64, "NT": 8, "Nw": 16}

    def fake_merge(diff, conds):
        calls["merge"].append([c["tag"] for c in conds])
        return {"_members": len(conds), "tags": [c["tag"] for c in conds]}

    def fake_edm(diff, merged, N, **kw):
        calls["edm"].append((N, kw["multiplicity"], kw["max_parallel_samples"],
                             kw["member_seeds"], kw["trace"], kw["n_step"]))
        out = torch.zeros(kw["multiplicity"], N, 3)
        out[0, 0, 0] = 1.0
        out[1, 0, 0] = 2.0
        return out

    with patch("tt_bio.tenstorrent.program_cache_for"), \
         patch("tt_bio.tenstorrent.input_shapes", side_effect=lambda f: (f["N"], f["Nw"])), \
         patch("tt_bio.protenix.merge_conds", side_effect=fake_merge), \
         patch("tt_bio.protenix.edm_sample", side_effect=fake_edm), \
         patch("tt_bio.esmc._free_ttnn_tensors"):
        coords, conf_fn = m.fold_many(
            [f0, f1], n_step=200, n_cycles=10, seed=[101, 102],
            return_confidence=True, return_logits=True, distogram=True, confidence_later=True)
        confs = conf_fn()

    assert len(coords) == 2 and coords[0].shape == (1, 64, 3) and coords[1].shape == (1, 64, 3)
    assert calls["trunk"] == [("t0", 10, 101, False), ("t1", 10, 102, False)]
    assert calls["atom_cond"] == [("t0", False), ("t1", False)]
    assert calls["dit_biases"] == [("dz-t0", True), ("dz-t1", True)]
    assert calls["merge"] == [["t0", "t1"]]
    assert calls["edm"] == [(64, 2, 2, [101, 102], False, 200)]
    assert calls["conf"] == [("t0", True, True, True, 1.0), ("t1", True, True, True, 2.0)]
    assert [c["tag"] for c in confs] == ["t0", "t1"]


def test_opendde_fold_many_shape_mismatch_fails_fast():
    m, calls = _fake_opendde()
    f0 = {"tag": "t0", "id": 0, "N": 64, "NT": 8, "Nw": 16}
    f1 = {"tag": "t1", "id": 1, "N": 64, "NT": 8, "Nw": 32}

    with patch("tt_bio.tenstorrent.program_cache_for"), \
         patch("tt_bio.tenstorrent.input_shapes", side_effect=lambda f: (f["N"], f["Nw"])), \
         patch("tt_bio.esmc._free_ttnn_tensors"):
        with pytest.raises(ValueError, match="struct_tokens"):
            m.fold_many([f0, f1], seed=0)


def test_worker_predict_many_routes_opendde_v2_and_guards_guidance():
    from tt_bio.worker import _WorkerState
    st = _WorkerState.__new__(_WorkerState)
    st.accelerator = "tenstorrent"
    called = {"fold_many": 0, "predict_one": 0, "emit": []}

    class _Model:
        def fold_many(self, feats, **kw):
            called["fold_many"] += 1
            called["kw"] = kw
            B = len(feats)
            return ([torch.zeros(1, 4, 3) for _ in range(B)],
                    (lambda: [{"plddt": 0.9} for _ in range(B)]))

    st.model = _Model()
    st._opendde_inputs = lambda p, cfg: ({"name": p.stem}, [], [], [])
    st._protenix_emit = lambda p, cfg, f, c, s, coords, confs: (called["emit"].append(p.stem) or {"stem": p.stem}, None, {})
    st.predict_one = lambda p, cfg: (called.__setitem__("predict_one", called["predict_one"] + 1) or {"one": p.stem}, None, {})

    paths = [Path("/tmp/a.yaml"), Path("/tmp/b.yaml")]
    cfg = {"model": "opendde-v2", "diffusion_samples": 1, "sampling_steps": 200,
           "recycling_steps": 10, "seed": 42, "write_pae": False}

    with patch("tt_bio.worker._tfg_guidance", return_value=None), \
         patch("tt_bio.worker._protenix_trace", return_value=False), \
         patch("tt_bio.worker._protenix_region_reserved", return_value=False):
        out = st.predict_many(paths, cfg)
    assert called["fold_many"] == 1 and called["predict_one"] == 0
    assert called["emit"] == ["a", "b"]
    assert called["kw"]["return_logits"] is True
    assert called["kw"]["confidence_later"] is True
    assert called["kw"]["seed"] == [42, 42]
    assert len(out) == 2

    # Guided OpenDDE falls back to serial predict_one
    cfg_g = dict(cfg, use_tfg_guidance=True)
    st.predict_many(paths, cfg_g)
    assert called["predict_one"] == 2


def test_worker_prepare_many_and_single_overlap(monkeypatch, tmp_path):
    """prepare_many runs pure host prep and fold_many accepts prepared= for B>=1,
    returning a device-free finish callable."""
    from tt_bio import worker as W

    inp_calls = []
    emit_calls = []
    model_calls = []

    class FakeModel:
        def fold_many(self, feats_list, **kw):
            model_calls.append((len(feats_list), kw["seed"]))
            B = len(feats_list)
            coords = [torch.full((1, 4, 3), float(b + 1)) for b in range(B)]
            return coords, (lambda: [{"plddt": 0.9} for _ in range(B)])

    state = W._WorkerState.__new__(W._WorkerState)
    state.accelerator = "tenstorrent"
    state.model = FakeModel()
    state._opendde_inputs = lambda p, cfg: (inp_calls.append(p.name) or {"p": p.name}, [], [], [])
    state._protenix_emit = lambda p, cfg, f, c, cs, xy, confs: (
        emit_calls.append(p.name), ({"plddt": confs[0]["plddt"], "name": p.name}, None, {}))[1]
    monkeypatch.setattr(W, "_tfg_guidance", lambda *a, **k: None)
    monkeypatch.setattr(W, "_protenix_trace", lambda cfg: False)
    monkeypatch.setattr(W, "_protenix_region_reserved", lambda: False)

    p0 = tmp_path / "a.yaml"
    cfg = {"model": "opendde-v2", "diffusion_samples": 1, "sampling_steps": 20, "seed": 7}
    prep = state.prepare_many([p0], cfg)
    assert inp_calls == ["a.yaml"]
    fin = state.fold_many([p0], cfg, prepared=prep)
    assert inp_calls == ["a.yaml"], "fold_many must reuse prepared inputs without re-featurizing"
    assert model_calls == [(1, [7])]
    assert emit_calls == [], "output write must stay deferred until finish()"
    res = fin()
    assert emit_calls == ["a.yaml"]
    assert res[0][0]["plddt"] == 0.9
