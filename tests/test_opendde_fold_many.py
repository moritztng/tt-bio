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

        def _atom_cond(self, cond, compute_terms=True):
            calls["atom_cond"].append((cond["tag"], compute_terms))
            cond["c_la_dev"] = "cla-" + cond["tag"]

        def _dit_block_biases(self, dit_z, extra):
            calls["dit_biases"].append((dit_z, extra is not None))
            return [f"bias-{dit_z}"]

    class _FakeProtenix:
        diffusion = _FakeDiff()

        def _confidence_start(self, s_inputs, z_trunk, NT):
            return f"zbase-{NT}"

        def _confidences(self, s_inputs, s_trunk, z_trunk, z_base, coords, feats,
                         keep_logits=False, distogram=False, later=False, pre_dist=None):
            calls["conf"].append((feats["tag"], keep_logits, distogram, later, float(coords[0][0, 0])))
            res = [{"plddt": 0.8 + 0.01 * feats["id"], "tag": feats["tag"]}]
            return (lambda r=res: r) if later else res

    m._protenix = _FakeProtenix()

    def _trunk_cond(feats, *, n_cycles=2, seed=None, progress_fn=None,
                    return_confidence=False, distogram=False, return_logits=False,
                    trunk_cache=None, early_conf=True, dev_z_budget=1):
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
            "z_base": None, "pre_dist": None, "feats": dict(feats, placed=True),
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
    if not hasattr(_WorkerState, "prepare_many"):
        pytest.skip("worker.py batch routing lives on wk/whx-worker-batch")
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
    if not hasattr(W._WorkerState, "prepare_many"):
        pytest.skip("worker.py prepare_many lives on wk/whx-worker-batch")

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


def test_merge_conds_handles_non_sliceable_ttnn_shape(monkeypatch):
    """ttnn.Shape supports integer indexing and iteration but rejects slice indexing."""
    from tt_bio import protenix as PX, tenstorrent as TT

    class StrictShape:
        def __init__(self, dims):
            self._dims = tuple(dims)
        def __len__(self):
            return len(self._dims)
        def __getitem__(self, idx):
            if not isinstance(idx, int):
                raise TypeError(f"StrictShape rejects {type(idx).__name__}")
            return self._dims[idx]

    class FakeTensor:
        def __init__(self, dims, dtype="bf16", on_dev=True):
            self.shape = StrictShape(dims)
            self.dtype = dtype
            self.layout = "TILE"
            self._on_dev = on_dev
            self.freed = False
        def storage_type(self):
            return "DEV" if self._on_dev else "HOST"

    class FakeDiff:
        device_dit = True
        def _atom_cond(self, c, compute_terms=True):
            pass
        def _atom_terms(self, m):
            m["_terms_recomputed"] = True

    fake_ttnn = SimpleNamespace(
        Tensor=FakeTensor,
        float32="fp32", bfloat8_b="bfp8", TILE_LAYOUT="TILE",
        StorageType=SimpleNamespace(DEVICE="DEV"),
        reshape=lambda t, shp: FakeTensor(shp, t.dtype),
        concat=lambda ts, dim=0: FakeTensor(
            (sum(t.shape[0] for t in ts), *tuple(ts[0].shape)[1:]), ts[0].dtype),
        to_layout=lambda t, lay: t,
        deallocate=lambda t: setattr(t, "freed", True),
    )
    monkeypatch.setattr(PX, "ttnn", fake_ttnn)
    monkeypatch.setattr(TT, "host_unpark", lambda t: t if t._on_dev else FakeTensor(tuple(t.shape), t.dtype, True))
    monkeypatch.setattr(TT, "place_by_reserve", lambda t, r: t)

    def make_cond():
        return {
            "c_l": torch.zeros(64, 128),
            "s_inputs": torch.zeros(16, 449),
            "c_la_dev": FakeTensor((64, 128)),
            "ss_base": FakeTensor((16, 384)),
            "Smean_dev": FakeTensor((16, 64)),
            "S_dev": FakeTensor((64, 16)),
            "p_dev": FakeTensor((2, 32, 128, 16)),
            "atxE_bias": ([FakeTensor((2, 4, 32, 128))], None),
            "atxD_bias": ([FakeTensor((2, 4, 32, 128))], None),
            "dit_block_biases": [FakeTensor((1, 16, 32, 32), on_dev=True),
                                 FakeTensor((1, 16, 32, 32), on_dev=False)],
        }

    c0, c1 = make_cond(), make_cond()
    b0_dev, b1_dev = c0["dit_block_biases"][0], c1["dit_block_biases"][0]
    merged = PX.merge_conds(FakeDiff(), [c0, c1])
    assert merged["_members"] == 2
    assert merged["_terms_recomputed"] is True
    assert len(merged["dit_block_biases"]) == 2
    assert tuple(merged["dit_block_biases"][0].shape) == (2, 16, 32, 32)
    assert b0_dev.freed and b1_dev.freed
    assert c0["dit_block_biases"] == [None, None]


def test_rollout_ok_accepts_merged_cond_with_device_biases(monkeypatch):
    import types
    import tt_bio.protenix as px

    class _FakeBias:
        def __init__(self, st):
            self._st = st

        def storage_type(self):
            return self._st

    fake_ttnn = types.SimpleNamespace(
        StorageType=types.SimpleNamespace(DEVICE="DEVICE", HOST="HOST"),
    )
    monkeypatch.setattr(px, "ttnn", fake_ttnn)

    dm = object.__new__(px.DiffusionModule)
    dm.device_dit = True
    dm._atom_cond = lambda cond, **kw: None

    merged_dev = {
        "_members": 4,
        "_same_n_real": True,
        "dit_block_biases": [_FakeBias("DEVICE"), _FakeBias("DEVICE")],
    }
    merged_parked = {
        "_members": 4,
        "_same_n_real": True,
        "dit_block_biases": [_FakeBias("DEVICE"), _FakeBias("HOST")],
    }
    assert dm.rollout_ok(merged_dev, 4) is True
    assert dm.rollout_ok(merged_parked, 4) is False


def test_opendde_trunk_cond_dev_z_seam_ignores_batch_multiplier(monkeypatch):
    """z_trunk is freed before the next fold_many member runs, so B=4 at NT=512 keeps dev_z_seam."""
    from tt_bio import opendde as OD, tenstorrent as TT

    seen = []

    class _FakeCH:
        def device_confidence_enabled(self):
            return True

        def z_base_from_device(self, s_inputs, z_trunk, NT, fp32=True):
            return ("zbase-dev", NT, fp32)

    class _FakeProtenix:
        confidence_head = _FakeCH()

        class diffusion:
            dtype = "fp32"

        @staticmethod
        def _generate_relp(rf):
            return torch.zeros(1, 1, 1)

        @staticmethod
        def _to_host(t, shape):
            return torch.zeros(*shape)

        @staticmethod
        def _diffusion_pair_cond(z_st, relp, device=None):
            return "pz"

        @staticmethod
        def _pz_device():
            return None

        @staticmethod
        def _pair_z_seam(pz, Nw, a2s, nb, nq, nk):
            return torch.zeros(nb, nq, nk, 16), {}

    m = OD.OpenDDE.__new__(OD.OpenDDE)
    m._protenix = _FakeProtenix()
    m._fast = True
    m.config = {"c_z": 384}

    class _FakeExp:
        c_s_inputs = 4
        c_s = 4

    m.expander = _FakeExp()

    def _fake_trunk(feats, n_cycles, seed, progress_fn, keep_z_device=False):
        seen.append((int(feats["restype"].shape[0]), keep_z_device))
        NT = int(feats["restype"].shape[0])
        fi = {
            "N": 4, "NT": NT, "nb": 1, "nq": 1, "nk": 1, "mt": torch.ones(4),
        }
        return fi, torch.zeros(NT, 4), torch.zeros(NT, 4), torch.zeros(NT, NT, 4), torch.zeros(4, 128), torch.zeros(1, 1, 1, 16)

    m._residue_trunk = _fake_trunk
    m.expand_and_refine = lambda ifd, si, st, zt, return_attn_bias=True, keep_padded=True: (
        torch.zeros(4, 4), torch.zeros(4, 4), "z_st", torch.zeros(4, 4)
    )

    monkeypatch.setattr(TT, "concat_host_bytes", lambda: 1536 * 2 ** 20)
    monkeypatch.setattr(TT, "bucketed_width", lambda n: n, raising=False)
    monkeypatch.setattr(OD, "dram_peak", lambda msg: None)
    monkeypatch.setattr(
        "tt_bio.opendde_data.build_structural_token_features",
        lambda feats: {
            "parent_residue_idx": torch.zeros(4, dtype=torch.long),
            "structural_token_index": torch.zeros(4, dtype=torch.long),
            "atom_to_structural_token_idx": torch.zeros(4, dtype=torch.long),
        },
    )
    monkeypatch.setattr("tt_bio.protenix_data.place_ref_conformers", lambda feats, seed: feats)

    for nt in (512, 768):
        feats = {
            "restype": torch.zeros(nt, 4),
            "asym_id": torch.zeros(nt, dtype=torch.long),
            "residue_index": torch.arange(nt, dtype=torch.long),
            "entity_id": torch.zeros(nt, dtype=torch.long),
            "sym_id": torch.zeros(nt, dtype=torch.long),
        }
        m._trunk_cond(feats, return_confidence=True, early_conf=False, dev_z_budget=4)

    assert seen == [(512, True), (768, False)]
