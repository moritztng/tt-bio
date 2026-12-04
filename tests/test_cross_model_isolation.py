"""Cross-model feature, wiring, and artifact isolation regression tests.

Covers all served model variants sharing code paths (opendde / opendde-abag / opendde-v2,
protenix-v2 / protenix-v1 / mol1, openfold3 / openbind, esmfold2 / esmfold2-fast,
boltz2, cellgemma) so a change for one model cannot silently alter another model's
inputs, artifact resolution, or accuracy.
"""
from __future__ import annotations

import ast
import os
import stat
import sys
import types
import zipfile
from pathlib import Path

import numpy as np
import pytest

from tt_bio import weights
from tt_bio import worker as W
from tt_bio.protenix_data import build_complex_features


def _valid_zip_ckpt(path: Path) -> Path:
    """Write a minimal valid zip archive so weights.artifact_intact() accepts it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("data.pkl", b"stub")
    return path


def _valid_npz(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, x=np.zeros((1,), dtype=np.float32))
    return path


def _stub_mols(root: Path) -> Path:
    mols = root / "mols"
    mols.mkdir(parents=True, exist_ok=True)
    (mols / "ALA.pkl").write_bytes(b"stub")
    weights._marker(mols).write_text("ok\n")
    return mols


# ---------------------------------------------------------------------------
# 1. OpenDDE v1 / OpenDDE-AbAg / OpenDDE-v2 isolation
# ---------------------------------------------------------------------------

def test_template_all_gap_changes_features_and_stays_isolated_to_opendde_v2():
    """Protenix/OpenDDE v1/AbAg dummy templates differ from opendde-v2's all-gap slots."""
    seq = "MKTAYIAKQRQISFVKSHFSRQ"
    f_dummy = build_complex_features([(seq, None, "protein")], template_all_gap=False)
    f_allgap = build_complex_features([(seq, None, "protein")], template_all_gap=True)
    assert not np.array_equal(f_dummy["template_aatype"], f_allgap["template_aatype"]), (
        "template_all_gap=True must produce distinct template_aatype from dummy templates"
    )


@pytest.mark.parametrize("model,expect_all_gap,expect_v2_hook", [
    ("opendde", False, False),
    ("opendde-abag", False, False),
    ("opendde-v2", True, True),
])
def test_fold_opendde_isolates_v2_feature_flags(tmp_path, monkeypatch, model, expect_all_gap, expect_v2_hook):
    """_fold_opendde must pass template_all_gap=True and run opendde_v2_features ONLY for opendde-v2."""
    yaml_path = tmp_path / "target.yaml"
    yaml_path.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAKQRQ\n")

    captured = {"template_all_gap": None, "v2_hook_called": False}

    def fake_build_complex_features(*args, **kwargs):
        captured["template_all_gap"] = kwargs.get("template_all_gap")
        return {"token_index": np.arange(11), "asym_id": np.zeros(11, dtype=np.int64)}

    def fake_v2_features(feats):
        captured["v2_hook_called"] = True

    import tt_bio.protenix_data as pdata
    import tt_bio.opendde_v2.io as od2_io
    monkeypatch.setitem(sys.modules, "tt_bio.esmfold2", types.SimpleNamespace(report_progress=lambda *a, **k: None))
    monkeypatch.setattr(pdata, "build_complex_features", fake_build_complex_features)
    monkeypatch.setattr(od2_io, "opendde_v2_features", fake_v2_features)
    monkeypatch.setattr(od2_io, "read_distance_constraint", lambda path: None)
    monkeypatch.setattr(W, "search_msas", lambda *a, **k: None)
    monkeypatch.setattr(W, "_paired_a3ms", lambda *a, **k: None)

    state = object.__new__(W._WorkerState)
    state.accelerator = "cpu"
    state.ref_bf16 = False
    state.model = types.SimpleNamespace(
        fold=lambda feats, **kw: (np.zeros((1, 11, 3)), lambda: [{"ptm": 0.9}])
    )
    state._protenix_emit = lambda *a, **k: ({"ptm": 0.9}, None, {})

    cfg = {
        "model": model,
        "msa_dir": str(tmp_path / "msa"),
        "template_structures": str(tmp_path / "tmpl"),
        "diffusion_samples": 1,
        "sampling_steps": 10,
        "recycling_steps": 1,
        "single_sequence": True,
        "trace": False,
    }
    (tmp_path / "msa").mkdir()
    (tmp_path / "tmpl").mkdir()
    thunk = state._fold_opendde(yaml_path, cfg)
    thunk()

    assert captured["template_all_gap"] is expect_all_gap
    assert captured["v2_hook_called"] is expect_v2_hook


@pytest.mark.parametrize("model", ["opendde", "opendde-abag"])
def test_distance_constraint_rejected_on_non_v2_opendde(tmp_path, monkeypatch, model):
    """distance_constraint is an opendde-v2-only feature and must fail on opendde / opendde-abag."""
    yaml_path = tmp_path / "target.yaml"
    yaml_path.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAKQRQ\n")

    import tt_bio.protenix_data as pdata
    import tt_bio.opendde_v2.io as od2_io
    monkeypatch.setitem(sys.modules, "tt_bio.esmfold2", types.SimpleNamespace(report_progress=lambda *a, **k: None))
    monkeypatch.setattr(pdata, "build_complex_features", lambda *a, **k: {})
    monkeypatch.setattr(od2_io, "read_distance_constraint", lambda path: {"pairs": []})
    monkeypatch.setattr(W, "search_msas", lambda *a, **k: None)
    monkeypatch.setattr(W, "_paired_a3ms", lambda *a, **k: None)

    state = object.__new__(W._WorkerState)
    state.accelerator = "cpu"
    state.ref_bf16 = False
    cfg = {
        "model": model,
        "msa_dir": str(tmp_path / "msa"),
        "template_structures": str(tmp_path / "tmpl"),
        "diffusion_samples": 1,
        "sampling_steps": 10,
        "single_sequence": True,
    }
    (tmp_path / "msa").mkdir()
    (tmp_path / "tmpl").mkdir()
    with pytest.raises(RuntimeError, match="distance_constraint"):
        state._fold_opendde(yaml_path, cfg)


def test_opendde_v2_weights_model_ready_agrees_with_worker(tmp_path, monkeypatch):
    """weights.model_ready('opendde-v2') must agree with _ensure_local_artifacts on ckpt + ccd_table."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    monkeypatch.delenv("TT_BIO_OPENDDE_V2", raising=False)
    monkeypatch.delenv("TT_BIO_OPENDDE_V2_CONFORMERS", raising=False)
    _stub_mols(tmp_path)

    # 1. Neither ckpt nor ccd_table present
    ok, _ = weights.model_ready("opendde-v2", root=tmp_path)
    assert ok is False
    with pytest.raises(FileNotFoundError):
        W._ensure_local_artifacts({"model": "opendde-v2"})

    # 2. Only ckpt present, ccd_table missing -> STILL not ready
    ckpt = _valid_zip_ckpt(tmp_path / "opendde-v2" / "opendde_v2_rc_bf16.pt")
    ok, _ = weights.model_ready("opendde-v2", root=tmp_path)
    assert ok is False
    with pytest.raises(FileNotFoundError, match="ccd_table.npz"):
        W._ensure_local_artifacts({"model": "opendde-v2"})

    # 3. Both ckpt and ccd_table present -> both agree ready
    table = _valid_npz(ckpt.with_name("ccd_table.npz"))
    ok, _ = weights.model_ready("opendde-v2", root=tmp_path)
    assert ok is True
    cfg = {"model": "opendde-v2"}
    W._ensure_local_artifacts(cfg)
    assert cfg["opendde_ckpt"] == str(ckpt)
    assert cfg["conformer_table"] == str(table)


# ---------------------------------------------------------------------------
# 2. Protenix-v2 / Protenix-v1 / Mol-1 isolation
# ---------------------------------------------------------------------------

def test_protenix_inputs_never_sets_template_all_gap_and_isolates_mol1_constraints(tmp_path, monkeypatch):
    """_protenix_inputs must keep template_all_gap=False and reject mol1 constraints on protenix-v2."""
    yaml_path = tmp_path / "target.yaml"
    yaml_path.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: MKTAYIAKQRQ\n")

    import tt_bio.main as M
    import tt_bio.protenix_data as pdata
    monkeypatch.setitem(sys.modules, "tt_bio.esmfold2", types.SimpleNamespace(report_progress=lambda *a, **k: None))
    captured = {}

    def fake_bcf(*args, **kwargs):
        captured["template_all_gap"] = kwargs.get("template_all_gap", False)
        return {"token_index": np.arange(11)}

    monkeypatch.setattr(pdata, "build_complex_features", fake_bcf)
    monkeypatch.setattr(W, "search_msas", lambda *a, **k: None)
    monkeypatch.setattr(W, "_paired_a3ms", lambda *a, **k: None)
    monkeypatch.setattr(M, "_read_mol1_constraints", lambda path: [])

    state = object.__new__(W._WorkerState)
    cfg = {
        "model": "protenix-v2",
        "msa_dir": str(tmp_path / "msa"),
        "template_structures": str(tmp_path / "tmpl"),
        "single_sequence": True,
    }
    (tmp_path / "msa").mkdir()
    (tmp_path / "tmpl").mkdir()
    state._protenix_inputs(yaml_path, cfg)
    assert captured["template_all_gap"] is False

    # Mol-1 constraints must raise on protenix-v2
    monkeypatch.setattr(M, "_read_mol1_constraints", lambda path: [{"type": "contact"}])
    with pytest.raises(RuntimeError, match="mol1"):
        state._protenix_inputs(yaml_path, cfg)


# ---------------------------------------------------------------------------
# 3. _ensure_local_artifacts wiring isolation across ALL served model families
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("model,expected_keys,forbidden_keys", [
    ("boltz2", {"conf_ckpt", "aff_ckpt", "mol_dir", "msa_dir"}, {"protenix_ckpt", "of3_ckpt", "opendde_ckpt", "rf3_ckpt"}),
    ("protenix-v2", {"protenix_ckpt", "mol_dir", "msa_dir"}, {"conf_ckpt", "aff_ckpt", "of3_ckpt", "opendde_ckpt"}),
    ("openfold3", {"of3_ckpt", "msa_dir"}, {"conf_ckpt", "aff_ckpt", "mol_dir", "protenix_ckpt", "opendde_ckpt"}),
    ("openbind", {"of3_ckpt", "msa_dir"}, {"conf_ckpt", "aff_ckpt", "mol_dir", "protenix_ckpt", "opendde_ckpt"}),
    ("esmfold2", {"msa_dir"}, {"conf_ckpt", "aff_ckpt", "mol_dir", "protenix_ckpt", "of3_ckpt", "opendde_ckpt"}),
    ("esmfold2-fast", {"msa_dir"}, {"conf_ckpt", "aff_ckpt", "mol_dir", "protenix_ckpt", "of3_ckpt", "opendde_ckpt"}),
    ("opendde", {"opendde_ckpt", "mol_dir"}, {"conf_ckpt", "aff_ckpt", "protenix_ckpt", "of3_ckpt"}),
    ("opendde-abag", {"opendde_ckpt", "mol_dir"}, {"conf_ckpt", "aff_ckpt", "protenix_ckpt", "of3_ckpt"}),
    ("cellgemma", set(), {"conf_ckpt", "aff_ckpt", "mol_dir", "msa_dir", "protenix_ckpt", "of3_ckpt", "opendde_ckpt"}),
])
def test_ensure_local_artifacts_isolates_model_wiring(tmp_path, monkeypatch, model, expected_keys, forbidden_keys):
    """Each model family resolves only its own artifacts and never leaks another model's keys."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    fetched = []

    def fake_fetch(key, **kw):
        fetched.append(key)
        p = tmp_path / f"{key}.bin"
        p.write_bytes(b"ok")
        return p

    monkeypatch.setattr(weights, "fetch", fake_fetch)
    monkeypatch.setattr(W, "_own_conformers", lambda cfg: None)

    cfg = {"model": model}
    W._ensure_local_artifacts(cfg)

    for k in expected_keys:
        assert k in cfg, f"{model} missing expected artifact key {k}"
    for k in forbidden_keys:
        assert k not in cfg, f"{model} leaked foreign artifact key {k}"

    # Verify per-model checkpoint key matches the model itself for shared families
    if model in ("openfold3", "openbind"):
        assert fetched == [model]
    elif model == "protenix-v2":
        assert fetched == ["protenix-v2", "mols"]
    elif model == "boltz2":
        assert fetched == ["boltz2-conf", "boltz2-aff", "mols"]
    elif model in ("esmfold2", "esmfold2-fast", "cellgemma"):
        assert fetched == []


def test_esmfold2_and_cellgemma_variant_identity_and_imports():
    """Variant names stay distinct and cellgemma model module imports time for heartbeats."""
    from tt_bio.main import canonical_model

    assert canonical_model("esmfold2") == "esmfold2"
    assert canonical_model("esmfold2-fast") == "esmfold2-fast"
    assert canonical_model("opendde") == "opendde"
    assert canonical_model("opendde-abag") == "opendde-abag"
    assert canonical_model("opendde-v2") == "opendde-v2"
    assert W._is_perturb_model("cellgemma") is True
    assert W._is_embed_model("cellgemma") is False
    assert W._is_perturb_model("boltz2") is False

    cgm_path = Path(W.__file__).resolve().parent / "cellgemma" / "model.py"
    tree = ast.parse(cgm_path.read_text())
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "time" in imported, "cellgemma/model.py must import time for step_cb heartbeats"


# ---------------------------------------------------------------------------
# 4. weights.status readability & non-empty checks
# ---------------------------------------------------------------------------

def test_weights_status_rejects_empty_or_unreadable_files(tmp_path, monkeypatch):
    """A 0-byte or unreadable (chmod 000) local weight file must never report 'present'."""
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    monkeypatch.delenv("TT_BIO_OPENDDE_V2", raising=False)
    monkeypatch.delenv("TT_BIO_OPENDDE_V2_CONFORMERS", raising=False)
    _stub_mols(tmp_path)

    ckpt = tmp_path / "opendde-v2" / "opendde_v2_rc_bf16.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    ckpt.write_bytes(b"")  # 0-byte file
    _valid_npz(ckpt.with_name("ccd_table.npz"))

    st = weights.status("opendde-v2", root=tmp_path)
    assert st.state == "corrupt"
    assert weights.model_ready("opendde-v2", root=tmp_path)[0] is False

    # Valid zip but unreadable permissions (skip if running as root)
    _valid_zip_ckpt(ckpt)
    assert weights.status("opendde-v2", root=tmp_path).state == "present"
    if os.geteuid() != 0:
        ckpt.chmod(0)
        try:
            st = weights.status("opendde-v2", root=tmp_path)
            assert st.state == "corrupt" and "not readable" in st.extra
            assert weights.model_ready("opendde-v2", root=tmp_path)[0] is False
        finally:
            ckpt.chmod(stat.S_IRUSR | stat.S_IWUSR)
