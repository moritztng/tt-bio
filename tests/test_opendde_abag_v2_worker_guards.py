"""Regression guards for OpenDDE v1/AbAg template_all_gap and OpenDDE v2 weight discovery."""
from __future__ import annotations

import inspect
import pytest

from tt_bio import worker as W


def test_opendde_v1_and_abag_keep_protenix_dummy_templates():
    """opendde and opendde-abag were trained with Protenix's dummy templates (template_all_gap=False);
    only opendde-v2 uses all-gap empty template slots (template_all_gap=True). The features are built
    by `opendde_host_inputs` (called by `_opendde_inputs`, in line or in the host prefetch child)."""
    src = inspect.getsource(W.opendde_host_inputs)
    assert 'template_all_gap=(model == "opendde-v2")' in src
    assert "template_all_gap=True" not in src


def test_opendde_v2_auto_discovers_staged_cache_weights(tmp_path, monkeypatch):
    """_ensure_local_artifacts finds opendde-v2 weights under $TT_BIO_CACHE/opendde-v2/ without env var."""
    monkeypatch.delenv("TT_BIO_OPENDDE_V2", raising=False)
    monkeypatch.delenv("TT_BIO_OPENDDE_V2_CONFORMERS", raising=False)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    wdir = tmp_path / "opendde-v2"
    wdir.mkdir()
    ckpt = wdir / "opendde_v2_rc_bf16.pt"
    table = wdir / "ccd_table.npz"
    ckpt.write_bytes(b"stub")
    table.write_bytes(b"stub")
    monkeypatch.setattr("tt_bio.weights.fetch", lambda key, **kw: tmp_path / "mols")

    cfg = {"model": "opendde-v2"}
    W._ensure_local_artifacts(cfg)
    assert cfg["opendde_ckpt"] == str(ckpt)
    assert cfg["conformer_table"] == str(table)


def test_opendde_v2_missing_weights_raises_file_not_found(tmp_path, monkeypatch):
    """Missing opendde-v2 weights raise FileNotFoundError so chipworker marks the model unavailable
    immediately instead of retrying 3 times on RuntimeError."""
    monkeypatch.delenv("TT_BIO_OPENDDE_V2", raising=False)
    monkeypatch.delenv("TT_BIO_OPENDDE_V2_CONFORMERS", raising=False)
    monkeypatch.setenv("BOLTZ_CACHE", str(tmp_path))
    monkeypatch.setenv("TT_BIO_CACHE", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="opendde-v2"):
        W._ensure_local_artifacts({"model": "opendde-v2"})
