"""UX and validation tests for `tt-bio perturb` (CellGemma)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest
from click.testing import CliRunner

from tt_bio.cellgemma.io import (
    load_cell_from_csv,
    load_cell_from_json,
    load_control_cell,
    validate_smiles,
)
from tt_bio.cellgemma.runner import (
    load_batch_manifest,
    resolve_model_dir,
    write_perturb_outputs,
)


def _import_cli():
    try:
        from tt_bio.main import cli

        return cli
    except ImportError as exc:
        pytest.skip(f"tt_bio.main optional dependency unavailable in this venv: {exc}")


def test_perturb_help_renders():
    cli = _import_cli()
    runner = CliRunner()
    res = runner.invoke(cli, ["perturb", "--help"])
    assert res.exit_code == 0
    assert "CellGemma" in res.output
    assert "perturb_summary.csv" in res.output


def test_perturb_cli_validates_before_download(monkeypatch):
    cli = _import_cli()
    def _boom(*args, **kwargs):
        raise AssertionError("resolve_model_dir should not be called on invalid CLI args")

    monkeypatch.setattr("tt_bio.cellgemma.runner.resolve_model_dir", _boom)
    runner = CliRunner()

    # Missing perturbation
    res = runner.invoke(cli, ["perturb"])
    assert res.exit_code != 0
    assert "Specify a perturbation" in res.output

    # Partial small-molecule flags (missing --smiles)
    res = runner.invoke(
        cli, ["perturb", "--drug-name", "trametinib", "--concentration", "0.5 uM"]
    )
    assert res.exit_code != 0
    assert "--smiles" in res.output

    # Invalid SMILES
    res = runner.invoke(
        cli,
        ["perturb", "--drug-name", "bad", "--smiles", "CC(O", "--concentration", "1 uM"],
    )
    assert res.exit_code != 0
    assert "unbalanced parentheses" in res.output

    # Invalid decoder name
    res = runner.invoke(
        cli, ["perturb", "--treatment", "chemo", "--decoder", "not_a_decoder"]
    )
    assert res.exit_code != 0
    assert "unknown decoder" in res.output

    # Negative temperature
    res = runner.invoke(
        cli, ["perturb", "--treatment", "chemo", "--temperature", "-0.5"]
    )
    assert res.exit_code != 0
    assert "--temperature" in res.output


def test_validate_smiles():
    assert validate_smiles("  CCO  ") == "CCO"
    assert validate_smiles("Cc1[nH]c2ccccc2c1") == "Cc1[nH]c2ccccc2c1"
    with pytest.raises(ValueError, match="empty"):
        validate_smiles("   ")
    with pytest.raises(ValueError, match="whitespace"):
        validate_smiles("CC O")
    with pytest.raises(ValueError, match="parentheses"):
        validate_smiles("CC(O")
    with pytest.raises(ValueError, match="square brackets"):
        validate_smiles("C[nH")


def test_cell_idx_bounds_errors(tmp_path: Path):
    controls = {"tahoe": {"genes": ["MYC", "TP53"], "cells": [{"expression": [1.0, 2.0]}]}}
    with pytest.raises(ValueError, match="out of range.*valid 0\\.\\.0"):
        load_control_cell("tahoe", cell_idx=5, controls_all=controls)

    jpath = tmp_path / "cells.json"
    jpath.write_text(json.dumps({"genes": ["MYC"], "cells": [{"expression": [1.0]}]}))
    with pytest.raises(ValueError, match="out of range"):
        load_cell_from_json(jpath, cell_idx=2)

    cpath = tmp_path / "cells.csv"
    cpath.write_text("cell_id,MYC,TP53\nc0,1.0,2.0\n")
    with pytest.raises(ValueError, match="out of range"):
        load_cell_from_csv(cpath, cell_idx=3)


def test_batch_manifest_validation_errors(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("id,drug_name,smiles,concentration\n")
    with pytest.raises(ValueError, match="no perturbation rows"):
        load_batch_manifest(empty_csv)

    bad_row = tmp_path / "bad.csv"
    bad_row.write_text("id,drug_name,smiles,concentration\np0,trametinib,,0.5 uM\n")
    with pytest.raises(ValueError, match="Row 0 in bad.csv"):
        load_batch_manifest(bad_row)

    bad_dec = tmp_path / "bad_dec.json"
    bad_dec.write_text(json.dumps([{"id": "p0", "treatment": "chemo", "decoder": "nope"}]))
    with pytest.raises(ValueError, match="Row 0 in bad_dec.json.*unknown decoder"):
        load_batch_manifest(bad_dec)


def test_resolve_model_dir_missing_config(tmp_path: Path):
    with pytest.raises(FileNotFoundError, match="missing config.json"):
        resolve_model_dir(tmp_path)


def test_write_perturb_outputs_json_and_csv(tmp_path: Path):
    results = [
        {
            "id": "pert_0000",
            "perturbation_text": "Drug name: trametinib\nDrug SMILES: CCO\nConcentration: 0.5 uM",
            "raw_text": "+FOS +JUN -MYC",
            "upregulated": ["FOS", "JUN"],
            "downregulated": ["MYC"],
            "decoder": "tahoe",
        }
    ]
    json_path, csv_path = write_perturb_outputs(results, tmp_path)
    assert json_path.is_file()
    assert csv_path.is_file()
    loaded = json.loads(json_path.read_text())
    assert loaded[0]["id"] == "pert_0000"
    with open(csv_path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1
    assert rows[0]["id"] == "pert_0000"
    assert rows[0]["n_upregulated"] == "2"
    assert rows[0]["n_downregulated"] == "1"
    assert rows[0]["top_upregulated"] == "FOS JUN"
    assert rows[0]["top_downregulated"] == "MYC"
