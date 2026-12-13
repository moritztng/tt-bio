"""Tests for CellGemma cell-sentence preprocessing, prompt templates, and input formats."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from tt_bio.cellgemma.io import (
    PREAMBLE,
    build_prompt,
    format_clinical_treatment,
    format_cytokine,
    format_gene_knockdown,
    format_small_molecule,
    load_cell_state,
    top_genes,
    wrap_gemma4_turn,
)


def test_small_molecule_prompt_matches_upstream():
    text = format_small_molecule(
        "Panobinostat",
        "Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1",
        "0.5 uM",
    )
    assert text == (
        "Drug name: Panobinostat\n"
        "Drug SMILES: Cc1[nH]c2ccccc2c1CCNCc1ccc(/C=C/C(=O)NO)cc1\n"
        "Concentration: 0.5 uM"
    )
    prompt = build_prompt(text, ["TP53", "MYC"], np.array([2.0, 1.0]), np.array([1.5, 2.5]))
    assert prompt.startswith(PREAMBLE)
    assert "\n\nDrug name: Panobinostat\n" in prompt
    assert "\n\nSource: TP53 MYC\n\nMean Global prediction: MYC TP53\nTarget: " in prompt
    wrapped = wrap_gemma4_turn(prompt)
    assert wrapped.startswith("<bos><|turn>user\n")
    assert wrapped.endswith("<turn|>\n<|turn>model\n")


def test_single_crispr_prompt_matches_upstream():
    kg = {"MYC": "MYC is a proto-oncogene transcription factor."}
    text = format_gene_knockdown("myc", kg_sentences=kg)
    assert text == "Gene knockdown: MYC is a proto-oncogene transcription factor."


def test_combinatorial_crispr_prompt_matches_upstream():
    kg = {
        "MYC": "MYC is a transcription factor.",
        "TP53": "TP53 is a tumor suppressor.",
    }
    text = format_gene_knockdown(["MYC", "TP53"], kg_sentences=kg)
    assert text == (
        "Gene knockdown: MYC is a transcription factor.\n"
        "Gene knockdown: TP53 is a tumor suppressor."
    )


def test_cytokine_prompt_matches_upstream():
    kg = {"IFNG": "IFNG encodes interferon gamma."}
    text = format_cytokine(["IFNG"], kg_sentences=kg)
    assert text == "IFNG: IFNG encodes interferon gamma."


def test_clinical_treatment_prompt_matches_upstream():
    text = format_clinical_treatment("Pembrolizumab + Chemotherapy")
    assert text == "Pembrolizumab + Chemotherapy"


def test_cell_sentence_top1000_encoding():
    genes = [f"GENE{i}" for i in range(1500)]
    expr = np.zeros(1500, dtype=np.float32)
    expr[:1200] = np.arange(1, 1201, dtype=np.float32)
    sent = top_genes(expr, genes, k=1000).split()
    assert len(sent) == 1000
    assert sent[0] == "GENE1199"
    assert sent[-1] == "GENE200"
    assert "GENE1200" not in sent  # zero expression excluded


def test_input_formats_json_csv_h5ad(tmp_path: Path):
    # JSON
    jpath = tmp_path / "cell.json"
    jpath.write_text(json.dumps({"genes": ["myc", "tp53"], "expression": [1.5, 3.0]}))
    g, e, b = load_cell_state(jpath)
    assert g == ["MYC", "TP53"]
    assert np.allclose(e, [1.5, 3.0])
    assert np.allclose(b, [1.5, 3.0])

    # CSV (two-column)
    cpath = tmp_path / "cell.csv"
    cpath.write_text("gene,expression\nMYC,2.0\nTP53,4.0\n")
    g, e, _ = load_cell_state(cpath)
    assert g == ["MYC", "TP53"]
    assert np.allclose(e, [2.0, 4.0])

    # AnnData .h5ad (pure h5py fallback or anndata)
    h5py = pytest.importorskip("h5py")
    hpath = tmp_path / "cell.h5ad"
    with h5py.File(hpath, "w") as f:
        f.create_dataset("X", data=np.array([[1.0, 2.5]], dtype=np.float32))
        var = f.create_group("var")
        var.create_dataset("_index", data=np.array([b"MYC", b"TP53"]))
    g, e, _ = load_cell_state(hpath, cell_idx=0)
    assert g == ["MYC", "TP53"]
    assert np.allclose(e, [1.0, 2.5])
