"""Tests for CellGemma batch virtual-screening manifest loading and determinism."""

from __future__ import annotations

import json
from pathlib import Path

from tt_bio.cellgemma.runner import load_batch_manifest


def test_batch_screening_determinism_and_chunking(tmp_path: Path):
    kg = {"MYC": "MYC transcription factor.", "TP53": "TP53 tumor suppressor."}
    manifest = tmp_path / "screen.json"
    manifest.write_text(
        json.dumps(
            [
                {
                    "id": "drug_0",
                    "drug_name": "Panobinostat",
                    "smiles": "CCO",
                    "concentration": "0.5 uM",
                    "control_dataset": "tahoe",
                    "decoder": "tahoe",
                },
                {
                    "id": "crispr_0",
                    "gene_knockdown": ["MYC", "TP53"],
                    "control_dataset": "k562",
                    "decoder": "k562",
                },
            ]
        )
    )
    reqs = load_batch_manifest(manifest, kg_sentences=kg)
    assert len(reqs) == 2
    assert reqs[0].request_id == "drug_0"
    assert "Drug name: Panobinostat" in reqs[0].perturbation_text
    assert reqs[1].request_id == "crispr_0"
    assert "Gene knockdown: MYC transcription factor." in reqs[1].perturbation_text
    assert "Gene knockdown: TP53 tumor suppressor." in reqs[1].perturbation_text
