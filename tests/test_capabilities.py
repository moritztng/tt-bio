"""Tests for tt_bio.capabilities registration and NOTICE attribution."""

from __future__ import annotations

from pathlib import Path

from tt_bio.capabilities import CAPABILITY, CHAINS_ELSEWHERE, COMMAND, FEATURES, how
from tt_bio.main import PERTURB_MODELS


def test_cellgemma_registered_and_notice_present():
    """CellGemma is registered in capabilities.py, PERTURB_MODELS, and NOTICE (Apache 2.0)."""
    assert "cellgemma" in PERTURB_MODELS
    assert "cellgemma" in CAPABILITY
    assert set(CAPABILITY["cellgemma"]) == set(FEATURES)
    assert "cellgemma" in CHAINS_ELSEWHERE
    assert COMMAND.get("cellgemma") == "tt-bio perturb --model cellgemma"
    assert how("cellgemma") == "tt-bio perturb --model cellgemma"

    notice_path = Path(__file__).resolve().parents[1] / "NOTICE"
    notice = notice_path.read_text(encoding="utf-8")
    assert "CellGemma" in notice
    assert "google/cellgemma-e4b" in notice
    assert "Apache" in notice
