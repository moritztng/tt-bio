"""Tests for all 13 pretrained CellGemma ExpressionDecoders on host fp32."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from tt_bio.cellgemma.config import DECODER_NAMES
from tt_bio.cellgemma.decoders import ExpressionDecoder, load_decoder, reconstruct


def test_all_13_expression_decoders_parity():
    assert len(DECODER_NAMES) == 13
    for name in DECODER_NAMES:
        decoder, mean_deltas = load_decoder(name)
        assert isinstance(decoder, ExpressionDecoder)
        assert len(mean_deltas) > 0
        genes = list(mean_deltas.keys())[:10]
        ctrl = np.ones(len(genes), dtype=np.float32) * 1.5
        baseline = np.maximum(0.0, ctrl + np.array([mean_deltas[g] for g in genes], dtype=np.float32))
        text = f"+{genes[0]} +{genes[1]} -{genes[2]}"
        pred_expr, pred_lfc = reconstruct(text, genes, ctrl, baseline, decoder)
        assert pred_expr.shape == (len(genes),)
        assert pred_lfc.shape == (len(genes),)
        assert np.all(np.isfinite(pred_expr))
        assert np.all(pred_expr >= 0.0)
        assert np.allclose(pred_lfc, pred_expr - ctrl, atol=1e-6)
