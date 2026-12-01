"""CellGemma (google/cellgemma-e4b) virtual-cell perturbation engine for tt-bio."""

from tt_bio.cellgemma.config import DECODER_NAMES, MODEL_ID, PAD_MULTIPLE, CellGemmaConfig
from tt_bio.cellgemma.decoders import ExpressionDecoder, load_decoder, parse_genes, reconstruct
from tt_bio.cellgemma.io import (
    PREAMBLE,
    build_prompt,
    format_clinical_treatment,
    format_cytokine,
    format_gene_knockdown,
    format_small_molecule,
    load_cell_state,
    load_control_cell,
    load_kg_sentences,
    top_genes,
    wrap_gemma4_turn,
)

__all__ = [
    "CellGemmaConfig",
    "DECODER_NAMES",
    "ExpressionDecoder",
    "MODEL_ID",
    "PAD_MULTIPLE",
    "PREAMBLE",
    "build_prompt",
    "format_clinical_treatment",
    "format_cytokine",
    "format_gene_knockdown",
    "format_small_molecule",
    "load_cell_state",
    "load_control_cell",
    "load_decoder",
    "load_kg_sentences",
    "parse_genes",
    "reconstruct",
    "top_genes",
    "wrap_gemma4_turn",
]
