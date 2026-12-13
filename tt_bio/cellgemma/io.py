"""Cell-sentence preprocessing, perturbation prompt formatting, and cell-state I/O."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from tt_bio.cellgemma.config import MODEL_ID

PREAMBLE = (
    "Examine how the single-cell sample, captured in \x27Source:\x27, responds "
    "transcriptionally to the perturbation under the stated experimental "
    "conditions. You are given the dataset-wide average prediction in \x27Mean "
    "Global prediction:\x27 and you need to predict the residual from that mean "
    "to the true final expression."
)

TOP_K_GENES = 1000


def _resolve_repo_file(filename: str, model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        p = Path(model_dir) / filename
        if p.exists():
            return p
    from huggingface_hub import hf_hub_download
    from tt_bio.weights import hf_revision

    return Path(hf_hub_download(MODEL_ID, filename, revision=hf_revision(MODEL_ID)))


def load_hf_json(filename: str, model_dir: str | Path | None = None) -> Any:
    path = _resolve_repo_file(filename, model_dir)
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_kg_sentences(model_dir: str | Path | None = None) -> dict[str, str]:
    raw = load_hf_json("kg_sentences.json", model_dir)
    return {k.upper(): v.strip() for k, v in raw.items()}


def validate_smiles(smiles: str) -> str:
    """Validate basic SMILES syntax (non-empty, no whitespace, balanced brackets)."""
    s = smiles.strip()
    if not s:
        raise ValueError("Invalid SMILES: string is empty.")
    if any(ch.isspace() for ch in s):
        raise ValueError(
            f"Invalid SMILES {smiles!r}: SMILES strings cannot contain whitespace."
        )
    parens = 0
    brackets = 0
    for ch in s:
        if ch == "(":
            parens += 1
        elif ch == ")":
            parens -= 1
            if parens < 0:
                raise ValueError(f"Invalid SMILES {smiles!r}: unbalanced parentheses.")
        elif ch == "[":
            brackets += 1
        elif ch == "]":
            brackets -= 1
            if brackets < 0:
                raise ValueError(f"Invalid SMILES {smiles!r}: unbalanced square brackets.")
    if parens != 0:
        raise ValueError(f"Invalid SMILES {smiles!r}: unbalanced parentheses.")
    if brackets != 0:
        raise ValueError(f"Invalid SMILES {smiles!r}: unbalanced square brackets.")
    return s


def format_small_molecule(
    drug_name: str, smiles: str, concentration: str
) -> str:
    """Format a small-molecule perturbation matching upstream CellGemma prompt spec."""
    clean_smiles = validate_smiles(smiles)
    return (
        f"Drug name: {drug_name.strip()}\n"
        f"Drug SMILES: {clean_smiles}\n"
        f"Concentration: {concentration.strip()}"
    )


def format_gene_knockdown(
    genes: Sequence[str] | str,
    kg_sentences: Mapping[str, str] | None = None,
    model_dir: str | Path | None = None,
) -> str:
    """Format single or combinatorial CRISPR gene knockdown(s) with kg_sentences.json."""
    gene_list = [genes] if isinstance(genes, str) else list(genes)
    if not gene_list:
        raise ValueError("At least one gene symbol is required for gene knockdown")
    if kg_sentences is None:
        kg_sentences = load_kg_sentences(model_dir)
    entries: list[str] = []
    for g in gene_list:
        sym = g.strip().upper()
        sentence = kg_sentences.get(sym, sym).strip()
        entries.append(f"Gene knockdown: {sentence}")
    return "\n".join(entries)


def format_cytokine(
    cytokines: Sequence[str] | str,
    kg_sentences: Mapping[str, str] | None = None,
    model_dir: str | Path | None = None,
) -> str:
    """Format single or combinatorial cytokine perturbation(s) with kg_sentences.json."""
    cyt_list = [cytokines] if isinstance(cytokines, str) else list(cytokines)
    if not cyt_list:
        raise ValueError("At least one cytokine gene symbol is required")
    if kg_sentences is None:
        kg_sentences = load_kg_sentences(model_dir)
    entries: list[str] = []
    for c in cyt_list:
        sym = c.strip().upper()
        sentence = kg_sentences.get(sym)
        if sentence:
            entries.append(f"{sym}: {sentence.strip()}")
        else:
            entries.append(sym)
    return "\n".join(entries)


def format_clinical_treatment(treatment: str) -> str:
    """Format a clinical / patient tumor treatment perturbation."""
    text = treatment.strip()
    if not text:
        raise ValueError("Clinical treatment text must be non-empty")
    return text


def top_genes(v: np.ndarray, genes: Sequence[str], k: int = TOP_K_GENES) -> str:
    """Format the top-k expressed genes (> 0), highest first, as a space-separated sentence."""
    v_arr = np.asarray(v, dtype=np.float32)
    order = np.argsort(v_arr)[::-1]
    ranked = [genes[i].upper() for i in order if v_arr[i] > 0]
    return " ".join(ranked[:k])


def build_prompt(
    perturbation_text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    k: int = TOP_K_GENES,
) -> str:
    """Build the exact upstream CellGemma prompt (fixed section order, no reordering)."""
    return (
        f"{PREAMBLE}\n\n{perturbation_text}\n\n"
        f"Source: {top_genes(ctrl_expr, genes, k=k)}\n\n"
        f"Mean Global prediction: {top_genes(baseline, genes, k=k)}\n"
        "Target: "
    )


def wrap_gemma4_turn(prompt: str) -> str:
    """Wrap prompt in the Gemma 4 turn format (tokenize with add_special_tokens=False)."""
    return f"<bos><|turn>user\n{prompt}<turn|>\n<|turn>model\n"


def compute_baseline(
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    mean_deltas: Mapping[str, float] | None = None,
) -> np.ndarray:
    """Compute mean-shift baseline max(0, ctrl_expr + mean_delta_global)."""
    ctrl = np.asarray(ctrl_expr, dtype=np.float32)
    if mean_deltas is None:
        return np.maximum(0.0, ctrl)
    norm_means = {k.upper(): float(v) for k, v in mean_deltas.items()}
    mean_vec = np.array([norm_means.get(g.upper(), 0.0) for g in genes], dtype=np.float32)
    return np.maximum(0.0, ctrl + mean_vec)


def load_control_cell(
    dataset: str,
    cell_idx: int = 0,
    mean_deltas: Mapping[str, float] | None = None,
    controls_all: Mapping[str, Any] | None = None,
    model_dir: str | Path | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load a bundled control cell from controls_sample.json."""
    if controls_all is None:
        controls_all = load_hf_json("controls_sample.json", model_dir)
    if dataset not in controls_all:
        raise ValueError(
            f"Unknown control dataset {dataset!r}. Available: {', '.join(sorted(controls_all))}"
        )
    controls = controls_all[dataset]
    genes = [g.upper() for g in controls["genes"]]
    cells = controls["cells"]
    if cell_idx < 0 or cell_idx >= len(cells):
        raise ValueError(
            f"cell_idx {cell_idx} out of range for dataset {dataset!r} "
            f"(has {len(cells)} cells, valid 0..{len(cells) - 1})."
        )
    cell = cells[cell_idx]
    ctrl_expr = np.array(cell["expression"], dtype=np.float32)
    baseline = compute_baseline(genes, ctrl_expr, mean_deltas)
    return genes, ctrl_expr, baseline


def load_cell_from_json(
    path: str | Path,
    cell_idx: int = 0,
    mean_deltas: Mapping[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load cell expression from JSON ({genes, expression} or {genes, cells: [{expression}]} or {GENE: val})."""
    with open(path, encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict) and "genes" in data and "expression" in data:
        genes = [g.upper() for g in data["genes"]]
        ctrl_expr = np.asarray(data["expression"], dtype=np.float32)
    elif isinstance(data, dict) and "genes" in data and "cells" in data:
        genes = [g.upper() for g in data["genes"]]
        cells = data["cells"]
        if cell_idx < 0 or cell_idx >= len(cells):
            raise ValueError(
                f"cell_idx {cell_idx} out of range for {path} "
                f"(has {len(cells)} cells, valid 0..{len(cells) - 1})."
            )
        ctrl_expr = np.asarray(cells[cell_idx]["expression"], dtype=np.float32)
    elif isinstance(data, dict):
        genes = [k.upper() for k in data.keys()]
        ctrl_expr = np.asarray([float(v) for v in data.values()], dtype=np.float32)
    else:
        raise ValueError(f"Unsupported JSON cell format in {path}")
    return genes, ctrl_expr, compute_baseline(genes, ctrl_expr, mean_deltas)


def load_cell_from_csv(
    path: str | Path,
    cell_idx: int = 0,
    mean_deltas: Mapping[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load cell expression from CSV (two-column gene,expression or wide header=genes, rows=cells)."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    if not rows:
        raise ValueError(f"Empty CSV file: {path}")
    header = [c.strip() for c in rows[0]]
    if len(header) == 2 and header[0].lower() in ("gene", "genes", "symbol", "feature"):
        genes = [r[0].strip().upper() for r in rows[1:] if r]
        ctrl_expr = np.asarray([float(r[1]) for r in rows[1:] if r], dtype=np.float32)
    else:
        # Wide matrix: header is gene names (optional leading cell_id column if non-numeric)
        n_cells = len(rows) - 1
        if cell_idx < 0 or cell_idx >= n_cells:
            raise ValueError(
                f"cell_idx {cell_idx} out of range for {path} "
                f"(has {n_cells} cells, valid 0..{max(0, n_cells - 1)})."
            )
        data_row = rows[1 + cell_idx]
        start_col = 0
        try:
            float(data_row[0])
        except ValueError:
            start_col = 1
        genes = [g.upper() for g in header[start_col:]]
        ctrl_expr = np.asarray([float(x) for x in data_row[start_col:]], dtype=np.float32)
    return genes, ctrl_expr, compute_baseline(genes, ctrl_expr, mean_deltas)


def load_cell_from_h5ad(
    path: str | Path,
    cell_idx: int = 0,
    mean_deltas: Mapping[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load a cell from AnnData .h5ad using `anndata` if installed, else pure `h5py` fallback."""
    try:
        import anndata  # type: ignore

        adata = anndata.read_h5ad(str(path))
        genes = [str(g).upper() for g in adata.var_names]
        row = adata.X[cell_idx]
        if hasattr(row, "toarray"):
            row = row.toarray()
        ctrl_expr = np.asarray(row, dtype=np.float32).reshape(-1)
        return genes, ctrl_expr, compute_baseline(genes, ctrl_expr, mean_deltas)
    except ImportError:
        pass

    import h5py  # type: ignore

    with h5py.File(str(path), "r") as f:
        var = f["var"]
        if "_index" in var:
            raw_genes = var["_index"][:]
        else:
            idx_key = var.attrs.get("_index", list(var.keys())[0])
            raw_genes = var[idx_key][:]
        genes = [
            (g.decode("utf-8") if isinstance(g, (bytes, bytearray)) else str(g)).upper()
            for g in raw_genes
        ]
        x_obj = f["X"]
        if isinstance(x_obj, h5py.Dataset):
            ctrl_expr = np.asarray(x_obj[cell_idx], dtype=np.float32).reshape(-1)
        else:
            # CSR/CSC sparse group
            encoding = x_obj.attrs.get("encoding-type", "csr_matrix")
            data = x_obj["data"][:]
            indices = x_obj["indices"][:]
            indptr = x_obj["indptr"][:]
            n_vars = len(genes)
            ctrl_expr = np.zeros(n_vars, dtype=np.float32)
            if "csr" in str(encoding):
                start, end = int(indptr[cell_idx]), int(indptr[cell_idx + 1])
                ctrl_expr[indices[start:end]] = data[start:end]
            else:
                raise ValueError(f"Unsupported sparse h5ad encoding {encoding!r} without anndata")
    return genes, ctrl_expr, compute_baseline(genes, ctrl_expr, mean_deltas)


def load_cell_state(
    path: str | Path,
    cell_idx: int = 0,
    mean_deltas: Mapping[str, float] | None = None,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Dispatch cell-state loading by file extension (.json, .csv, .h5ad)."""
    p = Path(path)
    ext = p.suffix.lower()
    if ext == ".json":
        return load_cell_from_json(p, cell_idx=cell_idx, mean_deltas=mean_deltas)
    if ext == ".csv":
        return load_cell_from_csv(p, cell_idx=cell_idx, mean_deltas=mean_deltas)
    if ext == ".h5ad":
        return load_cell_from_h5ad(p, cell_idx=cell_idx, mean_deltas=mean_deltas)
    raise ValueError(f"Unsupported cell-state file format: {p.suffix!r} (expected .json, .csv, or .h5ad)")
