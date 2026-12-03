"""High-level perturbation runner for CellGemma (single and batch virtual screening)."""

from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from tt_bio.cellgemma.config import DECODER_NAMES, MODEL_ID
from tt_bio.cellgemma.decoders import ExpressionDecoder, load_decoder, parse_genes, reconstruct
from tt_bio.cellgemma.io import (
    build_prompt,
    format_clinical_treatment,
    format_cytokine,
    format_gene_knockdown,
    format_small_molecule,
    load_cell_state,
    load_control_cell,
    load_kg_sentences,
    wrap_gemma4_turn,
)


@dataclass
class PerturbRequest:
    """A single virtual-cell perturbation request."""

    perturbation_text: str
    control_dataset: str | None = None
    cell_idx: int = 0
    cell_input: str | None = None
    decoder: str | None = None
    request_id: str | None = None


def resolve_model_dir(model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        p = Path(model_dir)
        if not p.is_dir():
            raise FileNotFoundError(
                f"Model directory not found: {p}. Pass a valid --model-dir containing "
                f"google/cellgemma-e4b weights, or omit --model-dir to download from Hugging Face."
            )
        if not (p / "config.json").is_file():
            raise FileNotFoundError(
                f"Model directory {p} is missing config.json. Pass a complete "
                f"google/cellgemma-e4b checkpoint directory or omit --model-dir to download."
            )
        return p
    from huggingface_hub import snapshot_download
    from tt_bio.weights import hf_revision

    return Path(snapshot_download(MODEL_ID, revision=hf_revision(MODEL_ID)))


def build_perturbation_text(
    *,
    drug_name: str | None = None,
    smiles: str | None = None,
    concentration: str | None = None,
    gene_knockdown: Sequence[str] | None = None,
    cytokine: Sequence[str] | None = None,
    treatment: str | None = None,
    perturbation_text: str | None = None,
    kg_sentences: dict[str, str] | None = None,
    model_dir: Path | None = None,
) -> str:
    """Assemble perturbation text for any of the 4 upstream intervention types (or combinatorial)."""
    if perturbation_text:
        return perturbation_text.strip()
    parts: list[str] = []
    if drug_name or smiles or concentration:
        if not (drug_name and smiles and concentration):
            raise ValueError(
                "Small-molecule perturbations require --drug-name, --smiles, and --concentration"
            )
        parts.append(format_small_molecule(drug_name, smiles, concentration))
    if gene_knockdown:
        parts.append(
            format_gene_knockdown(gene_knockdown, kg_sentences=kg_sentences, model_dir=model_dir)
        )
    if cytokine:
        parts.append(
            format_cytokine(cytokine, kg_sentences=kg_sentences, model_dir=model_dir)
        )
    if treatment:
        parts.append(format_clinical_treatment(treatment))
    if not parts:
        raise ValueError(
            "Specify a perturbation via --drug-name/--smiles/--concentration, "
            "--gene-knockdown, --cytokine, --treatment, or --batch"
        )
    return "\n".join(parts)


def load_batch_manifest(
    path: str | Path,
    default_control_dataset: str | None = None,
    default_decoder: str | None = None,
    kg_sentences: dict[str, str] | None = None,
    model_dir: Path | None = None,
) -> list[PerturbRequest]:
    """Load a batch virtual-screening manifest from JSON or CSV."""
    p = Path(path)
    if p.suffix.lower() == ".json":
        with open(p, encoding="utf-8") as f:
            raw = json.load(f)
        rows = raw if isinstance(raw, list) else raw.get("perturbations", [])
    elif p.suffix.lower() == ".csv":
        with open(p, encoding="utf-8", newline="") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"Unsupported batch manifest format: {p.suffix!r} (expected .json or .csv)")

    if not rows:
        raise ValueError(f"Batch manifest {p} contains no perturbation rows.")

    requests: list[PerturbRequest] = []
    for idx, row in enumerate(rows):
        gk = row.get("gene_knockdown")
        if isinstance(gk, str) and gk.strip():
            gk = [g.strip() for g in gk.replace(",", " ").split() if g.strip()]
        cyt = row.get("cytokine")
        if isinstance(cyt, str) and cyt.strip():
            cyt = [c.strip() for c in cyt.replace(",", " ").split() if c.strip()]
        try:
            ptext = build_perturbation_text(
                drug_name=row.get("drug_name") or None,
                smiles=row.get("smiles") or None,
                concentration=row.get("concentration") or None,
                gene_knockdown=gk or None,
                cytokine=cyt or None,
                treatment=row.get("treatment") or None,
                perturbation_text=row.get("perturbation_text") or None,
                kg_sentences=kg_sentences,
                model_dir=model_dir,
            )
        except ValueError as exc:
            raise ValueError(f"Row {idx} in {p.name}: {exc}") from exc
        dec = row.get("decoder", default_decoder)
        if dec == "":
            dec = default_decoder
        if dec is not None and str(dec).lower().strip() not in DECODER_NAMES:
            raise ValueError(
                f"Row {idx} in {p.name}: unknown decoder {dec!r}. "
                f"Valid decoders: {', '.join(DECODER_NAMES)}"
            )
        requests.append(
            PerturbRequest(
                perturbation_text=ptext,
                control_dataset=row.get("control_dataset") or default_control_dataset,
                cell_idx=int(row.get("cell_idx", 0) or 0),
                cell_input=row.get("cell_input") or None,
                decoder=dec,
                request_id=str(row.get("id", f"pert_{idx:04d}")),
            )
        )
    return requests


def write_perturb_outputs(results: Sequence[dict[str, Any]], output_dir: str | Path) -> tuple[Path, Path]:
    """Write perturb_results.json and perturb_summary.csv to output_dir."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    json_path = out_path / "perturb_results.json"
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(list(results), f, indent=2)

    csv_path = out_path / "perturb_summary.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "id",
                "decoder",
                "n_upregulated",
                "n_downregulated",
                "top_upregulated",
                "top_downregulated",
                "perturbation_text",
            ]
        )
        for r in results:
            up = r.get("upregulated") or []
            down = r.get("downregulated") or []
            writer.writerow(
                [
                    r.get("id", ""),
                    r.get("decoder") or "",
                    len(up),
                    len(down),
                    " ".join(up[:10]),
                    " ".join(down[:10]),
                    str(r.get("perturbation_text", "")).replace("\n", " | "),
                ]
            )
    return json_path, csv_path


def run_perturb_batch(
    requests: Sequence[PerturbRequest],
    *,
    model_dir: str | Path | None = None,
    backend: str = "ttnn",
    device: Any = None,
    engine: Any = None,
    tokenizer: Any = None,
    temperature: float = 0.7,
    max_new_tokens: int = 8192,
    seed: int | None = None,
    batch_size: int = 1,
    output_dir: str | Path | None = None,
    use_decoder: bool = True,
    progress_cb: Callable[[int, int, dict[str, Any]], None] | None = None,
    step_cb: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Run one or more CellGemma perturbation predictions with OOM-safe chunking."""
    if not requests:
        raise ValueError("No perturbation requests provided.")
    if temperature < 0:
        raise ValueError(f"temperature must be >= 0, got {temperature}")
    if max_new_tokens <= 0:
        raise ValueError(f"max_new_tokens must be > 0, got {max_new_tokens}")
    if batch_size <= 0:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if use_decoder:
        for req in requests:
            if req.decoder is not None and req.decoder.lower().strip() not in DECODER_NAMES:
                raise ValueError(
                    f"Unknown CellGemma decoder {req.decoder!r}. "
                    f"Valid decoders: {', '.join(DECODER_NAMES)}"
                )

    resolved_dir = resolve_model_dir(model_dir)
    if tokenizer is None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(resolved_dir))
    eot_id = tokenizer.convert_tokens_to_ids("<turn|>")
    eos_ids = (int(tokenizer.eos_token_id), int(eot_id))

    # Load engine once (unless caller passed a resident worker engine)
    owns_device = False
    if engine is None:
        if backend == "ttnn":
            from tt_bio.main import ensure_p300_mesh_descriptor
            from tt_bio.cellgemma.model import CellGemmaTTNN

            ensure_p300_mesh_descriptor()
            import ttnn

            if device is None:
                device = ttnn.open_device(device_id=0, trace_region_size=64 * 1024 * 1024)
                owns_device = True
            engine = CellGemmaTTNN.from_checkpoint_dir(resolved_dir, device)
        elif backend == "torch":
            from tt_bio.cellgemma.reference import CellGemmaReference

            engine = CellGemmaReference.from_checkpoint_dir(resolved_dir, dtype=torch.float32)
        else:
            raise ValueError(f"Unknown backend {backend!r} (expected ttnn or torch)")

    decoder_cache: dict[str, tuple[ExpressionDecoder, dict[str, float]]] = {}
    results: list[dict[str, Any]] = []

    def _get_decoder(name: str) -> tuple[ExpressionDecoder, dict[str, float]]:
        if name not in decoder_cache:
            decoder_cache[name] = load_decoder(name, model_dir=resolved_dir)
        return decoder_cache[name]

    try:
        # OOM-safe chunking over requests
        cur_bs = max(1, int(batch_size))
        idx = 0
        while idx < len(requests):
            chunk = requests[idx : idx + cur_bs]
            try:
                for offset, req in enumerate(chunk):
                    req_seed = None if seed is None else int(seed) + idx + offset
                    dec_name = req.decoder if use_decoder else None
                    dec_obj: ExpressionDecoder | None = None
                    mean_deltas: dict[str, float] | None = None
                    if dec_name is not None:
                        dec_obj, mean_deltas = _get_decoder(dec_name)

                    if req.cell_input:
                        genes, ctrl_expr, baseline = load_cell_state(
                            req.cell_input, cell_idx=req.cell_idx, mean_deltas=mean_deltas
                        )
                    else:
                        ds = req.control_dataset or dec_name or "tahoe"
                        genes, ctrl_expr, baseline = load_control_cell(
                            ds, cell_idx=req.cell_idx, mean_deltas=mean_deltas, model_dir=resolved_dir
                        )

                    prompt = build_prompt(req.perturbation_text, genes, ctrl_expr, baseline)
                    wrapped = wrap_gemma4_turn(prompt)
                    input_ids = tokenizer(
                        wrapped, return_tensors="pt", add_special_tokens=False
                    )["input_ids"]

                    if backend == "ttnn":
                        out_ids = engine.generate(
                            input_ids,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            eos_token_ids=eos_ids,
                            seed=req_seed,
                            step_cb=step_cb,
                        )
                    else:
                        out_ids = _generate_torch(
                            engine,
                            input_ids,
                            max_new_tokens=max_new_tokens,
                            temperature=temperature,
                            eos_token_ids=eos_ids,
                            seed=req_seed,
                            step_cb=step_cb,
                        )

                    gen_ids = out_ids[0, input_ids.shape[1] :]
                    text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
                    gene_to_idx = {g: i for i, g in enumerate(genes)}
                    up, down = parse_genes(text, gene_to_idx)

                    rec: dict[str, Any] = {
                        "id": req.request_id or f"pert_{idx + offset:04d}",
                        "perturbation_text": req.perturbation_text,
                        "raw_text": text,
                        "upregulated": up,
                        "downregulated": down,
                        "decoder": dec_name,
                    }
                    if dec_obj is not None:
                        pred_expr, pred_lfc = reconstruct(
                            text, genes, ctrl_expr, baseline, dec_obj
                        )
                        rec["predicted_expr"] = pred_expr.tolist()
                        rec["predicted_lfc"] = pred_lfc.tolist()
                        rec["genes"] = genes
                    results.append(rec)
                    if progress_cb is not None:
                        progress_cb(len(results), len(requests), rec)
                idx += len(chunk)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    if cur_bs > 1:
                        cur_bs = max(1, cur_bs // 2)
                        continue
                    raise RuntimeError(
                        f"{exc} — Out of memory even at batch_size=1. "
                        "Try lowering --max-new-tokens or freeing device memory."
                    ) from exc
                raise
    finally:
        if owns_device and device is not None:
            import ttnn

            ttnn.close_device(device)

    if output_dir is not None:
        write_perturb_outputs(results, output_dir)

    return results


@torch.no_grad()
def _generate_torch(
    ref_model: Any,
    input_ids: torch.Tensor,
    max_new_tokens: int = 8192,
    temperature: float = 0.7,
    eos_token_ids: tuple[int, ...] = (1,),
    seed: int | None = None,
    step_cb: Callable[[int, int], None] | None = None,
) -> torch.Tensor:
    gen = torch.Generator(device="cpu")
    if seed is not None:
        gen.manual_seed(seed)
    kv_cache: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    generated = input_ids.clone()
    eos_set = set(eos_token_ids)
    logits = ref_model(input_ids, kv_cache=kv_cache)
    last_cb_t = time.monotonic()
    for step in range(max_new_tokens):
        next_logits = logits[:, -1, :]
        if temperature <= 0.0:
            next_tok = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            probs = torch.softmax(next_logits / temperature, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1, generator=gen)
        generated = torch.cat([generated, next_tok], dim=1)
        done_now = int(next_tok[0, 0].item()) in eos_set
        if step_cb is not None:
            now = time.monotonic()
            if step == 0 or done_now or (step + 1) == max_new_tokens or (now - last_cb_t) >= 5.0:
                step_cb(step + 1, max_new_tokens)
                last_cb_t = now
        if done_now:
            break
        logits = ref_model(next_tok, kv_cache=kv_cache)
    return generated
