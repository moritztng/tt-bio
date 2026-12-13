"""Host fp32 ExpressionDecoders for CellGemma (all 13 pretrained datasets)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import safetensors.torch
import torch
from torch import nn

from tt_bio.cellgemma.config import DECODER_NAMES, MODEL_ID


class ExpressionDecoder(nn.Module):
    """MLP decoder mapping Stage 1 ranked residual DEGs to continuous expression deltas.

    Matches google/cellgemma-e4b README verbatim, running in fp32 on host CPU (<1 ms).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dims: Sequence[int],
        max_exp_arg: float = 88.0,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.max_exp_arg = max_exp_arg
        self.bn0 = nn.BatchNorm1d(input_dim + 1)
        layers: list[nn.Module] = [self.bn0]
        d = input_dim + 1
        for h in hidden_dims:
            layers += [nn.Linear(d, h), nn.ReLU()]
            d = h
        self.mlp = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(
        self, features: torch.Tensor, control_expression: torch.Tensor
    ) -> torch.Tensor:
        eps = 1e-6
        ctrl = control_expression.to(torch.float32).view(-1, 1)
        x = self.mlp(torch.cat([features.to(torch.float32), ctrl], dim=1))
        ctrl_safe = ctrl - torch.where(x >= 0, eps, -eps)
        exp_term = (x / ctrl_safe).clamp(max=self.max_exp_arg)
        neg_delta = ctrl_safe * (torch.exp(exp_term) - 1.0)
        return torch.where(x > 0, x, neg_delta) + eps


def _resolve_repo_file(filename: str, model_dir: str | Path | None = None) -> Path:
    if model_dir is not None:
        p = Path(model_dir) / filename
        if p.exists():
            return p
    from huggingface_hub import hf_hub_download
    from tt_bio.weights import hf_revision

    return Path(hf_hub_download(MODEL_ID, filename, revision=hf_revision(MODEL_ID)))


def load_decoder(
    name: str, model_dir: str | Path | None = None
) -> tuple[ExpressionDecoder, dict[str, float]]:
    """Load one of the 13 pretrained ExpressionDecoders and its global mean deltas."""
    name_norm = name.lower().strip()
    if name_norm not in DECODER_NAMES:
        raise ValueError(
            f"Unknown CellGemma decoder {name!r}. Valid decoders: {', '.join(DECODER_NAMES)}"
        )
    cfg_path = _resolve_repo_file(f"decoders/{name_norm}/config.json", model_dir)
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    decoder = ExpressionDecoder(
        input_dim=int(cfg["input_dim"]),
        hidden_dims=list(cfg["hidden_dims"]),
    )
    weights_path = _resolve_repo_file(
        f"decoders/{name_norm}/model.safetensors", model_dir
    )
    state = safetensors.torch.load_file(str(weights_path), device="cpu")
    decoder.load_state_dict(state)
    decoder.to(torch.float32).eval()

    mean_path = _resolve_repo_file(
        f"decoders/{name_norm}/mean_delta_global.json", model_dir
    )
    with open(mean_path, encoding="utf-8") as f:
        raw_means = json.load(f)
    mean_deltas = {k.upper(): float(v) for k, v in raw_means.items()}
    return decoder, mean_deltas


def parse_genes(text: str, gene_to_idx: dict[str, int]) -> tuple[list[str], list[str]]:
    """Split Stage 1 output into ordered known upregulated (+GENE) and downregulated (-GENE) genes."""
    tokens = text.split()
    up = [t[1:].upper() for t in tokens if t.startswith("+")]
    down = [t[1:].upper() for t in tokens if t.startswith("-")]
    up = [g for g in up if g in gene_to_idx]
    down = [g for g in down if g in gene_to_idx]
    return up, down


def reconstruct(
    text: str,
    genes: Sequence[str],
    ctrl_expr: np.ndarray,
    baseline: np.ndarray,
    decoder: ExpressionDecoder,
) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct continuous (predicted_expr, predicted_lfc) on host fp32."""
    gene_to_idx = {g.upper(): i for i, g in enumerate(genes)}
    up, down = parse_genes(text, gene_to_idx)
    residual_vec = np.zeros_like(baseline, dtype=np.float32)
    if up or down:
        task_oh = [0.0] * 7 + [1.0]  # mean_global residual task
        feats: list[list[float]] = []
        ctrl_vals: list[float] = []
        idxs: list[int] = []
        for is_up, g_list in ((1.0, up), (0.0, down)):
            for rank, g in enumerate(g_list):
                idx = gene_to_idx[g]
                feats.append(
                    [is_up, float(rank), float(len(up)), float(len(down))] + task_oh
                )
                ctrl_vals.append(float(baseline[idx]))
                idxs.append(idx)
        with torch.no_grad():
            deltas = decoder(
                torch.tensor(feats, dtype=torch.float32),
                torch.tensor(ctrl_vals, dtype=torch.float32),
            )
        residual_vec[idxs] = deltas.cpu().numpy().reshape(-1)
    predicted_expr = baseline.astype(np.float32) + residual_vec
    predicted_lfc = predicted_expr - ctrl_expr.astype(np.float32)
    return predicted_expr, predicted_lfc
