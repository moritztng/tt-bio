"""Checkpoint resolution and EMA state-dict loading for BioEmu-2 (MIT license)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import yaml

HF_REPO_ID = "microsoft/bioemu2"
HF_REVISION = "dd4b0c1b69984b68edcb6200a544213be4d75242"
DEFAULT_CHECKPOINT = "bioemu2-preview"


@dataclass(frozen=True)
class BioEmu2Config:
    """Architecture hyperparameters for BioMoaCModel (defaults match bioemu2-preview)."""

    # Sequence embedder (PairMixerSequenceEmbedder)
    token_s: int = 384
    token_z: int = 256
    s_input_dim: int = 455
    msa_s: int = 128
    msa_blocks: int = 4
    num_blocks: int = 48
    use_contact_conditioning: bool = True
    use_method_conditioning: bool = True
    embed_method_into_pairs: bool = True
    use_paired_feature: bool = True
    use_unconditional_branch: bool = True
    r_max: int = 32
    s_max: int = 2

    # Score / diffusion model (BioMoaCModel + DualStreamDiffusionModule)
    atom_s: int = 128
    atom_z: int = 16
    a_s: int = 768
    a_z: int = 256
    num_token_types: int = 33
    num_msa_tokens: int = 33
    num_pocket_classes: int = 4
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    atom_attention_heads: int = 4
    token_attention_heads: int = 16
    dim_fourier: int = 256
    diffusion_transformer_depth: int = 16
    conditioning_transition_layers: int = 2
    use_lns: bool = False
    num_bins_distogram: int = 64
    use_dynamics_conditioning: bool = True
    downscale_condition_contrib: bool = True
    dt_embed_num_timescales: int = 32

    # EDM schedule
    sigma_min: float = 0.0004
    sigma_max: float = 160.0
    sigma_data: float = 16.0

    @classmethod
    def from_yaml(cls, path: Path) -> "BioEmu2Config":
        raw = yaml.safe_load(Path(path).read_text()) or {}
        sm = raw.get("score_model", raw)
        se = sm.get("sequence_embedder", {})
        edm = sm.get("edm_schedule", {})
        rel = sm.get("relpos_cfg") or se.get("relpos_cfg") or {}
        token_z = int(sm.get("token_z", se.get("token_z", 256)))
        a_z = sm.get("a_z")
        return cls(
            token_s=int(sm.get("token_s", se.get("token_s", 384))),
            token_z=token_z,
            s_input_dim=int(sm.get("s_input_dim", se.get("s_input_dim", 455))),
            msa_s=int(se.get("msa_s", 128)),
            msa_blocks=int(se.get("msa_blocks", 4)),
            num_blocks=int(se.get("num_blocks", 48)),
            use_contact_conditioning=bool(se.get("use_contact_conditioning", True)),
            use_method_conditioning=bool(se.get("use_method_conditioning", True)),
            embed_method_into_pairs=bool(se.get("embed_method_into_pairs", True)),
            use_paired_feature=bool(se.get("use_paired_feature", True)),
            use_unconditional_branch=bool(se.get("use_unconditional_branch", True)),
            r_max=int(rel.get("r_max", 32)),
            s_max=int(rel.get("s_max", 2)),
            atom_s=int(sm.get("atom_s", 128)),
            atom_z=int(sm.get("atom_z", 16)),
            a_s=int(sm.get("a_s") or sm.get("token_s", 384)),
            a_z=int(a_z) if a_z is not None else token_z,
            num_token_types=int(sm.get("num_token_types", 33)),
            num_msa_tokens=int(sm.get("num_msa_tokens", 33)),
            num_pocket_classes=int(sm.get("num_pocket_classes", 4)),
            atoms_per_window_queries=int(sm.get("atoms_per_window_queries", 32)),
            atoms_per_window_keys=int(sm.get("atoms_per_window_keys", 128)),
            atom_attention_heads=int(sm.get("atom_attention_heads", 4)),
            token_attention_heads=int(sm.get("token_attention_heads", 16)),
            dim_fourier=int(sm.get("dim_fourier", 256)),
            diffusion_transformer_depth=int(sm.get("diffusion_transformer_depth", 16)),
            conditioning_transition_layers=int(sm.get("conditioning_transition_layers", 2)),
            use_lns=bool(sm.get("use_lns", False)),
            num_bins_distogram=int(sm.get("num_bins_distogram", 64)),
            use_dynamics_conditioning=bool(sm.get("use_dynamics_conditioning", True)),
            downscale_condition_contrib=bool(sm.get("downscale_condition_contrib", True)),
            dt_embed_num_timescales=int(sm.get("dt_embed_num_timescales", 32)),
            sigma_min=float(edm.get("sigma_min", 0.0004)),
            sigma_max=float(edm.get("sigma_max", 160.0)),
            sigma_data=float(edm.get("sigma_data", 16.0)),
        )


def resolve_checkpoint_paths(
    checkpoint: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[Path, Path | None]:
    """Return ``(checkpoint_path, config_path)`` from a local file or HuggingFace cache."""
    if checkpoint is not None:
        p = Path(checkpoint).expanduser()
        if p.is_dir():
            ckpt = p / "checkpoint.ckpt"
            cfg = p / "config.yaml"
            return ckpt.resolve(), cfg.resolve() if cfg.is_file() else None
        if p.is_file():
            cfg = p.parent / "config.yaml"
            return p.resolve(), cfg.resolve() if cfg.is_file() else None
        name = str(checkpoint)
    else:
        name = DEFAULT_CHECKPOINT

    from huggingface_hub import hf_hub_download

    ckpt_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=f"checkpoints/{name}/checkpoint.ckpt",
            revision=HF_REVISION,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    )
    cfg_path = Path(
        hf_hub_download(
            repo_id=HF_REPO_ID,
            filename=f"checkpoints/{name}/config.yaml",
            revision=HF_REVISION,
            cache_dir=str(cache_dir) if cache_dir is not None else None,
        )
    )
    return ckpt_path, cfg_path


def load_checkpoint(
    checkpoint: str | Path | None = None,
    *,
    cache_dir: str | Path | None = None,
) -> tuple[dict[str, torch.Tensor], BioEmu2Config]:
    """Load BioEmu-2 EMA weights (stripped of ``module.`` prefix) and config."""
    ckpt_path, cfg_path = resolve_checkpoint_paths(checkpoint, cache_dir=cache_dir)
    cfg = BioEmu2Config.from_yaml(cfg_path) if cfg_path is not None else BioEmu2Config()
    raw: dict[str, Any] = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    ema = raw["model_ema"] if "model_ema" in raw else raw
    sd: dict[str, torch.Tensor] = {}
    for k, v in ema.items():
        if k == "n_averaged":
            continue
        nk = k[7:] if k.startswith("module.") else k
        sd[nk] = v
    return sd, cfg
