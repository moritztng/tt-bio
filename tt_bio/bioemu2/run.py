"""End-to-end BioEmu-2 runner for CLI and Python API (Tenstorrent WH/BH + CPU reference)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

from .data import BioEmu2SystemFeatures, featurize_chains, write_cif
from .sampler import sample_edm
from .weights import load_checkpoint


@dataclass
class BioEmu2Result:
    coords: torch.Tensor
    sys_feats: BioEmu2SystemFeatures
    cif_paths: list[Path]


def run_bioemu2(
    chains: list[dict[str, Any]],
    out_dir: Path | str,
    *,
    name: str = "bioemu2",
    mode: str = "equilibrium",
    num_samples: int = 1,
    sampling_steps: int = 200,
    recycling_steps: int = 3,
    step_scale: float | None = None,
    noise_scale: float = 1.0,
    msa_by_chain: dict[str, str] | None = None,
    max_msa_seqs: int = 512,
    checkpoint: str | Path | None = None,
    cache_dir: str | Path | None = None,
    accelerator: str = "tenstorrent",
    seed: int | None = None,
    device=None,
) -> BioEmu2Result:
    """Run BioEmu-2 structure prediction or equilibrium ensemble sampling."""
    if step_scale is None:
        step_scale = 1.5 if mode.lower() in ("structure", "non-md") else 1.0

    sys_feats = featurize_chains(
        chains,
        mode=mode,
        msa_by_chain=msa_by_chain,
        max_msa_seqs=max_msa_seqs,
    )
    sd, cfg = load_checkpoint(checkpoint, cache_dir=cache_dir)

    if accelerator == "cpu":
        from .reference import BioMoaReference

        ref = BioMoaReference(cfg).eval()
        ref.load_state_dict(sd, strict=True)
        trunk = ref.compute_trunk_embeddings(sys_feats.feats, num_steps_recycle=recycling_steps)
        ctx = ref.compute_static_context(sys_feats.feats, trunk)
        coords = sample_edm(
            lambda x, s: ref.denoise(ctx, trunk, x, s)[1],
            sys_feats.feats["atom_mask"],
            num_steps=sampling_steps,
            multiplicity=num_samples,
            step_scale=step_scale,
            noise_scale=noise_scale,
            sigma_min=cfg.sigma_min,
            sigma_max=cfg.sigma_max,
            sigma_data=cfg.sigma_data,
            seed=seed,
        )
    else:
        from .model import BioEmu2Device

        eng = BioEmu2Device(sd, cfg, device=device)
        ctx = eng.compute_trunk_and_context(sys_feats.feats, num_steps_recycle=recycling_steps)
        try:
            coords = sample_edm(
                lambda x, s: eng.denoise(ctx, x, s),
                sys_feats.feats["atom_mask"],
                num_steps=sampling_steps,
                multiplicity=num_samples,
                step_scale=step_scale,
                noise_scale=noise_scale,
                sigma_min=cfg.sigma_min,
                sigma_max=cfg.sigma_max,
                sigma_data=cfg.sigma_data,
                seed=seed,
            )
        finally:
            eng.release_context(ctx)

    coords = coords[:, : sys_feats.num_atoms, :]
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    cif_paths: list[Path] = []
    for i in range(coords.shape[0]):
        p = out_path / f"{name}_model_{i}.cif"
        write_cif(coords[i], sys_feats, p)
        cif_paths.append(p)
    if coords.shape[0] > 1:
        ens_path = out_path / f"{name}_ensemble.cif"
        write_cif(coords, sys_feats, ens_path)
        cif_paths.append(ens_path)

    return BioEmu2Result(coords=coords, sys_feats=sys_feats, cif_paths=cif_paths)
