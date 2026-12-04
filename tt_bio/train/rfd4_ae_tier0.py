"""``tt-bio train --model rfd4-ae``: the Tier-0 entry for RFD4-Proteina autoencoder training.

Mirrors :mod:`tt_bio.train.rfd4_tier0`: validates flags before any device opens, resolves
chip/optimizer execution, enforces required DATA, and invokes :mod:`tt_bio.train.rfd4_ae_run`.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import click

from .rfd4_tier0 import host_topology, resolve_execution

__all__ = ["train_rfd4_ae", "refuse_unhonoured", "resolve_execution", "batches", "NOT_HONOURED"]

NOT_HONOURED = {
    "warmup_steps": "--warmup-steps is not honoured by rfd4-ae. Drop the flag.",
    "train_mode": "--train adapters is not supported for rfd4-ae: the run trains the AE's own weights. Drop the flag.",
    "rank": "--rank is a LoRA flag; rfd4-ae trains weights. Drop the flag.",
    "alpha": "--alpha is a LoRA flag; rfd4-ae trains weights. Drop the flag.",
    "targets": "--target is a LoRA flag; rfd4-ae trains weights. Drop the flag.",
    "objective": "--objective is fixed for rfd4-ae (tt_bio.train.rfd4_ae_objective.rfd4_ae_loss). Drop the flag.",
    "cond_spec": "--cond-spec is not supported for rfd4-ae. Drop the flag.",
}

DATA_SUFFIXES = (".pt", ".npz")
NO_DATA = (
    "--model rfd4-ae needs DATA: a directory of AE training batches (.pt or .npz). "
    "docs/training.md has the recipe."
)


def batches(data: Path) -> list[Path]:
    if data is None:
        raise click.UsageError(NO_DATA)
    p = Path(data)
    found = sorted(f for f in p.iterdir() if f.suffix in DATA_SUFFIXES) if p.is_dir() else [p]
    if not found:
        raise click.UsageError(f"{data} holds no {DATA_SUFFIXES} batch.")
    return found


def refuse_unhonoured(typed) -> None:
    for name in sorted(set(typed) & set(NOT_HONOURED)):
        raise click.UsageError(NOT_HONOURED[name])


def train_rfd4_ae(
    *,
    files,
    out_dir: Path,
    steps,
    chip_ids,
    checkpoint_every,
    tokens,
    status,
    resident: Optional[bool] = None,
    optimizer: Optional[str] = None,
    mesh: Optional[str] = None,
    topology: Optional[tuple[Optional[str], int]] = None,
) -> None:
    chip_ids, opt, _, _ = resolve_execution(
        chip_ids=chip_ids,
        chips_typed=len(chip_ids) > 1,
        resident=resident,
        optimizer=optimizer,
        mesh=mesh,
        topology=topology,
    )
    if chip_ids[0] != 0:
        os.environ["TT_VISIBLE_DEVICES"] = str(chip_ids[0])
    else:
        os.environ.setdefault("TT_VISIBLE_DEVICES", "0")

    argv = [
        "--batch", ",".join(str(f) for f in files),
        "--out", str(out_dir),
        "--steps", str(steps or len(files)),
    ]
    if checkpoint_every:
        argv += ["--save-every", str(checkpoint_every)]

    from . import rfd4_ae_run
    rc = rfd4_ae_run.main(argv, on_step=status.step)
    if rc:
        raise click.ClickException(f"rfd4_ae_run exited {rc}")
