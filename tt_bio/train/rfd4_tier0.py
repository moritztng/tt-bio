"""``tt-bio train --model rfd4``: the Tier-0 entry for RFD4-Proteina.

RFD4's step is not the generic one. Upstream picks a winner among `k` noise candidates with a
grad-off pass through the production trunk and trains only the winner's last recycle, so the
step body lives in :mod:`tt_bio.train.rfd4_run` rather than in ``train.loop``. Everything
around it is the shared stack: the same `Folds`, `AdamW`, `Checkpointer`, `ProcessAxis` and
`GradientCoverage` an OpenFold3 run uses (G6).

What this module owns is the Tier-0 contract over that body: flag legality decided before a
device opens, device-resident default on Blackhole (with opt-out and AdamW fallback), Galaxy
Ethernet SPMD ``--mesh`` dispatch (with ``--dp-cards`` fallback on non-Galaxy boxes), DATA
refused by name when it is missing or empty, ``status.json`` / ``progress.jsonl`` in ``--out``,
and resume from the newest checkpoint in the run directory when the same command is run again.

A flag the RFD4 step does not honour is REFUSED rather than ignored. `--lr` is the example that
forced it: the step takes upstream's rule at 1e-4, and silently accepting `--lr 3e-4` would
hand back a run whose status file disagreed with what it trained.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Optional

import click

__all__ = ["train_rfd4", "refuse_unhonoured", "resolve_execution", "validate_host_ring",
           "validate_cond_spec", "host_topology", "latest_checkpoint", "batches", "last_row",
           "NOT_HONOURED", "DATA_SUFFIX", "NO_DATA", "GALAXY_MESHES", "CHIPS_TO_GALAXY_MESH",
           "RFD4_OPTIMIZERS"]

#: Tier-0 flags the RFD4 step does not honour, and what to do instead. Checked against the
#: parameter SOURCE, so a default never trips one: only a flag the user actually typed.
NOT_HONOURED = {
    "train_mode": "--train adapters is not supported for rfd4: the run trains the trunk's own "
                  "weights. Drop the flag.",
    "rank": "--rank is a LoRA flag; rfd4 trains weights. Drop the flag.",
    "alpha": "--alpha is a LoRA flag; rfd4 trains weights. Drop the flag.",
    "targets": "--target is a LoRA flag; rfd4 trains weights. Drop the flag.",
    "objective": "--objective is fixed for rfd4: the flow-matching objective "
                 "(tt_bio.train.rfd4_objective.rfd4_loss). Drop the flag.",
}

#: Valid Blackhole Galaxy Ethernet SPMD mesh shapes and their chip counts, matching
#: ``tt_bio.train.spmd_rfd4`` and ``rfd4_run.py --mesh``.
GALAXY_MESHES = {
    "1x4": 4,
    "2x4": 8,
    "4x4": 16,
    "8x4": 32,
}
CHIPS_TO_GALAXY_MESH = {chips: shape for shape, chips in GALAXY_MESHES.items()}

#: Optimizers accepted by ``rfd4_run.py`` via Tier 0.
RFD4_OPTIMIZERS = ("muon", "adamw")

_GALAXY_MIN_CHIPS = 32
_ARCH_BY_PCI_ID = {"0xb140": "blackhole", "0x401e": "wormhole_b0"}

#: The batch files a DATA directory holds, as `perf/r4t/loss_parity_reference.py` dumps them.
DATA_SUFFIX = ".npz"

#: DATA is required for rfd4. The shipped `rfd4_train_16.npz` fixture is a different thing --
#: upstream's collated features, which the objective and the parity tests read -- and it carries
#: none of what a step replays (the candidate noise, the recycle depth, upstream's winners), so
#: offering it as a default would hand back a KeyError instead of a run.
NO_DATA = ("--model rfd4 needs DATA (a directory of .npz batches) or --data-loader "
           "module:factory (a live PyTorch DataLoader). Dump .npz batches with "
           "perf/r4t/loss_parity_reference.py, or pass --data-loader to stream directly "
           "from PyTorch. docs/training.md has the recipe.")


def host_topology(sysfs: str = "/sys/class/tenstorrent") -> tuple[Optional[str], int]:
    """Detect ``(arch, n_chips)`` from Tenstorrent sysfs PCI IDs without opening any device.

    Returns ``(None, 0)`` on hosts without Tenstorrent sysfs entries. Imports no ``ttnn``.
    """
    root = Path(sysfs)
    if not root.is_dir():
        return None, 0
    arches: set[str] = set()
    count = 0
    for entry in sorted(root.iterdir()):
        dev_id = entry / "device" / "device"
        try:
            pci_id = dev_id.read_text().strip().lower()
        except OSError:
            continue
        count += 1
        arch = _ARCH_BY_PCI_ID.get(pci_id)
        if arch is not None:
            arches.add(arch)
    if count == 0:
        return None, 0
    return (next(iter(arches)) if len(arches) == 1 else None), count


def batches(data: Path) -> list:
    """The batch files in ``data``, sorted. Refuses a directory holding none, by name."""
    if data is None:
        raise click.UsageError(NO_DATA)
    found = sorted(p for p in Path(data).iterdir() if p.suffix == DATA_SUFFIX) \
        if Path(data).is_dir() else [Path(data)]
    if not found:
        raise click.UsageError(
            f"{data} holds no {DATA_SUFFIX} batch. An RFD4 training batch is what "
            f"perf/r4t/loss_parity_reference.py dumps: one file per example, carrying the "
            f"features, x_1/x_t/t and the candidate noise. docs/training.md has the recipe.")
    return found


def refuse_unhonoured(typed) -> None:
    """Refuse a flag the RFD4 step does not honour. ``typed`` names the flags the user actually
    passed, so an untouched default never trips one."""
    for name in sorted(set(typed) & set(NOT_HONOURED)):
        raise click.UsageError(NOT_HONOURED[name])


def resolve_execution(*, chip_ids, chips_typed: bool = False,
                      resident: Optional[bool] = None,
                      optimizer: Optional[str] = None,
                      mesh: Optional[str] = None,
                      topology: Optional[tuple[Optional[str], int]] = None
                      ) -> tuple[tuple[int, ...], str, bool, Optional[str]]:
    """Resolve ``(chip_ids, optimizer, use_resident, spmd_mesh)`` and refuse invalid combos.

    Pure decision logic (no device open, no ttnn import), so invalid flags and chip/mesh
    mismatches fail loudly before ``--dry-run`` returns or a run directory is claimed.
    """
    ids = tuple(int(c) for c in chip_ids)
    if not ids or any(c < 0 for c in ids) or len(set(ids)) != len(ids):
        raise click.BadParameter(f"invalid chip ids: {chip_ids!r}", param_hint="--chips")

    opt = "muon" if optimizer is None else str(optimizer).strip().lower()
    if opt not in RFD4_OPTIMIZERS:
        raise click.BadParameter(
            f"{optimizer!r}; RFD4 optimizers are {', '.join(RFD4_OPTIMIZERS)}",
            param_hint="--optimizer")

    arch, n_host_chips = host_topology() if topology is None else topology

    if mesh is not None:
        mesh_str = str(mesh).strip().lower()
        if mesh_str not in GALAXY_MESHES:
            raise click.BadParameter(
                f"{mesh!r}; Galaxy SPMD meshes are {', '.join(GALAXY_MESHES)}",
                param_hint="--mesh")
        want_chips = GALAXY_MESHES[mesh_str]
        if resident is False:
            raise click.UsageError(
                "--mesh runs device-resident SPMD and cannot be combined with --no-resident. "
                "Drop --no-resident or drop --mesh.")
        if opt == "adamw":
            raise click.UsageError(
                "--mesh runs device-resident Muon SPMD and cannot be combined with "
                "--optimizer adamw. Drop --optimizer adamw or drop --mesh.")
        if arch == "wormhole_b0":
            raise click.UsageError(
                "--mesh is supported on Blackhole Galaxy only (detected Wormhole host).")
        if chips_typed and len(ids) != want_chips:
            raise click.BadParameter(
                f"--mesh {mesh_str} requires {want_chips} chips, got {len(ids)} from --chips",
                param_hint="--chips")
        if not chips_typed:
            ids = tuple(range(want_chips))
        return ids, opt, True, mesh_str

    if resident is True:
        if opt == "adamw":
            raise click.UsageError(
                "--resident cannot be combined with --optimizer adamw; drop --resident to use "
                "the host AdamW path.")
        if arch == "wormhole_b0":
            raise click.UsageError(
                "--resident is supported on Blackhole only (detected Wormhole host); pass "
                "--no-resident on Wormhole.")
        use_resident = True
    elif resident is False:
        use_resident = False
    else:
        use_resident = arch == "blackhole" and opt == "muon"

    spmd_mesh: Optional[str] = None
    if (len(ids) > 1 and use_resident and arch == "blackhole"
            and n_host_chips >= _GALAXY_MIN_CHIPS and len(ids) in CHIPS_TO_GALAXY_MESH):
        spmd_mesh = CHIPS_TO_GALAXY_MESH[len(ids)]

    return ids, opt, use_resident, spmd_mesh


def validate_host_ring(host_ring: Optional[str], host_rank: Optional[int],
                       ring_bind: Optional[str] = None,
                       ring_timeout: Optional[float] = None) -> Optional[list[tuple[str, int]]]:
    """Validate ``--host-ring`` / ``--host-rank`` / ``--ring-bind`` / ``--ring-timeout`` before opening devices."""
    if host_ring is not None:
        from .xhost import parse_bind_addr, parse_host_ring
        try:
            ring_hosts = parse_host_ring(host_ring)
        except ValueError as e:
            raise click.BadParameter(str(e), param_hint="--host-ring") from e
        if host_rank is None or not (0 <= host_rank < len(ring_hosts)):
            raise click.UsageError(
                f"--host-ring has {len(ring_hosts)} host(s); pass --host-rank in 0..{len(ring_hosts) - 1}.")
        if ring_bind is not None:
            try:
                parse_bind_addr(ring_bind, ring_hosts[host_rank][1])
            except ValueError as e:
                raise click.BadParameter(str(e), param_hint="--ring-bind") from e
        if ring_timeout is not None and float(ring_timeout) <= 0:
            raise click.BadParameter("must be > 0", param_hint="--ring-timeout")
        return ring_hosts
    if host_rank is not None:
        raise click.UsageError("--host-rank requires --host-ring.")
    if ring_bind is not None:
        raise click.UsageError("--ring-bind requires --host-ring.")
    if ring_timeout is not None:
        raise click.UsageError("--ring-timeout requires --host-ring.")
    return None


def validate_cond_spec(cond_spec: Optional[str]) -> Optional[str]:
    """Validate ``--cond-spec`` syntax ('module.path:factory_fn') without importing torch/ttnn."""
    if cond_spec is None:
        return None
    text = str(cond_spec).strip()
    if ":" not in text:
        raise click.BadParameter(
            f"expected 'module.path:factory_fn', got {cond_spec!r}",
            param_hint="--cond-spec")
    mod_name, fn_name = text.split(":", 1)
    if not mod_name.strip() or not fn_name.strip():
        raise click.BadParameter(
            f"expected non-empty 'module.path:factory_fn', got {cond_spec!r}",
            param_hint="--cond-spec")
    return f"{mod_name.strip()}:{fn_name.strip()}"


def train_rfd4(*, files=None, out_dir: Path, steps, chip_ids, checkpoint_every, tokens,
               status, resident: Optional[bool] = None, optimizer: Optional[str] = None,
               mesh: Optional[str] = None, host_ring: Optional[str] = None,
               host_rank: Optional[int] = None, ring_bind: Optional[str] = None,
               ring_timeout: Optional[float] = None,
               elastic_ring: bool = False,
               min_healthy_galaxies: Optional[int] = None,
               max_consecutive_nan_skips: Optional[int] = None,
               cond_spec: Optional[str] = None,
               data_loader: Optional[str] = None,
               lr: Optional[float] = None,
               lr_schedule: Optional[str] = None,
               warmup_steps: Optional[int] = None,
               min_lr: Optional[float] = None,
               ema_decay: Optional[float] = None,
               seed: Optional[int] = None,
               metrics_jsonl: Optional[str] = None,
               ae_backend: Optional[str] = None,
               topology: Optional[tuple[Optional[str], int]] = None) -> None:
    """Run the RFD4 step loop on ``files`` or live ``data_loader`` under the Tier-0 contract."""
    cond_spec = validate_cond_spec(cond_spec)
    if data_loader is None and not files:
        raise click.UsageError(NO_DATA)
    if data_loader is not None and files:
        raise click.UsageError("Pass either DATA (.npz directory) or --data-loader, not both.")
    if data_loader is not None:
        from .rfd4_data import validate_loader_spec
        try:
            validate_loader_spec(data_loader)
        except ValueError as exc:
            raise click.BadParameter(str(exc), param_hint="--data-loader") from None
    chip_ids, opt, use_resident, spmd_mesh = resolve_execution(
        chip_ids=chip_ids, chips_typed=len(chip_ids) > 1,
        resident=resident, optimizer=optimizer, mesh=mesh, topology=topology)
    validate_host_ring(host_ring, host_rank, ring_bind=ring_bind, ring_timeout=ring_timeout)
    is_dp_procs = spmd_mesh is None and len(chip_ids) > 1

    argv = ["--out", str(out_dir),
            "--steps", str(steps or (len(files) if files else 10)),
            "--optimizer", opt, "--exempt", "default"]
    if data_loader is not None:
        argv += ["--data-loader", str(data_loader)]
    else:
        argv = ["--batch", ",".join(str(f) for f in files)] + argv
    if use_resident:
        argv.append("--resident")
    if checkpoint_every:
        argv += ["--save-every", str(checkpoint_every)]
    if lr is not None:
        argv += ["--lr", str(float(lr))]
    if lr_schedule is not None:
        argv += ["--lr-schedule", str(lr_schedule)]
    if warmup_steps is not None:
        argv += ["--warmup-steps", str(int(warmup_steps))]
    if min_lr is not None:
        argv += ["--min-lr", str(float(min_lr))]
    if ema_decay is not None:
        argv += ["--ema-decay", str(float(ema_decay))]
    if seed is not None:
        argv += ["--seed", str(int(seed))]
    if metrics_jsonl is not None:
        argv += ["--metrics-jsonl", str(metrics_jsonl)]
    if ae_backend is not None:
        argv += ["--ae-backend", str(ae_backend)]
    if spmd_mesh is not None:
        argv += ["--mesh", spmd_mesh]
    elif len(chip_ids) > 1:
        argv += ["--dp-cards", ",".join(str(c) for c in chip_ids)]
    elif chip_ids[0] != 0:
        os.environ["TT_VISIBLE_DEVICES"] = str(chip_ids[0])
    else:
        os.environ.setdefault("TT_VISIBLE_DEVICES", "0")
    if host_ring is not None:
        argv += ["--host-ring", host_ring, "--host-rank", str(host_rank)]
        if ring_bind:
            argv += ["--ring-bind", ring_bind]
        if ring_timeout is not None:
            argv += ["--ring-timeout", str(float(ring_timeout))]
        if elastic_ring:
            argv += ["--elastic-ring"]
        if min_healthy_galaxies is not None:
            argv += ["--min-healthy-galaxies", str(int(min_healthy_galaxies))]
        if max_consecutive_nan_skips is not None:
            argv += ["--max-consecutive-nan-skips", str(int(max_consecutive_nan_skips))]
    if cond_spec is not None:
        argv += ["--cond-spec", cond_spec]
    if tokens:
        argv += ["--n", str(tokens)]
    resume = latest_checkpoint(out_dir, chip_ids, mesh=spmd_mesh)
    if resume is not None:
        argv += ["--resume", str(resume)]
        click.echo(f"resuming from {resume}")

    from . import rfd4_run
    # Multi-process --dp-cards spawns one process per chip and the driver sees no step: ranks
    # write OUT/rank<r>.log, and rank 0's last row is read back. Single-process SPMD (--mesh)
    # and 1-chip runs invoke on_step directly.
    rc = rfd4_run.main(argv, on_step=None if is_dp_procs else status.step)
    if rc:
        raise click.ClickException(f"the RFD4 step loop exited {rc}; its JSON rows are above "
                                   f"and in {out_dir}")
    if is_dp_procs:
        last = last_row(Path(out_dir) / "rank0.log")
        if last:
            status.step({**last, "s": last.get("step_s")})


def latest_checkpoint(out_dir: Path, chip_ids, mesh: Optional[str] = None):
    """The newest checkpoint a previous run of this command left, or None.

    Multi-process ``--dp-cards`` runs checkpoint under ``rank0/``; every rank holds the same
    masters, so rank 0's file is the run's. Single-process SPMD (``--mesh``) and 1-chip runs
    checkpoint directly under ``out_dir``.
    """
    from .checkpoint import Checkpointer
    d = Path(out_dir) / "rank0" if (mesh is None and len(chip_ids) > 1) else Path(out_dir)
    return Checkpointer(d, every=10**9).latest() if d.is_dir() else None


def last_row(log: Path) -> dict:
    """The last step row in a rank log, or ``{}``. Rows that are not steps (a checkpoint
    notice, a spike notice) are skipped rather than taken for one."""
    out = {}
    try:
        text = Path(log).read_text()
    except OSError:
        return out
    for line in text.splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and "step" in row and "loss" in row:
            out = row
    return out
