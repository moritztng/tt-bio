"""Tier 0: ``tt-bio train``. Every knob is a flag, and no flag is a callable.

The cut line, and it is a test rather than a description: **no callables in the signature.**
That is what makes a Tier-0 run's legality decidable before a device opens -- a flag
combination can be checked, printed and refused on a laptop, and ``--dry-run`` does exactly
that. A surface that took a callable could not, because the only way to find out what a
callable does is to run it.

So this module imports nothing from ttnn at module scope, and ``--dry-run`` returns without
importing it either. The model's forward is resolved by name from the shipped catalogue only
at the point the run actually starts.

Registered lazily on the main CLI group, which is why the command body lives here rather than
in ``tt_bio/main.py``: ``tt-bio predict`` must not pay for the training stack, and
``tt-bio --help`` must not import the tape to print one line of help.

The flags come in three layers. ``tt-bio train DATA --model openfold3`` is a whole run on
one chip. ``--help`` adds what a user reaches for next: steps, chips, batch, learning rate,
checkpoint interval. ``--help-all`` shows the rest, which the performance and accuracy work
used and a training run does not need. Every run writes ``status.json`` and
``progress.jsonl`` into ``--out`` so a program can follow it without parsing the log, and
running the same command again resumes it.
"""

from __future__ import annotations

import ast
import json
from pathlib import Path

import click

# Models whose forward routes through `tt_bio.ops.linear`, so an adapter can attach to it.
# A name absent here is not adaptable today and the refusal says so rather than failing later
# with an empty census. Kept as a list because it is a fact about the attach work that has
# landed, not a preference -- when a model gets routed it gets added here in the same change.
ADAPTABLE = ("protenix-v2", "openfold3", "abodybuilder3")

#: Trainable models `--train adapters` is refused for, and what to do instead. OpenFold3's LoRA
#: path has no measured run behind it and `tt-bio predict` loads only a weights checkpoint, so
#: offering it would hand back a file nothing folds with.
WEIGHTS_ONLY = {
    "openfold3": "--train adapters is not supported for openfold3. Drop the flag to train the "
                 "model's weights, which `tt-bio predict --model openfold3 --checkpoint "
                 "<checkpoint>` folds with.",
}

# The Tier-1 bodies, by name. Duplicated from `recipes._RECIPES` on purpose and pinned by a
# test: validating `--recipe` must not import the bodies, because importing them imports the
# tape and `--dry-run` promises not to. The test fails if the two ever disagree.
RECIPE_NAMES = ("default",)

# What the optimizer may own. Duplicated from `loop.TRAIN_MODES` for the reason RECIPE_NAMES is
# duplicated, and pinned by the same test: validating `--train` must not import the tape.
TRAIN_MODES = ("adapters", "weights")

#: Models `tt-bio train` can read data for. `catalogue.SHIPPED` plus the models whose step is
#: their own (`OWN_STEP`); pinned equal to that union by a test, and kept literal so `--help`
#: imports nothing.
TRAINABLE = ("openfold3", "rfd4", "rfd4-ae")

#: Models whose training step is not `train.loop`'s, with the module that runs it. RFD4 picks a
#: winner among k noise candidates grad-off and trains only the winner's last recycle, so the
#: step body is `train.rfd4_run`; everything around it (folds, optimizer, checkpointer,
#: data-parallel axis, gradient coverage) is the shared stack, which is what G6 asks for.
OWN_STEP = {"rfd4": "tt_bio.train.rfd4_tier0", "rfd4-ae": "tt_bio.train.rfd4_ae_tier0"}

__all__ = ["train", "ADAPTABLE", "TRAINABLE", "OWN_STEP", "RECIPE_NAMES", "TRAIN_MODES",
           "WEIGHTS_ONLY"]


def _echo_objectives(ctx, param, value):
    """`--list-objectives`, eager so it answers before the required arguments are checked."""
    if not value or ctx.resilient_parsing:
        return
    from . import objectives
    for name in objectives.names():
        click.echo(objectives.objective(name))
        if objectives.objective(name).doc:
            click.echo(f"    {objectives.objective(name).doc}")
    ctx.exit()


def _chips(ctx, param, value):
    """`--chips` as a count or as the chips themselves. A flag either way, so `--dry-run` decides.

    A count takes N chips spread across the box's PCIe root complexes (`launcher.spread`): the
    first N on a QuietBox, 0,1,8,9,16,17,24,25 for eight on a Galaxy. That is the right default
    on an idle box and the wrong one on a shared box, where a count gives no way to avoid the
    busy chips. The list form takes tt-smi ids, which are NOT `/dev/tenstorrent` node numbers -- the mesh takes
    the same ids, and the launcher reads back which node each rank actually got.
    """
    if isinstance(value, (tuple, list)):
        return tuple(int(v) for v in value)
    text = str(value).strip()
    try:
        if "," in text:
            ids = tuple(int(p) for p in text.split(",") if p.strip() != "")
        else:
            n = int(text)
            if n < 1:
                raise ValueError
            from .launcher import spread
            ids = spread(n)
    except ValueError:
        raise click.BadParameter(f"{value!r}; pass a count like 2 or chips like 0,2",
                                 param_hint="--chips") from None
    if not ids:
        raise click.BadParameter("names no chips", param_hint="--chips")
    if len(set(ids)) != len(ids):
        raise click.BadParameter(f"repeats a chip: {ids}", param_hint="--chips")
    return ids


def _recipe_text(name: str) -> str:
    """A recipe's source, read off the file rather than through ``inspect``.

    ``recipes.source()`` is the canonical API and it is what a Tier-2 user calls. This reads
    the same text without importing the module, because importing it imports the tape, and
    printing a program should not need a wheel and a card. The two are pinned equal by
    ``tests/test_train_interface.py``.
    """
    src = (Path(__file__).with_name("recipes.py")).read_text()
    tree = ast.parse(src)
    shipped = {}
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "_RECIPES":
            shipped = {ast.literal_eval(k): v.id for k, v in zip(node.value.keys,
                                                                 node.value.values)}
    if name not in shipped:
        raise click.BadParameter(f"{name!r}; recipes are {sorted(shipped)}",
                                 param_hint="--show-recipe")
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == shipped[name]:
            return ast.get_source_segment(src, node)
    raise click.ClickException(f"recipes.py maps {name!r} to {shipped[name]!r}, which it does "
                               f"not define")


def _echo_recipe(ctx, param, value):
    """`--show-recipe [NAME]`. The escape hatch, and it must not need a dataset to print.

    Eager for the same reason `--help` is: asking a user for `--out` and `--global-batch`
    before it will show them the loop is a papercut on the one path that exists to make the
    next tier reachable.
    """
    if not value or ctx.resilient_parsing:
        return
    click.echo(_recipe_text(value))
    ctx.exit()


class _Layered(click.Command):
    """`--help` shows the first two layers; `--help-all` shows every option."""

    def format_options(self, ctx, formatter):
        full = ctx.meta.get("help_all", False)
        rows = [p.get_help_record(ctx) for p in self.get_params(ctx)
                if full or not getattr(p, "expert", False)]
        with formatter.section("Options"):
            formatter.write_dl([r for r in rows if r])
        if not full:
            formatter.write_paragraph()
            formatter.write_text("Precision, objective, recipe and LoRA options: --help-all")


def _help_all(ctx, param, value):
    if not value or ctx.resilient_parsing:
        return
    ctx.meta["help_all"] = True
    click.echo(ctx.get_help())
    ctx.exit()


def _expert(*a, **kw):
    """An option that `--help` leaves out and `--help-all` shows."""
    def deco(f):
        f = click.option(*a, **kw)(f)
        f.__click_params__[-1].expert = True
        return f
    return deco


@click.command("train", cls=_Layered)
@click.argument("data", type=click.Path(exists=True, dir_okay=True), required=False)
@click.option("--model", type=click.Choice(TRAINABLE), help="The model to train.")
@click.option("--out", "out_dir", type=click.Path(), default=None,
              help="Run directory: checkpoints, status.json, progress.jsonl. Default "
                   "runs/<model>. Running again with the same --out resumes.")
@click.option("--steps", type=int, default=None,
              help="Optimizer steps. Default: one pass over DATA.")
@click.option("--chips", "chip_ids", default="1", show_default=True, callback=_chips,
              help="Data-parallel chips: a count, e.g. 4, or tt-smi ids, e.g. 0,2.")
@click.option("--dry-run", is_flag=True,
              help="Say whether it fits and how long a step takes, without opening a device.")
@click.option("--global-batch", type=int, default=None,
              help="Samples per optimizer step. Default: one per chip. Fix it to compare "
                   "runs across chip counts.")
@click.option("--lr", default=3e-4, show_default=True, type=float, help="Peak learning rate.")
@click.option("--warmup-steps", default=1000, show_default=True, type=int)
@click.option("--checkpoint-every", default=100, show_default=True, type=int,
              help="Steps between checkpoints. The last step is always saved.")
@click.option("--tokens", "--crop", "tokens", default=None, type=int,
              help="Crop size in tokens. Default: the model's first training stage (384 for "
                   "OpenFold3, 256 for RFD4).")
@click.option("--seed", default=0, show_default=True, type=int,
              help="Fixes the sample order and the crops.")
@click.option("--help-all", is_flag=True, is_eager=True, expose_value=False,
              callback=_help_all, help="Show every option, including the expert ones.")
@_expert("--exact/--device-ops", default=None,
         help="--exact runs softmax and layer norm in float64 on the host, a diagnostic "
              "reference many times slower. --device-ops keeps them on the device, which "
              "clears the same accuracy bar. Neither: the device path, unless the crop fits "
              "only with --exact.")
@_expert("--resident/--no-resident", default=None,
         help="Keep weights, masters and optimizer state on device (RFD4). Default: on on "
              "Blackhole with Muon; --no-resident uses the host optimizer.")
@_expert("--optimizer", "optimizer", type=click.Choice(("muon", "adamw")), default=None,
         help="Optimizer for RFD4 (default: muon). Passing adamw falls back to the host "
              "optimizer without --resident.")
@_expert("--mesh", default=None,
         help="Blackhole Galaxy Ethernet SPMD mesh for RFD4: 1x4, 2x4, 4x4 or 8x4 "
              "(implies --resident). Auto-selected on a Blackhole Galaxy when --chips matches "
              "a Galaxy mesh.")
@_expert("--host-ring", "host_ring", default=None,
         help="Multi-Galaxy TCP ring endpoints for RFD4 cross-host DP: "
              "'host0:port0,host1:port1,...' (use with --host-rank).")
@_expert("--host-rank", "host_rank", default=None, type=int,
         help="This host's 0-based rank in --host-ring (0..H-1).")
@_expert("--ring-bind", "ring_bind", default=None,
         help="Optional local bind address for --host-ring (e.g. '0.0.0.0:29500' or '0.0.0.0').")
@_expert("--ring-timeout", "ring_timeout", default=None, type=float,
         help="Per-chunk TCP ring I/O timeout in seconds for --host-ring (default: 45 with --elastic-ring, 300 otherwise).")
@_expert("--elastic-ring/--no-elastic-ring", "elastic_ring", default=False,
         help="Enable zero-restart elastic cross-host ring shrink on peer drop-out or single-host NaN culprit.")
@_expert("--min-healthy-galaxies", "min_healthy_galaxies", default=None, type=int,
         help="Minimum surviving hosts required for --elastic-ring before aborting cleanly (default: 1).")
@_expert("--max-consecutive-nan-skips", "max_consecutive_nan_skips", default=None, type=int,
         help="Evict a single host reporting nan_local=True for this many consecutive steps under --elastic-ring (default: 3).")
@_expert("--data-loader", "data_loader", default=None,
         help="Live PyTorch DataLoader factory for RFD4 as 'module:factory' (no .npz pre-dump).")
@_expert("--ae-backend", "ae_backend", type=click.Choice(("auto", "device", "torch", "none")),
         default=None,
         help="Frozen RFD4 autoencoder encode() backend for raw structure batches (default: auto).")
@_expert("--lr-schedule", "lr_schedule", type=click.Choice(("constant", "cosine", "linear")),
         default=None,
         help="Learning-rate schedule for RFD4 (constant, cosine, linear).")
@_expert("--min-lr", "min_lr", default=None, type=float,
         help="Minimum learning rate for cosine/linear schedule (RFD4).")
@_expert("--ema-decay", "ema_decay", default=None, type=float,
         help="Exponential moving average decay for RFD4 weights (default: 0.999; <0 disables).")
@_expert("--metrics-jsonl", "metrics_jsonl", type=click.Path(), default=None,
         help="Write structured per-step JSONL metrics to this path (RFD4).")
@_expert("--cond-spec", "cond_spec", default=None,
         help="Custom conditioning registry factory for RFD4 ('module.path:factory_fn').")
@_expert("--objective", default="af3", show_default=True,
         help="A named objective row. `--list-objectives` prints them.")
@_expert("--recipe", default="default", show_default=True,
         help="A named Tier-1 body. `--show-recipe` prints its source as a Tier-2 program.")
@_expert("--train", "train_mode", type=click.Choice(TRAIN_MODES), default="weights",
         show_default=True,
         help="`weights` trains the model's own weights; `adapters` trains LoRA pairs on a "
              "frozen model, for models that support it (not openfold3).")
@_expert("--rank", default=8, show_default=True, type=int, help="LoRA rank (adapters).")
@_expert("--alpha", default=16.0, show_default=True, type=float,
         help="LoRA alpha (adapters).")
@_expert("--target", "targets", multiple=True,
         help="Regex over site names, repeatable (adapters). Default: every site.")
@_expert("--show-recipe", is_flag=False, flag_value="default", default=None,
         metavar="[NAME]", is_eager=True, expose_value=False, callback=_echo_recipe,
         help="Print a Tier-1 body as Tier-2 source and exit.")
@_expert("--list-objectives", is_flag=True, is_eager=True, expose_value=False,
         callback=_echo_objectives, help="Print the objective rows and exit.")
@click.pass_context
def train(ctx, data, model, out_dir, steps, chip_ids, dry_run, global_batch, lr, warmup_steps,
          checkpoint_every, tokens, seed, train_mode, exact, resident, optimizer, mesh,
          host_ring, host_rank, ring_bind, ring_timeout, elastic_ring, min_healthy_galaxies,
          max_consecutive_nan_skips, data_loader, ae_backend, lr_schedule, min_lr, ema_decay,
          metrics_jsonl, cond_spec, objective, recipe, rank, alpha, targets):
    """Train a model on the chips of this machine.

    \b
        tt-bio train --model openfold3
        tt-bio train data/ --model openfold3
        tt-bio train data/ --model openfold3 --steps 1000 --chips 4
        tt-bio train batches/ --model rfd4 --steps 2000 --chips 4
        tt-bio train --model rfd4 --data-loader my_pkg.data:make_loader --steps 2000 --chips 4

    DATA for RFD4 is required (or pass --data-loader module:factory for a live PyTorch
    DataLoader): a directory of training batches, as perf/r4t/loss_parity_reference.py dumps them.
    DATA for OpenFold3 is upstream's training-set directory (pdb_training_set/ plus a
    training_cache*.json). Without DATA the run fetches upstream's 8-structure sample
    (73 MB) and trains on that. The run writes OUT/status.json, whose `status` is running,
    succeeded or failed, and OUT/progress.jsonl, one JSON line per step. Run the same
    command again to resume from the last checkpoint. docs/training.md has the rest.
    """
    from . import objectives
    from .dryrun import needs_exact, plan

    if model is None:
        raise click.UsageError("--model is required, e.g. `tt-bio train data/ --model "
                               "openfold3`")
    if train_mode == "adapters" and model in WEIGHTS_ONLY:
        raise click.UsageError(WEIGHTS_ONLY[model])

    typed = {n for n in ctx.params
             if (src := ctx.get_parameter_source(n)) is not None
             and src.name != "DEFAULT"}

    rfd4_opt, rfd4_resident, rfd4_mesh = None, None, None
    if model in OWN_STEP:
        import importlib
        _step_mod = importlib.import_module(OWN_STEP[model])
        refuse_unhonoured, resolve_execution = _step_mod.refuse_unhonoured, _step_mod.resolve_execution
        # Before dry-run and before anything is written: a flag the step does not honour or an
        # invalid mesh/chip combination is refused even on `--dry-run`, leaving no run dir.
        refuse_unhonoured(typed)
        if data_loader is not None:
            if model != "rfd4":
                raise click.UsageError(f"--data-loader is only supported for --model rfd4, not --model {model}.")
            if data is not None:
                raise click.UsageError("Pass either DATA (.npz directory) or --data-loader, not both.")
            from .rfd4_data import validate_loader_spec
            try:
                validate_loader_spec(data_loader)
            except ValueError as exc:
                raise click.BadParameter(str(exc), param_hint="--data-loader") from None
        validate_cond_spec = getattr(_step_mod, "validate_cond_spec", None)
        if cond_spec is not None and validate_cond_spec is not None:
            cond_spec = validate_cond_spec(cond_spec)
        chip_ids, rfd4_opt, rfd4_resident, rfd4_mesh = resolve_execution(
            chip_ids=chip_ids, chips_typed="chip_ids" in typed,
            resident=resident, optimizer=optimizer, mesh=mesh)
        if hasattr(_step_mod, "validate_host_ring"):
            _step_mod.validate_host_ring(host_ring, host_rank, ring_bind=ring_bind,
                                         ring_timeout=ring_timeout)
    else:
        for name, flag in (("resident", "--resident/--no-resident"),
                           ("optimizer", "--optimizer"),
                           ("mesh", "--mesh"),
                           ("host_ring", "--host-ring"),
                           ("host_rank", "--host-rank"),
                           ("ring_bind", "--ring-bind"),
                           ("ring_timeout", "--ring-timeout"),
                           ("data_loader", "--data-loader"),
                           ("ae_backend", "--ae-backend"),
                           ("lr_schedule", "--lr-schedule"),
                           ("min_lr", "--min-lr"),
                           ("ema_decay", "--ema-decay"),
                           ("metrics_jsonl", "--metrics-jsonl"),
                           ("cond_spec", "--cond-spec")):
            if name in typed:
                raise click.UsageError(
                    f"{flag} is only supported for --model rfd4, not --model {model}. "
                    f"Drop the flag.")

    chips = len(chip_ids)
    global_batch = chips if global_batch is None else global_batch
    out_dir = Path(out_dir or Path("runs") / model)
    if objective not in objectives.names():
        raise click.BadParameter(f"{objective!r}; rows are {objectives.names()}",
                                 param_hint="--objective")
    if recipe not in RECIPE_NAMES:
        raise click.BadParameter(f"{recipe!r}; recipes are {sorted(RECIPE_NAMES)}",
                                 param_hint="--recipe")
    if global_batch < 1 or global_batch % chips:
        raise click.BadParameter(
            f"--global-batch {global_batch} does not divide over {chips} chips",
            param_hint="--global-batch")
    for name, value in (("--steps", steps), ("--rank", rank)):
        if value is not None and value < 1:
            raise click.BadParameter("must be at least 1", param_hint=name)

    crop = tokens or _DEFAULT_CROP[model]
    fit = plan(tokens=crop, model=model, chips=chips, global_batch=global_batch,
               frozen_trunk=train_mode == "adapters")
    click.echo(str(fit))
    if fit.verdict == "refused":
        raise click.ClickException("refusing to start on a configuration measured not to "
                                   "fit. Lower --tokens")
    if dry_run:
        return

    if model in OWN_STEP:
        import importlib, os
        _step_mod = importlib.import_module(OWN_STEP[model])
        batches = _step_mod.batches
        train_fn = getattr(_step_mod, "train_rfd4", None) or _step_mod.train_rfd4_ae
        files = None if (model == "rfd4" and data_loader is not None) else batches(data)
        if rfd4_mesh is None and len(chip_ids) == 1 and chip_ids[0] != 0:
            os.environ["TT_VISIBLE_DEVICES"] = str(chip_ids[0])
        out_dir.mkdir(parents=True, exist_ok=True)
        status = _Status(out_dir)
        config = {"model": model,
                  "data": (f"loader:{data_loader}" if data_loader is not None else str(Path(data).resolve())),
                  "train": train_mode, "global_batch": global_batch, "tokens": crop,
                  "optimizer": rfd4_opt, "resident": rfd4_resident, "mesh": rfd4_mesh}
        if cond_spec is not None:
            config["cond_spec"] = cond_spec
        status.claim(config, chips=list(chip_ids))
        try:
            extra_kw = {}
            if model == "rfd4":
                extra_kw.update(
                    data_loader=data_loader,
                    lr=(lr if "lr" in typed else None),
                    lr_schedule=lr_schedule,
                    warmup_steps=(warmup_steps if "warmup_steps" in typed else None),
                    min_lr=min_lr,
                    ema_decay=ema_decay,
                    seed=(seed if "seed" in typed else None),
                    metrics_jsonl=metrics_jsonl,
                    ae_backend=ae_backend,
                    cond_spec=cond_spec,
                )
            train_fn(files=files, out_dir=out_dir, steps=steps, chip_ids=chip_ids,
                       checkpoint_every=checkpoint_every, tokens=tokens, status=status,
                       resident=rfd4_resident, optimizer=rfd4_opt, mesh=rfd4_mesh,
                       host_ring=host_ring, host_rank=host_rank,
                       **({"ring_bind": ring_bind} if ring_bind is not None else {}),
                       **({"ring_timeout": ring_timeout} if ring_timeout is not None else {}),
                       **({"elastic_ring": True} if elastic_ring else {}),
                       **({"min_healthy_galaxies": min_healthy_galaxies} if min_healthy_galaxies is not None else {}),
                       **({"max_consecutive_nan_skips": max_consecutive_nan_skips} if max_consecutive_nan_skips is not None else {}),
                       **extra_kw)
        except Exception as exc:                                       # noqa: BLE001
            status.fail(exc)
            raise
        last = status.read()
        click.echo(f"trained {last.get('step')} steps, loss {last.get('loss')}")
        status.update(status="succeeded",
                      latest=str(_latest_file(out_dir, chip_ids, mesh=rfd4_mesh) or ""))
        click.echo(f"wrote {status.path}")
        return

    from . import launcher
    if data is None:
        from .openfold3 import sample_data
        data = sample_data(quiet=launcher.rank() != 0)
        click.echo(f"no DATA given, so this trains on upstream's 8-structure sample in {data}. "
                   f"Pass a training-set directory to train on your own.")
    status = _Status(out_dir, writer=launcher.rank() == 0)
    config = {"model": model, "data": str(Path(data).resolve()), "train": train_mode,
              "global_batch": global_batch, "lr": lr, "warmup_steps": warmup_steps,
              "tokens": crop, "seed": seed, "objective": objective, "recipe": recipe}
    status.claim(config, chips=list(chip_ids))
    try:
        from .catalogue import load
        forward, dataset = load(model, Path(data), tokens=tokens, seed=seed)
        steps = steps or max(1, len(dataset) // global_batch)
        status.update(steps=steps)
        if exact is None and needs_exact(model, crop):
            exact = True
            click.echo(f"{crop} tokens fits {model} only with --exact on one card, so it is "
                       f"on: a step runs many times slower. Lower --tokens for the device path.")

        from ..autograd import exact_training
        from .lora import LoraConfig
        from .loop import finetune as run_finetune

        with exact_training(bool(exact)):
            run = run_finetune(
                forward, dataset, out_dir=out_dir, global_batch=global_batch, steps=steps,
                objective=objective, train=train_mode, recipe=recipe, seed=seed, lr=lr,
                warmup_steps=warmup_steps, checkpoint_every=checkpoint_every, tokens=tokens,
                lora=LoraConfig(rank=rank, alpha=alpha, targets=tuple(targets)),
                mesh=_mesh(chip_ids), on_step=status.step, resume=True)
    except Exception as exc:                                           # noqa: BLE001
        status.fail(exc)
        raise click.ClickException(f"{type(exc).__name__}: {exc}\n(status and traceback in "
                                   f"{status.path})") from None
    click.echo(str(run))
    status.succeed(run)
    click.echo(f"wrote {status.path}")
    if status.weights:
        click.echo(f"fold with the trained weights: tt-bio predict INPUT --model {model} "
                   f"--checkpoint {status.weights}")


#: The crop a run uses when --tokens is not given: each model's first training stage.
_DEFAULT_CROP = {"openfold3": 384, "rfd4": 256, "rfd4-ae": 256}


class _Status:
    """``status.json`` and ``progress.jsonl`` in the run directory, for a program to follow.

    ``status`` uses JapanFold's job words: ``running``, ``succeeded``, ``failed``, with an
    error as ``{title, detail}``. Only rank 0 writes; on a data-parallel run the driver writes
    the start and the end and rank 0 the steps in between.
    """

    def __init__(self, out_dir: Path, *, writer: bool = True):
        import time
        self.dir, self.writer, self.clock = Path(out_dir), writer, time.perf_counter
        self.last = self.clock()
        self.weights = None
        self.path = self.dir / "status.json"
        self.progress = self.dir / "progress.jsonl"

    def read(self) -> dict:
        try:
            return json.loads(self.path.read_text())
        except (OSError, ValueError):
            return {}

    def _write(self, **fields) -> None:
        if not self.writer:
            return
        import time
        doc = {**self.read(), **fields,
               "updated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        self.dir.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc, indent=2, default=str) + "\n")
        tmp.replace(self.path)

    def claim(self, config: dict, *, chips) -> None:
        """Start or resume. A different config in the same directory is refused, not mixed."""
        import os
        import socket
        from . import launcher
        old = self.read()
        if old.get("config") and old["config"] != config:
            diff = {k: (old["config"].get(k), v) for k, v in config.items()
                    if old["config"].get(k) != v}
            raise click.ClickException(
                f"{self.dir} holds a run with other settings {diff} (was, now). Pass a new "
                f"--out, or the same settings to resume it")
        if launcher.driving():
            # One chip runs where TT_VISIBLE_DEVICES points; the ids are the launcher's only
            # when it spawns ranks, so that is what gets recorded.
            chips = chips if len(chips) > 1 else [os.environ.get("TT_VISIBLE_DEVICES", "0")]
            self._write(status="running", config=config, chips=chips, pid=os.getpid(),
                        host=socket.gethostname(), error=None, out=str(self.dir.resolve()),
                        progress=str(self.progress.resolve()))

    def update(self, **fields) -> None:
        from . import launcher
        if launcher.driving():
            self._write(**fields)

    def step(self, row: dict) -> None:
        import math
        loss, g = row.get("loss"), row.get("grad_norm")
        healthy = all(v is None or math.isfinite(float(v)) for v in (loss, g))
        now = self.clock()
        line = {k: row.get(k) for k in ("step", "loss", "lr", "grad_norm")}
        line["s"], self.last = round(row.get("s") or now - self.last, 3), now
        line["healthy"] = healthy
        if self.writer:
            self.dir.mkdir(parents=True, exist_ok=True)
            with open(self.progress, "a") as fh:
                fh.write(json.dumps(line, default=float) + "\n")
        self._write(step=row.get("step"), loss=loss, healthy=healthy)
        if not healthy:
            raise FloatingPointError(
                f"step {row.get('step')}: loss {loss}, gradient norm {g}. The run stops rather "
                f"than train on it; resume from the last checkpoint with a lower --lr")

    def fail(self, exc: BaseException) -> None:
        import traceback
        if self.writer:
            self.dir.mkdir(parents=True, exist_ok=True)
            (self.dir / "traceback.txt").write_text(traceback.format_exc())
        self._write(status="failed",
                    error={"title": type(exc).__name__, "detail": str(exc)})

    def succeed(self, run) -> None:
        """The summary goes in status.json; the full record, config included, in run.json."""
        prov = run.provenance.as_dict()
        if self.writer:
            (self.dir / "run.json").write_text(json.dumps(
                {"history": run.history, "provenance": prov, "dp": run.dp,
                 "displacement": run.displacement}, indent=2, default=str) + "\n")
        best, latest = run.best, run.checkpointer.latest()
        weights = run.checkpointer.weights
        self.weights = str(weights) if weights.is_file() else None
        self._write(status="succeeded", step=run.history[-1]["step"] if run.history else None,
                    loss=run.loss, provenance={k: v for k, v in prov.items() if k not in ("config", "dp")},
                    dp=_dp_summary(run.dp), weights=self.weights,
                    checkpoint=str(best["path"]) if best else None,
                    latest=str(latest) if latest else None, record=str(self.dir / "run.json"))


def _latest_file(out_dir, chip_ids, mesh=None):
    from .rfd4_tier0 import latest_checkpoint
    return latest_checkpoint(out_dir, chip_ids, mesh=mesh)


def _dp_summary(dp):
    """The data-parallel numbers an agent reads; the per-rank record stays in run.json."""
    keep = ("world", "nodes", "distinct_master_sha", "median_step_s", "comm_bytes",
            "median_transfer_s", "median_barrier_wait_s")
    return {k: dp.get(k) for k in keep} if dp else None


def _mesh(chip_ids):
    from .mesh import Mesh
    return Mesh({"dp": list(chip_ids)})
