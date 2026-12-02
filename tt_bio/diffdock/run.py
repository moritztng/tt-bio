"""Running a list of docking jobs: the one place a pose is produced and written.

Two sampler paths meet here. ``--no_model`` is upstream's seed-conformer baseline, needs no
checkpoint and no device. The real path builds the complex graph, embeds the receptor with
ESM-2, randomises ``--samples`` starting poses, runs the reverse diffusion in
``tt_bio.diffdock.sampling``, ranks by confidence and writes upstream's layout. It reaches
the score network through ``tt_bio.diffdock.network.load``, the rollout's only seam; until
`dfd-parity`'s ``score_model`` lands that raises, and asking for the real sampler says so in
one line instead of failing somewhere inside a loader.

``--max_parallel_samples`` caps how many poses are scored in one device call, and halves
itself if the card refuses one. It is a memory knob and nothing else: it is applied to the
score function, where the poses are disjoint graphs and splitting them is bit-identical, and
not to the sampler, whose per-step noise is one draw over the whole batch -- chunking there
would be a different (equally valid) trajectory. See state/dfd/SAMPLING.md.

Failure isolation follows the input form (FEATURE-PLAN conflict 1): one complex on the
command line fails loudly with its reason, a CSV or a directory keeps going and writes
``failures.csv``, because one bad ligand must not end a 10,000-ligand screen.
"""

from __future__ import annotations

import logging
from pathlib import Path

from tt_bio.diffdock import checkpoints, network, output, seed_pose
from tt_bio.diffdock.job import DockJob, DockOptions

log = logging.getLogger("tt_bio.dock")


class SamplerUnavailable(RuntimeError):
    pass


class PoseRolloutFailed(RuntimeError):
    """Every sample of one complex failed in the rollout.

    One sample failing is counted and left out (`sampling.Rollout.failed`); losing all of
    them means there is no answer for this complex, which is a `failures.csv` row on a
    CSV or directory run and a loud error on a single complex -- the same split every other
    per-complex failure takes.
    """


def dock(jobs: list[DockJob], options: DockOptions, out_dir, *, cache=None,
         isolate: bool = False, download: bool = False, model=None,
         progress=None) -> dict:
    """Dock every job, writing upstream's layout under ``out_dir``. Returns a summary.

    Each docked complex carries ``failed_samples``: how many of its samples the rollout
    froze, which are not among the written poses.

    ``model`` is a network :func:`load_model` already built, which a fleet worker keeps
    across the complexes it is handed; without it this call loads its own.
    """
    out_dir = Path(out_dir).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    if model is None and not options.no_model:
        model = load_model(options, cache=cache, download=download)

    done, failures = [], []
    for job in jobs:
        try:
            written, n_failed = _dock_one(job, options, out_dir / job.name, cache=cache,
                                          model=model, progress=progress)
            done.append({"name": job.name, "files": [p.name for p in written],
                         "failed_samples": n_failed})
        except Exception as e:                       # noqa: BLE001 - reported, not swallowed
            if not isolate:
                raise
            log.warning("%s failed: %s", job.name, e)
            failures.append((job.name, f"{type(e).__name__}: {e}"))
            if len(failures) >= options.limit_failures:
                log.warning("stopping after %d failures (--limit_failures)", len(failures))
                break
    output.write_failures(out_dir, failures)
    return {"docked": done, "failed": failures, "out_dir": str(out_dir)}


def load_model(options: DockOptions, *, cache=None, download: bool = False):
    """The score network (and confidence model) ``options`` name, once for a whole screen."""
    # Resolve both checkpoints before the first complex: a missing weight file is not
    # a per-complex failure, and finding out after 9,999 rows is worse than before one.
    checkpoints.resolve("score", options.checkpoint, cache, download=download)
    if not options.no_confidence:
        checkpoints.resolve("confidence", options.confidence_checkpoint, cache,
                            download=download)
    # And the network itself once for the whole screen, not once per complex: 30 M
    # parameters, and a device path would otherwise re-open a card 10,000 times.
    try:
        return network.load(options, cache=cache, download=download)
    except network.ScoreNetworkUnavailable as e:
        raise SamplerUnavailable(str(e)) from e


def _dock_one(job: DockJob, options: DockOptions, write_dir: Path, *, cache=None,
              model=None, progress=None):
    emit = progress or (lambda _stage: None)
    emit("prepare")
    receptor = _receptor_structure(job, write_dir)
    if options.no_model:
        emit("sample")
        mol = seed_pose.load_ligand(job.ligand)
        centre = seed_pose.receptor_centre(receptor)
        poses = seed_pose.seed_poses(mol, centre, options, n=options.diffusion_samples)
        # The seed baseline writes no scores unless a confidence model is named outright:
        # `--no_model` is upstream's "no network at all" path and its output contract
        # (`confidence: null`) is dfd-cli's. Passing `--confidence_checkpoint` with it is
        # the one way to rank poses end to end on host torch before the rollout lands, and
        # it ranks seed conformers, which is a weak thing to rank -- the number it writes
        # is the confidence model's real output, not a docking result.
        confidences = None
        if options.confidence_checkpoint is not None:
            emit("score")
            poses, confidences = rank_poses(poses, mol, receptor, options, cache=cache,
                                            name=job.name)
        emit("save")
        return output.write_poses(write_dir, mol, poses, confidences=confidences), 0
    if progress is not None:
        return _sample_one(job, options, write_dir, receptor, model, cache=cache,
                           progress=emit)
    return _sample_one(job, options, write_dir, receptor, model, cache=cache)


def _sample_one(job: DockJob, options: DockOptions, write_dir: Path, receptor: Path,
                model, *, cache=None, progress=None):
    """The real path: build the graph, roll the diffusion out, rank, write.

    The score network arrives through :mod:`tt_bio.diffdock.network`, the rollout's only
    seam, so the host reference and the card path run this same function.
    """
    import torch

    from tt_bio.diffdock import (confidence_model, esm, input as dfd_input, neighbour_cap,
                                 sampling)

    emit = progress or (lambda _stage: None)

    spec = dfd_input.ComplexSpec(name=job.name, protein_path=str(receptor),
                                 ligand_description=job.ligand)
    chains = dfd_input.chain_sequences_for_embedding(receptor)
    # The receptor embedding runs wherever the score network runs: a host-reference network
    # keeps the whole dock on the CPU, the card path embeds on the card (D-dfd-input-5's
    # reuse rule - this is `tt-bio predict --model esmc`'s encoder, not a second ESM-2).
    embeddings = esm.receptor_embeddings(chains, on_device=getattr(model, "on_device", True),
                                         cache_dir=cache)
    graph = dfd_input.build_complex_graph(spec, seed=options.seed, receptor_path=receptor,
                                          lm_embeddings=embeddings,
                                          all_atoms=model.config.all_atoms)
    # Say so when this ligand is dense enough that upstream's torch_cluster graph would be
    # truncated and ours is not (D-dfd-trace-1). One `cdist` on a ligand, once per complex.
    neighbour_cap.check_ligand_graph(graph.ligand["pos"], model.config.lig_max_radius,
                                     label=job.name, on_input=True)

    cfg = _sampling_config(options)
    bounds = sampling.SigmaBounds.from_config(model.config)
    centre = None
    if options.pocket is not None:
        centre = torch.tensor(options.pocket, dtype=torch.float32) - graph.original_center[0]
    rot_edges = graph.ligand["edge_index"].T[graph.ligand["edge_mask"]]

    def draw():
        noise = sampling.Noise(seed=options.seed)
        start = sampling.randomize_position(
            graph.ligand["pos"], receptor_pos=graph.receptor["pos"],
            n_samples=options.diffusion_samples, cfg=cfg, bounds=bounds, noise=noise,
            edge_index=rot_edges, mask_rotate=graph.ligand["mask_rotate"],
            no_torsion=model.config.no_torsion, centre=centre)
        return start, noise

    emit("sample")
    rollout = _roll_out(model, graph, draw, cfg, bounds, options, rot_edges)

    from rdkit import Chem

    # The graph, and so every pose, is heavy-atom only; upstream writes the H-stripped mol.
    # Sanitised, as upstream's `RemoveHs(mol_pred)` is: `sanitize=False` leaves the aromatic
    # flags without kekulisation, and `SDWriter.write` kekulises, so every heteroaromatic
    # ligand raised `KekulizeException` AFTER the whole rollout had run and lost the complex
    # (5S8I_2LY, CNC(=O)c1scc2c1OCCO2).
    mol = Chem.RemoveHs(Chem.Mol(graph.mol))
    # A failed sample is not a pose the model produced, so it is neither scored against
    # the others nor written. Dropping it after the confidence pass rather than before keeps
    # that pass's batch, and so every healthy pose's logit, what it is on a clean run. Before
    # this a frozen sample far from the receptor took the confidence model's zero-edge path,
    # scored about -1.0 and ranked first (`state/dfd/COLLAPSE.md`).
    kept = (~rollout.failed).nonzero().flatten().tolist()
    n_failed = len(rollout.failed) - len(kept)
    if not kept:
        raise PoseRolloutFailed(
            f"{job.name}: all {n_failed} samples failed during the rollout, no pose written")
    if n_failed:
        log.warning("%s: %d of %d samples failed during the rollout and are not written",
                    job.name, n_failed, len(rollout.failed))
    poses = (rollout.poses + graph.original_center).numpy()[kept]
    if not options.no_confidence:
        emit("score")
    confidences = None if options.no_confidence else model.confidence(graph, rollout.poses)
    order = kept
    if confidences is not None:
        confidences = torch.as_tensor(confidences).flatten().float()[kept]
        # Same answer as the confidence model's own for a pose it cannot score: far below
        # any real logit, so it sorts last instead of disappearing. `isfinite`, not `isnan`:
        # an infinite logit would otherwise sort *first* (D-dfd-sampling-9).
        confidences = torch.where(torch.isfinite(confidences), confidences,
                                  torch.full_like(confidences, confidence_model.UNSCORABLE))
        rank = torch.argsort(confidences, descending=True, stable=True).tolist()
        order = [kept[i] for i in rank]
        poses, confidences = poses[rank], confidences[rank].tolist()
        log.info("%s: ranked %d poses, best confidence %.3f",
                 job.name, len(confidences), confidences[0])

    trajectories = None
    if options.save_trajectory and rollout.trajectory:
        frames = [(f + graph.original_center).numpy() for f in rollout.trajectory]
        trajectories = [output.trajectory_pdb(mol, [f[b] for f in frames]) for b in order]
    emit("save")
    return output.write_poses(write_dir, mol, poses, confidences=confidences,
                              trajectories=trajectories), n_failed


def _roll_out(model, graph, draw, cfg, bounds, options: DockOptions, rot_edges):
    """The reverse diffusion, on the card end to end when the network offers that.

    ``network.rollout`` keeps the poses and every edge feature on the card for all the steps
    and reads once. The stepped form below it calls the score function from the host each
    step, which on a card means uploading the edge features of every pose each time. The
    resident form takes the pose batch whole and keeps no intermediate frame, so a
    ``--batch_size`` under the pose count, ``--save_visualisation`` and a card that refuses
    the whole batch all run the stepped form. *draw* returns a fresh ``(start, noise)`` from
    the seed, so the fallback starts where the refused attempt did.
    """
    import torch

    from tt_bio.diffdock import chunking, sampling
    from tt_bio.size_limits import is_alloc_refusal

    start, noise = draw()
    resident = getattr(model, "rollout", None)
    if (resident is not None and not options.save_trajectory
            and options.max_parallel_samples >= start.shape[0]
            and bool(torch.isfinite(start).all())):
        try:
            return resident(graph, start, cfg, bounds, noise)
        except Exception as exc:  # noqa: BLE001 -- anything but a refusal is re-raised
            if not is_alloc_refusal(exc):
                raise
            log.warning("the card refused the %d-pose rollout in one piece; stepping it "
                        "from the host instead", start.shape[0])
            start, noise = draw()
    # The score function, not the sampler, is what the pose batch is chunked through: the
    # poses are disjoint graphs there, so the chunking is exact, while the sampler's per-step
    # noise is one draw over the whole batch and chunking it would be a different trajectory.
    n_torsions = 0 if model.config.no_torsion else len(graph.ligand["mask_rotate"])
    score_fn = chunking.chunked_score_fn(model.score_fn(graph), options.max_parallel_samples,
                                         n_torsions=n_torsions,
                                         reset=getattr(model, "drop_trace", None))
    return sampling.sample(
        score_fn, start, cfg=cfg, bounds=bounds, noise=noise, edge_index=rot_edges,
        mask_rotate=graph.ligand["mask_rotate"], no_torsion=model.config.no_torsion,
        crop_beyond_a=model.config.crop_beyond, trajectory=options.save_trajectory)


def _sampling_config(options: DockOptions):
    """The sampler's config from the CLI's options, recipe defaults underneath."""
    from tt_bio.diffdock import sampling

    return sampling.SamplingConfig.from_recipe(
        options.recipe,
        inference_steps=options.sampling_steps,
        actual_steps=options.actual_steps,
        samples_per_complex=options.diffusion_samples,
        no_final_step_noise=options.no_final_step_noise,
        initial_noise_std_proportion=options.initial_noise_std,
        choose_residue=options.init_at_residue,
        ode=options.sampler == "ode",
        no_random=options.deterministic,
        pocket_knowledge=options.pocket is not None,
        pocket_cutoff=options.pocket_radius,
    )


def rank_poses(poses, mol, receptor_path, options: DockOptions, *, cache=None,
               name: str = ""):
    """Order one complex's poses by the confidence network. Returns ``(poses, scores)``.

    This is the second network of DiffDock-L, and the reason `tt-bio dock` can report a
    top-1 pose at all: the sampler returns `--samples_per_complex` poses in no meaningful
    order, and ranking them is what turns that into an answer. `--no_confidence` keeps the
    sampling order and writes no scores, which is upstream's behaviour and the only path
    that needs neither the 19 MB checkpoint nor an ESM-2 pass.

    Frames: the poses arrive in the receptor's own coordinates. Both sides are centred on
    the receptor's CA centroid before the forward pass, as upstream's dataset does, and the
    returned poses are put back in the input frame -- the writer's job is to emit
    coordinates a viewer can overlay on the input PDB. The network reads positions only
    through edge vectors, so the centring moves no logit; it is there to keep this
    numerically on upstream's path rather than a translation away from it.
    """
    if options.no_confidence:
        return poses, None

    import numpy as np
    import torch

    from tt_bio.diffdock import confidence_model, esm, input as dfd_input
    from tt_bio.diffdock import ligand as dfd_ligand
    from tt_bio.diffdock import receptor as dfd_receptor
    from tt_bio.diffdock import structure

    ckpt, params = checkpoints.resolve("confidence", options.confidence_checkpoint, cache)
    model = confidence_model.load_checkpoint(ckpt, params.parent)

    struct = structure.parse_receptor(receptor_path)
    chains, _ = struct.chain_sequences()
    # The confidence checkpoint takes the same ESM-2 650M embedding the score network does
    # (its `lm_embedding_layer` is [ns, ns + 1280]); on this path it runs on host torch,
    # because the whole host rollout must work without a card.
    embeddings = esm.receptor_embeddings(chains, on_device=False)
    rec = dfd_receptor.build_receptor_graph(
        struct, lm_embeddings=embeddings, **dfd_input.CONFIDENCE_GRAPH)
    lig = dfd_ligand.build_ligand_graph(mol, remove_hs=True)

    centre = rec["pos"].mean(dim=0, keepdim=True)
    rec["pos"] = rec["pos"] - centre
    rec["atom"]["pos"] = rec["atom"]["pos"] - centre
    pos = torch.as_tensor(np.asarray(poses), dtype=torch.float32) - centre

    scores = confidence_model.score_poses(model, rec, lig, pos)
    ranked, scores = confidence_model.rank_poses(pos + centre, scores)
    log.info("%s: ranked %d poses, best confidence %.3f",
             name or "complex", len(scores), float(scores[0]))
    return ranked.numpy(), scores.numpy()


def _receptor_structure(job: DockJob, write_dir: Path) -> Path:
    """A structure on disk for this job's receptor, folding a bare sequence first.

    A sequence-only receptor is folded with tt-bio's own ESMFold2 rather than upstream's
    `esmfold_v1` import: same contract (a PDB in the complex's output directory), a better
    model, and it runs on the card (D-dfd-4's reuse rule applied to the folder).
    """
    if job.receptor_path is not None:
        path = Path(job.receptor_path).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"receptor {path} does not exist")
        return path
    raise SamplerUnavailable(
        f"{job.name}: folding a sequence-only receptor with esmfold2 needs a card and is "
        f"not wired on this branch; pass a receptor structure file")
