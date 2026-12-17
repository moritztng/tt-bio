"""End-to-end ESMFold2 parity: ttnn on-device pipeline vs the vendored torch reference.

Both paths share the *same* featurization (``ESMFold2InputBuilder.prepare_input``)
and the *same* language-model hidden states (computed once with the ttnn ESMC-6B
and passed to both ``forward``s via ``lm_hidden_states=``). That isolates the
ESMFold2 neural port under test -- inputs embedder, relpos, folding trunk (48 or
24 blocks), parcae recurrence, diffusion structure head, distogram + confidence
heads -- from the separately-validated ESMC-6B port (tests/test_esmc.py) and from
featurization. The torch reference is ``ESMFold2Model`` left unpatched; the test
path is the same model after ``patch_esmfold2`` (every learnable submodule -> ttnn).

Both samplers consume CPU ``torch`` random draws from the same globally-seeded
stream, so matching seeds provide a paired, shared-draw comparison. Each protein
is also folded at several seeds on both backends, giving three coordinate-metric
distributions -- reference-vs-reference (R), device-vs-device (D) and
device-vs-reference (X) -- summarized with the same statistical core
(`pharma_parity.summarize` / `noise_floor_verdict`) the rest of the parity
benchmark uses. Parity holds when X sits within max(R, D); the paired diagonal
shows whether matching random draws collapses the residual.

Reported per protein:
  * plddt_pcc / plddt_mae   -- per-residue confidence, the metric ESMFold ranks on
  * distogram_pcc, ptm      -- sampler-independent (computed once, first seed)
  * distogram_rel_l2        -- ||tt-ref||/||ref|| on distogram_logits, gated by
                              DISTOGRAM_REL_L2_MAX: PCC is scale-blind, so the
                              double-symmetrize bug (head received z+zT and
                              symmetrized again) scored distogram_pcc 0.9996.
                              rel_l2 was 1.09 with that bug, 0.05 without it.
  * kabsch_rmsd, coord_dm_pcc R/D/X distributions across the sampler seeds

Usage:
  PYTHONPATH=<worktree> TT_VISIBLE_DEVICES=1 \
    /home/ttuser/tt-bio-dev/env/bin/python scripts/esmfold2_e2e_parity.py \
      [--checkpoint esmfold2|esmfold2-fast] [--fast] [--proteins trpcage,gb1] \
      [--steps 20] [--loops 3] [--seeds 0,1,2] [--out /tmp/x.json] [--fixture_dir <dir>]

``--checkpoint`` names the tt-bio model id, the same vocabulary ``tt-bio predict --model``
uses, and the HF repo comes from the ``tt_bio.weights`` registry. It selects which released
checkpoint is folded: ``esmfold2`` (48-block trunk, MSA encoder) or ``esmfold2-fast``
(24-block, no MSA encoder). It is a different axis from ``--fast``, which is bf8 device
precision and leaves the checkpoint alone. Trunk depth is never hardcoded here: both the
reference and the ttnn port read it from the checkpoint config (``_spec()`` in
tt_bio/esmfold2_runtime.py), so one harness covers both depths.

With ``--fixture_dir`` (requires exactly one --proteins entry) the run also dumps a
committed reference-fixture tree (opendde schema): ``meta.json`` +
``ref_fp32/seed<N>.npz`` reference outputs + ``seed<N>/{meta.json,results.json,
structures/<target>.cif,device_seed<N>.npz}`` device outputs, and asserts the executed
sampler step count (requested 100 -> 68 after the sigma_max=256 schedule clip).
``--ref_fixture <dir>`` reads the reference folds back from such a tree instead of running
them, so a release only pays for the device side (a CPU fp32 fold of cdk2x2_512 takes ~47 min
per seed). The fixture's settings and checkpoint must match the run's, or the harness refuses.

The device model is built and folds under the lever set ``tt-bio predict`` uses for the same
checkpoint and mode (``esmfold2_runtime.fold_scope``), so the number is the one users get.
``TT_BIO_LEVERS`` overrides it, as it does for the serving path.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os

import torch

from pharma_parity import noise_floor_verdict, summarize

# Representative single-domain proteins (no MSA): short, medium, medium-long, a
# pharma-realistic length, and one disordered target. Hen egg-white lysozyme (L129) is the model antigen in antibody
# drug-discovery assays (HyHEL10-class complexes) and extends the leg past the L76 ubiquitin
# ceiling toward the 150-450 aa range pharma targets actually live in.
PROTEINS = {
    "trpcage": "NLYIQWLKDGGPSSGRPPPS",                                              # 20
    "gb1": "MTYKLILNGKTLKGETTTEAVDAATAEKVFKQYANDNGVDGEWTYDDATKTFTVTE",             # 56
    "ubiquitin": "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG",  # 76
    "lysozyme": ("KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWCNDG"
                 "RTPGSRNLCNIPCSALLSSDITASVNCAKKIVSDGNGMNAWVAWRNRCKGTDVQAWIRGCRL"),        # 129
    # Human alpha-synuclein (UniProt P37840): the textbook intrinsically disordered protein,
    # no folded core, and the target class ESMFold2.1's retrained confidence head is meant to
    # stop calling confident. It is here so a pLDDT leg can show that behaviour rather than
    # assert it: on a target with no structure to be confident about, a well-calibrated head
    # reports low pLDDT, and tt-bio has to track the reference down there as closely as it
    # does on an ordered target.
    "synuclein": ("MDVFMKGLSKAKEGVVAAAEKTKQGVAEAAGKTKEGVLYVGSKTKEGVVHGVATVAEKTKEQVTNVGGAVVT"
                  "GVTAVAQKTVEGAGSIAAATGFVKKDQLGKNEEGAPQEGILEDMPVDPDNEAYEMPSEEGYQDYEPEA"),   # 140
}

# A --proteins entry that is not in PROTEINS is looked up here: the fold fixtures the perf
# page's own cells are measured on. That lets the published target go through THIS harness
# instead of a second one, which is the only way a page number and a parity number can be
# compared without an unstated protocol difference between them.
PERF_FIXTURES = "perf/size512/fixtures"


def target_chains(name: str) -> list:
    """Canonical chain list for a harness target.

    Three ways to name one: a PROTEINS key, a path to any input YAML the CLI accepts
    (a cocrystal, a protein-DNA complex, a multimer), or a perf fold fixture by bare
    name. The file route goes through ``tt_bio.main._read_bio_chains``, the reader the
    CLI itself uses, so what this harness scores is what a user submits -- including the
    ligand and nucleic entries the old protein-only path dropped on the floor.
    """
    if name in PROTEINS:
        return [("A", PROTEINS[name], None, "protein", None)]
    from pathlib import Path

    from tt_bio.main import _read_bio_chains

    path = Path(name)
    if not path.exists():
        path = Path(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) \
            / PERF_FIXTURES / f"{name}.yaml"
    if not path.exists():
        raise SystemExit(f"unknown target {name!r}: not in {sorted(PROTEINS)}, not a file, "
                         f"and no {path}")
    chains = _read_bio_chains(path, what="esmfold2")
    if not chains:
        raise SystemExit(f"{path}: no sequences")
    return chains


def target_label(chains) -> str:
    """`107aa+SB3` / `107aa+24nt-dna` / `120aa` -- what the target is, in one result field.

    Residues and nucleotides are counted separately; summing them and calling the total "aa"
    reads as a longer protein than there is.
    """
    def _n(kind):
        return sum(len("".join(str(c[1]).split())) for c in chains if c[3] == kind)

    parts = [f"{_n('protein')}aa"]
    for na in ("dna", "rna"):
        if _n(na):
            parts.append(f"{_n(na)}nt-{na}")
    parts += [str(c[1])[4:] if str(c[1]).upper().startswith("CCD_") else "smiles"
              for c in chains if c[3] == "ligand"]
    return "+".join(parts)


# forward() kwargs that prepare_input supplies (extras are dropped by name).
_FORWARD_KEYS = {
    "token_index", "residue_index", "asym_id", "sym_id", "entity_id", "mol_type",
    "res_type", "token_bonds", "token_attention_mask", "ref_pos", "ref_element",
    "ref_charge", "ref_atom_name_chars", "ref_space_uid", "atom_attention_mask",
    "atom_to_token", "distogram_atom_idx", "deletion_mean", "msa", "has_deletion",
    "deletion_value", "msa_attention_mask", "input_ids",
}


def pcc(a, b) -> float:
    a, b = a.flatten().float(), b.flatten().float()
    return torch.corrcoef(torch.stack([a, b]))[0, 1].item()


def rel_l2(a, b) -> float:
    a, b = a.flatten().float(), b.flatten().float()
    return ((a - b).norm() / b.norm()).item()


# Hard bound on the distogram rel_l2 above: the only legitimate gap is bf16 device
# noise (0.053 measured on the trpcage leg); a re-symmetrizing head lands at ~0.9.
# 0.25 sits far from both.
DISTOGRAM_REL_L2_MAX = 0.25


# tt-bio model id -> released checkpoint. Where to load it from is read from the weights
# registry rather than written out again here, so `--checkpoint esmfold2-fast` and
# `tt-bio predict --model esmfold2-fast` cannot drift apart. The 2.1 ids resolve to a locally
# built directory rather than a hub repo, which is the registry's business, not this file's.
CHECKPOINTS = ("esmfold2", "esmfold2-fast", "esmfold2.1", "esmfold2.1-fast")


def checkpoint_repo(checkpoint: str) -> str:
    from tt_bio.weights import checkpoint_source
    return checkpoint_source(checkpoint)


def checkpoint_identity(repo: str, config, revision: str | None = None) -> dict:
    """What was actually loaded: repo, weight sha256, trunk depth, MSA encoder.

    The sha256 is the hub's own blob name for model.safetensors, read off the resolved cache
    entry, so it names the bytes this run folded instead of a literal that goes stale when the
    repo is re-uploaded. It is looked up at the pinned revision the model was loaded from: a
    cache whose refs/main points at a snapshot without weights reads no sha at main, which
    made the identity depend on the host. The name is the snapshot link's own target, one
    hop: a deduplicated cache (.108) points the repo blob on into a shared store whose file
    name is not the hub's, and following the whole chain read that name instead. Depth and
    MSA-encoder presence come from the checkpoint config."""
    sha = None
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(repo, "model.safetensors", revision=revision)
        if isinstance(hit, str):
            sha = os.path.basename(os.readlink(hit) if os.path.islink(hit) else hit)
    except Exception:
        pass
    blocks = config.folding_trunk.n_layers
    return {"repo": repo, "sha256": sha, "trunk_blocks": blocks,
            "msa_encoder": bool(getattr(config.msa_encoder, "enabled", True)),
            "version": f"{repo} sha256:{sha} ({blocks}-block release trunk)"}


def plddt_seed_block(ref_means, tt_means, seeds) -> dict:
    """Mean plDDT per seed on both backends, with the two numbers a cross-backend plDDT
    difference has to be read against: the reference's own seed-to-seed spread, and the
    same-seed backend difference. A single-seed plDDT gap between two backends is
    uninterpretable without the first, because the two samplers draw independent noise and
    part of any gap is which diffusion basin each landed in rather than arithmetic."""
    span = lambda v: max(v) - min(v)
    deltas = [abs(a - b) for a, b in zip(tt_means, ref_means)]
    return {"seeds": list(seeds), "ref": ref_means, "tt": tt_means,
            "ref_seed_spread": span(ref_means), "tt_seed_spread": span(tt_means),
            "same_seed_abs_delta": deltas, "mean_abs_delta": sum(deltas) / len(deltas)}


def dist_matrix(x):  # x: [n,3] -> [n,n]
    return torch.cdist(x.float(), x.float())


def build_features(chains, seed, device):
    """Featurize the canonical chain list through the same builder ``fold_complex`` uses."""
    from tt_bio._vendor.esm.models.esmfold2 import ESMFold2InputBuilder
    from tt_bio.esmfold2_runtime import build_spi

    builder = ESMFold2InputBuilder()
    feats, chain_infos = builder.prepare_input(build_spi(chains), seed=seed, device=device)
    return feats, chain_infos, builder


# prepare_input's mol_type encoding (prepare_input.MOL_TYPE_*): 0 protein, 1 RNA, 2 DNA,
# 3 non-polymer (ligand).
MOL_TYPE_PROTEIN, MOL_TYPE_LIGAND = 0, 3
POCKET_CONTACT_A = 4.5   # heavy-atom contact cut-off, the usual pocket-residue definition


def ligand_placement(ref_out, tt_out, feats):
    """Where the ligand sits -- the one thing every protein-only metric above is blind to.

    A cocrystal fold can score a perfect distogram PCC and a perfect pLDDT while parking
    the ligand in solvent, because both are dominated by the L**2 protein block. Two
    measures, and they answer different questions:

    * ``ligand_rmsd_protein_frame`` -- align device onto reference using the PROTEIN atoms
      only, then RMSD over the ligand atoms in that frame. This is device-vs-reference
      placement: it asks whether the port puts the ligand where the reference does,
      relative to the same protein, rather than whether the two structures happen to
      superpose overall.
    * ``min_contact_A`` / ``n_contacts`` per backend -- closest ligand-protein heavy-atom
      distance and how many protein atoms sit within 4.5 A of the ligand. Bound in a
      pocket is ~2.5-4 A with tens of contacts; adrift in solvent is a large minimum and
      no contacts. Reported for the reference too, so a reference that itself fails to
      dock cannot be read as a device defect.

    Returns {} when the input has no ligand.
    """
    mol = feats["mol_type"][0]
    a2t = feats["atom_to_token"][0]
    mask = feats["atom_attention_mask"][0] > 0.5
    lig_tok = (mol == MOL_TYPE_LIGAND).nonzero(as_tuple=True)[0]
    if lig_tok.numel() == 0:
        return {}
    prot_tok = (mol == MOL_TYPE_PROTEIN).nonzero(as_tuple=True)[0]
    lig = torch.isin(a2t, lig_tok) & mask
    prot = torch.isin(a2t, prot_tok) & mask

    import tt_bio.esmfold2 as E

    ref = ref_out["sample_atom_coords"][0].float()
    tt = tt_out["sample_atom_coords"][0].float()
    w = prot.float().unsqueeze(0)
    aligned = E._weighted_rigid_align(tt.unsqueeze(0), ref.unsqueeze(0), w, w)[0]
    lig_rmsd = (aligned[lig] - ref[lig]).pow(2).sum(-1).mean().sqrt().item()
    prot_rmsd = (aligned[prot] - ref[prot]).pow(2).sum(-1).mean().sqrt().item()

    def contacts(x):
        d = torch.cdist(x[lig], x[prot])
        return {"min_contact_A": round(d.min().item(), 3),
                "n_contacts": int((d < POCKET_CONTACT_A).any(dim=0).sum())}

    return {"n_ligand_atoms": int(lig.sum()), "n_protein_atoms": int(prot.sum()),
            "ligand_rmsd_protein_frame": lig_rmsd, "protein_rmsd_protein_frame": prot_rmsd,
            "ref": contacts(ref), "device": contacts(tt)}


def run_forward(model, feats, lm_hs, *, loops, steps, samples, seed=0):
    fwd = {k: v for k, v in feats.items() if k in _FORWARD_KEYS}
    torch.manual_seed(seed)  # seeds the (torch) diffusion sampler's global RNG
    with torch.no_grad():
        return model(**fwd, lm_hidden_states=lm_hs, num_loops=loops,
                     num_sampling_steps=steps, num_diffusion_samples=samples)


def load_ref_fixture(root, name, seeds, args, ckpt):
    """The reference folds a fixture tree recorded (see dump_fixture), as run_forward returns them."""
    from pathlib import Path

    import numpy as np
    root = Path(root)
    meta = json.loads((root / "meta.json").read_text())
    st = meta["settings"]
    want = {"recycling_cycles": args.loops, "requested_steps": args.steps,
            "checkpoint": ckpt["version"]}
    have = {k: st.get(k) for k in want}
    if have != want or meta["envelope"]["settings"]["target_id"] != name:
        raise SystemExit(f"{root}: fixture was folded with {have} on "
                         f"{meta['envelope']['settings']['target_id']!r}, this run asks for "
                         f"{want} on {name!r}; regenerate it with --fixture_dir")
    missing = sorted(set(seeds) - set(meta["seeds"]))
    if missing:
        raise SystemExit(f"{root}: no reference fold for seeds {missing} (has {meta['seeds']})")
    # A committed fixture may leave out distogram_logits (67 MB a seed at L=512); the run
    # then reports no distogram metrics rather than refusing.
    runs = {}
    for s in seeds:
        with np.load(root / "ref_fp32" / f"seed{s}.npz") as z:
            runs[s] = {k: torch.from_numpy(z[k]) for k in
                       ("sample_atom_coords", "plddt", "distogram_logits", "ptm") if k in z}
    return runs


def kabsch_rmsd(a_coords, b_coords, atom_mask):
    """RMSD (Angstrom) of a_coords onto b_coords after weighted rigid alignment.

    Reduced over REAL atoms only (atom_mask). sample_atom_coords carries padding
    atom slots the model emits at arbitrary, run-varying positions ~10 A out; they
    are not part of the structure. Averaging squared deviation over them swamps the
    real-atom RMSD and manufactures a spurious device-vs-reference gap (it inflates
    the cross-backend term more than the same-backend floor).
    """
    import tt_bio.esmfold2 as E
    a = a_coords.float(); b = b_coords.float()
    aligned = E._weighted_rigid_align(a.unsqueeze(0), b.unsqueeze(0), atom_mask, atom_mask)[0]
    m = atom_mask[0] > 0.5
    return (aligned[m] - b[m]).pow(2).sum(-1).mean().sqrt().item()


def pair_metrics(a, b, atom_mask):
    ac = a["sample_atom_coords"][0].float()
    bc = b["sample_atom_coords"][0].float()
    m = atom_mask[0] > 0.5  # score real atoms only (see kabsch_rmsd docstring)
    return (kabsch_rmsd(ac, bc, atom_mask),
            pcc(dist_matrix(ac[m]), dist_matrix(bc[m])))


def compare_multiseed(ref_runs: dict, tt_runs: dict, atom_mask, seeds):
    """R/D/X distributions plus the shared-draw same-seed diagonal."""
    r_rmsd, r_pcc = [], []
    for s1, s2 in itertools.combinations(seeds, 2):
        rmsd, p = pair_metrics(ref_runs[s1], ref_runs[s2], atom_mask)
        r_rmsd.append(rmsd); r_pcc.append(1 - p)
    d_rmsd, d_pcc = [], []
    for s1, s2 in itertools.combinations(seeds, 2):
        rmsd, p = pair_metrics(tt_runs[s1], tt_runs[s2], atom_mask)
        d_rmsd.append(rmsd); d_pcc.append(1 - p)
    x_rmsd, x_pcc = [], []
    for s1, s2 in itertools.product(seeds, seeds):
        rmsd, p = pair_metrics(tt_runs[s1], ref_runs[s2], atom_mask)
        x_rmsd.append(rmsd); x_pcc.append(1 - p)
    paired_rmsd, paired_pcc = [], []
    for seed in seeds:
        rmsd, p = pair_metrics(tt_runs[seed], ref_runs[seed], atom_mask)
        paired_rmsd.append(rmsd); paired_pcc.append(1 - p)

    def with_paired(verdict, paired):
        verdict["same_seed_cross"] = summarize(paired)
        verdict["same_seed_over_all_cross"] = (
            verdict["same_seed_cross"]["mean"] / verdict["cross"]["mean"]
        )
        return verdict

    return {
        "kabsch_rmsd": with_paired(
            noise_floor_verdict(x_rmsd, r_rmsd, d_rmsd, "kabsch_rmsd"), paired_rmsd),
        "coord_dm_1mpcc": with_paired(
            noise_floor_verdict(x_pcc, r_pcc, d_pcc, "1-coord_dm_pcc"), paired_pcc),
    }


def executed_step_count(ref_model, requested, cap=256.0):
    """Denoise steps the sampler actually runs for a requested count, computed with the
    vendored reference's own schedule code: karras(requested) clipped to sigma<=cap with the
    cap re-prepended (identical logic in the ttnn sampler, tt_bio/esmfold2.py). Requested 100
    -> 68 executed; requested 68 -> 46 (never pass 68 literally)."""
    import torch.nn.functional as F
    sampler = next(m for m in ref_model.modules() if hasattr(m, "inference_noise_schedule"))
    sched = sampler.inference_noise_schedule(requested)
    sched = sched[sched <= cap]
    sched = F.pad(sched, (1, 0), value=cap)
    return len(sched) - 1


def _seed_result(name, n_res, run, atom_mask):
    ptm = float(run["ptm"].float().mean())
    iptm_t = run.get("iptm")
    iptm = float(iptm_t.float().mean()) if iptm_t is not None else 0.0
    plddt = float(run["plddt"].float().mean())
    return {"id": name, "status": "ok", "plddt": plddt, "complex_plddt": plddt,
            "ptm": ptm, "iptm": iptm, "confidence_score": 0.8 * iptm + 0.2 * ptm,
            "n_residues": n_res, "n_atoms": int(atom_mask.sum()), "samples": 1}


def dump_fixture(fixture_dir, name, chains, feats, chain_infos, builder, ref_runs, tt_runs,
                 atom_mask, seeds, args, parity, n_steps_code, n_steps_device, ckpt):
    """Dump the opendde-schema fixture tree: meta.json + ref_fp32/ + seed<N>/ device legs."""
    from pathlib import Path
    import numpy as np
    import socket
    import subprocess
    git_head = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "unknown commit"
    shared_rng = os.environ.get("TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG") == "1"
    no_shared_rng = "off: the device sampler draws from its own generator, so a seed pairs " \
                    "the settings, not the noise"
    # Polymer residues only: a ligand chain's "sequence" is a CCD/SMILES spec.
    n_res = sum(len("".join(str(c[1]).split())) for c in chains if c[3] != "ligand")
    # A target named by file path cannot be a filename. Use its stem.
    stem = Path(name).stem if ("/" in name or name.endswith((".yaml", ".yml"))) else name
    root = Path(fixture_dir)
    if root.exists() and any(root.iterdir()):
        raise SystemExit(f"fixture dir {root} exists and is non-empty; refusing to overwrite")
    (root / "ref_fp32").mkdir(parents=True)

    def _npz(run):
        return dict(
            sample_atom_coords=run["sample_atom_coords"].float().cpu().numpy(),
            plddt=run["plddt"].float().cpu().numpy(),
            distogram_logits=run["distogram_logits"].float().cpu().numpy(),
            ptm=run["ptm"].float().cpu().numpy(),
            atom_mask=atom_mask.float().cpu().numpy(),
        )

    def _cif(run, out: Path):
        res = builder.decode(run, feats, chain_infos, num_diffusion_samples=1, complex_id=stem)
        if isinstance(res, list):
            res = res[0]
        out.write_text(res.complex.to_mmcif())

    (root / "ref_fp32" / "structures").mkdir(parents=True)
    for s in seeds:
        np.savez(root / "ref_fp32" / f"seed{s}.npz", **_npz(ref_runs[s]))
        # The reference structure, written too: for a co-fold the ligand's placement is
        # only readable from coordinates, and "the device put it somewhere else" and "the
        # reference never docked it either" are different findings.
        _cif(ref_runs[s], root / "ref_fp32" / "structures" / f"{stem}_seed{s}.cif")
    (root / "ref_fp32" / "results.json").write_text(json.dumps(
        [_seed_result(name, n_res, ref_runs[s], atom_mask) for s in seeds], indent=2))
    (root / "ref_fp32" / "meta.json").write_text(json.dumps({
        "reference_impl": "tt-bio vendored torch reference (Biohub/transformers fork f9a5a37, CPU fp32)",
        "dtype": "fp32", "seeds": seeds,
        "note": "shared ESMC hidden states: computed once with the ttnn ESMC-6B and injected "
                "into both forwards (lm_hidden_states=), so this leg isolates the ESMFold2 port",
    }, indent=2))

    for s in seeds:
        d = root / f"seed{s}"
        (d / "structures").mkdir(parents=True)
        np.savez(d / f"device_seed{s}.npz", **_npz(tt_runs[s]))
        _cif(tt_runs[s], d / "structures" / f"{stem}.cif")
        (d / "results.json").write_text(json.dumps(
            [_seed_result(name, n_res, tt_runs[s], atom_mask)], indent=2))
        (d / "meta.json").write_text(json.dumps({
            "seed": s, "backend": "ttnn (Tenstorrent Blackhole), production sampler path",
            "shared_rng": ("TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG=1 — device sampler draws "
                           "from the global CPU torch stream, seeded per seed before each "
                           "forward on both paths (paired shared-draw comparison)"
                           if shared_rng else no_shared_rng),
        }, indent=2))

    cmd = (("TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG=1 " if shared_rng else "") + "PYTHONPATH=$PWD "
           f"python3 scripts/esmfold2_e2e_parity.py --checkpoint {args.checkpoint} "
           f"--proteins {name} --loops {args.loops} "
           f"--steps {args.steps} --seeds {','.join(map(str, seeds))} "
           f"--fixture_dir {fixture_dir} --out <summary.json>")
    meta = {
        "command": cmd,
        "date": __import__("datetime").date.today().isoformat(),
        "model": args.checkpoint,
        "msa": "none (single-sequence; ESMFold2 is single-sequence by design, its MSA is optional)",
        "envelope": {
            "reference_commit": "Biohub/transformers fork f9a5a37 (vendored tt_bio/_vendor/esmfold2_hf)",
            "reference_impl": "tt-bio vendored torch reference (CPU fp32)",
            "reference_version": f"{ckpt['version']}, dtype fp32",
            "seeds": seeds,
            "settings": {
                "device_args": ["--single_sequence", "--recycling_steps", str(args.loops),
                                "--sampling_steps", str(args.steps), "--diffusion_samples", "1"],
                "model": args.checkpoint, "msa": "none", "target_id": name,
            },
        },
        "reference_commit": "Biohub/transformers fork f9a5a37 (vendored tt_bio/_vendor/esmfold2_hf)",
        "reference_impl": "tt-bio vendored torch reference (Biohub/transformers fork f9a5a37, CPU fp32)",
        "reference_version": ckpt["version"],
        "seeds": seeds,
        "settings": {
            "recycling_cycles": args.loops,
            "requested_steps": args.steps,
            "executed_steps": n_steps_code,
            "executed_steps_device_empirical": n_steps_device,
            "diffusion_samples": 1,
            "seeds": seeds,
            "single_sequence": True,
            "dtype": "fp32",
            "checkpoint": ckpt["version"],
            "target": f"{name} ({target_label(chains)})",
            "shared_rng": ("TT_BIO_ESMFOLD2_DIFFUSION_SHARED_RNG=1 (global CPU torch stream "
                           "seeded per seed on both paths)" if shared_rng else no_shared_rng),
            "lm_hidden_states": "shared: one ttnn ESMC-6B (biohub/ESMC-6B rev 45b0fa5d) forward injected into both paths",
            "rationale": "sample=1 isolates convergence (loops/steps) from best-of-N selection",
        },
        "parity": parity,
        "settings_tag": root.name,
        "invalidation_rule": "Regenerate this fixture ONLY when the pinned reference "
                             "commit/checkpoint or the settings above change. For any other "
                             "change (device seeds, device code, release tag) the fixture is "
                             "reused as-is and only the device side re-runs.",
        "provenance": f"Built on {socket.gethostname()} at tt-bio {git_head}. Parity numbers "
                      "in the parity field are the output of this harness's noise-floor "
                      "verdict (X within max(R,D)).",
    }
    (root / "meta.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote fixture tree to {root}", flush=True)


def conf_trunk_ab(tt_model, ref_model, feats, lm_hs, *, loops, steps, seed,
                  trunk_probe=False, z_sens=False, x_swap_pdb=None,
                  inputs_swap=False, ref_z=False, z_ref_out=None):
    """Paired A/B on the confidence head's 4-block pair trunk, device path only.

    Runs one device fold, capturing the confidence head's inputs (s_inputs, z, x_pred
    and the index tensors), then re-scores those SAME inputs twice: once with the ttnn
    pair trunk the port installs, once with the reference fp32 pair trunk from
    `ref_model`. Every other part of the head is already host fp32 on both legs, so the
    difference between the two mean plDDTs is exactly what the device pair trunk
    contributes, with zero fold-level sampler noise between the legs.

    No reference fold is needed, which is what makes this affordable at L512: a CPU
    fp32 reference fold of cdk2x2_512 takes ~47 min per seed.
    """
    head = tt_model.confidence_head
    dev_trunk, inner = head.folding_trunk, head.forward
    cap = {}

    def _capture(*a, **k):
        cap["a"], cap["k"] = a, k
        return inner(*a, **k)

    head.forward = _capture
    try:
        run = run_forward(tt_model, feats, lm_hs, loops=loops, steps=steps,
                          samples=1, seed=seed)
    finally:
        head.forward = inner
    if "k" not in cap:
        raise SystemExit("confidence head was never called: nothing to A/B")

    def _score(out):
        return {"plddt": float(out["plddt"].float().mean()),
                "ptm": float(out["ptm"].float().mean())}

    legs = {"fold": _score(run)}
    for tag, trunk in (("device_trunk", dev_trunk),
                       ("host_fp32_trunk", ref_model.confidence_head.folding_trunk)):
        head.folding_trunk = trunk
        try:
            legs[tag] = _score(inner(*cap["a"], **cap["k"]))
        finally:
            head.folding_trunk = dev_trunk
    legs["delta_plddt"] = legs["host_fp32_trunk"]["plddt"] - legs["device_trunk"]["plddt"]
    legs["delta_ptm"] = legs["host_fp32_trunk"]["ptm"] - legs["device_trunk"]["ptm"]
    z = cap["k"]["z"].float()
    legs["z_in"] = _pair_stats(z)
    if trunk_probe:
        legs["trunk_probe"] = trunk_bf16_probe(tt_model, ref_model, z)
    if z_sens:
        legs["z_sensitivity"] = z_plddt_sensitivity(head, inner, cap, dev_trunk)
        legs["x_pred_sensitivity"] = x_plddt_sensitivity(inner, cap)
    if x_swap_pdb:
        legs["x_swap"] = x_coord_swap(inner, cap,
                                      [q for q in x_swap_pdb.split(",") if q])
    if inputs_swap:
        legs["inputs_swap"] = embedder_input_swap(ref_model, inner, cap, feats)
    if ref_z:
        legs["ref_z_swap"] = reference_z_swap(ref_model, inner, cap, feats, lm_hs,
                                              loops=loops, steps=steps, seed=seed,
                                              z_ref_out=z_ref_out)
    return legs


def reference_z_swap(ref_model, inner, cap, feats, lm_hs, *, loops, steps, seed,
                     z_ref_out=None) -> dict:
    """The reference's own trunk pair state, substituted into the device fold's head.

    `z` is the one confidence-head input that cannot be reproduced without running the
    reference trunk, and probing it with random directions only bounds the head's sensitivity
    to random error, not to the port's own error direction. This runs the reference forward
    with its diffusion sampler stubbed out to return the device's coordinates, so the cost is
    the trunk recurrence and not the sampler: the reference's `z` arrives without paying for a
    full reference fold.

    The reference head's output on (reference z, device coordinates) is reported too, which is
    the same comparison run on the reference's own code path rather than the port's.
    """
    orig_sample = ref_model.structure_head.sample
    x_dev = cap["k"]["x_pred"]
    ref_cap = {}

    def _stub_sample(*a, **k):
        return {"sample_atom_coords": x_dev}

    inner_ref = ref_model.confidence_head.forward

    def _cap_ref(*a, **k):
        ref_cap["a"], ref_cap["k"] = a, k
        return inner_ref(*a, **k)

    ref_model.structure_head.sample = _stub_sample
    ref_model.confidence_head.forward = _cap_ref
    try:
        run_ref = run_forward(ref_model, feats, lm_hs, loops=loops, steps=steps,
                              samples=1, seed=seed)
    finally:
        ref_model.structure_head.sample = orig_sample
        ref_model.confidence_head.forward = inner_ref
    if "k" not in ref_cap:
        raise SystemExit("reference confidence head was never called")

    z_ref = ref_cap["k"]["z"]
    z_dev = cap["k"]["z"]
    out = {"baseline": {"plddt": float(inner(*cap["a"], **cap["k"])["plddt"].float().mean())},
           "reference_head_on_reference_z": {
               "plddt": float(run_ref["plddt"].float().mean()),
               "ptm": float(run_ref["ptm"].float().mean())},
           "z_rel_l2_device_vs_reference": rel_l2(z_dev, z_ref),
           "z_ref_stats": _pair_stats(z_ref), "z_dev_stats": _pair_stats(z_dev)}
    res = inner(*cap["a"], **dict(cap["k"], z=z_ref.to(z_dev.dtype)))
    out["device_head_on_reference_z"] = {
        "plddt": float(res["plddt"].float().mean()),
        "ptm": float(res["ptm"].float().mean())}

    # The reference trunk pass is the one expensive thing here, so keep its output. A later
    # pass that wants another combination of inputs reloads this instead of recomputing it.
    if z_ref_out:
        import numpy as np
        np.savez(z_ref_out, z_ref=z_ref.float().cpu().numpy(),
                 z_dev=z_dev.float().cpu().numpy(),
                 x_dev=x_dev.float().cpu().numpy())
        out["z_ref_saved"] = z_ref_out
    return out


def reference_embedder_inputs(ref_model, feats):
    """`x_inputs`, the relpos encoding and the token-bonds encoding, from the reference on CPU.

    These three depend only on the shared featurization, not on the trunk and not on the
    sampler, so the reference's versions cost one small forward. That is what makes them
    swappable without the ~47 min a full CPU reference fold costs at L512. The preamble mirrors
    `ESMFold2Model.forward` exactly, including the MSA branch for `profile`, because a different
    `profile` would make the comparison meaningless rather than merely noisy.
    """
    import torch.nn.functional as F
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import (
        CHAR_VOCAB_SIZE, MAX_ATOMIC_NUMBER, NUM_RES_TYPES)

    f = feats
    tok_mask, atm_mask, res_type = (
        f["token_attention_mask"], f["atom_attention_mask"], f["res_type"])
    if res_type.dim() == 2:
        res_type_oh = F.one_hot(res_type.long(), num_classes=NUM_RES_TYPES).float()
        res_type_oh = res_type_oh * tok_mask.unsqueeze(-1).float()
    else:
        res_type_oh = res_type.float()

    msa, msa_mask = f.get("msa"), f.get("msa_attention_mask")
    if msa is not None:
        oh = F.one_hot(msa.long(), num_classes=NUM_RES_TYPES).float()
        if msa_mask is not None:
            oh = oh * msa_mask.float().unsqueeze(-1)
            profile = oh.sum(dim=1) / msa_mask.float().sum(dim=1).clamp(min=1).unsqueeze(-1)
        else:
            profile = oh.mean(dim=1)
    else:
        profile = res_type_oh

    deletion_mean = f.get("deletion_mean")
    if deletion_mean is None:
        deletion_mean = torch.zeros(res_type.shape[0], res_type.shape[1])

    atm_mask_f = atm_mask.float()
    element_oh = F.one_hot(f["ref_element"].long(),
                           num_classes=MAX_ATOMIC_NUMBER).float() * atm_mask_f.unsqueeze(-1)
    names_oh = F.one_hot(f["ref_atom_name_chars"].long(), num_classes=CHAR_VOCAB_SIZE).float()
    names_oh = names_oh * atm_mask_f.unsqueeze(-1).unsqueeze(-1)

    x_inputs = ref_model.inputs_embedder(
        aatype=res_type_oh, profile=profile.float(), deletion_mean=deletion_mean.float(),
        ref_pos=f["ref_pos"], atom_attention_mask=atm_mask,
        ref_space_uid=f["ref_space_uid"], ref_charge=f["ref_charge"],
        ref_element=element_oh, ref_atom_name_chars=names_oh,
        atom_to_token=f["atom_to_token"] * atm_mask.long())
    relpos = ref_model.rel_pos(
        residue_index=f["residue_index"], asym_id=f["asym_id"], sym_id=f["sym_id"],
        entity_id=f["entity_id"], token_index=f["token_index"])
    bonds = ref_model.token_bonds(f["token_bonds"].float())
    return x_inputs, relpos, bonds


def embedder_input_swap(ref_model, inner, cap, feats) -> dict:
    """Re-score the confidence head with the reference's embedder inputs substituted in.

    After `z` and `x_pred` are both cleared, `s_inputs`, the relpos encoding and the
    token-bonds encoding are the only device-produced inputs the head has left.
    """
    x_inputs, relpos, bonds = reference_embedder_inputs(ref_model, feats)
    have = {"s_inputs": x_inputs, "relative_position_encoding": relpos,
            "token_bonds_encoding": bonds}
    out = {"baseline": {"plddt": float(inner(*cap["a"], **cap["k"])["plddt"].float().mean())},
           "rel_l2_device_vs_reference": {
               k: rel_l2(cap["k"][k], v.to(cap["k"][k].dtype)) for k, v in have.items()}}
    for name, keys in (("s_inputs", ["s_inputs"]),
                       ("relpos", ["relative_position_encoding"]),
                       ("token_bonds", ["token_bonds_encoding"]),
                       ("all_three", list(have))):
        k = dict(cap["k"], **{q: have[q].to(cap["k"][q].dtype) for q in keys})
        res = inner(*cap["a"], **k)
        out[name] = {"plddt": float(res["plddt"].float().mean()),
                     "ptm": float(res["ptm"].float().mean())}
    return out


def read_pdb_rep(path):
    """Representative-atom coordinates in residue order, as [1, n_res, 3].

    ESMFold2's representative atom is CB, with CA only as the glycine fallback
    (`compute_representative_atoms` in the vendored featurization). Reading CA for every
    residue instead gives a chain whose consecutive spacing is 3.84 A where the model's is
    5.45 A, and the confidence head then scores a CA-CA distance map against weights trained
    on CB-CB: mean plDDT reads ~0.65 on a structure that is actually fine.
    """
    per_res = {}
    for l in open(path):
        if not l.startswith("ATOM"):
            continue
        name = l[12:16].strip()
        if name not in ("CA", "CB"):
            continue
        key = (l[21], int(l[22:26]), l[26])
        xyz = (float(l[30:38]), float(l[38:46]), float(l[46:54]))
        d = per_res.setdefault(key, {})
        d[name] = xyz
    order = sorted(per_res, key=lambda k: (k[0], k[1], k[2]))
    xyz = [per_res[k].get("CB", per_res[k].get("CA")) for k in order]
    if any(v is None for v in xyz):
        raise SystemExit(f"{path}: a residue has neither CB nor CA")
    return torch.tensor(xyz, dtype=torch.float32).unsqueeze(0)


def x_coord_swap(inner, cap, pdbs) -> dict:
    """Re-score the confidence head with another backend's coordinates substituted in.

    `x_pred` reaches the head only through `gather_rep_atom_coords` -> `cdist` -> 1.25 A
    distance bins, so writing foreign coordinates into the representative-atom slots swaps the
    entire coordinate channel and touches nothing else. `cdist` is invariant to rigid motion,
    so no superposition is needed and none is done: the substituted structure is compared to
    itself, exactly as the head would compare a native one.

    This is the experiment that replaces the extrapolation from a random-displacement slope. A
    reference fold would cost ~47 min per seed on CPU; a published reference structure costs
    nothing.
    """
    x0 = cap["k"]["x_pred"]
    rep = cap["k"]["distogram_atom_idx"].long()

    def _score_with(ca):
        xs = x0.float().clone()
        flat = xs.reshape(-1, xs.shape[-2], 3) if xs.ndim == 4 else xs
        flat[0].index_copy_(0, rep[0], ca[0].to(flat.dtype))
        res = inner(*cap["a"], **dict(cap["k"], x_pred=xs.to(x0.dtype)))
        return {"plddt": float(res["plddt"].float().mean()),
                "ptm": float(res["ptm"].float().mean())}

    # The device fold's own representative-atom coordinates, gathered exactly as the head
    # gathers them. Everything else is measured against these.
    dev_ca = torch.gather(
        x0.float().reshape(-1, x0.shape[-2], 3) if x0.ndim == 4 else x0.float(),
        1, rep.unsqueeze(-1).expand(-1, -1, 3))

    out = {"baseline": {"plddt": float(inner(*cap["a"], **cap["k"])["plddt"].float().mean())},
           "device_rep_chain": _ca_chain_stats(dev_ca)}

    # Negative controls on the substitution path itself. `identity` writes the device's own
    # gathered coordinates back through index_copy_; `rigid` writes them back rotated and
    # translated. Both must reproduce the baseline, the first because it is a no-op and the
    # second because the head reaches x_pred only through cdist. If either moves, the mapping
    # from PDB residue order to token order is what is being measured, not the coordinates.
    out["identity"] = _score_with(dev_ca)
    q, _ = torch.linalg.qr(torch.randn(3, 3, generator=torch.Generator().manual_seed(1)))
    if torch.det(q) < 0:
        q[:, 0] = -q[:, 0]
    out["rigid"] = _score_with(dev_ca @ q + torch.tensor([13.0, -7.0, 41.0]))

    # Coherent isotropic rescale about the centroid. The device fold is measured 0.17 % tighter
    # than the reference in CA-CA spacing, and a uniform scale is the cheapest test of whether a
    # systematic offset of that size costs confidence, which random displacement cannot price.
    cen = dev_ca[0].mean(0)
    out["scale"] = {f"{f:.4f}": _score_with((dev_ca - cen) * f + cen)
                    for f in (0.995, 0.998, 1.0, 1.0017, 1.002, 1.005)}

    dev_spacing = out["device_rep_chain"]["consecutive_median"]
    for path in pdbs:
        ca = read_pdb_rep(path)
        if ca.shape[1] != rep.shape[1]:
            raise SystemExit(f"{path}: {ca.shape[1]} residues but {rep.shape[1]} tokens")
        got = _ca_chain_stats(ca)["consecutive_median"]
        if abs(got - dev_spacing) > 0.5:
            raise SystemExit(
                f"{path}: substituted chain has {got:.2f} A consecutive spacing against the "
                f"device's {dev_spacing:.2f} A. That is a different atom, not a different "
                "structure, and the head would score a distance map it was not trained on.")
        leg = _score_with(ca)
        leg["rep_chain"] = _ca_chain_stats(ca)
        leg["rep_kabsch_rmsd_vs_device"] = _ca_kabsch(ca, dev_ca)
        out[path.split("/")[-1]] = leg
    return out


def _ca_chain_stats(ca) -> dict:
    """Consecutive representative-atom spacing: ~3.8 A means these are a protein backbone in
    residue order, which is what makes a token-order substitution meaningful."""
    d = (ca[0, 1:] - ca[0, :-1]).norm(dim=-1)
    return {"consecutive_mean": float(d.mean()), "consecutive_median": float(d.median()),
            "radius_of_gyration": float((ca[0] - ca[0].mean(0)).norm(dim=-1).pow(2).mean().sqrt())}


def _ca_kabsch(a, b) -> float:
    """RMSD of a onto b after rigid superposition, representative atoms only."""
    a, b = a[0].float(), b[0].float()
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, _, vt = torch.linalg.svd(ac.T @ bc)
    d = torch.sign(torch.det(u @ vt))
    su = torch.diag(torch.tensor([1.0, 1.0, d]))
    r = u @ su @ vt
    return float((ac @ r - bc).pow(2).sum(-1).mean().sqrt())


def x_plddt_sensitivity(inner, cap, rms_a=(0.25, 0.5, 1.0, 2.0)) -> dict:
    """d(mean plDDT) / d(coordinate displacement), pair state and s_inputs held fixed.

    `x_pred` reaches the confidence head only through 1.25 A-wide binned representative-atom
    distances, so this reads how much confidence a given amount of structural difference costs.
    Displacements are isotropic Gaussian per atom, quoted as RMS Angstrom, which is the same
    unit the harness's Kabsch numbers are in.
    """
    x0 = cap["k"]["x_pred"]
    out = {}
    for r in rms_a:
        g = torch.Generator().manual_seed(0)
        d = torch.randn(x0.shape, generator=g, dtype=torch.float32) * (r / 3.0 ** 0.5)
        k = dict(cap["k"], x_pred=(x0.float() + d).to(x0.dtype))
        res = inner(*cap["a"], **k)
        out[f"rms_{r}A"] = {"plddt": float(res["plddt"].float().mean()),
                            "ptm": float(res["ptm"].float().mean())}
    return out


def z_plddt_sensitivity(head, inner, cap, dev_trunk, rels=(0.01, 0.03, 0.125)) -> dict:
    """d(mean plDDT) / d(relative error in the trunk pair state), same head, same x_pred.

    Perturbs the captured `z` multiplicatively (`z * (1 + r*u)`, `u ~ N(0,1)`), which is the
    shape bf16 arithmetic error actually has: relative, not additive. Everything else the head
    consumes is held fixed, so this reads the z -> plDDT channel on its own and answers whether
    a checkpoint's confidence readout amplifies pair-state error or absorbs it.

    The perturbation is a random direction, not the port's own error direction, so read the
    slope as a magnitude, not a prediction of the sign of any single run.
    """
    z0 = cap["k"]["z"]
    out = {}
    head.folding_trunk = dev_trunk
    try:
        for r in rels:
            g = torch.Generator().manual_seed(0)
            u = torch.randn(z0.shape, generator=g, dtype=torch.float32)
            zp = (z0.float() * (1.0 + r * u)).to(z0.dtype)
            k = dict(cap["k"], z=zp)
            res = inner(*cap["a"], **k)
            out[f"rel_{r}"] = {"z_rel_l2": rel_l2(zp, z0),
                               "plddt": float(res["plddt"].float().mean()),
                               "ptm": float(res["ptm"].float().mean())}
    finally:
        head.folding_trunk = dev_trunk
    return out


def _pair_stats(z) -> dict:
    """Magnitude profile of a pair tensor, and what bf16 storage costs at that scale.

    `ulp_at_absmax` is the bf16 spacing at the largest entry: a residual update smaller
    than half of it is lost outright when the pair state is stored in bf16.
    """
    import math
    a = z.float().abs().flatten()
    absmax = float(a.max())
    # torch.quantile caps at ~16M elements; a [1,512,512,256] pair is 67M, so read the
    # quantiles off a deterministic stride-4 subsample (absmax below is exact).
    sub = a[::4] if a.numel() > 16_000_000 else a
    q = [float(v) for v in sub.quantile(torch.tensor([0.5, 0.99, 0.9999]))]
    ulp = 2.0 ** (math.floor(math.log2(absmax)) - 7) if absmax > 0 else 0.0
    return {"rms": float(z.float().pow(2).mean().sqrt()), "absmax": absmax,
            "p50": q[0], "p99": q[1], "p9999": q[2],
            "frac_above_256": float((a > 256).float().mean()),
            "bf16_ulp_at_absmax": ulp}


def trunk_bf16_probe(tt_model, ref_model, z) -> dict:
    """One trunk pass over the same pair tensor, three ways, to price bf16 pair storage.

    * `device`: the ttnn trunk, whose pair state lives in bf16 between blocks.
    * `host_fp32`: the reference trunk, fp32 throughout (the parity target).
    * `host_bf16_state`: the reference trunk in fp32 arithmetic, but with the pair state
      rounded to bf16 after every block, i.e. the device's storage precision and nothing
      else.

    If `host_bf16_state` reproduces `device`'s error against `host_fp32`, the port's pair
    divergence is bf16 pair storage rather than any op's arithmetic.
    """
    ftw = tt_model.folding_trunk.m          # _Adapter.m -> E.FoldingTrunk (torch in/out)
    ref_trunk = ref_model.folding_trunk     # torch fp32 FoldingTrunk, same weights
    z = z.float()

    out_dev = ftw(z).float()
    out_ref = ref_trunk(z.clone()).float()

    cur = z.clone()
    for block in ref_trunk.blocks:
        cur = block(cur).float().to(torch.bfloat16).float()
    out_bf16 = cur

    return {"n_blocks": len(ref_trunk.blocks),
            "device_vs_host_fp32_rel_l2": rel_l2(out_dev, out_ref),
            "host_bf16_state_vs_host_fp32_rel_l2": rel_l2(out_bf16, out_ref),
            "device_vs_host_bf16_state_rel_l2": rel_l2(out_dev, out_bf16),
            "out_host_fp32": _pair_stats(out_ref),
            "out_device": _pair_stats(out_dev)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--proteins", default="trpcage,gb1,ubiquitin",
                    help="comma-separated targets: PROTEINS keys, or a perf fold fixture "
                         "name such as cdk2x2_512")
    ap.add_argument("--steps", type=int, default=20)
    ap.add_argument("--loops", type=int, default=3)
    ap.add_argument("--seeds", default="0,1,2", help="comma-separated sampler seeds, run on both backends")
    ap.add_argument("--feature_seed", type=int, default=7, help="seed for featurization (not the sampler)")
    ap.add_argument("--checkpoint", default="esmfold2", choices=CHECKPOINTS,
                    help="which released checkpoint to fold: esmfold2 (48-block trunk), "
                         "esmfold2-fast (24-block, no MSA encoder), or their esmfold2.1 "
                         "counterparts (same architecture, retrained confidence head). "
                         "Resolved through tt_bio.weights. Not to be confused with --fast, "
                         "which is device precision and leaves the checkpoint alone.")
    ap.add_argument("--esmfold2_repo", default=None,
                    help="fold this HF repo instead of the one --checkpoint resolves to "
                         "(unreleased weights); provenance in the output still records it")
    ap.add_argument("--esmc_repo", default="biohub/ESMC-6B")
    ap.add_argument("--out", default="/tmp/ef2_parity/summary.json")
    ap.add_argument("--z_ref_out", default=None,
                    help="with --ref_z, save the reference pair state to this .npz so a later "
                         "pass can reuse it instead of re-running the reference trunk")
    ap.add_argument("--ref_z", action="store_true",
                    help="with --conf_ab, run the reference trunk (sampler stubbed to the "
                         "device's coordinates) and substitute the reference's pair state "
                         "into the device fold's confidence head")
    ap.add_argument("--inputs_swap", action="store_true",
                    help="with --conf_ab, substitute the reference's s_inputs / relpos / "
                         "token-bonds encodings into the device fold's confidence head")
    ap.add_argument("--x_swap_pdb", default=None,
                    help="with --conf_ab, comma-separated PDBs whose CA coordinates replace the "
                         "device fold's in the confidence head, swapping the whole coordinate "
                         "channel against a published reference structure")
    ap.add_argument("--z_sens", action="store_true",
                    help="with --conf_ab, measure how far mean plDDT moves per unit of "
                         "relative error in the trunk pair state, holding x_pred fixed")
    ap.add_argument("--trunk_probe", action="store_true",
                    help="with --conf_ab, also price bf16 pair storage: one trunk pass over "
                         "the captured pair tensor on device, on host fp32, and on host fp32 "
                         "with the pair state rounded to bf16 between blocks")
    ap.add_argument("--conf_ab", action="store_true",
                    help="device-only paired A/B of the confidence head's pair trunk "
                         "(ttnn vs reference fp32) on identical captured inputs; skips "
                         "the reference fold, so no parity verdict is produced")
    ap.add_argument("--fixture_dir", default=None,
                    help="dump a committed fixture tree here (requires exactly one protein)")
    ap.add_argument("--ref_fixture", default=None,
                    help="read the reference folds from this fixture tree instead of running "
                         "them (requires exactly one protein)")
    args = ap.parse_args()

    torch.set_grad_enabled(False)
    from tt_bio import tenstorrent
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2 import ESMFold2Model
    from tt_bio._vendor.esmfold2_hf.modeling_esmfold2_common import compute_lm_hidden_states
    from tt_bio.esmfold2_runtime import _ESMCAdapter, fold_levers, fold_scope, patch_esmfold2

    names = [n.strip() for n in args.proteins.split(",") if n.strip()]
    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if (args.fixture_dir or args.ref_fixture) and len(names) != 1:
        raise SystemExit("--fixture_dir and --ref_fixture require exactly one --proteins entry")
    if args.fixture_dir and args.ref_fixture:
        raise SystemExit("--fixture_dir records reference folds that --ref_fixture would skip")

    # Empirical device-side executed-step counter: capture the sampler's own n_steps via
    # its progress hook on the first device forward.
    import tt_bio.esmfold2 as E
    _seen, _orig_report = {}, E.report_progress

    def _report(stage, step=0, total=0):
        if stage == "diffusion" and total and "n_steps" not in _seen:
            _seen["n_steps"] = total
        return _orig_report(stage, step, total)
    E.report_progress = _report

    # The adapter picks the 6B's weight format from its own `fast` at preload, as production does:
    # without it the LM loads in bf16 (~12.8 GB) and the trunk build OOMs a 12 GiB Wormhole chip.
    tenstorrent.set_fast_mode(args.fast)
    # Shared ttnn ESMC-6B (loaded once): produces the LM hidden states fed to BOTH paths.
    esmc = _ESMCAdapter(args.esmc_repo, persistent=True, fast=args.fast)
    esmc.preload()

    # Torch reference model (unpatched). Real ESMFold2 weights, no CPU ESMC (we
    # inject shared LM states instead).
    from tt_bio.weights import hf_revision
    repo = args.esmfold2_repo or checkpoint_repo(args.checkpoint)
    revision = hf_revision(repo)
    print(f"loading torch reference model ({args.checkpoint} -> {repo}"
          f"{f' @ {revision}' if revision else ''}) ...", flush=True)
    ref_model = ESMFold2Model.from_pretrained(repo, load_esmc=False, revision=revision).eval()
    ckpt = checkpoint_identity(repo, ref_model.config, revision)
    print(f"checkpoint: {ckpt['version']}, msa_encoder={ckpt['msa_encoder']}", flush=True)

    n_steps_code = executed_step_count(ref_model, args.steps)
    print(f"requested steps={args.steps} -> executed={n_steps_code} (sigma_max=256 clip)",
          flush=True)

    # ttnn model: same weights, every submodule swapped to ttnn.
    levers = fold_levers(args.fast)
    print(f"loading ttnn model (fast={args.fast}, levers={levers}) ...", flush=True)
    tt_model = ESMFold2Model.from_pretrained(repo, load_esmc=False, revision=revision).eval()
    # Built and folded under the set `predict` uses: some levers are read at build, the rest at run.
    with fold_scope(args.fast):
        patch_esmfold2(tt_model, esmc_repo=args.esmc_repo, fast=args.fast)
    tt_model._esmc = esmc  # reuse the already-loaded ESMC (LM states are passed in anyway)

    results = []
    for name in names:
        chains = target_chains(name)
        label = target_label(chains)
        feats, chain_infos, builder = build_features(chains, args.feature_seed, ref_model.device)
        # L is the TOKEN axis, not the residue count: a ligand contributes one token per
        # heavy atom, so a 107 aa + SB3 cocrystal runs 107+27 tokens through the trunk.
        seq_len = int(feats["token_index"].shape[-1])
        print(f"\n=== {name} ({label}, L={seq_len} tokens), seeds={seeds} ===", flush=True)
        lm_hs = compute_lm_hidden_states(
            esmc, feats["input_ids"], feats["asym_id"], feats["residue_index"],
            feats["mol_type"], feats["token_attention_mask"])
        atom_mask = feats["atom_attention_mask"].float()
        if atom_mask.dim() == 1:
            atom_mask = atom_mask.unsqueeze(0)

        if args.conf_ab:
            with fold_scope(args.fast):
                ab = conf_trunk_ab(tt_model, ref_model, feats, lm_hs, loops=args.loops,
                                   steps=args.steps, seed=seeds[0],
                                   trunk_probe=args.trunk_probe, z_sens=args.z_sens,
                                   x_swap_pdb=args.x_swap_pdb,
                                   inputs_swap=args.inputs_swap, ref_z=args.ref_z,
                                   z_ref_out=args.z_ref_out)
            ab = dict(protein=name, target=label, L=seq_len, seed=seeds[0],
                      checkpoint=args.checkpoint,
                      trunk_blocks=ckpt["trunk_blocks"], **ab)
            results.append(ab)
            print(json.dumps(ab, indent=2), flush=True)
            continue

        ref_runs = (load_ref_fixture(args.ref_fixture, name, seeds, args, ckpt)
                    if args.ref_fixture else {})
        tt_runs = {}
        for s in seeds:
            if s not in ref_runs:
                print(f"  ref seed={s} ...", flush=True)
                ref_runs[s] = run_forward(ref_model, feats, lm_hs, loops=args.loops, steps=args.steps, samples=1, seed=s)
            print(f"  device seed={s} ...", flush=True)
            with fold_scope(args.fast):
                tt_runs[s] = run_forward(tt_model, feats, lm_hs, loops=args.loops, steps=args.steps, samples=1, seed=s)

        base_ref, base_tt = ref_runs[seeds[0]], tt_runs[seeds[0]]
        verdicts = compare_multiseed(ref_runs, tt_runs, atom_mask, seeds)
        has_dg = "distogram_logits" in base_ref
        dg_rel = rel_l2(base_tt["distogram_logits"], base_ref["distogram_logits"]) if has_dg else None
        plddt_means = plddt_seed_block(
            [float(ref_runs[s]["plddt"].float().mean()) for s in seeds],
            [float(tt_runs[s]["plddt"].float().mean()) for s in seeds], seeds)
        m = dict(
            protein=name, target=label, L=seq_len, n_seeds=len(seeds),
            # What the input asked for, next to what the fold produced: a reader that has
            # both can tell a target with no ligand from a ligand that went missing.
            n_ligand_chains=sum(1 for c in chains if c[3] == "ligand"),
            checkpoint=args.checkpoint, trunk_blocks=ckpt["trunk_blocks"], levers=levers,
            fast=bool(args.fast),
            ref_source=args.ref_fixture or "folded in this run",
            plddt_mean=plddt_means,
            plddt_pcc=pcc(base_tt["plddt"], base_ref["plddt"]),
            plddt_mae=(base_tt["plddt"].float() - base_ref["plddt"].float()).abs().mean().item(),
            distogram_pcc=(pcc(base_tt["distogram_logits"], base_ref["distogram_logits"])
                           if has_dg else None),
            distogram_rel_l2=dg_rel,
            ptm_tt=float(base_tt["ptm"].mean()), ptm_ref=float(base_ref["ptm"].mean()),
            **verdicts,
        )
        placement = ligand_placement(base_ref, base_tt, feats)
        if placement:
            m["ligand"] = placement
        results.append(m)
        print(json.dumps(m, indent=2), flush=True)
        assert dg_rel is None or dg_rel < DISTOGRAM_REL_L2_MAX, (
            f"{name}: distogram_rel_l2 {dg_rel:.4f} >= {DISTOGRAM_REL_L2_MAX}: "
            "distogram_logits is scale-wrong, not just noisy (a PCC-only anchor "
            "shipped the double-symmetrize bug at distogram_pcc 0.9996)")

        if args.fixture_dir:
            n_steps_device = _seen.get("n_steps")
            assert n_steps_device == n_steps_code, (
                f"device executed {n_steps_device} steps, schedule says {n_steps_code}")
            if args.steps == 100:
                assert n_steps_code == 68, f"requested 100 must execute 68, got {n_steps_code}"
            dump_fixture(args.fixture_dir, name, chains, feats, chain_infos, builder,
                         ref_runs, tt_runs, atom_mask, seeds, args, m,
                         n_steps_code, n_steps_device, ckpt)

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
