#!/usr/bin/env python3
"""RF3's structural-accuracy cell: absolute-Angstrom R/D/X against a measured floor.

Every other model in `docs/implementation-parity.md` is scored one way, an absolute RMSD
against the reference's own run-to-run spread. RF3's row records ceiling-relative
activation ratios instead, so the first question anyone asks about it ("is it as accurate
as the others") has no answer. This produces the comparable number.

    R = reference vs reference across seeds       the spread the model itself carries
    D = device vs device across seeds
    X = device vs reference at a matched seed     the port's error
    floor = max(mean R, mean D); the leg is inside the floor when
    mean X <= floor + max(std R, std D)

That is `pharma_parity.noise_floor_verdict`, the function every legacy R/D/X row in the
parity table was produced with, called here rather than reimplemented. The distance is
`boltz2_affinity_parity._kabsch_rmsd`, the gate's own superposition, for the same reason.

Two things a diffusion port gets wrong if it is careless, both already paid for here:

* Cross-RNG comparison. X only means something when both arms see the same noise, so the
  reference rollout RECORDS its draws and the device rollout REPLAYS them, and the RNG is
  re-seeded immediately before each sampler entry rather than once up front. R and D are
  the opposite by construction: different seeds, different draws, which is what makes
  them a floor.
* Kabsch. Superposition is not transitive, so every pair is superposed on itself and no
  shared reference frame exists for the answer to depend on. The helper is identity-tested
  at startup (a rigid copy must score 0), because an inverted Kabsch reports a large
  phantom RMSD on exactly this kind of comparison and nothing else catches it.

The arm is the shipped one: `tt-bio predict --model rf3` defaults. 10 recycles, 50
sampling steps, one diffusion sample, HiFi4 + fp32_dest_acc + packer_l1_acc, MSA attached.
Each seed's coordinates are cached under --work, so a run that dies part-way resumes
instead of starting over.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from boltz2_affinity_parity import _kabsch_rmsd  # noqa: E402  the gate's own superposition
from pharma_parity import noise_floor_verdict  # noqa: E402  the gate's own floor verdict
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arms import ARMS, ROUTE, SCOPE, apply_arm  # noqa: E402

import tt_bio  # noqa: E402

# The env installs tt_bio editable against the SHARED checkout, and running a script puts
# scripts/ on sys.path[0] rather than the repo root, so an unqualified run silently scores
# the shared tree instead of this worktree. Refuse rather than report a number about code
# that is not the code under test.
if Path(tt_bio.__file__).resolve().parent.parent != REPO:
    raise SystemExit(
        f"tt_bio resolves to {tt_bio.__file__}, not {REPO}. Re-run with "
        f"PYTHONPATH={REPO}")

# A second hard-coded guess at where the checkpoint lives is how this cell -- and both
# release-gate legs that shell to it -- died with FileNotFoundError on a host where
# `tt-bio weights fetch rf3` had already put it: tt_bio resolves rf3 through
# $RF3_CKPT / $TT_BIO_CACHE / $BOLTZ_CACHE / ~/.boltz, this file read ~/.cache/tt-bio only.
# Ask tt_bio where the weights are; keep the historical path as a fallback for a host that
# still has its copy there, and name the canonical location when neither exists.
_LEGACY_CKPT = Path("~/.cache/tt-bio/rf3/rf3_foundry_01_24_latest_remapped.ckpt").expanduser()


def _default_ckpt() -> str:
    from tt_bio import weights
    canonical = weights.resolve("rf3")
    # An explicit override wins even when it points at nothing, so a wrong $RF3_CKPT fails
    # naming the path the caller asked for instead of silently folding the legacy copy. Ask
    # the artifact table which vars those are rather than re-reading RF3_CKPT here; a second
    # hard-coded read is the bug this whole function exists to undo.
    art = weights.ARTIFACTS["rf3"]
    if any(os.environ.get(v) for v in art.env_vars):
        return str(canonical)
    if canonical is not None and canonical.exists():
        return str(canonical)
    if _LEGACY_CKPT.exists():
        return str(_LEGACY_CKPT)
    return str(canonical or _LEGACY_CKPT)


DEFAULT_CKPT = _default_ckpt()


def kabsch_selftest() -> float:
    """A rigidly transformed copy must score 0. One line, and it catches an inverted
    Kabsch, which otherwise reads as a large port error on displaced-but-identical
    structures while still scoring near-aligned pairs about right."""
    rng = np.random.default_rng(0)
    P = rng.normal(size=(64, 3)) * 12.0
    th = 0.734
    rot = np.array([[np.cos(th), -np.sin(th), 0.0],
                    [np.sin(th), np.cos(th), 0.0],
                    [0.0, 0.0, 1.0]])
    Q = (rot @ P.T).T + np.array([31.0, -7.5, 104.0])
    v = _kabsch_rmsd(P, Q)
    if not v < 1e-6:
        raise SystemExit(f"Kabsch identity test failed: {v} A on a rigid copy")
    return float(v)


def draws_sha(values) -> str:
    h = hashlib.sha256()
    for v in values:
        h.update(np.ascontiguousarray(v.detach().cpu().numpy(), dtype=np.float32).tobytes())
    return h.hexdigest()[:16]


def fixture_dir(name: str) -> Path:
    roots = [REPO / "scripts/rf3_port/parity_artifacts",
             REPO / "scripts/rf3_port/size_ladder"]
    d = next((r / name for r in roots if (r / name).is_dir()), None)
    if d is None:
        raise SystemExit(f"{name}: not under any of {[str(r) for r in roots]}")
    return d


def featurize_seed(fixture: str, recycles: int, seed: int):
    from tt_bio.rf3.featurize import featurize
    d = fixture_dir(fixture)
    inp = next((n for n in ("input.json", "input.cif") if (d / n).exists()), None)
    if inp is None:
        raise SystemExit(f"{d}: no input.json or input.cif")
    prev = os.getcwd()
    os.chdir(d)
    try:
        # diffusion_batch_size=1: one sample per rollout, so there is no confidence
        # ranking between samples and X compares a trajectory to its own shared-draws
        # counterpart. A 5-sample batch would put a rank-0 coin flip inside the metric
        # (see scripts/parity_sample_matrix.py).
        return featurize(inp, n_recycles=recycles, diffusion_batch_size=1, seed=seed)[0]
    finally:
        os.chdir(prev)


def to_dev(x, device: str):
    return x.to(device) if isinstance(x, torch.Tensor) else x


def ref_trunk_bf16(net, f, recycles: int, device: str = "cpu"):
    """The reference trunk under bf16 autocast, which is the arm the port is scored
    against: both sides run bf16 where the reference does. Autocast casts msa_stack and
    the template features IN PLACE, so the reference gets a cloned dict and the device
    arm keeps the original.

    `device` is the backend the REFERENCE runs on, not the port's card. The two committed
    anchors are cpu; `cuda` is what --ref-device buys, and its outputs stay on the GPU so
    the denoiser that reads them does too."""
    from collections import deque
    ff = {k: (to_dev(v.clone(), device) if isinstance(v, torch.Tensor) else v)
          for k, v in f.items()}
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16):
        ro = deque(net.trunk_forward_with_recycling(f=ff, n_recycles=recycles),
                   maxlen=1).pop()
    return {k: v.float() for k, v in ro.items()}


def port_sigma_data() -> float:
    """`RF3.__init__`'s `sigma_data` default, without importing ttnn.

    Reading it off the port's own constructor is what keeps the schedule constant from
    drifting between the two entry points, but `tt_bio.rf3.model` imports ttnn at module
    scope, and a reference-only run happens on a box that has no card and no wheel. So:
    import it when that works, and otherwise parse the same default out of the same file.
    Both paths read the port; neither copies the number."""
    try:
        import inspect

        from tt_bio.rf3.model import RF3
        return inspect.signature(RF3.__init__).parameters["sigma_data"].default
    except ModuleNotFoundError:
        import ast
        src = (REPO / "tt_bio/rf3/model.py").read_text()
        for node in ast.walk(ast.parse(src)):
            if not (isinstance(node, ast.ClassDef) and node.name == "RF3"):
                continue
            for fn in node.body:
                if not (isinstance(fn, ast.FunctionDef) and fn.name == "__init__"):
                    continue
                args = fn.args.args + fn.args.kwonlyargs
                defaults = ([None] * (len(fn.args.args) - len(fn.args.defaults))
                            + list(fn.args.defaults) + list(fn.args.kw_defaults))
                for a, d in zip(args, defaults):
                    if a.arg == "sigma_data" and d is not None:
                        return float(ast.literal_eval(d))
        raise SystemExit("no sigma_data default on RF3.__init__ in tt_bio/rf3/model.py")


def host_sampler(steps: int):
    """The sampler without a card. Same class and the same `sigma_data` the device model
    would construct it with, so the schedule constant cannot drift between the two entry
    points."""
    from tt_bio.rf3.sampler import DiffusionSampler
    return DiffusionSampler(num_timesteps=steps, sigma_data=port_sigma_data())


def harvest_draws(sampler, seed: int, n_atom: int):
    """The draw stream, without running a denoiser.

    Every draw the sampler consumes has a fixed shape and none of them depends on what the
    denoiser returned: one `normal (1, L, 3)` before the loop, then `rand (1)` x3,
    `normal (1, 1, 3)` and `normal X.shape` per step. So a stub denoiser reproduces the
    stream exactly, and an arm re-run at an already-scored fixture needs no CPU reference.
    The hash is asserted against the cached reference's, so a schedule change aborts rather
    than silently scoring a cross-RNG comparison.
    """
    from tt_bio.rf3.sampler import Draws
    torch.manual_seed(seed)
    _, rec = sampler.sample(lambda x_noisy, t: torch.zeros_like(x_noisy),
                            torch.zeros(1, n_atom, 3), 1, draws=Draws())
    return rec


def run_seed(args, net, tt, seed: int, work: Path, ref_cache: Path | None = None) -> dict:
    """One seed: features, both trunks, the reference rollout that records the draws, and
    the device rollout that replays them.

    The reference half is arm-independent -- it is CPU torch and never sees a flag -- so
    when `ref_cache` already holds this seed the reference is loaded instead of recomputed
    and only the draws are re-harvested (and hash-checked) to feed the replay. `tt is None`
    is the reference-only mode: no card, nothing device-side, and the npz it writes has no
    `dev` key, which is how a later device run recognises it as a reference cache.
    """
    from tt_bio.rf3.sampler import Draws

    cache = work / f"seed{seed}.npz"
    if cache.exists():
        z = np.load(cache)
        if "dev" in z.files or tt is None:
            return {k: z[k] for k in z.files} | {"cached": True}

    t0 = time.time()
    out = featurize_seed(args.fixture, args.recycles, seed)
    f = out["feats"]
    rep = out.get("ground_truth", {}).get("rep_atom_idxs")
    if rep is None:
        raise SystemExit("no rep_atom_idxs in the capture: nothing to take CA-RMSD over")
    rep_idx = np.asarray(rep).reshape(-1).astype(int)
    n_atom = int(f["ref_pos"].shape[-2])
    feat_s = time.time() - t0

    coord = torch.zeros(1, n_atom, 3)
    sampler = tt.sampler if tt is not None else host_sampler(args.steps)
    cached_ref = ref_cache / f"seed{seed}.npz" if ref_cache is not None else None

    if getattr(args, "dev_only", False):
        # No reference in this process. The draw stream is a property of the seed and the
        # schedule alone -- arm-independent, backend-independent -- so harvesting it here
        # and recording its hash lets a reference produced in PARALLEL be joined at score
        # time under exactly the hash check the sequential path applies at run time.
        if tt is None:
            raise SystemExit("--dev-only needs a card")
        t0 = time.time()
        rec = harvest_draws(sampler, seed, n_atom)
        ref_roll_s = time.time() - t0
        ref_trunk_s = 0.0
        ref_np = None
        sha = draws_sha(rec.values)
        ref_src = "dev-only: reference joined at score time"
    elif cached_ref is not None and cached_ref.exists():
        z = np.load(cached_ref)
        ref_np, sha = z["ref"], str(z["shastr"][0])
        ref_trunk_s = 0.0
        t0 = time.time()
        rec = harvest_draws(sampler, seed, n_atom)
        ref_roll_s = time.time() - t0
        got = draws_sha(rec.values)
        if got != sha:
            raise SystemExit(
                f"seed {seed}: harvested draws {got} != cached reference {sha}; the "
                "schedule or the draw order moved, so the cached reference cannot be "
                "replayed")
        ref_src = f"cache:{cached_ref}"
    else:
        rdev = getattr(args, "ref_device", "cpu")
        t0 = time.time()
        ro = ref_trunk_bf16(net, f, args.recycles, rdev)
        ref_trunk_s = time.time() - t0
        # The SAMPLER stays on the host at every ref-device, so `Draws` keeps drawing from
        # the CPU generator and the recorded stream is the one a later device run
        # re-harvests locally. Only the denoiser crosses to the accelerator.
        fd = f if rdev == "cpu" else {k: to_dev(v, rdev) for k, v in f.items()}

        def ref_denoise(x_noisy, t):
            with torch.no_grad(), torch.autocast(rdev, dtype=torch.bfloat16):
                out = net.diffusion_module(
                    X_noisy_L=to_dev(x_noisy, rdev), t=to_dev(t, rdev), f=fd,
                    S_inputs_I=ro["S_inputs_I"], S_trunk_I=ro["S_I"],
                    Z_trunk_II=ro["Z_II"]).float()
            return out if rdev == "cpu" else out.cpu()

        # Re-seed at SAMPLER ENTRY. A single up-front manual_seed is not enough: the two
        # trunks can consume the stream differently, which desyncs the draws before the
        # rollout starts (memory diffusion-port-parity-shared-draws, 2026-07-23 addendum).
        # The shipped path does the same thing, torch.manual_seed(seed) right before
        # predict() (worker.py).
        torch.manual_seed(seed)
        t0 = time.time()
        ref_x, rec = sampler.sample(ref_denoise, coord, 1, draws=Draws())
        ref_roll_s = time.time() - t0
        sha = draws_sha(rec.values)
        ref_np = ref_x[0].detach().cpu().numpy().astype(np.float64)
        ref_src = "computed"

    if tt is None:
        rec_arr = {
            "ref": ref_np, "rep_idx": rep_idx,
            "timing": np.array([feat_s, ref_trunk_s, ref_roll_s, 0.0]),
            "sha": np.array([int(sha[:8], 16)], dtype=np.int64),
            "shastr": np.array([sha]), "refsrc": np.array([ref_src]),
        }
        work.mkdir(parents=True, exist_ok=True)
        np.savez(cache, **rec_arr)
        return rec_arr | {"cached": False}

    torch.manual_seed(seed)
    t0 = time.time()
    dev = tt.predict(f, n_recycles=args.recycles, diffusion_batch_size=1,
                     rep_atom_idxs=rep, coord_to_be_noised=coord,
                     draws=Draws(list(rec.values)))
    dev_s = time.time() - t0
    replay = dev["draws"]
    if not replay.exhausted():
        raise SystemExit(f"seed {seed}: the device rollout left recorded draws unused; "
                         "the two call sequences differ")
    if draws_sha(replay.values) != sha:
        raise SystemExit(f"seed {seed}: replayed draws hash {draws_sha(replay.values)} "
                         f"!= recorded {sha}; the arms did not share noise")

    rec_arr = {
        "dev": dev["X_L"][0].detach().cpu().numpy().astype(np.float64),
        "rep_idx": rep_idx,
        "timing": np.array([feat_s, ref_trunk_s, ref_roll_s, dev_s]),
        "sha": np.array([int(sha[:8], 16)], dtype=np.int64),
        "shastr": np.array([sha]), "refsrc": np.array([ref_src]),
    }
    if ref_np is not None:
        rec_arr["ref"] = ref_np
    work.mkdir(parents=True, exist_ok=True)
    np.savez(cache, **rec_arr)
    return rec_arr | {"cached": False}


def join_ref(per_seed: dict, seeds: list[int], ref_work: Path) -> str:
    """Attach a separately produced reference to dev-only seeds.

    The join is only legal if both halves saw the same noise, so the reference's recorded
    draw hash is asserted against the device run's harvested one -- the same assertion the
    sequential path makes inside run_seed, moved to score time."""
    for s in seeds:
        if "ref" in per_seed[s]:
            continue
        f = ref_work / f"seed{s}.npz"
        if not f.exists():
            raise SystemExit(f"seed {s}: dev-only cache and no reference at {f}")
        z = np.load(f)
        if "ref" not in z.files:
            raise SystemExit(f"{f}: no `ref` key, so it is not a reference cache")
        got, want = str(per_seed[s]["shastr"][0]), str(z["shastr"][0])
        if got != want:
            raise SystemExit(
                f"seed {s}: device harvested draws {got} != reference {want}; the two "
                "halves did not share noise and X would be a cross-RNG comparison")
        per_seed[s]["ref"] = z["ref"]
    return str(ref_work)


def score(per_seed: dict, seeds: list[int]) -> dict:
    """R, D and X per metric, then the gate's own floor verdict on each."""
    metrics = {}
    for name, sel in (("kabsch_rmsd", "ca"), ("allatom_rmsd", "all")):
        def coords(seed, arm):
            c = per_seed[seed][arm]
            return c[per_seed[seed]["rep_idx"]] if sel == "ca" else c

        R = [_kabsch_rmsd(coords(a, "ref"), coords(b, "ref"))
             for a, b in itertools.combinations(seeds, 2)]
        D = [_kabsch_rmsd(coords(a, "dev"), coords(b, "dev"))
             for a, b in itertools.combinations(seeds, 2)]
        X = [_kabsch_rmsd(coords(s, "dev"), coords(s, "ref")) for s in seeds]
        v = noise_floor_verdict(X, R, D, name)
        v["X_per_seed"] = {str(s): round(x, 4) for s, x in zip(seeds, X)}
        v["R_pairs"] = [round(x, 4) for x in R]
        v["D_pairs"] = [round(x, 4) for x in D]
        metrics[name] = v
    return metrics


AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}


def crystal_ca(fixture: str):
    """The deposited CA of the modelled residues, and the fixture tokens they sit on.

    Optional, and absent for the two small anchors: `ubq_76` and `7roa_117` exist to score
    the port against the reference, and R/D/X needs no experiment. A fixture that ships
    `ground_truth_ca.json` also gets the absolute reading, which is the only number that
    says whether the port's X matters -- 0.64 A of device-vs-reference error means one
    thing if both arms sit 1.9 A from the crystal and another if they sit at 8 A.

    The token map is asserted, not assumed. `token0_auth_seq_id` places deposited residue
    numbering on fixture tokens, and every mapped residue's three-letter code must match
    the fixture sequence at that token -- an off-by-one in this map is invisible in the
    RMSD (it just reads a bit worse) and is exactly the mistake a superposition cannot
    catch for you.
    """
    f = fixture_dir(fixture) / "ground_truth_ca.json"
    if not f.exists():
        return None
    d = json.loads(f.read_text())
    off = d["token0_auth_seq_id"]
    seq = json.loads((fixture_dir(fixture) / "input.json").read_text())
    seq = seq[0]["components"][0]["seq"]
    tok = np.array([r["auth_seq_id"] - off for r in d["ca"]], dtype=int)
    xyz = np.array([r["xyz"] for r in d["ca"]], dtype=np.float64)
    if tok.min() < 0 or tok.max() >= len(seq):
        raise SystemExit(f"{f}: token map runs off the {len(seq)}-residue fixture sequence")
    bad = [(int(i), c, seq[i]) for i, c in
           ((t_, AA3.get(r["comp"], "?")) for t_, r in zip(tok, d["ca"])) if seq[i] != c]
    if bad:
        raise SystemExit(f"{f}: token map disagrees with the fixture sequence at "
                         f"{len(bad)} residues, first {bad[0]}")
    return tok, xyz


def score_crystal(per_seed: dict, seeds: list[int], fixture: str):
    """Each arm's CA-RMSD to the deposited structure, per seed and averaged.

    Both arms are superposed on the crystal independently, over the modelled residues
    only: 7EIP models 966 of the 997, and a fold has coordinates for the disordered
    stretches the experiment does not.
    """
    got = crystal_ca(fixture)
    if got is None:
        return None
    tok, xyz = got
    out = {"n_ca_compared": int(len(tok)), "per_seed": [], "source": "ground_truth_ca.json"}
    per_arm = {"dev": [], "reference": []}
    for s in seeds:
        row = {"seed": s}
        for arm, label in (("dev", "device"), ("ref", "reference")):
            ca = per_seed[s][arm][per_seed[s]["rep_idx"]][tok]
            v = _kabsch_rmsd(ca, xyz)
            row[f"{label}_vs_xtal_A"] = round(v, 4)
            per_arm["dev" if arm == "dev" else "reference"].append(v)
        out["per_seed"].append(row)
    for k, v in per_arm.items():
        out[f"{k}_mean_A"] = round(float(np.mean(v)), 4)
        out[f"{k}_std_A"] = round(float(np.std(v)), 4)
    # Signed, because the interesting failure is the port being WORSE than the reference
    # it replaced; a negative delta is the port landing marginally closer to the crystal,
    # which at this spread is seed noise and not an improvement.
    out["dev_minus_reference_A"] = round(out["dev_mean_A"] - out["reference_mean_A"], 4)
    return out


REF_MANIFEST = "ref_manifest.json"


def ref_stamp(args, report: dict) -> dict:
    return {"ref_device": args.ref_device,
            "ref_device_name": report.get("ref_device_name", args.ref_device),
            "torch": torch.__version__,
            "utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "recycles": args.recycles, "steps": args.steps}


def ref_manifest_record(ref_work: Path, seeds_computed: dict) -> None:
    """Record WHICH BACKEND produced each reference seed, next to the cache itself.

    Without this a later `--rescore` reports its own unused `--ref-device` default as
    though it were the backend the reference ran on: the 997 aa cell's first scored
    artifact said "cpu torch" for a reference that had run on an H200, because `--rescore`
    loads coordinates and never touches a reference. The cache is the durable artifact, so
    its provenance belongs in the cache and not in whichever report happened to be open.

    Per seed, because the harness caches per seed and a reference can legally be finished
    across two runs -- possibly on two backends, which the reader then gets told about
    instead of having one of them silently stand for both.
    """
    if not seeds_computed:
        return
    f = ref_work / REF_MANIFEST
    m = json.loads(f.read_text()) if f.exists() else {"per_seed": {}}
    m["per_seed"].update({str(k): v for k, v in seeds_computed.items()})
    f.write_text(json.dumps(m, indent=2) + "\n")


def adopt_ref_provenance(report: dict, ref_work: Path, work: Path) -> None:
    """Report where the reference actually came from, for a run that did not produce it."""
    m = {}
    for d in (ref_work, work):
        f = d / REF_MANIFEST
        if f.exists():
            m = json.loads(f.read_text()).get("per_seed", {})
            break
    got = {v.get("ref_device", "?") for v in m.values()} if m else set()
    if len(got) == 1:
        dev = got.pop()
        names = sorted({v.get("ref_device_name") for v in m.values() if v.get("ref_device_name")})
        report["ref_device"] = dev
        report["reference"] = ("tt_bio._vendor.rf3 (upstream foundry), "
                              f"{dev} torch, bf16 autocast")
        report["ref_provenance"] = {"from": REF_MANIFEST, "devices": [dev],
                                    "device_names": names, "per_seed": m}
    elif got:
        report["ref_device"] = "mixed: " + ",".join(sorted(got))
        report["reference"] = ("tt_bio._vendor.rf3 (upstream foundry), bf16 autocast, "
                               "reference seeds split across " + ",".join(sorted(got)))
        report["ref_provenance"] = {"from": REF_MANIFEST, "devices": sorted(got),
                                    "per_seed": m}
    else:
        report["ref_device"] = "unrecorded"
        report["reference"] = ("tt_bio._vendor.rf3 (upstream foundry), bf16 autocast; "
                               "backend not recorded in this cache")
        report["ref_provenance"] = {"from": None,
                                    "note": f"no {REF_MANIFEST} in {ref_work}"}


def resolved_flags() -> dict:
    from tt_bio import tenstorrent as tts
    from tt_bio.rf3.remap import PAIRFORMER_FLAGS
    return {
        "pairformer_flags": {k: (v if isinstance(v, (bool, int, float, str)) or v is None
                                 else repr(v)) for k, v in PAIRFORMER_FLAGS.items()},
        "triatt_fused_hifi": bool(tts._TRIATT_FUSED_HIFI),
        "boltz2_fp32_softmax": bool(tts._FP32_SOFTMAX),
        # Which route the arm actually took, counted by the code rather than argued from
        # the flags: TRIATT_FUSED_HIFI_STATS separates served from too_short, and
        # FP32_SOFTMAX_STATS["calls"] is 0 for an arm that left the materialised path.
        "triatt_fused_hifi_stats": dict(tts.TRIATT_FUSED_HIFI_STATS),
        "fp32_softmax_stats": dict(tts.FP32_SOFTMAX_STATS),
        "sdpa_k_chunk_stats": list(tts.SDPA_K_CHUNK_STATS),
        # The ragged tail, COUNTED. 76 and 117 both pad to 128 and 1024 divides 32, so no
        # RF3 anchor before 7eip_997 could witness the pad firing at all; a fix that never
        # fired must not read as a null. [ragged calls padded, calls already aligned] and
        # the per-site split.
        "sdpa_ragged_pad_global": bool(tts._SDPA_RAGGED_PAD),
        "sdpa_ragged_pad_stats": list(tts.SDPA_RAGGED_PAD_STATS),
        "sdpa_ragged_sites": {k: list(v) for k, v in tts.SDPA_RAGGED_SITES.items()},
        "env": {k: v for k, v in sorted(os.environ.items())
                if k.startswith(("TT_BIO", "TT_METAL", "TT_VISIBLE"))},
    }


def probe(args, net) -> int:
    """Cost, not accuracy: one featurization, one trunk, one denoiser call. This is what
    sizes the real run, so the seed count is a measured decision and not a guess."""
    t0 = time.time()
    out = featurize_seed(args.fixture, args.recycles, 0)
    f = out["feats"]
    feat_s = time.time() - t0
    rep = np.asarray(out["ground_truth"]["rep_atom_idxs"]).reshape(-1)
    n_atom = int(f["ref_pos"].shape[-2])

    t0 = time.time()
    ro = ref_trunk_bf16(net, f, args.recycles, args.ref_device)
    trunk_s = time.time() - t0

    rdev = args.ref_device
    x = to_dev(torch.randn(1, n_atom, 3) * 16.0, rdev)
    t = to_dev(torch.tensor([16.0]), rdev)
    fd = f if rdev == "cpu" else {k: to_dev(v, rdev) for k, v in f.items()}
    t0 = time.time()
    with torch.no_grad(), torch.autocast(rdev, dtype=torch.bfloat16):
        net.diffusion_module(X_noisy_L=x, t=t, f=fd, S_inputs_I=ro["S_inputs_I"],
                            S_trunk_I=ro["S_I"], Z_trunk_II=ro["Z_II"])
    call_s = time.time() - t0

    rep_out = {
        "fixture": args.fixture, "ref_device": args.ref_device,
        "recycles": args.recycles, "steps": args.steps,
        "n_atom": n_atom, "n_token": int(ro["S_I"].shape[-2]), "n_rep_atom": int(rep.size),
        "featurize_s": round(feat_s, 1),
        "ref_trunk_s": round(trunk_s, 1),
        "ref_denoiser_call_s": round(call_s, 2),
        "ref_rollout_s_projected": round(call_s * (args.steps - 1), 1),
        "ref_seed_s_projected": round(feat_s + trunk_s + call_s * (args.steps - 1), 1),
    }
    print(json.dumps(rep_out, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(rep_out, indent=2) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=DEFAULT_CKPT)
    ap.add_argument("--fixture", default="ubq_76")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--recycles", type=int, default=10,
                    help="shipped default for rf3 (main._resolve_recycling_steps)")
    ap.add_argument("--steps", type=int, default=50,
                    help="shipped default for rf3 (main._resolve_sampling_steps); the "
                         "schedule holds `steps` entries and the rollout runs steps-1 "
                         "denoise calls")
    ap.add_argument("--work", default=None,
                    help="per-seed coordinate cache; defaults to "
                         "perf/rf3/results/accuracy_<fixture>")
    ap.add_argument("--out", default=None)
    ap.add_argument("--probe", action="store_true",
                    help="cost only: one featurization, one trunk, one denoiser call, no "
                         "device and no rollout")
    ap.add_argument("--rescore", action="store_true",
                    help="score the cached seeds and exit; no model, no card")
    ap.add_argument("--arm", default="a0", choices=sorted(ARMS),
                    help="triangle-attention route; see scripts/rf3_port/arms.py")
    ap.add_argument("--one-k-chunk", action="store_true",
                    help="force TriangleAttention(tri_att_one_k_chunk=True) on every instance "
                         "the model constructs, so the fused SDPA spans the key length in ONE k "
                         "chunk. Reachable only on --arm a2/the TT_BIO_TRIATT_FUSED_HIFI route, "
                         "and a provable no-op at any size whose PADDED length is at or below "
                         "the shipped k_chunk -- which both anchors are (76 and 117 aa both pad "
                         "to 128, where _sdpa_chunks_shipped already returns k_chunk = 128). "
                         "Kept so that no-op is measured rather than asserted.")
    ap.add_argument("--ref-cache", default=None,
                    help="where the arm-independent reference coordinates live; defaults "
                         "to a0's work dir, so a new arm pays only its device rollout")
    ap.add_argument("--ref-device", default="cpu",
                    help="backend the REFERENCE half runs on. The two committed anchors "
                         "are cpu; cuda is the standing default for a NEW reference "
                         "(PLAYBOOKS.md VERIFY/BENCHMARK) and is what makes a 1000-aa "
                         "trunk affordable at all. The sampler loop and the RNG stay on "
                         "the host either way, so the recorded draws are unchanged")
    ap.add_argument("--dev-only", action="store_true",
                    help="device half only, with no reference in the process: harvest the "
                         "draws locally, run the rollout, cache the coordinates. The "
                         "reference is joined at score time from --ref-cache under the "
                         "same draw-hash assertion, so the two halves can run in parallel "
                         "on different machines")
    ap.add_argument("--ref-only", action="store_true",
                    help="reference half only: no card, no device, no arm. Writes a npz "
                         "with no `dev` key, which a later device run reads as a cache")
    args = ap.parse_args()

    seeds = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
    # a0's dir keeps its bare name so the committed caches and --rescore are unchanged, and
    # it doubles as every other arm's reference cache: R is arm-independent by construction.
    ref_work = Path(args.ref_cache) if args.ref_cache else \
        REPO / "perf/rf3/results" / f"accuracy_{args.fixture}"
    suffix = "" if args.arm == "a0" or args.ref_only else f"_{args.arm}"
    work = Path(args.work) if args.work else \
        REPO / "perf/rf3/results" / f"accuracy_{args.fixture}{suffix}"
    self_test = kabsch_selftest()

    report = {"arm": args.arm, "arm_route": ROUTE[args.arm], "arm_scope": SCOPE[args.arm],
              "ref_cache": str(ref_work),
              "fixture": args.fixture, "seeds": seeds, "recycles": args.recycles,
              "steps": args.steps, "diffusion_samples": 1,
              "ref_device": args.ref_device,
              "reference": "tt_bio._vendor.rf3 (upstream foundry), "
                           f"{args.ref_device} torch, bf16 autocast",
              "kabsch_selftest_A": self_test,
              "metric_convention": "pharma_parity.noise_floor_verdict; floor = "
                                   "max(mean R, mean D); pairwise self-superposition, "
                                   "no shared frame",
              "work": str(work)}

    if args.dev_only and args.ref_only:
        raise SystemExit("--dev-only and --ref-only are the two halves; pick one")

    if args.rescore:
        per_seed = {}
        for s in seeds:
            z = np.load(work / f"seed{s}.npz")
            per_seed[s] = {k: z[k] for k in z.files}
        if any("ref" not in per_seed[s] for s in seeds):
            report["ref_joined_from"] = join_ref(per_seed, seeds, ref_work)
        adopt_ref_provenance(report, ref_work, work)
        report["metrics"] = score(per_seed, seeds)
        report["vs_crystal"] = score_crystal(per_seed, seeds, args.fixture)
        report["timing_s"] = {str(s): [round(float(x), 1)
                                       for x in per_seed[s]["timing"]] for s in seeds}
        report["draws_sha"] = {str(s): str(per_seed[s]["shastr"][0]) for s in seeds}
        print(json.dumps(report, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        return 0

    from tt_bio.rf3.weights import load_reference
    t0 = time.time()
    net, cfg = load_reference(args.ckpt, num_steps=args.steps)
    if args.ref_device != "cpu":
        net = net.to(args.ref_device)
        report["ref_device_name"] = (torch.cuda.get_device_name(0)
                                     if args.ref_device.startswith("cuda")
                                     else args.ref_device)
    report["ref_load_s"] = round(time.time() - t0, 1)

    if args.probe:
        return probe(args, net)

    if args.ref_only:
        computed = {}
        for s in seeds:
            r = run_seed(args, net, None, s, work, ref_cache=None)
            if not r.get("cached"):
                computed[s] = ref_stamp(args, report)
            print(f"[ref seed {s}] {'cached' if r.get('cached') else 'ran'} "
                  f"{[round(float(x), 1) for x in r['timing']]}", flush=True)
        ref_manifest_record(work, computed)
        report["ref_only"] = True
        print(json.dumps(report, indent=2))
        if args.out:
            Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
        return 0

    # Before rf3_model.load: both flags are read at construction, not at call time.
    report["arm_applied"] = apply_arm(args.arm)
    print(json.dumps(report["arm_applied"], indent=2), flush=True)

    # Patch the CLASS, not an instance: the kwarg is read in __init__, and one class patch
    # covers the 48-block trunk stack, the template embedder and the confidence head without
    # a post-hoc module walk having to rediscover where they are. Every kwarg on the signature
    # has a default and PairformerLayer passes them by keyword, so forcing one by name cannot
    # displace a positional.
    triatt_built = {"n": 0}
    report["one_k_chunk"] = args.one_k_chunk
    if args.one_k_chunk:
        import tt_bio.tenstorrent as _T
        _orig_init = _T.TriangleAttention.__init__

        def _init(self, *ar, **kw):
            kw["tri_att_one_k_chunk"] = True
            triatt_built["n"] += 1
            _orig_init(self, *ar, **kw)

        _T.TriangleAttention.__init__ = _init

    import ttnn
    from tt_bio.rf3 import model as rf3_model
    from tt_bio.tenstorrent import get_device

    # Opened as worker.py's rf3 branch opens it, with the denoiser trace region reserved
    # (TT_BIO_TRACE_REGION_MB overrides its size; the release gate sets the serving worst case).
    dev = get_device(trace="rf3" if rf3_model.TRACE else None)
    # The shipped compute kernel config, verbatim from worker.py's rf3 branch.
    kcfg = ttnn.init_device_compute_kernel_config(
        dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True, packer_l1_acc=True)
    t0 = time.time()
    tt = rf3_model.load(args.ckpt, kcfg, num_timesteps=args.steps,
                        with_confidence="confidence_head" in cfg)
    report["port_load_s"] = round(time.time() - t0, 1)

    per_seed = {}
    for s in seeds:
        per_seed[s] = run_seed(args, net, tt, s, work,
                               ref_cache=None if args.dev_only else ref_work)
        print(f"[seed {s}] {'cached' if per_seed[s].get('cached') else 'ran'} "
              f"{[round(float(x), 1) for x in per_seed[s]['timing']]}", flush=True)

    report["timing_s"] = {str(s): [round(float(x), 1) for x in per_seed[s]["timing"]]
                          for s in seeds}
    report["draws_sha"] = {str(s): str(per_seed[s]["shastr"][0]) for s in seeds}
    # The device coordinates themselves, hashed. draws_sha above is the RNG stream, which is
    # arm-independent by construction, so it cannot witness a kernel change: two arms that
    # differ agree on it. This is what an A/B on a bit-exact-or-not lever actually compares.
    report["dev_sha"] = {
        str(s): hashlib.sha256(
            np.ascontiguousarray(per_seed[s]["dev"], dtype=np.float64).tobytes()
        ).hexdigest()[:16] for s in seeds}
    import tt_bio.tenstorrent as _TT
    # A silent L1 refusal falls through to exactly the baseline config, so the served
    # (q_chunk, k_chunk, kv_buffer_factor) is the only proof the arm is the arm.
    report["triatt_fused_hifi_picks"] = {f"{q}x{k}": list(v) for (q, k), v
                                         in sorted(_TT.TRIATT_FUSED_HIFI_PICKS.items())}
    report["triatt_fused_hifi_stats"] = dict(_TT.TRIATT_FUSED_HIFI_STATS)
    report["triatt_instances_forced_one_k_chunk"] = triatt_built["n"]
    report["flags"] = resolved_flags()

    # The route census above is collected BEFORE the pending exit on purpose: the counters
    # are a property of the device rollout that just ran and are gone once the process is,
    # while every seed's coordinates are cached and can be scored later.
    if args.dev_only and not all((ref_work / f"seed{s}.npz").exists() for s in seeds):
        report["metrics"] = None
        report["pending"] = (f"reference not yet in {ref_work}; re-run with --rescore "
                             f"--work {work} --ref-cache {ref_work}")
    else:
        if args.dev_only:
            report["ref_joined_from"] = join_ref(per_seed, seeds, ref_work)
            adopt_ref_provenance(report, ref_work, work)
        else:
            ref_manifest_record(work, {s: ref_stamp(args, report) for s in seeds
                                       if str(per_seed[s]["refsrc"][0]) == "computed"})
        report["metrics"] = score(per_seed, seeds)
        report["vs_crystal"] = score_crystal(per_seed, seeds, args.fixture)
    print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
