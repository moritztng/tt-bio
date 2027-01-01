#!/usr/bin/env python3
"""Full implementation-parity gate — the ONE pre-release parity command for tt-bio.

Closes the gap between the fast proxy gate (``scripts/release_gate.py``, a cheap
single-target floor check) and the FULL ``docs/implementation-parity.md`` story
(28 legs, 5-seed depth across all models/targets). The full story used to be run
manually over multiple days because most legs needed multi-hour CPU/GPU reference
generation. The lever: references only change when the MODEL CODE, WEIGHTS, or
TEST SETTINGS change, so they are CACHED as committed fixtures under
``docs/implementation-parity-data/ref-fixtures/`` and only the DEVICE side +
comparison re-runs per release — which is fast and parallelizable across cards.

Per leg this runner:

  (a) reads the cached reference fixture's ``meta.json`` and computes a
      fingerprint (sha256 over reference_impl + version + commit + settings +
      seeds). If the fingerprint matches the recorded one in
      ``docs/implementation-parity-data/ref-fixture-fingerprints.json`` the leg
      takes the FAST path (device-only). A mismatch means the model/settings
      changed and the reference must be regenerated — the leg is flagged
      ``BLOCKED-REF-REGEN-NEEDED`` (the documented slow/opt-in path) and the
      runner continues with the rest.
  (b) runs the DEVICE side for every leg, fanning the per-seed folds across
      every available card given via ``--workers host:card[,host:card...]``
      (default: the local card). Each worker runs one fold at a time (one device
      context per process); legs are dispatched round-robin to free workers.
  (c) scores each leg. DIFFUSION legs (structure/affinity) use the INTEGRATION-PARITY
      ENVELOPE (``scripts/integration_envelope.py``): a deterministic shared-draws test
      comparing the device fold against two cached CPU references (fp32 + bf16) at one
      seed — see the ENVELOPE note below. All other legs keep their existing vetted
      scorers/thresholds (``scripts/pharma_parity.py`` saprot, the ESMC / SaProt /
      ESMFold2 / BoltzGen / OpenDDE-abag in-process harnesses) — nothing re-derived here.

  INTEGRATION-PARITY ENVELOPE (the correctness criterion for diffusion legs; supersedes the
  old R/D/X self-consistency floor, which conflated bf16 arithmetic with diffusion-noise chaos
  and so could not tell a real backend bug from ordinary sample-to-sample spread). A diffusion
  model is deterministic given its noise, so the gate folds the device once at ENVELOPE_SEED,
  reads the leg's cached ``<fixture>/ref_fp32`` + ``<fixture>/ref_bf16`` CPU references (tt-bio's
  own torch path, so all three share one CPU-MT19937 draw stream), and passes iff
  ``d(device_bf16, ref_fp32) <= d(ref_bf16, ref_fp32)*(1+margin) + abs_floor`` on every metric.
  Regenerate the two CPU references with ``--regen-refs`` (fingerprint-cached). ``--legacy-rdx``
  keeps the retired R/D/X floor as an opt-in device self-consistency (D) DIAGNOSTIC.
  (d) emits the SAME verdict table + tally as ``docs/implementation-parity.md``,
      writes a JSON report + markdown summary to the workdir, and compares each
      leg's verdict to the committed JSON. A leg that reproduces within the
      recorded noise floor is marked ``REPRODUCES``; a leg that drifts OUTSIDE
      the floor is flagged ``DRIFT — investigate`` and is NEVER silently
      overwritten into the doc.

Exit 0 iff every leg that took the fast path reproduces within its floor (legs
flagged ``BLOCKED-REF-REGEN-NEEDED`` do not fail the gate; they are the slow
opt-in path and are reported separately). One guard on top: if NO leg reaches a
scored verdict (every leg blocked on reference regen — the classic cause is
``--seeds`` given a bare count instead of a list, so no fixture seed matches),
the run verified nothing, so the gate prints ``GATE INCONCLUSIVE`` and exits
nonzero instead of a false ``GATE PASS``.

VERDICT SEMANTICS — the single source of truth (see ``finalize_leg`` /
``_matches_committed``; also mirrored in RELEASING.md):

  PASS                    metric within the recorded noise floor. Gate-passing.
  PASS-caveated           gate metric passes, a documented secondary metric (e.g.
                          affinity pocket-lDDT) GAPs on a known bf16 floor. Gate-passing;
                          treated as equivalent to PASS for drift (a seed-variance flip
                          between the two is not a regression).
  GAP                     metric outside the floor. Gate-FAILING — UNLESS it reproduces a
                          committed ``GAP-evidenced`` (then it is the expected bf16 behavior).
  GAP-evidenced           a GAP proven to be a genuine bf16-backend floor and accepted in
                          docs/implementation-parity.md. Only ever a *committed* verdict; a
                          live GAP that matches it reproduces (gate-passing).
  DRIFT                   live verdict does not reproduce the committed one (and is not an
                          improvement). Gate-FAILING; never silently overwrites the doc.
  BLOCKED-REF-REGEN-NEEDED  the reference fixture is missing or its fingerprint changed
                          (model/weights/settings moved). NOT a gate failure — the slow
                          opt-in regen path; reported separately.
  ERROR                   the fold or scorer failed to produce a report. Gate-FAILING.
  NO-DATA                 a report with no comparable metric (legacy/narrative record). The
                          drift check is skipped, but a live NO-DATA still fails the gate.

Before any device work the runner runs a card-free ``preflight_check`` (also
exposed as ``--check``) that validates every leg's yaml/fixture/committed-JSON/
target-id wiring — so a misconfigured leg aborts in seconds with a precise message
instead of a wasted device turn on a mysterious "no common targets" scorer error.

    # full parity, fan across every card that is up (pc + qb1 + qb2)
    TT_VISIBLE_DEVICES=0 ESM_ROOT=/path/to/esm \
        OPENDDE_DOCKQ_PYTHON=/path/to/dockq_venv/bin/python \
        PYTHONPATH="$PWD" \
        python3 scripts/full_parity_gate.py --workers pc:0,qb1:0,qb1:1,qb2:0
    # one leg, local card only (smoke / measure)
    python3 scripts/full_parity_gate.py --workers pc:0 --leg boltz2-trpcage-nomsa --seeds 0,1

SCORER PREREQUISITES (two legs need host packages the runtime does not):

  * ``opendde-abag`` scores with **DockQ==2.1.3** (see ``scripts/opendde_dockq.py``). Without it the
    leg ERRORs at import with ``ModuleNotFoundError: No module named 'DockQ'`` AFTER paying for the
    full fold, so install it before a long run, not after.
  * ``esmfold2-*`` pulls in **torchvision** through its dependency chain. torchvision is compiled
    against one specific torch; a mismatched pair raises ``operator torchvision::nms does not
    exist`` before the device is ever touched.

The mismatch is easy to hit on a host where torch and torchvision come from DIFFERENT site-package
trees. On the japanfold Galaxy, ``/usr/bin/python3.10`` takes torch 2.12 from the tt-bio venv (via a
prepending ``.pth``) but torchvision 0.23 — built for torch 2.8 — from system site-packages. Check
with::

    python3 -c "import torch, torchvision; print(torch.__version__, torchvision.__version__)"

Rather than mutate a shared (possibly production) environment, install both into a private directory
and put it FIRST on PYTHONPATH for the gate run only::

    pip install --target ~/gatedeps "DockQ==2.1.3"
    pip install --target ~/gatedeps --no-deps "torchvision==<match for your torch>"
    PYTHONPATH=~/gatedeps:$PWD python3 scripts/full_parity_gate.py ...

Verify the isolation held (the service's own interpreter must NOT see it) before relying on it, and
undo with a single ``rm -rf ~/gatedeps``.

See ``~/.coworker/state/tt-bio-fast-full-parity-runner.md`` for the leg
inventory (cached vs live-ref vs in-process), the measured achieved runtime,
and the fingerprint/cache design rationale.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))
import gate_guard  # noqa: E402  (card-grant + host-load guards, shared with release_gate.py)
import perf_regression  # noqa: E402  (detect_stack: driver + card firmware, device-free)

FIXTURE_ROOT = REPO / "docs" / "implementation-parity-data" / "ref-fixtures"
FINGERPRINT_INDEX = REPO / "docs" / "implementation-parity-data" / "ref-fixture-fingerprints.json"
# .cif/.a3m/.npz under ref-fixtures/ are gitignored on purpose and live on a GitHub
# Release asset, so a fresh checkout or a new worktree has the provenance JSONs but
# none of the binaries. Point at the restore path rather than at git.
_FIXTURE_FETCH_HINT = ("run scripts/fetch_parity_fixtures.sh to restore the externalized "
                       "reference binaries; if it already ran clean, the release asset itself "
                       "is missing them (scripts/full_parity_gate.py --verify-fixtures)")
PARITY_DATA = REPO / "docs" / "implementation-parity-data"

# The integration-parity envelope (see score_envelope) is the correctness criterion for every
# diffusion leg — the structure + affinity folds, whose stochasticity is entirely the diffusion
# noise draw. Deterministic encoders (esmc/saprot), esmfold2, and the designability/DockQ legs
# are NOT closed-loop diffusion, so they keep their own deterministic/threshold verdicts.
ENVELOPE_KINDS = ("structure", "affinity")
# The envelope is a per-shared-draw test: the device fold's seed MUST match the seed the fp32/bf16
# CPU references were generated at, so all three share one CPU-MT19937 draw sequence.
ENVELOPE_SEED = 0
# The reference_impl an envelope-native fixture carries. A fixture whose top-level
# reference_impl is anything else was harvested from a foreign implementation, so its
# top-level provenance belongs to that harvest and not to the envelope references.
ENVELOPE_REF_IMPL = "tt-bio-cpu-torch"


def _is_envelope_leg(leg) -> bool:
    return leg.kind in ENVELOPE_KINDS


def _shared_draw_env() -> dict:
    """Env that forces byte-identical diffusion noise across the device fold and both CPU
    references (see tt_bio/boltz2.py AtomDiffusion.sample). WITHOUT it the device (ttnn trunk) and
    the CPU reference (torch trunk) consume the global RNG differently before the sampler, so a
    plain single-seed run gives them DIFFERENT noise — the envelope numerator would then conflate
    arithmetic divergence with a different diffusion basin (the exact flaw the R/D/X floor had).
    Set identically on all three runs so shared draws hold and the numerator is arithmetic-only."""
    return {"TT_BIO_SHARED_DRAW_SEED": str(ENVELOPE_SEED)}


# ---------------------------------------------------------------------------
# Leg registry — every row of docs/implementation-parity.md
# ---------------------------------------------------------------------------
# kind: "structure"   -> tt-bio predict fold, score with pharma_parity.py structures
#        "affinity"   -> tt-bio predict affinity fold, score with boltz2_affinity_parity.py
#        "esmc"       -> in-process reference+device, esmc_embed_parity / esmc6b_embed_parity
#        "saprot"     -> in-process, pharma_parity.py saprot
#        "esmfold2"   -> in-process vendored torch ref + device, esmfold2_e2e_parity
#        "boltzgen"   -> designability, boltzgen_designability (via release_gate --model boltzgen)
#        "abag"       -> DockQ, opendde_dockq (via release_gate --model opendde-abag)
#        "nesso1"     -> output scalars vs the torch reference (via release_gate --model nesso1)
#        "rf3_xtal"   -> CA-RMSD to the deposited crystal at 997 aa (via release_gate
#                        --model rf3-1024aa, which runs scripts/rf3_port/accuracy_cell.py)
# fixture: "<model>/<target>/<tag>" path under ref-fixtures/, or "" for in-process-ref legs
#          (ESMC/SaProt/ESMFold2/BoltzGen/abag run their own reference live each pass — fast).
# committed_json: the docs/implementation-parity-data/*.json to compare the fresh verdict
#                 against for drift ("" skips the drift check).
# device_args: extra args appended to `tt-bio predict <yaml> --model <model>`, or, on a leg
#              that drives a harness script instead (esmfold2), appended to the harness
#              command. Last wins, so a leg can override a default the builder set.
# msa: "none" | "server" | "staged" — how the device gets its MSA. "staged" copies the
#       fixture's msa.a3m into a per-leg msa dir named by seq_hash (protenix-v2).
#       "none" passes --single_sequence (boltz2) / nothing (opendde). "server" passes
#       --use_msa_server (boltz2) — needs network, so opt-in.
@dataclass
class Leg:
    id: str
    model: str
    kind: str
    yaml: str
    fixture: str = ""
    msa_fixture: str = ""        # staged-MSA legs only: source the a3m from ANOTHER fixture.
                                 # Two legs that fold the same target through different
                                 # checkpoints must fold it through the same alignment bytes to
                                 # stay comparable. Naming the source here makes that structural,
                                 # where a copied file only promises it in prose and has to be
                                 # published twice (protenix-v1's copy never was, so its leg
                                 # could not run from a clean checkout).
    seeds: tuple = (0, 1, 2, 3, 4)
    device_args: tuple = ()
    msa: str = "none"
    committed_json: str = ""
    target_id: str = ""          # for affinity scoring (affinity_<t>) and structures tid
    stage: str = ""              # AF2-IG only: which captured stage the leg scores
                                 # ("complex" or "monomer"). Deliberately NOT `fixture`, which
                                 # the preflight resolves to a ref-fixture directory.
    opt_in: bool = False         # slow / network legs (MSA-server legs) — not default
    legacy_rdx: bool = False     # ttnn-only model with NO tt-bio torch path (openfold3): score
                                 # vs the harvested external reference (legacy R/D/X), never the
                                 # shared-draws envelope — ref_fp32/ref_bf16 would be device-on-CPU
                                 # tautology, and --regen-refs must skip these legs
    min_fold_timeout: float | None = None  # per-leg FLOOR (s); effective = max(--fold-timeout, this)
    max_plddt_delta: float | None = None   # esmfold2 legs: largest same-seed mean-plDDT gap to the
                                           # reference that still PASSes (None: confidence ungraded)
    max_plddt_delta_fast: float | None = None  # the same bar for a record folded --fast (None: as above)
    cards: int = 1               # physical cards the leg needs. Every leg today scores ONE card's
                                 # numerics, so 1 is right for all of them: the fixture legs fold
                                 # one seed per card and the in-process legs pin to one. A leg that
                                 # genuinely needs a mesh (a multicard-fanout parity check) declares
                                 # it here and is SKIPPED, loudly, when the gate holds fewer.
    note: str = ""


def _boltz2_struct_args(recycling=3, steps=200, samples=1, msa="none"):
    base = [f"--recycling_steps", str(recycling), "--sampling_steps", str(steps),
            "--diffusion_samples", str(samples)]
    if msa == "none":
        return tuple(base + ["--single_sequence"])
    if msa == "server":
        return tuple(base + ["--use_msa_server"])
    return tuple(base)  # staged: --msa_dir appended at run time


# Every boltz2 affinity fold runs the affinity model's own 64-block pairformer trunk in fp32
# on device, plus its own atom diffusion and heads: the heaviest fold shape in the gate. In the
# 2026-08-11 gate
# refresh a co-tenanted kernel campaign pushed dhfr (largest affinity target, L187) seed folds
# past the 2400s default while the same folds took ~600-700s on a quiet host — a flake, not a
# regression. The whole affinity class shares the mechanism, so the whole class gets 3x the
# default. Costs nothing on success: a completed fold is reaped 30s after results.json appears
# regardless of the remaining budget.
AFFINITY_FOLD_TIMEOUT_S = 7200.0

# A leg with no cached fixture computes its reference IN-PROCESS, in torch, on the host. That
# is the same mechanism the affinity floor above exists for, arriving from the other side: not
# a heavy device fold, but a heavy HOST fold sharing a box with whatever else is running. On
# 2026-09-11 esmfold2-cocrystal was killed at 2404 s still inside `ref seed=0`, on a Galaxy
# carrying six campaigns at loadavg 110-367, and reported as if it had produced nothing to
# score. Keying the floor on "no fixture" rather than on the model keeps it one rule: any leg
# whose reference is computed here, now, gets the budget a contended host needs. Costs nothing
# on success — the subprocess exits when the fold is done, whatever budget is left.
HOST_REFERENCE_FOLD_TIMEOUT_S = 7200.0


def leg_fold_timeout(leg: "Leg", cli_timeout: float) -> float:
    """Effective per-fold timeout: the CLI value, raised to whatever floor the leg needs."""
    floor = leg.min_fold_timeout
    if floor is None:
        floor = 0.0 if leg.fixture else HOST_REFERENCE_FOLD_TIMEOUT_S
    return max(cli_timeout, floor)

LEGS = [
    # --- deterministic encoders (in-process reference, fast, no fixture) ---
    Leg("esmc-300m", "esmc-300m", "esmc", "", committed_json="esmc-300m.json",
        note="deterministic encoder; in-process esm reference, fast"),
    Leg("esmc-600m", "esmc-600m", "esmc", "", committed_json="esmc-600m.json",
        note="deterministic encoder; in-process esm reference, fast"),
    Leg("esmc-6b", "esmc-6b", "esmc", "", committed_json="esmc-6b.json",
        note="deterministic encoder; in-process esm reference (~24 GB fp32 host RAM)"),
    Leg("saprot-35m", "saprot-35m", "saprot", "", committed_json="",
        note="deterministic encoder; in-process HF reference, fast"),
    Leg("saprot-650m", "saprot-650m", "saprot", "", committed_json="",
        note="deterministic encoder; in-process HF reference, fast"),
    Leg("saprot-1.3b", "saprot-1.3b", "saprot", "", committed_json="",
        note="deterministic encoder; in-process HF reference, the size users embed with"),

    # --- ESMFold2 (in-process vendored torch ref + device, shared hidden states) ---
    Leg("esmfold2-trpcage", "esmfold2", "esmfold2", "examples/trpcage.yaml",
        committed_json="esmfold2.json", seeds=(0, 1, 2, 3, 4),
        note="in-process vendored torch ref + device fold"),
    # GB1 / ubiquitin / lysozyme share the esmfold2 harness; the doc folds them via
    # --proteins subset. Kept as one esmfold2 leg covering the doc's four targets.
    # The 24-block checkpoint is the SAME harness on another checkpoint (leg.model is passed
    # through as --checkpoint), not a second script: esmfold2 and esmfold2-fast are one
    # architecture at two trunk depths, and both are shipped by `predict --model`.
    Leg("esmfold2-fast-trpcage", "esmfold2-fast", "esmfold2", "examples/trpcage.yaml",
        committed_json="esmfold2-fast.json", seeds=(0, 1, 2, 3, 4),
        note="24-block trunk, no MSA encoder; same four targets as the esmfold2 leg"),
    # Confidence at the length users fold. Kabsch and the distance-matrix metric cannot see a
    # confidence loss: on 2026-09-02 this checkpoint placed cdk2x2_512 inside the seed floor
    # while reading mean plDDT 0.021 low, and it shrank to 0.0014 by 2026-10-15 with nothing
    # grading it either way. The reference is cached (two CPU fp32 folds take ~95 min), so the
    # leg is device-only. The bar sits just above the reference's own two-seed spread, 0.0042.
    # A --fast fold (every Wormhole run) is graded at the fast bar, 0.03: Wormhole's ws_lofi
    # (pair SwiGLU at LoFi) alone moves this target's mean plDDT by 0.015 (spd-gap-whesmf wpl).
    Leg("esmfold2-fast-512-confidence", "esmfold2-fast", "esmfold2", "",
        fixture="esmfold2-fast/cdk2x2_512/nomsa_10cycle_100step_1sample_fp32_prod",
        committed_json="esmfold2-fast-512aa.json", seeds=(0, 1), max_plddt_delta=0.005,
        max_plddt_delta_fast=0.03,
        device_args=("--proteins", "cdk2x2_512", "--loops", "10", "--steps", "100"),
        note="CDK2 tandem at 512 aa, the perf page's fixture; grades the mean-plDDT gap"),
    # --- ESMFold2.1 (2026-11-30): the same trunk, a retrained confidence head ---
    # These are their own legs and not a wider --checkpoint list on the two above, because the
    # gate's unit is the leg: a 2.1 regression has to be able to go red while 2.0 stays green,
    # and the verdict has to name which checkpoint moved. The structure legs mirror the 2.0 ones
    # target for target and seed for seed, so the two records are directly comparable.
    Leg("esmfold2.1-trpcage", "esmfold2.1", "esmfold2", "examples/trpcage.yaml",
        committed_json="", seeds=(0, 1, 2, 3, 4),
        note="48-block trunk on the 2026-11-30 checkpoint; the same four targets as the "
             "esmfold2 leg. No committed record yet: a drift check needs a record of THIS "
             "checkpoint, which the first full gate run mints"),
    Leg("esmfold2.1-fast-trpcage", "esmfold2.1-fast", "esmfold2", "examples/trpcage.yaml",
        committed_json="", seeds=(0, 1, 2, 3, 4),
        note="24-block trunk on the 2026-11-30 checkpoint; same targets as the esmfold2-fast "
             "leg, same reason for an empty committed record"),
    # THE DISORDERED TARGET, which the structure legs above cannot stand in for. Biohub
    # retrained the confidence head to stop ESMFold2 reading confident on disordered regions, so
    # the graded set gets a protein that is disordered end to end: human alpha-synuclein
    # (UniProt P37840, 140 aa), the target scripts/esmfold2_e2e_parity.py carries for this.
    #
    # Measured 2026-12-17 on qb1 card 2 (Blackhole, 3 seeds, 20 steps, 3 loops), reference side,
    # the same seeds through the same harness. Mean pLDDT on the disordered target AND on the
    # three ordered ones the legs above grade, because the disordered number alone misreads it:
    #                       trpcage  gb1      ubiquitin | synuclein
    #     esmfold2          0.8197   0.8477   0.8028    | 0.7897
    #     esmfold2.1        0.8875   0.9254   0.9057    | 0.7535
    #       change          +0.068   +0.078   +0.103    | -0.036
    #     esmfold2-fast     0.7912   0.8387   0.8212    | 0.4165
    #     esmfold2.1-fast   0.8995   0.9342   0.8974    | 0.4341
    #       change          +0.108   +0.096   +0.076    | +0.018
    # Both retrains RAISE ordered-target confidence, by 0.083 and 0.093 on average. So the
    # recalibration is a separation, not a shift down: 2.0's 48-block head put ubiquitin (0.803)
    # and a chain with no structure at all (0.790) 0.013 apart, and 2.1's puts them 0.152 apart.
    # The 24-block pair separates too, 0.405 to 0.463, from a starting point that was never
    # overconfident here, which is why its disordered number moves up rather than down. The two
    # 2.1 heads share 1 of their 97 tensors, so they are separate retrains and there is no reason
    # for one number to predict the other; 4 targets x 3 seeds is enough for a direction, not for
    # a magnitude.
    #
    # WHAT THE BAR DOES AND DOES NOT DO. 0.08 is a gross-failure bar on the device-vs-reference
    # same-seed gap, not a discriminator between checkpoints, and it is deliberately not the
    # 0.005 the 512 aa leg uses. A flat confidence landscape gives the bf16 trunk nothing to
    # agree with: that gap measured up to 0.055 across the four checkpoints here (0.035 esmfold2,
    # 0.042 esmfold2.1, 0.034 esmfold2-fast, 0.055 esmfold2.1-fast) against reference seed
    # spreads of 0.002-0.016, where the ordered targets sit at 0.0004-0.005. A device that loaded
    # the WRONG confidence head would move this target by 0.036 and pass, so which head a model
    # id loads is pinned by the revision sha in tt_bio/weights.py and by esmfold2_variant's
    # assembly, not by this leg.
    Leg("esmfold2.1-disordered", "esmfold2.1", "esmfold2", "",
        committed_json="", seeds=(0, 1, 2), max_plddt_delta=0.08, max_plddt_delta_fast=0.08,
        device_args=("--proteins", "synuclein", "--steps", "20", "--loops", "3"),
        note="alpha-synuclein at 140 aa, disordered end to end; grades the mean-plDDT gap, "
             "which is the only metric here that can see the 2.1 confidence head at all"),
    Leg("esmfold2.1-fast-disordered", "esmfold2.1-fast", "esmfold2", "",
        committed_json="", seeds=(0, 1, 2), max_plddt_delta=0.08, max_plddt_delta_fast=0.08,
        device_args=("--proteins", "synuclein", "--steps", "20", "--loops", "3"),
        note="the same disordered target on the 24-block 2.1 checkpoint"),

    # A capability with no gate leg regresses quietly, and this one regresses in the worst
    # way available: the ligand is dropped and the fold still succeeds. So the leg exists,
    # and _esmfold2_verdict refuses to call a record with an empty ligand block a PASS.
    # 140 tokens on two seeds, the cheapest target that has a deposited cocrystal.
    Leg("esmfold2-cocrystal", "esmfold2", "esmfold2", "examples/fkg_ligand.yaml",
        committed_json="esmfold2-cocrystal.json", seeds=(0, 1),
        device_args=("--proteins", "examples/fkg_ligand.yaml"),
        note="FKBP12 + SB3 (PDB 1FKG), 107 aa + 33 ligand atom-tokens; scores where the "
             "ligand went, not only the protein block"),

    # --- Boltz-2 structure legs (cached fixture, device-only per release) ---
    Leg("boltz2-trpcage-nomsa", "boltz2", "structure", "examples/trpcage_no_msa.yaml",
        fixture="boltz2/trpcage/nomsa_200step_1sample_3recycle_bf16",
        committed_json="boltz2-trpcage-seeded.json", target_id="trpcage_no_msa",
        device_args=_boltz2_struct_args(msa="none")),
    Leg("boltz2-prot-nomsa", "boltz2", "structure", "examples/prot_no_msa.yaml",
        fixture="boltz2/prot/nomsa_200step_1sample_3recycle_bf16",
        committed_json="boltz2-prot-nomsa-seeded.json", target_id="prot_no_msa",
        device_args=_boltz2_struct_args(msa="none")),
    Leg("boltz2-prot-msa", "boltz2", "structure", "examples/prot.yaml",
        fixture="boltz2/prot/msa-colabfold_200step_1sample_3recycle_bf16",
        committed_json="boltz2-prot-msa-seeded.json", target_id="prot",
        device_args=_boltz2_struct_args(msa="server"), msa="server", opt_in=True,
        note="MSA via colabfold server — needs network, opt-in"),
    Leg("boltz2-ubiquitin-msa", "boltz2", "structure", "examples/ubiquitin_msa.yaml",
        fixture="boltz2/ubiquitin/msa-colabfold_200step_1sample_3recycle_bf16_gpu",
        committed_json="boltz2-ubiquitin-msa-seeded.json", target_id="ubiquitin_msa",
        device_args=_boltz2_struct_args(msa="server"), msa="server", opt_in=True,
        note="MSA via colabfold server — needs network, opt-in"),
    Leg("boltz2-hsa-nomsa", "boltz2", "structure", "examples/hsa_no_msa.yaml",
        fixture="boltz2/hsa/nomsa_200step_1sample_3recycle_bf16",
        committed_json="boltz2-hsa-seeded.json", target_id="hsa_no_msa",
        device_args=_boltz2_struct_args(msa="none")),
    # 9ncy: 505-token antibody-antigen complex (65+228+212), inside the [385,506]aa band that
    # was unfoldable before c06bd76cf; the AbAg-XM campaign median (509) sits in this band.
    Leg("boltz2-9ncy-nomsa", "boltz2", "structure", "examples/abag_xm/9ncy.yaml",
        fixture="boltz2/9ncy/nomsa_200step_1sample_3recycle_bf16",
        committed_json="boltz2-9ncy.json", target_id="9ncy",
        device_args=_boltz2_struct_args(msa="none"),
        note="505-token AbAg complex in the former [385,506] crash band; no-MSA (campaign regime)"),

    # --- Protenix-v2 structure legs (cached fixture, device-only per release) ---
    # legacy_rdx: tt_bio/protenix.py imports ttnn at module scope and has no torch path, so a
    # "CPU reference" fold for it is a device fold (main.py refuses one now). Its fp32 and bf16
    # references were the same computation and the envelope denominator was 0 on all three legs,
    # which made every envelope verdict here an artifact of the instrument. Same reason as the
    # openfold3 legs below.
    Leg("protenix-prot-msa", "protenix-v2", "structure", "examples/prot.yaml",
        fixture="protenix-v2/prot/msa-server_200step_5sample_10cycle_bf16",
        committed_json="protenix-v2.json", target_id="prot",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),
    Leg("protenix-ubq-msa", "protenix-v2", "structure", "examples/ubq.yaml",
        fixture="protenix-v2/ubq/msa-server_200step_5sample_10cycle_bf16",
        committed_json="protenix-v2-ubiquitin.json", target_id="ubq",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),
    Leg("protenix-hsa-msa", "protenix-v2", "structure", "examples/hsa.yaml",
        fixture="protenix-v2/hsa/msa-server_200step_5sample_10cycle_bf16",
        committed_json="protenix-v2-hsa.json", target_id="hsa",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),
    Leg("protenix-9ncy-msa", "protenix-v2", "structure", "examples/abag_xm/9ncy.yaml",
        fixture="protenix-v2/9ncy/msa-campaign_200step_5sample_10cycle_bf16",
        committed_json="", target_id="9ncy",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True,
        note="505-token AbAg complex in the former [385,506] crash band; per-chain MSAs reused "
             "from the AbAg-XM campaign cache (multimer staged fixture: fixture/msa/*.a3m)"),

    # --- Protenix-v1 structure leg (cached fixture, device-only per release) ---
    # Upstream's own Protenix v0.5.0 base checkpoint on the same tt_bio/protenix.py class as
    # protenix-v2, at half the pair width (c_z 128) and 4 trunk recycles instead of 10. Same
    # target, and msa_fixture points at the protenix-v2 sibling's a3m so the two legs read the
    # same alignment bytes (157 rows after the reference's own trim) and differ in checkpoint and
    # nothing else -- the discipline the openfold3 and openbind rows use to stay comparable.
    # legacy_rdx for the reason the protenix-v2 legs carry it: no torch path in the port.
    Leg("protenix-v1-prot-msa", "protenix-v1", "structure", "examples/prot.yaml",
        fixture="protenix-v1/prot/msa-server_200step_5sample_4cycle_fp32cpu",
        msa_fixture="protenix-v2/prot/msa-server_200step_5sample_10cycle_bf16",
        committed_json="protenix-v1.json", target_id="prot",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),

    # --- OpenFold3 structure legs (cached fixture, device-only per release) ---
    # OF3 is ttnn-only (no tt-bio torch path), so these are external-reference
    # R/D/X legs like Protenix's: official aqlaboratory openfold3 on CPU, fp32.
    Leg("openfold3-ubq-msa", "openfold3", "structure", "examples/ubq.yaml",
        fixture="openfold3/ubq/msa-colabfold_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-ubiquitin.json", target_id="ubq",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),
    Leg("openfold3-prot-msa", "openfold3", "structure", "examples/prot.yaml",
        fixture="openfold3/prot/msa-colabfold_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-prot.json", target_id="prot",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True),
    Leg("openfold3-7xi5-tmpl", "openfold3", "structure", "examples/7xi5_tmpl.yaml",
        fixture="openfold3/7xi5/msa-bench-tmpl_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-7xi5-tmpl.json", target_id="7xi5_tmpl",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="yaml", legacy_rdx=True,
        note="templates-ON leg: benchmark template npz + RCSB CIFs committed in the "
             "fixture (templates.npz, template_structures/); set "
             "OF3_TEMPLATE_STRUCTURES=<fixture>/template_structures for a hermetic "
             "run, else the worker prefetches the same immutable CIFs from RCSB"),
    Leg("openfold3-7xi5-notmpl", "openfold3", "structure", "examples/7xi5_notmpl.yaml",
        fixture="openfold3/7xi5/msa-bench-notmpl_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-7xi5-notmpl.json", target_id="7xi5_notmpl",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="yaml", legacy_rdx=True,
        note="templates-OFF control for openfold3-7xi5-tmpl; same target, MSA, seeds"),
    Leg("openfold3-8hel-msa", "openfold3", "structure", "examples/8hel_msa.yaml",
        fixture="openfold3/8hel/msa-bench-notmpl_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-8hel-msa.json", target_id="8hel_msa",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="yaml", legacy_rdx=True,
        note="de-novo designed helix with benchmark MSA, no templates"),
    Leg("openfold3-8hel-nomsa", "openfold3", "structure", "examples/8hel_nomsa.yaml",
        fixture="openfold3/8hel/nomsa_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-8hel-nomsa.json", target_id="8hel_nomsa",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5",
                     "--single_sequence"),
        msa="none", legacy_rdx=True,
        note="single-sequence leg: no MSA, no templates"),
    Leg("openfold3-9bk6-complex-msa", "openfold3", "structure", "examples/9bk6.yaml",
        fixture="openfold3/9bk6/msa-bench_200step_5sample_4cycle_fp32cpu",
        committed_json="openfold3-9bk6-complex-msa.json", target_id="9bk6",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="yaml", legacy_rdx=True,
        note="two-chain heterodimer; per-chain benchmark MSA dirs committed in the "
             "fixture (msa_A/msa_B), referenced by the yaml; PASS committed under the "
             "fp32 diffusion boundary (P15, OF3_DIFFUSION_FP32_DEVICE default-on)"),

    # --- OpenBind-0 structure legs (cached fixture, device-only per release) ---
    # Same external-reference R/D/X convention as the OpenFold3 legs above, against a
    # different upstream tree: the aqlaboratory/openfold-3 v0.5.0 clone on CPU, fp32,
    # with the OpenBind checkpoint. v0.5.0 is not on PyPI, hence the clone (see
    # scripts/ob0_run_openfold.py).
    Leg("openbind-ubq-msa", "openbind", "structure", "examples/ubq.yaml",
        fixture="openbind/ubq/msa_200step_5sample_4cycle_fp32cpu",
        committed_json="openbind-ubq-msa.json", target_id="ubq",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True,
        note="same target, MSA bytes and settings as openfold3-ubq-msa, so the two "
             "checkpoints are comparable leg to leg"),
    Leg("openbind-fkg-ligand-msa", "openbind", "structure", "examples/fkg_ligand.yaml",
        fixture="openbind/fkg_ligand/msa_200step_5sample_4cycle_fp32cpu",
        committed_json="openbind-fkg-ligand-msa.json", target_id="fkg_ligand",
        device_args=("--sampling_steps", "200", "--diffusion_samples", "5"),
        msa="staged", legacy_rdx=True,
        note="FKBP12 (L107) + SB3 by CCD, the 1FKG complex: the protein-ligand "
             "co-folding capability OpenBind-0 exists for. MSA bytes reused verbatim "
             "from the boltz2 affinity_fkg fixture so both sides read one file"),

    # --- Boltz-2 affinity legs (cached fixture, device-only per release) ---
    # (min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S on each: the fp32 host trunk makes the class
    # contention-fragile, see the constant's note above)
] + [
    Leg(f"boltz2-affinity-fkbp12-nomsa", "boltz2", "affinity", "examples/affinity_fkg.yaml",
        fixture="boltz2/affinity_fkg/nomsa_200step_5affsample_3recycle_bf16_mwcorr",
        committed_json="boltz2-affinity-fkbp12-nomsa-seeded.json", target_id="affinity_fkg",
        device_args=("--single_sequence", "--affinity_mw_correction",
                      "--diffusion_samples_affinity", "5", "--sampling_steps_affinity", "200",
                      "--recycling_steps", "3", "--sampling_steps", "200",
                      "--diffusion_samples", "1"),
        min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
    Leg(f"boltz2-affinity-fkbp12-msa", "boltz2", "affinity", "examples/affinity_fkg_msa.yaml",
        fixture="boltz2/affinity_fkg/msa-colabfold_200step_5affsample_3recycle_bf16_mwcorr_gpu",
        committed_json="boltz2-affinity-fkbp12-msa-seeded.json", target_id="affinity_fkg",
        device_args=("--affinity_mw_correction", "--diffusion_samples_affinity", "5",
                      "--sampling_steps_affinity", "200", "--recycling_steps", "3",
                      "--sampling_steps", "200", "--diffusion_samples", "1"),
        msa="yaml", min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
    Leg(f"boltz2-affinity-dhfr-nomsa", "boltz2", "affinity", "examples/affinity_dhfr.yaml",
        fixture="boltz2/affinity_dhfr/nomsa_200step_5affsample_3recycle_bf16_mwcorr",
        committed_json="boltz2-affinity-dhfr-seeded.json", target_id="affinity_dhfr",
        device_args=("--single_sequence", "--affinity_mw_correction",
                      "--diffusion_samples_affinity", "5", "--sampling_steps_affinity", "200",
                      "--recycling_steps", "3", "--sampling_steps", "200", "--diffusion_samples", "1"),
        min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
    Leg(f"boltz2-affinity-dhfr-msa", "boltz2", "affinity", "examples/affinity_dhfr_msa.yaml",
        fixture="boltz2/affinity_dhfr/msa-colabfold_200step_5affsample_3recycle_bf16_mwcorr_gpu",
        committed_json="boltz2-affinity-dhfr-seeded.json", target_id="affinity_dhfr",
        device_args=("--affinity_mw_correction", "--diffusion_samples_affinity", "5",
                      "--sampling_steps_affinity", "200", "--recycling_steps", "3",
                      "--sampling_steps", "200", "--diffusion_samples", "1"),
        msa="yaml", min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
    # The envelope record is this leg's own (not the R/D/X-era boltz2-affinity-tryp-seeded.json
    # the MSA leg still reads): v0.6.5 regenerated its CPU references on the seeded-ETKDG code,
    # which tightened the envelope and left a ~2% affinity-scalar residual visible as a GAP.
    Leg(f"boltz2-affinity-tryp-nomsa", "boltz2", "affinity", "examples/affinity_tryp.yaml",
        fixture="boltz2/affinity_tryp/nomsa_200step_5affsample_3recycle_bf16_mwcorr",
        committed_json="boltz2-affinity-tryp-nomsa-envelope.json", target_id="affinity_tryp",
        device_args=("--single_sequence", "--affinity_mw_correction",
                      "--diffusion_samples_affinity", "5", "--sampling_steps_affinity", "200",
                      "--recycling_steps", "3", "--sampling_steps", "200", "--diffusion_samples", "1"),
        min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
    Leg(f"boltz2-affinity-tryp-msa", "boltz2", "affinity", "examples/affinity_tryp_msa.yaml",
        fixture="boltz2/affinity_tryp/msa-colabfold_200step_5affsample_3recycle_bf16_mwcorr_gpu",
        committed_json="boltz2-affinity-tryp-seeded.json", target_id="affinity_tryp",
        device_args=("--affinity_mw_correction", "--diffusion_samples_affinity", "5",
                      "--sampling_steps_affinity", "200", "--recycling_steps", "3",
                      "--sampling_steps", "200", "--diffusion_samples", "1"),
        msa="yaml", min_fold_timeout=AFFINITY_FOLD_TIMEOUT_S),
]

# OpenDDE structure legs + abag + boltzgen (append separately for clarity)
# The two structure legs carry legacy_rdx for the protenix reason above: tt_bio/opendde.py is
# ttnn-only, so its committed ref_fp32 and ref_bf16 fixtures were two device folds and agreed
# to six decimals (0.533513 / 0.453797 on prot, 0.550660 / 0.444685 on trpcage).
LEGS += [
    Leg("opendde-trpcage-nomsa", "opendde", "structure", "examples/trpcage_no_msa.yaml",
        fixture="opendde/trpcage/nomsa_4cycle_20step_1sample_fp32_reduced",
        committed_json="opendde.json", target_id="trpcage_no_msa",
        device_args=("--single_sequence", "--recycling_steps", "4", "--sampling_steps", "20", "--diffusion_samples", "1"),
        msa="none", legacy_rdx=True),
    Leg("opendde-prot-prod", "opendde", "structure", "examples/prot_no_msa.yaml",
        fixture="opendde/prot/nomsa_10cycle_200step_1sample_fp32_prod",
        committed_json="opendde-prod-leg.json", target_id="prot_no_msa",
        device_args=("--single_sequence", "--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "1"),
        msa="none", legacy_rdx=True),
    Leg("opendde-abag", "opendde-abag", "abag", "examples/1ahw_abag.yaml",
        committed_json="opendde-abag-1ahw-irmsd.json", seeds=(0,),
        note="DockQ leg; reuses release_gate --model opendde-abag"),
    Leg("boltzgen", "boltzgen", "boltzgen", "examples/binder.yaml",
        committed_json="boltzgen.json", seeds=(0,),
        note="designability leg; reuses release_gate --model boltzgen"),
    # Capacity, not accuracy: every leg above compares NUMBERS, so a change that grows the
    # device-memory footprint is invisible to them until a real fold runs out of memory on a
    # big target (which is exactly how multiplicity batching shipped). This leg folds the
    # largest supported target at the largest sample count and gates the measured peak DRAM.
    Leg("capacity", "protenix-v2", "capacity", "examples/abag_pilot_expansion/9j4c_abag.yaml",
        seeds=(0,),
        note="largest-input peak-DRAM budgets (9j4c/protenix-v2 residue scale + "
             "9ivj/opendde-abag structural scale); reuses release_gate --model capacity"),
    # --- RFD3 featurizer parity (card-free, in-process; reuses the committed
    # reference capture under scripts/rfd3_port/parity_artifacts/iai_protein/) ---
    # RFD3's correctness anchor is value parity of the host featurizer vs the
    # upstream foundry featurizer (43/43 f keys bit-exact, verified during the
    # port p12). The reference is committed, so this leg re-runs the ported
    # featurizer on the committed IAI_protein.pdb + contig and compares every
    # key bit-exact every release -- no device, no foundry install. The
    # trajectory bit-exactness gates from the batch-perf chain (p8-p11) are
    # separate device checks; this is the card-free foundation.
    Leg("rfd3-featurizer", "rfd3", "rfd3", "", committed_json="rfd3-featurizer.json",
        note="RFD3 host featurizer value-parity vs committed foundry reference "
              "(43/43 keys bit-exact); card-free, in-process"),
    # --- AF2-IG featurizer parity (card-free, in-process; reuses the committed
    # capture of a real ColabDesign forward pass under
    # scripts/af2_port/parity_artifacts/laczc128_b80/) ---
    Leg("af2ig-featurizer", "af2ig", "af2ig", "",
        note="AF2-IG host featurizer value-parity vs committed ColabDesign capture "
             "(60/60 keys bit-exact over both stages); card-free, in-process"),
    # --- AF2-IG torch trunk vs the captured JAX activations (card-free, needs the
    # checkpoint; GAP rather than FAIL when it is absent) ---
    Leg("af2ig-trunk", "af2ig", "af2ig_trunk", "", stage="complex",
        note="AF2-IG torch trunk (complex stage, templates on) vs committed JAX activation "
             "taps from the production forward pass; card-free, needs params_model_1_ptm.npz"),
    Leg("af2ig-trunk-monomer", "af2ig", "af2ig_trunk", "", stage="monomer",
        note="AF2-IG torch trunk (monomer stage, model_3_ptm, template stack dropped) vs its "
             "own captured taps; card-free, needs params_model_1_ptm.npz"),
    # --- AF2-IG ttnn trunk on card, adjudicated against its committed bfloat16 floor rather
    # than against a PASS bar. The residual is real (9/94 taps, 3/6 scalars) and root-caused
    # (state doc VERDICT-P11: a bf16 realisation floor amplified ~3x by the structure module),
    # so the leg's committed record is GAP-evidenced and its scorer's job is to tell that floor
    # apart from anything new -- see scripts/af2_port/device_floor.py.
    Leg("af2ig-trunk-device", "af2ig", "af2ig_trunk_device", "", stage="complex",
        committed_json="af2ig-trunk-device.json",
        note="AF2-IG ttnn trunk (complex stage) vs the committed bf16 floor; needs a card and "
             "params_model_1_ptm.npz, GAP-evidenced by construction"),
    # --- PXDesign design-featurizer parity (card-free, subprocess; scores the committed
    # capture of the upstream featurizer on the PD-L1 quick-start target). PXDesign is a
    # binder-design pipeline, so it has no place in release_gate.py's MODELS (folds of 7ROA
    # scored by CA-RMSD) or in SIZE_LADDER_MODELS, neither of which holds a design model. This
    # is the card-free foundation, the same shape as rfd3-featurizer and af2ig-featurizer.
    #
    # Its arm 4 scores the CAPTURE rather than the port, so the leg fails on a bad fixture
    # instead of agreeing with it: `--art pdl1` (the hydrogen-bearing capture, where 61 of 116
    # target residues parse unresolved) is documented to FAIL and is checked that way.
    Leg("pxdesign-featurizer", "pxdesign", "pxdesign", "",
        note="PXDesign design featurizer vs the committed upstream capture on PD-L1 "
             "(5 arms, bit-exact, one of them scores the capture); card-free"),
    # Nesso-1 predicts no coordinates, so there is no structure to score and no envelope
    # to build: the leg compares the eleven output scalars against the torch reference,
    # which is itself bit-exact against upstream, and normalises by upstream's own
    # featurization-draw spread. Delegates to release_gate --model nesso1 the way the
    # boltzgen and opendde-abag legs delegate theirs. seeds=(0,) because the featurization
    # draw is pinned and the device arm is deterministic: repeats measure nothing here.
    Leg("nesso1", "nesso1", "nesso1", "", committed_json="nesso1.json", seeds=(0,),
        note="output-scalar parity vs the torch reference, normalised by upstream's own "
             "run-to-run spread; reuses release_gate --model nesso1"),
    # RF3 had no leg here at all until this one: its whole pre-tag accuracy coverage lived in
    # release_gate.py, so the gate of record folded ten models and not this one. The leg scores
    # the END of the pipeline — the structure a customer receives — at 997 aa, which is where
    # the size-specific defects live (a token axis that stops bucketing to 32, an L1 gate fitted
    # at 512 aa, a fused-SDPA chunk that declines off-lattice). None of them touch 117 aa, the
    # length release_gate's MODELS row folds.
    #
    # The floor is the CRYSTAL reading (device CA-RMSD to deposited 7EIP, <=4.0 A against 1.9687 A
    # measured), not X: X moves when the reference cache is regenerated on another backend, and a
    # release that fails because the reference moved fails for the wrong reason. X and the
    # reference's own crystal distance ride along in the detail as evidence.
    #
    # Delegates to release_gate's run_rf3_1024aa the way boltzgen/abag/nesso1 delegate theirs, so
    # scripts/rf3_port/accuracy_cell.py and its committed 7eip_997 reference cache stay the one
    # implementation. seeds=(0,) for the reason the release_gate leg gives: the five-seed run
    # spread 1.7362-2.1523 A under a 4.0 A floor, so seeds 1-4 buy a floor nothing and cost a
    # device rollout each.
    #
    # No committed_json, like the capacity and pxdesign legs: the drift check compares VERDICTS,
    # not values, so a committed record whose verdict this leg re-derives from the same floor
    # would add a second copy of the anchor and detect nothing the floor does not. The anchor
    # that has teeth is release_gate.RF3_1024AA_XTAL_MEASURED, which tests/test_rf3_1024aa_gate.py
    # already checks against the measured artifact (perf/rf3/results/a0_7eip997.json).
    Leg("rf3-1024aa", "rf3", "rf3_xtal", "", committed_json="", seeds=(0,),
        note="RF3 at 997 aa: device CA-RMSD to the 7EIP crystal, floor <=4.0 A; reuses "
             "release_gate --model rf3-1024aa (scripts/rf3_port/accuracy_cell.py)"),
    # The three PNR page rows. Each reuses the harness that validated its port, delegated through
    # release_gate the way rf3-1024aa is, and none carries a committed_json for the reason that leg
    # gives: the floor is in the scorer, and a second copy of it would detect nothing.
    #
    # Mol-1 folds 7ROA through release_gate's own mol1 row (crystal floor plus geometry bands), so
    # the gate runs that fold once, here, instead of also as rg:mol1. Its port-level shared-draw
    # Kabsch grade needs 107 GB of upstream goldens on one host and stays out of the gate.
    Leg("mol1-7roa", "mol1", "mol1_xtal", "", seeds=(0,),
        note="Mol-1 on 7ROA: release_gate's mol1 fold, CA-RMSD/TM to the crystal + geometry"),
    Leg("rfd4-trunk", "rfd4", "rfd4_trunk", "", seeds=(0,),
        note="RFD4 trunk modules on the device vs a float64 transcription and vs upstream's fp32 "
             "goldens at the real checkpoint (tests/test_rfd4_trunk_{parity,golden}.py)"),
    Leg("rfd4-wh", "rfd4", "rfd4_wh", "", seeds=(0,),
        note="RFD4 Wormhole parity: trunk modules vs float64 transcription "
             "(tests/test_rfd4_trunk_parity.py) and rfd4_pair_init on-card vs float64 "
             "(perf/rfd4/pair_init/unit_test.py --quick)"),
    Leg("rfd4-popvax", "rfd4", "rfd4_popvax", "", seeds=(0,),
        note="RFD4 conditioned binder design on the card, the rfd4-popvax-binder path: the spec's "
             "pinned target comes back within 1.0 A and two seeds land apart "
             "(perf/rfd4/cond/run_designs.py + grade_family.py, family binder)"),
    Leg("bindcraft2-afgrad-stack", "bindcraft2", "bc2_grad", "", seeds=(0,),
        note="BindCraft 2 design-gradient round vs float64 autograd, torch bf16 as the envelope "
             "(perf/spd/bc2_stack_grade.py)"),
    # DiffDock-L docks two PoseBusters complexes on the card at the shipped default recipe and
    # grades each 10-pose ensemble against upstream DiffDock-L's own ensembles, committed under
    # tests/data/diffdock_gate/. The bar is that complex's upstream seed floor, measured beside
    # the poses. seeds=(0,) because the card rollout is bit-identical run to run (D-dfd-perf-24)
    # and the leg docks at the reference's own four seeds itself.
    Leg("diffdock-pb2", "diffdock", "diffdock_pose", "", seeds=(0,),
        note="DiffDock-L 10-pose ensembles vs upstream's at four seeds on 2 PoseBusters "
             "complexes (10 and 31 heavy atoms), each complex's median under its own upstream "
             "seed floor; crystal RMSD reported beside it"),
    Leg("cellgemma", "cellgemma", "cellgemma_parity", "", seeds=(0,),
        note="CellGemma ttnn vs torch reference (non-multiple-of-32 prefill, intermediates, "
             "KV-cached decode, DEG parser; tests/test_cellgemma_parity.py)"),
    Leg("bioemu2", "bioemu2", "bioemu2_parity", "", seeds=(0,),
        note="BioEmu-2 Chignolin 20-step EDM rollout vs CPU fp32 reference on the pinned "
             "bioemu2-preview checkpoint (scripts/bioemu2_wh_parity.py)"),
]

LEGS_BY_ID = {l.id: l for l in LEGS}


# ---------------------------------------------------------------------------
# Fingerprint cache
# ---------------------------------------------------------------------------
def _fixture_dir(spec: str) -> Path:
    return FIXTURE_ROOT / spec


def fixture_fingerprint(spec: str) -> str | None:
    """sha256 over the fixture meta.json's reference identity + settings + seeds.

    Returns None if the fixture is missing (no meta.json). The fingerprint is the
    cache key: identical fingerprint => the cached reference is still valid for
    this leg and only the device side re-runs. A changed fingerprint means the
    model code, weights, or test settings changed and the reference must be
    regenerated (the slow opt-in path).
    """
    base = _fixture_dir(spec)
    meta_path = base / "meta.json"
    if not meta_path.exists():
        return None
    meta = json.loads(meta_path.read_text())
    # A fixture harvested from an external reference (e.g. official Aureka-OpenDDE /
    # ByteDance-Protenix) keeps its own top-level provenance for the legacy R/D/X scorer
    # (settings_tag etc, see pharma_parity.py) — the envelope's shared-draw identity for
    # THAT fixture lives one level down under "envelope" so regen_envelope_refs never has
    # to clobber the harvested provenance to update its own cache key. Fixtures with no
    # external harvest (envelope-native, e.g. boltz2 no-MSA) keep the identity flat at the
    # top level, same as before.
    #
    # Per-field, not per-dict: an `envelope` sub-dict is allowed to carry only the fields it
    # actually overrides, and protenix-v1's carries exactly one (`reference_impl`). Reading the
    # whole identity out of it therefore fingerprinted "" for version, "" for commit, {} for
    # settings and [] for seeds, so that leg's cache key was a single string and a re-harvest at
    # a different version or seed set would have silently reused the stale cached verdict
    # (Wormhole parity pass 4, 2026-09-11). Falling back to the top level field by field keeps
    # the seven fixtures whose envelope carries all five bit-identical, and gives the degenerate
    # one the provenance it records. An empty/absent envelope field means "not overridden".
    env = meta.get("envelope") or {}
    src = env if isinstance(env, dict) else {}

    def _field(key, default):
        v = src.get(key, None)
        if v is None or v == "" or v == {} or v == []:
            v = meta.get(key, None)
        return default if v is None else v

    identity = {
        "reference_impl": _field("reference_impl", ""),
        "reference_version": _field("reference_version", ""),
        "reference_commit": _field("reference_commit", ""),
        "settings": _field("settings", {}),
        "seeds": _field("seeds", []),
    }
    blob = json.dumps(identity, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:16]


def load_fingerprint_index() -> dict:
    if FINGERPRINT_INDEX.exists():
        return json.loads(FINGERPRINT_INDEX.read_text())
    return {}


# ---------------------------------------------------------------------------
# Startup self-check — validate every leg's static wiring before any device work
# ---------------------------------------------------------------------------
def _fixture_result_ids(spec: str) -> set:
    """Target ids present in a committed fixture's seed results.json files. Used to catch a
    leg.target_id the device fold will never match (the 'no common targets' bug class): the
    structure scorer intersects the `id` fields across ref+dev seed dirs."""
    ids: set = set()
    for seed_dir in sorted(_fixture_dir(spec).glob("seed*")):
        rj = seed_dir / "results.json"
        if not rj.exists():
            continue
        try:
            data = json.loads(rj.read_text())
        except Exception:
            continue
        if isinstance(data, list):
            ids |= {x.get("id") for x in data if isinstance(x, dict) and x.get("id")}
        elif isinstance(data, dict) and data.get("id"):
            ids.add(data["id"])
    return ids


def _incomplete_fixture_seeds(leg, seeds: list) -> list:
    """For a structure leg, the seeds whose committed fixture dir lacks results.json or the
    target CIF the scorer needs. Empty == complete. Catches a fixture whose CIFs were never
    force-added past the .gitignore `ref-fixtures/**/*.cif` rule (present-but-incomplete on a
    clean checkout). Affinity/other kinds score off results.json only, so are not checked here."""
    if leg.kind != "structure" or not leg.fixture:
        return []
    base = _fixture_dir(leg.fixture)
    bad = []
    for s in seeds:
        sd = base / f"seed{s}"
        if not (sd / "results.json").exists() or not (sd / "structures" / f"{leg.target_id}.cif").exists():
            bad.append(f"seed{s}")
    return bad


def _verify_fixtures() -> int:
    """Every structure leg's fixture, checked for the CIFs its scorer opens. Exit code is the
    point: `fetch_parity_fixtures.sh` calls this after extracting, so a release asset that
    ships a model's provenance JSONs without its structures fails there instead of surfacing
    weeks later as a BLOCKED-REF-REGEN-NEEDED row that does not fail the gate and whose hint
    is to re-run the very fetch that cannot fix it (protenix-v1-prot-msa and protenix-9ncy-msa,
    Wormhole parity pass 2026-09-11: both fetched clean, both still had zero reference CIFs).
    Reuses _incomplete_fixture_seeds so the fetcher and the gate cannot drift apart."""
    seen, bad = set(), []
    for leg in LEGS:
        if leg.kind != "structure" or not leg.fixture or leg.fixture in seen:
            continue
        seen.add(leg.fixture)
        # Ask each leg for the reference ITS scorer opens, the same split the run itself makes:
        # an envelope leg reads ref_fp32/ref_bf16 and never touches a seed dir, so flagging its
        # absent seed CIFs would condemn a fixture that scores fine (boltz2-9ncy-nomsa).
        if _seeds_matched_against_fixture(leg, False):
            missing = _incomplete_fixture_seeds(leg, list(leg.seeds))
            missing = [f"{m} missing structures/*.cif" for m in missing]
        else:
            fp32_dir, bf16_dir = envelope_ref_dirs(leg)
            missing = [f"{d} missing" for d, path
                       in (("ref_fp32", fp32_dir), ("ref_bf16", bf16_dir)) if path is None]
        if missing:
            bad.append((leg.id, leg.fixture, missing))
    if not bad:
        print(f"fixtures OK — {len(seen)} structure fixtures carry every seed's reference CIF")
        return 0
    print(f"FIXTURES INCOMPLETE — {len(bad)} of {len(seen)} structure fixtures lack reference CIFs:")
    for leg_id, fixture, missing in bad:
        print(f"  - {leg_id}  ({fixture})")
        print(f"      {', '.join(missing)}")
    print("The provenance JSONs are committed but the CIFs are gitignored, so they reach a")
    print("fresh host only through the release asset.")
    stamp = FIXTURE_ROOT / ".fetch-stamp.json"
    if stamp.exists():
        try:
            st = json.loads(stamp.read_text())
        except (ValueError, OSError):
            st = {}
        print(f"This tree holds asset {st.get('tag', '?')} from {st.get('repo', '?')} "
              f"(fetched {st.get('fetched_utc', '?')}), so re-running the fetch cannot help:")
        print("re-cut the asset with these targets included (see the header of")
        print("scripts/fetch_parity_fixtures.sh).")
    else:
        print("This tree has NO fetch stamp, so it has never fetched the asset (or last fetched")
        print("before the stamp existed). Run scripts/fetch_parity_fixtures.sh FIRST and re-check;")
        print("only if a leg is still missing after that does the asset need re-cutting.")
    return 1


def _fixture_known_seeds(spec: str) -> list[int]:
    """Seed indices with a seed dir in the committed fixture, sorted."""
    out = []
    for p in _fixture_dir(spec).glob("seed*"):
        m = re.fullmatch(r"seed(\d+)", p.name)
        if m and p.is_dir():
            out.append(int(m.group(1)))
    return sorted(out)


def _seeds_matched_against_fixture(leg, legacy_rdx: bool) -> bool:
    """True when the leg's seed list is matched against fixture seed dirs (the
    ``_incomplete_fixture_seeds`` path): structure legs scored legacy-R/D/X-style.
    Envelope legs ignore ``--seeds`` (the device fold always runs at ENVELOPE_SEED),
    so there is no fixture seed list to validate against for them."""
    return (leg.kind == "structure" and bool(leg.fixture)
            and (legacy_rdx or leg.legacy_rdx or not _is_envelope_leg(leg)))


def _of3_ckpt_default() -> Path | None:
    """The OpenFold3 p2 preview checkpoint at a known default location, if one exists.
    Mirrors tt_bio/worker.py's cache resolution plus the fleet's ~/of3-weights drop."""
    for p in (Path.home() / ".boltz" / "of3-p2-155k.pt",
              Path.home() / "of3-weights" / "of3-p2-155k.pt"):
        if p.exists():
            return p
    return None


def _openbind_ckpt_default() -> Path | None:
    """The OpenBind-0 checkpoint where tt_bio.weights resolves it ($TT_BIO_CACHE /
    $BOLTZ_CACHE / ~/.boltz), else the fleet copy. Unlike preview2 there is no legacy env var."""
    from tt_bio import weights as _weights
    if (p := _weights.cached_path("openbind")) is not None:
        return p
    for p in (Path.home() / "of3-weights" / "of3-ob-2025-06-30-174k.pt",):
        if p.exists():
            return p
    return None


def preflight_check(legs: list) -> list:
    """Card-free validation of every leg's static wiring, run before any device work (and via
    ``--check``). Returns a list of human-readable problems (empty == every leg well-formed).

    Catches, in seconds, the class of bugs that each cost a device turn during the v0.3.3
    release: a yaml/fixture/committed-JSON that does not exist, a target_id that will not match
    the device fold, a staged-MSA leg missing its a3m, and an msa='yaml' affinity leg whose yaml
    has no `msa:` field (so it would silently fold single-sequence against an MSA reference)."""
    problems = []
    for leg in legs:
        if leg.yaml and not (REPO / leg.yaml).exists():
            problems.append(f"{leg.id}: yaml {leg.yaml} not found")
        if leg.committed_json:
            cp = PARITY_DATA / leg.committed_json
            if not cp.exists():
                problems.append(f"{leg.id}: committed_json {leg.committed_json} not found")
            else:
                try:
                    json.loads(cp.read_text())
                except Exception as e:
                    problems.append(f"{leg.id}: committed_json {leg.committed_json} unparseable: {e}")
        if leg.fixture:
            if not (_fixture_dir(leg.fixture) / "meta.json").exists():
                problems.append(f"{leg.id}: fixture {leg.fixture} missing meta.json (regenerate reference)")
            elif leg.kind == "structure" and leg.target_id:
                have = _fixture_result_ids(leg.fixture)
                if have and leg.target_id not in have:
                    problems.append(
                        f"{leg.id}: target_id '{leg.target_id}' not in fixture ids {sorted(have)} "
                        f"— device fold and reference will not match (pharma_parity id intersection)")
        if leg.msa == "staged":
            src = _msa_fixture_dir(leg) / "msa.a3m"
            multi = _msa_fixture_dir(leg) / "msa"
            if not src.exists() and not (multi.is_dir() and any(multi.glob("*.a3m"))):
                problems.append(f"{leg.id}: staged-MSA leg missing {src} (or a {multi}/ dir of "
                                f"per-chain a3ms) — {_FIXTURE_FETCH_HINT}")
        if leg.msa == "yaml":
            yp = REPO / leg.yaml
            if yp.exists():
                m = re.search(r"msa:\s*(\S+)", yp.read_text())
                val = m.group(1) if m else None
                if val is None or val.lower() in ("empty", "null", "none", "~"):
                    problems.append(
                        f"{leg.id}: msa='yaml' but {leg.yaml} has msa={val!r} — device fold would "
                        f"run single-sequence, mismatching the MSA reference")
                elif ("/" in val or val.endswith(".a3m")) and not (REPO / val).exists():
                    problems.append(f"{leg.id}: msa='yaml' points at missing MSA file {val}")
        if leg.model == "openbind":
            if _openbind_ckpt_default() is None:
                problems.append(
                    f"{leg.id}: OpenBind checkpoint not found — `tt-bio weights fetch "
                    f"openbind` or drop of3-ob-2025-06-30-174k.pt in the weights cache "
                    f"(fleet copy ~/of3-weights/); the fold otherwise fails inside "
                    f"tt_bio/worker.py after paying for setup")
        if leg.kind == "rf3_xtal":
            # The accuracy cell loads the reference checkpoint before it knows whether the
            # cached reference makes one unnecessary, so a missing checkpoint costs the
            # featurize pass and then ERRORs. Card-free, it costs a path lookup.
            from tt_bio import weights as _weights
            ck = _weights.resolve("rf3")
            if ck is None or not ck.exists():
                problems.append(
                    f"{leg.id}: RF3 checkpoint not found at {ck} — `tt-bio weights fetch rf3` "
                    f"(3.0 GB from IPD) or point $RF3_CKPT at an existing copy; the cell "
                    f"otherwise ERRORs after paying for featurization")
        if leg.kind == "abag":
            # The DockQ scorer is a host package the runtime does not carry, and it is
            # imported only AFTER the fold: a missing one turned a 298 s fold into an ERROR
            # that reads as a gate failure. Card-free, it costs one subprocess.
            dockq_py = _load_release_gate().OPENDDE_DOCKQ_PYTHON
            rc = subprocess.run([dockq_py, "-c", "import DockQ.DockQ"],
                                capture_output=True, text=True)
            if rc.returncode != 0:
                problems.append(
                    f"{leg.id}: {dockq_py} cannot import DockQ — pip install DockQ==2.1.3 "
                    f"into it, or point OPENDDE_DOCKQ_PYTHON at a venv that has it; the leg "
                    f"otherwise ERRORs after paying for the fold")
        if leg.model == "openfold3":
            ckpt = os.environ.get("OF3_CKPT")
            if ckpt and not Path(ckpt).expanduser().exists():
                problems.append(f"{leg.id}: OF3_CKPT={ckpt} is not an existing file")
            elif not ckpt and _of3_ckpt_default() is None:
                problems.append(
                    f"{leg.id}: OpenFold3 checkpoint not found — set OF3_CKPT to the p2 "
                    f"preview weights (fleet copy ~/of3-weights/of3-p2-155k.pt); the fold "
                    f"otherwise fails inside tt_bio/worker.py after paying for setup")
    return problems


# ---------------------------------------------------------------------------
# Device command construction + MSA staging
# ---------------------------------------------------------------------------
def _yaml_protein_seq(yaml_path: Path) -> str | None:
    """Best-effort extraction of the first protein sequence from a tt-bio yaml."""
    txt = yaml_path.read_text()
    m = re.search(r"sequence:\s*([ACDEFGHIKLMNPQRSTVWY]+)", txt)
    return m.group(1) if m else None


from tt_bio.cache import seq_hash as _seq_hash  # noqa: E402  (after the repo-root path insert)


def _msa_fixture(leg: Leg) -> str:
    """The fixture a staged-MSA leg takes its a3m from: its own unless it names another."""
    return leg.msa_fixture or leg.fixture


def _msa_fixture_dir(leg: Leg) -> Path:
    return _fixture_dir(_msa_fixture(leg))


def stage_msa(leg: Leg, workdir: Path) -> tuple[Path | None, list[str]]:
    """Stage the fixture's MSA for the device fold; return (msa_dir, extra_args).

    - "none": no MSA args (boltz2 --single_sequence is already in device_args).
    - "yaml": the yaml itself carries an `msa:` path — nothing to stage.
    - "server": --use_msa_server (already in device_args); nothing to stage.
    - "staged": copy <fixture>/msa.a3m to <workdir>/msa/<fixture>/<seqhash>.a3m,
      return --msa_dir. A multimer fixture instead carries <fixture>/msa/ holding one
      hash-named a3m per chain; those copy through verbatim (the names are already the
      {seq_hash}.a3m keys prepare_features looks up).
    """
    if leg.msa != "staged":
        return None, []
    fdir = _msa_fixture_dir(leg)
    multi = fdir / "msa"
    if multi.is_dir():
        msa_dir = workdir / "msa" / _msa_fixture(leg).replace("/", "__")
        msa_dir.mkdir(parents=True, exist_ok=True)
        for src in sorted(multi.glob("*.a3m")):
            dst = msa_dir / src.name
            if not dst.exists():
                dst.write_bytes(src.read_bytes())
        return msa_dir, ["--msa_dir", str(msa_dir)]
    src = fdir / "msa.a3m"
    if not src.exists():
        raise FileNotFoundError(f"staged-MSA leg {leg.id}: missing {src}")
    seq = _yaml_protein_seq(REPO / leg.yaml)
    if not seq:
        raise ValueError(f"staged-MSA leg {leg.id}: could not read sequence from {leg.yaml}")
    # Scope the staged dir by fixture, not just by sequence. Two staged legs can share a
    # sequence and NOT share an MSA: protenix-ubq-msa and openfold3-ubq-msa both fold
    # examples/ubq.yaml but pin different reference a3m bytes, and the copy below is
    # first-writer-wins -- so one flat msa/<seqhash>.a3m silently fed the first leg's
    # reference MSA to the second, comparing it against a reference built from other bytes.
    msa_dir = workdir / "msa" / _msa_fixture(leg).replace("/", "__")
    msa_dir.mkdir(parents=True, exist_ok=True)
    dst = msa_dir / f"{_seq_hash(seq)}.a3m"
    if not dst.exists():
        dst.write_bytes(src.read_bytes())
    return msa_dir, ["--msa_dir", str(msa_dir)]


def device_cmd(leg: Leg, seed: int, out_dir: Path, workdir: Path) -> list[str]:
    """Build the `tt-bio predict` command for one device fold (one seed).

    The yaml arg is RELATIVE (leg.yaml is already relative, e.g. "examples/x.yaml") —
    Worker.wrap() cd's into the repo root (local or remote) before exec'ing, so a relative
    path resolves correctly on whichever host actually runs this command.
    """
    cmd = [sys.executable, "-m", "tt_bio.main", "predict", leg.yaml,
           "--model", leg.model, "--out_dir", str(out_dir), "--override",
           "--seed", str(seed)]
    cmd += list(leg.device_args)
    _, msa_args = stage_msa(leg, workdir)
    cmd += msa_args
    return cmd


# ---------------------------------------------------------------------------
# Worker pool — fan device folds across host:card slots
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class Worker:
    host: str
    card: int
    is_local: bool
    remote_cwd: str | None = None     # remote checkout path, if different from the local worktree
    remote_python: str | None = None  # remote env's python, if different from sys.executable

    def wrap(self, cmd: list[str], cwd: Path, env: dict) -> list[str]:
        """Wrap a command for this worker: local subprocess or ssh + remote shell."""
        work_dir = str(cwd) if self.is_local else (self.remote_cwd or str(cwd))
        if not self.is_local and self.remote_python and cmd and cmd[0] == sys.executable:
            cmd = [self.remote_python, *cmd[1:]]
        env_prefix = [f"TT_VISIBLE_DEVICES={self.card}", f"PYTHONPATH={work_dir}"]
        env_str = " ".join(f"{k}={shlex.quote(str(v))}" for k, v in env.items())
        full_env = " ".join(env_prefix + ([env_str] if env_str else []))
        if self.is_local:
            # run via env + sh -c so the env vars apply to the python process
            return ["sh", "-c", full_env + " exec " + " ".join(shlex.quote(c) for c in cmd)]
        # remote: ssh host -- 'env ... cmd' (cwd via remote cd). Use remote_cwd/remote_python
        # when the remote checkout+env don't live at the same absolute paths as the local
        # worktree (different user/host) — cmd's own file arguments are relative (see
        # device_cmd), so they resolve correctly under whichever cwd we land in here.
        remote = f"cd {shlex.quote(work_dir)} && {full_env} exec " + " ".join(shlex.quote(c) for c in cmd)
        return ["ssh", "-o", "ConnectTimeout=5", self.host, remote]


#: Fleet short names for the QuietBoxes, as used everywhere ``--workers`` specs are authored
#: (RELEASING.md, the gate wrappers, ~/.coworker/fleet.sh's WOL_HOST map). The boxes' real
#: hostnames are longer, so "qb2" has to be recognised as this box when the gate runs ON qb2.
#: pc's hostname really is "pc", so it needs no entry.
HOST_ALIASES = {"qb1": "tt-quietbox", "qb2": "tt-quietbox2"}


def local_host() -> str:
    """This box's short hostname. $HOSTNAME is a bash-only variable and is NOT exported to
    non-interactive shells, so it is unset under ssh/systemd on every host; the old "pc"
    fallback therefore made any non-pc host classify ITSELF as remote and ssh to its own hostname
    ("Host key verification failed", every device leg exiting 255 in under a second). It only
    ever worked on pc, by accident of the default matching."""
    return (os.environ.get("HOSTNAME") or socket.gethostname()).split(".")[0]


def _is_local(host: str, this_host: str) -> bool:
    """Does this ``--workers`` host token name the box we are running on?

    Same defect class as the "pc" fallback above, one level up: the token comes from the
    fleet's alias vocabulary while ``this_host`` is what the OS reports, so a plain string
    compare classified "qb2" on qb2 as REMOTE and ssh'd to an alias that exists only in
    moritz's ~/.ssh/config on pc. The gate runs as ttuser on the QuietBoxes, where "qb2"
    does not resolve, so all 21 device legs died in 0s on "Could not resolve hostname qb2"
    (v0.6.7 gate, 2026-08-23). Genuinely cross-host entries still take the remote-ssh path.
    """
    if host in ("localhost", "127.0.0.1", this_host):
        return True
    return HOST_ALIASES.get(host) == this_host or HOST_ALIASES.get(this_host) == host


def parse_workers(spec: str) -> list[Worker]:
    """Parse '--workers' entries: host:card, or host:card:remote_cwd[:remote_python] for a
    remote whose checkout/env don't live at the same absolute paths as the local worktree
    (e.g. a different user/home on that host)."""
    out = []
    this_host = local_host()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        host, _, rest = part.partition(":")
        card_str, _, rest2 = rest.partition(":")
        remote_cwd, _, remote_python = rest2.partition(":")
        # report.json records a worker name as provenance, so a local worker is recorded
        # under the box's real name rather than the literal the caller typed: "localhost:0" in
        # a release parity record names no box at all.
        local = _is_local(host, this_host)
        out.append(Worker(host=this_host if local else host, card=int(card_str or 0),
                           is_local=local,
                           remote_cwd=remote_cwd or None,
                           remote_python=remote_python or None))
    # Same reason for the default worker: "pc:0" on a different box would be a false record.
    return out or [Worker(host=this_host, card=0, is_local=True)]


def remote_worker_problems(workers: list[Worker], probe=None) -> list[str]:
    """Probe every remote worker once: reachable, not this same box, and the card node exists.

    Locality is decided by name (``parse_workers``), and a name can lie in both directions. An
    ssh alias that only exists in one user's config on one host is not a hostname anywhere else:
    running the gate ON qb2 with ``--workers qb2:2`` classified qb2 as remote, ssh'd to a name
    that box cannot resolve, and every device leg exited 255 in 0s while the in-process legs
    passed — 47 minutes of gate reporting FAIL with no model having run (2026-08-23, v0.6.7).
    The inverse is just as quiet: an alias that does resolve, to this very box, silently doubles
    a card's load instead of fanning out. So each distinct remote host is probed for its own
    hostname and its device nodes before the first fold, and any of the three failures aborts in
    seconds naming the host and the spec that would fix it.
    """
    problems = []
    this_host = local_host()
    if probe is None:
        def probe(host):
            r = subprocess.run(["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=5", host,
                                "hostname; ls /dev/tenstorrent 2>/dev/null"],
                               capture_output=True, text=True, timeout=30)
            return r.returncode, r.stdout, r.stderr
    by_host: dict[str, list[Worker]] = {}
    for w in workers:
        if not w.is_local:
            by_host.setdefault(w.host, []).append(w)
    for host, ws in by_host.items():
        cards = sorted({w.card for w in ws})
        try:
            rc, out, err = probe(host)
        except subprocess.TimeoutExpired:
            rc, out, err = 255, "", "ssh probe timed out"
        if rc != 0:
            detail = (err or out).strip().splitlines()
            problems.append(
                f"remote worker host {host!r} is not reachable over ssh "
                f"({detail[-1] if detail else f'exit {rc}'}). Every device leg would exit 255 "
                f"in 0s. If {host!r} is an ssh alias, it only exists in the config of the user "
                f"and host you wrote it for — name a host this box can reach, or "
                f"'localhost:{cards[0]}' if you meant this box.")
            continue
        lines = [l.strip() for l in out.splitlines() if l.strip()]
        remote_host = lines[0].split(".")[0] if lines else ""
        if remote_host and remote_host == this_host:
            problems.append(
                f"remote worker host {host!r} resolves to this same box ({this_host}); it would "
                f"ssh to itself and stack {len(ws)} worker(s) on one machine instead of fanning "
                f"out. Write 'localhost:{cards[0]}' (or drop the entry) instead.")
            continue
        nodes = {l for l in lines[1:]}
        absent = [c for c in cards if str(c) not in nodes]
        if absent:
            problems.append(
                f"remote worker host {host!r} has no device node(s) "
                f"{', '.join(f'/dev/tenstorrent/{c}' for c in absent)}"
                f"{f' (it has {sorted(nodes)})' if nodes else ' (no /dev/tenstorrent at all)'}. "
                f"A card number is per-host: the same number on the wrong box is a different card.")
    return problems


def _find_results_dir(out_dir: Path) -> Path | None:
    """The inner ``<model>_results_<id>/`` dir the scorer wants, located by its results.json.
    tt-bio predict writes results into a subdir of ``--out_dir``; the scorer expects that
    inner dir as the dev_dir. results.json present is also the fold-success signal."""
    if not out_dir.is_dir():
        return None
    for p in out_dir.iterdir():
        if p.is_dir() and (p / "results.json").exists():
            return p
    return None


def _reap(proc) -> None:
    """Terminate a fold's whole process group, escalating to SIGKILL after a short grace.

    The group, not the pid: `tt_bio.main predict` folds in a spawned worker, and signalling
    only the CLI orphaned that worker with the card open. Measured 2026-10-02 on qb2 card 2:
    a protenix-v2 seed wedged inside ttnn.to_torch, the fold timeout killed the CLI, and the
    worker held the card at 100% CPU for 46 min, so every later leg refused at device open
    with "nothing ran". SIGTERM never reached it (the wedged call does not return to the
    interpreter); only SIGKILL did, which is why the group always gets one.
    """
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=10)
    except subprocess.TimeoutExpired:
        pass
    except (ProcessLookupError, PermissionError):
        pass
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    proc.wait()
    # SIGKILL is asynchronous: wait until the group is empty, so the next leg's device open
    # does not race a holder that is still exiting.
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            os.killpg(proc.pid, 0)
        except (ProcessLookupError, PermissionError):
            break
        time.sleep(0.1)
    gate_guard.untrack_leg(proc.pid)


def _popen_leg(cmd, **kw) -> subprocess.Popen:
    """Start a fold or scorer in its own process group, registered so that _reap and a signal
    to the gate (gate_guard.install_teardown) both reach every process it spawns."""
    proc = subprocess.Popen(cmd, cwd=REPO, start_new_session=True, **kw)
    gate_guard.track_leg(proc.pid)
    return proc


def _run_local_fold(wrapped, out_dir: Path, logf, fold_timeout: float | None):
    """Run a local device fold with poll-based completion detection. Returns (rc, timed_out).

    Two hang classes are handled by one loop:
      - shutdown hang AFTER success: a boltz2 affinity predict can hang in do_select on exit
        after writing results.json (a process-exit bug, not a fold failure). results.json is
        the success signal, so once it appears we grant a short grace window then reap a hung
        shutdown -> (0, False).
      - real hang BEFORE success: a fold that never writes results.json within fold_timeout
        (e.g. a flaky MSA server, #6 in the postmortem) is killed -> (timeout-sentinel, True).
    """
    GRACE_S = 30.0
    proc = _popen_leg(wrapped, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.monotonic()
    folded_at = None
    while True:
        rc = proc.poll()
        if rc is not None:
            _reap(proc)  # the CLI exited; take any worker it left behind with it
            gate_guard.stop_if_stopped_outside(rc)
            return rc, False
        if folded_at is None and _find_results_dir(out_dir) is not None:
            folded_at = time.monotonic()
        if folded_at is not None and time.monotonic() - folded_at >= GRACE_S:
            _reap(proc)
            return 0, False
        if folded_at is None and fold_timeout and time.monotonic() - t0 > fold_timeout:
            _reap(proc)
            return -99, True
        time.sleep(2.0)


def _run_remote_fold(wrapped, worker: "Worker", out_dir: Path, logf, fold_timeout: float | None):
    """Run a fold on a remote host, then rsync its output dir back to the coordinator so the
    LOCAL scorer can see it. Returns (rc, timed_out).

    Fixes the postmortem's latent remote bug: device_cmd bakes the coordinator's absolute
    --out_dir into the command, so a remote fold writes to that same absolute path ON THE
    REMOTE; without this copy-back the local scorer never sees the output. Correct-by-
    construction and isolated to the non-local branch; the tested release path is local cards.
    """
    try:
        proc = subprocess.run(wrapped, cwd=REPO, stdout=logf, stderr=subprocess.STDOUT,
                              timeout=fold_timeout)
    except subprocess.TimeoutExpired:
        return -99, True
    gate_guard.stop_if_stopped_outside(proc.returncode)
    if proc.returncode == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        subprocess.run(["rsync", "-a", "-e", "ssh -o ConnectTimeout=5",
                        f"{worker.host}:{out_dir}/", f"{out_dir}/"], check=False)
    return proc.returncode, False


#: Local workers whose fold timed out this run. A timeout leaves the chip wedged, not merely
#: busy: on 2026-10-02 qb2 card 2 hung a protenix-v2 fold four times in four runs, and after
#: the first timeout every later fold on that card sat at its device-open probe until its own
#: timeout, 40 minutes a seed. So a card is folded on no further after one, and its seeds fail
#: at once with the reason, while the other workers carry on.
_WEDGED: set[Worker] = set()


def run_folds_fanout(leg: Leg, seeds: list[int], workdir: Path, workers: list[Worker],
                     log_dir: Path, resume: bool = True, fold_timeout: float | None = None,
                     extra_env: dict | None = None) -> dict:
    """Run one device fold per seed, fanned across workers; return {seed: out_dir_or_error}.

    Workers run in parallel; each worker runs its seeds serially (one device context per
    process). Local workers use poll-based reaping; remote workers rsync output back. With
    ``resume`` (default) a seed whose output already carries a results.json is reused, so a
    bounded turn never re-folds work a prior turn finished.

    Invariant, load-bearing: ``worker_run`` must never return while a fold it started is
    still alive. Folds are spawned from a thread-pool thread, and PR_SET_PDEATHSIG (armed by
    the spawned CLI, see tt_bio/device_lease.py) is delivered on the exit of the THREAD that
    created the process, not of the driver. Serial-and-wait keeps that a no-op; an async
    refactor of this function would start killing live folds.
    """
    leg_dir = workdir / leg.id
    leg_dir.mkdir(parents=True, exist_ok=True)
    results: dict[int, Path] = {}
    # round-robin seeds across workers; group by worker so each runs serially, workers parallel
    live = [w for w in workers if w not in _WEDGED] or workers
    by_worker: dict[Worker, list[int]] = {}
    for i, s in enumerate(seeds):
        by_worker.setdefault(live[i % len(live)], []).append(s)

    import concurrent.futures

    def worker_run(w: Worker, seeds_w: list[int]):
        out = {}
        for s in seeds_w:
            out_dir = leg_dir / f"seed{s}"
            if resume:
                inner = _find_results_dir(out_dir)
                if inner is not None:
                    out[s] = inner
                    continue
            if w in _WEDGED:
                out[s] = {"error": f"not run: a fold timed out on {w.host}:{w.card} earlier in this "
                          f"run and left the chip wedged (tt-smi -r {w.card}, then rerun)", "wall": 0.0}
                continue
            wrapped = w.wrap(device_cmd(leg, s, out_dir, workdir), REPO, dict(extra_env or {}))
            logf = open(log_dir / f"{leg.id}_seed{s}.log", "w")
            t0 = time.monotonic()
            try:
                runner = _run_local_fold if w.is_local else _run_remote_fold
                rc, timed_out = (runner(wrapped, out_dir, logf, fold_timeout) if w.is_local
                                 else runner(wrapped, w, out_dir, logf, fold_timeout))
            finally:
                logf.close()
            wall = time.monotonic() - t0
            if timed_out:
                if w.is_local:
                    _WEDGED.add(w)
                out[s] = {"error": f"fold timed out after {fold_timeout:.0f}s (no results.json: a "
                          f"wedged chip, or a flaky MSA server, see RELEASING.md)", "wall": wall}
            elif rc != 0:
                out[s] = {"error": f"predict exited {rc}", "wall": wall}
            else:
                out[s] = _find_results_dir(out_dir) or out_dir
        return out

    with concurrent.futures.ThreadPoolExecutor(max_workers=len(by_worker)) as ex:
        futs = [ex.submit(worker_run, w, j) for w, j in by_worker.items()]
        for f in concurrent.futures.as_completed(futs):
            for s, v in f.result().items():
                results[s] = v
    return results


# ---------------------------------------------------------------------------
# Scoring dispatch — reuse the vetted scorers, never re-derive
# ---------------------------------------------------------------------------
def _run(cmd: list[str], log_path: Path) -> tuple[int, str]:
    with open(log_path, "w") as f:
        proc = subprocess.run(cmd, cwd=REPO, stdout=f, stderr=subprocess.STDOUT)
    return proc.returncode, (log_path.read_text() if log_path.exists() else "")


def _fixture_seed_dirs(spec: str, seeds: list[int]) -> list[str]:
    base = _fixture_dir(spec)
    return [str(base / f"seed{s}") for s in seeds]


def score_structure(leg: Leg, dev_dirs: list[str], out_json: Path, log_path: Path) -> dict | None:
    cmd = [sys.executable, "scripts/pharma_parity.py", "structures",
           "--ref-fixtures", leg.fixture, "--dev-dirs", *dev_dirs,
           "--label", leg.id, "--out", str(out_json)]
    rc, _ = _run(cmd, log_path)
    if rc != 0 or not out_json.exists():
        return None
    return json.loads(out_json.read_text())


def score_affinity(leg: Leg, dev_dirs: list[str], out_json: Path, log_path: Path) -> dict | None:
    ref_dirs = _fixture_seed_dirs(leg.fixture, list(leg.seeds))
    cmd = [sys.executable, "scripts/boltz2_affinity_parity.py",
           "--ref-dirs", *ref_dirs, "--dev-dirs", *dev_dirs,
           "--target-id", leg.target_id, "--paired", "--out", str(out_json)]
    rc, _ = _run(cmd, log_path)
    if rc != 0 or not out_json.exists():
        return None
    return json.loads(out_json.read_text())


# ---------------------------------------------------------------------------
# Integration-parity envelope — the CORRECTNESS criterion for diffusion legs
# ---------------------------------------------------------------------------
# Replaces the old R/D/X same-backend self-consistency floor (see the module docstring
# "INTEGRATION-PARITY ENVELOPE" note and docs/implementation-parity.md). For a diffusion
# leg (structure/affinity), correctness is a DETERMINISTIC shared-draws test:
#   device_bf16 (TT, the port)  vs  reference_fp32 (CPU)      -> numerator
#   reference_bf16 (CPU)        vs  reference_fp32 (CPU)      -> measured bf16 envelope
# All three are tt-bio's own code (CPU refs via --accelerator cpu --no_kernels) from the SAME
# --seed, so the diffusion torch.randn draws are byte-identical (CPU MT19937) by construction
# and the only difference is arithmetic. PASS iff numerator <= envelope*(1+margin)+abs_floor on
# every metric. The two CPU references are the CACHED fixture (fingerprinted like the old ones);
# only the device fold + scoring re-run per release. Regenerate them with --regen-refs.
def _envelope_ref_complete(inner: Path | None, leg: Leg) -> Path | None:
    """A structure leg's envelope ref is only usable if its CA-RMSD CIF is actually present —
    results.json alone (e.g. a regen that crashed before writing structures/) is not enough and
    must not be handed to the scorer, which has no graceful path for a missing file."""
    if inner is None or leg.kind != "structure":
        return inner
    return inner if (inner / "structures" / f"{leg.target_id}.cif").exists() else None


def envelope_ref_dirs(leg: Leg) -> tuple[Path | None, Path | None]:
    """Locate the fp32 + bf16 CPU shared-draw reference result dirs for an envelope leg.

    Convention: ``<fixture>/ref_fp32/`` and ``<fixture>/ref_bf16/`` each hold the inner
    ``<model>_results_<id>/`` dir a fold writes (located by its results.json). Returns
    (fp32_inner, bf16_inner); a missing OR structurally-incomplete side is None (leg ->
    BLOCKED-REF-REGEN-NEEDED, never a crash mid-scoring)."""
    base = _fixture_dir(leg.fixture)
    fp32 = _envelope_ref_complete(_find_results_dir(base / "ref_fp32"), leg)
    bf16 = _envelope_ref_complete(_find_results_dir(base / "ref_bf16"), leg)
    return fp32, bf16


def score_envelope(leg: Leg, dev_dir: str, ref_fp32: Path, ref_bf16: Path,
                   out_json: Path, margin: float) -> dict | None:
    """Score one diffusion leg with the deterministic shared-draws envelope test.

    Reuses scripts/integration_envelope.py (the vetted envelope scorer + per-leg distance
    primitives) — nothing re-derived here. Writes the report to out_json for --resume and
    returns it (mode == 'integration_envelope', consumed by extract_verdict)."""
    sys.path.insert(0, str(REPO / "scripts"))
    from integration_envelope import envelope_verdict  # lazy: pulls numpy/gemmi
    rep = envelope_verdict(dev_dir, ref_fp32, ref_bf16, leg.kind, leg.target_id, margin)
    out_json.write_text(json.dumps(rep, indent=2))
    return rep


def _ref_settings(leg: Leg) -> dict:
    """The settings that DEFINE this leg's reference — the fingerprint's cache key. Change any of
    these and the reference must be regenerated (fingerprint drift => BLOCKED-REF-REGEN-NEEDED)."""
    return {"device_args": list(leg.device_args), "seed": ENVELOPE_SEED,
            "shared_draw_seed": ENVELOPE_SEED,  # the shared-draws discipline is part of the ref identity
            "yaml": leg.yaml, "model": leg.model, "target_id": leg.target_id, "msa": leg.msa}


def _refs_identical(base: Path) -> bool:
    """True when a fixture's fp32 and bf16 references are the same bytes.

    The envelope denominator IS the fp32-vs-bf16 distance, so two identical references make it
    zero and every device residual then reads as a GAP no matter how small it is. That is not a
    hypothetical: it is what a ttnn-only model produced, both references having run on the card.
    Compared on the structures, not results.json, because the scorer reads coordinates."""
    import hashlib

    def digest(d: Path) -> str | None:
        cifs = sorted(d.rglob("*.cif"))
        if not cifs:
            return None
        h = hashlib.sha256()
        for p in cifs:
            h.update(p.read_bytes())
        return h.hexdigest()

    a, b = digest(base / "ref_fp32"), digest(base / "ref_bf16")
    return a is not None and a == b


def regen_envelope_refs(legs: list, workdir: Path, log_dir: Path,
                        fold_timeout: float | None, resume: bool) -> int:
    """(Re)generate each envelope leg's fp32 + bf16 CPU shared-draw references into
    <fixture>/ref_{fp32,bf16}/ and write the fixture meta.json (fingerprint cache key).

    Both references are the SAME tt-bio CPU torch path (--accelerator cpu --no_kernels; the pure
    torch trimul, no CUDA cuequivariance) at ENVELOPE_SEED, differing only by the TT_BIO_REF_BF16
    bf16-autocast toggle — so they share one CPU-MT19937 diffusion draw sequence by construction.
    Run SERIALLY (fp32 then bf16, one leg at a time): concurrent pure-torch CPU folds oversubscribe
    the host and triple wall-clock (measured 2026-07-23). This is the expensive cached step; a
    normal gate run then only re-folds the device side + scores."""
    local = Worker(host=local_host(), card=0, is_local=True)
    n_ok = 0
    for leg in legs:
        if not _is_envelope_leg(leg) or not leg.fixture or leg.legacy_rdx:
            continue
        base = _fixture_dir(leg.fixture)
        base.mkdir(parents=True, exist_ok=True)
        leg_ok = True
        for dtype, env in (("fp32", dict(_shared_draw_env())),
                           ("bf16", {"TT_BIO_REF_BF16": "1", **_shared_draw_env()})):
            out_dir = base / f"ref_{dtype}"
            if resume and _envelope_ref_complete(_find_results_dir(out_dir), leg) is not None:
                print(f"  {leg.id} ref_{dtype}: cached, skip")
                continue
            # Generate into a sibling .partial dir and swap on success. out_dir must start
            # empty (a prior interrupted regen can leave a STALE results.json with no
            # structures/*.cif; _run_local_fold's completion check is a bare
            # _find_results_dir probe, so it would see that stale file the instant the fresh
            # subprocess starts, believe the NEW fold already "folded", and reap it after the
            # grace window without ever letting it run) -- but clearing out_dir ITSELF before
            # folding meant any failure deleted the leg's committed results.json provenance,
            # which on a host holding the only copy is unrecoverable. Only the swap touches
            # out_dir, and only after the fold produced a complete reference.
            part = out_dir.parent / f".{out_dir.name}.partial"
            if part.exists():
                shutil.rmtree(part)
            part.mkdir(parents=True, exist_ok=True)
            cmd = device_cmd(leg, ENVELOPE_SEED, part, workdir) + ["--accelerator", "cpu", "--no_kernels"]
            wrapped = local.wrap(cmd, REPO, env)
            logf = open(log_dir / f"regen_{leg.id}_{dtype}.log", "w")
            t0 = time.monotonic()
            try:
                rc, timed_out = _run_local_fold(wrapped, part, logf,
                                                leg_fold_timeout(leg, fold_timeout))
            finally:
                logf.close()
            wall = time.monotonic() - t0
            ok = (rc == 0 and _envelope_ref_complete(_find_results_dir(part), leg) is not None)
            if ok:
                if out_dir.exists():
                    shutil.rmtree(out_dir)
                part.rename(out_dir)
            else:
                shutil.rmtree(part, ignore_errors=True)
            print(f"  {leg.id} ref_{dtype}: {'OK' if ok else 'FAILED'} ({wall/60:.1f} min)"
                  + ("" if ok else f" rc={rc} timed_out={timed_out} — see regen_{leg.id}_{dtype}.log"))
            leg_ok &= ok
        if leg_ok and _refs_identical(base):
            print(f"  {leg.id}: ref_fp32 and ref_bf16 are byte-identical — the bf16 autocast "
                  "never applied, so the envelope denominator is 0 and any device residual "
                  "reads as a false GAP. Refusing to write meta.json for this leg.")
            leg_ok = False
        if leg_ok:
            envelope_meta = {"reference_impl": ENVELOPE_REF_IMPL, "reference_version": _repo_commit(),
                             "reference_commit": _repo_commit(), "settings": _ref_settings(leg),
                             "seeds": [ENVELOPE_SEED]}
            # MERGE, never clobber, a HARVESTED fixture's top-level meta.json: the
            # "official Aureka-OpenDDE"/"official ByteDance Protenix" provenance, command,
            # date, invalidation_rule are read by the legacy R/D/X scorer (pharma_parity.py,
            # --legacy-rdx) against the ALREADY-COMMITTED seed0-4 dirs -- unrelated to and
            # unaffected by this envelope regen. Overwriting the whole file here previously
            # destroyed that provenance every time the envelope refs were regenerated
            # (root cause of the ff473d2ed / 88c14f3b2 / 025ef2479 back-and-forth).
            #
            # A fixture is harvested iff its top-level reference_impl names a FOREIGN
            # implementation. The earlier test was "settings_tag in old_meta", which
            # conflated two independent properties: settings_tag only means "this fixture
            # also carries legacy R/D/X seed0-4 dirs", and that is true of the
            # envelope-native boltz2 affinity fixtures too. On those, the nest-and-keep
            # branch wrote the new identity under "envelope" and orphaned the old flat one,
            # leaving two structurally identical provenance blocks that disagreed about
            # reference_commit. Scoring read the right one (see fixture_fingerprint), but a
            # human auditing the fixture read the pre-fix commit. Envelope-native fixtures
            # now get their envelope provenance replaced in place; the legacy keys
            # (settings_tag and friends) are still preserved.
            meta_path = base / "meta.json"
            old_meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
            if old_meta.get("reference_impl", ENVELOPE_REF_IMPL) != ENVELOPE_REF_IMPL:
                old_meta["envelope"] = envelope_meta
                meta = old_meta
            else:
                meta = {k: v for k, v in old_meta.items()
                        if k != "envelope" and k not in envelope_meta}
                meta.update(envelope_meta)
            # The legacy R/D/X scorer refuses any fixture whose meta.json does not name its
            # own settings tag (pharma_parity.py, "settings-tag mismatch"), so a fixture the
            # branch above wrote flat has been unscoreable under --legacy-rdx ever since:
            # boltz2-{trpcage,prot,hsa}-nomsa hard-ERRORed the first time this gate could
            # reach them. The tag IS the directory name, so write it and the guard compares
            # two real values instead of None against a string.
            meta.setdefault("settings_tag", base.name)
            meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True))
            n_ok += 1
    # refresh the fingerprint index so a matching reference takes the fast (device-only) path
    idx = load_fingerprint_index()
    for leg in legs:
        if _is_envelope_leg(leg) and leg.fixture:
            fp = fixture_fingerprint(leg.fixture)
            if fp:
                idx[leg.id] = fp
    FINGERPRINT_INDEX.write_text(json.dumps(idx, indent=2, sort_keys=True))
    n_want = sum(1 for l in legs if _is_envelope_leg(l) and l.fixture and not l.legacy_rdx)
    print(f"regen complete: {n_ok} of {n_want} leg(s) with fp32+bf16 references; "
          "fingerprint index updated.")
    # Exit non-zero when a leg did not land. Printing "complete" after generating nothing is
    # how a later gate run comes to trust a reference that was never written.
    return 0 if n_ok == n_want else 1


def _repo_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO,
                                       text=True, timeout=5).strip()
    except Exception:
        return "unknown"


def _load_script_module(name: str, path: Path):
    """Load a script as a module by explicit path, under the name we pass.

    The name is ours to choose, which is the point: two port dirs can hold files of the
    same name (``rf3_port/parity_gate.py`` and ``rfd3_port/parity_gate.py``) and a bare
    ``import parity_gate`` binds ``sys.modules`` process-wide for whoever asks second.
    """
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_release_gate():
    """Import scripts/release_gate.py as a module so the boltzgen/abag legs can call its
    vetted ``run_boltzgen`` / ``run_opendde_abag`` IN-PROCESS and capture their real structured
    row (scRMSD/pass-rate, DockQ/fnat) — instead of shelling out and capturing only a return
    code. That removes the live-vs-committed shape mismatch (postmortem #3) at the root."""
    return _load_script_module("tt_bio_release_gate", REPO / "scripts" / "release_gate.py")


# Legs whose scorer already exists, vetted, in release_gate.py: this gate calls THAT function
# and captures its real structured row. One implementation of each leg, not two.
DELEGATED_KINDS = {
    "boltzgen": lambda rg: rg.run_boltzgen(rg._load_designability_harness(), keep=False),
    "abag": lambda rg: rg.run_opendde_abag(keep=False),
    "capacity": lambda rg: rg.run_capacity_all(keep=False),
    "nesso1": lambda rg: rg.run_nesso1(keep=False),
    "rf3_xtal": lambda rg: rg.run_rf3_1024aa(keep=False),
    "mol1_xtal": lambda rg: rg.run_model("mol1", rg._load_structure_harness(), keep=False),
    "rfd4_trunk": lambda rg: rg.run_rfd4_trunk(keep=False),
    "rfd4_wh": lambda rg: rg.run_rfd4_wh(keep=False),
    "rfd4_popvax": lambda rg: rg.run_rfd4_popvax(keep=False),
    "bc2_grad": lambda rg: rg.run_bc2_stack(keep=False),
    "diffdock_pose": lambda rg: rg.run_diffdock_pose(keep=False),
    "cellgemma_parity": lambda rg: rg.run_cellgemma_parity(keep=False),
    "bioemu2_parity": lambda rg: rg.run_bioemu2_parity(keep=False),
}


def run_inprocess(leg: Leg, out_json: Path, log_path: Path, env: dict,
                  fold_timeout: float | None = None, pin_card: int | None = None) -> dict | None:
    """Run the dedicated harness for esmc/saprot/esmfold2 (subprocess) or the in-process
    designability/DockQ leg for boltzgen/abag. Persists the report to out_json (for --resume).

    pin_card sets TT_VISIBLE_DEVICES for every harness, spawned or delegated. Without it they
    inherit the gate's environment, which has no device restriction, so on a multi-chip host they
    open the WHOLE mesh. On the 32-chip Wormhole galaxy that fails before any compute: 32 copies of
    "Read unexpected run_mailbox value: 0x40" (one per chip, all on core (x=25,y=17), i.e. stale
    state left by the previously-stopped 32-worker service) and then a nonsense
    "Out of Memory ... allocate 524288 B ... bank size is 1073741792 B" — a 512 KB request against
    a 1 GB bank, meaning the allocator saw DRAM as full rather than actually being short of it.
    The per-card legs, which are pinned, passed on those same chips in the same run. Pinning is
    also simply correct: these legs score one card's numerics, so they have no use for a mesh."""
    if leg.kind in DELEGATED_KINDS:
        # These legs run in THIS process and shell out from there, so the pin has to be on this
        # process's environment. Setting it only on the spawned-harness branch below left every
        # delegated leg inheriting an unrestricted environment: boltzgen then designs on card 0
        # whatever --workers said (scripts/boltzgen_designability.py:_visible_device_ids), and an
        # unpinned fan-out takes every card on the box (measured on qb1: a 4-unit fan-out with
        # TT_VISIBLE_DEVICES unset selects [0, 1, 2, 3]).
        prior = os.environ.get("TT_VISIBLE_DEVICES")
        if pin_card is not None:
            os.environ["TT_VISIBLE_DEVICES"] = str(pin_card)
        try:
            row = DELEGATED_KINDS[leg.kind](_load_release_gate())
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        finally:
            if pin_card is not None:
                if prior is None:
                    os.environ.pop("TT_VISIBLE_DEVICES", None)
                else:
                    os.environ["TT_VISIBLE_DEVICES"] = prior
        out_json.write_text(json.dumps(row, indent=2, default=str))
        return row

    if leg.kind == "rfd3":
        # Card-free in-process: run the ported featurizer on the committed IAI
        # fixture and compare every f key bit-exact vs the committed foundry
        # reference (scripts/rfd3_port/parity_gate.py). No device, no fold.
        # Loaded by path under a name of its own: scripts/rf3_port/parity_gate.py is a
        # different scorer with the same module name and the same featurizer_parity()
        # entry point, and a bare import binds sys.modules["parity_gate"] process-wide
        # for whoever asks second.
        try:
            rep = _load_script_module("rfd3_parity_gate",
                                      REPO / "scripts" / "rfd3_port" / "parity_gate.py"
                                      ).featurizer_parity()
        except Exception as e:
            return {"error": f"{type(e).__name__}: {e}"}
        out_json.write_text(json.dumps(rep, indent=2))
        return rep

    if leg.kind == "af2ig":
        # Card-free: rebuild the AF2-IG feature dict for the committed laczc128_b80 fixture and
        # compare every featurizer key bit-exact against the captured production forward pass.
        #
        # A subprocess with PYTHONPATH=REPO, not an in-process import. `scripts/` is what Python
        # puts on sys.path[0] for this file, so an in-process `import tt_bio` resolves through
        # the editable install to the SHARED checkout -- the gate would score installed code
        # rather than the tree it lives in, and on a worktree whose tt_bio is newer than the
        # install it fails outright (`tt-bio-worktree-run-recipe`).
        return _port_gate_subprocess(["scripts/af2_port/parity_gate.py"], out_json,
                                     "af2ig_featurizer")

    if leg.kind == "pxdesign":
        # Card-free, and checkpoint-free too: the capture carries the upstream featurizer's own
        # inputs and outputs, so nothing here needs the 1.7 GB PXDesign weights.
        return _port_gate_subprocess(["scripts/pxdesign_port/parity_gate.py"], out_json,
                                     "pxdesign_featurizer")

    if leg.kind == "af2ig_trunk":
        # Card-free but NOT checkpoint-free: unlike the featurizer leg this one needs the
        # 373 MB parameter file, so a host without it reports a GAP instead of failing.
        params = _af2ig_params()
        if not params.exists():
            return {"mode": "af2ig_taps", "verdict": "GAP",
                    "error": f"checkpoint absent: {params} (set AF2IG_PARAMS)"}
        return _port_gate_subprocess(["scripts/af2_port/tap_gate.py", "--params", str(params),
                                      "--stage", leg.stage or "complex"], out_json, "af2ig_taps")

    if leg.kind == "af2ig_trunk_device":
        # Same scorer with --device, so it needs both the checkpoint AND a card; either absent
        # is a GAP, since a host without a Tenstorrent chip has nothing to say about the ttnn
        # trunk. Pinned to one card because the leg scores one card's numerics.
        params = _af2ig_params()
        if not params.exists():
            return {"mode": "af2ig_taps", "verdict": "GAP",
                    "error": f"checkpoint absent: {params} (set AF2IG_PARAMS)"}
        if not sorted(Path("/dev/tenstorrent").glob("[0-9]*")):
            return {"mode": "af2ig_taps", "verdict": "GAP", "error": "no Tenstorrent card"}
        env_extra = {"TT_VISIBLE_DEVICES": str(pin_card)} if pin_card is not None else {}
        return _port_gate_subprocess(["scripts/af2_port/tap_gate.py", "--params", str(params),
                                      "--stage", leg.stage or "complex", "--device"],
                                     out_json, "af2ig_taps", env_extra=env_extra)

    if leg.kind == "esmc":
        script = "scripts/esmc6b_embed_parity.py" if leg.model == "esmc-6b" else "scripts/esmc_embed_parity.py"
        # esmc_embed_parity multi-leg mode: --seqs + --out writes the pharma-style targets
        # report whose shape matches the committed esmc-{300m,600m}.json. (6b has no --model.)
        cmd = [sys.executable, script, "--seqs", "trpcage,gb1,ubiquitin,lysozyme", "--out", str(out_json)]
        if leg.model != "esmc-6b":
            cmd[2:2] = ["--model", leg.model]
    elif leg.kind == "saprot":
        cmd = [sys.executable, "scripts/pharma_parity.py", "saprot", "--model", leg.model,
               "--out", str(out_json)]
    elif leg.kind == "esmfold2":
        cmd = [sys.executable, "scripts/esmfold2_e2e_parity.py",
               "--checkpoint", leg.model,
               "--proteins", "trpcage,gb1,ubiquitin,lysozyme",
               "--seeds", ",".join(str(x) for x in leg.seeds),
               "--out", str(out_json), *leg.device_args]
        if leg.fixture:
            cmd += ["--ref_fixture", str(_fixture_dir(leg.fixture))]
        # Mirror production (main.py): esmfold2 auto-runs --fast on Wormhole because the
        # non-fast model needs >12 GB DRAM/chip; without this the device load OOMs.
        from tt_bio.tenstorrent import is_wormhole
        if is_wormhole():
            cmd.append("--fast")
    else:
        return None
    if pin_card is not None:
        env = {**env, "TT_VISIBLE_DEVICES": str(pin_card)}
    try:
        with open(log_path, "w") as f:
            proc = _popen_leg(cmd, stdout=f, stderr=subprocess.STDOUT, env=env)
            try:
                proc.wait(timeout=fold_timeout)
            finally:
                _reap(proc)
    except subprocess.TimeoutExpired:
        return {"error": f"{leg.id} harness timed out after {fold_timeout:.0f}s"}
    if proc.returncode != 0:
        return None
    if out_json.exists():
        return json.loads(out_json.read_text())
    return None


# ---------------------------------------------------------------------------
# Verdict extraction + drift check
# ---------------------------------------------------------------------------
# The device must put the ligand within this far of where the reference puts it, in the
# reference's protein frame, and it must touch the protein at all. Measured 2026-09-09 on
# 1FKG: 0.89 A displacement, 52 contacts vs the reference's 54, closest contact 2.82 A. These
# are loose bounds on a gross failure (ligand in solvent, ligand dropped), not accuracy targets
# -- the accuracy numbers are the drift check against the committed record.
ESMFOLD2_LIGAND_MAX_RMSD_A = 2.5
ESMFOLD2_LIGAND_MAX_CONTACT_A = 5.0
ESMFOLD2_LIGAND_MIN_CONTACTS = 10


def _esmfold2_confidence_gap(targets: list, max_delta: float | None,
                             max_delta_fast: float | None = None) -> str:
    """Why an esmfold2 record's confidence fails its leg's bar, or "" if it passes or is ungraded.

    Kabsch and the distance-matrix metric cannot see this failure: ESMFold2-Fast at 512 aa placed
    the reference's structure inside the seed floor while reading mean plDDT 0.021 low
    (docs/esmfold2-e2e-parity.md). So a leg that sets `max_plddt_delta` grades the same-seed
    mean-plDDT gap the harness reports (`plddt_mean.mean_abs_delta`) directly. A record the
    harness marks `fast` is graded at `max_delta_fast` when the leg sets one; a record without
    the mark is graded at the normal bar."""
    if max_delta is None:
        return ""
    gaps = []
    for t in targets:
        bar = max_delta_fast if t.get("fast") and max_delta_fast is not None else max_delta
        delta = (t.get("plddt_mean") or {}).get("mean_abs_delta")
        if delta is None:
            gaps.append(f"{t.get('protein', '?')}: no plddt_mean block to grade")
        elif delta > bar:
            gaps.append(f"{t['protein']}: same-seed mean plDDT {delta:.4f} off the reference "
                        f"(max {bar})")
    return "; ".join(gaps)


def _esmfold2_ligand_gap(targets: list) -> str:
    """Why a ligand-bearing esmfold2 record fails, or "" if every ligand is where it should be.

    Reads the harness's `ligand` block (scripts/esmfold2_e2e_parity.ligand_placement), which is
    absent on a protein-only target and empty on a target whose ligand never reached the
    featurizer -- and an absent ligand on a cocrystal target is exactly the silent drop this
    leg exists to catch, so a named ligand with no block is a gap too.
    """
    for t in targets:
        label = str(t.get("target") or t.get("protein") or "?")
        wants_ligand = int(t.get("n_ligand_chains") or 0) > 0
        block = t.get("ligand") or {}
        if not block:
            if wants_ligand:
                return f"{label}: the input names a ligand and the fold recorded none"
            continue
        n = int(block.get("n_ligand_atoms") or 0)
        if n <= 0:
            return f"{label}: 0 ligand atoms in the fold"
        rmsd = block.get("ligand_rmsd_protein_frame")
        if rmsd is None or float(rmsd) > ESMFOLD2_LIGAND_MAX_RMSD_A:
            return (f"{label}: ligand {rmsd} A from the reference pose in the protein frame "
                    f"(max {ESMFOLD2_LIGAND_MAX_RMSD_A})")
        dev = block.get("device") or {}
        contact = dev.get("min_contact_A")
        if contact is None or float(contact) > ESMFOLD2_LIGAND_MAX_CONTACT_A:
            return f"{label}: closest ligand-protein contact {contact} A -- the ligand is in solvent"
        if int(dev.get("n_contacts") or 0) < ESMFOLD2_LIGAND_MIN_CONTACTS:
            return (f"{label}: {dev.get('n_contacts')} protein atoms within 4.5 A of the ligand "
                    f"(min {ESMFOLD2_LIGAND_MIN_CONTACTS})")
    return ""


def _rmsd_block(target_view: dict) -> dict:
    """The target's Kabsch-RMSD metric block, whatever key its record filed it under.

    Records written before the metric keys were renamed file it under "rmsd". The block always
    names itself in its own "metric" field, so key off that and fall back to the modern name.
    Keying only on "kabsch_rmsd" made an older committed record read as NO-DATA, which skipped
    that leg's drift check without saying so (protenix-v2-hsa.json, opendde.json).
    """
    if not isinstance(target_view, dict):
        return {}
    block = target_view.get("kabsch_rmsd")
    if isinstance(block, dict):
        return block
    for value in target_view.values():
        if isinstance(value, dict) and value.get("metric") == "kabsch_rmsd":
            return value
    return {}


def _structure_verdict(report: dict) -> tuple[str, str]:
    """Return (verdict, primary_metric_line) for a structures-mode report."""
    targets = report.get("targets", {})
    if not targets:
        return "NO-DATA", "no targets scored"
    # the gate metric is kabsch_rmsd within_noise_floor; aggregate across targets
    all_within = []
    lines = []
    for tid, tv in targets.items():
        kv = _rmsd_block(tv)
        within = kv.get("within_noise_floor")
        if within is None:
            continue
        all_within.append(bool(within))
        x = kv.get("cross", {}).get("mean", float("nan"))
        r = kv.get("ref_floor", {}).get("mean", float("nan"))
        d = kv.get("dev_floor", {}).get("mean", float("nan"))
        lines.append(f"{tid}: X={x:.3f} R={r:.3f} D={d:.3f} within={within}")
    if not all_within:
        return "NO-DATA", "; ".join(lines) or "no kabsch_rmsd metric"
    verdict = "PASS" if all(all_within) else "GAP"
    return verdict, "; ".join(lines)


def _affinity_verdict(report: dict) -> tuple[str, str]:
    """Affinity: gate metric is affinity_pred_value within_noise_floor; pose metrics secondary."""
    metrics = report.get("metrics", {})
    av = metrics.get("affinity_pred_value", {})
    within = av.get("within_noise_floor")
    if within is None:
        return "NO-DATA", "no affinity_pred_value metric"
    x = av.get("cross", {}).get("mean", float("nan"))
    r = av.get("ref_floor", {}).get("mean", float("nan"))
    d = av.get("dev_floor", {}).get("mean", float("nan"))
    # PASS-caveated if scalar passes but pocket-lDDT GAPs (matches the doc's convention)
    pocket = metrics.get("1-pocket_lddt", {})
    pocket_within = pocket.get("within_noise_floor")
    if within and pocket_within is False:
        v = "PASS-caveated"
    elif within:
        v = "PASS"
    else:
        v = "GAP"
    return v, f"affinity_pred_value X={x:.4f} R={r:.4f} D={d:.4f} within={within}; pocket within={pocket_within}"


def _esmc_verdict(report: dict) -> tuple[str, str]:
    t = report.get("targets", {})
    if not t:
        return "NO-DATA", "no targets"
    pccs = [v.get("dev_vs_ref_pcc", 0) for v in t.values()]
    mn = min(pccs) if pccs else 0
    return ("PASS" if mn >= 0.99 else "GAP"), f"min per-res PCC={mn:.5f}"


def _saprot_verdict(report: dict) -> tuple[str, str]:
    x = report.get("X_emb", 0)
    return ("PASS" if x >= 0.9987 else "GAP"), f"X_emb={x:.5f}"


def _boltzgen_verdict(report: dict) -> tuple[str, str]:
    # Live row (run_boltzgen): {scrmsd_median, pass_rate, gate, error}. The floor (RELEASING.md)
    # is >=50% of binders refolding within 2.0 A scRMSD.
    if report.get("error"):
        return "ERROR", str(report["error"])
    if report.get("pass_rate") is not None:
        rate = report["pass_rate"]
        return ("PASS" if report.get("gate") else "GAP"), \
               f"scRMSD pass-rate {rate*100:.0f}% (median {report.get('scrmsd_median')})"
    # Committed JSON (docs/implementation-parity-data/boltzgen.json): a designability
    # record with device_batches[].designs[].scrmsd.
    scrmsds = [x.get("scrmsd") for b in report.get("device_batches", [])
               for x in b.get("designs", []) if x.get("scrmsd") is not None]
    if scrmsds:
        rate = sum(1 for s in scrmsds if s <= 2.0) / len(scrmsds)
        return ("PASS" if rate >= 0.5 else "GAP"), f"committed scrmsd pass-rate {rate*100:.0f}% ({len(scrmsds)} designs)"
    if "_release_gate_rc" in report:  # legacy rc-only record
        rc = report["_release_gate_rc"]
        return ("PASS" if rc == 0 else "GAP"), f"release_gate rc={rc}"
    return "NO-DATA", "no designs in record"


def _abag_verdict(report: dict) -> tuple[str, str]:
    # Live row (run_opendde_abag): {dockq, fnat, gate, error}. Floor (RELEASING.md) global_dockq>=0.50.
    if report.get("error"):
        return "ERROR", str(report["error"])
    if report.get("dockq") is not None:
        return ("PASS" if report.get("gate") else "GAP"), f"global DockQ={report['dockq']:.3f}"
    dq = report.get("global_dockq")  # committed DockQ record
    if dq is not None:
        return ("PASS" if dq >= 0.50 else "GAP"), f"committed global_dockq={dq:.3f}"
    if "_release_gate_rc" in report:  # legacy rc-only record
        rc = report["_release_gate_rc"]
        return ("PASS" if rc == 0 else "GAP"), f"release_gate rc={rc}"
    return "NO-DATA", "no global_dockq in record"


def _nesso1_verdict(report: dict) -> tuple[str, str]:
    """Nesso-1: PASS iff the worst of the eleven scalars is inside the release multiple of
    upstream's own run-to-run spread AND the device did not wander between repeats. There
    is no distance to quote because the model predicts no coordinates, so the accuracy
    number is normalised to the reference's noise rather than to zero."""
    if report.get("error") and report.get("x_over_r") is None:
        return "ERROR", str(report["error"])
    if report.get("x_over_r") is None:
        return "NO-DATA", "no X_over_R in record"
    detail = (f"worst scalar {report['x_over_r']:.3f}xR"
              f" (upstream spread), device spread {report.get('spread', 0):.3g}")
    return ("PASS" if report.get("gate") else "GAP"), detail


def _rf3_xtal_verdict(report: dict) -> tuple[str, str]:
    """RF3 at 997 aa: PASS iff the worst seed's CA-RMSD to the deposited 7EIP crystal is inside
    the release floor. An absent crystal reading is NO-DATA, never a pass -- the failure this
    guards is the accuracy cell stopping emitting vs_crystal (a renamed ground_truth_ca.json)
    and the leg reporting green on a number nobody computed."""
    if report.get("error") and report.get("xtal_a") is None:
        return "ERROR", str(report["error"])
    if report.get("xtal_a") is None:
        return "NO-DATA", "no device_vs_xtal_A in record"
    detail = f"xtal {report['xtal_a']:.3f} A worst seed"
    if report.get("ref_xtal_a") is not None:
        detail += f", ref {report['ref_xtal_a']:.3f} A"
    if report.get("x_a") is not None:
        detail += f", X {report['x_a']:.3f} A"
    detail += f", n_ca {report.get('n_ca')}"
    return ("PASS" if report.get("gate") else "GAP"), detail


def _mol1_xtal_verdict(report: dict) -> tuple[str, str]:
    """Mol-1 on 7ROA: release_gate's own fold row (CA-RMSD/TM of the confidence-selected sample to
    the crystal, plus the geometry bands). No reading is NO-DATA, never a pass."""
    if report.get("rmsd") is None:
        return "ERROR", str(report.get("error") or "no RMSD in row")
    detail = f"7ROA RMSD {report['rmsd']:.3f} A TM {report['tm']:.3f} vs crystal"
    if report.get("error"):
        detail += f"; {report['error']}"
    return ("PASS" if report.get("gate") else "GAP"), detail


def _rfd4_trunk_verdict(report: dict) -> tuple[str, str]:
    if report.get("tests") is None:
        return "ERROR", str(report.get("error") or "no test counts")
    detail = (f"{report['tests'] - report['failed'] - report['skipped']}/{report['tests']} trunk "
              f"parity tests pass vs float64 + upstream fp32 goldens, {report['skipped']} skipped")
    return ("PASS" if report.get("gate") else "GAP"), detail


def _rfd4_wh_verdict(report: dict) -> tuple[str, str]:
    if report.get("tests") is None:
        return "ERROR", str(report.get("error") or "no test counts")
    passed = report["tests"] - report["failed"] - report["skipped"]
    pi = "OK" if report.get("pair_init_ok") else "FAIL"
    detail = (f"{passed}/{report['tests']} trunk parity tests pass vs float64, "
              f"{report['skipped']} skipped; pair_init {pi}")
    return ("PASS" if report.get("gate") else "GAP"), detail


def _rfd4_popvax_verdict(report: dict) -> tuple[str, str]:
    if report.get("verdict") is None:
        return "ERROR", str(report.get("error") or "the design wrote no grade")
    held = report.get("held_rmsd_a")
    floor = report.get("seed_floor_ca_rmsd_a")
    if held is None:
        # grade_family.py applies its 1.0 A hold bar only to the chains it has already judged
        # held, so a design that holds NOTHING -- the shape a broken condition actually takes --
        # comes back verdict PASS with an empty held_chains. run_rfd4_popvax catches that and
        # clears `gate`, so the leg does miss; but printing the grader's sub-verdict here put
        # "graded PASS" in the detail of a FAIL row. Print the reason the row carries instead.
        return "GAP", str(report.get("error") or "the design held no chain")
    detail = (f"conditioned binder design: held {held:.3f} A vs the 1.0 A bar, "
              f"seed floor {floor:.2f} A vs the 0.5 A bar, {report.get('designs')} designs"
              if floor is not None
              else f"conditioned binder design graded {report['verdict']}")
    return ("PASS" if report.get("gate") else "GAP"), detail


def _cellgemma_parity_verdict(report: dict) -> tuple[str, str]:
    if report.get("tests") is None:
        return "ERROR", str(report.get("error") or "no test counts")
    passed = report["tests"] - report["failed"] - report["skipped"]
    detail = f"{passed}/{report['tests']} cellgemma parity tests pass, {report['skipped']} skipped"
    return ("PASS" if report.get("gate") else "GAP"), detail


def _bioemu2_parity_verdict(report: dict) -> tuple[str, str]:
    p = report.get("parity")
    if not p:
        return "ERROR", str(report.get("error") or "no bioemu2 parity report")
    detail = (
        f"s_in cos {p['s_inputs']['cosine']:.5f}, "
        f"s cos {p['single']['cosine']:.5f}, "
        f"z cos {p['pair']['cosine']:.5f}, "
        f"step cos {p['denoise_step']['cosine']:.5f}, "
        f"step RMSD {p['denoise_step_kabsch_rmsd_A']:.3f} A, "
        f"20-step RMSD {p['rollout_kabsch_rmsd_A']:.3f} A"
    )
    if report.get("error"):
        detail = f"{detail} ({report['error']})"
    return ("PASS" if report.get("gate") else "GAP"), detail


def _bc2_grad_verdict(report: dict) -> tuple[str, str]:
    if report.get("rel_l2") is None:
        return "ERROR", str(report.get("error") or "no device_vs_f64 reading")
    detail = (f"dL/dlogits rel L2 vs float64 {report['rel_l2']:.4f} (torch bf16 "
              f"{report['bf16_rel_l2']:.4f}, {report['rel_l2'] / report['bf16_rel_l2']:.2f}x), "
              f"fd ratio {report['fd_ratio']}, repeat diff {report['repeat']}")
    return ("PASS" if report.get("gate") else "GAP"), detail


def _diffdock_pose_verdict(report: dict) -> tuple[str, str]:
    """DiffDock-L: every complex docked its full pose ensemble, and every ensemble sits no
    further from upstream's ensembles than upstream's own seeds sit from each other. A complex
    that did not dock is NO-DATA for that cell and so a miss for the leg: the pose is the
    product, and a leg that grades one of two grades a different thing each run."""
    cells = report.get("complexes") or {}
    if not cells:
        return "ERROR", str(report.get("error") or "no complex graded")
    # The release table truncates the detail to 60 characters, and complexes sorted by name put
    # 7BJJ_TVW (which passes) in front of 7NB4_U6Q (the marginal one that misses): every WH gate
    # of 12-29 printed "7BJJ_TVW 0.427 A ... 0.779" and hid which complex GAPped. Lead with the
    # worst complex, errors first, and name it in a head that fits the 60 characters.
    def _rank(item):
        c = item[1]
        return (0, 0.0, item[0]) if c.get("error") else (1, -float(c.get("over_floor") or 0.0), item[0])
    ordered = sorted(cells.items(), key=_rank)
    wid, wc = ordered[0]
    head = (f"worst {wid} ERROR; " if wc.get("error") else
            f"worst {wid} {wc['over_floor']}x floor; ")
    detail = head + "; ".join(
        f"{i} " + (c["error"] if c.get("error") else
                   f"{c['vs_upstream_A']} A vs upstream ensembles (floor {c['floor_A']} A, "
                   f"{c['over_floor']}x), rank-1 to crystal {c['crystal_A']} A vs upstream's "
                   f"{c['upstream_crystal_A']} A")
        for i, c in ordered)
    return ("PASS" if report.get("gate") else "GAP"), detail


def _capacity_verdict(report: dict) -> tuple[str, str]:
    """Capacity: PASS iff the largest-input fold stayed inside the DRAM budget AND wrote
    every sample it was asked for. An ERROR here is a real device fatal, not a soft miss --
    a harness that files an allocation failure as a per-item status is what let this class
    of bug look like progress."""
    if report.get("error"):
        return "ERROR", str(report["error"])
    peak = report.get("peak_gib")
    if peak is None:
        return "NO-DATA", "no peak DRAM measured"
    detail = f"peak {peak:.2f} GiB, {report.get('cifs')} CIFs / {report.get('paes')} PAEs"
    if report.get("legs"):
        detail += " (" + "; ".join(
            f"{r['model']} {r['peak_gib']:.2f} GiB" for r in report["legs"]
            if r.get("peak_gib") is not None) + ")"
    return ("PASS" if report.get("gate") else "GAP"), detail


def _af2ig_params() -> Path:
    """The AF2 monomer pTM parameters the two trunk legs score against.

    Resolved through ``tt_bio.weights``, not a path this file keeps of its own. A second
    resolver here is how all three af2ig legs reported "checkpoint absent" on a host that
    loads the same file fine: the gate looked under ~/pxd_tool_weights while ``tt-bio
    weights`` had unpacked it into the cache root, and a GAP reads as "not covered", which is
    indistinguishable from "not installed". AF2IG_PARAMS still overrides, because weights
    honours it as this row's legacy env, and may name either the file or its directory.
    """
    from tt_bio import weights
    art = weights.ARTIFACTS["af2-params"]
    p = weights.resolve("af2-params") or art.derived_dest()
    return (p / art.derived.expect[0]) if p.is_dir() else p


def _port_gate_subprocess(argv: list[str], out_json: Path, mode: str,
                          env_extra: dict | None = None) -> dict:
    """Run a port's own card-free scorer in a subprocess rooted at this checkout.

    PYTHONPATH is the point: these legs must score the tt_bio in the repo they are run from,
    not whichever one the venv has installed editable.
    """
    proc = subprocess.run([sys.executable, *argv], cwd=REPO, capture_output=True, text=True,
                          env={**os.environ, "PYTHONPATH": str(REPO), **(env_extra or {})})
    rep = _report_from_stdout(proc.stdout)
    if rep is None:
        return {"mode": mode, "verdict": "ERROR",
                "error": (proc.stderr or proc.stdout or "no output")[-600:]}
    out_json.write_text(json.dumps(rep, indent=2, default=str))
    return rep


def _report_from_stdout(text: str) -> dict | None:
    """The report object out of a stdout that may also carry device-log lines.

    tt-metal logs to stdout, not stderr. On a device leg its `critical` TT_THROW line lands in
    the same stream as the scorer's report, and requiring stdout to be one clean JSON document
    scores the leg ERROR on a clash that tt-bio caught and retried. That kept
    `af2ig-trunk-device` dark from the day it was added: at seq 208 on an 11x10 grid the trimul
    L1 retry fires every run, so the leg reported ERROR with tt-bio's own "the result is
    unchanged" notice as its error text (root-caused 2026-08-24, v0.7.0 gate).

    Every scorer reached through here prints its report last, so take the last object that
    decodes and let anything around it be log noise. A truncated report still decodes to
    nothing and is still an ERROR, which is the case worth keeping.
    """
    dec, found, i = json.JSONDecoder(), None, text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except json.JSONDecodeError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found = obj
        i = text.find("{", max(end, i + 1))
    return found


def _featurizer_verdict(report: dict) -> tuple[str, str]:
    """Host-featurizer value parity (rfd3, af2ig): PASS iff every comparable key is
    bit-exact vs the committed upstream capture. Both ports set that bar themselves -- a
    featurizer is mask and one-hot construction plus a coordinate copy, so anything short
    of bit-exact is a bug, not precision."""
    if report.get("error"):
        return "ERROR", str(report["error"])
    total = report.get("keys_total", 0)
    bx = report.get("keys_bitexact", 0)
    mm = report.get("mismatches", [])
    if total == 0:
        return "NO-DATA", "no keys scored"
    verdict = report.get("verdict", "PASS" if not mm else "GAP")
    detail = f"{bx}/{total} keys bit-exact"
    if mm:
        detail += f"; mismatches: {[m['key'] for m in mm]}"
    return verdict, detail


def _pxdesign_featurizer_verdict(report: dict) -> tuple[str, str]:
    """The PXDesign design featurizer, scored on its own five arms.

    A separate scorer from `_featurizer_verdict` because this gate counts ARMS, not keys: three
    of the five recompute a feature from the captured inputs, one asserts the xpb exclusion is
    load-bearing by re-running without it, and one scores the capture itself. Reporting that as
    "n/m keys bit-exact" would name the wrong thing.
    """
    if report.get("error"):
        return "ERROR", str(report["error"])
    total = report.get("checks_total", 0)
    if total == 0:
        return "NO-DATA", "no arms scored"
    passed = report.get("checks_passed", 0)
    mm = report.get("mismatches", [])
    detail = (f"{passed}/{total} arms on {report.get('capture', '?')} "
              f"({report.get('n_token', '?')} tokens, "
              f"{report.get('n_conditioned_tokens_at_origin', '?')} conditioned at origin)")
    if mm:
        detail += f"; failed: {[m['key'] for m in mm]}"
    return report.get("verdict", "PASS" if not mm else "FAIL"), detail


def _af2ig_device_verdict(leg: Leg, report: dict) -> tuple[str, str]:
    """The device trunk leg, adjudicated against its committed bf16 floor.

    The classifier is shared with the `--mutate` controls (scripts/af2_port/device_floor.py) so
    that what the gate accepts and what the controls have to break are the same function.
    """
    sys.path.insert(0, str(REPO / "scripts" / "af2_port"))
    from device_floor import af2ig_device_floor_verdict
    committed = PARITY_DATA / leg.committed_json if leg.committed_json else None
    if committed is None or not committed.exists():
        return "NO-DATA", "no committed floor record to adjudicate against"
    return af2ig_device_floor_verdict(report, json.loads(committed.read_text()))


def _af2ig_trunk_verdict(report: dict) -> tuple[str, str]:
    """AF2-IG torch trunk vs the captured JAX activations.

    PASS iff every scored tap clears the correlation and the full-array statistics bars. The
    detail names the worst tap, because a single failing block localises a transcription error
    where an aggregate cannot.
    """
    if report.get("verdict") == "GAP":
        return "GAP", str(report.get("error", "checkpoint absent"))
    if report.get("error") or report.get("verdict") == "ERROR":
        return "ERROR", str(report.get("error"))
    rows = report.get("rows") or []
    if not rows:
        return "NO-DATA", "no taps scored"
    worst = min(rows, key=lambda r: r.get("pcc", -1.0))
    # The caveat count and a vanished tap lead, because the table truncates the detail to 60
    # characters and both are cases where the leg passes for a reason that must not be silent.
    head = "%s: %d taps, %d failed" % (report.get("stage", "?"), report["taps_scored"],
                                       report["taps_failed"])
    missing = report.get("not_implemented") or []
    if missing:
        head += ", %d NOT PRODUCED (%s)" % (len(missing), missing[0])
    if report.get("in_envelope"):
        head += ", %d in the %s envelope" % (report["in_envelope"],
                                             report.get("envelope_arm", "?"))
    detail = "%s; worst %s pcc=%.6f" % (head, worst["tap"], worst.get("pcc", float("nan")))
    if report.get("scalars_failed"):
        off = [s for s in report.get("scalars", []) if s["verdict"] not in ("PASS",
                                                                            "IN-ENVELOPE")]
        detail += "; scalars off: " + ", ".join(
            "%s %+.2e" % (s["scalar"], s["got"] - s["want"]) for s in off)
    return report.get("verdict", "NO-DATA"), detail


def _envelope_verdict_row(report: dict) -> tuple[str, str]:
    """Verdict for an integration_envelope report: PASS iff every metric is within the measured
    bf16 envelope; else GAP (a real residual exceeding the envelope — to hunt, not excuse). The
    detail line lists the worst per-metric numerator/envelope ratio so a GAP is legible."""
    metrics = report.get("metrics", {})
    if not metrics:
        return "NO-DATA", "no envelope metrics scored"
    # A zero envelope on EVERY metric means the two references are the same computation, so
    # the leg is decided by abs_floor alone and measures nothing. It must never read as PASS:
    # three legs did exactly that until 2026-08-11 (ttnn-only models whose "CPU references"
    # both ran on the card). A single scalar metric rounding to a zero envelope is legitimate
    # — that is what abs_floor is for — so only a whole-report collapse is refused here.
    if all(float(m.get("envelope", 0.0) or 0.0) == 0.0 for m in metrics.values()):
        return "NO-DATA", ("every metric envelope is 0 — the fp32 and bf16 references are the "
                           "same computation, so this leg measures nothing")
    worst = max(metrics.items(), key=lambda kv: kv[1].get("ratio", 0.0))
    wk, wm = worst
    parts = [f"{k} r={m.get('ratio', float('nan')):.2f}" for k, m in metrics.items()]
    detail = f"envelope worst {wk}: num={wm['numerator']:.4f} env={wm['envelope']:.4f} " \
             f"ratio={wm['ratio']:.2f}; " + ", ".join(parts)
    return report.get("verdict", "NO-DATA"), detail


def extract_verdict(leg: Leg, report: dict | None) -> tuple[str, str]:
    if report is None:
        return "ERROR", "scorer returned no report (see log)"
    # A harness that timed out returns {"error": ...} and nothing else. Most per-kind
    # extractors check for it, but they each have to remember to; the esmfold2 one did not,
    # so a 2404 s timeout on Wormhole reported as "NO-DATA — no proteins in summary", which
    # reads as a scorer shape problem and sends the reader to the wrong place. Handled here,
    # once, before dispatch. Only an error-ONLY report is caught: several kinds deliberately
    # carry an error alongside a partial reading and adjudicate it themselves.
    if isinstance(report, dict) and report.get("error") and set(report) == {"error"}:
        return "ERROR", str(report["error"])
    # Diffusion legs (structure/affinity) score with the integration-parity envelope; a resumed
    # or legacy R/D/X report (no 'mode') still reads through the old extractors (D-diagnostic).
    if isinstance(report, dict) and report.get("mode") == "integration_envelope":
        return _envelope_verdict_row(report)
    if leg.kind == "structure":
        return _structure_verdict(report)
    if leg.kind == "affinity":
        return _affinity_verdict(report)
    if leg.kind == "esmc":
        return _esmc_verdict(report)
    if leg.kind == "saprot":
        return _saprot_verdict(report)
    if leg.kind == "boltzgen":
        return _boltzgen_verdict(report)
    if leg.kind == "abag":
        return _abag_verdict(report)
    if leg.kind == "capacity":
        return _capacity_verdict(report)
    if leg.kind == "nesso1":
        return _nesso1_verdict(report)
    if leg.kind == "rf3_xtal":
        return _rf3_xtal_verdict(report)
    if leg.kind == "mol1_xtal":
        return _mol1_xtal_verdict(report)
    if leg.kind == "rfd4_trunk":
        return _rfd4_trunk_verdict(report)
    if leg.kind == "rfd4_wh":
        return _rfd4_wh_verdict(report)
    if leg.kind == "rfd4_popvax":
        return _rfd4_popvax_verdict(report)
    if leg.kind == "bc2_grad":
        return _bc2_grad_verdict(report)
    if leg.kind == "diffdock_pose":
        return _diffdock_pose_verdict(report)
    if leg.kind == "cellgemma_parity":
        return _cellgemma_parity_verdict(report)
    if leg.kind == "bioemu2_parity":
        return _bioemu2_parity_verdict(report)
    if leg.kind == "pxdesign":
        return _pxdesign_featurizer_verdict(report)
    if leg.kind in ("rfd3", "af2ig"):
        return _featurizer_verdict(report)
    if leg.kind == "af2ig_trunk":
        return _af2ig_trunk_verdict(report)
    if leg.kind == "af2ig_trunk_device":
        return _af2ig_device_verdict(leg, report)
    if leg.kind == "esmfold2":
        # esmfold2_e2e_parity summary.json is a list of per-protein dicts (each with a
        # kabsch_rmsd block). The gate's recorded behavior is PASS-if-scored (the
        # committed esmfold2.json itself has proteins with within_noise_floor=False, so
        # strict all-within would contradict the doc's PASS); preserve that and report
        # the within-floor count for transparency.
        proteins = report if isinstance(report, list) else report.get("targets", report.get("proteins", []))
        if not proteins:
            return "NO-DATA", "no proteins in summary"
        n_within = sum(1 for p in proteins if p.get("kabsch_rmsd", {}).get("within_noise_floor"))
        # A cocrystal target is the one case where PASS-if-scored is the wrong rule: the
        # protein block dominates every metric above, so a fold that dropped the ligand
        # scores the same as one that placed it. Any target carrying a ligand has to show
        # the ligand present and touching the protein, or the leg is a GAP. Keyed on the
        # record, not on the leg id, so this covers the next ligand target for free.
        lig = _esmfold2_ligand_gap(proteins)
        if lig:
            return "GAP", lig
        conf = _esmfold2_confidence_gap(proteins, leg.max_plddt_delta, leg.max_plddt_delta_fast)
        if conf:
            return "GAP", conf
        return "PASS", f"{len(proteins)} proteins scored ({n_within} within floor)"
    return "UNKNOWN", "no extractor"


# ---------------------------------------------------------------------------
# Drift check vs committed numbers
# ---------------------------------------------------------------------------
def _is_passing(v: str | None) -> bool:
    """PASS and PASS-caveated are both passing verdicts — a leg that lands in either is
    release-acceptable. PASS-caveated means the gate metric passes but a documented
    bf16-backend floor GAPs a secondary metric (e.g. pocket-lDDT); it is not a drift
    of the gate metric. Used so the drift check treats PASS vs PASS-caveated as reproduces
    (a seed-variance pocket-lDDT flip between PASS and PASS-caveated is not a regression)."""
    return v in ("PASS", "PASS-caveated")


def _matches_committed(verdict: str, committed: str) -> bool:
    """Does the live verdict reproduce the committed record's verdict?

    - exact match (incl. a reproduced GAP, when the committed record is a known gap)
    - PASS/PASS-caveated are both passing -> a seed-flip between them reproduces
    - a live GAP reproduces a committed GAP-evidenced (a proven bf16-backend floor
      documented in docs/implementation-parity.md; the live GAP is the expected
      bf16 behavior, not a port regression)
    A live GAP vs a committed passing verdict is NOT a match (real regression)."""
    if verdict == committed:
        return True
    if _is_passing(verdict) and _is_passing(committed):
        return True
    if verdict == "GAP" and committed == "GAP-evidenced":
        return True
    return False


def _committed_verdict(leg: Leg) -> str | None:
    """Read the verdict recorded in the committed JSON for this leg (the doc's truth).

    Prefers an explicit top-level ``verdict`` string (some committed records assert a
    human verdict that the scorer cannot re-derive from metrics — e.g. ``GAP-evidenced``,
    a GAP proven a genuine bf16-backend floor and accepted in docs/implementation-parity.md).
    Falls back to re-deriving the verdict from the report's metrics via extract_verdict."""
    if not leg.committed_json:
        return None
    p = PARITY_DATA / leg.committed_json
    if not p.exists():
        return None
    try:
        report = json.loads(p.read_text())
    except Exception:
        return None
    explicit = report.get("verdict") if isinstance(report, dict) else None
    if isinstance(explicit, str) and explicit in (
            "PASS", "PASS-caveated", "GAP-evidenced", "GAP", "NO-DATA"):
        return explicit
    v, _ = extract_verdict(leg, report)
    return v


def finalize_leg(leg: Leg, verdict: str, detail: str, wall: float) -> tuple[dict, str, bool]:
    """The ONE verdict/drift/gate-effect code path (shared by the resumed and fresh branches;
    see VERDICT SEMANTICS in the module docstring). Returns (row, drift_annotation, gate_ok).

    Drift is only checked when the committed record carries a comparable verdict; a committed
    NO-DATA has nothing to compare against (a real regression is still caught by the live
    verdict). PASS/PASS-caveated are equivalent; a live GAP reproduces a committed GAP-evidenced
    (a proven bf16 floor); a live passing verdict vs a committed GAP is an improvement, not drift.
    """
    committed = _committed_verdict(leg)
    drift, ok = "", True
    comparable = (verdict not in ("ERROR", "NO-DATA", "BLOCKED-REF-REGEN-NEEDED"))
    if committed and committed != "NO-DATA" and comparable:
        if _matches_committed(verdict, committed):
            drift = " [reproduces committed]"
        elif _is_passing(verdict) and committed in ("GAP", "GAP-evidenced"):
            # GAP-evidenced counts here too: it records a GAP proven to be a bf16-backend
            # floor, so a live PASS means that residual shrank below the bound. Strictly
            # better than the committed record, never a regression.
            drift = f" [improves committed {committed} — not a drift]"
        else:
            drift = f" [DRIFT vs committed={committed} — investigate, not auto-overwritten]"
            ok = False
    # A live ERROR/FAIL/GAP/NO-DATA fails the gate unless the GAP reproduces a committed
    # GAP-evidenced. FAIL belongs here and was missing: without a committed verdict to drift
    # against -- which is every newly added leg -- a scorer returning FAIL left gate_ok True, so
    # the run printed GATE PASS and exited 0 with a red row in the table.
    if (verdict in ("ERROR", "FAIL", "GAP", "NO-DATA")
            and not (verdict == "GAP" and committed == "GAP-evidenced")):
        ok = False
    row = {"leg": leg.id, "verdict": verdict, "detail": detail, "wall": wall,
           "committed": committed, "report": leg.id + ".json"}
    return row, drift, ok


# ---------------------------------------------------------------------------
# Workdir provenance
# ---------------------------------------------------------------------------
# The resume cache is keyed on leg id alone (``<workdir>/<leg>.json``), so a second
# release gate pointed at the same workdir replays the FIRST release's verdicts and
# reports a full green tally in 0.0 minutes of wall clock. That happened on 2026-08-22:
# the v0.6.6 cut resumed all 32 legs from the v0.6.6-rc workdir, which predated the
# accurate-softmax default flip, and the only symptom was the wall-clock reading.
# So the workdir records the code it was built from and the gate refuses to resume
# across a change to it.
_FINGERPRINT_ROOTS = ("tt_bio", "scripts")


def code_fingerprint() -> str:
    """sha256 over every file under tt_bio/ and scripts/ — anything that can move a number."""
    h = hashlib.sha256()
    for root in _FINGERPRINT_ROOTS:
        base = REPO / root
        for f in sorted(base.rglob("*")):
            if not f.is_file() or "__pycache__" in f.parts:
                continue
            h.update(str(f.relative_to(REPO)).encode())
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def check_workdir_provenance(workdir: Path, resume: bool) -> None:
    """Bind a workdir to one tree. Refuse a resume whose cached verdicts scored other code."""
    stamp = workdir / "GATE_CODE.json"
    fp = code_fingerprint()
    if resume and stamp.exists():
        try:
            prev = json.loads(stamp.read_text()).get("code_fingerprint")
        except Exception:
            prev = None
        if prev and prev != fp:
            sys.exit(
                f"REFUSING TO RESUME: {workdir} holds verdicts scored against different code.\n"
                f"  cached  {prev}\n  current {fp}\n"
                f"Cached per-leg reports are keyed on leg id alone, so resuming here would "
                f"replay the other tree's results and report them as this one's.\n"
                f"Use --fresh, or a --workdir of your own (e.g. /tmp/full_parity_gate-<sha>).")
    stamp.write_text(json.dumps({"code_fingerprint": fp,
                                 "roots": list(_FINGERPRINT_ROOTS)}, indent=2))


def main() -> int:
    # Scorers, folds and predict CLIs we spawn arm their parent-death guard off this,
    # so none of them can outlive this driver still holding a card. Inherited through
    # every spawn path in this file (see tt_bio/device_lease.py:arm_orphan_guard).
    os.environ["TT_BIO_PARENT_PID"] = str(os.getpid())
    gate_guard.install_teardown()
    ap = argparse.ArgumentParser(description=__doc__,
                                  formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", default="pc:0",
                   help="comma list of host:card slots to fan device folds across "
                        "(e.g. pc:0,qb1:0,qb1:1,qb2:0). Default pc:0.")
    ap.add_argument("--leg", action="append", help="run only this leg id (repeatable). "
                   "Default: every non-opt-in leg.")
    ap.add_argument("--include-opt-in", action="store_true",
                   help="also run opt-in legs (MSA-server legs).")
    ap.add_argument("--seeds", default="",
                   help="override the seed list for fixture legs, comma-separated (e.g. 0,1). "
                   "A bare count like 5 means seed index 5, not five seeds; indices with no "
                   "seed dir in the leg's reference fixture are rejected. Default: the leg's "
                   "recorded seeds.")
    ap.add_argument("--workdir", default="/tmp/full_parity_gate",
                   help="workdir for device output + reports.")
    ap.add_argument("--out", default="", help="write the JSON report here too.")
    ap.add_argument("--check", action="store_true",
                   help="run the card-free preflight self-check (leg yaml/fixture/committed-JSON/"
                        "target-id wiring) and exit. No device work. Use before trusting the gate.")
    ap.add_argument("--verify-fixtures", action="store_true",
                   help="check ONLY that every structure leg's reference fixture carries the CIFs "
                        "its scorer reads, then exit 1 if any is incomplete. Card-free, worker-free, "
                        "stdlib-only. This is what fetch_parity_fixtures.sh runs after extracting, "
                        "so an asset that is missing a model's references fails loudly instead of "
                        "leaving that leg permanently BLOCKED.")
    ap.add_argument("--dry-run", action="store_true",
                   help="preflight + inventory + fingerprint check only; run no device folds.")
    ap.add_argument("--fresh", action="store_true",
                   help="force a clean re-fold: ignore completed folds/reports already in the "
                        "workdir. By DEFAULT the gate resumes (reuses completed folds + per-leg "
                        "reports) so a bounded turn always makes forward progress; use a fresh "
                        "--workdir per release commit, or pass --fresh, for a from-scratch run.")
    ap.add_argument("--fold-timeout", type=float, default=2400.0,
                   help="hard wall-clock timeout (s) per device fold / in-process harness. A fold "
                        "that never produces results.json within this window (e.g. a flaky MSA "
                        "server) is killed with a clear error instead of hanging the gate. Default "
                        "2400, raised to 7200 for any leg whose reference is computed in-process on "
                        "the host (no cached fixture). Legs can declare a higher floor "
                        "(Leg.min_fold_timeout — the boltz2 "
                        "affinity legs get 7200s for their contention-fragile fp32 host trunk); "
                        "the effective timeout is max(this, the leg floor).")
    ap.add_argument("--load-ceiling", type=float, default=gate_guard.DEFAULT_LOAD_CEILING,
                   help="refuse to start when the 1-min loadavg is above this multiple of nproc "
                        f"(default {gate_guard.DEFAULT_LOAD_CEILING}; 0 disables). Second line of "
                        "defence behind the card grant: N correctly-pinned workers can still "
                        "overcommit a box, and a gate measured on a loaded box is noise anyway.")
    ap.add_argument("--margin", type=float, default=None,
                   help="integration-parity envelope margin (device may drift up to "
                        "envelope*(1+margin) from the fp32 reference). Default: integration_envelope"
                        f".DEFAULT_MARGIN. Justified in ~/.coworker/state/tt-bio-integration-parity-gate.md §4.")
    ap.add_argument("--legacy-rdx", action="store_true",
                   help="score diffusion legs with the OLD R/D/X same-backend self-consistency "
                        "floor instead of the integration-parity envelope. Retired as the pass "
                        "criterion (it conflates bf16 arithmetic with diffusion-noise chaos); kept "
                        "only as an opt-in device self-consistency (D) DIAGNOSTIC.")
    ap.add_argument("--regen-refs", action="store_true",
                   help="(re)generate the fp32 + bf16 CPU shared-draw references for the selected "
                        "envelope legs (2 CPU folds/leg at seed 0, run SERIALLY per host-contention) "
                        "into <fixture>/ref_{fp32,bf16}/, then exit. The expensive cached step; only "
                        "rerun when model code/weights/settings change.")
    ap.add_argument("--init-fingerprints", action="store_true",
                   help="write/refresh docs/implementation-parity-data/ref-fixture-fingerprints.json "
                   "from the current fixtures and exit (run once after harvesting a fixture; "
                   "commit the resulting index so future runs detect reference drift).")
    args = ap.parse_args()

    if args.verify_fixtures:
        return _verify_fixtures()

    workdir = Path(args.workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    log_dir = workdir / "logs"
    log_dir.mkdir(exist_ok=True)

    # P300 mesh-graph descriptor (mirrors release_gate.py / tt_bio.main)
    try:
        from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
        if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
            mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
            if mgd:
                os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    except Exception:
        pass

    if args.init_fingerprints:
        idx = {}
        for leg in LEGS:
            if not leg.fixture:
                continue
            fp = fixture_fingerprint(leg.fixture)
            if fp:
                idx[leg.id] = fp
        FINGERPRINT_INDEX.write_text(json.dumps(idx, indent=2, sort_keys=True))
        print(f"wrote {FINGERPRINT_INDEX} with {len(idx)} fingerprints:")
        for k, v in sorted(idx.items()):
            print(f"  {k:<34} {v}")
        return 0

    workers = parse_workers(args.workers)
    fp_index = load_fingerprint_index()

    legs = LEGS
    if args.leg:
        wanted = set(args.leg)
        legs = [l for l in LEGS if l.id in wanted]
        missing = wanted - {l.id for l in legs}
        if missing:
            sys.exit(f"unknown leg id(s): {sorted(missing)}; known: {sorted(LEGS_BY_ID)}")
    elif not args.include_opt_in:
        legs = [l for l in LEGS if not l.opt_in]

    seeds_override = None
    if args.seeds:
        try:
            seeds_override = [int(s) for s in args.seeds.split(",") if s.strip() != ""]
        except ValueError:
            ap.error(f"--seeds takes a comma-separated list of integer seed indices, "
                     f"got {args.seeds!r}")
        unknown = []
        for leg in legs:
            if not _seeds_matched_against_fixture(leg, args.legacy_rdx):
                continue
            known = _fixture_known_seeds(leg.fixture)
            if not known:
                continue  # fixture absent — the BLOCKED-REF-REGEN path reports that instead
            extra = [s for s in seeds_override if s not in known]
            if extra:
                unknown.append(f"{leg.id}: seed(s) {extra} not in fixture {leg.fixture} "
                               f"(has seeds {known})")
        if unknown:
            ap.error("--seeds is a comma-separated LIST of seed indices (e.g. 0,1,2), not a "
                     "count — a bare 5 selects seed index 5. No selected leg's fixture "
                     "contains the requested seed(s):\n  " + "\n  ".join(unknown))

    resume = not args.fresh
    check_workdir_provenance(workdir, resume)

    if args.margin is None:
        sys.path.insert(0, str(REPO / "scripts"))
        from integration_envelope import DEFAULT_MARGIN
        args.margin = DEFAULT_MARGIN

    # (Re)generate CPU shared-draw references, then exit — the expensive cached step.
    if args.regen_refs:
        env_legs = [l for l in legs if _is_envelope_leg(l) and l.fixture and not l.legacy_rdx]
        if not env_legs:
            print("--regen-refs: no envelope (structure/affinity) legs selected.")
            return 1
        if args.dry_run:
            # --dry-run used to be ignored here, so the one flag you reach for when you are
            # unsure was the one that folded and overwrote the fixture tree anyway.
            print(f"--regen-refs --dry-run: would regenerate fp32+bf16 CPU references for "
                  f"{len(env_legs)} leg(s), ~2 CPU folds each:")
            for l in env_legs:
                print(f"  {l.id:<34} {l.fixture}")
            print("Re-run without --dry-run to actually generate them.")
            return 0
        print(f"--regen-refs: generating fp32+bf16 CPU references for {len(env_legs)} leg(s) "
              f"(serial; ~2 CPU folds/leg). margin default {args.margin}.")
        return regen_envelope_refs(env_legs, workdir, log_dir, args.fold_timeout, resume)

    # Card-free preflight self-check — abort in seconds on a misconfigured leg instead of a
    # wasted device turn (postmortem #2/#3). Always runs; --check runs it and exits.
    problems = preflight_check(legs)
    # The card grant: what this process may open, not what it asked for. A fleet worker holds
    # one card while a sibling holds another on the same box, so a pool wider than the grant is
    # a host-level overcommit, not a wider measurement. Unset grant = granted the box.
    grant = gate_guard.card_grant()
    problems += gate_guard.worker_pool_problems(
        [w.card for w in workers if w.is_local], grant, local_host())
    problems += remote_worker_problems(workers)
    # The interpreter this gate is running on, checked against the dependency set the package
    # itself declares. A host whose env predates a dependency addition reports the legs that
    # reach the missing import as FAIL, which is indistinguishable from a regression.
    problems += gate_guard.declared_dependency_problems(REPO / "pyproject.toml")
    if problems:
        print("PREFLIGHT — leg wiring problems detected:")
        for p in problems:
            print(f"  - {p}")
        if not args.check:
            print("Refusing to run the gate with misconfigured legs; fix the above (or scope with --leg).")
        return 1
    # Only legs the scorer actually reads seed dirs for. An envelope leg scores against
    # ref_fp32/ref_bf16 and never opens seed<N>/, so listing it here named a leg that scores
    # fine as blocked and made the preflight count disagree with the run's own ledger.
    blocked = [(l.id, _incomplete_fixture_seeds(l, list(l.seeds))) for l in legs
               if _seeds_matched_against_fixture(l, args.legacy_rdx)]
    blocked = [(i, b) for i, b in blocked if b]
    if blocked:
        print("PREFLIGHT — fixtures present but INCOMPLETE (reference CIFs missing; each such "
              "leg reports BLOCKED-REF-REGEN-NEEDED and does NOT fail the gate):")
        for i, b in blocked:
            print(f"  - {i}: {', '.join(b)} missing structures/*.cif")
        print(f"  {_FIXTURE_FETCH_HINT}")
    if args.check:
        print(f"PREFLIGHT OK — {len(legs)} legs well-formed "
              f"(yaml / fixture+fingerprint / committed-JSON / target-id / MSA wiring)"
              f"{f'; {len(blocked)} fixture(s) incomplete → BLOCKED-REGEN' if blocked else ''}.")
        return 0

    # Host load, checked once, right before the first device fold and after every card-free
    # exit above: even a correctly pinned gate fans subprocesses out, and N workers each inside
    # their own lease can still take a box down (qb1, 2026-08-21, loadavg 30-62 under six jobs).
    if not args.dry_run:
        overloaded = gate_guard.load_ceiling_problem(args.load_ceiling)
        if overloaded:
            print(f"PREFLIGHT — refusing to run the gate. {overloaded}")
            return 1

    print(f"\n{'#'*78}\n# FULL PARITY GATE — {len(legs)} legs, "
          f"workers {[f'{w.host}:{w.card}' for w in workers]}, "
          f"granted {gate_guard.grant_label(grant)}\n{'#'*78}")
    print(f"{'leg':<34}{'kind':<11}{'ref':<14}{'verdict':<18}{'wall':>8}  detail")
    print("-" * 110)

    rows = []
    all_pass = True
    t_start = time.monotonic()
    for leg in legs:
        # A leg needing more cards than the grant is SKIPPED, named, and counted. It must never
        # quietly open the box instead, and it must never read as coverage: the summary says how
        # many legs were dropped so a narrowed gate cannot be mistaken for a green one.
        grant_skip = gate_guard.leg_grant_skip(leg.cards, grant)
        if grant_skip:
            rows.append({"leg": leg.id, "verdict": "SKIPPED-CARD-GRANT",
                         "detail": grant_skip, "wall": 0})
            print(f"{leg.id:<34}{leg.kind:<11}{'-':<14}{'SKIPPED-GRANT':<18}{0:>7.0f}s  "
                  f"{grant_skip}")
            continue

        seeds = seeds_override if seeds_override is not None else list(leg.seeds)
        leg_timeout = leg_fold_timeout(leg, args.fold_timeout)
        # fingerprint check for fixture legs
        ref_status = "in-process"
        if leg.fixture:
            fp = fixture_fingerprint(leg.fixture)
            recorded = fp_index.get(leg.id)
            if fp is None:
                rows.append({"leg": leg.id, "verdict": "BLOCKED-REF-REGEN-NEEDED",
                             "detail": f"fixture {leg.fixture} missing — regenerate reference",
                             "wall": 0})
                print(f"{leg.id:<34}{leg.kind:<11}{'MISSING':<14}"
                      f"{'BLOCKED-REGEN':<18}{0:>7.0f}s  fixture missing")
                continue
            if recorded is None:
                ref_status = "no-index"
            elif recorded == fp:
                ref_status = "cached"
            else:
                rows.append({"leg": leg.id, "verdict": "BLOCKED-REF-REGEN-NEEDED",
                             "detail": f"fingerprint changed: recorded {recorded} != fixture {fp}",
                             "wall": 0})
                print(f"{leg.id:<34}{leg.kind:<11}{ref_status[:13]:<14}"
                      f"{'BLOCKED-REGEN':<18}{0:>7.0f}s  fingerprint drift")
                continue

            # Reference must be COMPLETE to score. For an envelope leg that means BOTH CPU
            # shared-draw references (ref_fp32 + ref_bf16) are present; for a legacy R/D/X
            # structure leg it means the seed-dir CIFs were force-added past the .gitignore
            # `ref-fixtures/**/*.cif` rule. Either way an absent reference is the same class as a
            # fingerprint drift: BLOCKED-REF-REGEN-NEEDED (regenerate the reference with
            # --regen-refs), NOT a hard gate failure and NOT a silent per-leg ERROR mid-run.
            if _is_envelope_leg(leg) and not args.legacy_rdx and not leg.legacy_rdx:
                fp32_dir, bf16_dir = envelope_ref_dirs(leg)
                missing = [d for d, p in (("ref_fp32", fp32_dir), ("ref_bf16", bf16_dir)) if p is None]
                if missing:
                    rows.append({"leg": leg.id, "verdict": "BLOCKED-REF-REGEN-NEEDED",
                                 "detail": f"envelope reference incomplete: {', '.join(missing)} "
                                           f"missing under {leg.fixture} — run --regen-refs", "wall": 0})
                    print(f"{leg.id:<34}{leg.kind:<11}{ref_status[:13]:<14}"
                          f"{'BLOCKED-REGEN':<18}{0:>7.0f}s  envelope ref missing ({', '.join(missing)})")
                    continue
            else:
                incomplete = _incomplete_fixture_seeds(leg, seeds)
                if incomplete:
                    rows.append({"leg": leg.id, "verdict": "BLOCKED-REF-REGEN-NEEDED",
                                 "detail": f"fixture incomplete: {', '.join(incomplete)} missing "
                                           f"structures/{leg.target_id}.cif ({_FIXTURE_FETCH_HINT})",
                                 "wall": 0})
                    print(f"{leg.id:<34}{leg.kind:<11}{ref_status[:13]:<14}"
                          f"{'BLOCKED-REGEN':<18}{0:>7.0f}s  fixture incomplete (missing structures/ cif)")
                    continue

        if args.dry_run:
            rows.append({"leg": leg.id, "verdict": "DRY-RUN", "detail": ref_status, "wall": 0})
            print(f"{leg.id:<34}{leg.kind:<11}{ref_status[:13]:<14}{'(dry-run)':<18}{0:>7.0f}s  -")
            continue

        # ---- obtain (report, verdict, detail, wall): resume-cache first, else run fresh ----
        cached_report_path = workdir / f"{leg.id}.json"
        report = verdict = detail = None
        wall = 0.0
        if resume and cached_report_path.exists():
            try:
                cached = json.loads(cached_report_path.read_text())
                cverdict, _ = extract_verdict(leg, cached)
                if cverdict not in ("ERROR", "NO-DATA", None):
                    report, verdict, detail = cached, cverdict, f"(resumed from {leg.id}.json)"
                    ref_status = "resumed"
            except Exception:
                pass  # fall through to a fresh run
        if verdict is None:
            t_run = time.monotonic()
            if _is_envelope_leg(leg) and not args.legacy_rdx and not leg.legacy_rdx:
                # Envelope leg: ONE device fold at ENVELOPE_SEED (must match the seed the CPU
                # references were generated at — shared draws), scored device_bf16 vs the two CPU
                # references. The refs' presence was already verified above.
                fp32_dir, bf16_dir = envelope_ref_dirs(leg)
                folds = run_folds_fanout(leg, [ENVELOPE_SEED], workdir, workers, log_dir,
                                         resume=resume, fold_timeout=leg_timeout,
                                         extra_env=_shared_draw_env())
                dev = folds.get(ENVELOPE_SEED)
                if not isinstance(dev, Path):
                    err = dev.get("error") if isinstance(dev, dict) else "no output dir"
                    verdict, detail = "ERROR", f"device fold: {err}"
                else:
                    report = score_envelope(leg, str(dev), fp32_dir, bf16_dir,
                                            cached_report_path, args.margin)
                    verdict, detail = extract_verdict(leg, report)
            elif leg.kind in ("structure", "affinity"):
                # Hermetic templates: a fixture that commits template_structures/ is
                # folded against those CIFs (OF3_TEMPLATE_STRUCTURES override), not the
                # shared cache / RCSB network prefetch.
                fold_env = {}
                _tsdir = _fixture_dir(leg.fixture) / "template_structures" if leg.fixture else None
                if _tsdir is not None and _tsdir.is_dir():
                    fold_env["OF3_TEMPLATE_STRUCTURES"] = str(_tsdir)
                if leg.model == "openfold3" and not os.environ.get("OF3_CKPT"):
                    ckpt = _of3_ckpt_default()
                    if ckpt:
                        fold_env["OF3_CKPT"] = str(ckpt)
                folds = run_folds_fanout(leg, seeds, workdir, workers, log_dir,
                                         resume=resume, fold_timeout=leg_timeout,
                                         extra_env=fold_env)
                dev_dirs, fold_errs = [], []
                for s in seeds:
                    v = folds.get(s)
                    if isinstance(v, dict) and "error" in v:
                        fold_errs.append(f"seed{s}: {v['error']}")
                    elif isinstance(v, Path):
                        dev_dirs.append(str(v))
                    else:
                        fold_errs.append(f"seed{s}: no output dir")
                if fold_errs or not dev_dirs:
                    verdict, detail = "ERROR", "; ".join(fold_errs) or "no device folds completed"
                else:
                    log_path = log_dir / f"{leg.id}_score.log"
                    report = (score_structure if leg.kind == "structure" else score_affinity)(
                        leg, dev_dirs, cached_report_path, log_path)
                    verdict, detail = extract_verdict(leg, report)
            else:
                log_path = log_dir / f"{leg.id}.log"
                # Pin to a LOCAL granted card: an in-process leg runs here, so pinning it to a
                # remote worker's card id (what workers[0] can be) named a card on the wrong box.
                report = run_inprocess(leg, cached_report_path, log_path, dict(os.environ),
                                       fold_timeout=leg_timeout,
                                       pin_card=gate_guard.pin_target(
                                           [w.card for w in workers if w.is_local], grant,
                                           fallback=workers[0].card if workers else None))
                verdict, detail = extract_verdict(leg, report)
            wall = time.monotonic() - t_run

        # ---- single verdict/drift/gate-effect path ----
        row, drift, ok = finalize_leg(leg, verdict, detail, wall)
        all_pass &= ok
        rows.append(row)
        print(f"{leg.id:<34}{leg.kind:<11}{ref_status[:13]:<14}{verdict:<18}{wall:>7.0f}s  "
              f"{detail[:60]}{drift}")

    total_wall = time.monotonic() - t_start
    # tally
    from collections import Counter
    tally = Counter(r["verdict"] for r in rows)
    # Only a leg that reached its scorer is evidence; a BLOCKED-REF-REGEN-NEEDED row scored
    # nothing. If every leg is blocked the run verified zero legs, so it must not print GATE
    # PASS — the classic cause is --seeds given a bare count, matching no fixture seed.
    n_scored = sum(n for v, n in tally.items()
                   if v not in ("BLOCKED-REF-REGEN-NEEDED", "SKIPPED-CARD-GRANT"))
    inconclusive = n_scored == 0
    skipped = [r for r in rows if r["verdict"] == "SKIPPED-CARD-GRANT"]
    # A leg whose card another job held measured nothing about the tree. Its summary row only says
    # "predict exited 75" or "scorer returned no report", so name the contention here, where
    # gate_fanout reads it and runs the leg again (11-12: three BH legs of 2cca84e6a lost qb2:1 to
    # a fleet row's device lease and were recorded as the gate's failures).
    for r in rows:
        if r["verdict"] == "ERROR":
            hit = next((ln for f in sorted(log_dir.glob(f"{r['leg']}*.log"))
                        for ln in f.read_text(errors="replace").splitlines()
                        if "Refusing to open it concurrently" in ln), None)
            if hit:
                print(f"# {r['leg']}: device contention, nothing ran: {hit.strip()[:200]}")
    print("\n" + "#" * 78)
    print(f"# Tally: {dict(tally)}    total wall {total_wall/60:.1f} min")
    if skipped:
        # Loud, on its own line, above the verdict: a gate that ran fewer legs than the release
        # story claims is not the same gate, and a release must not read this as full coverage.
        print(f"# COVERAGE REDUCED — {len(skipped)}/{len(rows)} leg(s) skipped for the card grant "
              f"({gate_guard.grant_label(grant)}). NOT a full-coverage run:")
        for r in skipped:
            print(f"#   {r['leg']}: {r['detail']}")
    if inconclusive:
        why = ("skipped for the card grant" if len(skipped) == len(rows)
               else "blocked on reference regen" if not skipped
               else "blocked on reference regen or skipped for the card grant")
        print(f"# GATE INCONCLUSIVE — {len(rows)}/{len(rows)} legs {why}, nothing scored")
    else:
        pass_line = "GATE PASS — every fast-path leg reproduces within its floor"
        if skipped:
            pass_line += f" (of the {n_scored} it ran; {len(skipped)} skipped, see above)"
        print("# " + (pass_line if all_pass else
                       "GATE FAIL — a leg ERRORED, GAPped, or DRIFTed vs committed (see above)"))
    print("#" * 78)

    report = {"legs": rows, "tally": dict(tally), "scored": n_scored,
              "total_wall_s": total_wall,
              "card_grant": None if grant is None else sorted(grant),
              "skipped_for_card_grant": [r["leg"] for r in skipped],
              "workers": [f"{w.host}:{w.card}" for w in workers],
              # The driver and card firmware this run was measured under. A committed floor
              # that does not carry them cannot be re-measured: the af2ig device floor was
              # recorded on qb1 cards [3, 0] under card firmware 19.8.1.0, the same two cards
              # under 19.15.0.0 report a Tensix grid of 11x10 instead of 13x10, and the leg
              # then read as an accuracy FAIL of the port rather than as a floor measured on
              # another stack (state doc 60.3, 60.4). Device-free, so it costs nothing.
              "stack": perf_regression.detect_stack()}
    (workdir / "report.json").write_text(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    return 0 if (all_pass and not inconclusive) else 1


if __name__ == "__main__":
    sys.exit(main())
