#!/usr/bin/env python3
"""Standing accuracy release gate — the on-hardware accuracy leg of RELEASING.md.

For every shipped fold architecture (Boltz-2, ESMFold2, ESMFold2-fast,
Protenix-v2, OpenFold3, OpenDDE, RF3) this
folds one easy, foldable target end-to-end on the real device with production
sampling and then applies three independent gates to the result:

  1. PARSE    — the written mmCIF must load under a strict ``Bio.PDB.MMCIFParser``.
                Biopython is stricter about required ``_atom_site`` columns than the
                geometry parser below, so it is the right tool to catch writer/format
                regressions (e.g. the missing-occupancy bug fixed in 17aeab9e).
  2. RMSD/TM  — the confidence-selected structure (best-of-N, exactly what a user
                receives) must land within a per-model ground-truth CA-RMSD / TM-score
                floor of the experimental structure. Reuses the Kabsch + TM + best-of-N
                harness in ``tests/test_structure.py`` (do not re-derive it here).
  3. GEOMETRY — every delivered sample must be chemically sane: backbone steps in the
                measured band, no gap over the break distance, heavy-atom clashes inside
                a predict-calibrated budget. RMSD/TM is a global fit and reads none of
                that, so a fold can clear a gross-failure floor with a broken chain —
                which is exactly what OpenDDE shipped for nine days behind a green gate
                (see PREDICT_MAX_CLASH_FRAC). Reuses the same
                ``perf/wh-correctness/check_structure.py`` bands and clash search the
                RFD3 design leg below already scores its CIFs with.

Self-consistency (seed-vs-reference RMSD) is NOT sufficient — it passes even when the
fold is wrong. A tag must clear a real
ground-truth floor for every model.

Each model folds here the way it is actually used: the MSA-dependent models
(``tt_bio.main.MSA_DEFAULT_MODELS``) get an MSA, esmfold2 and esmfold2-fast fold
single-sequence — see ``_msa_args``.

BoltzGen is a *design* model, not a fold model — there is no ground truth to fold
against, so it is gated separately from the four above. Its correctness bar is
designability (self-consistency RMSD, scRMSD): refold each design's sequence in
isolation with Boltz-2 and check the shape reproduces. This is the exact
``scripts/boltzgen_designability.py`` method already validated on this hardware
(docs/boltzgen-designability.md; also confirmed at n=8) — reused here, not re-derived. At n=4 (production 500-step sampling) a full
design+refold+analysis run measured ~4.5 min on Blackhole, comparable to a fold
model's leg, so it runs by default alongside the other four rather than standalone
(supersedes docs/boltzgen-designability.md's earlier "keep it out of the fast gate"
call, which assumed a much slower per-design cost).

RFD3 is a design model too, but designability does not transfer to it. Upstream
RFdiffusion3 evaluates with ProteinMPNN/LigandMPNN sequences plus AF3 rather than
its own sequence head, tt-bio ships no MPNN, and docs/rfd3-design.md already tells
users the built-in sequence is a starting point to redesign — so refolding it would
score the model working as intended against a floor no failure could exceed. Its leg
scores the delivered structure instead: strict parse, backbone geometry as a clean
rate over four designs (a design is clean when no CA-CA step exceeds the break
distance and the rest sit in the measured band), heavy-atom clashes, a real sequence
at the designed positions (zero UNK plus a minimum distinct-amino-acid count), and
byte-identical coordinates from a repeated seed in a fresh process. Geometry is a rate
and not an every-design bar because RFdiffusion-family models produce an occasional
broken backbone by design, the same call BOLTZGEN_MIN_PASS_RATE already makes. Every
geometry and sequence number is computed over the DESIGNED residues only, recovered by re-featurizing the spec on the host: RFD3
merges a binder's designed residues into the target's own chain, so a chain-level
number averages 70 generated residues against 50 copied ones and passes by dilution.
This is the leg RFD3's two escaped defects would have tripped (a sequence head
computed and then dropped, and tile sparsity behind a wrong-variable gate) — neither
the bit-exact featurizer leg in ``scripts/full_parity_gate.py`` nor the perf leg can
see the far end of the pipeline. Geometry reuses
``perf/wh-correctness/check_structure.py``'s measured bands and clash search.

ESMC is an *embedding* model, not a fold model — it has no structure to score
against ground truth, so the RMSD/TM mechanism above does not apply. Its
correctness bar is embedding-space agreement with the reference esm ESMC: the
shipped embed path (``tt_bio.esmc.load_esmc`` + ``embed_sequences``) must match
the reference's per-residue embeddings at PCC >= 0.99 on a real protein. This is
the gate that the fused-RoPE numerics change (``esmc._rope`` →
``ttnn.experimental.rotary_embedding``) was held on — the bucketed embed path
always takes the fused kernel (``BUCKET=64`` pads L tile-aligned), so this leg
exercises it directly. Reuses ``scripts/esmc_embed_parity.py``'s
``run_esmc_parity`` (and the ``tests/esmc_reference.py`` golden) — not re-derived
here. 300m/600m (the embed workhorses) run by default; esmc-6b is opt-in
(``--model esmc-6b``) since its ~13 GB load dominates wall-clock and is too slow
for the fast gate. It is *not* opt-in for accuracy reasons: the 6b leg has been
run on-device against the esm-repo fp32 reference (same golden as 300m/600m, at
the 6b config) on the four benchmark proteins and passes at the same bar
(per-residue embedding PCC 0.99904–0.99969, device self-consistency 1.00000 —
see docs/implementation-parity.md's ESMC-6b row). The 6b port is the same code path
as 300m/600m (same Block/Embedding modules, same fused RoPE, head_dim 64), so
300m/600m's default-gate parity is a cheap proxy; the opt-in 6b leg is the
standing on-device confirmation. ``run_esmc_parity`` delegates to
``scripts/esmc6b_embed_parity.py`` for 6b (sharded TE safetensors, no sequence
head — the single-.pth / logits path does not apply).

OpenDDE-abag is an antibody-antigen *docking* leg, not a single-chain fold — the
opendde-abag checkpoint co-folds a Fab + antigen complex, so the correctness bar is
docking accuracy (global DockQ of the confidence-selected complex vs the experimental
complex), NOT the CA-RMSD/TM floor the MODELS dict applies to 7ROA. It therefore runs
as its own leg (same shape as the BoltzGen designability leg), reusing the 1AHW fixture
committed by the prior parity cross-check (``examples/1ahw_abag.yaml`` +
``examples/ground_truth_structures/1ahw.cif`` — public PDB 1ahw, ASU chains A/B/C) and
the reference DockQ tool (``scripts/opendde_dockq.py``, DockQ==2.1.3, the Wallner-lab
implementation that defines the metric) — neither re-derived here. DockQ is an
eval-time requirement, not a project runtime dep, so the gate scores this leg by
shelling out to ``OPENDDE_DOCKQ_PYTHON`` (defaults to the gate's own python; set it to
a venv that has DockQ installed if the gate venv does not).

RF3 is gated twice, and the second leg is not redundant. Its MODELS row folds 7ROA at
117 aa, which is where every fold model here is scored; the ``rf3-1024aa`` leg folds the
997 aa 7EIP anchor and gates the device fold's CA-RMSD to the deposited structure. The
defects that hide at length are size-specific by construction -- a token axis that stops
bucketing to 32, an L1 gate fitted at 512 aa going dark above 640, a fused-SDPA chunk that
declines off-lattice -- and none of them touch 117 aa. The size-ladder arm below already
watches perf across four rungs; this is the accuracy half of the same idea at one rung. It
gates the crystal rather than X (device vs reference) because X moves when the reference
cache is regenerated on another backend, and a release that fails for that reason fails for
the wrong one. Reuses ``scripts/rf3_port/accuracy_cell.py`` and the reference cache
committed beside it, so the leg computes no reference and needs no GPU -- one device
rollout, ~4 min.

Capacity is a separate leg because the legs above cannot see it. They compare NUMBERS, so
a change that grows the device-memory footprint either still fits (identical numbers, PASS)
or dies with an allocation error — nothing in a parity fixture reports "this now needs 10 GB
more". That is how multiplicity batching shipped verified on small inputs and then ran out of
memory on real antibody-antigen targets. The capacity leg folds the LARGEST supported target
(``examples/abag_pilot_expansion/9j4c_abag.yaml``, 1095 tokens) at the largest sample count
the campaigns use, measures the peak device DRAM via ``TT_BIO_DRAM_PEAK``, and checks it
against a budget — plus the per-sample output contract, since a fold that quietly writes
fewer structures than it was asked for is the other face of the same failure. Six sampling
steps and single-sequence on purpose; see the constants for why.

Size-ladder is the size-generality arm. STANDING RULE: a perf lever may not land
default-ON on the strength of ONE sequence length, and any threshold constant in
``tt_bio/tenstorrent.py`` carries a validity range stated where it is defined.
Between 2026-08-13 and 2026-08-19 every perf decision on main was screened at
512 aa only, and the 512-tuned L1 gates went silently dark above 640 aa — no
error, no log line, the fold just got slower (N^2.0 -> N^3.6 over 512->768). A
one-off sweep does not survive contact with merges, so the check is a standing
arm: fold each model at 256/512/640/768 aa through ``scripts/lever_census.py``
and fail when the fired/dark lever set or the log-log runtime exponent between
rungs drifts from the checked-in baseline (``docs/size_ladder_baseline.json``).
640 is the off-lattice rung: the other three all have a padded length the SDPA
chunk size divides, so a ladder of 256-multiples cannot see the class of defect
where the fused kernel declines at 448/576/640/704/832/896/960 only.
It is a change detector, not a purity check: legitimately dark levers carry a
one-line exemption reason in the baseline, and re-recording
(``--size-ladder-record``) is an explicit human action that runs every rung, so
flipping a default forces measuring four sizes. Baselines are per card type,
same discipline as ``docs/perf_baselines.json`` — a resource figure calibrated
on one board type and shipped everywhere is this same rule on the other axis,
so state a constant's board validity where you state its size validity. See
docs/size-generality.md.

    # gate everything (five fold models + BoltzGen designability + ESMC embed parity
    # + OpenDDE-abag docking + rf3 at 997 aa + capacity + size-ladder) on card 1
    TT_VISIBLE_DEVICES=1 PYTHONPATH=<worktree> ESM_ROOT=/path/to/esm \
        OPENDDE_DOCKQ_PYTHON=/path/to/dockq_venv/bin/python \
        python scripts/release_gate.py
    # one leg
    python scripts/release_gate.py --model protenix-v2
    python scripts/release_gate.py --model boltzgen
    python scripts/release_gate.py --model esmc-300m
    python scripts/release_gate.py --model opendde-abag
    python scripts/release_gate.py --model rf3-1024aa
    python scripts/release_gate.py --model opendde-v2-dsdna
    python scripts/release_gate.py --model capacity
    python scripts/release_gate.py --model size-ladder
    # re-record the size-ladder baseline after an intentional size-affecting change
    python scripts/release_gate.py --model size-ladder --size-ladder-record

Exit code 0 iff every requested model PASSES its gate; 1 otherwise. Runs on the
device serially (one card context per run); no CPU shortcut for the fold/design.

The l1-budget leg is the only one that gates a PART, not a number. Every L1-edge budget
in ``tt_bio/tenstorrent.py`` was fitted on a 130-core p150a, and ``_apply_grid_thresholds``
returns early on any grid of 110 cores or more, so a 110-core Blackhole (p300/p300c) runs
budgets fitted for 130 cores and the trimul in-projection's circular buffers stop fitting
beside the pair tensors (issue #11, Taylor Singletary). The legs above cannot see that: they
compare numbers, and a part that dies at program creation produces no numbers. This leg runs
the budget arithmetic for every part class we have measured resource figures for, and folds
the input that died on his p300c across this part's grid ladder. THE RULE it enforces:
a part-specific resource figure entering ``tenstorrent.py`` gets a row in ``L1_BUDGET_PARTS``
in the same commit. Per-core L1 was the first such figure; total DRAM is the second, and it
carries the host-concat byte budget.

This is the *accuracy* leg of the release gate. The *UX* leg lives in
``scripts/ux_regression.py`` (live-progress phases, output parsing, CLI shape) —
see RELEASING.md. The two are independent; both must exit 0 before a tag.
"""

import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
import re
import shutil
import socket
import statistics
import subprocess
import sys
import time
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))
import gate_guard  # noqa: E402  (host-load guard, shared with full_parity_gate.py)
import card_recovery  # noqa: E402  (hand a wedged card back before the next open)
import gate_journal  # noqa: E402  (per-arm verdict journal, so a killed run keeps its arms)
# Resolved like every other tt_bio import in this file: through the installed dist, NOT by
# prepending REPO_ROOT. A gate that silently switched to scoring the checkout instead of the
# package it was pointed at would be measuring something else (parity-gate-scores-installed-
# package-not-checkout), and that is not this commit's business to change.
from tt_bio import esmfold2_ids  # noqa: E402
from tt_bio.device_lease import CONTENDED_EXIT_CODE  # noqa: E402

# The default foldable gate target: examples/prot.yaml == PDB 7ROA, a 117-residue
# monomer that Boltz-2 folds to 1.55 A — proof the target is easy, so a large RMSD
# is a real model/port problem, not a hard target.
DATA = REPO_ROOT / "examples" / "prot.yaml"
GROUND_TRUTH = REPO_ROOT / "examples" / "ground_truth_structures" / "prot.cif"
NAME = DATA.stem  # "prot" -> results land in <model>_results_prot/

# Production sampling. n_step=10 undersamples and can fail a correct model; 200 steps / 5
# samples is the floor for a real accuracy read.
SAMPLING_STEPS = 200
DIFFUSION_SAMPLES = 5
SEED = 0
# One model does not fold at the shared step count, and it is not a preference: 200 is not a
# configuration RF3 ships for inference. Its inference engine sets num_steps: 50
# (tt_bio.main._resolve_sampling_steps cites the upstream config and the checkpoint's
# training-side 200 that the engine overrides), and every RF3 parity and perf number in this
# repo was produced at 50. Folding the gate at 200 would gate a config no user reaches by
# default, the same reason _msa_args folds esmfold2 single-sequence.
SAMPLING_STEPS_BY_MODEL = {"rf3": 50}
# When set (via --fast), fold with tt-bio --fast so the gate exercises the
# block-fp8 trunk path (bf8 weights + bf8 matmul output) that ships under --fast.
# Defaults off: the standing floors below were calibrated for full precision.
FAST = False
# When set (via --host-threads), every fold's host thread pools are capped to this many threads
# (tt_bio.runtime.host_thread_cap_env, the share `serve` hands each worker). None leaves each
# fold its default of every core, which is right for one fold on an idle box and wrong on a
# Galaxy running one fold per chip: whglx sat at 11x nproc with 200-320 threads per fold. A
# fold's host-side work scales with the cap, so it is part of a timing's identity.
HOST_THREADS = None
# When set (via --diffusion_trace), fold boltz2 with the per-step DiT trace
# replay on (lossless; reserves a trace region). boltz2 only — other fold
# models do not wire diffusion_trace through. Defaults off.
DIFFUSION_TRACE = False

# Per-model ground-truth floors on 7ROA, of the confidence-selected structure.
# Anchored to measured on-hardware baselines with margin for TT diffusion's
# seed-to-seed stochasticity — deliberately generous
# floors that catch a regression or a gross fold failure, NOT tight targets. Tighten as
# a model's baseline distribution is nailed down; never set below what a correct fold hits.
#   measured best-conf: Boltz-2 1.55 A / TM 0.93 | Protenix-v2 3.87 / 0.71
# ESMFold2's floor is anchored to its DEFAULT single-sequence fold, measured 2026-07-26 on
# Blackhole: 5.80 A / TM 0.508 (esmfold2-fast, same target, same run: 1.73 A / TM 0.909). The old
# 4.0/0.65 came from an MSA-on fold, which is not what a user gets by default — see _msa_args. That
# ESMFold2 needs the MSA on 7ROA while its lighter checkpoint does not is a model-quality property,
# not a port defect: the single-sequence path is parity-verified against the torch reference at
# 0.14-0.75 A on trp-cage/GB1/ubiquitin/lysozyme (docs/implementation-parity.md). The cost is a
# loose floor for this one model here; tight ESMFold2 numerics live in full_parity_gate.py's
# esmfold2 leg. To tighten it, move esmfold2's gate target to one of those four (needs a per-model
# target in this gate, which currently folds one shared DATA for all five).
MODELS = {
    "boltz2":        {"max_rmsd": 3.0, "min_tm": 0.75},
    "esmfold2":      {"max_rmsd": 8.0, "min_tm": 0.40},
    "esmfold2-fast": {"max_rmsd": 4.5, "min_tm": 0.60},
    "protenix-v2":   {"max_rmsd": 6.0, "min_tm": 0.50},
    # esmfold2.1 / esmfold2.1-fast are appended below from the id they derive from, so the two
    # floors cannot drift apart: a 2.1 checkpoint folds 7ROA through the same trunk on the same
    # weights, and only its confidence head was retrained, which this arm does not read.
    # protenix-v1, upstream's own Protenix v0.5.0 base checkpoint, shipped as
    # `predict --model protenix-v1`. Same tt_bio/protenix.py class as protenix-v2 at half
    # the pair width (c_z 128) and 4 trunk recycles instead of 10, so it can fold
    # differently and needs its own floor rather than protenix-v2's.
    # Measured on this gate 2026-08-27 on pc card 0 (p150a, MSA on, 200 steps / 5 samples):
    # RMSD 2.607 A / TM 0.781 best-confidence, 83 s. The five samples spread 1.627-2.607 A /
    # 0.781-0.921 and the best-confidence sample is the WORST of the five, with the oracle
    # best at 1.627 A / 0.921 -- the same confidence-head under-ranking that
    # docs/implementation-parity-data/protenix-v2.json already records for this checkpoint
    # family on both the device and the reference side. So this floor covers sample spread,
    # not a run-to-run wobble. Floor = ~2x measured, same discipline as boltz2 (1.55 -> 3.0),
    # protenix-v2 (3.87 -> 6.0) and openfold3 (1.775 -> 3.5).
    "protenix-v1":   {"max_rmsd": 5.0, "min_tm": 0.60},
    # Mol-1, shipped as `predict --model mol1`: a Protenix-v2 variant (PairMixer trunk at pair widths 448 and
    # 320, 20 recycles) through the same tt_bio/protenix.py class. Its port grade folded 1UBQ at 0.68-1.06 A CA-RMSD
    # on Blackhole and Wormhole (state/mol1). Until this gate has measured it on 7ROA it carries protenix-v2's floor,
    # the family's loosest, which a correct fold clears.
    "mol1":          {"max_rmsd": 6.0, "min_tm": 0.50},
    "opendde":       {"max_rmsd": 6.0, "min_tm": 0.50},
    # OpenFold3 (polymer-only port; protenix-v2 is the 1:1 architectural analogue).
    # Measured on this gate 2026-08-07 (qb2 p150a, MSA on): RMSD 1.775 A / TM 0.890.
    # Floor = ~2x measured, same discipline as boltz2 (1.55 -> 3.0) and protenix-v2
    # (3.87 -> 6.0): catches a gross failure, not run-to-run MSA-draw noise.
    "openfold3":     {"max_rmsd": 3.5, "min_tm": 0.70},
    # RoseTTAFold3, shipped as `predict --model rf3` since v0.6.6. Measured on this gate
    # 2026-08-23 on tt-quietbox card 0 (p150a, 13x10 grid, MSA on, rf3's own 50 sampling
    # steps): RMSD 1.238 A / TM 0.958, the closest to the experimental structure of the seven
    # models here, in 216 s. Two separate processes at seed 0 agreed on all five samples to
    # the printed digit, so this floor covers seed and MSA-draw spread rather than a
    # run-to-run wobble that does not exist at 117 aa. Floor = ~2x measured, same discipline
    # as boltz2 (1.55 -> 3.0), protenix-v2 (3.87 -> 6.0) and openfold3 (1.775 -> 3.5).
    # 2026-08-23, v0.6.8: re-read after RF3 flipped to the fused-SDPA default (fp32_softmax
    # off, ragged key tail masked). Same card, same grid: RMSD 1.239 A / TM 0.958, i.e. the
    # shipped fast arm lands on the pre-flip number. The floor is deliberately NOT tightened
    # on it -- that is a change in gate strength, not a release task's call.
    "rf3":           {"max_rmsd": 3.0, "min_tm": 0.75},
    # OpenBind-0, shipped as `predict --model openbind`. Same OF3 stack on upstream's
    # v0.5.0 checkpoint, so it folds the shared 7ROA target with the same MSA bytes the
    # openfold3 row above uses (/home/ttuser/ypx_msa/425f6b0c8f93f94f.a3m, sha256
    # 98eb9adc..., 35 sequences) and the two rows are comparable. Measured on this gate
    # 2026-08-23 on tt-quietbox2 card 1 (p150a, MSA on): RMSD 1.693 A / TM 0.894
    # best-confidence, 265 s; the five samples spread 1.589-2.183 A / 0.830-0.923, so this
    # floor covers sample spread and not a run-to-run wobble. Same numbers as openfold3's
    # 1.775 / 0.890 to within that spread, which is what "the v0.5.0 delta is worth nothing
    # here" looks like on a 117 aa target. Floor = ~2x measured, so the same pair openfold3
    # carries -- same discipline as boltz2 (1.55 -> 3.0) and protenix-v2 (3.87 -> 6.0).
    "openbind":      {"max_rmsd": 3.5, "min_tm": 0.70},
}

# --- predict geometry arm ----------------------------------------------------
# The RMSD/TM pair above is a GLOBAL fit against one 117 aa reference, and it is blind to
# local chemistry: a fold can superimpose on the ground truth well enough to clear a
# gross-failure floor while its backbone is broken and its atoms sit on top of each other.
# That is not hypothetical. `1ea1e6f3` (2026-08-17) fixed an OpenDDE pair-init reshape that
# had corrupted every fold since `6c3f5ecaf` (08-08); the corrupted 512 aa output carries 19
# backbone gaps over 5 A and 391 clashing heavy atoms (9.50%), with a HIGHER plDDT than the
# fixed code, and this gate stayed green for the whole nine days
# (state/opendde-512aa-numerics-drift-bisect.md 4e/5). Nothing here read a chain break or a
# clash on a predict leg — only the RFD3 design leg did.
#
# So every predict leg now scores its delivered CIFs with the SAME harness the design leg
# uses, perf/wh-correctness/check_structure.py, via the same `_load_geometry_harness()`
# import: `chain_geometry` for the backbone (in-band step fraction, gaps > CA_CA_BREAK, Rg,
# N-Ca and Ca-C bond medians) and `clashes` for heavy-atom overlap. Additive: the RMSD/TM
# floor is unchanged and a model must now clear both.
#
# Only ONE constant is redefined for predict, the clash allowance. check_structure's own
# CLASH_MAX_FRAC (0.001) is calibrated on EXPERIMENTAL structures (1ahw 1 pair / 4915 atoms,
# 9dsg 2 / 5062) and correct predictions do not meet it: main-tip OpenDDE at 512 aa measures
# 23 clashes / 4115 heavy atoms = 0.56%, five times that fraction, on output whose backbone
# is perfect (100% in band, 0 gaps). Gating predict at 0.001 would fail correct code on
# arrival, which is how an arm gets disabled. 0.02 sits ~3.5x above the worst correct fold
# measured and ~5x below the corruption this arm exists to catch (9.50% at 512 aa, 25.3% at
# 128 aa on the same defect), so it separates the two classes with room on both sides.
# The absolute floor and the budget formula are check_structure's own
# (`max(CLASH_MAX_ABS, frac * heavy)`), so a handful of marginal contacts in a small
# structure is not a failure.
#
# Everything else is the harness's own measured band, unchanged, because those bands were
# calibrated on shipped tt-bio PREDICTIONS rather than on crystal structures: the in-band
# failure bar CA_CA_FAIL_FRAC = 0.90 is set against measured 0.970 (opendde on 1ahw), 0.981
# and 1.000 (boltz2), and CA_CA_BREAK = 5.0 A is a physical bound on a peptide step, not a
# quality target. A break floor of zero is therefore right here and NOT the call RFD3 makes
# with its clean-rate: an RFdiffusion-family design legitimately produces the occasional
# broken backbone and is filtered downstream, while a predict model handed a real sequence
# has no such excuse — one gap over 5 A in a folded monomer is a defect.
#
# Scored over EVERY delivered sample, worst-of, not just the confidence-selected one: all
# five are written to the user's results dir, and the corruption signature that motivated
# this arm inflates confidence while wrecking geometry, so ranking by confidence is the one
# ordering that cannot be trusted to surface it.
PREDICT_MAX_CLASH_FRAC = 0.02

# BoltzGen designability leg — see module docstring. Small n and the target the
# README already documents for `tt-bio design --model boltzgen`; kept fast enough for a
# release gate
# while still statistically meaningful (docs/boltzgen-designability.md's n=4 run on
# this exact target/protocol measured 1.00 A median / 75% <=2A; a fresh n=4
# reproduction on 2026-07-10 main HEAD measured 0.85 A median / 100% <=2A in 271s).
# Strict 2 A bar (BoltzGen's own designable threshold) with a generous 50% pass-rate
# floor — same "catch a gross failure, not a tight target" philosophy as the MODELS
# floors above: one bad seed out of four should not fail the gate, all four should.
BOLTZGEN_SPEC = REPO_ROOT / "examples" / "binder.yaml"
BOLTZGEN_PROTOCOL = "protein-anything"
BOLTZGEN_NUM_DESIGNS = 4
BOLTZGEN_SC_THRESHOLD = 2.0
BOLTZGEN_MIN_PASS_RATE = 0.5

# --- rfd3 leg -----------------------------------------------------------------
# RFD3 is a design model with no ground truth and no usable designability metric: upstream
# RFdiffusion3 evaluates with ProteinMPNN/LigandMPNN sequences + AF3, not its own sequence
# head, tt-bio ships no MPNN, and docs/rfd3-design.md already tells users the built-in
# sequence is a starting point to redesign. Refolding it would score the model working as
# intended (43-60% ALA de novo) against a floor no failure could exceed.
#
# So this leg gates what RFD3's other legs cannot see. The featurizer leg
# (full_parity_gate.py's "rfd3-featurizer", 43/43 f keys bit-exact) scores an INPUT and the
# perf leg scores a wall-clock; both stay green when the design leaving the far end is
# garbage. Both of RFD3's escaped defects lived exactly there: the sequence was computed and
# then dropped (fixed 16dfe4db), and a wrong-variable gate shipped tile sparsity. This leg
# scores the delivered CIF instead: backbone geometry, no clashes, a real sequence at the
# designed positions, and byte-identical output from a repeated seed.
#
# It scores the DESIGNED RESIDUES ONLY, recovered by re-featurizing the spec on the host and
# reading restype == DESIGNED_RESTYPE_IDX off the shipped featurizer. That is not optional:
# for a binder RFD3 merges the designed residues into the target's own chain (gate-binder is
# one chain A of 120 = 50 copied target + 70 designed), and once the sequence head has named
# them nothing in the CIF marks which is which. Chain-level scoring would average 70
# generated residues against 50 copied ones, the pass-by-dilution that let the all-UNK defect
# through two of three protocols.
RFD3_SPEC = REPO_ROOT / "examples" / "rfd3_binder.json"
RFD3_SPEC_ID = "gate-binder"
RFD3_NUM_DESIGNS = 4
RFD3_SEED = 42
# 200 steps, not the CLI default of 4: docs/rfd3-design.md calls 4 a fast smoke setting and
# 200 the upstream production default. A 4-step trajectory is barely denoised, so a geometry
# bar on it would gate a config nobody wants results from.
RFD3_TIMESTEPS = 200
# The determinism arm repeats one design in a fresh process. Bit-exactness is a property of
# the device graph and shows up on the first step, so 4 steps buys the same signal at ~1/50
# the cost of 200.
RFD3_DET_TIMESTEPS = 4

# Floors, each doubled the way its own metric's noise behaves. A flat "2x the measured
# number" is wrong for a fraction (2x an in-band fraction of 1.0 is 0.5, which nothing can
# fail), so a fraction gets 2x its DEFICIT, a count gets 2x itself, and a binary wiring fact
# gets no band at all.
#
# MEASURED on qb1 (Blackhole p150a, card 0), ttnn 0.67.4, commit f77f8ad1,
# examples/rfd3_binder.json at 200 steps x 4 designs, seed 42, scored over the 70 designed
# residues (per-design, not averaged):
#
#   design  CA-CA median  in band  breaks  clashes/heavy   distinct AA  UNK  top AA
#     0        3.868 A     1.0000     0       0/715             14        0   45.7%
#     1        3.865 A     0.9855     1       2/714             12        0   51.4%
#     2        3.891 A     1.0000     0       0/715             14        0   42.9%
#     3        3.869 A     1.0000     0       3/714             11        0   42.9%
#
# Geometry is gated as a CLEAN RATE, not as an all-designs bar, because the measurement says
# it has to be: design 1 carries one genuine 8.497 A CA-CA step at residue 58->59, while
# every other step across all four designs sits in 3.76-4.04 A. RFdiffusion-family models
# produce an occasional broken backbone and the field's answer is to generate several and
# filter, so "zero breaks in every design" is a model-quality bar, not a port-correctness
# one, and a gate set there would fail correct code roughly a quarter of the time. This is
# the same call the BoltzGen leg above already makes with BOLTZGEN_MIN_PASS_RATE, for the
# same stated reason: one bad seed out of four should not fail the gate, all four should.
# Measured clean rate 3/4 = 0.75, floor 0.50.
#
# The clean test is two-sided on purpose and neither half is redundant: `breaks` catches one
# severe discontinuity (design 1 still scores 0.9855 in band, which clears the 0.98 bar on
# its own), and `in_band` catches many mildly-wrong steps that never individually exceed
# CA_CA_BREAK. A garbled coordinate tensor trips one or the other.
# Provenance: every number below was measured on ttnn 0.67.4 while the release pin is 0.68.0,
# and RELEASING.md warns those two runtimes can disagree by angstroms on a diffusion fold. The
# v0.6.8 gate re-read the whole row on 0.68.0 (qb1 card 2, p150a 13x10) and it reproduces
# exactly: clean 0.75, in band 0.9855, breaks 1, worst clash 3, distinct AA 11, UNK 0,
# determinism identical (9702983e19b6d945 from two fresh processes). Three runs, two trees.
# So the floors are runtime-portable in fact, not by assumption, and none of them moves.
RFD3_MIN_CLEAN_RATE = 0.50   # measured 0.75 (3 of 4)
RFD3_MIN_INBAND = 0.98       # measured 1.0000 / 0.9855 / 1.0000 / 1.0000
RFD3_MAX_BREAKS = 0          # per design, inside the clean test above
# Clashes stay an absolute count, worst design of four, against check_structure's own
# calibrated allowance (CLASH_MAX_ABS = 2, the worst measured experimental structure) doubled
# past what this fixture measured. Not a fraction: 2x a measured 0 is a zero-tolerance bar,
# and "0.004" hides that it is 3 atoms. A tile-sparsity blowup is tens to hundreds of clashes
# (the pre-fix WH artifact logged 53), so 6 catches that class with room to spare.
RFD3_MAX_CLASHES = 6         # measured worst 3
# Sequence: the designed positions must carry a real predicted sequence. Zero UNK is binary
# and gets no band -- it is the exact escaped defect (sequence head computed then dropped,
# fixed 16dfe4db), and the host-only negative control reproducing that writer scores 70 UNK
# and 0 distinct AA. The distinct-AA count is a second, weaker guard against the sequence
# head collapsing to one residue; deliberately NOT a composition cap, since 43-60% ALA is
# real RFD3 behaviour (measured 42.9-51.4% here) and a cap would fail a correct model.
RFD3_MIN_DISTINCT_AA = 5     # measured worst 11
RFD3_MAX_UNK = 0             # measured 0; the pre-fix writer scores 70
# Runs by default: the whole arm (4 designs at 200 steps in one batched forward, plus the two
# 4-step determinism repeats) measured 95 s and 108 s on two runs on qb1 card 3 with the host
# otherwise uncontended, well inside BoltzGen's ~271 s default-arm precedent. The same arm took 486 s
# earlier the same day only because every device open queued behind another worker on the
# host-wide /tmp/tt-bio-device-open.lock, which measures contention, not the leg.

# ESMC embedding-parity leg — see module docstring. Per-residue embedding PCC
# floor vs the reference esm ESMC on a real protein. Generous (the shipped fused
# path measures ~0.9996-0.9998): catches a gross numerics regression, not a tight
# target, same philosophy as the fold floors. 300m/600m are the embed workhorses
# (`tt-bio embed`, JapanFold embeddings) and run by default; 6b is opt-in — it
# passes the same bar on-device (see docs/implementation-parity.md's ESMC-6b row) but
# its ~13 GB load is too slow for the fast gate, so 300m/600m cover it by default.
ESMC_MIN_PCC = 0.99
ESMC_DEFAULT = ["esmc-300m", "esmc-600m"]
ESMC_OPT_IN = ["esmc-6b"]

# OpenDDE-abag antibody-antigen docking leg — see module docstring. The opendde-abag
# checkpoint co-folds a Fab + antigen complex, so the correctness bar is docking
# accuracy (global DockQ of the confidence-selected complex vs the experimental
# complex), NOT the single-chain CA-RMSD/TM floor the MODELS dict applies to 7ROA. It
# therefore runs as its own leg (same shape as the BoltzGen designability leg),
# reusing the 1AHW fixture committed by the prior parity cross-check
# (examples/1ahw_abag.yaml + examples/ground_truth_structures/1ahw.cif — public PDB
# 1ahw, ASU chains A/B/C) and the reference DockQ tool (scripts/opendde_dockq.py,
# DockQ==2.1.3, the Wallner-lab implementation that defines the metric) — neither
# re-derived here. Measured baseline on a Blackhole card: global DockQ 0.863
# best-confidence / 0.882 oracle (best-of-5, MSA on, 10 recycles / 200 steps); the
# floor catches a gross mis-dock (the 9dsg-class failure mode scores 0.011 / fnat 0),
# not a tight target — same philosophy as the MODELS floors.
OPENDDE_ABAG_DATA = REPO_ROOT / "examples" / "1ahw_abag.yaml"
OPENDDE_ABAG_NATIVE = REPO_ROOT / "examples" / "ground_truth_structures" / "1ahw.cif"
OPENDDE_ABAG_MIN_DOCKQ = 0.50
# DockQ is an eval-time requirement (not a project runtime dep), installed in a
# separate venv on the release host. The gate scores this leg by shelling out to this
# python running scripts/opendde_dockq.py; defaults to the gate's own python so a host
# that carries DockQ in the gate venv needs no extra config, and a host that does not
# sets OPENDDE_DOCKQ_PYTHON to a venv that does (mirrors the ESMC leg's ESM_ROOT).
#: Candidate DockQ venvs, probed in order when OPENDDE_DOCKQ_PYTHON is unset. qb2 carries
#: DockQ 2.1.3 in ~/dockqenv and exports the variable nowhere persistent, so the leg passed
#: once (global DockQ 0.845 on 2026-09-18 15:57Z) and then failed the next run that forgot it.
DOCKQ_VENV_CANDIDATES = ("~/dockqenv/bin/python", "~/dockq_venv/bin/python")


def _resolve_dockq_python(module: str = "DockQ", candidates=None) -> str:
    """The interpreter that will import DockQ, discovered rather than assumed.

    Order: an explicit OPENDDE_DOCKQ_PYTHON always wins, then the gate's own venv if it carries
    DockQ (the documented zero-config case), then the known venvs. Falling back to sys.executable
    when nothing has it is deliberate -- _preflight_eval_scorers then names the arm, the module
    and the pin, which is a better failure than a silent one.

    Discovery exists because the variable is the single point of failure for this arm and is not
    persisted on the release host: the same 1ahw fold was scored PASS at 0.845 and reported as
    "missed parse or the DockQ floor" on the same box on the same day, the difference being one
    inline env var. Cheap by construction -- the gate venv is checked in-process, and a candidate
    path that does not exist costs a stat, not a subprocess.
    """
    env = os.environ.get("OPENDDE_DOCKQ_PYTHON")
    if env:
        return env
    try:
        if importlib.util.find_spec(module) is not None:
            return sys.executable
    except (ImportError, ValueError):
        pass
    for cand in (DOCKQ_VENV_CANDIDATES if candidates is None else candidates):
        path = Path(cand).expanduser()
        if not path.is_file():
            continue
        try:
            if subprocess.run([str(path), "-c", f"import {module}"], capture_output=True,
                              timeout=60).returncode == 0:
                return str(path)
        except Exception:
            continue
    return sys.executable


OPENDDE_DOCKQ_PYTHON = _resolve_dockq_python()
# ...and bounded like every fold this gate launches, for the same reason: an unbounded wait on
# an external tool blocks the whole gate run, not just its own leg. DockQ scores the 1ahw
# fixture in ~1 s on this hardware, so 300 s is ~300x headroom and still fails loud in five
# minutes instead of hanging forever on a corrupt CIF or a wedged reference tool.
DOCKQ_TIMEOUT_S = int(os.environ.get("RELEASE_GATE_DOCKQ_TIMEOUT", "300"))

# Every fold this gate launches is bounded by a hard wall-clock timeout so a flaky external
# MSA server (the v0.3.3 release lost ~25 min to a ColabFold hang) or a hung multiprocessing
# shutdown can never block the gate forever. The offline fallback for when the public ColabFold
# service is down/flaky: set RELEASE_GATE_MSA_DIR to a dir holding the cached
# `{sha256(sequence)[:16]}.a3m` files (see RELEASING.md); the fold then runs with --msa_dir and
# never touches the network. Both are env-tunable so a slow host can raise the timeout.
FOLD_TIMEOUT_S = int(os.environ.get("RELEASE_GATE_FOLD_TIMEOUT", "1800"))
MSA_DIR = os.environ.get("RELEASE_GATE_MSA_DIR")

# --- capacity leg ----------------------------------------------------------------------
# The accuracy legs above compare NUMBERS, so a change that grows the device-memory
# footprint is invisible to them: the fold either still fits (identical numbers, PASS) or
# dies with an allocation error the harness reports as a per-item status. That is how
# multiplicity batching shipped verified-on-small-inputs and then ran out of memory on real
# antibody-antigen targets. So the gate also measures the footprint directly, at the
# LARGEST supported input and the LARGEST sample count the campaigns use.
#
# Single-sequence on purpose: the sample-scaled footprint is what a batching change moves,
# and folding single-sequence keeps the budget reproducible across hosts instead of drifting
# with MSA depth and MSA-server state. Six sampling steps on purpose: peak DRAM is a
# per-step high-water mark, not something that accumulates over the trajectory, so the
# measurement is step-count-independent and there is no reason to pay for 200.
CAPACITY_STEPS = 6
# Budgets, in GiB of device DRAM. Leg 1's measured peak on a Blackhole p150a is 8.73 GiB
# (tt-bio-large-target-oom-rootcause census-tagged the true high-water mark; the prior 5.90
# GiB reading was an under-read at the same probe point on untagged code, and instrumented
# pre-fix main reads 11.07 GiB there -- this branch is the lower-footprint version). 10.5
# leaves the same ~19% headroom as before: loose enough that it does not chase run-to-run
# noise (the shapes are deterministic, so there is very little), tight enough to catch the
# small regressions too -- re-replicating just the atom-transformer pair bias and the
# windowed atom pair tensor would add ~0.9 GiB, and re-replicating the DiT pair biases would
# add ~9.6 GiB. Env-tunable so a card with a different budget can gate against its own.
#
# Leg 2 is the structural-token ceiling: opendde-abag's refiner runs the pair track at
# ~1.9x the residue count, which is where the WH 12 GiB OOM exclusions came from. Fewer
# samples than leg 1 because the pair-track peak this leg guards is sample-count
# independent; the sample-scaled diffusion footprint is leg 1's job.
CAPACITY_LEGS = [
    # (yaml, model, residue tokens, samples, mps, budget GiB)
    ("examples/abag_pilot_expansion/9j4c_abag.yaml", "protenix-v2", 1095, 50, 5,
     float(os.environ.get("RELEASE_GATE_CAPACITY_MAX_GIB", "10.5"))),
    ("examples/abag_xm/9ivj.yaml", "opendde-abag", 891, 8, 2,
     float(os.environ.get("RELEASE_GATE_CAPACITY_MAX_GIB_2", "12.0"))),
]

# --- size-ladder leg ---------------------------------------------------------
# The accuracy legs above compare NUMBERS at one small target, so a perf lever
# that only fires at the sequence length it was tuned at — and silently stops
# firing at every other length — is invisible to them. That is not hypothetical:
# every perf decision of 2026-08-13..19 was screened at 512 aa only, and the
# 512-tuned L1 gates (K2 fill_preconditions, _TRANSPOSE_L1_HEADROOM, the SDPA
# q-chunk budget) went dark outside that window with no error and no log line.
# This leg folds each model at three rungs through scripts/lever_census.py and
# fails when the fired/dark lever set or the runtime scaling exponent drifts
# from the checked-in baseline. It is a CHANGE DETECTOR against a recorded
# baseline, not a purity check: some levers are legitimately dark at some sizes,
# so the baseline ships today's dark set with a one-line exemption reason per
# dark lever, and re-recording (--size-ladder-record) is an explicit human
# action that runs all three rungs — flipping a default forces measuring three
# sizes. The standing rule this enforces is in the module docstring.
#
# Rungs 256/512/768: 512 is the anchor every lever was tuned at; 256 is inside
# the compute-bound regime (128 aa is fixed-cost dominated — ~3 s of prep /
# confidence / save against ~5 s of fold — and sits below grid saturation, so
# half its dark levers are uninteresting); 768 is where the measured N^3.6
# cliff and the SDPA q-chunk overflow live. 1024 is excluded: OpenFold3 OOMs
# there on allocation COUNT, so the arm would be red on arrival for one model,
# which is how arms get disabled. Override for a single-rung debug run:
# RELEASE_GATE_SIZE_RUNGS=640.
#
# 640 is the fourth rung and it is not decoration. 256/512/768/1024 all have a
# padded length that 256 divides, and _capped_sdpa_chunk_size returns 256, so
# they all sit on the lattice the fused K1/K2 kernel is SERVED on. 6dbdcf1f
# records the same kernel silently declining at padded 448, 576, 640, 704, 832,
# 896 and 960 while 256/512/768/1024 were served: a ladder built only from
# multiples of 256 holds "N padded is a multiple of the SDPA chunk" constant at
# every rung and is blind to that whole defect class (the size-axis form of
# correctness-sweep-tiled-fixture-measures-one-input). 640 is the off-lattice
# control, and it is the rung the arm's own RED proof fires at.
#
# Fold config: --single_sequence --sampling_steps 6 --diffusion_samples 1
# --seed 0. Single-sequence makes the arm hermetic (no MSA server, no
# RELEASE_GATE_MSA_DIR precondition, nothing that can fail for a reason
# unrelated to what is gated). None of the census levers live in an MSA module,
# so this costs no lever coverage; the price is that a cliff living ONLY in the
# MSA module is invisible here. Six steps because the census counts guard
# decisions, not trajectory statistics.
#
# The comparison per (model, rung, lever):
#   1. resolved changed            — a default flip, an import change, or a
#                                    threshold constant edited (the census
#                                    records the constant's VALUE, e.g.
#                                    TRANSPOSE_L1_RESIDENT resolves to 1.25);
#   2. fired fraction crosses zero — a dark lever starts firing, or a firing
#                                    lever goes dark (both directions fail:
#                                    a threshold quietly widening into a size
#                                    it was never measured at is a change too);
#   3. |frac - baseline| > 0.05    — partial darkness. K2 on main reads 560/0 at
#                                    512 and 560/560 at 768; a fired-SET
#                                    comparison calls that "still firing" and
#                                    passes, the fraction rule fails it;
#   4. a dark-and-ON lever with no one-line exemption reason in the baseline is
#      a FAIL, not a pass by silence;
#   5. setlen levers (SDPA_Q_CHUNK_FITS) gate the overflow-set size exactly —
#      every member is a fold that silently took the slow path;
#   6. the set of decline CLAUSES changed. Six of these modules keep a
#      (reason, shape) reject dict and the census now records the reason, so a
#      guard that refuses for a clause it did not refuse for before is a
#      behaviour change with no fired-fraction and no timing signature —
#      nothing else in this arm can see it. It is also what makes an exemption
#      entry evidence: the TODO the recorder writes carries the measured clause
#      ("declines on m_tiles=64"), so the human is confirming a fact instead of
#      reconstructing one from source.
#
# The exponent check uses runtime_s from the fold's own results.json, which
# excludes model load and process startup (the subprocess wall is
# load-dominated: measured k=0.35 vs the true k=1.09 over 128->512). runtime_s
# still carries a ~3 s size-independent term, which biases k DOWNWARD, so a
# recorded cliff is a lower bound on the true exponent. Tolerance per interval:
#
#     tol = max(0.50, 3 * sqrt(2) * sigma / ln(N2/N1))
#
# with sigma the measured relative noise of one rung's runtime_s (record mode
# measures it with SIZE_LADDER_SIGMA_REPS reps at the middle gated rung
# (_size_ladder_sigma_rung), 512 aa on the fold arm; boltz2 reads 6.5% on
# pc card 0, giving tol 0.50 on 256->512 and 0.68 on 512->768 against a
# measured cliff signal of 1.4-1.6). The 0.50 floor keeps a suspiciously quiet
# model from getting an unfalsifiably tight band. Above sigma = 12% the arm
# switches the model to median-of-3 (the repo's own answer to single-shot
# noise, merged 7431d6e39); if even that leaves the 512->768 tolerance wider
# than the ~1.4 cliff signal, exponents are recorded as SKIPPED for that model
# with the measured numbers as the reason — a measured "cannot be gated
# cheaply" beats a flaky arm.
#
# The first fold AT EACH RUNG is discarded. The JIT kernel cache is keyed by
# shape, so folding 256 aa does not warm 512 aa, and the old policy (one warm-up
# at the smallest rung) left every other rung's first measured fold cold.
# Measured on esmfold2 at 512 aa, five reps after a 256 aa warm-up: 82.3, 47.9,
# 49.8, 51.0, 52.5 s -- keeping the first reads sigma 25.4% and a +-2.66 band,
# which records the model as ungateable; dropping it reads 3.9% and +-0.40,
# tighter than boltz-2. That policy was calibrated on boltz-2, where one fold is
# enough: the same one-size-fits-all mistake this arm exists to catch, in the arm.
# Cost is one extra fold per rung per model.
#
# Baselines are PER CARD TYPE (cards.<board_type>.models...), same discipline
# as docs/perf_baselines.json: the issue #11 fix scales L1 budgets to the
# part's measured per-core L1, so a p300c legitimately fires a different lever
# set than a p150a at the same sequence length. A card type with no recorded
# baseline is a loud NO BASELINE failure, never a silent skip. The exponent is
# a runtime RATIO, so it transfers across same-type machines to first order
# (qb1's p150a reads ~30% slower than pc's in absolute terms; the ratio cancels
# it). The census counts do NOT transfer as freely as an earlier version of this
# comment claimed: a guard sized against the core grid flips with the grid, and
# protenix-v2's K2 is admitted on 11x10 and refused on 13x10. Board type does not
# pin the grid either, because harvesting means one board type presents several.
# So each model's block records the grid its census ran on and the check REFUSES
# a cross-grid comparison outright instead of reporting levers as newly dark.
# Every foldable model is on the ladder unless it carries a written reason here. A reason is
# not a pass: it records what the arm does NOT cover, so the gap is readable.
SIZE_LADDER_EXEMPT = {
    "esmfold2.1":      "The 2026-11-30 ESMFold2 checkpoint. Measured, not assumed: at the pinned "
                       "revisions every tensor outside confidence_head.* is byte-identical to "
                       "esmfold2's and the two configs match, so every size-dependent path on "
                       "the ladder executes the same weights at the same widths and a rung that "
                       "goes dark goes dark for both. esmfold2 is on the ladder and carries that "
                       "coverage. What this does NOT cover is the confidence head itself, which "
                       "is the part that was retrained; that is graded by the esmfold2.1 legs in "
                       "full_parity_gate.py, which read pLDDT directly. Widening the arm to a "
                       "second rung set is a release-owner call.",
    "esmfold2.1-fast": "The 2026-11-30 ESMFold2-Fast checkpoint, and the same case as esmfold2.1 "
                       "above one step further out: esmfold2-fast is itself off the ladder, and "
                       "this checkpoint is byte-identical to it outside confidence_head.*. Its "
                       "confidence head is graded by the esmfold2.1-fast legs in "
                       "full_parity_gate.py.",
    "esmfold2-fast": "The lighter ESMFold2 checkpoint. esmfold2 is on the ladder and the "
                     "two share every size-dependent path; adding a second rung set costs "
                     "~4 more folds per release for a checkpoint that differs in width, "
                     "not in which lever fires. Widening the arm is a release-owner call.",
    "opendde-abag":  "The antibody-antigen OpenDDE checkpoint. opendde is on the ladder "
                     "and opendde-abag differs only in load_opendde_checkpoint's abag flag. "
                     "Its independent perf coverage is perf_regression.py's own SPECS cell, "
                     "added after a 60x regression shipped behind that same reasoning.",
    "diffdock":      "Docks a ligand into a receptor structure, so the arm's cdk2x2 chain "
                     "list is not a valid input at any rung: it needs a receptor PDB and a "
                     "ligand. Its size axis is residues in the radius graph, a fixture of its own.",
    "af2ig":         "Re-predicts a complex you already designed, so its input is a target "
                     "structure plus the binder's backbone and sequence, and the arm's cdk2x2 "
                     "chain list is refused by its reader at every rung. Its perf cell is "
                     "perf_regression.py's own af2ig SPECS entry on the committed example; a "
                     "ladder needs a designed complex walked up in size, a fixture of its own.",
    "bioemu2":       "Equilibrium-ensemble conformational sampler merged without a recorded "
                     "p150a/tt-galaxy-wh-l size-ladder baseline; exempted until the initial "
                     "size-ladder sweep is recorded, matching capacity_gate.py and "
                     "perf_regression.py.",
}
# A model ON the ladder (SIZE_LADDER_MODELS, not SIZE_LADDER_EXEMPT) can still ship with no
# recorded rungs on a given card because the hardware to record them was unavailable, not
# because of a defect in the port. That is a transient gap, not a structural one — it must
# NOT go in SIZE_LADDER_EXEMPT (transient-reason-in-structural-exemption-dict) — but a bare
# "not in the baseline" error loses WHY the second the person reading it forgets the story,
# so this attributes the gap: reason plus the follow-up slug that is supposed to close it.
# Currently empty, and an empty dict is the healthy state: a model here is one the gate cannot
# score on a card. Its one entry, protenix-v1 on p150a, was retired on 2026-09-18 when the six
# rungs were folded on qb1 card 1 (11x10) and the gap it described stopped existing. Retiring a
# satisfied entry is part of using it -- an exemption nobody deletes reads as a permanent
# licence, which is the failure `transient-reason-in-structural-exemption-dict` names.
SIZE_LADDER_KNOWN_GAP: dict[str, tuple[str, str]] = {}
# Not foldable by this arm at all: it drives `tt-bio predict` at four sequence lengths on a
# shared cdk2x2 fixture (plus nesso1's own `tt-bio affinity` leg). A design or embed model
# has no such input and gets its own release-gate arm instead. Listed rather than filtered by
# verb so a new tuple on a new verb still fails the coverage check loudly.
_LADDER_NOT_A_FOLD = "not a predict/affinity model — %s; covered by its own release-gate arm"
SIZE_LADDER_EXEMPT.update({
    m: _LADDER_NOT_A_FOLD % what for m, what in (
        ("rfd4",        "condition-spec design, no fold path; no design-arm rungs recorded yet"),
        ("esmc-300m",   "protein-LM embeddings, gated by the ESMC embed-parity leg"),
        ("esmc-600m",   "protein-LM embeddings, gated by the ESMC embed-parity leg"),
        ("esmc-6b",     "protein-LM embeddings, opt-in embed leg"),
        ("saprot-35m",  "structure-aware embeddings, no fold path"),
        ("saprot-650m", "structure-aware embeddings, no fold path"),
        ("saprot-1.3b", "structure-aware embeddings, no fold path"),
        ("cellgemma",   "single-cell perturbation LLM (tt-bio perturb), no fold path"),
    )
})
# The ladder is every predict and affinity model not exempted above, read off tt_bio.main's own
# tuples. It used to be a hand-typed tuple checked after the fact by _size_ladder_coverage_gap,
# so a model registered later reached the arm only once somebody retyped it; derived, it is on
# the ladder the moment it is on the CLI.
from tt_bio.main import AFFINITY_MODELS as _AFFINITY, PREDICT_MODELS as _PREDICT  # noqa: E402
SIZE_LADDER_MODELS = tuple(m for m in _PREDICT + _AFFINITY if m not in SIZE_LADDER_EXEMPT)
# Same floors for a 2.1 checkpoint as for the id it derives from (see the comment in MODELS).
MODELS = esmfold2_ids.with_variants(MODELS)
SIZE_LADDER_RUNGS = tuple(int(x) for x in
                          os.environ.get("RELEASE_GATE_SIZE_RUNGS",
                                         "256,512,640,768,896,1024").split(",")
                          if x.strip())
# 896 and 1024 were added 2026-09-07. The ladder stopped at 768 while the platform
# advertised 1024 and openfold3/rf3 reached it, so the top of the measured ladder sat
# below the sizes a user can submit and the arm's own rule ("re-record after any
# size-affecting change") had nothing to say about the band where the levers actually
# get tight. Every rung is a multiple of 32 (token-axis-must-bucket-to-multiple-of-32);
# a model whose guard refuses a rung records that rung as a refusal, which is the
# information the arm exists to carry, not a reason to leave the rung out.
# Exponent intervals are taken over these rungs only; every other rung is
# census-only. 640 is in the ladder but not here on measured grounds: at the
# sigma = 6.5% noise floor a 3-sigma band over ln(640/512) = 0.223 is +-1.24 and
# over ln(768/640) = 0.182 is +-1.51, both at or past the ~1.40 cliff signal, so
# an exponent gate on those two intervals is a coin flip. Splitting 512->768
# into two ungateable halves would also destroy the one interval that IS
# gateable (+-0.68 over ln(768/512) = 0.405). So 640 earns its place as a lever
# rung and stays out of the timing chain.
# A model whose measured ceiling reaches PAST the shared ladder gets its own top rung, so
# the ladder ends where that model ends rather than where the shortest model does. rf3 folds
# 1095 aa (tt_bio/size_limits.py, LADDER_TOP), the highest of any model here, and a ladder
# that stops at 1024 for it leaves the last 71 residues a user can submit unmeasured. Kept
# per-model rather than widened for everyone on purpose: 1088 is above every other model's
# guard, so a shared 1088 rung would add a refusal cell to eight models and, worse, make the
# check demand a baseline row nobody has recorded yet.
SIZE_LADDER_EXTRA_RUNGS = {"rf3": (1088,)}
# A BOARD's own top rungs, on top of the shared ladder. The shared rungs stop at 1024 because
# that is what the Wormhole pool advertises and serves; a 32 GiB Blackhole is a different
# machine (8 banks x 3.984 GiB against Wormhole's 12 x ~1 GiB) and the bar it is held to is
# 1536 tokens (japanfold/size_evidence.py::TARGET_BAR). A ladder that stops at 1024 on a
# p150a leaves the whole band where the allocator actually gets tight unmeasured, which is
# what ~/.coworker/coverage_sweep.py reports as LADDER_BELOW_BAR.
#
# Per CARD rather than raised for everyone, for the same reason SIZE_LADDER_EXTRA_RUNGS is
# per model: a rung in the shared list makes the check demand a baseline cell on every board,
# and nobody has recorded above 1024 on p300c. The key is the board type
# _size_ladder_card_type() returns, so a check and a record pass on one board always agree on
# which ladder they are talking about.
#
# The Wormhole Galaxy is held to the same 1536 bar (Moritz, 2026-09-23: structure prediction
# "definetly up to 1536") on 12 GiB chips, where the naive pair path runs out between roughly
# 850 and 1100 residues (docs/large-targets.md). Two rungs rather than four: 1536 is the bar,
# and 1280 is what says where a model that folds 1024 but not 1536 stops. Every other board
# pays for them only if it adds them here.
#: This release_gate checks one PART of a ladder (--size-ladder-part); gate_fanout.py splits a
#: ladder into rung-group legs only when the tree under test sets it.
SIZE_LADDER_PARTS = True
# A model walked on SOME boards only. opendde-v2's weights are non-public (Aureka Research) and sit
# on the serving Wormhole Galaxies (TT_BIO_OPENDDE_V2 in the rel-train hosts.json), not on the
# p150a/p300c gate boxes, so the ladder walks it where users fold it: tt-galaxy-wh-l, whose
# 4165 jobs above 512 tokens (buckets to 1280) nothing else sizes. On any other board its ladder
# is empty and the leg is not scheduled there. Weights absent on a listed board are a loud
# precondition failure, never a skip.
SIZE_LADDER_CARD_ONLY = {"opendde-v2": ("tt-galaxy-wh-l",)}
SIZE_LADDER_CARD_RUNGS = {"p150a": (1152, 1280, 1408, 1536),
                          "tt-galaxy-wh-l": (1280, 1536)}
# Every rung any board's ladder walks. This is the `rungs` key in the shared json, which
# ~/.coworker/coverage_sweep.py reads as "the top of the ladder". The union and not this
# board's own set: a p300c record pass writing 1024 over a p150a pass's 1536 would flip the
# LADDER_BELOW_BAR deficit on and off with whichever board recorded last. Each card's own
# cells still say what that board actually walked.
SIZE_LADDER_CONTRACT_RUNGS = tuple(sorted(
    set(SIZE_LADDER_RUNGS).union(*(set(r) for r in SIZE_LADDER_CARD_RUNGS.values()))))
SIZE_LADDER_EXP_RUNGS = (256, 512, 768)
SIZE_LADDER_BASELINE = REPO_ROOT / "docs" / "size_ladder_baseline.json"
SIZE_LADDER_STEPS = 6
SIZE_LADDER_FRAC_TOL = 0.05
SIZE_LADDER_SIGMA_REPS = 5
SIZE_LADDER_EXP_TOL_FLOOR = 0.50
# The diluted N^2 -> N^3.6 cliff reads as an apparent exponent jump of ~1.4 once
# the size-independent term in runtime_s biases both exponents downward. A 3-sigma
# tolerance wider than that cannot catch the cliff, so the model's exponent check
# is skipped (with the measured numbers) instead of shipping a coin flip.
SIZE_LADDER_EXP_MAX_TOL = 1.40
# Transient fold/census scratch; deleted after the run unless --keep. Lives under
# perf/sizegate, never the repo root (the 08-13 run_*.sh lesson).
#
# Overridable because the delete is of the WHOLE directory and the path used to be a
# constant. Recording several models at once on several cards of one box -- which is the only
# way a nine-model ladder finishes in an afternoon -- then had the first model to finish
# rmtree the scratch out from under the two still folding, including the census json a
# running pass is about to read. Give each card its own.
SIZE_LADDER_WORKDIR = Path(os.environ.get("RELEASE_GATE_SIZE_WORKDIR")
                                   or REPO_ROOT / "perf" / "sizegate" / "work")
# Where every arm writes its run outputs (<model>_results_prot/, rfd3_gate_designs/, ...). The repo
# root by default; gate_fanout gives each leg its own, because all legs on a host fold in one shared
# tree and two arms can share an output name. On 2026-10-13 rg:protenix-v2 rmtree'd
# protenix_results_prot/ (v1 and v2 share it) on qb1 card 3 while rg:protenix-v1 on card 1 was
# parsing it, and v1 failed "predict wrote no CIF output" after a clean fold.
RUN_DIR = Path(os.environ.get("RELEASE_GATE_RUN_DIR") or REPO_ROOT)

# Record mode keeps the per-rung census artifacts here as the evidence behind
# docs/size_ladder_baseline.json — the first thing to diff when the arm goes red.
SIZE_LADDER_PROVENANCE = REPO_ROOT / "perf" / "sizegate" / "baseline"

# nesso1 is the one model in this arm that `predict` cannot fold. It returns a scalar rather
# than a structure, so it ships as `tt-bio affinity` and sits in AFFINITY_MODELS, not
# PREDICT_MODELS. It needs its own leg because the shared cdk2x2 fixture leaves its whole
# forward path dark: four of the other five models have no affinity module, so that fixture is
# apo protein with no ligand, and NO rung of this arm exercised the affinity pairformer for any
# model. The measured consequence is not hypothetical — TRIATT_PERSISTENT_MASK serves 0 of 768
# calls per forward with affinity=True at every rung, because the pair-mask slice makes the bias
# per row ([S, h, S, S]) instead of batch-broadcast ([1, h, S, S]) and the fused kernel correctly
# declines. Read off the apo fixture the same lever looks fully served. A lever 100% dark on a
# shipped path is what this arm exists to catch.
#
# Fixtures: perf/nesso1/inputs/ladder/aa<rung>/cdk2_<rung>.yaml — the same tiled CDK2 sequence
# the other models' rungs use plus the upstream README ligand, so nesso1's rung at N aa is the
# same protein as everyone else's rung at N aa. 256 aa featurizes to 276 tokens (the ligand is
# tokenised per heavy atom).
#
# Fold config is every shipped default: --trunk bf16, --recycling_steps 5, --tokens_budget 256.
# The pocket crop is load-bearing for correctness on large targets, so gating anything else
# would gate a configuration nobody runs — and it is why nesso1's exponents are LOW: only the
# first of the six trunk passes runs at full N, the other five run at the crop. That dilutes a
# first-pass cliff rather than hiding it, and the recorded band is measured, not assumed.
# --single_sequence / --sampling_steps / --diffusion_samples do not apply: no MSA, no diffusion.
# Timing is the `seconds` column of affinity.csv, the forward alone, which is the same thing
# predict's runtime_s is.
#
# The checkpoint ships a 413 MB ccd.pkl that is never committed. Set NESSO_CACHE to the HF cache
# holding it when it is not in the default one; the leg fails naming the variable.
SIZE_LADDER_NESSO_RECYCLING = 5
SIZE_LADDER_NESSO_TOKENS_BUDGET = 256

# --- the design arm ---------------------------------------------------------------------------
# boltzgen, rfd3 and pxdesign do not fold, so `predict` cannot walk them, and they sat in
# SIZE_LADDER_EXEMPT as "not a predict/affinity model". That left the three models whose size
# axis is LEAST like a residue count with no runtime-scaling record at all. They run through
# `tt-bio design` here, with three differences from the fold arm that are properties of the
# models rather than of this script:
#
#   * EACH HAS ITS OWN AXIS. rfd3 counts the contig's total residues (target + binder),
#     pxdesign the target chain's residues, boltzgen atoms. ``tt_bio.size_limits`` already keys
#     them that way (DESIGN_TOTAL / DESIGN_TARGET / TARGET_ATOMS), so this follows that grain
#     instead of
#     inventing a fourth reading of "size". ``axis`` is recorded beside the rows so a reader
#     cannot mistake a pxdesign 768 for a boltz2 768.
#   * EACH HAS ITS OWN RUNGS. A design ladder stops where its own target stops. pxdesign's
#     rungs are cut from 1DP0 chain A, 1011 residues, so 1024 is not reachable from its own
#     fixture source and 896 is the top rung. Recording a rung no fixture can express would be
#     a fabricated number.
#   * THE STEP COUNT IS PART OF THE MEASUREMENT, not a knob to make the ladder cheap. The fold
#     arm's 6 sampling steps still resolve every guard. That is NOT true here: rfd3's
#     self-conditioning path runs only on a recycle, so a 2-step ladder never enters it and
#     published a ceiling of 992 the model does not have at the settings the platform sends
#     (size_limits.py's rfd3 row). Design rungs run at the platform's own step count.
#
# They stay OUT of SIZE_LADDER_MODELS: a release run would then pay 100-step rfd3 and 400-step
# pxdesign folds at every rung, which is minutes per rung, and this arm is opt-in via
# --size-ladder-models until somebody decides that cost is worth a release's wall-clock.
# {target atoms: fixture stem in tests/fixtures/boltzgen/}. The pairs are verbatim the ones the
# Wormhole ladder walked (md5-identical to its scratch output), and the atom counts are what the
# shipped sizer reads back off them -- see the note under SIZE_LADDER_DESIGN.
SIZE_LADDER_BOLTZGEN_FIXTURES = {
    3225: "bg400", 4671: "bg580", 6180: "bg768",
    8225: "bg1024", 10482: "bg1300", 14786: "bg1831",
}

SIZE_LADDER_DESIGN = {
    "pxdesign": {
        "axis": "target residues",
        # 1DP0 chain A is 1011 residues; 896 is the last rung it can cut.
        "rungs": (128, 256, 512, 640, 768, 896),
        "exp_rungs": (256, 512, 768),
        "steps": ("--n_step", "400"),   # what an upstream run uses (main.py's own default)
        "seeded": True,
    },
    "rfd3": {
        "axis": "contig total residues (target + binder)",
        "rungs": (256, 512, 640, 704, 768),
        "exp_rungs": (256, 512, 768),
        "steps": ("--num_timesteps", "100"),   # what the platform sends; see the block above
        "seeded": True,
    },
    "boltzgen": {
        "axis": "atoms",
        "rungs": tuple(sorted(SIZE_LADDER_BOLTZGEN_FIXTURES)),
        "exp_rungs": (4671, 8225, 14786),
        "steps": ("--steps", "design"),   # see below: the step the atom axis scales
        "seeded": False,                  # the vendored pipeline CLI has no --seed
    },
}
# boltzgen's rungs are ATOM counts and its fixture files are named by the residue count they were
# cut at, so the rung cannot be formatted into a path the way pxdesign's and rfd3's are. That is
# what SIZE_LADDER_BOLTZGEN_FIXTURES is for, and `rungs` is read off it so a fixture and its rung
# cannot drift apart. Every key is the number
# ``tt_bio.size_limits.scan_boltzgen_target_atoms`` reads back off the committed pair, not the
# number the file name suggests.
#
# `steps` is `--steps design`, which selects a pipeline step rather than a step COUNT, and that is
# the measurement rather than a way to make the ladder cheap. The target is what this axis counts,
# and only the design step sees it: inverse folding, design folding, affinity, analysis and
# filtering all work on the 80-residue binder, which is the same size at every rung. It is also
# the configuration the ladder behind these rungs ran, so the atom counts and the 14786 ceiling in
# size_limits.py describe exactly what this leg re-measures. Sampling steps stay at the shipped
# default; boltzgen has no --n_step/--num_timesteps and `run_boltzgen` does not set one either.


# ---------------------------------------------------------------------------
# L1-budget leg — the structural blind spot issue #11 fell through.
#
# Every L1-edge budget in tt_bio/tenstorrent.py was fitted on a 130-core p150a, and
# `_apply_grid_thresholds` returns early on any grid of >= 110 cores ("keep Blackhole
# baseline values"). A 110-core Blackhole (p300/p300c) therefore runs budgets fitted for
# 130 cores: the same bytes on fewer cores, so the trimul in-projection's static circular
# buffers take more per core and the width the budget picks does not fit beside the pair
# tensors live at the call site. Nothing in the other legs can see that. They compare
# numbers, and a part that dies at program creation produces no numbers to compare.
#
# One row per part class we have a per-core unreserved-L1 figure for, with the compute grid
# tt-bio selects on it and its total DRAM. THE RULE, and the reason this leg exists: a
# part-specific resource figure entering tenstorrent.py gets a row here in the same commit.
# DRAM is the second such figure: CONCAT_HOST_BYTES_BASE = 1.5 GiB is one eighth of the 12.0
# GiB the Wormhole chip it was measured on reports, and shipped unscaled it sent the OpenDDE
# refiner's pair channel join to the host on a 31.875 GiB part, 21.88x per call.
L1_BUDGET_PARTS = (
    # (name, grid, per-core unreserved L1 bytes, total DRAM bytes, provenance)
    ("p150a", (13, 10), 1532416, 34_225_520_128,
     "L1 measured on pc 2026-08-19, ttnn.get_max_worker_l1_unreserved_size(); DRAM measured "
     "on tt-quietbox card 0 2026-08-20, ttnn.get_memory_view (8 x 4278190016 = 31.875 GiB)"),
    ("p300c", (11, 10), 1532416, 34_225_520_128,
     "L1 measured on tt-quietbox2 device 0 2026-08-19, same call. Identical to p150a — the "
     "p300 difference that broke issue #11 is core count (110 vs 130), not per-core L1. DRAM "
     "measured there 2026-08-20, also 8 x 4278190016, so p300c and p150a share both budgets"),
    ("wormhole", (8, 8), 1466080, 12 * 2 ** 30,
     "_WH_MEASURED_L1_PER_CORE (the L1 the WH re-fit was measured at); 12.0 GiB DRAM is the "
     "Galaxy chip total dram_peak prints, and 12.0/8 is exactly CONCAT_HOST_BYTES_BASE"),
    ("wormhole-full", (8, 8), 1572864, 12 * 2 ** 30,
     "_WH_FULL_L1_PER_CORE (1.5 MiB, the WH scaling reference); same 12.0 GiB part"),
)

# The OpenDDE refiner pair tensor (H = 1.945 * aa, c_z = 384, bf16) at the two rungs that
# decided the host-concat budget. H=1494 is 1.5965 GiB, over a 12 GiB part's budget and under
# a 31.875 GiB part's; H=1243 is 1.1051 GiB, under both, so it is the negative control.
CONCAT_REFINER_SHAPES = ((768, 1494, True), (640, 1243, False))

# Trimul chunk widths MEASURED to clash on real hardware, per part and call shape
# (seq, hidden, batch). Not derived: each is a tt-metal "clash with L1 buffers" throw
# observed in a log. The arithmetic leg asserts the code can get below every one of them.
L1_BUDGET_MEASURED_CLASHES = (
    ("p300c", (140, 256, 1), 256,
     "issue #11 and tt-quietbox2 native 11x10 2026-08-19: 'Statically allocated circular "
     "buffers in program N clash with L1 buffers', L1 buffer at 1155072, CB region ends "
     "1159680 — byte-identical addresses on Taylor Singletary's p300c and on ours"),
)

# Shapes the arithmetic leg sweeps. The invariant it checks is shape-independent, so it
# sweeps rather than picking a favourite: every 32-multiple seq the trunk can present up
# to the L1 residency ceiling, at both trimul hidden widths.
L1_BUDGET_SEQ_LENS = tuple(range(64, 641, 32))
L1_BUDGET_HIDDEN = (128, 256)

# The live leg folds Taylor's own target: 107 aa + CCD ligand SB3, msa: empty, the input
# that died on his p300c. Cheap enough for a default arm (~15 s a grid).
L1_BUDGET_DATA = REPO_ROOT / "examples" / "affinity_fkg.yaml"
L1_BUDGET_MODEL = "protenix-v2"
# fkg is ~130 tokens, too small for the trimul T1 path and most grid-derived chunk choices to engage.
# So the leg also folds the size ladder's 512-token input at the native grid and at every other real
# part grid of the same chunk regime, and those digests must agree. The regime is the line
# tenstorrent._apply_grid_thresholds draws (fewer than 11x10 cores retunes every chunk size for
# Wormhole's L1), so a grid across it takes different chunk widths by design: 8x8 forced on a
# Blackhole card folded cdk2x2_512 differently from native (0.07-0.36 A on 9TY2_512, the same split
# on v0.21.0 with every lever off), and no Blackhole part runs 8x8. A card-dependent fold within one
# regime (p150a 13x10 vs p300c 11x10, Galaxy 8x9 vs n300 8x8) is what this half catches.
L1_BUDGET_WIDE_DATA = REPO_ROOT / "perf" / "size512" / "fixtures" / "cdk2x2_512.yaml"
# --- nesso1 correctness leg ------------------------------------------------------
# Nesso-1 folds nothing, so it cannot join MODELS: there is no structure to Kabsch and no
# TM to score. Its output is eleven scalars, and the only comparison available is against
# the torch reference, which is bit-exact against upstream. The arm delegates to
# scripts/nesso1_port/device_parity.py — the harness the port already validated with —
# the same way the opendde-abag leg delegates its DockQ to scripts/opendde_dockq.py.
# The floors live in that script, next to the measurement, so a hand run and the gate
# report the same verdict.
#
# The arm scored is the one that ships: `tt-bio affinity` defaults to a bf16 trunk and
# fp32 affinity stacks. Do not score bf16/bf16 — it is 3.17 rather than 3.43 on X_over_R
# and nobody runs it.
NESSO1_PARITY = REPO_ROOT / "scripts" / "nesso1_port" / "device_parity.py"
NESSO1_FIXTURE = REPO_ROOT / "scripts" / "nesso1_port" / "parity_artifacts" / "tyr48"
NESSO1_TRUNK, NESSO1_AFFINITY = "bf16", "fp32"
NESSO1_REPEATS = 3
# ~2-3 min: a CPU torch reference at 61 tokens is 8.5 s, three device repeats are ~1 s
# each, and the rest is the weight load.
NESSO1_TIMEOUT_S = 1800

# PXDesign design leg. PXDesign is a binder-design pipeline, so it has no row in MODELS (folds of
# 7ROA scored by CA-RMSD/TM against a ground truth) and none in SIZE_LADDER_MODELS -- neither holds
# a design model. Same shape as the BoltzGen designability leg: run the shipped CLI path, parse
# every CIF strictly, then score the one end-to-end number the model actually makes a claim about.
#
# That number is the conditioned-token fit RMSD. PXDesign sees a 64-bin DISTOGRAM of the target and
# nothing else about its coordinates, so a correct run reproduces the target's own fold while the
# binder is free, and a broken conditioning path (wrong embedding row, wrong bin edges, a leaked
# binder placeholder) lands in the tens of angstroms. Nothing else in the pipeline complains about
# any of those, which is what makes it the right gate rather than a nicety.
PXDESIGN_SPEC = REPO_ROOT / "tests" / "fixtures" / "pxdesign" / "PDL1.yaml"
PXDESIGN_N_STEP = 20        # steps change how often a site is reached, not which; keeps the leg short
PXDESIGN_SEED = 0
PXDESIGN_NUM_DESIGNS = 1
# Floor, not a target: catch a gross conditioning failure, the same philosophy as the MODELS floors.
# Measured 2026-08-23 on qb2 card 0 (Blackhole p300c) through the shipped CLI path at n_step=20,
# seed 0: 4.909 A over the 116 conditioned tokens of the 196-token PD-L1 fixture. The floor is 3x
# that. Generous on purpose -- the failure this catches is a BROKEN CONDITIONING PATH, which lands
# in the tens of angstroms, not a design that is a little worse. 20 steps is a smoke, not
# production quality: upstream uses 400, so this says the conditioning works, not that the binder
# is good.
PXDESIGN_MAX_FIT_RMSD = 15.0
PXDESIGN_FIT_RMSD_MEASURED = 4.909
# Bit-exactness evidence, REPORTED rather than gated. A coordinate digest is card- and
# arch-specific the way af2ig-trunk-device's floor is, so making release success turn on equality
# here would fail a release host for having different silicon rather than for a defect.
# Recorded alongside the floor above and reproduced across three runs of the leg.
PXDESIGN_STRUCTURE_SHA16 = "64af2cbc286012b9"

# --- rf3 997 aa accuracy leg ---------------------------------------------------
# Named for the size-ladder rung it sits on (1024 aa); the fixture is 7EIP at 997
# residues, the largest real target on that rung and deliberately not a multiple of 32.
#
# The MODELS row above gates rf3 on 7ROA, 117 aa. Nothing else here reads RF3's accuracy
# at the length a customer target actually has, and the defects that hide at length are
# size-specific by construction: a token axis that stops bucketing to 32, an L1 gate
# fitted at 512 aa that goes dark above 640, a fused-SDPA chunk that declines off-lattice.
# None of them touch 117 aa. The size-ladder arm already watches perf across four rungs;
# this is the accuracy half of the same idea, at one rung.
#
# It gates the CRYSTAL reading: the device fold's CA-RMSD to the deposited 7EIP structure.
# Not X (device vs reference), which is the accuracy cell's headline number, because X
# needs the reference half and therefore moves when the reference cache is regenerated on
# another backend -- a release that fails because the reference moved fails for the wrong
# reason. The crystal does not move.
#
# Reuses scripts/rf3_port/accuracy_cell.py, the harness the anchor was measured with, run
# as a subprocess the way the nesso1 leg delegates to its own parity harness: it opens a
# device context and this process must stay free for the arms after it. The reference
# coordinates come from the cache committed next to the cell, so the leg computes no
# reference and needs no GPU; it pays one device rollout.
RF3_1024AA_CELL = REPO_ROOT / "scripts" / "rf3_port" / "accuracy_cell.py"
RF3_1024AA_FIXTURE = "7eip_997"
RF3_1024AA_REF_CACHE = (REPO_ROOT / "perf" / "rf3" / "results"
                        / f"accuracy_{RF3_1024AA_FIXTURE}")
# One seed. The cell's five-seed run spread 1.7362-2.1523 A device-vs-crystal, a 0.42 A
# band under a 4.0 A floor, so seeds two through five buy nothing a floor can read and
# cost another device rollout each.
RF3_1024AA_SEED = 0
# Floor = ~2x measured, the same discipline every MODELS floor uses (boltz2 1.55 -> 3.0,
# openfold3 1.775 -> 3.5, rf3/7ROA 1.238 -> 3.0). Measured 1.9687 A at seed 0
# (perf/rf3/results/a0_7eip997.json) through the shipped arm: 10 recycles, RF3's own 50
# sampling steps, one diffusion sample, HiFi4 + fp32_dest_acc + packer_l1_acc, the MSA
# committed with the fixture. Catches a gross size-specific accuracy failure, not a fold
# that is slightly worse.
RF3_1024AA_MAX_XTAL_A = 4.0
RF3_1024AA_XTAL_MEASURED = 1.9687
# The leg measured 407 s end to end on qb2 card 3 with three other gate legs sharing the
# host: 23 s featurize, 368 s device rollout, the rest the reference checkpoint load the
# cell does before it knows whether it needs a reference. The same rollout measured 210 s
# on an uncontended host, so a release host should see ~4 min. Same 1800 s bound the fold
# legs carry, env-tunable for the same reason.
# The warm-worker leg (scripts/rf3_port/warm_cell.py): a mixed-size queue in ONE process, because
# every other rf3 leg folds one input in a fresh process and production does not. The sizes are the
# size ladder's cdk2x2 fixtures, at least one in every bucket production jobs fail in, up to 1568
# (tt_bio.size_limits refuses rf3 above 1600 on Wormhole). The largest comes last, so it folds
# against everything the earlier shapes left resident, the state a large job meets on a serving
# worker.
RF3_WARM_CELL = REPO_ROOT / "scripts" / "rf3_port" / "warm_cell.py"
RF3_WARM_SIZES = (640, 256, 896, 512, 768, 1088, 1536, 1568)
RF3_WARM_MAX_REPEAT_A = 1.0
RF3_WARM_TIMEOUT_S = int(os.environ.get("RELEASE_GATE_RF3_WARM_TIMEOUT", "2400"))
RF3_1024AA_TIMEOUT_S = int(os.environ.get("RELEASE_GATE_RF3_1024AA_TIMEOUT", "1800"))
# The chip is opened the way a warm serving worker leaves it, not fresh. A JapanFold worker opens
# its chip once, for whichever model it served first, and rf3 then folds inside that open
# (tt_bio/worker.py reopens only a chip with no trace region at all). The largest region a served
# model reserves is AF2-IG's "af2" capture, 240 MiB on both archs, so that is the least DRAM a user's
# rf3 fold can be left with. The leg used to open with no region, more DRAM than any serving chip
# has, and passed 0.54-0.56 while users at 769-1582 tokens ran out of device memory
# (state/gate-adequacy fieldfail-rf3).
RF3_1024AA_SERVING_CAPTURE = "af2"

# --- OpenDDE v2 on protein + dsDNA, 592 tokens -------------------------------------------
# opendde-v2 is the only served fold model with no accuracy leg anywhere in the gate. It was
# exempted everywhere (SIZE_LADDER_EXEMPT below, perf_regression.SPECS_EXEMPT,
# ux_regression) on the grounds that its checkpoint is not public, and that is true of the
# public trees -- but the Wormhole galaxies that SERVE it carry the weights, so on the
# serving hardware the exemption was costing coverage nobody was choosing to give up:
# 5665 predict jobs in 30 days, 2.1 % of them failing, graded by nothing.
#
# The target is PDB 1A3Q, the NF-kappa-B p52 homodimer on its kappaB site: 2 x 285 aa plus an
# 11 bp duplex, 592 tokens. Three things at once, which is why this is one leg and not three:
#   accuracy -- CA-RMSD/TM of the confidence-selected fold to the deposited structure,
#               scored by tests/test_structure.py, the harness every fold leg uses;
#   size     -- 592 tokens, where users run, against 117 aa for the shared target;
#   the field failure -- production jobs run out of device memory on nucleic-acid inputs
#               between 513 and 768 tokens while every all-protein leg passes. A fold that
#               cannot allocate is a FAIL here, so the leg reproduces it.
# The chip is opened the way a serving worker leaves it (RF3_1024AA_SERVING_CAPTURE, see
# there): a leg that opens a chip with no trace region has more DRAM than any user's fold.
OPENDDE_V2_DSDNA_DATA = REPO_ROOT / "examples" / "1a3q.yaml"
OPENDDE_V2_DSDNA_NAME = OPENDDE_V2_DSDNA_DATA.stem  # ground truth: ground_truth_structures/1a3q.cif
# opendde's own floor on the shared target, unchanged: both run the same OpenDDE trunk and
# diffusion head, and a floor is this gate's gross-failure catch, not a per-target target.
# Re-anchor it to ~2x measured (the discipline every other floor here follows) once this leg
# has a recorded reading on the serving card.
OPENDDE_V2_DSDNA_FLOOR = MODELS["opendde"]

DEFAULT_ARMS = ("boltzgen", "rfd3", "opendde-abag", "capacity",
                "l1-budget", "batch-position", "nesso1", "pxdesign",
                "rf3-1024aa", "rf3-warm", "rfd3-fusion", "opendde-v2-dsdna")


def default_arms() -> list:
    """Every arm a bare `release_gate.py` run would score, in the order it would score them.

    `--list-arms` prints this. A launcher that runs the gate one arm per process -- which is what
    every long gate in this repo does, so a killed arm does not take the passing ones with it --
    otherwise has to hand-copy the list, and a hand-copied list names arms that do not exist. On
    2026-09-19 a C14 gate launcher asked for `openbind-0`, the model's prose name; the argument is
    `openbind`, argparse refused it in 0 s with rc=2, and the run carried what reads like a
    thirteenth arm that in fact never opened a device. Enumerate from here instead.
    """
    return list(MODELS) + list(DEFAULT_ARMS) + ["size-ladder"] + ESMC_DEFAULT

# --- rfd3-fusion: the two size-conditioned RFD3 diffusion fusion levers -----------------------
# Both ship ON and both are bit-exact where they serve, and both decline SILENTLY on a documented
# predicate: region 1 needs the fused softmax kernel to engage at the gathered key width, region 2
# needs the pair Transition's third L1 resident to leave the chunk height alone. A regression that
# quietly stops one from firing costs seconds and raises nothing, which is what this arm is for.
#
# Two fixtures, asserting OPPOSITE things, because the gate's own rfd3 spec is a 120-token binder
# where both levers correctly serve zero -- "census the shipped fold" would fail on correct code.
#   positive leg  perf/dsfix/fixtures/rfd3_R4.json, 685 tokens / 6051 atoms. The size the perf
#                 page's RFD3 row quotes and every R4 number in the fusion programme was measured
#                 on, and the size at which both levers serve.
#   negative leg  the IAI motif scaffold, 40 tokens / 419 atoms. The fixture
#                 scripts/perf_regression.py's rfd3 leg folds, so zero served there is both the
#                 negative control and the proof that docs/perf_baselines.json's three rfd3 rows
#                 describe an unchanged code path. A lever that starts firing outside the shapes
#                 it was proven bit-exact on is a wrong structure, not a slow one.
RFD3_FUSION_R4_SPEC = REPO_ROOT / "perf" / "dsfix" / "fixtures" / "rfd3_R4.json"
RFD3_FUSION_SMALL_SPEC = (REPO_ROOT / "scripts" / "rfd3_port" / "parity_artifacts"
                          / "iai_protein" / "iai_inputs.yaml")
RFD3_FUSION_FLAGS = ("RFD3_SOFTMAX_PV_FUSED", "RFD3_FC1_SPLIT_SILU")
RFD3_FUSION_TIMESTEPS = 4        # the design CLI default; docs/rfd3-design.md calls 4 a smoke run
RFD3_FUSION_TIMEOUT_S = int(os.environ.get("RELEASE_GATE_RFD3_FUSION_TIMEOUT", "1200"))
# The two clauses that pin the SITE and not just the count. Region 1 must decline at the ungathered
# key width and must NEVER decline at the gathered one -- "it declined at this size" and "it served
# a different site of the same fold" are otherwise indistinguishable. Region 2 must decline on
# exactly one clause: at hidden=256 all eleven chunks take a pinned config, which is why its served
# count is eleven times the serving count and not less.
# Both levers ship OFF: the R4 re-fold of 2026-08-28 (perf/p132/both_ab_R4_refold.json) cleared
# the 1.05x ratio line but not its conservative tie-break, so the pre-registered rule held the
# default. The arm therefore turns both flags on for its own two folds rather than reading the
# shipped default. What it gates is the decline predicate, which is what rots: the guards decide
# where each lever is bit-exact, they are what a future fold A/B will be run against, and a
# regression in one of them is silent either way. When the defaults do ship on, drop this and let
# `resolved` gate the default as well. A flag already set in the environment WINS over this, so
# `RFD3_SOFTMAX_PV_FUSED=0 release_gate.py --model rfd3-fusion` is the arm's own negative control
# and must fail (`negative-control-must-break-what-check-reads`).
# Since RFD3_ATOM_SDPA and RFD3_DIT_SDPA ship on, no R4 attention reaches the softmax + PV pair at
# all: both sites run fused SDPA, so region 1 censuses 0 served and 0 declined (rel-f477095f6). The
# guard still decides every fold run with either SDPA lever off, so the arm turns both off for its
# own folds and keeps gating the predicate where it still runs. RFD3_PAIR_WS (on since 14db1c230)
# takes every rank-4 pair Transition ahead of the row-chunked path, so region 4 read 0 served and
# 0 declined on every gate from 50bcbd42c; the arm turns it off for the same reason.
# RFD3_SPARSE_ATOM_SDPA_V4 (on by default on Blackhole since 27a1d24ee) takes the 6080-key atom
# attention ahead of the softmax + PV pair the same way, so on Blackhole region 1 read 0 served at
# key 6080 and failed as "dark" on rel-e6cb5eddb and rel-146231960 while Wormhole passed. Off here
# for the same reason; the PV guard still decides every fold run with it off and every Wormhole fold.
RFD3_FUSION_ENV = {"RFD3_SOFTMAX_PV_FUSED": "1", "RFD3_FC1_SPLIT_SILU": "1",
                   "RFD3_ATOM_SDPA": "0", "RFD3_DIT_SDPA": "0", "RFD3_PAIR_WS": "0",
                   "RFD3_SPARSE_ATOM_SDPA_V4": "0"}
RFD3_FUSION_PV_DECLINE = "softmax kernel does not engage at this shape @ key 704"
RFD3_FUSION_PV_SERVED_KEY = "@ key 6080"
RFD3_FUSION_FC1_DECLINE = "tensor_rows=685 w=704 hidden=512 chunk-height-would-move 64->63"

L1_BUDGET_STEPS = 200
# The width measured to fit at the issue-#11 call shape on a 110-core grid: the
# clash-and-narrow fold lands here, so a fold pinned here from the start is the
# same computation without the interrupted attempt.
L1_BUDGET_CAP = 128

# --- batch-position leg --------------------------------------------------------
# 0.6.5 fixed a defect every other leg is structurally blind to: three byte-identical
# Boltz-2 affinity targets folded by ONE worker scored 0.648724 / 0.722511 / 0.687149,
# differing only by their position in the batch. Unseeded RDKit ETKDG redrew the ligand
# conformer on every parse, and the affinity checkpoint's lazy load advanced the RNG the
# first target's diffusion drew from. Every other leg folds a single target per process,
# so a per-position difference has nothing to differ from and cannot be seen.
# The arm folds N identical targets plus one genuinely different one in a single
# process. The identical ones must agree exactly; the different one must NOT, so the
# arm cannot pass by everything collapsing to a constant.
BATCH_POSITION_SCRIPT = REPO_ROOT / "scripts" / "boltz2_affinity_batch_position_repro.py"
BATCH_POSITION_N = 3
BATCH_POSITION_AA = 256
BATCH_POSITION_EXTRA_AA = 200
# The fields that must be position-independent: the structure the ligand conformer
# feeds, and both affinity heads.
BATCH_POSITION_FIELDS = ("coords", "affinity_pred_value", "affinity_probability_binary")


def _sampling_steps(model: str) -> int:
    """Requested diffusion steps for one model's gate fold (see SAMPLING_STEPS_BY_MODEL)."""
    return SAMPLING_STEPS_BY_MODEL.get(model, SAMPLING_STEPS)


def _steps_label(models) -> str:
    """The step count for a summary header over a table of models: one number when they all
    folded at the same one, "200 (rf3 50)" when they did not. A single number printed over a
    table where one row used another one is how a summary stops matching its own run."""
    counts = {m: _sampling_steps(m) for m in models}
    if len(set(counts.values())) <= 1:
        return str(next(iter(counts.values()), SAMPLING_STEPS))
    odd = ", ".join(f"{m} {c}" for m, c in counts.items() if c != SAMPLING_STEPS)
    return f"{SAMPLING_STEPS} ({odd})"


def _msa_args(model: str) -> list:
    """MSA source for one model's gate fold — the way that model is ACTUALLY used.

    ``tt_bio.main.MSA_DEFAULT_MODELS`` is the source of truth for which models resolve an MSA
    by default (boltz2 / protenix-v2 / openfold3 / openbind / opendde / opendde-abag): those fold
    with an offline cached-a3m dir if RELEASE_GATE_MSA_DIR is set, otherwise the ColabFold
    server (bounded by FOLD_TIMEOUT_S — see RELEASING.md). esmfold2 is single-sequence with an optional MSA and
    esmfold2-fast ships no MSA encoder at all, so both fold single-sequence here: gating a
    config no user reaches by default leaves the default path untested. esmfold2's optional
    MSA-conditioned trunk keeps its own coverage in tests/test_esmfold2.py::test_msa_encoder
    (on-device MSAEncoder parity, run by RELEASING.md's pytest step)."""
    from tt_bio.main import MSA_DEFAULT_MODELS
    if model not in MSA_DEFAULT_MODELS:
        return []
    if not MSA_DIR:
        return ["--use_msa_server"]
    # The gate hosts have no route to api.colabfold.com, so a cache miss must fail with the
    # missing hash printed, not retry a dead endpoint five times per chain and then die deep
    # in the fold with a verdict that reads like a missed accuracy floor.
    return ["--msa_dir", MSA_DIR, "--msa_cache_only"]


#: Third-party scorers that only the GATE needs, keyed by the arm that needs one. These are
#: deliberately not project runtime dependencies -- scripts/opendde_dockq.py says so itself,
#: "installed as an eval-time requirement into the run venv" -- so nothing in the install path
#: puts them there and, before this check, nothing noticed when they were gone.
#: (module, pin, user, interpreter). The interpreter is the one that will actually import the
#: module at scoring time: opendde-abag shells its DockQ out to OPENDDE_DOCKQ_PYTHON, so checking
#: the gate's own venv would answer a question nobody asked. None means the gate's own.
_EVAL_SCORERS = {
    "opendde-abag": ("DockQ.DockQ", "DockQ==2.1.3", "scripts/opendde_dockq.py",
                     OPENDDE_DOCKQ_PYTHON),
}


def _preflight_eval_scorers(models: list) -> None:
    """Fail before any device work if an arm's scorer cannot be imported.

    The same failure class _preflight_msa_cache below was written for, and it recurred on
    2026-09-18 in a different costume. The opendde-abag arm folded 1ahw_abag successfully --
    "1 ok, 0 failed", 348.5 s of device time -- and then died on `from DockQ.DockQ import ...`.
    The gate rendered that as "GATE FAIL - opendde-abag missed parse or the DockQ floor". The
    model was fine, no DockQ was ever computed, and the red arm sat on the critical path of a
    merge decision. An absent pip package must cost a second at startup, not six minutes of
    device time and a verdict that names a floor nobody evaluated.

    The check must interrogate the interpreter that will do the importing, which is not always
    this one. opendde-abag delegates its DockQ to OPENDDE_DOCKQ_PYTHON precisely so a host can
    keep the scorer out of the gate venv, so an in-process import would fail that supported
    configuration at startup and pass the one it cannot score.
    """
    import importlib

    missing = []
    for arm, entry in sorted(_EVAL_SCORERS.items()):
        mod, pin, user = entry[0], entry[1], entry[2]
        interp = (entry[3] if len(entry) > 3 else None) or sys.executable
        if arm not in models:
            continue
        # Same PATH, not same realpath. A venv's bin/python is a symlink to the base
        # interpreter, so two DIFFERENT venvs both resolve to /usr/bin/python3.12 and a
        # realpath comparison calls them the same environment. That made this preflight take
        # the in-process branch for a delegated scorer and report the gate venv's
        # ModuleNotFoundError against the OTHER interpreter's path -- refusing, at startup,
        # exactly the configuration the docstring above says it exists to support
        # (verified on qb2: /home/ttuser/dockqenv/bin/python imports DockQ 2.1.3 fine and the
        # gate refused it). An interpreter is its sys.prefix, not its argv[0] inode.
        if os.path.abspath(interp) == os.path.abspath(sys.executable):
            try:
                importlib.import_module(mod)
            except Exception as exc:
                missing.append(f"  {arm}: {user} needs `{mod}` ({pin}) in {interp} -- "
                               f"{type(exc).__name__}: {exc}")
            continue
        try:
            r = subprocess.run([interp, "-c", f"import {mod}"], capture_output=True, text=True,
                               timeout=120)
        except Exception as exc:
            missing.append(f"  {arm}: {user} delegates `{mod}` ({pin}) to {interp}, which will "
                           f"not run -- {type(exc).__name__}: {exc}")
            continue
        if r.returncode != 0:
            why = (r.stderr or r.stdout or "").strip().splitlines()
            missing.append(f"  {arm}: {user} needs `{mod}` ({pin}) in {interp} -- "
                           f"{why[-1] if why else f'exited {r.returncode}'}")
    if missing:
        sys.exit("release gate: an eval-time scorer is not importable, so its arm could only "
                 "produce a FAIL that measures nothing.\n" + "\n".join(missing) +
                 f"\n\nInstall it into the interpreter named above (this gate runs "
                 f"{sys.executable}), or deselect the arm with --models. Checked before any "
                 f"device work on purpose.")


#: Where tests/esmc_reference.py looks when ESM_ROOT is unset. Kept in step with it deliberately:
#: the gate used to hard-require the variable while the harness it guards already had this
#: fallback, so the gate refused a configuration that would have worked.
ESM_ROOT_DEFAULT = "/home/ttuser/esm"


def _resolve_esm_root():
    """(path, provenance) for the esm clone, resolved the way the harness resolves it.

    Returns (None, reason) when neither the variable nor the default is a directory. The gate must
    not be stricter than tests/esmc_reference.py: that file reads
    os.environ.get("ESM_ROOT", ESM_ROOT_DEFAULT), so on a box where the clone sits at the default
    path the leg runs fine with the variable unset -- which is the case on qb2, where the gate
    nonetheless exited on a missing ESM_ROOT after 3h36m of folding.
    """
    env = os.environ.get("ESM_ROOT")
    if env:
        return env, "from ESM_ROOT"
    if Path(ESM_ROOT_DEFAULT).is_dir():
        return ESM_ROOT_DEFAULT, "tests/esmc_reference.py default"
    return None, "neither ESM_ROOT nor the harness default exists"


def _preflight_esmc_root(esmc_models: list) -> None:
    """Fail before any device work if the ESMC leg has no esm clone to score against.

    Same class as the two preflights around it, and the most expensive instance of it: this
    check used to be the LAST statement in main(), so on 2026-09-18 a full default-set run
    folded for 3h36m and then exited on a one-line env precondition. Its sys.exit also threw
    away every arm's verdict and the _CONTENDED notice printed after it, so the run's actual
    results -- including two red ladder rows that needed adjudicating -- were reported as a
    bare missing-variable message.
    """
    if not esmc_models:
        return
    root, where = _resolve_esm_root()
    if not root:
        sys.exit(f"release gate: the ESMC parity leg ({', '.join(esmc_models)}) has no esm clone. "
                 f"tests/esmc_reference.py imports its golden from ESM_ROOT, default "
                 f"{ESM_ROOT_DEFAULT}, and neither is a directory here.\n"
                 f"Set ESM_ROOT, or deselect the leg with --models. Checked before any device "
                 f"work on purpose: this used to be found after the whole gate had folded.")
    if not Path(root).is_dir():
        sys.exit(f"release gate: ESM_ROOT={root} ({where}) is not a directory, so the ESMC parity "
                 f"leg ({', '.join(esmc_models)}) could only produce a FAIL that measures nothing.")


def _preflight_scored_package() -> None:
    """Say which tt_bio this run actually imported, before any arm folds.

    The gate resolves tt_bio through the installed dist on purpose (see the import block at
    the top of this file). On a host whose venv holds an EDITABLE install of a shared
    checkout, that means a gate launched from a git worktree scores the shared checkout and
    not the branch it was launched in -- the resolution is by design, its invisibility was
    not. On qb2, /home/ttuser/tt-bio-dev/env is editable against /home/ttuser/tt-bio-dev, so
    `cd <worktree> && $PY scripts/release_gate.py` imports <shared>/tt_bio: sys.path[0] is
    the SCRIPT's directory (scripts/), never the cwd, so the worktree is not on the path at
    all. Set PYTHONPATH=<worktree> to score the branch.

    This cost a real verdict. c13-land-first's 14-arm green gate (2026-09-18) was launched
    that way and scored /home/ttuser/tt-bio-dev at 480ae2dfe -- a tree containing no
    _B2_DIT_COND_HOIST line at all -- while its own launcher printed the flag block it
    grepped out of the worktree beside it. A banner that reads a file on disk is not evidence
    about the file the gate imported, and the two differed silently.

    Printed at startup rather than in a summary, deliberately. A gate that dies mid-ladder
    never reaches its epilogue, and the run that most needs this line is the one that dies.
    """
    try:
        import tt_bio
        package = Path(tt_bio.__file__).resolve().parent
    except Exception as e:                       # pragma: no cover - import is proven by now
        print(f"[release-gate] WARNING: cannot resolve the tt_bio it is scoring: "
              f"{type(e).__name__}: {e}", flush=True)
        return

    where = package.parent
    try:
        commit = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                         cwd=where, text=True, timeout=5,
                                         stderr=subprocess.DEVNULL).strip()
    except Exception:
        commit = "unknown"
    print(f"[release-gate] scoring tt_bio from {package} (commit {commit})", flush=True)

    if package != (REPO_ROOT / "tt_bio").resolve():
        print(f"[release-gate] WARNING: that is NOT the checkout this gate was launched from.\n"
              f"[release-gate]   launched from : {REPO_ROOT} (commit {_repo_commit()})\n"
              f"[release-gate]   scoring       : {where} (commit {commit})\n"
              f"[release-gate] Every verdict below describes the scoring tree. To score the\n"
              f"[release-gate] checkout instead, re-run with PYTHONPATH={REPO_ROOT}.",
              flush=True)


def _preflight_msa_cache(models: list) -> None:
    """Fail before any device work if the offline MSA dir cannot serve a target it will fold.

    A missing a3m does not surface as a missing-input error. The fold falls through to
    colabfold_search, which is not installed on the gate hosts, so the leg dies with
    "colabfold_search not found" and the summary reads as a missed accuracy floor: an hour
    into the run, on an arm whose numbers were never computed. That is how a
    seeded-for-7ROA-only RELEASE_GATE_MSA_DIR failed the opendde-abag arm on the first
    v0.6.4 gate run. Keyed off MSA_DEFAULT_MODELS, the same source of truth _msa_args uses,
    so the check cannot drift from what the folds actually request.
    """
    if not MSA_DIR:
        return
    import yaml
    from tt_bio.main import MSA_DEFAULT_MODELS

    targets = []
    if any(m in MODELS and m in MSA_DEFAULT_MODELS for m in models):
        targets.append(DATA)
    if "opendde-abag" in models:
        targets.append(OPENDDE_ABAG_DATA)
    if "opendde-v2-dsdna" in models:
        targets.append(OPENDDE_V2_DSDNA_DATA)

    from tt_bio.cache import cached, seq_hash

    missing = []
    for path in targets:
        if not path.exists():
            continue
        doc = yaml.safe_load(path.read_text()) or {}
        for entry in doc.get("sequences") or []:
            prot = entry.get("protein") if isinstance(entry, dict) else None
            seq = (prot or {}).get("sequence")
            if not seq:
                continue
            a3m = Path(MSA_DIR) / f"{seq_hash(seq)}.a3m"
            if not cached(a3m):
                cid = (prot or {}).get("id", "?")
                missing.append(f"{path.name} chain {cid} ({len(seq)} aa) -> {a3m}")
    if missing:
        sys.exit(
            f"RELEASE_GATE_MSA_DIR={MSA_DIR} cannot serve every MSA-dependent gate target.\n"
            "Missing cached a3m (the file name is sha256(sequence)[:16]):\n  "
            + "\n  ".join(missing)
            + "\nSeed them, or unset RELEASE_GATE_MSA_DIR to fold against the ColabFold "
              "server. See RELEASING.md."
        )


def _kill_group(proc) -> None:
    """Kill the whole process group of a timed-out child started with start_new_session.

    start_new_session makes the child a session/group leader, so its pgid is its pid.
    Escalate unconditionally: the direct child exiting is NOT evidence the group is clear.
    predict folds inside a multiprocessing spawn grandchild that survives SIGTERM while
    still holding /dev/tenstorrent/N, and breaking out of the escalation as soon as
    proc.wait() returned left exactly that orphan behind (2026-08-22: one hung 640 aa fold
    reparented a spawn child to init, and the two following legs both failed with
    "device-open failure: the card is leased by another process or wedged" — one hang
    cascading into spurious failures). The same shape covers the DockQ leg, whose
    OPENDDE_DOCKQ_PYTHON is a wrapper script on some hosts: killing only the wrapper leaves
    the interpreter it exec'd running.
    """
    import signal
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(proc.pid, sig)
        except Exception:
            pass              # group already gone; still send the next signal
        try:
            proc.wait(timeout=10)
        except Exception:
            pass


#: Legs whose subprocess exited on the device-contention code. Collected centrally in
#: _run_fold rather than threaded through each arm's row: every arm renders a non-zero rc as its
#: own accuracy verdict ("missed the ground-truth floor", "drifted run to run"), and a leg that
#: never opened the card has no verdict to render. Reported once, before the final result.
_CONTENDED: list = []


def _contended(row) -> bool:
    """True if this leg's subprocess exited on the device-contention code, i.e. it never opened
    the card and carries no measurement.

    Every harness in this file surfaces the child's code into `error` as "... exited <rc>", so one
    read covers them all. _CONTENDED above already collects these for the run-end epilogue, but
    that epilogue only prints when the whole gate completes, and the run that most needs the
    caveat is the one that dies partway: on 2026-09-18 a c13-land-first gate died mid-size-ladder
    with three legs contended, so the reader saw "missed parse or the DockQ floor" and no
    correction at all. The caveat has to be at the verdict, not after it."""
    m = re.search(r"\bexited (\d+)\b", (row or {}).get("error") or "")
    return bool(m) and int(m.group(1)) == CONTENDED_EXIT_CODE


def _verdict(row) -> str:
    """The per-row result cell, shared by every leg so contention reads the same everywhere."""
    if row.get("skipped"):
        return f"SKIP ({row['skipped']})"
    if row.get("gate"):
        return "PASS"
    if _contended(row):
        return f"BLOCKED ({row['error']} -- never opened the card, nothing scored)"
    return f"FAIL ({row['error']})" if row.get("error") else "FAIL"


def _gate_line(rows, passed: str, failed: str, what: str) -> str:
    """The leg's headline. Where nothing ran the answer is BLOCKED, not FAIL: every `failed`
    string in this file names an accuracy floor, and a floor that was never evaluated must not be
    reported as missed."""
    rows = [rows] if isinstance(rows, dict) else list(rows)
    if all(r.get("gate") for r in rows):
        return passed
    if all(r.get("gate") or _contended(r) for r in rows):
        return (f"GATE BLOCKED — {what} never opened a device: a co-tenant held the card, so "
                f"nothing was scored.\nThis is not an accuracy result. Grep DeviceInUseError "
                f"above for the holder, then re-run uncontended.")
    return failed


# Where an arm's verdict is written the moment it is decided. Not committed: it is a
# property of one host's runs, not of the tree. See scripts/gate_journal.py for why.
GATE_JOURNAL = REPO_ROOT / "perf" / "gate_journal" / "journal.jsonl"
_JOURNAL_PATH = None   # set by main(); None disables journalling
_JOURNAL_KEY = {}
_ARM_MEMBERS = {}      # arm -> the --model values this run's leg scores under one verdict


def _headline(arm: str, line: str) -> None:
    """Print a leg's verdict line and record it against this run's key.

    Every leg ends here, so this is the one place that knows an arm has decided. Writing it
    down now is what lets the next run skip the arm instead of re-folding it: two of today's
    three gate runs on qb2 died to a host hard-reset with passing arms behind them.
    """
    print(line)
    verdict = gate_journal.verdict_of(line)
    if _JOURNAL_PATH is not None and verdict is not None:
        gate_journal.append(_JOURNAL_PATH, _JOURNAL_KEY, arm, verdict, line,
                            members=_ARM_MEMBERS.get(arm, [arm]))


def _arm_members(arm: str, models, size_ladder_models=None) -> list:
    """What an arm's single verdict actually covers, for the resume's subset test.

    Ten arms are their own name. Three are not. The fold leg scores every model in MODELS in
    one table under one headline and the ESMC leg does the same for its models, so a resume
    has to know that or a run recorded with `--model boltz2` would discharge the fold arm for
    a later run that asked for all five.

    size-ladder is the third, and it was missing. One `--model size-ladder` value stands for
    nine per-model ladders, and `--size-ladder-models boltz2` scores exactly one of them while
    printing the same "GATE PASS - lever census and scaling exponents" headline. So a one-model
    debug run journalled `members=["size-ladder"]`, and the next `--resume` discharged the whole
    nine-model arm on the strength of it -- ~2h45m of device time skipped for 8 min that ran.
    This is the same defect as the `ingest()` members bug fixed on 2026-09-19 and the same shape
    as a partial verdict read as a whole one: the record did not describe what was scored.
    Namespacing the members (`size-ladder:<model>`) keeps them from colliding with --model
    values, and a record written before this existed carries `["size-ladder"]`, which is not a
    superset of any of them, so it refuses rather than resumes. Refusing costs a re-run; the
    other direction ships an unrun arm inside a green gate.
    """
    if arm == "fold-models":
        return sorted(m for m in models if m in MODELS)
    if arm == "esmc":
        return sorted(m for m in models if m in ESMC_DEFAULT + ESMC_OPT_IN)
    if arm == "size-ladder":
        if arm not in models:
            return []
        return sorted(f"size-ladder:{m}"
                      for m in (size_ladder_models or SIZE_LADDER_MODELS))
    return [arm] if arm in models else []


# What a resume key means by "dirty": the SOURCE that decides an arm's verdict, not the working
# directory. Without a pathspec this asked `git status --porcelain` about the whole tree, and the
# gate writes its own run outputs (boltz2_results_prot/, pxdesign_gate.json, rfd3_gate_designs/, ...)
# into the repo root, so the gate dirtied its own tree. Every arm after the first then journalled
# with dirty=True, and gate_journal.resumable() returns {} for a dirty tree, so --resume could never
# discharge anything. Measured on 2026-09-19: qb2 hard-reset 16:21:00Z with nine arms green and
# nineteen untracked output paths in the tree; all nine were unresumable, and the nineteen were
# output directories with not one tracked source file modified. The crash-resume written for exactly
# that reset had never been able to fire.
_SOURCE_PATHS = ("tt_bio", "scripts", "tests", "pyproject.toml")


def _repo_dirty() -> bool:
    """Is the source that determines an arm's verdict different from its commit?

    Scoped to _SOURCE_PATHS deliberately. An untracked results directory does not change what an
    arm scores, so counting it loses the resume; an edit under tt_bio/ or scripts/ does, so it must
    still refuse. Untracked files inside those paths count too (no --untracked-files=no here): a
    stray module under tt_bio/ can shadow a real one, which is a source change by any other name.
    """
    try:
        return bool(subprocess.check_output(["git", "status", "--porcelain", "--"]
                                            + list(_SOURCE_PATHS),
                                            cwd=REPO_ROOT, text=True, timeout=10).strip())
    except Exception:
        return True   # cannot prove it is clean, so it is not resumable


def _run_key(fast: bool, diffusion_trace: bool, host_threads: int | None = None) -> dict:
    """Everything that changes what an arm would score. See gate_journal.KEY_FIELDS."""
    try:
        card_type = _size_ladder_card_type()
    except Exception:
        card_type = "unknown"
    try:
        import tt_bio
        package = str(Path(tt_bio.__file__).resolve().parent)
    except Exception:
        package = "unknown"
    return {"commit": _repo_commit(), "dirty": _repo_dirty(), "host": socket.gethostname(),
            "card_type": card_type, "fast": bool(fast),
            "diffusion_trace": bool(diffusion_trace), "host_threads": host_threads,
            "package": package}


def _resume_plan(journal: Path, key: dict, models: list):
    """(arms discharged by an earlier identical run, models this run still has to score)."""
    resumed, remaining = {}, list(models)
    for arm, rec in sorted(gate_journal.resumable(journal, key).items()):
        covers = _arm_members(arm, models)
        if not covers:
            continue
        if not set(covers) <= set(rec.get("members") or [arm]):
            continue          # that run scored fewer models than this one is asking for
        resumed[arm] = rec
        # `m != arm` because an arm's members are no longer always --model values: size-ladder
        # covers nine namespaced ladders under the single --model value "size-ladder", and
        # without this the arm would be discharged and then run anyway.
        remaining = [m for m in remaining if m not in covers and m != arm]
    return resumed, remaining


def _release_driver_device():
    """Drop any device, and its physical-card lease, that this DRIVER process still holds.

    Two arms run model code IN THIS PROCESS rather than in a subprocess -- pxdesign
    (``ProtenixDesign.design``) and the ESMC parity leg -- so once one of them runs, tt_bio's
    module-level device and its ``CardSetLease`` stay held for the rest of the gate. Every other
    arm folds in a SUBPROCESS, which then finds a live lease under this gate's own holder name at a
    different pid. That is a real co-tenant by the lease's own rule, so the child exits
    CONTENDED_EXIT_CODE without ever opening the card.

    Measured cost of not doing this, gate2 on 2026-09-18: pxdesign passed and took the card, then
    opendde-abag and capacity came back BLOCKED, every model in the size-ladder failed at its
    256 aa warm-up, the run printed "GATE FAIL -- size-ladder drift" for a ladder that never
    folded, and the l1-budget arm's raw ``ttnn.open_device(0)`` blocked at the fd level until its
    600 s timeout killed the gate 49 minutes in. Not one of those was an accuracy result.

    ``run_nesso1``'s docstring already had this right for its own leg ("this process must stay
    free to run the other arms after it"); the in-process arms are the ones that never got it.

    It frees the LEASE, which is all it can free. It does NOT hand the chip back: tt-metal keeps
    the UMD cluster's /dev/tenstorrent fds and its CHIP_IN_USE mutex until the process exits
    (tenstorrent._close_device_locked says so), so a driver that has folded once still wedges the
    next subprocess in futex_wait inside start_device. Measured on 2026-09-18: after cleanup() the
    card was still un-openable and a raw open probe hung 5m39s at 0.5 % CPU. So this is a backstop
    for the lease only. An on-device leg belongs in its OWN process, which is how pxdesign, the one
    leg that ever folded in the driver, is written again.

    Only touches tt_bio.tenstorrent if an arm already imported it: importing it here would open
    nothing, but it would make the gate depend on the module on a host where no arm needs it.
    """
    tt = sys.modules.get("tt_bio.tenstorrent")
    if tt is None:
        return
    try:
        tt.cleanup()
    except Exception as e:
        # A close that failed is the truth -- the card really is still ours. Say so loudly
        # instead of letting the next arm discover it as a mystery co-tenant.
        print(f"[release-gate] WARNING: could not hand the chip back: {type(e).__name__}: {e}",
              flush=True)


def _arm(fn, *a, **kw):
    """Run an arm that may open the chip in this process, then hand the chip back either way."""
    try:
        return fn(*a, **kw)
    finally:
        _release_driver_device()


def _run_fold(cmd: list, timeout: float, **popen_kw) -> tuple:
    """Run a fold subprocess in its OWN process group; on timeout kill the whole group so a
    hung MSA-server wait or a hung multiprocessing shutdown cannot orphan device-holding
    children (which would wedge the card for later legs). Returns (returncode, timed_out)."""
    _release_driver_device()  # a driver still on the card is this leg's co-tenant
    proc = subprocess.Popen(cmd, start_new_session=True, **popen_kw)
    try:
        rc = proc.wait(timeout=timeout)
    except KeyboardInterrupt:
        # Its own session also hides the fold from the SIGINT that stops this gate (a terminal,
        # or `timeout -s INT` at gate_fanout's leg budget). Leaving it running orphaned a census
        # fold on .107 chip 17 on 2026-10-09, holding the device after the chip's flock was
        # released. Pass the SIGINT on so the fold closes the chip itself, then escalate.
        import signal
        try:
            os.killpg(proc.pid, signal.SIGINT)
            proc.wait(timeout=gate_guard.REAP_GRACE_S)
        except Exception:
            pass
        _kill_group(proc)
        raise
    except subprocess.TimeoutExpired:
        _kill_group(proc)
        # The kill is only half the recovery. A killed fold leaves the card un-reinitialisable,
        # and it is the NEXT leg's device open that kills the HOST, not this leg: qb2 died that
        # way at 17:20:15Z and 20:45:36Z on 2026-09-22, both times logging "Failed to set initial
        # power state: -5" against the killed fold's own card. Exit rather than run on if the card
        # cannot be handed back -- a stopped gate is recoverable and a dead host is not, and it
        # takes every co-tenant's job with it.
        verdict = card_recovery.reset_after_kill(card_recovery.visible_card())
        if verdict != card_recovery.OK:
            raise SystemExit(
                f"release gate stopping: a fold timed out and its card could not be reset "
                f"({verdict}). Opening it again is what hard-resets this host. Free the board "
                f"pair's sibling, run `tt-smi -r`, and resume with --resume.")
        return None, True
    gate_guard.stop_if_stopped_outside(rc)   # a recalled chip: raises, so no next rung or arm starts
    if rc == CONTENDED_EXIT_CODE:
        # Label it by what was run: "-m tt_bio.main predict ..." -> "tt-bio predict", a bare
        # script -> its filename. Legs sharing a CLI collapse to one label, which is fine --
        # the rows above already name them; this line's job is to say the count is not a verdict.
        rest = [str(a) for a in cmd[1:]]
        label = (f"tt-bio {rest[2]}" if rest[:1] == ["-m"] and len(rest) > 2
                 else Path(rest[0]).name if rest else str(cmd[0]))
        _CONTENDED.append(label)
    return rc, False


def _load_structure_harness():
    """Import tests/test_structure.py by path (tests/ is not an installed package)."""
    path = REPO_ROOT / "tests" / "test_structure.py"
    spec = importlib.util.spec_from_file_location("tt_bio_test_structure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_designability_harness():
    """Import scripts/boltzgen_designability.py by path — reuse its _run_design/score,
    do not re-derive the design-pipeline invocation or the scRMSD harvest."""
    path = REPO_ROOT / "scripts" / "boltzgen_designability.py"
    spec = importlib.util.spec_from_file_location("tt_bio_boltzgen_designability", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_esmc_parity_harness():
    """Import scripts/esmc_embed_parity.py by path — reuse its run_esmc_parity +
    tests/esmc_reference.py golden; do not re-derive the ESMC parity harness."""
    path = REPO_ROOT / "scripts" / "esmc_embed_parity.py"
    spec = importlib.util.spec_from_file_location("tt_bio_esmc_embed_parity", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _results_cifs(results_dir: Path, name: str = None) -> list[Path]:
    #: The arm's own target name, not the shared NAME: the opendde-v2-dsdna arm folded 1a3q
    #: cleanly and still read "predict wrote no CIF output" because this glob was pinned to
    #: the default fixture (rel 29500a19b, fanout5). A per-target arm must glob its own name.
    d = results_dir / "structures"
    name = name or NAME
    return sorted(d.glob(f"{name}*.cif")) if d.exists() else []


def _parse_gate(cifs: list[Path], name: str = NAME) -> None:
    """Strict Bio.PDB.MMCIFParser parse of every written sample. Raises on a bad file."""
    from Bio.PDB import MMCIFParser
    from Bio.PDB.PDBExceptions import PDBConstructionWarning

    if not cifs:
        raise FileNotFoundError("predict wrote no CIF output")
    with warnings.catch_warnings():
        warnings.simplefilter("error", PDBConstructionWarning)  # promote writer sloppiness to a failure
        for cif in cifs:
            structure = MMCIFParser(QUIET=True).get_structure(name, str(cif))
            n_atoms = sum(1 for _ in structure.get_atoms())
            if n_atoms == 0:
                raise ValueError(f"{cif.name}: parsed but contains 0 atoms")


def _geom_const(name: str):
    """One measured band constant from the geometry harness, for the summary line."""
    return getattr(_load_geometry_harness(), name)


def _predict_geometry(cifs: list, geom) -> dict:
    """Structural sanity of every delivered predict sample, scored by the geometry harness.

    Reuses ``perf/wh-correctness/check_structure.py`` exactly as the RFD3 design leg does:
    ``geom.chain_geometry`` for the per-chain backbone verdict and ``geom.clashes`` for
    heavy-atom overlap, both with the harness's own measured bands. The only thing decided
    here is the clash allowance (PREDICT_MAX_CLASH_FRAC, see the comment on it) and the
    worst-of-samples reduction. Nothing about protein geometry is re-derived.

    Returns the worst sample's numbers plus every failure line, sample-tagged.
    """
    import gemmi

    fails, in_band, in_band_chain, margin = [], None, None, None
    breaks, clashes, heavy, frac, contact = 0, 0, 0, 0.0, 0.0
    for cif in cifs:
        st = gemmi.read_structure(str(cif))
        st.remove_alternative_conformations()
        st.setup_entities()
        chains, chain_fails, _ = geom.chain_geometry(st)
        # An arm that scores nothing must not report clean. chain_geometry returns no chain
        # for a structure with no polymer carrying two backbone anchors, and every number
        # below then stays at its initial value: in_band None, breaks 0, fails empty, so the
        # leg passes having read no backbone at all. That is the OpenDDE shape one level in --
        # there the gate never called the code, here it calls it and cannot tell a null result
        # from a clean one. A predict leg always delivers a folded polymer, so no chain is a
        # broken sample, not a pass.
        if not chains:
            chain_fails.append("no scoreable polymer chain, geometry scored nothing")
        n_clash, n_heavy, worst = geom.clashes(st)
        f = n_clash / n_heavy if n_heavy else 0.0
        budget = max(geom.CLASH_MAX_ABS, PREDICT_MAX_CLASH_FRAC * n_heavy)
        if n_heavy and n_clash > budget:
            chain_fails.append(f"{n_clash} heavy-atom clashes < {geom.CLASH_DIST} A "
                               f"({f:.2%} of atoms, worst {worst} A, budget {budget:.1f})")
        fails += [f"{cif.name}: {m}" for m in chain_fails]
        for c in chains:
            # Worst by margin to the chain's OWN floor, not by raw fraction. The two floors
            # differ (0.90 protein, 0.85 nucleic), so the smallest fraction is not always the
            # chain in trouble: a protein chain at 0.88 is failing while a nucleic chain at
            # 0.86 is fine, and a plain min() would report the 0.86 and hide the failure.
            floor = (geom.CA_CA_FAIL_FRAC if c["kind"] == "protein" else geom.PP_FAIL_FRAC)
            m = c["in_band_frac"] - floor
            if margin is None or m < margin:
                in_band, margin = c["in_band_frac"], m
                in_band_chain = f"{c['chain']}/{c['kind']}"
            breaks = max(breaks, c["breaks"])
        if f >= frac:
            clashes, heavy, frac, contact = n_clash, n_heavy, f, worst
    return {"in_band": in_band, "in_band_chain": in_band_chain, "breaks": breaks,
            "clashes": clashes, "heavy": heavy, "clash_frac": round(frac, 6),
            "worst_contact": contact, "fails": fails}


def run_model(model: str, harness, keep: bool, data: Path = None, name: str = None,
              thresholds: dict = None, env: dict = None, label: str = None) -> dict:
    """Fold, parse, and ground-truth-score one model. Returns a result row.

    The shared gate target (DATA/NAME/MODELS[model]) is the default. An arm that scores the
    same way on a DIFFERENT target passes its own `data`/`name`/`thresholds` rather than
    growing a second copy of this function: `label` is what the row is called in the summary
    (an arm name, where that differs from the model), and `env` is merged into the fold's
    environment (the serving trace region, for one).
    """
    from tt_bio.main import predict_results_dir_name
    data, name = data or DATA, name or NAME
    thresholds = thresholds or MODELS[model]
    out = RUN_DIR / predict_results_dir_name(model, name)
    if out.exists():
        shutil.rmtree(out)  # never score a stale run if this predict crashes

    cmd = [
        sys.executable, "-m", "tt_bio.main", "predict", str(data),
        "--model", model,
        "--sampling_steps", str(_sampling_steps(model)),
        "--diffusion_samples", str(DIFFUSION_SAMPLES),
        "--seed", str(SEED),
        *_msa_args(model),
        "--out_dir", str(RUN_DIR),
    ] + ((["--fast"] if FAST else [])
          + (["--diffusion_trace"] if (DIFFUSION_TRACE and model == "boltz2") else []))
    print(f"\n{'='*70}\n[{label or model}] folding {data.name} "
          f"({_sampling_steps(model)} steps, {DIFFUSION_SAMPLES} samples)\n{'='*70}",
          flush=True)

    row = {"model": label or model, "seconds": None, "rmsd": None, "tm": None,
           "parse": False, "geom": None, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, FOLD_TIMEOUT_S, cwd=REPO_ROOT,
                              env=({**os.environ, **env} if env else None))
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = (f"predict timed out after {FOLD_TIMEOUT_S}s (flaky MSA server? set "
                        f"RELEASE_GATE_MSA_DIR to a dir with the cached a3m — see RELEASING.md)")
        return row
    if rc != 0:
        row["error"] = f"predict exited {rc}"
        return row

    cifs = _results_cifs(out, name)
    try:
        _parse_gate(cifs, name)
        row["parse"] = True
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row

    # Ground-truth RMSD/TM of the confidence-selected structure (harness reads
    # <model>_results_<NAME>/ and examples/ground_truth_structures/ relative to REPO_ROOT).
    try:
        rmsd, tm = harness.evaluate(name, results_dir=out)  # no thresholds -> returns numbers, never raises
    except Exception as e:
        row["error"] = f"RMSD eval failed: {e}"
        return row
    row["rmsd"], row["tm"] = rmsd, tm

    # Local chemistry, which RMSD/TM cannot see. Same harness, same bands as the design leg.
    try:
        geom = _load_geometry_harness()
        row["geom"] = _predict_geometry(cifs, geom)
    except Exception as e:
        row["error"] = f"geometry scoring failed: {e}"
        return row
    g = row["geom"]
    print(f"[{model}] geometry ({len(cifs)} sample(s), worst): in band {g['in_band']} "
          f"({g['in_band_chain']}), backbone gaps {g['breaks']}, "
          f"clashes {g['clashes']}/{g['heavy']} "
          f"({g['clash_frac']:.4f}, worst contact {g['worst_contact']} A)", flush=True)
    for line in g["fails"]:
        print(f"[{model}]   GEOMETRY FAIL {line}", flush=True)

    th = thresholds
    row["gate"] = (rmsd <= th["max_rmsd"]) and (tm >= th["min_tm"]) and not g["fails"]
    if not row["gate"] and g["fails"]:
        row["error"] = "; ".join(g["fails"])[:300]

    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def run_boltzgen(bg, keep: bool) -> dict:
    """Design, parse, and designability-score BoltzGen. Returns a result row."""
    out = RUN_DIR / "boltzgen_gate_binder"
    if out.exists():
        shutil.rmtree(out)  # never score a stale run if this design run crashes

    print(f"\n{'='*70}\n[boltzgen] designing {BOLTZGEN_SPEC.name} "
          f"({BOLTZGEN_NUM_DESIGNS} designs, {BOLTZGEN_PROTOCOL})\n{'='*70}", flush=True)

    row = {"model": "boltzgen", "seconds": None, "scrmsd_median": None,
           "pass_rate": None, "parse": False, "gate": False, "error": None}
    t0 = time.monotonic()
    try:
        bg._run_design(BOLTZGEN_SPEC, out, BOLTZGEN_NUM_DESIGNS, BOLTZGEN_PROTOCOL,
                       devices=None, budget=BOLTZGEN_NUM_DESIGNS, reuse=False)
    except SystemExit as e:
        row["error"] = str(e)
        return row
    row["seconds"] = time.monotonic() - t0

    cifs = sorted(out.rglob("*.cif"))
    try:
        _parse_gate(cifs, name="boltzgen")
        row["parse"] = True
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row

    # scRMSD self-consistency (harness reads out/aggregate_metrics_*.csv, the
    # isolated-refold column the shipping design_folding step already wrote).
    try:
        res = bg.score(out, sc_threshold=BOLTZGEN_SC_THRESHOLD)
    except SystemExit as e:
        row["error"] = f"designability scoring failed: {e}"
        return row
    row["scrmsd_median"], row["pass_rate"] = res["median"], res["pass_threshold"]
    row["gate"] = res["pass_threshold"] >= BOLTZGEN_MIN_PASS_RATE

    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def _load_geometry_harness():
    """Import perf/wh-correctness/check_structure.py by path — reuse its measured band
    constants and its clash search, do not re-derive protein geometry here. That file is
    the validated structural checker the WH-correctness sweep scores every design with."""
    path = REPO_ROOT / "perf" / "wh-correctness" / "check_structure.py"
    spec = importlib.util.spec_from_file_location("tt_bio_check_structure", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _rfd3_designed_residues() -> set:
    """(chain, res_id) of every designed protein token, from the shipped host featurizer.

    Host-only, no device. The keys are the same ones _write_cif writes the CIF with
    (``_chain_label(asym_id[t])`` and ``residue_index[t]``), so this identifies the designed
    residues in the output file exactly and without relying on residue order.
    """
    import json as _json
    from tt_bio.rfd3.input import InputSpecification
    from tt_bio.rfd3.featurize import featurize, DESIGNED_RESTYPE_IDX
    from tt_bio.rfd3.design import _chain_label

    raw = _json.loads(RFD3_SPEC.read_text())[RFD3_SPEC_ID]
    spec = InputSpecification.from_dict(raw)
    f = featurize(str(REPO_ROOT / spec.input), spec)
    rt = f["restype"]
    rt = rt.argmax(-1) if rt.ndim == 2 else rt
    mask = (rt == DESIGNED_RESTYPE_IDX) & f["is_protein"].bool()
    asym, resid = f["asym_id"].tolist(), f["residue_index"].tolist()
    return {(_chain_label(int(asym[t])), int(resid[t]))
            for t in range(len(rt)) if bool(mask[t])}


def _rfd3_score_cif(cif: Path, designed: set, geom) -> dict:
    """Score one delivered RFD3 CIF over the designed residues only.

    Geometry uses ``geom``'s measured bands (CA_CA_BAND, CA_CA_BREAK, CLASH_DIST) and its
    clash search; the only thing computed here is the restriction to ``designed``, which
    ``geom.chain_geometry`` cannot express (it is chain-level, and the designed residues
    share the target's chain).
    """
    import gemmi
    import numpy as np

    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    cas, resnames = [], []
    for chain in st[0]:
        for res in chain:
            if (chain.name, res.seqid.num) not in designed:
                continue
            a = res.find_atom("CA", "*")
            if a is None:
                continue
            cas.append((res.seqid.num, [a.pos.x, a.pos.y, a.pos.z]))
            resnames.append((res.seqid.num, res.name))
    cas.sort(key=lambda t: t[0])
    resnames.sort(key=lambda t: t[0])
    a = np.asarray([c for _, c in cas])
    if len(a) < 2:
        raise ValueError(f"{cif.name}: found {len(a)} designed CA of {len(designed)} expected")
    d = np.linalg.norm(a[1:] - a[:-1], axis=1)
    lo, hi = geom.CA_CA_BAND
    seq = [geom._one_letter(n) for _, n in resnames]
    n_clash, heavy, worst = geom.clashes(st)
    return {"n_designed": len(a),
            "in_band": round(float(((d >= lo) & (d <= hi)).mean()), 4),
            "step_median": round(float(np.median(d)), 3),
            "breaks": int((d > geom.CA_CA_BREAK).sum()),
            "clashes": n_clash, "heavy": heavy,
            "clash_frac": round(n_clash / heavy, 6) if heavy else 0.0,
            "worst_contact": worst,
            "unk": sum(1 for c in seq if c == "X"),
            "distinct_aa": len({c for c in seq if c != "X"}),
            "top_aa_frac": round(max(seq.count(c) for c in set(seq)) / len(seq), 3)}


def _rfd3_design_cmd(out: Path, num_designs: int, steps: int, spec: Path = None) -> list:
    return [sys.executable, "-m", "tt_bio.main", "design", str(spec or RFD3_SPEC),
            "--model", "rfd3", "--from_pdb", "--out_dir", str(out),
            "--num_designs", str(num_designs), "--num_timesteps", str(steps),
            "--seed", str(RFD3_SEED)]


def _rfd3_atom_digest(cif: Path) -> str:
    """sha256 of the coordinate records only, so a CIF-writer metadata or path field
    cannot make two identical structures look different (or two different ones look
    the same)."""
    lines = [ln for ln in cif.read_text().splitlines()
             if ln.startswith(("ATOM", "HETATM"))]
    return hashlib.sha256("\n".join(lines).encode()).hexdigest()


def run_rfd3(keep: bool) -> dict:
    """Design, parse, and structurally score RFD3. Returns a result row."""
    out = RUN_DIR / "rfd3_gate_designs"
    if out.exists():
        shutil.rmtree(out)  # never score a stale run if this design run crashes

    print(f"\n{'='*70}\n[rfd3] designing {RFD3_SPEC.name}:{RFD3_SPEC_ID} "
          f"({RFD3_NUM_DESIGNS} designs, {RFD3_TIMESTEPS} steps, seed {RFD3_SEED})"
          f"\n{'='*70}", flush=True)

    row = {"model": "rfd3", "seconds": None, "n_designs": 0, "in_band": None,
           "breaks": None, "clash_frac": None, "clashes": None, "distinct_aa": None,
           "unk": None, "clean_rate": None, "determinism": None, "parse": False,
           "gate": False, "error": None, "per_design": []}

    try:
        designed = _rfd3_designed_residues()
        geom = _load_geometry_harness()
    except Exception as e:
        row["error"] = f"host featurize/harness failed: {type(e).__name__}: {e}"
        return row
    print(f"[rfd3] designed residues from the host featurizer: {len(designed)}", flush=True)

    t0 = time.monotonic()
    rc, timed_out = _run_fold(_rfd3_design_cmd(out, RFD3_NUM_DESIGNS, RFD3_TIMESTEPS),
                              FOLD_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"design timed out after {FOLD_TIMEOUT_S}s"
        return row
    if rc != 0:
        row["error"] = f"design exited {rc}"
        return row

    cifs = sorted(out.rglob("*.cif"))
    row["n_designs"] = len(cifs)
    # Assert the leg ran the model it names before reading any margin: a scoring pass over
    # zero or one design would otherwise report a clean number for a run that never happened.
    if len(cifs) != RFD3_NUM_DESIGNS:
        row["error"] = f"expected {RFD3_NUM_DESIGNS} designs, found {len(cifs)} CIF(s)"
        return row
    try:
        _parse_gate(cifs, name="rfd3")
        row["parse"] = True
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row

    try:
        row["per_design"] = [_rfd3_score_cif(c, designed, geom) for c in cifs]
    except Exception as e:
        row["error"] = f"scoring failed: {type(e).__name__}: {e}"
        return row
    for cif, m in zip(cifs, row["per_design"]):
        print(f"[rfd3] {cif.name}: designed {m['n_designed']}, CA-CA median "
              f"{m['step_median']} A, in band {m['in_band']:.4f}, breaks {m['breaks']}, "
              f"clashes {m['clashes']}/{m['heavy']} ({m['clash_frac']:.6f}, worst "
              f"{m['worst_contact']} A), distinct AA {m['distinct_aa']}, UNK {m['unk']}, "
              f"top AA {m['top_aa_frac']:.1%}", flush=True)

    # Geometry is a clean RATE (see the floors above: an occasional broken backbone is real
    # RFD3 behaviour, so requiring every design to be clean would fail correct code). Every
    # other metric aggregates on the WORST design, since a mean over four hides one bad one.
    for m in row["per_design"]:
        m["clean"] = m["breaks"] <= RFD3_MAX_BREAKS and m["in_band"] >= RFD3_MIN_INBAND
    row["clean_rate"] = (sum(m["clean"] for m in row["per_design"])
                         / len(row["per_design"]))
    row["in_band"] = min(m["in_band"] for m in row["per_design"])
    row["breaks"] = max(m["breaks"] for m in row["per_design"])
    row["clash_frac"] = max(m["clash_frac"] for m in row["per_design"])
    row["clashes"] = max(m["clashes"] for m in row["per_design"])
    row["distinct_aa"] = min(m["distinct_aa"] for m in row["per_design"])
    row["unk"] = max(m["unk"] for m in row["per_design"])

    # Determinism: the same seed in two fresh processes must write the same coordinates.
    # This is the arm that sees the tile-sparsity / unmasked-tail class, which every
    # single-run geometry number is blind to.
    digests = []
    for rep in (1, 2):
        rep_out = RUN_DIR / f"rfd3_gate_determinism_{rep}"
        shutil.rmtree(rep_out, ignore_errors=True)
        rc, timed_out = _run_fold(_rfd3_design_cmd(rep_out, 1, RFD3_DET_TIMESTEPS),
                                  FOLD_TIMEOUT_S, cwd=REPO_ROOT)
        reps = sorted(rep_out.rglob("*.cif"))
        if timed_out or rc != 0 or len(reps) != 1:
            row["error"] = (f"determinism repeat {rep} failed (rc={rc}, "
                            f"timed_out={timed_out}, {len(reps)} CIF)")
            return row
        digests.append(_rfd3_atom_digest(reps[0]))
        if not keep:
            shutil.rmtree(rep_out, ignore_errors=True)
    row["determinism"] = digests[0] == digests[1]
    print(f"[rfd3] determinism ({RFD3_DET_TIMESTEPS} steps, seed {RFD3_SEED}, two fresh "
          f"processes): {digests[0][:16]} vs {digests[1][:16]} -> "
          f"{'identical' if row['determinism'] else 'DIFFER'}", flush=True)

    row["gate"] = (row["clean_rate"] >= RFD3_MIN_CLEAN_RATE
                   and row["clashes"] <= RFD3_MAX_CLASHES
                   and row["distinct_aa"] >= RFD3_MIN_DISTINCT_AA
                   and row["unk"] <= RFD3_MAX_UNK
                   and row["determinism"])

    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def _pxdesign_child(out: Path, js: Path) -> int:
    """The pxdesign leg's device half, in its OWN process. Writes the scores as JSON.

    It cannot run in the driver, and that is not a style preference. cleanup() closes the
    device and drops the card lease, but tt-metal holds the UMD fds and the CHIP_IN_USE mutex
    until the process exits, so a driver that has folded once wedges every later leg's
    subprocess instead of merely failing it. Only process exit hands the chip back.
    """
    import hashlib

    import torch

    from tt_bio.pxdesign.inputs import design_inputs_from_yaml
    from tt_bio.pxdesign.model import ProtenixDesign
    from tt_bio.pxdesign.write import write_design_cifs
    from tt_bio.main import ensure_pxdesign_weights, ensure_p300_mesh_descriptor

    feats = design_inputs_from_yaml(PXDESIGN_SPEC)
    feats = {k: (v.float() if torch.is_tensor(v) and v.dtype == torch.float64 else v)
             for k, v in feats.items()}
    ckpt = ensure_pxdesign_weights(Path(os.path.expanduser("~/.boltz")))
    ensure_p300_mesh_descriptor()
    model = ProtenixDesign.load_from_checkpoint(str(ckpt))
    coords = model.design(feats, n_step=PXDESIGN_N_STEP, n_sample=PXDESIGN_NUM_DESIGNS,
                          seed=PXDESIGN_SEED)
    rows = write_design_cifs(coords, feats, out, stem="PDL1")
    # Only the two fields the leg scores cross the process boundary, as plain floats and ints:
    # a row straight off the writer can carry numpy scalars, which json refuses.
    js.write_text(json.dumps({
        "rows": [{"fit_rmsd": float(r["fit_rmsd"]),
                  "binder_residues": int(r["binder_residues"])} for r in rows],
        "sha16": hashlib.sha256(coords.contiguous().numpy().tobytes()).hexdigest()[:16],
    }) + "\n")
    return 0


def run_pxdesign(keep: bool) -> dict:
    """Design one binder through the shipped CLI path, parse it, and score the conditioning."""
    out = RUN_DIR / "pxdesign_gate_designs"
    if out.exists():
        shutil.rmtree(out)  # never score a stale run if this design run crashes
    js = RUN_DIR / "pxdesign_gate.json"
    js.unlink(missing_ok=True)
    log = RUN_DIR / "pxdesign_gate.log"

    print(f"\n{'='*70}\n[pxdesign] designing against {PXDESIGN_SPEC.name} "
          f"({PXDESIGN_NUM_DESIGNS} design, {PXDESIGN_N_STEP} steps)\n{'='*70}", flush=True)

    row = {"model": "pxdesign", "seconds": None, "fit_rmsd": None, "sha16": None,
           "binder_residues": None, "parse": False, "gate": False, "error": None}
    cmd = [sys.executable, str(Path(__file__).resolve()), "--pxdesign-child",
           "--pxdesign-out", str(out), "--pxdesign-json", str(js)]
    t0 = time.monotonic()
    with open(log, "wb") as fh:
        rc, timed_out = _run_fold(cmd, FOLD_TIMEOUT_S, cwd=REPO_ROOT,
                                  stdout=fh, stderr=subprocess.STDOUT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"design timed out after {FOLD_TIMEOUT_S}s (see {log})"
        return row
    if rc or not js.exists():
        row["error"] = f"design exited {rc} and wrote no scores; see {log}"
        return row

    rec = json.loads(js.read_text())
    row["fit_rmsd"] = max(r["fit_rmsd"] for r in rec["rows"])
    row["binder_residues"] = rec["rows"][0]["binder_residues"]
    row["sha16"] = rec["sha16"]

    try:
        _parse_gate(sorted(out.rglob("*.cif")), name="pxdesign")
        row["parse"] = True
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row

    row["gate"] = row["fit_rmsd"] <= PXDESIGN_MAX_FIT_RMSD
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def run_esmc(model: str, parity) -> dict:
    """Run the shipped ESMC embed path vs reference esm and gate on per-residue PCC."""
    print(f"\n{'='*70}\n[{model}] ESMC embedding parity vs reference esm "
          f"(fused-RoPE shipped path, PCC floor {ESMC_MIN_PCC})\n{'='*70}", flush=True)
    row = {"model": model, "seconds": None, "per_res_pcc": None,
           "pooled_pcc": None, "logits_pcc": None, "argmax": None,
           "gate": False, "error": None}
    t0 = time.monotonic()
    try:
        res = parity.run_esmc_parity(model, fast=FAST, pcc_threshold=ESMC_MIN_PCC)
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
        return row
    row["seconds"] = time.monotonic() - t0
    row["per_res_pcc"] = res["per_res_pcc"]
    row["pooled_pcc"] = res["pooled_pcc"]
    row["logits_pcc"] = res["logits_pcc"]
    row["argmax"] = res["argmax_agree"]
    row["gate"] = res["ok"]
    return row


def run_opendde_abag(keep: bool) -> dict:
    """Co-fold, parse, and DockQ-score the OpenDDE antibody-antigen leg. Returns a row.

    Mirrors ``run_model`` for the predict + parse half, then swaps the Kabsch RMSD/TM
    score for a DockQ score: the opendde-abag checkpoint co-folds a Fab + antigen
    complex, so the ground-truth bar is docking accuracy (global DockQ of the
    confidence-selected complex vs the experimental 1ahw complex), not single-chain
    CA-RMSD/TM. Reuses ``scripts/opendde_dockq.py`` (the reference DockQ tool) rather
    than re-deriving the DockQ call here.
    """
    data = OPENDDE_ABAG_DATA
    from tt_bio.main import predict_results_dir_name
    name = data.stem  # "1ahw_abag" -> opendde_results_1ahw_abag/
    out = RUN_DIR / predict_results_dir_name("opendde-abag", name)
    if out.exists():
        shutil.rmtree(out)  # never score a stale run if this predict crashes

    cmd = [
        sys.executable, "-m", "tt_bio.main", "predict", str(data),
        "--model", "opendde-abag",
        "--sampling_steps", str(SAMPLING_STEPS),
        "--diffusion_samples", str(DIFFUSION_SAMPLES),
        "--seed", str(SEED),
        *_msa_args("opendde-abag"),
        "--out_dir", str(RUN_DIR),
    ]
    print(f"\n{'='*70}\n[opendde-abag] docking {data.name} "
          f"({SAMPLING_STEPS} steps, {DIFFUSION_SAMPLES} samples)\n{'='*70}", flush=True)

    row = {"model": "opendde-abag", "seconds": None, "dockq": None,
           "fnat": None, "parse": False, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, FOLD_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = (f"predict timed out after {FOLD_TIMEOUT_S}s (flaky MSA server? set "
                        f"RELEASE_GATE_MSA_DIR to a dir with the cached a3m — see RELEASING.md)")
        return row
    if rc != 0:
        row["error"] = f"predict exited {rc}"
        return row

    struct_dir = out / "structures"
    cifs = sorted(struct_dir.glob(f"{name}*.cif")) if struct_dir.exists() else []
    try:
        _parse_gate(cifs, name=name)
        row["parse"] = True
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row

    # DockQ of the confidence-selected complex (model 0 == {name}.cif, the structure a
    # user receives) vs the experimental 1ahw complex. Shells out to the reference DockQ
    # tool under OPENDDE_DOCKQ_PYTHON (which has DockQ installed; the gate venv does not).
    conf_cif = struct_dir / f"{name}.cif"
    dockq_script = REPO_ROOT / "scripts" / "opendde_dockq.py"
    out_json = out / "dockq.json"
    try:
        dproc = subprocess.Popen(
            [OPENDDE_DOCKQ_PYTHON, str(dockq_script), str(conf_cif),
             str(OPENDDE_ABAG_NATIVE), "--out", str(out_json)],
            cwd=REPO_ROOT, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
            start_new_session=True)
        dout, derr = dproc.communicate(timeout=DOCKQ_TIMEOUT_S)
        if dproc.returncode != 0:
            row["error"] = (f"DockQ exited {dproc.returncode}: "
                            f"{(derr or dout).strip()[:200]}")
            return row
        import json
        with open(out_json) as fp:
            dq = json.load(fp)
        row["dockq"] = float(dq["global_dockq"])
        # mean fnat over native interfaces, for visibility (the paratope-epitope face)
        fnats = [v.get("fnat") for v in dq["interfaces"].values()
                 if v.get("fnat") is not None]
        row["fnat"] = (sum(fnats) / len(fnats)) if fnats else None
    except subprocess.TimeoutExpired:
        # Named like the fold-timeout legs, and ahead of the generic handler so a hang reads
        # as a timeout rather than an opaque "DockQ eval failed".
        _kill_group(dproc)
        row["error"] = (f"DockQ timed out after {DOCKQ_TIMEOUT_S}s "
                        f"(raise RELEASE_GATE_DOCKQ_TIMEOUT on a slow host)")
        return row
    except Exception as e:
        row["error"] = f"DockQ eval failed: {e}"
        return row

    row["gate"] = row["dockq"] >= OPENDDE_ABAG_MIN_DOCKQ

    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def _fold_log_text(log: Path) -> str:
    """A fold log's text, or a sentence saying why it is not readable. Never raises.

    The path that collects a failure must not be able to fail. When a fold dies because its
    scratch tree went away under it, the log the error path reads is the very thing that
    vanished, so an unguarded read_text() replaces the fold's own error with a FileNotFoundError
    raised at the line collecting it -- and the fold's error is then gone for good, because the
    only copy was in that file. protenix-v2's size ladder hit this twice on 2026-09-10, at rung
    256 both times, and both crashes reported
    `FileNotFoundError: perf/sizegate/work/protenix-v2-256-rep0.log` from this gate's own error
    path instead of whatever the fold was actually complaining about.
    """
    try:
        return log.read_text(errors="replace")
    except OSError as e:
        # A log missing AFTER the fold ran is a different fault from a fold that failed, so
        # say which one this is. The diagnosis goes first because _fold_error truncates at 400.
        return (f"[release-gate] the fold log is gone, so the scratch tree was removed under "
                f"the run and the fold's own error is unrecoverable: {log} ({e})")


def _exception_after(lines: list[str], start: int) -> str:
    """The exception a traceback starting at lines[start] ends in, or "".

    The frames are indented; the first unindented "Name: message" after them is the
    exception. A tt-metal TT_THROW ends that line at "tt::exception" and puts its message
    between "info:" and "backtrace:", so that message is appended.
    """
    for i in range(start + 1, len(lines)):
        ln = lines[i]
        if not ln[:1].isspace() and ": " in ln:
            if ln.endswith("tt::exception") and lines[i + 1:i + 2] == ["info:"]:
                info = []
                for nxt in lines[i + 2:]:
                    if nxt == "backtrace:":
                        break
                    info.append(nxt.strip())
                return f"{ln}: {' '.join(info)}"
            return ln
    return ""


def _with_hung_chip(error: str, text: str, limit: "int | None" = None) -> str:
    """`error`, followed by the log's line saying the chip stopped answering, if it has one.

    gate_fanout reads that line to retire the card without a probe. It only reaches the leg's output
    from here: record:openfold3@p300c (12-31) reported "TT_THROW @ system_memory_manager.cpp:663:
    tt::exception", the sentence stayed in the failure log, and the hung card kept taking work. Under
    `limit`, `error` is cut and the line is not.
    """
    lines = text.splitlines()
    hung = next((ln.strip() for mark in ("its chip stopped answering", "TIMEOUT: device timeout")
                 for ln in lines if mark in ln), None)
    if not hung or hung in error:
        return error
    if limit:
        error = error[:max(0, limit - len(hung) - 3)]
    return f"{error} / {hung}"


def _fold_error(text: str) -> str:
    """A failed fold's error line (`_fold_error_line`), plus the hung-chip line, in 400 characters."""
    return _with_hung_chip(_fold_error_line(text), text, 400)


def _fold_error_line(text: str) -> str:
    """A failed fold's OWN error line, not whatever happened to print last.

    Tailing the log is wrong whenever the wrapper outlives the fold:
    `lever_census.py` prints its lever table AFTER the CLI it wraps exits, so the
    last three lines of a crashed census fold are the table. That is how four
    size-ladder models reported one identical, meaningless string
    ("census fold exited 1: B2_TOKEN_DIT_SDPA False served=None ...") for a
    TypeError, and why the real cause needed a fresh root-cause pass instead of
    one read. Prefer, in order: tt_bio.main's own "✗ <job>: <msg>" failure line,
    the exception line of the last traceback, then the tail as a last resort.
    """
    lines = [ln.rstrip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    fails = [ln.strip() for ln in lines if ln.lstrip().startswith("✗ ")]
    if fails:
        return fails[-1][:400]
    tb = [i for i, ln in enumerate(lines)
          if ln.startswith("Traceback (most recent call last)")]
    if tb:
        last = _exception_after(lines, tb[-1])
        # The dispatcher's "every local worker exited" names no cause: the worker printed
        # its own fatal in an earlier traceback. .108 chip 5 died opening the device on
        # 2026-10-17 ("failed to initialize FW") and the ladder leg reported only the
        # dispatcher sentence, so gate_fanout's dirty-chip retry, which reads the leg log,
        # never saw an init death and recorded a FAIL. The worker's fatal goes first.
        if last and "every local worker exited" in last and len(tb) > 1:
            first = _exception_after(lines, tb[-2])
            if first:
                return f"{first} / {last}"[:400]
        if last:
            return last[:400]
    # No explicit failure line. Prefer any line that at least mentions a fault over a
    # blind tail; origin/main solved the same problem that way and it beats the tail
    # whenever the wrapper outlives the fold.
    marks = ("\u2717", "Traceback", "Error", "FATAL", "failed:")
    hits = [ln for ln in lines if any(m in ln for m in marks)]
    return " / ".join((hits or lines)[-3:])[:400]


def run_nesso1(keep: bool) -> dict:
    """Score Nesso-1's eleven output scalars against the torch reference. Returns a row.

    Runs the parity harness as a subprocess rather than importing it: it opens a device
    context, and this process must stay free to run the other arms after it.
    """
    if not NESSO1_FIXTURE.exists():
        return {"model": "nesso1", "seconds": None, "x_over_r": None, "spread": None,
                "n_tokens": None, "gate": False,
                "error": f"missing nesso1 parity fixture {NESSO1_FIXTURE}"}

    # perf/nesso1/, not the repo root: measurement artifacts belong under perf/ (the 08-13
    # run_*.sh lesson), and --keep leaves this file behind on purpose.
    out_json = RUN_DIR / "perf" / "nesso1" / "gate_parity.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    # Clear the previous run's report first, the way every other arm rmtree's its output dir. On
    # 2026-09-18 gate2's nesso1 leg exited 75 on device contention and wrote nothing, and this arm
    # then scored the report a gate five hours earlier had left behind: it printed PASS, 3.604xR
    # and "device spread 0" for three device repeats that never ran, under the headline "the
    # device is deterministic". A never-opened device trivially has zero spread.
    out_json.unlink(missing_ok=True)
    cmd = [
        sys.executable, str(NESSO1_PARITY),
        "--fixture", str(NESSO1_FIXTURE),
        "--trunk", NESSO1_TRUNK, "--affinity", NESSO1_AFFINITY,
        "--repeats", str(NESSO1_REPEATS),
        "--json", str(out_json),
    ]
    print(f"\n{'='*70}\n[nesso1] scoring {NESSO1_FIXTURE.name} against the torch reference "
          f"({NESSO1_TRUNK} trunk, {NESSO1_AFFINITY} affinity, {NESSO1_REPEATS} repeats)"
          f"\n{'='*70}", flush=True)

    row = {"model": "nesso1", "seconds": None, "x_over_r": None, "spread": None,
           "n_tokens": None, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, NESSO1_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"device_parity timed out after {NESSO1_TIMEOUT_S}s"
        return row
    # rc is 1 on a FAIL verdict, which is a result rather than a crash, so read the JSON
    # first and only call a missing report an error.
    if not out_json.exists():
        row["error"] = f"device_parity exited {rc} and wrote no report"
        return row
    rep = json.loads(out_json.read_text())
    if not keep:
        out_json.unlink()
    row["n_tokens"] = rep["n_tokens"]
    row["x_over_r"] = rep["X_over_R"]
    row["spread"] = rep["max_device_spread"]
    row["floors"] = rep["floors"]
    row["worst_key"] = rep["X_device_vs_torch_key"]
    row["gate"] = rep["verdict"] == "PASS"
    if not row["gate"]:
        row["error"] = (f"worst scalar {rep['X_device_vs_torch_key']} at "
                        f"{rep['X_over_R']:.3f}xR, device spread {rep['max_device_spread']:.3g}")
    return row


def run_opendde_v2_dsdna(keep: bool) -> dict:
    """Fold 1A3Q with opendde-v2 on a serving-shaped chip and score it against the crystal."""
    from tt_bio import weights
    from tt_bio.tenstorrent import TRACE_REGIONS

    row = {"model": "opendde-v2-dsdna", "seconds": None, "rmsd": None, "tm": None,
           "parse": False, "geom": None, "gate": False, "error": None}
    # weights.resolve, not a path guess: it reads the same override env, staged cache and
    # conformer-table rule tt_bio/worker.py loads the fold through.
    have = [weights.resolve(k) for k in ("opendde-v2", "opendde-v2-ccd")]
    if not all(p is not None and Path(p).is_file() for p in have):
        # Not a pass and not a failure: the checkpoint is not public, so a tree without it
        # cannot have an opinion about the fold. Said out loud, with the fix, because the
        # silent version of this is how the model ended up ungraded in the first place.
        row["skipped"] = ("opendde-v2 checkpoint or conformer table absent — set "
                          "TT_BIO_OPENDDE_V2 / TT_BIO_OPENDDE_V2_CONFORMERS, or stage both "
                          "under <cache>/opendde-v2/ (the serving galaxies carry them at "
                          "~/opendde-v2/weights/)")
        row["gate"] = True
        return row
    region_mb = max(TRACE_REGIONS[RF3_1024AA_SERVING_CAPTURE].values()) >> 20
    print(f"[opendde-v2-dsdna] chip opened with a {region_mb} MiB trace region, the warmest "
          f"serving state", flush=True)
    return run_model("opendde-v2", _load_structure_harness(), keep,
                     data=OPENDDE_V2_DSDNA_DATA, name=OPENDDE_V2_DSDNA_NAME,
                     thresholds=OPENDDE_V2_DSDNA_FLOOR, label="opendde-v2-dsdna",
                     env={"TT_BIO_TRACE_REGION_MB": str(region_mb)})


def run_rf3_1024aa(keep: bool) -> dict:
    """Fold the 997 aa RF3 anchor on the device and gate its CA-RMSD to the crystal.

    Delegates to ``scripts/rf3_port/accuracy_cell.py`` as a subprocess, the same way the
    nesso1 leg delegates to its own parity harness: the cell opens a device context and
    this process must stay free for the arms after it.
    """
    row = {"model": "rf3-1024aa", "seconds": None, "xtal_a": None, "ref_xtal_a": None,
           "x_a": None, "n_ca": None, "gate": False, "error": None}
    ref_seed = RF3_1024AA_REF_CACHE / f"seed{RF3_1024AA_SEED}.npz"
    if not ref_seed.exists():
        # Refuse rather than let the cell fall through to computing one: a 997 aa reference
        # trunk plus rollout on the host is hours, not the minutes this leg is budgeted at.
        row["error"] = f"missing committed reference cache {ref_seed}"
        return row

    # perf/rf3/, not the repo root: measurement artifacts belong under perf/, and --keep
    # leaves the device coordinates and the report behind on purpose.
    work = RUN_DIR / "perf" / "rf3" / "gate_1024aa"
    if work.exists():
        shutil.rmtree(work)  # a cached rollout here would score a previous tree
    work.mkdir(parents=True, exist_ok=True)
    out_json = work / "report.json"
    cmd = [
        sys.executable, str(RF3_1024AA_CELL),
        "--fixture", RF3_1024AA_FIXTURE,
        "--seeds", str(RF3_1024AA_SEED),
        "--steps", str(_sampling_steps("rf3")),
        "--work", str(work),
        "--ref-cache", str(RF3_1024AA_REF_CACHE),
        "--out", str(out_json),
    ]
    print(f"\n{'='*70}\n[rf3-1024aa] folding {RF3_1024AA_FIXTURE} on the device and "
          f"scoring it against the crystal (seed {RF3_1024AA_SEED}, "
          f"{_sampling_steps('rf3')} steps, floor <={RF3_1024AA_MAX_XTAL_A} A)"
          f"\n{'='*70}", flush=True)

    from tt_bio.tenstorrent import TRACE_REGIONS
    region_mb = max(TRACE_REGIONS[RF3_1024AA_SERVING_CAPTURE].values()) >> 20
    print(f"[rf3-1024aa] chip opened with a {region_mb} MiB trace region, the warmest serving state",
          flush=True)
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, RF3_1024AA_TIMEOUT_S, cwd=REPO_ROOT,
                              env={**os.environ, "TT_BIO_TRACE_REGION_MB": str(region_mb)})
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"accuracy_cell timed out after {RF3_1024AA_TIMEOUT_S}s"
        return row
    if rc != 0:
        row["error"] = f"accuracy_cell exited {rc}"
        return row
    if not out_json.exists():
        row["error"] = f"accuracy_cell exited {rc} and wrote no report"
        return row
    rep = json.loads(out_json.read_text())
    vs = rep.get("vs_crystal")
    if not vs:
        row["error"] = ("report carries no vs_crystal block; "
                        f"is ground_truth_ca.json still next to the {RF3_1024AA_FIXTURE} "
                        "fixture?")
        return row
    row["n_ca"] = vs["n_ca_compared"]
    # The worst seed of however many ran, so lengthening the seed list can only tighten
    # this leg. At one seed it is that seed.
    row["xtal_a"] = max(r["device_vs_xtal_A"] for r in vs["per_seed"])
    row["ref_xtal_a"] = max(r["reference_vs_xtal_A"] for r in vs["per_seed"])
    # X is reported, not gated -- see the constants for why the crystal carries the floor.
    ca = (rep.get("metrics") or {}).get("kabsch_rmsd") or {}
    row["x_a"] = ca.get("cross", {}).get("mean")
    row["gate"] = row["xtal_a"] <= RF3_1024AA_MAX_XTAL_A
    if not row["gate"]:
        row["error"] = (f"device sits {row['xtal_a']:.3f} A from the crystal, floor "
                        f"<={RF3_1024AA_MAX_XTAL_A} A")
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


def run_rf3_warm(keep: bool) -> dict:
    """Fold a mixed-size rf3 queue in one warm process and fail on any refusal or drift."""
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "rf3_port"))
    from warm_cell import warm_failures
    row = {"model": "rf3-warm", "seconds": None, "gate": False, "error": None}
    work = RUN_DIR / "perf" / "rf3" / "gate_warm"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    out_json = work / "report.json"
    sizes = os.environ.get("RELEASE_GATE_RF3_WARM_SIZES") or ",".join(map(str, RF3_WARM_SIZES))
    cmd = [sys.executable, str(RF3_WARM_CELL), "--sizes", sizes, "--out", str(out_json)]
    print(f"\n{'='*70}\n[rf3-warm] one warm worker, sizes {sizes}, then the first size again"
          f"\n{'='*70}", flush=True)
    from tt_bio.tenstorrent import TRACE_REGIONS
    region_mb = max(TRACE_REGIONS[RF3_1024AA_SERVING_CAPTURE].values()) >> 20
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, RF3_WARM_TIMEOUT_S, cwd=REPO_ROOT,
                              env={**os.environ, "TT_BIO_TRACE_REGION_MB": str(region_mb)})
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"warm_cell timed out after {RF3_WARM_TIMEOUT_S}s"
    elif rc != 0 or not out_json.exists():
        row["error"] = f"warm_cell exited {rc} and wrote no report"
    else:
        rep = json.loads(out_json.read_text())
        why = warm_failures(rep["rows"][:-1], rep["repeat_rmsd_A"], RF3_WARM_MAX_REPEAT_A)
        for r in rep["rows"]:
            print(f"[rf3-warm] {r['size']}: {r['error'] or 'ok'} ({r['seconds']} s)")
        row["gate"] = not why
        row["error"] = "; ".join(why) or None
    if not keep and row["gate"]:
        shutil.rmtree(work, ignore_errors=True)
    return row


# RFD4's parity leg: the two device-vs-reference trunk suites the port was validated with. The
# float64 transcription (tests/rfd4_reference.py, committed) grades every trunk module at random
# weights; the golden suite grades the same modules at the real checkpoint against upstream's own
# CPU fp32 activations. The golden suite skips on a host without the captures, and a skip here is
# NO-DATA, never a pass: a leg that silently drops the real-weights half grades nothing upstream wrote.
RFD4_PARITY_TESTS = ("tests/test_rfd4_trunk_parity.py", "tests/test_rfd4_trunk_golden.py")
RFD4_PARITY_TIMEOUT_S = 3600


def run_rfd4_trunk(keep: bool) -> dict:
    """Run the RFD4 trunk parity suites on the pinned card and count their outcomes. Returns a row."""
    import xml.etree.ElementTree as ET
    work = RUN_DIR / "perf" / "rfd4" / "gate_parity"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    junit = work / "junit.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
           f"--junitxml={junit}", *RFD4_PARITY_TESTS]
    print(f"\n{'='*70}\n[rfd4] trunk parity vs float64 and vs upstream fp32 goldens "
          f"({', '.join(RFD4_PARITY_TESTS)})\n{'='*70}", flush=True)
    row = {"model": "rfd4", "seconds": None, "tests": None, "failed": None, "skipped": None,
           "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, RFD4_PARITY_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"pytest timed out after {RFD4_PARITY_TIMEOUT_S}s"
        return row
    if not junit.exists():
        row["error"] = f"pytest exited {rc} and wrote no junit report"
        return row
    s = ET.parse(junit).getroot()
    s = s if s.tag == "testsuite" else s.find("testsuite")
    n, fail, err, skip = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    row.update(tests=n, failed=fail + err, skipped=skip)
    row["gate"] = n > 0 and fail + err == 0 and skip == 0
    if not row["gate"]:
        row["error"] = f"{fail + err} failed, {skip} skipped of {n} (log above; a skip is a missing golden)"
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# RFD4's Wormhole parity leg: runs the self-contained float64 trunk parity suite (no goldens
# needed, unlike tests/test_rfd4_trunk_golden.py which stays on Blackhole) plus the on-card
# rfd4_pair_init kernel unit test against float64 (including the WH 336 bfp8 masked case).
RFD4_WH_PARITY_TESTS = ("tests/test_rfd4_trunk_parity.py",)
RFD4_PAIR_INIT_UNIT = ("perf/rfd4/pair_init/unit_test.py", "--quick")
RFD4_WH_TIMEOUT_S = 1800


def run_rfd4_wh(keep: bool) -> dict:
    """Run RFD4 Wormhole parity (float64 trunk suite + rfd4_pair_init unit test) on the pinned card."""
    import xml.etree.ElementTree as ET
    work = RUN_DIR / "perf" / "rfd4" / "gate_parity_wh"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    junit = work / "junit.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
           f"--junitxml={junit}", *RFD4_WH_PARITY_TESTS]
    print(f"\n{'='*70}\n[rfd4-wh] trunk parity vs float64 "
          f"({', '.join(RFD4_WH_PARITY_TESTS)})\n{'='*70}", flush=True)
    row = {"model": "rfd4", "seconds": None, "tests": None, "failed": None, "skipped": None,
           "pair_init_ok": None, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, RFD4_WH_TIMEOUT_S, cwd=REPO_ROOT)
    if timed_out:
        row["seconds"] = time.monotonic() - t0
        row["error"] = f"pytest timed out after {RFD4_WH_TIMEOUT_S}s"
        return row
    if not junit.exists():
        row["seconds"] = time.monotonic() - t0
        row["error"] = f"pytest exited {rc} and wrote no junit report"
        return row
    s = ET.parse(junit).getroot()
    s = s if s.tag == "testsuite" else s.find("testsuite")
    n, fail, err, skip = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    row.update(tests=n, failed=fail + err, skipped=skip)
    trunk_ok = n > 0 and fail + err == 0 and skip == 0

    print(f"\n{'='*70}\n[rfd4-wh] rfd4_pair_init on-card parity vs float64 "
          f"({' '.join(RFD4_PAIR_INIT_UNIT)})\n{'='*70}", flush=True)
    pi_cmd = [sys.executable, *RFD4_PAIR_INIT_UNIT]
    pi_rc, pi_timed_out = _run_fold(pi_cmd, RFD4_WH_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    row["pair_init_ok"] = (pi_rc == 0 and not pi_timed_out)

    row["gate"] = trunk_ok and row["pair_init_ok"]
    if not row["gate"]:
        parts = []
        if not trunk_ok:
            parts.append(f"trunk {fail + err} failed, {skip} skipped of {n}")
        if not row["pair_init_ok"]:
            parts.append(
                f"pair_init timed out after {RFD4_WH_TIMEOUT_S}s" if pi_timed_out
                else f"pair_init exited {pi_rc}"
            )
        row["error"] = "; ".join(parts) + " (log above)"
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# RFD4's popvax binder leg: the conditioned-design path that 96 percent of production
# rfd4-popvax jobs take (rfd4-popvax-binder). It runs the committed `binder` condition family as a
# real `tt-bio design --model rfd4` through perf/rfd4/cond/run_designs.py, the path a user has, and
# grades it with perf/rfd4/cond/grade_family.py at that harness's own bars: what the spec pinned
# comes back within HELD_RMSD_A = 1.0 A, and two seeds land more than 0.5 A apart. A conditioning
# channel that never reaches the model reads here as a held RMSD far above the bar. Nothing else in
# the gate walks a conditioned design on a card: rfd4-trunk and rfd4-wh grade trunk modules, and
# tests/test_rfd4_cfg.py is CPU-only against a stub trunk.
RFD4_POPVAX_FAMILY = "binder"
RFD4_POPVAX_DESIGNS = 2
RFD4_POPVAX_TIMEOUT_S = 1800


def run_rfd4_popvax(keep: bool) -> dict:
    """Design the popvax binder family on the pinned card and grade its conditioning. Returns a row."""
    work = RUN_DIR / "perf" / "rfd4" / "cond" / "gate_popvax"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    cond = REPO_ROOT / "perf" / "rfd4" / "cond"
    row = {"model": "rfd4", "seconds": None, "s_per_design": None, "aiclk_mhz": None,
           "designs": None, "held_rmsd_a": None, "seed_floor_ca_rmsd_a": None,
           "verdict": None, "gate": False, "error": None}
    cmd = [sys.executable, str(cond / "run_designs.py"), "--family", RFD4_POPVAX_FAMILY,
           "--out", str(work), "--designs", str(RFD4_POPVAX_DESIGNS)]
    print(f"\n{'='*70}\n[rfd4-popvax] conditioned {RFD4_POPVAX_FAMILY} design on the card "
          f"({RFD4_POPVAX_DESIGNS} seeds, perf/rfd4/cond/run_designs.py)\n{'='*70}", flush=True)
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, RFD4_POPVAX_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"design timed out after {RFD4_POPVAX_TIMEOUT_S}s"
        return row
    run_json = work / RFD4_POPVAX_FAMILY / "run.json"
    if not run_json.exists():
        row["error"] = f"design exited {rc} and wrote no run.json"
        return row
    rec = json.loads(run_json.read_text())
    row["s_per_design"] = rec.get("s_per_design")
    row["aiclk_mhz"] = rec.get("aiclk_mhz")
    cifs = sorted(rec.get("cifs") or [])
    row["designs"] = len(cifs)
    if rc != 0 or len(cifs) < RFD4_POPVAX_DESIGNS:
        row["error"] = (f"design exited {rc} with {len(cifs)} of {RFD4_POPVAX_DESIGNS} "
                        f"designs written (log above)")
        return row

    prepared = sorted((work / RFD4_POPVAX_FAMILY / "inputs").glob("*.cif"))
    if not prepared:
        row["error"] = "the condition spec prepared no input CIF"
        return row
    grade = work / "grade.json"
    print(f"\n{'='*70}\n[rfd4-popvax] grading the conditioning "
          f"(perf/rfd4/cond/grade_family.py, held bar 1.0 A)\n{'='*70}", flush=True)
    g_cmd = [sys.executable, str(cond / "grade_family.py"), "--family", RFD4_POPVAX_FAMILY,
             "--input", str(prepared[0]), "--designs", *cifs, "--out", str(grade)]
    g_rc, g_timed_out = _run_fold(g_cmd, RFD4_POPVAX_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if g_timed_out or g_rc != 0 or not grade.exists():
        row["error"] = f"grade_family exited {g_rc}" + (" (timed out)" if g_timed_out else "")
        return row
    g = json.loads(grade.read_text())
    held = g.get("held_chains") or []
    per_chain = g.get("per_chain_fitted_rmsd_to_input_a") or {}
    if held:
        row["held_rmsd_a"] = max(per_chain[c]["fitted_rmsd_a"] for c in held)
    row["seed_floor_ca_rmsd_a"] = g.get("seed_floor_a")
    row["verdict"] = g.get("verdict")
    row["gate"] = bool(held) and row["verdict"] == "PASS"
    if not row["gate"]:
        row["error"] = ("the design held no chain: the condition spec selected nothing" if not held
                        else f"grade {row['verdict']}: held {row['held_rmsd_a']} A (bar 1.0), "
                             f"seed floor {row['seed_floor_ca_rmsd_a']} A (bar 0.5)")
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# CellGemma's parity leg: reuses tests/test_cellgemma_parity.py (CellGemmaTTNN vs
# CellGemmaReference on non-multiple-of-32 prefill, per-layer intermediates, KV-cached
# decode, and DEG parser; plus the Wormhole smoke test when running on WH). Requires no
# downloaded checkpoint, so it runs on both tt-galaxy-wh-l and Blackhole in seconds.
CELLGEMMA_PARITY_TESTS = ("tests/test_cellgemma_parity.py",)
CELLGEMMA_PARITY_REQUIRED = ("test_non_multiple_of_32_prompt_length_parity",)
CELLGEMMA_PARITY_TIMEOUT_S = 600


def run_cellgemma_parity(keep: bool) -> dict:
    """Run the CellGemma device-vs-reference parity suite on the pinned card. Returns a row."""
    import xml.etree.ElementTree as ET
    work = RUN_DIR / "cellgemma" / "gate_parity"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    junit = work / "junit.xml"
    cmd = [sys.executable, "-m", "pytest", "-q", "-rs", "-p", "no:cacheprovider",
           f"--junitxml={junit}", *CELLGEMMA_PARITY_TESTS]
    print(f"\n{'='*70}\n[cellgemma] device parity vs torch reference "
          f"({', '.join(CELLGEMMA_PARITY_TESTS)})\n{'='*70}", flush=True)
    row = {"model": "cellgemma", "seconds": None, "tests": None, "failed": None, "skipped": None,
           "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, CELLGEMMA_PARITY_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"pytest timed out after {CELLGEMMA_PARITY_TIMEOUT_S}s"
        return row
    if not junit.exists():
        row["error"] = f"pytest exited {rc} and wrote no junit report"
        return row
    s = ET.parse(junit).getroot()
    s = s if s.tag == "testsuite" else s.find("testsuite")
    n, fail, err, skip = (int(s.get(k, 0)) for k in ("tests", "failures", "errors", "skipped"))
    row.update(tests=n, failed=fail + err, skipped=skip)
    cases = {tc.get("name"): tc for tc in s.findall("testcase")}
    missing_req = [
        name for name in CELLGEMMA_PARITY_REQUIRED
        if name not in cases or cases[name].find("skipped") is not None
    ]
    row["gate"] = n > 0 and fail + err == 0 and not missing_req
    if not row["gate"]:
        if missing_req:
            row["error"] = f"required test(s) missing or skipped: {', '.join(missing_req)}"
        else:
            row["error"] = f"{fail + err} failed, {skip} skipped of {n} (log above)"
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# BioEmu-2's parity leg: reuses scripts/bioemu2_wh_parity.py on the pinned public
# bioemu2-preview checkpoint (Chignolin 10 aa, 20-step EDM rollout vs CPU fp32 reference).
# Reference readings on WH 1000 MHz: pair cos 0.99987, denoise_step cos 0.99952,
# denoise_step_kabsch_rmsd_A 0.161 A, 20-step rollout_kabsch_rmsd_A 0.224 A.
BIOEMU2_PARITY_SCRIPT = REPO_ROOT / "scripts" / "bioemu2_wh_parity.py"
BIOEMU2_PARITY_MIN_COS = 0.99
BIOEMU2_PARITY_MAX_RMSD_A = 1.0
BIOEMU2_PARITY_STEPS = 20
BIOEMU2_PARITY_TIMEOUT_S = 600


def run_bioemu2_parity(keep: bool) -> dict:
    """Run BioEmu-2 Chignolin parity against the CPU fp32 reference. Returns a row."""
    work = RUN_DIR / "bioemu2" / "gate_parity"
    if work.exists():
        shutil.rmtree(work)
    work.mkdir(parents=True, exist_ok=True)
    report_path = work / "report.json"
    cmd = [sys.executable, str(BIOEMU2_PARITY_SCRIPT),
           "--name", "chignolin",
           "--steps", str(BIOEMU2_PARITY_STEPS),
           "--bench-steps", "2",
           "--out", str(work)]
    env = dict(os.environ)
    env["PYTHONPATH"] = (f"{REPO_ROOT}:{env['PYTHONPATH']}"
                         if env.get("PYTHONPATH") else str(REPO_ROOT))
    print(f"\n{'='*70}\n[bioemu2] Chignolin {BIOEMU2_PARITY_STEPS}-step parity vs CPU fp32 ref "
          f"({BIOEMU2_PARITY_SCRIPT.name})\n{'='*70}", flush=True)
    row = {"model": "bioemu2", "seconds": None, "parity": None, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, BIOEMU2_PARITY_TIMEOUT_S, cwd=REPO_ROOT, env=env)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"bioemu2_wh_parity timed out after {BIOEMU2_PARITY_TIMEOUT_S}s"
        return row
    if rc != 0 or not report_path.exists():
        row["error"] = f"bioemu2_wh_parity exited {rc} (report exists={report_path.exists()})"
        return row
    data = json.loads(report_path.read_text())
    p = data.get("parity")
    row["parity"] = p
    if not p:
        row["error"] = "report.json missing parity section"
        return row
    fails = []
    for k in ("s_inputs", "single", "pair", "denoise_step"):
        cos = p[k]["cosine"]
        if not math.isfinite(cos) or cos < BIOEMU2_PARITY_MIN_COS:
            fails.append(f"{k}.cosine={cos:.5f} < {BIOEMU2_PARITY_MIN_COS}")
    for k in ("denoise_step_kabsch_rmsd_A", "rollout_kabsch_rmsd_A"):
        rmsd = p[k]
        if not math.isfinite(rmsd) or rmsd > BIOEMU2_PARITY_MAX_RMSD_A:
            fails.append(f"{k}={rmsd:.4f} > {BIOEMU2_PARITY_MAX_RMSD_A}")
    row["gate"] = not fails
    if fails:
        row["error"] = "; ".join(fails)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# BindCraft 2's parity leg: the float64 grade of one design-gradient round, the harness BC4 graded
# every lever with (perf/spd/bc2_stack_grade.py over perf/bcx_afgrad's `stack --ckpt`). The device's
# dL/dlogits through the whole 4 + 48 block stack is compared with float64 autograd on the same
# stack, next to plain torch bf16 on the CPU as the precision envelope. Bars: the device no further
# from float64 than BC2_MAX_OVER_BF16 x torch bf16 (the committed record, qb2 2026-10-01, reads
# 0.1998 vs 0.1846, 1.08x), the float64 finite difference along the device gradient agreeing
# inside BC2_FD_BAND (record 1.030), and the device deterministic (record repeat diff 0.0).
BC2_STACK_GRADE = REPO_ROOT / "perf" / "spd" / "bc2_stack_grade.py"
BC2_STACK_TIMEOUT_S = 3600
BC2_MAX_OVER_BF16 = 1.25
BC2_FD_BAND = (0.9, 1.1)


def run_bc2_stack(keep: bool) -> dict:
    """Grade BindCraft 2's device gradient round against float64. Returns a row."""
    arm = "gate"
    work = REPO_ROOT / "perf" / "bcx_afgrad" / f"spd_bc2_{arm}_s0"
    if work.exists():
        shutil.rmtree(work)  # a previous run's report here would be scored as this one's
    params = os.environ.get("AF2IG_PARAMS") or str(Path.home() / ".boltz/af2/params/params_model_1_ptm.npz")
    cmd = [sys.executable, str(BC2_STACK_GRADE), "--arm", arm, "--params", params]
    print(f"\n{'='*70}\n[bindcraft2] gradient round vs float64 autograd (n 128, 4 + 48 blocks, "
          f"bars: <= {BC2_MAX_OVER_BF16}x torch bf16, fd ratio {BC2_FD_BAND})\n{'='*70}", flush=True)
    row = {"model": "bindcraft2", "seconds": None, "rel_l2": None, "bf16_rel_l2": None,
           "fd_ratio": None, "repeat": None, "gate": False, "error": None}
    t0 = time.monotonic()
    rc, timed_out = _run_fold(cmd, BC2_STACK_TIMEOUT_S, cwd=REPO_ROOT)
    row["seconds"] = time.monotonic() - t0
    rep = work / f"stack_n128_e4_v48_ckpt_spd_bc2_{arm}.json"
    if timed_out:
        row["error"] = f"bc2_stack_grade timed out after {BC2_STACK_TIMEOUT_S}s"
        return row
    if not rep.exists():
        row["error"] = f"bc2_stack_grade exited {rc} and wrote no report"
        return row
    d = json.loads(rep.read_text())
    row["rel_l2"] = d["device_vs_f64"]["rel_l2"]
    row["bf16_rel_l2"] = d["torch_bf16_vs_f64"]["rel_l2"]
    row["fd_ratio"] = (d.get("fd_best") or {}).get("ratio_fd_over_device")
    row["repeat"] = d.get("device_repeat_max_abs_diff")
    lo, hi = BC2_FD_BAND
    row["gate"] = (row["rel_l2"] <= BC2_MAX_OVER_BF16 * row["bf16_rel_l2"]
                   and row["fd_ratio"] is not None and lo <= row["fd_ratio"] <= hi
                   and row["repeat"] == 0)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


# DiffDock-L's parity leg: the poses a user receives, on the card, against upstream's own poses.
# Two PoseBusters complexes spanning ligand size (10 and 31 heavy atoms; 0 and 7 rotatable bonds),
# docked at the shipped default recipe at the reference's four seeds, and each 10-pose ensemble
# compared with upstream DiffDock-L's ensembles by the symmetry-corrected RMSD
# `scripts/diffdock_port/pose_eval.py` grades the whole PoseBusters set with.
#
# The reference is upstream's float run, committed (tests/data/diffdock_gate/, produced once by
# scripts/diffdock_port/gate_reference.py on pc CPU), never another port form: a CPU dock is
# ~20 minutes a complex, so the gate cannot re-run it and must not substitute the port's own
# host path for it.
#
# Ensembles and not rank-1 poses, because the two sides do not share an RNG. tt-bio's --seed seeds
# numpy, torch and random; upstream has none and is seeded by a wrapper around its own stream, so
# the same seed number draws different noise and the rank-1 poses were never paired. Measured on
# the card 2026-11-30: rank-1 gaps of 2.69 and 5.55 A, which is the size of upstream's own
# seed-to-seed spread, while a genuinely paired comparison on this port reads 0.13-0.18 A. An
# ensemble covers the sampler's spread instead of sampling it once.
#
# The bar: the device's ensemble sits no further from upstream's ensembles than an upstream seed
# sits from the other upstream seeds, per complex, both sides read by the same statistic
# (_diffdock_gate_set_distance, median over the other seeds). The floor is the worst of four
# upstream seeds, and the device is read as the median of its own four: one device seed against a
# max-of-four is a coin with a one-in-five miss built in, and it was measured to be one. On the
# card 2026-11-30 the four device seeds read 0.58-1.20x the floor on 7BJJ_TVW and 0.83-1.26x on
# 7NB4_U6Q, scattered on both sides of it, medians 0.86x and 0.97x. The rank-1 distance to the
# crystal ligand rides along in the detail next to upstream's, both as medians over the seeds, as
# the number a reader actually recognises -- reported, not gated, because at n=2 it is the
# sampler's variance, not an accuracy measurement.
#
# Two and not more because the bar needs a complex whose pocket upstream itself reproduces across
# seeds, and most do not at this recipe: four further candidates were docked at both seeds and all
# four moved pocket (gate_reference.py::MAX_FLOOR_A).
DIFFDOCK_GATE_DATA = REPO_ROOT / "tests" / "data" / "diffdock_gate"
DIFFDOCK_GATE_TIMEOUT_S = 2400


def _diffdock_gate_mols(path: Path) -> list:
    from rdkit import Chem
    return [m for m in Chem.SDMolSupplier(str(path), sanitize=True, removeHs=True) if m is not None]


def _diffdock_gate_rmsd(pose: Path, refs: Path) -> float:
    """Symmetry-corrected heavy-atom RMSD, minimum over every molecule in `refs`: the grader
    `pose_eval.py` runs over the whole PoseBusters set. `<id>_ligands.sdf` carries every crystal
    copy and upstream's evaluator takes the minimum (datasets/pdbbind.py:392-402). A naive
    atom-order fallback is an error here, it would grade the atom numbering."""
    from tt_bio.diffdock.evaluate import best_symmetry_rmsd
    rmsd, naive = best_symmetry_rmsd(_diffdock_gate_mols(refs), _diffdock_gate_mols(pose)[0])
    if naive:
        raise RuntimeError(f"spyrmsd fell back to the naive RMSD on {pose.name} vs {refs.name}")
    return rmsd


def _diffdock_gate_receptor(cid: str, work: Path) -> Path:
    """The committed receptor is gzipped (1.4 MB of PDB for the two, 0.4 MB compressed)."""
    import gzip
    out = work / f"{cid}_protein.pdb"
    with gzip.open(DIFFDOCK_GATE_DATA / cid / f"{cid}_protein.pdb.gz", "rb") as f:
        out.write_bytes(f.read())
    return out


def _diffdock_gate_smiles(cid: str) -> str:
    """Upstream's own input for the PoseBusters set is the ligand's SMILES, re-embedded by RDKit;
    both sides start from the crystal SDF's SMILES, so the ligand input is shared (D-dfd-7)."""
    from rdkit import Chem
    m = next(Chem.SDMolSupplier(str(DIFFDOCK_GATE_DATA / cid / f"{cid}_ligand.sdf"),
                                sanitize=True, removeHs=True))
    return Chem.MolToSmiles(Chem.RemoveHs(m))


def _diffdock_gate_ensemble(d: Path) -> list:
    """The 10 ranked poses a DiffDock run writes, as RDKit molecules."""
    from rdkit import Chem
    out = []
    for f in sorted(d.glob("rank*_confidence*.sdf")):
        m = next(Chem.SDMolSupplier(str(f), sanitize=True, removeHs=True))
        if m is not None:
            out.append(m)
    return out


def _diffdock_gate_set_distance(a: list, b: list) -> tuple[float, float]:
    """How far one 10-pose ensemble sits from another, in Angstrom.

    For every pose in one set, the distance to the nearest pose in the other; the statistic is
    the larger of the two one-way means (and the same on medians, reported beside it). Symmetric,
    so neither set can hide a missing basin by being the smaller one.

    DiffDock is a generative sampler with no shared RNG between a port and upstream, so poses do
    NOT pair at a seed and a rank-1-vs-rank-1 reading grades the sampler's own spread. The
    ensemble does not: it covers that spread, and it is floored by the same statistic between two
    upstream seeds, which is exactly the noise the gate has to tolerate.
    """
    from tt_bio.diffdock.evaluate import best_symmetry_rmsd
    m = []
    for x in a:
        row = []
        for y in b:
            r, naive = best_symmetry_rmsd([y], x)
            if naive:
                raise RuntimeError("spyrmsd fell back to the naive RMSD grading a gate ensemble")
            row.append(r)
        m.append(row)
    arr = __import__("numpy").asarray(m)
    nn_a, nn_b = arr.min(axis=1), arr.min(axis=0)
    import numpy as _np
    return (float(max(nn_a.mean(), nn_b.mean())),
            float(max(_np.median(nn_a), _np.median(nn_b))))


def _diffdock_gate_grade(ref: dict, cid: str, pose_dir: Path) -> dict:
    """One docked ensemble read against every committed upstream seed, exactly as an upstream
    seed is read against the others (gate_reference.py builds the floor as the median over the
    other seeds, worst seed), with the crystal RMSD of its rank-1 pose."""
    import numpy as np
    got = _diffdock_gate_ensemble(pose_dir)
    dists = [_diffdock_gate_set_distance(
        got, _diffdock_gate_ensemble(DIFFDOCK_GATE_DATA / cid / f"upstream_seed{seed}"))
        for seed in ref["seeds"]]
    return {"vs_upstream_A": round(float(np.median([d[0] for d in dists])), 4),
            "vs_upstream_median_nn_A": round(float(np.median([d[1] for d in dists])), 4),
            "crystal_A": round(_diffdock_gate_rmsd(
                next(pose_dir.glob("rank1_confidence*.sdf")),
                DIFFDOCK_GATE_DATA / cid / f"{cid}_ligands.sdf"), 4)}


def _diffdock_gate_cell(ref: dict, cid: str, pose_dirs: dict) -> dict:
    """A complex's gate cell from its docked ensembles, one per seed: the median over the seeds
    of each reading, against the upstream floor. Upstream's crystal RMSD is the same median over
    its committed seeds, so the two crystal numbers in the detail are read alike."""
    import numpy as np
    per_seed = {str(s): _diffdock_gate_grade(ref, cid, d) for s, d in pose_dirs.items()}
    cell = {k: round(float(np.median([g[k] for g in per_seed.values()])), 4)
            for k in ("vs_upstream_A", "vs_upstream_median_nn_A", "crystal_A")}
    meta = ref["complexes"][cid]
    # A pose-degenerate complex carries its own measured floor. Upstream's four committed
    # ensembles under-estimate the spread this reading has on the port, so grading against
    # their mutual distance fails on seed choice alone; port_floor_A is the 95th percentile
    # of this very estimator measured over the port's own seeds (port_measurement in the
    # reference, docs/implementation-parity.md).
    floor = meta.get("port_floor_A", meta["ensemble_floor_A"])
    cell.update(
        floor_A=floor, floor_source=("port seed noise" if "port_floor_A" in meta
                                     else "upstream seed distance"),
        over_floor=round(cell["vs_upstream_A"] / floor, 3),
        upstream_crystal_A=round(float(np.median([_diffdock_gate_rmsd(
            next((DIFFDOCK_GATE_DATA / cid / f"upstream_seed{s}").glob("rank1_confidence*.sdf")),
            DIFFDOCK_GATE_DATA / cid / f"{cid}_ligands.sdf") for s in ref["seeds"]])), 4),
        per_seed=per_seed)
    return cell


def run_diffdock_pose(keep: bool) -> dict:
    """Dock the gate's complexes on the card at each reference seed and grade the 10-pose
    ensembles against upstream's committed ones, under that complex's upstream seed floor.
    Returns a row."""
    ref_path = DIFFDOCK_GATE_DATA / "reference.json"
    row = {"model": "diffdock", "seconds": None, "complexes": {}, "n_docked": 0,
           "worst_over_floor": None, "gate": False, "error": None}
    if not ref_path.is_file():
        row["error"] = f"no committed upstream reference at {_rel_to_repo(ref_path)}"
        return row
    ref = json.loads(ref_path.read_text())
    work = RUN_DIR / "perf" / "diffdock" / "gate_parity"
    if work.exists():
        shutil.rmtree(work)   # a previous run's poses here would be graded as this one's
    work.mkdir(parents=True, exist_ok=True)
    ids, seeds = sorted(ref["complexes"]), ref["seeds"]
    # The port docks at its own seed list where a complex names one: a reading whose seed
    # spread is wide needs more than four draws before its median means anything.
    port_seeds = {cid: ref["complexes"][cid].get("port_seeds", seeds) for cid in ids}
    print(f"\n{'='*70}\n[diffdock] 10-pose ensembles vs upstream DiffDock-L at seeds "
          f"{sorted({s for v in port_seeds.values() for s in v})}, {len(ids)} PoseBusters "
          f"complexes, bar: each complex's median over its seeds within its floor"
          f"\n{'='*70}", flush=True)
    t0 = time.monotonic()
    for cid in ids:
        meta = ref["complexes"][cid]
        receptor, smiles = _diffdock_gate_receptor(cid, work), _diffdock_gate_smiles(cid)
        dirs, error = {}, None
        for seed in port_seeds[cid]:
            out = work / cid / f"seed{seed}"
            cmd = [sys.executable, "-m", "tt_bio.main", "dock", str(receptor),
                   "--ligand", smiles, "--name", cid, "--out_dir", str(out), "--seed", str(seed)]
            rc, timed_out = _run_fold(cmd, DIFFDOCK_GATE_TIMEOUT_S, cwd=REPO_ROOT)
            got = _diffdock_gate_ensemble(out / cid) if out.is_dir() else []
            if timed_out or len(got) != meta["n_poses"]:
                error = (f"seed {seed}: dock timed out after {DIFFDOCK_GATE_TIMEOUT_S}s"
                         if timed_out else f"seed {seed}: dock exited {rc} and wrote "
                                           f"{len(got)} of {meta['n_poses']} poses")
                break
            dirs[seed] = out / cid
        if error:
            row["complexes"][cid] = {"floor_A": meta["ensemble_floor_A"], "error": error}
            continue
        row["complexes"][cid] = _diffdock_gate_cell(ref, cid, dirs)
        row["n_docked"] += 1
    row["seconds"] = time.monotonic() - t0
    over = [c["over_floor"] for c in row["complexes"].values() if "over_floor" in c]
    row["worst_over_floor"] = max(over) if over else None
    row["gate"] = bool(row["n_docked"] == len(ids) and over and max(over) <= 1.0)
    if not row["gate"]:
        bad = [
            f"{i}: {c['error']}" if c.get("error")
            else f"{i} {c['vs_upstream_A']} A vs floor {c['floor_A']} A"
            for i, c in row["complexes"].items()
            if c.get("error") or c.get("over_floor", 0) > 1.0]
        row["error"] = "; ".join(bad) or "no complex graded"
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return row


def run_capacity(keep: bool, leg) -> dict:
    """Fold one capacity leg (large target, campaign-scale sample count) and check the
    peak device DRAM against its budget. Also checks the per-sample output contract,
    since a fold that quietly produces fewer structures than it was asked for is the
    other way this class of failure shows up. Returns a row."""
    from tt_bio.main import predict_results_dir_name
    yaml_rel, model, _tokens, samples, mps, budget = leg
    data = REPO_ROOT / yaml_rel
    name = data.stem
    out = RUN_DIR / predict_results_dir_name(model, name)
    if out.exists():
        shutil.rmtree(out)

    cmd = [
        sys.executable, "-m", "tt_bio.main", "predict", str(data),
        "--model", model,
        "--sampling_steps", str(CAPACITY_STEPS),
        "--diffusion_samples", str(samples),
        "--max_parallel_samples", str(mps),
        "--seed", str(SEED),
        "--single_sequence",
        "--write_pae",          # the per-sample PAE files this leg counts are opt-in
        "--out_dir", str(RUN_DIR),
    ]
    print(f"\n{'='*70}\n[capacity] {data.name} on {model}, "
          f"{samples} samples / {mps} per batch, "
          f"budget {budget:.1f} GiB\n{'='*70}", flush=True)

    row = {"model": f"capacity:{name}", "seconds": None, "peak_gib": None, "cifs": None,
           "paes": None, "gate": False, "error": None}
    log = out.parent / f"{name}_capacity.log"
    # tt_bio.tenstorrent.dram_peak appends its samples to this file. It has to be a file:
    # predict folds in a spawned worker whose stdout the live-progress view owns, so a
    # printed measurement is lost exactly when the gate collects it non-interactively.
    dram_log = out.parent / f"{name}_capacity_dram.log"
    out.parent.mkdir(parents=True, exist_ok=True)
    dram_log.unlink(missing_ok=True)
    t0 = time.monotonic()
    with open(log, "w") as fp:
        rc, timed_out = _run_fold(cmd, FOLD_TIMEOUT_S, cwd=REPO_ROOT, stdout=fp,
                                  stderr=subprocess.STDOUT,
                                  env={**os.environ, "TT_BIO_DRAM_PEAK": str(dram_log)})
    row["seconds"] = time.monotonic() - t0
    text = _fold_log_text(log)
    if timed_out:
        row["error"] = _with_hung_chip(f"predict timed out after {FOLD_TIMEOUT_S}s", text)
        return row
    if rc != 0:
        row["error"] = f"predict exited {rc}: {_fold_error(text)}"
        return row

    # dram_peak writes "[DRAM] <tag>: <x> GiB used (of <y> GiB)" per new high-water mark
    dram_text = dram_log.read_text(errors="replace") if dram_log.exists() else ""
    peaks = re.findall(r"^\[DRAM\] .*?: ([0-9.]+) GiB used", dram_text, re.M)
    if not peaks:
        row["error"] = (f"no [DRAM] samples in {dram_log.name} — the dram_peak probe did not "
                        f"run, so capacity was NOT measured (an unmeasured leg is a FAIL, "
                        f"never a pass by absence of evidence)")
        return row
    # A LOWER BOUND on the true peak, not the allocator high-water mark: dram_peak() only
    # samples where model code calls it, so this is the max over instrumented points rather
    # than over time. Adding a probe call in a hot region can raise the reported number
    # without anything using more memory -- which is exactly what happened in 2026-08 when
    # main carried no tag on the eager 4-D pair transition and reported 5.90 GiB for a leg
    # whose real peak was ~11.07. Reading a true peak is not affordable (ttnn.get_memory_view
    # drains the pipeline; a 117-aa fold goes 12.0 s -> 44.7 s under a dense census), so the
    # answer is to keep the probes where the memory actually is, and to calibrate the budgets
    # below against a measurement taken with those probes present.
    row["peak_gib"] = max(float(p) for p in peaks)

    struct_dir = out / "structures"
    row["cifs"] = len(sorted(struct_dir.glob(f"{name}*.cif"))) if struct_dir.exists() else 0
    row["paes"] = len(sorted(out.rglob("*_pae.npz")))
    # One CIF per sample plus the confidence-selected copy ({name}.cif), and exactly one PAE:
    # --write_pae on main writes the best sample's pae+pde only. Per-sample PAE files
    # ({name}_model_{k}_pae.npz) are NOT a main feature -- that write path lives on the
    # AbAg-XM campaign branch, so do not gate main on it.
    if row["cifs"] != samples or row["paes"] < 1:
        row["error"] = (f"expected {samples} CIFs and >=1 PAE, "
                        f"got {row['cifs']} and {row['paes']}")
        return row
    if row["peak_gib"] > budget:
        row["error"] = f"peak {row['peak_gib']:.2f} GiB over the {budget:.1f} GiB budget"
        return row

    row["gate"] = True
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
        # The two logs sit beside the results dir (predict owns everything inside it), so
        # clear them here too rather than leaving them in the repo root after every release.
        # --keep holds on to all three for debugging a failing leg.
        log.unlink(missing_ok=True)
        dram_log.unlink(missing_ok=True)
    return row


def run_capacity_all(keep: bool) -> dict:
    """Every capacity leg as one aggregate row, for full_parity_gate's single capacity
    entry: gate is the AND, peak the worst leg, per-leg rows under 'legs'."""
    rows = [run_capacity(keep, leg) for leg in CAPACITY_LEGS]
    return {"model": "capacity",
            "seconds": sum(r["seconds"] or 0 for r in rows),
            "peak_gib": max((r["peak_gib"] or 0) for r in rows),
            "cifs": sum(r["cifs"] or 0 for r in rows),
            "paes": sum(r["paes"] or 0 for r in rows),
            "gate": all(r["gate"] for r in rows),
            "error": next((r["error"] for r in rows if r["error"]), None),
            "legs": rows}


def _repo_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"],
                                       cwd=REPO_ROOT, text=True, timeout=5).strip()
    except Exception:
        return "unknown"


def _size_ladder_card_type() -> str:
    """Board-type key ('p150a', 'p300c', ...) for the per-card baseline lookup,
    reusing perf_regression's detector (tt-smi first, sysfs fallback; opens no
    device) so both gates key their baselines identically."""
    path = REPO_ROOT / "scripts" / "perf_regression.py"
    spec = importlib.util.spec_from_file_location("tt_bio_perf_regression", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.detect_card_type()


def _size_ladder_precondition(model: str):
    """A one-line reason this model cannot be folded here, or None.

    Checked once before the first fold rather than discovered by one. nesso1 needs the
    checkpoint's uncommitted 413 MB ccd.pkl, and without it every rung fails with a
    FileNotFoundError from inside a subprocess — twelve wasted model loads and an arm that
    reads as broken instead of unconfigured. An arm that fails for a reason nobody can act on
    is an arm someone switches off.

    It DOWNLOADS on a miss rather than refusing. find_ccd fetches the file now, so refusing
    here would skip an arm that would have run: the first rung would have downloaded it
    anyway. Doing it in the precondition just moves the one-time 413 MB out of the fold loop,
    which is what "before any device work" was always for. What still fails by name is the
    case nobody can fix by waiting: no file on disk and no way to fetch one.
    """
    if model == "opendde-v2":
        from tt_bio import weights
        miss = [k for k in ("opendde-v2", "opendde-v2-ccd") if not Path(weights.resolve(k)).exists()]
        return (f"opendde-v2 precondition: {', '.join(miss)} absent on this host -- set "
                f"TT_BIO_OPENDDE_V2 / TT_BIO_OPENDDE_V2_CONFORMERS or stage them under "
                f"<cache>/opendde-v2/; the ladder FAILS rather than skips, a skip is how "
                f"this model went unsized") if miss else None
    if model != "nesso1":
        return None
    try:
        from tt_bio.nesso1_input import find_ccd
        find_ccd(os.environ.get("NESSO_CACHE"))
    except Exception as e:                                               # noqa: BLE001
        return f"nesso1 precondition: {e}"
    return None


def _size_ladder_fixture(model: str, rung: int) -> Path:
    """The rung's input. nesso1 needs a ligand and an affinity property, so it brings its own
    ladder; every other model folds the shared apo fixture."""
    if model == "nesso1":
        return (REPO_ROOT / "perf" / "nesso1" / "inputs" / "ladder" / f"aa{rung}"
                / f"cdk2_{rung}.yaml")
    if model == "pxdesign":
        # ladder_<N>.yaml, not laczc_<N>.yaml: the laczc pair points at /work/targets2 and
        # /work/msa_sliced from the host it was authored on, so it does not resolve in a fresh
        # checkout. The ladder copy is repo-relative and carries no msa key.
        return REPO_ROOT / "perf" / "pxdesign" / "targets" / f"ladder_{rung}.yaml"
    if model == "rfd3":
        return REPO_ROOT / "perf" / "ceilrfd3" / "targets" / f"ladder_{rung}.json"
    if model == "boltzgen":
        # The rung is an atom count and the file is named by residues, so this is a lookup
        # rather than a format. The spec points at its .cif by a path relative to itself, so
        # both halves of the pair have to be committed side by side.
        return (REPO_ROOT / "tests" / "fixtures" / "boltzgen"
                / f"{SIZE_LADDER_BOLTZGEN_FIXTURES[rung]}.yaml")
    return REPO_ROOT / "perf" / "size512" / "fixtures" / f"cdk2x2_{rung}.yaml"


def _affinity_seconds(out_dir: Path):
    """The forward's own seconds from affinity.csv: nesso1's runtime_s."""
    csv_path = out_dir / "affinity.csv"
    if not csv_path.exists():
        return None
    with csv_path.open() as fh:
        rows = list(csv.DictReader(fh))
    vals = [float(r["seconds"]) for r in rows if r.get("seconds") and not r.get("error")]
    return max(vals) if vals else None


def _design_seconds(out_dir: Path):
    """The design trajectory's own seconds from `designs.json`, anywhere under out_dir.

    `tt-bio design` chooses its own subdirectory per model (rfd3 and pxdesign write
    `designs/`, boltzgen a ranked tree), so this globs rather than reconstructing the layout
    and duplicating that choice here. Max, not sum: the ladder's runtime is one trajectory's
    time and every row of one call carries the same value.
    """
    vals = []
    for path in out_dir.rglob("designs.json"):
        try:
            rows = json.loads(path.read_text())
        except Exception:
            continue
        vals += [float(r["runtime_s"]) for r in rows
                 if isinstance(r, dict) and r.get("runtime_s") is not None]
    return max(vals) if vals else None


def lever_census_flags() -> tuple:
    """The census's own lever names, so --size-ladder-record-lever cannot be given a typo."""
    path = REPO_ROOT / "scripts" / "lever_census.py"
    spec = importlib.util.spec_from_file_location("tt_bio_lever_census", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return tuple(f for f, *_rest in mod.LEVERS)


def _census_pythonpath_args() -> list:
    """`--pythonpath` for censusing an UNMERGED worktree.

    `lever_census.py` sets the child's PYTHONPATH to the hook dir alone on purpose, so a release
    run censuses the installed artifact and not somebody's checkout
    (`parity-gate-scores-installed-package-not-checkout`). That also means a pre-merge run of an
    arm scores the wrong code, and `--pythonpath` exists for exactly that. One env var, read in
    one place, unset in a release run.
    """
    p = os.environ.get("RELEASE_GATE_CENSUS_PYTHONPATH")
    return ["--pythonpath", p] if p else []


_SIZE_REFUSAL_RE = re.compile(r"^(?:[\w.]+\.)?SizeTooLargeError: *(\S.*)$")


def _size_limit_refusal(text: str) -> str | None:
    """The size guard's own one-line refusal for this fold, or None.

    A rung above a model's measured ceiling is not a failure to measure — it IS the
    measurement, and the arm has to carry it as one. ``tt_bio.size_limits`` refuses the
    input before any device work, so without this the 896/1024 rungs turn the whole arm
    red for every model whose ceiling is lower (opendde 544, pxdesign 768, openbind 960,
    protenix-v2 980) and the one number a user cares about — the size at which this model
    stops accepting work on this card — is thrown away as an error string.

    Deliberately NOT worked around with ``TT_BIO_SIZE_LIMIT=0``. The ceiling ladders set
    that to walk past the previous cap, which is the right thing for a ladder hunting the
    next wall and the wrong thing here: this arm measures what a user can actually submit,
    and the guard is what defines that.
    """
    # Only the traceback's FINAL line carries the message: `tt_bio.size_limits.SizeTooLargeError:
    # <why>`. The raise site is a multi-line call, so its source line -- `raise
    # SizeTooLargeError(` -- also contains the name, comes FIRST, and splitting on the name
    # there yields "(" . That is what opendde's four refused rungs recorded on 2026-09-20:
    # `"1152": "("`, a refusal whose reason is a bracket. Requiring the colon-and-message form
    # skips the source line, and taking the last match takes the raised exception rather than a
    # `raise ... from` cause. No match at all returns None, so the rung is recorded as an error
    # with the log text rather than as a refusal nobody can read.
    found = None
    for line in text.splitlines():
        m = _SIZE_REFUSAL_RE.match(line.strip())
        if m:
            found = m.group(1).strip()[:400]
    return found or None


def _keep_failed_fold_log(log: Path, label: str) -> str:
    """Copy a failed fold's log somewhere the next model will not delete, and say where.

    The scratch dir is removed whole per card, so the fold log a failure points at survives
    only until the runner starts the next model. rf3 failed at its 256 warm-up on two
    different cards on 2026-09-20 with `SpawnProcess-1 exit 1` -- "any other code prints its
    own fatal above", and above was gone both times. What reaches the campaign log is
    `_fold_error`'s 400 characters, which here was the generic worker-exited sentence and not
    the fatal.

    Never raises: this runs inside a path that is already reporting a failure, and a copy that
    throws would replace the fold's error with its own (see `_fold_log_text`).
    """
    keep = REPO_ROOT / "perf" / "sizegate" / "failures"
    dest = keep / f"{label}-{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}.log"
    try:
        keep.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(log, dest)
        return f"full log kept at {dest.relative_to(REPO_ROOT)}"
    except Exception as e:
        return f"the log could not be kept: {e}"


class _NoClock:
    """Stands in for the sampler when it cannot run, so the caller has nothing to sample
    rather than a clock nobody read."""
    clocks: dict = {}
    load: list = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_BY_PATH: dict = {}


def _load_by_path(rel: str):
    """Import a module of this repo by PATH, cached, or None if it will not load.

    Not `from perf.clocksample import during`: an `import` of a sibling tree needs REPO_ROOT
    on sys.path and this file keeps it off deliberately, so tt_bio resolves through the
    installed dist (see the import block at the top). Both callers below are instruments
    that must never take the gate down, so a failure to load returns None and the cell it
    would have filled stays empty.
    """
    if rel not in _BY_PATH:
        try:
            spec = importlib.util.spec_from_file_location(
                "_rg_" + rel.replace("/", "_").removesuffix(".py"), REPO_ROOT / rel)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            _BY_PATH[rel] = mod
        except Exception as e:
            print(f"  [size-ladder] {rel} did not load ({e})", flush=True)
            _BY_PATH[rel] = None
    return _BY_PATH[rel]


def _clock_during(period: float = 5.0):
    """perf/clocksample.py's `during`, sampling AICLK on a thread for the duration."""
    mod = _load_by_path("perf/clocksample.py")
    return _NoClock() if mod is None else mod.during(period=period)


def _size_ladder_structure(out_dir: Path) -> dict | None:
    """The geometry of the CIF this fold wrote, read while it is still on disk.

    The recorder clears its workdir at the end of the pass, so a rung's structure is read
    here or not at all. Every cell recorded before this was a runtime with nothing beside it
    saying the fold had folded anything: a kernel that returns fast and wrong is a speedup
    by this instrument's own reading. Reuses the five-model GPU benchmark's accuracy gate
    rather than a second CIF reader (it is pure stdlib for exactly this reason).

    WHAT IT IS NOT: a fold-quality verdict. The ladder folds at SIZE_LADDER_STEPS, and six
    diffusion steps does not converge. Measured on boltz2/256, same fixture, same seed, same
    card, only the step count moving (perf/sizegate/campaign/steps_ctl.log, 2026-09-20):

        steps   runtime   CA-CA median   breaks   Rg      plDDT
            6     11.7 s      137.17 A    100 %   111.1   0.526
           25     11.9 s        3.80 A      0 %    19.1   0.874
          100     19.6 s        3.81 A      0 %    19.2   0.870
          200     27.3 s        3.80 A      0 %    19.1   0.861

    So `geometry_ok` is False on every predict rung of this ladder and says nothing about the
    port: at 25 steps the same code folds a clean protein. The block is recorded because it
    is a cheap comparator ACROSS cells, pass to pass and arm to arm, where the config is held
    fixed. `steps` rides along so the verdict cannot be quoted out of that context.

    Never fails the rung. A parser bug in a read-only instrument must not be able to take a
    release gate down.
    """
    mod = _load_by_path("scripts/gpu_vs_tt/gpu5_accuracy_gate.py")
    if mod is None:
        return None
    cifs = sorted(out_dir.rglob("*.cif"))
    if not cifs:
        return None
    try:
        r = mod.gate(cifs[0], None, None)
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}
    return {"file": cifs[0].name, "steps": SIZE_LADDER_STEPS, "n_ca": r["n_ca"],
            "clash_frac": r.get("clash_frac"),
            "chain_break_frac": r.get("chain_break_frac"),
            "ca_ca_median_A": r.get("ca_ca_median_A"),
            "radius_of_gyration_A": r.get("radius_of_gyration_A"),
            "plddt_mean": r.get("plddt_mean"),
            "geometry_ok": r["pass"], "geometry_fail": r["fail"]}


def _aiclk_cell(clk) -> dict | None:
    """The clock this fold ran at, or None when it cannot be attributed to the folding card.

    tt-smi honours TT_VISIBLE_DEVICES, so with exactly one card granted its index 0 IS the
    card the fold ran on. Without that pin the recorder sees every chip on the box and index
    0 is whichever UMD enumerated first, which need not be the one folding, so the cell stays
    empty instead of carrying a clock read off a neighbour. On Blackhole the AICLK sets the
    fold time (800 MHz reads 21.90 s at 512 aa where the 1350 burst reads 14.69 s), so a
    runtime beside a clock from the wrong chip is worse than a runtime with no clock.

    The window is the whole SUBPROCESS, model load included, and the chip idles at 800 until
    compute starts. `min` and `max` are therefore exact and the median is only the fold's
    clock once the fold dominates the process. Measured both ways on this card: openbind at
    1280, a 360 s fold, reads 800/1350/1350 over 78 samples, median at the boost; boltz2 at
    256, a 7.5 s fold behind a ~20 s load, reads 800/800/1350 over 5, median at idle. Read
    the median on the long rungs and the max everywhere.
    """
    vis = (os.environ.get("TT_VISIBLE_DEVICES") or "").strip()
    if not vis or "," in vis:
        return None
    xs = sorted(clk.clocks.get(0, []))
    if not xs:
        return None
    return {"card": vis, "min": xs[0], "median": xs[len(xs) // 2], "max": xs[-1],
            "n": len(xs)}


def _load_cell(clk) -> dict:
    """The host's 1-min loadavg / nproc over the fold, sampled beside the clock.

    whglx ran at 8.5x nproc while the MGX rows re-recorded it, and nesso1's five reps at 256 aa
    read 10.5 to 89.9 s there: the scheduler, not the engine. The lever census is load-blind and
    stays valid; runtime_s is not, and the speed bar voids any comparison holding a rung above
    gate_guard.DEFAULT_LOAD_CEILING. A fold shorter than one sampling period gets the value at
    its end, so no cell is ever recorded without one.
    """
    xs = sorted(getattr(clk, "load", None) or [os.getloadavg()[0] / (os.cpu_count() or 1)])
    return {"max": round(xs[-1], 2), "median": round(xs[len(xs) // 2], 2), "n": len(xs)}


#: A size-ladder fold may take this many times its recorded runtime before it counts as hung.
#: FOLD_TIMEOUT_S alone is a floor, not a budget: opendde's 1536 rung on a Wormhole Galaxy is
#: recorded at 3992 s, so a flat 1800 s timed out every pass at that rung, and a rung recorded
#: at 1522 s (esmfold2/1536 on the same box) was one loaded host away from the same.
SIZE_LADDER_TIMEOUT_X = 3


#: {(model, rung): seconds}, filled from the baseline before a model's rungs are folded.
SIZE_LADDER_FOLD_TIMEOUTS: dict = {}


def _size_ladder_fold_timeouts(model: str, runtime_s: dict) -> dict:
    """Set and return {rung: seconds} a census fold of `model` may take at each rung."""
    out = {int(r): max(FOLD_TIMEOUT_S, math.ceil(SIZE_LADDER_TIMEOUT_X * float(t)))
           for r, t in (runtime_s or {}).items() if t}
    SIZE_LADDER_FOLD_TIMEOUTS.update({(model, r): t for r, t in out.items()})
    return out


def _run_census_fold(model: str, rung: int, workdir: Path, tag: str,
                     need_runtime: bool = True, tree: Path | None = None) -> dict:
    """One lever-census-wrapped fold of the cdk2x2_<rung> fixture. Returns
    {"levers": {flag: {resolved, served, declined, frac, how}}, "runtime_s": ...,
    "wall": ...} or {"error": ...}.

    scripts/lever_census.py wraps the predict CLI so every spawned worker dumps
    its lever counters (predict folds in spawned processes, so counters read in
    the launcher are always zero); the fold itself is the arm's cheap config
    (single-sequence, 6 steps, 1 sample, seed 0) — enough to resolve every guard
    without paying for a production fold. runtime_s comes from the fold's own
    results.json, which excludes model load and process startup.

    `tree` folds another checkout's tt_bio instead (the A/B reference, see
    SIZE_LADDER_AB_BAND) through the census's own `--pythonpath`, on the same fixture.
    """
    from tt_bio.main import predict_results_dir_name
    fixture = _size_ladder_fixture(model, rung)
    if not fixture.exists():
        return {"error": f"missing size-ladder fixture {fixture}"}
    label = f"{model}-{rung}-{tag}" + ("-ref" if tree else "")
    census_json = workdir / f"census_{label}.json"
    out_dir = workdir / f"out_{label}"
    log = workdir / f"{label}.log"
    shutil.rmtree(out_dir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    census = ([sys.executable, str(REPO_ROOT / "scripts" / "lever_census.py"),
               "--tt-bio", sys.executable, "--label", label, "--out", str(census_json)]
              + (["--pythonpath", str(tree)] if tree else _census_pythonpath_args()) + ["--"])
    if model == "nesso1":
        # `tt-bio affinity`, not `predict` — see the SIZE_LADDER_NESSO_* block. The census hook
        # runs in every process the CLI starts, launcher included, and this model folds in the
        # launcher, so the counters land the same way they do for a spawned predict worker.
        cmd = census + [
            "-m", "tt_bio.main", "affinity", str(fixture),
            "--model", "nesso1", "--trunk", "bf16",
            "--recycling_steps", str(SIZE_LADDER_NESSO_RECYCLING),
            "--tokens_budget", str(SIZE_LADDER_NESSO_TOKENS_BUDGET),
            "--out_dir", str(out_dir),
        ]
        if os.environ.get("NESSO_CACHE"):
            cmd += ["--cache", os.environ["NESSO_CACHE"]]
    elif model in SIZE_LADDER_DESIGN:
        # `tt-bio design`, one design, at the model's own step count — see SIZE_LADDER_DESIGN.
        cmd = census + [
            "-m", "tt_bio.main", "design", str(fixture),
            "--model", model,
            "--num_designs", "1",
            "--out_dir", str(out_dir),
        ] + (["--seed", str(SEED)] if SIZE_LADDER_DESIGN[model]["seeded"] else []) \
          + list(SIZE_LADDER_DESIGN[model]["steps"])
    else:
        cmd = census + [
            "-m", "tt_bio.main", "predict", str(fixture),
            "--model", model,
            "--single_sequence",
            "--sampling_steps", str(SIZE_LADDER_STEPS),
            "--diffusion_samples", "1",
            "--seed", str(SEED),
            "--out_dir", str(out_dir),
        ]
    env = None
    if HOST_THREADS:
        # Through the environment, not --host_threads: `affinity` and most `design` models have
        # no such option, and every CLI's own cap fills in only what the environment left unset.
        from tt_bio import runtime
        env = {**os.environ, **runtime.host_thread_cap_env(1, HOST_THREADS)}
    t0 = time.monotonic()
    with open(log, "w") as fp, _clock_during() as clk:
        timeout_s = SIZE_LADDER_FOLD_TIMEOUTS.get((model, int(rung)), FOLD_TIMEOUT_S)
        rc, timed_out = _run_fold(cmd, timeout_s, cwd=tree or REPO_ROOT, env=env,
                                  stdout=fp, stderr=subprocess.STDOUT)
    wall = time.monotonic() - t0
    aiclk, load = _aiclk_cell(clk), _load_cell(clk)
    if timed_out:
        error = _with_hung_chip(f"census fold timed out after {timeout_s}s", _fold_log_text(log))
        return {"error": f"{error} ({_keep_failed_fold_log(log, label)})"}
    if rc != 0:
        text = _fold_log_text(log)
        refusal = _size_limit_refusal(text)
        if refusal:
            return {"refused": refusal}
        return {"error": f"census fold exited {rc}: {_fold_error(text)}"
                         f" ({_keep_failed_fold_log(log, label)})"}
    try:
        census = json.loads(census_json.read_text())
    except Exception as e:
        return {"error": f"census artifact unreadable: {e}"}
    levers = {}
    for r in census["rows"]:
        served, declined = r["served"], r["declined"]
        total = (served or 0) + (declined or 0)
        # never-reached (0/0) reads as frac 0.0 = dark; not-imported stays None
        frac = (served / total) if total else (0.0 if served == 0 else None)
        levers[r["flag"]] = {"resolved": r["resolved"], "served": served,
                             "declined": declined, "frac": frac, "how": r["how"]}
        # The clause the guard declined on, aggregated by reason (see
        # lever_census.REJECTS_ATTR). This is what makes an exemption entry evidence:
        # "dark because m_tiles=64 does not divide the tuned block" instead of a story.
        if r.get("rejects"):
            levers[r["flag"]]["rejects"] = r["rejects"]
    if model == "nesso1":
        runtime_s = _affinity_seconds(out_dir)
        where = "affinity.csv"
    elif model in SIZE_LADDER_DESIGN:
        runtime_s, where = _design_seconds(out_dir), "designs.json"
        if runtime_s is None:
            # pxdesign is the only design model that writes a per-design manifest
            # (tt_bio/pxdesign/design.py). rfd3 and boltzgen deliver CIFs and nothing
            # carrying a time, so their rung is this process's own wall instead: the same
            # trajectory plus one weight load and one device open. That is an OVER-estimate
            # by a size-independent constant, which biases a fitted exponent DOWN — the safe
            # direction, since it cannot manufacture a steeper scaling than the model has.
            # Named here and in the entry so no reader mistakes a wall for a designs.json
            # runtime_s, and both the record and the check read it the same way, so the band
            # compares like with like.
            runtime_s, where = wall, "the run's own wall (no designs.json)"
    else:
        results = out_dir / predict_results_dir_name(model, fixture.stem) / "results.json"
        where = results.name
        runtime_s = None
        if results.exists():
            try:
                rows = json.loads(results.read_text())
                ts = [row["runtime_s"] for row in rows
                      if row.get("status") == "ok" and row.get("runtime_s") is not None]
                runtime_s = max(ts) if ts else None
            except Exception:
                runtime_s = None
    if runtime_s is None and need_runtime:
        return {"error": f"no runtime_s in {where} (fold ok but timing missing)"}
    return {"levers": levers, "runtime_s": runtime_s, "wall": wall, "runtime_src": where,
            "census_json": census_json, "grid": census.get("grid"), "aiclk": aiclk,
            "load": load, "structure": _size_ladder_structure(out_dir)}


def _size_ladder_dark(entry: dict) -> bool:
    """A lever counts as dark when it resolved ON yet served no call. setlen
    levers have no served counter; their dark state is a non-empty overflow set.
    not-imported / False / off-by-design levers are absent, not dark. "none" is what a per-site
    flag (`tenstorrent.site_flags_on`) resolves to when no site of the model turned it on, so it
    is off too: read as on, it demanded an exemption at every rung of nesso1, which has no
    triangle-attention site to put TRIATT_SDPA_HIFI on."""
    if entry["resolved"] in ("False", "not-imported", "MISSING", "None", "none", ""):
        return False
    if entry.get("how") == "setlen":
        return bool(entry.get("declined"))
    return entry.get("served") == 0


def _size_ladder_exemption_findings(base_levers: dict, where: str) -> list:
    """Every dark-and-ON lever in the baseline must carry a one-line reason."""
    findings = []
    for flag, b in base_levers.items():
        if _size_ladder_dark(b):
            reason = (b.get("reason") or "").strip()
            if not reason or reason.startswith("TODO"):
                findings.append(f"{where} {flag}: dark (resolved {b['resolved']}, "
                                f"served {b['served']}, declined {b['declined']}) with no "
                                f"exemption reason in the baseline")
    return findings


def _size_ladder_clause_finding(b: dict, c: dict, flag: str, where: str):
    """Same fired fraction, different clause: the guard is refusing for a reason it did not
    refuse for when the baseline was taken. That is a behaviour change with no timing
    signature at all, so nothing else in this arm can see it — but two states are not that,
    and reading them as one is how this arm went red on main for an instrument change.

    A missing `rejects` means the clause was NOT MEASURED, not "declined for no reason":

      * The baseline has no clause but had declines to record one for. Every baseline taken
        before 95033b2f is in that state for the six wrap-counted levers, because the census
        could not report their clause yet. Compared against today's census that reads as three
        guards changing their mind on every model at every rung, and it is why the arm has been
        failing on main since that commit rather than since anything changed behaviour.
      * Neither side declined. A guard with 0 declines has no clause to have; a clause sitting
        on such an entry is a recording artifact, which is what REBLOCK_PERMUTE_GATED carried
        from the shared REJECTS dict it used to be misattributed.

    THE RULE this implies, alongside the L1-budget leg's: an instrument change that widens what
    the baseline compares re-records in the same commit. Adding a field to the census and not
    re-recording turns the arm red for a reason no reviewer can distinguish from a real one.
    """
    if not b.get("rejects") and (b.get("declined") or 0) > 0:
        return None
    if not (b.get("declined") or 0) and not (c.get("declined") or 0):
        return None
    bs, cs = sorted(b.get("rejects") or {}), sorted(c.get("rejects") or {})
    return None if bs == cs else f"{where} {flag}: decline clause {bs} -> {cs}"


def _rfd3_fusion_expected(steps: int) -> dict:
    """The R4 lever census expected at `steps` timesteps, closed-form.

    Measured at three step counts, not fitted at one: the fold census at 3 timesteps (state doc
    §21.2), at 200 (§22.2) and at 4 (this arm's own first run, §24) all satisfy these three
    expressions exactly. `serving` is the pair Transition's hidden=256 half, the half that can
    take the split at 685 tokens; the hidden=512 half declines on the chunk-height guard at the
    shipped L1 budget, which is why declined equals `serving` rather than zero.

    Region 1's DECLINE count is deliberately not here. Nothing counted it before `PVSTATS` grew
    its second slot, so it has exactly one measurement (108 at 4 timesteps, where the closed form
    §23.3 predicted from prose gave 216) and one point cannot pin a formula. What region 1 needs
    gated is which SITE it serves, and the two clause assertions below do that directly.

    A formula rather than constants so the arm still holds if the step count moves.
    """
    serving = 4 * (steps - 1) + 2
    return {"pv_served": 9 * (steps - 1),
            "fc1_served": 11 * serving,
            "fc1_declined": serving}


def _rfd3_fusion_findings(rows: dict, steps: int, serve: bool) -> list:
    """Findings for one leg's census rows. `serve` picks which side of the predicate is correct.

    `serve=True` is the R4 leg: exact counts from the formula, plus the two clauses that pin the
    SITE rather than the count. `serve=False` is the small leg, where every call must decline.

    Exact counts, not a `served > 0` band: a lever serving one call of twenty-seven passes
    `served > 0` and is precisely the regression the arm exists to catch.
    """
    out = []
    for flag in RFD3_FUSION_FLAGS:
        r = rows.get(flag)
        if r is None:
            out.append(f"{flag}: no census row -- the lever is not registered in "
                       f"lever_census.LEVERS, so nothing below was measured")
        elif r["resolved"] != "True":
            out.append(f"{flag}: resolved '{r['resolved']}', not 'True' -- the lever is off for "
                       f"this fold, so the counts below measure the plumbing and not the guard")
    if out:
        return out

    pv, fc1 = rows["RFD3_SOFTMAX_PV_FUSED"], rows["RFD3_FC1_SPLIT_SILU"]
    if not serve:
        for flag, r in (("RFD3_SOFTMAX_PV_FUSED", pv), ("RFD3_FC1_SPLIT_SILU", fc1)):
            if (r["served"] or 0) != 0:
                out.append(f"{flag}: served {r['served']} calls at 40 tokens / 419 atoms, where "
                           f"the guard must decline every one -- a lever firing outside the "
                           f"shapes it was proven bit-exact on is a wrong structure, not a slow "
                           f"one")
        return out

    exp = _rfd3_fusion_expected(steps)
    if pv["served"] != exp["pv_served"]:
        what = ("served nothing at all, so the lever is dark" if not pv["served"]
                else "serve count moved")
        out.append(f"RFD3_SOFTMAX_PV_FUSED: {what} -- R4 census served {pv['served']}, "
                   f"expected {exp['pv_served']} at {steps} timesteps")
    got = (fc1["served"], fc1["declined"])
    want = (exp["fc1_served"], exp["fc1_declined"])
    if got != want:
        what = ("served nothing at all, so the lever is dark" if not got[0]
                else "serve rate moved")
        out.append(f"RFD3_FC1_SPLIT_SILU: {what} -- R4 census served/declined {got}, "
                   f"expected {want} at {steps} timesteps")

    prej = pv["rejects"] or {}
    if RFD3_FUSION_PV_DECLINE not in prej:
        out.append(f"RFD3_SOFTMAX_PV_FUSED: no '{RFD3_FUSION_PV_DECLINE}' clause in the R4 "
                   f"rejects {sorted(prej)} -- the expected decline site stopped being reached")
    served_key = [k for k in prej if RFD3_FUSION_PV_SERVED_KEY in k]
    if served_key:
        out.append(f"RFD3_SOFTMAX_PV_FUSED: declined at the gathered key width "
                   f"({', '.join(sorted(served_key))}) -- that site is the whole win and must "
                   f"never decline at R4")

    frej = fc1["rejects"] or {}
    if frej.get(RFD3_FUSION_FC1_DECLINE) != exp["fc1_declined"]:
        out.append(f"RFD3_FC1_SPLIT_SILU: the chunk-height clause fired "
                   f"{frej.get(RFD3_FUSION_FC1_DECLINE)} times, expected {exp['fc1_declined']} "
                   f"-- R4 rejects are {sorted(frej)}")
    # `no-pinned-config` at hidden=256 is the ONE call per chunk shape that paid to find out
    # whether calibration has anything to pin. It still took the split -- which is why `served`
    # above is unaffected by it -- and it is amortised to nothing in a production fold, so it is
    # a per-shape constant and not a rate. Any OTHER clause is region 2 declining somewhere it
    # was not declining before.
    other = [k for k in frej
             if k != RFD3_FUSION_FC1_DECLINE and not k.endswith("no-pinned-config")]
    if other:
        out.append(f"RFD3_FC1_SPLIT_SILU: unexpected R4 decline clause(s) {sorted(other)}")
    return out


def _rfd3_fusion_census_fold(spec: Path, label: str, workdir: Path) -> dict:
    """One lever-census-wrapped RFD3 design of `spec`. {"rows": {flag: row}} or {"error": ...}.

    Through the CLI, not in process: `tt-bio design` folds in a spawned worker, so counters read
    in the launcher are always zero and only lever_census.py's generated `sitecustomize.py`
    reaches the process that does the work.
    """
    out_dir = workdir / f"out_{label}"
    census_json = workdir / f"census_{label}.json"
    log = workdir / f"{label}.log"
    shutil.rmtree(out_dir, ignore_errors=True)
    workdir.mkdir(parents=True, exist_ok=True)
    cmd = ([sys.executable, str(REPO_ROOT / "scripts" / "lever_census.py"),
            "--tt-bio", sys.executable, "--label", label, "--out", str(census_json)]
           + _census_pythonpath_args() + ["--"]
           + _rfd3_design_cmd(out_dir, 1, RFD3_FUSION_TIMESTEPS, spec=spec)[1:])
    with open(log, "w") as fp:
        rc, timed_out = _run_fold(cmd, RFD3_FUSION_TIMEOUT_S, cwd=REPO_ROOT,
                                  env={**RFD3_FUSION_ENV, **os.environ},
                                  stdout=fp, stderr=subprocess.STDOUT)
    if timed_out:
        return {"error": _with_hung_chip(f"{label}: design timed out after {RFD3_FUSION_TIMEOUT_S}s",
                                         _fold_log_text(log))}
    if rc != 0:
        return {"error": f"{label}: design exited {rc}: "
                         f"{_fold_error(_fold_log_text(log))}"}
    # A design that wrote no structure censuses zero for reasons that have nothing to do with
    # either lever, so assert the fold happened before reading a single counter.
    if not sorted(out_dir.rglob("*.cif")):
        return {"error": f"{label}: design wrote no CIF, so its census means nothing"}
    try:
        census = json.loads(census_json.read_text())
    except Exception as e:
        return {"error": f"{label}: census artifact unreadable: {e}"}
    return {"rows": {r["flag"]: r for r in census["rows"]}}


def run_rfd3_fusion(keep: bool) -> dict:
    """Census both fusion fixtures and assert the opposite verdict on each. Returns a result row."""
    workdir = RUN_DIR / "rfd3_fusion_gate"
    if workdir.exists() and not keep:
        shutil.rmtree(workdir)
    row = {"model": "rfd3-fusion", "seconds": None, "gate": False, "error": None,
           "findings": [], "legs": {}}
    for spec in (RFD3_FUSION_R4_SPEC, RFD3_FUSION_SMALL_SPEC):
        if not spec.exists():
            row["error"] = f"missing rfd3-fusion fixture {spec}"
            return row

    t0 = time.monotonic()
    for label, spec, serve in (("R4", RFD3_FUSION_R4_SPEC, True),
                               ("iai", RFD3_FUSION_SMALL_SPEC, False)):
        print(f"\n{'='*70}\n[rfd3-fusion] censusing {spec.name} "
              f"({RFD3_FUSION_TIMESTEPS} steps, both levers forced on, must "
              f"{'serve' if serve else 'decline'})\n{'='*70}", flush=True)
        r = _rfd3_fusion_census_fold(spec, label, workdir)
        if "error" in r:
            row["error"] = r["error"]
            row["seconds"] = time.monotonic() - t0
            return row
        leg = {}
        for flag in RFD3_FUSION_FLAGS:
            c = r["rows"].get(flag, {})
            leg[flag] = {"resolved": c.get("resolved"), "served": c.get("served"),
                         "declined": c.get("declined"), "rejects": c.get("rejects")}
            print(f"[rfd3-fusion] {label} {flag}: resolved {c.get('resolved')}, "
                  f"served {c.get('served')}, declined {c.get('declined')}, "
                  f"clauses {sorted(c.get('rejects') or {})}", flush=True)
        row["legs"][label] = leg
        row["findings"] += [f"{label}: {f}"
                            for f in _rfd3_fusion_findings(r["rows"],
                                                           RFD3_FUSION_TIMESTEPS, serve)]
    row["seconds"] = time.monotonic() - t0
    exp = _rfd3_fusion_expected(RFD3_FUSION_TIMESTEPS)
    print(f"[rfd3-fusion] expected at {RFD3_FUSION_TIMESTEPS} timesteps: "
          f"pv served {exp['pv_served']}, "
          f"fc1 {exp['fc1_served']}/{exp['fc1_declined']} (served/declined)", flush=True)
    row["gate"] = not row["findings"]
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return row


def _size_ladder_compare_levers(base: dict, cur: dict, where: str) -> list:
    """Findings comparing one rung's lever census against the baseline. The rules
    are the five in the SIZE_LADDER comment block above."""
    findings = []
    for flag, b in base.items():
        c = cur.get(flag)
        if c is None:
            findings.append(f"{where} {flag}: in baseline but missing from the census "
                            f"(lever removed? re-record the baseline)")
            continue
        if c["resolved"] != b["resolved"]:
            findings.append(f"{where} {flag}: resolved '{b['resolved']}' -> "
                            f"'{c['resolved']}' (default or threshold constant changed)")
            continue
        if b.get("how") == "setlen":
            if (c["declined"] or 0) != (b["declined"] or 0):
                findings.append(f"{where} {flag}: overflow-set size "
                                f"{b['declined']} -> {c['declined']}")
            continue
        fb, fc = b["frac"], c["frac"]
        if fb is None or fc is None:
            continue  # not-imported; the resolved equality above gates import drift
        if (fb == 0.0) != (fc == 0.0):
            # Name the clause it went dark ON: that is the mechanism, and it is the
            # difference between "K2 stopped firing" and "K2 stopped firing because
            # fill_preconditions rejects a padded mask", which is the actual defect.
            #
            # First separate darkness from an UNOBSERVED rung. `frac` above is
            # `served / total if total else 0.0`, so a lever the census saw zero calls of
            # reads 0.0 -- byte-identical to one that declined every call. Those are
            # different facts with different remedies: a declining lever records a reject
            # clause and wants investigating, an unobserved one records nothing and wants
            # re-running. Boltz-2 hit this on 2026-09-20: seven levers at 768 aa and 896 aa
            # read served 0 declined 0 with rc=0 and the same 11x10 grid, and were all
            # reported as "went dark" while 512 aa and 1024 aa served 72/560/3. Verdict is
            # unchanged -- this is still a finding and still fails the arm -- only the
            # sentence is, because the old one sent the reader after seven regressions that
            # were one unmeasured fold.
            if fc == 0.0 and not (c["served"] or 0) and not (c["declined"] or 0):
                findings.append(
                    f"{where} {flag}: census observed NO calls (served 0, declined 0) where "
                    f"the baseline recorded {b['served']} served / {b['declined']} declined "
                    f"-- this rung was not measured, so re-run it rather than reading it as "
                    f"darkness")
                continue
            clause = ", ".join(sorted(c.get("rejects") or {})) if fc == 0.0 else ""
            findings.append(f"{where} {flag}: frac {fb:.3f} -> {fc:.3f} "
                            f"({'went dark' if fc == 0.0 else 'started firing'}"
                            + (f" on {clause}" if clause else "") + ")")
        elif _size_ladder_clause_finding(b, c, flag, where):
            findings.append(_size_ladder_clause_finding(b, c, flag, where))
        elif abs(fc - fb) > SIZE_LADDER_FRAC_TOL:
            # Upward is a lever reaching more calls (a staging widened it), downward is
            # partial darkness; release_next re-records the first and fixes the second.
            findings.append(f"{where} {flag}: frac {fb:.3f} -> {fc:.3f} exceeds the "
                            f"{SIZE_LADDER_FRAC_TOL} band "
                            f"({'fires more' if fc > fb else 'partial darkness'})")
    for flag in cur:
        if flag not in base:
            if cur[flag].get("resolved") == "not-imported":
                # `collect()` emits a row for every entry in LEVERS, imported or not, so
                # registering a model-scoped lever would otherwise report a finding at every
                # rung of every ladder model until the baseline is re-recorded -- to write rows
                # that all read `not-imported`. This is the same rule the loop above already
                # applies to a not-imported lever the baseline DOES know about (`fb is None or
                # fc is None: continue`): nothing was measured, so nothing can be stale, and a
                # lever no ladder model imports cannot be dark either. If a ladder model ever
                # starts importing it, `resolved` reads True/False and the finding fires again.
                continue
            findings.append(f"{where} {flag}: new lever not in the baseline "
                            f"(re-record with --size-ladder-record)")
    return findings


def _size_ladder_model_rungs(model: str, want=None, card: str | None = None) -> tuple:
    """This model's own ladder, ascending, narrowed to ``rungs`` when the caller named them.

    A design model is walked on its own axis (SIZE_LADDER_DESIGN), so the fold rungs do not
    apply to it: pxdesign's 768 is 768 TARGET residues against a fold's 768 tokens, and its
    top rung is set by how far its own fixture source can be cut. A fold model whose guard
    reaches past the shared ladder carries its own extra top rungs (SIZE_LADDER_EXTRA_RUNGS),
    and a board held to a higher bar than the shared ladder adds the rungs that reach it
    (SIZE_LADDER_CARD_RUNGS). ``card`` names that board and defaults to the one this process
    is running on, so a check reading a cell recorded elsewhere asks about the right ladder.

    ``want`` (from --size-ladder-rungs) FILTERS each model's ladder rather than replacing it,
    so a resume pass naming 1088 measures rf3 there and measures nothing for the models whose
    ladder has no such rung, instead of folding them at a size they have no fixture for.
    """
    if model in SIZE_LADDER_CARD_ONLY:
        board = card
        if board is None:
            try:
                board = _size_ladder_card_type()
            except Exception:                                                # noqa: BLE001
                board = ""
        if board not in SIZE_LADDER_CARD_ONLY[model]:
            return ()
    if model in SIZE_LADDER_DESIGN:
        ladder = tuple(SIZE_LADDER_DESIGN[model]["rungs"])
    else:
        ladder = tuple(sorted(set(SIZE_LADDER_RUNGS)
                              | set(SIZE_LADDER_EXTRA_RUNGS.get(model, ()))
                              | set(_size_ladder_card_rungs(card))))
    return ladder if want is None else tuple(n for n in ladder if n in want)


def _size_ladder_measure_model(model: str, rungs, workdir: Path,
                               reps_sigma: int, reps_other: int, prior: dict | None = None) -> dict:
    """Census-fold every rung, discarding the first fold AT EACH RUNG, then report.

    `prior` is {rung: [fold, ...]}, the "runs" an earlier call on this card returned. A rung in it
    is warm and its folds count as reps, so a re-measure at more reps folds only the missing ones.
    Re-folding them cost rf3 on a Wormhole chip four folds a rung where two would do, about 85 min,
    and the record leg ran out of budget (rec-c2b4b898e, 10-14).

    Returns {"levers": {rung: ...}, "runtime_s": {rung: median}, "sigma": relative
    runtime noise at the sigma rung | None, "census_jsons": {rung: path}} or
    {"error": ...}.
    "drift" lists any rep-to-rep difference the check's own comparator would call a finding.

    The discard is per rung, not one warm-up at the smallest rung, because the JIT
    kernel cache is keyed by SHAPE: folding 256 aa does not warm 512 aa. Measured on
    esmfold2 at 512 aa, five reps after a 256 aa warm-up: 82.3, 47.9, 49.8, 51.0,
    52.5 s. Keeping the first reads sigma = 25.4 % and a +-2.66 exponent band, which
    would have recorded esmfold2 as "cannot be gated cheaply"; dropping it reads
    sigma = 3.9 % and +-0.40, tighter than boltz-2. The old one-warm-up-per-model
    policy was calibrated on boltz-2, where a single fold is enough -- the same
    one-size-fits-all mistake this whole arm exists to catch, in the arm itself.
    """
    levers, runtimes, census_jsons, refused = {}, {}, {}, {}
    sigma, grid, drift, runtime_src = None, None, [], None
    # Every rep's runtime, and the clock each rep ran at. The median is what the check
    # reads; these are what make it interpretable. One number per cell cannot say whether
    # 195.1 at 1152 and 196.3 at 1088 are an inversion or two draws from one spread, and it
    # cannot say whether a cell that moved between passes moved because the engine did or
    # because the chip was at 800 MHz instead of 1350.
    reps_s, aiclk, load, structure = {}, {}, {}, {}
    # Per-rung noise, not just the middle rung's. The loop below already has every rep's
    # runtime for every rung, so this costs no folds -- it was being thrown away.
    sigmas = {}
    sigma_rung = _size_ladder_sigma_rung(model)
    sigma_rungs = _size_ladder_sigma_rungs(model)
    sigmas, folds = {}, {}
    for rung in rungs:
        reps = reps_sigma if rung in sigma_rungs else reps_other
        runs = list((prior or {}).get(str(rung), ()))[:reps]
        guard = None
        for rep in range(len(runs) + 1 if runs else 0, reps + 1):
            r = _run_census_fold(model, rung, workdir,
                                 "warmup" if rep == 0 else f"rep{rep - 1}")
            if r.get("refused"):
                guard = r["refused"]
                break
            if r.get("error"):
                # Carry the rungs that already measured. Rungs run in ascending order, so a
                # failure at the top rung used to discard three good measurements and print "-"
                # in every cell, which reads as "this model cannot fold at all" instead of "this
                # model folds up to 640 and died at 768". That cost a bisect on 2026-08-23 to
                # recover information the leg already had.
                return {"error": f"rung {rung} "
                                 f"{'warm-up' if rep == 0 else f'rep {rep - 1}'}: "
                                 f"{r['error']}",
                        "runtime_s": runtimes, "partial": True}
            if rep == 0:
                continue          # cold: kernels for this shape compile on this fold
            grid = grid or r.get("grid")
            runtime_src = runtime_src or r.get("runtime_src")
            runs.append(r)
        if guard:
            # Rungs run ascending and a guard is monotone in size, so every rung above this
            # one is refused too — but they are still walked, because "refused at 896 and at
            # 1024" and "refused at 896, unknown at 1024" are different records and only one
            # of them is a measurement.
            refused[str(rung)] = guard
            print(f"  [size-ladder] {model}/{rung}: refused by the size guard — {guard}",
                  flush=True)
            continue
        # Compare the reps with the CHECK's own comparator, so "reproduces" means exactly what
        # the check will later demand of this baseline and nothing more. Comparing raw
        # served/declined instead, which is what this did when it was written, refuses to
        # record any model whose call COUNT jitters even though the check never reads a count:
        # nesso1/256 on p300c folds 316/332/321/337 declines over four reps, every one of them
        # 0 served on the same single reject clause, which is a pass under every rule the check
        # has. A guard stricter than the thing it guards blocks the recording it exists to make
        # honest.
        for i, r in enumerate(runs[1:], 1):
            for f in _size_ladder_compare_levers(runs[0]["levers"], r["levers"],
                                                 f"{model}/{rung} rep0 vs rep{i}"):
                if f not in drift:
                    drift.append(f)
        folds[str(rung)] = runs
        levers[str(rung)] = runs[0]["levers"]
        census_jsons[str(rung)] = runs[0]["census_json"]
        if runs[0].get("structure"):
            structure[str(rung)] = runs[0]["structure"]
        ts = [r["runtime_s"] for r in runs]
        runtimes[str(rung)] = round(statistics.median(ts), 2)
        reps_s[str(rung)] = [round(t, 2) for t in ts]
        cells = [r["aiclk"] for r in runs if r.get("aiclk")]
        if cells:
            # min and max are the true extremes over every sample of every rep. The
            # per-rep medians are listed rather than collapsed, because a median of
            # medians is not a median of the samples and would read as if it were.
            aiclk[str(rung)] = {"card": cells[0]["card"],
                                "min": min(c["min"] for c in cells),
                                "max": max(c["max"] for c in cells),
                                "rep_median": [c["median"] for c in cells],
                                "n": sum(c["n"] for c in cells)}
        loads = [r["load"] for r in runs if r.get("load")]
        if loads:
            load[str(rung)] = {"max": max(c["max"] for c in loads),
                               "rep_median": [c["median"] for c in loads]}
        if rung in sigma_rungs and len(ts) > 1:
            sigmas[str(rung)] = round(statistics.stdev(ts) / statistics.mean(ts), 4)
            if rung == sigma_rung:
                sigma = sigmas[str(rung)]
    if not runtimes and refused:
        return {"error": f"every rung requested ({','.join(map(str, rungs))}) is above this "
                         f"model's size guard: {next(iter(refused.values()))}",
                "refused": refused}
    return {"levers": levers, "runtime_s": runtimes, "sigma": sigma, "sigmas": sigmas,
            "runtime_src": runtime_src, "runtime_reps_s": reps_s, "aiclk": aiclk,
            "load": load, "structure": structure,
            "census_jsons": census_jsons, "grid": grid, "drift": drift,
            "refused": refused, "runs": folds}


def _size_ladder_record_refusal(meas: dict) -> str | None:
    """Why this measurement may not become a baseline, or None.

    A census that does not reproduce on the recording card is not evidence. This used to
    print a warning and record rep 0 anyway, which is how a transient becomes the release
    reference: nesso1/256 recorded an `l1_dest_is_faster:288x288x128` reject clause that no
    later fold reproduced, and the check then failed against the baseline the record run had
    just written.
    """
    if meas.get("error"):
        return meas["error"]
    if meas.get("drift"):
        return ("census does not reproduce across reps, so no baseline was recorded: "
                + "; ".join(meas["drift"]))
    return None


def _size_ladder_exp_rungs(model: str) -> tuple:
    """The rungs this model's exponent band is gated over.

    SIZE_LADDER_EXP_RUNGS is 256/512/768 RESIDUES. A design model walks its own axis, so for
    boltzgen that names three rungs an atom ladder does not have and never will, and the arm
    would record "no interval to exponent over" for a ladder that has five of them. Each
    design entry carries its own; the fold arm keeps the shared set.
    """
    if model in SIZE_LADDER_DESIGN:
        return tuple(SIZE_LADDER_DESIGN[model]["exp_rungs"])
    return SIZE_LADDER_EXP_RUNGS


def _size_ladder_sigma_rungs(model: str) -> tuple:
    """Every rung the runtime noise is measured at: the middle gated rung, and the LOWEST.

    One sigma used to do two jobs. It sets the exponent TOLERANCE, which is why it is measured
    at the middle rung (see _size_ladder_sigma_rung), and it sets how many folds each rung is
    measured over, which needs the noisiest rung instead. Those are not the same rung, and the
    smallest one is where the arm keeps false-redding: runtime_s carries a size-independent
    host term, so the smallest rung is mostly made of it and is the rung that moves.

    Measured on qb1 p150a, boltz2, 256 aa, benchlocked, AICLK pinned and sampled at 1350 MHz,
    ten fresh processes: the 256 cell drew 7.6-10.6 s while 512 drew 15.0-15.7 s over six. Two
    independent single draws of k(256->512) disagree by more than the +-0.50 band 0.9 % of the
    time at one rep and 0.1 % at three. boltz2's p300c entry carries reps=1, off a sigma of
    0.41 % measured at 512 on a quiet box, and its 256 rung has failed the gate at four
    commits. A median cannot be triggered by noise the sigma rung never saw.
    """
    exp = _size_ladder_exp_rungs(model)
    if not exp:
        return ()
    return tuple(dict.fromkeys((exp[len(exp) // 2], exp[0])))


def _size_ladder_sigma_rung(model: str):
    """The rung the runtime noise floor is measured at: the MIDDLE gated rung, or None.

    That is exactly 512 for the fold arm, which is where it was hardcoded. Stating it as a
    position rather than a number is what carries it to a ladder in another unit, and it is
    the reading the tolerance needs anyway: sigma sets the band for the intervals either side
    of it, so it has to be measured inside them and not off one end.
    """
    exp = _size_ladder_exp_rungs(model)
    return exp[len(exp) // 2] if exp else None


def _size_ladder_overloaded(load: dict | None, rungs) -> str | None:
    """The first of ``rungs`` whose fold ran above the gate's load ceiling, as a reason, or None.

    A rung timed at 8x nproc measures the scheduler: nesso1's five 256 aa reps on whglx read
    10.5 to 89.9 s. An exponent over such a rung is noise in both directions, so a baseline must
    not record one and a check must not fail on one. A cell with no load stamp predates the
    stamp and is not judged here.
    """
    for r in rungs:
        x = ((load or {}).get(str(r)) or {}).get("max")
        if x is not None and x > gate_guard.DEFAULT_LOAD_CEILING:
            return (f"{r} aa was timed at {x:.1f}x nproc, above the "
                    f"{gate_guard.DEFAULT_LOAD_CEILING}x load ceiling")
    return None


def _size_ladder_exponent_block(model: str, runtimes: dict, sigma, sigmas: dict | None = None,
                                load: dict | None = None):
    """Baseline exponent entries per consecutive rung pair: k with a tolerance
    derived from the measured noise floor. Returns (block, skip_reason).

    An exponent has TWO rungs and they do not share a noise level. Until 2026-09-18 this
    propagated the MIDDLE rung's sigma into every interval, i.e. it assumed the lowest rung is
    as quiet as the rung sigma was measured at. It is not: on p300c the 256 aa cell folds in
    4-9 s and its two observed modes are 1.4-1.6x apart, while 512 aa reproduces inside a few
    per cent.

    Measured over all 52 recorded p300c cells against a zero-contention gate
    (``perf/c13_land/gate.log``, ``f2b62c7bc``): geomean ratio 0.968, median 0.978, and 50 of the
    52 inside [0.78, 1.05]. The two outliers are BOTH the 256 aa rung and they sit on opposite
    sides -- boltz2 1.585 (baseline 4.1 s, measured 6.5 s) and openbind 0.699 (baseline 9.3 s,
    measured 6.5 s). Those are the only two models that failed the arm. boltz2's two modes are
    0.66 apart in exponent against a +/-0.50 band, so no single-shot re-record can fix it:
    whichever mode you write down, the other one fails.

    So the band is now ``3 * sqrt(s1^2 + s2^2) / ln(N2/N1)`` with each rung's own sigma, which is
    algebraically identical to the old ``3 * sqrt(2) * sigma / ln(N2/N1)`` whenever s1 == s2 --
    including every existing baseline, none of which carries a per-rung sigma. Nothing already
    recorded moves. What changes is that a bimodal low rung widens its own interval's band and,
    past SIZE_LADDER_EXP_MAX_TOL, trips the cliff this function already has and declines to gate
    that interval with a reason. That is the honest outcome: the check was firing on draw noise,
    and a check that fires on noise every time detects nothing while costing a 3h36m gate run.

    This does not migrate the estimator. A min-of-N check was considered and rejected on
    2026-09-18 (``538566d4c``) because it would shift every recorded exponent downward at once;
    this widens a band where the noise was never measured and leaves every recorded k alone.
    """
    gated = _size_ladder_exp_rungs(model)
    rungs = sorted(int(r) for r in runtimes if int(r) in gated)
    if len(rungs) < 2:
        return None, "single rung — no interval to exponent over"
    # Load before sigma: a pass skipped for load stores no sigma, so the resume pass that
    # carries its rungs has none either, and checking sigma first recorded "rung 512 absent
    # from the ladder" over a 512 aa rung with five reps (whglx openfold3/openbind/nesso1).
    busy = _size_ladder_overloaded(load, rungs)
    if busy:
        return None, f"{busy}: the runtimes are the host's, re-time on a quiet box"
    if sigma is None:
        return None, (f"no noise measurement (rung {_size_ladder_sigma_rung(model)} absent "
                      f"from the ladder)")
    reps_sigma = max([sigma] + list((sigmas or {}).values()))
    reps, sigma_eff = 1, sigma
    if reps_sigma > 0.12:
        # median-of-3, the repo's standing answer to single-shot noise
        # (perf-gate-single-shot-legs-recurring-false-alarm, merged 7431d6e39)
        reps, sigma_eff = 3, sigma / math.sqrt(3)

    def _rung_sigma(n):
        """That rung's own measured sigma, or the middle rung's if it was never repeated.

        The median-of-N credit belongs to whichever rung was actually repeated, so it is
        applied per rung rather than once to the fallback.
        """
        s = (sigmas or {}).get(str(n))
        if s is None:
            return sigma_eff
        return s / math.sqrt(reps) if reps > 1 else s

    exps = {}
    for n1, n2 in zip(rungs, rungs[1:]):
        k = math.log(runtimes[str(n2)] / runtimes[str(n1)]) / math.log(n2 / n1)
        s1, s2 = _rung_sigma(n1), _rung_sigma(n2)
        tol = max(SIZE_LADDER_EXP_TOL_FLOOR,
                  3 * math.sqrt(s1 * s1 + s2 * s2) / math.log(n2 / n1))
        exps[f"{n1}->{n2}"] = {"k": round(k, 3), "tol": round(tol, 3)}
    worst_iv = max(exps, key=lambda i: exps[i]["tol"])
    worst = exps[worst_iv]["tol"]
    if worst > SIZE_LADDER_EXP_MAX_TOL:
        # Name the interval and BOTH its rungs' sigmas. "measured sigma 6.5%" was the middle
        # rung's and said nothing about the rung that actually blew the band.
        n1, n2 = (int(x) for x in worst_iv.split("->"))
        return None, (f"{worst_iv} needs a ±{worst:.2f} band from its own rung noise "
                      f"({n1} aa {_rung_sigma(n1):.1%}, {n2} aa {_rung_sigma(n2):.1%}), wider "
                      f"than the ~{SIZE_LADDER_EXP_MAX_TOL} cliff signal — an exponent "
                      f"gate would be a coin flip for this model")
    block = {"reps": reps, "sigma_runtime_512": round(sigma, 4), "exponents": exps}
    if sigmas:
        block["sigma_runtime"] = dict(sorted(sigmas.items(), key=lambda kv: int(kv[0])))
    return block, None


# What a size-ladder cell is measured AGAINST: the engine and the census hook that reads it.
# scripts/release_gate.py itself is deliberately absent -- the rung list, the record path and
# this file's own comments decide which cells exist, not what any of them measures. So is
# docs/, perf/ and tests/. Wider than japanfold/size_evidence.py::SIZE_AFFECTING_PATHS on
# purpose: that tuple names the six files that move a CEILING, and a lever census moves with
# any model code at all.
SIZE_LADDER_ENGINE_PATHS = ("tt_bio", "scripts/lever_census.py")


def _size_ladder_same_engine(old: str | None, new: str | None) -> bool:
    """True when nothing under SIZE_LADDER_ENGINE_PATHS changed between two commits.

    Unknown or unreachable sha -> False. An entry recorded before this field meant anything,
    or on a tree this checkout does not have, is one whose engine cannot be compared, and the
    honest answer there is "re-measure" rather than "probably fine".
    """
    if not old or not new or "unknown" in (old, new):
        return False
    if old == new:
        return True
    try:
        r = subprocess.run(["git", "diff", "--quiet", old, new, "--"]
                           + list(SIZE_LADDER_ENGINE_PATHS),
                           cwd=REPO_ROOT, timeout=30, check=False,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception:                                                        # noqa: BLE001
        return False
    return r.returncode == 0


def _size_ladder_carry_rungs(meas: dict, prev: dict | None, stamp: dict) -> list:
    """Fold the rungs this pass did not measure back in from ``prev``, in place on
    ``meas``. Returns the rungs carried, so the entry can say which of its cells came
    from an earlier pass.

    A 256-to-1024 ladder is hours of device time per model, and a pass that dies at the
    top rung used to throw away every rung below it. Resumability was already the
    recorder's stated policy one level up ("a 6-model record is ~2 h of device time, so
    it has to be resumable a model at a time"); this is the same policy one level down.

    A cell is only carried when the previous entry was recorded on the same ENGINE, host,
    host thread cap and core grid. Engine, because the arm's whole rule is "re-record after any
    size-affecting change" and a ladder mixing two engines measures neither. Host,
    because absolute runtime does not transfer between machines even of one board type
    (qb1's p150a reads ~30 % slower than pc's). Grid, because a guard sized against the
    core grid flips with it, which is why the check already refuses a cross-grid
    comparison outright. Thread cap, because a fold's host-side work scales with it, so the
    speed bar voids a ladder that mixes caps.

    "Same engine" is `git diff` over SIZE_LADDER_ENGINE_PATHS and not sha equality, which
    is what it used to be. Sha equality made the recorder's own stated policy impossible to
    follow: committing the rungs a pass measured moves HEAD, so the NEXT pass could never
    carry them and a 10-rung ladder had to be walked in one uninterrupted run per model. It
    also invalidated a ladder on a README typo. Diffing the paths that decide what is
    measured keeps the guarantee ("no cell was measured against code that has since moved")
    and drops the part that was only ever an approximation of it.
    """
    if not prev:
        return []
    if not meas.get("runtime_s") and not meas.get("refused"):
        return []
    # A pass whose every rung was refused never opened a device, so it has no grid of its own
    # to disagree with. That is the resume pass above a model's guard (openfold3 at 1280,1536 on
    # the Galaxy), and requiring a grid there made the recorder unable to add a refusal to a
    # ladder it had just measured.
    refusal_only = not meas.get("runtime_s")
    same = prev.get("host") == stamp["host"] \
        and prev.get("host_threads") == stamp.get("host_threads") \
        and (prev.get("grid") == meas.get("grid") or refusal_only) \
        and _size_ladder_same_engine(prev.get("commit"), stamp["commit"])
    old_rt, old_ref_all = prev.get("runtime_s") or {}, prev.get("refused") or {}
    measured = set(meas["runtime_s"]) | set(meas.get("refused") or {})
    # Refused rungs count as spare too: a pass that re-measures every timing rung but not
    # the one the guard refuses would otherwise drop the refusal, and the check reads a
    # dropped refusal as a ceiling that moved.
    spare = [r for r in (set(old_rt) | set(old_ref_all)) if r not in measured]
    if not spare:
        return []
    if not same:
        print(f"  [size-ladder] not carrying rungs {','.join(sorted(spare, key=int))}: "
              f"recorded on {prev.get('host')}@{prev.get('commit')} grid "
              f"{prev.get('grid')} threads {prev.get('host_threads') or 'all'}, this pass is "
              f"{stamp['host']}@{stamp['commit']} grid {meas.get('grid')} threads "
              f"{stamp.get('host_threads') or 'all'}, and {'/'.join(SIZE_LADDER_ENGINE_PATHS)} "
              f"{'match' if _size_ladder_same_engine(prev.get('commit'), stamp['commit']) else 'differ'} "
              f"between them — a ladder mixing two engines or two thread caps measures neither",
              flush=True)
        return []
    old_lv = prev.get("levers") or {}
    old_reps, old_clk = prev.get("runtime_reps_s") or {}, prev.get("aiclk") or {}
    old_load = prev.get("load") or {}
    old_st = prev.get("structure") or {}
    for r in spare:
        if r in old_rt:
            meas["runtime_s"][r] = old_rt[r]
            if r in old_lv:
                meas["levers"][r] = old_lv[r]
            # Carry the reps and the clock with the runtime. Carrying the number alone
            # turns a clocked cell back into an unclocked one, which is the defect the
            # stamp exists to remove.
            if r in old_reps:
                meas.setdefault("runtime_reps_s", {})[r] = old_reps[r]
            if r in old_clk:
                meas.setdefault("aiclk", {})[r] = old_clk[r]
            if r in old_load:
                meas.setdefault("load", {})[r] = old_load[r]
            if r in old_st:
                meas.setdefault("structure", {})[r] = old_st[r]
        elif r in old_ref_all:
            meas.setdefault("refused", {})[r] = old_ref_all[r]
    if meas.get("sigma") is None and prev.get("sigma_runtime_512") is not None:
        meas["sigma"] = prev["sigma_runtime_512"]
    # The per-rung noise too, not only the middle rung's. The exponent block is recomputed from
    # these after a carry, and it sets the rep count from the noisiest rung: without the 256 aa
    # sigma a resume pass rewrote a reps=3 entry as reps=1, a single draw at the rung that needs
    # the median most.
    for r, sg in (prev.get("sigma_runtime") or {}).items():
        if r in spare and r in meas["runtime_s"]:
            meas.setdefault("sigmas", {}).setdefault(r, sg)
    if refusal_only:
        meas["grid"] = prev.get("grid")
    return sorted(spare, key=int)


def _size_ladder_all_pair_exponents(runtimes: dict) -> dict:
    """``k`` for EVERY consecutive rung pair, report-only.

    The gated set is the model's own (``_size_ladder_exp_rungs``), which is narrow on
    measured grounds: at
    the noise floor a 3-sigma band over ln(640/512) is wider than the cliff it would be
    looking for. That is the right call for a pass/fail arm and the wrong one for a file
    whose own ``what`` line promises "runtime scaling exponents at every rung" — the
    thing a human reads this file for is where the exponent JUMPS, and a jump between two
    ungateable rungs is still the first place to look. Recorded beside the gated block,
    never read by the check.
    """
    rungs = sorted(int(r) for r in runtimes)
    return {f"{n1}->{n2}": round(math.log(runtimes[str(n2)] / runtimes[str(n1)])
                                 / math.log(n2 / n1), 3)
            for n1, n2 in zip(rungs, rungs[1:])}


def _size_ladder_other_card_levers(reference: dict, card: str, model: str) -> list:
    """(card, levers) for the same model on every OTHER card type, newest first.

    A dark lever's exemption reason is two halves: measured evidence (counts, decline
    clause) and a human judgement about why that is legitimate at that size. The evidence
    is per card and gets regenerated on every record. The judgement usually is not: "an
    ESMC lever, a protenix-v1 fold does not run that module" is true on every board. With
    no cross-card source, recording a brand-new card type writes TODO on every dark lever
    it has — hundreds of them — and the check cannot pass until a human retypes judgements
    the file already holds one card block away. Carried reasons are tagged with the card
    they came from so an inherited judgement never reads as one measured here.
    """
    out = []
    for other, block in (reference.get("cards") or {}).items():
        if other == card:
            continue
        entry = (block.get("models") or {}).get(model)
        if entry and entry.get("levers"):
            out.append((other, entry["levers"], str(entry.get("recorded") or "")))
    out.sort(key=lambda t: t[2], reverse=True)
    return [(c, lv) for c, lv, _ in out]


# The tag a judgement carried up the ladder gets, and the pattern that reads it back so a
# chain of carries keeps naming the rung the judgement was actually written at.
SIZE_LADDER_RUNG_TAG = re.compile(r"\s*\[carried from rung (\d+)\]")


def _size_ladder_lower_rung_reason(levers: dict, rung: str, flag: str):
    """(judgement, source rung) from the next rung down, when it is safe to reuse.

    A rung added at the TOP of the ladder leaves a TODO on every dark lever of every cell
    already recorded: the two carries above only look at the same rung, and a brand-new rung
    exists on no card yet, so there is nothing to inherit. That is 124 TODOs across five
    p300c cells from 896 and 1024 joining on 2026-09-07, every one of them a judgement the
    same cell already states one rung down.

    Reused only when the lever is dark at the next rung down AND declines on exactly the
    same clause keys. That is stricter than the cross-card carry beside it, which carries on
    flag identity alone. A guard that only starts declining at the new size, or declines for
    a new reason, has no judgement to inherit and keeps its TODO: nesso1's SDPA_Q_CHUNK_FITS
    serves every call through 768 and declines one from 896 up, and one query shape falling
    out of its L1 budget is a finding, not paperwork.
    """
    lower = max((r for r in levers if int(r) < int(rung)), key=int, default=None)
    if lower is None:
        return None, None
    cand = (levers[lower] or {}).get(flag) or {}
    reason = str(cand.get('reason') or '').strip()
    if not cand or not _size_ladder_dark(cand) or not reason or reason.startswith('TODO'):
        return None, None
    if set(cand.get('rejects') or {}) != set((levers[rung][flag].get('rejects') or {})):
        return None, None
    seen = SIZE_LADDER_RUNG_TAG.search(reason)
    return SIZE_LADDER_RUNG_TAG.sub('', reason).strip(), (seen.group(1) if seen else lower)


def _size_ladder_unreasoned(levers: dict) -> set:
    """(rung, flag) of every dark lever with no exemption reason a human has written yet."""
    return {(rung, flag) for rung, table in levers.items() for flag, e in table.items()
            if _size_ladder_dark(e)
            and (not str(e.get("reason") or "").strip()
                 or str(e["reason"]).startswith("TODO"))}


def _size_ladder_fill_reasons(levers: dict, old_levers: dict, inherited=()) -> int:
    """Carry exemption reasons forward from the previous baseline; newly dark
    levers get a TODO. Returns the number of dark levers still needing a reason."""
    todo = 0
    # Ascending, so a rung can carry from the one below it after that one has been filled.
    for rung in sorted(levers, key=int):
        for flag, e in levers[rung].items():
            if not _size_ladder_dark(e):
                e.pop("reason", None)
                continue
            old = ((old_levers or {}).get(rung, {}).get(flag, {})).get("reason", "")
            if not old or old.startswith("TODO"):
                for other_card, other_levers in inherited:
                    cand = (other_levers.get(rung, {}).get(flag, {})).get("reason", "")
                    if cand and not cand.startswith("TODO"):
                        old = f"{cand} [carried from {other_card}]"
                        break
            if not old or old.startswith("TODO"):
                cand, src = _size_ladder_lower_rung_reason(levers, rung, flag)
                if cand:
                    old = f"{cand} [carried from rung {src}]"
            if old and not old.startswith("TODO"):
                # Carry the EXPLANATION forward, re-measure the evidence. A reason opens with
                # the counts and clause it was written against, and carrying that verbatim
                # onto a fresh entry states numbers the entry beside it contradicts: nesso1/256
                # kept "declines all 556 calls on ... l1_dest_is_faster:288x288x128 x76" on an
                # entry that reads 325 declines and has no 288 clause at all. The judgement is
                # the human part and survives a re-record; the numbers are a measurement and
                # must not.
                head, sep, why = old.partition(": ")
                e["reason"] = (_size_ladder_reason_evidence(e) + ": " + why
                               if sep and head.startswith(SIZE_LADDER_EVIDENCE_HEADS)
                               else old)
            else:
                e["reason"] = _size_ladder_lever_todo(e)
                todo += 1
    return todo


def _size_ladder_check_model(model: str, rungs, base_model: dict, workdir: Path,
                             timings_differ: str | None = None, part: bool = False) -> dict:
    pre = _size_ladder_precondition(model)
    if pre:
        return {"model": model, "gate": False, "error": pre, "findings": [pre]}
    reps = base_model.get("reps", 1)
    _size_ladder_fold_timeouts(model, base_model.get("runtime_s"))
    meas = _size_ladder_measure_model(model, rungs, workdir, reps, reps)
    if part and meas.get("refused") and meas.get("error") and not meas.get("runtime_s"):
        # A part above the model's ceiling, e.g. opendde's 1152-1280 group on a p150a capped at
        # 1024. Whole, the ladder folds the rungs below and these refusals are cells the
        # comparator checks against the baseline's; split off, they are all this part has, so
        # hand them to the comparator instead of failing a ceiling the baseline agrees with.
        meas = {"levers": {}, "runtime_s": {}, "refused": meas["refused"], "drift": []}
    if meas.get("error"):
        return {"model": model, "gate": False, "error": meas["error"],
                "findings": [meas["error"]],
                "runtime_s": meas.get("runtime_s") or {}, "partial": True}
    ab = None
    if SIZE_LADDER_AGAINST and meas["runtime_s"]:
        got = _size_ladder_ab(model, [int(r) for r in meas["runtime_s"]], workdir,
                              SIZE_LADDER_AGAINST)
        ab = got.get("ab")
        if ab is None:
            print(f"  [size-ladder] {model}: no A/B ({got['error']}); timing against the "
                  f"recorded baseline", flush=True)
    return _size_ladder_compare(base_model, meas, model, rungs, timings_differ, ab)


def _size_ladder_split_intervals(base_model: dict, rungs) -> list:
    """Baseline exponent intervals with exactly one end among `rungs`."""
    have = {int(r) for r in rungs}
    return [iv for iv in (base_model.get("exponents") or {})
            if len(have & {int(x) for x in iv.split("->")}) == 1]


def _size_ladder_threads_differ(baseline_path: Path, card: str, model: str) -> str | None:
    """Why this run's timings cannot be scored against the card's baseline, or None.

    A fold's host-side work scales with its thread cap, and the small rungs are mostly host
    work. On 2026-10-10 the sharded gate ran three uncapped ladder legs on qb2 (16 cores, each
    fold taking all 16): boltz2's 256 aa rung read 12.9 s against a baseline of 4.2 s timed
    alone, 1024 aa reproduced at 0.97x, and the exponents failed on CPU contention. Pinning
    the cap removes the contention, and a baseline timed at another cap is a different
    measurement, so it is a finding, not a tolerance.

    The cap is read from the model's own fragment when it has one: the merged view keeps the
    first card stamp it meets, and each fragment is recorded on its own pass.
    """
    frag = _size_ladder_fragment_dir(baseline_path) / f"{model}.json"
    src = json.loads(frag.read_text()) if frag.exists() else \
        json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    block = (src.get("cards") or {}).get(card)
    if block is None or model not in (block.get("models") or {}):
        return None                      # rows live elsewhere; their absence is reported there
    base = block.get("host_threads")
    if base == HOST_THREADS:
        return None
    return (f"baseline timed at host threads {base or 'all'}, this run at "
            f"{HOST_THREADS or 'all'}: timings are not comparable, re-record at this cap "
            f"(--size-ladder-record --host-threads {HOST_THREADS or '<N>'})")


def _size_ladder_compare(base_model: dict, meas: dict, model: str, rungs,
                         timings_differ: str | None = None, ab: dict | None = None) -> dict:
    """Score a measured ladder against its baseline. Pure: no device, no folds.

    Split out from _size_ladder_check_model so the arm's verdicts can be tested, and
    reproduced from a past run's numbers, without a card. Every ladder red row this campaign
    argued about was adjudicated by hand out of the log and the baseline fragment dir.

    `ab` (from _size_ladder_ab) replaces the recorded runtimes as the timing reference: the
    rungs are judged against the last release folded beside them, and the recorded exponents,
    timed in another session, are only reported. The lever census is judged the same either way.
    """
    findings = []
    b_grid, c_grid = base_model.get("grid"), meas.get("grid")
    if b_grid and c_grid and b_grid != c_grid:
        # Not a warning. A guard sized against the core grid flips with it (protenix-v2's K2 is
        # admitted on 11x10 and refused on 13x10), so a census compared across grids reports
        # levers going dark that never went dark. Board type alone does not pin the grid:
        # harvesting means one board type presents several.
        return {"model": model, "gate": False,
                "error": f"baseline recorded on a {b_grid} grid, this card presents {c_grid} — "
                         f"lever verdicts are grid-dependent, so re-record on this grid "
                         f"(--size-ladder-record) rather than comparing across them",
                "findings": [f"{model}: grid {b_grid} -> {c_grid}"],
                "runtime_s": meas["runtime_s"], "exponents": {}}
    # A rung the size guard refuses is a recorded cell like any other, so a ceiling that
    # MOVED is a finding in both directions. Down is the obvious regression: a size that
    # folded at the last release stops being accepted, and nothing else in this arm can
    # see it because the rung simply has no timing to compare. Up matters too — it means
    # somebody raised a cap and the baseline still describes the old reach, so the arm is
    # scoring against a ladder shorter than the one users can submit.
    b_refused = base_model.get("refused") or {}
    c_refused = meas.get("refused") or {}
    for rung in rungs:
        r, was, now = str(rung), str(rung) in b_refused, str(rung) in c_refused
        if now and not was:
            findings.append(f"{model}/{rung}: folded when the baseline was recorded, now "
                            f"refused by the size guard — {c_refused[r]}")
        elif was and not now:
            findings.append(f"{model}/{rung}: refused by the size guard when the baseline "
                            f"was recorded, folds now — re-record so the baseline "
                            f"describes the reach this build actually has "
                            f"(was: {b_refused[r]})")
    for rung in rungs:
        if str(rung) in c_refused and str(rung) in b_refused:
            continue                     # refused then, refused now: agreed, nothing to census
        b_levers = base_model.get("levers", {}).get(str(rung))
        where = f"{model}/{rung}"
        if b_levers is None:
            findings.append(f"{where}: rung not recorded in the baseline")
            continue
        if str(rung) not in meas["levers"]:
            continue                     # already reported above as a moved ceiling
        findings.extend(_size_ladder_exemption_findings(b_levers, where))
        findings.extend(_size_ladder_compare_levers(b_levers, meas["levers"][str(rung)],
                                                    where))
    measured_k, void = {}, {}
    drifted = False
    if ab is not None:
        findings.extend(_size_ladder_ab_findings(model, ab))
    elif timings_differ:
        findings.append(f"{model}: {timings_differ}")
    for interval, be in ({} if timings_differ else base_model.get("exponents") or {}).items():
        n1, n2 = (int(x) for x in interval.split("->"))
        t1 = meas["runtime_s"].get(str(n1))
        t2 = meas["runtime_s"].get(str(n2))
        if t1 is None or t2 is None:
            continue  # custom RELEASE_GATE_SIZE_RUNGS narrower than the baseline
        busy = (_size_ladder_overloaded(meas.get("load"), (n1, n2))
                or _size_ladder_overloaded(base_model.get("load"), (n1, n2)))
        if busy:
            void[interval] = busy
            continue
        k = math.log(t2 / t1) / math.log(n2 / n1)
        measured_k[interval] = round(k, 3)
        if ab is None and abs(k - be["k"]) > be["tol"]:
            drifted = True
            findings.append(f"{model} {interval}: exponent {be['k']:.2f} -> {k:.2f} "
                            f"outside ±{be['tol']:.2f}")
    if drifted:
        findings.append(_size_ladder_rung_localisation(
            model, base_model.get("runtime_s") or {}, meas["runtime_s"]))
    return {"model": model, "gate": not findings,
            "error": "; ".join(findings) or None, "findings": findings,
            "runtime_s": meas["runtime_s"], "exponents": measured_k,
            **({"exponents_void": void} if void else {}),
            **({"ab": ab} if ab is not None else {}),
            "baseline_from": " ".join(str(base_model.get(k)) for k in
                                      ("recorded", "host", "commit") if base_model.get(k))}


def _size_ladder_clause_str(entry: dict, top: int = 0) -> str:
    """The clause a lever declined on, biggest first: `flag:shape xN, ...`."""
    items = sorted((entry.get("rejects") or {}).items(), key=lambda kv: -kv[1])
    return ", ".join(f"{k} x{v}" for k, v in (items[:top] if top else items))


# The openings a generated evidence half can have. `_size_ladder_fill_reasons` splits a
# carried reason on the first of these and regenerates it, so the judgement survives a
# re-record and the numbers never do.
SIZE_LADDER_EVIDENCE_HEADS = ("declines all ", "never reached at this size",
                              "overflow set holds ")


def _size_ladder_reason_evidence(entry: dict) -> str:
    """The measured half of an exemption reason, regenerated from the entry it annotates.

    A setlen lever has no call counter: its `declined` is the size of an overflow set, a
    count of distinct SHAPES that did not fit, and reading it out as "declines all 1 calls"
    states something the entry does not say. Written in the lever's own units so the head
    regenerates instead of being carried verbatim, which is the whole point of this split.
    """
    if entry.get("how") == "setlen":
        return f"overflow set holds {entry.get('declined') or 0} shape(s)"
    clause = _size_ladder_clause_str(entry)
    return (f"declines all {entry.get('declined') or 0} calls"
            + (f" on {clause}" if clause else ""))


def _size_ladder_lever_todo(entry: dict) -> str:
    """The TODO a dark lever gets when it has no exemption reason yet, carrying the clause it
    declined on so filling it in is confirming a measurement rather than writing a story."""
    clause = _size_ladder_clause_str(entry, top=3)
    return ("TODO: say why this is legitimate at this size"
            + (f" (declines on {clause})" if clause else ""))


#: A rung is "moved" outside this band. 2 % is inside every clean reproduction measured on a
#: p300c so far (openfold3 read 0.950-1.054x across six rungs on 2026-09-18 and passed), so 5 %
#: flags a real shift without firing on ladder noise.
SIZE_LADDER_RUNG_MOVED = 0.05


def _size_ladder_rung_localisation(model: str, base_rt: dict, meas_rt: dict) -> str:
    """Say WHICH rungs moved, because an exponent cannot.

    An exponent is a ratio of two rungs, so a shift in either one moves it and the finding reads
    the same either way. On 2026-09-18 that cost a campaign most of a pass: boltz2 came back
    "256->512: exponent 1.41 -> 0.75" and openbind "1.60 -> 2.14", and the whole of both was the
    256 aa rung (4.1->6.5 s and 9.3->6.5 s) while every rung at 512 aa and above reproduced the
    baseline inside 2 %. The flip under test was a 512 aa lever, so the arm's two red rows were
    pointing away from the regime anyone was changing -- and runtime_s carries a ~3 s
    size-independent term, which the smallest rung is mostly made of, so the smallest rung is
    where a constant shift shows up magnified. Reconstructing that needed the per-rung absolutes
    out of the baseline fragment dir by hand. They are cheap to print, so print them.
    """
    cells, moved, held = [], [], []
    for rung in sorted(int(r) for r in meas_rt):
        b, m = base_rt.get(str(rung)), meas_rt.get(str(rung))
        if b is None or m is None or not b:
            continue
        ratio = m / b
        cells.append(f"{rung} {b:.1f}->{m:.1f} {ratio:.2f}x")
        (moved if abs(ratio - 1.0) > SIZE_LADDER_RUNG_MOVED else held).append(rung)
    if not cells:
        return (f"{model}: no per-rung baseline absolutes to localise the drift against -- "
                f"re-record so the next reader can attribute it")
    note = f"{model} per-rung base->run: " + ", ".join(cells)
    if moved and held:
        note += (f" -- only {', '.join(f'{r} aa' for r in moved)} moved more than "
                 f"{SIZE_LADDER_RUNG_MOVED:.0%}; {', '.join(f'{r}' for r in held)} aa "
                 f"reproduce. Attribute the exponent to those rungs, not to the interval")
    elif moved:
        note += f" -- every rung moved; this is a whole-ladder shift, not one rung"
    else:
        note += (f" -- no rung moved more than {SIZE_LADDER_RUNG_MOVED:.0%}: the exponent "
                 f"tolerance is tighter than the per-rung noise it is built from")
    return note


#: The A/B reference: a checkout of the last release (gate_fanout's `perf_against` tree). When set,
#: a check run times its exponent rungs against it on this chip, in this session, and the
#: recorded runtimes stop being the timing reference. --size-ladder-against.
SIZE_LADDER_AGAINST: Path | None = None
#: A rung fails when its fastest candidate fold is more than this much slower than the reference's
#: fastest. Rung times on the gate pools are bimodal: across 14 gates (2026-10-14..20) about 30 % of
#: single folds on every host, qb2 included, read 1.1-3.4x the clean level, in bursts that hit one
#: fold and spare the next (openbind 256 aa on g110 read 9.4..22.7 s on near-identical code). A
#: fold can only be slowed by a co-tenant, never sped up, so the minimum over a few folds is the
#: code's speed, and the two minima on one chip in one session differ by the clean rep spread,
#: which the recorded quiet-box reps put at 3 % median and 14 % p90 (57 cells, max/min of 3-5
#: reps). 1.15 sits above that and below the 1.3x a real regression has to clear.
SIZE_LADDER_AB_BAND = 1.15
#: Interleaved candidate/reference pairs per rung, and the most an unsettled rung may grow to
#: (_size_ladder_ab_settled). A clean rung pays three. A real slowdown stays slow at any count; a
#: burst has to land on every candidate fold to survive six.
SIZE_LADDER_AB_REPS, SIZE_LADDER_AB_MAX_REPS = 3, 6
#: Two folds within this of each other read the same clean level (quiet reps: max/min 1.033 median,
#: 1.137 p90). 1.05 bought 0.8 points of catch rate in the replay for a quarter more folds.
SIZE_LADDER_AB_SAME = 1.10


def _size_ladder_ab_ratio(cell: dict) -> float:
    """Fastest candidate fold over fastest reference fold."""
    return min(cell["cand"]) / min(cell["ref"])


def _size_ladder_ab_settled(cell: dict) -> bool:
    """A rung needs no more pairs once it reads inside the band and each side's fastest fold has
    been reproduced within SIZE_LADDER_AB_SAME by another. A minimum seen once can be a burst on
    every fold of that side, and on the reference side that hides a regression."""
    def seen_twice(ts):
        return sum(t <= min(ts) * SIZE_LADDER_AB_SAME for t in ts) >= 2
    return (_size_ladder_ab_ratio(cell) <= SIZE_LADDER_AB_BAND
            and seen_twice(cell["cand"]) and seen_twice(cell["ref"]))


def _size_ladder_ab_findings(model: str, ab: dict) -> list:
    """The A/B rungs that read slower than SIZE_LADDER_AB_BAND. Pure, so a past run's folds can
    be re-judged without a card."""
    out = []
    for rung, cell in sorted(ab.items(), key=lambda kv: int(kv[0])):
        r = _size_ladder_ab_ratio(cell)
        if r > SIZE_LADDER_AB_BAND:
            out.append(f"{model}/{rung} A/B: {r:.2f}x the reference ({min(cell['ref']):.1f} -> "
                       f"{min(cell['cand']):.1f} s fastest of {len(cell['cand'])}; candidate "
                       f"{cell['cand']}, reference {cell['ref']}) beyond {SIZE_LADDER_AB_BAND}x")
    return out


def _size_ladder_ab(model: str, rungs, workdir: Path, tree: Path) -> dict:
    """Time `model` at its exponent rungs against `tree` on this chip, folds interleaved.

    The same-session A/B the perf leg runs (perf_regression.py --against), one level finer: per
    rung, a reference warm-up, then candidate and reference folds alternating in ABBA order so a
    slow stretch of the session lands on both sides. Returns {"ab": {rung: {"cand": [s],
    "ref": [s]}}} or {"error": ...} when the reference cannot fold this model.
    """
    ab = {}
    for rung in (r for r in _size_ladder_exp_rungs(model) if r in rungs):
        warm = _run_census_fold(model, rung, workdir, "abwarm", tree=tree)
        if warm.get("refused") or warm.get("error"):
            return {"error": f"reference {tree.name} at {rung}: "
                             f"{warm.get('refused') or warm.get('error')}"}
        cell = {"cand": [], "ref": []}
        while len(cell["cand"]) < SIZE_LADDER_AB_REPS or (
                len(cell["cand"]) < SIZE_LADDER_AB_MAX_REPS
                and not _size_ladder_ab_settled(cell)):
            i = len(cell["cand"])
            for side in (("cand", "ref") if i % 2 == 0 else ("ref", "cand")):
                r = _run_census_fold(model, rung, workdir, f"ab{i}",
                                     tree=tree if side == "ref" else None)
                if r.get("refused") or r.get("error"):
                    return {"error": f"{side} at {rung} A/B pair {i}: "
                                     f"{r.get('refused') or r.get('error')}"}
                cell[side].append(round(r["runtime_s"], 2))
        print(f"  [size-ladder] {model}/{rung} A/B vs {tree.name}: candidate {cell['cand']}, "
              f"reference {cell['ref']} -> {_size_ladder_ab_ratio(cell):.2f}x", flush=True)
        ab[str(rung)] = cell
    return {"ab": ab}


def run_size_ladder_fill_reasons(baseline_path: Path, models=None) -> dict:
    """Carry exemption reasons into the recorded baseline in place. No device, no folds.

    A rung added at the top of the ladder leaves a TODO on every dark lever of every cell
    already recorded, and the only way to clear one was a full re-record: hours of folds per
    card type to re-derive judgements the file already holds one rung down. 896 and 1024
    joined the ladder on 2026-09-07 and left 124 of them on p300c, which is the size-ladder
    arm red on that card with nothing wrong with the card.

    Runs exactly the carry a record pass runs, so nothing lands here that a re-record would
    not have written, and names every dark lever it refused to carry to.
    """
    t0 = time.monotonic()
    merged = _size_ladder_read_baseline(baseline_path)
    frag_dir = _size_ladder_fragment_dir(baseline_path)
    paths = ([baseline_path] if baseline_path.exists() else []) + (
        sorted(frag_dir.glob("*.json")) if frag_dir.is_dir() else [])
    legs, left = [], []
    for path in paths:
        data = json.loads(path.read_text())
        before = json.dumps(data, indent=2, sort_keys=True)
        for card, block in sorted((data.get("cards") or {}).items()):
            for model, entry in sorted((block.get("models") or {}).items()):
                if models and model not in models:
                    continue
                levers = entry.get("levers")
                if not levers:
                    continue
                was = _size_ladder_unreasoned(levers)
                if not was:
                    continue
                _size_ladder_fill_reasons(
                    levers, levers, _size_ladder_other_card_levers(merged, card, model))
                now = _size_ladder_unreasoned(levers)
                legs.append({"model": f"{card}/{model}", "gate": not now, "error": None,
                             "findings": [], "filled": len(was - now), "left": len(now)})
                left += [f"{card}/{model} at {r}: {f} needs a reason, "
                         f"{levers[r][f].get('reason')}"
                         for r, f in sorted(now, key=lambda t: (int(t[0]), t[1]))]
        # Written only when the carry actually changed something, so a no-op run leaves
        # every mtime alone and a `git status` after it stays honest.
        if json.dumps(data, indent=2, sort_keys=True) != before:
            path.write_text(json.dumps(data, indent=2) + "\n")
    return {"model": "size-ladder-fill-reasons", "seconds": time.monotonic() - t0,
            "gate": not left, "card": "every recorded card", "error": None,
            "legs": legs, "left": left}


def run_size_ladder_add_lever(flags, keep: bool, baseline_path: Path,
                              models=None) -> dict:
    """Add census levers to an existing baseline without re-measuring its timings.

    A counter-only lever — a guard that already shipped, given a `*_STATS` pair so the census
    can finally see it — makes check mode report "new lever not in the baseline" for every
    model at every rung. The only recorded fix is a full re-record: 60 folds, hours of device
    time, and it throws away a timing baseline measured on a quiet host to replace it with one
    measured on whatever host was free. That is a lot of evidence discarded to admit a counter
    that changes no behaviour, and it will happen again every time someone instruments a guard.

    So: fold each (model, rung) ONCE and splice in only the named levers' rows. What makes that
    honest rather than convenient is the refusal — every OTHER lever in the census must still
    match the baseline exactly, by the same comparator check mode uses, or the splice is
    refused for that model and the message says to do a full re-record. Nothing can be
    laundered through here. It doubles as a free check-mode run of the arm's census half, and
    as the proof that a cold fold's guard decisions equal a warm one's (the recorded baseline
    discards the first fold at each rung; this mode does not, and the comparison is exact).

    Because the comparison passed, every other lever's counts are identical, so this also writes
    back the decline clauses the census can now measure and the baseline never recorded — see
    `_size_ladder_clause_finding` for why an absent clause is "not measured" rather than "none".
    That is the same act as adding the lever: recording a measurement the file was missing.

    Each spliced row is stamped in `levers_added`, so the entry says which of its numbers came
    from a different host at a different commit than the rest.
    """
    models = list(models or SIZE_LADDER_MODELS)
    flags = [f for f in (flags.split(",") if isinstance(flags, str) else flags) if f]
    ladders = {m: _size_ladder_model_rungs(m) for m in models}
    card = _size_ladder_card_type()
    workdir = SIZE_LADDER_WORKDIR
    unknown = [f for f in flags if f not in lever_census_flags()]
    if unknown:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"not levers in scripts/lever_census.py: {', '.join(unknown)}",
                "legs": []}
    try:
        baseline = _size_ladder_read_baseline(baseline_path)
    except Exception as e:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"baseline {baseline_path} unreadable: {e}", "legs": []}
    card_block = baseline.get("cards", {}).get(card)
    if card_block is None:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"NO BASELINE for card type '{card}' — there is nothing to add a "
                         f"lever to; record one with --size-ladder-record", "legs": []}
    print(f"\n{'='*70}\n[size-ladder] adding {', '.join(flags)} to the {card} baseline: "
          f"{', '.join(models)} at rungs "
          f"{','.join(map(str, sorted({r for rs in ladders.values() for r in rs})))}, "
          f"one fold per rung"
          f"\n{'='*70}", flush=True)
    t0 = time.monotonic()
    stamp = f"{time.strftime('%Y-%m-%d')} {socket.gethostname()} {_repo_commit()}"
    legs = []
    for m in models:
        base_model = card_block.get("models", {}).get(m)
        if base_model is None:
            err = f"{m}: not in the {card} baseline — record it first"
            legs.append({"model": m, "gate": False, "error": err, "findings": [err]})
            continue
        pre = _size_ladder_precondition(m)
        if pre:
            legs.append({"model": m, "gate": False, "error": pre, "findings": [pre]})
            continue
        # A rung that already holds every flag is done: a release gate records levers for every
        # ladder model at once, and on 2026-10-10 seven of its record legs failed rung by rung on
        # models a sibling row had already spliced.
        todo = [rung for rung in ladders[m]
                if not all(f in (base_model.get("levers", {}).get(str(rung)) or {})
                           for f in flags)]
        if not todo:
            legs.append({"model": m, "gate": True, "error": None, "findings": [], "added": {}})
            print(f"[size-ladder] {m}: {', '.join(flags)} already recorded at every rung",
                  flush=True)
            continue
        measured, clauses, findings, grid = {}, {}, [], None
        _size_ladder_fold_timeouts(m, base_model.get("runtime_s"))
        for rung in todo:
            # need_runtime=False: this mode compares census counts and writes one lever's
            # row. It never reads a timing, so a fold whose results.json is not readable the
            # instant the subprocess exits must not refuse the splice — openfold3 writes its
            # results through a lock/.bak rename and lost that race twice in a row here, which
            # read as "openfold3 refused" and hid the reason behind a missing report line.
            r = _run_census_fold(m, rung, workdir, "addlever", need_runtime=False)
            if r.get("error"):
                findings.append(f"{m}/{rung}: {r['error']}")
                break
            grid = grid or r.get("grid")
            base_levers = base_model.get("levers", {}).get(str(rung))
            if base_levers is None:
                findings.append(f"{m}/{rung}: rung not recorded in the baseline")
                continue
            already = [f for f in flags if f in base_levers]
            if already:
                findings.append(f"{m}/{rung}: already in the baseline: {', '.join(already)}")
                continue
            where = f"{m}/{rung}"
            expected = {f"{where} {f}: new lever not in the baseline "
                        f"(re-record with --size-ladder-record)" for f in flags}
            other = [f for f in _size_ladder_compare_levers(base_levers, r["levers"], where)
                     if f not in expected]
            if other:
                findings.extend(other)
                continue
            measured[str(rung)] = {f: r["levers"][f] for f in flags}
            # The comparison above passed, so every other lever's counts and clause are either
            # identical or in one of the two not-measured states. Writing the measured clause
            # back is therefore recording what is already true, and it is the only way an old
            # baseline stops carrying an unenforceable clause field forever.
            clauses[str(rung)] = {f: e.get("rejects") for f, e in r["levers"].items()
                                  if f not in flags and f in base_levers
                                  and (e.get("rejects") or None)
                                      != (base_levers[f].get("rejects") or None)}
        b_grid = base_model.get("grid")
        if grid and b_grid and grid != b_grid:
            findings.append(f"{m}: baseline recorded on a {b_grid} grid, this card presents "
                            f"{grid} — lever verdicts are grid-dependent, re-record instead")
        if findings or len(measured) != len(todo):
            legs.append({"model": m, "gate": False, "findings": findings,
                         "error": "; ".join(findings) or
                                  f"{m}: only {len(measured)}/{len(todo)} rungs "
                                  f"measured"})
            continue
        n_clauses = 0
        for rung, entries in measured.items():
            for f, entry in entries.items():
                if _size_ladder_dark(entry):
                    entry["reason"] = _size_ladder_lever_todo(entry)
                base_model["levers"][rung][f] = entry
            for f, rej in clauses.get(rung, {}).items():
                base_model["levers"][rung][f]["rejects"] = rej
                n_clauses += 1
        for f in flags:
            base_model.setdefault("levers_added", {})[f] = stamp
        # Write back to the file the READER reads. `_size_ladder_read_baseline` is the monolith
        # OVERLAID with every per-model fragment, and the overlay wins, so dumping the merged
        # structure to the monolith put the fragment's older rows back in front of the splice:
        # the arm printed "added at 6 rungs, every other lever unchanged" and check mode still
        # read "new lever not in the baseline" at every rung, for as many times as anyone cared
        # to re-run it. A splice that reports PASS and changes nothing the check reads is worse
        # than one that refuses. It also wrote every OTHER model's rows into the shared monolith
        # -- 32k lines of duplication, and exactly the merge conflict fragments exist to avoid.
        #
        # So route each model to its own fragment when it has one, via the same writer
        # --size-ladder-record uses, and pass an EMPTY card stamp: this mode re-measures no
        # timing, so `recorded`/`host`/`commit` must keep naming the run that did.
        if _size_ladder_fragment_dir(baseline_path).joinpath(f"{m}.json").exists():
            _size_ladder_write_fragment(baseline_path, card, {}, m, base_model)
        else:
            baseline_path.write_text(json.dumps(baseline, indent=2) + "\n")
        legs.append({"model": m, "gate": True, "error": None, "findings": [],
                     "added": {rung: {f: (e["served"], e["declined"])
                                      for f, e in es.items()}
                               for rung, es in measured.items()}})
        print(f"[size-ladder] {m}: {', '.join(flags)} added at {len(measured)} rungs, "
              f"every other lever "
              f"unchanged" + (f", {n_clauses} clause field(s) recorded" if n_clauses else ""),
              flush=True)
    gate = bool(legs) and all(l["gate"] for l in legs)
    todos = sum(1 for m in models for rung in ladders[m] for f in flags
                for e in [((card_block.get("models", {}).get(m) or {})
                           .get("levers", {}).get(str(rung), {}).get(f))]
                if e and str(e.get("reason", "")).startswith("TODO"))
    if todos:
        print(f"[size-ladder] {todos} rung(s) need a one-line exemption reason — "
              f"search TODO in {baseline_path}; the check FAILS without one.", flush=True)
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return {"model": "size-ladder", "seconds": time.monotonic() - t0, "gate": gate,
            "card": card, "error": next((l["error"] for l in legs if l["error"]), None),
            "legs": legs}


def _size_ladder_coverage_gap() -> list[str]:
    """Foldable models that are neither on the ladder nor in SIZE_LADDER_EXEMPT.

    Discovers the model list from tt_bio.main's own ``*_MODELS`` tuples rather than a
    second hand-copied list, the same way perf_regression._assert_full_model_coverage
    does. SIZE_LADDER_MODELS was hand-typed with nothing checking it, so a newly
    registered port was silently missing from the one arm whose whole purpose is
    catching a lever tuned at one sequence length.
    """
    from tt_bio import main as _main

    shipped = set()
    for name in dir(_main):
        if name.endswith("_MODELS") and isinstance(getattr(_main, name), tuple):
            shipped |= set(getattr(_main, name))
    return sorted(shipped - set(SIZE_LADDER_MODELS) - set(SIZE_LADDER_EXEMPT)
                  - set(SIZE_LADDER_DESIGN))


def _rel_to_repo(path: Path) -> str:
    """``path`` relative to the repo for a log line, or absolute when it is outside it."""
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def _size_ladder_fragment_dir(baseline_path: Path) -> Path:
    """``docs/size_ladder_baseline.d/`` beside ``docs/size_ladder_baseline.json``."""
    return baseline_path.with_name(baseline_path.stem + ".d")


def _size_ladder_merge_models(into: dict, frag: dict) -> None:
    """Deep-merge a fragment's ``cards.<card>.models.<model>`` entries into ``into``.

    Merges down to the model entry and REPLACES it there, so a model can hold rows in the
    monolith for one card and in a fragment for another: openfold3's p150a and p300c rows
    stay where they are while its Wormhole rows arrive from the fragment. Anything
    shallower than the model entry (the card stamp, the top-level contract) is filled only
    where the destination has nothing, because the monolith owns those.
    """
    for card, block in (frag.get("cards") or {}).items():
        dest = into.setdefault("cards", {}).setdefault(card, {})
        for k, v in block.items():
            if k != "models":
                dest.setdefault(k, v)
        dest.setdefault("models", {}).update(block.get("models") or {})


def _size_ladder_read_baseline(baseline_path: Path) -> dict:
    """The baseline: the monolith, overlaid with every per-model fragment beside it.

    Six workstreams recording six models into ONE json is a merge conflict by
    construction and a write race if two of them ever run against the same checkout, so
    a model's rows may live in ``size_ladder_baseline.d/<model>.json`` instead. Reading is
    unconditional and additive: a tree with no fragment dir behaves exactly as before.
    """
    data = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
    frag_dir = _size_ladder_fragment_dir(baseline_path)
    if frag_dir.is_dir():
        for frag in sorted(frag_dir.glob("*.json")):
            _size_ladder_merge_models(data, json.loads(frag.read_text()))
    return data


def _size_ladder_committed_levers(baseline_path: Path, card: str, model: str) -> dict:
    """``model``'s levers on ``card`` as committed at HEAD, or {} when git cannot say.

    The working file is not enough to carry this card's judgements forward. A record that
    cannot carry its lower rungs across an engine change writes the entry back WITHOUT
    them, so a split re-record (top rungs, then the rest) reaches its second pass with this
    card's reasons for those rungs gone, and the cross-card carry then fills them from
    another board: boltz2's Galaxy 768/896/1024 TRANSPOSE_L1_RESIDENT came back citing
    p300c's 11x10 grid on 2026-09-23. The committed file still holds them.
    """
    try:
        rel_base = baseline_path.resolve().relative_to(REPO_ROOT)
    except ValueError:
        return {}
    rel_frag = _size_ladder_fragment_dir(rel_base) / f"{model}.json"
    data = {}
    for rel in (rel_base, rel_frag):
        try:
            txt = subprocess.run(["git", "show", f"HEAD:{rel.as_posix()}"], cwd=REPO_ROOT,
                                 capture_output=True, text=True, timeout=30,
                                 check=True).stdout
            _size_ladder_merge_models(data, json.loads(txt))
        except Exception:                                                    # noqa: BLE001
            continue
    return ((data.get("cards") or {}).get(card, {}).get("models") or {}) \
        .get(model, {}).get("levers") or {}


def _size_ladder_with_committed_reasons(old_levers: dict | None, committed: dict) -> dict:
    """``old_levers`` with every reason it lacks filled from ``committed`` (same card)."""
    out = {r: {f: dict(e) for f, e in (t or {}).items()} for r, t in (old_levers or {}).items()}
    for rung, table in (committed or {}).items():
        for flag, e in (table or {}).items():
            why = str(e.get("reason") or "").strip()
            if not why or why.startswith("TODO"):
                continue
            have = str(out.get(rung, {}).get(flag, {}).get("reason") or "").strip()
            if not have or have.startswith("TODO"):
                out.setdefault(rung, {}).setdefault(flag, {})["reason"] = why
    return out


def _size_ladder_write_fragment(baseline_path: Path, card: str, stamp: dict,
                                model: str, entry: dict) -> Path:
    """Write one model's entry for one card to its own fragment file."""
    frag_dir = _size_ladder_fragment_dir(baseline_path)
    frag_dir.mkdir(parents=True, exist_ok=True)
    path = frag_dir / f"{model}.json"
    frag = json.loads(path.read_text()) if path.exists() else {}
    frag.setdefault("what", f"size-ladder baseline rows for {model}, one file per model so "
                            f"parallel per-model recordings do not collide in one json")
    frag.setdefault("assembled_by", "scripts/release_gate.py --model size-ladder")
    # This model's own ladder, which is the shared one only when it has no extra top rung.
    # Recorded here rather than as a second field in the monolith: a model whose ceiling
    # reaches past the shared rungs is a fact about that model, and writing it into the one
    # file every branch shares is the merge conflict fragments exist to avoid.
    # The union over every board, as SIZE_LADDER_CONTRACT_RUNGS is for the shared json: writing
    # only the recording board's ladder let a p300c pass drop the 1152-1536 rungs the p150a and
    # Galaxy cells in the same file are walked at.
    frag["rungs"] = sorted(set().union(*(_size_ladder_model_rungs(model, card=c)
                                         for c in (None, *SIZE_LADDER_CARD_RUNGS))))
    block = frag.setdefault("cards", {}).setdefault(card, {})
    block.update(stamp)
    block.setdefault("models", {})[model] = entry
    path.write_text(json.dumps(frag, indent=2) + "\n")
    return path


def _size_ladder_card_rungs(card: str | None = None) -> tuple:
    """The rungs ``card`` adds to the shared ladder, or () for a board with none.

    ``card`` defaults to the board this process is running on. Passing it explicitly is what
    lets a check READ a card it is not running on: the coverage test walks every recorded
    card in the baseline, and asking a p150a host what rungs the Galaxy's ladder walks is how
    a per-board ladder turns into a demand for cells nobody owes.

    A board with no entry, and a host where the type cannot be read at all, both get the
    shared ladder: widening a ladder on a guess would demand baseline cells for a board
    nobody measured.
    """
    if card is None:
        try:
            card = _size_ladder_card_type()
        except Exception:                                                    # noqa: BLE001
            card = ""
    return tuple(SIZE_LADDER_CARD_RUNGS.get(card, ()))


def _size_ladder_every_rung() -> tuple:
    """Every rung any model on the ladder measures: the shared set, each model's extras, and
    each design model's own axis.

    The design rungs belong here because this is what --size-ladder-rungs is validated
    against, and without them `--size-ladder-models boltzgen --size-ladder-rungs 3225` was
    rejected as "not on the ladder" against a list of residue counts boltzgen does not walk.
    Nothing else widens: the models' own ladders are still taken one at a time from
    _size_ladder_model_rungs, so a fold model never sees an atom rung.
    """
    every = set(SIZE_LADDER_CONTRACT_RUNGS)
    for extra in SIZE_LADDER_EXTRA_RUNGS.values():
        every |= set(extra)
    for d in SIZE_LADDER_DESIGN.values():
        every |= set(d["rungs"])
    return tuple(sorted(every))


def _size_ladder_arg_rungs(spec: str | None) -> tuple | None:
    """``--size-ladder-rungs`` parsed against the ladder, or None for all of it."""
    if not spec:
        return None
    want = tuple(int(x) for x in spec.split(",") if x.strip())
    every = _size_ladder_every_rung()
    unknown = [n for n in want if n not in every]
    if unknown:
        sys.exit(f"--size-ladder-rungs {spec}: {','.join(map(str, unknown))} is not on the "
                 f"ladder ({','.join(map(str, every))}). A rung needs a fixture "
                 f"(_size_ladder_fixture) and a place in SIZE_LADDER_RUNGS, in "
                 f"SIZE_LADDER_EXTRA_RUNGS for one model's own top rung, or in that design "
                 f"model's SIZE_LADDER_DESIGN rungs; measuring a size the baseline has no "
                 f"column for records nothing.")
    return tuple(n for n in every if n in want)   # always ascending


def run_size_ladder(keep: bool, record: bool, baseline_path: Path,
                    models=None, rungs=None, fragment: bool = False, part: bool = False) -> dict:
    """The size-generality arm (see the SIZE_LADDER comment block and the module
    docstring for the standing rule it enforces).

    Check mode folds every model at every rung through the lever census and
    fails on any divergence from the checked-in baseline. Record mode
    (--size-ladder-record) re-measures the baseline for THIS card type,
    preserving other cards' blocks and carrying existing exemption reasons
    forward; dark levers with no carried reason are written as TODO and the
    check mode refuses to pass until each carries a real one-line reason.
    """
    subset = models is not None
    models = list(models or SIZE_LADDER_MODELS)
    # The default is every rung any model measures; a named subset FILTERS each model's
    # own ladder below, because that is not the same tuple for every model once a model
    # carries an extra top rung (SIZE_LADDER_EXTRA_RUNGS).
    want = tuple(rungs) if rungs else None
    rungs = want or _size_ladder_every_rung()
    # A PART is one rung group of a ladder whose other groups run as their own legs
    # (gate_fanout.py): the gate's verdict needs every part, so no rung goes unread.
    if not record and not part and rungs != _size_ladder_every_rung():
        return {"model": "size-ladder", "seconds": 0, "gate": False,
                "card": _size_ladder_card_type(), "rungs": list(rungs),
                "error": "--size-ladder-rungs is a RECORD-mode resume aid, not a way to "
                         "narrow the check. A check over a subset of the ladder passes "
                         "without reading the rungs where a lever most often goes dark, "
                         "which is the arm's whole purpose.", "legs": []}
    card = _size_ladder_card_type()
    if not subset:      # a card-only model has no ladder on this board; nothing is owed here
        models = [m for m in models if m not in SIZE_LADDER_CARD_ONLY
                  or card in SIZE_LADDER_CARD_ONLY[m]]
    workdir = SIZE_LADDER_WORKDIR
    # Only on a full run: --size-ladder-models is for a debug or single-model record and
    # must not be blocked by a gap it is not trying to close.
    gap = [] if subset else _size_ladder_coverage_gap()
    if gap:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"not on the ladder and not in SIZE_LADDER_EXEMPT: "
                         f"{', '.join(gap)} — add the model to SIZE_LADDER_MODELS and "
                         f"record its rungs, or write why the arm does not cover it",
                "legs": []}
    try:
        baseline = _size_ladder_read_baseline(baseline_path)
        # Exemption reasons are the one thing worth reading across files even when
        # --size-ladder-baseline points somewhere else: a fresh fragment for a new card
        # type holds no judgements at all, and the committed union does.
        reasons_from = (baseline
                        if baseline_path.resolve() == SIZE_LADDER_BASELINE.resolve()
                        else _size_ladder_read_baseline(SIZE_LADDER_BASELINE))
    except Exception as e:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"baseline {baseline_path} unreadable: {e}", "legs": []}
    if not record and not baseline:
        return {"model": "size-ladder", "seconds": 0, "gate": False, "card": card,
                "error": f"no baseline at {baseline_path} — record one with "
                         f"--size-ladder-record", "legs": []}

    ladders = {m: _size_ladder_model_rungs(m, want) for m in models}
    shown = sorted({r for rs in ladders.values() for r in rs})
    # One config line per arm the run actually walks. A design-only run has no predict fold
    # and no nesso1 affinity, and printing theirs described a run that did not happen.
    how = []
    if [m for m in models if m not in SIZE_LADDER_DESIGN and m != "nesso1"]:
        how.append(f"predict folds: {SIZE_LADDER_STEPS} steps, 1 sample, seed {SEED}, "
                   f"single-sequence")
    if "nesso1" in models:
        how.append(f"nesso1: tt-bio affinity, bf16 trunk, {SIZE_LADDER_NESSO_RECYCLING} "
                   f"recycles, {SIZE_LADDER_NESSO_TOKENS_BUDGET}-token crop")
    for m in models:
        if m in SIZE_LADDER_DESIGN:
            d = SIZE_LADDER_DESIGN[m]
            how.append(f"{m}: tt-bio design, 1 design, "
                       + (f"seed {SEED}, " if d["seeded"] else "unseeded, ")
                       + f"axis {d['axis']}, {' '.join(d['steps'])}")
    print(f"\n{'='*70}\n[size-ladder] {'RECORDING baseline' if record else 'checking'} "
          f"for card {card}: {', '.join(models)} at rungs "
          f"{','.join(map(str, shown))}\n"
          + "".join(f"[size-ladder] {h}\n" for h in how) + f"{'='*70}", flush=True)
    t0 = time.monotonic()
    legs = []
    if record:
        card_block = baseline.get("cards", {}).get(card, {})
        old_models = card_block.get("models", {})
        # The monolith's OWN rows for this card, read past the fragment overlay. What gets
        # carried forward per model comes from the merged view above (rf3's own earlier rungs
        # may live in its fragment), but what gets written BACK to the monolith may only be
        # what the monolith already held: seeding it from the merged view copied every
        # sibling's fragment rows into the one file the fragments exist to keep them out of.
        try:
            mono = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
        except Exception:
            mono = {}
        mono_models = mono.get("cards", {}).get(card, {}).get("models", {})
        # Seeded with the card's existing models, not empty: recording a subset
        # (--size-ladder-models) then UPDATES those models and leaves the rest of
        # the card block intact. A 6-model record is ~2 h of device time, so it
        # has to be resumable a model at a time instead of all-or-nothing.
        #
        # From the MONOLITH alone, though, not from `baseline` — `baseline` is the
        # resolved read (monolith overlaid with every fragment), so seeding from it
        # copies fragment-recorded models straight back into the one file the
        # fragments exist to keep them out of. Six branches recording six models
        # with --size-ladder-fragment would each write the other five's rows into
        # docs/size_ladder_baseline.json, which is the merge conflict the split was
        # for, and the copy then goes stale in silence because the fragment wins on
        # read. `old_models` above stays resolved: carry and exemption-reason
        # inheritance need a model's previous entry wherever it actually lives.
        mono = json.loads(baseline_path.read_text()) if baseline_path.exists() else {}
        mono_models = mono.get("cards", {}).get(card, {}).get("models", {})
        stamp = {"recorded": time.strftime("%Y-%m-%d"), "host": socket.gethostname(),
                 "commit": _repo_commit(), "host_threads": HOST_THREADS}
        # The card-level stamp describes the LAST record pass, so on a subset record
        # (--size-ladder-models) it stops describing the models that pass did not touch.
        # rf3 was recorded on qb1 while the other five were recorded on pc; without a
        # per-model stamp the file then claims all six came from qb1. So every entry
        # carries its own, and an entry from before this existed inherits the card-level
        # stamp it WAS recorded under, which is the one being overwritten here.
        old_stamp = {k: mono.get("cards", {}).get(card, {}).get(k)
                     for k in ("recorded", "host", "commit")}
        carried = {}
        for m_old, e_old in mono_models.items():
            e_old = dict(e_old)
            for k, v in old_stamp.items():
                if v is not None:
                    e_old.setdefault(k, v)
            carried[m_old] = e_old
        new_card = {**stamp, "models": carried}
        todos = 0

        def _flush_baseline():
            # Writes the MONOLITH's own content, never `baseline`, which is the monolith
            # overlaid with every fragment beside it. Serialising the overlay put every
            # sibling's fragment rows into the shared json on any record pass that touched
            # it: boltz-2's whole Wormhole entry, 1499 lines of it, duplicated out of the
            # file that owns it and into the file six branches share.
            #
            # An empty card block is not written either. In --size-ladder-fragment mode every
            # model this pass recorded went to its own file, so on a card type the
            # monolith has never held (the Wormhole Galaxy) `new_card` is stamp-only,
            # and writing that would put this pass's host and commit in the one file five
            # sibling branches are also editing, for no rows at all.
            if new_card.get("models"):
                mono.setdefault("cards", {})[card] = new_card
            mono.update({
                "format": 1,
                "what": "size-ladder release-gate baseline: per-model lever census and "
                        "runtime scaling exponents at every rung, per card type",
                "rule": "a perf lever may not land default-ON on the strength of one "
                        "sequence length; re-record after any size-affecting change",
                "record_with": "python3 scripts/release_gate.py --model size-ladder "
                               "--size-ladder-record",
                # The LADDER, not this pass's subset. --size-ladder-rungs records a rung at
                # a time, and writing the subset here would have the file claim a four-rung
                # ladder because the last resumed pass measured four of them.
                "rungs": list(SIZE_LADDER_CONTRACT_RUNGS),
                "fold": {"single_sequence": True, "sampling_steps": SIZE_LADDER_STEPS,
                         "diffusion_samples": 1, "seed": SEED},
            })
            baseline_path.parent.mkdir(parents=True, exist_ok=True)
            # Only if it actually changed. In --size-ladder-fragment mode every measured row
            # went to its own file and all that is left here is the top-level contract, which
            # is a set of constants every model's record pass would rewrite identically. Six
            # branches each touching the shared json to write bytes it already contains is the
            # merge conflict the fragments exist to avoid, so a no-op stays a no-op.
            text = json.dumps(mono, indent=2) + "\n"
            if not baseline_path.exists() or baseline_path.read_text() != text:
                baseline_path.write_text(text)

        for m in models:
            pre = _size_ladder_precondition(m)
            if pre:
                legs.append({"model": m, "gate": False, "error": pre, "findings": [pre]})
                continue
            # A resumed pass measures its rung at the rep count the CHECK will read, taken
            # from the entry it is resuming. Without this, `--size-ladder-rungs 640` records
            # 640 from a single fold while the baseline's own `reps` says 3, so the check
            # compares a median of three against a single draw. That is not hypothetical on a
            # shared host: rf3's five reps at 512 on the Wormhole Galaxy read 96.9, 117.3,
            # 81.1, 80.6, 86.7 s -- sigma 16.6 % against 1.9 % on a quiet Blackhole, because
            # the box is serving 23 production workers -- and a one-draw rung on that spread
            # can fake an exponent step of more than 1.
            reps_other = max(1, int((old_models.get(m) or {}).get("reps") or 1))
            _size_ladder_fold_timeouts(m, (old_models.get(m) or {}).get("runtime_s"))
            meas = _size_ladder_measure_model(m, ladders[m], workdir,
                                              SIZE_LADDER_SIGMA_REPS, reps_other)
            all_refused = None
            if meas.get("refused") and meas.get("error") and not meas.get("runtime_s"):
                # Every rung asked for is above the guard. On a full ladder that is a model with
                # a ceiling under 256 and stays an error; on a resume pass it is the refusal the
                # arm exists to record, so keep it and let the carry below supply the rungs
                # beneath it. Nothing to carry puts the error back.
                all_refused = meas["error"]
                meas = {"levers": {}, "runtime_s": {}, "refused": meas["refused"], "sigma": None,
                        "sigmas": {}, "census_jsons": {}, "grid": None, "drift": []}
            err = _size_ladder_record_refusal(meas)
            block = skip = None
            if err is None:
                block, skip = _size_ladder_exponent_block(m, meas["runtime_s"], meas["sigma"],
                                                          meas.get("sigmas"),
                                                          meas.get("load"))
                # Re-measure at the rep count the CHECK will use. Only the sigma rung was repeated
                # above, so a model noisy enough to need a median went into the baseline
                # single-shot at the other three rungs while the check reads a median of three
                # there. openfold3 recorded 15.8 s at 256 that way and checked at 7.3 s on the
                # same card and commit, failing its own 256->512 exponent by 0.96 with nothing
                # changed but how many folds the number came from.
                reps = (block or {}).get("reps", 1)
                if reps > reps_other:
                    again = [r for r in ladders[m]
                             if r not in _size_ladder_sigma_rungs(m)]
                    print(f"  [size-ladder] {m}: sigma needs a median of {reps}, re-measuring "
                          f"{','.join(map(str, again))} at {reps} reps", flush=True)
                    m2 = _size_ladder_measure_model(m, again, workdir, reps, reps,
                                                    prior=meas.get("runs"))
                    err = _size_ladder_record_refusal(m2)
                    if err is None:
                        for k in ("levers", "runtime_s", "census_jsons",
                                  "runtime_reps_s", "aiclk", "load", "structure"):
                            meas.setdefault(k, {}).update(m2.get(k) or {})
                        block, skip = _size_ladder_exponent_block(m, meas["runtime_s"],
                                                                  meas["sigma"],
                                                                  meas.get("sigmas"),
                                                                  meas.get("load"))
            if err:
                print(f"  [size-ladder] {m}: NOT RECORDED — {err}", flush=True)
                legs.append({"model": m, "gate": False, "error": err, "findings": [err]})
                continue
            carried_rungs = _size_ladder_carry_rungs(meas, old_models.get(m), stamp)
            if all_refused and not meas["runtime_s"]:
                print(f"  [size-ladder] {m}: NOT RECORDED — {all_refused}, and no same-engine "
                      f"rungs to carry beneath it", flush=True)
                legs.append({"model": m, "gate": False, "error": all_refused,
                             "findings": [all_refused]})
                continue
            if carried_rungs:
                block, skip = _size_ladder_exponent_block(m, meas["runtime_s"], meas["sigma"],
                                                          meas.get("sigmas"),
                                                          meas.get("load"))
            todos += _size_ladder_fill_reasons(
                meas["levers"],
                _size_ladder_with_committed_reasons(
                    old_models.get(m, {}).get("levers"),
                    _size_ladder_committed_levers(baseline_path, card, m)),
                _size_ladder_other_card_levers(reasons_from, card, m))
            entry = {"grid": meas.get("grid"), **stamp,
                     "runtime_s": meas["runtime_s"], "levers": meas["levers"]}
            if meas.get("runtime_reps_s"):
                entry["runtime_reps_s"] = meas["runtime_reps_s"]
            if meas.get("aiclk"):
                entry["aiclk"] = meas["aiclk"]
            if meas.get("load"):
                entry["load"] = meas["load"]
            if meas.get("structure"):
                entry["structure"] = meas["structure"]
            if m in SIZE_LADDER_DESIGN:
                entry["axis"] = SIZE_LADDER_DESIGN[m]["axis"]
                entry["runtime_from"] = meas.get("runtime_src")
            if meas.get("refused"):
                entry["refused"] = meas["refused"]
                for rung, why in meas["refused"].items():
                    print(f"  [size-ladder] {m}: rung {rung} REFUSED, recorded as a refusal "
                          f"— {why}", flush=True)
            if carried_rungs:
                entry["rungs_carried"] = carried_rungs
            if block:
                entry.update(block)
            else:
                entry["exponents_skipped"] = skip
            entry["exponents_measured"] = _size_ladder_all_pair_exponents(meas["runtime_s"])
            if fragment:
                frag = _size_ladder_write_fragment(baseline_path, card, stamp, m, entry)
                # Drop the monolith's copy for THIS card so the two cannot disagree; the
                # fragment is now the only place this (card, model) is recorded.
                new_card["models"].pop(m, None)
                # Not relative_to(REPO_ROOT): --size-ladder-baseline exists so a smoke run
                # can record to scratch, and a scratch path is not under the repo, so
                # relativising it raised ValueError and took the whole record pass with it.
                print(f"  [size-ladder] {m}: recorded to {_rel_to_repo(frag)}", flush=True)
            else:
                new_card["models"][m] = entry
            legs.append({"model": m, "gate": True, "error": None, "findings": [],
                         "runtime_s": meas["runtime_s"],
                         "exponents": {k: v["k"] for k, v in block["exponents"].items()}
                         if block else {}})
            if skip:
                legs[-1]["exponents_skipped"] = skip
            # Beside the baseline being written, not always the committed directory:
            # --size-ladder-baseline exists so a smoke run can record to scratch, and a
            # fixed provenance path made that scratch run overwrite the committed
            # evidence for the REAL baseline (hit 2026-08-22 by a 256-rung smoke).
            prov = (SIZE_LADDER_PROVENANCE
                    if baseline_path.resolve() == SIZE_LADDER_BASELINE.resolve()
                    else baseline_path.parent / f"{baseline_path.stem}_census")
            prov.mkdir(parents=True, exist_ok=True)
            for rung, cj in meas["census_jsons"].items():
                shutil.copy(cj, prov / f"census_{m}_{rung}_{card}.json")
            # After every model, so a run that dies at model 4 keeps models 1-3.
            _flush_baseline()
        _flush_baseline()
        if todos:
            print(f"[size-ladder] {todos} dark lever(s) need a one-line exemption "
                  f"reason — search TODO in {baseline_path} and fill them in; the "
                  f"check FAILS on any dark lever without a reason.", flush=True)
    else:
        card_block = baseline.get("cards", {}).get(card)
        if card_block is None:
            return {"model": "size-ladder", "seconds": time.monotonic() - t0,
                    "gate": False, "card": card,
                    "error": f"NO BASELINE for card type '{card}' in "
                             f"{baseline_path.name} — record one on this card type: "
                             f"--model size-ladder --size-ladder-record", "legs": []}
        for m in models:
            base_model = card_block.get("models", {}).get(m)
            if base_model is None:
                gap = SIZE_LADDER_KNOWN_GAP.get(m)
                if gap:
                    reason, followup = gap
                    err = f"{m} not in the {card} baseline: {reason} " \
                          f"(follow-up: {followup})"
                else:
                    err = f"{m} not in the {card} baseline (added to " \
                          f"SIZE_LADDER_MODELS after recording? re-record)"
                legs.append({"model": m, "gate": False, "error": err,
                             "findings": [err]})
                continue
            # A part reads only its own rungs, so an exponent interval with one end in another
            # part would be skipped by every part. Refuse it before any fold instead.
            split = part and _size_ladder_split_intervals(base_model, ladders[m])
            if split or (part and not ladders[m]):
                err = (f"{m}: exponent interval(s) {', '.join(split)} span two ladder parts, so no "
                       f"part reads them; run the ladder whole or regroup the parts" if split else
                       f"{m}: none of rungs {','.join(map(str, want))} is on its {card} ladder, "
                       f"so this part would pass without a fold")
                legs.append({"model": m, "gate": False, "error": err, "findings": [err]})
                continue
            legs.append(_size_ladder_check_model(
                m, ladders[m], base_model, workdir,
                _size_ladder_threads_differ(baseline_path, card, m), part=part))

    gate = bool(legs) and all(l["gate"] for l in legs)
    row = {"model": "size-ladder", "seconds": time.monotonic() - t0, "gate": gate,
           "card": card, "rungs": shown,
           "error": next((l["error"] for l in legs if l["error"]), None),
           "legs": legs}
    if not keep:
        shutil.rmtree(workdir, ignore_errors=True)
    return row


# --- L1-budget leg (issue #11) ------------------------------------------------

# Module globals `tt_bio.tenstorrent._apply_grid_thresholds` rewrites, plus the active grid
# and the two clash memos. The arithmetic leg installs a part's grid/L1, so it must put the
# module back exactly as it found it: the live leg and every other in-process leg share it.
_L1_BUDGET_SAVED = (
    "_IS_SMALL_GRID", "SEQ_LEN_MORE_CHUNKING", "TRANSITION_BATCH_CHUNKING_THRESHOLD",
    "TRANSITION_W_CHUNKING_THRESHOLD", "TRIANGLE_ATT_CHUNK_SIZE_FAST", "TRANSITION_W_CHUNK_SIZE",
    "TRIANGLE_MULT_L1_MAX_SEQ_FAST", "SMALL_GRID_SEQ_TILE", "SMALL_GRID_PAIR_TILE_AREA",
    "SMALL_GRID_MSA_TILE_AREA", "TRIANGLE_MULT_L1_MAX_SEQ", "TRANSITION_L1_CHUNK_BYTES_PER_CORE",
    "TRIATT_CHUNK_L1_SPILL_BYTES", "COMPUTE_GRID_MAIN", "CORE_GRID_MAIN",
)


def _l1_budget_ladder(tt, seq: int, hidden: int, batch: int, part: str) -> list:
    """Walk the trimul retry ladder for one call shape. Returns failure strings.

    The invariant: a width that clashes on this part must be escapable. The budget picks a
    width; if that width throws at program creation the next pick must be strictly narrower,
    still a divisor of `hidden` (narrowing is only bit-exact because the width partitions an
    independent-channel sum), and the ladder must reach the minimum width in finitely many
    steps, where the shape leaves L1 for DRAM. Issue #11 was exactly the absence of this:
    the 130-core budget picked 256 on a 110-core grid, 256 threw, and nothing in the code
    could pick anything else, so the fold was dead.
    """
    import ttnn
    fails = []
    shape = f"seq={seq} hidden={hidden} batch={batch}"
    tt._TRIMUL_CHUNK_CLASH.clear()
    tt._TRIMUL_DRAM_SHAPES.clear()
    width = tt._trimul_chunk_size(seq, hidden, batch)
    if hidden % width:
        fails.append(f"{part} {shape}: budget picked width {width}, not a divisor of hidden "
                     f"{hidden} — narrowing would not be bit-exact")
    steps = 0
    while width > tt.TRIANGLE_MULT_CHUNK_SIZE:
        steps += 1
        if steps > 16:
            fails.append(f"{part} {shape}: retry ladder did not reach the minimum width in "
                         f"16 steps (stuck at {width})")
            break
        tt._record_trimul_clash(seq, hidden, batch, width)
        nxt = tt._trimul_chunk_size(seq, hidden, batch)
        if nxt >= width:
            fails.append(f"{part} {shape}: width {width} clashed and the budget still picks "
                         f"{nxt} — a clash on this part has no way out (issue #11)")
            break
        if hidden % nxt:
            fails.append(f"{part} {shape}: narrowed {width} -> {nxt}, not a divisor of hidden "
                         f"{hidden} — narrowing would not be bit-exact")
            break
        width = nxt
    # At the minimum width the only remaining move is to leave L1 altogether.
    tt._TRIMUL_DRAM_SHAPES.add(seq)
    if tt._triangle_mul_memory_config(seq).buffer_type != ttnn.BufferType.DRAM:
        fails.append(f"{part} {shape}: at the minimum width the shape cannot fall back to "
                     f"DRAM — the ladder has no floor")
    tt._TRIMUL_CHUNK_CLASH.clear()
    tt._TRIMUL_DRAM_SHAPES.clear()
    return fails


def run_l1_budget_static() -> dict:
    """Arithmetic leg — no device, no fold. Runs tt_bio.tenstorrent's own trimul budget at
    every part class in L1_BUDGET_PARTS and checks the issue-#11 invariant on each."""
    import ttnn
    import tt_bio.tenstorrent as tt

    row = {"model": "l1-budget:arith", "seconds": None, "parts": len(L1_BUDGET_PARTS),
           "checks": 0, "gate": False, "error": None, "fails": []}
    t0 = time.monotonic()
    # A build with no clash-narrowing mechanism at all fails the leg, it does not crash it:
    # that build is exactly the one issue #11 was filed against.
    missing = [n for n in ("_record_trimul_clash", "_TRIMUL_CHUNK_CLASH", "_TRIMUL_DRAM_SHAPES")
               if not hasattr(tt, n)]
    if missing:
        row["seconds"] = time.monotonic() - t0
        row["fails"] = [f"tt_bio.tenstorrent has no {', '.join(missing)}: a trimul chunk width "
                        f"that clashes on this part cannot be narrowed, so the fold dies at "
                        f"program creation with no way out (issue #11)"]
        return row
    saved = {n: getattr(tt, n) for n in _L1_BUDGET_SAVED}
    saved_clash = dict(tt._TRIMUL_CHUNK_CLASH)
    saved_dram = set(tt._TRIMUL_DRAM_SHAPES)
    real_l1 = ttnn.get_max_worker_l1_unreserved_size
    fails = []
    try:
        for part, grid, l1, dram, _prov in L1_BUDGET_PARTS:
            ttnn.get_max_worker_l1_unreserved_size = lambda _l1=l1: _l1
            tt.COMPUTE_GRID_MAIN = grid
            tt.CORE_GRID_MAIN = ttnn.CoreGrid(y=grid[1], x=grid[0])
            tt._apply_grid_thresholds(grid)
            for name in ("_trimul_l1_max_seq", "_triangle_mul_program_config"):
                fn = getattr(tt, name, None)
                if hasattr(fn, "cache_clear"):
                    fn.cache_clear()
            for hidden in L1_BUDGET_HIDDEN:
                for seq in L1_BUDGET_SEQ_LENS:
                    fails += _l1_budget_ladder(tt, seq, hidden, 1, part)
                    row["checks"] += 1
            # Host-concat budget, the DRAM-keyed figure. Asserted as behaviour, not as its own
            # arithmetic: a <=12 GiB part must keep the measured 1.5 GiB exactly, a >=16 GiB part
            # must not still be running the 12 GiB figure, and no part may tighten.
            budget = tt._concat_host_budget(dram)
            row["checks"] += 1
            if budget < tt.CONCAT_HOST_BYTES_BASE:
                fails.append(f"{part}: host-concat budget {budget} is below the measured "
                             f"{tt.CONCAT_HOST_BYTES_BASE} base — the budget may only widen")
            if dram <= 12 * 2 ** 30 and budget != 1_610_612_736:
                fails.append(f"{part}: a {dram / 2**30:.3f} GiB part must keep the measured "
                             f"1.5 GiB host-concat budget byte for byte, got {budget}")
            if dram >= 16 * 2 ** 30 and budget <= 1_610_612_736:
                fails.append(f"{part}: {dram / 2**30:.3f} GiB of DRAM and the host-concat budget "
                             f"is still the 12 GiB-Wormhole figure {budget} — the issue-#11 "
                             f"class, a calibration point applied outside its measured range")
            for aa, h, host_on_wh in CONCAT_REFINER_SHAPES:
                row["checks"] += 1
                on_host = h * h * 384 * 2 > budget
                want = host_on_wh and dram <= 12 * 2 ** 30
                if on_host != want:
                    fails.append(f"{part}: the OpenDDE refiner pair tensor at {aa} aa (H={h}, "
                                 f"{h * h * 384 * 2 / 2**30:.4f} GiB) assembles on the "
                                 f"{'host' if on_host else 'device'} and should be on the "
                                 f"{'host' if want else 'device'}")

            for cpart, (seq, hidden, batch), width, _src in L1_BUDGET_MEASURED_CLASHES:
                if cpart != part:
                    continue
                # A width measured to clash on this part must be escapable, from whatever
                # the budget picks down to below it.
                tt._TRIMUL_CHUNK_CLASH.clear()
                tt._record_trimul_clash(seq, hidden, batch, width)
                got = tt._trimul_chunk_size(seq, hidden, batch)
                tt._TRIMUL_CHUNK_CLASH.clear()
                row["checks"] += 1
                if got >= width:
                    fails.append(f"{part} seq={seq} hidden={hidden}: width {width} is MEASURED "
                                 f"to clash here and the budget still picks {got}")
        # The rule the leg exists to enforce: no grid tt-bio can select is unrepresented.
        table_grids = {g for _n, g, _l, _d, _p in L1_BUDGET_PARTS}
        for grid in ((tt.COMPUTE_GRID_X_13, tt.COMPUTE_GRID_Y),
                     (tt.COMPUTE_GRID_X_11, tt.COMPUTE_GRID_Y)):
            if grid not in table_grids:
                fails.append(f"grid {grid[0]}x{grid[1]} is selectable by "
                             f"_configure_active_compute_grid but has no L1_BUDGET_PARTS row — "
                             f"add the part and its measured per-core L1 in the same commit")
    except Exception as e:
        row["error"] = f"{type(e).__name__}: {e}"
    finally:
        ttnn.get_max_worker_l1_unreserved_size = real_l1
        for n, v in saved.items():
            setattr(tt, n, v)
        tt._TRIMUL_CHUNK_CLASH.clear()
        tt._TRIMUL_CHUNK_CLASH.update(saved_clash)
        tt._TRIMUL_DRAM_SHAPES.clear()
        tt._TRIMUL_DRAM_SHAPES.update(saved_dram)
    row["seconds"] = time.monotonic() - t0
    row["fails"] = fails
    row["gate"] = not fails and row["error"] is None
    return row


def _l1_budget_physical_grid() -> tuple:
    """The running part's compute grid, read in a throwaway subprocess so this driver never
    holds a device while the fold legs below need it."""
    _release_driver_device()  # the docstring above is an invariant, not a hope
    code = ("import ttnn;d=ttnn.open_device(device_id=0);g=d.compute_with_storage_grid_size();"
            "print(int(g.x),int(g.y));ttnn.close_device(d)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True,
                         cwd=REPO_ROOT, timeout=600)
    for line in reversed(out.stdout.strip().splitlines()):
        parts = line.split()
        if len(parts) == 2 and all(p.isdigit() for p in parts):
            return (int(parts[0]), int(parts[1]))
    raise RuntimeError(f"could not read the compute grid: {out.stdout[-500:]} {out.stderr[-500:]}")


def _l1_budget_small_grid(grid) -> bool:
    """True when tenstorrent._apply_grid_thresholds puts `grid` on the small-part chunk sizes."""
    import tt_bio.tenstorrent as tt
    return grid[0] * grid[1] < tt.COMPUTE_GRID_X_11 * tt.COMPUTE_GRID_Y


def _l1_budget_fold(label: str, grid, cap: int, keep: bool, data: Path = L1_BUDGET_DATA) -> dict:
    """One fold of `data` (fkg unless given) at a forced grid and/or a forced trimul chunk width."""
    out = RUN_DIR / f"l1_budget_gate_{label}"
    if out.exists():
        shutil.rmtree(out)
    env = os.environ.copy()
    env.pop("TT_BIO_FORCE_GRID", None)
    if grid is not None:
        env["TT_BIO_FORCE_GRID"] = f"{grid[0]},{grid[1]}"
    if cap:
        env["TT_BIO_TRIMUL_CHUNK_CAP"] = str(cap)
    else:
        env.pop("TT_BIO_TRIMUL_CHUNK_CAP", None)
    cmd = [sys.executable, "-m", "tt_bio.main", "predict", str(data),
           "--model", L1_BUDGET_MODEL, "--single_sequence",
           "--sampling_steps", str(L1_BUDGET_STEPS), "--diffusion_samples", "1",
           "--seed", str(SEED), "--out_dir", str(out), "--debug"]
    # This arm builds its own fold command and so has never honoured the gate's --fast, which is
    # a coverage hole rather than an oversight to fix silently: --fast ships a bfp8 trunk
    # (`_dtype()` returns bfloat8_b under `_FAST_MODE`), and this is the ONLY arm that checks
    # whether a configuration gives the same answer on a different core grid. Block float shares
    # one exponent per block and the grid sets where the block boundaries fall, which is exactly
    # how TT_BIO_TRIATT_B8 failed this arm. Opt-in rather than default so the gate's shipped
    # behaviour is unchanged until somebody decides this should always run.
    if os.environ.get("C14_L1BUDGET_FAST") == "1":
        cmd.append("--fast")
    print(f"\n{'='*70}\n[l1-budget] folding {data.name} on {L1_BUDGET_MODEL}, "
          f"grid {'native' if grid is None else f'{grid[0]}x{grid[1]}'}"
          f"{f', trimul width capped at {cap}' if cap else ''}\n{'='*70}", flush=True)

    row = {"model": f"l1-budget:{label}", "target": data.stem, "grid": grid, "cap": cap, "seconds": None,
           "clashes": None, "md5": None, "gate": False, "error": None}
    log = RUN_DIR / f"l1_budget_gate_{label}.log"
    t0 = time.monotonic()
    with open(log, "wb") as fh:
        rc, timed_out = _run_fold(cmd, FOLD_TIMEOUT_S, cwd=REPO_ROOT, env=env,
                                  stdout=fh, stderr=subprocess.STDOUT)
    row["seconds"] = time.monotonic() - t0
    text = _fold_log_text(log)
    # Every clash tt-metal threw. The fix catches these and retries narrower, so a nonzero
    # count is not a failure -- an escaped one shows up as a nonzero exit code below.
    row["clashes"] = text.count("clash with L1 buffers")
    if timed_out:
        row["error"] = _with_hung_chip(f"predict timed out after {FOLD_TIMEOUT_S}s", text)
        return row
    if rc != 0:
        tail = [l for l in text.splitlines() if "clash with L1 buffers" in l]
        row["error"] = (f"predict exited {rc}"
                        + (f" — an L1/CB clash escaped: {tail[-1][-160:]}" if tail else ""))
        row["error"] = _with_hung_chip(row["error"], text)
        return row
    results = out / _l1_budget_results_dir(data)
    cifs = sorted((results / "structures").glob("*.cif")) if (results / "structures").exists() else []
    if not cifs:
        row["error"] = f"predict wrote no CIF under {results}"
        return row
    try:
        _parse_gate(cifs, name=data.stem)
    except Exception as e:
        row["error"] = f"CIF parse failed: {e}"
        return row
    h = hashlib.md5()
    for cif in cifs:
        h.update(cif.read_bytes())
    row["md5"] = h.hexdigest()
    row["gate"] = True
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
        log.unlink(missing_ok=True)
    return row


def _l1_budget_results_dir(data: Path) -> str:
    from tt_bio.main import predict_results_dir_name
    return predict_results_dir_name(L1_BUDGET_MODEL, data.stem)


def run_l1_budget_fold(keep: bool) -> list:
    """Live leg — fold Taylor's target on this part's grid ladder, and prove the retry is
    numerics-neutral.

    Two things no other leg can see:
      1. Grid classes. Every grid in L1_BUDGET_PARTS that fits inside the physical grid gets
         a fold, so the >=110-core baseline-budget path and the <110-core scaled path are both
         exercised on whatever part the gate runs on. On a 110-core p300 the native leg IS
         issue #11's crash: pre-fix it dies here.
      2. Retry neutrality. The cold native fold reaches its width by clashing and narrowing;
         the capped fold starts at that narrow width and never clashes. Same numbers or the
         retry is contaminated by the interrupted attempt.
    """
    phys = _l1_budget_physical_grid()
    legs = [("native", None, 0)]
    for name, grid, _l1, _dram, _prov in L1_BUDGET_PARTS:
        if grid == phys or grid[0] > phys[0] or grid[1] > phys[1]:
            continue  # native already covers phys; a bigger grid than the part has cannot be forced
        if any(grid == g for _lbl, g, _c in legs):
            continue
        legs.append((f"{grid[0]}x{grid[1]}", grid, 0))
    legs.append(("narrow", None, L1_BUDGET_CAP))
    rows = [_l1_budget_fold(label, grid, cap, keep) for label, grid, cap in legs]
    small = _l1_budget_small_grid
    wide = [g for _lbl, g, _c in legs if g is not None and small(g) == small(phys)]
    if wide:
        rows += [_l1_budget_fold(f"512-{label}", grid, 0, keep, data=L1_BUDGET_WIDE_DATA)
                 for label, grid in [("native", None)] + [(f"{g[0]}x{g[1]}", g) for g in wide]]

    # Neutrality: the clash-and-narrow fold must match the never-clashed one byte for byte.
    cold = next((r for r in rows if r["model"] == "l1-budget:native"), None)
    narrow = next((r for r in rows if r["model"] == "l1-budget:narrow"), None)
    if cold and narrow and cold["md5"] and narrow["md5"] and cold["md5"] != narrow["md5"]:
        narrow["gate"] = False
        narrow["error"] = (f"retry is NOT numerics-neutral: clash-and-narrow {cold['md5']} != "
                           f"width-capped {narrow['md5']}")
    return rows


def batch_position_failures(rows: list, n: int) -> list:
    """Why a batch-position run fails, or [] if it passes. Pure, so it is testable.

    ``rows[:n]`` are byte-identical targets and must agree on every field in
    BATCH_POSITION_FIELDS. ``rows[n:]`` is the differing control, which must NOT match
    them: without that check a run where every fold collapsed to one constant would also
    report agreement, which is the right answer for the wrong reason.
    """
    same = rows[:n]
    if len(same) < n:
        return [f"only {len(same)}/{n} identical targets folded"]
    fails = []
    for f in BATCH_POSITION_FIELDS:
        vals = [r.get(f) for r in same]
        if len(set(map(repr, vals))) != 1:
            fails.append(f"{f} depends on batch position: {vals}")
    control = rows[n:]
    if not control:
        fails.append("no differing control target in the batch, so agreement is unproven")
    else:
        for f in BATCH_POSITION_FIELDS:
            if control[0].get(f) == same[0].get(f):
                fails.append(f"the control target matched the identical ones on {f} "
                             f"({control[0].get(f)}), so this leg is not discriminating")
    return fails


def run_batch_position(keep: bool) -> dict:
    """Fold identical targets at different batch positions and require identical results.

    Drives scripts/boltz2_affinity_batch_position_repro.py, which folds every target
    through the same ``_WorkerState`` path a spawned worker uses and writes one JSON
    record per target. Its own exit code already encodes the identical-target verdict;
    this leg re-derives it from the JSON so a partial run cannot read as a pass, and
    adds the differing-control check.
    """
    row = {"model": "batch-position", "seconds": None, "rows": [], "gate": False,
           "error": None}
    if not BATCH_POSITION_SCRIPT.exists():
        row["error"] = f"missing {BATCH_POSITION_SCRIPT}"
        return row
    out = RUN_DIR / "batch_position_gate"
    if out.exists():
        shutil.rmtree(out)
    js = out / "probe.json"
    out.mkdir(parents=True)
    cmd = [sys.executable, str(BATCH_POSITION_SCRIPT),
           "--aa", str(BATCH_POSITION_AA), "--n", str(BATCH_POSITION_N),
           "--extra-aa", str(BATCH_POSITION_EXTRA_AA),
           "--out", str(out), "--json-out", str(js)]
    print(f"\n{'='*70}\n[batch-position] {BATCH_POSITION_N} identical "
          f"{BATCH_POSITION_AA} aa targets + one {BATCH_POSITION_EXTRA_AA} aa control, "
          f"one process\n{'='*70}", flush=True)
    log = RUN_DIR / "batch_position_gate.log"
    # Each target is a full structure + affinity fold, so this leg needs N+1 of them.
    timeout = FOLD_TIMEOUT_S * (BATCH_POSITION_N + 1)
    t0 = time.monotonic()
    with open(log, "wb") as fh:
        rc, timed_out = _run_fold(cmd, timeout, cwd=REPO_ROOT,
                                  stdout=fh, stderr=subprocess.STDOUT)
    row["seconds"] = time.monotonic() - t0
    if timed_out:
        row["error"] = f"repro timed out after {timeout}s (see {log})"
        return row
    if not js.exists():
        row["error"] = f"repro wrote no JSON (rc={rc}); see {log}"
        return row
    row["rows"] = json.loads(js.read_text())
    fails = batch_position_failures(row["rows"], BATCH_POSITION_N)
    if rc and not fails:
        fails.append(f"repro exited {rc}; see {log}")
    row["gate"] = not fails
    row["error"] = "; ".join(fails) or None
    if not keep:
        shutil.rmtree(out, ignore_errors=True)
    return row


def main() -> int:
    # Scorers, folds and predict CLIs we spawn arm their parent-death guard off this,
    # so none of them can outlive this driver still holding a card. Inherited through
    # every spawn path in this file (see tt_bio/device_lease.py:arm_orphan_guard).
    os.environ["TT_BIO_PARENT_PID"] = str(os.getpid())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model",
                    choices=list(MODELS) + list(DEFAULT_ARMS) + ["size-ladder"]
                    + ESMC_DEFAULT + ESMC_OPT_IN,
                    action="append",
                    help="Gate only this model (repeatable). Default: every model in "
                         "MODELS + every arm in DEFAULT_ARMS + size-ladder + ESMC "
                         "300m/600m embed parity — the whole default set (currently the "
                         "five fold models, boltzgen, rfd3, opendde-abag, capacity, "
                         "l1-budget, batch-position, nesso1, pxdesign, rf3-1024aa), so a "
                         "newly added model or arm is covered without touching this "
                         "string. esmc-6b is opt-in (slow ~13 GB load).")
    ap.add_argument("--list-arms", action="store_true",
                    help="Print the default arm set, one per line, and exit. For a "
                         "per-arm launcher: `for m in $(release_gate.py --list-arms)`, "
                         "so the launcher cannot name an arm the gate does not have.")
    ap.add_argument("--keep", action="store_true", help="Keep run output dirs for inspection.")
    ap.add_argument("--size-ladder-record-lever", default=None, metavar="FLAG[,FLAG...]",
                    help="Add new census levers to the existing size-ladder baseline "
                         "instead of re-recording it: one fold per (model, rung), and the "
                         "splice is refused unless every other lever still matches. For a "
                         "counter-only lever, which changes no behaviour and does not "
                         "justify discarding a good timing baseline.")
    ap.add_argument("--size-ladder-fill-reasons", action="store_true",
                    help="Carry exemption reasons into the recorded size-ladder baseline "
                         "in place, and name every dark lever it refused to carry to. No "
                         "device and no folds. For the TODOs a newly added rung leaves on "
                         "every cell that was already recorded.")
    ap.add_argument("--size-ladder-record", action="store_true",
                    help="Re-record the size-ladder baseline for THIS card type instead "
                         "of checking against it. Explicit human action after an "
                         "intentional size-affecting change; runs all rungs and "
                         "measures the runtime noise floor. Never automatic.")
    ap.add_argument("--size-ladder-against", type=Path, default=None, metavar="TREE",
                    help="A/B in one session: time each model's exponent rungs against TREE (a "
                         "checkout of the last release) on this card, folds interleaved, "
                         "instead of against the recorded runtimes. Check runs only.")
    ap.add_argument("--size-ladder-baseline", default=str(SIZE_LADDER_BASELINE),
                    help="Baseline JSON path (default docs/size_ladder_baseline.json).")
    ap.add_argument("--size-ladder-models", default=None,
                    help="Comma-separated subset of SIZE_LADDER_MODELS for a debug or "
                         "demo run (default: all five).")
    ap.add_argument("--size-ladder-fragment", action="store_true",
                    help="Record to docs/size_ladder_baseline.d/<model>.json instead of "
                         "into the shared baseline json. Reading is always fragment-aware; "
                         "this only changes where a record pass WRITES. Use it whenever "
                         "several models are being recorded in parallel on separate "
                         "branches — one shared json edited by six branches is a merge "
                         "conflict by construction.")
    ap.add_argument("--size-ladder-rungs", default=None, metavar="N[,N...]",
                    help="Comma-separated subset of the rungs to measure (default "
                         f"{','.join(map(str, _size_ladder_every_rung()))}, narrowed per "
                         "model to the ones that model's ladder has). In record mode the "
                         "rungs this pass does not measure are carried forward from the "
                         "existing entry when it was recorded on the same commit, host and "
                         "core grid, and dropped with a printed reason when it was not — a "
                         "1024-rung ladder is hours of device time per model and has to be "
                         "resumable a rung at a time, not just a model at a time.")
    ap.add_argument("--size-ladder-part", action="store_true",
                    help="Check only the --size-ladder-rungs subset, as one part of a ladder "
                         "whose other parts run as separate legs (gate_fanout.py's rung groups, "
                         "which together cover every rung). Alone it is not a size-ladder check.")
    ap.add_argument("--fast", action="store_true",
                    help="Fold with --fast so the gate exercises the block-fp8 trunk path "
                         "(bf8 weights + bf8 matmul output). Defaults off (full precision).")
    ap.add_argument("--diffusion_trace", action="store_true",
                    help="Fold boltz2 with per-step DiT ttnn trace replay on (lossless). "
                         "boltz2 only; other fold models ignore it. Defaults off.")
    ap.add_argument("--host-threads", type=int, default=None, metavar="N",
                    help="Cap each size-ladder fold's host thread pools to N threads, the way "
                         "`serve` shares a box between workers. Default: every core. Recorded "
                         "beside every entry, and a record pass will not carry rungs timed at "
                         "another cap.")
    ap.add_argument("--load-ceiling", type=float, default=gate_guard.DEFAULT_LOAD_CEILING,
                    help="Refuse to start when the 1-min loadavg is above this multiple of "
                         f"nproc (default {gate_guard.DEFAULT_LOAD_CEILING}; 0 disables). Every "
                         "leg here folds in a subprocess, so a gate started on an already-"
                         "loaded box both measures noise and helps overcommit the host.")
    ap.add_argument("--resume", action="store_true",
                    help="Skip every arm whose PASS this host already recorded for THIS "
                         "tree, and compose it into the final verdict instead of re-folding "
                         "it. The key is commit + clean tree + host + card type + --fast + "
                         "--diffusion_trace + the installed tt_bio, so a resume cannot span "
                         "two trees. For a run that was killed rather than one that failed: "
                         "a FAILED arm is always re-run.")
    ap.add_argument("--journal", default=str(GATE_JOURNAL),
                    help=f"Where arm verdicts are recorded as they happen (default "
                         f"{GATE_JOURNAL.relative_to(REPO_ROOT)}). Set to '' to disable.")
    ap.add_argument("--pxdesign-child", action="store_true",
                    help=argparse.SUPPRESS)  # internal: run_pxdesign's device half
    ap.add_argument("--pxdesign-out", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--pxdesign-json", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()
    RUN_DIR.mkdir(parents=True, exist_ok=True)

    if args.pxdesign_child:
        return _pxdesign_child(Path(args.pxdesign_out), Path(args.pxdesign_json))

    if args.list_arms:
        # Before the preflight, the card grant and the mesh-descriptor probe: this answers a
        # question about the argument list and must cost nothing and open nothing.
        print("\n".join(default_arms()))
        return 0

    global FAST, DIFFUSION_TRACE, HOST_THREADS, SIZE_LADDER_AGAINST
    FAST = args.fast
    HOST_THREADS = args.host_threads
    SIZE_LADDER_AGAINST = args.size_ladder_against.resolve() if args.size_ladder_against else None
    DIFFUSION_TRACE = args.diffusion_trace

    # This gate is single-card by construction: every leg folds one yaml, which selects one
    # device, and the boltzgen leg passes --devices <first granted card>. So there is nothing
    # here to skip for a narrow grant; what it does need is the load guard, and the grant
    # printed so a run's card is in its own log rather than inferred from the launch line.
    dep_problems = gate_guard.declared_dependency_problems(REPO_ROOT / "pyproject.toml")
    if dep_problems:
        print("PREFLIGHT - refusing to run the gate on this interpreter:")
        for problem in dep_problems:
            print(f"  - {problem}")
        return 1
    overloaded = gate_guard.load_ceiling_problem(args.load_ceiling)
    if overloaded:
        print(f"PREFLIGHT - refusing to run the gate. {overloaded}")
        return 1
    print(f"[release-gate] granted {gate_guard.grant_label(gate_guard.card_grant())}", flush=True)

    # A lone P300 Blackhole chip is a custom topology: ttnn refuses to open
    # it without a 1x1 mesh-graph descriptor. The predict/embed CLIs set this
    # per worker / in-process, but the gen subprocess and this process's
    # in-process ESMC embed leg (esmc.embed_sequences, bypassing the embed
    # CLI) do not -- set it once here so every leg inherits it. Mirrors
    # scripts/perf_regression.py and tt_bio/main.py's embed command.
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    models = args.model or default_arms()

    global _JOURNAL_PATH, _JOURNAL_KEY, _ARM_MEMBERS
    _JOURNAL_PATH = Path(args.journal) if args.journal else None
    _JOURNAL_KEY = _run_key(FAST, DIFFUSION_TRACE, HOST_THREADS) if _JOURNAL_PATH else {}
    resumed = {}
    if args.resume:
        if args.size_ladder_record:
            print("PREFLIGHT - refusing: --resume composes a CHECK verdict and "
                  "--size-ladder-record writes a baseline. They are different runs.")
            return 1
        if _JOURNAL_PATH is None:
            print("PREFLIGHT - refusing: --resume needs a journal, and --journal is empty.")
            return 1
        if _JOURNAL_KEY["dirty"]:
            print("PREFLIGHT - refusing to resume: the worktree is dirty, so two runs at "
                  f"commit {_JOURNAL_KEY['commit']} need not have scored the same code.")
            return 1
        resumed, models = _resume_plan(_JOURNAL_PATH, _JOURNAL_KEY, models)
        if resumed:
            print(f"[release-gate] resuming: {len(resumed)} arm(s) already PASS at "
                  f"{_JOURNAL_KEY['commit']} on {_JOURNAL_KEY['host']} "
                  f"({_JOURNAL_KEY['card_type']}) — {', '.join(sorted(resumed))}", flush=True)
        else:
            print("[release-gate] --resume: nothing recorded for this key, running every arm",
                  flush=True)
        if not models:
            print("[release-gate] every requested arm was already PASS; nothing left to fold",
                  flush=True)

    fold_models = [m for m in models if m in MODELS]
    want_boltzgen = "boltzgen" in models
    want_opendde_abag = "opendde-abag" in models
    want_rfd3 = "rfd3" in models
    want_pxdesign = "pxdesign" in models
    want_capacity = "capacity" in models
    want_l1_budget = "l1-budget" in models
    want_batch_position = "batch-position" in models
    want_nesso1 = "nesso1" in models
    want_rf3_1024aa = "rf3-1024aa" in models
    want_rf3_warm = "rf3-warm" in models
    want_rfd3_fusion = "rfd3-fusion" in models
    want_opendde_v2_dsdna = "opendde-v2-dsdna" in models
    want_size_ladder = "size-ladder" in models
    # What this run's size-ladder leg will actually score, so its journal record describes it.
    _sl_models = (args.size_ladder_models.split(",") if args.size_ladder_models else None)
    esmc_models = [m for m in models if m in ESMC_DEFAULT + ESMC_OPT_IN]
    _ARM_MEMBERS = {a: _arm_members(a, models, _sl_models) for a in
                    ("fold-models", "esmc", "size-ladder")}
    _preflight_scored_package()
    _preflight_eval_scorers(models)
    _preflight_esmc_root(esmc_models)
    _preflight_msa_cache(models)

    rows = []
    if fold_models:
        if not DATA.exists():
            sys.exit(f"missing gate target {DATA}")
        if not GROUND_TRUTH.exists():
            sys.exit(f"missing ground truth {GROUND_TRUTH}")
        harness = _load_structure_harness()
        rows = [run_model(m, harness, args.keep) for m in fold_models]

    all_pass = True
    if rows:
        print(f"\n{'#'*78}\nRELEASE GATE — {DATA.name} ({NAME}), "
              f"{_steps_label(fold_models)} steps / {DIFFUSION_SAMPLES} samples, "
              f"seed {SEED}\n{'#'*78}")
        print(f"{'model':<15}{'RMSD (A)':>10}{'TM':>8}{'floor':>16}"
              f"{'in band':>9}{'gaps':>6}{'clash':>13}{'wall':>8}  result")
        for r in rows:
            th = MODELS[r["model"]]
            floor = f"<={th['max_rmsd']}/>={th['min_tm']}"
            rmsd = f"{r['rmsd']:.3f}" if r["rmsd"] is not None else "  -  "
            tm = f"{r['tm']:.3f}" if r["tm"] is not None else "  -  "
            g = r["geom"] or {}
            ib = f"{g['in_band']:.4f}" if g.get("in_band") is not None else "  -  "
            gaps = str(g["breaks"]) if g.get("breaks") is not None else " - "
            cl = (f"{g['clashes']}({g['clash_frac']:.4f})" if g.get("heavy") else "  -  ")
            wall = f"{r['seconds']:.0f}s" if r["seconds"] is not None else "-"
            verdict = _verdict(r)
            all_pass &= r["gate"]
            print(f"{r['model']:<15}{rmsd:>10}{tm:>8}{floor:>16}{ib:>9}{gaps:>6}"
                  f"{cl:>13}{wall:>8}  {verdict}")
        print(f"{'#'*78}")
        print(f"geometry floors, check_structure.py's own bands: in band >= "
              f"{_geom_const('CA_CA_FAIL_FRAC')} (protein) / {_geom_const('PP_FAIL_FRAC')} "
              f"(nucleic), zero backbone gaps beyond {_geom_const('CA_CA_BREAK')} / "
              f"{_geom_const('PP_BREAK')} A, clashes <= max("
              f"{_geom_const('CLASH_MAX_ABS')}, {PREDICT_MAX_CLASH_FRAC} x heavy atoms)")
        _headline("fold-models", _gate_line(
            rows,
            "GATE PASS — all models cleared parse + ground-truth floor + geometry",
            "GATE FAIL — a model missed parse, the ground-truth floor or geometry (see above)",
            "every fold leg"))

    if want_rf3_1024aa:
        rr = run_rf3_1024aa(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {RF3_1024AA_FIXTURE} (rf3, 997 aa), "
              f"{_sampling_steps('rf3')} steps / 1 sample, seed {RF3_1024AA_SEED}"
              f"\n{'#'*78}")
        print(f"{'model':<15}{'vs xtal (A)':>13}{'n CA':>6}{'ref':>8}{'X':>8}"
              f"{'floor':>10}{'wall':>9}  result")
        xt = f"{rr['xtal_a']:.3f}" if rr["xtal_a"] is not None else "  -  "
        nca = str(rr["n_ca"]) if rr["n_ca"] is not None else "-"
        rx = f"{rr['ref_xtal_a']:.3f}" if rr["ref_xtal_a"] is not None else "  -  "
        xa = f"{rr['x_a']:.3f}" if rr["x_a"] is not None else "  -  "
        wall = f"{rr['seconds']:.0f}s" if rr["seconds"] is not None else "-"
        verdict = _verdict(rr)
        all_pass &= rr["gate"]
        print(f"{rr['model']:<15}{xt:>13}{nca:>6}{rx:>8}{xa:>8}"
              f"{f'<={RF3_1024AA_MAX_XTAL_A}':>10}{wall:>9}  {verdict}")
        print(f"ref = the reference's own distance to the crystal, X = device vs reference: "
              f"both evidence, not gated (measured {RF3_1024AA_XTAL_MEASURED} A)")
        print(f"{'#'*78}")
        _headline("rf3-1024aa", _gate_line(
            rr,
            "GATE PASS — rf3 at 997 aa cleared the crystal floor",
            "GATE FAIL — rf3 at 997 aa missed the crystal floor (see above)",
            "rf3 at 997 aa"))

    if want_rf3_warm:
        wr = run_rf3_warm(args.keep)
        wall = f"{wr['seconds']:.0f}s" if wr["seconds"] is not None else "-"
        print(f"\n{'#'*78}\nRELEASE GATE — rf3 warm worker, sizes {RF3_WARM_SIZES}\n{'#'*78}")
        print(f"{wr['model']:<15}{wall:>9}  {_verdict(wr)}\n{'#'*78}")
        all_pass &= wr["gate"]
        _headline("rf3-warm", _gate_line(
            wr,
            "GATE PASS — rf3 folded a mixed-size queue on one warm worker",
            "GATE FAIL — rf3 failed a fold on a warm worker (see above)",
            "rf3 on a warm worker"))

    if want_opendde_v2_dsdna:
        orow = run_opendde_v2_dsdna(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {OPENDDE_V2_DSDNA_NAME} (opendde-v2, 592 tokens: "
              f"2 x 285 aa + an 11 bp DNA duplex)\n{'#'*78}")
        rmsd = f"{orow['rmsd']:.3f}" if orow["rmsd"] is not None else "  -  "
        tm = f"{orow['tm']:.3f}" if orow["tm"] is not None else "  -  "
        wall = f"{orow['seconds']:.0f}s" if orow["seconds"] is not None else "-"
        floor = f"<={OPENDDE_V2_DSDNA_FLOOR['max_rmsd']}/>={OPENDDE_V2_DSDNA_FLOOR['min_tm']}"
        print(f"{orow['model']:<18}{rmsd:>10}{tm:>8}{floor:>16}{wall:>9}  {_verdict(orow)}")
        print(f"{'#'*78}")
        all_pass &= orow["gate"]
        _headline("opendde-v2-dsdna", _gate_line(
            orow,
            "GATE PASS — opendde-v2 cleared the crystal floor on protein + dsDNA at 592 tokens",
            "GATE FAIL — opendde-v2 missed the floor, the geometry or the allocation at 592 "
            "tokens on protein + dsDNA (see above)",
            "opendde-v2 on protein + dsDNA"))

    if want_rfd3_fusion:
        fr = run_rfd3_fusion(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — rfd3 fusion levers, "
              f"{RFD3_FUSION_TIMESTEPS} steps on {RFD3_FUSION_R4_SPEC.name} (must serve) and "
              f"{RFD3_FUSION_SMALL_SPEC.name} (must decline)\n{'#'*78}")
        for label, leg in fr["legs"].items():
            for flag, c in leg.items():
                print(f"{label:<5}{flag:<26}resolved {str(c['resolved']):<6}"
                      f"served {str(c['served']):>6}  declined {str(c['declined']):>6}")
        wall = f"{fr['seconds']:.0f}s" if fr["seconds"] is not None else "-"
        for f in fr["findings"]:
            print(f"  FINDING {f}")
        all_pass &= fr["gate"]
        print(f"{'#'*78}")
        _headline("rfd3-fusion",
                  f"GATE PASS — both fusion levers serve their expected rate at R4 and decline "
                  f"every call at 40 tokens ({wall})" if fr["gate"]
                  else f"GATE FAIL — rfd3 fusion census "
                       f"{fr['error'] or 'disagrees with the expected serve rate (see above)'}")

    if want_boltzgen:
        bg = _load_designability_harness()
        br = _arm(run_boltzgen, bg, args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {BOLTZGEN_SPEC.name} (boltzgen), "
              f"{BOLTZGEN_NUM_DESIGNS} designs, {BOLTZGEN_PROTOCOL}\n{'#'*78}")
        print(f"{'model':<15}{'scRMSD (A)':>12}{'pass rate':>12}{'floor':>18}{'wall':>9}  result")
        floor = f"<={BOLTZGEN_SC_THRESHOLD}A>={BOLTZGEN_MIN_PASS_RATE*100:.0f}%"
        scrmsd = f"{br['scrmsd_median']:.3f}" if br["scrmsd_median"] is not None else "  -  "
        pr = f"{br['pass_rate']*100:.0f}%" if br["pass_rate"] is not None else "  -  "
        wall = f"{br['seconds']:.0f}s" if br["seconds"] is not None else "-"
        verdict = _verdict(br)
        all_pass &= br["gate"]
        print(f"{br['model']:<15}{scrmsd:>12}{pr:>12}{floor:>18}{wall:>9}  {verdict}")
        print(f"{'#'*78}")
        _headline("boltzgen", _gate_line(
            br,
            "GATE PASS — boltzgen designs cleared parse + designability floor",
            "GATE FAIL — boltzgen missed parse or the designability floor (see above)",
            "boltzgen"))

    if want_rfd3:
        if not RFD3_SPEC.exists():
            sys.exit(f"missing rfd3 gate spec {RFD3_SPEC}")
        rr = run_rfd3(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {RFD3_SPEC.name} (rfd3), "
              f"{RFD3_NUM_DESIGNS} designs, {RFD3_TIMESTEPS} steps, seed {RFD3_SEED}"
              f"\n{'#'*78}")
        print(f"{'model':<15}{'designs':>8}{'clean':>7}{'in band':>9}{'breaks':>7}"
              f"{'clash':>12}{'AA':>5}{'UNK':>5}{'det':>5}{'wall':>9}  result")
        ib = f"{rr['in_band']:.4f}" if rr["in_band"] is not None else "  -  "
        cf = (f"{rr['clashes']}({rr['clash_frac']:.4f})"
              if rr["clashes"] is not None else "  -  ")
        br = str(rr["breaks"]) if rr["breaks"] is not None else "-"
        aa = str(rr["distinct_aa"]) if rr["distinct_aa"] is not None else "-"
        unk = str(rr["unk"]) if rr["unk"] is not None else "-"
        det = ("ok" if rr["determinism"] else "NO") if rr["determinism"] is not None else "-"
        wall = f"{rr['seconds']:.0f}s" if rr["seconds"] is not None else "-"
        verdict = _verdict(rr)
        all_pass &= rr["gate"]
        cr = f"{rr['clean_rate']:.2f}" if rr["clean_rate"] is not None else "  -  "
        print(f"{rr['model']:<15}{rr['n_designs']:>8}{cr:>7}{ib:>9}{br:>7}{cf:>12}{aa:>5}"
              f"{unk:>5}{det:>5}{wall:>9}  {verdict}")
        print(f"floor{'':<10}{RFD3_NUM_DESIGNS:>8}{RFD3_MIN_CLEAN_RATE:>7.2f}"
              f"{RFD3_MIN_INBAND:>9.4f}{RFD3_MAX_BREAKS:>7}{RFD3_MAX_CLASHES:>12}"
              f"{RFD3_MIN_DISTINCT_AA:>5}{RFD3_MAX_UNK:>5}{'ok':>5}")
        print(f"{'#'*78}")
        _headline("rfd3", _gate_line(
            rr,
            "GATE PASS — rfd3 designs cleared parse, designed-region geometry, "
            "sequence and determinism",
            "GATE FAIL — rfd3 missed parse, geometry, sequence or determinism (see above)",
            "rfd3 designs"))

    if want_pxdesign:
        pr = run_pxdesign(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {PXDESIGN_SPEC.name} (pxdesign), "
              f"{PXDESIGN_NUM_DESIGNS} design, {PXDESIGN_N_STEP} steps\n{'#'*78}")
        print(f"{'model':<15}{'fit RMSD':>12}{'binder res':>12}{'floor':>18}{'wall':>9}  result")
        floor = f"<={PXDESIGN_MAX_FIT_RMSD}A"
        fit = f"{pr['fit_rmsd']:.3f}" if pr["fit_rmsd"] is not None else "  -  "
        res = str(pr["binder_residues"]) if pr["binder_residues"] is not None else "  -  "
        wall = f"{pr['seconds']:.0f}s" if pr["seconds"] is not None else "-"
        verdict = _verdict(pr)
        all_pass &= pr["gate"]
        print(f"{pr['model']:<15}{fit:>12}{res:>12}{floor:>18}{wall:>9}  {verdict}")
        if pr["sha16"]:
            same = "  MATCH" if pr["sha16"] == PXDESIGN_STRUCTURE_SHA16 else "  DIFFERS"
            print(f"coordinate digest {pr['sha16']}{same}  (evidence, not gated — a digest is "
                  f"card- and arch-specific)")
        print(f"{'#'*78}")
        _headline("pxdesign", _gate_line(
            pr,
            "GATE PASS — pxdesign designs cleared parse + the conditioning floor",
            "GATE FAIL — pxdesign missed parse or the conditioning floor (see above)",
            "pxdesign"))

    if want_opendde_abag:
        if not OPENDDE_ABAG_DATA.exists():
            sys.exit(f"missing opendde-abag gate target {OPENDDE_ABAG_DATA}")
        if not OPENDDE_ABAG_NATIVE.exists():
            sys.exit(f"missing opendde-abag ground truth {OPENDDE_ABAG_NATIVE}")
        ar = run_opendde_abag(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {OPENDDE_ABAG_DATA.name} (opendde-abag), "
              f"{SAMPLING_STEPS} steps / {DIFFUSION_SAMPLES} samples, seed {SEED}\n{'#'*78}")
        print(f"{'model':<15}{'global DockQ':>14}{'mean fnat':>11}{'floor':>10}{'wall':>9}  result")
        floor = f">={OPENDDE_ABAG_MIN_DOCKQ}"
        dq = f"{ar['dockq']:.3f}" if ar["dockq"] is not None else "  -  "
        fn = f"{ar['fnat']:.3f}" if ar["fnat"] is not None else "  -  "
        wall = f"{ar['seconds']:.0f}s" if ar["seconds"] is not None else "-"
        verdict = _verdict(ar)
        all_pass &= ar["gate"]
        print(f"{ar['model']:<15}{dq:>14}{fn:>11}{floor:>10}{wall:>9}  {verdict}")
        print(f"{'#'*78}")
        _headline("opendde-abag", _gate_line(
            ar,
            "GATE PASS — opendde-abag cleared parse + DockQ floor",
            "GATE FAIL — opendde-abag missed parse or the DockQ floor (see above)",
            "opendde-abag"))

    if want_nesso1:
        nr = run_nesso1(args.keep)
        print(f"\n{'#'*78}\nRELEASE GATE — {NESSO1_FIXTURE.name} (nesso1), "
              f"{NESSO1_TRUNK} trunk / {NESSO1_AFFINITY} affinity, "
              f"{NESSO1_REPEATS} device repeats\n{'#'*78}")
        print(f"{'model':<15}{'worst vs ref':>14}{'dev spread':>12}{'floor':>18}"
              f"{'wall':>9}  result")
        fl = nr.get("floors") or {}
        floor = (f"<={fl.get('max_x_over_r', '?')}xR/<={fl.get('max_device_spread', '?'):g}"
                 if fl else "-")
        xr = f"{nr['x_over_r']:.3f}xR" if nr["x_over_r"] is not None else "  -  "
        sp = f"{nr['spread']:.3g}" if nr["spread"] is not None else "  -  "
        wall = f"{nr['seconds']:.0f}s" if nr["seconds"] is not None else "-"
        verdict = _verdict(nr)
        all_pass &= nr["gate"]
        print(f"{nr['model']:<15}{xr:>14}{sp:>12}{floor:>18}{wall:>9}  {verdict}")
        print(f"{'#'*78}")
        _headline("nesso1", _gate_line(
            nr,
            "GATE PASS — nesso1 scalars cleared the reference floor and the device is "
            "deterministic",
            "GATE FAIL — nesso1 missed the reference floor or drifted run to run (see above)",
            "nesso1"))

    if want_capacity:
        for leg in CAPACITY_LEGS:
            if not (REPO_ROOT / leg[0]).exists():
                sys.exit(f"missing capacity gate target {leg[0]}")
        rows = [run_capacity(args.keep, leg) for leg in CAPACITY_LEGS]
        print(f"\n{'#'*78}\nRELEASE GATE — capacity "
              f"({', '.join(f'{REPO_ROOT.joinpath(l[0]).stem} on {l[1]}' for l in CAPACITY_LEGS)}, "
              f"{CAPACITY_STEPS} steps)\n{'#'*78}")
        print(f"{'leg':<22}{'peak DRAM':>11}{'CIFs':>7}{'PAEs':>7}{'budget':>11}{'wall':>9}  result")
        for leg, cr in zip(CAPACITY_LEGS, rows):
            pk = f"{cr['peak_gib']:.2f} GiB" if cr["peak_gib"] is not None else "  -  "
            cf = str(cr["cifs"]) if cr["cifs"] is not None else "-"
            pa = str(cr["paes"]) if cr["paes"] is not None else "-"
            wall = f"{cr['seconds']:.0f}s" if cr["seconds"] is not None else "-"
            verdict = _verdict(cr)
            all_pass &= cr["gate"]
            print(f"{cr['model']:<22}{pk:>11}{cf:>7}{pa:>7}{f'<={leg[5]:.1f} GiB':>11}"
                  f"{wall:>9}  {verdict}")
        print(f"{'#'*78}")
        _headline("capacity", _gate_line(
            rows,
            "GATE PASS — largest-input folds fit the DRAM budget and wrote every sample",
            "GATE FAIL — capacity regression at the largest supported input (see above)",
            "capacity"))

    if want_size_ladder and args.size_ladder_fill_reasons:
        sl = run_size_ladder_fill_reasons(Path(args.size_ladder_baseline),
                                          args.size_ladder_models.split(",")
                                          if args.size_ladder_models else None)
        rows.append(sl)
        all_pass &= sl["gate"]
        print(f"\n{'#'*78}\nRELEASE GATE — size-ladder fill-reasons\n{'#'*78}")
        for l in sl["legs"]:
            print(f"{l['model']:<24}{'PASS' if l['gate'] else 'FAIL':<6}"
                  f"{l['filled']} carried, {l['left']} left")
        for f in sl["left"]:
            print(f"    FAIL {f}")
        print(f"{'#'*78}")
        print("REASONS CARRIED — re-run the arm without --size-ladder-fill-reasons"
              if sl["gate"] else
              "REASONS LEFT — each one above is a lever that went dark at this size or "
              "declines on a new clause, so it is a human's judgement to write")
    elif want_size_ladder and args.size_ladder_record_lever:
        sl = run_size_ladder_add_lever(args.size_ladder_record_lever, args.keep,
                                       Path(args.size_ladder_baseline),
                                       args.size_ladder_models.split(",")
                                       if args.size_ladder_models else None)
        rows.append(sl)
        all_pass &= sl["gate"]
        # Printed, and folded into all_pass. Without this the mode appended its row and
        # returned silently: a model whose splice was REFUSED looked identical to one that
        # was never asked for, which is the failure mode this whole arm exists to not have.
        print(f"\n{'#'*78}\nRELEASE GATE — size-ladder add-lever "
              f"{args.size_ladder_record_lever} (card {sl.get('card', '?')})\n{'#'*78}")
        for l in sl["legs"]:
            added = l.get("added") or {}
            what = ("added at " + ",".join(sorted(added, key=int)) + " aa" if added
                    else f"REFUSED ({l['error']})" if l.get("error") else "REFUSED")
            print(f"{l['model']:<15}{'PASS' if l['gate'] else 'FAIL':<6}{what}")
            for f in (l.get("findings") or []):
                print(f"    FAIL {f}")
        if not sl["legs"] and sl.get("error"):
            print(f"    FAIL {sl['error']}")
        print(f"{'#'*78}")
        print("LEVERS ADDED — fill every TODO exemption reason in "
              f"{args.size_ladder_baseline}, then run the arm without "
              f"--size-ladder-record-lever" if sl["gate"] else
              "ADD-LEVER REFUSED — something other than the named levers moved, so a full "
              "--size-ladder-record is the honest fix (see above)")
    elif want_size_ladder:
        sl = run_size_ladder(args.keep, args.size_ladder_record,
                             Path(args.size_ladder_baseline),
                             args.size_ladder_models.split(",")
                             if args.size_ladder_models else None,
                             rungs=_size_ladder_arg_rungs(args.size_ladder_rungs),
                             fragment=args.size_ladder_fragment, part=args.size_ladder_part)
        all_pass &= sl["gate"]
        rungs = sl.get("rungs") or list(_size_ladder_every_rung())
        design = [l["model"] for l in sl["legs"] if l["model"] in SIZE_LADDER_DESIGN]
        # The fold config belongs on the line only when a fold happened. A design-only run
        # (--size-ladder-models boltzgen) has no single-sequence predict and no sampling
        # steps, and printing them made the header describe a run that did not happen.
        cfg = ("" if design and len(design) == len(sl["legs"]) else
               f"{SIZE_LADDER_STEPS} steps / 1 sample, seed {SEED}, single-sequence, ")
        print(f"\n{'#'*78}\nRELEASE GATE — size-ladder (rungs "
              f"{','.join(map(str, rungs))}, {cfg}card {sl.get('card', '?')})"
              + ("  [RECORD]" if args.size_ladder_record else "") + f"\n{'#'*78}")
        # Exponent columns are the intervals the arm actually gates, i.e. consecutive
        # pairs of the model's own gated rungs -- NOT of every rung. Pairing consecutive
        # rungs printed a k512->640 / k640->768 that is never computed and left k512->768,
        # the one interval with a real tolerance, without a column at all. The union over
        # the run's models, because a design model gates its own axis and a mixed run has
        # no single set; a model with no column for an interval prints "-", the same way
        # the rung cells already handle a ladder another model does not have.
        intervals = []
        for m in [l["model"] for l in sl["legs"]]:
            e = [n for n in rungs if n in _size_ladder_exp_rungs(m)]
            intervals += [iv for iv in zip(e, e[1:]) if iv not in intervals]
        intervals.sort()
        # No "aa" suffix once a design model is in the run: boltzgen's rungs are ATOMS, and
        # a unit the column cannot vouch for is worse than none. The axis lines below name
        # each design model's own.
        unit = "" if design else "aa"
        hdr = f"{'model':<15}" + "".join(f"{str(n) + unit:>9}" for n in rungs)
        hdr += "".join(f"{f'k{a}->{b}':>11}" for a, b in intervals)
        hdr += f"{'wall':>9}  result"
        print(hdr)
        for l in sl["legs"]:
            rt = l.get("runtime_s") or {}
            ex = l.get("exponents") or {}
            cells = "".join(f"{(f'{rt[str(n)]:.1f}s' if rt.get(str(n)) is not None else '-'):>9}"
                            for n in rungs)
            for a, b in intervals:
                k = ex.get(f"{a}->{b}")
                cells += f"{(f'{k:.2f}' if k is not None else '-'):>11}"
            wall = f"{sl['seconds']:.0f}s" if sl.get("seconds") is not None else "-"
            verdict = ("PASS" if l["gate"] else f"FAIL ({l['error']})" if l["error"]
                       else "FAIL")
            print(f"{l['model']:<15}{cells}{wall:>9}  {verdict}")
            for f in (l.get("findings") or []):
                print(f"    FAIL {f}")
            for iv, why in (l.get("exponents_void") or {}).items():
                print(f"    VOID k{iv}: {why}, not scored")
        for m in dict.fromkeys(design):
            print(f"{m:<15}axis: {SIZE_LADDER_DESIGN[m]['axis']}, design run with "
                  f"{' '.join(SIZE_LADDER_DESIGN[m]['steps'])}")
        if not sl["legs"] and sl.get("error"):
            print(f"    FAIL {sl['error']}")
        print(f"{'#'*78}")
        if args.size_ladder_record:
            print("BASELINE RECORDED — fill every TODO exemption reason in "
                  f"{args.size_ladder_baseline}, then re-run without --size-ladder-record"
                  if sl["gate"] else
                  "BASELINE RECORD FAILED — a model did not fold (see above)")
        else:
            _headline("size-ladder",
                      ("GATE PASS — lever census matches the recorded baseline at every "
                       "rung; exponent intervals marked VOID above ran on an overloaded host "
                       "and were not scored"
                       if any(l.get("exponents_void") for l in sl["legs"]) else
                       "GATE PASS — lever census and scaling exponents match the recorded "
                       "baseline at every rung") if sl["gate"] else
                      "GATE FAIL — size-ladder drift vs the recorded baseline (see above); "
                      "if this change is intentional, re-record with --size-ladder-record")

    if want_l1_budget:
        for data in (L1_BUDGET_DATA, L1_BUDGET_WIDE_DATA):
            if not data.exists():
                sys.exit(f"missing l1-budget gate target {data}")
        ar = run_l1_budget_static()
        frows = run_l1_budget_fold(args.keep)
        for target in {r["target"] for r in frows}:
            group = [r for r in frows if r["target"] == target]
            md5s = {r["md5"] for r in group if r["md5"]}
            if len(md5s) > 1:
                for r in group:
                    r["gate"] = False
                    r["error"] = r["error"] or (
                        f"grid/width ladder is NOT numerics-neutral on {target}: {sorted(md5s)}")
        print(f"\n{'#'*78}\nRELEASE GATE — L1 budgets vs part "
              f"({L1_BUDGET_DATA.name} on {L1_BUDGET_MODEL}, "
              f"{len(L1_BUDGET_PARTS)} part classes)\n{'#'*78}")
        print(f"{'leg':<22}{'clashes':>9}{'CIF md5':>36}{'wall':>9}  result")
        arv = "PASS" if ar["gate"] else "FAIL"
        checks = f"{ar['checks']} checks / {ar['parts']} parts"
        print(f"{'l1-budget:arith':<22}{'-':>9}{checks:>36}{ar['seconds']:>8.0f}s  {arv}")
        for f in ar["fails"][:8]:
            print(f"    {f}")
        if ar["error"]:
            print(f"    {ar['error']}")
        for r in frows:
            cl = str(r["clashes"]) if r["clashes"] is not None else "-"
            md5 = r["md5"] or "  -  "
            wall = f"{r['seconds']:.0f}s" if r["seconds"] is not None else "-"
            verdict = _verdict(r)
            print(f"{r['model']:<22}{cl:>9}{md5:>36}{wall:>9}  {verdict}")
        l1_pass = ar["gate"] and all(r["gate"] for r in frows)
        all_pass &= l1_pass
        print(f"{'#'*78}")
        _headline("l1-budget",
                  "GATE PASS — every part class can narrow out of a clash, and the ladder is "
                  "numerics-neutral" if l1_pass else
                  "GATE FAIL — a part class cannot escape an L1/CB clash, or the ladder changed "
                  "the numbers (see above)")

    if want_batch_position:
        bp = run_batch_position(args.keep)
        all_pass &= bp["gate"]
        print(f"\n{'#'*78}\nRELEASE GATE — batch position "
              f"({BATCH_POSITION_N} identical {BATCH_POSITION_AA} aa CDK2 + SMILES-ligand "
              f"targets, then one {BATCH_POSITION_EXTRA_AA} aa control, one process)"
              f"\n{'#'*78}")
        print(f"{'pos':<5}{'target':<12}{'coords':>18}{'affinity':>11}"
              f"{'p(bind)':>10}{'wall':>9}")
        for r in bp["rows"]:
            wall = f"{r['wall_s']:.0f}s" if r.get("wall_s") is not None else "-"
            print(f"{r.get('pos', '-'):<5}{r.get('target', '-'):<12}"
                  f"{str(r.get('coords', '-')):>18}"
                  f"{str(r.get('affinity_pred_value', '-')):>11}"
                  f"{str(r.get('affinity_probability_binary', '-')):>10}{wall:>9}")
        if bp["error"]:
            print(f"    FAIL {bp['error']}")
        print(f"{'#'*78}")
        _headline("batch-position",
                  "GATE PASS — identical targets are identical whatever their batch position, "
                  "and the control target still differs" if bp["gate"] else
                  "GATE FAIL — a result depends on a target's position in the batch (see above)")

    if esmc_models:
        # ESM_ROOT was settled by _preflight_esmc_root before any fold ran. Nothing is
        # re-checked here on purpose: a sys.exit at this point discards every arm's verdict
        # above it and the contention notice below it.
        parity = _load_esmc_parity_harness()
        erows = [_arm(run_esmc, m, parity) for m in esmc_models]
        print(f"\n{'#'*78}\nRELEASE GATE — ESMC embedding parity (fused-RoPE shipped path), "
              f"PCC floor {ESMC_MIN_PCC}\n{'#'*78}")
        print(f"{'model':<12}{'per-res PCC':>13}{'pooled':>9}{'logits':>9}{'argmax':>9}{'wall':>9}  result")
        for r in erows:
            pr = f"{r['per_res_pcc']:.5f}" if r["per_res_pcc"] is not None else "  -  "
            po = f"{r['pooled_pcc']:.5f}" if r["pooled_pcc"] is not None else "  -  "
            lo = f"{r['logits_pcc']:.5f}" if r["logits_pcc"] is not None else "  -  "
            am = f"{r['argmax']:.4f}" if r["argmax"] is not None else "  -  "
            wall = f"{r['seconds']:.0f}s" if r["seconds"] is not None else "-"
            verdict = _verdict(r)
            all_pass &= r["gate"]
            print(f"{r['model']:<12}{pr:>13}{po:>9}{lo:>9}{am:>9}{wall:>9}  {verdict}")
        print(f"{'#'*78}")
        _headline("esmc", _gate_line(
            erows,
            "GATE PASS — ESMC embed path cleared the per-residue PCC floor",
            "GATE FAIL — an ESMC model missed the per-residue PCC floor (see above)",
            "the ESMC embed path"))

    if resumed:
        # Where the composition is stated. A green that was assembled from two runs has to say
        # so, and say what it was keyed on, or the next reader has to reconstruct it from two
        # logs -- which is how this campaign twice accepted a verdict scored on a tree that no
        # longer existed.
        print(f"\n{'#'*78}\nRESUMED — {len(resumed)} arm(s) were not re-run. Their PASS was "
              f"recorded by an earlier run on an identical key.\n{'#'*78}")
        for arm, rec in sorted(resumed.items()):
            when = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime(rec["ts"]))
            print(f"{arm:<16}{rec['verdict']:<8}{when}  {rec['headline']}")
        print(f"{'#'*78}")
        print(f"key: commit {_JOURNAL_KEY['commit']} (clean), host {_JOURNAL_KEY['host']}, "
              f"card {_JOURNAL_KEY['card_type']}, fast={_JOURNAL_KEY['fast']}, "
              f"diffusion_trace={_JOURNAL_KEY['diffusion_trace']}")

    if _CONTENDED:
        # Say this last, where the reader is, and say it loudly: a contended leg's row above
        # reads exactly like a model that missed its floor. Two consecutive v0.7.0 gate passes
        # were misdiagnosed from those rows, one of them into a dedicated debugging worker.
        print(f"\n{'#'*78}\nNOT A VERDICT — {len(_CONTENDED)} leg(s) exited on the device-"
              f"contention code {CONTENDED_EXIT_CODE}: {', '.join(sorted(set(_CONTENDED)))}."
              f"\nA co-tenant held the card, so those legs waited out TT_BIO_LEASE_TIMEOUT and "
              f"measured\nnothing. Their rows above are not accuracy results. Grep this log for "
              f"DeviceInUseError\nfor the holder, then re-run the arm on an uncontended card."
              f"\n{'#'*78}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    sys.exit(main())
