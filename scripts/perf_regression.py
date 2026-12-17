#!/usr/bin/env python3
"""Per-model performance regression gate — the perf leg of RELEASING.md.

Measures WARM steady-state throughput for every shipped model on a fixed small
input, compares it to a committed per-model baseline (``docs/perf_baselines.json``),
and FAILS if a model regressed beyond a configurable noise margin. Designed to run
before every release so a perf regression can't ship silently.

What it measures, per model:

  * fold models (boltz2, esmfold2, esmfold2-fast, protenix-v2, openfold3, opendde) —
    structures/s on ``examples/trpcage.yaml`` (20 aa), single-sequence, 1 recycling
    cycle / 10 sampling steps / 1 sample. The model is loaded ONCE in-process
    (``tt_bio.worker._WorkerState``), one warmup fold absorbs the first-kernel
    compile, then N timed folds give a warm median. Model load + first-compile are
    EXCLUDED — this is a dispatch/throughput number, not a cold-start or production
    fold. It catches kernel/dispatch regressions, not accuracy (that is
    ``scripts/release_gate.py``'s job).
  * esmc-300m / esmc-600m embed — seq/s on a fixed batch of 8 ubiquitin-length
    sequences (batch_size 8). Same warmup-then-time protocol.
  * esmc-300m-single embed — seq/s on the same 8 sequences at batch_size 1,
    i.e. the single-sequence path whose forward is replayed via ttnn trace
    capture (tt_bio.esmc.ESMC auto-traces repeated B=1 shapes). The measurement
    child opens the device with a trace region so the traced path is the one
    measured. Gated separately so a trace-path regression can't hide behind
    the batch-8 number.
  * esmc-6b embed — seq/s on 8 ubiquitin-length sequences. The 6B backbone
    (sharded TransformerEngine, ~13 GB resident) runs one-sequence-at-a-time
    (embed_sequences ignores batch_size for the 6B -- no room to widen the batch),
    so batch_size is nominal (1) and the timed work is 8 sequential forwards.
    Same warmup-then-time protocol; a different runtime shape than 300m/600m,
    gated separately so a 6B dispatch/throughput regression can't ship silently.
  * boltzgen — designs/s on ``examples/binder.yaml`` (protein-anything, 4
    designs). Median wall-clock of SINGLE_SHOT_REPEAT back-to-back end-to-end
    ``tt-bio design --model boltzgen`` subprocess runs (design +
    inverse-fold + refold + analysis + filter); each rep's first-design
    first-kernel compile is included in its timed region, so this stays a
    conservative cold-inflated warm-throughput proxy. Reuses the SAME
    fixture/protocol the designability accuracy leg gates.
  * boltz2-affinity — affinities/s on ``examples/affinity_fkg.yaml``
    (FKBP12+SB3, L107, single-seq, ``--affinity_mw_correction``). Median
    wall-clock of SINGLE_SHOT_REPEAT back-to-back end-to-end ``tt-bio predict``
    subprocess runs in Boltz-2's binding-affinity mode
    (README "Binding Affinity Prediction"): fold the complex, then re-run the
    affinity model's own 64-block trunk + AtomDiffusion + affinity heads from
    ``boltz2_aff.ckpt``. Each rep's first-kernel compile is included in its
    timed region, so this stays a conservative cold-inflated warm-throughput
    proxy (same character as the boltzgen leg — the affinity path has no warm
    steady-state loop to repeat). Reuses the SAME fixture the affinity accuracy
    leg (docs/implementation-parity.md) folds. Shipped-default fp32 host gates stay
    ON (no env overrides) so the timed call matches the shipped config.
  * rfd3 — designs/s on the IAI motif-scaffold fixture
    (``scripts/rfd3_port/parity_artifacts/iai_protein/iai_inputs.yaml``,
    I40/L419, ``--from_pdb``, 1 design, 4 timesteps — the shipped CLI default).
    Median wall-clock of SINGLE_SHOT_REPEAT back-to-back end-to-end
    ``tt-bio design --model rfd3`` subprocess runs. Same single-shot character
    as boltzgen: no warm steady-state loop, cold-inflated per rep.
  * pxdesign — designs/s on the PD-L1 quick-start target
    (``tests/fixtures/pxdesign/PDL1.yaml``: 5O45 chain A cropped to 116
    residues plus an 80-residue binder, 196 tokens; 1 design, 400 denoising
    steps — the shipped CLI default). Median wall-clock of SINGLE_SHOT_REPEAT
    back-to-back end-to-end ``tt-bio design --model pxdesign`` subprocess runs,
    same single-shot character as rfd3. Reuses the fixture the input-path
    parity leg (``scripts/pxdesign_port/parity_gate.py``) and the release
    gate's conditioned-fit leg (``scripts/release_gate.py``) already run.
  * saprot-650m embed — seq/s on a fixed batch of 8 ubiquitin-length sequences
    (batch_size 8). Device-resident ESM-2 over the fused AA+Foldseek-3Di vocab,
    loaded via ``tt_bio.saprot`` directly (the worker's embed path is
    ESMC-specific). Same warmup-then-time protocol as esmc-300m/600m; sequence-only
    mode (3Di="#"), no foldseek on the perf path.

Baselines live in ``docs/perf_baselines.json`` and are EXPLICIT and PER-CARD-TYPE
with a PER-MACHINE layer under that. The file nests one block per card type
(``p150a``, ``p300c``, ...) under a ``cards`` key; each card block carries a
card-level ``models`` map (the fallback) AND an optional ``machines`` map whose
keys are physical-machine ids (``socket.gethostname()``, the repo's existing
convention in ``tt_bio/runtime.py``) each pointing at a machine-specific
``models`` map. The gate resolves a model's baseline as
``cards.<card_type>.machines.<machine_id>.models.<model>`` if a machine-specific
entry exists for the detected machine, else falls back to
``cards.<card_type>.models.<model>`` — so the scheme is backward compatible and
does NOT require every card type to carry a full per-machine block (only the
models that actually differ per machine need one). The gate detects the card it
is running on at runtime via tt-smi / kernel sysfs, mirroring
``tt_bio/main.py::_detect_p300_devices``. A P300c baseline must never be judged
against a P150a run — the P150 is a smaller chip and would read as a false 20-34%
regression that is just the card, not the code. A baseline seeded on one physical
p150a (e.g. ``pc``) must not be judged against a run on a different physical p150a
(e.g. ``qb1``, ~30-36% slower on the same models) — the machine-id layer guards
that within-card-type machine variance. If nothing is recorded for the detected
card type and machine, there is no reference to regress against: the gate records
this run as the first baseline and reports GATE SEEDED (exit 0, or 1 if a model
failed to measure) instead of matching another card's numbers. Commit the file it
wrote. An unidentified card ("unknown:...") still fails. An intentional perf
change (landed optimization, deliberate accuracy/perf tradeoff) updates the
baseline via ``--update-baseline --note "<why>"`` (writes to the detected
machine's machine-specific block) — never silently. A regression the author
didn't intend fails the gate. Cover new models / new card types as they ship by
adding a spec here + a baseline entry (seeded on that card type / machine).

Regression threshold (default 15%) — evidence, not a guess. Run-to-run spread
of the warm-median legs was measured on qb2 (p300c) by running the gate 3x per
model as separate invocations (fresh process, fresh first-kernel compile each
time):

  * embed  (esmc-300m, warm median of 5): 33.506 / 33.531 / 33.506 seq/s  → 0.08%
  * fold   (boltz2,    warm median of 5): 1.524 / 1.520 / 1.519 struct/s  → 0.34%

The warm-median legs (fold/embed) are extremely stable (<0.5%) because WARMUP
absorbs compile and the median of REPEAT smooths dispatch jitter.

The single-shot legs (kind="gen"/"design"/"affinity": boltzgen, rfd3,
boltz2-affinity) have no in-process warm loop — a one-shot design/affinity call
has no steady state to repeat — so one end-to-end CLI wall-clock is one draw
from a much wider distribution. Measured single-draw noise on this class (same
code, same card, warm kernel cache):

  * boltzgen: 0.01418 / 0.01974 designs/s against a 0.01706 baseline — two
    same-code draws straddling the baseline at -16.9% / +15.7% (2026-08-02, qb2)
  * rfd3: a 2026-08-02 seed of 0.3106 designs/s vs the stable 0.258-0.273 band
    measured ever since — the seed itself was a +17% outlier, proven by a
    6-rep interleaved endpoint A/B (2026-08-14, qb2); also -21.6% on a
    CPU-contended host with a +59.6% rebound once idle (2026-08-02, qb1)
  * boltz2-affinity: flagged at -40.7% against its baseline on an unchanged
    tree (2026-08-14, pc)
  * boltz2-affinity again, and wider than anything else in this list: 52 / 68 /
    110 s across three back-to-back runs of ONE unchanged tree (2026-08-19, qb2
    card 2) -- a 2.1x spread inside a single median-of-3 triple. The same day, the
    same code on the same host's card 0 ran 98-104 s. So this leg carries a
    per-card-INDEX offset on top of its draw noise, while the baseline keys on card
    TYPE: qb2 card 0 cannot satisfy the p300c cell (-28 to -33%) whatever the code
    does, and card 2 clears it comfortably. Treat a FAIL here as unproven until a
    same-card same-session A/B against the merge base reproduces it. On 2026-08-19
    that A/B read 98 s branch vs 99 s main on card 0 (neutral) against a -32.7%
    gate flag, and the fix under test was faster on card 2. See the note on the
    p300c boltz2-affinity cell in docs/perf_baselines.json.

i.e. ±20-30% with fatter tails — above the 15% threshold, so a one-draw verdict
false-alarmed repeatedly (three documented false alarms 2026-08-02…08-14). The
fix is methodological, not a wider blind spot: these legs run
SINGLE_SHOT_REPEAT (3) back-to-back CLI invocations and gate the MEDIAN. A lone
outlier draw no longer decides the verdict, and a real dispatch/throughput
regression — which shifts every rep, not one — still fails at 15%. Kernel
compile is disk-cached across processes, so every rep pays the same model load
and there is no cold rep to exclude; the cost is ~3x wall on three legs that
were 1-4 min each. Do NOT gate these legs on a single draw again, and do not
tighten the threshold below ~10% without raising SINGLE_SHOT_REPEAT first.

Validation of the median-of-3 protocol (2026-08-14, qb1, unchanged tree):
rfd3 9/9/9 s → PASS +2.3%; boltzgen 252/257/259 s → PASS -0.3%;
boltz2-affinity 108/109/130 s → PASS +3.0%, where the 130 s rep was a +19%
outlier draw that a one-draw verdict could have flagged. An injected +3 s/rep
rfd3 slowdown (reps 12/12/12 s) FAILED at -23.7% — a real regression is still
caught.

Usage::

    # run the whole gate on the card (one device context per model subprocess).
    # NAME THE INTERPRETER. It must be the release venv carrying the pinned ttnn
    # runtime (RELEASING.md builds one at /tmp/relvenv), and this is not only an
    # import concern: a bare `python3` is the system one on some release hosts,
    # where it has no numpy and the gate dies importing tt_bio before it ever opens
    # a device, AND where it imports fine it still measures a different machine.
    # On qb1 the same tree reads 63-64 s on the release venv (ttnn 0.68.0, torch
    # 2.13.0) and 51 s under the system python: a ~25% swing on boltz2-affinity,
    # larger than the 15% threshold, on identical code. Cells are seeded on the
    # release venv, so judge them there too; a cell's note names its runtime.
    TT_VISIBLE_DEVICES=0 PYTHONPATH=<worktree> /tmp/relvenv/bin/python3 \
        scripts/perf_regression.py

    # one model / a subset (same interpreter, for the same reason)
    /tmp/relvenv/bin/python3 scripts/perf_regression.py --model boltz2 --model esmfold2

    # seed / refresh baselines from the current warm runs (explicit, needs a note)
    python3 scripts/perf_regression.py --update-baseline --note "seed from 0.2.5 main"

    # custom regression threshold (percent; default 15)
    python3 scripts/perf_regression.py --threshold 10

Exit 0 iff every requested model is within threshold of its baseline (or, with
``--update-baseline``, every model measured successfully). 1 otherwise.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

from tt_bio import esmfold2_ids
from tt_bio.runtime import P150_SUBSYSTEMS, P300_SUBSYSTEMS, WH_GALAXY_SUBSYSTEMS

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_FILE = REPO_ROOT / "docs" / "perf_baselines.json"

# Fixed, tiny, deterministic inputs — small enough that the timed region is a
# few seconds per fold, so the whole gate runs in minutes. trpcage (20 aa) is the
# canonical fast fold target; the embed batch is 8x ubiquitin (76 aa).
TRPCAGE = REPO_ROOT / "examples" / "trpcage.yaml"
# BoltzGen's canonical binder-design fixture (de-novo binder vs chain A of 7ROA,
# protein-anything protocol) — the SAME target README documents for
# `tt-bio design --model boltzgen`
# and the designability accuracy leg (scripts/release_gate.py) gates. Reused here
# for the perf leg so the two legs share one fixture, not two.
BINDER = REPO_ROOT / "examples" / "binder.yaml"
# AF2-IG's fixture: a 32-residue target with a 16-residue binder parked clear of it, the
# same file tests/test_af2ig_input.py reads. Small on purpose -- the cell measures the
# trunk, and AF2-IG's cost is four passes over it whatever the pose says.
AF2IG_COMPLEX = REPO_ROOT / "examples" / "af2_designed_complex.yaml"
UBIQUITIN = ("MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTL"
             "LHLVLRLRGG")  # 76 aa — tests/test_esmc.py / scripts/esmc_embed_parity.py golden

# Boltz-2 binding-affinity fixture (FKBP12 + SB3, L107, ) — the SAME
# target docs/implementation-parity.md's affinity accuracy leg folds. Reused here for
# the perf/UX legs so all three legs share one fixture, not three. The affinity
# path is a heavier runtime shape than a structure fold: it folds the complex
# (conf model) AND re-runs the affinity model's own 64-block trunk + atom
# diffusion + affinity heads from a separate boltz2_aff.ckpt. The shipped default
# runs the affinity model's 64-block trunk in fp32 on device and its heads in
# fp32 on host (BOLTZ2_AFFINITY_FP32_HOST=1); the gate times the shipped default —
# no env overrides — so the number reflects what a customer experiences.
AFFINITY = REPO_ROOT / "examples" / "affinity_fkg.yaml"

# ── card-type detection ────────────────────────────────────────────────────
# The gate is card-type aware: a P300c baseline must NOT be compared against a
# P150a run — the P150 is a smaller chip, so the same code reads as a 20-34%
# "regression" that is just the card, not the code (found 2026-07-14 by the
# hardware-limit recheck). The per-card baseline key is the canonical board_type
# tt-smi reports (p150a / p300c / ...). Detection mirrors
# tt_bio/main.py::_detect_p300_devices (kernel sysfs, no device open) so it is
# cheap and runs in the parent before any model loads; tt-smi names boards sysfs
# can't and is the canonical source when available.
# The table is tt_bio.runtime's, the one every board check reads. P150 is the board every p150a
# baseline here was recorded on: without it the fallback cannot name the most common board we
# gate on, so any host where tt-smi is slow scores "unknown:0x0040" and fails NO BASELINE.
_P300_SUBSYSTEMS = P300_SUBSYSTEMS
_P150_SUBSYSTEMS = P150_SUBSYSTEMS

# Per-model measurement spec. ``kind`` is "fold" or "embed". ``unit`` + ``direction``
# define the gated metric (throughput, higher is better). Every fold model uses the
# same light protocol (1 recycle / 10 steps / 1 sample) so numbers are comparable
# across releases and the gate stays fast.
SPECS: dict[str, dict] = {
    "boltz2":         dict(kind="fold", unit="structures/s", direction="higher"),
    "esmfold2":       dict(kind="fold", unit="structures/s", direction="higher"),
    "esmfold2-fast":  dict(kind="fold", unit="structures/s", direction="higher"),
    "protenix-v2":    dict(kind="fold", unit="structures/s", direction="higher"),
    # mol1 runs the protenix-v2 class at its own widths (PairMixer blocks at c_z 448, Pairformer at
    # 320) and its own MOL1_BH/MOL1_WH lever sets, so a regression can move it and not v2.
    "mol1":           dict(kind="fold", unit="structures/s", direction="higher"),
    # protenix-v1 is upstream's own v0.5.0 base checkpoint, loaded by the SAME
    # tt_bio/protenix.py class as protenix-v2 but at half the pair width (c_z 128 vs
    # 256) and 4 trunk recycles instead of 10. That is exactly why it gets its own
    # cell rather than a SPECS_EXEMPT "shares code with protenix-v2": the shared code
    # is parameterised by those two numbers, so a c_z-sensitive regression can move
    # one checkpoint and not the other. Same light TRPCAGE single-seq protocol as
    # every other fold model (1 recycle / 10 steps / 1 sample), so its structures/s
    # is on the same scale as protenix-v2's.
    "protenix-v1":    dict(kind="fold", unit="structures/s", direction="higher"),
    "opendde":        dict(kind="fold", unit="structures/s", direction="higher"),
    # OpenFold3 (AF3-family, polymer-only port): the same light TRPCAGE single-seq
    # protocol as every other fold model (1 recycle / 10 steps / 1 sample), so its
    # structures/s sits on the same scale as protenix-v2 -- the 1:1 architectural
    # analogue and the fair in-house comparison.
    "openfold3":      dict(kind="fold", unit="structures/s", direction="higher"),
    # OpenBind-0 is the OpenFold3 stack on the upstream v0.5.0 checkpoint
    # (tt_bio/main.py::OF3_FAMILY), so the identical light TRPCAGE single-seq
    # protocol applies and its structures/s is directly comparable to openfold3's.
    # It shipped as a `predict --model` choice with no perf cell, covered only by a
    # SPECS_EXEMPT note whose stated blocker (the parity legs) had already cleared --
    # the same "shares a class with a covered model" reasoning that let the
    # opendde-abag regression ship. A shared checkpoint loader is not shared perf
    # coverage.
    "openbind":       dict(kind="fold", unit="structures/s", direction="higher"),
    # opendde-abag loads a different checkpoint (opendde_abag.pt) through the exact
    # SAME OpenDDE class/diffusion path as "opendde" above (tt_bio/opendde.py — only
    # load_opendde_checkpoint's abag=True flag differs). It used to have NO entry
    # here on the assumption that "opendde" measures the shared class well enough --
    # that assumption is exactly what let a >60x diffusion-precision regression ship
    # in v0.3.3/v0.3.4 undetected (see tt-bio-shared-diffusion-global-env-default-
    # regression): the correctness gate only checks DockQ (fp32 is not less
    # accurate, so it passed), and this perf gate never ran the abag checkpoint at
    # all. Two models sharing an implementation class still get independent entries
    # here, same as boltz2 vs boltz2-affinity below. Reuses the same light TRPCAGE
    # single-chain protocol as "opendde" -- this gate measures the shared code path's
    # throughput, not docking quality (that's release_gate.py's DockQ leg).
    "opendde-abag":   dict(kind="fold", unit="structures/s", direction="higher"),
    # AF2-IG, the binder-design selection filter. It cannot fold TRPCAGE -- its input is a
    # designed complex, target plus binder backbone plus the binder's sequence -- so it
    # carries the committed 48-token example instead. Four trunk passes, no diffusion and no
    # MSA, which makes its structures/s a clean read on the evoformer stack alone.
    "af2ig":          dict(kind="fold", unit="structures/s", direction="higher",
                           input=str(AF2IG_COMPLEX)),
    # RoseTTAFold3, shipped in v0.6.6 as a `predict --model` choice. Same light
    # TRPCAGE single-seq protocol as every other fold model, and the knobs do
    # reach it: RF3 takes num_timesteps at LOAD (tt_bio/worker.py passes
    # cfg["sampling_steps"]) and n_recycles/diffusion_batch_size per call, so
    # 1 recycle / 10 steps / 1 sample is the real config here, not a setting the
    # model ignores. Its structures/s therefore sits on the same scale as
    # openfold3 and protenix-v2. This is NOT the site/data/perf-512aa.json cell:
    # that one is a 512-aa cdk2x2 fold at the shipped 10 recycles / 50 steps, a
    # different measurement that this gate is not trying to reproduce.
    "rf3":            dict(kind="fold", unit="structures/s", direction="higher"),
    "esmc-300m":      dict(kind="embed", unit="seq/s", direction="higher",
                           batch_size=8, n_seqs=8),
    # Single-sequence ESMC-300M embed (batch_size=1): the path the ttnn trace
    # capture replays (ESMC forward auto-traces B=1 repeated shapes — see
    # tt_bio.esmc.ESMC). Gated separately from the batch-8 leg above so a
    # regression in the traced single-seq path can't hide behind the batched
    # number. The measurement child must open the device WITH the esmc trace
    # region or the forward stays eager and the leg measures the wrong thing.
    "esmc-300m-single": dict(kind="embed", unit="seq/s", direction="higher",
                             embed_model="esmc-300m",
                             batch_size=1, n_seqs=8, trace="esmc"),
    "esmc-600m":      dict(kind="embed", unit="seq/s", direction="higher",
                           batch_size=8, n_seqs=8),
    # ESMC-6B is the sharded-TransformerEngine LM backbone (~13 GB resident
    # weights). embed_sequences runs it one-sequence-at-a-time -- the 6B forward
    # already buckets and its weight footprint leaves no room to widen the
    # batch (see tt_bio.esmc.embed_sequences) -- so batch_size is nominal (1)
    # and the timed work is n_seqs sequential ubiquitin forwards. Same
    # embed-kind protocol shape as 600m (warmup-then-time, seq/s, higher=better)
    # so a dispatch/throughput regression on the 6B load path can't ship
    # silently -- it has no entry otherwise and is a different runtime shape
    # than 300m/600m.
    "esmc-6b":        dict(kind="embed", unit="seq/s", direction="higher",
                           batch_size=1, n_seqs=8),
    # SaProt-650M is the flagship structure-aware protein-LM checkpoint (ESM-2
    # over the fused AA+Foldseek-3Di vocab, 446 tokens; tt_bio/saprot.py). It is
    # device-resident like esmc-300m/600m, so it mirrors that embed shape exactly
    # (batch_size=8, n_seqs=8 ubiquitin, seq/s, warmup-then-time). Sequence-only
    # mode (3Di="#") -- no foldseek dependency on the perf path. saprot-35m and
    # saprot-1.3b are NOT skipped silently -- see SPECS_EXEMPT below, which
    # requires a real reason and shows up in --check output, instead of just
    # being absent from this dict (the failure mode that hid opendde-abag).
    # The worker's embed path is ESMC-specific, so the measurement loads via
    # tt_bio.saprot directly (see _measure_saprot_embed) -- same warm seq/s
    # protocol, just a different loader than esmc.
    "saprot-650m":    dict(kind="embed", unit="seq/s", direction="higher",
                           batch_size=8, n_seqs=8),
    "boltzgen":       dict(kind="gen", unit="designs/s", direction="higher",
                           num_designs=4, protocol="protein-anything"),
    # Boltz-2 binding-affinity prediction mode (README "Binding Affinity
    # Prediction" — affinity_prediction=True, the affinity model's own 64-block
    # trunk + AtomDiffusion re-run + affinity heads, distinct from structure
    # prediction). A real customer-facing CLI mode () that
    # had ZERO perf-gate coverage. kind="affinity" runs SINGLE_SHOT_REPEAT
    # end-to-end CLI subprocess reps like the gen leg (the affinity path has no
    # warm steady-state predict_one loop — it folds once then predicts affinity
    # once per target), so warmup=0/repeat=SINGLE_SHOT_REPEAT and the gated
    # metric is affinities/s = 1 / median wall-clock.
    # Each rep's first-kernel compile is included in its timed region, so
    # this is a conservative cold-inflated warm-throughput proxy — same character
    # as the boltzgen leg. Shipped-default fp32 host gates stay ON (no env
    # overrides) so the timed call matches the shipped config.
    "boltz2-affinity": dict(kind="affinity", unit="affinities/s", direction="higher"),
    # RFdiffusion3 (RFD3) is a design pipeline reached via
    # `tt-bio design --model rfd3` (the design verb, not a predict `--model`
    # choice), so it is not in
    # tt_bio.main.PREDICT_MODELS/EMBED_MODELS and _assert_full_model_coverage
    # does not enforce it -- it is covered here voluntarily, the same way the
    # gate covers every shipped user-facing CLI surface. Like boltzgen, RFD3
    # has no warm steady-state loop (one design = featurize -> on-device
    # TokenInitializer -> sampler -> CIF), so kind="design" runs
    # SINGLE_SHOT_REPEAT end-to-end `tt-bio design --model rfd3 --from_pdb`
    # subprocess reps timed wall-to-wall;
    # designs/s = num_designs / median wall. Reuses the SAME IAI motif-scaffold fixture
    # the parity leg (scripts/rfd3_port/parity_gate.py) and the UX leg use --
    # no new fixture invented. num_timesteps=4 is the shipped CLI default (a
    # fast smoke setting); the gate measures the shipped default, not a
    # production-quality 200-step design.
    "rfd3": dict(kind="design", unit="designs/s", direction="higher",
                 num_designs=1, num_timesteps=4,
                 fixture="scripts/rfd3_port/parity_artifacts/iai_protein/iai_inputs.yaml",
                 cli_flags=("--from_pdb", "--num_timesteps", "{num_timesteps}",
                            "--devices", "{card}"),
                 input_label="IAI motif-scaffold, I40/L419, from_pdb, {num_timesteps} steps"),
    # PXDesign-d, on the CLI as `tt-bio design --model pxdesign` since aed22240. Like
    # rfd3 it is a design-verb model with no warm steady-state loop (one design =
    # host featurize -> conditioning distogram -> on-device diffusion sampler ->
    # CIF), so it takes the same kind="design" single-shot protocol.
    #
    # It landed on main with NO entry here and none in SPECS_EXEMPT, which is exactly
    # the hole _assert_full_model_coverage exists to close: the coverage check failed
    # on main, so the perf gate could not start at all. Same defect class as
    # opendde-abag, caught this time on main before any tag carried it: the newest
    # tag is v0.6.8 and does not ship pxdesign, so unlike opendde-abag this never
    # reached a user. v0.7.0 is the first release to carry the model, so this entry
    # is what gets it perf coverage on the day it ships rather than a release later.
    #
    # Fixture is the PD-L1 quick-start target every other pxdesign leg already uses
    # (the input-path parity gate, the release gate's conditioned-fit leg,
    # design_e2e.py) -- no new fixture invented. n_step=400 is the shipped CLI
    # default and the setting upstream runs; it is deliberately NOT the release
    # gate's n_step=20, which is a deliberately short accuracy smoke. 400 steps put
    # the sampler, not model load, in the timed region, which is what a
    # dispatch/throughput gate needs to see. The CLI ignores --devices for this
    # model (it runs on the one card the process can see), so the leg is pinned
    # with TT_VISIBLE_DEVICES like every other leg here.
    "pxdesign": dict(kind="design", unit="designs/s", direction="higher",
                     num_designs=1, n_step=400,
                     fixture="tests/fixtures/pxdesign/PDL1.yaml",
                     cli_flags=("--n_step", "{n_step}"),
                     input_label="PD-L1 5O45 chain A, 196 tokens, 80-res binder, {n_step} steps"),
    # nesso1 is `tt-bio affinity`, the second model answering the question
    # boltz2-affinity answers, so it runs the SAME FKBP12+SB3 fixture and the two
    # cells are directly comparable. Do NOT quote their ratio as the headline
    # "59x cheaper than Boltz-2 affinity": that number is measured at 512 aa and
    # this fixture is 107 aa, and picking whichever cell flatters is the failure
    # mode the perf page's own note warns about. Same single-shot shape as the
    # boltz2-affinity leg — no warm steady-state loop, so SINGLE_SHOT_REPEAT
    # end-to-end CLI reps and the median wall.
    "nesso1": dict(kind="affinity", unit="affinities/s", direction="higher"),
}
DEFAULT_MODELS = list(SPECS)

# Models reachable via a --model CLI choice (tt_bio.main.PREDICT_MODELS /
# EMBED_MODELS / SAPROT_MODELS) that are deliberately NOT perf-gated yet. Every
# entry needs a real, specific reason -- never a hand-wave "shares code with a
# covered model" (that exact reasoning, applied to opendde-abag sharing OpenDDE
# with "opendde", is what let a >60x regression ship with zero perf coverage).
# Remove an entry the moment its baseline is seeded. See
# _assert_full_model_coverage, which enforces that nothing falls through this
# dict AND the SPECS dict silently.
# The ESMFold2.1 checkpoints are MEASURED here like every other id rather than exempted: the
# light protocol is one fold, and the opendde-abag incident is exactly what an exemption on a
# shared class costs. What they do NOT get is a second hand-recorded baseline -- see
# _with_derived_variants below for why the 2.0 reading is the right number to grade them against.
SPECS = esmfold2_ids.with_variants(SPECS)

SPECS_EXEMPT: dict[str, str] = {
    "saprot-35m": "not yet seeded -- TODO: measure and add a SPECS entry (own "
                  "checkpoint, embed shape identical to saprot-650m)",
    "saprot-1.3b": "not yet seeded -- TODO: measure and add a SPECS entry (own "
                   "checkpoint, embed shape identical to saprot-650m)",
    "diffdock": "not yet seeded, and the leg is specified rather than vague: kind='dock', "
                "unit='complexes/s', direction='higher', fixture 6Z5Z_BDF at 2 samples (the same "
                "complex scripts/ux_regression.py::run_dock drives), single-shot like the other "
                "verb models. What is missing is a CARD reading taken by this gate's own "
                "protocol: the only device number the campaign has is dfd-device's 89-95 "
                "s/complex at AICLK 1350 MHz for score evaluation alone, 10 poses, untraced "
                "(state/dfd/PERF.md), which is neither this leg's protocol nor an end-to-end "
                "dock. A host-torch number would be worse than no cell -- seeding a gate from a "
                "CPU run makes the first real card run read as a 100x 'improvement' and every "
                "later one as noise. dfd-perf owns the kernel this waits on; the cell is seeded "
                "from its card run, not from main",
    "rfd4": "not yet seeded -- TODO: measure and add a SPECS entry (design kind, "
            "same designs/s protocol as rfd3) once the port is graded on card",
    "cellgemma": "single-cell perturbation LLM (tt-bio perturb): benchmarked in tokens/s on "
                 "AnnData expression inputs (tests/test_cellgemma_perf.py), not protein-length "
                 "fold wall-time",
    "opendde-v2": "non-public checkpoint (Aureka Research); public gate trees do not carry its "
                  "weights (TT_BIO_OPENDDE_V2 is unset on shared gate hosts)",
    "bioemu2": "not yet seeded -- TODO: measure and add a SPECS entry once the bioemu2 release "
               "gate baseline is recorded",
}


def _assert_full_model_coverage() -> None:
    """Fail loudly, before any device work, if a model shipped behind a
    --model CLI choice has neither a SPECS entry nor a documented
    SPECS_EXEMPT reason.

    This is the structural fix for the opendde-abag incident: it shared its
    OpenDDE class (and the >60x diffusion-precision regression) with the
    already-covered "opendde" entry, so the gap was invisible until a real
    user fold caught it days after release. A model absent from a
    hand-maintained SPECS dict can silently have zero perf coverage forever;
    this check turns that silence into a startup failure that names exactly
    which model is uncovered, for opendde-abag AND any future model.
    Cross-checks against every ``*_MODELS`` tuple in tt_bio.main -- the single
    source of truth each CLI --model choice is built from -- rather than a
    second hand-copied list here.

    The tuples are DISCOVERED, not named. Written against the three that existed
    at the time, this check was blind to a new CLI verb bringing its own tuple:
    `tt-bio affinity` added AFFINITY_MODELS and `tt-bio design` added
    DESIGN_MODELS, so nesso1 could have shipped with zero perf coverage and the
    check built to make exactly that impossible would have stayed green. A tuple
    that is a subset of another (MSA_DEFAULT_MODELS) changes nothing in the
    union, and a future non-CLI ``*_MODELS`` tuple fails loudly, which is the
    right direction to be wrong in.
    """
    from tt_bio import main as _main
    tuples = {n: getattr(_main, n) for n in dir(_main) if n.endswith("_MODELS")}
    shipped = set().union(*tuples.values())
    uncovered = shipped - set(SPECS) - set(SPECS_EXEMPT)
    if uncovered:
        raise SystemExit(
            f"perf_regression.py: no SPECS entry or SPECS_EXEMPT reason for "
            f"{sorted(uncovered)} -- every model in tt_bio.main's "
            f"{', '.join(sorted(tuples))} must be perf-gated or explicitly "
            f"exempted with a reason (see opendde vs opendde-abag in SPECS for "
            f"how two models sharing one class still get independent "
            f"coverage). Add a SPECS[...] entry or a SPECS_EXEMPT[...] reason.")

# Light fold protocol — fast, exercises the full trunk + diffusion + heads path.
RECYCLING_STEPS = 1
SAMPLING_STEPS = 10
DIFFUSION_SAMPLES = 1
WARMUP = 2          # warmup folds absorb first-kernel compile (excluded from timing)
REPEAT = 5          # timed folds; report the median
DEFAULT_THRESHOLD = 15.0   # % regression allowed before the gate fails; see docstring
                           # "regression threshold" note for the measured evidence.

# Single-shot legs (kind gen/design/affinity) have no in-process warm loop — a
# one-shot design/affinity call has no steady-state predict_one to repeat — so
# the gate runs the whole end-to-end CLI this many times back-to-back and gates
# the MEDIAN wall-clock. Measured single-draw noise on this leg class is
# ±20-30% with fatter tails (evidence in the docstring's threshold section), far
# above the 15% threshold, so a one-draw verdict false-alarms on its own noise;
# the median of 3 rejects a lone outlier draw while a real regression (which
# shifts every rep) still fails. Kernel compile is disk-cached across processes,
# so every rep pays the same model load — there is no cold rep to exclude.
SINGLE_SHOT_REPEAT = 3

# Wall-clock ceilings so a wedged device / hung dependency can never stall a
# release (the same standing rule the gate redesign established: every long step
# gets a timeout + an honest fallback — a timeout is reported as a measurement
# FAILURE, which is itself a gate failure, never a silent skip). Generous vs the
# real cost (an in-process fold gate is a model load + WARMUP+REPEAT tiny folds,
# minutes; the gen leg is a full 4-design production pipeline) so a timeout means
# genuinely stuck, not merely slow. Env-overridable for a slow host.
MEASURE_TIMEOUT_S = int(os.environ.get("PERF_MEASURE_TIMEOUT", "1800"))   # fold/embed/affinity child
GEN_TIMEOUT_S = int(os.environ.get("PERF_GEN_TIMEOUT", "3600"))           # full design pipeline
DESIGN_TIMEOUT_S = int(os.environ.get("PERF_DESIGN_TIMEOUT", "1800"))       # tt-bio design (rfd3, pxdesign)


# ── baseline file ──────────────────────────────────────────────────────────

def _with_derived_variants(models: dict) -> dict:
    """``models`` plus a baseline for each ESMFold2 variant, derived from the id it was built on.

    ESMFold2.1 ships the same trunk and language-model weights as ESMFold2 -- byte-identical at
    the pinned revisions outside ``confidence_head.*``, 29.7 MB of a 1.35 GB checkpoint, and the
    confidence head runs once at the end rather than inside the timed trunk loop. So the recorded
    2.0 throughput IS this id's expected throughput, and grading the 2.1 leg against it catches a
    real regression on the first release that has one.

    This is NOT the opendde-abag reasoning. That skipped the MEASUREMENT on a shared class; this
    keeps the measurement and only reuses the number to compare it against. A cell recorded for a
    variant by ``--record`` wins, so the first real 2.1 reading replaces the derived one.
    """
    derived = {}
    for variant, base in esmfold2_ids.VARIANT_BASE.items():
        if variant in models or base not in models:
            continue
        cell = dict(models[base])
        cell["note"] = (f"derived from the {base} baseline: same trunk and LM weights, "
                        f"byte-identical outside confidence_head.*, so {base}'s recorded "
                        f"throughput is this id's baseline until one is recorded for it"
                        + (f" [{cell['note']}]" if cell.get("note") else ""))
        derived[variant] = cell
    return {**models, **derived}


def load_baselines() -> dict:
    if not BASELINE_FILE.exists():
        return {"cards": {}}
    data = json.loads(BASELINE_FILE.read_text())
    for card in (data.get("cards") or {}).values():
        if isinstance(card, dict) and isinstance(card.get("models"), dict):
            card["models"] = _with_derived_variants(card["models"])
    return data


def save_baselines(data: dict) -> None:
    BASELINE_FILE.parent.mkdir(parents=True, exist_ok=True)
    _replace_text(BASELINE_FILE, json.dumps(data, indent=2) + "\n")


def _replace_text(path: Path, text: str) -> None:
    """Write `path` as a new file renamed over the old one. The Galaxy hosts hardlink identical
    files across checkouts and make them read-only, so an in-place write either fails (EACCES)
    or, if it got through, would land in every checkout sharing the inode."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def _sysfs_subsystem_device(device_id: str) -> str | None:
    """Read the PCI subsystem_device for one tenstorrent device from kernel sysfs.
    Same source as tt_bio/main.py::_detect_p300_devices — no device open, no tt-smi."""
    for entry in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
        try:
            did = entry.name.rsplit("!", 1)[1]
        except Exception:
            continue
        if did != device_id:
            continue
        try:
            return (entry / "device" / "subsystem_device").read_text().strip().lower()
        except Exception:
            return None
    return None


def _resolve_tt_smi() -> str | None:
    """Absolute path to the ``tt-smi`` CLI, or None if it can't be found.

    The gate must not depend on the caller's PATH: under non-interactive ssh
    ``~/.local/bin`` (where tt-smi lives on the release hosts) is typically NOT
    on PATH, so a bare ``subprocess.run(["tt-smi", ...])`` silently fails, the
    gate falls back to sysfs, misdetects the board, and compares against the
    wrong baseline. Resolve tt-smi from an explicit known-good path list
    (PATH first, then ``~/.local/bin`` and the system bins) and call it by
    absolute path so detection is identical whether or not ``~/.local/bin`` is
    on PATH.
    """
    found = shutil.which("tt-smi")
    if found:
        return found
    for c in (
        # Next to the running interpreter first: on the release hosts tt-smi is
        # pip-installed into the same venv as tt-bio (e.g. <env>/bin), which is
        # NOT on PATH under non-interactive ssh and is NOT ~/.local/bin. Missing
        # this was a live misdetection risk — the gate fell through to the sysfs
        # board map, which only knows a fixed subsystem set, so any board not in
        # that set read as 'unknown' (NO BASELINE) even though tt-smi was installed
        # and would have named it. NOTE: do NOT .resolve() sys.executable — a venv
        # python is a symlink to the system interpreter, so resolving it would point
        # at /usr/bin and miss the venv's own tt-smi. Use the unresolved bin dir.
        Path(sys.executable).parent / "tt-smi",
        Path.home() / ".local" / "bin" / "tt-smi",
        Path("/usr/local/bin/tt-smi"),
        Path("/usr/bin/tt-smi"),
    ):
        if c.is_file() and os.access(c, os.X_OK):
            return str(c)
    return None


def _slug_board_type(board_type: str) -> str:
    """Board type as a key that is safe in JSON and safe on a command line.

    tt-smi reports a Galaxy board as ``tt-galaxy-wh L`` (trailing tray letter), and a
    bare ``.lower()`` made the baseline key ``tt-galaxy-wh l``. A key with a space in
    it also breaks the gate's own remediation message, which prints
    ``--update-baseline`` with the card name unquoted, so the operator gets a command
    the shell splits into two arguments. Runs of anything that is not a letter, digit
    or dot collapse to a single ``-``. No-op for every board this repo already gates
    on: ``p150a`` -> ``p150a``, ``p300c`` -> ``p300c``.
    """
    slug = re.sub(r"[^a-z0-9.]+", "-", str(board_type).strip().lower()).strip("-")
    return slug or "unknown"


def detect_card_type() -> str:
    """Canonical board-type key for the card this gate will run on ('p150a',
    'p300c', ...). This is the per-card baseline key in docs/perf_baselines.json.
    No device is opened; safe to call in the parent before any model loads.

    tt-smi is resolved by absolute path (see ``_resolve_tt_smi``) so detection
    does not depend on the caller's PATH. If tt-smi can't be found the gate
    falls back to sysfs and reports a recognizable ``unknown:<sub>`` key so it
    fails loudly against a missing baseline instead of silently matching the
    wrong one; a stderr warning points the operator at PATH.
    """
    visible = (os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")
    # Primary: tt-smi -s reports the canonical board_type — matches the baseline
    # key exactly and names boards the sysfs subsystem map can't.
    tt_smi = _resolve_tt_smi()
    if tt_smi is not None:
        try:
            out = subprocess.run([tt_smi, "-s"], capture_output=True, text=True,
                                 timeout=20, check=False)
            info = json.loads(out.stdout).get("device_info", [])
            if info:
                idx = min(int(visible), len(info) - 1) if visible.isdigit() else 0
                bt = info[idx].get("board_info", {}).get("board_type")
                if bt:
                    return _slug_board_type(bt)
        except Exception:
            pass
    else:
        print(f"{sys.argv[0]}: WARNING: tt-smi not found on PATH or in "
              f"~/.local/bin; card detection falling back to sysfs and may "
              f"report 'unknown' (NO BASELINE). Add tt-smi to PATH (e.g. "
              f"export PATH=$HOME/.local/bin:$PATH) and re-run.",
              file=sys.stderr)
    # Fallback: sysfs subsystem_device -> known board types. tt-smi -s aborts for the
    # whole box when any one chip reads 0xffffffff, which on a Galaxy with a dead chip is
    # every call, so this path is how Wormhole Galaxy legs find their baseline. An
    # unrecognized subsystem returns a recognizable 'unknown:<sub>' key so the
    # gate fails loudly against a missing baseline instead of silently matching
    # the wrong one.
    sub = _sysfs_subsystem_device(visible)
    if sub in _P300_SUBSYSTEMS:
        return "p300c"
    if sub in _P150_SUBSYSTEMS:
        return "p150a"
    if sub in WH_GALAXY_SUBSYSTEMS:
        return "tt-galaxy-wh-l"
    if sub:
        return f"unknown:{sub}"
    return "unknown"


def detect_machine_id() -> str:
    """Stable per-machine key for the machine-id baseline layer
    (``cards.<card_type>.machines.<machine_id>.models``). Reuses the repo's
    existing hostname convention (``tt_bio/runtime.py::build_local_workers``,
    ``tt_bio/main.py``) so a machine is identified the same way here and in
    worker-slot naming: ``socket.gethostname()``.
    """
    return socket.gethostname()


def sample_host_load() -> dict:
    """Host runnable-thread pressure, sampled around a measurement.

    Every field this gate already records describes the CARD (board type, machine id,
    driver and firmware). None of them describe how busy the HOST was, and at this
    gate's fixture size that is the dominant term: trpcage is 20 aa, so a fold is
    host-dispatch-bound, and the number moves with host CPU availability rather than
    with the card. Measured on a 32-chip Wormhole Galaxy (j10glx02, 64 cores,
    2026-09-11): boltz2 read 0.951 structures/s with the box idle and 0.065
    structures/s -- 14.5x slower, same chip, same tree, same fixture -- with four
    other jobs live and a 1-minute load average of 202. A cell seeded under the
    second condition is not a slow baseline, it is a wrong one: it makes every
    honest re-run look like a 14x improvement.

    A single-tenant box (pc, qb1, qb2) sits far below 1.0 here even while running
    this gate, because the fold's own processes spend their time blocked on the
    device rather than runnable. The ratio is therefore about OTHER work on the
    host, which is what has to be recorded.
    """
    try:
        load1, load5, load15 = os.getloadavg()
    except OSError:
        return {"load1": None, "load5": None, "cpu_count": None, "ratio": None}
    cpus = os.cpu_count() or 1
    return {"load1": round(load1, 2), "load5": round(load5, 2), "cpu_count": cpus,
            "ratio": round(load1 / cpus, 3)}


#: A host with more runnable threads than cores was doing something else while the
#: measurement ran. Warn at that point; REFUSE to seed a baseline from it (see
#: ``_update_baselines``), because a gated run only misreads one verdict while a
#: seeded cell misreads every future one.
CONTENDED_RATIO = 1.0

# A chip whose clock never reached this during a measurement is clamped or latched (an
# in-place firmware upgrade once held a Blackhole arbiter at 800 MHz), and a timing taken
# there is an artifact of the clock. A busy Blackhole runs ~1350 MHz, a busy Wormhole Galaxy
# chip 1000. The peak is compared, not the median: a single-shot harness spends most of its
# wall loading the CLI with the chip idle (500 MHz on Wormhole), which says nothing.
MIN_AICLK = {"blackhole": 1200, "wormhole_b0": 950}


def hardware_of(card_type: str) -> str:
    """Architecture of a detect_card_type() key: Wormhole boards are n150/n300 and the
    tt-galaxy-wh-* Galaxy parts, everything else here is Blackhole (p150a, p300c, ...)."""
    return "wormhole_b0" if "-wh-" in card_type or card_type.startswith("n") else "blackhole"


def clock_during():
    """perf/clocksample.py's sampler, or a no-op one where the tree has no perf/."""
    try:
        sys.path.insert(0, str(REPO_ROOT))
        from perf.clocksample import during
        return during()
    except ImportError:
        import contextlib

        class _None(contextlib.nullcontext):
            def summary(self):
                return {}
        return _None()


def detect_stack() -> dict:
    """Driver and card-firmware identity for the boards this host has. Opens no device.

    Every baseline and every parity floor in this repo records host, cards, commit and date, and
    none of them record the stack they were measured under. That gap cost two release passes:
    qb1's p150a cards report a 13x10 Tensix grid on card firmware 19.8.1.0 and an 11x10 grid on
    19.15.0.0, ``detect_card_type`` keys the baseline on the board type alone, and the af2ig
    device floor recorded under the older firmware then read as an accuracy FAIL of the port
    under the newer one. A record that cannot say which stack it belongs to cannot be
    re-measured, so this goes beside the card key rather than into one gate's report.

    sysfs only -- ``/sys/module/tenstorrent/version`` for the driver, and the per-node
    ``tt_card_type``/``tt_fw_bundle_ver``/``tt_serial`` attributes for the boards -- so it is
    safe in the parent before any model loads, next to ``detect_card_type``. An unreadable value
    is recorded as None instead of dropped: a record made where sysfs is missing has to say so,
    or it reads as a record made on an unknown stack.
    """
    def _read(path: Path) -> str | None:
        try:
            return path.read_text().strip() or None
        except Exception:
            return None

    cards = {}
    for entry in Path("/sys/class/tenstorrent").glob("tenstorrent!*"):
        node = entry.name.rsplit("!", 1)[-1]
        cards[node] = {"card_type": _read(entry / "tt_card_type"),
                       "fw_bundle_ver": _read(entry / "tt_fw_bundle_ver"),
                       "serial": _read(entry / "tt_serial")}
    return {"tt_kmd": _read(Path("/sys/module/tenstorrent/version")),
            "cards": {k: cards[k] for k in sorted(cards, key=lambda s: (len(s), s))}}


def card_baselines(data: dict, card_type: str, machine_id: str | None = None) -> dict | None:
    """The resolved per-model baseline map for ``card_type`` on ``machine_id``,
    or None if this card type has no recorded baseline at all (the gate must
    fail loudly on that).

    Two-level lookup with backward-compatible fallback: a model's baseline is
    taken from ``cards.<card_type>.machines.<machine_id>.models.<model>`` if a
    machine-specific entry exists for the detected machine, otherwise from
    ``cards.<card_type>.models.<model>`` (today's shape). This guards
    within-card-type machine variance — e.g. qb1's p150a cards read ~30-36%
    slower than pc's p150a on the SAME models, so a baseline seeded on pc reads
    as a false regression on qb1 (and vice versa). A machine-specific entry
    overrides the card-level fallback per model, so a card type does NOT need a
    full per-machine block — only the models that actually differ per machine
    need one. If no machine-specific entry exists for the detected machine the
    gate falls back to the card-level block unchanged (today's behavior)."""
    cards = data.get("cards")
    if not cards and data.get("models"):
        # Legacy single-card file (pre per-card split) — treat it as one card so
        # an un-updated checkout still gates instead of crashing.
        return data["models"]
    entry = cards.get(card_type) if cards else None
    if not entry:
        return None
    card_models = entry.get("models", {})
    if not machine_id:
        return card_models
    machines = entry.get("machines")
    if not machines:
        return card_models
    m_entry = machines.get(machine_id)
    if not m_entry:
        return card_models
    machine_models = m_entry.get("models", {})
    if not machine_models:
        return card_models
    # Machine-specific overrides card-level per model; models only in the
    # card-level block fall through unchanged (backward-compatible fallback).
    return {**card_models, **machine_models}


def _version() -> str:
    import re
    txt = (REPO_ROOT / "pyproject.toml").read_text()
    m = re.search(r'^version\s*=\s*"([^"]+)"', txt, re.M)
    return m.group(1) if m else "unknown"


# ── in-process measurement (runs in a child subprocess, one device context) ─

def _boltz_conf_kwargs() -> tuple[dict, dict]:
    """Build Boltz-2's load-time conf_kwargs with the light perf protocol.

    Boltz-2 bakes recycling/sampling/diffusion_samples into the model at load
    (predict_args) rather than reading them from cfg at fold time, so they must
    be set here. Mirrors tt_bio/main.py's predict path; steering off (no
    potentials), kernels on, TT on, trace off."""
    _diffusion = {"step_scale": 1.5, "gamma_0": 0.8, "gamma_min": 1.0,
                  "noise_scale": 1.003, "rho": 7, "sigma_min": 0.0001, "sigma_max": 160.0,
                  "sigma_data": 16.0, "P_mean": -1.2, "P_std": 1.5,
                  "coordinate_augmentation": True, "alignment_reverse_diff": True,
                  "synchronize_sigmas": True}
    _pairformer = {"num_blocks": 64, "num_heads": 16, "dropout": 0.0, "v2": True}
    _msa = {"subsample_msa": False, "num_subsampled_msa": 1024, "use_paired_feature": True}
    predict_args = {"recycling_steps": RECYCLING_STEPS, "sampling_steps": SAMPLING_STEPS,
                    "diffusion_samples": DIFFUSION_SAMPLES, "max_parallel_samples": 1}
    steering = {"fk_steering": False, "physical_guidance_update": False,
                "contact_guidance_update": False, "num_particles": 3, "fk_lambda": 4.0,
                "fk_resampling_interval": 3, "num_gd_steps": 20}
    conf = dict(
        predict_args=predict_args, diffusion_process_args=_diffusion,
        pairformer_args=_pairformer, msa_args=_msa, steering_args=steering,
        use_kernels=True, use_tenstorrent=True, trace=False, diffusion_trace=False,
    )
    aff = dict(predict_args={**predict_args, "recycling_steps": 5, "max_parallel_samples": 1},
               diffusion_process_args=_diffusion, pairformer_args=_pairformer, msa_args=_msa,
               steering_args=steering, affinity_mw_correction=False, use_tenstorrent=True,
               trace=False, diffusion_trace=False)
    return conf, aff


def _build_cfg(model: str, spec: dict, struct_dir: Path, msa_dir: Path) -> dict:
    cfg = dict(
        # ``embed_model`` lets a SPECS key differ from the shipped model id it
        # loads (esmc-300m-single measures the esmc-300m model at batch_size 1;
        # the worker's load path only knows real model ids).
        model=spec.get("embed_model", model),
        fast=False,
        output_format="cif",
        recycling_steps=RECYCLING_STEPS,
        sampling_steps=SAMPLING_STEPS,
        diffusion_samples=DIFFUSION_SAMPLES,
        seed=0,
        trace=False,
        msa_dir=str(msa_dir),
        struct_dir=str(struct_dir),
        use_msa_server=False,
        msa_db_path=None,
        use_envdb=False,
        msa_endpoint=None,
        single_sequence=True,        # fold single-seq: no MSA, no network, deterministic
        msa_server_url="https://api.colabfold.com",
        msa_pairing_strategy="greedy",
        msa_server_username=None,
        msa_server_password=None,
        api_key_value=None,
        max_msa_seqs=8192,
        write_pae=False,
        write_pde=False,
        write_embeddings=False,
        method=None,
        # esmc embed fields (ignored by fold models)
        pool="mean",
        batch_size=spec.get("batch_size", 8),
        return_logits=False,
    )
    if model == "boltz2":
        cfg["conf_kwargs"], cfg["aff_kwargs"] = _boltz_conf_kwargs()
    return cfg


def _write_embed_fasta(path: Path, n_seqs: int) -> None:
    lines = []
    for i in range(n_seqs):
        lines.append(f">seq{i}|protein")
        lines.append(UBIQUITIN)
    path.write_text("\n".join(lines) + "\n")


def _log_tail(log_path: Path) -> str:
    """Last non-empty line of a subprocess log, for a one-line failure summary."""
    if not Path(log_path).exists():
        return ""
    lines = Path(log_path).read_text().strip().splitlines()
    return lines[-1] if lines else ""


def _run_cli(cmd: list[str], env: dict, log_path: Path, timeout: int, label: str) -> float:
    """Run a tt-bio CLI subprocess to completion, timed, with a hard wall-clock
    timeout, and return the wall-clock seconds.

    Spawns in its own session (``start_new_session``) so a timeout kills the
    WHOLE process tree via ``killpg`` — a ``tt-bio predict``/``gen`` fans out
    device workers, and a bare ``subprocess`` timeout would SIGKILL only the
    launcher and orphan those workers still holding the card (wedging every later
    leg). Raises ``RuntimeError`` (with the log tail) on a non-zero exit or a
    timeout so the caller records a measurement FAILURE — the standing gate rule:
    no leg hangs forever on a flaky dependency; a timeout is a gate failure, never
    a silent skip."""
    import signal
    t0 = time.perf_counter()
    with open(log_path, "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
        try:
            rc = proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            except Exception:
                proc.kill()
            proc.wait()
            wall = time.perf_counter() - t0
            raise RuntimeError(
                f"{label} exceeded {timeout}s timeout (killed after {wall:.0f}s) — "
                f"treat as a measurement failure / possible device wedge")
    wall = time.perf_counter() - t0
    if rc != 0:
        raise RuntimeError(f"{label} exited {rc} after {wall:.0f}s: {_log_tail(log_path)}")
    return wall


def _time_single_shot(make_cmd, env: dict, work: Path, timeout: int,
                      label: str) -> tuple[float, list[float]]:
    """Run a single-shot leg's CLI SINGLE_SHOT_REPEAT times back-to-back and
    return (median wall, sorted walls).

    ``make_cmd(rep)`` must return (cmd, log_path) with a FRESH output directory
    per rep — reusing one would let a pipeline's own resume/abort logic
    short-circuit reps 2..N on rep 1's outputs and measure the wrong thing.
    See SINGLE_SHOT_REPEAT for why the median of these reps, not one draw, is
    the gated number."""
    walls = []
    for rep in range(SINGLE_SHOT_REPEAT):
        cmd, log_path = make_cmd(rep)
        walls.append(_run_cli(cmd, env, log_path, timeout,
                              f"{label} rep {rep + 1}/{SINGLE_SHOT_REPEAT}"))
    walls.sort()
    return walls[len(walls) // 2], walls


def _measure_gen(model: str, spec: dict, out_path: Path) -> dict:
    """Time ``tt-bio design --model boltzgen`` end-to-end, SINGLE_SHOT_REPEAT
    times, and write a JSON result gating the median wall-clock.

    BoltzGen is a *design* pipeline, not a fold loop: it has no warm steady-state
    ``predict_one`` to repeat. So this leg spawns the shipping design CLI as a
    subprocess (the pipeline owns its own device lifecycle — no device is
    opened in this measure process) and times the full design + inverse-fold +
    refold + analysis + filter pipeline on the canonical binder fixture. The
    gated metric is ``designs/s = num_designs / median wall-clock`` over
    SINGLE_SHOT_REPEAT back-to-back runs — one draw of this pipeline has a
    measured ±20-30% noise floor (see the module docstring's threshold
    section), so the median, not a single run, is what the gate compares.

    Each rep's first design absorbs first-kernel compile (disk-cached across
    processes after first contact) and model load, so ``designs/s`` remains a
    conservative (cold-inflated) warm-throughput proxy. The cold fraction is
    stable across releases, so a dispatch/throughput regression still shows up
    as a higher wall-clock in every rep. Reuses the SAME fixture/protocol the
    designability accuracy leg runs (``examples/binder.yaml``,
    ``protein-anything``) — no new fixture invented.
    """
    spec_path = BINDER
    if not spec_path.exists():
        raise FileNotFoundError(f"missing gen fixture {spec_path}")
    n = spec["num_designs"]
    protocol = spec["protocol"]
    work = Path(tempfile.mkdtemp(prefix=f"perf-{model}-"))
    # The unified design command's --devices takes physical card ids (not a
    # count) — same convention as the rfd3 leg below.
    visible = (os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")

    def make_cmd(rep: int):
        cmd = [
            sys.executable, "-m", "tt_bio.main", "design", str(spec_path),
            "--model", "boltzgen",
            "--out_dir", str(work / f"gen-rep{rep}"),
            "--num_designs", str(n),
            "--protocol", protocol,
            "--devices", visible,
            "--budget", str(n),
            "--debug",  # headless: no Rich live view, no-op reporter
        ]
        return cmd, work / f"gen-rep{rep}.log"

    env = dict(os.environ)
    pp = str(REPO_ROOT)
    env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TT_VISIBLE_DEVICES", "0")
    env.setdefault("TT_METAL_LOGGER_LEVEL", "FATAL")
    env.setdefault("LOGURU_LEVEL", "WARNING")
    wall, walls = _time_single_shot(make_cmd, env, work, GEN_TIMEOUT_S,
                                    f"design boltzgen [{model}]")
    throughput = n / wall
    latency_ms = wall / n * 1000.0
    card = detect_card_type()
    result = dict(
        model=model,
        kind=spec["kind"],
        unit=spec["unit"],
        direction=spec["direction"],
        hardware=hardware_of(card),
        card_type=card,
        throughput=round(throughput, 6),
        latency_ms=round(latency_ms, 2),
        median_s=round(wall, 4),
        times_s=[round(w, 4) for w in walls],
        load_s=0.0,
        warmup=0,
        repeat=SINGLE_SHOT_REPEAT,
        # protein-anything production defaults (design 500 / refold 200 steps,
        # recycling 3) — informational; the perf leg does not override them.
        sampling_steps=500,
        diffusion_samples=1,
        recycling_steps=3,
        num_designs=n,
        protocol=protocol,
        input=f"{spec_path.name} ({protocol}, {n} designs)",
        tt_bio_version=_version(),
        date=date.today().isoformat(),
    )
    out_path.write_text(json.dumps(result))
    print(f"[{model}] {result['throughput']} {spec['unit']}  "
          f"({latency_ms:.0f} ms/design, median wall {wall:.0f}s, "
          f"reps {[f'{w:.0f}' for w in walls]}s)", file=sys.stderr)
    shutil.rmtree(work, ignore_errors=True)
    return result


def _measure_design(model: str, spec: dict, out_path: Path) -> dict:
    """Time one ``tt-bio design`` model end-to-end, SINGLE_SHOT_REPEAT times, and
    write a JSON result gating the median wall-clock.

    A design-verb model (like BoltzGen) is a pipeline, not a fold loop: it has no
    warm steady-state ``predict_one`` to repeat. So this leg spawns the shipping
    ``tt-bio design`` CLI as a subprocess (the pipeline owns its own device
    lifecycle -- no device is opened in this measure process) and times one
    end-to-end run: for rfd3, featurize -> on-device TokenInitializer -> EDM
    sampler -> CIF write; for pxdesign, host featurize -> conditioning distogram
    -> on-device diffusion sampler -> CIF write. The gated metric is ``designs/s
    = num_designs / median wall-clock`` over SINGLE_SHOT_REPEAT back-to-back runs
    -- one draw of a host-heavy pipeline swings wildly (a -21.6% draw under CPU
    contention and a +17% outlier seed are both on record, see the module
    docstring's threshold section), so the median, not a single run, is what the
    gate compares.

    ``tt-bio design`` is one command over several models whose options are
    model-scoped, so the fixture, the extra flags and the input label come from
    the spec rather than from a fixed rfd3-shaped list: rfd3 takes ``--from_pdb``
    / ``--num_timesteps`` and fans across ``--devices``, pxdesign takes
    ``--n_step`` and prints a "does not use --devices" warning if it is handed
    one. Each fixture is the one that model's parity/accuracy legs already run --
    rfd3's IAI motif-scaffold spec (I40/L419), pxdesign's PD-L1 quick-start target
    -- so no fixture is invented here. ``{card}`` in a flag expands to the pinned
    card id and any other ``{key}`` to that key of the spec.

    Each rep absorbs first-kernel compile (disk-cached across processes after
    first contact) and model load, so ``designs/s`` remains a conservative
    (cold-inflated) warm-throughput proxy -- same character as the boltzgen leg.
    The cold fraction is stable across releases, so a dispatch/throughput
    regression still shows up as a higher wall-clock in every rep. Both legs run
    the shipped CLI default step count (rfd3 4 timesteps, pxdesign 400 steps),
    not a production-quality setting.
    """
    spec_path = REPO_ROOT / spec["fixture"]
    if not spec_path.exists():
        raise FileNotFoundError(f"missing design fixture {spec_path}")
    n = spec["num_designs"]
    work = Path(tempfile.mkdtemp(prefix=f"perf-{model}-"))
    # The design command's --devices takes physical card ids (not a count), so a
    # hardcoded "1" fails on single-card hosts (pc has only id 0). Derive the id
    # from TT_VISIBLE_DEVICES (default 0) -- the same convention detect_card_type
    # uses -- so the leg runs on whichever card the caller pinned.
    visible = (os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0].strip() or "0")
    fmt = dict(spec, card=visible)
    flags = [str(f).format(**fmt) for f in spec["cli_flags"]]

    def make_cmd(rep: int):
        cmd = [
            sys.executable, "-m", "tt_bio.main", "design", str(spec_path),
            "--model", model,
            "--out_dir", str(work / f"design-rep{rep}"),
            "--num_designs", str(n),
            *flags,
        ]
        return cmd, work / f"design-rep{rep}.log"

    env = dict(os.environ)
    pp = str(REPO_ROOT)
    env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TT_VISIBLE_DEVICES", "0")
    env.setdefault("TT_METAL_LOGGER_LEVEL", "FATAL")
    env.setdefault("LOGURU_LEVEL", "WARNING")
    wall, walls = _time_single_shot(make_cmd, env, work, DESIGN_TIMEOUT_S,
                                    f"design [{model}]")
    throughput = n / wall
    latency_ms = wall / n * 1000.0
    card = detect_card_type()
    result = dict(
        model=model,
        kind=spec["kind"],
        unit=spec["unit"],
        direction=spec["direction"],
        hardware=hardware_of(card),
        card_type=card,
        throughput=round(throughput, 6),
        latency_ms=round(latency_ms, 2),
        median_s=round(wall, 4),
        times_s=[round(w, 4) for w in walls],
        load_s=0.0,
        warmup=0,
        repeat=SINGLE_SHOT_REPEAT,
        num_timesteps=spec.get("num_timesteps"),
        n_step=spec.get("n_step"),
        num_designs=n,
        input=f"{spec_path.name} ({spec['input_label'].format(**fmt)})",
        tt_bio_version=_version(),
        date=date.today().isoformat(),
    )
    out_path.write_text(json.dumps(result))
    print(f"[{model}] {result['throughput']} {spec['unit']}  "
          f"({latency_ms:.0f} ms/design, median wall {wall:.0f}s, "
          f"reps {[f'{w:.0f}' for w in walls]}s)", file=sys.stderr)
    shutil.rmtree(work, ignore_errors=True)
    return result


def _measure_affinity(model: str, spec: dict, out_path: Path) -> dict:
    """Time one ``tt-bio predict`` affinity-mode call end-to-end and write a JSON
    result.

    Boltz-2's binding-affinity mode (README "Binding Affinity Prediction") is a
    real customer-facing CLI path that had no perf-gate coverage. It is a heavier
    runtime shape than a structure fold: it folds the complex (conf model) AND
    re-runs the affinity model's own 64-block trunk + AtomDiffusion + affinity
    heads from a separate boltz2_aff.ckpt. There is no warm steady-state
    ``predict_one`` loop to repeat (one target = fold-once + predict-affinity-once),
    so this leg mirrors the gen leg: SINGLE_SHOT_REPEAT back-to-back end-to-end
    ``tt-bio predict`` subprocess runs (the CLI owns its device lifecycle; no
    device is opened in this measure process), each timed wall-to-wall. The
    gated metric is ``affinities/s = 1 / median wall-clock`` — one draw of this
    host-fp32-dominated pipeline false-alarmed at -40.7% on an unchanged tree
    (2026-08-14, pc), so the median, not a single run, is what the gate compares.

    Each rep's first-kernel compile (disk-cached across processes after first
    contact) and model load are included in its timed region, so
    ``affinities/s`` remains a conservative (cold-inflated) warm-throughput
    proxy; the cold fraction is stable across releases, so a dispatch/throughput
    regression still shows up as a higher wall-clock in every rep. Uses the SAME
    FKBP12+SB3 fixture the
    affinity accuracy leg (docs/implementation-parity.md) folds, with a light sampling
    protocol (1 structure recycle / 10 structure steps / 1 structure sample +
    10 affinity steps / 1 affinity sample) so the gate stays in minutes while
    exercising the full affinity path. The shipped-default precision gates
    (BOLTZ2_AFFINITY_FP32_HOST=1, BOLTZ2_AFFINITY_DIFFUSION_FP32_HOST=0) are left
    at their defaults (no env overrides) so the timed call matches the shipped
    config; the affinity trunk is fp32 on device and has no flag.
    """
    spec_path = AFFINITY
    if not spec_path.exists():
        raise FileNotFoundError(f"missing affinity fixture {spec_path}")
    work = Path(tempfile.mkdtemp(prefix=f"perf-{model}-"))

    def make_cmd(rep: int):
        cmd = [
            sys.executable, "-m", "tt_bio.main", "predict", str(spec_path),
            "--model", "boltz2",
            "--single_sequence",
            "--override",
            "--affinity_mw_correction",
            "--debug",  # NullDisplay: headless, no Rich TTY
            "--recycling_steps", str(RECYCLING_STEPS),
            "--sampling_steps", str(SAMPLING_STEPS),
            "--diffusion_samples", str(DIFFUSION_SAMPLES),
            "--sampling_steps_affinity", str(SAMPLING_STEPS),
            "--diffusion_samples_affinity", str(DIFFUSION_SAMPLES),
            "--out_dir", str(work / f"out-rep{rep}"),
        ]
        return cmd, work / f"affinity-rep{rep}.log"

    def make_nesso_cmd(rep: int):
        # nesso1 answers the same question through a different verb: no fold, no
        # diffusion, so none of the sampling knobs above apply. Everything is left at
        # the shipped CLI default (bf16 trunk, 5 recycles, 256-token crop budget) so
        # the cell measures what a user gets.
        cmd = [
            sys.executable, "-m", "tt_bio.main", "affinity", str(spec_path),
            "--model", "nesso1",
            "--out_dir", str(work / f"out-rep{rep}"),
        ]
        return cmd, work / f"affinity-rep{rep}.log"

    env = dict(os.environ)
    pp = str(REPO_ROOT)
    # REPO_ROOT goes FIRST on the child's PYTHONPATH so the timed CLI measures this tree, which is
    # the whole point of the gate. It also means this script cannot be used as a cross-version A/B
    # harness: running it under a venv that has some other tt-bio installed swaps the dependencies
    # and not the code, because the child still imports tt_bio from here. That silently reads as
    # "the two versions measure the same". To compare releases, invoke each venv's own `tt-bio`
    # console script from a cwd with no tt_bio/ in it, no PYTHONPATH set, and record
    # tt_bio.__file__ per arm.
    env["PYTHONPATH"] = pp + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("TT_VISIBLE_DEVICES", "0")
    env.setdefault("TT_METAL_LOGGER_LEVEL", "FATAL")
    env.setdefault("LOGURU_LEVEL", "WARNING")
    wall, walls = _time_single_shot(
        make_nesso_cmd if model == "nesso1" else make_cmd, env, work,
        MEASURE_TIMEOUT_S, f"affinity {'screen' if model == 'nesso1' else 'predict'} [{model}]")
    throughput = 1.0 / wall
    latency_ms = wall * 1000.0
    card = detect_card_type()
    result = dict(
        model=model,
        kind=spec["kind"],
        unit=spec["unit"],
        direction=spec["direction"],
        hardware=hardware_of(card),
        card_type=card,
        throughput=round(throughput, 6),
        latency_ms=round(latency_ms, 2),
        median_s=round(wall, 4),
        times_s=[round(w, 4) for w in walls],
        load_s=0.0,
        warmup=0,
        repeat=SINGLE_SHOT_REPEAT,
        tt_bio_version=_version(),
        date=date.today().isoformat(),
    )
    if model == "nesso1":
        result["input"] = f"{spec_path.name} (FKBP12+SB3, L107, bf16 trunk, CLI defaults)"
    else:
        result.update(
            sampling_steps=SAMPLING_STEPS,
            diffusion_samples=DIFFUSION_SAMPLES,
            recycling_steps=RECYCLING_STEPS,
            sampling_steps_affinity=SAMPLING_STEPS,
            diffusion_samples_affinity=DIFFUSION_SAMPLES,
            input=f"{spec_path.name} (FKBP12+SB3, L107, single-seq, affinity mode)",
        )
    out_path.write_text(json.dumps(result))
    print(f"[{model}] {result['throughput']} {spec['unit']}  "
          f"({latency_ms:.0f} ms/call, median wall {wall:.0f}s, "
          f"reps {[f'{w:.0f}' for w in walls]}s)", file=sys.stderr)
    shutil.rmtree(work, ignore_errors=True)
    return result


def measure(model: str, out_path: Path) -> dict:
    """Load one model, warmup, time REPEAT folds, write a JSON result to out_path.

    Runs in its own subprocess (see _run_measure) so each model gets a fresh
    device context — model weights are released cleanly and we avoid the
    cross-model device-reopen path that the worker loop deliberately never takes.
    """
    spec = SPECS[model]
    if spec["kind"] == "gen":
        return _measure_gen(model, spec, out_path)
    if spec["kind"] == "design":
        return _measure_design(model, spec, out_path)
    if spec["kind"] == "affinity":
        return _measure_affinity(model, spec, out_path)
    if model.startswith("saprot"):
        return _measure_saprot_embed(model, spec, out_path)
    import torch  # noqa: F401  — imported by worker anyway; sets grad off below
    torch.set_grad_enabled(False)
    from tt_bio.tenstorrent import get_device, arch_name, cleanup
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio import esmfold2 as _E
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor

    _noop = lambda *a, **k: None
    _E.set_progress(_noop)

    # A lone P300 Blackhole chip is a custom topology: ttnn refuses to open it
    # without a 1x1 mesh-graph descriptor. The predict/embed CLIs set this per
    # worker — mirror them here so a direct get_device() works on a P300 box.
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    # Open the chip once for this process. Legs whose shipped path uses ttnn
    # trace capture (esmc-300m-single) must reserve the trace region HERE —
    # get_device caches the first open, so a later load_esmc cannot add one.
    get_device(trace=spec.get("trace"))
    hw = arch_name()
    card = detect_card_type()

    work = Path(tempfile.mkdtemp(prefix=f"perf-{model}-"))
    struct_dir = work / "out"
    msa_dir = work / "msa"
    struct_dir.mkdir(parents=True, exist_ok=True)
    msa_dir.mkdir(parents=True, exist_ok=True)

    if spec["kind"] == "fold":
        # TRPCAGE for every model that folds a chain list. af2ig does not: its input is a
        # designed complex (a structure plus the binder's sequence), so it names its own
        # fixture rather than being left uncovered -- a shared input is not a requirement,
        # a committed one is.
        input_path = Path(spec.get("input") or TRPCAGE)
        if not input_path.exists():
            raise FileNotFoundError(f"missing fold input {input_path}")
    else:
        input_path = work / "embed.fasta"
        _write_embed_fasta(input_path, spec["n_seqs"])

    cfg = _build_cfg(model, spec, struct_dir, msa_dir)
    _ensure_local_artifacts(cfg)

    state = _WorkerState("tenstorrent")
    t_load = time.perf_counter()
    state.load_model(cfg)
    load_s = time.perf_counter() - t_load
    state.bind_run("perf", cfg)
    state.pfn = _noop
    if cfg["model"] == "boltz2":
        state.model.progress_fn = _noop

    job_cfg = dict(cfg)

    def one_fold():
        job_cfg["struct_dir"] = str(struct_dir)
        # wipe between calls so saving stays inside the timed region but never
        # short-circuits on a stale output (predict_one overwrites anyway)
        for p in struct_dir.glob("*"):
            shutil.rmtree(p) if p.is_dir() else p.unlink()   # mol1 writes an upstream_layout/ dir
        t0 = time.perf_counter()
        metrics, _best, _feats = state.predict_one(input_path, job_cfg)
        return time.perf_counter() - t0

    # warmup — absorbs first-kernel compile; never timed
    for _ in range(WARMUP):
        one_fold()

    times = []
    for _ in range(REPEAT):
        times.append(one_fold())

    times.sort()
    median = times[len(times) // 2]
    if spec["kind"] == "fold":
        throughput = 1.0 / median               # structures/s (one structure per fold)
        latency_ms = median * 1000.0
    else:
        n = spec["n_seqs"]
        throughput = n / median                 # seq/s (one batched forward per call)
        latency_ms = median * 1000.0

    result = dict(
        model=model,
        kind=spec["kind"],
        unit=spec["unit"],
        direction=spec["direction"],
        hardware=hw,
        card_type=card,
        throughput=round(throughput, 6),
        latency_ms=round(latency_ms, 2),
        median_s=round(median, 4),
        times_s=[round(t, 4) for t in times],
        load_s=round(load_s, 1),
        warmup=WARMUP,
        repeat=REPEAT,
        sampling_steps=SAMPLING_STEPS,
        diffusion_samples=DIFFUSION_SAMPLES,
        recycling_steps=RECYCLING_STEPS,
        input="trpcage (20 aa, single-seq)" if spec["kind"] == "fold"
              else f"{spec['n_seqs']}x ubiquitin (76 aa), batch {spec['batch_size']}",
        tt_bio_version=_version(),
        date=date.today().isoformat(),
    )
    out_path.write_text(json.dumps(result))
    print(f"[{model}] {result['throughput']} {spec['unit']}  "
          f"({latency_ms:.0f} ms/call, load {load_s:.0f}s)", file=sys.stderr)

    state.reset()
    cleanup()
    return result


def _measure_saprot_embed(model: str, spec: dict, out_path: Path) -> dict:
    """In-process warm-throughput measurement for SaProt embed (device-resident
    ESM-2 over the fused AA+Foldseek-3Di vocab).

    Mirrors the esmc-300m/600m embed leg (batch_size=8, n_seqs=8 ubiquitin,
    seq/s, warmup-then-time) but loads via tt_bio.saprot directly: the
    worker's embed path (_predict_embed_one) is ESMC-specific (it calls
    tt_bio.esmc.embed_sequences / load_sequences), and SaProt has its own
    loader / tokenizer / embed_sequences (see scripts/saprot_parity.py for
    the same direct-load pattern). Sequence-only mode (3Di="#"), so no foldseek
    dependency on the perf path. Same warm seq/s protocol as esmc embed, just a
    different loader — a dispatch/throughput regression on the SaProt load path
    can't ship silently.
    """
    import torch
    torch.set_grad_enabled(False)
    from tt_bio.tenstorrent import get_device, arch_name, cleanup
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor
    from tt_bio import saprot

    # P300 lone-chip workaround — must be set before the first get_device() call
    # (Saprot.from_pretrained opens the device in TorchWrapper.__init__).
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    get_device()
    hw = arch_name()
    card = detect_card_type()

    work = Path(tempfile.mkdtemp(prefix=f"perf-{model}-"))
    fasta = work / "embed.fasta"
    _write_embed_fasta(fasta, spec["n_seqs"])
    seqs = saprot.load_sequences_with_structure(str(fasta), None)

    t_load = time.perf_counter()
    m = saprot.load_saprot(model)
    load_s = time.perf_counter() - t_load

    def one_call():
        t0 = time.perf_counter()
        saprot.embed_sequences(m, seqs, pool="mean", batch_size=spec["batch_size"])
        return time.perf_counter() - t0

    for _ in range(WARMUP):
        one_call()
    times = [one_call() for _ in range(REPEAT)]
    times.sort()
    median = times[len(times) // 2]
    n = spec["n_seqs"]
    throughput = n / median                 # seq/s (one batched forward per call)
    latency_ms = median * 1000.0

    result = dict(
        model=model,
        kind=spec["kind"],
        unit=spec["unit"],
        direction=spec["direction"],
        hardware=hw,
        card_type=card,
        throughput=round(throughput, 6),
        latency_ms=round(latency_ms, 2),
        median_s=round(median, 4),
        times_s=[round(t, 4) for t in times],
        load_s=round(load_s, 1),
        warmup=WARMUP,
        repeat=REPEAT,
        sampling_steps=SAMPLING_STEPS,
        diffusion_samples=DIFFUSION_SAMPLES,
        recycling_steps=RECYCLING_STEPS,
        input=f"{spec['n_seqs']}x ubiquitin (76 aa), batch {spec['batch_size']}",
        tt_bio_version=_version(),
        date=date.today().isoformat(),
    )
    out_path.write_text(json.dumps(result))
    print(f"[{model}] {result['throughput']} {spec['unit']}  "
          f"({latency_ms:.0f} ms/call, load {load_s:.0f}s)", file=sys.stderr)

    cleanup()
    shutil.rmtree(work, ignore_errors=True)
    return result


# ── parent: spawn one subprocess per model, compare, report ────────────────

def _run_measure(model: str) -> dict | None:
    """Run the per-model measurement in a fresh subprocess (one device context).

    Each model gets its own process so model weights are released cleanly and we
    avoid the cross-model device-reopen path the worker loop deliberately never
    takes (see tt_bio/worker.py run_worker_loop)."""
    td = tempfile.mkdtemp(prefix="perf-out-")
    out = Path(td) / "result.json"
    cmd = [
        sys.executable, str(Path(__file__).resolve()), "--measure", model,
        "--out", str(out),
    ]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT) + (os.pathsep + env["PYTHONPATH"]
                                          if env.get("PYTHONPATH") else "")
    env.setdefault("TT_VISIBLE_DEVICES", "0")
    env.setdefault("TT_METAL_LOGGER_LEVEL", "FATAL")
    env.setdefault("LOGURU_LEVEL", "WARNING")
    # Parent-side backstop timeout: the inner CLI legs (gen/design/affinity)
    # already bound their own grandchild per rep, so this is the ceiling for the
    # in-process fold/embed child (which has no inner subprocess) plus a margin
    # over the single-shot legs' per-rep ceiling times SINGLE_SHOT_REPEAT.
    # start_new_session + killpg so a wedge reaps the whole tree,
    # not just the launcher (which would orphan device-holding workers).
    import signal
    kind = SPECS[model]["kind"]
    per_rep = GEN_TIMEOUT_S if kind == "gen" else MEASURE_TIMEOUT_S
    reps = SINGLE_SHOT_REPEAT if kind in ("gen", "design", "affinity") else 1
    timeout = per_rep * reps + 300
    load_before = sample_host_load()
    proc = subprocess.Popen(cmd, env=env, start_new_session=True)
    clk = clock_during()
    try:
        with clk:
            rc = proc.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            proc.kill()
        proc.wait()
        print(f"[{model}] measurement TIMED OUT after {timeout}s — killed the "
              f"process tree; treating as a gate failure (possible device wedge)",
              file=sys.stderr)
        return None
    if rc != 0 or not out.exists():
        print(f"[{model}] measurement FAILED (exit {rc})", file=sys.stderr)
        return None
    try:
        row = json.loads(out.read_text())
    except Exception as e:
        print(f"[{model}] failed to parse result: {e}", file=sys.stderr)
        return None
    # Sampled in the parent, not the child, so one place covers all five measurement
    # kinds. The 1-minute average read the instant the child exits covers the timed
    # region; the pre-launch sample is kept because it is the one the operator can act
    # on (a high ratio BEFORE the run means don't trust what follows).
    load_after = sample_host_load()
    ratios = [x for x in (load_before.get("ratio"), load_after.get("ratio")) if x is not None]
    row["host_load"] = {"before": load_before, "after": load_after,
                        "peak_ratio": max(ratios) if ratios else None}
    # The clock is sampled in this parent for the whole child, so it covers the timed
    # region; tt-smi reports the granted chip as index 0 under TT_VISIBLE_DEVICES.
    row["aiclk_mhz"] = clk.summary().get(0)
    top = (row["aiclk_mhz"] or {}).get("max")
    floor = MIN_AICLK.get(row.get("hardware"))
    if floor and top is not None and top < floor:
        row["clock_low"] = True
        print(f"[{model}] WARNING: AICLK peaked at {top} MHz during this measurement "
              f"(< {floor}). The clock sets the fold time, so this number describes the "
              f"clock arbiter, not the tree. Do not seed a baseline from it.", file=sys.stderr)
    peak = row["host_load"]["peak_ratio"]
    if peak is not None and peak > CONTENDED_RATIO:
        row["contended"] = True
        print(f"[{model}] WARNING: host load ratio {peak:.2f} (> {CONTENDED_RATIO:g}) "
              f"during this measurement -- {load_after.get('load1')} runnable threads on "
              f"{load_after.get('cpu_count')} cores. At 20 aa this gate is host-dispatch-"
              f"bound, so this number describes the host, not the card. Measured 14.5x on "
              f"a shared Galaxy. Do not seed a baseline from it.", file=sys.stderr)
    return row


def _delta_str(baseline: float, current: float, direction: str) -> tuple[float, str]:
    if direction == "higher":
        pct = (current - baseline) / baseline * 100.0
    else:
        pct = (baseline - current) / baseline * 100.0
    sign = "+" if pct >= 0 else ""
    return pct, f"{sign}{pct:.1f}%"


def _passes(baseline: float, current: float, direction: str, threshold: float) -> bool:
    pct, _ = _delta_str(baseline, current, direction)
    return pct >= -threshold


def _print_table(rows: list[dict], baselines: dict, card_type: str, machine_id: str,
                    threshold: float) -> bool:
    """Print the per-model comparison table. Returns True iff every row passes.

    Compares each model against the baseline resolved for ``card_type`` on
    ``machine_id`` — a P300c baseline must never be judged against a P150a run
    (the P150 is a smaller chip and would read as a false 20-34% regression),
    and a baseline seeded on one physical p150a (e.g. pc) must not be judged
    against a run on a different physical p150a (e.g. qb1, ~30-36% slower) —
    the machine-id layer under card type guards that within-type variance. If
    the detected card type has no baseline at all, every model reads NO BASELINE
    and the table fails (cmd_gate seeds a first baseline instead of calling this)."""
    all_pass = True
    bm = card_baselines(baselines, card_type, machine_id)
    have_card = bm is not None
    # The protocol suffix is per-row: fold/embed legs run WARMUP+REPEAT
    # in-process (warmup>0); the single-shot legs (gen/design/affinity) run
    # SINGLE_SHOT_REPEAT end-to-end CLI reps and gate the median (warmup=0).
    # Describe the protocol only when every row shares one, for the same reason as the
    # input line below: taking it from rows[0] labelled a full 16-leg run
    # "warm (2 warmup + 5 timed)" while boltzgen, rfd3 and boltz2-affinity had actually
    # run single-shot (warmup=0, median of SINGLE_SHOT_REPEAT end-to-end reps).
    def _protocol(r: dict) -> str:
        w, rep = r.get("warmup", WARMUP), r.get("repeat", REPEAT)
        return (f"warm ({w} warmup + {rep} timed)" if w
                else f"median of {rep} end-to-end runs")
    protocols = {_protocol(r) for r in rows} or {_protocol({})}   # empty table -> defaults
    warm_desc = protocols.pop() if len(protocols) == 1 else "per-model protocol"
    title = (f"PERF REGRESSION GATE — card {card_type} @ {machine_id} — "
             f"{', '.join(r['model'] for r in rows)}  "
             f"| threshold ±{threshold:.0f}%  | {warm_desc}")
    print(f"\n{'#' * 78}\n{title}\n{'#' * 78}")
    hdr = (f"{'model':<16}{'metric':<16}{'baseline':>11}{'current':>11}"
           f"{'delta':>10}{'verdict':>10}{'aiclk MHz':>11}")
    print(hdr)
    print("-" * len(hdr))
    unbacked: list[str] = []
    measure_failed: list[str] = []
    regressed: list[str] = []
    for r in rows:
        unit = r["unit"]
        if not have_card:
            cur = f"{r['throughput']:.4g}" if not r.get("failed") else "FAILED"
            print(f"{r['model']:<16}{unit:<16}{'(none)':>11}{cur:>11}{'n/a':>10}{'NO BASELINE':>10}")
            all_pass = False
            unbacked.append(r["model"])
            continue
        b = bm.get(r["model"])
        if b is None:
            cur = f"{r['throughput']:.4g}" if not r.get("failed") else "FAILED"
            print(f"{r['model']:<16}{unit:<16}{'(none)':>11}{cur:>11}{'n/a':>10}{'NO BASELINE':>10}")
            all_pass = False
            unbacked.append(r["model"])
            continue
        if r.get("failed"):
            print(f"{r['model']:<16}{unit:<16}{float(b['value']):>11.4g}{'FAILED':>11}{'n/a':>10}{'FAIL':>10}")
            all_pass = False
            measure_failed.append(r["model"])
            continue
        base = float(b["value"])
        pct, delta = _delta_str(base, r["throughput"], r["direction"])
        ok = _passes(base, r["throughput"], r["direction"], threshold)
        all_pass &= ok
        if not ok:
            regressed.append(r["model"])
        verdict = "PASS" if ok else "FAIL"
        clk = (r.get("aiclk_mhz") or {}).get("median", "unclocked")
        print(f"{r['model']:<16}{unit:<16}{base:>11.4g}{r['throughput']:>11.4g}"
              f"{delta:>10}{verdict:>10}{clk:>11}")
    print("-" * len(hdr))
    # card/machine/hardware/tt-bio really are table-wide (one host, one install), but the
    # input is not: folds read trpcage, esmc/saprot read batched ubiquitin, and boltzgen /
    # rfd3 / boltz2-affinity each carry their own spec. Printing rows[0]'s input as a
    # table-wide fact labelled a 16-model run "trpcage (20 aa, single-seq)", which is wrong
    # for 8 of them. Name it only when every row agrees.
    inputs = {r.get("input", "?") for r in rows}
    shown = inputs.pop() if len(inputs) == 1 else f"per-model ({len(inputs)} distinct)"
    print(f"  card: {card_type}  |  machine: {machine_id}  |  hardware: {rows[0].get('hardware', '?')}  "
          f"|  tt-bio {rows[0].get('tt_bio_version', '?')}  |  input: {shown}")
    if not have_card:
        msg = (f"GATE FAIL — no baseline recorded for card type '{card_type}' in "
               f"{BASELINE_FILE}. Seed it on a {card_type} "
               f"card with: python3 scripts/perf_regression.py --update-baseline "
               f"--note \"seed {card_type} baseline\"")
    elif all_pass:
        msg = "GATE PASS — no model regressed beyond ±{:.0f}%".format(threshold)
    else:
        # Name the actual cause. A model with no baseline for this machine is uncovered,
        # not slower, and reporting it as a regression sends the reader hunting for one.
        why = []
        if regressed:
            why.append(f"regressed beyond ±{threshold:.0f}%: {', '.join(regressed)}")
        if measure_failed:
            why.append(f"failed to measure: {', '.join(measure_failed)}")
        if unbacked:
            why.append(f"no baseline for {machine_id}, so uncovered: {', '.join(unbacked)}"
                       f" (seed with: python3 scripts/perf_regression.py --update-baseline"
                       f" {' '.join('--model ' + m for m in unbacked)} --note \"<why>\")")
        msg = "GATE FAIL — " + "; ".join(why)
    print(f"{'#' * 78}\n{msg}")
    return all_pass


def cmd_gate(args) -> int:
    _assert_full_model_coverage()
    models = args.model or DEFAULT_MODELS
    rows = []
    against = getattr(args, "against", None)
    ref_models = _reference_models(against) if against else ()
    for m in models:
        if m not in SPECS:
            sys.exit(f"unknown model {m!r}; choose from {', '.join(SPECS)}")
        if m in ref_models:   # a model the reference lacks is seeded from this run below
            _measure_reference(args, m)
        r = _run_measure(m)
        if r is None:
            # a measurement failure is itself a gate failure
            rows.append(dict(model=m, unit=SPECS[m]["unit"], direction=SPECS[m]["direction"],
                             throughput=0.0, hardware="?", tt_bio_version="?",
                             input="?", failed=True))
            continue
        r["failed"] = False
        rows.append(r)

    if args.update_baseline:
        return _update_baselines(rows, args)

    baselines = load_baselines()
    card_type = detect_card_type()
    machine_id = detect_machine_id()
    bm = card_baselines(baselines, card_type, machine_id)
    if not bm and not card_type.startswith("unknown"):
        return _seed_first(rows, args, card_type, machine_id)
    # A model new to SPECS has nothing to regress from on this machine either (mol1, 11-03).
    if new := [r for r in rows if bm and r["model"] not in bm and not r.get("failed")]:
        _seed_first(new, args, card_type, machine_id)
        baselines = load_baselines()
    # A regression read on a contended host or a clamped clock describes the host, not the
    # tree (_run_measure says so), yet grading it FAILed rel-2cca84e6a (protenix-v2, ratio
    # 4.04) and rel-15ddbdf54 (rfd3, 1.25) and each cut waited on a hand waiver. Measure
    # such a row once more and keep the better read: contention only ever slows a run.
    for i, r in enumerate(rows):
        b = (bm or {}).get(r["model"])
        if not b or r.get("failed") or not (r.get("contended") or r.get("clock_low")) or \
                _passes(float(b["value"]), r["throughput"], r["direction"], args.threshold):
            continue
        print(f"[{r['model']}] regressed on a contended read; measuring once more", file=sys.stderr)
        again = _run_measure(r["model"])
        base = float(b["value"])
        if again and _delta_str(base, again["throughput"], r["direction"])[0] > \
                _delta_str(base, r["throughput"], r["direction"])[0]:
            rows[i] = dict(again, failed=False)
    ok = _print_table(rows, baselines, card_type, machine_id, args.threshold)
    return 0 if ok else 1


def _seed_first(rows: list[dict], args, card_type: str, machine_id: str) -> int:
    """Nothing is recorded for this card type and machine, so nothing can have regressed:
    record this run as the first baseline. The contended and clamped-clock refusals guard
    against overwriting a good reference; here there is none, and a lent Galaxy pool chip is
    contended by design, so refusing would mean that card type never gets one. Each cell
    keeps its host_load and aiclk_mhz, and the note says how it was taken."""
    loaded = [r["model"] for r in rows if not r.get("failed") and (r.get("contended") or r.get("clock_low"))]
    note = (f"first {card_type} baseline on {machine_id}, recorded by the perf gate"
            + (f"; under host load or a low clock for {', '.join(loaded)}" if loaded else ""))
    args.note, args.allow_contended = note, True
    _update_baselines(rows, args)
    failed = [r["model"] for r in rows if r.get("failed")]
    print(f"{'#' * 78}\nGATE SEEDED — no baseline existed for {', '.join(r['model'] for r in rows)} "
          f"on {card_type} @ {machine_id}; "
          f"recorded {len(rows) - len(failed)} model(s) as the first one ({note})"
          + (f"; failed to measure: {', '.join(failed)}" if failed else ""))
    return 1 if failed else 0


def _update_baselines(rows: list[dict], args) -> int:
    if not args.note:
        sys.exit("--update-baseline requires --note \"<why this perf change is intended>\"")
    data = load_baselines()
    cards = data.setdefault("cards", {})
    card_type = detect_card_type()
    machine_id = detect_machine_id()
    entry = cards.setdefault(card_type, {})
    # Write to the machine-specific block (cards.<card_type>.machines.<machine_id>.models)
    # so a baseline is tagged with the physical machine that produced it — the gate
    # resolves a model's baseline from the machine block first and falls back to the
    # card-level ``models`` block if no machine-specific entry exists (see
    # ``card_baselines``). This guards within-card-type machine variance (e.g. qb1 vs
    # pc p150a, ~30-36% delta) without requiring every card type to carry a full
    # per-machine block.
    machines = entry.setdefault("machines", {})
    m_entry = machines.setdefault(machine_id, {})
    models = m_entry.setdefault("models", {})
    any_ok = False
    measured: set[str] = set()
    slow = [f"{r['model']} peak {r['aiclk_mhz']['max']} MHz" for r in rows
            if not r.get("failed") and r.get("clock_low")]
    if slow and not getattr(args, "allow_contended", False):
        sys.exit(f"REFUSING to seed a baseline: AICLK never reached its busy floor during "
                 f"{', '.join(slow)}. Reset the chip or wait for it to unclamp, or pass "
                 f"--allow-contended and say so in --note.")
    contended = [r["model"] for r in rows
                 if not r.get("failed") and r.get("contended")]
    if contended and not getattr(args, "allow_contended", False):
        peaks = ", ".join(f"{r['model']} ratio {r['host_load']['peak_ratio']:.2f}"
                          for r in rows if r.get("contended"))
        sys.exit(f"REFUSING to seed a baseline: {len(contended)} of {len(rows)} "
                 f"measurement(s) ran on a host with more runnable threads than cores "
                 f"({peaks}). This gate's 20 aa fixture is host-dispatch-bound, so a "
                 f"contended run records the host rather than the card -- measured 14.5x "
                 f"on a shared Wormhole Galaxy, larger than any real regression this "
                 f"threshold is meant to catch. Re-measure when the host is quiet, or "
                 f"pass --allow-contended and say so in --note.")
    for r in rows:
        if r.get("failed"):
            print(f"[{r['model']}] FAILED — not updating its baseline", file=sys.stderr)
            continue
        any_ok = True
        measured.add(r["model"])
        # The knob fields are provenance (the gate compares throughput only), and
        # they differ by kind: predict/affinity/gen carry sampling_steps/
        # diffusion_samples/recycling_steps, while the design kind carries
        # num_designs plus its own step knob (rfd3 num_timesteps, pxdesign
        # n_step). Use .get() so a kind that lacks a knob writes
        # None instead of KeyError-ing, and persist whichever design knobs exist.
        models[r["model"]] = dict(
            unit=r["unit"], direction=r["direction"], value=r["throughput"],
            latency_ms=r["latency_ms"], input=r["input"],
            sampling_steps=r.get("sampling_steps"), diffusion_samples=r.get("diffusion_samples"),
            recycling_steps=r.get("recycling_steps"),
            num_timesteps=r.get("num_timesteps"), n_step=r.get("n_step"),
            num_designs=r.get("num_designs"),
            warmup=r["warmup"], repeat=r["repeat"],
            hardware=r["hardware"], card_type=r.get("card_type", card_type),
            machine_id=machine_id, host_load=r.get("host_load"), aiclk_mhz=r.get("aiclk_mhz"),
            tt_bio_version=r["tt_bio_version"], date=r["date"], note=args.note,
        )
    # The machine block's own date/tt_bio_version/note describe the whole block, so
    # only a run that re-measured EVERY model in it may rewrite them. A --model rf3
    # update used to stamp rf3's note onto all 13 of qb1's models, which erased the
    # note recording that this block was reseeded on the pinned pip runtime -- the
    # one fact that tells the next operator not to seed under system python. Every
    # model entry above carries its own date/version/note, so a partial update needs
    # nothing here. Same defect as 8cb95a1f (one model's input labelling a
    # multi-model table), one file over.
    if measured and measured >= set(models):
        last = next(r for r in rows if not r.get("failed"))
        m_entry["date"] = last["date"]
        m_entry["tt_bio_version"] = last["tt_bio_version"]
        m_entry["note"] = args.note
    # Drop a legacy top-level "models" so the file is unambiguously per-card.
    data.pop("models", None)
    data["hardware"] = data.get("hardware", "blackhole")
    data["threshold_pct"] = args.threshold
    save_baselines(data)
    machine_names = {ct: sorted(ct_entry.get("machines", {})) for ct, ct_entry in cards.items()}
    machine_names = {ct: ms for ct, ms in machine_names.items() if ms}
    print(f"\nWrote {BASELINE_FILE}  "
          f"(card {card_type} @ {machine_id}: {len(models)} models; "
          f"{len(cards)} card type(s) recorded: {', '.join(sorted(cards))}; "
          f"machines: " +
          ", ".join(f"{ct}=[{', '.join(ms)}]" for ct, ms in machine_names.items()) + ")")
    print("Review the diff, then commit it with the change that justifies the new numbers.")
    return 0 if any_ok else 1


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", action="append", choices=list(SPECS),
                    help="Gate only this model (repeatable). Default: all shipped models.")
    ap.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD,
                    help=f"Regression %% allowed before FAIL (default {DEFAULT_THRESHOLD:g}).")
    ap.add_argument("--update-baseline", action="store_true",
                    help="Refresh docs/perf_baselines.json from these warm runs instead of "
                         "gating. Requires --note. Use for an INTENTIONAL perf change only.")
    ap.add_argument("--allow-contended", action="store_true",
                    help="Seed a baseline even though the host had more runnable threads "
                         "than cores while measuring. Records a host number, not a card "
                         "number; say why in --note.")
    ap.add_argument("--note", default=None,
                    help="Required with --update-baseline: why this perf change is intended.")
    ap.add_argument("--against", type=Path, default=None, metavar="TREE",
                    help="A/B in one session: measure TREE (a checkout of the last release) on "
                         "this card first, then gate against those numbers instead of the "
                         "committed cells, which can be months old.")
    # internal: the per-model in-process measurement subprocess
    ap.add_argument("--measure", metavar="MODEL", help=argparse.SUPPRESS)
    ap.add_argument("--out", type=Path, default=None, help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.measure:
        if args.measure not in SPECS:
            sys.exit(f"unknown model {args.measure!r}")
        if args.out is None:
            sys.exit("--out is required with --measure")
        try:
            measure(args.measure, args.out)
            return 0
        except Exception as e:
            import traceback
            traceback.print_exc()
            print(f"[{args.measure}] measurement error: {e}", file=sys.stderr)
            return 1

    return cmd_gate(args)


def _reference_env(tree: Path) -> dict:
    """This environment with the reference tree on PYTHONPATH in place of this one."""
    return {**os.environ, "PYTHONPATH": os.pathsep.join(
        [str(tree)] + [q for q in os.environ.get("PYTHONPATH", "").split(os.pathsep)
                       if q and Path(q).resolve() != REPO_ROOT.resolve()])}


def _reference_models(tree: Path) -> set:
    """The models the reference tree's perf_regression.py can measure (its SPECS)."""
    tree = tree.resolve()
    code = ("import importlib.util, json, sys; s = importlib.util.spec_from_file_location('ref', sys.argv[1]); "
            "m = importlib.util.module_from_spec(s); s.loader.exec_module(m); print(json.dumps(list(m.SPECS)))")
    p = subprocess.run([sys.executable, "-c", code, str(tree / "scripts" / "perf_regression.py")],
                       cwd=tree, env=_reference_env(tree), capture_output=True, text=True)
    if p.returncode:
        sys.exit(f"GATE FAIL — cannot read the A/B reference's models in {tree}: {p.stderr.strip()[-400:]}")
    return set(json.loads(p.stdout.strip().splitlines()[-1]))


def _measure_reference(args, model: str | None = None) -> None:
    """Run the reference tree's own perf_regression.py with --update-baseline on this card, in
    this session and interpreter, then point the gate at the file it wrote. Its numbers land in
    the reference tree's copy of docs/perf_baselines.json, never in this tree's.

    The gate calls this once per `model`, right before it measures the same model in this tree.
    Measuring the whole reference first put up to an hour between the two reads of a model, and on
    a shared Galaxy host the load moved in between: rel-a532ec9ac read 12 structure models 6 to
    16 % slow, three past the threshold, with the reference half at a load average of 7 and this
    tree's half at 40 on 64 cores. Back to back, both reads see the same host."""
    global BASELINE_FILE
    tree = args.against.resolve()
    argv = [sys.executable, str(tree / "scripts" / "perf_regression.py"), "--update-baseline",
            "--allow-contended", "--note", f"A/B reference for {REPO_ROOT}, same card and session"]
    for m in [model] if model else args.model or []:
        argv += ["--model", m]
    print(f"A/B reference: {tree}" + (f" ({model})" if model else ""), flush=True)
    # The reference is an older release whose save_baselines writes in place (v0.21.0 hit EACCES
    # on a deduplicated tree, gate rel-624358ec2): give it a private, writable copy first.
    ref_file = tree / "docs" / "perf_baselines.json"
    if ref_file.exists():
        _replace_text(ref_file, ref_file.read_text())
    rc = subprocess.run(argv, cwd=tree, env=_reference_env(tree)).returncode
    if rc:
        sys.exit(f"GATE FAIL — the A/B reference run in {tree} exited {rc}")
    BASELINE_FILE = tree / "docs" / "perf_baselines.json"


if __name__ == "__main__":
    sys.exit(main())
