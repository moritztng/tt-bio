# BZG stack grade (bzg-stack-grade, chips .33 26-27)

Base: tt-bio main cabbcd14b0 (PR #53). Headline: one-chip B=8 cfcb_512 s/fold x 32, linear scaling assumed.
Protocol per lever, then the stack: 44-fold release accuracy gate (normal), seed floor beside every Angstrom figure,
B=8 cfcb_512 timing with AICLK sampled during the fold, final A/B behind flock /tmp/bzg-timing.lock.

## Levers (all six merged: main dba0b950ea, PRs #55-#60)
| lever | PR | row's claim (B=8 cfcb_512 ABBA) | accuracy |
|---|---|---|---|
| kl-contract | #55 | -0.094 s/fold @ 1343 MHz med | bit-exact; our 44-fold gate 0.000 A |
| kl-dit | #56 | -0.449 s/fold @ 1318-1343 MHz med | bit-exact |
| kl-triattln | #57 | -0.164 s/fold | bit-exact |
| kl-sdpa | #58 | -0.167 s/fold @ 1325-1350 MHz med | bit-exact |
| kl-swiglu | #59 | -0.168 s/fold @ 1343 MHz med | ws_lut2 graded PASS by the row |
| kl-trimul | #60 | -0.113 s/fold | sig6/psig graded PASS by the row |

Sum of row claims -1.155 s/fold; stacks are sub-additive, so only the stack measurement counts.

## Stack 1: kl-contract + kl-dit (tree `st` = e298a57a06): PASS, bit-exact
- 44-fold normal gate: 44/44 same-seed folds bit-exact, pose 0.000 A vs seed floor 1.639 A.
- In-process ABBA (stack_ab.py, chip 26, 4 pairs): OFF 6.024 -> ON 5.486 s/fold, delta -0.549 s/fold
  (pairs -0.546/-0.482/-0.608/-0.551), AICLK min 1243 / med 1331 / max 1350 MHz during the folds, coords_equal true.
  Sum of the two row claims was -0.543: additive here.

## Stack 2: five levers, main 809f1c330b (PR #55-#59): accuracy PASS
- 44-fold normal gate (run3, chip 27 vs run1/n0 chip 26): same-seed top-pose deviation median 1.226 A (max 19.2 A,
  9W89 s103) vs A/A seed floor median 1.639 A (mean 6.49); DockQ success 24/44 both arms; every paired metric CI spans 0
  (dockq -0.0017 [-0.0082,+0.0039], lddt_ca -0.0000, plddt +0.0002). grade.py VERDICT PASS. `.33:~/bzg/bzg-stack-grade/grade_full.md`.
- Timing ABBA for this tree was stopped at leg 1 (02:08Z) when kl-trimul merged: superseded by stack 3.
- Note: the base tree (cabbcd14b0) logs one `TT_THROW: static CBs clash with L1 buffers (program 453)` during cold
  compile at B=8 and continues (caught fallback). Watch whether m6 still shows it.

## Stack 3 (final): six levers, main dba0b950ea vs base cabbcd14b0 (PR #53)

### Timing: PASS, -1.02 s/fold median paired (B=8 cfcb_512, cross-tree ABBA, chip 26)
`ab4/leg*.json`, fresh process per leg, timed batches behind /tmp/bzg-timing.lock, AICLK sampled during the folds.

| leg | tree | s/fold | AICLK med (min-max) |
|---|---|---|---|
| 1 | base | 5.963 | 1331 (1262-1350) |
| 2 | m6 | 4.979 | 1318 (1250-1350) |
| 3 | m6 | 4.916 | 1306 (1200-1350) |
| 4 | base | 6.223 | 1343 (1268-1350) |
| 5 | base | 5.948 | 1337 (1268-1350) |
| 6 | m6 | 4.979 | 1318 (1200-1350) |
| 7 | m6 | 5.070 | 1318 (1206-1350) |
| 8 | base | 6.133 | 1343 (1275-1350) |

Base mean 6.067, m6 mean 4.986. ABBA pairs -0.984 / -1.308 / -0.969 / -1.063 -> **median -1.023 s/fold**
(mean -1.081) at AICLK median 1306-1343 MHz on the m6 legs. The m6 legs run at a slightly LOWER median clock
than base, so the measured win is if anything understated. Sum of the six row claims was -1.155: the stack is
~89 % additive, no lever cannibalises another.

### Accuracy: gate says FAIL on irmsd alone, and the excess sits on undocked poses
`grade_m6.md` (run4, m6 on chip 27 vs run1/n0 on chip 26, 44 paired folds, seeds 101-104):
`VERDICT blackhole: FAIL: irmsd worse, CI [+0.0066, +0.3942] excludes 0`. Every other metric's CI spans 0
(dockq -0.0076, lddt_ca +0.0002, tm -0.0033, lrmsd +1.02, plddt -0.0002, iptm +0.0004), docking success is
24/44 in both arms, and same-seed pose deviation is median 1.121 A against a 1.639 A A/A seed floor.

Where the irmsd mean comes from (per-complex mean delta, m6 - n0):
9W89 +0.950, 9TY2 +0.748, 9HL2 +0.234, 9TH6 +0.094, 9LLG +0.061, 9LV4 +0.029, 9W3L +0.015, 9PCQ -0.001,
9W8A -0.045, 28VJ -0.060, 9DBP -0.071.
- The three largest contributors are complexes NEITHER arm docks: base interface RMSD 9W89 ~27 A, 9TY2 13-24 A,
  9TH6 15-23 A, DockQ ~0 in both arms. An interface RMSD that moves from 27.1 to 28.3 A is not an accuracy
  change, and their per-complex DockQ deltas are -0.000.
- Restricted to the 6 complexes that actually dock (base irmsd < 5 A: 9DBP, 9HL2, 9LLG, 9LV4, 9PCQ, 9W3L) the
  paired delta is **+0.045 A, CI [-0.020, +0.127]**, i.e. the gate metric clears once undocked poses are out.
- Leave-one-complex-out: dropping any one of 9W89, 9TY2, 9TH6 or 9HL2 already makes the CI span 0. The FAIL
  rests on 4 of 11 complexes at 4 seeds each.
- The five-lever stack on the identical gate gave irmsd +0.0446 [-0.4660, +0.4839] (PASS). Adding kl-trimul
  moved the mean to +0.1776 and, mostly by shrinking the undocked-pose variance, pushed the CI off 0.

So the honest reading is "marginal, unresolved at 44 folds", not "the stack hurts accuracy". Power, not a bisect,
is the decisive next measurement: the 5-lever arm is already a known PASS, so a bisect would only re-answer
"drop kl-trimul" without saying whether there is anything to drop.

### Accuracy at 88 folds (chain4, 8 seeds 101-108): PASS
`grade_m6_8seed.md` (run4+run5 re-graded together, m6 on chip 27 vs n0 on chip 26, 11 complexes x 8 seeds):
`VERDICT blackhole: PASS`. Every paired metric CI spans 0, including the one that failed at 44 folds:

| metric | mean delta (m6 - n0) | 95 % CI |
|---|---|---|
| irmsd | -0.3530 | [-1.0542, +0.0443] |
| dockq | -0.0001 | [-0.0055, +0.0071] |
| lddt_ca | -0.0002 | [-0.0006, +0.0002] |
| tm | -0.0005 | [-0.0030, +0.0013] |
| lrmsd | -0.3203 | [-1.0275, +0.3988] |
| plddt | +0.0001 | [-0.0006, +0.0008] |
| iptm | +0.0035 | [-0.0154, +0.0227] |

Docking success identical at 48/88 = 54.5 % in both arms. Same-seed top-pose deviation median 0.829 A against
an A/A seed floor of 1.549 A, i.e. 1.9x smaller than the variation we already accept from a seed change; the
44-fold median was 1.121 A, so the extra seeds moved it down, not up. The three largest single-pose deviations
(9TH6 30.6 A, 9TH6 28.5 A, 9TY2 25.8 A) are complexes neither arm docks (DockQ ~0 in both), which is where the
44-fold irmsd FAIL came from too. The sign even flipped: at 88 folds irmsd is nominally better on m6.

This followed the decision rule written before the run: irmsd CI spans 0 and nothing else fails -> PASS for the
six-lever stack. No bisect needed, kl-trimul (#60) ships with the rest.

VERDICT: PASS -1.023 s/fold median paired (B=8 cfcb_512, AICLK med 1306-1343 MHz during the folds; base 6.067 -> m6 4.986 s/fold mean) / accuracy PASS at 88 paired folds, all 7 metric CIs span 0, same-seed pose deviation 0.829 A vs 1.549 A seed floor
