# grade: s5 vs m0, normal mode

> Note (2026-12-17): this grade compares tree arms (`s5` vs `m0` = `origin/main`), so the 0.583 A deviation stands. The S5 timing A/Bs (-0.131 s, -0.084 s, 42 programs/step) toggled `atom_mod`, which `BH_LEVERS_NORMAL` already enables, so they priced v1+v2 against no `atom_mod` at all, not S5's marginal. S5's perf change was not merged: PR #65 shipped the same transformation as `atom_trans_gres`.

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, m0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0082 | 0.0250 |
| lddt_ca | 66 | 0.0018 | 0.0032 |
| tm | 66 | 0.0051 | 0.0091 |
| lrmsd | 66 | 0.9161 | 5.1402 |
| irmsd | 66 | 0.1526 | 1.6976 |
| plddt | 66 | 0.0023 | 0.0031 |
| iptm | 66 | 0.0282 | 0.0516 |
| top-pose CA RMSD (A) | 66 | 1.288 | 5.819 |

### PAIRED (s5 - m0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0009 | [-0.0092, +0.0100] | higher |
| lddt_ca | +0.0009 | [+0.0001, +0.0022] | higher |
| tm | -0.0020 | [-0.0069, +0.0015] | higher |
| lrmsd | -0.6492 | [-2.8406, +0.9749] | lower |
| irmsd | -0.4361 | [-1.5351, +0.3333] | lower |
| plddt | -0.0000 | [-0.0005, +0.0004] | higher |
| iptm | +0.0022 | [-0.0078, +0.0143] | higher |

Same-seed top-pose deviation s5 vs m0: median 0.583 A, max 21.262 A (n=44); A/A seed floor median 1.288 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): m0 24/44 = 54.5 %, s5 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.001, 9DBP +0.000, 9HL2 +0.001, 9LLG +0.001, 9LV4 +0.000, 9PCQ -0.000, 9TH6 -0.001, 9TY2 +0.000, 9W3L +0.001, 9W89 -0.000, 9W8A -0.000
Per-complex mean DockQ change: 28VJ +0.001, 9DBP -0.002, 9HL2 -0.041, 9LLG +0.026, 9LV4 +0.005, 9PCQ -0.004, 9TH6 +0.003, 9TY2 -0.001, 9W3L +0.024, 9W89 -0.001, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 104 21.26 A, 9TH6 seed 102 20.11 A, 9W8A seed 104 18.51 A

### VERDICT blackhole: PASS

## No ground truth: s5 vs m0 top pose, same seed (A/A = m0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.016 | 0.780 | 4 | 1.066 / 18.245 | 0.955 / 0.755 | 0.782 | 0.955 | -0.0000 | 0 |

SUMMARY: blackhole PASS
