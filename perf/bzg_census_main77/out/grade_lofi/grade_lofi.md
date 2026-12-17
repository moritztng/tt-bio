# grade: lofi77 vs b77, normal mode

Records: 192 reps from 4 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 88; paired seeds per complex: 28VJ 8, 9DBP 8, 9HL2 8, 9LLG 8, 9LV4 8, 9PCQ 8, 9TH6 8, 9TY2 8, 9W3L 8, 9W89 8, 9W8A 8

### FLOOR (A/A, b77 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 308 | 0.0113 | 0.0295 |
| lddt_ca | 308 | 0.0019 | 0.0029 |
| tm | 308 | 0.0070 | 0.0089 |
| lrmsd | 308 | 1.2084 | 3.9924 |
| irmsd | 308 | 0.2379 | 1.1313 |
| plddt | 308 | 0.0027 | 0.0032 |
| iptm | 308 | 0.0253 | 0.0629 |
| top-pose CA RMSD (A) | 308 | 1.649 | 4.570 |

### PAIRED (lofi77 - b77, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0073 | [-0.0028, +0.0195] | higher |
| lddt_ca | -0.0002 | [-0.0016, +0.0017] | higher |
| tm | +0.0032 | [+0.0000, +0.0075] | higher |
| lrmsd | -0.2604 | [-1.4471, +0.9292] | lower |
| irmsd | +0.5402 | [-0.1943, +1.6774] | lower |
| plddt | +0.0023 | [+0.0001, +0.0048] | higher |
| iptm | -0.0181 | [-0.0390, -0.0038] | higher |

Same-seed top-pose deviation lofi77 vs b77: median 1.102 A, max 28.720 A (n=88); A/A seed floor median 1.649 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): b77 48/88 = 54.5 %, lofi77 48/88 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.004, 9DBP -0.001, 9HL2 +0.011, 9LLG +0.007, 9LV4 +0.001, 9PCQ -0.001, 9TH6 -0.000, 9TY2 -0.000, 9W3L -0.000, 9W89 -0.002, 9W8A +0.006
Per-complex mean DockQ change: 28VJ +0.001, 9DBP +0.052, 9HL2 -0.015, 9LLG +0.032, 9LV4 -0.007, 9PCQ +0.023, 9TH6 +0.000, 9TY2 -0.001, 9W3L -0.005, 9W89 +0.000, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 105 28.72 A, 9TH6 seed 102 27.81 A, 9W8A seed 104 20.43 A

### VERDICT blackhole: FAIL: iptm mean drop 0.0181 > 0.005, CI [-0.0390, -0.0038] excludes 0

## No ground truth: lofi77 vs b77 top pose, same seed (A/A = b77 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 28 | 15.838 | 0.746 | 8 | 14.407 / 21.819 | 0.752 / 0.687 | 0.738 | 0.786 | -0.0029 | 0 |

SUMMARY: blackhole FAIL
