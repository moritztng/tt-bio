# grade: g1 vs n0, normal mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0098 | 0.0294 |
| lddt_ca | 66 | 0.0023 | 0.0041 |
| tm | 66 | 0.0091 | 0.0143 |
| lrmsd | 66 | 1.0516 | 4.2634 |
| irmsd | 66 | 0.2903 | 1.2933 |
| plddt | 66 | 0.0029 | 0.0037 |
| iptm | 66 | 0.0178 | 0.0509 |
| top-pose CA RMSD (A) | 66 | 1.569 | 4.162 |

### PAIRED (g1 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0038 | [-0.0242, +0.0144] | higher |
| lddt_ca | +0.0010 | [-0.0016, +0.0033] | higher |
| tm | -0.0050 | [-0.0145, +0.0012] | higher |
| lrmsd | -0.7095 | [-2.2369, +0.7645] | lower |
| irmsd | -0.1418 | [-1.1287, +0.5994] | lower |
| plddt | -0.0013 | [-0.0039, +0.0015] | higher |
| iptm | -0.0416 | [-0.0905, -0.0068] | higher |

Same-seed top-pose deviation g1 vs n0: median 1.447 A, max 20.256 A (n=44); A/A seed floor median 1.569 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, g1 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.005, 9DBP -0.004, 9HL2 -0.006, 9LLG +0.005, 9LV4 -0.005, 9PCQ -0.007, 9TH6 -0.001, 9TY2 +0.006, 9W3L +0.000, 9W89 +0.005, 9W8A -0.003
Per-complex mean DockQ change: 28VJ +0.000, 9DBP -0.039, 9HL2 -0.082, 9LLG +0.052, 9LV4 -0.011, 9PCQ +0.025, 9TH6 -0.002, 9TY2 +0.001, 9W3L +0.014, 9W89 -0.000, 9W8A +0.000
Largest same-seed pose deviations: 9W8A seed 101 20.26 A, 9TH6 seed 104 20.13 A, 9TH6 seed 103 15.40 A

### VERDICT blackhole: FAIL: iptm mean drop 0.0416 > 0.005, CI [-0.0905, -0.0068] excludes 0

## No ground truth: g1 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 14.421 | 0.754 | 4 | 8.044 / 13.077 | 0.799 / 0.717 | 0.769 | 0.869 | -0.0004 | 0 |

SUMMARY: blackhole FAIL
