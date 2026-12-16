# grade: g1b vs n0, normal mode

Records: 96 reps from 2 run dirs; failed/non-finite folds: 0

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

### PAIRED (g1b - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0014 | [-0.0061, +0.0117] | higher |
| lddt_ca | -0.0003 | [-0.0010, +0.0002] | higher |
| tm | -0.0006 | [-0.0029, +0.0018] | higher |
| lrmsd | +0.7362 | [-0.7220, +2.7879] | lower |
| irmsd | +0.3575 | [-0.5118, +1.4358] | lower |
| plddt | +0.0005 | [-0.0004, +0.0013] | higher |
| iptm | -0.0159 | [-0.0614, +0.0213] | higher |

Same-seed top-pose deviation g1b vs n0: median 0.963 A, max 24.921 A (n=44); A/A seed floor median 1.569 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, g1b 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.002, 9DBP -0.000, 9HL2 +0.001, 9LLG +0.001, 9LV4 -0.000, 9PCQ -0.001, 9TH6 +0.003, 9TY2 +0.002, 9W3L -0.001, 9W89 +0.001, 9W8A +0.003
Per-complex mean DockQ change: 28VJ -0.002, 9DBP -0.003, 9HL2 -0.022, 9LLG +0.045, 9LV4 -0.000, 9PCQ -0.002, 9TH6 -0.004, 9TY2 +0.001, 9W3L +0.004, 9W89 -0.001, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 102 24.92 A, 9TH6 seed 101 24.26 A, 9W89 seed 102 19.60 A

### VERDICT blackhole: PASS

## No ground truth: g1b vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 14.421 | 0.754 | 4 | 10.951 / 17.199 | 0.805 / 0.702 | 0.769 | 0.812 | +0.0016 | 0 |

SUMMARY: blackhole PASS
