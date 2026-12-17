# grade: m6 vs n0, normal mode

Records: 192 reps from 2 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 88; paired seeds per complex: 28VJ 8, 9DBP 8, 9HL2 8, 9LLG 8, 9LV4 8, 9PCQ 8, 9TH6 8, 9TY2 8, 9W3L 8, 9W89 8, 9W8A 8

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 308 | 0.0106 | 0.0267 |
| lddt_ca | 308 | 0.0021 | 0.0031 |
| tm | 308 | 0.0068 | 0.0105 |
| lrmsd | 308 | 1.3272 | 5.6848 |
| irmsd | 308 | 0.2778 | 2.0178 |
| plddt | 308 | 0.0025 | 0.0029 |
| iptm | 308 | 0.0220 | 0.0527 |
| top-pose CA RMSD (A) | 308 | 1.549 | 5.844 |

### PAIRED (m6 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0001 | [-0.0055, +0.0071] | higher |
| lddt_ca | -0.0002 | [-0.0006, +0.0002] | higher |
| tm | -0.0005 | [-0.0030, +0.0013] | higher |
| lrmsd | -0.3203 | [-1.0275, +0.3988] | lower |
| irmsd | -0.3530 | [-1.0542, +0.0443] | lower |
| plddt | +0.0001 | [-0.0006, +0.0008] | higher |
| iptm | +0.0035 | [-0.0154, +0.0227] | higher |

Same-seed top-pose deviation m6 vs n0: median 0.829 A, max 30.551 A (n=88); A/A seed floor median 1.549 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 48/88 = 54.5 %, m6 48/88 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.002, 9DBP +0.000, 9HL2 +0.002, 9LLG +0.002, 9LV4 -0.001, 9PCQ -0.001, 9TH6 +0.000, 9TY2 +0.000, 9W3L -0.001, 9W89 +0.000, 9W8A +0.001
Per-complex mean DockQ change: 28VJ -0.000, 9DBP +0.030, 9HL2 -0.016, 9LLG -0.002, 9LV4 +0.001, 9PCQ -0.009, 9TH6 +0.000, 9TY2 +0.000, 9W3L -0.006, 9W89 +0.000, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 102 30.55 A, 9TH6 seed 104 28.50 A, 9TY2 seed 101 25.78 A

### VERDICT blackhole: PASS

## No ground truth: m6 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 28 | 16.696 | 0.742 | 8 | 10.895 / 21.966 | 0.825 / 0.682 | 0.770 | 0.943 | +0.0008 | 0 |

SUMMARY: blackhole PASS
