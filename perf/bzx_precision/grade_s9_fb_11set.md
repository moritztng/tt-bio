# grade: fb vs n0, normal mode

Arms: base n0 under (model default, TT_BIO_LEVERS unset); test fb under +trimul_t1_fgate+trimul_t1_fgmask+trimul_ln_fused

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0080 | 0.0264 |
| lddt_ca | 66 | 0.0020 | 0.0029 |
| tm | 66 | 0.0037 | 0.0085 |
| lrmsd | 66 | 0.8493 | 3.1874 |
| irmsd | 66 | 0.2419 | 1.1870 |
| plddt | 66 | 0.0030 | 0.0036 |
| iptm | 66 | 0.0180 | 0.0541 |
| top-pose CA RMSD (A) | 66 | 1.372 | 4.225 |

### PAIRED (fb - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0014 | [-0.0100, +0.0065] | higher |
| lddt_ca | +0.0002 | [-0.0006, +0.0013] | higher |
| tm | +0.0020 | [+0.0000, +0.0038] | higher |
| lrmsd | -0.8975 | [-2.5445, +0.3594] | lower |
| irmsd | -0.4811 | [-1.4120, +0.1097] | lower |
| plddt | -0.0007 | [-0.0017, +0.0003] | higher |
| iptm | +0.0155 | [-0.0049, +0.0396] | higher |

Same-seed top-pose deviation fb vs n0: median 1.043 A, max 19.489 A (n=44); A/A seed floor median 1.372 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, fb 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.002, 9DBP +0.000, 9HL2 -0.002, 9LLG -0.005, 9LV4 -0.002, 9PCQ +0.002, 9TH6 -0.001, 9TY2 +0.000, 9W3L -0.001, 9W89 +0.001, 9W8A +0.001
Per-complex mean DockQ change: 28VJ +0.002, 9DBP -0.027, 9HL2 +0.016, 9LLG -0.013, 9LV4 -0.025, 9PCQ +0.012, 9TH6 +0.001, 9TY2 -0.001, 9W3L +0.018, 9W89 +0.002, 9W8A +0.000
Largest same-seed pose deviations: 9W89 seed 102 19.49 A, 9W8A seed 103 19.16 A, 9W89 seed 103 18.25 A

| complex | A/A pose median (A) | fb vs n0 same-seed median (A) | ratio |
|---|---|---|---|
| 28VJ | 0.66 | 0.36 | 0.55 |
| 9DBP | 0.92 | 0.74 | 0.81 |
| 9HL2 | 1.73 | 1.39 | 0.80 |
| 9LLG | 1.10 | 0.78 | 0.71 |
| 9LV4 | 0.51 | 0.37 | 0.73 |
| 9PCQ | 2.59 | 2.44 | 0.94 |
| 9TH6 | 24.59 | 4.64 | 0.19 |
| 9TY2 | 13.89 | 11.26 | 0.81 |
| 9W3L | 1.56 | 0.95 | 0.61 |
| 9W89 | 1.54 | 10.28 | 6.67 |
| 9W8A | 0.96 | 1.16 | 1.21 |

Complexes whose same-seed deviation exceeds their OWN A/A re-seed deviation: 2 of 11 ['9W89', '9W8A'].
REPRODUCIBLE SUBSET (own A/A median <= 0.6 A): 1 of 11 complexes ['9LV4'], 4 of 44 paired folds. Same-seed deviation on it: median 0.368 A, max 0.697 A, against pooled median 1.043 A and kill bar 0.6 A.

### VERDICT blackhole: PASS

## No ground truth: fb vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.526 | 0.780 | 4 | 13.725 / 18.749 | 0.781 / 0.705 | 0.777 | 0.906 | +0.0002 | 0 |

SUMMARY: blackhole PASS
