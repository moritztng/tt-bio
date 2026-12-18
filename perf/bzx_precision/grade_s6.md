# grade: s6 vs n0, normal mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0082 | 0.0227 |
| lddt_ca | 66 | 0.0019 | 0.0025 |
| tm | 66 | 0.0036 | 0.0059 |
| lrmsd | 66 | 0.6969 | 3.1701 |
| irmsd | 66 | 0.2718 | 1.3983 |
| plddt | 66 | 0.0030 | 0.0035 |
| iptm | 66 | 0.0279 | 0.0624 |
| top-pose CA RMSD (A) | 66 | 1.686 | 5.582 |

### PAIRED (s6 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0055 | [-0.0133, +0.0007] | higher |
| lddt_ca | -0.0007 | [-0.0013, -0.0001] | higher |
| tm | -0.0031 | [-0.0057, -0.0009] | higher |
| lrmsd | -0.0052 | [-2.7194, +2.2450] | lower |
| irmsd | -0.1535 | [-1.0519, +0.5323] | lower |
| plddt | -0.0004 | [-0.0011, +0.0003] | higher |
| iptm | -0.0072 | [-0.0195, +0.0023] | higher |

Same-seed top-pose deviation s6 vs n0: median 1.026 A, max 19.867 A (n=44); A/A seed floor median 1.686 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s6 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.001, 9DBP -0.000, 9HL2 +0.000, 9LLG +0.001, 9LV4 -0.001, 9PCQ -0.002, 9TH6 -0.001, 9TY2 -0.000, 9W3L +0.002, 9W89 -0.001, 9W8A -0.001
Per-complex mean DockQ change: 28VJ +0.001, 9DBP -0.020, 9HL2 +0.006, 9LLG -0.005, 9LV4 +0.003, 9PCQ -0.012, 9TH6 -0.001, 9TY2 +0.002, 9W3L -0.036, 9W89 -0.000, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 104 19.87 A, 9TY2 seed 102 19.75 A, 9W8A seed 104 18.43 A

### VERDICT blackhole: FAIL: lddt_ca worse, CI [-0.0013, -0.0001] excludes 0; tm worse, CI [-0.0057, -0.0009] excludes 0

## No ground truth: s6 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 11.277 | 0.787 | 4 | 9.920 / 19.646 | 0.824 / 0.745 | 0.768 | 0.915 | +0.0011 | 0 |

SUMMARY: blackhole FAIL
