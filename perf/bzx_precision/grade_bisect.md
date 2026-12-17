# grade: u_b vs u_m, normal mode

Records: 96 reps from 2 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, u_m seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0105 | 0.0298 |
| lddt_ca | 66 | 0.0023 | 0.0028 |
| tm | 66 | 0.0072 | 0.0120 |
| lrmsd | 66 | 1.1614 | 5.4037 |
| irmsd | 66 | 0.2244 | 1.4221 |
| plddt | 66 | 0.0020 | 0.0026 |
| iptm | 66 | 0.0247 | 0.0505 |
| top-pose CA RMSD (A) | 66 | 1.543 | 4.871 |

### PAIRED (u_b - u_m, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0045 | [-0.0119, +0.0016] | higher |
| lddt_ca | -0.0027 | [-0.0063, +0.0017] | higher |
| tm | -0.0036 | [-0.0088, +0.0013] | higher |
| lrmsd | -1.9386 | [-6.3385, +0.4667] | lower |
| irmsd | -0.3463 | [-1.0847, +0.1137] | lower |
| plddt | -0.0019 | [-0.0037, -0.0002] | higher |
| iptm | +0.0520 | [+0.0174, +0.0953] | higher |

Same-seed top-pose deviation u_b vs u_m: median 1.698 A, max 20.813 A (n=44); A/A seed floor median 1.543 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): u_m 24/44 = 54.5 %, u_b 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.008, 9DBP -0.000, 9HL2 -0.004, 9LLG -0.003, 9LV4 +0.003, 9PCQ -0.002, 9TH6 -0.004, 9TY2 +0.001, 9W3L -0.004, 9W89 +0.001, 9W8A -0.000
Per-complex mean DockQ change: 28VJ -0.002, 9DBP +0.008, 9HL2 +0.005, 9LLG -0.015, 9LV4 -0.031, 9PCQ -0.001, 9TH6 +0.006, 9TY2 +0.000, 9W3L -0.020, 9W89 -0.000, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 103 20.81 A, 9W89 seed 103 19.49 A, 9W89 seed 102 19.13 A

### VERDICT blackhole: FAIL: median pose deviation 1.698 A > bar 1.543 A (max of kill bar 0.6 A and A/A floor median)

## No ground truth: u_b vs u_m top pose, same seed (A/A = u_m across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.777 | 0.792 | 4 | 15.158 / 19.395 | 0.780 / 0.773 | 0.775 | 0.885 | -0.0033 | 0 |

SUMMARY: blackhole FAIL
