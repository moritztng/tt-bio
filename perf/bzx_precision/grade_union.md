# grade: u_all vs u_m, normal mode

Records: 97 reps from 1 run dirs; failed/non-finite folds: 0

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

### PAIRED (u_all - u_m, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0008 | [-0.0066, +0.0054] | higher |
| lddt_ca | -0.0033 | [-0.0073, +0.0013] | higher |
| tm | -0.0033 | [-0.0063, -0.0001] | higher |
| lrmsd | -0.7440 | [-3.2928, +1.6109] | lower |
| irmsd | -0.4258 | [-1.3143, +0.2069] | lower |
| plddt | -0.0023 | [-0.0036, -0.0011] | higher |
| iptm | +0.0287 | [-0.0062, +0.0685] | higher |

Same-seed top-pose deviation u_all vs u_m: median 1.341 A, max 32.808 A (n=44); A/A seed floor median 1.543 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): u_m 24/44 = 54.5 %, u_all 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.004, 9DBP -0.000, 9HL2 -0.007, 9LLG -0.003, 9LV4 +0.001, 9PCQ -0.000, 9TH6 -0.003, 9TY2 -0.002, 9W3L -0.004, 9W89 -0.001, 9W8A -0.002
Per-complex mean DockQ change: 28VJ -0.001, 9DBP +0.023, 9HL2 -0.011, 9LLG +0.005, 9LV4 -0.007, 9PCQ -0.021, 9TH6 +0.002, 9TY2 -0.001, 9W3L +0.001, 9W89 +0.001, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 103 32.81 A, 9W8A seed 104 20.23 A, 9W89 seed 103 19.38 A

### VERDICT blackhole: FAIL: tm worse, CI [-0.0063, -0.0001] excludes 0

## No ground truth: u_all vs u_m top pose, same seed (A/A = u_m across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.777 | 0.792 | 4 | 15.660 / 19.544 | 0.784 / 0.758 | 0.775 | 0.836 | -0.0037 | 0 |

SUMMARY: blackhole FAIL
