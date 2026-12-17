# grade: f_b vs f_m, fast mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, f_m seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0073 | 0.0251 |
| lddt_ca | 66 | 0.0023 | 0.0028 |
| tm | 66 | 0.0084 | 0.0101 |
| lrmsd | 66 | 1.0400 | 3.5390 |
| irmsd | 66 | 0.2569 | 0.5963 |
| plddt | 66 | 0.0032 | 0.0037 |
| iptm | 66 | 0.0249 | 0.0514 |
| top-pose CA RMSD (A) | 66 | 1.609 | 3.529 |

### PAIRED (f_b - f_m, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0040 | [-0.0022, +0.0103] | higher |
| lddt_ca | +0.0010 | [+0.0001, +0.0020] | higher |
| tm | +0.0015 | [-0.0016, +0.0050] | higher |
| lrmsd | +1.6671 | [-0.9138, +5.0749] | lower |
| irmsd | +0.3018 | [-0.4222, +1.1026] | lower |
| plddt | -0.0005 | [-0.0012, +0.0002] | higher |
| iptm | -0.0174 | [-0.0409, -0.0030] | higher |

Same-seed top-pose deviation f_b vs f_m: median 0.825 A, max 26.099 A (n=44); A/A seed floor median 1.609 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): f_m 24/44 = 54.5 %, f_b 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.001, 9DBP -0.001, 9HL2 +0.000, 9LLG -0.001, 9LV4 -0.001, 9PCQ +0.001, 9TH6 -0.002, 9TY2 -0.001, 9W3L +0.000, 9W89 +0.000, 9W8A -0.003
Per-complex mean DockQ change: 28VJ -0.001, 9DBP -0.017, 9HL2 +0.014, 9LLG +0.025, 9LV4 +0.005, 9PCQ +0.010, 9TH6 -0.005, 9TY2 -0.002, 9W3L +0.012, 9W89 +0.001, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 103 26.10 A, 9TH6 seed 101 25.63 A, 9TH6 seed 102 23.03 A

### VERDICT blackhole: PASS

## No ground truth: f_b vs f_m top pose, same seed (A/A = f_m across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 19.467 | 0.732 | 4 | 10.192 / 23.665 | 0.833 / 0.725 | 0.742 | 0.924 | -0.0002 | 0 |

SUMMARY: blackhole PASS
