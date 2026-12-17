# grade: ptpb vs n0, normal mode

Records: 192 reps from 4 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 88; paired seeds per complex: 28VJ 8, 9DBP 8, 9HL2 8, 9LLG 8, 9LV4 8, 9PCQ 8, 9TH6 8, 9TY2 8, 9W3L 8, 9W89 8, 9W8A 8

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 308 | 0.0080 | 0.0217 |
| lddt_ca | 308 | 0.0023 | 0.0036 |
| tm | 308 | 0.0065 | 0.0097 |
| lrmsd | 308 | 0.8776 | 3.8798 |
| irmsd | 308 | 0.2088 | 0.8493 |
| plddt | 308 | 0.0024 | 0.0032 |
| iptm | 308 | 0.0222 | 0.0436 |
| top-pose CA RMSD (A) | 308 | 1.412 | 4.151 |

### PAIRED (ptpb - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0045 | [-0.0124, +0.0017] | higher |
| lddt_ca | -0.0005 | [-0.0018, +0.0004] | higher |
| tm | -0.0005 | [-0.0034, +0.0023] | higher |
| lrmsd | -0.4925 | [-1.8166, +0.4068] | lower |
| irmsd | -0.2560 | [-0.8856, +0.3004] | lower |
| plddt | -0.0001 | [-0.0009, +0.0008] | higher |
| iptm | +0.0060 | [-0.0029, +0.0183] | higher |

Same-seed top-pose deviation ptpb vs n0: median 0.911 A, max 26.858 A (n=88); A/A seed floor median 1.412 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 48/88 = 54.5 %, ptpb 48/88 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.002, 9DBP +0.001, 9HL2 -0.002, 9LLG +0.001, 9LV4 -0.001, 9PCQ +0.000, 9TH6 +0.002, 9TY2 -0.001, 9W3L -0.001, 9W89 -0.002, 9W8A +0.000
Per-complex mean DockQ change: 28VJ +0.002, 9DBP -0.009, 9HL2 -0.038, 9LLG +0.006, 9LV4 +0.008, 9PCQ -0.012, 9TH6 +0.001, 9TY2 +0.000, 9W3L -0.009, 9W89 +0.000, 9W8A +0.001
Largest same-seed pose deviations: 9TH6 seed 102 26.86 A, 9TH6 seed 106 25.71 A, 9W8A seed 107 25.34 A

### VERDICT blackhole: PASS

## No ground truth: ptpb vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 28 | 17.940 | 0.757 | 8 | 13.304 / 22.282 | 0.792 / 0.705 | 0.781 | 0.822 | -0.0012 | 0 |

SUMMARY: blackhole PASS
