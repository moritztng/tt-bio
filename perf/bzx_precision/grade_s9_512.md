# grade: s9 vs n0, normal mode

Arms: base n0 under (model default, TT_BIO_LEVERS unset); test s9 under +trimul_t1_fgate+trimul_t1_fgmask+trimul_t1_lut2z+trimul_ln_fused

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ_512 4, 9DBP_512 4, 9HL2_512 4, 9LLG_512 4, 9LV4_512 4, 9PCQ_512 4, 9TH6_512 4, 9TY2_512 4, 9W3L_512 4, 9W89_512 4, 9W8A_512 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0119 | 0.0255 |
| lddt_ca | 66 | 0.0029 | 0.0040 |
| tm | 66 | 0.0149 | 0.0181 |
| lrmsd | 66 | 1.4556 | 4.7354 |
| irmsd | 66 | 0.4657 | 1.9601 |
| plddt | 66 | 0.0039 | 0.0043 |
| iptm | 66 | 0.0219 | 0.0526 |
| top-pose CA RMSD (A) | 66 | 2.132 | 6.395 |

### PAIRED (s9 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0038 | [-0.0050, +0.0139] | higher |
| lddt_ca | +0.0012 | [-0.0005, +0.0030] | higher |
| tm | -0.0092 | [-0.0209, -0.0005] | higher |
| lrmsd | -1.3371 | [-3.8348, +0.4078] | lower |
| irmsd | -0.8561 | [-1.7807, -0.0524] | lower |
| plddt | +0.0008 | [-0.0003, +0.0019] | higher |
| iptm | -0.0162 | [-0.0326, -0.0039] | higher |

Same-seed top-pose deviation s9 vs n0: median 1.550 A, max 20.378 A (n=44); A/A seed floor median 2.132 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s9 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ_512 +0.001, 9DBP_512 +0.001, 9HL2_512 -0.002, 9LLG_512 +0.003, 9LV4_512 +0.003, 9PCQ_512 -0.001, 9TH6_512 +0.003, 9TY2_512 +0.000, 9W3L_512 +0.001, 9W89_512 +0.000, 9W8A_512 -0.003
Per-complex mean DockQ change: 28VJ_512 -0.002, 9DBP_512 -0.019, 9HL2_512 +0.015, 9LLG_512 +0.045, 9LV4_512 -0.017, 9PCQ_512 +0.002, 9TH6_512 +0.012, 9TY2_512 +0.001, 9W3L_512 +0.004, 9W89_512 -0.000, 9W8A_512 +0.000
Largest same-seed pose deviations: 9TH6_512 seed 104 20.38 A, 9TH6_512 seed 102 19.65 A, 9W8A_512 seed 103 16.93 A

| complex | A/A pose median (A) | s9 vs n0 same-seed median (A) | ratio |
|---|---|---|---|
| 28VJ_512 | 1.35 | 0.28 | 0.21 |
| 9DBP_512 | 1.13 | 0.66 | 0.59 |
| 9HL2_512 | 2.00 | 1.96 | 0.98 |
| 9LLG_512 | 1.84 | 1.22 | 0.66 |
| 9LV4_512 | 0.76 | 0.29 | 0.39 |
| 9PCQ_512 | 6.11 | 3.68 | 0.60 |
| 9TH6_512 | 17.78 | 16.49 | 0.93 |
| 9TY2_512 | 14.42 | 6.53 | 0.45 |
| 9W3L_512 | 1.10 | 0.43 | 0.39 |
| 9W89_512 | 7.71 | 7.13 | 0.92 |
| 9W8A_512 | 16.15 | 10.21 | 0.63 |

Complexes whose same-seed deviation exceeds their OWN A/A re-seed deviation: 0 of 11.
REPRODUCIBLE SUBSET (own A/A median <= 0.6 A): EMPTY, 0 of 11 complexes. The lowest per-complex A/A median on this panel is 0.76 A, so the 0.6 A bar is below what the panel reproduces against itself on EVERY complex and no lever can be read against it here. Pooled median 1.550 A; use the per-complex ratios above.
MOST REPRODUCIBLE SUBSET (own A/A median <= 1.2 A, 2x the bar, threshold fixed in code): 3 of 11 complexes ['9DBP_512', '9LV4_512', '9W3L_512'], 12 of 44 paired folds. Same-seed deviation on it: median 0.365 A, max 2.210 A, against the 0.6 A kill bar.

### VERDICT blackhole: FAIL: tm worse, CI [-0.0209, -0.0005] excludes 0; iptm mean drop 0.0162 > 0.005, CI [-0.0326, -0.0039] excludes 0

## No ground truth: s9 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.526 | 0.780 | 4 | 10.280 / 25.266 | 0.864 / 0.672 | 0.777 | 0.908 | +0.0009 | 0 |

SUMMARY: blackhole FAIL
