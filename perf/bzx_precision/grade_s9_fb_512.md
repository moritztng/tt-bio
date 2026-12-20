# grade: fb vs n0, normal mode

Arms: base n0 under (model default, TT_BIO_LEVERS unset); test fb under +trimul_t1_fgate+trimul_t1_fgmask+trimul_ln_fused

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

### PAIRED (fb - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0003 | [-0.0059, +0.0067] | higher |
| lddt_ca | -0.0003 | [-0.0014, +0.0006] | higher |
| tm | -0.0021 | [-0.0092, +0.0055] | higher |
| lrmsd | -0.3990 | [-2.8648, +1.4934] | lower |
| irmsd | -0.4262 | [-1.3267, +0.1831] | lower |
| plddt | -0.0006 | [-0.0018, +0.0006] | higher |
| iptm | +0.0001 | [-0.0154, +0.0182] | higher |

Same-seed top-pose deviation fb vs n0: median 1.080 A, max 19.890 A (n=44); A/A seed floor median 2.132 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, fb 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ_512 -0.002, 9DBP_512 +0.001, 9HL2_512 -0.001, 9LLG_512 +0.003, 9LV4_512 +0.001, 9PCQ_512 -0.003, 9TH6_512 -0.000, 9TY2_512 -0.002, 9W3L_512 +0.000, 9W89_512 -0.000, 9W8A_512 -0.005
Per-complex mean DockQ change: 28VJ_512 +0.000, 9DBP_512 +0.005, 9HL2_512 +0.026, 9LLG_512 -0.001, 9LV4_512 -0.021, 9PCQ_512 +0.004, 9TH6_512 -0.010, 9TY2_512 -0.000, 9W3L_512 -0.002, 9W89_512 +0.000, 9W8A_512 +0.001
Largest same-seed pose deviations: 9TH6_512 seed 103 19.89 A, 9W8A_512 seed 104 19.78 A, 9TY2_512 seed 101 19.48 A

| complex | A/A pose median (A) | fb vs n0 same-seed median (A) | ratio |
|---|---|---|---|
| 28VJ_512 | 1.35 | 0.16 | 0.12 |
| 9DBP_512 | 1.13 | 0.70 | 0.62 |
| 9HL2_512 | 2.00 | 0.54 | 0.27 |
| 9LLG_512 | 1.84 | 0.95 | 0.52 |
| 9LV4_512 | 0.76 | 0.25 | 0.33 |
| 9PCQ_512 | 6.11 | 4.02 | 0.66 |
| 9TH6_512 | 17.78 | 11.40 | 0.64 |
| 9TY2_512 | 14.42 | 3.10 | 0.21 |
| 9W3L_512 | 1.10 | 0.37 | 0.34 |
| 9W89_512 | 7.71 | 3.97 | 0.52 |
| 9W8A_512 | 16.15 | 16.54 | 1.02 |

Complexes whose same-seed deviation exceeds their OWN A/A re-seed deviation: 1 of 11 ['9W8A_512'].
REPRODUCIBLE SUBSET (own A/A median <= 0.6 A): EMPTY, 0 of 11 complexes. The lowest per-complex A/A median on this panel is 0.76 A, so the 0.6 A bar is below what the panel reproduces against itself on EVERY complex and no lever can be read against it here. Pooled median 1.080 A; use the per-complex ratios above.
MOST REPRODUCIBLE SUBSET (own A/A median <= 1.2 A, 2x the bar, threshold fixed in code): 3 of 11 complexes ['9DBP_512', '9LV4_512', '9W3L_512'], 12 of 44 paired folds. Same-seed deviation on it: median 0.333 A, max 1.977 A, against the 0.6 A kill bar.

### VERDICT blackhole: PASS

## No ground truth: fb vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.526 | 0.780 | 4 | 13.725 / 18.749 | 0.781 / 0.705 | 0.777 | 0.906 | +0.0002 | 0 |

SUMMARY: blackhole PASS
