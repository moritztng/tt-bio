# grade: st vs n0, normal mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ_512 4, 9DBP_512 4, 9HL2_512 4, 9LLG_512 4, 9LV4_512 4, 9PCQ_512 4, 9TH6_512 4, 9TY2_512 4, 9W3L_512 4, 9W89_512 4, 9W8A_512 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0080 | 0.0167 |
| lddt_ca | 66 | 0.0022 | 0.0045 |
| tm | 66 | 0.0121 | 0.0222 |
| lrmsd | 66 | 1.1314 | 4.4558 |
| irmsd | 66 | 0.1924 | 1.2929 |
| plddt | 66 | 0.0030 | 0.0049 |
| iptm | 66 | 0.0262 | 0.0473 |
| top-pose CA RMSD (A) | 66 | 1.889 | 4.655 |

### PAIRED (st - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0068 | [+0.0020, +0.0124] | higher |
| lddt_ca | +0.0001 | [-0.0015, +0.0016] | higher |
| tm | +0.0003 | [-0.0083, +0.0075] | higher |
| lrmsd | -1.8623 | [-4.6123, +0.1316] | lower |
| irmsd | -0.9967 | [-2.2604, -0.0985] | lower |
| plddt | +0.0007 | [-0.0009, +0.0028] | higher |
| iptm | -0.0090 | [-0.0261, +0.0055] | higher |

Same-seed top-pose deviation st vs n0: median 1.228 A, max 32.656 A (n=44); A/A seed floor median 1.889 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, st 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ_512 +0.000, 9DBP_512 -0.000, 9HL2_512 -0.001, 9LLG_512 +0.009, 9LV4_512 +0.001, 9PCQ_512 -0.003, 9TH6_512 +0.000, 9TY2_512 -0.001, 9W3L_512 -0.002, 9W89_512 +0.000, 9W8A_512 +0.005
Per-complex mean DockQ change: 28VJ_512 -0.001, 9DBP_512 +0.021, 9HL2_512 +0.019, 9LLG_512 +0.022, 9LV4_512 +0.006, 9PCQ_512 +0.004, 9TH6_512 +0.000, 9TY2_512 +0.002, 9W3L_512 -0.001, 9W89_512 -0.000, 9W8A_512 +0.002
Largest same-seed pose deviations: 9W8A_512 seed 101 32.66 A, 9TY2_512 seed 103 13.79 A, 9TH6_512 seed 102 13.51 A

### VERDICT blackhole: PASS

## No ground truth: st vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 20.106 | 0.770 | 4 | 17.144 / 20.182 | 0.771 / 0.744 | 0.768 | 0.845 | -0.0006 | 0 |

SUMMARY: blackhole PASS
