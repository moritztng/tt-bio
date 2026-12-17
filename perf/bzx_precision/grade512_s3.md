# grade: s3 vs n0, normal mode

Records: 88 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ_512 4, 9DBP_512 4, 9HL2_512 4, 9LLG_512 4, 9LV4_512 4, 9PCQ_512 4, 9TH6_512 4, 9TY2_512 4, 9W3L_512 4, 9W89_512 4, 9W8A_512 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0136 | 0.0281 |
| lddt_ca | 66 | 0.0032 | 0.0056 |
| tm | 66 | 0.0115 | 0.0239 |
| lrmsd | 66 | 1.4437 | 4.8201 |
| irmsd | 66 | 0.2253 | 1.7566 |
| plddt | 66 | 0.0032 | 0.0059 |
| iptm | 66 | 0.0215 | 0.0602 |
| top-pose CA RMSD (A) | 66 | 2.340 | 5.422 |

### PAIRED (s3 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0082 | [-0.0241, +0.0015] | higher |
| lddt_ca | -0.0008 | [-0.0035, +0.0017] | higher |
| tm | -0.0069 | [-0.0141, -0.0007] | higher |
| lrmsd | +0.1798 | [-3.4380, +3.6343] | lower |
| irmsd | +0.4085 | [-0.4876, +1.7207] | lower |
| plddt | +0.0022 | [-0.0003, +0.0052] | higher |
| iptm | +0.0274 | [+0.0003, +0.0575] | higher |

Same-seed top-pose deviation s3 vs n0: median 1.440 A, max 24.101 A (n=44); A/A seed floor median 2.340 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s3 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ_512 +0.000, 9DBP_512 -0.000, 9HL2_512 -0.002, 9LLG_512 +0.009, 9LV4_512 +0.000, 9PCQ_512 -0.001, 9TH6_512 -0.000, 9TY2_512 +0.002, 9W3L_512 +0.003, 9W89_512 -0.001, 9W8A_512 +0.014
Per-complex mean DockQ change: 28VJ_512 +0.002, 9DBP_512 +0.000, 9HL2_512 -0.009, 9LLG_512 -0.082, 9LV4_512 +0.004, 9PCQ_512 -0.010, 9TH6_512 +0.009, 9TY2_512 -0.001, 9W3L_512 -0.002, 9W89_512 +0.000, 9W8A_512 -0.001
Largest same-seed pose deviations: 9TH6_512 seed 104 24.10 A, 9TH6_512 seed 101 21.98 A, 9W8A_512 seed 103 20.10 A

### VERDICT blackhole: FAIL: tm worse, CI [-0.0141, -0.0007] excludes 0

SUMMARY: blackhole FAIL
