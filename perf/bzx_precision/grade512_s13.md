# grade: s13 vs n0, normal mode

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

### PAIRED (s13 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0031 | [-0.0113, +0.0033] | higher |
| lddt_ca | -0.0010 | [-0.0033, +0.0014] | higher |
| tm | -0.0063 | [-0.0130, +0.0002] | higher |
| lrmsd | +0.4435 | [-1.8333, +3.4353] | lower |
| irmsd | -0.2068 | [-1.7615, +1.1314] | lower |
| plddt | +0.0020 | [+0.0000, +0.0046] | higher |
| iptm | +0.0187 | [-0.0138, +0.0610] | higher |

Same-seed top-pose deviation s13 vs n0: median 1.517 A, max 23.994 A (n=44); A/A seed floor median 2.340 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s13 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ_512 -0.000, 9DBP_512 -0.001, 9HL2_512 -0.000, 9LLG_512 +0.008, 9LV4_512 +0.000, 9PCQ_512 -0.001, 9TH6_512 +0.001, 9TY2_512 +0.001, 9W3L_512 +0.001, 9W89_512 +0.001, 9W8A_512 +0.012
Per-complex mean DockQ change: 28VJ_512 +0.002, 9DBP_512 +0.002, 9HL2_512 -0.019, 9LLG_512 -0.035, 9LV4_512 +0.003, 9PCQ_512 -0.003, 9TH6_512 +0.000, 9TY2_512 +0.002, 9W3L_512 +0.014, 9W89_512 -0.000, 9W8A_512 -0.001
Largest same-seed pose deviations: 9TY2_512 seed 101 23.99 A, 9TH6_512 seed 102 17.25 A, 9W8A_512 seed 103 15.97 A

### VERDICT blackhole: PASS

SUMMARY: blackhole PASS
