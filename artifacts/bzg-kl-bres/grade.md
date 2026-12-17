# grade: bres2 vs n0, normal mode

Records: 88 reps from 6 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ_512 4, 9DBP_512 4, 9HL2_512 4, 9LLG_512 4, 9LV4_512 4, 9PCQ_512 4, 9TH6_512 4, 9TY2_512 4, 9W3L_512 4, 9W89_512 4, 9W8A_512 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0200 | 0.0267 |
| lddt_ca | 66 | 0.0032 | 0.0043 |
| tm | 66 | 0.0106 | 0.0166 |
| lrmsd | 66 | 0.9688 | 1.2993 |
| irmsd | 66 | 0.3166 | 0.7372 |
| plddt | 66 | 0.0026 | 0.0031 |
| iptm | 66 | 0.0248 | 0.0484 |
| top-pose CA RMSD (A) | 66 | 5.762 | 9.135 |

### PAIRED (bres2 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0092 | [-0.0197, +0.0003] | higher |
| lddt_ca | +0.0010 | [-0.0000, +0.0019] | higher |
| tm | +0.0026 | [-0.0045, +0.0129] | higher |
| lrmsd | -1.7730 | [-4.7688, +0.5052] | lower |
| irmsd | -0.6567 | [-1.6763, +0.0957] | lower |
| plddt | -0.0007 | [-0.0022, +0.0007] | higher |
| iptm | -0.0325 | [-0.0673, -0.0037] | higher |

Same-seed top-pose deviation bres2 vs n0: median 4.798 A, max 25.439 A (n=44); A/A seed floor median 5.762 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 21/44 = 47.7 %, bres2 18/44 = 40.9 %.
Per-complex mean pLDDT change: 28VJ_512 -0.006, 9DBP_512 -0.000, 9HL2_512 +0.002, 9LLG_512 -0.001, 9LV4_512 -0.001, 9PCQ_512 -0.003, 9TH6_512 +0.001, 9TY2_512 -0.002, 9W3L_512 -0.000, 9W89_512 -0.003, 9W8A_512 +0.004
Per-complex mean DockQ change: 28VJ_512 -0.000, 9DBP_512 -0.009, 9HL2_512 -0.024, 9LLG_512 -0.045, 9LV4_512 -0.008, 9PCQ_512 +0.011, 9TH6_512 +0.011, 9TY2_512 -0.035, 9W3L_512 -0.003, 9W89_512 -0.000, 9W8A_512 +0.001
Largest same-seed pose deviations: 9W8A_512 seed 103 25.44 A, 9LV4_512 seed 102 20.01 A, 9TY2_512 seed 101 19.99 A

### VERDICT blackhole: FAIL: iptm mean drop 0.0325 > 0.005, CI [-0.0673, -0.0037] excludes 0

SUMMARY: blackhole FAIL
