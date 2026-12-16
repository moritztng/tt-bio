# grade: s14 vs n0, normal mode

Records: 96 reps from 2 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0091 | 0.0248 |
| lddt_ca | 66 | 0.0014 | 0.0037 |
| tm | 66 | 0.0059 | 0.0103 |
| lrmsd | 66 | 0.9767 | 3.4723 |
| irmsd | 66 | 0.2261 | 0.9634 |
| plddt | 66 | 0.0017 | 0.0029 |
| iptm | 66 | 0.0208 | 0.0550 |
| top-pose CA RMSD (A) | 66 | 1.479 | 4.075 |

### PAIRED (s14 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0007 | [-0.0166, +0.0171] | higher |
| lddt_ca | +0.0012 | [+0.0006, +0.0018] | higher |
| tm | +0.0022 | [-0.0016, +0.0072] | higher |
| lrmsd | +1.9328 | [-0.2878, +5.7617] | lower |
| irmsd | +0.5925 | [-0.1666, +1.9239] | lower |
| plddt | -0.0000 | [-0.0013, +0.0010] | higher |
| iptm | +0.0013 | [-0.0247, +0.0280] | higher |

Same-seed top-pose deviation s14 vs n0: median 0.854 A, max 22.214 A (n=44); A/A seed floor median 1.479 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s14 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.003, 9DBP +0.000, 9HL2 +0.000, 9LLG +0.002, 9LV4 +0.000, 9PCQ +0.000, 9TH6 -0.001, 9TY2 -0.000, 9W3L -0.001, 9W89 +0.000, 9W8A -0.005
Per-complex mean DockQ change: 28VJ -0.000, 9DBP +0.069, 9HL2 +0.011, 9LLG -0.057, 9LV4 -0.001, 9PCQ -0.013, 9TH6 -0.006, 9TY2 -0.000, 9W3L -0.011, 9W89 +0.000, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 104 22.21 A, 9W89 seed 102 19.25 A, 9TH6 seed 103 17.61 A

### VERDICT blackhole: PASS

## No ground truth: s14 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 13.520 | 0.785 | 4 | 13.474 / 15.913 | 0.773 / 0.751 | 0.779 | 0.883 | +0.0010 | 0 |

SUMMARY: blackhole PASS
