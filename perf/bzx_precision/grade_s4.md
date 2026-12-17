# grade: s4 vs n0, normal mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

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

### PAIRED (s4 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0004 | [-0.0052, +0.0044] | higher |
| lddt_ca | +0.0015 | [+0.0007, +0.0025] | higher |
| tm | +0.0020 | [-0.0006, +0.0049] | higher |
| lrmsd | -0.9633 | [-3.9789, +1.8534] | lower |
| irmsd | -0.0857 | [-1.6724, +1.7657] | lower |
| plddt | +0.0001 | [-0.0006, +0.0009] | higher |
| iptm | +0.0207 | [+0.0075, +0.0365] | higher |

Same-seed top-pose deviation s4 vs n0: median 0.567 A, max 30.997 A (n=44); A/A seed floor median 1.479 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s4 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.001, 9DBP +0.000, 9HL2 +0.001, 9LLG +0.002, 9LV4 +0.000, 9PCQ -0.001, 9TH6 -0.001, 9TY2 -0.002, 9W3L +0.002, 9W89 +0.000, 9W8A -0.001
Per-complex mean DockQ change: 28VJ +0.000, 9DBP +0.009, 9HL2 +0.016, 9LLG -0.018, 9LV4 -0.001, 9PCQ -0.006, 9TH6 -0.004, 9TY2 -0.000, 9W3L -0.005, 9W89 +0.002, 9W8A +0.002
Largest same-seed pose deviations: 9TH6 seed 101 31.00 A, 9W8A seed 104 24.88 A, 9TH6 seed 104 22.07 A

### VERDICT blackhole: PASS

## No ground truth: s4 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 13.520 | 0.785 | 4 | 3.823 / 18.922 | 0.872 / 0.806 | 0.779 | 0.872 | -0.0008 | 0 |

SUMMARY: blackhole PASS
