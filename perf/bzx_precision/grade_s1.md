# grade: s1 vs n0, normal mode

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

### PAIRED (s1 - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0077 | [-0.0212, +0.0039] | higher |
| lddt_ca | -0.0003 | [-0.0008, +0.0001] | higher |
| tm | +0.0008 | [-0.0029, +0.0055] | higher |
| lrmsd | +0.3845 | [-1.2958, +2.0917] | lower |
| irmsd | -0.1436 | [-0.7323, +0.2460] | lower |
| plddt | -0.0006 | [-0.0020, +0.0006] | higher |
| iptm | +0.0184 | [+0.0005, +0.0411] | higher |

Same-seed top-pose deviation s1 vs n0: median 0.787 A, max 20.260 A (n=44); A/A seed floor median 1.479 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, s1 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.003, 9DBP -0.000, 9HL2 -0.001, 9LLG +0.001, 9LV4 +0.000, 9PCQ +0.000, 9TH6 -0.003, 9TY2 -0.000, 9W3L -0.001, 9W89 +0.001, 9W8A -0.006
Per-complex mean DockQ change: 28VJ -0.004, 9DBP +0.027, 9HL2 -0.002, 9LLG -0.057, 9LV4 +0.005, 9PCQ -0.014, 9TH6 -0.002, 9TY2 -0.000, 9W3L -0.039, 9W89 +0.001, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 104 20.26 A, 9W89 seed 103 18.86 A, 9TH6 seed 103 12.51 A

### VERDICT blackhole: PASS

## No ground truth: s1 vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 13.520 | 0.785 | 4 | 3.067 / 15.695 | 0.895 / 0.791 | 0.779 | 0.895 | -0.0003 | 0 |

SUMMARY: blackhole PASS
