# grade: fnew vs m0, fast mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, m0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0082 | 0.0250 |
| lddt_ca | 66 | 0.0018 | 0.0032 |
| tm | 66 | 0.0051 | 0.0091 |
| lrmsd | 66 | 0.9161 | 5.1402 |
| irmsd | 66 | 0.1526 | 1.6976 |
| plddt | 66 | 0.0023 | 0.0031 |
| iptm | 66 | 0.0282 | 0.0516 |
| top-pose CA RMSD (A) | 66 | 1.288 | 5.819 |

### PAIRED (fnew - m0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | -0.0027 | [-0.0122, +0.0059] | higher |
| lddt_ca | -0.0049 | [-0.0112, +0.0027] | higher |
| tm | -0.0030 | [-0.0079, +0.0026] | higher |
| lrmsd | +0.1554 | [-3.7459, +3.4609] | lower |
| irmsd | -0.0626 | [-1.2163, +0.7717] | lower |
| plddt | -0.0011 | [-0.0023, -0.0001] | higher |
| iptm | +0.0741 | [+0.0295, +0.1264] | higher |

Same-seed top-pose deviation fnew vs m0: median 1.767 A, max 23.014 A (n=44); A/A seed floor median 1.288 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): m0 24/44 = 54.5 %, fnew 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.005, 9DBP +0.001, 9HL2 +0.001, 9LLG +0.000, 9LV4 -0.002, 9PCQ -0.001, 9TH6 -0.001, 9TY2 -0.001, 9W3L -0.004, 9W89 -0.001, 9W8A +0.002
Per-complex mean DockQ change: 28VJ +0.004, 9DBP -0.026, 9HL2 -0.035, 9LLG +0.019, 9LV4 -0.002, 9PCQ -0.011, 9TH6 +0.015, 9TY2 -0.003, 9W3L +0.010, 9W89 -0.000, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 104 23.01 A, 9TY2 seed 101 20.82 A, 9W8A seed 103 20.17 A

### VERDICT blackhole: PASS

## No ground truth: fnew vs m0 top pose, same seed (A/A = m0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 15.016 | 0.780 | 4 | 16.781 / 23.022 | 0.779 / 0.768 | 0.782 | 0.847 | -0.0008 | 0 |

SUMMARY: blackhole PASS
