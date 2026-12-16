# grade: g1a vs n0, normal mode

Records: 96 reps from 2 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0098 | 0.0294 |
| lddt_ca | 66 | 0.0023 | 0.0041 |
| tm | 66 | 0.0091 | 0.0143 |
| lrmsd | 66 | 1.0516 | 4.2634 |
| irmsd | 66 | 0.2903 | 1.2933 |
| plddt | 66 | 0.0029 | 0.0037 |
| iptm | 66 | 0.0178 | 0.0509 |
| top-pose CA RMSD (A) | 66 | 1.569 | 4.162 |

### PAIRED (g1a - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0032 | [-0.0050, +0.0140] | higher |
| lddt_ca | +0.0000 | [-0.0023, +0.0020] | higher |
| tm | -0.0059 | [-0.0183, +0.0018] | higher |
| lrmsd | -0.0120 | [-1.6559, +1.7207] | lower |
| irmsd | -0.0223 | [-1.4499, +1.1726] | lower |
| plddt | -0.0007 | [-0.0027, +0.0015] | higher |
| iptm | -0.0341 | [-0.0855, +0.0039] | higher |

Same-seed top-pose deviation g1a vs n0: median 1.034 A, max 24.271 A (n=44); A/A seed floor median 1.569 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, g1a 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.004, 9DBP -0.004, 9HL2 -0.003, 9LLG +0.004, 9LV4 -0.004, 9PCQ -0.005, 9TH6 -0.001, 9TY2 +0.006, 9W3L +0.000, 9W89 +0.004, 9W8A -0.002
Per-complex mean DockQ change: 28VJ +0.001, 9DBP -0.013, 9HL2 -0.015, 9LLG +0.047, 9LV4 -0.001, 9PCQ +0.020, 9TH6 -0.002, 9TY2 +0.001, 9W3L -0.002, 9W89 -0.001, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 102 24.27 A, 9TH6 seed 104 20.08 A, 9TH6 seed 103 19.46 A

### VERDICT blackhole: PASS

## No ground truth: g1a vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 14.421 | 0.754 | 4 | 15.052 / 18.774 | 0.771 / 0.714 | 0.769 | 0.836 | -0.0002 | 0 |

SUMMARY: blackhole PASS
