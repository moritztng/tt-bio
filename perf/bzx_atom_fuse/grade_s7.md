# grade: af vs n0, normal mode

Arms: base n0 under (model default, TT_BIO_LEVERS unset); test af under +opm_fused+atom_dit_fuse

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, n0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0097 | 0.0290 |
| lddt_ca | 66 | 0.0023 | 0.0043 |
| tm | 66 | 0.0098 | 0.0155 |
| lrmsd | 66 | 1.3568 | 4.9140 |
| irmsd | 66 | 0.3222 | 1.4170 |
| plddt | 66 | 0.0022 | 0.0031 |
| iptm | 66 | 0.0266 | 0.0549 |
| top-pose CA RMSD (A) | 66 | 2.034 | 5.045 |

### PAIRED (af - n0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0065 | [-0.0000, +0.0133] | higher |
| lddt_ca | -0.0006 | [-0.0016, +0.0003] | higher |
| tm | -0.0040 | [-0.0134, +0.0018] | higher |
| lrmsd | +0.2886 | [-1.0717, +1.6252] | lower |
| irmsd | -0.5551 | [-1.6789, +0.3751] | lower |
| plddt | +0.0008 | [-0.0002, +0.0020] | higher |
| iptm | -0.0140 | [-0.0332, +0.0026] | higher |

Same-seed top-pose deviation af vs n0: median 1.222 A, max 32.614 A (n=44); A/A seed floor median 2.034 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): n0 24/44 = 54.5 %, af 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ -0.000, 9DBP -0.000, 9HL2 -0.000, 9LLG +0.003, 9LV4 +0.001, 9PCQ +0.000, 9TH6 +0.000, 9TY2 +0.002, 9W3L +0.005, 9W89 -0.001, 9W8A -0.002
Per-complex mean DockQ change: 28VJ +0.001, 9DBP -0.013, 9HL2 +0.026, 9LLG +0.022, 9LV4 +0.003, 9PCQ +0.022, 9TH6 +0.000, 9TY2 +0.001, 9W3L +0.009, 9W89 -0.001, 9W8A +0.000
Largest same-seed pose deviations: 9TH6 seed 104 32.61 A, 9W89 seed 103 19.40 A, 9TH6 seed 102 15.51 A

| complex | A/A pose median (A) | af vs n0 same-seed median (A) | ratio |
|---|---|---|---|
| 28VJ | 0.96 | 0.56 | 0.59 |
| 9DBP | 0.95 | 0.36 | 0.38 |
| 9HL2 | 2.52 | 2.17 | 0.86 |
| 9LLG | 1.36 | 0.64 | 0.47 |
| 9LV4 | 0.69 | 0.37 | 0.53 |
| 9PCQ | 3.57 | 1.80 | 0.50 |
| 9TH6 | 12.74 | 13.59 | 1.07 |
| 9TY2 | 11.68 | 9.61 | 0.82 |
| 9W3L | 1.46 | 1.39 | 0.95 |
| 9W89 | 18.37 | 3.66 | 0.20 |
| 9W8A | 5.51 | 1.02 | 0.18 |

Complexes whose same-seed deviation exceeds their OWN A/A re-seed deviation: 1 of 11 ['9TH6'].
REPRODUCIBLE SUBSET (own A/A median <= 0.6 A): EMPTY, 0 of 11 complexes. The lowest per-complex A/A median on this panel is 0.69 A, so the 0.6 A bar is below what the panel reproduces against itself on EVERY complex and no lever can be read against it here. Pooled median 1.222 A; use the per-complex ratios above.
MOST REPRODUCIBLE SUBSET (own A/A median <= 1.2 A, 2x the bar, threshold fixed in code): 3 of 11 complexes ['28VJ', '9DBP', '9LV4'], 12 of 44 paired folds. Same-seed deviation on it: median 0.375 A, max 0.981 A, against the 0.6 A kill bar.

### VERDICT blackhole: PASS

## No ground truth: af vs n0 top pose, same seed (A/A = n0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 11.618 | 0.787 | 4 | 5.828 / 18.458 | 0.851 / 0.764 | 0.764 | 0.858 | -0.0009 | 0 |

SUMMARY: blackhole PASS
