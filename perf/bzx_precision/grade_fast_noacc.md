# grade: fna vs f0, fast mode

Records: 96 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 44; paired seeds per complex: 28VJ 4, 9DBP 4, 9HL2 4, 9LLG 4, 9LV4 4, 9PCQ 4, 9TH6 4, 9TY2 4, 9W3L 4, 9W89 4, 9W8A 4

### FLOOR (A/A, f0 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 66 | 0.0077 | 0.0308 |
| lddt_ca | 66 | 0.0031 | 0.0045 |
| tm | 66 | 0.0117 | 0.0135 |
| lrmsd | 66 | 1.4296 | 4.0469 |
| irmsd | 66 | 0.2806 | 0.6125 |
| plddt | 66 | 0.0031 | 0.0047 |
| iptm | 66 | 0.0231 | 0.0630 |
| top-pose CA RMSD (A) | 66 | 1.854 | 5.027 |

### PAIRED (fna - f0, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0016 | [-0.0082, +0.0101] | higher |
| lddt_ca | +0.0016 | [-0.0005, +0.0047] | higher |
| tm | +0.0028 | [-0.0015, +0.0078] | higher |
| lrmsd | -0.3187 | [-1.3474, +0.5369] | lower |
| irmsd | -0.1626 | [-0.5812, +0.1532] | lower |
| plddt | +0.0008 | [-0.0002, +0.0019] | higher |
| iptm | -0.0009 | [-0.0246, +0.0224] | higher |

Same-seed top-pose deviation fna vs f0: median 1.200 A, max 20.272 A (n=44); A/A seed floor median 1.854 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): f0 24/44 = 54.5 %, fna 24/44 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.000, 9DBP -0.000, 9HL2 +0.004, 9LLG +0.003, 9LV4 +0.001, 9PCQ -0.001, 9TH6 -0.002, 9TY2 +0.002, 9W3L +0.001, 9W89 +0.002, 9W8A -0.001
Per-complex mean DockQ change: 28VJ -0.005, 9DBP +0.025, 9HL2 +0.000, 9LLG +0.021, 9LV4 +0.013, 9PCQ -0.002, 9TH6 +0.000, 9TY2 +0.000, 9W3L -0.037, 9W89 +0.001, 9W8A -0.000
Largest same-seed pose deviations: 9W8A seed 103 20.27 A, 9W89 seed 104 20.26 A, 9TH6 seed 103 11.11 A

### VERDICT blackhole: PASS

## No ground truth: fna vs f0 top pose, same seed (A/A = f0 across seeds)

| arch | input | A/A pairs | A/A CA RMSD med (A) | A/A CA-lDDT med | paired | CA RMSD med / max (A) | CA-lDDT med / min | in-fold CA-lDDT med | best-sample CA-lDDT med | pLDDT delta mean | failed |
|---|---|---|---|---|---|---|---|---|---|---|---|
| blackhole | l512 | 6 | 17.524 | 0.748 | 4 | 8.172 / 14.667 | 0.839 / 0.741 | 0.765 | 0.895 | +0.0023 | 0 |

SUMMARY: blackhole PASS
