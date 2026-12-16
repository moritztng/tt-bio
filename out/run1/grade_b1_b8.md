# grade: b8 vs b1, normal mode

Records: 248 reps from 1 run dirs; failed/non-finite folds: 0

## blackhole

Complexes 11; paired folds 88; paired seeds per complex: 28VJ 8, 9DBP 8, 9HL2 8, 9LLG 8, 9LV4 8, 9PCQ 8, 9TH6 8, 9TY2 8, 9W3L 8, 9W89 8, 9W8A 8

### FLOOR (A/A, b1 seed vs seed, median / mean of |diff|)

| metric | n pairs | median | mean |
|---|---|---|---|
| dockq | 308 | 0.0105 | 0.0228 |
| lddt_ca | 308 | 0.0038 | 0.0064 |
| tm | 308 | 0.0075 | 0.0123 |
| lrmsd | 308 | 1.5136 | 3.9505 |
| irmsd | 308 | 0.2434 | 1.4849 |
| plddt | 308 | 0.0052 | 0.0069 |
| iptm | 308 | 0.0286 | 0.0715 |
| top-pose CA RMSD (A) | 308 | 1.972 | 5.274 |

### PAIRED (b8 - b1, same seed; mean over complexes [95 % bootstrap CI])

| metric | mean delta | 95 % CI | better side |
|---|---|---|---|
| dockq | +0.0011 | [-0.0027, +0.0059] | higher |
| lddt_ca | +0.0022 | [+0.0011, +0.0036] | higher |
| tm | +0.0015 | [+0.0002, +0.0029] | higher |
| lrmsd | +0.2117 | [-0.0142, +0.4539] | lower |
| irmsd | +0.1196 | [-0.0010, +0.2933] | lower |
| plddt | +0.0009 | [-0.0003, +0.0021] | higher |
| iptm | +0.0087 | [-0.0060, +0.0267] | higher |

Same-seed top-pose deviation b8 vs b1: median 0.377 A, max 17.351 A (n=88); A/A seed floor median 1.972 A; kill bar 0.6 A.
Docking success (DockQ >= 0.23, top pose): b1 48/88 = 54.5 %, b8 48/88 = 54.5 %.
Per-complex mean pLDDT change: 28VJ +0.000, 9DBP +0.001, 9HL2 +0.001, 9LLG +0.003, 9LV4 +0.001, 9PCQ +0.003, 9TH6 -0.001, 9TY2 -0.001, 9W3L +0.004, 9W89 +0.001, 9W8A -0.004
Per-complex mean DockQ change: 28VJ -0.000, 9DBP +0.020, 9HL2 -0.011, 9LLG +0.007, 9LV4 +0.001, 9PCQ -0.000, 9TH6 -0.001, 9TY2 -0.000, 9W3L -0.002, 9W89 -0.000, 9W8A -0.000
Largest same-seed pose deviations: 9TH6 seed 101 17.35 A, 9TH6 seed 108 4.39 A, 9TY2 seed 107 3.55 A

### VERDICT blackhole: PASS

SUMMARY: blackhole PASS
