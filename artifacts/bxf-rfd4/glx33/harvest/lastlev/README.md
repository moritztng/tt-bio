# lastlev harvest (Galaxy .33, 2026-12-18T13:04-13:30Z)

Last pass of BXF-RFD4, run on the `v6fg_w8` stack (tree `535a83538` = `wk/rfn-bh-small`, lever string
`+pair_block_lofi,+trimul_t2pk,+trimul_t2_psig,+trimul_ln_fused,+trimul_t1b8_near,+trimul_t1_lofi,
+tok_exact_clean,+tok_cond_bcast,+tok_qkvg_packed,+tok_attn_mask_fused,+tok_rms_adaln_packed,
+tok_min_mm_f16,+tok_mm2d,+trimul_t1_fgmask,+trimul_t1_stats`), `rfd4_S336.yaml`, seed 42, 16 designs a
leg, 3 interleaved reps a leg, 1 process a chip, 160 W, zero harness errors on either chip.

## width_c0.json — chip 0, sample width on the final stack
| leg | card s/design (median) | paired card | AICLK med / min |
|---|--:|--:|---|
| `w8` | 7.4753 | 1.0000 | 1312 / 1281 |
| `w16` | 7.5065 | 0.9953 | 1300 / 1268 |
| `wauto` (picks 4, 4 lanes) | 8.2350 | 0.9077 | 1325 / 1293 |

`auto_width` still picks 4 on the V6 stack, so width 8 is **1.1017x** over the default here too: moving the
T1 budget with `trimul_t1_lofi` did not move `auto_width`'s pick. 16 is past the knee (0.9953x), so 8 is the
pick at 336 tokens, not "as wide as fits".

## levers_c1.json — chip 1, the last three unpriced levers
| leg | card s/design (median) | paired card (range) | digest vs base |
|---|--:|--:|---|
| base (stack) | 7.4466 | 1.0000 | — |
| `+trimul_t1_stats2` | 7.3736 | 1.0099 (1.0091-1.0110) | 0/16 same, rmsd 12.157 A, seq id min 0.372 |
| `+trimul_t2` `+pair_block_fast` | 7.4423 | 1.0006 (0.9998-1.0015) | 16/16 IDENTICAL, max 0 A |

`trimul_t1_stats2` is a 2.5 % regression on main and a 1.0 % win on the V6 branch: the LayerNorm it writes
for changed under it, so its sign is branch-shaped. Ungraded, and it lives on RFN's file, so BXF does not
claim it.

`trimul_t2` + `pair_block_fast` are **inert, and the identical digests prove it, not the flat timing**: each
is one arm of an `or` with a lever already on (`pair_block_fast or pair_block_lofi` at `trunk.py:1207,1323`;
`trimul_t2` or `trimul_t1`/`trimul_gin` at `pair_precision.py:699`). Both read as "taken" in
`extra_levers_read` while changing nothing. A reach counter says ALLOWED, a moved digest says FIRED.

Every clock is above the 1200 MHz artifact floor.
