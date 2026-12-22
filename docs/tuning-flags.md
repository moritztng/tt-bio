# Tuning flags

tt-bio ships its device optimizations on by default. This page says what each one changes and what it
was measured against, so you can decide whether to turn one off. The flags are environment
variables. A boolean flag reads `1`, `true`, `yes` or `on` as on and `0`, `false`, `no` or `off` as
off; unset or empty means the default, and any other value raises instead of guessing.

Reference numbers are Boltz-2 on one Blackhole processor of a p300c (Tenstorrent QuietBox, the host
called qb2 below), 512 aa, 200 sampling steps, 3 recycles, `perf/size512/fixtures/cdk2x2_512.yaml`.
Fold ratios are paired: both arms are interleaved inside one process, so a ratio is never read
across two sessions.

"Identical" in the table below means the flag writes the same structure byte for byte on the shapes
it was measured on. "Moves" means the structure changes; the flag's section gives the size of the
move against the accuracy bar and the seed-to-seed spread.

| flag | default | scope | output with the flag on |
|---|---|---|---|
| [`BOLTZ2_TOKEN_DIT_SDPA`](#boltz2_token_dit_sdpa) | on | Boltz-2 | moves, inside the 298-residue bar |
| [`OF3_DIFFUSION_TRACE`](#of3_diffusion_trace) | on | OpenFold3, OpenBind-0 | identical |
| [`TT_BIO_AF2_G_BIAS_IN_MATMUL`](#bindcraft-2-round-kernels) | on; off in a BindCraft 2 round on Wormhole | AF2-IG, BindCraft 2 on Blackhole | within 0.12 A |
| [`TT_BIO_AF2_OPM_ROWS_IN_K`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | moves the forward, closer to float64 |
| [`TT_BIO_AF2_ROW_SDPA`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round, Blackhole only | BindCraft 2 on Blackhole | moves, inside the design-outcome bar |
| [`TT_BIO_AF2_TRANSITION_WS`](#bindcraft-2-round-kernels) | on | AF2-IG, BindCraft 2 | within 0.03 A for AF2-IG |
| [`TT_BIO_AF2_TRANSITION_RES`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round on Blackhole | BindCraft 2 on Blackhole | moves, design metrics not worse |
| [`TT_BIO_AF2_COL_DEPTH2`](#bindcraft-2-round-kernels) | on | AF2-IG, BindCraft 2 | within 0.30 A for AF2-IG; BindCraft 2 design metrics not worse |
| [`TT_BIO_AF2_T2CM`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round on Blackhole | BindCraft 2 on Blackhole | moves, design metrics not worse |
| [`TT_BIO_COL_MIX`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round, Blackhole only | BindCraft 2 | moves, inside the design-outcome bar |
| [`TT_BIO_TOK_MIN_MM_BH`](#tt_bio_tok_min_mm_bh) | off, opt-in (Blackhole only) | RFD4-Proteina on Blackhole | moves, inside the binder grade and under the seed spread |
| [`TT_BIO_TRIMUL_GIN_BIASED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round on Blackhole | BindCraft 2 on Blackhole | moves, design metrics not worse |
| [`TT_BIO_ATOM_AXIS_BUCKET`](#tt_bio_atom_axis_bucket) | on | | identical at 298 residues, not guaranteed at 512 |
| [`TT_BIO_ATOM_SHIFT_GATHER`](#tt_bio_atom_shift_gather) | on | | identical |
| [`TT_BIO_ATOM_KV_WINDOW`](#tt_bio_atom_tile_heads-tt_bio_atom_kv_window) | on | Protenix-v2, OpenDDE, PXDesign | identical |
| [`TT_BIO_ATOM_SDPA32`](#tt_bio_atom_sdpa32) | on | fp32 atom attention (normal mode) | moves, closer to float64 |
| [`TT_BIO_ATOM_SUPERSET_WINDOW`](#tt_bio_atom_superset_window) | on | Protenix-v2, OpenDDE, PXDesign | moves, inside the bar |
| [`TT_BIO_ATOM_TILE_HEADS`](#tt_bio_atom_tile_heads-tt_bio_atom_kv_window) | on | Protenix-v2, OpenDDE, PXDesign | identical |
| [`TT_BIO_BC2_IPA_DIST_REMAT`](#tt_bio_bc2_ipa_einsum-tt_bio_bc2_ipa_dist_remat) | on | BindCraft 2 | identical |
| [`TT_BIO_BC2_IPA_EINSUM`](#tt_bio_bc2_ipa_einsum-tt_bio_bc2_ipa_dist_remat) | on | BindCraft 2 | gradients move, designs graded |
| [`TT_BIO_BH_CLOCK_GATING`](#tt_bio_bh_clock_gating) | on | Blackhole | identical |
| [`TT_BIO_BH_DRAM_READ_SPLIT`](#tt_bio_bh_dram_read_split) | on | Blackhole | identical |
| [`TT_BIO_BH_ETH_DISPATCH`](#tt_bio_bh_eth_dispatch) | on for p150a where the installed ttnn supports it | Blackhole | unchanged on p150a (graded) |
| [`TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE`](#tt_bio_boltz2_keep_program_cache) | off | Boltz-2 | identical |
| [`TT_BIO_DEVICE_CONDITIONING`](#tt_bio_device_conditioning) | on | Boltz-2, BoltzGen | moves, closer to the experimental structure |
| [`TT_BIO_DEVICE_CONFIDENCE`, `TT_BIO_DEVICE_CONF_HEADS`](#tt_bio_device_confidence-tt_bio_device_conf_heads) | on | Boltz-2 | coordinates identical, confidence scores move |
| [`TT_BIO_DEVICE_TILIZE`](#tt_bio_device_tilize) | on | Protenix-v2, OpenDDE, PXDesign | identical |
| [`TT_BIO_DEVICE_ZINIT`](#tt_bio_device_zinit) | on | Boltz-2, BoltzGen | moves, flat against the experimental structure |
| [`TT_BIO_DIT_COND_HOIST`](#tt_bio_dit_cond_hoist) | on | Boltz-2, RF3 token DiT | moves, inside the 298-residue bar |
| [`TT_BIO_DIT_SHARED_COND`](#tt_bio_dit_shared_cond) | on | Boltz-2, BoltzGen | identical |
| [`TT_BIO_ESMC_MM`](#tt_bio_esmc_mm) | on for Wormhole | ESMC 300M / 600M | identical at the page batch |
| [`TT_BIO_ESMC_QKV_SPLIT`](#tt_bio_esmc_qkv_split) | on | ESMC 300M / 600M | identical |
| [`TT_BIO_ESMFOLD2_DEVICE_CONF`](#tt_bio_esmfold2_device_conf) | on | ESMFold2 | moves, inside the bar |
| [`TT_BIO_ESMFOLD2_DEVICE_TAIL`](#tt_bio_esmfold2_device_tail) | on | ESMFold2 | moves, inside the bar |
| [`TT_BIO_ESMFOLD2_DIFFUSION_TRACE`](#tt_bio_esmfold2_diffusion_trace) | on | ESMFold2 | identical |
| [`TT_BIO_ESMFOLD2_BIT_DRAW`, `TT_BIO_ESMFOLD2_PAIR_INIT`, `TT_BIO_ESMFOLD2_LM_COMBINE`, `TT_BIO_ESMFOLD2_OPM`, `TT_BIO_ESMFOLD2_ATOM_FFN_SPLIT`, `TT_BIO_ESMFOLD2_RELPOS_LOOKUP`](#esmfold2---fast-stack) | on with `--fast` on Blackhole | ESMFold2 | moves, inside the fast bar |
| [`TT_BIO_ESMFOLD2_SWA_WINDOW`](#tt_bio_esmfold2_swa_window) | on | ESMFold2 | moves, inside the bar |
| [`TT_BIO_FANIN_CAST_FUSED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_FUSE_BIAS_STACKS`](#tt_bio_fuse_bias_stacks) | on | Boltz-2, BoltzGen | moves, inside the 298-residue bar |
| [`TT_BIO_FUSE_MASK_ADD`](#tt_bio_fuse_mask_add) | on | | identical |
| [`TT_BIO_FUSE_NORM_RESIDUAL`](#tt_bio_fuse_norm_residual) | on | | identical |
| [`TT_BIO_FUSE_SCALE_ADD`](#tt_bio_fuse_scale_add) | on | fp32 operands | identical |
| [`TT_BIO_GATED_BW_FUSED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_GATED_GRAD_PACKED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_GATE_BW_FUSED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_GATE_GRANULARITY`](#tt_bio_gate_granularity) | 2 | | identical at every value |
| [`TT_BIO_HOST_LANE`](#tt_bio_host_lane) | on | Protenix-v2 | identical |
| [`TT_BIO_HOST_LEVERS`](#tt_bio_host_levers) | on | Boltz-2 | switches two other flags together |
| [`TT_BIO_LEAD_SUM_FUSED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_LEVERS`](#tt_bio_levers) | each model's graded set | Protenix-v2, Boltz-2 | moves, inside the seed-to-seed spread |
| [`TT_BIO_LNBW_FUSED`](#tt_bio_lnbw_fused) | on in a BindCraft 2 round, off elsewhere | BindCraft 2 | gradients only |
| [`TT_BIO_MM_LAYOUT`](#tt_bio_mm_layout) | off | training | moves |
| [`TT_BIO_MSA_LADDER`](#tt_bio_msa_ladder) | on | Boltz-2, BoltzGen | moves, closer to the experimental structure |
| [`TT_BIO_NOGRAD_INFERENCE`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_OPM_JOIN_PARTS`, `TT_BIO_OPM_PROJ_BATCH`](#msa-module-flags) | on | MSA models; graded on Protenix-v2 | join moves, inside the bar; projection batch identical |
| [`TT_BIO_OPM_LEGACY_LAYOUT`](#tt_bio_opm_legacy_layout) | off | | moves, inside the seed spread |
| [`TT_BIO_OPM_SMALL_DEPTH`](#tt_bio_opm_small_depth) | on | MSA depth 8 or less (AF2-IG, single-sequence folds) | moves, inside the bar |
| [`TT_BIO_OPM_SMALL_DEPTH_BMM`](#tt_bio_opm_small_depth) | on | same | identical |
| [`TT_BIO_PAIR_FFN_L1_FC1`](#tt_bio_pair_ffn_l1_fc1) | on | ESMFold2 | identical |
| [`TT_BIO_PAIR_INPLACE`, `TT_BIO_TRIMUL_INPROJ_ROWBLOCK_NORM`](#tt_bio_pair_inplace-tt_bio_trimul_inproj_rowblock_norm) | on | large pair tensors | identical |
| [`TT_BIO_PAIR_MM`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round; on for AF2 on Wormhole | BindCraft 2, AF2 and AF2-IG | moves, far inside the bar |
| [`TT_BIO_PAIR_LINEAR`](#bindcraft-2-round-kernels) | on, acts on Wormhole only | where `TT_BIO_PAIR_MM` acts | moves BindCraft 2, identical for AF2-IG |
| [`TT_BIO_PAIR_TRANSPOSE_FUSED`](#tt_bio_pair_transpose_fused) | on | pair tensors, forward and backward | identical |
| [`TT_BIO_PWA_FUSED_HEADS`, `TT_BIO_PWA_UNPADDED`](#msa-module-flags) | on | MSA models; graded on Protenix-v2 | moves, inside the bar |
| [`TT_BIO_PWA_BATCH_HEAD_WEIGHTS`](#tt_bio_pwa_batch_head_weights) | on | | identical |
| [`TT_BIO_PWA_FULL_HEADS_FUSED`](#tt_bio_pwa_full_heads_fused) | on | Boltz-2 (32-wide heads) | identical |
| [`TT_BIO_QKV_MM_RAGGED_M`](#tt_bio_qkv_mm_ragged_m) | on | AF2-IG's triangle attention at token counts that are not a multiple of 32 | identical for AF2-IG |
| [`TT_BIO_REBLOCK_PERMUTE_GATED`](#tt_bio_reblock_permute_gated) | on | | identical |
| [`TT_BIO_RF3_DIFFUSION_TRACE`](#tt_bio_rf3_diffusion_trace) | on | RoseTTAFold3 | identical |
| [`TT_BIO_RESIDUAL_L1`](#tt_bio_residual_l1) | on | | identical |
| [`TT_BIO_RNE_MASK`](#bindcraft-2-round-kernels) | on | BindCraft 2 (AF2 dropout) | identical |
| [`TT_BIO_SDPA_ADD_GRANULARITY`](#tt_bio_sdpa_add_granularity) | auto | | identical at every value |
| [`TT_BIO_SDPA_BAND_DIV_K`](#tt_bio_sdpa_band_div_k) | on | Blackhole | moves, inside the bar |
| [`TT_BIO_SDPA_FUSED_LARGE_S`](#tt_bio_sdpa_fused_large_s) | on | above 1024 tokens | moves, inside the seed spread |
| [`TT_BIO_SDPA_FUSED_PADDED`](#tt_bio_sdpa_fused_padded) | on | lengths with no dividing chunk (736, 928, 992 ...) | moves |
| [`TT_BIO_SDPA_GRID_Q_CHUNK`](#tt_bio_sdpa_grid_q_chunk) | on | | identical |
| [`TT_BIO_SDPA_WIDE_K`](#tt_bio_sdpa_wide_k) | on | twenty padded lengths | moves, inside the seed spread |
| [`TT_BIO_SOFTMAX_BW_FP32`](#tt_bio_softmax_bw_fp32) | on | training | gradients only |
| [`TT_BIO_SWIGLU_GATE_LEGACY`](#tt_bio_swiglu_gate_legacy) | on (Blackhole) | ESMFold2 | moves, inside the bar |
| [`TT_BIO_TOKEN_BUCKET`](#tt_bio_token_bucket) | on | | switches every model's token bucket |
| [`TT_BIO_TRANSITION_L1_ROWS`](#tt_bio_transition_l1_rows) | on | Blackhole | identical on the measured shapes |
| [`TT_BIO_TRIATT_B8`](#tt_bio_triatt_b8) | off | | moves, and depends on the core grid |
| [`TT_BIO_TRIATT_BW_EXP_21F`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_TRIATT_BW_FUSED`](#tt_bio_triatt_bw_fused) | on in a BindCraft 2 round, off elsewhere | BindCraft 2 | gradients only |
| [`TT_BIO_TRIATT_BW_QKV_PACKED`](#bindcraft-2-round-kernels) | on in a BindCraft 2 round | BindCraft 2 | gradients only |
| [`TT_BIO_TRIATT_DIVIDING_K`](#tt_bio_triatt_dividing_k) | on | OpenFold3 at 832 tokens | moves, inside the bar |
| [`TT_BIO_TRIATT_FUSED_QKVG`](#tt_bio_triatt_fused_qkvg) | on | | identical |
| [`TT_BIO_TRIATT_FUSED_QKVGB`](#tt_bio_triatt_fused_qkvgb) | on | | identical |
| [`TT_BIO_TRIATT_QK_MASK_PRELOAD`](#tt_bio_triatt_qk_mask_preload) | on | fused triangle attention | moves, inside the bar |
| [`TT_BIO_TRIMUL_FUSED_GOUT`](#tt_bio_trimul_fused_gout) | on | | identical |
| [`TT_BIO_TRIATT_GATE_EPILOGUE`](#tt_bio_triatt_gate_epilogue) | off | | identical |
| [`TT_BIO_TRIATT_HIFI_PAD_UP`](#tt_bio_triatt_hifi_pad_up) | on | BindCraft 2, and OpenFold3 at 544 and 608 tokens | moves, far inside the bar |
| [`TT_BIO_TRIATT_NARROW_Q_FALLBACK`](#tt_bio_triatt_narrow_q_fallback) | on | | identical on RoseTTAFold3, moves on OpenBind |
| [`TT_BIO_TRIATT_SDPA_HIFI_AB`](#tt_bio_triatt_sdpa_hifi_ab) | on at `openfold3.trunk` | OpenFold3 | moves, inside the seed spread |
| [`TT_BIO_TRIMUL_GIN_RAGGED`](#tt_bio_trimul_gin_ragged) | on for Wormhole | AF2-IG | moves, far inside the bar |
| [`TT_BIO_TRIMUL_PER_CHANNEL`](#tt_bio_trimul_per_channel) | on | up to 256 tokens | identical |
| [`TT_BIO_TRIMUL_GP_BANK_SPLIT`](#tt_bio_trimul_gp_bank_split) | on | | identical |
| [`TT_BIO_TRIMUL_MASK_AFTER_MOVE`](#tt_bio_trimul_mask_after_move) | on | | identical |
| [`TT_BIO_TRIMUL_MASK_L1`](#tt_bio_trimul_mask_l1) | on | | identical |
| [`TT_BIO_TRIMUL_MM_TRANSPOSE`](#tt_bio_trimul_mm_transpose) | on | | identical |
| [`TT_BIO_TRIMUL_TAIL_F1`](#tt_bio_trimul_tail_f1) | on | | identical |
| [`TT_BIO_TRIMUL_TAIL_F1_L1_OUT`](#tt_bio_trimul_tail_f1_l1_out) | on | | identical |
| [`TT_BIO_UNFUSED_SILU`](#tt_bio_unfused_silu) | off | | moves, and costs Protenix-v2 accuracy |
| [`TT_PROTENIX_CONF_DEVICE`](#tt_protenix_conf_device) | on | Protenix-v2, OpenDDE | coordinates identical, confidence within 1e-4 |

A blank scope means the flag names no model: it applies wherever a model reaches the code it
changes, and its section says which ones do. The OpenMP thread settings tt-bio fills in for per-card
workers are not flags of ours; they are covered at the end, under
[Idle host threads when a box is full](#idle-host-threads-when-a-box-is-full).

## BindCraft 2 round kernels

Default: on inside a BindCraft 2 round, off elsewhere. `TT_BIO_AF2_G_BIAS_IN_MATMUL` is the exception: it is
on for every AF2 fold (AF2-IG on Wormhole 4.26 -> 4.16 s per complex, structures within 0.12 A), and a round
keeps it on Blackhole and turns it off on Wormhole.

Kernels that delete DRAM round trips from the AlphaFold 2 Evoformer's gradient. Each is armed by
`bindcraft2.predictor(exact=False)` through `fast_round`, alongside
[`TT_BIO_LNBW_FUSED`](#tt_bio_lnbw_fused) and [`TT_BIO_TRIATT_BW_FUSED`](#tt_bio_triatt_bw_fused).
Outside a BindCraft 2 round every one keeps the composed path. On Wormhole
`TT_BIO_AF2_G_BIAS_IN_MATMUL` keeps it too: on three input seeds of the float64 gradient grade it
reads worse than the composed path on one seed and better on two, which does not settle it. Setting a flag to `0` turns that kernel off even inside
the round; `bindcraft2.predictor(fast=False)` turns all of them off together.

`TT_BIO_PAIR_MM` is now on in the round on both architectures. Its Wormhole round, six campaign
seeds against PD-L1 at binder length 80, accepted 11 designs of 30 trajectories where the composed
path accepted 12 (Fisher p=1.00), with mean pLDDT 0.893 against 0.885 and last-iteration ipTM 0.624
against 0.571. One iteration goes from 7.81 to 7.45 s on a Wormhole chip at 1000 MHz.

AF2 itself (AF2-IG, and the AF2 filter inside PXDesign) takes the `TT_BIO_PAIR_MM` path for its pair-track
linears on Wormhole, through its own lever set rather than the round. On one Wormhole chip at 1000 MHz
AF2-IG goes from 4.51 to 4.27 s per complex (three complexes, with a trailing control arm). Across three PD-L1 complexes ipTM moves by at most 0.0004 and the
structures by 0.02 to 0.06 A, and 0.45 A on the complex that does not bind (ipTM 0.10).

`TT_BIO_PAIR_LINEAR` saves 0.07 to 0.10 s per BindCraft 2 iteration on a Wormhole chip at 1000 MHz (about
5.41 to 5.34 s). It is not bit-exact in the round. PD-L1 campaigns at binder length 80 accepted designs at
the same rate with it as without (8 of 25 trajectories against 9 of 30), with mean ipTM 0.808 against 0.807
and pLDDT 0.897 against 0.901. AF2-IG structures are bit-identical with it on.

| flag | what it replaces |
|---|---|
| `TT_BIO_GATED_BW_FUSED` | The triangle multiplication's move back plus its two sigmoid-gate gradients, about 16 calls, become one kernel. |
| `TT_BIO_GATED_GRAD_PACKED` | That kernel writes its gradients straight into the in-projection's gradient, so the concat that joined four slices is gone. |
| `TT_BIO_GATE_BW_FUSED` | Every other sigmoid-gate multiply's gradient as one kernel instead of seven eltwise calls. |
| `TT_BIO_NOGRAD_INFERENCE` | The round's two forwards that record nothing run the fused forward kernels the gradient hook used to turn off. |
| `TT_BIO_AF2_G_BIAS_IN_MATMUL` | Triangle attention's gate bias joins its matmul instead of a separate broadcast add. |
| `TT_BIO_LEAD_SUM_FUSED` | The triangle-attention backward's bias-gradient sum as one kernel instead of permute, reduce, permute. |
| `TT_BIO_TRIATT_BW_QKV_PACKED` | The triangle-attention backward writes q, k and v gradients packed, so their concat is gone. |
| `TT_BIO_TRIATT_BW_EXP_21F` | A shorter exp in the triangle-attention backward's softmax recompute. |
| `TT_BIO_FANIN_CAST_FUSED` | A gradient with several consumers is summed and cast in one pass instead of two. |
| `TT_BIO_PAIR_TRANSPOSE_FUSED` | The pair tensor's i/j swap as one move kernel, forward and backward. |
| `TT_BIO_PAIR_MM` | Pair-track linears and their input gradients on `minimal_matmul` with a per-shape block table, ReLU fused at pack. |
| `TT_BIO_PAIR_LINEAR` | On Wormhole, the bias-free pair linears and their input gradients, including the pair-bias projection to the head count, run on a kernel that keeps the whole weight in L1 on every core, so all cores work instead of the 32 of 72 `minimal_matmul` uses at 128 output channels. |
| `TT_BIO_COL_MIX` | The MSA column attention over a round's two MSA rows runs its 13 elementwise programs between the projections as one kernel, and their gradients as one more (`col_mix` in `TT_BIO_TAPED_KERNELS`). About 2,600 fewer programs a gradient iteration. Blackhole only until it has a Wormhole round. Over 30 PD-L1 trajectories it accepted 9 designs against 8 without it and completed 16 against 16. |
| `TT_BIO_AF2_ROW_SDPA` | Routes AF2's MSA row attention with pair bias through the fused triangle-attention SDPA and its fused backward (`tri_att_sdpa_hifi`) by folding MSA rows into the head axis. Cuts 1,158 programs per gradient iteration (-0.066 s/it synced, -0.032 s/it derived device at the row-attention sites on Blackhole). Blackhole only until it has a Wormhole round. Over 27 PD-L1 trajectories it accepted 13 designs against 8/30 (TT-REF) and 10/34 (GPU), and completed 17/27 against 16/30. |
| `TT_BIO_AF2_OPM_ROWS_IN_K` | The outer product mean sums its MSA rows inside one contraction instead of one product per row. Acts only with more than one MSA row, which a BindCraft 2 round has. Both boards. |
| `TT_BIO_RNE_MASK` | The dropout keep-mask multiply and the residual add after it as one kernel, so the masked update is never written. On by default, not only in the round: only a round draws dropout masks. |
| `TT_BIO_AF2_TRANSITION_WS` | AF2's pair Transition (LayerNorm, fc1, ReLU, fc2) as one program with both weights in L1, so the normed input and the 4x-wide hidden never reach DRAM. In a round its backward is two programs (`pair_relu` in `TT_BIO_TAPED_KERNELS`). On for every AF2 fold, not only in the round. |
| `TT_BIO_AF2_TRANSITION_RES` | Folds the residual add after AF2's pair Transition into `pair_relu`, with a matching tape entry for the recorded round. Blackhole only. |
| `TT_BIO_AF2_COL_DEPTH2` | The MSA column attention over two MSA rows in closed form: with two keys the softmax is a sigmoid of the logit gap, so it runs in the MSA's own layout instead of a transposed one where each 32-row tile holds 2 real rows. On for every AF2 fold, not only in the round. |
| `TT_BIO_AF2_T2CM` | In the forwards a round does not record, the triangle multiplication's output tail and the residual add after it as one kernel, so the update is never written. Blackhole only. |
| `TT_BIO_TRIMUL_GIN_BIASED` | In the same forwards, the triangle multiplication's biased input projection, its gate and the channel move as one kernel per channel chunk, so the projection is never written whole. Blackhole only. |

**Accuracy.** Each was graded on its own against a float64 reference of an Evoformer block's VJP
at 288 tokens, blocks 0, 3 and 7. The largest move any of them makes is 6e-4 rel L2 (pair_mm on
block 0's MSA gradient) against a bf16 floor of 0.034 to 0.074; four move nothing at six digits,
and the kernels that replace eltwise chains are closer to float64 than the chains they replace
(the fused gate gradient reads 1.66e-3 against 2.2e-3 to 4.2e-3). With a float32 cotangent the
composed gate gradient came back bfloat16 at 0.117 rel L2; the fused one keeps float32.

On Wormhole the set was graded as a stack, with the fused layer-norm backward, on the whole
4 + 48 block design gradient against float64 (`perf/spd/bc2_stack_grade.py`, 128 tokens). Over
three input seeds dL/dlogits reads 0.167, 0.350 and 0.943 rel L2 with them on, 0.174, 0.346 and
0.940 with them off, and the forward loss is identical. The seeds move the grade far more than the
kernels do.

**Speed.** On a BindCraft 2 round at 288 tokens, three trajectories on one p300c chip, the eleven
together take the round from 5.70 to 4.50 s (1.27x; arm means of three, 5.48-5.81 against 4.40-4.64), arms alternated in one
sitting at AICLK 1350 sampled during every arm. The host was shared with other campaigns
(load1 8 to 13), which slows both arms; a second sitting under the same load read 1.275x.

`TT_BIO_RNE_MASK` rounds the multiply and the add exactly as the two separate calls do. On a
Wormhole chip at 1000 MHz a BindCraft 2 round writes the same gradient digest with it on and off,
in 648 fewer calls, and one iteration goes from 5.70 to 5.64 s (two arms each, alternated on one
chip, PD-L1 at binder length 80). On a p150a the kernel alone is 0.18 against 0.21 ms at the
round's 195 tokens.

`TT_BIO_AF2_TRANSITION_WS` is on for AF2-IG too. At 195 tokens it takes the Evoformer from 2.88 to
2.75 s on a Wormhole chip at 1000 MHz and from 1.76 to 1.66 s on a p150a at 1350 MHz; the structure
moves 0.030 A all-atom and ipTM 0.8077 to 0.8096. Against float64 the fused Transition reads 4.34e-3
rel RMS where the composed one reads 4.35e-3. In a BindCraft 2 round on Wormhole one iteration goes
from 5.40 to 5.20 s (two arms each, alternated on one chip at 1055 MHz, PD-L1 at binder length 80).
It does not change what BindCraft 2 designs: over six full PD-L1 campaigns per arm on Wormhole it
accepted 9 binders against 8 without it, completed 11 of 30 trajectories against 14 (Fisher p = 0.60),
and the last-iteration i_pTM per trajectory averaged 0.52 against 0.56 (permutation p = 0.57).

**Sizes.** With all of them on, a p300c chip runs 192, 352, 576 and 864 tokens to a completed
gradient round; 864 peaks at 27.04 GB resident with 7.19 GB free.

`TT_BIO_AF2_OPM_ROWS_IN_K` came later and is graded separately. It changes the forward, closer to
float64 (outer-product rel L2 3.52e-3 to 2.93e-3), and leaves the VJP's per-row products as they
were; on the teacher-forced float64 block VJP with two MSA rows no block moves by more than
0.0017. Together with a ReLU backward that now gates its multiply in place (bit-exact, no flag),
it takes the 288-token round on a p300c from 4.055 to 3.946 s, 1.028x, six arms alternated at
AICLK 1350 with disjoint ranges.

`TT_BIO_AF2_T2CM` and `TT_BIO_TRIMUL_GIN_BIASED` came later still and were graded together. They act on
the forwards a round does not record (recycles and validation folds), and take one PD-L1 iteration on a
p150a from 2.323 to 2.201 s, 1.055x (A/B/A at AICLK 1350, nine warm trajectories per arm, A arms 2.338
and 2.308). Against float64 at 224 tokens the fused tail reads 0.0072 rel L2 where the composed ops read
0.0048, and the biased projection 0.0029 to 0.0031 against 0.0029. On designs, 30 PD-L1 trajectories on a
p300c chip accepted 9 binders where the stock B200 reference accepted 10 of 34 and the TT reference 8 of
30, with no design metric significantly different (Holm over 17 tests). That run detects only a shift of
about 0.7 SD, so it rules out a gross regression rather than proving the designs equivalent. Both stay
off on Wormhole, where they were not graded, and outside the round: with both on, AF2-IG's trunk moves
ipTM by 0.006 against its 0.005 bar.

`TT_BIO_AF2_TRANSITION_RES` folds the residual add after the pair Transition into `pair_relu` on both
taped and untaped forwards. On a Blackhole Galaxy chip at AICLK 1350 (interleaved census A/B, 6 legs per
arm), synced device time on the changed sites drops from 0.240 to 0.200 s/it (per-site min; 0.370 to 0.281
by median). Against float64, the fused forward reads 0.0018 rel L2 and the backward 0.0078, matching the
composed path. On designs, 29 PD-L1 trajectories accepted 8 binders (17 completed) against 10 of 34 on B200
and 8 of 30 on the TT reference, with no metric significantly different and no NaN or collapse. It stays
off on Wormhole and outside the round, where it was not graded.

## `BOLTZ2_TOKEN_DIT_SDPA`

Default: on, Boltz-2 only.

The token-level DiT attention ran as an explicit score matrix: materialise 16x512x512 scores, read them back, softmax, read them again. The fused SDPA never writes them out.

**Accuracy: not bit-exact.** The kernel holds its exponentiated scores in bf16 where the explicit path held fp32. A 298-residue control moves 0.1775 Å CA and 0.3837 Å all-atom, inside its 0.35 Å CA bar, and pLDDT goes up rather than down, 0.909487 to 0.913597.

**Speed: 1.105x on the fold** with `TT_BIO_ATOM_AXIS_BUCKET` (22.195 s to 20.079 s at 512 residues on Blackhole) and 1.400x on the diffusion sampler. On its own it is worth 1.100 s.

## `OF3_DIFFUSION_TRACE`

Default: on. OpenFold3 and OpenBind-0 capture one diffusion step as a device trace and replay it for every
step, so the host stops dispatching the step's ops one at a time. If the trace cannot be captured, the fold
runs the step-by-step path. `OF3_DIFFUSION_TRACE=0` forces that path.

**Accuracy: identical.** Traced and step-by-step folds give the same output digest on a Blackhole p150a and
a p300c.

**Speed:** the 512-aa OpenFold3 fold on a Blackhole p150a at 1350 MHz takes 15.1 to 15.8 s traced against
17.8 to 18.9 s step by step (same card, arms interleaved, medians of three warm folds per run).

## `TT_BIO_ATOM_AXIS_BUCKET`

Default: on.

The atom axis used to be bounded by the worst case, every token a tryptophan. Sizing it on the real atom count gives 4480 atoms at 512 residues where the old bound gave 7168, which takes the atom transformer from 224 attention windows to 140. Ninety-five of the windows it deletes never held an atom.

The bucket is a multiple of 32 for any composition. That is what lets `TT_BIO_TOKEN_BUCKET=0` and an off-lattice token count be used together.

**Accuracy: byte-identical at 298 residues.** At 512 it reassociates one matmul's contraction, so the structure is not guaranteed bit-for-bit there.

**Speed: 0.997 s of a 512-residue Boltz-2 fold** on its own.

## `TT_BIO_ATOM_SHIFT_GATHER`

Default: on.

The atom transformer attends within a sliding window. Upstream assembles each window's key set by
multiplying the atom sequence with a one-hot selection matrix. That selection is a contiguous run of
atoms, so tt-bio shifts the sequence once and slices the runs straight out of it.

**Accuracy: identical.** Fifty-six timed folds across two trees wrote one structure per tree, byte
for byte, in both arms, pLDDT equal to six places. Off the device, the slice reproduces the reference
gather under `torch.equal` at every window count the fold produces, padded and unpadded, and refuses
four negative controls (`perf/b2z2_elision/test_shift_equiv.py`).

**Speed: 1.01985x on the fold** (19.8545 s to 19.4680 s, 20 folds per arm, all 10 paired reps
positive), 1.07562x on the sampling stage, which is where the whole gain is. Re-measured at
2f5072d8, the tree the benchmark cell was published from then: 19.7275 s to 19.324 s, eight folds
per arm interleaved ABBA, every pair positive, median 1.02138x against an A/A floor of 1.00886x
worst case.

tt-bio decides on the selection matrix, not on the shape of it: it reconstructs the matrix a centred
sliding window would produce and compares entry by entry, once per fold, for 2.6 ms of host time at
512 residues. A model whose atom attention selects a different key set, or pads its matrix
differently, fails that comparison and keeps the matrix multiply. No model name appears in the
condition.

Reading the matrix rather than its shape is the whole safety argument. The atom axis is padded out
to a bucket, and the selection matrix is empty in the windows past the real atom count, so that
matrix and a same-shaped one that selects real atoms there are two different transforms with
identical dimensions. An earlier version of this optimization looked at the shapes only, got those
windows wrong, and still wrote the identical structure, because the attention mask is built from the
same matrix and discards exactly the entries the selection got wrong. Nothing the model outputs
distinguishes the two, at any size. The matrix comparison does.

## `TT_BIO_ATOM_SUPERSET_WINDOW`

Default: on.

The Protenix atom transformer attends each block of 32 atoms over a 128-atom key window that starts
48 atoms to its left, so the window never lines up with the device's 32-row tiles. tt-bio built
every window by copying rows one at a time (a gather in bf16, a loop of slices in fp32), and that
copy was most of the module's time. With this flag each block attends over the five whole tiles
around it instead (160 keys). The 32 extra keys and every key the window mask excludes get a bias
of -1e9, folded once per fold into the per-block pair bias, so they carry zero weight and the
attention is the same function. The windows become five aligned slices and one concat.

**Accuracy: the same attention up to rounding.** In float64 the superset output matches the
128-key window to 1e-12 at 33 to 5,919 atoms and one to five samples
(`tests/test_atom_superset_window.py`). On the device the softmax and attn@v reduce over 160 keys
instead of 128, so the result is not bit-exact. It was graded together with
`TT_BIO_ATOM_TILE_HEADS` and the triangle-attention flags `TT_BIO_SDPA_FUSED_PADDED` and
`TT_BIO_TRIATT_QK_MASK_PRELOAD` on Protenix-v2, 11 complexes x 4 seeds: the same-seed top-pose deviation
has a median of 0.31 A on Wormhole and 0.10 A on Blackhole against the 0.60 A bar, while re-running
with another seed moves it 0.8 A. Docking success and every confidence score are unchanged within
their confidence intervals.

**Speed** of that set on the Protenix-v2 730-token fold: 505.85 to 454.98 s on a Wormhole Galaxy
chip at 1000 MHz (1.11x), 247.98 to 213.89 s on a Blackhole p150a at 1350 MHz (1.16x). The atom
attention module alone goes from 29.1 to 9.9 ms per call on Wormhole and 15.4 to 4.7 ms on Blackhole.
`TT_BIO_ATOM_SUPERSET_WINDOW=0` restores the windowed path.

## `TT_BIO_ATOM_TILE_HEADS`, `TT_BIO_ATOM_KV_WINDOW`

Default: on. Both write the identical structure.

`TT_BIO_ATOM_TILE_HEADS` splits the superset path's query, key and value heads and merges the
output without leaving tile layout, instead of a row-major pad and permute each way.
`TT_BIO_ATOM_KV_WINDOW` acts when the atom attention runs as one fused kernel (`TT_BIO_ATOM_SDPA32`
in normal mode, `atom_sdpa` under `--fast`): the kernel reads each block's keys, values and queries
straight from the head tensor as sliding windows, so the five slices and the concat are gone.
On a Wormhole chip it halves the fused call: 6.28 to 3.03 ms in fp32 and 3.08 to 1.46 ms in bf16.

## `TT_BIO_ATOM_SDPA32`

Default: on.

Normal mode runs the atom attention in fp32 as four device calls: scores, scale plus bias, softmax,
and the weighted sum of values. This flag runs all four as one fused fp32 attention kernel, the same
recipe the diffusion transformer uses. It is inert in bf16, where `--fast` already fuses this site.

**Accuracy: moves, closer to float64.** Against a float64 evaluation of the same operands the fused
kernel reads rel_rms 0.0217, the four calls 0.0265. On Protenix-v2, 11 complexes x 4 seeds on
Wormhole, the same-seed top-pose deviation has a median of 0.05 A against the 0.60 A bar and every
paired metric's confidence interval covers zero.

**Speed: 1.03x on the fold**, 450.58 to 436.39 s on the Protenix-v2 730-token fold on a Wormhole
Galaxy chip at 1000 MHz (n=3 each, same chip). The atom attention call goes from 9.93 to 3.03 ms
with `TT_BIO_ATOM_KV_WINDOW`. `TT_BIO_ATOM_SDPA32=0` restores the four calls.

## `TT_BIO_BC2_IPA_EINSUM`, `TT_BIO_BC2_IPA_DIST_REMAT`

Default: both on, BindCraft 2 only. They rewrite two statements of BindCraft 2's own
`InvariantPointAttention.__call__`, which runs on the host CPU under JAX, not on the device.

`TT_BIO_BC2_IPA_EINSUM` replaces the attended-point reduction
`jnp.sum(attn[..., None] * x, axis=-3)`, run once per coordinate, with one einsum over the
concatenated x/y/z. It is the same contraction written as a batched matmul, and it stops three
`[N, N, heads, points]` f32 products being materialised in the forward and again in the backward.

`TT_BIO_BC2_IPA_DIST_REMAT` wraps the point term of the IPA logits in `jax.checkpoint`. The q - k
differences it builds are what the backward of `x*x + y*y + z*z` needs, so BindCraft 2's gradient
stacks them through the structure module's `hk.scan`: about 51 MB a layer at 211 tokens. With the
checkpoint only q, k and the head weights are kept and the differences are recomputed.

**Speed: -0.42 s/iter on Blackhole**, 9.221 / 8.873 / 9.366 s/iter off/on/off against a 9.294 s
off-mean, one p150a card at a 1350 MHz mean over 230 in-run samples, 30,343 ttnn calls in every arm.
On a Wormhole Galaxy chip at 1000 MHz the grading pool read a 7.28 s/iter median off against 6.44 on.

**Accuracy: the remat is bit-exact** (same operations on the same inputs). The einsum changes the
summation order, so gradients move by 2e-7 to 1.5e-6 rel L2 and designs are graded, not compared:
over three 30-trajectory batches of PD-L1 binder-80 campaigns the stack accepted 30/80 trajectories
against 22/90 for the default, with last-trajectory i_pTM 0.574 against 0.518.

## `TT_BIO_BH_CLOCK_GATING`

Default: on, Blackhole only.

Each Tensix core clocks its math units, register blocks and NoC interface only while it uses them.
tt-metal's Blackhole firmware already contains the routine that turns this on but does not call it;
tt-bio builds the firmware from a private copy of ttnn's sources with the call in place, the same way
as `TT_BIO_BH_DRAM_READ_SPLIT`.

A chip under load runs at whatever clock its power limit allows. Without gating, an open p300c chip
draws about 58 W doing nothing; with it, about 40 W. During a fold the same saving shows up as a
higher clock: a batch of eight 512-token Boltz-2 folds ran 2.4 % faster on a p300c, 3.70 s against
3.79 s per fold (clock 1293 against 1256 MHz, four interleaved pairs, every pair faster).

**Accuracy: identical.** Gating changes when a unit is clocked, not what it computes; the coordinates
are bit-identical.

The firmware is compiled at device open instead of loaded prebuilt, which adds about 4 s to an open
with a cold cache. The setting stays on the chip after the process exits, until the chip is reset.
`TT_BIO_BH_CLOCK_GATING=0` keeps the prebuilt firmware (on a chip that ran gated, reset it to measure
the difference).

## `TT_BIO_BH_DRAM_READ_SPLIT`

Default: on, Blackhole only.

A device kernel's DRAM read larger than 2 KiB is issued as reads of at most 2 KiB. On Blackhole a
large DRAM read next to other cores' DRAM writes can lose its response and hang the chip; newer
tt-metal releases work around it the same way (tenstorrent/tt-metal#59622), and the ttnn wheels
tt-bio runs on predate the fix. tt-bio applies it by compiling kernels from a private copy of ttnn's
headers with that one function patched, so the installed package is never edited.

**Accuracy: identical.** The same bytes arrive, only in smaller pieces.

`TT_BIO_BH_DRAM_READ_SPLIT=0` compiles against the stock headers. A `TT_METAL_RUNTIME_ROOT` you set
yourself is respected and the patch is not applied.

## `TT_BIO_BH_ETH_DISPATCH`

Default: on when the installed ttnn supports it, on single-chip Blackhole boards (p150a) only. Stock ttnn
does not support it, so after a plain `pip install` this flag does nothing.

A Blackhole chip normally gives one column of Tensix cores to the command queue, so tt-bio computes on
11x10 cores. With Ethernet dispatch the command queue runs on idle Ethernet cores and tt-bio gets all
12 columns, 120 cores (+9.1 %). Stock ttnn 0.68.0 cannot fit the dispatch kernels in an Ethernet core's
firmware region. A ttnn built with [`scripts/ttnn_bh_eth/build_wheel.sh`](../scripts/ttnn_bh_eth/build_wheel.sh)
can: it builds tt-metal v0.68.0 with one patch, using the release wheel's toolchain, and labels the
wheel `0.68.0+bh.eth2`, which tt-bio's `ttnn==0.68.0` pin accepts. At startup tt-bio reads the
installed ttnn's Ethernet-kernel limit and uses Ethernet dispatch only when it is large enough.

**Accuracy: unchanged on p150a.** With 120 cores some matmuls split differently, so a fold can come out
slightly different from Tensix dispatch (Protenix-v2 at 730 tokens is byte-identical on 4 seeds; at 256,
1024 and 1536 tokens it is not). Graded against ground truth on 11 complexes x 4 seeds, Ethernet and
Tensix dispatch score the same: DockQ, lDDT, TM and pLDDT deltas all within noise, 32 of 44 docked with
either. Repeated folds of the same input on p150a match exactly. On a p300c board it is not run-to-run
deterministic: repeated normal-mode folds of one input differed on both chips (worst 0.73 A RMSD, over
the 0.60 A bar), while Tensix dispatch matched 8 of 8. So on p300c it stays off unless you set
`TT_BIO_BH_ETH_DISPATCH=1`.

**Speed: 1.036x normal, 1.045x fast** on the Protenix-v2 730-token fold on a Blackhole p150a at
1350 MHz: 130.46 to 125.89 s normal, 109.68 to 104.96 s fast (n=3 warm each, same chip). On a p300c
chip, forced on: 1.030x normal, 1.057x fast. Wormhole is unaffected: a single Wormhole chip already
dispatches on Ethernet.

`TT_BIO_BH_ETH_DISPATCH=0` keeps Tensix dispatch.

## `TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE`

Default: off. Boltz-2 keeps its compiled device programs from one fold to the next and clears them only
when the next fold needs different ones: a different shape for any input feature (tokens, atoms, MSA
rows, templates, batch), a different number of samples or sampling steps, or the affinity model instead
of the structure model. A server folding many inputs of the same size skips rebuilding every program on
each fold. `TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE=1` never clears the cache at all; it exists for profiling.

**Accuracy: identical.** A stream of 22 folds over 11 complexes of 515 to 791 tokens, sizes alternating,
each folded twice in one process, wrote the same structures and confidences byte for byte as each
complex folded in a fresh process, and did not run out of memory.

**Speed: 0.12 s a fold** at 512 residues on one Blackhole Galaxy chip at 1337-1350 MHz (9.11 to 8.99 s
median over five interleaved pairs on the same chip, faster in four), whenever the previous fold had the same
shapes.

## `TT_BIO_DEVICE_CONDITIONING`

Default: on, Boltz-2 and BoltzGen.

Boltz-2's diffusion conditioning reads the trunk's pair tensor three times, and upstream does all
three on the host: the pairwise conditioner, the 24-layer token bias stack, and the atom encoder's
`z_to_p_trans`. Each one is a channel map applied independently at every (i, j), so this flag runs
them on the card, where the trunk has just left the tensor. Only the `[n, n, 16]` projection the
atom encoder actually consumes comes back, and the token bias never leaves the device at all: it
goes straight into the diffusion cache, which used to upload the host's copy of it.

**Accuracy: not identical.** The device does this in bf16 where the host did it in fp32, and it
uses the fused bias stack, so the structure moves. It is scored against the experimental structure
1HCL rather than against the previous coordinates, four seeds per arm, both arms in one process.
Native CA-lDDT goes up on both pseudo-domains at 512 residues, 0.93732 to 0.94036 and 0.91573 to
0.91860 as a mean of four seeds, and is flat at 298 residues, 0.96742 against 0.96741. Native
CA-RMSD moves the same way. Three of the four seeds move 0.15 to 0.29 Å per pseudo-domain at 512
residues and the fourth moves 1.26 to 1.51 Å, against a seed floor of 0.97 to 1.87 Å over the same
pairs. That fourth seed is a basin, not a loss: it is the worst fold either arm produced, native
CA-lDDT 0.92021 and 0.89702 on the host path where every other host seed is above 0.9397 and
0.9136, and the device arm puts it back with the rest at 0.93585 and 0.91317. At 298 residues the
move is 0.19 to 0.39 Å against a 0.79 to 1.25 Å floor.

**Speed: 17.989 s against 18.773 s, a 512-residue fold.** Both arms in one process on one card,
interleaved as base / device / base inside every rep so drift cannot land on one arm, cold fold
discarded, 8 device folds against 16 host folds, under benchlock on an idle box. qb2, one Blackhole
processor of a p300c board, physical card 0, ttnn 0.68.0, 3 recycles, 200 sampling steps, one
sample, seed 0, templates off. Median ratio 1.04358x against an A/A floor of 0.99824x drawn from
the two host folds that bracket each device fold, and every device fold in the run is faster than
every host fold in it. Spread is 0.90 % on the device arm
(`perf/b2z2_cond/out/timing_qb2c0.json`).

`TT_BIO_DEVICE_CONDITIONING=0` restores the host path and the previous coordinates.

BoltzGen runs the same device module: its trunk keeps the pair tensor on the card, and the rest of
its atom conditioning reads the device's `[n, n, 16]` projection. Graded together with
`TT_BIO_FUSE_BIAS_STACKS` as BoltzGen's design bar asks (confidence and filter metrics, since a
design rollout decorrelates under any numeric change): 64 designs over 8 seeds on a Wormhole chip,
filter pass 64 of 64 in both arms and every confidence change inside its 95 % interval around zero
(design ipTM -0.005 [-0.030, +0.021], design pTM -0.006 [-0.025, +0.010]). A 512-residue design takes
70.0 s instead of 76.2 s on a Wormhole chip at 1000 MHz; on a Blackhole p150a the change is inside
the run-to-run spread. No other model reaches the pair track at all.

## `TT_BIO_DEVICE_CONFIDENCE`, `TT_BIO_DEVICE_CONF_HEADS`

Default: both on, Boltz-2 only.

Boltz-2 scores the structure it just predicted with a confidence head, and upstream builds that
head's input on the host: it normalises the trunk's pair tensor, adds the relative-position
encoding, the token bonds and the contact conditioning, broadcasts the single representation into
it and embeds the distogram. Every one of those is a channel map at each (i, j), and the trunk has
just left the pair tensor on the card, so `TT_BIO_DEVICE_CONFIDENCE` does the assembly there. It
also deletes the upload that used to feed the head's own pairformer: 134 MB of fp32 at 512
residues, replaced by an index map.

`TT_BIO_DEVICE_CONF_HEADS` continues the same idea past the pairformer. The pae and pde
projections and the bin contractions behind them run on the card, and only the three aggregated
numbers per token pair come down instead of a tile's worth of bin logits: 67.1 MB to 2.097 MB at
512 residues, 32.0x fewer bytes. It is built on top of `TT_BIO_DEVICE_CONFIDENCE` and is measured
with it, so set them together or not at all.

The win is the deleted host work, not the smaller download, and on Blackhole the download is
deliberately not the smaller one. Narrowing the readback needs a row-major layout, and a row-major
readback on Blackhole runs at a flat 159 MB/s: 0.524 MB through 8.389 MB, 256 to 1024 residues,
every rung within 2 MB/s of that, against 1.8 to 3.9 GB/s for the tiled read. An 8x byte saving
does not cover an 11 to 23x rate penalty, so the narrow shape loses at every rung of the size
ladder, 3.72 ms against 1.13 at 256 residues, 14.40 against 4.88 at 512 and 57.50 against 42.29 at
1024 (`perf/b2z2_confptm/download_shape_*_qb2_c0.json`, 20 interleaved reps per rung with the
three variants asserted bit-identical first). Wormhole ranks them the other way round, 17.500 ms
narrow against 32.644 tiled, and that is the machine the choice was originally fitted on, so the
head picks its download shape by `is_wormhole()`: slice on the card there, slice on the host here.
Scored inside a real fold with both arms interleaved in one process, picking the right one is
worth 9.61 ms of download plus the 0.64 ms untilize it no longer does at 512 residues, and 3.15
plus 0.56 ms at 298, with the head's output and the written CIF asserted identical on every fold
(`perf/b2z2_confptm/readback_ab_298_qb2_c0.json`, `readback_ab_512_qb2_c0.json`). It is a tenth of
a percent of the fold either way; it is not why the flag is on.

**Accuracy: the coordinates cannot move, and they do not.** The confidence head runs after the
sampler and its outputs are scores, so at one diffusion sample nothing it produces feeds back into
a coordinate. The claim is therefore an equality rather than an Ångström bar, and it holds: every
atom is bit-identical at 298 and 512 residues, max 0.000000 Å, against a same-arm control that is
also exactly zero. What does move is the confidence itself, in bf16 where the host used fp32:
per-atom pLDDT by at most 0.362 at 512 residues and 0.185 at 298, on a 0–100 scale, mean 0.032 and
0.022.

The scores in `results.json` move too, and by less than the model moves them itself. Taking
`TT_BIO_DEVICE_CONF_HEADS` on its own at 512 residues on Blackhole, pTM shifts 0.0031 of its
0.6334 and `complex_pde` 0.0028, pAE by 0.149 Å mean absolute on a 14.76 Å mean and pDE by
0.055 Å on 5.77 Å, against a same-arm control that is exactly 0.000000 on all eight scalars. Fold
the same target with four diffusion seeds instead and pTM spans 0.0758, `complex_pde` 0.0538, pAE
1.04 Å and pDE 1.72 Å, 7x to 31x more than the flag moves them
(`perf/b2z2_confptm/seedscatter512_qb2_c0.json`). Per-residue pLDDT is untouched by this half of
the pair, exactly 0.000000, because `to_plddt_logits` reads the single representation and stays in
torch.

A CIF sha256 is the wrong instrument for this flag, and the run reports both readings for that
reason: `write_result` puts pLDDT in the B-factor column, so the file hash changes with every
coordinate identical. `perf/b2z2_confhead/score_conf.py` reports the coordinate delta and the
pLDDT delta separately.

**Speed: 16.537 s against 17.285 s, a 512-residue fold.** Both arms in one process on one card,
`base device device base` inside every rep so the order reverses within the rep, one cold fold per
arm discarded, 8 folds per arm under benchlock. qb2, one Blackhole processor of a p300c board,
physical card 0, ttnn 0.68.0, 3 recycles, 200 sampling steps, one sample, seed 0, templates off.
Median of 8 paired ratios **1.04743x**, all 8 positive, against an A/A floor of 1.00104x median
drawn from this session's own same-arm adjacent pairs
(`perf/b2z2_confship/cell_512_qb2_c0.json`). The earlier Wormhole reading for the first of the two
flags was 1.0128x; the Blackhole fold is less than half as long, so the same block of deleted host
work is a larger fraction of it.

Setting either to `0` restores the host path for that half. No other model reaches the Boltz-2
confidence head.

## `TT_BIO_DEVICE_TILIZE`

Default: on. Protenix-v2, and OpenDDE and PXDesign through the modules they share with it.

A tensor between 4 MiB and 1 GiB that goes to or comes from the chip once per fold (the template
and MSA features, the trunk pair, the confidence head's logits) is converted between row-major and
tile layout on the chip instead of on the host. ttnn's host conversion is single-threaded and
holds Python's GIL, so the chip used to sit idle through it. The conversion is a permutation either
way, so the output is identical byte for byte. The chip briefly holds a second copy of the tensor,
which is why larger tensors keep the host path.

Measured together with `TT_BIO_HOST_LANE`; see that section for the numbers.
`TT_BIO_DEVICE_TILIZE=0` converts every tensor on the host.

## `TT_BIO_DEVICE_ZINIT`

Default: on for Boltz-2 and BoltzGen.

Boltz-2 starts the trunk from `z_init`, a `[1, n, n, token_z]` pair tensor built by summing five
per-`(i, j)` terms: two broadcasts of a `[1, n, c]` projection, the relative-position tables,
`token_bonds`, the bond-type embedding and `ContactConditioning`. Upstream builds all of it in
torch and then uploads the result to the trunk. At 512 tokens that tensor is 134 MB and every
intermediate sum is another one. This flag builds the same sum on the card, where the resident
trunk consumes it, so the adds run in the trunk's own memory and the upload never happens. What
crosses the bus instead is an index map and one packed feature tensor.

It is the same construction the confidence head does with different weights, so both call sites go
through one `PairAssemblyDevice` and there is no second copy of the assembly.

The flag declines rather than diverging: the device path needs the resident trunk to be the
consumer. BoltzGen uses it on Blackhole too, through the same relative-position class; its
token-distance recycle still builds the host encoding for its own features. Graded on Blackhole over
eight seeds of the bg_R3 page fixture against exact normal mode: design pTM +0.025, ipTM +0.008,
complex pLDDT -0.002, every design through the filter. On Wormhole it was graded with the rest of
BoltzGen's normal set against `TT_BIO_LEVERS=none`, eight seeds: design ipTM +0.009 [-0.014, +0.031],
design pTM +0.026, complex pLDDT +0.007.

**Accuracy: not identical.** The device sums in bf16 where the host summed in fp32, and it sums in
a different order. `cdk2x2_298` moves 0.264577 Å all-atom (CA 0.107924) against a 0.000000 Å A/A
floor and a 0.35 Å bar, both arms in one process. At 512 residues it is scored against the
experimental structure 1HCL rather than against the previous coordinates, eight seeds per arm:
native CA-lDDT goes 0.93357 to 0.93238 on one pseudo-domain and 0.91382 to 0.91288 on the other,
paired differences of -0.00119 and -0.00093 with t of -0.49 and -0.34, against a per-arm spread of
0.0096 to 0.0116. Four and five of the eight seeds move up. That is flat, not a loss.

Per-pseudo-domain RMSD cannot carry a 0.60 Å bar at 512 residues on this fixture, and the reason
is measured rather than argued: `cdk2x2_512` is a chimera whose two halves hinge, so re-running the
same build with nothing changed but the seed moves the worst pseudo-domain up to 2.79626 Å all-atom
across eight seeds. The bar sits below the column's own noise. Against that floor the flag moves
1.6372 Å, and every other column reads the same way: domain 2 1.26886 Å against a 1.74577 Å floor,
hinge-free 1.49445 Å against 2.38987 Å, CA-only 1.32167 Å against 2.37177 Å, whole molecule
12.0147 Å against 21.8416 Å. Every column moves less than a seed change does, which is why the
reading above is taken against the experimental structure instead.

**Speed: 1.01955x on a 512-residue Blackhole fold, ten of ten paired reps positive.** One p300c
processor, ten `base,on,base` brackets in one process under the box benchlock, 17.523 s against
17.195 s. The A/A floor taken from the same brackets is 1.00361x and its widest pair is 1.00992x,
below the slowest of the ten lever pairs (1.01566x), so every pair clears the floor. Wormhole read
1.01090x on an n300, six of six positive. `TT_BIO_DEVICE_ZINIT=0` restores the host path and the
previous coordinates.

## `TT_BIO_DIT_COND_HOIST`

Default: on.

Every layer of the token diffusion transformer reads the same conditioning vector, each through
six projections of its own, and the layer norm in front of those projections is a per-layer scale
over a shared normalised input. This flag folds each layer's scale into its own weight block, so
one parameter-free layer norm and two concatenated matmuls replace 144 matmuls and 48 layer norms
per sampling step. The dot products and the FLOP count do not change. What changes is how the
launches are grouped, and the order of one bf16 rounding.

The folded weights are built when the model loads rather than on the first fold, so a process that
folds once is not left paying for them.

**Speed: +0.2052 s at 512 aa** (14.588 s to 14.392 s at a forced 1350 MHz, five interleaved reps,
95 % CI [+0.1561, +0.2543], against the same session's paired A/A floor of +0.0324 s +/- 0.1087).
That is this flag on its own, which is what ships: the same session also carried
`TT_BIO_UNFUSED_SILU` and read +0.4798 s for the pair, but that flag is off by default and the
stack figure describes no shipped configuration. Timed at the block rather than at the fold, this
lever reads 1.071x and 1.085x across two sessions on this card. The win decays with size: +0.2809 s
at 298 aa, +0.2415 s at 512 aa and +0.1811 s at 768 aa, each above its own interleaved A/A floor.

**Accuracy: not bit-identical, and scored on this flag alone.** At 298 aa, the size the
0.35/0.60 A band is written against, it moves the structure 0.24726 A all-atom (worst of two
seeds). That is inside the pass band and 0.309x that fixture's own base-against-base seed floor of
0.79984 A, with a same-seed A/A control at 0.00000 A and identical digests.

At 512 aa whole-molecule RMSD reads 11.81553 A, and that figure is a hinge rotation rather than a
larger error. `cdk2x2_512`'s hinge is unconstrained, its own base-against-base seed floor runs
1.3735 to 17.5024 A over ten seed pairs, and RMSD superposes the whole molecule, so it cannot tell
a rotated lobe from a worse fold. CA-lDDT against the experimental structure is the instrument that
can: it is superposition-free and local, so a rigid inter-lobe rotation barely moves it. Against
1HCL domain 1 (252 CA) it reads 0.91585 with the flag off and 0.92767 with it on, +0.01182 in the
flag's favour, with the A/A control at exactly 0.00000. pLDDT moves the same way, +0.017089. Two
limits worth knowing: that reading is one seed, and domain 2 did not resolve against 1HCL. RF3's
token DiT inherits this default and has not been scored for it.

Scope: RF3's token DiT builds this same block, so the default applies to RF3 as well as Boltz-2.
The atom-level transformers take a different path and do not read the flag.

## `TT_BIO_DIT_SHARED_COND`

Default: on. Boltz-2 and BoltzGen.

All diffusion samples of a fold share the noise level and the trunk output, so the token conditioning
and every projection the diffusion transformer derives from it are one row repeated per sample. With
equal times and one trunk row the step computes them once and broadcasts. **Accuracy: identical** (fold
digest unchanged on 4 seeds). **Speed:** 158.0 to 152.1 s on the Boltz-2 730-token fold, Wormhole,
1000 MHz. `0` restores the per-sample path.

## `TT_BIO_ESMFOLD2_DEVICE_CONF`

Default: on. ESMFold2 and ESMFold2-Fast.

The confidence head's pair part (the pair norm, the outer product, its trunk, row pooling and the
PAE/PDE logits) runs on the device from the trunk's resident pair, so the 512 x 512 pair is never
downloaded and the head's float32 host work goes away: about 0.9 s off a 512-residue fold on
Blackhole and 3 to 5 % of the fold on Wormhole. The [L, c]-sized inputs and the final softmax stay on the host.

**Accuracy: moves, inside the bar.** The pair part runs in bf16 instead of host float32. Graded
together with the device tail on 11 complexes x 4 seeds on Blackhole: ESMFold2 (normal bar)
same-seed top-pose deviation median 0.48 A against a seed spread of 1.12 A, CA-lDDT -0.0000
[-0.0008, +0.0009], docking success 30/41 in both arms; ESMFold2-Fast --fast (fast bar) median
0.62 A against 1.40 A, docking success 24/44 in both arms. On Wormhole, 11 complexes x 4 seeds,
both models pass the fast and the normal bar (ESMFold2 CA-lDDT +0.0034, docking 33/44 with and
without it). `TT_BIO_ESMFOLD2_DEVICE_CONF=0` restores the host head.

## `TT_BIO_ESMC_MM`

Default: on for Wormhole, off for Blackhole. ESMC 300M and 600M embeddings.

ESMC's bf16 projections over 2048 rows (a batch of 7 at 544 tokens) run on `minimal_matmul`
instead of the core-grid linear. On a Galaxy chip a batch of 7 drops from 177.8 to 171.8 ms (300M)
and from 272.0 to 253.3 ms (600M), with embeddings equal to the linear's. `--fast` loads block-fp8
weights and keeps the linear; so does the ESMC-6B inside ESMFold2, whose projections stay under 2048 rows.
A projection whose L1 destination `minimal_matmul` cannot place falls back to the linear. The SwiGLU's first
half carries its SiLU as the matmul's fused activation, as the linear did, so it takes `minimal_matmul` too.

## `TT_BIO_ESMC_QKV_SPLIT`

Default: on. ESMC 300M and 600M embeddings.

Attention computes q, k and v as three projections instead of one projection whose output is then
copied three ways. Embeddings are identical. A batch of 7 at 544 tokens on a Galaxy chip: 300M
176.9 -> 172.4 ms (--fast 168.2 -> 161.2), 600M 254.5 -> 252.0 ms; on a p150a 300M 74.5 -> 70.9 ms.
The ESMC-6B inside ESMFold2 keeps the single projection: the three slices are a second copy of its
weights. `TT_BIO_ESMC_QKV_SPLIT=0` restores the single projection.

## `TT_BIO_ESMFOLD2_DEVICE_TAIL`

Default: on. ESMFold2 and ESMFold2-Fast.

The folding trunk's pair output stays on the device through the readout, the distogram
symmetrisation and the diffusion conditioning; with `TT_BIO_ESMFOLD2_DEVICE_CONF` the confidence head
reads it there too, otherwise it is downloaded once for the head.
That removes one 512 x 512 pair download and three uploads per fold: 0.7 s off ESMFold2 and
1.0 s off ESMFold2-Fast --fast at 512 residues (p300c, 1350 MHz); on Wormhole 4-6 s off a 5-sample fold.

**Accuracy: moves, inside the bar.** The readout and the residual add run in bf16 instead of host
float32. On 11 complexes x 4 seeds on Blackhole: ESMFold2 (normal bar) same-seed top-pose deviation
median 0.48 A against a seed spread of 1.12 A, CA-lDDT -0.0023 [-0.0066, +0.0001], docking success
30/41 in both arms; ESMFold2-Fast --fast (fast bar) median 0.62 A against 1.40 A, CA-lDDT +0.0014,
docking success 24/44 in both arms. On Wormhole: ESMFold2 (folds --fast there, fast bar) median 0.26 A
against 1.34 A, CA-lDDT +0.0002, docking 29/44 in both arms; ESMFold2-Fast (normal bar) median 0.27 A
against 1.27 A, CA-lDDT +0.0000, docking 25 vs 24/44. `TT_BIO_ESMFOLD2_DEVICE_TAIL=0` restores the host
tail.

## `TT_BIO_ESMFOLD2_DIFFUSION_TRACE`

Default: on. ESMFold2 and ESMFold2-Fast, both modes, both arches.

The structure module's diffusion step is captured once per draw as a device trace and replayed for
the remaining steps, so the host stops dispatching the step's ~930 ops one at a time. If the capture
fails (the step outgrew the trace region), that draw runs every step eagerly.
`TT_BIO_ESMFOLD2_DIFFUSION_TRACE=0` always runs eagerly.

**Accuracy: identical.** Traced and eager folds write the same CIF.

**Speed:** it pays where the step is bound by host dispatch, which is short chains. On a Blackhole
p150a at 1350 MHz, warm median of 4 at 64 residues: ESMFold2-Fast `--fast` 2.03 -> 1.25 s, ESMFold2
normal 2.65 -> 2.21 s. At 512 residues the step is bound by the device: 0 to 0.5 s saved on
Blackhole, none on Wormhole (256 and 512 residues, 1000 MHz).

## ESMFold2 `--fast` stack

Default: on with `--fast` on Blackhole, off otherwise. ESMFold2 and ESMFold2-Fast. Setting any of
the variables to `1` / `0` (or `TT_BIO_ESMFOLD2_OPM` to `kq` / `tile`) forces it either way.

- `TT_BIO_ESMFOLD2_BIT_DRAW`: the LM-encoder dropout keep mask is drawn directly as packed bits on the
  host instead of as floats that are then packed. Same keep probability, a different random stream.
- `TT_BIO_ESMFOLD2_PAIR_INIT`: the initial pair representation is summed on the chip from its row,
  column and relative-position parts, instead of built on the host in float32 and uploaded.
  0.27-0.55 s per 512-residue fold.
- `TT_BIO_ESMFOLD2_LM_COMBINE`: the ESMC-6B combines its per-layer states on the chip and hands over one
  state instead of 81.
- `TT_BIO_ESMFOLD2_OPM`: the outer product mean contracts with its output weights first (`kq`), which
  avoids two tile reshapes per call. Used for MSAs up to 64 rows.
- `TT_BIO_ESMFOLD2_ATOM_FFN_SPLIT`: the atom transformer's SwiGLU up-projection runs as two matmuls,
  one per half of the weight, instead of one matmul and a split.
- `TT_BIO_ESMFOLD2_RELPOS_LOOKUP`: relative positions come from a float32 table lookup on the host
  instead of one-hot features through a device matmul.

Together at 512 residues on Blackhole p300c (1350 MHz): ESMFold2 `--fast` 16.92 s, ESMFold2-Fast
`--fast` 10.14 s.

On Blackhole `--fast` also folds with the pair SwiGLU adding its residual inside the last matmul's
float32 accumulator (lever `ws_resid`): 0.44 s off ESMFold2 and 0.19 s off ESMFold2-Fast at 512
residues, graded inside the fast bar on 11 complexes x 4 seeds. Wormhole `--fast` takes it too, together
with `trimul_gin_hifi2` (the gated trimul in-projection at HiFi2): graded as a pair on the fast bar on a
Galaxy chip, 11 complexes x 4 seeds per model, ESMFold2 CA-lDDT -0.0004 [-0.0032, +0.0025] and
ESMFold2-Fast -0.0002 [-0.0015, +0.0008], docking unchanged. On ESMFold2 at 512 residues they take
1.1 s and 0.8 s off a Wormhole fold. Blackhole `--fast` takes `trimul_gin_hifi2` as well, plus
`ws_lofi` (the pair SwiGLU at LoFi), graded as a pair on the fast bar, 11 complexes x 4 seeds per model:
ESMFold2 CA-lDDT +0.0003 [-0.0012, +0.0023], ESMFold2-Fast +0.0016 [+0.0001, +0.0034], docking
unchanged. At 512 residues on p150a (1350 MHz) `ws_lofi` takes 1.0 s off ESMFold2 and 0.24 s off
ESMFold2-Fast, `trimul_gin_hifi2` another 0.28 s and 0.20 s. Wormhole leaves `ws_lofi` off (not graded
there). Blackhole `--fast` also runs the triangle multiplication as T1 + T2 (`trimul_t1`, `trimul_t1_c256`,
`trimul_t2`, `trimul_t2cm`), graded on the fast bar on 11 complexes x 4 seeds per model: ESMFold2 CA-lDDT
+0.0006 [-0.0001, +0.0014], ESMFold2-Fast -0.0009 [-0.0021, +0.0000], docking unchanged. It takes 0.26 s off
ESMFold2 and 0.25 s off ESMFold2-Fast at 512 residues on p150a. Wormhole leaves it off, where it is 2.4 s slower. With
`trimul_t1w8` (T1's weights held as bfp8, one launch at c_z 256) it takes another 1.04 s off ESMFold2 and 0.76 s off ESMFold2-Fast at 512 residues, graded on the same
fast bar: ESMFold2 CA-lDDT -0.0006 [-0.0032, +0.0025], ESMFold2-Fast -0.0002 [-0.0007, +0.0001], docking unchanged.
Blackhole normal mode runs the same five trimul levers, graded on the normal bar on 11 complexes x 4 seeds per
model: ESMFold2 CA-lDDT -0.0009 [-0.0051, +0.0019], ESMFold2-Fast -0.0014 [-0.0033, +0.0002], top-pose deviation
0.54 A and 0.58 A against 1.85 A and 1.64 A between seeds. At 512 residues on p150a it takes 1.68 s off ESMFold2 and
0.96 s off ESMFold2-Fast, 2.3 s off ESMFold2-Fast at 1024.

Blackhole `--fast` starts with a ten-lever group (`_BH_FAST_EXTRA`) that normal mode does not take: the
pair SwiGLU sigmoid from a 3-segment lookup and its silu on the packer thread (`ws_lut2`, `ws_psilu`),
the HiFi2 triangle-multiplication einsum and bfp8 T1 gather (`trimul_bres_hifi2`, `trimul_t1b8`,
`trimul_t1b8_il16`), T2 packer-thread sigmoid and LUT2 gate sigmoid (`trimul_t2_psig`, `trimul_sig_lut2`),
a flat confidence read (`ef2_conf_flat`), and on-device draws for the initial pair state and per-loop LM
dropout (`ef2_dev_pair_state`, `ef2_dev_lm_dropout`). On p150a at 512 residues (1350 MHz in-fold, A-B-B-A
warm median of 4), the five newest additions (`ef2_dev_pair_state`, `ef2_dev_lm_dropout`, `ef2_conf_flat`,
`trimul_t2_psig`, `trimul_sig_lut2`) take ESMFold2-Fast `--fast` from 5.45 to 4.76 s (1.145x) and
ESMFold2 `--fast` from 8.30 to 7.63 s (1.088x). Graded as a stack on the fast bar, 11 complexes x 5 seeds
x 5 samples on each of two accuracy sets: 512-token set pLDDT +0.0012 [-0.0030, +0.0057] (bar 0.03),
same-seed pose median 1.970 A against a 3.057 A seed floor; full set pLDDT -0.0043 [-0.0082, -0.0001],
pose median 1.317 A against a 1.516 A floor, DockQ +0.0020, CA-lDDT +0.0013, docking 30/55 in both arms.
Normal mode does not take this group: the Blackhole fast group failed the normal bar on both sets
(512-token pose median 2.487 A against 1.859 A; full-set pLDDT -0.0089, CI [-0.0130, -0.0049], bar 0.005),
and two repair subsets failed four more legs. The fast bar is a flat 0.03 on pLDDT while the normal bar is
0.005 with a CI test, so the same perturbation clears one and not the other.

On top of those ten levers, Blackhole `--fast` enables the `BXF-ESMF-2X` stack in `_BH_FAST_EXTRA`
(dropping `_BH_LM_KEEP` only in `--fast`, leaving Blackhole normal mode unchanged): trimul L1/bfp8/lofi
and `t1_ln_nogb`/`trimul_t1_fgate`/`ws_ln_t1l1`, DiT fused kernels (`dit_shoist`, `dit_gres_96`,
`dit_qkvg_104`, `dit_sdpa_rd`, `dit_mmgate`, `adaln_at`), and the ESMFold2 device fast stack
(`ef2_bh_knobs`, `ef2_diff_fuse`, `ef2_atom_rms_adaln`, `ef2_fast_edm`, `ef2_swa_mmgate`,
`ef2_atom_gather_emb`, `ef2_rope_lofi`, `ef2_step_rm`, `pair_x8`, `pair_x8t`, `trimul_x8`).
On Blackhole Galaxy (160 W, in-fold AICLK 1350 MHz median / 1306 MHz min, `cfcb_512`, 3 recycles,
200 steps, 1 sample, default `TT_BIO_LEVERS` unset, `origin/main` `23d2d7eb3`), `fold_many` at
`B=6, workers=2` runs in `3.4614 s/fold/chip` (`2.01x` vs 8x A100 ColabFold-CUDA at `1.7396 s`,
`33,280` vs `16,560 folds/h`), and `B=1` runs in `3.6790 s/fold` (`1.89x`). Graded against the
previous Blackhole `--fast` default on 55 paired folds per set (`0` failed/non-finite), both sets pass
the fast bar: 512-token set pLDDT `-0.0006 [-0.0033, +0.0020]`, DockQ `-0.0207 [-0.0628, +0.0199]`,
CA-lDDT `-0.0050 [-0.0102, -0.0014]`, pose median `2.135 A` vs `2.957 A` floor, reproducible subset
`0.287 A`; full-length set pLDDT `+0.0014 [-0.0028, +0.0065]`, DockQ `-0.0134 [-0.0331, +0.0038]`,
CA-lDDT `-0.0004 [-0.0061, +0.0052]`, pose median `1.254 A` vs `1.301 A` floor, reproducible subset
`0.303 A`. An 8-leg size sweep passes `--fast` and `--normal` at 256, 768, 1088 and 1536 tokens.

The follow-on `BXF-ESMF-25X` stack (`wk/bxf-esmf-25x`) adds batched `ESMC-6B` language-model and
input-embedder execution, fused 120-core atom kernels (`ef2_atom_ffn_fused`, `ef2_atom_out_res`,
`ef2_atom_qknorm_rope`), DiT/AdaLN fusion (`dit_fc12g_b2a_96`, `dit_fc12g_fpu`, `dit_qkvg_sig`,
`dit_kv_res`, `dit_mask8`, `ef2_shoist_fast`, `ef2_shoist_b8out`, `ef2_adaln_g1_fast`,
`ef2_adaln_fsig`, `ef2_sc_in_hoist`), `ef2_lm6_lofi`, `ef2_conf_exp_bf16`, `ef2_cond_pair_ws`,
`ef2_coda2_b8`, `ef2_disto_lane`, `ef2_qkvg_l1`, `ef2_atom_l1`, `pair_bfp8z`, and stock LM
SDPA/LayerNorm (`lm_sdpa_stock`, `lm_ln_stock`) on Blackhole `--fast`. Two precision guards keep
the stack inside the fast bar: `bfp8_pack_precise=True` with `T2_Z8_FP32=1` on the `bfloat8_b` pair
writers (`pair_swiglu_ws`, `trimul_tail_res`), and keeping the `sdpa32` attention mask in
`bfloat16` whenever `key_mask` is set under `dit_mask8` (so padded keys do not flush real pair
biases in a shared `bfloat8_b` exponent block). On Blackhole Galaxy (160 W, in-fold AICLK
1343 MHz median / 1318 MHz min, `cfcb_512`, 3 recycles, 200 steps, 1 sample, default
`TT_BIO_LEVERS` unset, `771634a39`), `fold_many` at `B=6, workers=1` runs in `2.7363 s/fold/chip`
(`2.54x` vs 8x A100 ColabFold-CUDA at `1.7396 s`, 5 reps `[2.7271, 2.7363, 2.7234, 2.7474,
2.7878]`), and `B=1` runs in `3.3003 s/fold` (`2.11x`). Graded against the `23d2d7eb3` Blackhole
`--fast` default on 55 paired folds per set (`0` failed/non-finite), both sets pass the fast bar:
512-token set (unpadded twin `d9e7ced4a`) pLDDT `-0.0050 [-0.0096, -0.0004]`, DockQ `+0.0020
[-0.0096, +0.0129]`, CA-lDDT `-0.0067 [-0.0092, -0.0041]`, pose median `2.183 A` vs `3.475 A`
floor, docking `38/55 -> 38/55`; full-length set (`771634a39`) pLDDT `-0.0035 [-0.0065, -0.0010]`,
DockQ `-0.0062 [-0.0495, +0.0367]`, CA-lDDT `-0.0055 [-0.0099, -0.0020]`, TM `-0.0106 [-0.0225,
-0.0015]`, ipTM `-0.0079 [-0.0397, +0.0156]`, pose median `1.240 A` vs `1.311 A` floor,
reproducible subset `0.280 A`, docking `37/55 -> 37/55`. A 10-leg size sweep passes `--fast` and
`--normal` at 256, 515 (padded), 768, 1088 and 1536 tokens (`10/10` ok).

**Accuracy: moves, inside the fast bar.** On 11 complexes x 4 seeds on Blackhole, ESMFold2-Fast
`--fast` against the same mode without the stack: CA-lDDT -0.0000 [-0.0003, +0.0002], TM-score
+0.0013, docking success 24/44 in both arms. ESMFold2 with the stack in normal mode clears the fast
bar but not the normal one (CA-lDDT -0.0019 [-0.0050, -0.0001]), so normal mode does not take it.
Wormhole does not take it yet (not graded there).

## `TT_BIO_ESMFOLD2_SWA_WINDOW`

Default: on. ESMFold2 and ESMFold2-Fast.

The atom transformer attends over its 160-key sliding window with one windowed attention call
instead of a dense band mask over every atom pair. Keys outside the window carry zero weight on
both paths, so it is the same attention computed over about 26x fewer scores at 512 residues. A
fold whose atom list has padding inside a window falls back to the dense band. It saves 0.82 s
per 512-residue fold on ESMFold2 and 1.05 s on ESMFold2-Fast (Blackhole p300c at 1350 MHz).

**Accuracy: moves, inside the bar.** The softmax reduces over fewer keys, so values round
differently. On 11 complexes x 4 seeds on Blackhole: ESMFold2 same-seed top-pose deviation median
0.83 A (seed spread 1.12 A), TM-score -0.012 [-0.030, +0.002], docking success 29/41 vs 30/41;
ESMFold2-Fast TM-score -0.003 [-0.008, +0.001], docking success 24/44 in both arms. Both pass
the normal and the fast bar. On a Wormhole Galaxy chip (11 complexes x 4 seeds): ESMFold2-Fast
passes the normal bar (TM-score +0.001 [-0.003, +0.005], docking success 24/44 vs 23/44) and saves
11.0 s per 5-sample fold; ESMFold2, which runs only in `--fast` on Wormhole, passes the fast bar
(TM-score -0.004 [-0.012, +0.002], docking success 30/44 vs 31/44, ligand RMSD +3.1 A on average).
`TT_BIO_ESMFOLD2_SWA_WINDOW=0` restores the dense band.

## `TT_BIO_FUSE_BIAS_STACKS`

Default: on, Boltz-2 and BoltzGen.

Boltz-2's diffusion conditioning builds a per-layer bias stack with one call per layer. This flag
builds all of them in one pass instead.

**Accuracy: not identical.** Unlike every other flag on this page, this one ships on a measured
control rather than on an algebraic argument. `cdk2x2_298` moves 0.218 Å all-atom against a 0.000 Å
A/A floor and a 0.35 Å bar, and pLDDT moves 0.0026. `TT_BIO_FUSE_BIAS_STACKS=0` restores the
per-layer stack and the previous coordinates.

BoltzGen's three bias stacks (atom encoder, atom decoder, token transformer) take the same path and
are graded with `TT_BIO_DEVICE_CONDITIONING` (see there). A Wormhole design takes 65.0 s instead of
68.6 s.

**Speed: 1.0085x on the fold.**

The one thing that would have made this Boltz-2-only claim wrong is BoltzGen, which shares Boltz-2's
diffusion module. It does not call this path: BoltzGen builds its conditioning from
`tt_bio/boltzgen/model/modules/diffusion_conditioning.py`, which inlines the per-layer loop rather
than reusing `_fuse_bias_stack`, so a whole design run makes zero calls to it against a Boltz-2
fold's three. A model that reuses the shared stack builder gets this flag too; one that inlines its
own loop, like BoltzGen, does not.

## `TT_BIO_FUSE_MASK_ADD`

Default: on.

The gated-residual write-back was a multiply followed by an add. `ttnn.addcmul` is the same arithmetic in one dispatch.

**Accuracy: bit for bit** at fold level.

**Speed: 1504 dispatches deleted** per 298-residue OpenFold3 fold. The saving is dispatch count, not arithmetic.

## `TT_BIO_FUSE_NORM_RESIDUAL`

Default: on.

When an add feeds nothing but a layer norm, the norm can take it as its residual input and the separate add disappears.

**Accuracy: bit for bit.**

**Speed: 1.880x on a [1,512,512,128] norm.** Its one call site is Protenix-v2's pde confidence branch, which the 298-residue protocol never reaches, so the fold-level saving is unpriced rather than measured. The op-level ratio is the only number claimed for it.

## `TT_BIO_FUSE_SCALE_ADD`

Default: on, fp32 operands only.

Attention scales its scores and then adds a bias. `ttnn.addalpha` does both in one call.

**Accuracy: bit-identical at every call shape**, measured. At fp32 the fused and unfused arms round the same way, which is why the flag is restricted to fp32 operands: 1500 of the 1503 calls a 298-residue fold makes are fp32, and the three bf16 calls keep the multiply-then-add chain. Fusing those three alone moved an OpenFold3 structure 1.475 Å, so they stay out.

**Speed: not claimed as a wall-clock ratio.** Summing measured per-call times predicts 67.0 ms of a 6.92 s Protenix-v2 fold and 73.9 ms of a 9.93 s OpenFold3 fold. Both are below what a fold A/B on this box can resolve.

## `TT_BIO_GATE_GRANULARITY`

Default: 2.

The reblock-permute kernel that Blackhole's channel-gating path uses (mirroring `binary_ng`'s own
structure: a sigmoid then a multiply, done in one gated kernel instead of two ops) acquires its
destination register tile by tile. This flag sets how many tiles it acquires per DST acquire, from 1
(the previous behaviour) to 4.

**Accuracy: identical at every value.** The three stages run in the same order through the same two
bf16 circular buffers regardless of granularity, so no rounding point moves; pinned by `torch.equal`
against the two-op sequence, per shape, on both architectures.

**Speed: 2 is the value that ships, not the fastest one measured.** Wormhole reads 1.0420x at
granularity 2 and 1.0759x at 4; Blackhole reads 1.0149x at 2 and 1.0011x at 4. 4 is a wash on the
architecture the published cell is measured on, so 2 is the setting that wins on one architecture
without losing much on the other. Worth 0.014 s on a 512 aa Blackhole fold, under the fold's own A/A
floor. It ships because it is free and bit-exact, not because the fold moves. Capped at 4: above
that the kernel's multiply stage would need more DST slots than a 16-bit DST has to give it.

## `TT_BIO_HOST_LANE`

Default: on, Protenix-v2.

Moves the host work the chip used to wait for onto one background thread, so the main thread keeps
the chip fed: the trunk's host-only inputs (padding, template and MSA features, masks) are built
while the chip runs the input embedder, the pair tensor the confidence head starts from is built
during the diffusion, and each confidence sample's post-processing (expected PAE and PDE, pLDDT,
pTM and ipTM) runs while the chip computes the next sample. The arithmetic and its order do not
change, so the output is identical.

**Speed, with `TT_BIO_DEVICE_TILIZE`:** a 730-token complex, warm folds, base and stack interleaved
on one chip.

| | normal | `--fast` |
|---|---|---|
| Wormhole, AICLK 1000 MHz | 274.5 s to 271.5 s (6 pairs) | 226.1 s to 220.0 s (4 pairs) |
| Blackhole p150a, AICLK 1350 MHz | 135.2 s to 131.5 s (4 pairs) | 113.9 s to 110.5 s (4 pairs) |

Outputs were compared fold by fold against the same tree with both flags off: eleven inputs at four
seeds on Wormhole and twelve inputs on Blackhole. Every completed fold wrote the same structure. JapanFold serves one diffusion sample, which keeps the
one-off savings (trunk inputs, confidence entry) and loses most of the per-sample overlap, so a
served fold gains a little less than the table.

`TT_BIO_HOST_LANE=0` runs every job inline, where it used to run.

## `TT_BIO_HOST_LEVERS`

Default: on, Boltz-2 only.

Not an optimization of its own. It gates `TT_BIO_FUSE_BIAS_STACKS` and `TT_BIO_HOST_BLOCK_PAIRWISE` together, so `0` takes the pre-lever host path for both in one variable. Each flag still answers to its own name; this one is the AND in front of them.

Bisecting a host-side result is what it is for: turn the group off, confirm the result moves, then put the members back one at a time.

## `TT_BIO_LEVERS`

Default: the graded set for the run's mode. Protenix-v2 and Boltz-2, each graded on its own.

Protenix-v2 runs a few of its kernels with cheaper numerics than its reference path: the triangle
multiplication's contraction in one block with its residual folded into the epilogue, the trunk's
matmuls at HiFi3 instead of HiFi4, the diffusion transformer's fp32 attention as one fused kernel, and
the transitions' SiLU as a shorter fp32 kernel accurate to a few float32 ulp, fused into the matmul,
triangle attention's gate, output projection and residual add as one kernel, and on Wormhole the MSA
outer product mean's contraction in K blocks of up to 6 tiles.
Each was graded on its own and then all together, and only the combination that passed is on.
`--fast` uses a larger set. `TT_BIO_LEVERS=none` runs the reference numerics; a comma list of names
picks a set by hand (the names are listed in `tt_bio/tenstorrent.py`).

On Wormhole a matmul that accumulates in an fp32 dest returns a few values per fold low by a power of
two (0.25, 0.5, sometimes more). It is a hardware fault, Blackhole does not have it, and it affects the
reference path as well as the normal set: one Protenix-v2 fold at 512 tokens had 105 such values on
`TT_BIO_LEVERS=none` and 155 on the normal set. `TT_BIO_DEST_GUARD=1` removes them by adding one K tile
at a time. It is off by default because it costs fold time (Protenix-v2 at 512 tokens: 167 to 179 s on
the reference path, 79 to 122 s on the normal set, AICLK 1000) and the structures with and without it
differ by less than two seeds do (1.6 to 1.9 A against 7 to 8 A, CA RMSD of the whole complex).
Boltz-2 and Protenix-v2 on Wormhole run the MSA module's pair weighted averaging through a kernel
(`pwa_heads`) whose value projection, gate and output projection add one K tile at a time, so those
three sums do not need the guard. The head contraction between them is still the stock matmul and still does.

**Accuracy: moves, inside the seed-to-seed spread.** On 11 post-cutoff complexes the same-seed top-pose
deviation from the reference path has a median of 0.58 A on Wormhole (20 seeds, 220 pairs) and 0.55 A on
Blackhole (4 seeds, 44 pairs), against a 0.60 A bar and a 0.75 to 0.76 A median between two seeds of the
reference path itself. DockQ, CA-lDDT, TM, lRMSD, iRMSD, pLDDT and ipTM have confidence intervals
reaching zero on both, and docking success goes from 165 to 169 of 220 on Wormhole and 32 to 35 of 44 on
Blackhole.

**Speed: 2.16x on the fold**, 501.4 to 232.6 s on the Protenix-v2 730-token fold (deep MSA, 5 samples,
10 recycles) on a Wormhole Galaxy chip at 1000 MHz, warm folds; 121.4 s on a Blackhole p150a at
1350 MHz. `--fast` takes 178.2 s on Wormhole and 99.1 s on Blackhole. These figures also contain
the lossless changes shipped alongside the set.

**Boltz-2** runs the same five normal-mode levers (triangle multiplication in one block with its lean
epilogue, HiFi3 trunk matmuls, fused fp32 diffusion attention, the fp32 SiLU kernel), graded on its own
11 complexes: on Wormhole the same-seed top pose moves 0.90 A median (4 seeds, 44 pairs) against a 1.78 A
median between two seeds of the reference path, every paired confidence interval reaches zero and
docking success is 24 of 44 on both. On the 730-token fold at 1000 MHz it takes 158.0 to 147.2 s.
A lever graded only on Protenix-v2 does not reach Boltz-2.

On Blackhole the normal set also runs the triangle multiplication's input projection as one fused kernel,
serves the pair transitions whose residual update fits L1 through the fused SwiGLU program, and projects
the diffusion transformer's conditioning as three wide linears a step that each block's adaLN reads in
place (`trimul_t1`, `ws_l1dest`, `dit_shoist`, `adaln_at`). Graded as one set on the same 11 complexes,
44 paired folds: the same-seed top pose moves 0.854 A CA and 1.037 A all-atom against a 1.479 A median
between two seeds of the set without them, CA-lDDT +0.0012 [+0.0006, +0.0018], TM +0.0022 [-0.0016,
+0.0072], DockQ -0.0007 [-0.017, +0.017], and docking success is 24 of 44 both ways. A 512-residue fold
(3 recycles, 200 steps, one sample) takes 8.44 s instead of 10.66 s on one p300c chip, four paired warm
folds under a box lock with the clock at 1337 MHz during the folds.
It also moves the ending triangle attention's transposed tail onto the reader core
(`triatt_tail_t_pipe`), which changes no arithmetic and saves 0.036 s median on that fold (9 paired folds,
clock 1331 to 1350 MHz).
Triangle attention's fused projections write q, k, v and the gate as block-fp8 and the pair transitions run
block-fp8 (`triatt_ln_b8`, `triatt_ln_b8g`, `transition_b8`). Graded on the normal bar on the same 11 complexes x 4
seeds: CA-lDDT +0.0000, ipTM -0.034 with the interval touching zero, the same-seed top pose moves 1.03 A against
1.57 A between seeds, docking 24 of 44 both ways. It takes 0.28 s off the 512-residue fold at 1350 MHz.
Triangle attention also runs its scaled-dot-product attention, gate, output projection and residual add as one
program for folds of 512 tokens or fewer (`triatt_sdpa_tail`); longer folds take the unfused path. Graded on the
normal bar on those 11 complexes cropped to 512 tokens, 44 paired folds: TM +0.0003 [-0.0083, +0.0075], DockQ
+0.0068 [+0.0020, +0.0124], CA-lDDT +0.0001, ipTM -0.009 with the interval touching zero, the same-seed top pose
moves 1.23 A against 1.89 A between seeds, docking 24 of 44 both ways. It takes another 0.28 to 0.31 s off the
512-token fold at 1350 MHz.
The diffusion transformer runs with fewer programs a step: the token blocks fold their gated residual into the
output projection and run the transition's three hidden products as one L1-sharded program, and the atom blocks
apply their modulation as one multiply-add (`dit_gres`, `dit_shard`, `dit_fc123g`, `atom_mod`). That removes 180 of
569 programs from each of the 200 diffusion steps of a 512-token fold. Graded on the normal bar on the 11 complexes x
4 seeds: TM +0.004 [-0.001, +0.011], DockQ -0.0001 [-0.005, +0.004], CA-lDDT +0.001, ipTM -0.003 with the interval
touching zero, the same-seed top pose moves 0.67 A against 1.42 A between seeds, docking 24 of 44 both ways. It
takes 0.11 s off the 512-token fold at 1350 MHz.
When several folds share one diffusion batch, the transition's L1-sharded program does not fit and it runs as three
linears; their hidden products then stay in L1 (`dit_tl1`). Same bits, 3.5 ms off each diffusion step of an
8-fold batch of 512-token folds (0.09 s a fold at 1350 MHz).
The remaining wide-batch diffusion levers project each token layer's AdaLN scale and lazy output gates straight into L1
(`dit_cond_l1`, matching the wide conditioning linears' K-block and exact sigmoid while keeping shift in DRAM), keep
short-lived token and atom DiT activations in L1 (`dit_act_l1`, skipping the guaranteed-refusal sharded transition at
`M >= 128` tiles), balance token SDPA work boxes across the 12x10 grid (`dit_qbox`), and widen `mm_gres` to N-block 3
(`dit_gres_n3`). Same bits (`max_abs` 0.0 A across all 8 folds, chips, and 10 sizes from 256 to 1024 tokens): 17.4 ms
off each B=8 diffusion step and 0.45 s off an 8-fold batch of 512-token folds (6.308 to 5.841 s a fold across 4
interleaved ABBA pairs at 1318-1343 MHz median; 0.34 s off a single B=1 512-token fold at 1337-1350 MHz).
Four more wide-batch diffusion levers run the transformer's sigmoid and gated-SwiGLU elementwise work as one fp32
kernel instead of several stock ops (`dit_ew_f32`, which is also closer to the reference: 99.96 to 99.98 % of values
exact against an fp64 reference where the stock ops manage 63 to 88 %), contract the atom-to-token and
token-to-atom projections only over the atoms each token actually owns (`dit_sparse_a2t`), fold the atom
transition's output gate into one multiply-add (`atom_trans_gres`), and widen the conditioning shift linear's
K-block (`dit_cond_sh8`). Graded as one set on the normal bar on the same 11 complexes x 4 seeds, 44 paired folds:
DockQ +0.007 [-0.016, +0.042], CA-lDDT -0.060 [-0.180, +0.001], TM -0.053 [-0.157, +0.000], ipTM -0.022 [-0.069,
+0.006], every interval reaching zero, the same-seed top pose moves 0.84 A against 1.48 A between seeds, docking 24
of 44 both ways. The CA-lDDT and TM means come from one complex whose three seeds land in a different basin and
whose DockQ improves by 0.17; the other ten move by at most 0.002 pLDDT. It takes 0.15 s off an 8-fold batch of
512-token folds, 0.151 s of it inside the diffusion stage (3.997 to 3.851 s a fold across 4 interleaved ABBA pairs,
AICLK median 1262-1293 MHz sampled during the folds).
`dit_sparse_a2t` is no longer on by default: on some cropped 512-token inputs it collapses the fold (pLDDT 0.90 to
0.41), so Blackhole runs the dense atom-to-token projections until it is fixed. It stays available by name.
A single fold (one diffusion sample at a time) keeps more of the token transformer on chip between programs: the
four per-layer activations and the gated-residual output stay in L1 (`dit_gres_m2`, `dit_act_l1_tok`), the attention output projection and fused SwiGLU transition (`fc12g` + `b_to_a` + gated residual) run L1-resident on 96 cores (`dit_gres_96`, `dit_fc12g_b2a_96`),
and the three AdaLN conditioning streams are projected straight into L1 eight layers at a time (`dit_cond_l1_b1`).
Same bits (one CIF digest across 16 folds, and across both arms at 256, 768 and 1024 tokens), taking 0.14 s off a
512-token fold (4.72 to 4.55 s median over 8 interleaved pairs, AICLK 1294-1328 MHz sampled during the folds).
The MSA module's outer product mean sums its per-sequence outer products on chip instead of writing a
512 x 512 x 1024 intermediate to DRAM (`opm_fused`, MSAs up to 288 sequences; deeper ones take the old path), and
each atom transformer layer runs as 3 programs instead of 19 (`atom_dit_fuse`). Not bit-exact: graded together on
the normal bar, 11 complexes x 4 seeds, CA-lDDT -0.0006 [-0.0016, +0.0003], DockQ +0.0065 [-0.0000, +0.0133],
docking 24 of 44 both ways. A 512-token fold on a p150a takes 0.18 s less (4.79 to 4.63 s, 79 interleaved quads,
AICLK 1343-1350 MHz sampled during the folds).
In TriMul, the input LayerNorm (`trimul_ln_fused`) and T1 masked output gate (`trimul_t1_fgate`,
`trimul_t1_fgmask`, poly6 sigmoid) fuse on Blackhole, cutting 0.098 s per 512-token fold (balanced -0.0975 +-
0.0220 s, 4/4 quads and 8/8 pairs negative at AICLK 1265/1271.5 MHz). Not bit-exact: both 44-fold normal grades
pass with 0 failures and 24/44 docking both ways (cropped-512: DockQ +0.0003, CA-lDDT -0.0003, TM -0.0021,
reproducible subset 0.333 A; uncropped 11-set at 1337 MHz median: TM +0.0020 [+0.0000, +0.0038], CA-lDDT +0.0002,
DockQ -0.0014, reproducible subset 9LV4 0.368 A). `trimul_t1_lut2z` stays off (failed set512 on TM -0.0092 and
ipTM -0.0162).
The token-DiT `qkv` and `gate_proj` projections fuse into one zero-RTA 104-core kernel (`dit_qkvg_104`) with
bias added inside fp32 DST via `cb_ones @ cb_bias_b8` (24 fewer programs per step, -6.35 us/call at 1350 MHz).
Not bit-exact: on the 44-fold cropped-512 normal grade (11 complexes x 4 seeds, 5 samples, 0 failures),
DockQ is +0.0053 [+0.0016, +0.0100], lrmsd -0.7205 [-1.2815, -0.2529], CA-lDDT +0.0002 [-0.0001, +0.0006],
TM -0.0046 [-0.0112, +0.0014], same-seed pose deviation 0.738 A median (reproducible subset 0.203 A, 0/11 over
own A/A floor), docking 24 of 44 both ways. `dit_cond_b8_lofi` stays off (S10 failed TM -0.0082 [-0.0176, -0.0004]).
At 481 to 512 tokens, the fused token-DiT SwiGLU transition (`fc12g_b2a_8x12`) runs with FPU multiplication instead
of exact-partials emulation (`dit_fc12g_fpu`). Not bit-exact: on the 44-fold cropped-512 normal grade (11 complexes
x 4 seeds, 5 samples, AICLK median 1318 MHz), same-seed pose deviation is 0.509 A median (under the 0.60 A bar and
2.144 A A/A floor), CA-lDDT -0.0007 [-0.0021, +0.0004], DockQ +0.0000 [-0.0105, +0.0074], pLDDT +0.0005, docking
24 of 44 both ways; non-512 shapes do not take this kernel. It saves 0.10 to 0.11 s on a 512-token fold (8/8 quads
negative, AICLK 1296.5-1309 MHz).
Between two traced diffusion steps the device waits on the sampler's host math, about 4 ms a step at B=8. The
sampler rotates its points as `bmm(R^T, x^T)^T` (`boltz2.rotate_points`): the same products in the same order as
`bmm(x, R)`, which the host's BLAS handles 2-3x faster than a 3-wide output. The fold is bit-identical and an 8-fold
batch of 512-token folds loses 0.004-0.022 s a fold of diffusion time. Untilizing the step's output inside the
trace instead was tried and left out: the device-side untilize costs what the host one did.
On Blackhole at 512 tokens, the pair trunk keeps triangle-multiplication operand `a` and its bfp8 contraction and
permuted outputs in L1 with 120-core `bmm_res` tail balancing, 4-row split T1 (`trimul_t1_psig`), writer-pipelined
pair SwiGLU (`ws_psilu`, L1 `x_norm`), and L1 `q`/`g`/`b` into `triatt_sdpa_tail` (`QK_SEED_SRCB=3`, `ALIGN1_PLAIN`).
All 44 normal-gate folds are bit-identical (0.000 A median/max pose deviation), taking 0.51 s off a 512-token fold
at 1318-1350 MHz. The 512-token L1 contraction itself runs the `a`-resident, `b`-column-streamed `bmm_res` kernel
(`RES_A`, NOC-paced L1 `a` reads on NCRISC overlapped with rotated DRAM `b` columns on BRISC, automatic fallback to
`ns=2` when L1 is tighter). Same bits (`coords` and `z` equal, max diff 0.0), taking a further 0.094 s off an 8-fold
batch of 512-token folds (6.335 to 6.242 s a fold at 1343 MHz median). The triangle-attention LayerNorm and qkvgb
projection (`triatt_ln`) defaults on Blackhole to a 2-row L1-bias split (`FINE_SPLIT`, keeping whole 16-row units for
non-skewed DRAM bias), 2D weight multicast (`AUTO_W_MCAST`), 4-row stage-major batched LayerNorm with bias-first
projection (`AUTO_CMP_BATCH=4`, `BBLK=2`), NOC-paced plain reads (`AUTO_R_PACE=1`), and local L1 CPU bias gather
(`AUTO_BG_CPU`). Same bits (`coords` equal, max diff 0.0 across sizes 224 to 512 including ragged 300 and 333), taking
a further 0.164 s off an 8-fold batch of 512-token folds (6.356 to 6.201 s a fold at 1343 MHz median; 0.812 to 0.475 ms
per call at 512 tokens). `triatt_sdpa_tail` runs a staged zero-reconfig Blackhole pipeline (`TAIL_STREAMING=4`,
`SUBEXP_MATH_TILES=6`, `QK_SEED_SRCB=4`) that splits `sub_exp` across `TRISC_MATH` and `TRISC_PACK`, overlaps deferred
gate and reciprocal SFPU work on `TRISC_PACK` with `MAX`/`PV`/`QK` on `TRISC_MATH`, splits transposed `z^T` writes
across `NOC_1` and `NOC_0` (`ZT_NCRISC_TILES=3`), prefetches `z_in` and the next gate ahead of the head all-gather
(`ZIN_PREFETCH`), and paces DRAM reads (`READ_PACE=8`). Same bits (`coords` and `z` equal, max diff 0.0 across all 8
folds and 14 multi-size checks from 128 to 1024 tokens), taking another 0.167 s off an 8-fold batch of 512-token folds
(6.113 to 5.949 s a fold across 4 interleaved ABBA pairs at 1325-1350 MHz median).
A second pass on the same program stages the transposed `z^T` in two paced buffers with stateful packet writes
(`ZT_VAR_BLK`), starts a block's `z_in` read as soon as the previous block's output lands (`ZIN_EARLY`), forwards K and
V on their own transaction id so a flush never waits on the output write (`KV_TRID`), and runs the multi-tile `sub_exp`
as one continuous DST sequence without inter-tile reconfiguration (`EXP_CONT`), all Blackhole-only. Same bits
(`torch.equal` on 12 op shapes from 256 to 1024 tokens, and identical structures on all 44 folds of the 512-token
ground-truth grade, 0.000 A pose deviation). They take 0.119 s off an 8-fold batch of 512-token folds together with `triatt_lofi`, triangle attention's
SDPA at `LoFi` fidelity, which is a `--fast` lever (3.980 to 3.865 s a fold across 4 interleaved ABBA pairs, AICLK
median 1262-1293 MHz sampled during the folds). `triatt_lofi` was in normal mode until a 88-fold grade of the
512-token set found that it is the whole of a TM drift of -0.0076 [-0.0148, -0.0013] there; without it the same
stack scores -0.0032 [-0.0080, +0.0015] and passes. Its earlier 44-fold normal grade (DockQ -0.0024
[-0.0135, +0.0081], top pose 1.83 A against 2.18 A between seeds) was too small to see it. Scoping LoFi to the
starting-node triangle attention only (`triatt_lofi_sn`, fused SDPA tail, `S <= 512`) stays in Blackhole normal mode:
it is bit-identical on the native 11-complex set (`S > 512`), passes the 88-fold cropped-512 normal grade (DockQ
+0.0020 [-0.0018, +0.0062], TM -0.0018 [-0.0058, +0.0009], pose 1.378 A vs 2.216 A floor vs `main + #82`; DockQ
-0.0125 [-0.0262, +0.0004] vs PR #79 ship base, docking 48 of 88), and saves 0.029 s/fold median (-0.032 s/fold mean,
95% CI [-0.042, -0.022], 3.333 to 3.306 s/fold across 8 width-16 ABBA pairs at 1332-1336 MHz and 160 W).
On Blackhole, pair transitions (`pair_swiglu_ws`) also replace the 19-op degree-6 polynomial SiLU with a 5-op
`SFPLUTFP32` TABLE1 LUT2 approximation (`ws_lut2`, Blackhole-only), paired with bit-exact Blackhole I/O and scheduling
defaults (`WS_OPT`: no extra packer stall, full core row stagger, merged 2-tile NOC-paced residual reads, skipping
redundant `fc3` matmul re-init), L1 `permute_back_pk` defaults (`WG=1, RR=1`), and skipping all-zero additive
attention masks (`SKIP_ZERO_ATTN_MASK`) while keeping padded bias adds in L1. Graded on the normal bar across 11
complexes x 4 seeds (44 paired folds): DockQ -0.0017 [-0.0082, +0.0039], CA-lDDT -0.0000 [-0.0014, +0.0010], TM -0.0007
[-0.0028, +0.0014], pLDDT +0.0002 [-0.0010, +0.0013], ipTM -0.0020 [-0.0289, +0.0249], same-seed top pose median
1.226 A against a 1.639 A seed floor, docking 24 of 44 both ways, 0 non-finite, and 20/20 cross-chip CIF SHA-256
matches. The non-`ws_lut2` optimizations are bit-exact at fold level (`coords` equal, max diff 0.0). Together they take
0.168 s off an 8-fold batch of 512-token folds (6.236 to 6.068 s a fold across 4 interleaved ABBA pairs at 1343 MHz
median).
On Blackhole, the triangle-multiplication input and output kernels (`trimul_in_t1`, `trimul_tail_res`) also default
to NOC-paced 8-tile gather (`nb=8`), batched LayerNorm, double-buffered L1 `a` writes, and packer-overlapped gate
sigmoid without extra packer stalls (bit-exact layer, verified `torch.equal` across 256 to 1024 tokens), paired with
the degree-6 gate sigmoid polynomial (`trimul_sig6`) and T2 packer-thread sigmoid overlap (`trimul_t2_psig`). Graded
as one stack on the normal bar across 11 complexes x 4 seeds (44 paired folds): CA-lDDT +0.0004 [-0.0002, +0.0010],
DockQ -0.0055 [-0.0141, +0.0024], TM -0.0034 [-0.0096, +0.0004], ipTM -0.0024 [-0.0310, +0.0237], pLDDT -0.0007
[-0.0022, +0.0005], same-seed top pose median 1.023 A against a 1.639 A seed floor, docking 24 of 44 both ways,
0 non-finite, and byte-identical across chips 22 and 23. Together they take 0.113 s off an 8-fold batch of 512-token
folds (5.686 to 5.560 s a fold across 4 interleaved ABBA pairs at 1300 MHz median, min 1212 MHz; T1 1.061 to 0.873 ms
and T2 0.640 to 0.527 ms per call at 512 tokens, with T2 float64 relative error reduced 25%). `trimul_sig_lut2` failed
the normal bar and stays off by default.
On Blackhole, Boltz-2 trunk pair transitions and pair-bias / MSA projections also enable `pair_ln` (2D-multicast,
bank-staggered DRAM-to-L1 pair LayerNorm with HiFi4 reduction and HiFi2 reciprocal-sqrt), `pair_ln_hm` (fused
LayerNorm plus head-major narrow projection directly to L1 or DRAM for `AttentionPairBias` and `PairWeightedAveraging`,
with 2-row L1 splitting and bit-exact parity across 256 to 1024 tokens), and `apb_qkvf_bf16` (Pairformer
`AttentionPairBias` using fused `_sdpa32` with L1 `s_norm`/`qkv`/`o`/`g`/`bias` and exact fp32 softmax). Graded as
one stack on the normal bar across 11 complexes x 4 seeds (44 paired folds): DockQ +0.0018 [-0.0051, +0.0092],
CA-lDDT +0.0004 [-0.0011, +0.0027], TM -0.0000 [-0.0054, +0.0047], LRMSD +0.0764 [-0.9750, +1.1071], iRMSD +0.2341
[-0.4269, +0.9818], pLDDT -0.0010 [-0.0024, +0.0004], ipTM +0.0109 [-0.0170, +0.0395] (every 95 % CI covers 0),
same-seed top pose median 1.114 A against a 1.703 A seed floor, docking 24 of 44 both ways, 0 non-finite, and 20/20
cross-chip CIF SHA-256 matches (chips 20 vs 21). Each sub-group (`pair_ln` + `pair_ln_hm`, and `apb_qkvf_bf16`) also
passed the same normal grade alone. Together they take 0.154 s off an 8-fold batch of 512-token folds (5.159 to 4.999 s
a fold paired median -0.1537 s across 4 interleaved ABBA pairs on chip 21 at 1318 MHz median, min 1168 / max 1350 MHz,
loadavg 5.18 to 9.42, 0 declines).
On Blackhole, every Boltz-2 pair transition with 128 channels and a 512-wide hidden layer also runs as one fused
kernel (`pair_trans_pb`): LayerNorm, SwiGLU and the residual add in a single pass over `z`, and in the Pairformer
the next `AttentionPairBias` LayerNorm and bias projection ride the same pass, so `z` is read once instead of three
times. Graded on the normal bar across 11 complexes x 8 seeds (88 paired folds): DockQ -0.0045 [-0.0124, +0.0017],
CA-lDDT -0.0005 [-0.0018, +0.0004], TM -0.0005 [-0.0034, +0.0023], pLDDT -0.0001 [-0.0009, +0.0008], ipTM +0.0060
[-0.0029, +0.0183], same-seed top pose median 0.911 A against a 1.412 A seed floor, docking 48 of 88 both ways,
0 non-finite. It takes about 0.03 s off an 8-fold batch of 512-token folds (paired mean -0.0292 s, 95 % bootstrap
CI [-0.0538, -0.0060], 8 of 12 pairs negative, across 12 interleaved ABBA pairs on chip 16 at 1237-1256 MHz median
AICLK, min 1143 MHz; 4.0362 to 3.9788 s a fold paired median in the 8-pair run). `pair_trans_pb_lofi` passed the
same grade at LoFi but is not timed and stays off.
In the traced Boltz-2 diffusion loop, coordinates stage to device as `ROW_MAJOR` bfloat16 and tilize on-device inside
the captured trace (avoiding host 3-to-32 width padding every step), `weighted_rigid_align` uses a 3D `torch.bmm` fast
path with hoisted mask weights, next-step CPU augmentation and Gaussian noise draws overlap with non-blocking device
trace execution (preserving RNG draw order), atom-level `ConditionedTransitionBlock` memoizes its step-invariant
`output_projection(s)` across steps, and on Blackhole 12x10 `dit_gres_mm` uses `transpose=False` `(13, 4, 2, 1, 2)` at
`100 <= M <= 130` tiles so all 120 cores stay active with identical K-reduction order. Same bits (`coords` and `z`
identical across all 8 folds, cross-chip chips 0 and 3, and 10 multi-size checks from 256 to 1024 tokens): 0.222 s off
the synced diffusion stage (1.796 to 1.576 s a fold paired median across 4 interleaved ABBA pairs on chip 0 at
1275-1337 MHz median, total fold 5.259 to 4.926 s / -0.371 s paired median; corroborated at -0.190 s diffusion /
-0.248 s total in reverse-load same-chip A/B).
On Blackhole, Boltz-2's non-trunk, non-diffusion stages also enable the device input embedder (`ie_dev` in
`BH_LEVERS_NORMAL`, inherited by `BH_LEVERS_FAST`), compute distogram contact probabilities directly on device
(`ConfidenceHeadsDevice.contact_from_z`, keeping `[1, P, P, 64]` logits/probs in DRAM to avoid L1 CB clashes at
544-704 tokens) so the trunk skips the host `z` readback whenever callers do not request `z` or `pdistogram`,
tilize `PairAssemblyDevice` uploads on device with 1-gather `joint_table` relative positions and exact
zero-restraint/zero-bond fast paths, run `PairConditioningDevice` transitions via `ws_swiglu` with cached
`joint_table` relative positions, reuse per-fold host index/window tables via `fold_cache`, and skip redundant
single-chain uploads and bin rebuilds in `InputAtomEncoderDevice` and `ConfidenceHeadsDevice`. Graded as one stack on
the normal bar across 11 complexes x 4 seeds (44 paired folds): DockQ -0.0022 [-0.0143, +0.0077], CA-lDDT +0.0004
[-0.0002, +0.0011], TM -0.0017 [-0.0065, +0.0015], LRMSD +1.0941 [-0.2346, +2.7405], iRMSD +0.1864 [-0.3752, +0.8949],
pLDDT -0.0006 [-0.0018, +0.0007], ipTM -0.0005 [-0.0429, +0.0373] (every 95 % CI covers 0), same-seed top pose median
1.011 A against a 1.639 A seed floor, docking 24 of 44 both ways, 0 non-finite, 20/20 cross-chip CIF SHA-256 matches
(chips 20/21 vs 5/7), and 9/9 bit-exact multi-size/ragged/multi-chain parity checks from 256 to 1024 tokens with 0 OOM.
Together they cut the non-trunk, non-diffusion stages from 1,200.9 to 296.3 ms a fold synced and take 0.743 s off an
8-fold batch of 512-token folds (5.139 to 4.396 s a fold paired median -0.7434 s across 4 interleaved ABBA pairs on
chip 4 at 1287-1306 MHz median, min 1200 / max 1350 MHz over 309 samples, loadavg 3.87 to 9.51, coords and pLDDT
digests identical across chips 4 and 5).

On Blackhole, normal mode also keeps the diffusion transformer's token-block weights as block-fp8 (`dit_w8`), runs
the bf16 diffusion linears at HiFi2 (`dit_hifi2`), and runs the token blocks' fused qkv attention at HiFi2 instead of
HiFi4 (`dit_qkvf_h2`), while keeping the attention mask in bf16 (`dit_mask8` stays in `--fast`). The block-fp8
weights alone save about 40 GB of weight traffic over the 200 diffusion steps of a 512-token fold. Graded on the
normal bar across 11 complexes x 8 seeds (88 paired folds per set, 0 failed or non-finite): full-size PASS (DockQ
-0.0073 [-0.0210, +0.0029], CA-lDDT -0.0036 [-0.0081, +0.0023], TM -0.0031 [-0.0070, +0.0015], pLDDT -0.0024 with
worst complex -0.005, ipTM +0.0425 [+0.0219, +0.0659], same-seed top pose median 1.316 A against a 1.485 A seed
floor, docking 48 of 88 both ways); cropped-512 PASS (DockQ -0.0146 [-0.0314, +0.0008], CA-lDDT -0.0049 [-0.0101,
+0.0021], TM -0.0064 [-0.0193, +0.0056], pLDDT -0.0026 with worst complex -0.008, ipTM +0.0688 [+0.0306, +0.1232],
top pose 1.883 A against a 2.016 A floor, docking 48 of 88 both ways). Multi-size smoke from 256 to 1536 tokens
passes with 0 OOM. In locked 130 W ABBA timing on Galaxy (512 tokens, AICLK sampled during folds, 0 clock artifacts,
stable digests): -0.1943 s/fold at B=8 across 13 pairs on 7 chips (3.7649 at 1234 MHz to 3.5617 s at 1231 MHz, range
-0.2410 to -0.1755) and -0.2166 s/fold at width 16 with `diff_lanes` across 8 pairs on 4 chips (3.7337 to 3.5105 s at
1222 MHz, range -0.2437 to -0.1797). Adding `dit_mask8` pushed the earlier 44-fold normal pose median past the seed
floor (1.698 A against 1.543 A), so `dit_mask8` stays in `--fast` alongside `triatt_lofi`. `--fast` graded across 11
complexes x 4 seeds (44 paired folds): CA-lDDT -0.0053 [-0.0107, +0.0015] against the 0.03 bar, pLDDT -0.0024 (worst
complex -0.009 against 0.05), DockQ -0.0121, ipTM +0.0495 [+0.0230, +0.0877], docking 24 of 44 both ways, same-seed
top pose 1.632 A against a 1.564 A seed floor.

On Blackhole, a Boltz-2 batch of 16 or more folds rolls its diffusion out as two half-batches in lockstep
(`diff_lanes`, on by default): one half replays on the chip while the other half's sampler runs on the host, so
each hides the other's host time. It is worth 0.064 s a fold on a 16-fold batch (18 ABBA pairs on three Galaxy
chips, AICLK median 1256-1287 MHz), and every structure is bit-identical to the same folds run as one batch.
Smaller batches are untouched: a half-batch below 8 folds replays too slowly for the trade to pay.

**RFD4** runs its trunk's pair transition and triangle-multiplication input projection with block-fp8
weights and a bf16 matmul kernel, and runs the pair transition (`pair_block`) and the triangle
multiplication's output (`pair_tail`) as one program each with the residual add into the fp32 pair stream,
and forms each block's pair biases (`pair_bias_rms`) and writes the pair update (`pair_write_res`) as one
program each, by default (`rfd4.trunk.NORMAL_LEVERS`). On 30 seed-matched 512-token binder designs against fp32 numerics
the designed chain moves 7.2 A median against a 37.2 A seed-to-seed spread, with radius of gyration, bond
outliers and clashes unchanged. The trunk takes 44.1 s a 512-token design on a Blackhole chip at 1331 MHz,
against 57.9 s without the two fused programs and 64.3 s in fp32; the fused programs are 1.05x at 128 tokens
and 1.24x at 256. The pair-bias and pair-write programs are a further 1.10x at 512 tokens (43.6 to 39.8 s,
1337 MHz) and 1.06x at 256 in a paired measurement on one chip, graded on 31 designs with radius of gyration,
bond outliers and clashes unchanged. The triangle multiplication's input kernel runs as one launch with block-fp8
resident weights at HiFi2 and its gate sigmoid on the packer (`trimul_t1_psig`, `trimul_gin_hifi2`, `trimul_t1w8`):
a further 1.09x at 512 tokens (40.6 to 37.2 s, 1318 MHz) and 1.08-1.13x from 160 to 640 tokens, paired on one
chip; on 31 seed-matched 512-token designs the designed chain moves 7.3 A median against a 38.2 A seed-to-seed
spread, with radius of gyration, bond outliers and clashes unchanged. Below 160 tokens, where that input kernel does
not run, the output program still serves (`pair_tail_small`): 1.05x on the trunk at 128 tokens and 1.02x at 96, and a
128-token design takes 5.40 s instead of 5.66 s (1347-1350 MHz). On 30 seed-matched 128-token designs the designed
chain moves 0.03 A median against a 5.4 A seed-to-seed spread, with radius of gyration, bond outliers and clashes
unchanged. From 288 tokens the triangle contraction runs on `bmm_res` at HiFi2 (`trimul_bres`,
`trimul_bres_hifi2`, RFD4's set only): a 512-token design takes 39.8 s instead of 41.3 s (1.04x, 1331 MHz, 31 paired
designs), the 384-token trunk 1.09x, 256 unchanged; the designed chain moves 2.2 A median against a 38.1 A seed-to-seed
spread and the binder grade passes. The pair stream itself is bf16 between sublayers (`pair_bf16z`): outer_residual,
`pair_tail` and `pair_block` read it and write it in place, rounding once per write, which takes a 512-token design
from 37.6 to 30.3 s (1287-1325 MHz) with the trunk pass 1.22x faster at 512 tokens and 1.15x at 256; on 31
seed-matched 512-token designs the designed chain moves 2.8 A median against a 38.6 A seed-to-seed spread and the
binder grade passes. At 384 and 512 tokens `pair_tail` reads the contraction's channel-major output itself
(`pair_tail_cm`), so the triangle no longer moves it back to the pair layout: bit-identical, the trunk pass 1.015x
faster (1325-1350 MHz). At sizes whose tiles spread unevenly over the chip's cores (256, 288, 320, 352 and 448 tokens
on a 110-core chip) it measured 1-6 % slower or no faster, so it steps aside there.
The input kernel also writes its two projections in block-fp8 so the
contraction reads half the bytes (`trimul_t1b8`, RFD4's set only): 26.48 to 25.76 s a 512-token design on the trunk
(1.028x, 1350 MHz, paired), 1.018x at 384, 256 unchanged; the designed chain moves 2.24 A median against a 38.8 A
seed-to-seed spread and the binder grade passes.
On Wormhole, RFD4's normal set also takes block-fp8 projections where the pairing costs the busiest core one work
item in seven or more (`trimul_t1b8_near`): single designs in the 352 bucket and from 448 tokens up, most batched
shapes from 224. Four 336-token designs drop from 22.22 to 21.01 s each on one chip at 1000 MHz, a 512-token design
from 48.2 to 44.8 s, and the binder grade passes at batch 1 and batch 4.
Also on Wormhole, in both modes, a recycle's pair input is one program instead of the norm, the projection and the
add (`pair_recycle`): nothing is rounded before the add, so designs move and the binder grade passes at batch 1 and
batch 4. With the block-fp8 pairing above, four 336-token designs go from 21.5 to 20.0 s each on one chip at
1000 MHz; under `--fast` the program alone saves 0.3 s a design.
On Wormhole, in both modes, RFD4's token track also runs with less around it (`tok_exact_clean`,
`tok_qkvg_packed`, `tok_attn_mask_fused`, `tok_cond_bcast`, `tok_min_mm`, RFD4's set only). A serving call that needs
no pair output stops making one; q, k, v and the gate come from one packed projection; the attention mask is applied
inside the attention kernel instead of 21 separate programs a call; the 252 per-block adaLN and scale linears become
3 multicast linears over the whole stack; and every token-track linear takes a per-shape minimal matmul program. Four
336-token designs go from 19.92 to 19.39 s each on one chip at 1000 MHz (-2.7 %, counterbalanced same-chip ABBA,
32 designs a side), and 128-token designs at batch 8 save 0.13 s each. The model does the same 60 steps and 180 trunk
passes; the designed chain moves and the binder grade passes. Tracing the step was measured and does not help: host
dispatch is already hidden behind device work, so a captured trace only adds its input copy.
On Wormhole, in both modes, a design whose token count is padded up to its bucket keeps the pair stream in
block-fp8, as a design that fills its bucket exactly already did (`mask_at_mix_z8`). Four 336-token designs in the
352 bucket go from 16.47 to 15.68 s each on one chip at 1000 MHz (1.050x, counterbalanced same-chip ABBA, 32 designs
a side); the designed chain moves 5.5 A median against a 28.0 A seed-to-seed spread and the binder grade passes.
On Wormhole, when several designs run as one batch, the triangle multiplication's output kernel reads the
contraction in its channel-major order and puts it back in channel-last order itself, so the separate move program
is gone (`trimul_t2pk`, both modes). It applies when the batch's pair rows spread evenly over the cores and fit in
L1; single designs and 512-token designs keep the separate move. Its LayerNorms also compute their statistics and
the normalisation in the math unit's accumulator (`trimul_ln_fused`, both modes). Measured on their own against the
release before the fused pair transition above, four 336-token designs go from 19.64 to 18.65 s each on one chip at
1000 MHz (1.053x) and a single 336-token design from 24.16 to 23.65 s (1.022x; 24.06 to 23.57 s over the 32-design
counterbalanced grade, 1.021x). Without `trimul_ln_fused` the designs are bit-identical to that release and 0.61 s
faster at batch 4 (0.23 s at batch 1); with it, the designed chain moves 3.4 A median at batch 4 (against 28.4 A
seed-to-seed) and 1.25 A at batch 1 (against 27.5 A seed-to-seed), and the binder grade passes at both batch 4 and
batch 1.
With several designs a step (`pair_batch`), the triangle multiplication takes the whole sample batch in one call and
picks its route on the batch's pair rows, so 16 designs of 128 tokens run the route one 512-token design runs, where
they ran one call per design. At one design a step nothing changes. 128 tokens at width 16 goes from 4.34 to 2.27 s a
design and 256 at width 4 from 12.25 to 7.82 s (1306-1331 MHz); the designed chain moves 0.07 A median at 128 and 1.9 A
at 256 against 5.4 A and 24 A seed-to-seed, and the binder grade passes.
The pair transition's two matmuls run at HiFi2 (`pair_block_hifi2`, RFD4's set only): the block-fp8 weights keep
every bit and the bf16 activation loses its last mantissa bit. The 512-token trunk goes from 25.87 to 24.32 s a
design (1.064x, 1350 MHz, paired) and 256 1.041x; the designed chain moves 5.1 A median against a 38.8 A
seed-to-seed spread and the binder grade passes.
On Wormhole, in both normal and `--fast` modes, the pair transition folds its LayerNorm affine into the first
projection in float64, reuses the input buffer for the residual add at 4-tile output groups, applies ReLU in the
packer, runs 4-tile FPU LayerNorm reductions, and runs its two transition matmuls at LoFi with block-fp8 internal
activations while keeping HiFi4 on LayerNorm and the fused pair bias (`pair_block_lofi`, RFD4's Wormhole sets only).
At 336 tokens in the 352 bucket on one Galaxy chip at 1000 MHz, four designs drop from 19.57 to 17.98 s each
(1.089x, counterbalanced), a single design drops from 24.03 to 22.36 s (1.075x), and `--fast` at 352 batch 4 drops
from 19.47 to 17.94 s (1.085x). On 32 binder designs the designed chain moves 5.13 A median against a 28.38 A
seed-to-seed spread (32/32 under), radius of gyration KS p is 0.967, clashes and bond outliers are unchanged, and
cross-chip digests match 4/4. The HiFi2 bf16 variant (`pair_block_fast`, 18.45 s at 336 batch 4, 1.061x, n=32
pass) stays opt-in. Blackhole and RFD4 training are unchanged.
On Blackhole, both normal and `--fast` modes now enable those 16 already-graded levers by default
(`rfd4.trunk.BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`): `pair_block_lofi`, `trimul_t2pk`, `trimul_t2_psig`,
`trimul_ln_fused`, `trimul_t1b8_near`, `trimul_t1_lofi`, `tok_exact_clean`, `tok_cond_bcast`,
`tok_qkvg_packed`, `tok_attn_mask_fused`, `tok_rms_adaln_packed`, `tok_min_mm_f16`, `tok_mm2d`,
`tok_out_mm_gres`, `tok_adaln_node_norm`, and `tok_fc_mm_gate`. `tok_min_mm` stays off on Blackhole
(D-rfn-263), and `trimul_t1_stats`, `trimul_t1_fgmask`, and `mask_at_mix_z8` stay Wormhole-only. On `qb2`
(`p300c-dev`), alternating ABBA runs raise default throughput by 1.3513x at 128 b128 (0.77563 to 1.04809
designs/s, AICLK 1206-1225 MHz), 1.3055x at 256 b32 (0.22207 to 0.28990 designs/s, AICLK 1231-1256 MHz), and
1.2843x at 512 b4 (0.05633 to 0.07234 designs/s, AICLK 1212-1243 MHz). The combined 128 b16 binder grade
passes (n=64 per arm, Rg KS d=0.2344 p=0.0600, delta +0.0162 A vs 0.6172 A seed floor, zero non-finite coords),
and 512 b4 CIFs pass parity (`rg_delta` -0.1609 A, zero outliers or non-finite coords). All promoted levers
either live in `TRAIN_DROPS` or are gated by `not ops.taping()`, so training numerics do not move.

On Blackhole, both normal and `--fast` modes also enable the four T1 levers (`rfd4.trunk.BH_T1_LEVERS`):
`t1_ln_nogb`, `trimul_t1_xn8`, `trimul_t1_wpair`, and `trimul_t1_gwrp4` (55 levers total in `BH_NORMAL_LEVERS`
and `BH_FAST_LEVERS`). `t1_ln_nogb` and `trimul_t1_xn8` free 141,312 B of L1 on Blackhole, letting `trimul_t1_wpair`
(`T1_WPAIR=2`, bit-exact) and `trimul_t1_gwrp4` (`T1_GATH_WR=2` + `T1_PAIR4=1`, bit-exact) fit inside the 0.85 L1
gate (`1204736 <= 1242496 B` unmasked; masked 352 falls back cleanly to `wpair=2, pair4=0` at `1230336 B`). On `qb2`
card 2 (`p300c-dev`), alternating ABBA runs vs the 51-lever Blackhole base cut `design_s` from 55.579 to 50.914 s at
512 b4 (+9.16% raw, +10.58% @1350, AICLK 1209/1194 MHz; `nx == nxw == nxwg` bit-exact), 111.672 to 102.760 s at
256 b32 (+8.67% raw, +9.26% @1350, dps 0.27997 to 0.29990, 1.0712x, AICLK 1209/1202 MHz), and 120.256 to 112.873 s
at 128 b128 (+6.54% raw, +8.79% @1350, dps 1.03497 to 1.10481, 1.0675x, AICLK 1212/1187 MHz; brief `b` dips to
1006/800 MHz). At 352 b4, normal (25.165 s @1225 MHz) and `--fast` (24.969 s @1237 MHz) share one digest
(`59dfe289aff4`), and 512 b16 l2 runs at 0.07281 designs/s (211.847 s, AICLK 1231/1193 MHz). The 128 b16 binder grade
passes (n=64 per arm, Rg KS d=0.25 p=0.0392, delta -0.0178 A vs 0.6172 A seed floor, inside floor; bond/clash p=1.0,
zero non-finite coords, 64/64 unique; grade mean 0.94547 to 1.00563 designs/s, 1.0636x at AICLK 1273/1281 MHz).
512 b4 (`rg_delta` +0.0404 A), 256 b32 (`+0.1041 A`), and 128 b128 (`+0.0004 A`) CIFs pass with zero non-finite coords.
All four levers live in `TRAIN_DROPS`, so R4T training is unchanged.

On Blackhole, both normal and `--fast` modes also enable `pair_block_lofi_h2` (`rfd4.trunk.BH_PAIR_WS_LEVERS`,
56 levers total in `BH_NORMAL_LEVERS` and `BH_FAST_LEVERS`). It runs LayerNorm and pair-bias inside `pair_swiglu_ws`
in HiFi2 with bf16 temporaries (mean kept in fp32), fused `var+rstd`, baked `1/C`, in-place `cb_out` aliasing, and
minimal srcA/srcB reconfigs. On `qb2` card 2 (`p300c-dev`), alternating ABBA runs vs the 55-lever Blackhole base
cut `design_s` from 50.931 to 49.638 s at 512 b4 (+2.61% raw, +2.82% @1350, dps 0.07744 to 0.07974, 1.0296x,
AICLK 1202.5/1200.0 MHz, G2 2.464x @1350 vs B200 `0.3.0` b4 and 2.433x vs b8 est), 101.792 to 100.650 s at
256 b32 (+1.13% raw, +1.64% @1350, dps 0.30105 to 0.31402, 1.0431x, AICLK 1215.0/1209.0 MHz, G2 2.347x @1350),
and 108.912 to 106.601 s at 128 b128 (+2.17% raw, +1.38% @1350, AICLK 1227.5/1237.0 MHz, G2 2.061x design /
2.249x @1350; raw `dps` 1.08960 to 1.03839 was hit by host `featurize_s`/`write_s` spikes of 6.5-14.0 s and
7.3-10.2 s on `a1`/`b1`/`b2`). At 352 b4, normal (24.527 s @1237 MHz) and `--fast` (24.552 s @1225 MHz) share
digest `0588c71ed565`, and 512 b16 l2 runs at 0.07639 designs/s (207.896 s, AICLK 1231/1206 MHz, G2 2.077x wall /
2.294x @1350). The 128 b16 binder grade passes (n=64 per arm, Rg KS d=0.0938 p=0.9450, delta +0.0004 A inside
0.6172 A seed floor, bond/clash p=1.0, zero non-finite coords, 63/64 vs 64/64 unique; clean seeds 1000/1100 run
15.415 to 15.142 s, +1.80%; seed 1110b took 13.23 foreign cores). All 6 checked CIF directories pass finiteness
and bond checks (`512 b4` `rg_delta` -0.0719 A). `pair_block_lofi_h2` lives in `TRAIN_DROPS`, so R4T training is
unchanged.

Default on for RFD4 on Blackhole (normal and `--fast`, `BH_TOK_W8_LEVERS` in `BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`,
`62 -> 66` levers; in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `WH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`):
`tok_mmgate_lofi_b8`, `tok_mmgres_bh_opt`, `tok_qkvg_bh_opt`, and `tok_adaln_b8` switch the Blackhole token-track
W8 `HiFi2` matmuls to `LoFi` with `bfloat8_b` activations and outputs where L1-safe: `tok_mmgate_lofi_b8` runs `mm_gate`
at `LoFi` with `fp32_dest_acc_en=True`, `rfd4_sfpu` (`RNE_BF16=false`), and `bfloat8_b` output (accepting `bfloat8_b`
input), with Stage 3 `M=8192` (`mt_core=26, nt_core=18, kt=24`) block spec `(4,12,6,4,1)`; `tok_mmgres_bh_opt` accepts
`bfloat8_b` input and selects `nb=3` `LoFi`/`f16` configs on `tr_bf16` and `attn` for `mt >= 256` (Stage 3 `(8,24,3,2,3)`
for `mt >= 256`, `x_b8`; `TT_BIO_TOK_MMGRES_KEEPACC=1` keeps `HiFi2`/`fp32_dest`); `tok_qkvg_bh_opt` runs `qkvg` on
`experimental.minimal_matmul` at `LoFi` with `bfloat8_b` output for `mt >= 256` (Stage 3 `(24,4,10,4,2)` for `bfloat8_b`
input; `TT_BIO_TOK_QKVG_BF16_OUT=1` keeps `bfloat16` output) and enables forward-only `bfloat8_b` input in
`qkv_heads_fwd_raw` (`packed=True, cos=None`), `pair_bias_attn_fwd` (`q,k,v`), and `merge_heads_gate_fwd_raw` (`g`);
`tok_adaln_b8` emits `bfloat8_b` from `rms_adaln_bcast_sep` when feeding `tok_mmgate_lofi_b8` or `tok_qkvg_bh_opt`
(`mask is None`). Opt-out with `TT_BIO_LEVERS=-tok_mmgate_lofi_b8,-tok_mmgres_bh_opt,-tok_qkvg_bh_opt,-tok_adaln_b8`.
On `qb2` card 2 (`p300c-dev`), pre-promotion 3-pair ABBA at `128 b128 l64` (`AICLK 1206-1231 MHz`) cut warm `design_s`
from 108.211 to 105.994 s/batch (+2.05% raw; @1350: 97.653 to 95.997 s, +1.70%). Post-promotion verification on `qb2:2`
(`897f9569ed`) confirms `128` off matches base digest `8847d45d9f0d`, `256 b32` matches `a12ca2307a16` (98.334 s,
89.229 s @1350, `AICLK 1225 MHz`), `352 b4` normal vs `--fast` are bit-identical (`e3c685419507`, 23.750 vs 23.692 s,
`AICLK 1231 MHz`), and `512 b4` default vs `-tok_*` is neutral-to-faster (48.265 to 48.191 s; @1350: 42.437 to
42.158 s, +0.66%, `AICLK 1181-1187 MHz`), with all CIF checks finite and 0 bond outliers. Stage 3 `grade128` `n=64`
binder grade passes (whole Rg KS d=0.1719 p=0.3081 delta -0.0085 A inside 0.6172 A floor; chain B Rg KS d=0.1563
p=0.4220 delta -0.0209 A; bond/clash p=1.0; paired chain B CA RMSD median 0.0398 A, max 0.5361 A vs 0.3291 A floor,
58/64 under). Note: single-pair `s128_default` with Stage 3 showed +2.30% raw / +1.26% @1350 on `c1ae46c13b` and was
host-disk-contended on `897f9569ed` (`write_s` 18.357 s, 86 W, +0.34% raw / -0.63% @1350). Wormhole and R4T training
are unchanged.

Default on for RFD4 on Blackhole (normal and `--fast`, `BH_BRES_DRAM_LEVERS` in `BH_NORMAL_LEVERS` / `BH_FAST_LEVERS`,
`61 -> 62` levers; in `UNGRADED_LEVERS` and `TRAIN_DROPS`, off `WH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`):
`trimul_bres_bh_dram` enables the balanced-NOC split-B `bmm_res` kernels (`reader_bs.cpp`,
a_depth=2, b_pace=16, b_ovlp, b0_ovlp, m2n2`; `tri_in`: `b_split_cols=8, tail_split=3, a_depth=16, a_bulk, ta_rows=8,
out_depth=4, out_batch, b_pace=32, a_pace=64, b_ovlp, m2n2, a_first, defer_bwait`). It splits `b` columns across NOC 0
and NOC 1, uses 2x2 output subblocks, overlaps `b` reads with output writes, and partitions the 16-row tail evenly
(`6+6+4` under `tail_split=3`). On `qb2` card 0 (`p300c-dev`), standalone `512 b4` calls drop from 2.5514 to
2.2407 ms (`tri_out`, 335.36 to 381.86 GB/s, AICLK 1168 MHz) and 2.8283 to 2.4361 ms (`tri_in`, 302.53 to
351.23 GB/s, AICLK 1218 MHz), both bit-equal (`max_abs=0.0`). In a 3-pair alternating single-chip ABBA at `512 b4`
(`qb2:0`, AICLK 1225-1250 MHz median), warm `design_s` drops from 12.3474 to 12.0932 s/design mean (12.4027 to
12.0262 median; +2.06% raw mean, +3.04% raw median; @1350: 11.3745 to 11.0447 mean, +2.90%, 1.0299x; 11.3336 to
11.0196 median, +2.77%) with identical digests across all 6 warm legs (`dd62fed92c0e`). Default promotion verified on
`qb2:2`: `352 b4` normal vs `--fast` bit-identical (`62c24ae45bb4`, AICLK 1231/1237 MHz), `512 b4` default ON vs
`-trimul_bres_bh_dram` OFF bit-identical across compile `b1` (`e3c1474a3c1f`), compile `b4` (`899085c41e82`), and warm
(`4209babfff4c`, 50.836 to 50.397 s, AICLK 1218/1206 MHz), and `358/358` generated CIFs finite (`520,011` atoms).
Disable with `TT_BIO_LEVERS=-trimul_bres_bh_dram`. Wormhole, shared default lever sets, and R4T training are unchanged.

Default on for RFD4 on Wormhole (normal and `--fast`, `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`, `61 -> 62` levers; in
`UNGRADED_LEVERS` and `TRAIN_DROPS`, off `BH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`): `trimul_bres_wh_dram` reuses
the balanced-NOC split-B `bmm_res` kernels (`reader_bs.cpp`, `compute_bs.cpp`, `writer_bs.cpp`) for
`[4, 256, 352, 352]` `bfloat8_b` (`tri_out`: `b_split_cols=9, tail_split=4, a_depth=11, a_bulk, b_ovlp, b0_ovlp,
b_pace=10, a_pace=16`, 418,880 B L1; `tri_in`: `b_split_cols=7, tail_split=4, a_depth=2, b_ovlp, b0_ovlp, b_pace=4`,
333,696 B L1). `b_pace` keeps WH DRAM/NOC FIFOs from saturating behind a single barrier across 72 cores, and `m2n2`
stays off on odd `mt=11, nt=11`. On `.103` chip 25 (`sweep_v4`), standalone `352 b4` calls drop from 2.4714 to
1.9489 ms (`tri_out`, 163.64 to 207.51 GB/s, 89.0% of roof, AICLK 1000 MHz) and 2.5644 to 1.9661 ms (`tri_in`,
157.71 to 205.70 GB/s, 88.2% of roof, AICLK 992 MHz), both bit-equal (`max_abs=0.0`). In a 3-pair alternating
single-chip ABBA at `336 b4` (`.103` chip 20, pre-merge `t28163f167d`, AICLK 1000 MHz median all 6 legs, min
982-990 MHz, `BR_WH_COUNTS` `bs_served=5040` on cand / `0` on base), warm `design_s` drops from 12.2942 to
11.9522 s/design mean (-0.3419 s/design, +2.78%, 1.0286x; median 12.2963 to 11.9512, -0.3450 s/design, +2.81%,
1.0289x; wall mean 12.5565 to 12.2153, -0.3412 s/design, +2.72%, 1.0279x), with identical warm (`c9b83ba6ed1df859`),
compile b1 (`639e2f0221f2a05b`), and compile b4 (`1c9382de51cd6d0f`) digests across all 6 legs. Promotion checks
on `.103` (`11f809c586`, AICLK 1000 MHz median every leg) confirm non-`352 b4` shapes (`128 b8`, `256 b4`, `512 b1`,
`336 b1`) pass cleanly with `bs_called=0`, `352 b4` normal vs `--fast` are bit-identical (`4b3dd7120eaaf51b`),
and `336 b4` default ON (`12.0173 s/design`) vs `TT_BIO_LEVERS=-trimul_bres_wh_dram` OFF (`12.3475 s/design`,
`-0.3302 s/design`, `1.0275x`) share identical warm (`0c204de4f173a8ad`), compile b1 (`4dff6c0d0eb06309`), and
compile b4 (`acc8bb6f81be031d`) digests (57/57 smoke CIFs finite). Blackhole, `WHOLE_CH=False`, `NORMAL_LEVERS`,
`FAST_LEVERS`, and R4T training are unchanged.

Default on for RFD4 on Wormhole (normal and `--fast`, `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`): `pair_block_lofi_h2` runs
the pair transition's fused LayerNorm and pair-bias path at HiFi2 with bf16 temporaries (keeping `mean` in fp32),
fused `var+rstd`, in-place `cb_out` aliasing, and minimal srcA/srcB reconfigs on top of `pair_block_lofi`. `NORMAL_LEVERS`
and `FAST_LEVERS` remain untouched, and `pair_block_lofi_h2` stays in `TRAIN_DROPS` so R4T training is unchanged.
On `.108` at 336 tokens batch 4 (1000 MHz median, min 964-981 MHz, three alternating single-chip ABBA pairs on chip
20), `design_s` drops from 51.9457 to 50.9110 s/batch (12.9864 to 12.7278 s/design, -0.2587 s/design, 1.0203x; wall
1.0193x; base digest matches `rfn-wh-pair-init` across chips 12 and 20). Multi-shape smokes fire with
`lofi_h2 == called` and `other=0` at 128 b8 (2.1501 s/design), 256 b4 (7.8548 s/design), 512 b1 (33.5390 s/design),
and 352 b4 normal/`--fast` (12.6412 / 12.6385 s/design, bit-exact digests across compile b1/b4 and measure b4);
204/204 generated CIFs are finite (515,095 atoms). Official `n=32` binder grade passes: whole complex Rg KS d=0.1250
p=0.9693 (21.3357 vs 20.9758 A, delta +0.3599 A inside 0.6172 A seed floor, paired CA RMSD median 1.912 A vs 19.572 A
floor, 32/32 under), binder chain B Rg KS d=0.1250 p=0.9686 (17.2765 vs 17.1207 A, delta +0.1558 A inside 0.6172 A
seed floor, paired CA RMSD median 2.127 A vs 17.651 A floor, 32/32 under), zero clash or bond outliers, zero non-finite
coords, and 32/32 unique sequences per arm.

Default on for RFD4 on Wormhole (normal and `--fast`, `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`): `rfd4_pair_init` runs
the single-pass on-card initial pair kernel with a static `PairPalette` table (eliminating the per-step host bin
build, `z_init` fp32 write, and trunk-entry `_masked_copy` cast). It stays opt-in on Blackhole (-0.52% at 512 b16 l2)
and is isolated from training via `TRAIN_DROPS` and `not ops.taping()`. On `.108` at 336 tokens batch 4 (1000 MHz
median, three alternating single-chip ABBA pairs on chip 12), `design_s` drops from 53.7227 to 52.0260 s/batch
(13.4307 to 13.0065 s/design, -0.4242 s/design, 1.0326x; wall 1.0310x; digests identical across all pairs). Multi-shape
smokes pass with `declined=0` and `palette_fallback_to_proj=0` at 128 b8 (2.1848 s/design), 256 b4 (7.9945 s/design),
512 b1 (34.1140 s/design), and 352 b4 normal (12.9153 s/design); 204/204 generated CIFs are finite (514,952 atoms).
Official `n=32` binder grade passes: whole complex Rg KS d=0.0938 p=0.9995 (20.9758 vs 21.0567 A, inside seed floor,
paired CA RMSD median 2.016 A vs 19.537 A floor, 32/32 under), binder chain B Rg KS d=0.1250 p=0.9680 (17.1207 vs
17.1412 A, inside seed floor, paired CA RMSD median 2.231 A vs 18.012 A floor, 32/32 under), zero clash or bond
outliers, zero non-finite coords, and 32/32 unique sequences per arm.

Opt-in only (`UNGRADED_LEVERS`, `TRAIN_DROPS`, off all default lever sets): `ae_fast_decoder` enables the pure
on-device `AEHalf._block_dev` path (`minimal_matmul` + `fused_sdpa` + bf16 hi/lo input/head weights, zero per-layer
host syncs) on RFD4's autoencoder decoder in `DesignEngine`. `cond_b1` deduplicates `FlowNetwork._conditioning()`
to batch size 1 and expands along dim 0 when every batched tensor in the input batch has leading dim 1 (cuts CPU
conditioning time 4-155x; off by default because CPU BLAS at `b=1` vs `b=B` shifts `modulation` by `1e-7`).

Default on for RFD4 on Wormhole (normal and `--fast`, `WH_TOKBLOCK_LEVERS`): RFD4's token track merges its
attention/transition gated-residual epilogues into the output matmuls (`tok_out_mm_gres`), folds the attention's
`node_norm` into the preceding adaLN program (`tok_adaln_node_norm`), and runs the transition's first matmul and
SwiGLU gate in one pairwise `mm_gate` program (`tok_fc_mm_gate`). Together those drop 56 launches per trunk pass
(10,080 per 180-pass call). On Wormhole normal, `WH_T1_LEVERS` also enables `trimul_t1_gwrp4` (`T1_GATH_WR=2` +
`T1_PAIR4=1`, bit-exact 36/36 design digests, -0.2767 s/design solo at 336 batch 4), and `outer_residual` enables
`_OR_STATS_DEFAULTS` (`gran=12, wfl=True, acc4=True, fast_pj=True, stats_fast=4`) strictly on `OR_STATS=1` calls
(`trimul_t1_stats`). `OR_STATS=0` calls (Blackhole `NORMAL_LEVERS` / `BH_NORMAL_LEVERS`) keep
`gran=4, wfl=False, dst2=False, acc4=False, fast_pj=False, stats_fast=0` untouched. Explicit `TT_BIO_OR_*` env vars
still override every field. On `.108` at 336 tokens batch 4 (1000 MHz median on every leg, three alternating
single-chip ABBA pairs across chips 25 and 8), the combined Wormhole default flip cuts `design_s` from 57.560 to
53.686 s/batch (14.3900 to 13.4214 s/design, -0.9686 s/design, 1.0722x; wall 1.0715x), with bit-exact cross-chip
digests across chips 25 and 8. The combined 336 batch 4 binder grade passes (`n=32` per arm): whole complex Rg KS
d=0.0938 p=0.9994 (21.0567 vs 21.0622 A, inside seed floor), binder chain B Rg KS d=0.1563 p=0.8351 (17.1412 vs
17.1693 A, inside seed floor), zero clash or bond outliers, zero non-finite coords across 204 generated CIFs, and
32/32 unique sequences per arm. Paired CA RMSD median is 2.203 A whole complex (vs 18.796 A seed floor, 32/32
under) and 2.291 A binder chain B (vs 17.637 A seed floor, 32/32 under). All four promoted levers live in
`TRAIN_DROPS`, and `trimul_t1_stats` is Wormhole-only, so R4T training is unchanged. On `qb1` at
128 tokens batch 128 (`l64`, same-card ABBA against `TT_BIO_TOK_MIN_MM_BH=1`), wall throughput rises from
1.07309 to 1.10229 designs/s (+2.72%, clock-scaled `design_s` at 1350 MHz 115.246 to 111.892 s, 1.0300x,
AICLK 1325-1337 MHz median, 1300-1318 min). On `qb2` card 2 against `ship` (same-card ABBA, 128 batch 128
`l64`, AICLK 1243-1250 MHz median, 1200-1206 min), `design_s` drops from 119.850 to 117.499 s (-2.351 s,
1.0200x raw; clock-scaled at 1350 MHz 110.957 to 108.374 s, 1.0238x; unspiked wall throughput 1.05671 to
1.07851 designs/s, +2.06%). All three solo token-block binder grades also pass: BH 128 batch 16 n=64 against `ship`
(Rg KS d=0.1406 p=0.5518, delta +0.0050 A), BH 128 batch 16 n=64 against `keepacc` (d=0.1406 p=0.5462,
delta +0.0095 A), and WH 336 batch 4 n=32 against `tok_mm_wide` (d=0.1250 p=0.9679, delta -0.1599 A).
Opt-in on Wormhole, four designs a batch: RFD4's two widest token-track matmuls take a wider matmul block
(`tok_mm_wide`, off by default). A block reads its own rows and columns from DRAM, so fewer and wider blocks move
less data even when they leave cores idle, and the combined projection and the first feed-forward matmul move
55 MB a call instead of 93 MB. Four 336-token designs in the 352 bucket go from 16.31 to 16.22 s each on one chip
at 1000 MHz (1.0055x), measured as alternating runs on one chip. The block sums its inputs in the same order, so a
single trunk call returns the same bits, but a whole design does not: over 60 steps and 180 trunk passes the
designed chain moves 1.59 A median against a 28.04 A seed-to-seed spread (32/32 under), radius of gyration KS p is
0.999, and clashes and bond outliers are unchanged, so the binder grade passes on 32 designs. The block is chosen
for a batch of four and is not used at other batch sizes, and Blackhole, every other model and RFD4 training are
unchanged.
On Wormhole, RFD4's triangle multiplication runs its three input projections at LoFi while keeping the LayerNorm at
HiFi4 (`trimul_t1_lofi`), folds that LayerNorm's gamma into the projection weights in float64 on the host so the
kernel drops two circular buffers, their DRAM reads and the per-row multiply and add (`t1_ln_nogb`), and holds the
gathered input in block-fp8 (`trimul_t1_xn8`), all three RFD4's Wormhole set only, normal and `--fast`. At 336
tokens in the 352 bucket on one Galaxy chip at 1000 MHz, four designs drop from 16.48 to 16.12 s each (1.022x,
counterbalanced over four parts and eight chips, 32 designs an arm), and under `--fast` from 17.49 to 16.90 s
(1.035x, paired on one chip). The designed chain moves 5.03 A median against a 27.19 A
seed-to-seed spread (32/32 under), radius of gyration KS p is 0.999, clashes and bond outliers are unchanged at
zero, and the binder grade passes. `t1_ln_nogb` only applies to a checkpoint whose T1 LayerNorm bias is zero
(`nvidia/RFD4-Proteina`'s is); one with a bias keeps the previous kernel. Blackhole and RFD4 training are unchanged.
Default on for RFD4 on Wormhole (normal and `--fast`, `WH_T1_LEVERS`): `trimul_t1_wpair` (`T1_WPAIR=2`) replaces T1's gather staging buffers with a
pair-combined mantissa hold (`SLOTS * 32 * 512 B` per RISC in DRAM face-pair layout) and issues interleaved 512 B
mantissa + 32 B exponent writes once per face pair instead of per 8-row item, with a deferred flush at the next pair.
Gated by the `0.85 * l1_bank_bytes` check so `bfp8` 336/352 calls enable it and `bf16` calls fall back to the
previous writer. On `.108` at 336 b4 (AICLK 1000 MHz, counterbalanced same-chip ABBA inside one cell) it saves
0.440 s a design (`14.900 -> 14.421` chip 14, `14.926 -> 14.526` chip 8, 1.030x) and is bit-exact (28/28 design
digests identical). Smoke verified on `34f8c5ea49` across `128 b8`, `256 b4`, `512 b1` normal (`wpair2` active) and
`336 b4 --fast` (`T1SPLIT=0` fallback). Blackhole and RFD4 training are unchanged.
The triangle multiplication's input kernel writes its gate in block-fp8 for the output kernel to read
(`trimul_t1g8`), and the output kernel's projection runs at HiFi2 (`trimul_tail_hifi2`), both RFD4's set only.
Default on for RFD4 on Wormhole (normal and `--fast`, `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS`, `WH_T2_LEVERS`):
`t2_ln_nogb`, `t2_retile_batch`, `t2_sbw4`, `t2_sig_lut2`, and `t2_wh_h3_m4` run on Wormhole `trimul_t2pk` (`58 -> 61 -> 63 -> 64 -> 65`
levers including `trimul_bres_wh_dram` and `trimul_t1_or`; `t2_lofi` stays
opt-in only because it loses to `HiFi4` once `t2_ln_nogb` is on: `4.8395` vs `4.8266 ms`, `rel_rms_fp64 0.017206`
vs `0.011961`). `t2_wh_h3_m4` (default on Wormhole T2PK since `rfn-wh-t2-post-lut2-promote`, D-rfn-369; disable with
`TT_BIO_LEVERS=-t2_wh_h3_m4`; stays in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`, off `BH_*`, `NORMAL_LEVERS`, and
`FAST_LEVERS`) enables `Mb=4` with `rt_alias`, `drop_var`, `mr_alias`, `xc_p_alias` (`1,159,168 B` L1 CB, `+26,942 B`
under WH `cap85 1,186,110 B`), `HiFi3` on the `p` GEMM (never `HiFi2`), and `gpace=4, wpace=4`, strictly scoped to
Wormhole, `retile is not None`, and `bfloat8_b` residual `z`. On `.103` chip 19 (`AICLK 1000 MHz` median), 3-pair
alternating ABBA at `336 b4` cut `design_s/d` from `11.4757` to `11.1532 s/d` (`-0.3225 s/d`, `1.0289x`; wall
`11.7348 -> 11.3870 s/d`, `-0.3477 s/d`, `1.0305x`), with `n=32`/arm binder grade PASS (`5/5` whole and chain `B`,
paired Kabsch CA RMSD median `1.312` / `1.541 A` vs `19.676` / `18.576 A` seed floor, `204/204` CIFs finite).
Stacked promotion verification on `.103` chip 21 (node 13, `AICLK 1000 MHz` median every run): `336 b4` default ON
`11.0847 s/d` (wall `11.3445 s/d`, `HiFi3 x5040`, `0f408cfd298b2399`) vs `TT_BIO_LEVERS=-t2_wh_h3_m4` OFF
`11.3925 s/d` (wall `11.6720 s/d`, `HiFi3 x0`, `c928eb92bfad59cd`, saving `-0.3078 s/d`, `1.0278x`); smokes `128 b8`
(`1.9479 s/d`, `7e3e7ba3577c5871`), `256 b4` (`7.1742 s/d`, `a0d92b4af4683937`), `336 b1` (`16.1550 s/d`,
`f5adb8780435dbdf`), `512 b1` (`30.6210 s/d`, `cff60996f8d91e85`), and `352 b4` normal (`10.9388 s/d`) vs `--fast`
(`10.9437 s/d`) bit-identical (`57b234f6e6d2f668`); `66/66` generated CIFs finite (`147,376` atoms, `0` bad). `t2_sig_lut2` (Wormhole T2PK default; off `BH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`) switches T2PK's gate sigmoid on
Wormhole to the 6-entry `SFPLUTFP32` TABLE1 LUT2 (`SIGPOLY=3`, keeping `trimul_sig_lut2` BH-only so other models do
not shift; scoped to `bfloat8_b` residual `z` via `_t2_wh_z8_lever()` because `bf16 z` regressed `+0.9409 ms`,
`6.0834 -> 7.0243 ms`, and to `retile is not None` because non-`t2pk` `512 b1` regressed `+1.2795 s/d`,
`31.9725 -> 33.2520 s/d`; `sigmoid_lut2.hpp` selects `ADDR_MOD_3` with `set_addr_mod_base()` on Wormhole to avoid
the 2-bit `sfpu_addr_mode` overflow into `instr_mod0`). All four stay in `TRAIN_DROPS` and off `NORMAL_LEVERS`, `FAST_LEVERS`, and `BH_*`, so Blackhole
and R4T training are unchanged. On Wormhole, `_t2_wh_z8_lever()` in `tt_bio/trimul_tail.py` scopes them on
RFD4's `(kt, nt) == (8, 12)` path to `bfloat8_b` residual `z` because `bf16 z` regressed `+0.5688 ms` under
`t2_ln_nogb` (screen v2, `5.9099 -> 6.4787 ms`) and `+0.3321 ms` under `t2_retile_batch` + `t2_sbw4`
(`bf16_guard_check` at `1000 MHz`, `6.0577 -> 6.3898 ms`). `t2_ln_nogb` folds zero-bias `norm_out.weight` into
`p_out.weight` in float64 on the host (`trimul_tail.t2_host_weights`), drops `cb_gamma`/`cb_beta` (`32,768 B/core`)
and Phase 4 `* gamma + beta`, and shrinks `c_17` when `T2STATS=0`. `t2_retile_batch` batches `retile_unit()` CB
wait/reserve/push/pop per 32-tile `ct` with 4-tile DST tilize acquires while keeping the packer SiLU init for
`trimul_t2_psig`. `t2_sbw4` enables `SBW=4` for `(kt, nt) == (8, 12)` (and `(8, 8)` via opt-in `t2_sbw4` for
ESMFold2) instead of falling back to `SBW=1` when `ln_fused != 0`. Stacked on top of `pair_block_lofi_h2` on
`.108` chip 5 (`336 b4`, `AICLK 1000 MHz` median every leg, min `964-985 MHz`, `n=39` samples/leg), 3-pair
alternating ABBA drops `design_s` from `50.6613` to `48.7927 s/batch` (`12.6653 -> 12.1982 s/design`,
`-0.4672 s/design`, `1.0383x`; wall `12.8887 -> 12.3939 s/design`, `1.0399x`; base digest `74101ea07e284629`
matches `rfn-wh-pair-ws` chip 20 bit-for-bit, cand digest `c9b83ba6ed1df859` across all 3 pairs). Multi-shape
smokes fire with `bf16_z_calls=0` and `no_gb_calls == fused_served` at `128 b8` (`2.0485 s/design`), `256 b4`
(`7.5987 s/design`), `512 b1` (`31.7570 s/design`), and `352 b4` normal/`--fast` (`12.1045 / 12.0990 s/design`,
bit-exact digest `aaa74a03678c154d`); `204/204` generated CIFs are finite (`510,339` atoms). Official `n=32`
binder grade passes for whole complex (Rg KS `d=0.125`, `p=0.9669`, `21.1204` vs `21.3357 A`, delta `-0.2154 A`
inside `0.6172 A` seed floor, paired CA RMSD median `1.919 A` vs `19.429 A` floor, `32/32` under) and binder
chain B (Rg KS `d=0.09375`, `p=0.9994`, `17.1612` vs `17.2765 A`, delta `-0.1153 A`, paired CA RMSD median
`2.201 A` vs `17.629 A` floor, `32/32` under; `32/32` unique/arm, zero clash or bond outliers, zero non-finite
coords; grade-arm `12.6550 -> 12.2143 s/design`, `1.0361x`).

Blackhole `trimul_t2pk` promotion (`BH_T2_LEVERS`: `t2_ln_nogb`, `t2_pk_mb4`, `t2_rt_alias`, `t2_pk_in1`; promoted into `BH_NORMAL_LEVERS` and `BH_FAST_LEVERS`, `56 -> 60`; all stay in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`, and off `NORMAL_LEVERS`, `FAST_LEVERS`, and `WH_*` except `t2_ln_nogb` which is also in `WH_T2_LEVERS`; `t2_retile_batch`, `t2_sbw4`, and `t2_lofi` stay off BH defaults). `t2_pk_mb4` enables `Mb=4` candidate selection when the default block has `Mb < 4`. `t2_rt_alias` aliases T2PK's retile scratch CB (`c_28`, 64 bf16 tiles) onto `c_16` and drops unused `c_13` (`cb_var`) when `ln_batch && (ln_fused & 1) && !stats && !fold && !gate && moved is None`, bringing `512 b4` `Mb=4, pk_in=1, ln_batch=True` down to `1,271,808 B` inside the `0.91` BH L1 gate (`1,330,201 B`; `Mb=4, pk_in=2` also fits at `1,306,624 B`). `t2_pk_in1` forces `pk_in=1`. `trimul_tail._t2_bh_retile_ok` gates all four levers on Blackhole to `retile > 8` (`S > 256`, i.e., `352 b4` and `512 b4`; explicit bench knobs bypass the gate, Wormhole unaffected). In clean `qb2:0` (`p300c-dev`) alternating ABBA (`AICLK 1231..1275 MHz` median), `ln_batch=False` on `256 b32` (`+0.27%` raw, `-0.22% @1350`, `98.794 -> 98.525 s`) and `128 b128` (`+1.02%` raw, `-0.45% @1350`, `107.849 -> 106.744 s`) failed the `>= 1.0%` promotion bar, so `retile <= 8` stays bit-exact on the prior `OLD_56` path (`m2_pk2, ln_batch=True, ln_fused=3`), while `512 b4` (`m4_pk1_lnb1_alias`) drops `design_s` from `48.900` to `48.001 s` raw (`+1.84%`), `@1350` from `45.150` to `44.552 s` (`+1.32%`; digests `dd62fed92c0e` / `cf2e8d0d3803`; `v4` on `qb2:2` gave `+2.37%` raw / `+2.56% @1350`), and `352 b4` drops from `23.863 s` (`0588c71ed565`) to `23.721 s` normal (`+0.60%`) / `23.420 s` `--fast` (`+1.86%`, both `7e7008613334` at `1275 MHz`). `trimul_tail.py` also restores the pre-`95bda69c9c` default circular-buffer ordering (`c_8, c_9, c_13` in place) when `not no_gb`, `not drop_var`, and `not rt_alias`, fixing a deterministic `128 b1/b16` collapse observed in `v4` on `qb2:2` when `no_gb=False` (restoring `grade128_base_1000` digest `5fb23f439b96` bit-exact with `BH-PAIR-WS`). On `qb2:2` (`p300c-dev`), standalone `512 b4` `t2pk` drops from `5.2688` to `4.9689 ms` (`-5.69%`, `m4_pk1_lnb1_alias`, `rel_rms_fp64 0.012129` vs `0.012767`; `m4_pk2_lnb1_alias` `4.9602 ms`, `-5.86%`; note `t2_retile_batch` regresses on `512 b4` `m4_pk1_lnb1_rt_alias` to `5.2195 ms`). Official `grade128` `n=64`/arm binder grade (`out_c0` `qb2:0`, `AICLK 1293-1331 MHz`, matching `v5` digests bit-exact; note `128 b16` declines `t2pk` on balance `< 0.85` and runs plain T2) passes for whole complex (Rg KS `d=0.09375`, `p=0.9409`, `13.8135` vs `13.8166 A`, delta `-0.0031 A` inside `0.6172 A` seed floor, paired CA RMSD median `0.019 A` vs `1.695 A` floor, `64/64` under) and chain B (Rg KS `d=0.09375`, `p=0.9440`, `6.0682` vs `6.0675 A`, delta `+0.0006 A`, paired CA RMSD median `0.026 A` vs `0.339 A` floor, `64/64` under; `0` outliers/clash/non-finite, `64/64` unique/arm; `1,615/1,615` generated CIFs finite in `out_c0`, `2,079,689` atoms).

Blackhole `trimul_t2pk` v2 promotion (`BH_T2_V2_LEVERS`: `t2_pk_all`, `t2_pk_in2`, `t2_z8_fpu`; promoted into `BH_NORMAL_LEVERS` and `BH_FAST_LEVERS`, `66 -> 69`, since `rfn-bh-t2-v2-promote`, D-rfn-365; all stay in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`, off `WH_*` `66/66`, `NORMAL_LEVERS`, and `FAST_LEVERS`; disable with `TT_BIO_LEVERS=-t2_pk_all,-t2_pk_in2,-t2_z8_fpu`). `t2_pk_all` removes the `retile > 8` guard in `_t2_bh_retile_ok` so `BH_T2_LEVERS` also run on `256 b32` and `128 b128`. `t2_pk_in2` forces `pk_in=2` (overrides `t2_pk_in1` for `512 b4` `Mb=4, pk_in=2`, `1,306,624 B`) and `t2_z8_fpu` disables `T2_Z8_FP32` on Blackhole (`z8_fp32=False`, FPU residual add instead of SFPU fp32); `_t2_bh_v2_hi_ok(retile)` shape-gates both to `retile > 8` (`352 b4`, `512 b4`) on Blackhole and off Wormhole. Pre-promotion on `qb2:0` (`p300c-dev`, `AICLK 1218..1287 MHz`, alternating ABBA `design_s`): `256 b32` (`t2_pk_all`, `n=3v3`) `97.0033 -> 94.6817 s` raw (`+2.39%`), `91.4427 -> 88.9525 s @1350` (`+2.72%`); `512 b4` (`t2_pk_in2 + t2_z8_fpu`, `n=3v2`) `46.7013 -> 46.0490 s` raw (`+1.40%`), `42.7923 -> 41.6657 s @1350` (`+2.63%`); `128 b128` (`t2_pk_all`, `n=2v2`) `104.7140 -> 103.5485 s` raw (`+1.11%`), `99.5954 -> 96.5548 s @1350` (`+3.05%`); `1,727/1,727` CIFs finite; official `grade128` `n=64`/arm binder grade PASS (`whole` Rg `13.789323` vs `13.785153 A`, `p=0.945053`; `chainB` Rg `6.074504` vs `6.073640 A`, `p=0.989501`). Default-mode verification on `qb2:2` (`p300c-dev`, `TT_BIO_LEVERS` unset): `128 b128` `104.085 s` (`@1350=93.445 s`, `AICLK 1212 MHz`), `256 b32` `97.497 s` (`@1350=87.097 s`, `AICLK 1206 MHz`), `352 b4` normal (`22.972 s @1225`) vs `--fast` (`22.935 s @1350`) bit-identical (`748a62d13720`), `512 b4` default ON (`46.966 s @1175`, `@1350=40.878 s`) vs `-t2_pk_in2,-t2_z8_fpu` OFF (`48.153 s @1187`, `@1350=42.339 s`, `+3.45% @1350`). All 8 dirs (`624` CIFs) finite with zero bond outliers; re-run `grade128` `n=64`/arm binder grade PASS `5/5` whole (`Rg 13.797574` vs `13.804885 A`, `p=0.303485`, `64/64` unique/arm) and chain `B` (`Rg 6.095432` vs `6.091916 A`, `p=0.9901`).

`trimul_t1_v3` (`BH_T1_V3_LEVERS`, promoted into `BH_NORMAL_LEVERS` and `BH_FAST_LEVERS`, `69 -> 70`, since `rfn-bh-t1-v3-promote`, D-rfn-388; stays in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`, off `WH_NORMAL_LEVERS` / `WH_FAST_LEVERS` `66/66`, `NORMAL_LEVERS`, and `FAST_LEVERS`; disable with `TT_BIO_LEVERS=-trimul_t1_v3`). Enables `r4q2c2` (`ln_rfid=4, ln_qfid=2, ln_cfid=2`) plus `or_wr_mode=2, or_zo_op=1` on top of `trimul_t1_lut2z_c4`. Pre-promotion on `qb2:2` (`p300c-dev`, `wk/rfn-bh-t1-v3@93b5be6b55`): `512 b4` `+1.93%` raw / `+1.66% @1350` (`n=6/6`, `1168/1175 MHz` med), `256 b32` `+1.83%` raw / `+1.18% @1350` (`n=3/3`, `1206/1212 MHz`), `128 b128` `+0.99%` raw / `+0.83% @1350` (`n=3/3`, `1231/1231 MHz`), and official `quality.py grade --feature binder` `n=64`/arm PASS 5/5 whole (`Rg d=0.171875, p=0.307285, delta=+0.005995 A`) and chain B (`Rg d=0.09375, p=0.942903, delta=+0.004213 A`, `64/64` unique/arm, `0` bond/clash/non-finite). Clean default-mode confirm on `qb2:0` (`p300c-dev`, `TT_BIO_LEVERS` unset vs `-trimul_t1_v3`, `AICLK 1218..1268 MHz`): `512 b4` (`n=3/3`, `1218/1225 MHz` med) `46.314 -> 45.554 s` raw (`+1.64%`), `41.935 -> 41.325 s @1350` (`+1.45%`, digests `37b84e9ee049` / `ef44736ffd59`, exact match to `seed=1010` pre-promotion runs); `128 b128` (`99.581 s @1268`, `2e01a8c10943`), `256 b32` (`93.861 s @1262`, `daed23b9b29f`), and `352 b4` normal (`21.990 s @1250`) vs `--fast` (`21.935 s @1268`, both `e7e83767f218`) pass with `394/394` generated CIFs finite.

Blackhole `trimul_t2pk` v3 opt-in lever (`t2_bh_v3`; in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS` only; off `BH_*`, `WH_*`, `NORMAL_LEVERS`, and `FAST_LEVERS`; requires `not is_wormhole()`, `retile is not None`, and `bfloat8_b` residual `z`). Bundles `rt_alias`, `drop_var`, `mr_alias`, `xc_p_alias`, `pk_in=(4, 2, 1)`, and `xpace=4` (`gpace=0, wpace=0`; CB bytes `1,228,800 B` inside the `1,330,201 B` `0.91` BH L1 gate), bit-exact. Also fixes dead `T2_PK_PREFETCH` placement inside `T2_RETILE` in `tt_bio/kernels/trimul_tail_res/reader_ln.cpp` (`static_assert(PK_PREFETCH % PK_PIPE == 0)` and prefetch moved into the `T2_RETILE` loop). Paired with existing opt-in `t2_retile_batch`, 3-pair alternating whole-design ABBA on `qb2:0` (`p300c-dev`, `BH 69`, `AICLK 1225..1293 MHz`, `min >= 1212 MHz`, `0` nonfinite / `0` zero-atom across `2,069` CIFs / `2,801,367` atoms): `512 b4` (`dcec9ed41588`, bit-exact) `45.6790 -> 45.0490 s` raw (`+1.38%`), `41.9910 -> 41.0781 s @1350` (`+2.17%`, pairs `[+1.64, +2.77, +2.11]%`, `clk 1241 -> 1231 MHz`, `pwr 135.3 -> 139.0 W`); `256 b32` (`d49d569fe14e`, bit-exact) `93.5793 -> 93.3077 s` raw (`+0.29%`), `88.6578 -> 87.3634 s @1350` (`+1.46%`, pairs `[+1.25, +1.66, +1.47]%`, `clk 1279 -> 1264 MHz`, `pwr 119.0 -> 122.3 W`); `128 b128` (`0d58fba8b3fd`, bit-exact) `99.0933 -> 98.4590 s` raw (`+0.64%`), `94.7632 -> 93.5729 s @1350` (`+1.26%`, pairs `[+1.00, +1.57, +1.18]%`, `clk 1291 -> 1283 MHz`, `pwr 123.3 -> 124.0 W`). Because `tri_t2pk` (`~26.5%` share) is DRAM-bound while the remaining `~73.5%` mixes compute and DRAM, naive linear `@1350` scaling overstates fixed-clock gain when `B` clocks `-8..-15 MHz` lower at higher power, while raw understates it; a `26.5%` DRAM-fixed sensitivity puts true fixed-clock gains around `+1.96%` (`512 b4`), `+1.16%` (`256 b32`), and `+1.09%` (`128 b128`). Adding non-bit-exact `t2_lofi` on top of `t2_bh_v3 + t2_retile_batch` regressed `@1350` (`512 b4`: `n=1v1`, `41.9361 -> 41.6834 s`, `+0.60%` vs base, `-1.47%` vs `cand_be`, `pwr 142 -> 108 W`, `clk 1243 -> 1262 MHz`, raw `+2.10%` vs base; `256 b32`: `n=1`, `88.1596 s @1350`, `+0.56%` vs base, `-0.91%` vs `cand_be`, `pwr 110 W`, `clk 1293 MHz`), so `t2_lofi` was not promoted to `grade128 n=64`.

`trimul_t1_or` (default on Blackhole in `BH_NORMAL_LEVERS` and `BH_FAST_LEVERS` since
`rfn-bh-t1-or-promote`, D-rfn-341, and on Wormhole in `WH_NORMAL_LEVERS` and `WH_FAST_LEVERS` since
`rfn-wh-t1-or-v2-promote`, D-rfn-357, `WH 63 -> 64` stacked on `t2_sig_lut2`; also in `LEVERS`,
`UNGRADED_LEVERS`, and `TRAIN_DROPS`; stays off in `NORMAL_LEVERS` and `FAST_LEVERS`). Fuses `outer_residual` (`z + pi * pj`) into `tri_out`'s T1 prologue
(`tt_bio/kernels/trimul_in_t1/{reader,compute,writer}.cpp` under `#if T1OR`, `tt_bio/trimul_tail.py`
`fused_in_ln_or`, `tt_bio/rfd4/trunk.py` `PairUpdate.run`), dropping the standalone `z` DRAM round-trip and
`stats` handoff on unmasked `bfloat8_b`/`bfloat16` pair streams with `pair_write_res` + `pair_tail`.
`_t1_or_select_cfg` auto-selects `rb=2, pj_dbl=0, xc_bfp8=0` on Blackhole (`1,205,760 B` inside the `0.85`
L1 gate of `1,242,496 B`). On `qb2` card 0 (`p300c-dev`, Stage 4, merged `origin/main@4708b1f426`),
alternating single-chip ABBA improves `design_s` across all three G2 shapes at `1225-1268 MHz` median
AICLK with identical digests across repeated legs per arm: `512 b4` `48.959 -> 47.933 s` raw (`+2.10%`),
`44.969 -> 43.706 s @1350` (`+2.81%`, `1.0289x`); `256 b32` `98.066 -> 94.986 s` raw (`+3.14%`),
`91.453 -> 88.582 s @1350` (`+3.14%`, `1.0324x`); `128 b128` `106.511 -> 103.610 s` raw (`+2.72%`),
`98.621 -> 95.935 s @1350` (`+2.72%`, `1.0280x`). Official `grade128` `n=64`/arm binder grade passes for
whole complex (Rg KS `d=0.1875`, `p=0.2134`, `13.8124` vs `13.8166 A`, delta `-0.0042 A` inside `0.6172 A`
seed floor, bond/clash `p=1.0`, paired Kabsch CA RMSD median `1.011 A` vs `15.057 A` seed floor, `64/64`
under) and chain B (Rg KS `d=0.1875`, `p=0.2091`, `6.0840` vs `6.0675 A`, delta `+0.0165 A`, bond/clash
`p=1.0`, paired CA RMSD median `0.561 A` vs `4.558 A` seed floor, `64/64` under; `63/64` base vs `64/64`
cand unique; `1,588/1,588` generated CIFs finite across Stage 4, `2,002,293` atoms, zero non-finite).
On Wormhole, `T1_OR_WH_V2=True` (default in `WH_NORMAL_LEVERS` and `WH_FAST_LEVERS` since
`rfn-wh-t1-or-v2-promote`, D-rfn-357; disable with `TT_BIO_LEVERS=-trimul_t1_or`) auto-selects
`rb=1, pj_dbl=1, xc_bfp8=1, ln_mb=1, wr_mode=2,
zo_op=1, drop_eps=1, fast_copy=1, ovlp=1, pre_defer=0` (`1,168,128 B` inside WH's `1,186,110 B` L1 cap,
overlapping `pj` row L1 copies with `z` NoC reads via `T1OR_OVLP`). On `.103` (`AICLK 1000 MHz` median
every leg), alternating single-chip ABBA at `336 b4` (chip 25) cuts `design_s/d` from `12.0239` to
`11.7613 s/d` (`-0.2626 s/d`, `1.0223x`, digests `0c204de4f173a8ad`/`6b0d2f2de3205238`, wall
`12.2375 -> 11.9786 s/d`, `-0.2589 s/d`, `1.0216x`), and Stage 4 auto-profile `n=32`/arm binder grade
(chip 14, `12.0228 -> 11.7781 s/d`, `-0.2447 s/d`, wall `12.2853 -> 12.0019 s/d`) passes whole complex
(Rg KS `d=0.1875`, `p=0.6347`, `21.1162` vs `21.0412 A`, delta `+0.0750 A` inside `0.6172 A` seed floor,
paired CA RMSD median `2.373 A` vs `27.992 A` floor, `32/32` under) and chain B (Rg KS `d=0.09375`,
`p=0.9992`, `17.1600` vs `17.0147 A`, delta `+0.1454 A`, paired CA RMSD median `2.550 A` vs `22.524 A`
floor, `32/32` under; `32/32` unique/arm; `152/152` CIFs finite, `375,671` atoms, zero non-finite).
Multi-shape smokes (`+trimul_t1_or`, `AICLK 1000 MHz`): `128 b8` `2.0649 s/d`, `256 b4` `7.4765 s/d`,
`336 b1` `16.1660 s/d`, `512 b1` `31.3750 s/d`, `352 b4` normal `11.6218` vs `--fast` `11.6268 s/d`
bit-identical (`4e19a05cb135b1f1`). Stacked default-mode verification on `.103` chip 23 (node 15,
`WH 64` with `t2_sig_lut2`, `AICLK 1000 MHz` median every run): `336 b4` default ON `11.5060 s/d`
(wall `11.8100 s/d`, `or_counts=0`, `t1_or_stats=[3780, 0]`, `sigpoly={2: 2520, 3: 5040}`,
`c928eb92bfad59cd`) vs `TT_BIO_LEVERS=-trimul_t1_or` OFF `11.8055 s/d` (wall `12.1555 s/d`,
`or_counts=3780`, `t1_or_stats=[0, 0]`, `4e6f3aad35e6af8e`, saving `-0.2995 s/d`); `512 b1` stays
`sigpoly=2` (`5040/5040`, `31.057 s/d`, `3dda865e615ec1be`); `128 b8` (`2.0242 s/d`,
`d9bd11701777ceec`), `256 b4` (`7.3557 s/d`, `fa2e43d6ff69ec1a`), and `336 b1` (`16.134 s/d`,
`f5adb8780435dbdf`) pass; `352 b4` normal (`11.3360 s/d`) vs `--fast` (`11.3270 s/d`) are bit-identical
(`20d880740fec8928`); `66/66` generated CIFs are finite (`147,164` atoms, zero bad).
`t1_lut2z_ns` (default on Wormhole in `WH_NORMAL_LEVERS` and `WH_FAST_LEVERS` since
`rfn-wh-t1-lut2z-triin-promote`, D-rfn-369, `WH 64 -> 65`; stays in `UNGRADED_LEVERS` and `TRAIN_DROPS`,
off `BH_NORMAL_LEVERS`, `BH_FAST_LEVERS`, `NORMAL_LEVERS`, and `FAST_LEVERS`; disable with
`TT_BIO_LEVERS=-t1_lut2z_ns`) enables the software-pipelined `_gate_lut2z_rows_` kernel with `sp_sig=4`,
`opt_nostall=True`, and `opt_fgd=3` on Wormhole `tri_in` (`not use_or`, `bfp8`, `wpair + pair4` within the
`0.85` L1 gate). Pre-promotion `336 b4` 3-pair alternating ABBA on `.103` chip 2 (`AICLK 1000 MHz`):
`design_s -0.1177 s/d` (`1.0103x`, wall `-0.1365 s/d`), official `n=32`/arm binder grade PASS whole
(`Rg d=0.125 p=0.9669`) and chain B (`Rg d=0.1563 p=0.8375`), `226/226` CIFs finite. Default-mode
verification on `.103` chip 2 (node 18, `AICLK 1000 MHz` median every run): `336 b4` default ON
`11.3880 s/d` (wall `11.6698 s/d`, `51f6be34e830e1e6`) vs `TT_BIO_LEVERS=-t1_lut2z_ns` OFF
`11.4938 s/d` (wall `11.7302 s/d`, `c928eb92bfad59cd`, saving `-0.1058 s/d`); `512 b1` `t1_or=True`
stays `sp_sig=2 fgd=2 nostall=False` and `tri_in` engages `sp_sig=4 fgd=3 nostall=True` (`31.078 s/d`);
`128 b8` (`2.0081 s/d`), `256 b4` (`7.3593 s/d`), and `336 b1` (`16.023 s/d`) pass; `352 b4` normal
(`11.2133 s/d`) vs `--fast` (`11.2105 s/d`) are bit-identical (`af8fbeb330eb2a2a`); `66/66` generated
CIFs are finite (`147,041` atoms, zero bad).

`trimul_t1_lut2z_c4` (opt-in Blackhole-only RFD4 lever in `LEVERS`, `UNGRADED_LEVERS`, and `TRAIN_DROPS`,
off all default lever sets): enables zero-leakage LUT2 sigmoid (`sigpoly=4`), stall-free packer sigmoid
(`T1_PSIG_NOSTALL=1`), write flush (`T1WFL=1`), and per-slot `wpair` trid (`T1_WPAIR_TRID=1`) on both T1
legs; on non-OR `tri_in` it also sets `pair4=0` (keeping `T1_GATH_WR=2`), `T1ZPRE=3`, `T1_FGD=4`,
`T1_GOUT_FL=4`, and `T1_Q_ORDER=2`, while on `T1OR` `tri_out` it keeps `pair4=1` and `T1ZPRE=2`. Leaves
`trimul_t1_lut2z` untouched. Stage 2b standalone screen on `qb2:1`: `tri_in` `lut2z_ns_c4`
`+0.9862 / +1.8439 / +1.7318 ms @1350` (`leg=+2.92% / +2.76% / +2.48%`) and `tri_out`
`or_lut2z_ns_wfl1_trid1` `+0.2300 / +0.7601 / +0.6351 ms @1350` (`leg=+0.68% / +1.14% / +0.91%`).
Stage 3 on `qb2:1` (`b995c6fd9d` on top of `BH_NORMAL_LEVERS`): `grade128` (`128 b16 l16`, `n=64`/arm,
clean `AICLK 1293-1312 MHz`) PASS binder grade on `whole` (`Rg d=0.09375, p=0.943153`) and `chainB`
(`Rg d=0.078125, p=0.9909`), bond/clash `d=0.0, p=1.0`, `8 x 33/33` CIFs finite, timing `15.351 -> 14.975 s
@1350` (`+2.45%`, `4/4` pairs positive). Whole-design ABBA ran under `< 1200 MHz` shared-box load
(`rfn-bh-t2-v2-promote` concurrent): `512 b4` (`1168-1193 MHz`, `n=6/6`) `42.300 -> 41.876 s @1350`
(`+1.00%`, `3/3` pairs positive, raw `+0.94%`), `256 b32` (`1131-1200 MHz`, `n=4/5`) `89.679 -> 88.839 s
@1350` (`+0.94%`, `3/3` pairs positive, raw `+0.88%`), `128 b128` incomplete (`n=1/4`, `b2 s=1011` throttled
to `1025 MHz`). CIF checks: `all_ok=true`, zero non-finite (`parity_512`: `13/13`, `rg_delta_A=-0.3672`;
`parity_256`: `97/97`, `rg_delta_A=-0.0903`, `0` outliers vs `1` on base; `parity_128`: `385/385`,
`rg_delta_A=+0.0074`). Kept opt-in pending a clean `>= 1200 MHz` re-time and diagnosis of the Stage 2b
vs full-trunk `tri_in` delta.

The
512-token trunk goes from 23.84 to 23.17 s a design (1.029x, 1350 MHz, paired), 384 1.024x and 256 1.032x; the
designed chain moves 2.45 A median against a 37.7 A seed-to-seed spread and the binder grade passes.
The pair stream is stored in block-fp8 between sublayers (`pair_bfp8z`, RFD4's set only): every kernel that writes it
rounds its fp32 sum to nearest into 16-value blocks sharing one exponent, so each read or write of the stream moves
1088 bytes a tile instead of 2048. The 512-token trunk goes from 23.30 to 22.09 s a design (1.055x, 1318 MHz, paired),
384 1.047x and 256 1.073x. This one trades precision for bytes: the pair stream's error against a float64 reference
goes from 0.029 to 0.053 (relative RMS), and the designed chain moves 8.9 A median against a 37.5 A seed-to-seed
spread with the binder grade passing. It applies when the design length is a multiple of 32; a padded length keeps
the bf16 stream.
The triangle multiplication's input kernel forms its gated projections in one matmul block and multiplies by the
gate's sigmoid before rounding (`trimul_t1_fgate`, RFD4's set only). The 512-token trunk goes from 22.15 to 21.71 s a
design (1.021x, 1350 MHz, paired), 384 1.022x and 256 1.036x; the pair stream's error against float64 is unchanged,
and the designed chain moves 2.50 A median against a 39.1 A seed-to-seed spread with the binder grade passing.
When several designs run as one batch, the triangle multiplication writes its contraction in block-fp8, the move
back to channel-last order reads it so and writes block-fp8 too, and the output kernel reads that (`pair_x8`,
`pair_x8t`, RFD4's set only). The 224-token trunk at batch 10 goes from 3.98 to 3.72 s a design (1.069x, paired,
1293 MHz median), 192 1.064x and 256 1.076x; 384 and 512 run unbatched and do not change. The pair stream's error
against float64 goes from 0.0536 to 0.0541, and the designed chain moves 2.46 A median against a 20.9 A seed-to-seed
spread with the binder grade passing.
A padded design (a length that is not a multiple of 32) masks only where tokens mix: the attention over keys and the
triangle multiplication's two projections (`mask_at_mix`, RFD4's set only). Every other trunk op works per token or
per token pair, so a pad cannot reach a real token through it, and the pads are zeroed once when the trunk returns.
The padded call then runs the same fused kernels as an unpadded one. 620 real tokens in the 640 bucket go from 382 to
202 ms a design per trunk pass (1.89x) and a whole design from 71.8 to 39.5 s (1.82x, 1250-1331 MHz); an unpadded
length does not change. The pair stream's error against float64 goes from 0.0175 to 0.0195, and over 31 designs at
620 tokens the designed chain moves 3.93 A median against a 25.7 A seed-to-seed spread with the binder grade passing.
`TT_BIO_LEVERS=trimul_t1` restores fp32 numerics. The pair-transition matmul keys are reached
only through RFD4's set, so no other model's linear changes kernel.

Boltz-2's `--fast` is the shared fast set run on the normal path. The older block-fp8 fast path is off
for Boltz-2 because it was slower than normal mode (159.7 s against 135.5 s on the 730-token fold). The
fast set folds the same input in 123.4 s, and 168.3 s instead of 181.6 s at 1024 tokens (Wormhole,
1000 MHz). Graded against normal mode on the same 11 complexes and 4 seeds: CA-lDDT +0.0018, pLDDT
-0.0002, DockQ -0.004 with its interval reaching zero, docking success 24 of 44 in both modes, and a
median same-seed top-pose deviation of 1.29 A against 1.70 A between two seeds of normal mode.

**RoseTTAFold3 and BoltzGen** take a lever set per mode too, pinned by name in each model so a lever added to the
shared sets later does not reach them ungraded. RoseTTAFold3 runs the trunk kernels OpenFold3 graded (same
Pairformer) in both modes on both archs, with one difference per arch in how the triangle multiplication moves its
channels (`tt_bio/rf3/model.py`). On Wormhole, over 66 paired folds of 11 complexes, normal mode moves the top pose
0.23 A median (a different seed moves it 3.0 A), CA-lDDT and docking success are unchanged, and a 512-aa fold on a
Galaxy chip at 1000 MHz drops from 55.2 to 38.1 s. On Blackhole, over 32 paired folds of 8 complexes, the top pose
moves 0.21 A median (2.5 A between seeds), CA-lDDT and docking success are unchanged, and a 512-aa fold on a p150a
at 1350 MHz drops from 27.5 to 22.2 s. `--fast` adds the shared fast set's precision levers without the three
triangle-multiplication ones. Against that set alone, the trunk kernels move the Wormhole top pose 0.23 A median
over 44 paired folds (2.8 A between seeds) and take a 512-aa fold from 48.1 to 36.1 s; on Blackhole 0.25 A over 32
paired folds (2.6 A between seeds), CA-lDDT and docking unchanged. BoltzGen's normal
mode runs the shared normal set and its `--fast` set is the shared fast set without `dit_sdpa_pm`, plus
`adaln_mod` and `dit_cond_hifi2`. Design outputs at a fixed seed decorrelate under any numeric change, so BoltzGen
is graded on design confidence and filters, 8 designs per seed against the exact normal path: normal over 64
designs (8 seeds) keeps every confidence change inside its 95 % interval with 64 of 64 passing the filters,
`--fast` the same over 56 designs. On a Wormhole chip at 1000 MHz the normal set takes a 512-aa design from
61.2 to 58.0 s. Their older block-fp8 fast path was slower than normal mode at 512 aa
(Blackhole p150a, 1350 MHz: RoseTTAFold3 54.4 s against 45.2 s, BoltzGen 44.5 against 38.4 s per
design), because the fused triangle-attention and channel-move kernels refuse block-fp8 operands and
the fold fell back to the stock ops.

**ESMFold2 and ESMFold2-Fast** with `--fast` keep only the ESMC-6B language model's weights in block-fp8,
which halves its resident memory (12.8 to 6.4 GB) and is what lets it stay loaded on a 12 GB Wormhole
chip. The fold runs under the normal lever set (`tenstorrent.NORMAL_LEVERS`) plus `trimul_b8in`, which writes the
triangle multiplication's in-projection in block-fp8. That addition was graded against `none` on the fast bar on
Blackhole (11 complexes x 4 seeds): ESMFold2 CA-lDDT +0.0021 [-0.0006, +0.0061], median same-seed
top-pose deviation 0.44 A where a different seed moves it 1.12 A, docking success 30/41 in both arms; ESMFold2-Fast
CA-lDDT +0.0012 [-0.0026, +0.0059], 0.92 A against 1.40 A, 24/44 in both. It takes about 1 s off ESMFold2's 512 aa
`--fast` fold (p300c, 1350 MHz: 27.8 against 28.8 s). Normal mode ships that set without
`trunk_hifi3`, so the trunk matmuls stay HiFi4: against `none` on ESMFold2-Fast (44 paired folds) it moves CA-lDDT
by -0.0006 [-0.0022, +0.0006] and TM-score by +0.0007, docking success 24/44 on both, median same-seed top-pose
deviation 0.93 A where a different seed moves it 1.40 A, and the 11 folds take 9 % less time. The full set fails
the normal bar on ESMFold2-Fast (TM-score -0.005, 95 % CI excludes zero), while against the fast bar it passes (11 complexes x 4 seeds, 44 paired folds against `none`: CA-lDDT +0.0009
[-0.0019, +0.0044], pLDDT +0.0007, docking success 25/44 against 24/44, median same-seed top-pose deviation
0.61 A where a different seed moves it 1.40 A). On a p300c chip at 1350 MHz it takes 2.6 s off ESMFold2's
512 aa fold and 1.1 s off ESMFold2-Fast's. The older path also ran the
trunk in block-fp8, where the triangle multiplications lost their fused in-projection: at 512 aa on a
Blackhole p150a (1350 MHz) ESMFold2-Fast took 30.2 s with `--fast` against 25.7 s without. It now takes
24.5 s, and on a p300c chip `--fast` and normal mode fold within 0.7 s of each other.
On Wormhole both models keep the older `--fast` path and fold under the normal set (without `trunk_hifi3`) in
both modes. Graded against no lever set on a Galaxy chip
(11 complexes x 4 seeds): ESMFold2-Fast passes the normal bar, CA-lDDT +0.0014 [-0.0007, +0.0045], TM-score
+0.008, docking success 24 -> 25 of 44, median same-seed top-pose deviation 0.73 A where a different seed moves it
1.40 A; ESMFold2, which runs only in `--fast` on Wormhole, passes the fast bar, CA-lDDT -0.0050 [-0.0101,
-0.0010], pLDDT -0.005, docking success 30 -> 29 of 43, median same-seed top-pose deviation 0.64 A where a different
seed moves it 1.26 A. A 512-residue ESMFold2-Fast fold takes about 50 s instead of 53 s at 1000 MHz.

**OpenFold3 and OpenBind-0** run the normal set without the two transition levers, plus the trunk kernels of
their `--fast` set: `trimul_t1`, `trimul_t2`, `transition_ws`, `ws_l1dest`, `triatt_ln` and `edm_device`
(`trimul_t2cm` on Blackhole, `trimul_bres` and `atom_l1` on Wormhole). Graded against the normal set before them on
11 complexes x 4 seeds, both models pass the normal bar on both parts. On Blackhole (p300c) OpenFold3's median
same-seed top-pose deviation is 0.69 A where a different seed moves it 1.21 A, docking success 18 -> 20 of 44, and
OpenBind-0's 0.52 A against 1.90 A, 26 -> 28 of 44; a 512-residue fold at 1350 MHz takes 9.7 s instead of 11.4 s
(OpenFold3) and 11.5 s instead of 12.7 s (OpenBind-0). On a Wormhole Galaxy chip at 1000 MHz both go from 25.2 to
20.0 s.

OpenFold3's normal mode also runs the diffusion transformer in bf16 (`dit_s16`, `diffusion_bf16`), fused and with its
per-step tensors in L1 (`dit_fuse`, `dit_l1`). It passes the normal bar on both parts: 0.43 A against a 0.98 A seed
floor on Wormhole; on Blackhole 0.81 A against 1.21 A for the bf16 step and 0.29 A against 1.58 A for the fused one,
docking success unchanged or better. The fused step cuts a Blackhole fold by 10-13 % up to about 610 tokens; above
that the chip has no L1 room for it and the gain is within a few percent.
OpenBind-0 failed the same grade on Wormhole (CA-lDDT -0.0012 [-0.0020, -0.0006]) and keeps the fp32 diffusion
transformer in normal mode.

Their `--fast` set adds the bf16 diffusion transformer for OpenBind-0, lower-precision diffusion-transformer kernels
for both and LoFi transition matmuls on Blackhole. The bf16 step alone, graded against normal mode on Blackhole (44
paired folds per model): OpenFold3's median same-seed top-pose deviation is 0.40 A where a different seed moves it
1.02 A, CA-lDDT -0.0019, docking success 18 -> 19 of 44; OpenBind-0 moves 0.21 A against 1.90 A, CA-lDDT -0.0017,
docking success 26 of 44 in both.

## `TT_BIO_LNBW_FUSED`

Default: off, training only.

Sends the input gradient of `autograd.layer_norm` through one kernel (`tt_bio/lnbw.py`) instead of
the composed path's ~22 ttnn calls, about 14 of them full passes over the activation. It runs
when only dx is asked for, which is every norm in a BindCraft 2 sequence gradient: gamma and beta
are frozen weights there. A norm whose weights need a gradient keeps the composed path, which
already computes the `norm` those gradients read.

On a BindCraft 2 gradient round at 288 tokens it serves 11 of the 12 norms in every Evoformer
block's backward. The one it declines is the [288,2,256] MSA norm, whose 2-row axis is not a
tile. Op level, 0.315 against 1.986 ms at [1,288,288,128]. Eight checkpointed blocks' backward
goes from 0.5553 to 0.4421 s, alternated in one sitting at AICLK 1350 (qb1 p150a).

Off by default because it has not been through a release gate, except inside
`bindcraft2.predictor(exact=False)`, which turns it on through `fast_round` along with the other
gradient kernels its round is measured with. The gradient is closer to float64 than the composed
path's: dx rel L2 1.81e-3 against 3.84e-3 on the same bf16 operands, and nearer float64 on every
block of the teacher-forced float64 VJP (`perf/bcx_afgrad/vjp_n288_bcp_lnbw_{off,on}.json`). A
float32 cotangent declines, because there the composed path is exact float32 (1.5e-4) and the
kernel's FPU stages read TF32 (1.3e-3). On Wormhole it was graded with the round kernels, as a
stack (see [BindCraft 2 round kernels](#bindcraft-2-round-kernels)), and passes its device test on a
Galaxy chip. `TT_BIO_LNBW_FUSED=0` is the way back. At the BindCraft 2
round it is worth 5.969 to 5.186 s on a qb2 p300c chip (1.151x, six arms alternated, AICLK 1350).

## `TT_BIO_MM_LAYOUT`

Default: off, training only.

Gives a core grid to the batched matmuls that call `ttnn.matmul` with no plan at all: no program
config and no core grid. ttnn's default spreads a batched operand badly, and any explicit grid
fixes it. On a BindCraft 2 gradient round at 288 tokens, 696 calls a round across seven shape
classes, 3.04x to 14.34x each, PCC 1.000000 against the call it replaces. The round pays
1.0336x on device seconds (paired median over 24 rounds, pc card 0 at 1350 MHz).

Off by default because it has not been through a release gate, except inside
`bindcraft2.predictor(exact=False)`, which turns it on for its own duration along with the other
gradient kernels its round is measured with (`fast=False` opts out). It changes the order a matmul
accumulates its partial products, so results move by up to 2.0e-3 in bf16. The structure that
comes out has now been scored, as part of the composed stack rather than alone: 0.5376 A on the
confident core against a 0.60 A kill bar, unchanged from the same stack without it.

Batch-1 matmuls are deliberately out of range: there ttnn's planner is already within 4 % of the
best grid available, and forcing one costs up to 26 %. `TT_BIO_MM_LAYOUT_GRID` sets the grid's
side length, clamped to the device's own compute grid; 8 is the measured best and changing it is
worth under half a per cent.

## `TT_BIO_MSA_LADDER`

Default: on, Boltz-2 and BoltzGen.

The MSA depth axis used to pad to a single 1024, so a 35-row alignment cost exactly what a 1000-row
one did. This flag pads it instead to the smallest rung of (64, 128, 256, 512, 1024) that holds the
depth, and to multiples of 1024 above that, so nothing deeper than 1024 rows changes shape. Three
units read the depth axis and between them they move 68.4 % of the MSA block's bytes. The reference
512 aa fixture carries 35 real rows, which is 29.3x padding.

**Accuracy: not identical, and the difference is displacement rather than error.** Poison the padded
rows with garbage instead of zeros and the MSA module's output is bit-identical
(`perf/roof_msa_ladder/z_parity_512.json`), so the padded region provably cannot reach a real token
and a shorter rung only reassociates the same terms. It reassociates them at the front of the trunk
though, ahead of 3 recycles, 64 pairformer blocks and 200 sampling steps, so the structure moves:
0.295 Å and 0.267 Å CA per pseudo-domain at 512 residues, 0.475 Å and 0.420 Å all-atom, against an
A/A floor of 0.000 Å over twenty-two folds. The whole-molecule figure is 0.904 Å CA, and the extra
comes from a 6.6° hinge between the two copies of this chimeric fixture rather than from either
copy.

Scored against the experimental structure 1HCL instead of against the other arm, the ladder is
closer on both pseudo-domains: native CA-lDDT 0.91822 to 0.92249 and 0.89503 to 0.90295, per-residue
paired means +0.00430 and +0.00743 with bootstrap CI95 [+0.00139, +0.00642] and [+0.00374,
+0.01063], both clear of zero. Native CA-RMSD moves the same way, 1.700 Å to 1.565 Å and 1.528 Å to
1.413 Å. Displacing the same arm's own CA atoms incoherently by that same 0.904 Å costs 0.22 lDDT,
dropping it to 0.776, so the metric can see a move this big and this move is not one.

At 298 residues, where the fixture is a single copy and the arms sit 0.111 Å apart in CA, the ladder
arm reads 0.00344 CA-lDDT lower on seed 0. The per-residue bootstrap excludes zero, but that
bootstrap resamples residues inside one structure, not seeds: the figure is 5.5x smaller than the
0.019-wide seed spread the same scorer measured across seeds, and smaller than the 0.00516 an
incoherent displacement of that same 0.111 Å costs. It is a one-seed reading below the floor that
would make it readable, not a resolved loss, and 298 residues is a size where the lever's own speed
win is smallest.

**Speed: 15.469 s against 16.361 s, a 512-residue fold.** 1.0577x, a paired median of 0.865 s over
ten pairs, arms alternating inside a pair with the pair order flipped every block, one process and
one card. All ten pairs favour the ladder and the two arms' ranges do not overlap: the slowest
ladder fold, 15.932 s, beats the fastest 1024 fold, 16.076 s. The A/A null on the same harness and
host reads 0.9981x. qb2, one Blackhole processor of a p300c, ttnn 0.68.0. A p150a reads 0.795 s on
the same fixture. Rung 64 costs 0.131 s to compile, once
(`perf/roof_msa_ladder/ab_512_qb2_rebased.json`).

The win tracks how shallow the alignment is: 0.433 s with 300 rows, and exactly nothing above 512
rows, where both settings pad to the same 1024. A real ColabFold search usually lands above that, so
this flag is worth more on the reference fixture than on a deep-MSA target.

`TT_BIO_MSA_LADDER=0` restores the single 1024 rung and the previous coordinates.

Boltz-2's MSA module and trunk read the ladder, and BoltzGen reaches it through the trunk it shares.
Protenix-v2, OpenFold3 and RF3 have their own MSA modules and do not read it.

## MSA module flags

`TT_BIO_OPM_JOIN_PARTS`, `TT_BIO_OPM_PROJ_BATCH`, `TT_BIO_PWA_FUSED_HEADS`, `TT_BIO_PWA_UNPADDED`. Default: on.

These four make the MSA module do the same arithmetic in fewer, larger device calls.

* `TT_BIO_OPM_JOIN_PARTS`: when the MSA arrives in depth chunks, the outer product mean used to
  contract each chunk separately and add the partial pair tensors in bf16. It now joins the chunks'
  projections and runs one contraction over the full depth, accumulated in fp32. If the joined
  projections do not fit in device memory it falls back to the per-chunk sum.
* `TT_BIO_OPM_PROJ_BATCH`: the outer product mean's output projection runs as a batch of row blocks
  instead of one matmul with several hundred thousand rows. Same bytes out.
* `TT_BIO_PWA_FUSED_HEADS`: pair-weighted averaging projects, averages and gates all heads at once
  and sums the heads inside the output projection, instead of looping over heads and adding their
  outputs in bf16. Against a float64 reference on random inputs the fused sum's relative error is
  3.8e-3 and the loop's 6.0e-3 for Boltz-2's 8 heads of width 32, 3.8e-3 and 5.7e-3 for Protenix-v2's
  (`tests/test_pwa_fused_heads_accuracy.py`). Boltz-2 runs this path too, so its output moves as well.
* `TT_BIO_PWA_UNPADDED`: the fused heads without padding each head to a full 32-wide tile, which
  matters for narrow heads (Protenix-v2 uses 8 heads of width 8).

**Accuracy: moves, inside the normal-mode bar.** The join and the fused heads round the sums
differently (once in fp32 rather than repeatedly in bf16), so the structure is not byte-identical.
The projection batch alone is byte-identical. Graded on Protenix-v2 on a Wormhole Galaxy chip
against the exact build: 11 complexes with deposited structures, 4 seeds each, 43 of 43 folds
finite. Median top-pose deviation from the exact build 0.209 A, against a 0.60 A bar and 0.81 A
between two exact runs at different seeds. DockQ, lDDT, TM-score, pLDDT and ipTM differences all
have confidence intervals covering zero; 32 of 43 folds dock in each build. One complex (9W89)
lands in either of two binding poses that are both wrong (DockQ under 0.07); over eight seeds the
exact build picks the far one 2 times and the flagged build 4 times (Fisher p = 0.61), which is
what moves its ligand RMSD.

**Speed, Protenix-v2, 730 tokens, MSA depth 9,947, warm folds:**

| | flags off | flags on | |
|---|---|---|---|
| Wormhole Galaxy chip, 1000 MHz | 506.91 s | 462.31 s | 1.096x |
| Blackhole p150a, 1350 MHz | 242.92 s | 231.19 s | 1.051x |

Wormhole gains more because its MSA module is a larger share of the fold. Boltz-2 and OpenFold3
build the same pair-weighted averaging and outer product mean and reach these flags; their structures
move by the same kind of rounding but have not been graded separately here.

## `TT_BIO_PWA_FULL_HEADS_FUSED`

Default: on. Boltz-2.

The 32-wide-head case of the pair-weighted averaging above, Boltz-2's 8 heads of 32. There is
no padding to drop, so the fused path moves the same bytes with a tile transpose where the unpadded
path pays two general permutes. Its row blocks sit on whole tiles. Bit for bit; together with
`TT_BIO_DIT_SHARED_COND` the Boltz-2 730-token fold goes from 158.0 to 146.0 s on a Wormhole Galaxy
chip at 1000 MHz, and the whole-tile row blocks took it from 174.9 to 158.0 s before that.

## `TT_BIO_OPM_SMALL_DEPTH`

Default: on. `TT_BIO_OPM_SMALL_DEPTH_MAX` sets the depth limit (default 8).

With an MSA of 8 rows or fewer, the outer product mean folds its output projection into one of its
two inputs and never builds the full outer product. At depth 1 that is 32x less arithmetic and
skips a pair-sized intermediate. Deeper alignments keep the original form, which is cheaper there.

**Accuracy: moves, inside the bar.** The sum is reassociated, so the output is not byte-identical.
Against a float64 evaluation of the same operands its error is 1.02x the original's. On AF2-IG
(three PD-L1 binder complexes, 195 tokens) the all-atom deviation from the original form is
0.02 to 0.25 A and ipTM moves by at most 0.0005. Per complex it saves 1.1 s on a p150a
(5.63 to 4.54 s at 1350 MHz) and 6.4 s on a Wormhole Galaxy chip (16.16 to 9.73 s at 1000 MHz).
Set `TT_BIO_OPM_SMALL_DEPTH=0` to get the original form.

`TT_BIO_OPM_SMALL_DEPTH_BMM` (default on) spreads the per-row contraction of this form over the
whole core grid. The output is identical. On AF2-IG it saves 0.12 s per complex on Wormhole (4.15
to 4.04 s at 1000 MHz) and 0.04 s on a p150a (2.63 to 2.59 s at 1350 MHz).

Bucket-padded shallow alignments (`0 < n_msa <= TT_BIO_OPM_SMALL_DEPTH_MAX`, such as single-sequence
folds padded to 32 rows with a `(padded, 1, 1)` prefix mask) slice `[:n_msa]` before projecting so
they stay on this path instead of materializing `[I, J, C*D]` over zero rows. On Blackhole,
`tt_bio/opm_small.py` fuses the contraction, bias, and optional in-place residual (`MSALayer` passes
`residual=z, residual_inplace=True`; Wormhole keeps the existing path) into one 120-core program
with 2D multicast of `b` and `bias`, bank-staggered unit order, `r_pace=4`, and fp32 accumulation.
At 512 tokens depth 1 it cuts `OuterProductMean` plus residual add from 8.515 to 0.511 ms per call
(16.7x) with lower float64 relative error than stock `_small_depth` across 10/10 verified shapes
(256 to 1024 tokens, depth 1 to 8). Together with `TrunkRecycle.z_branch_from_zeros` (replacing the
cycle-0 zero pair tensor with a cached 1D `z_recycle(z_norm(0))` constant, bit-exact, 40.8 to
0.7 ms/fold), this saves 0.1803 s/fold on B=8 512-token single-sequence folds (5.0844 to 4.9345 s
across 4 locked ABBA pairs on chip 16 at 1281 to 1306 MHz median, min 1168 / max 1350 MHz, loadavg
1.50 to 9.56). On the 48-fold deep-MSA normal grade (`n_msa > 8`) all 240/240 CIFs are byte-identical
to PR #61 (20/20 cross-chip SHA-256 matches, plus B=8 chip 11 vs 16 exact match). On the 52-fold
single-sequence normal grade (11 complexes x 4 seeds plus `l512` and `cfcb_512`, `opm_small` served
on 52/52 folds, 0 failed/non-finite) it passes: DockQ +0.0095 [-0.0012, +0.0238], CA-lDDT -0.0012
[-0.0049, +0.0016], TM +0.0041 [-0.0062, +0.0174], pLDDT -0.0002 [-0.0029, +0.0024], ipTM -0.0163
[-0.0474, +0.0111], same-seed top-pose median 6.826 A against a 14.805 A A/A seed floor, docking
15/44 vs 14/44.

## `TT_BIO_OPM_LEGACY_LAYOUT`

Default: off.

`OuterProductMean` averages the MSA depth and projects the result into the pair tensor. Two things
about how it finished that job cost a full pass over the pair tensor on every call. The `1/depth`
mean is a scalar, so it belongs on the smallest tensor in the chain, and this path had it on the
largest: it multiplied the assembled pair rows, 536,870,912 B at 512 residues, where the per-row
MSA tensor is 2,097,152 B. The output projection was also issued once per token row with the core
grid pinned, which makes it re-read the whole contraction for every 32x32 it writes; one matmul
over the flattened rows reads each operand once. Set this flag to get both of the old behaviours
back.

**Accuracy: not bit-identical, and inside the sampler's own seed spread.** Against a float64
reference built from the same bf16 inputs and driven through the real module both ways, the two
arms read the same max error, 5.3899e-3, and mean error 6.18831e-4 legacy against 6.18829e-4
default. They differ from each other by at most 1.953e-3, which is one bf16 step at that
magnitude: left unpinned the projection picks its own contraction blocking, so the sum lands in a
different order. Folding the scale earlier is exact whenever the MSA depth is a power of two, and
off a power of two it moves the same last bit.

At the fold, read this as a sampler basin question rather than a geometry one. The 512-residue
reference fixture is two CDK2 copies on a hinge, and the hinge swings under any bf16 perturbation,
including a change of seed with neither arm touched. Both arms were folded at four seeds in one
process on one card, arms interleaved:

| worst pseudo-domain, all-atom, flag on vs off | seed 0 | seed 1 | seed 2 | seed 3 |
|---|---|---|---|---|
| | 1.59156 A | 0.30342 A | 0.30570 A | 0.29390 A |

The floor to read that against is the legacy arm against itself at a different seed, six pairs:
1.08885 to 1.42169 A, median 1.18521. Three of the four seeds land at a quarter of that floor and
the worst one lands inside it. lDDT-CA, which no superposition can flatter, agrees: 0.93294 at
seed 0 rising to 0.99892, against 0.90622 to 0.93923 for the legacy arm against its own seeds.
Against the crystal (1HCL), four seeds per arm, nothing separates the two: lDDT-CA 0.93908 mean
legacy against 0.93657 default on the first copy, 0.91616 against 0.91539 on the second. Scoring a
structure against itself reads 0.000000 A, so that is the instrument and not the result.

**Speed: 1.0111x on the fold**, 14.3923 s down to 14.2346 s at 512 residues, worth 0.1577 s. Six
reps per arm interleaved inside one process on one Blackhole processor of a p300c, 10x11 grid,
cold fold discarded, under the bench lock. The session's own floor is a third arm repeating the
legacy one: it reads 14.4262 s, so the floor is 0.0339 s, a fifth of the effect. The clock was
forced and sampled during the folds rather than before, 133,876 samples with minimum and maximum
both 1350 MHz.

The gain lands where the code is. Splitting the fold at its stage boundaries puts 0.1535 s of the
0.1577 s in prepare-and-trunk and -0.0347 s in the sampler, and `OuterProductMean` runs inside
`MSALayer`. A sampler-side gain here would have meant something else was using the box.

Every model that builds the shared `OuterProductMean` reaches this: the Boltz-2 and BoltzGen
trunk through `MSALayer`, Protenix, OpenFold3's MSA embedder, RF3's MSA stack and AF2. ESMFold2
has its own `OuterProductMean` in `tt_bio/esmfold2.py` and does not.

## `TT_BIO_PAIR_FFN_L1_FC1`

Default: on, ESMFold2 only.

ESMFold2's trunk runs its pair transition in 32-row blocks. Inside a block the first matmul is
split into two halves whose product the SiLU multiply consumes immediately, and both halves used
to write their result to DRAM for that multiply to read straight back. This flag gives them an L1
destination instead, so 2.15 GB per call never leaves the chip.

The matmul had to be told how to drain. Its default schedule spends 1,212,416 B of a 1,461,760 B
bank on the two input buffers, which leaves no room for an L1 output, so the allocator refused one
at every row height and both halves fell back to DRAM without a word. Naming the output block
width at 16 fits the destination into what is left. The contraction block stays at 1, because that
is the accumulation order the DRAM path used: of 80 configs swept at this shape, all 20 with a
contraction block of 1 are bit-exact against the shipped call and all 60 above it differ by one
bf16 ULP.

**Accuracy: identical, bit for bit.** Only a destination moves, so this is not a precision trade.
Both arms in one process on one card, arms alternating, three rounds at 512 residues: the same
CIF, byte for byte, and the same pLDDT to four places
(`perf/ttx_b3/fold_ab_esm512_c0.json`). A second card says the same at 298, 512, 768 and 1024
residues (`perf/esm3p4close/fold_ab_*_c1.json`).

**Speed: 27.780 s against 30.222 s, a 512-residue fold.** 1.0879x, three folds per arm after a
discarded cold fold, arms alternating, every fold in the fast arm ahead of every fold in the slow
one on a 0.056 s A/A spread. qb2, one Blackhole processor of a p300c, ttnn 0.68.0, 11x10 grid, 10
recycles and 100 sampling steps, one fold at a time under the bench lock.

Where it pays depends on the size, so the four sizes were folded end to end rather than inferred:

| residues | fold, flag off | fold, flag on | |
|---|---|---|---|
| 298 | 18.613 s | 18.188 s | 1.0234x |
| 512 | 30.222 s | 27.780 s | 1.0879x |
| 768 | 66.601 s | 66.615 s | 0.9998x, inside a 0.126 s floor |
| 1024 | 147.230 s | 147.241 s | 0.9999x, inside a 0.108 s floor |

298 and 1024 are card 1, 512 and 768 card 0, so read each row against itself and not across rows.
At 512 residues the destination is not merely requested but served: the device's own latch census
counts 17216 served, 0 refused, 0 blocked and 0 declined with the flag on, against nothing at all
with it off (`perf/ttx_b3/fold_ab_esm512_latch_c1.json`). That is the number to read, because the
per-call counter next to it counts requests and is incremented before the call that can still
fall back.

The token axis pads to a multiple of 32, which is why 298 residues gets the lever at all: it runs
10 row blocks, 10/16 of what 512 runs, and the gated-call census is exactly 10/16 of it. Below
that nothing is row-blocked. At 768 and 1024 the block's other L1 residents leave too little room,
the device refuses the first call and the class retires to DRAM for the rest of the fold, so the
flag neither costs nor saves anything there.

No other model reaches it, by construction rather than by luck: the gated path needs a
`SwiGLUFFN` built with `fuse_swiglu=True`, and ESMFold2's `PairUpdateBlock`
(`tt_bio/esmfold2.py::PairUpdateBlock`) is the only place in the engine that builds one. Boltz-2, BoltzGen,
Protenix-v2, OpenDDE, RF3 and OpenFold3's MSA stack use the shared `Transition`, whose two
matmuls already write to L1, so the round trip this removes does not exist for them. OpenFold3's
diffusion track and AF2-IG have their own transitions again. Measured rather than assumed for the
three that were folded: Boltz-2, Protenix-v2 and OpenDDE at 512 residues all report zero gated
calls in both arms (`perf/ttx_b3/fold_ab_b2_512_c1.json`, `fold_ab_px2_512_c0.json`,
`perf/esm3p4close/fold_ab_odde512_c1.json`).

`TT_BIO_PAIR_FFN_L1_FC1=0` restores the DRAM output and the same coordinates.

## `TT_BIO_PAIR_INPLACE`, `TT_BIO_TRIMUL_INPROJ_ROWBLOCK_NORM`

Default: both on.

The pair operations process a big pair tensor in row blocks and then join the blocks into the
result. When the pair tensor is more than an eighth of the card's DRAM (1.5 GiB on a 12 GiB
Wormhole chip) that join ran on the host, because the result is a second pair-sized tensor and the
card cannot hold two. At OpenDDE's 1536-residue refiner the pair tensor is 6.95 GB (2987
structural tokens padded to 3008, 384 channels), and every pair operation sent it to the host and
back, the triangle multiplication six times. Over PCIe that was about 950 of the 1201 seconds the
refiner took.

Every block of these operations reads only its own rows of the pair tensor. So `TT_BIO_PAIR_INPLACE`
writes each finished block of triangle attention, the pair transition and the triangle
multiplication's output back into the pair tensor on the card. `TT_BIO_TRIMUL_INPROJ_ROWBLOCK_NORM`
does the same for the triangle multiplication's input projection above 3 GiB: each row block
normalises its own rows and is gated straight into the two operands, so the projection is never
joined anywhere. What still goes to the host is the triangle multiplication's hidden tensor, once
down and once up, because the pair tensor and a 384-channel hidden tensor together do not fit in 12
GiB.

**Accuracy: bit-exact.** Layer norm, the projections and the gates are all row-local, so the blocks
compute exactly what the join did. The refiner's output digests at 1536 residues are identical with
both flags on and both off.

**Speed: the refiner's first two blocks at 1536 residues go from 649.6 s to 232.5 s** (two host
threads, 1000 MHz). The triangle multiplication drops from about 110 s to 24 s per call, triangle
attention from 22 s to 6 s, the transition from 17 s to 2 s. A whole OpenDDE fold of 1536
residues on one Wormhole chip at 1000 MHz takes 2826 s, down from 4221 s before these flags
(OpenDDE-AbAg 2748 s, down from 4223 s); at 1024 residues it is 769 s with them and 846 s with
both set to `0`.

**Reach:** sizes only. Anything whose pair tensor stays under the threshold runs the same
operations as before. On a 12 GiB chip that is OpenDDE and OpenDDE-AbAg above about 760 residues
(the input-projection change above about 1080). Models with a 128-channel pair track cross it only
past about 2500 tokens: Nesso-1 affinity at 3072 tokens runs the same speed with the flags as without,
and at 3584 tokens it takes 741 s instead of 5166 s, with the same affinity. `0` on either flag
restores the host join for that part.

## `TT_BIO_PAIR_TRANSPOSE_FUSED`

Default: on. Writes the identical structure.

Swapping the i and j axes of a pair tensor, which the ending-node triangle ops do, went through a
row-major round trip. This flag does it as one move kernel. On Protenix-v2's [736, 736, 256] bf16
pair it takes 9.66 to 3.16 ms on a Wormhole chip at 1000 MHz and 5.16 to 1.82 ms on a Blackhole
p150a at 1350 MHz, and saves 7.7 s on the 730-token fold on Wormhole (458.21 to 450.52 s, same
chip, same digests). `TT_BIO_PAIR_TRANSPOSE_SPLIT` sets how many output tiles per unit the reader
rearranges (default 8, the fastest on both architectures; 0 is the unsplit kernel).
`TT_BIO_PAIR_TRANSPOSE_FUSED=0` restores the round trip.

## `TT_BIO_PWA_BATCH_HEAD_WEIGHTS`

Default: on.

The MSA track weights each row of the alignment by a softmax over the token axis, one softmax per
attention head. Upstream builds each head's weights separately, which means projecting the whole
pair tensor through one column of a weight matrix, once per head. tt-bio projects through the whole
matrix once and slices the heads out of the result.

**Accuracy: identical.** The columns pad into the same tile either way, so the batched projection is
the same arithmetic in the same order, not an approximation of it. Off the device it matches the
per-head loop under `torch.equal` on both outputs, max absolute difference 0, and a negative control
fails the same comparison. On the device the three models that share this code all fold to the same
structure byte for byte at 512 residues: Boltz-2 `a91aa44441f0d9c5`, Protenix-v2 `15772214c5b9e990`,
OpenFold3 `6ee6ac7a3e730688`, each in both arms, pLDDT equal to six places. Boltz-2's digest is
the one it wrote then. `TT_BIO_DEVICE_CONDITIONING` shipped after this was measured and the default
now writes `2bc758a1fb24ef30`; the other two are unchanged, because neither model reaches that
flag.

BoltzGen reaches the same code on its design path and takes the batched projection 192 times in one four-binder design. Its designs are drawn unseeded, so two runs of the same build do not produce the same binders and there is no structure to compare between arms; what is comparable is the designability gate, which passes in every run of either arm.

**Speed: 1.01606x on the MSA track, which is too small to read on the fold.** On one Blackhole
processor the track goes 1.8678 s to 1.8371 s, median of twelve folds, all six paired reps positive
and the two arms fully rank-separated, against an A/A floor of 1.00859 from the same run. That is
about 0.03 s of a Boltz-2 fold, so this page does not quote a fold ratio for it: the fold wall
cannot resolve a win that size and a number that survives only in one session's noise is not a
measurement. On Wormhole the same track costs twice as much and the saving is correspondingly
bigger, 3.8337 s to 3.7054 s, or 1.03672x on a single MSA layer.

tt-bio batches the heads only while they all fit the one 32-wide tile a single head's projection
already pays for, which is a property of the shape and holds at every head count these models use.
Above 32 heads the batched output would be wider than the per-head one and the saving would have to
be re-measured, so it keeps the per-head loop there. No model name appears in the condition.

That condition is also why the structures above are quoted with a call count beside them. A declined
call and an engaged one write the same structure, so an identical digest on its own is equally
consistent with the optimization never having run. Every fold is recorded with the number of batched
and per-head projections it actually made: 16 on Boltz-2, 30 on Protenix-v2, 12 on OpenFold3, and
zero in every arm that had the flag off.

## `TT_BIO_QKV_MM_RAGGED_M`

Default: on.

The swept block configs for the attention projections are only applied when the activation and the
weight divide evenly into the block they were swept at. The row guard is the one that costs
something: a token count that is not a multiple of 32 declines the config and runs the op's own
default, which folds a 4-tile contraction in blocks of 8. AF2-IG's 195 tokens is the case that hits
it, and on Wormhole it cost 473 us on the qkv projection and 324 us on the gate, 416 times per fold.
The flag drops that one guard for AF2's two triangle attentions and nowhere else.

**Accuracy: identical for AF2-IG.** A/B/A over three PD-L1 binder complexes reads CA RMSD 0.0000 A
on both parts. It saves 0.12 s per complex on both parts: Wormhole 4.32 to 4.19 s at 1000 MHz,
p150a 2.54 to 2.42 s at 1350 MHz. It is not identical everywhere: OpenFold3 and OpenBind-0 also fold
some targets at a ragged token count, and with the guard dropped their structures moved, so they
keep it.

## `TT_BIO_REBLOCK_PERMUTE_GATED`

Default: on.

A triangle multiplication moves its pair tensor into a channel-blocked layout, then runs three eltwise passes over the result: the chunk and two sigmoid gates. The fused reader does all three inside the move.

**Accuracy: bit for bit.**

Every triangle multiplication opts in rather than being switched on by model name, so a model whose shapes the fused reader cannot address keeps the separate ops instead of failing.

On Wormhole the fused move also covers pair tensors in DRAM below 256 tokens (BindCraft 2 and AF2-IG at 195 and 224), which takes BindCraft 2's on-card iteration from 5.34 to 5.02 s with bit-identical gradients. On Blackhole the plain moves open at 224 tokens too, the size BindCraft 2 runs at, where they are up to 2.9x faster than the stock ops and bit for bit the same. `TT_BIO_REBLOCK_DRAM_FILL_GATED=0` (fused leg) and `TT_BIO_REBLOCK_DRAM_FILL=0` (plain moves) restore the 256-token edge.

## `TT_BIO_RF3_DIFFUSION_TRACE`

Default: on. RoseTTAFold3 captures its denoising step as a device trace and replays it for each of the 49
steps, so the host stops dispatching the step's ~1,600 ops one at a time. `TT_BIO_RF3_DIFFUSION_TRACE=0` runs
the steps eagerly.

**Accuracy: identical.** Traced and eager folds give the same output.

**Speed:** on a Blackhole p150a at 1350 MHz the 49 steps of a 512-aa fold take 1.6 s instead of 3.6 s, and the
fold 28.0 s instead of 30.1 s.

## `TT_BIO_RESIDUAL_L1`

Default: on.

A Pairformer layer adds each sub-layer's output back into the pair tensor. Two of those updates
used to be written to DRAM and read straight back by the very next op: the starting triangle
attention's output projection, and the pair transition's assembled result. This flag has both
producers write into L1 instead, so the update never crosses DRAM in either direction.

It is a gate, not a placement. Each site asks whether the update fits across the grid's banks at
the live grid size, with the consuming matmul's per-core buffers reserved underneath it, and
leaves the result in DRAM when it does not. At 512 aa and below it fits; at 768 aa and above it
does not, and the site falls back. The large-target outcome is "no win", never "no fold".

**Accuracy: identical.** A memory config decides which banks a tile lands in, not what is in it.
Off the device the projection and the concat reproduce their DRAM output under `torch.equal`, max
|delta| exactly 0.0, at every size where the gate engages, and the same comparison refuses a
perturbed control (`perf/k10_binaryng_land/test_l1_equal.py`). At the fold, sixteen timed folds at
512 aa wrote one CIF sha256 and one plDDT, `0.864509`, in both arms, and 298, 512, 768 and 1024 aa
each wrote a single digest across both arms.

**Speed: measured with `TT_BIO_TRIMUL_MASK_L1`, not separately.** The two flags touch three
different sites in the same block and the pair was measured as a pair. The number is under
[`TT_BIO_TRIMUL_MASK_L1`](#tt_bio_trimul_mask_l1).

## `TT_BIO_SDPA_ADD_GRANULARITY`

Default: auto.

The fused SDPA kernel folds three additions into its main loop: the running-sum/max update and the
mask add. Both do one tile at a time by default; this sets how many tiles they batch per pass,
sized automatically from the query chunk unless you override it.

**Accuracy: identical at every granularity.** Bit-exact against the per-tile loop, because the same
adds happen in the same order; only how many run per pass changes.

**Speed: 1.0317x on the fused SDPA on Blackhole** (2.8299 to 2.7430 ms at 512x512) and **1.0267x on
Wormhole**. `TT_BIO_SDPA_ADD_GRANULARITY=1` restores the per-tile loop.

## `TT_BIO_SDPA_BAND_DIV_K`

Default: on, Blackhole only.

Triangle attention splits its key axis into chunks, and in the 256-384 residue band the chunk was
64 for every length. 64 divides those lengths, so the fused kernel already served there; it is just
not the best divisor. This flag picks the largest 32-aligned divisor instead, which is 160 at a
padded 320 and 192 at a padded 384, so the online softmax makes one pass over the key axis where it
used to make several.

It fires at exactly two padded lengths, 320 and 384, which covers sequences of 289-320 and 353-384
tokens. Padded 288 and 352 keep 64 because no 32-aligned divisor clears the kernel's floor, and
every length outside the band returns the same pick it returns today, byte for byte. Nothing else
moves.

**Speed: 1.01473x at 298 residues**, 9.061 s to 8.930 s, +0.1315 s. Three blocks with the arms
interleaved, two timed folds each after a discarded warmup, on a p300c at an AICLK of 1350 MHz
sampled during every fold, against an A/A floor of 0.337 %. The arms do not overlap: every off fold
is 9.035-9.101 s and every on fold is 8.905-8.967 s. All 560 triangle-attention calls a fold serve
at the wider chunk, none decline.

**Accuracy: not bit-exact, and the structure moves toward the deposited one.** The chunk width sets
the order the softmax reduces in, so the mmCIF digest changes. Scored instead: against PDB 1HCL,
which is what this target is, CA-RMSD goes 0.808517 to 0.763417 Å and TM-score 0.985599 to
0.987320 over the same 294 residues. pLDDT goes 0.910271 to 0.911447. The move away from the
previous route is 0.2266 Å CA and 0.4312 Å all-atom, inside the 0.60 Å bar. That is one seed at one
size, so read it as no measurable accuracy cost rather than as a gain.

**Wormhole ships off, on purpose.** The only Wormhole evidence is an op-level screen, and this same
band already burned that: its q half looked like a clear win on a Wormhole op screen and the fold
came back 6.7 % slower. `TT_BIO_SDPA_BAND_DIV_K=1` prices it on a Galaxy; what it needs before the
default moves there is one interleaved fold A/B at 320 or 384 residues.

`TT_BIO_SDPA_BAND_DIV_K=0` is the way back on any card.

## `TT_BIO_SDPA_FUSED_LARGE_S`

Default: on.

Triangle attention re-reads the same pair bias once per row of the pair tensor. The fused kernel
reads it once per head instead and holds it, and it needs a narrow query chunk against a wide key
chunk to fit. The chunk ladder that picks those two numbers walks query chunks widest first and
takes the first pair that runs at all, so above 1024 tokens it settled on a wide query the fused
kernel cannot take and handed the call to the stock attention. Every length from 1024 to 2592
tokens fell off the fast path this way. This flag lets the ladder try the fused pair first above
1024, ordered by the work each pair puts on a core, and serves 36 of the 50 lengths in that range
on an 11x10 grid at 4 heads. The other 14 have no 32-aligned divisor between 32 and themselves,
which the kernel declines by construction; that is a property of the token count, not of L1.

Nothing at or below 1024 tokens changes. There the ladder already lands on a fused pair, 560 of 560
calls at both 512 and 1024 residues, and those digests are bit-exact and shipped.

**Accuracy: not bit-exact above 1024 tokens, and there is no shipped digest to break**, because no
length above 1024 served this kernel before. The key chunk sets the online-softmax reduction order, so a
wider key means fewer rescales of the accumulator. Against an fp32 evaluation of the same bf16
operands at 1536 tokens the fused pair is marginally closer than the ladder it replaces, 0.402555
against 0.402814. At the fold, a 1536-residue structure moves 1.007 Å all-atom and pLDDT goes from
0.786016 to 0.789493. That is above the 0.60 Å bar, which was set at 512 residues where re-running
with a different seed moves the structure 1.84 Å; at 1536 residues the same seed change moves it
36.6 Å, so the flag sits 36x inside the variation this size already carries, and it moves pLDDT the
favourable way. Two folds of the same arm in two processes are byte-identical.

An L1 refusal costs speed and not correctness. With every fused pair refused the call falls back to
the same stock attention the flag-off arm takes, bit-identical, max absolute difference 0.0.

**Speed: 4.23x on the attention op at 1536 tokens** (136.143 to 32.184 ms on a Blackhole
p300c), 2.678x at 1920 and 1.865x at 2208. The win survives changing operands: timed per call with
a fresh bias every call it is still 2.71x, and rotating whole operand sets 4.06x. At the fold it
saves **27.3 s of trunk time** at 1536 residues, which at the shipped 200 sampling steps is
**1.1856x** (174.178 to 146.915 s, off/on/off interleaved, one process per fold, against a 1.21 %
same-session A/A floor). The saving is a fixed trunk saving, so it barely dilutes with step count:
a 20-step fold of the same target read 1.1973x. `TT_BIO_SDPA_FUSED_LARGE_S=0` restores the stock
ladder.

**It is on by default because the win is a shipped-configuration number and the cap bounds the
risk.** The earlier 1.1973x came off a 20-step fold, which gives the trunk a larger share than the
default 200 steps does, so it could not carry the default on its own. At 200 steps the ratio is
1.1856x, 15.3x the same-session A/A floor, and the 27.3 s is trunk time rather than per-step time.
Below the cap the route is unreachable by construction, and that is measured and not just argued:
off/on/off in one process per fold gives one CIF digest per size across all three arms at 298, 512
and 1024 residues -- including 1024, the cap boundary itself, which is the last length where the
flip has to change nothing. The chunk pick is also unchanged in every arm at every one of those
sizes, so the stock ladder still serves the call.

**Reach depends on the head count and the grid, not on the model.** The fused pair needs one query
chunk per core, so a card with fewer cores, or a model with more heads on the same card, serves
fewer lengths: 36 of 50 at 4 heads on 110 cores, 25 at 8 heads, 18 at 12. Boltz-2, BoltzGen and
Nesso-1 run their trunk at 4 heads and get the full reach. Sites that run triangle attention in
fp32 (`Fp32TriangleAttention`, and the `fp32_softmax` branch that reaches `_tri_att_sdpa_hifi`)
never consult this flag.

## `TT_BIO_SDPA_FUSED_PADDED`

Default: on.

Some token counts have no chunk size the fused triangle-attention kernel can split them into. 736
padded tokens is 23 tiles, a prime, so every dividing chunk is either one tile or the whole
sequence, and neither fits. Those calls fell to the stock attention, which re-reads the pair bias
once per row of the pair tensor. The fused kernel can also run a chunk that leaves a padded tail,
filling the tail with -inf exactly as the stock op does, and then reads the bias once per core.
This flag offers that pair once per call, right before the first stock rung, so a length that is
served fused today never reaches it.

**Speed: 2.16x on the attention op** at Protenix-v2's 730-token call on a Wormhole chip at
1000 MHz, 41.72 to 19.36 ms, measured per op. With the mask preload and one even key chunk the call
takes 15.45 ms on Wormhole and 6.91 ms on Blackhole (stock 21.42 ms). The fold-level number is under
`TT_BIO_ATOM_SUPERSET_WINDOW`, which was measured and graded together with this flag.

**Accuracy: not bit-exact**, because the chunking sets the online-softmax order. Against an fp32
evaluation of the same bf16 operands the padded pair reads rel_rms 0.0226 against the stock op's
0.0223. The fold-level grade is under `TT_BIO_ATOM_SUPERSET_WINDOW` (passed on both
architectures). `TT_BIO_SDPA_FUSED_PADDED=0` restores the stock rungs.

## `TT_BIO_SDPA_GRID_Q_CHUNK`

Default: on.

Scaled dot-product attention is computed in chunks of query rows, and ttnn hands one chunk to one
core. The chunk size tt-bio shipped was a fixed cap with no term for the card: an attention with few
heads produced fewer chunks than the card has cores and left most of the grid idle for the whole op.
This picks the widest chunk whose work still fills a single pass of the compute grid. The core count
comes from the device and the head count from the tensor, so no card and no model is named.

**Accuracy: identical.** The query axis partitions independent rows: each chunk computes its own
rows and nothing is combined across chunks. The softmax reduction order lives in the key axis, which
this does not touch. `torch.equal` and max abs 0.0 at every call site, and one CIF digest across all
84 timed folds of the three sessions below, at equal pLDDT.

**Speed: 1.0048x on the 512 aa Blackhole fold.** Two independent sessions on the shipped tree read
1.00496x (95 % CI [1.00048, 1.00635], same-session A/A floor [1.00075, 1.00393]) and 1.00479x (95 %
CI [1.00322, 1.00636], floor [0.99845, 1.00262]), 28 folds each, paired median over ABBA reps. At
the one call site it moves the op is **1.13x** (118 to 104 us, 20 paired reps a session). An earlier
session measured 1.00355x on a tree without the triangle fusions, where the same fold took 19.324 s
instead of 18.645 s.

**It moves one call site of two, and that is a property of the shapes.** On the 512 aa reference the
diffusion step's token attention goes from 256 query rows to 128 (64 work units on 110 cores where
the fixed cap gave 32) on all 4800 of its calls a fold. The atom attention's 32 query rows are a
single tile, so there is nothing to split, and all 1200 of its calls keep the shipped chunk. The
ratio is a Blackhole number and does not transport: the same rule is 1.3058x at the op on Wormhole,
because the win is occupancy and occupancy depends on the grid. Narrower chunks also re-read the
keys and values once more per chunk, 20.1 GB more traffic over the fold, which the idle cores more
than pay for here but would not on every card.

## `TT_BIO_SDPA_WIDE_K`

Default: on.

Triangle attention picks its SDPA `k_chunk` by searching downward from a 256 cap. The fused kernel
refuses any call whose `k_chunk` does not divide the padded sequence, so at a padded length whose
32-aligned divisors all sit above that cap, the kernel declines every call and the fold falls back
to the stock op on a mask padded out again. This flag offers the wider dividing chunks too, widest
first, with today's pick last.

**It only touches twenty padded lengths**, the ones whose shipped `k_chunk` fails to divide them:
288, 352, 416, 544, 608, 704, 736, 832, 864, 928, 992, 1056, 1088, 1184, 1216, 1248, 1312, 1376,
1472, 1504. Everywhere else the candidate list has one entry and the path is byte for byte the
default. Every model buckets its token axis to a multiple of 32 (`TOKEN_BUCKET`, with no per-model
exception), so any model whose triangle attention reaches this kernel can present all twenty.
OpenFold3, Boltz-2's affinity trunk, ESMFold2 and RFD3 never reach this SDPA and are unaffected
either way.

**Accuracy: not bit-exact, and this is the one flag where that is visible.** The wider chunk changes
the online-softmax reduction order. This path reproduces bit-exactly at a fixed seed, so unlike
`--fast` the change does not hide inside a nondeterminism floor: on a 686-residue chain it moves the
structure 0.060-0.146 A, against a 3.69-7.28 A spread between seeds of the same input, and pLDDT by
0.0001 against a seed-to-seed 0.0041. `TT_BIO_SDPA_WIDE_K=0` restores the old pick exactly, byte for
byte. Full envelope in [sdpa-wide-k-parity.md](sdpa-wide-k-parity.md).

**Speed: 1.27x-4.39x at the op where it fires**, measured on a Blackhole p150a with the arms
interleaved, and the ratio tracks the padded length rather than the model: 704 reads 3.41x at 4
heads, 2.45x at 8 and 3.51x at 12. The one fold-level arm that exists, Protenix-v2's trunk stage at
686 tokens, moved 120.0 s to 106.3 s, and it is deliberately not quoted as a figure: it recorded no
clock and no board class, and the parts run the same fold 1.19x apart. **It changes nothing at a
padded length the 256 cap already divides**, so 512, 768 and 1024 folds are byte for byte the
default with the flag on or off. Eight measured legs are `torch.equal` between arms, so their
0.955x-1.013x spread is the instrument's floor and every win above it is real.

Padded 1248 perturbs numerics for 1.0090x, inside that floor. It is left in rather than allow-listed
out: a hard-coded length list would be calibrated on one core grid, which is how an earlier layout
lever became a 0.62x loss on the other part.

## `TT_BIO_SOFTMAX_BW_FP32`

Default: on, training only.

Runs the softmax backward in fp32. On by default, and it only ever reaches a training tape:
inference never builds one, so a `predict` run is unaffected whatever this is set to.
`TT_BIO_SOFTMAX_BW_FP32=0` turns it off. `bindcraft2.predictor(exact=False)` also turns it off
for its own duration, because the BindCraft 2 gradient round was measured and graded with the
bf16 backward (`docs/bindcraft2.md`); setting the variable still wins there.

`dx = y (g - sum(g y) / sum(y))` is a cancellation. At a converged row `sum(g y) / sum(y)`
approaches `g`, the subtraction keeps only the low bits of two bf16 numbers, and the reduction
feeding it was the one reduction in `tt_bio/autograd.py` carrying no compute kernel config. With
this on, both operands are cast to fp32, the same expression runs through the same function, and
the result is cast back. The fp32 copies are freed at the end of each call.

It is what makes on-device OpenFold3 training accurate. The model-frame gradient reads 0.946x
the pre-registered accuracy bar with it on and 1.067x with it off on a p150a, and 0.997x against
2.168x on a p300c (`perf/of3t_p10default`, `perf/of3t_p10exact`). The fp32 copies do not
set the memory limit: 576 aa runs out of memory at the same allocation with it on and off.

`perf/of3t_p10exact/smbw32_off_is_main.py` asserts that the off path reaches `ttnn.sum` with
exactly the arguments the pre-flag backward used, so `=0` is the old behaviour and not an
approximation of it.


## `TT_BIO_SWIGLU_GATE_LEGACY`

Default: on for Blackhole, off for Wormhole. ESMFold2 only.

The gate of ESMFold2's pair transition, `silu(h1) * h2`, runs on ttnn's older binary multiply,
which applies the SiLU without re-initialising the op for every tile. It costs 0.101 ms per
32-row block at 512 residues instead of 0.144 ms, and folds 1.1 s faster on ESMFold2 and 0.7 s
faster on ESMFold2-Fast (p150a at 1350 MHz). ESMC's own language-model blocks keep the default
multiply: there it measured no faster and further from float32.

**Accuracy: moves, inside the bar.** The two multiplies round differently. On 11 complexes x 4
seeds on Blackhole, against the shipped normal set: ESMFold2 same-seed top-pose deviation median
0.35 A (seed spread 1.40 A), CA-lDDT -0.0027 [-0.0075, +0.0002]; ESMFold2-Fast CA-lDDT +0.0021,
TM-score +0.0010, docking success 24/44 in both arms. It has not been graded on Wormhole, so
Wormhole keeps the default multiply unless `TT_BIO_SWIGLU_GATE_LEGACY=1` is set.
`TT_BIO_SWIGLU_GATE_LEGACY=0` restores the default multiply on Blackhole.

## `TT_BIO_TOKEN_BUCKET`

Default: on.

Every model's token bucket answers to this, and the legacy per-model flags are ANDed with it, so `0` turns all of them off at once and the fold runs at the exact token count.

Off-lattice counts are slower. They are also what `docs/size-generality.md` asks for when checking that a size claim is a property of the model and not an artifact of the bucket lattice: a ceiling measured only at multiples of 32 cannot tell the two apart.

## `TT_BIO_TRANSITION_L1_ROWS`

Default: on, Blackhole only.

Every transition block splits its input into row blocks so the SwiGLU's intermediates fit in L1.
The height of that block was 16 rows everywhere, a number fitted on Wormhole. Blackhole has more L1
per core and more cores, and nothing ever revisited the height for it, so a 512-residue pair tensor
was cut into 32 blocks when its own budget allows 11.

The flag makes the height a function of the shape and the card instead of a constant: the tallest
block whose live bytes (the normalized input plus the SwiGLU's two halves, tile-padded) fit the
card's measured per-core L1 budget, floored at the height that ships today so nothing gets shorter.
On Blackhole the budget is 514,756 B per core. At the pair channel that works out to
`height x width = 24576`, which is 48 rows at 512 residues, 32 at 768 and 24 at 1024, and 16 at
1536, where the old constant already sat at the budget. Above that the flag does nothing at all.

It is one expression, not a table: the MSA track has a quarter of the pair track's channel and gets
its own taller block from the same budget, and a model with a wider channel gets a shorter one.
A fixed height cannot do this. 768 residues refuses 48 rows and 1024 refuses 28, so every constant
between 24 and 48 clashes on some size.

**Accuracy: identical on the shapes it was measured on, and inside the noise elsewhere.**
Byte-identical CIF at 298, 512, 768 and 1024 residues, both arms, on an 11x10 Blackhole p300c
(`perf/roof_transition_chunk_bh_ship/`). Digests `a8c6fd65f70f4418`, `45781db716ebf020`,
`9e1a1fdd392e0b4c`, `9a049ee58a5a0f7e`. Also byte-identical with the MSA depth axis at its full
1024 rows, where the rule gives the MSA track a 96-row block instead of 16.

Bit-exactness is not a property of every shape, though, and the page should not claim it is. On the
release gate's no-MSA prot leg the two arms differ: 7.2161 Å from the fp32 reference with the flag
on against 7.0511 Å with it off, a 0.165 Å move on a target whose arms both already sit 7 Å out.
That leg is a documented bf16 floor and its verdict does not change with the flag.

**Speed: 1.023-1.035x at 512 residues, 1.030x at 768, 1.013x at 1024.** Four paired reps per
measurement, the off arm run on both sides of the on arm so the session's own A/A floor comes out of
the same folds, one process and one card:

| size | off | on | saved | A/A floor |
|---|---|---|---|---|
| 512 | 15.270 s | 14.750 s | 0.519 s | 0.005 s |
| 512, second session | 15.217 s | 14.875 s | 0.342 s | 0.030 s |
| 768 | 31.733 s | 30.806 s | 0.927 s | 0.120 s |
| 1024 | 56.573 s | 55.825 s | 0.748 s | 0.078 s |

512 is quoted as a range on purpose. Both sessions clear their own floor by an order of magnitude
and they still disagree by 0.177 s, because an A/A floor bounds contention inside a session, not
where the session itself sits.

The saving does not shrink as the win per block does: 512 residues goes from 32 row blocks to 11 and
1024 from 64 to 43, but 1024 has four times as many blocks to remove.

**Which models it reaches.** Boltz-2, BoltzGen and OpenFold3, whose pair track is 128 channels
wide and whose MSA track is 64. Protenix-v2 (256) and OpenDDE (384) share the same transition block
but keep the height they ship today, because the budget was fitted at 128 and over-predicts above
it: unbounded, it kills every seed of OpenDDE's structure and abag legs and the release gate's
capacity leg with an L1 circular-buffer clash, all of which pass with the flag off. Getting the
wider channels in needs a budget measured at that channel, not this one extrapolated.

AF2-IG's transition is a different block (ReLU, not SwiGLU) and OpenFold3's diffusion conditioning
has its own unchunked copy; neither changes. Wormhole is untouched: there the same budget only ever
shortens the block, which is what it already did.

## `TT_BIO_TRIATT_B8`

Default: off.

Triangle attention's interior in `bfloat8_b`: the fused qkv+gate matmul writes the block format and
the fused SDPA reads it. The pair representation, the stored weights and every residual update stay
bf16, so the region rounds once on the way out and the accumulator never sees block float.

Enabling it is worth **+0.2020 s a fold at 512 residues** (1.01422x, on a p300c at a pinned
1350 MHz, measured against the rest of the shipping default) and costs **0.37848 Å against the
0.60 Å bar**, which is well inside the variation the sampler already produces between seeds.

**It is off because the output depends on the core grid.** Block float shares one exponent across a
block of values, and the block boundaries follow how the work is split across cores, so the same
input folded on two different grids gives two different structures. The release gate's `l1-budget`
arm fails on exactly that with the flag on and passes with it off. Turn it on per run if you want
the second and your results do not need to match across parts; `TT_BIO_TRIATT_B8=0` is the default
and the way back.

Unmeasured: 298 residues, and any combination with `TT_BIO_TRIATT_BIAS_B8`. The measurements and
the grid-dependence evidence are in `perf/c14_bfp8/compose_result.md`.

## `TT_BIO_TRIATT_BW_FUSED`

Default: on inside a BindCraft 2 round, off elsewhere.

Sends the BACKWARD of `autograd.triangle_attention` through a fused kernel that keeps the
attention scores in L1 and never writes them: 238.88 MB a call against the chunked-recompute
path's 9172.90 at 288 tokens. On a BindCraft 2 gradient round at 288 tokens it is served 108 times
a round and cuts the round's device seconds by 1.1398x.

Above 288 tokens the whole `[N, N]` float32 bias gradient no longer fits one core's L1, so on
Blackhole the kernel walks the query axis in chunks and keeps one chunk's rows of it. That serves
every call from 288 to 864 tokens (216 of 216 at 864, 432 of 432 at 544), bit-identical to the
whole-query kernel at 288, inside the gradient bar at every size. Measured on a p300c at AICLK
1350 against the chunked recompute: 1.17-1.32x a round at 544, 1.62-1.67x at 768, 1.44x at 800,
1.00x at 288. It moves no size ceiling. On Wormhole the chunked form has not been graded, so it
declines there above the size the whole query fits and the chunked recompute runs.

It only reaches a route that enters `autograd.triangle_attention` at all, which means the fused
SDPA or HiFi route. On the materialised path it fires zero times. Anything outside its shape gate
falls through to the chunked recompute rather than approximating, so the answer is the same
function at every shape it declines.

Outside a BindCraft 2 round it stays off. Graded at 1.0133-1.046x against a 1.1-1.2x bar on
dq/dk/dv/dbias, and 1.0511x on the composed round's float64 VJP against a 1.2x bar.
`TT_BIO_TRIATT_BW_FUSED=0` turns it off inside the round too.

## BindCraft 2 `memory=`

Not an environment variable: an argument of `bindcraft2.predictor` and
`bindcraft2.campaign_predictor`. Default `'auto'`.

It picks, per token axis, the cheapest of three ways to hold the Evoformer's activations between
the forward and the backward: `fast` (checkpoint each block), `lean` (also each residual step
inside a block, so every block's forward runs once more a round) and `offload` (`lean`, with the
pinned block inputs in host memory between forward and backward). `auto` keeps every fold that
fits in `fast` there and moves to a slower mode only where `fast` would refuse, from a measured
ladder per board: on a p150a it runs `fast` up to 672 tokens, `lean` from 704 to 1184 and `offload` from 1216 to 1536, and on
one Wormhole Galaxy chip it is what carries 544 to 864 tokens. The modes compute the same values: `lean` and `offload` are bit-identical to each
other and 0.0035 rel L2 from `fast`. On Wormhole, `lean` costs 10.6 % a round at a fixed axis and
`offload` rounds run 3.3-4.4x the 512-token `fast` round at 768 to 864 tokens, AICLK 1000. 896
refuses before the first round.

`memory='fast'` turns the slower modes off: a fold too large for `fast` then refuses instead of
running slower. Full measurements:
[docs/bindcraft2.md](bindcraft2.md#large-complexes-the-memory-modes).

## `TT_BIO_TRIATT_DIVIDING_K`

Default: on.

The fused HiFi triangle attention builds its k ladder from chunk widths that divide the padded
length. When none of the shipped widths divides it, the route declines every rung and the fold
falls back to the materialised fp32 softmax. This flag derives the ladder from the divisors
instead, so a legal k exists at those lengths.

It only ever adds a rung where the route serves nothing today, so no length that folds on the
fused path now can have its pick moved. Replayed over all 48 tile-aligned lengths from 32 to 1536
at `openfold3.trunk`, ten serve nothing and this opens exactly one of them: 832. OpenFold3 now
buckets its pair axis to 32, so the other 32 * p lengths are reachable too;
`TT_BIO_TRIATT_HIFI_PAD_UP` serves those.

**Speed: 1.6351x on OpenFold3 at 832 tokens**, +50.999 s. Arms interleaved in one process on a
p300c, AICLK sampled during every leg at 1350 MHz, against an A/A floor of 1.306 s. The effect is
39x that floor.

**Accuracy at 832**, on tiled CDK2 at MSA depth 513, where OpenFold3 is confident (pLDDT 0.806).
CA RMSD, Kabsch, float64, over 832 CA:

| arm | CA RMSD |
| --- | --- |
| control, same arm rerun | 0.000000 A |
| this flag | 0.450148 A |
| a different seed | 1.974757 A |
| flag and seed together | 1.948630 A |

The move is inside the 0.60 A bar and 4.4x smaller than re-seeding, and both confidence heads
move the favourable way (+0.000551 pLDDT, +0.000647 pTM). At 288, the other length anyone has run,
pair rel_l2 against a float64 reference improves 0.021702 to 0.018661.

`TT_BIO_TRIATT_DIVIDING_K=0` is the way back, read live rather than at import so one process can
A/B both arms.

## `TT_BIO_TOK_MIN_MM_BH`

Default: off, opt-in (Blackhole only).

RFD4's token-track linears run on a per-shape block table (`tok_min_mm`). When enabled with
`TT_BIO_TOK_MIN_MM_BH=1`, Blackhole takes its own measured fp32-accumulation override table
(`keepacc`) instead of the Wormhole blocks.

It stays off by default because both `p150a` (`qb1`) and `p300c` (`qb2`) report a `(11, 10)` grid,
and on the merged landing tree `keepacc` lost to the Wormhole block table at 256 tokens `b32 l16`
on both boards (`-0.46%` on `qb2` at 1275-1281 MHz, `-0.70%` clock-scaled / `-1.07%` dps on `qb1`
at 1325-1343 MHz) and tied or lost at 128 tokens `b64` (`-1.12%` on `qb2`, `-0.02%` device time
on `qb1`). The binder grade passed on the landing tree against the Wormhole block table (n=64 an
arm, `qb2` card 2, `Rg` KS `d=0.109 p=0.838`, median shift `-0.003 A`).

`TT_BIO_TOK_MIN_MM_BH=1` opts in for measurement.

An earlier version of the table also let these matmuls accumulate in half precision. That version
failed the binder grade (radius of gyration KS `p=0.0038`) and is not what ships;
`TT_BIO_TOK_MIN_MM_BH_KEEPACC=0` is the way to ask for it, and it is for measurement only.

## `TT_BIO_TRIATT_FUSED_QKVG`

Default: on.

A triangle attention's query, key, value and gate projections all read the same normed pair tensor,
and the two matrix multiplies that produce them each read all of it: 67.1 MB at 512 residues, twice
per attention. Concatenating the gate's weight onto the qkv weight makes the four results four
output chunks of one pass, and the second read never happens.

**Accuracy: identical.** Every output tile is its own contraction over the whole contraction axis in
both forms, so which buffer a tile lands in cannot change its value. Measured rather than argued:
`torch.equal` at max abs 0.0 on the block outputs (`perf/b2z2_byte_round2/probe_opclass.py`), with
negative controls that move the block by 1.74 and 0.49. The 512, 640, 1024 and 1536 residue folds of
`perf/b2z2_size_ladder/` write byte-identical structures with the flag on and off.

**Speed:** this flag, `TT_BIO_TRIATT_FUSED_QKVGB` and `TT_BIO_TRIMUL_FUSED_GOUT` together are **1.01573x on the Blackhole benchmark cell**
(19.336 s to 19.0375 s, eight folds per arm interleaved ABBA, all eight pairs positive, worst-case
A/A floor 1.00805x, `perf/b2z2_trunk_ship/cell_512_qb2_c0.json`) and 1.02648x on a Wormhole fold. A
second session on the same box and fixture read 1.01947x over twelve folds against a floor of
1.01075x (`perf/b2z2_trunk_ship/cell_512_guard_benchlock_clean.json`); the number quoted here is the
lower of the two.
On the pairformer block alone, where the reads are, they are 1.05106x. This flag is the smallest of
the three on its own and does not separate from the floor of a single fold.

tt-bio asks for the fused pass only where it declines to exactly what the separate calls would have
declined to: one tile per head, no zero padding in the head channels, the same weight dtype, and no
bias on the gate or the output projection. A model that biases either keeps the separate
projections. No model name appears in the condition.

## `TT_BIO_TRIATT_FUSED_QKVGB`

Default: on.

The pair-bias projection is the third reader of that same normed tensor, one tile wide against the
other four's four. This flag puts it in the pass as well, so the tensor is read once per triangle
attention instead of three times. It needs `TT_BIO_TRIATT_FUSED_QKVG`; with that off it does
nothing.

**Accuracy: identical.** One detail matters for reproducing the shipped numbers: the bias
weight is taken back off the device rather than rebuilt, because it has already been scaled there in
bfloat16, and scaling in float32 and converting afterwards rounds differently. bfloat16 to float and
back is exact, so the fused form carries the same bits.

**One shape is declined to keep it that way: chains that fit in a single tile.** The tile-level
argument the other two flags rest on does not carry this one all the way down. The bias projection is
one tile wide against the other four's four, so adding it widens the fused result, and on a small
enough target that changes how the multiply is split across cores and therefore the order its partial
sums are added. Measured, not argued. Synthetic chains folded with this flag as the only difference
(`perf/b2z2_trunk_ship/qkvgb_boundary.json`) are byte-identical at 48, 64, 96 and 112 residues and
differ at 32; `trpcage_no_msa` at 20 residues differs too, and
`perf/b2z2_trunk_ship/trpcage_pairs.json` puts that change on this flag alone, the other two
reproducing the flags-off structure exactly. `prot_no_msa` at 117, `hsa_no_msa` at 585 and the 512 to
1536 residue ladder are all clean. A chain of 32 residues or fewer occupies one tile on the token
axis and 48 pads to two, so the fused pass declines whenever either axis of the pair tensor is a
single tile, and the bias projection runs where it always ran.

With that guard the flag is bit-identical at every length: 20, 32, 48 and 64 residues all write
byte-identical structures with the three flags on and off
(`perf/b2z2_trunk_ship/qkvgb_guard_verify.json`). It costs nothing, because a chain that short is not
a performance case. It declines nothing at the sizes that matter: 560 fused calls served per fold at
512, 1024 and 1536 residues, with the same structure digests the tree wrote before the guard existed
(`perf/b2z2_trunk_ship/cell_512_guard_qb2_c0.json`,
`perf/b2z2_size_ladder/out/ladder_guard_bh_c0.json`).

**Speed:** the largest of the three. 1.02491x on the pairformer block by itself.

## `TT_BIO_TRIATT_QK_MASK_PRELOAD`

Default: on.

The fused triangle-attention kernel adds the pair bias to the scores in a separate pass over the
score block, after the QK^T matmul has written it. With this flag the kernel copies the bias tiles
into the destination registers first and lets the matmul accumulate onto them, so the scores are
written once with the bias already in. That pass cost 1.17 ms of a 6.55 ms op in an ablation. Only
the persistent-mask kernel uses it, and only where the add would run on every key chunk.

**Accuracy: not bit-exact.** The score plus bias is rounded once instead of twice. Graded on the
fold together with the other attention flags, see `TT_BIO_ATOM_SUPERSET_WINDOW`.

**Speed:** 8-11 % on the triangle-attention op on Wormhole at every length measured (736 tokens:
17.17 to 15.85 ms at 1000 MHz); nothing measurable on Blackhole (6.85 vs 6.83 ms).

## `TT_BIO_TRIMUL_GIN_RAGGED`

Default: on for Wormhole, off for Blackhole until it is graded there.

AF2's triangle multiplication has a biased input projection and a pair grid that is not a whole
number of tiles (195 tokens for AF2-IG). This flag runs the projection, its gate and the channel move
as one kernel per channel chunk instead of a biased matmul followed by two gated moves. It only
applies in normal mode on such grids, so models that pad their token axis to 32 never take it.

**Speed:** AF2-IG on one Wormhole chip, 5.04 to 4.77 s per complex (12 folds per arm, with a
trailing control arm).

**Accuracy: moves, far inside the bar.** The bias is added in fp32 before the result is packed.
Across three PD-L1 complexes ipTM moves by at most 0.002 and pLDDT by at most 0.0005.

## `TT_BIO_TRIMUL_PER_CHANNEL`

Default: on, up to 256 tokens, on both Wormhole and Blackhole.

At up to 8 sequence tiles (256 tokens) the triangle multiplication's channel product gives every
core a single output tile and loops it over all channels, which leaves part of the chip idle. This
flag gives each core whole channels instead. The K blocking is unchanged, so the output is
bit-identical. If the larger blocks do not fit beside what is already in L1, that length falls back
to the old plan.

**Speed:** the product at 195 tokens takes a quarter of the time (0.40 to 0.10 ms per 64-channel
chunk). AF2-IG on one Wormhole chip, 4.65 to 4.45 s per complex at 1000 MHz.
On Blackhole the 128-channel product at 224 tokens drops from 0.25 to 0.11 ms. At 288 and 320
tokens it is no faster there, so the default stops at 256; `TT_BIO_TRIMUL_PER_CHANNEL=1` takes it
wherever it fits.

**Accuracy: identical.** Same coordinates, bit for bit, on three PD-L1 complexes.

## `TT_BIO_TRIMUL_FUSED_GOUT`

Default: on.

A triangle multiplication reads its normed input twice: once for the four-way input projection and
once for the output gate at the tail, with no write in between. Concatenating the gate's weight onto
the input projection's makes the gate a second destination of one pass.

**Accuracy: identical.** Same tile-level argument as `TT_BIO_TRIATT_FUSED_QKVG`, and the same `torch.equal` at max abs 0.0
at the production shape. The op class does change, so it was measured and not assumed.

**Speed:** 1.01080x on the pairformer block by itself.

**It switches itself off on large targets, and that is not a failure.** Above roughly 1024 residues
the input projection runs a multi-iteration channel loop, which would recompute the gate once per
iteration, so the fused form declines and the tail runs the projection it always ran. The structure
is byte-identical either way, verified at 1536 residues where the gate declines all 560 calls. It
also declines under `--fast`, on row-blocked norms, on an L1 channel path, and where the output gate
carries a bias.

### What the three fused-read flags cost in memory

A fused pass holds a wider weight and a wider result, so peak device memory rises. Measured with all
three on against all three off, one Blackhole processor of a p300c, `cdk2x2` at four sizes
(`perf/b2z2_size_ladder/out/ladder_bh_c2.json`):

| residues | peak, off | peak, on | delta |
|---|---|---|---|
| 512 | 1.678 GiB | 1.875 GiB | +11.7 % |
| 640 | 2.090 GiB | 2.264 GiB | +8.3 % |
| 1024 | 3.473 GiB | 3.918 GiB | +12.8 % |
| 1536 | 5.694 GiB | 7.259 GiB | +27.5 % |

The 1536 row is the two triangle-attention flags on their own, because the trimul gate has already
declined every call by then. The 1024 and 1536 sizes were re-run after the single-tile guard landed
(`perf/b2z2_size_ladder/out/ladder_guard_bh_c0.json`): same digests, same engagement, peak within
0.8 percentage points of the table. No size refused an allocation: 7.26 GiB is 22.8 % of the 31.87 GiB
part, and the smallest largest-contiguous free block per bank at the high-water mark is 3013 MiB
with the flags on against 3157 MiB without them.

## `TT_BIO_TRIATT_GATE_EPILOGUE`

Default: off.

Triangle attention ends with `o * sigmoid(g)`, and that multiply is its own op: it re-reads the
attention output and the gate from DRAM and writes the product back, 268.4 MB a Pairformer block,
3.34 % of the block's 8046.8 MB. Both operands first exist together inside the fused SDPA kernel, so
this flag folds the sigmoid and the multiply into that kernel's pack stage and deletes the op. The
gate's own producer cannot host it: `TT_BIO_TRIATT_FUSED_QKVG` writes q, k, v and the gate out of one
matmul, so an epilogue there would multiply by a tensor its own output is an input to.

**Accuracy: bit-exact either way.** `torch.equal` at max absolute difference 0.0 at the op, and over
a whole Pairformer block with its zero-initialised output projections refilled
(`perf/roof_gate_epilogue/block_ab_gated_512_qb2_c2.json`). At the fold, Boltz-2 at 298 and 512
residues writes byte-identical mmCIF with the flag on and off, 560 of 560 triangle-attention calls
served gated at each size with zero declines, and all-atom Kabsch reads 0.000000 Å against the 0.60 Å
bar. A configuration the gated kernel's CB set does not fit is declined and falls back to the
separate multiply, which is the same arithmetic in the same order.

**Speed: 0.99737x on the Pairformer block on Blackhole, which is why it is off.** One Blackhole
processor of a p300c, 512 residues, 11x10 grid, arms interleaved, 7 reps: 50.634 ms base against
50.768 ms gated, on a same-arm floor of 0.110 %. The op-level pair reads the other way and does not
carry: SDPA plus the separate multiply is 3.0202 ms against 3.0130 ms fused, a 0.24 % gain on a
0.089 % floor (`op_ab_gated_512_qb2_c2.json`). The block is the number that decides, and it is a
small loss.

**The bytes were not the cost.** The multiply this deletes already runs at 348.0 GB/s, 82 % of the
424.7 GB/s measured Blackhole DRAM roof, so there is little bandwidth left to recover. The sigmoid is
not free wherever it goes: bolted onto the multiply it costs 0.286 ms, and moved into the SDPA
kernel's reader it costs 0.851 ms against the 0.906 ms the deleted multiply was worth
(`sig_cost_512_qb2_c2.json`). A byte-count prediction scaled from the Wormhole ablation said 1.0132x
on Blackhole; the measurement came back below 1.0.

**Wormhole is not measured, and the arithmetic points the other way there.** Eliding the same two
multiplies on a Wormhole Galaxy card is worth 1.03200x a block, 1.0211x once the host kernel is
charged the 67.1 MB read it gains (`block_ablate_512_whglx_c2.json`). Wormhole's measured DRAM roof
is 227.5 GB/s against Blackhole's 424.7, so the deleted bytes are worth roughly 1.9x more there. The
block A/B has not been run on Wormhole with the kernel built, so the flag ships off on every card.
`perf/roof_gate_epilogue/FINDINGS.md` has the full record.

## `TT_BIO_TRIATT_HIFI_PAD_UP`

Default: on, with 2 tiles of headroom.

The fused HiFi triangle attention needs a q chunk and a k chunk that both divide the padded
sequence length and both fit L1. At a padded length of 32 x p for a prime p there is no such pair,
so the route declines every call and the fold falls back to the materialised fp32 softmax, which
holds the whole score tensor. On a Blackhole p150a that is the difference between a 544-token
BindCraft 2 round at 13.00 GB and 45.33 s and the same round at 25.75 GB and 67.27 s, and at 608
tokens the fallback is refused outright with 4.1 GB free.

This flag pads the sequence axis up to the next length that does serve, masks the added keys with
the same bias the ragged tail already uses and slices the rows back. It is the same attention over
the same keys: the added keys enter the softmax at the mask value and contribute nothing. It fires
only where the native ladder declines, only where the axis is already a tile multiple, and only
with a real bias to mask with. The value is how many 32-wide tiles it may add, so `2` allows
608 -> 640 and `0` turns it off.

**It is not BindCraft 2 only.** The function it sits in is the triangle attention every model in
the repo shares, and OpenFold3's trunk takes the fused HiFi route by default, so the pad-up serves
OpenFold3 too. Counted in the process that folds: at 544 and at 608 residues all **384** of
OpenFold3's trunk calls serve through the pad-up, and all 384 decline with the flag at 0.

**Boltz-2 is untouched, and structurally rather than luckily.** It reaches the fused arm only
behind `BOLTZ2_FP32_SOFTMAX`, which is off by default, and its counters read served 0 and declined
0 in the worker as well as in the parent at both 544 and 608, so the arm is never offered a call
at all rather than being offered one and refusing. On OpenFold3's trunk shape the route
changes at 9 lengths from 64 to 1536: 544, 608, 736, 928, 992, 1184, 1312, 1376 and 1504, the
32 x p lengths with p prime from 17 to 47. Every other length takes the same config either way.

**Accuracy, graded twice.** Against a torch float64 reference forward and VJP at heads 4 and
head_dim 32, which is the per-call shape both BindCraft 2 and OpenFold3 present, a padded rung's
relative L2 equals its natively-serving neighbour's to four decimals: 544 padded to 576 reads
0.02162 against 576 native's 0.02162, and 608 padded to 640 reads 0.02189 against 640 native's
0.02198. What is left is the kernel's own bf16 error, not the pad.

And on the structure OpenFold3 delivers, on human serum albumin at 585 residues, a 608 axis and an
MSA 1000 sequences deep where the model is confident (pLDDT 0.909). Superposed CA-RMSD over all
585 CA:

| pair | CA RMSD |
| --- | --- |
| this flag on against off, seed 1 | 0.029800 A |
| this flag on against off, seed 2 | 0.031200 A |
| a different seed, same arm | 0.832600 to 1.159100 A |

The arm swap is 20x inside the 0.60 A bar and 28x smaller than the smallest move re-seeding makes
on the same input, and it reproduces at a second seed to within 0.0014 A. pLDDT moves 0.909254 to
0.909316 between the arms, against 0.909254 to 0.913107 across three seeds of one arm.

**Speed: 1.30x on OpenFold3 at 608 tokens**, 66.5 and 68.4 s on against 86.6 and 88.7 s off, warm,
one fold at a time on a Blackhole p150a with the AICLK sampled from sysfs during every fold at a
median and maximum of 1350 MHz. The trunk phase alone is 21 s against 27 to 29 s. On BindCraft 2 it
is what raises the supported ceiling from 576 to 864 tokens; see
[docs/bindcraft2.md](bindcraft2.md). `perf/b2p_ship/hsa_ab/README.md` carries the OpenFold3 record,
one JSON per pid.

On a p300c chip the same comparison reads 1.548x at 544 (40.06 s against 25.88 s) and 1.642x at
608 (54.75 s against 33.34 s), AICLK median 1350 MHz on every leg, with the structure moving
0.0236 A at seed 0; `perf/b2p_padup/` carries it.

**One chip of a Wormhole Galaxy is not helped.** The forward serves 544 and 608 there with the
pad-up on, and 544 then refuses in the Evoformer backward instead, where the L1 gate is a size gate
rather than a divisor gate, so padding asks for more L1 and not less.

`TT_BIO_TRIATT_HIFI_PAD_UP=0` is the way back.

## `TT_BIO_TRIATT_NARROW_Q_FALLBACK`

Default: on.

Triangle attention's fused kernel hoists its mask fill, and one precondition is that the q_chunk
divides the padded length. When it does not, the call does not merely pay for the padding: it
declines the fused path and drops to the stock op. The production pick is a fixed 256, so any
padded length that is not a multiple of 256 is exposed. This flag offers the dividing chunks below
256 before falling back to the one that pads.

It is bounded to chunks of 128 and up, and that bound is the reason it ships on. The kernel
re-reads all of K and V once per q chunk, so a narrow chunk trades re-reads for keeping the fused
path. Every narrower candidate fits L1, so the widest offered one always wins, and how wide that
is comes down to the arithmetic of the padded length. Across the 37 tile-aligned lengths from 256
to 1536, twenty of them have no divisor near 256 and would fall to a chunk re-reading K and V
2.7x to 8x more. A padded 1184 is 32x37, whose only narrower divisor is 32. The bound declines all
of those, so they behave exactly as they did before, and it admits the lengths whose fallback sits
close to the shipped pick.

**Speed: 1.1005x on RoseTTAFold3 at 896 residues**, 104.00 s to 94.50 s, +9.5000 s. Two
interleaved pairs on a p300c, both arm orders, board-pair sibling card verified idle, AICLK
sampled during every leg at 1200 MHz or above, against an A/A floor of 0.635 %. The effect is
15.83x that floor and the arms do not overlap.

**Accuracy.** On RoseTTAFold3 it is bit for bit: one mmCIF digest across 12 legs at 896 residues
and 6 at 1088, both arms. The chunk width splits output rows and the online softmax reduces over
the key axis, so the attention itself rounds the same. On OpenBind it is not, because the
narrower chunk leaves enough L1 for one more call to take the persistent-mask kernel, which rounds
differently. On aminopeptidase N (PDB 3B34, 891 residues, padded to 896) at default settings over
three seeds, the flag moves the structure 0.061 to 0.081 A, under the 0.60 A bar and 11x under
the smallest seed-to-seed distance (0.82 A). Distance to the deposited structure changes by
-0.0001 A on average (0.60 to 0.79 A either way). `perf/land_standing/narrowq_openbind_pepn.md`
has the table.

Two models change output at 896 residues: RoseTTAFold3, which gets the speedup, and OpenBind,
which gets the precision change above. A size-ladder census with only this flag flipped leaves
Protenix-v2 at 896 and OpenBind at 640 identical. At 1088 the bound makes the flag a no-op.

`TT_BIO_TRIATT_NARROW_Q_FALLBACK=0` is the way back.

## `TT_BIO_TRIATT_SDPA_HIFI_AB`

Default: on for `openfold3.trunk`, off at every other site.

Triangle attention has two routes on Blackhole: a materialised chain that takes its softmax in
fp32, and the fused SDPA kernel. This one picks the fused kernel at HiFi4 with `math_approx` off
and `fp32_dest_acc` on, spanning the whole key length in a single k chunk so each row reduces in
the order the torch reference uses.

Per site rather than global, because the four OpenFold3 sites do not agree. The trunk alone scores
0.396 A closer to the deposited structure than the incumbent route; all four together land 0.676 A
further out. So the trunk ships on and msa, template and confidence ship off. Boltz-2
(`boltz2.trunk`) and RoseTTAFold3 (`rf3.tri_att`) build the same block and are untouched.

**Speed.** OpenFold3 at 512 residues: 34.138 s to 22.574 s, 1.5123x, on a p300c with the AICLK
sampled during every leg at a median of 1350 MHz, six legs interleaved in one process on one device
open, against A/A floors of 0.888 and 0.950 s. The win grows with length, 57.946 s to 33.501 s at
640 residues. Firing was counted rather than assumed on every leg: 384 calls served, 0 declined, 0
below the length floor.

**Accuracy.** Not bit-exact, and scored as a distribution against a distribution, because a single
pair of folds cannot separate a route change from a seed. At 298 residues over three matched seeds
the structure moves 2.5805 / 7.7510 / 8.0075 A CA against a six-pair main-against-main seed floor
of 5.2283 / 7.7276 / 9.7768 A: the median is exactly 1.00x the floor median and the worst case is
0.82x its maximum, so the route stays inside the variation re-seeding already produces. pLDDT moves
the same way, 0.50319 to 0.56667. The reduction order is what clears that bar. The same route
without it sits at 1.61x the floor median, which is why the two ship together.

**Where it does nothing.** The kernel declines what it cannot fit. At 1088 residues on a p300c it
declines all seven attempts, five on fill preconditions and two on the L1 budget, and the fold is
byte-identical to the incumbent route down to the CIF sha256. At 1024 it serves 384 and declines 5.
Both sizes fold with the backbone intact, 0 breaks and a CA-CA median of 3.77-3.81 A. Below 256
residues the kernel declines every call, so short targets are unaffected, including the release
gate 117-residue fixture: that arm is a no-regression result and not evidence for this route.

## `TT_BIO_TRIMUL_GP_BANK_SPLIT`

Default: on.

A triangle multiplication projects its gates and its values in one matmul, four column quarters
wide. The channel move that consumes that projection reads a value slice and its own gate slice back
to back and waits on both, and the slice offset is what picks the DRAM bank a read lands on.
Ordering the quarters by role, both gates and then both values, puts the two reads of every such
pair 8 tiles apart at the production width, and on Blackhole's 8 DRAM banks 8 tiles apart is the
same bank twice, so the pair serialises. This flag interleaves the roles instead and the pair lands
4 banks apart.

**Accuracy: identical.** The flag permutes which column a value is written to and read from and
changes no arithmetic, so the bar here is equality and not a band. `perf/k10_b1_permute/b1_equiv.py`
gets `torch.equal` on both triangle multiplications at 298, 320, 512 and 640 residues and at both
slice widths, 8 cells of 8, with a negative control that reads the new layout at the old offsets and
is required to differ. At the fold, one CIF digest across all sixteen folds of both arms at 512
residues (`2bc758a1fb24ef30`, pLDDT 0.864509) and one across all sixteen at 298 residues
(`de5d77b220e32a7a`, pLDDT 0.90916).

**Speed: 1.02287x on the fold** at 512 residues (17.7365 s to 17.3400 s, eight folds per arm
interleaved ABBA, all eight pairs positive), 1.5146x on the channel move itself.

It costs nothing at runtime: the weight is laid out once at load, and the reader takes the slice
offsets as arguments it was already taking.

**The gain is Blackhole's.** Wormhole has 12 DRAM banks, so the pair was never congruent there and
there is nothing to recover; the reorder is free on both. The same is true wherever the projection
runs a narrow slice, at 298 residues among others: the pair is two tiles apart in either order, and
those sizes read flat.

## `TT_BIO_TRIMUL_MASK_AFTER_MOVE`

Default: on.

Masking before the channel move puts a masked tensor in front of the fused reader, which cannot address it. Masking after the move is the same arithmetic and leaves the reader a shape it can take, so this is what lets `TT_BIO_REBLOCK_PERMUTE_GATED` reach a masked trimul at all.

**Accuracy: bit for bit.**

## `TT_BIO_TRIMUL_MASK_L1`

Default: on.

The triangle multiplication masks its pair input before the contraction. The mask is `[1, 1, L, L]`
against a `[1, C, L, L]` chunk, so the multiply broadcasts it along the channel axis, and a
broadcast operand is read once per channel block rather than once. This flag puts the mask in L1,
where those re-reads cost no DRAM traffic.

It is the best ratio of the two: the mask is 0.52 MB, and moving that much on chip removes a whole
pair tensor's worth of DRAM reads. It fits at every size tested, 298 through 1024 aa, so unlike
`TT_BIO_RESIDUAL_L1` it does not go dark on large targets.

**Accuracy: identical**, on the same evidence as [`TT_BIO_RESIDUAL_L1`](#tt_bio_residual_l1): `torch.equal` at the op with a
control that fires, and one digest per size at the fold.

**Speed: 1.01492x on the trunk, taken with `TT_BIO_RESIDUAL_L1`.** The two flags place three
tensors in the same block, so they were measured together rather than multiplied together. Eight
folds an arm at 512 aa, interleaved ABBA in one process on an idle box: the Pairformer block wall
goes 9.5479 s to 9.4087 s, all eight paired ratios positive, against a same-arm floor of 1.0042x.

On the whole fold that is **17.736 s to 17.6325 s, 0.1035 s, 1.00748x**. Read the block number
rather than this one. The levers act only in the trunk, the fold wall is dominated by 200
diffusion steps they never touch, and the fold wall's own same-arm floor at this size is 1.01483x,
which is wider than the effect. All eight paired folds still came out positive, so the direction
is not in doubt; the size of it is better read where it happens.

## `TT_BIO_TRIMUL_MM_TRANSPOSE`

Default: on.

A triangle multiplication moves its channels to the batch axis before the per-channel matmul, and
exactly one of the two operands wants the sequence axes the other way round. That cost a separate
transpose of a whole moved chunk, 67.1 MB at 512 residues, once per call. `ttnn.matmul` takes the
transpose itself through `transpose_a` / `transpose_b`, so the flag hands it over and the separate
op disappears.

**Accuracy: identical.** The structure digest is unchanged at 298 and 512 residues, and the matmul
is `torch.equal` at max abs 0.0 against transpose-then-matmul at the production shape on both
operands.

**Speed:** 1.00613x on the fold at 512 residues. The matmul itself gets slightly slower, because it
re-reads the operand tile-transposed; what goes is the whole extra program and 134.7 MB of
allocation per pairformer block.

**Smaller targets take it too, and there it is an op-level win.** A target small enough to keep the
moved chunk in L1 never had a separate transpose to delete: the channel move and the sequence swap
were one permute. Handing the swap to the matmul leaves only the channel move, which the
hand-written reblock kernel can do. At the 298-residue shape that is 0.3824 to 0.3486 ms with a
transposed second operand and 0.3684 to 0.3463 ms with a transposed first one, median of seven warm
calls, `torch.equal` at max abs 0.0 on both (`perf/util_op_deletes/mm_transpose_l1.json`). Across
the 2240 calls a 298-residue fold makes that is about 0.063 s, under what a fold A/B can resolve, so
it is quoted at the op and not at the wall. The structure does not move: `0cf1b879dca3c0d5` at
pLDDT 0.913091 in both arms.

**It switches itself off under `--fast`, and that is not a failure.** `--fast` hands the matmul
bfloat8_b operands, and a block-float tile shares one exponent per face, so transposing inside the
matmul re-quantises where transposing beforehand does not. It is worth 1.0868x there, but it stops
being an exact relayout, so it is declined rather than taken.

## `TT_BIO_TRIMUL_TAIL_F1`

Default: on.

The tail of a triangle multiplication is three ops over the same tensor: an output projection, a gate projection and the gate multiply. One kernel does all three.

**Accuracy: bit for bit**, `torch.equal` at 14 shapes from 32 to 1024 residues.

**Speed: 512 residues in 31.994 s against 32.329 s.** ESMFold2 and Protenix-v2 fire it. Boltz-2, OpenDDE and OpenFold3 never reach it, because their triangle multiplications are not 8 tiles deep and the kernel declines rather than running a shape it was not built for.

## `TT_BIO_TRIMUL_TAIL_F1_L1_OUT`

Default: on.

`TT_BIO_TRIMUL_TAIL_F1` above writes a product the gate multiply reads straight back. With that product in DRAM the fused tail adds a round trip at a 128-channel pair track instead of deleting one, so the fusion only pays once its output stays on chip.

**Accuracy: bit for bit.**

## `TT_BIO_UNFUSED_SILU`

Default: off.

`Transition` is the engine's shared SwiGLU block. Its first matmul can apply silu as a fused
activation, and on Blackhole that costs more than running silu as a separate op afterwards: 174.0
us per call against 83.7 us at the 298 aa pair shape. The fused path runs silu at half the rate the
standalone op reaches, so unfusing pays a full extra round trip through L1 and still wins. The
penalty is specific to silu. A fused relu costs 2.4 us more than its standalone form and a fused
gelu 141.3 us more, and the gap holds across eight matmul program configs.

**This one is off, and it is held off on accuracy rather than on speed.** Turning it on costs
Protenix-v2 0.05088 and 0.07210 CA-lDDT per domain against the experimental 1HCL on cdk2x2_512,
with the two arms fully rank-separated over four seeds: the worst flag-off fold scores 0.03905 and
0.05107 above the best flag-on one. Protenix-v2 also loses 1.11 A and 1.19 A of CA-RMSD against
1HCL. Boltz-2 (-0.00091 / -0.00265 over four seeds) and OpenFold3 (-0.01238 / -0.00251 over two)
are clean on the same fixture, so a Boltz-2-only screen clears this lever and Protenix-v2 does not.
Nor does a structural seed-floor reading see it: Protenix-v2 scatters widely on that fixture while
landing at the same quality every time, so only the comparison against the experimental answer
separates the arms. Do not reopen without a Protenix-v2 CA-lDDT-vs-1HCL re-score on the
configuration you want to ship.

**Speed, if you turn it on anyway: +0.2336 s at 512 aa** (95 % CI [+0.1024, +0.3648]) paired over
five interleaved reps at a forced 1350 MHz, against the same session's paired A/A floor of
+0.0324 s +/- 0.1087.

**It is also not bit-identical.** Unfusing applies silu to the bf16-packed matmul output instead of
to the fp32 accumulator, so a structure moves. On Boltz-2 that movement is small: with
`TT_BIO_DIT_COND_HOIST` the pair deviates 0.25705 A all-atom at 298 aa, inside that fixture's
0.35 A band and 0.321x its own seed floor. That reading is exactly the screen the Protenix-v2
result above proves blind, which is why it does not clear the flag.

Scope, because the flag's name does not say it: every model that builds `Transition` inherits this
default. That is Boltz-2, Protenix, OpenFold3's MSA embedder, and the pairformer and MSA stacks.
OpenFold3's diffusion stack has its own SwiGLU transition and AF2 its own ReLU transition, and
neither reads this flag.

## `TT_PROTENIX_CONF_DEVICE`

Default: on. `TT_PROTENIX_CONF_DEVICE=0` runs the heads on the host.

The sample-invariant pair base is built once on device and only the pae/pde/pLDDT logits come back, so per sample the host uploads coordinates rather than a pair tensor. On a many-sample run that is most of the confidence head's host time.

It matches the host path: on a 730-token Protenix-v2 fold on Wormhole every sample's pLDDT agrees to 1e-4 and pTM and ipTM to 2e-4, and a warm fold is 16 s shorter (368 against 384 s at 1000 MHz). On the 11-complex benchmark set at four seeds each, per-complex pLDDT moves by at most 0.003 and docking success is unchanged (33 of 44 both ways). Coordinates do not change either way. OpenDDE graded the same way: coordinates unchanged, CA-lDDT +0.0009 and docking success 25 to 26 of 44, and a warm 256-residue fold is 3.3 s shorter (81.5 against 84.8 s).

It feature-detects the ops it needs and stays off on a ttnn that lacks one, so setting it on an older runtime is a no-op rather than a crash.

## Idle host threads when a box is full

Not a flag of ours. `OMP_WAIT_POLICY`, `GOMP_SPINCOUNT` and `KMP_BLOCKTIME` are OpenMP's own, and
tt-bio fills them in for the per-card workers it spawns when, and only when, each worker is down to
two host threads. Set any of the three yourself and tt-bio leaves all three alone: they are one
setting spelled three ways, and `GOMP_SPINCOUNT=0` beside your `OMP_WAIT_POLICY=ACTIVE` would undo
it through the back door.

This covers every path that spawns one worker per card: `predict` across queued targets, ESMC
embeddings, and a BoltzGen design fanned out over a box of chips. They all take their worker
environment from one place, so the rule and the thread cap arrive together or not at all.

A fold's host work is small but constant, roughly 1.85 cores at 512 aa whether one fold is running
or thirty-two. Those threads spend most of their time waiting on the device, and OpenMP waits by
spinning. Spinning costs nothing while cores are spare and costs a core once they are not, so the
rule keys on the share each worker gets rather than on how many cards are busy: a small host with
four folds on eight threads is in the same regime as a full server with thirty-two on sixty-four.

Measured on a 32-chip Wormhole Galaxy (AMD EPYC 9354P, 32 cores / 64 threads), Boltz-2 512 aa, 200
sampling steps, 3 recycles, full MSA, one independent fold per chip, three timed folds per chip
after a barrier. Both arms of a row run back to back in one session, and each row is at the thread
share tt-bio itself hands that width:

| concurrent folds | threads each | spinning | parked | |
|---|---|---|---|---|
| 16 | 4 | 1131.6 folds/h | 1123.7 folds/h | 0.993x |
| 20 | 3 | 1344.8 folds/h | 1331.6 folds/h | 0.990x |
| 24 | 2 | 1534.7 folds/h | 1541.0 folds/h | 1.004x |
| 32 | 2 | 1789.4 folds/h | 1813.9 folds/h | **1.014x** |

Repeating the 32-fold row reads 1783.2 against 1811.4, so the same-configuration floor is 0.35 %
and the win at that width is real but small. The first three rows are why it is a rule and not a
default: with three threads a worker still has a spare core to absorb the spinning, and parking
costs more in wake latency than it saves. Every row is bit-exact, both arms writing one CIF digest.

A much larger number is easy to measure here and it belongs to the line above, not to this one. Give
each of 32 workers a fixed 8 threads on the same box and spinning collapses to 1311.2 folds/h while
parking holds 1839.5, a 1.40x. That is 256 threads of demand on 64, and the fix for it is the thread
cap tt-bio already applies by default, which on its own takes that configuration from 1311.2 to
1789.4. Parking is the last 1.4 %.
