from __future__ import annotations

import contextlib
import importlib
import math
import os
from dataclasses import dataclass

import torch
import ttnn

from . import align
from . import ranking as rank
from . import tenstorrent as _T
from .tenstorrent import Module, device_dtype_override, dram_peak
from .openfold3 import InputEmbedderGlue
from .openfold3_confidence import OF3ConfidenceHead
from .openfold3_trunk import OF3Trunk
from .openfold3_sample_diffusion import OF3SampleDiffusion
from .protenix import DEFAULT_MAX_PARALLEL_SAMPLES, ConfidenceHead, trunk_tap
from .tenstorrent import pair_lookup_device
from .openfold3_weights import _sub
from .envflags import env_flag

# OpenFold3's `--fast` set is its normal set plus dit_s16 and diffusion_bf16 (the bf16 DiT stack). The stack's
# Blackhole 11-set fast grade against the normal arm, 44 paired folds per model, seeds 101-104: OpenFold3 top pose
# median 0.401 A (seed floor 1.023 A), CA-lDDT -0.0019, docking 18 -> 19/44; OpenBind-0 0.209 A (floor 1.898 A),
# CA-lDDT -0.0017, docking 26 -> 26/44. Both PASS. The old Wormhole reading (9LLG pLDDT 0.733 -> 0.688, 143.2 s against
# 139.6) predates the on-device bf16 atom pad that lets the bf16 rollout trace. acc_off stays out: it cost confidence
# (0.712) and bought nothing.
# transition_bw and transition_shard stay out: OpenFold3 c730 gains nothing with them (113.2 -> 112.9 s, Wormhole
# 1000 MHz) and its normal 11-set grade fails DockQ (-0.0168 [-0.0474, -0.0006], 44 paired folds, spd-trans2).
# dit_qsplit moves work between cores, not arithmetic: CIFs identical with and without it on both models, Wormhole
# and Blackhole (512-token --fast fold A/B, xmodel_ab); -0.22 s (OpenFold3) / -0.24 s (OpenBind-0) on a Galaxy chip
# at 1000 MHz, flat on p150a. opm_jd comes with the shared normal set.
# Normal mode also runs the fast set's trunk kernels on both parts: trimul_t1, trimul_t2 (trimul_t2cm on Blackhole),
# transition_ws, ws_l1dest, triatt_ln and edm_device; the DiT stays fp32. Blackhole 11-set normal grade against the
# normal set before it, paired seeds, 44 folds per model (nbg, p300c, 2026-10-23), PASS: OpenFold3 top pose median
# 0.688 A (floor 1.208 A), CA-lDDT +0.0014 [-0.0010, +0.0048], docking 18 -> 20/44; OpenBind-0 0.519 A (floor 1.898 A),
# CA-lDDT +0.0004 [-0.0004, +0.0014], docking 26 -> 28/44. 512-token page fold on a p300c chip at 1350 MHz,
# off/on/on/off processes (pnb): OpenFold3 11.39 -> 9.72 s, OpenBind-0 12.67 -> 11.54 s.
NORMAL_LEVERS = _T.NORMAL_LEVERS - {"transition_bw", "transition_shard"} | {
    "dit_qsplit", "trimul_t1", "trimul_t2", "trimul_t2cm", "transition_ws", "ws_l1dest", "triatt_ln", "edm_device", "atom_l1"}
# T1's DRAM-share cap (`tenstorrent._t1_cap`, was trimul_t1_2g) lets T1 serve above ~1180 tokens, where a + b + g_out pass its 1 GiB cap and every trimul fell back to
# the gated-move channel loop. Inert at and below 1024 (T1 already serves there). 1536-token OpenFold3 fold, p300c:
# fast 87.8 -> 64.2 s, normal 89.0 -> 72.1 s. On Wormhole T1 also needs the chunking gate open, which it is only to
# ~1088 tokens; with the gate held at 1536 (not shipped) the 1536 fold goes 322 -> 205 s fast, 356 -> 248 s normal.
# trimul_t1 + trimul_t2 (the triangle multiplication's input and output as one kernel each) join --fast on the
# Blackhole 11-set fast grade against today's --fast, 44 paired folds per model:
# OpenFold3 top pose median 0.352 A (seed floor 1.328 A), CA-lDDT -0.0002 [-0.0012, +0.0008], docking 19 -> 19/44,
# PASS; OpenBind-0 top pose median 0.391 A (seed floor 2.079 A), CA-lDDT +0.0003 [-0.0004, +0.0011],
# docking 26 -> 26/44, PASS. 512-token fold on a p300c chip: OpenFold3 11.02 -> 10.08 s, OpenBind-0 11.40 -> 9.99 s.
# Wormhole 11-set fast grade, same chip, AICLK 1000: OpenFold3 top pose median 1.191 A (seed floor 1.122 A),
# CA-lDDT -0.0014 [-0.0043, +0.0005], docking 21 -> 21/44, PASS, median fold 77.5 -> 72.4 s; OpenBind-0 CA-lDDT
# +0.0008, docking 27 -> 28/44, PASS, median fold 103.8 -> 89.6 s.
# transition_ws + dit_fuse join on the Blackhole 11-set fast grade (p300c, 44 paired folds) of today's --fast plus
# t2cm, transition_ws and dit_fuse against the --fast before them: OpenFold3 top pose median 0.406 A (seed floor
# 0.917 A), CA-lDDT +0.0031 [+0.0002, +0.0078], docking 19 -> 22/44, PASS; OpenBind-0 top pose median 0.454 A
# (seed floor 0.820 A), CA-lDDT +0.0003 [-0.0005, +0.0012], docking 26 -> 28/44, PASS.
# Wormhole fast grades: transition_ws PASS (see tenstorrent.FAST_LEVERS), dit_fuse PASS on both models (44 paired
# each, state/spd/grade-dfuse-*-wh-fast.md; DiT block 1.080 -> 1.004 ms at 1000 MHz).
# trimul_t2cm (T2 reads the einsum's channel-major output, no reblock_permute_back) is bit-exact: Wormhole l512 coords
# identical to --fast on 4 seeds x both models, fold 43.76 -> 43.45 s (OpenFold3) and 50.33 -> 49.97 s (OpenBind-0).
# edm_device (the traced rollout keeps the coordinates on the card, augment + EDM step in fp32 inside the step trace)
# joins on the 11-set fast grade of --fast + edm_device against --fast, 44 paired folds per model and arch:
# Blackhole p150a OpenFold3 top pose median 0.240 A (seed floor 1.086 A), CA-lDDT +0.0004, docking 22 -> 22/44, PASS;
# OpenBind-0 0.234 A (floor 0.771 A), CA-lDDT +0.0002, docking 28 -> 27/44, PASS. Wormhole OpenFold3 0.341 A (floor
# 1.199 A), CA-lDDT +0.0005 [+0.0000, +0.0011], docking 19 -> 21/44, PASS; OpenBind-0 0.258 A (floor 0.510 A),
# CA-lDDT +0.0004, docking 27 -> 27/44, PASS (state/spd/grade-edm-*-fast.md). 512-token page fold on a p150a at
# 1350 MHz: OpenFold3 ~-0.2 s, OpenBind-0 ~-0.5 s.
# ws_l1dest lets transition_ws take the pair transitions whose residual update fits L1, which at 512 tokens on a
# p150a was every pairformer transition (ws had never fired there). 11-set fast grade of --fast + ws_l1dest against
# --fast, 44 paired folds per model and arch: Blackhole p150a OpenFold3 top pose median 0.455 A (seed floor
# 0.964 A), CA-lDDT -0.0017 [-0.0033, -0.0004], docking 22 -> 20/44, PASS; OpenBind-0 0.450 A (floor 0.790 A),
# CA-lDDT -0.0002, docking 27 -> 28/44, PASS. Wormhole OpenFold3 0.167 A (floor 1.108 A), CA-lDDT +0.0024,
# docking 21 -> 23/44, PASS; OpenBind-0 0.091 A (floor 0.642 A), CA-lDDT +0.0000, docking 27 -> 27/44, PASS
# (state/spd/grade-wsd-*-fast.md). 512-token page fold on a p150a at 1350 MHz: OpenFold3 -0.35 s, OpenBind-0 -0.42 s.
# dit_hifi2 (the bf16 DiT's linears at HiFi2) graded PASS on the Wormhole fast grade and bought OpenFold3 -0.16 s,
# OpenBind-0 -0.28 s, but it is out: the Wormhole --fast diffusion step stalled on the device in ~7 % of processes
# (15 / 210, eager and traced alike), and a bisect of the DiT levers (hbis, 2026-10-24) hung 5 / 56 processes in the
# arms that kept it against 0 / 58 in the arms without it. Same di/dt class as the LoFi hang: HiFi2 makes the
# >48-core DiT matmul's MVMUL stream denser (tt-metal compute_throttle_utils.cpp).
# dit_kc + dit_mask16 (the DiT attention's full k chunk and bf16 pair-bias mask, both Wormhole only) join on the
# Wormhole 11-set fast grade of --fast + both against --fast, 44 paired folds per model: OpenFold3 top pose median
# 0.267 A (floor 1.178 A), CA-lDDT +0.0001 [-0.0004, +0.0006], docking 22 -> 22/44, PASS; OpenBind-0 0.207 A (floor
# 0.748 A), CA-lDDT +0.0001 [-0.0001, +0.0004], docking 27 -> 27/44, PASS (state/spd/grade-kcm-*-wh-fast.md).
# sdpa_probe found 0 wrong pixels at every k chunk. 512-token page fold on a Galaxy chip at 1000 MHz, paired median
# of 4: OpenFold3 -0.37 s, OpenBind-0 -0.46 s.
# triatt_ln (triangle attention's layer_norm and qkvgb projection as one kernel) moves bytes, not arithmetic: CIFs
# identical with and without it on both models, Wormhole and Blackhole (512-token --fast fold A/B, xmodel_ab, 5 pairs).
# Galaxy chip at 1000 MHz, paired median: OpenFold3 -0.37 s, OpenBind-0 -0.20 s; flat on p150a.
# dit_b8 (the fused DiT block's six adaLN-fed weights rounded to bfp8, activations bf16) joins on the 11-set fast grade
# of --fast + dit_b8 against --fast, 44 paired folds per model per chip, PASS on both. Wormhole: OpenFold3 top pose
# median 0.227 A (floor 1.621 A), CA-lDDT -0.0006 [-0.0014, +0.0001], docking 21 -> 19/44; OpenBind-0 0.244 A (floor
# 0.952 A), CA-lDDT +0.0000, docking 27 -> 28/44. Blackhole: OpenFold3 0.222 A (floor 0.953 A), CA-lDDT +0.0003,
# docking 20 -> 20/44; OpenBind-0 0.298 A (floor 1.209 A), CA-lDDT +0.0001, docking 28 -> 27/44
# (state/spd/grade-ditb8-*-fast.md). 512-token page fold, same chip, off/on/on/off processes: Galaxy chip at 1000 MHz
# OpenFold3 -0.32 s, OpenBind-0 -0.22 s; p150a at 1350 MHz -0.13 / -0.10 s.
# ws_lofi (the pair SwiGLU transition at LoFi) joins on the Blackhole 11-set fast grade of --fast (dit_b8 included)
# + ws_lofi against --fast, 44 paired folds per model (p300c, bwl2, 2026-10-18), PASS: OpenFold3 CA-lDDT +0.0014
# [-0.0022, +0.0060], docking 20 -> 23/44; OpenBind-0 CA-lDDT -0.0004 [-0.0020, +0.0014], docking 27 -> 28/44
# (state/spd/grade-wslo2-*-bh-fast.md). Same-seed top pose median 1.54 / 1.26 A (floor 0.98 / 0.97 A). Warm 5-sample
# folds of those complexes at 1343-1350 MHz, per-complex median: OpenFold3 -0.16 s, OpenBind-0 -0.28 s (trunk only,
# so the saving holds at 1 sample). The Wormhole grade is not complete, so Wormhole leaves it out for now.
# dit_l1 only moves the DiT's per-step tensors into L1 (CIF-identical); neutral in Blackhole fast, in the set because
# Blackhole normal takes it (NORMAL_MODEL_LEVERS) and the fast set holds the normal one.
# Blackhole --fast adds the 10-lever whf stack (apb_ln, trimul_sig6, trimul_bres, trimul_bres_hifi2, triatt_hifi2,
# dit_sigf32, triatt_ln_b8, triatt_ln_b8g, ws_psilu, dit_mask8) on the 11-set fast grade (bh_f_g1, qb1/qb2, 44 paired
# folds per model, 0 failed, 2026-12-09), PASS on both: OpenFold3 CA-lDDT -0.0030 [-0.0056, -0.0001], pLDDT -0.0071,
# DockQ -0.0064 [-0.0188, +0.0043], docking 23 -> 23/44, top pose median 1.350 A (floor 0.970 A); OpenBind-0 CA-lDDT
# -0.0042 [-0.0074, -0.0012], pLDDT -0.0067, DockQ -0.0003 [-0.0132, +0.0137], docking 25 -> 24/44, top pose median
# 0.906 A (floor 0.773 A). 512-token page fold on qb1 p150a at 1350 MHz (bh_f_ab2, warm medians): OpenFold3
# 8.045 -> 7.262 s (-9.73 %), OpenBind-0 8.079 -> 7.354 s (-8.97 %).
FAST_LEVERS = NORMAL_LEVERS | {"dit_s16", "diffusion_bf16", "trimul_t1", "trimul_t2", "trimul_t2cm", "transition_ws",
                               "dit_fuse", "edm_device", "ws_l1dest", "dit_kc", "dit_mask16", "triatt_ln",
                               "dit_b8", "ws_lofi", "dit_l1",
                               "apb_ln", "trimul_sig6", "trimul_bres", "trimul_bres_hifi2", "triatt_hifi2",
                               "dit_sigf32", "triatt_ln_b8", "triatt_ln_b8g", "ws_psilu", "dit_mask8"}
# Wormhole --fast adds apb_ln (the attention pair-bias projection reads the pair through the same fused LayerNorm).
# Wormhole 11-set fast grade of --fast + apb_ln against --fast, 44 paired folds per model (whlg, 2026-10-15), PASS:
# OpenFold3 top pose median 0.543 A (floor 1.238 A), CA-lDDT -0.0010 [-0.0036, +0.0007], docking 22 -> 22/44;
# OpenBind-0 0.573 A (floor 0.672 A), CA-lDDT +0.0014 [-0.0000, +0.0036], docking 27 -> 27/44
# (state/spd/grade-apbln-*-wh-fast.md). Not graded on Blackhole, so it stays off there.
# And trimul_sig6 (the trimul gate sigmoid as a degree-6 polynomial). Wormhole 11-set fast grade of --fast +
# trimul_sig6 against --fast, 44 paired folds per model (whs6g, 2026-10-15), PASS: OpenFold3 top pose median 0.565 A
# (floor 1.090 A), CA-lDDT -0.0007 [-0.0027, +0.0007], docking 22 -> 21/44; OpenBind-0 0.743 A (floor 0.812 A),
# CA-lDDT -0.0009 [-0.0021, +0.0001], docking 27 -> 27/44 (state/spd/grade-sig6-*-wh-fast.md). 512-token page fold
# on a Galaxy chip at 1000 MHz, paired median of 4: -0.18 s on both. No saving on p150a, so Wormhole only.
# And trimul_bres (the trimul einsum with b[c] resident in L1, bmm_res, as ESMFold2 ships it): CIFs identical with and
# without it on both models (512-token --fast fold A/B, xmodel_ab, 1760 einsums served, 0 declined). Galaxy chip at
# 1000 MHz, paired median: OpenFold3 -0.18 s (3 pairs; the first paid a 4.7 s program compile), OpenBind-0 -0.24 s (4).
# In the normal mode too, CIFs identical, all 8 pairs faster: OpenFold3 -0.23 s, OpenBind-0 -0.27 s (25.8 s folds).
# Flat on p150a in both modes (paired medians within +-0.07 s), so Wormhole only.
# ws_lofi and triatt_hifi2 (the fused triangle-attention SDPA at HiFi2) join Wormhole fast on its 11-set fast grade of
# the Wormhole fast set + both against it, paired seeds (wsg, 2026-10-18), PASS: OpenFold3 44 folds, top pose median
# 0.961 A (floor 1.638 A), CA-lDDT +0.0024 [-0.0014, +0.0083], docking 19 -> 23/44; OpenBind-0 40 folds (10 complexes),
# 1.137 A (floor 1.093 A), CA-lDDT +0.0003 [-0.0014, +0.0020], docking 24 -> 23/40. 512-token page fold on a Galaxy
# chip at 1000 MHz, ABBA processes: triatt_hifi2 -0.22 / -0.23 s, ws_lofi -0.12 / -0.07 s (wstk).
# dit_sigf32 (the DiT gate linears' fused sigmoid on calculate_silu_f32) joins Wormhole fast on its 11-set fast grade
# of the Wormhole fast set + it against that set, paired seeds (sgg, 2026-10-19), PASS: OpenFold3 44 folds, top pose
# median 0.260 A (floor 1.288 A), CA-lDDT -0.0003 [-0.0006, -0.0000], docking 23 -> 23/44; OpenBind-0 44 folds,
# 0.230 A (floor 1.091 A), CA-lDDT -0.0003 [-0.0006, -0.0000], docking 27 -> 27/44. 512-token page fold on a Galaxy
# chip at 1000 MHz, paired median of 4: OpenFold3 -0.27 s, OpenBind-0 -0.35 s. On p300c -0.04 / -0.12 s and not
# graded there, so Wormhole only.
# triatt_ln_b8 (the fused triangle-attention LayerNorm writes q, k, v as bfp8 into the SDPA) joins Wormhole fast on its
# 11-set fast grade of the Wormhole fast set + it against that set, paired seeds (tlbg, 2026-10-19), PASS: OpenFold3
# 40 folds (10 complexes), top pose median 0.709 A (floor 1.029 A), CA-lDDT -0.0002 [-0.0014, +0.0008], docking
# 20 -> 20/40; OpenBind-0 44 folds, 0.846 A (floor 1.160 A), CA-lDDT -0.0024 [-0.0053, -0.0003], docking 27 -> 28/44.
# 512-token page fold on a Galaxy chip at 1000 MHz, mean of the 3 warm pairs after the compile: OpenFold3 -0.27 s,
# OpenBind-0 -0.28 s. On p300c within noise (-0.03 / -0.11 s paired medians), so Wormhole only.
# dit_l1 (the bf16 token DiT's per-step tensors in L1, placement only): CIFs identical with and without it on both
# models (512-token --fast fold A/B, xmodel_ab, dl1w, 2026-10-19). Galaxy chip at 1000 MHz, the three warm pairs after
# the first (which paid the L1 programs' compile): OpenFold3 -0.95 / -0.87 / -0.71 s, OpenBind-0 -1.04 / -0.99 / -1.09 s.
# Flat on Blackhole (bhl1), so Wormhole only.
# atom_l1 (the atom transformer's per-step tensors in L1, placement only): CIFs identical with and without it on both
# models (512-token --fast fold A/B, a3lw2, 2026-10-19, and at 1024 / 1568 tokens, a3ls). Galaxy chip at 1000 MHz,
# 2 chips x 5 warm pairs after the compile pair, every pair faster: OpenFold3 -0.36 s, OpenBind-0 -0.38 s mean.
# In normal mode too (a3nw, 2026-10-20): CIFs identical, Galaxy chip at 1000 MHz, 4 warm pairs after the compile pair,
# every pair faster: OpenFold3 -0.31 s, OpenBind-0 -0.28 s mean. Blackhole p300 chip at 1350 MHz, 512-token page fold,
# mirrored off/a/.../a/off processes, 2 warm folds each, CIFs identical (bhl, 2026-10-25): OpenBind-0 fast
# 8.47 -> 8.27 s, OpenBind-0 normal 9.90 -> 9.72 s, OpenFold3 normal 8.74 -> 8.61 s. So both parts, both modes.
# ws_psilu (pair SwiGLU's silu on the packer thread, overlapping the matmuls): CIFs identical with and without it on
# both models (512-token --fast fold A/B, psf2, 2026-10-19). Galaxy chip at 1000 MHz, mean of the 5 warm pairs after
# the compile pair: OpenFold3 -0.08 s, OpenBind-0 -0.12 s; the kernel alone 2.63 -> 2.23 ms at c_z 128. Flat in normal
# mode (-0.06 / +0.02 s), so Wormhole fast only.
# dit_mask8 (the token DiT attention's pair-bias mask read as bfp8): Galaxy chip at 1000 MHz, 6 paired 512-token
# --fast folds (m8w, 2026-10-20): OpenFold3 -0.11 s, OpenBind-0 -0.06 s mean. Graded on the 11-complex fast set,
# paired seeds (m8g): PASS on both models (DockQ -0.003 / -0.005, CIs span zero). Blackhole within noise (OpenFold3
# median -0.04 s, m8b2), so Wormhole fast only.
# The Wormhole normal grade of the trunk kernels (with trimul_bres and atom_l1, without trimul_t2cm as in Wormhole fast):
# 11-set normal grade against the normal set before it, paired seeds, 44 folds per model (nwg, 2026-10-21), PASS:
# OpenFold3 top pose median 0.398 A (floor 1.010 A), CA-lDDT +0.0005 [-0.0012, +0.0025], docking 20 -> 21/44;
# OpenBind-0 0.633 A (floor 0.813 A), CA-lDDT -0.0004 [-0.0017, +0.0007], docking 27 -> 27/44. 512-token page fold on a
# Galaxy chip at 1000 MHz, off/on/on/off processes (pnw): OpenFold3 25.20 -> 20.02 s, OpenBind-0 25.27 -> 20.03 s.
# conf_dev_s + ref_memo join Wormhole normal on the 11-set normal grade (wh_n_g2, .103, 44 paired folds per model,
# 0 failed/non-finite, 2026-12-20, AICLK median 1000 MHz), PASS on both: OpenFold3 CA-lDDT -0.0002 [-0.0012, +0.0008],
# pLDDT -0.0005 [-0.0010, +0.0000], DockQ +0.0012 [-0.0105, +0.0118], docking 23 -> 23/44, top pose median 0.463 A
# (floor 1.185 A; reproducible median 0.097 A); OpenBind-0 CA-lDDT +0.0005 [-0.0001, +0.0013], pLDDT -0.0006
# [-0.0016, +0.0002], DockQ +0.0068 [+0.0005, +0.0146], docking 25 -> 27/44, top pose median 0.527 A (floor 1.466 A;
# reproducible median 0.091 A). Both levers are already in WH_FAST_LEVERS (wh_f_g2, 9ba376a168). 512-token page fold on
# .103 at 1000 MHz (wh_n_ab7, warm medians): OpenFold3 15.299 -> 14.695 s (-3.95%), OpenBind-0 17.072 -> 16.600 s
# (-2.76%). Warm 5-sample medians on those 11 complexes (wh_n_g2): OpenFold3 -5.39%, OpenBind-0 -3.95%.
# triatt_sdpa_tail, triatt_sdpa_f32s, trimul_x8, pair_x8t, triatt_tail_bias, triatt_head_groups,
# trimul_skip_ones_mask, dit_qbox, dit_q128, dit_sdpa_rd, dit_mask_chain, dit_mask_mcast, triatt_tail_t_pipe, ws_psilu
# join Wormhole normal on the 11-set normal grade (wh_n_g3, .103, 44 paired folds per model, 0 failed/non-finite,
# 2026-12-21, AICLK 1000 MHz, wa142ba315c bit-exact WH defaults in triatt_ln / triatt_sdpa_tail), PASS on both:
# OpenFold3 CA-lDDT -0.0010 [-0.0028, +0.0004], pLDDT -0.0001 [-0.0010, +0.0008], DockQ -0.0169 [-0.0552, +0.0044],
# ipTM -0.0069 [-0.0163, +0.0004], docking 23 -> 22/44, top pose median 0.560 A (floor 1.333 A; reproducible
# 9DBP/9TY2 median 0.114 A); OpenBind-0 CA-lDDT -0.0005 [-0.0017, +0.0004], pLDDT -0.0002 [-0.0008, +0.0005],
# DockQ -0.0008 [-0.0089, +0.0053], ipTM +0.0025 [-0.0008, +0.0063], docking 27 -> 27/44, top pose median 0.542 A
# (floor 1.311 A; reproducible 28VJ/9LLG/9LV4 median 0.364 A). Warm 5-sample medians on those 11 complexes (1000 MHz):
# OpenFold3 -2.80% (-3.76% to -0.85%, 11/11 faster), OpenBind-0 -3.38% (-3.76% to -1.12%, 11/11 faster); the 7-lever
# n2-over-n1 delta is bit-exact (EQ 44/44 both models) and accounts for -2.33% OF3 / -3.20% OB. 512-token page fold
# on .103 at 999-1000 MHz (wh_a142_ab, warm medians): OpenFold3 14.750 -> 13.917 s (-5.65%), OpenBind-0 16.507 ->
# 15.866 s (-3.88%). The 5 dit_qbox/q128/sdpa_rd/mask_chain/mask_mcast levers stay out of WH_FAST_LEVERS because they
# were +0.79% / +1.09% slower there (wh_tri_f_ab1).
WH_NORMAL_LEVERS = NORMAL_LEVERS - {"trimul_t2cm"} | {
    "trimul_bres", "conf_dev_s", "ref_memo",
    "triatt_sdpa_tail", "triatt_sdpa_f32s", "trimul_x8", "pair_x8t",
    "triatt_tail_bias", "triatt_head_groups", "trimul_skip_ones_mask",
    "dit_qbox", "dit_q128", "dit_sdpa_rd", "dit_mask_chain", "dit_mask_mcast",
    "triatt_tail_t_pipe", "ws_psilu"}
# Per-model additions to the normal set, each with the grade the other model failed. OpenFold3 takes the bf16 DiT in
# normal mode; OpenBind-0 failed its Wormhole grade and keeps the fp32 DiT on both parts.
# Wormhole, the stack dit_s16, diffusion_bf16, dit_fuse, dit_l1 on top of WH_NORMAL_LEVERS, 11-set normal grade, paired
# seeds, 44 folds per model (nwd, 2026-10-21): OpenFold3 PASS, top pose median 0.434 A (floor 0.980 A), CA-lDDT -0.0001
# [-0.0013, +0.0011], docking 21 -> 23/44. OpenBind-0 FAIL, CA-lDDT -0.0012 [-0.0020, -0.0006] (without dit_fuse and
# dit_l1 also ligand RMSD +1.52 A [+0.04, +3.96]).
# Blackhole, dit_s16 + diffusion_bf16 on top of NORMAL_LEVERS against the normal set before both (nbg, p300c,
# 2026-10-23): OpenFold3 PASS, top pose median 0.809 A (floor 1.208 A), CA-lDDT -0.0005 [-0.0031, +0.0033], docking
# 18 -> 20/44; page fold at 1350 MHz 9.72 -> 9.12 s (pnb).
# OpenBind-0 on Wormhole takes dit_fuse and dit_l1 on its fp32 DiT alone (ngw, 2026-10-25): PASS, top pose median
# 0.510 A (floor 1.105 A), CA-lDDT +0.0001 [-0.0007, +0.0009], docking 27 -> 26/44; page fold at 1000 MHz 20.2 -> 17.6 s.
# Blackhole, dit_fuse + dit_l1 over dit_s16 + diffusion_bf16, 11-set normal grade, 44 paired folds (nfb+nfr, 11-01):
# OpenFold3 PASS, top pose median 0.291 A (floor 1.583 A), CA-lDDT +0.0004 [-0.0001, +0.0010], docking 20 -> 21/44.
# Warm 5-sample folds at 1350 MHz: -10 to -13 % at 515-611 tokens; from 678 tokens the device refuses the L1 stream,
# the stack reruns in DRAM and dit_fuse alone is -3 to +1 %. OpenBind-0 (fp32 DiT) is refused L1 at every graded size
# on Blackhole and was slower on 10 of 10 complexes (+5 to +7 %), so it stays out there.
NORMAL_MODEL_LEVERS = {"openfold3": frozenset({"dit_s16", "diffusion_bf16", "dit_fuse", "dit_l1"})}
# OpenBind-0 on Wormhole normal also takes dit_kl1 + apb_ln + trimul_sig6. They were graded with triatt_hifi2 as one stack
# (nxg, 2026-11-12, 11 complexes x 4 seeds): PASS, every CI covers 0 or favours the stack, pLDDT -0.0007, same-seed top
# pose median 0.526 A (seed floor 1.105 A, kill bar 0.60 A). Page fold at 1000 MHz 17.39 -> 16.82 s with all four (kla).
# triatt_hifi2 stays out of normal: it is a HiFi2 fp32-dest matmul on Wormhole, the class that hung prod OpenDDE on 7-10 %
# of leases (`hifi2_allowed`), and dropping a fidelity cut only moves the stack toward the reference. OpenFold3 FAILED the
# same stack (DockQ -0.0066 [-0.0129, -0.0005], TM -0.0019 [-0.0039, -0.0003]) and keeps its set.
# OpenFold3 on Wormhole normal adds dit_kc + dit_mask16 (full k chunk, bf16 pair-bias mask in the DiT attention; the
# probe reads 0 wrong pixels). Grade dkg (2026-11-17), 9DBP 9LV4 9TY2 x 4 seeds, the three complexes that failed the
# bfp8 DiT stack: PASS, every CI covers 0, pLDDT -0.0000, same-seed top pose median 0.089 A (seed floor 0.587 A, kill
# bar 0.60 A), docking 12 -> 12/12. Page fold at 1000 MHz, off/on/on/off processes (dka): 15.42 -> 14.99 s (-2.8 %).
# dit_sigf32 on top read 14.74 s but FAILED (iRMSD +0.010 [+0.006, +0.017]); the bfp8 stack with dit_b8, dit_mask8 and
# triatt_ln_b8 FAILED too (dxg, DockQ -0.028 [-0.051, -0.005]).
# OpenBind-0 Wormhole normal promotes +pair_ln+pair_ln_hm+pair_trans_pb+ws_resid+transition_b8+triatt_tail_wh_noc.
# Grades (.103 UF-EV-A2-GWH01, 1000 MHz, w43b0385210, 44 paired folds each, 0 failed/non-finite):
# S11 PASS (grade-wh_ob_norm_pln_pb_g1.md): dockq -0.0231 [-0.0634, +0.0018], lddt_ca -0.0001,
#   tm -0.0055, lrmsd +0.1245, irmsd -0.1569, plddt -0.0021 [-0.0035, -0.0007], iptm -0.0031,
#   docking 27 -> 26/44 (59.1%), repro subset (3/11) med 0.417 A (kill bar 0.6 A);
#   deep-MSA speed median -1.70% (-2.09% to -1.37%, 11/11 faster).
# S512 PASS (grade-wh_ob_norm_pln_pb_g512.md): dockq +0.0164 [-0.0027, +0.0500], lddt_ca +0.0003,
#   tm +0.0121 [+0.0012, +0.0285], lrmsd -1.7793, irmsd -0.6384 [-1.6180, -0.0106], plddt -0.0007,
#   iptm +0.0038, docking 28 -> 31/44 (70.5%), repro subset (6/11) med 0.182 A;
#   deep-MSA speed median -1.82% (-1.98% to -1.51%, 11/11 faster).
# cdk2x2_512 (wh_of3_b2o_w11_ab, 1000 MHz, n=4): 15.703 -> 14.934 s (-0.769 s, -4.90%, 4/4).
_OB_WH_NORMAL_PLN_PB = frozenset({
    "pair_ln", "pair_ln_hm", "pair_trans_pb", "ws_resid", "transition_b8", "triatt_tail_wh_noc"})
# OpenBind-0 Wormhole normal promotes +ws_ln+ws_ln_t1l1+ws_ln_resid+trimul_t1b8+triatt_ln_w8+apb_qkvf_bf16
# +trimul_t1_il4+trimul_t2_wmc+triatt_tail_wmc+opm_fused_chunked (opm_fused_chunked capped on WH at st<=128, S<=4096).
# Grades (.103 UF-EV-A2-GWH01, 1000 MHz, w43b0385210, 44 paired folds each, 0 failed/non-finite):
# S11 PASS (grade-wh_ob_norm_wse_il4_g1-f2.md): dockq +0.0052 [-0.0036, +0.0188], lddt_ca +0.0012,
#   tm +0.0029, lrmsd -0.9082, irmsd -0.2344, plddt +0.0005, iptm +0.0050, docking 26 -> 26/44 (59.1%),
#   pose med 0.597 A vs floor 1.590 A, repro (3/11) med 0.294 A (kill bar 0.6 A).
# S512 PASS (grade-wh_ob_norm_wse_il4_g512-f2.md): dockq -0.0056 [-0.0195, +0.0045], lddt_ca +0.0005,
#   tm -0.0008, lrmsd +0.0582, irmsd +0.1533, plddt +0.0004, iptm -0.0003, docking 31 -> 30/44 (68.2%),
#   pose med 0.268 A vs floor 0.439 A, repro (7/11) med 0.158 A, max 0.587 A (kill bar 0.6 A).
# cdk2x2_512 (wh_of3_ob_w14_ab, 1000 MHz, n=4): 14.909 -> 14.212 s (-0.697 s, -4.68%, 4/4).
_OB_WH_NORMAL_WSE_IL4_FC = frozenset({
    "ws_ln", "ws_ln_t1l1", "ws_ln_resid", "trimul_t1b8", "triatt_ln_w8", "apb_qkvf_bf16",
    "trimul_t1_il4", "trimul_t2_wmc", "triatt_tail_wmc", "opm_fused_chunked"})
WH_NORMAL_MODEL_LEVERS = {**NORMAL_MODEL_LEVERS,
                          "openfold3": NORMAL_MODEL_LEVERS["openfold3"] | {"dit_kc", "dit_mask16"},
                          "openbind": (frozenset({"dit_fuse", "dit_l1", "dit_kl1", "apb_ln", "trimul_sig6"})
                                       | _OB_WH_NORMAL_PLN_PB | _OB_WH_NORMAL_WSE_IL4_FC)}
# ws_lofi leaves Wormhole fast (LoFi hangs Wormhole chips, tenstorrent.lofi_allowed): with it OpenFold3 9PCQ hung in
# 3 of 3 processes, without it 48 of 48 folds clean (pcqc, 2026-10-20). It had saved 0.12 / 0.07 s at the page cell.
# trimul_t2cm leaves Wormhole fast too: plain T2 + reblock_permute_back is faster there at the page cell. Galaxy chip at
# 1000 MHz, 4 warm pairs after the compile pair, CIFs identical (t2cw, 2026-10-20): OpenFold3 -0.21 s, OpenBind-0
# -0.17 s mean without it.
# trimul_t1_psig, trimul_t2_psig, trimul_t2fold, triatt_tail_t_pipe, triatt_ln_b8g, dit_kv_res, dit_kl1 join Wormhole
# fast on the 11-set fast grade (wh_f_g1, .103, 44 paired folds per model, 2026-12-09), PASS on both: OpenFold3 top pose
# median 0.871 A (floor 1.716 A), CA-lDDT +0.0009 [-0.0005, +0.0032], docking 21 -> 23/44; OpenBind-0 0.438 A (floor
# 1.275 A), CA-lDDT +0.0005 [-0.0002, +0.0014], docking 25 -> 25/44. 512-token page fold on .103 at 998-1000 MHz
# (wh_f_ab2, warm1-3 medians): OpenFold3 14.043 -> 13.625 s (-2.98 %), OpenBind-0 14.160 -> 13.662 s (-3.52 %).
# conf_dev_s, triatt_k1, ref_memo join Wormhole fast on the 11-set fast grade (wh_f_g2, .103, 44 paired folds per
# model, 0 failed/non-finite, 2026-12-20, AICLK median 1000 MHz), PASS on both: OpenFold3 CA-lDDT +0.0000
# [-0.0008, +0.0009], pLDDT -0.0005 [-0.0015, +0.0006], DockQ +0.0054 [-0.0125, +0.0252], docking 23 -> 23/44,
# top pose median 1.331 A (floor 1.549 A; reproducible 9TY2 median 0.166 A); OpenBind-0 CA-lDDT -0.0006
# [-0.0014, +0.0002], pLDDT -0.0005 [-0.0023, +0.0008], DockQ +0.0033 [-0.0076, +0.0137], docking 25 -> 24/44,
# top pose median 0.617 A (floor 1.122 A; reproducible 9LLG median 0.064 A). Warm 5-sample medians on those 11
# complexes: OpenFold3 -6.49% (-4.24% to -7.97%), OpenBind-0 -5.94% (-3.85% to -7.77%). 512-token page fold on
# .103 at 1000 MHz (wh_f_ab4, warm medians): OpenFold3 13.503 -> 13.020 s (-3.58%, proc_cpu_s 19.89 -> 13.06),
# OpenBind-0 13.564 -> 12.900 s (-4.90%, proc_cpu_s 20.66 -> 13.14). ws_resid stays out: it failed OpenFold3 in
# both wh_f_g1 and wh_f_g2 (docking 23 -> 20/44, -6.8 points).
# triatt_sdpa_tail, triatt_sdpa_f32s, triatt_tail_bias, triatt_head_groups, trimul_skip_ones_mask, trimul_x8,
# pair_x8t, adaln_mod, trimul_t1b8, ws_ln, ws_ln_t1l1 join Wormhole fast on the 11-set fast grade (wh_f_g3, .103,
# 44 paired folds per model, 0 failed/non-finite, 2026-12-21, wa142ba315c bit-exact WH defaults in triatt_ln /
# triatt_sdpa_tail), PASS on both: OpenFold3 CA-lDDT -0.0013 [-0.0047, +0.0008], pLDDT +0.0001 [-0.0021, +0.0022],
# DockQ -0.0101 [-0.0305, +0.0014], ipTM -0.0100 [-0.0329, +0.0060], docking 23 -> 22/44, top pose median 0.618 A
# (floor 1.751 A; reproducible 9TY2 median 0.170 A); OpenBind-0 CA-lDDT +0.0001 [-0.0011, +0.0014], pLDDT +0.0003
# [-0.0007, +0.0016], DockQ -0.0016 [-0.0107, +0.0080], ipTM +0.0092 [+0.0011, +0.0198], docking 24 -> 25/44, top
# pose median 0.398 A (floor 1.198 A; reproducible 9LLG median 0.060 A). Warm 5-sample medians on those 11 complexes:
# OpenFold3 -1.58% (-1.13% to -2.61%), OpenBind-0 -1.76% (-0.60% to -2.50%). 512-token page fold on .103 at 981-1000 MHz
# (wh_a142_ab, warm medians): OpenFold3 12.842 -> 11.650 s (-9.28%), OpenBind-0 12.818 -> 11.600 s (-9.50%).
# Without ws_ln+ws_ln_t1l1 (f1) OpenFold3 failed (9HL2 DockQ -0.578, docking 23 -> 19/44).
# pair_trans_pb (wh_f_g5 f2, 44 paired folds each, 0 failed): OpenFold3 PASS (DockQ +0.0079 [-0.0127, +0.0395],
# CA-lDDT +0.0003, pose med 0.642 A vs 1.470 A floor, docking 20 -> 21/44); OpenBind-0 PASS (DockQ +0.0129
# [+0.0025, +0.0254], CA-lDDT +0.0014, pose med 0.424 A vs 1.003 A floor, docking 25 -> 27/44). On wh_host_pb_ab
# (1000 MHz, 3 warm folds): OpenFold3 fast 11.632 -> 11.329 s (-2.60%), OpenBind-0 fast 11.558 -> 11.495 s (-0.55%).
WH_FAST_LEVERS = FAST_LEVERS - {"ws_lofi", "trimul_t2cm", "trimul_bres_hifi2"} | {
    "trimul_t1_psig", "trimul_t2_psig", "trimul_t2fold", "triatt_tail_t_pipe", "dit_kv_res", "dit_kl1",
    "conf_dev_s", "triatt_k1", "ref_memo",
    "triatt_sdpa_tail", "triatt_sdpa_f32s", "triatt_tail_bias", "triatt_head_groups",
    "trimul_skip_ones_mask", "trimul_x8", "pair_x8t", "adaln_mod", "trimul_t1b8", "ws_ln", "ws_ln_t1l1",
    "pair_trans_pb"}
# OpenFold3 on Blackhole serves its own sets on top of the shared ones (OpenBind-0 keeps the shared ones): the
# Boltz-2 Blackhole trunk levers (tri-attention tail, trimul x8, opm_b8) with trimul_x8 replacing trimul_t2cm, plus
# ref_memo (one reference conformer per residue type). Normal adds the pair-transition group too; --fast leaves that
# group out and adds ws_lut2 + dit_hifi2. Graded as stacks, paired seeds, 44 folds per set (bxf-of3, 2026-12-18):
# normal, 11-set PASS, CA-lDDT +0.0022 [-0.0007, +0.0052], docking 18 -> 21/44, top pose median 0.963 A (floor 1.856 A);
# 512-token set PASS, CA-lDDT -0.0016 [-0.0058, +0.0016], docking 24 -> 24/44. Fast, 11-set PASS, CA-lDDT -0.0012
# [-0.0034, +0.0012], docking 23 -> 22/44, top pose median 0.948 A (floor 1.392 A); 512-token set (with the pair group)
# PASS, CA-lDDT +0.0013 [-0.0016, +0.0046], docking 25 -> 24/44. The pair group is out of --fast because with the rest
# of the fast stack it moved one 11-set binder (9HL2) from DockQ 0.67 to 0.05, and no single member of it does.
# The graded stacks also held trimul_gin_hifi2_sn, a HiFi3 -> HiFi2 cut main has since reverted; leaving a fidelity
# cut out only moves the stack toward the reference.
_OF3_BH_TRUNK = frozenset({"ref_memo", "triatt_sdpa_tail", "triatt_sdpa_f32s", "triatt_k1", "triatt_tail_t_pipe",
                           "pair_x8t", "trimul_x8", "trimul_t1_psig", "trimul_t2_psig", "trimul_t1_hrr",
                           "trimul_bres_bh", "opm_b8"})
# Blackhole --fast stack (bxf-of3-2x Wave 16, paired 44+44 folds vs previous BH --fast, 0 failed/non-finite):
# S11 PASS (CA-lDDT -0.0009 [-0.0027, +0.0013], pLDDT +0.0011, ipTM +0.0068, DockQ -0.0115 [-0.0287, +0.0011],
# docking 23 -> 22/44, top pose median 1.260 A vs floor 1.354 A, reproducible 9TY2 median 0.218 A);
# S512 PASS (CA-lDDT +0.0011 [-0.0006, +0.0032], pLDDT +0.0083, ipTM -0.0044, DockQ -0.0323 [-0.0653, -0.0069],
# docking 25 -> 24/44, top pose median 1.608 A vs floor 1.777 A). opm_prologue/fused/b8cfg excluded (collapses
# deep-MSA 9HL2), pair_trans_pb/pair_ln/transition_b8 excluded from --fast, dit_lofi excluded (canary lDDT -0.028).
_OF3_BH_FAST_2X = frozenset({
    "dit_shoist", "dit_gres_96", "dit_fc12g_b2a_96", "dit_qkvg_104", "dit_fc12g_fpu",
    "dit_sdpa_rd", "dit_qkvf_h2", "dit_sig_cons", "dit_sig_bf16", "dit_qbox", "dit_q128",
    "dit_cond_l1", "conf_bins", "conf_dev_s", "pair_ln_hm", "apb_qkvf_bf16",
    "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_ln_fused", "trimul_t1_gwrp4",
    "trimul_t1_xn8", "trimul_t1_lut2z", "triatt_lofi", "ws_resid",
})
_OF3_BH_FAST_25X = frozenset({
    "adaln_mod", "atom_dit_fuse", "of3_nproj_pre", "of3_alg_update",
    "trimul_t1_il4", "trimul_t2_wmc", "triatt_tail_wmc", "trimul_t1_wstream",
    "dit_mask_bf16", "dit_mask_chain", "dit_mask_mcast", "dit_kv_res",
    "dit_sparse_a2t", "trimul_bres_lofi", "ws_ln_resid", "triatt_q10",
    "trimul_sig_lut2", "trimul_t1_lofi",
    "pair_trans_pb", "pair_trans_pb_lofi", "pair_ln", "transition_b8",
})
_OF3_T1_NB_8 = {(4, 8, 4): 8, (4, 16, 4): 8, (8, 16, 8): 8, (12, 16, 12): 8}
SASA_PN = 1000
_OF3_BH_FAST_3X = frozenset({
    "atom_sdpa", "pair_bfp8z",
    "dit_lofi", "trimul_t2_lofi", "trimul_t2_w8", "triatt_ln_w8", "t1_ln_nogb", "t2_ln_nogb",
})
_OF3_BH_FAST_KNOBS = (
    ("triatt_ln", "L1_OUTS", "qkvb"),
    ("triatt_ln", "MIN_FREE_L1", 400000),
    ("triatt_ln", "LN_FIDELITY", "LoFi"),
    ("triatt_ln", "BIAS_B8", True),
    ("triatt_ln", "TR_B8", True),
    ("triatt_sdpa_tail", "Q_LOOP_GROUPS", True),
    ("triatt_sdpa_tail", "Q_CHUNK_OVERRIDE", 128),
    ("triatt_sdpa_tail", "ZT_NCRISC_TILES", 1),
    ("triatt_sdpa_tail", "READ_PACE", 8),
    ("triatt_sdpa_tail", "K_BUF_OVERRIDE", 2),
    ("triatt_sdpa_tail", "FAST_RECIP", 2),
    ("triatt_sdpa_tail", "OUT_T_B8", True),
    ("pair_ln", "HM_FOLD", True),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("pair_trans_pb", "B_MODE", 1),
    ("pair_trans_pb", "FC3_SEP", 0),
    ("pair_trans_pb", "R_PACE", 2),
    ("pair_trans_pb", "W8", True),
    ("pair_trans_pb", "ACT8", 3),
    ("pair_trans_pb", "LN_FIDELITY", "LoFi"),
    ("pair_trans_pb", "LN_RFID", "LoFi"),
    ("pair_trans_pb", "PB_FID", "LoFi"),
    ("pair_trans_pb", "MEAN_FID", "LoFi"),
    ("pair_trans_pb", "GATE_FID", "LoFi"),
    ("trimul_tail", "T1_GATH_WR", 1),
    ("trimul_tail", "T1_ZPIPE", 0),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "GIN_MOVE_NB", 8),
    ("trimul_tail", "T1_LUT2Z_PIPE", False),
    ("trimul_tail", "T1_FG_G8", True),
    ("trimul_tail", "T1_FG_B8", True),
    ("trimul_tail", "T1_FG_AB", True),
    ("trimul_tail", "T1_FG_IL", 16),
    ("trimul_tail", "T1_LN_FUSED", 1),
    ("trimul_tail", "T1_Q_ORDER", 1),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_LUT2Z_PHALF", 1),
    ("trimul_tail", "T2_SBW", 4),
    ("trimul_tail", "T2_LN_BLK", 4),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T2_Z8_FPU", True),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T2_PSIG_FIRST", True),
    ("bmm_res", "W_TRID", True),
    ("bmm_res", "TA_B8", True),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
    ("dit_mcast", "SIG_POLY", True),
    ("dit_mcast", "SILU_POLY", True),
    ("dit_mcast", "QKVG_M_BLK", 6),
    ("tenstorrent", "SDPA32_Q32", True),
    ("tenstorrent", "TRIATT_BIAS_PRESCALE", True),
    ("tenstorrent", "TRIATT_ZT_B8", True),
    ("tenstorrent", "OF3_APB_LIN_FID", "lofi"),
    ("tenstorrent", "OF3_APB_SDPA_FID", "lofi"),
    ("tenstorrent", "OF3_APB_L1O", True),
    ("openfold3_trunk", "PF_TRACE", True),
    ("openfold3_trunk", "PF_TRACE_SKIP_MASK", True),
    ("openfold3_template", "TMPL_DEDUP", True),
    ("openfold3_diffusion", "DC_PAIR_FUSE", True),
    ("openfold3_diffusion", "DC_PAIR_SPLIT", True),
    ("openfold3_diffusion", "DC_WS", "3"),
    ("openfold3_diffusion_transformer", "DIT_10X12", True),
    ("openfold3_diffusion_transformer", "DIT_LOFI_MASK", "hoist,fc12,gres,attn,zb,qkv"),
    ("openfold3_diffusion_transformer", "ADALN_B8OUT", True),
    ("openfold3_diffusion_transformer", "ADALN_G1_FAST", True),
    ("openfold3_diffusion_transformer", "ADALN_FSIG", True),
    ("openfold3_atom_transformer", "ATOM_DIT_B8", True),
    ("openfold3_atom_transformer", "ATOM_LIN_LOFI", True),
    ("openfold3_sample_diffusion", "EDM_FUSED", True),
    ("openfold3_sample_diffusion", "NZ_BF16", True),
    ("openfold3_sample_diffusion", "STAGE_MODE", "dev"),
    ("openfold3_sample_diffusion", "COMPACT_MEAN", True),
    ("openfold3_confidence", "CONF_DIST_FUSE", True),
    ("openfold3_confidence", "CONF_SLICE_D2H", True),
    ("openfold3_confidence", "PACK_D2H", True),
    ("openfold3_host_prep", "COMPACT_APC", True),
    ("openfold3_host_prep", "DEV_LQ", True),
    ("openfold3_fold", "SASA_PN", 200),
)
_OF3_WH_FAST_KNOBS = (
    ("triatt_sdpa_tail", "K_BUF_OVERRIDE", 2),
    ("triatt_sdpa_tail", "GATE_LUT2", True),
    ("triatt_sdpa_tail", "WH_ZT_SPLIT", True),
    ("triatt_sdpa_tail", "WH_GATE_PACK_THREAD", True),
    ("triatt_ln", "LN_MMRED_FAST", True),
    ("triatt_ln", "MV_CACHE", True),
    ("triatt_ln", "BIAS_B8_MULTI", True),
    ("trimul_tail", "T1_GATH_WR", 8),
    ("trimul_tail", "T1_ZPIPE", 2),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T2_PSIG_FIRST", True),
    ("bmm_res", "W_TRID", True),
    ("dit_mcast", "SIG_POLY", True),
    ("dit_mcast", "SILU_POLY", True),
    ("tenstorrent", "OF3_APB_L1O", True),
    ("openfold3_template", "TMPL_DEDUP", True),
    ("openfold3_diffusion_transformer", "ADALN_B8OUT", True),
    ("openfold3_diffusion_transformer", "ADALN_G1_FAST", True),
    ("openfold3_diffusion_transformer", "ADALN_FSIG", True),
    ("openfold3_confidence", "CONF_DIST_FUSE", True),
    ("openfold3_confidence", "CONF_SLICE_D2H", True),
    ("openfold3_confidence", "PACK_D2H", True),
    ("openfold3_sample_diffusion", "NZ_BF16", True),
    ("openfold3_sample_diffusion", "STAGE_MODE", "dev"),
    ("openfold3_sample_diffusion", "COMPACT_MEAN", True),
    ("openfold3_host_prep", "COMPACT_APC", True),
    ("openfold3_host_prep", "DEV_LQ", True),
    ("openfold3_fold", "SASA_PN", 200),
)
# whx-of3-esmf dit64_ptpb (S11+S512 wormhole_b0 PASS, 44/44 paired folds each, 0 failed/non-finite, 1000 MHz on .110;
# state/whx/grade-of3-s512-dit64_ptpb.md and grade-of3-s11-dit64_ptpb.md):
# S512 -18.68% (31.809 -> 26.141 s, docking 24 -> 24/44, 0.900 A vs 2.278 A floor);
# S11 -6.58% (pLDDT +0.0034, ipTM +0.0021, 9TY2 reproducible median 0.198 A vs 0.6 A kill bar).
# openbind dit64 (wh_ob_dit64_g1 S11 + wh_ob_dit64_g512 S512 wormhole_b0 PASS, 44/44 paired folds each, 0 failed,
# .103 1000 MHz; wh_ob_dit64_ab: 11.240 -> 10.501 s, -6.57%):
# S11: CA-lDDT +0.0000, pLDDT -0.0001, ipTM +0.0002, docking 26 -> 26/44, pose med 0.160 A vs 1.055 A floor.
# S512: CA-lDDT -0.0004, pLDDT +0.0001, ipTM -0.0007, docking 29 -> 29/44, pose med 0.369 A vs 0.483 A floor.
_OF3_WH_FAST_DIT64 = frozenset({
    "dit_gres_64", "dit_fc12g_b2a_64", "dit_fc12g_fpu", "dit_qkvg_64", "dit_qkvg_sig",
    "dit_cond_l1", "dit_sig_cons", "adaln_at", "atom_dit_fuse",
})
# whx-of3-w2 stack (g11nt_dd86158e6f S11 + g512nt_dd86158e6f S512 wormhole_b0 PASS, 44/44 paired folds each,
# 0 failed/non-finite/OOM, 1000 MHz on .108; state/whx/OF3-W2.md):
# S11: DockQ -0.0035 [-0.0086, +0.0009], lDDT-CA -0.0009, TM -0.0009, docking 22 -> 22/44,
#      pose med 0.658 A vs 1.266 A floor, 9TY2 med 0.277 A; speed -0.65% (GEO 0.9935).
# S512: DockQ +0.0055 [-0.0013, +0.0153], lDDT-CA +0.0015, TM +0.0059, ipTM +0.0138, docking 22 -> 23/44,
#       pose med 0.900 A vs 4.750 A floor; NO-JIT speed -5.16% (all 4 seeds GEO 0.9032).
# cdk2x2_512 (w9a/w9b, 1000 MHz, --repeat 3): 9.958 -> 9.431 s (-5.29% c21) / 10.029 -> 9.431 s (-5.96% c23).
# OpenBind-0 Wormhole --fast promotes _OF3_WH_FAST_W2 and _OF3_WH_FAST_KNOBS (+ _OF3_T1_NB_8).
# Grades (.103 UF-EV-A2-GWH01, 1000 MHz, w5b0ee52524, 44 paired folds each, 0 failed/non-finite):
# S512 PASS (grade-wh_ob_w2-g512.md): DockQ +0.0019 [-0.0078, +0.0136], lDDT-CA +0.0001, TM +0.0026,
#       pLDDT +0.0004, ipTM -0.0020, docking 29 -> 30/44 (68.2%), pose med 0.352 A vs 0.556 A floor,
#       repro subset (5/11) med 0.161 A max 0.444 A; speed median -6.36% (-2.38% to -6.93%, 11/11 faster).
# S11 PASS (grade-wh_ob_w2-g1.md): DockQ -0.0097 [-0.0192, -0.0003], lDDT-CA -0.0006, TM -0.0062,
#      pLDDT +0.0016, ipTM +0.0114, docking 26 -> 25/44 (56.8%), repro subset (9LLG) med 0.143 A max 0.154 A;
#      speed median -1.31% (-3.00% to +0.27%, 10/11 faster).
# cdk2x2_512 (1000 MHz): .103 load ~40 10.383 -> 9.735 s (-6.24%), .108 unloaded 10.244 -> 9.554 s (-6.74%).
_OF3_WH_FAST_W2 = frozenset({
    "dit_w8", "dit_qkvf_h2", "dit_shoist",
    "triatt_q10", "triatt_tail_wh_noc", "triatt_ln_w8", "triatt_tail_wh_gpt",
    "trimul_ln_fused", "t1_lut2z_ns",
    "apb_qkvf_bf16", "of3_nproj_pre", "of3_alg_update",
    "trimul_t2pk", "t2_sig_lut2", "t2_ln_fold_gb", "t2_wh_h3_m4", "trimul_t2_w8",
})
# OpenFold3 Wormhole --fast promotes the graded b2o + pair_bfp8z + bit-exact EDM/DC_WS/DiT stack
# (wh_of3_b2o_g1 S11 + wh_of3_b2o_g512 S512 wormhole_b0 PASS, 44/44 paired folds each, 0 failed/non-finite,
# .103 UF-EV-A2-GWH01 1000 MHz, w43b0385210):
# S512 PASS (grade-wh_of3_b2o-g512.md): DockQ -0.0110 [-0.0375, +0.0219], lDDT-CA -0.0011, TM -0.0027,
#       pLDDT -0.0074 [-0.0124, -0.0017], ipTM -0.0097, docking 23 -> 24/44 (54.5%); speed 11/11 faster (-0.59% med, 5 samples).
# S11 PASS (grade-wh_of3_b2o-g1.md): DockQ -0.0389 [-0.1362, +0.0210], lDDT-CA -0.0048, TM -0.0118,
#       pLDDT -0.0136 [-0.0181, -0.0081], ipTM -0.0097, docking 22 -> 20/44 (45.5%), repro (9TY2) med 0.539 A.
# cdk2x2_512 (.103, 1000 MHz, n=4): wh_of3_w4_ab pair_z8_ptpb_b2 9.653 -> 9.326 s (-3.39%, 4/4);
#       wh_of3_w5_ab of3_exact_z8_ptpb_b2o 9.659 -> 9.470 s (-1.96%, 4/4, load 34-37).
_OF3_WH_FAST_B2O_LEVERS = frozenset({
    "dit_mask_chain", "dit_mask_mcast", "dit_sparse_a2t", "pair_bfp8z", "of3_pair_bfp8z",
})
_OF3_WH_FAST_B2O_KNOBS = (
    ("pair_trans_pb", "B_MODE", 1),
    ("pair_trans_pb", "FC3_SEP", 0),
    ("pair_trans_pb", "R_PACE", 2),
    ("pair_trans_pb", "HM_B8", True),
    ("pair_trans_pb", "HM_Z8", True),
    ("pair_trans_pb", "OUT_Z8", True),
    ("pair_trans_pb", "W8", True),
    ("pair_trans_pb", "ACT8", 3),
    ("pair_trans_pb", "INTER_BF16", 1),
    ("pair_trans_pb", "ALL_BF16", 0),
    ("openfold3_diffusion", "DC_WS", "2"),
    ("openfold3_sample_diffusion", "EDM_FUSED", True),
    ("openfold3_sample_diffusion", "EDM_BULK", True),
)
# OpenBind-0 Wormhole --fast promotes the same graded b2o + pair_bfp8z + bit-exact EDM/DC_WS/DiT stack
# (wh_ob_b2o_g1 S11 + wh_ob_b2o_g512 S512 wormhole_b0 PASS, 44/44 paired folds each, 0 failed/non-finite,
# .103 UF-EV-A2-GWH01 1000 MHz, w43b0385210):
# S512 PASS (grade-wh_ob_b2o-g512.md): DockQ -0.0196 [-0.0734, +0.0197], lDDT-CA +0.0001, TM -0.0232 [-0.0510, -0.0004],
#       pLDDT +0.0030 [-0.0028, +0.0092], ipTM +0.0196, docking 30 -> 29/44 (65.9%), repro (5/11) med 0.563 A;
#       speed 10/11 faster (-0.66% med, 5 samples). Watch: 9W8A_512 DockQ -0.250 (pLDDT +0.026).
# S11 PASS (grade-wh_ob_b2o-g1.md): DockQ -0.0056 [-0.0679, +0.0511], lDDT-CA -0.0014, TM -0.0116,
#       lRMSD -3.5624 [-7.2623, -0.1975], pLDDT -0.0067 [-0.0151, -0.0008], ipTM -0.0218,
#       docking 25 -> 27/44 (61.4%); speed 11/11 faster (-1.59% med, 5 samples).
#       Watch: 9LV4 pLDDT -0.043, 9HL2 DockQ -0.260, repro subset (3/11: 9HL2, 9LLG, 9LV4) med 1.826 A max 3.517 A.
# cdk2x2_512 (.103, 1000 MHz, n=4): wh_of3_b2o_w6_ab ob_b2o_full 9.631 -> 9.340 s (-0.291 s, -3.02%, below 9.57 s GREEN).
# OpenFold3 and OpenBind-0 Wormhole --fast add opm_fused_chunked (capped on WH to st<=128, S<=4096 in opm_fused.py).
# OpenFold3 grades (.103 UF-EV-A2-GWH01, 1000 MHz, w43b0385210, 44 paired folds each, 0 failed/non-finite):
# S11 PASS (grade-wh_of3_fast_il4_g1-f2.md; f1 il4/wmc was bit-identical to f0): dockq +0.0265, lddt_ca -0.0015,
#   tm +0.0078, lrmsd -1.5624, irmsd -0.8684, plddt -0.0002, iptm -0.0159, docking 20 -> 21/44 (47.7%).
# S512 PASS (grade-wh_of3_fast_il4_g512-f2.md; f1 il4/wmc was bit-identical to f0): dockq -0.0004, lddt_ca +0.0029,
#   tm -0.0024, lrmsd -0.0150, irmsd -0.2000, plddt +0.0045, iptm +0.0082, docking 24 -> 24/44 (54.5%).
# cdk2x2_512 (wh_of3_ob_w14_ab of3_fast_fc_only, 1000 MHz, n=4): 9.465 -> 9.164 s (-0.301 s, -3.18%, 4/4).
# OpenBind-0 grades (1000 MHz, w43b0385210, 44 paired folds each, 0 failed/non-finite):
# S11 PASS (wh_ob_fast_fc_il4_g1_grade.json): dockq +0.0005, lddt_ca +0.0001, tm -0.0002, lrmsd -0.0216,
#   irmsd +0.0179, plddt -0.0001, iptm -0.0055, docking 27 -> 27/44 (61.4%), pose med 0.000 A (floor 2.063 A).
# S512 PASS (grade-wh_ob_fast_fc_il4_g512-f1-11of11.md): dockq +0.0002, lddt_ca -0.0001, tm -0.0003,
#   lrmsd -0.0076, irmsd -0.0051, plddt +0.0001, iptm -0.0010, docking 29 -> 29/44 (65.9%), pose med 0.000 A (floor 1.416 A).
_OF3_WH_FAST_OPM_FC = frozenset({"opm_fused_chunked"})
WH_MODEL_LEVERS = {
    "openfold3": (
        WH_NORMAL_LEVERS | WH_NORMAL_MODEL_LEVERS["openfold3"],
        WH_FAST_LEVERS | _OF3_WH_FAST_DIT64 | _OF3_WH_FAST_W2 | _OF3_WH_FAST_B2O_LEVERS | _OF3_WH_FAST_OPM_FC),
    "openbind": (
        WH_NORMAL_LEVERS | WH_NORMAL_MODEL_LEVERS["openbind"],
        WH_FAST_LEVERS | _OF3_WH_FAST_DIT64 | _OF3_WH_FAST_W2 | _OF3_WH_FAST_B2O_LEVERS | _OF3_WH_FAST_OPM_FC),
}
# OpenBind-0 Blackhole normal promotes graded PLNPB + EX_NOS + opm_fused_chunked (bh_ob_norm_nosparse_g{1,512} f2),
# plus WHNORM (dit_fuse, dit_l1, dit_kl1, apb_ln, trimul_sig6; bh_ob_norm_whnorm_g{1,512} f2).
# Grades (qb1/qb2 p150a, 1331-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - PLNPB+EX_NOS+fc (landed 3404a950ae): S11 PASS, S512 PASS; page ob_plnpb_nosparse_fc 9.320 -> 8.391 s (-9.97%).
# - +WHNORM S11 PASS (grade-bh_ob_norm_whnorm_g1-f2-11of11.md): dockq +0.0132 [-0.0072, +0.0379],
#   lddt_ca +0.0009, tm +0.0106 [+0.0003, +0.0237], lrmsd -2.6766, irmsd -1.1930, plddt -0.0021, iptm -0.0073,
#   docking 26 -> 26/44 (59.1%), pose med 1.119 A vs A/A 1.268 A, repro (3/11) med 0.543 A,
#   deep-MSA warm med f2/f0 -14.82% (f2/f1 -11.25%).
# - +WHNORM S512 PASS (grade-bh_ob_norm_whnorm_g512-f2-11of11.md): dockq +0.0028 [-0.0020, +0.0083],
#   lddt_ca +0.0006, tm -0.0031, lrmsd -0.5529, irmsd -0.0392, plddt -0.0003, iptm +0.0112 [+0.0040, +0.0199],
#   docking 30 -> 30/44 (68.2%), pose med 0.207 A vs A/A 0.285 A, repro (7/11) med 0.141 A,
#   deep-MSA warm med f2/f0 -12.05% (f2/f1 -10.28%).
# cdk2x2_512 (bh_ob_of3_norm_w6_ab, qb2 1340/1340 MHz, n=4): ob_nos_whnorm_nofc 8.807 -> 7.184 s (-18.43%).
_OB_BH_NORMAL_PLNPB_EXNOS_FC = frozenset({
    "pair_ln", "pair_ln_hm", "pair_trans_pb", "ws_resid", "transition_b8",
    "dit_mask_chain", "dit_mask_mcast", "of3_nproj_pre", "of3_alg_update",
    "adaln_mod", "atom_dit_fuse", "conf_dev_s", "opm_fused_chunked",
})
_OB_BH_NORMAL_WHNORM = frozenset({"dit_fuse", "dit_l1", "dit_kl1", "apb_ln", "trimul_sig6"})
# OpenBind-0 Blackhole normal also promotes graded BHTRK stack (bh_ob_norm_bhtrk_g{1,512} f2, with triatt_sdpa_tail).
# Grades (qb1/qb2 p150a, 1325-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - S11 PASS (grade-bh_ob_norm_bhtrk_g1-f2-11of11.md): dockq +0.0162 [-0.0097, +0.0495], lddt_ca -0.0005,
#   tm +0.0117, lrmsd -1.4800, irmsd -1.0819, plddt -0.0020, iptm -0.0116, docking 26 -> 26/44 (59.1%),
#   pose med 0.785 A vs A/A 1.115 A, repro (3/11) med 0.380 A, deep-MSA warm med f2/f0 -17.20% (11/11 faster, f2/f1 -0.12% 7/11).
# - S512 PASS (grade-bh_ob_norm_bhtrk_g512-f2-11of11.md): dockq +0.0096 [-0.0057, +0.0306], lddt_ca +0.0008,
#   tm +0.0042, lrmsd -1.4968 [-3.4056, -0.0652], irmsd -0.2520, plddt -0.0015, iptm +0.0072,
#   docking 30 -> 31/44 (70.5%), pose med 0.477 A vs A/A 0.285 A, repro (7/11) med 0.272 A,
#   deep-MSA warm med f2/f0 -16.12% (11/11 faster, f2/f1 -3.04% 11/11 faster).
_OB_BH_NORMAL_BHTRK = frozenset({
    "ref_memo", "triatt_sdpa_tail", "triatt_sdpa_f32s", "triatt_k1",
    "triatt_tail_t_pipe", "pair_x8t", "trimul_x8", "trimul_t1_hrr", "trimul_bres_bh",
})
# OpenFold3 Blackhole normal promotes graded EX_NOS + opm_fused_chunked (bh_of3_norm_exnos_fc_g{1,512} f2).
# Grades (qb1/qb2 p150a, 1328-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - S11 PASS (grade-bh_of3_norm_exnos_fc_g1-f2-11of11.md): dockq -0.0015 [-0.0063, +0.0039],
#   lddt_ca -0.0007, tm -0.0015, lrmsd +0.1951, irmsd -0.0465, plddt -0.0009, iptm -0.0099,
#   docking 19 -> 19/44 (43.2%), pose med 0.679 A vs A/A 1.580 A, repro (2/11) med 0.144 A,
#   deep-MSA warm med f2/f0 -16.23% (f2/f1 -1.47%).
# - S512 PASS (grade-bh_of3_norm_exnos_fc_g512-f2-11of11.md): dockq +0.0029 [-0.0057, +0.0144],
#   lddt_ca -0.0001, tm +0.0064, lrmsd -2.2073, irmsd -0.7198, plddt +0.0025, iptm -0.0016,
#   docking 24 -> 24/44 (54.5%), pose med 1.544 A vs A/A 1.708 A, repro (2/11) med 0.613 A,
#   deep-MSA warm med f2/f0 -15.87% (f2/f1 -0.04%).
# cdk2x2_512 (bh_of3_ob_w10_ab, qb1 1350/1350 MHz, n=4): of3_norm_exnos_fc 5.958 -> 5.544 s (-6.95%).
_OF3_BH_NORMAL_EXNOS_FC = frozenset({
    "dit_mask_chain", "dit_mask_mcast", "of3_nproj_pre", "of3_alg_update",
    "adaln_mod", "atom_dit_fuse", "conf_dev_s", "opm_fused_chunked",
})
# OpenFold3 Blackhole normal also promotes graded DITOPT + pair_ln_hm (bh_of3_norm_ditopt_g{1,512} f1).
# Grades (qb1/qb2 p150a, 1328-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - S11 PASS (grade-bh_of3_norm_ditopt_g1-f1-full11.md): dockq +0.0174 [-0.0334, +0.0873],
#   lddt_ca +0.0005, tm +0.0074, lrmsd -1.2748, irmsd -0.2794, plddt -0.0009, iptm -0.0083,
#   docking 19 -> 20/44 (45.5%), pose med 0.896 A vs A/A 1.580 A, repro (2/11) med 0.337 A,
#   deep-MSA warm med f1/f0 -18.29% (11/11 faster).
# - S512 PASS (grade-bh_of3_norm_ditopt_g512-f1-11of11.md): dockq +0.0076 [-0.0112, +0.0309],
#   lddt_ca +0.0001, tm +0.0132, lrmsd -2.2823, irmsd -0.4491, plddt +0.0024 [+0.0009, +0.0038],
#   iptm -0.0028, docking 24 -> 23/44 (52.3%), pose med 1.428 A vs A/A 1.708 A, repro (2/11) med 1.517 A,
#   deep-MSA warm med f1/f0 -19.35% (11/11 faster).
# cdk2x2_512 (bh_of3_ob_w11_ab, qb1 1350/1350 MHz, n=4): of3_norm_exnos_ditopt_fc_pro 6.034 -> 5.347 s (-11.39%).
_OF3_BH_NORMAL_DITOPT = frozenset({
    "dit_qbox", "dit_q128", "dit_sdpa_rd", "dit_shoist", "ws_psilu", "pair_ln_hm",
})
# OpenBind-0 Blackhole normal promotes -trimul_t2cm + _OB_BH_NORMAL_DITOPT + _OF3_BH_NORMAL_SK_KNOBS.
# OpenFold3 Blackhole normal promotes _OF3_BH_NORMAL_SK_KNOBS on top of bh6 (_OF3_BH_NORMAL_DITOPT).
# Grades (qb1/qb2 p150a, 1328-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - OF3 S11 PASS (grade-bh_of3_norm_ditopt_fc_sk_g1-11of11.md): dockq +0.0011 [-0.0469, +0.0485],
#   lddt_ca +0.0000, tm +0.0019, lrmsd -0.5523, irmsd -0.1167, plddt -0.0009, iptm -0.0101,
#   docking 19 -> 19/44 (43.2%), pose med 0.621 A vs A/A 1.580 A, deep-MSA warm med -17.34% (11/11 faster).
# - OF3 S512 PASS (grade-bh_of3_norm_ditopt_fc_sk_g512-11of11.md): dockq -0.0031 [-0.0134, +0.0039],
#   lddt_ca +0.0009, tm -0.0026, lrmsd +1.0723, irmsd +0.2263, plddt +0.0047 [+0.0012, +0.0098],
#   iptm -0.0024, docking 24 -> 23/44 (52.3%), pose med 1.084 A vs A/A 1.708 A, deep-MSA warm med -17.71% (10/11 faster).
#   cdk2x2_512 (bh_of3_ob_w16_ab, qb2 1337/1346.5 MHz, n=4): of3_norm_exnos_ditopt_fc_sk 5.642 -> 5.009 s (-11.22%).
# - OB S11 PASS (grade-bh_ob_norm_bhtrk_ditopt_not2cm_sk_g1-11of11.md): dockq -0.0084 [-0.0197, +0.0022],
#   lddt_ca -0.0010, tm -0.0039, lrmsd -1.1228, irmsd -0.6202, plddt -0.0027, iptm -0.0156,
#   docking 26 -> 24/44 (54.5%), pose med 0.654 A vs A/A 1.282 A, deep-MSA warm med -17.45% (11/11 faster).
# - OB S512 PASS (grade-bh_ob_norm_bhtrk_ditopt_not2cm_sk_g512-11of11.md): dockq +0.0001 [-0.0073, +0.0080],
#   lddt_ca +0.0005, tm -0.0004, lrmsd +0.2512, irmsd +0.2036, plddt -0.0018 [-0.0034, -0.0001],
#   iptm +0.0032, docking 30 -> 30/44 (68.2%), pose med 0.401 A vs A/A 0.285 A, deep-MSA warm med -16.72% (11/11 faster).
#   cdk2x2_512 (bh_of3_ob_w15_ab, qb2 1343.5 MHz, n=4): ob_norm_whnorm_bhtrk_ditopt_not2cm_fc_sk 8.793 -> 5.874 s (-33.20%).
_OB_BH_NORMAL_DITOPT = frozenset({
    "dit_qbox", "dit_q128", "dit_sdpa_rd", "dit_shoist", "ws_psilu",
})
# OpenBind-0 Blackhole --fast promotes the 4 trimul_tail fg_b8 knobs (already inside _OF3_BH_FAST_KNOBS for
# openfold3). Isolates BMM_RES [2200, 2200] -> [2200, 0] at S=512 without the pLDDT drop from full _OF3_BH_FAST_KNOBS.
# Note: trimul_tail.py gates bh_fg on not is_wormhole(), pkey == (4, 8, 4), and (B, S) == (1, 512), so S != 512 is bit-identical.
# Grades (qb2 p150a, 1343 MHz med, t0765b9ca1):
# - OB S512 PASS (grade-bh_ob_fast_t1_fg_b8_g512-11of11.md, 44 paired folds, 0 failed/non-finite):
#   dockq -0.0073 [-0.0232, +0.0116], lddt_ca +0.0011 [-0.0002, +0.0030], tm -0.0010,
#   plddt -0.0002 [-0.0009, +0.0005], iptm -0.0020, docking 29 -> 29/44 (65.9%),
#   pose med 0.480 A vs A/A 0.654 A (kill bar 0.6 A), repro (5/11) med 0.104 A,
#   deep-MSA warm med -1.54% (10/11 faster).
# - OB S11 full 11/11 (grade-bh_ob_fast_t1_fg_b8_g1-f1-11of11.md, 44 paired folds, 0 failed/non-finite):
#   bit-for-bit identical (0.000 A max dev on all 44 paired folds) due to (B, S) == (1, 512) gate.
# - cdk2x2_512 (bh_of3_ob_w21_ab, qb2 1350/1346.5 MHz, n=4): 3.643 -> 3.498 s (-0.145 s, -3.98%).
# Adds T1_FG_G8 (gated on not is_wormhole() and pkey == (4, 8, 4), so both S=512 and S=11 graded):
# - OB S512 PASS (bh_ob_fast_t1_fg_b8_g8_g512, 44 paired folds, 0 failed):
#   dockq -0.0252 [-0.0406, -0.0115], lddt_ca -0.0009 [-0.0022, +0.0000], tm -0.0064 [-0.0111, -0.0022],
#   plddt -0.0002 [-0.0012, +0.0007], iptm -0.0056 [-0.0112, -0.0004], docking 29 -> 28/44 (63.6%),
#   pose med 0.583 A vs A/A 0.654 A (kill bar 0.6 A), repro (5/11) med 0.171 A,
#   deep-MSA warm med -1.59% (-0.203 s, 10/11 faster).
# - OB S11 PASS (grade-bh_ob_fast_t1_fg_b8_g8_g1-f1-11of11.md, 44 paired folds, 0 failed):
#   dockq -0.0125 [-0.0353, +0.0031], lddt_ca +0.0007 [-0.0003, +0.0018], tm +0.0037 [-0.0051, +0.0144],
#   lrmsd +0.5259 [-2.5584, +4.3270], irmsd +0.5212 [-0.1028, +1.5645], plddt -0.0001 [-0.0010, +0.0007],
#   iptm +0.0033 [-0.0039, +0.0105], docking 28 -> 28/44 (63.6%),
#   pose med 0.481 A vs A/A 1.202 A (kill bar 0.6 A), repro (2/11) med 0.105 A.
# - cdk2x2_512 (bh_of3_ob_w22_ab, qb2 1334.0/1350.0 MHz, n=4): 3.639 -> 3.412 s (-0.227 s, -6.24%).
_OB_BH_FAST_T1_FG_B8_KNOBS = (
    ("trimul_tail", "T1_LUT2Z_PIPE", False),
    ("trimul_tail", "T1_FG_B8", True),
    ("trimul_tail", "T1_FG_AB", True),
    ("trimul_tail", "T1_FG_IL", 16),
    ("trimul_tail", "T1_FG_G8", True),
)
_OF3_BH_NORMAL_SK_KNOBS = (
    ("openfold3_trunk", "PF_TRACE", True),
    ("openfold3_trunk", "PF_TRACE_SKIP_MASK", True),
    ("openfold3_template", "TMPL_DEDUP", True),
    ("openfold3_sample_diffusion", "EDM_FUSED", True),
    ("openfold3_sample_diffusion", "EDM_BULK", True),
    ("openfold3_sample_diffusion", "STAGE_MODE", "dev"),
    ("openfold3_sample_diffusion", "COMPACT_MEAN", True),
    ("openfold3_confidence", "CONF_DIST_FUSE", True),
    ("openfold3_confidence", "CONF_SLICE_D2H", True),
    ("openfold3_confidence", "PACK_D2H", True),
    ("openfold3_host_prep", "COMPACT_APC", True),
    ("openfold3_host_prep", "DEV_LQ", True),
    ("openfold3_fold", "SASA_PN", 200),
    ("openfold3_diffusion", "DC_WS", "2"),
)
# OpenFold3 & OpenBind-0 Blackhole --fast add graded opm_fused_chunked (uncapped on BH per opm_fused.py).
# Grades (qb1/qb2 p150a, 1337-1350 MHz, te51d95dc2, 44 paired folds each, 0 failed/non-finite):
# - OF3 S11 PASS (grade-bh_of3_fast_fc_g1-f1-11of11.md): dockq +0.0039 [-0.0021, +0.0103], lddt_ca -0.0002,
#   docking 24 -> 24/44 (54.5%), pose med 1.102 A vs A/A 1.630 A, repro (1/11) med 0.158 A, deep-MSA -1.90%.
# - OF3 S512 PASS (grade-bh_of3_fast_fc_g512-f1-11of11.md): dockq +0.0047 [-0.0158, +0.0220], lddt_ca +0.0002,
#   docking 19 -> 18/44 (40.9%), pose med 1.811 A vs A/A 3.207 A, repro (1/11) med 0.155 A, deep-MSA -0.84%.
#   cdk2x2_512 (qb2 1337/1340.5 MHz, n=4): of3_fast_fc 3.335 -> 3.253 s (-2.46%).
# - OB S11 PASS (grade-bh_ob_fast_sk_fc_g1-f2-11of11.md): dockq +0.0366 [+0.0039, +0.0872], lddt_ca -0.0002,
#   docking 28 -> 28/44 (63.6%), pose med 0.572 A vs A/A 1.123 A, repro (4/11) med 0.110 A, deep-MSA -2.49%.
# - OB S512 PASS (grade-bh_ob_fast_sk_fc_g512-f2-11of11.md): dockq -0.0011 [-0.0116, +0.0098], lddt_ca -0.0002,
#   docking 29 -> 29/44 (65.9%), pose med 0.820 A vs A/A 0.955 A, repro (4/11) med 0.115 A, deep-MSA -1.35%.
#   cdk2x2_512 (qb1 1350/1350 MHz, n=4): ob_fast_fc 4.197 -> 4.008 s (-4.50%).
_OF3_BH_FAST_OPM_FC = frozenset({"opm_fused_chunked"})
# OpenBind-0 Blackhole --fast promotes the graded 2x+25x stack without _OF3_BH_FAST_3X or _OF3_BH_FAST_KNOBS
# (so triatt_ln.BIAS_B8 stays False and ending bias_heads stays bit-exact BF16). Normal stays on NORMAL_LEVERS.
# Grades (qb1 p150a, 1350 MHz, w584bb61960, 44 paired folds each, 0 failed/non-finite):
# S512 PASS (state/spd/grade-n25nk-g512-11of11.md): dockq -0.0029 [-0.0138, +0.0083], lddt_ca -0.0006,
# tm +0.0142, plddt +0.0013, iptm +0.0143, docking 29/44 -> 29/44 (65.9%), median speed -33.2% (page -38.2%).
# S11 PASS (state/spd/grade-n25nk-g1-11of11.md): dockq -0.0434 [-0.1125, +0.0015], lddt_ca -0.0004,
# tm +0.0015, plddt -0.0044, iptm -0.0268, docking 25/44 -> 28/44 (63.6%), repro med 0.543 A, median speed -29.3%.
# One-sample folds take the cross-fold step at B=1 (`of3_single_many`), which keeps atoms padded to NP end to
# end and moves the EDM work the per-fold path repeats; OpenBind-0 also takes that step's fused/bulk EDM, its
# device-resident schedule and the packed atom->token mean. Blackhole --fast only.
# A/B (spd-m-of3-11 `bh_of3_many_ab`, qb2 p300c card 0, 512 tokens, 1 sample, 8 pairs per model, AICLK >= 1262):
#   openfold3 2.883 -> 2.730 s, median of pairs -5.28 %, 8/8 negative; openbind 3.107 -> 2.949 s, -5.12 %, 8/8.
# Grade PASS, both models (`bh_of3_many_fast_g512`, 11 complexes, 44 paired folds each, 0 failed/non-finite):
#   openfold3 lddt_ca -0.0050 [-0.0171, +0.0025], plddt -0.0011, dockq +0.0011, docking 12 -> 12/44,
#     same-seed top pose median 0.489 A against an A/A seed floor of 9.292 A, 0 of 11 complexes above their own floor.
#   openbind lddt_ca +0.0002 [-0.0002, +0.0005], plddt -0.0001, dockq +0.0006, docking 26 -> 26/44,
#     pose median 0.111 A (A/A floor 2.083 A); on its 3 most reproducible complexes median 0.069 A, max 0.168 A,
#     against the 0.6 A kill bar.
_OF3_BH_FAST_SINGLE_MANY = frozenset({"of3_single_many"})
_OB_BH_FAST_SINGLE_MANY = _OF3_BH_FAST_SINGLE_MANY | {"edm_fused", "edm_bulk", "edm_stage_dev", "edm_compact_mean"}
BH_MODEL_LEVERS = {
    "openfold3": (
        NORMAL_LEVERS - {"trimul_t2cm"} | NORMAL_MODEL_LEVERS["openfold3"] | _OF3_BH_TRUNK
        | {"pair_trans_pb", "ws_resid", "transition_b8", "pair_ln"} | _OF3_BH_NORMAL_EXNOS_FC | _OF3_BH_NORMAL_DITOPT,
        FAST_LEVERS - {"trimul_t2cm"} | _OF3_BH_TRUNK | {"ws_lut2", "dit_hifi2"} | _OF3_BH_FAST_2X | _OF3_BH_FAST_25X | _OF3_BH_FAST_3X | _OF3_BH_FAST_OPM_FC | _OF3_BH_FAST_SINGLE_MANY),
    "openbind": (
        NORMAL_LEVERS - {"trimul_t2cm"} | _OB_BH_NORMAL_PLNPB_EXNOS_FC | _OB_BH_NORMAL_WHNORM | _OB_BH_NORMAL_BHTRK | _OB_BH_NORMAL_DITOPT,
        FAST_LEVERS - {"trimul_t2cm"} | _OF3_BH_TRUNK | {"ws_lut2", "dit_hifi2"} | _OF3_BH_FAST_2X | _OF3_BH_FAST_25X | _OF3_BH_FAST_OPM_FC | _OB_BH_FAST_SINGLE_MANY),
}

def kabsch_rmsd(pred_ca, gt_ca):
    """Optimal-superposition Cα-RMSD (Kabsch). pred_ca, gt_ca: [N, 3].

    Kept as a name because scripts/ and the gates import it; the maths is in
    ``tt_bio.align``, shared with pxdesign's structure writer.
    """
    return align.rmsd(pred_ca, gt_ca)


def load_pdb_ca(pdb_path):
    """Parse one Cα per residue from a PDB file -> [n_res, 3] float64."""
    pts, seen = [], set()
    with open(pdb_path) as f:
        for line in f:
            if not (line.startswith("ATOM") or line.startswith("HETATM")):
                continue
            if line[12:16].strip() != "CA":
                continue
            uid = (line[21].strip(), int(line[22:26].strip()))
            if uid in seen:
                continue
            seen.add(uid)
            pts.append((float(line[30:38]), float(line[38:46]), float(line[46:54])))
    return torch.tensor(pts, dtype=torch.float64)


# AF3 noise schedule (Page 24) and Algorithm 19 augmentation, replicated host-side
# so fold() can run a fresh rollout without the CPU reference package (the device env
# does not import openfold3). Bit-exact vs openfold3.core.model.structure.diffusion_module
# .create_noise_schedule and .augmentation.sample_rotations.

@dataclass
class OpenFold3FoldResult:
    """Confidence-ranked OF3 ensemble result."""

    samples: list[torch.Tensor]
    confidence: list[dict]
    best_index: int

    @property
    def coordinates(self) -> torch.Tensor:
        return self.samples[self.best_index]


_SASA_WORKER_SCRIPT = r"""
import pickle, struct, sys
import numpy as np
import biotite.structure as struc

stdin = sys.stdin.buffer
stdout = sys.stdout.buffer
def _read_exact(n):
    buf = bytearray(n)
    mv = memoryview(buf)
    got = 0
    while got < n:
        k = stdin.readinto(mv[got:])
        if not k:
            return None
        got += k
    return bytes(buf)

while True:
    hdr = _read_exact(4)
    if hdr is None:
        break
    (n,) = struct.unpack("<I", hdr)
    payload = _read_exact(n)
    if payload is None:
        break
    msg = pickle.loads(payload)
    if len(msg) == 4:
        # One slice of each chain's atoms: float32 areas back to back, for the caller to join.
        chains_meta, coords, sasa_pn, (part, n_parts) = msg
        areas = []
        for idxs, res_ids, res_names, vdw, maxima in chains_meta:
            arr = struc.AtomArray(len(idxs))
            arr.coord = coords[idxs]
            arr.res_id = res_ids
            arr.res_name = res_names
            keep = np.zeros(len(idxs), dtype=bool)
            keep[part::n_parts] = True
            areas.append(struc.sasa(arr, vdw_radii=vdw, point_number=sasa_pn, atom_filter=keep)[keep])
        out = np.concatenate(areas).astype(np.float32).tobytes()
        stdout.write(struct.pack("<I", len(out)) + out)
        stdout.flush()
        continue
    if len(msg) == 3:
        chains_meta, coords, sasa_pn = msg
    else:
        chains_meta, coords = msg
        sasa_pn = 1000
    values = []
    for idxs, res_ids, res_names, vdw, maxima in chains_meta:
        n_a = len(idxs)
        arr = struc.AtomArray(n_a)
        arr.coord = coords[idxs]
        arr.res_id = res_ids
        arr.res_name = res_names
        atom_sasa = struc.sasa(arr, vdw_radii=vdw, point_number=sasa_pn)
        residue_sasa = struc.apply_residue_wise(arr, atom_sasa, np.sum)
        rasa = np.clip(residue_sasa / maxima, 0, 1)
        half = 12
        smoothed = np.convolve(
            np.pad(rasa, (half, half), mode="reflect"), np.ones(25), mode="valid"
        ) / 25
        values.extend(smoothed)
    val = float(np.mean(np.asarray(values) > 0.581)) if values else 0.0
    stdout.write(struct.pack("<d", val))
    stdout.flush()
"""


_RNG_WORKER_SCRIPT = """
import math, pickle, struct, sys
from multiprocessing import shared_memory
import torch

def _quat_to_rot(q):
    # q: [4] normalized quaternion -> [3, 3]. Standard AF3 quat_to_rot via the
    # symmetric outer-product sum (equivalent to openfold3 ...rigid_utils.quat_to_rot).
    b, c, d, a = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack([
        a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
        2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b),
        2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d,
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def _sample_rotation(generator):
    q = torch.randn(4, dtype=torch.float32, generator=generator)
    q = q / torch.linalg.norm(q)
    return _quat_to_rot(q)

stdin, stdout = sys.stdin.buffer, sys.stdout.buffer
shm = None
shm_name = None
while True:
    hdr = stdin.read(4)
    if not hdr or len(hdr) < 4:
        break
    (nbytes,) = struct.unpack("<I", hdr)
    name, seeds, n_atoms, NP, ns, gamma_0, gamma_min, noise_scale, nz_bf16 = pickle.loads(stdin.read(nbytes))
    if name != shm_name:
        if shm is not None:
            shm.close()
        shm = shared_memory.SharedMemory(name=name)
        from multiprocessing import resource_tracker
        resource_tracker.unregister(shm._name, "shared_memory")
        shm_name = name
    B = len(seeds)
    T = len(ns) - 1
    buf = shm.buf
    off = 0
    xl_bytes = B * NP * 3 * 4
    xl_out = torch.frombuffer(buf, dtype=torch.float32, count=B * NP * 3, offset=off).view(B, NP, 3)
    off += xl_bytes
    rt_bytes = T * B * 3 * 3 * 4
    rt_out = torch.frombuffer(buf, dtype=torch.float32, count=T * B * 9, offset=off).view(T, B, 3, 3)
    off += rt_bytes
    tr_bytes = T * B * 3 * 4
    tr_out = torch.frombuffer(buf, dtype=torch.float32, count=T * B * 3, offset=off).view(T, B, 1, 3)
    off += tr_bytes
    nz_dt = torch.bfloat16 if nz_bf16 else torch.float32
    nz_cnt = T * B * NP * 3
    nz_out = torch.frombuffer(buf, dtype=nz_dt, count=nz_cnt, offset=off).view(T, B, NP, 3)
    xl_out.zero_()
    nz_out.zero_()
    for k in range(B):
        na = int(n_atoms[k])
        gen = torch.Generator().manual_seed(int(seeds[k]))
        xl_out[k, :na] = float(ns[0]) * torch.randn(na, 3, dtype=torch.float32, generator=gen)
        for tau in range(T):
            c_tau = float(ns[tau + 1])
            gamma = gamma_0 if c_tau > gamma_min else 0
            t = float(ns[tau]) * (gamma + 1)
            r = _sample_rotation(gen)
            tr = 1.0 * torch.randn(3, dtype=torch.float32, generator=gen)
            scale = noise_scale * math.sqrt(max(t * t - float(ns[tau]) ** 2, 0.0))
            n = scale * torch.randn(na, 3, dtype=torch.float32, generator=gen)
            rt_out[tau, k].copy_(r.t())
            tr_out[tau, k, 0].copy_(tr)
            nz_out[tau, k, :na].copy_(n)
    stdout.write(b"\x01")
    stdout.flush()
"""


class _RngWorker:
    """Persistent zero-GIL subprocess filling (xl_init, rt_B, tr_B, nz_B) into SharedMemory."""
    def __init__(self):
        import atexit, subprocess, sys, threading
        self._shm = None
        self._size = 0
        self._lock = threading.Lock()
        self._proc = subprocess.Popen(
            [sys.executable, "-c", _RNG_WORKER_SCRIPT],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            bufsize=0,
        )
        atexit.register(self.close)

    def _ensure_shm(self, need: int):
        from multiprocessing import shared_memory
        if self._shm is None or need > self._size:
            if self._shm is not None:
                try:
                    self._shm.close(); self._shm.unlink()
                except Exception:
                    pass
            self._shm = shared_memory.SharedMemory(create=True, size=need)
            self._size = need

    def close(self):
        proc = getattr(self, "_proc", None)
        if proc is not None:
            try:
                if proc.poll() is None:
                    proc.stdin.close()
                    proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
            self._proc = None
        shm = getattr(self, "_shm", None)
        if shm is not None:
            try:
                shm.close(); shm.unlink()
            except Exception:
                pass
            self._shm = None

    def run(self, seeds, n_atoms, NP, noise_schedule, gamma_0, gamma_min, noise_scale, nz_bf16: bool):
        import pickle, struct
        B = len(seeds)
        T = len(noise_schedule) - 1
        nz_item = 2 if nz_bf16 else 4
        off_rt = B * NP * 3 * 4
        off_tr = off_rt + T * B * 9 * 4
        off_nz = off_tr + T * B * 3 * 4
        need = off_nz + T * B * NP * 3 * nz_item
        ns = [float(x) for x in noise_schedule]
        with self._lock:
            self._ensure_shm(need)
            payload = pickle.dumps((self._shm.name, [int(x) for x in seeds],
                                    [int(x) for x in n_atoms], int(NP), ns,
                                    float(gamma_0), float(gamma_min), float(noise_scale),
                                    bool(nz_bf16)), protocol=pickle.HIGHEST_PROTOCOL)
            self._proc.stdin.write(struct.pack("<I", len(payload)))
            self._proc.stdin.write(payload)
            self._proc.stdin.flush()
            ack = self._proc.stdout.read(1)
            if ack != b"\x01":
                raise RuntimeError("rng worker EOF")
            buf = self._shm.buf
            xl_all = torch.frombuffer(buf, dtype=torch.float32, count=B * NP * 3, offset=0).view(B, NP, 3).clone()
            rt_all = torch.frombuffer(buf, dtype=torch.float32, count=T * B * 9, offset=off_rt).view(T, B, 3, 3).clone()
            tr_all = torch.frombuffer(buf, dtype=torch.float32, count=T * B * 3, offset=off_tr).view(T, B, 1, 3).clone()
            nz_dt = torch.bfloat16 if nz_bf16 else torch.float32
            nz_all = torch.frombuffer(buf, dtype=nz_dt, count=T * B * NP * 3, offset=off_nz).view(T, B, NP // 32, 96).clone()
            return xl_all, rt_all, tr_all, nz_all


class _SasaWorkerPool:
    """Lightweight subprocess pool running biotite.structure.sasa outside the main process GIL."""
    def __init__(self, n_workers: int):
        import atexit, subprocess, sys, threading
        self._procs = []
        self._locks = []
        self._rr = 0
        self._rr_lock = threading.Lock()
        for _ in range(max(1, n_workers)):
            proc = subprocess.Popen(
                [sys.executable, "-c", _SASA_WORKER_SCRIPT],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                bufsize=0,
            )
            self._procs.append(proc)
            self._locks.append(threading.Lock())
        atexit.register(self.close)

    def close(self):
        for proc in self._procs:
            try:
                if proc.poll() is None:
                    proc.stdin.close()
                    proc.wait(timeout=1.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        self._procs.clear()

    def run(self, chains_meta, coords_np) -> float:
        import pickle, struct
        with self._rr_lock:
            idx = self._rr % len(self._procs)
            self._rr += 1
        proc = self._procs[idx]
        lock = self._locks[idx]
        sasa_pn = int(os.environ.get("TT_BIO_OF3_SASA_PN", str(SASA_PN)))
        data = pickle.dumps((chains_meta, coords_np, sasa_pn), protocol=pickle.HIGHEST_PROTOCOL)
        with lock:
            proc.stdin.write(struct.pack("<I", len(data)))
            proc.stdin.write(data)
            proc.stdin.flush()
            out = proc.stdout.read(8)
            if len(out) != 8:
                raise RuntimeError("sasa worker EOF")
            return struct.unpack("<d", out)[0]

    def atom_areas(self, chains_meta, coords_np, point_number: int):
        """Per-atom SASA of every chain, the atoms dealt out over all the workers.

        An atom's area depends on its neighbours' coordinates and on no other atom's area, so
        the split returns the same bits as one call over the whole chain."""
        import pickle, struct
        import numpy as np
        n = len(self._procs)
        if not n:
            raise RuntimeError("sasa workers are closed")
        out = [np.empty(len(m[0]), dtype=np.float32) for m in chains_meta]
        for lock in self._locks:      # always in index order; `run` holds one lock at a time
            lock.acquire()
        try:
            for part, proc in enumerate(self._procs):
                data = pickle.dumps((chains_meta, coords_np, point_number, (part, n)),
                                    protocol=pickle.HIGHEST_PROTOCOL)
                proc.stdin.write(struct.pack("<I", len(data)) + data)
                proc.stdin.flush()
            for part, proc in enumerate(self._procs):
                (size,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                areas = np.frombuffer(_read_exact(proc.stdout, size), dtype=np.float32)
                at = 0
                for o in out:
                    k = len(o[part::n])
                    o[part::n] = areas[at:at + k]
                    at += k
        finally:
            for lock in self._locks:
                lock.release()
        return out


def _read_exact(stream, n):
    buf = b""
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise RuntimeError("sasa worker EOF")
        buf += chunk
    return buf


_SASA_META_CACHE: dict = {}


def _sasa_chains_meta(atom_array):
    key = id(atom_array)
    cached = _SASA_META_CACHE.get(key)
    if cached is not None and cached[0] is atom_array:
        return cached[1]
    import numpy as np
    import biotite.structure as struc
    from ._vendor.openfold3.core.data.resources.residues import (
        RESIDUE_SASA_SCALES, MoleculeType,
    )
    prot_idx = np.flatnonzero(atom_array.molecule_type_id == MoleculeType.PROTEIN)
    if prot_idx.size == 0:
        meta = []
    else:
        prot = atom_array[prot_idx]
        scale = RESIDUE_SASA_SCALES["Sander"]
        meta = []
        starts = struc.get_chain_starts(prot, add_exclusive_stop=True)
        for ch_start, ch_end in zip(starts[:-1], starts[1:]):
            sub_idx = prot_idx[ch_start:ch_end]
            chain = prot[ch_start:ch_end]
            vdw = np.array([struc.info.vdw_radius_protor(r, a)
                            for r, a in zip(chain.res_name, chain.atom_name)], dtype=np.float64)
            _, names = struc.get_residues(chain)
            maxima = np.array([scale.get(name, 113.0) for name in names], dtype=np.float64)
            meta.append((sub_idx, chain.res_id.copy(), chain.res_name.copy(), vdw, maxima))
    if len(_SASA_META_CACHE) > 64:
        _SASA_META_CACHE.clear()
    _SASA_META_CACHE[key] = (atom_array, meta)
    return meta


def _disorder_score_fast(sasa_pool, atom_array, coordinates) -> float:
    if sasa_pool is not None:
        try:
            meta = _sasa_chains_meta(atom_array)
            if not meta:
                return 0.0
            coords_np = coordinates.detach().cpu().numpy().astype("float32", copy=False)
            return sasa_pool.run(meta, coords_np)
        except Exception:
            pass
    return _disorder_score(atom_array, coordinates)


def _disorder_score_split(sasa_pool, atom_array, coordinates) -> float:
    """`_disorder_score` at its own 1000 points, bit for bit, off this process's GIL.

    biotite's `sasa` holds the GIL, so scoring in a thread stalled the dispatching thread for
    all of it (~170 ms at 512 tokens) and the confidence head could not run beside it."""
    if sasa_pool is not None:
        try:
            import numpy as np
            import biotite.structure as struc
            meta = _sasa_chains_meta(atom_array)
            if not meta:
                return 0.0
            coords_np = coordinates.detach().cpu().numpy().astype("float32", copy=False)
            values = []
            for (_, res_id, res_name, _, maxima), area in zip(
                    meta, sasa_pool.atom_areas(meta, coords_np, 1000)):
                chain = struc.AtomArray(len(res_id))
                chain.res_id, chain.res_name = res_id, res_name
                values.extend(_smoothed_rasa(
                    struc.apply_residue_wise(chain, area, np.sum), maxima))
            return float(np.mean(np.asarray(values) > 0.581))
        except Exception as exc:
            # A half-read round leaves replies in the pipes, so the whole pool goes, not one worker.
            sasa_pool.close()
            print(f"[of3] split SASA failed ({type(exc).__name__}: {exc}); scoring in process", flush=True)
    return _disorder_score(atom_array, coordinates)


def _smoothed_rasa(residue_sasa, maximum):
    import numpy as np
    rasa = np.clip(residue_sasa / maximum, 0, 1)
    half = 12
    return np.convolve(
        np.pad(rasa, (half, half), mode="reflect"), np.ones(25), mode="valid") / 25


def _disorder_score(atom_array, coordinates) -> float:
    """OF3 sample-ranking disorder term from predicted protein RASA."""
    import numpy as np
    import biotite.structure as struc

    from ._vendor.openfold3.core.data.resources.residues import (
        RESIDUE_SASA_SCALES, MoleculeType,
    )

    array = atom_array.copy()
    array.coord = coordinates.detach().cpu().numpy()
    protein = array[array.molecule_type_id == MoleculeType.PROTEIN]
    values = []
    scale = RESIDUE_SASA_SCALES["Sander"]
    for chain in struc.chain_iter(protein):
        atom_sasa = struc.sasa(chain, vdw_radii="ProtOr")
        residue_sasa = struc.apply_residue_wise(chain, atom_sasa, np.sum)
        _, names = struc.get_residues(chain)
        maximum = np.array([scale.get(name, 113.0) for name in names])
        values.extend(_smoothed_rasa(residue_sasa, maximum))
    return float(np.mean(np.asarray(values) > 0.581)) if values else 0.0



def _has_clash(coordinates, atom_to_token_index, asym_id, atom_mask, polymer_mask) -> float:
    """AF3 inter-chain polymer clash indicator used by sample ranking."""
    atom_asym = asym_id.long()[atom_to_token_index.long()]
    chains = torch.unique(atom_asym[polymer_mask & atom_mask.bool()])
    for i, left in enumerate(chains):
        li = (atom_asym == left) & polymer_mask & atom_mask.bool()
        for right in chains[i + 1:]:
            ri = (atom_asym == right) & polymer_mask & atom_mask.bool()
            distances = torch.cdist(coordinates[li].float(), coordinates[ri].float())
            clashes = int((distances < 1.1).sum())
            if clashes > 100 or clashes / max(1, min(int(li.sum()), int(ri.sum()))) > 0.5:
                return 1.0
    return 0.0


def create_noise_schedule(no_rollout_steps, sigma_data, s_max, s_min, p, dtype=torch.float32):
    t = torch.arange(0, 1 + no_rollout_steps, dtype=dtype) / no_rollout_steps
    return sigma_data * (s_max ** (1 / p) + t * (s_min ** (1 / p) - s_max ** (1 / p))) ** p


def _quat_to_rot(q):
    # q: [4] normalized quaternion -> [3, 3]. Standard AF3 quat_to_rot via the
    # symmetric outer-product sum (equivalent to openfold3 ...rigid_utils.quat_to_rot).
    b, c, d, a = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack([
        a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c),
        2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b),
        2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d,
    ], dim=-1).reshape(*q.shape[:-1], 3, 3)


def sample_rotation(dtype=torch.float32, generator=None):
    q = torch.randn(4, dtype=dtype, generator=generator)
    q = q / torch.linalg.norm(q)
    return _quat_to_rot(q)                      # [3, 3]


_PAE_VEC_CACHE: dict = {}


def _pae_bin_vectors(n_tok, asym_id, nb=64, max_a=32.0):
    """Every bin vector the confidence readings multiply softmax(pae) by: the bin centres (the
    PAE / PDE matrices) and the TM kernel at each token count pTM / ipTM and the chain reductions
    normalise on, built with the same expressions as `ConfidenceHead._ptm_iptm` and
    `_chain_confidence`, so `_BinProj` finds them by equality."""
    key = (int(n_tok), int(nb), float(max_a),
           None if asym_id is None else asym_id.detach().cpu().long().reshape(-1).numpy().tobytes())
    cached = _PAE_VEC_CACHE.get(key)
    if cached is not None:
        return cached
    centers = (torch.arange(nb, dtype=torch.float32) + 0.5) * (max_a / nb)
    counts = {max(n_tok, 19)}
    if asym_id is not None:
        a = asym_id.long().reshape(-1)
        ids = [int(x) for x in torch.unique(a)]
        if a.numel() == n_tok and len(ids) > 1:
            for i, ci in enumerate(ids):
                counts.add(max(int((a == ci).sum()), 19))
                for cj in ids[i + 1:]:
                    counts.add(max(int(((a == ci) | (a == cj)).sum()), 19))
    vecs = [centers]
    for n in sorted(counts):
        d0 = 1.24 * (n - 15) ** (1.0 / 3.0) - 1.8
        vecs.append(1.0 / (1.0 + (centers / d0) ** 2))
    if len(_PAE_VEC_CACHE) > 64:
        _PAE_VEC_CACHE.clear()
    _PAE_VEC_CACHE[key] = vecs
    return vecs


class _BinProj:
    """Stands in for softmax(pae_logits) [N, N, 64] when the card returned only its products
    with `vecs`: `probs @ v` is answered from the matching column."""

    def __init__(self, proj, vecs):
        self.proj, self.vecs = proj, vecs

    def __matmul__(self, v):
        for i, u in enumerate(self.vecs):
            if u.shape == v.shape and torch.equal(u, v.float()):
                return self.proj[..., i]
        raise KeyError("this bin vector was not reduced on the card")


def build_dm_device_aux(dev, ft, *, cl0, plm0, atom_mask, atom_to_token_index,
                        npe_q_indices, npe_k_indices, zij_mask, key_block_idxs,
                        invalid_mask, mask_trunked, atom_to_token_mean,
                        token_mask, n_atom, n_token, nb, NP, n_tok_pad,
                        cl0_d=None, plm0_d=None, pm_d=None, mb_d=None, for_many=False):
    """Mirror the device DiffusionModule aux setup validated in
    tests/test_openfold3_sample_diffusion.py (the exact tensor shapes/dtypes the
    gated OF3DiffusionModule consumes), so fold() feeds the sampler identically.

    ``cl0_d``/``plm0_d`` take the atom-featurization output already on the card, from
    ``openfold3_host_prep.ref_atom_embed_device``; then ``cl0``/``plm0`` are unused and may be
    None. The device leg pads ``cl`` by padding its own inputs, so the two paths produce the
    same [1, NP, 128] with the same zeros in the pad rows.
    """
    if cl0_d is None:
        cl0_t = torch.zeros(1, NP, 128); cl0_t[0, :n_atom] = cl0.float()
        cl0_d = ft(cl0_t)
    if plm0_d is None:
        plm0_d = ft(plm0.unsqueeze(0))
    amc = torch.zeros(1, NP, 1); amc[0, :n_atom, 0] = atom_mask.float()
    amc_na = None if for_many else torch.zeros(1, n_atom, 1)
    if amc_na is not None:
        amc_na[0, :, 0] = atom_mask.float()
    idx = torch.zeros(NP, dtype=torch.long); idx[:n_atom] = atom_to_token_index.long()
    idx_tt = ttnn.from_torch(idx.unsqueeze(0), layout=ttnn.ROW_MAJOR_LAYOUT,
                             device=dev, dtype=ttnn.uint32)
    flat = (npe_q_indices.unsqueeze(-1) * n_tok_pad + npe_k_indices.unsqueeze(1)).reshape(1, nb * 32 * 128)
    flat_tt = ttnn.from_torch(flat.to(torch.int32), layout=ttnn.ROW_MAJOR_LAYOUT,
                              device=dev, dtype=ttnn.uint32)
    kidx = key_block_idxs.reshape(1, nb * 128).to(torch.int32)
    kidx_tt = ttnn.from_torch(kidx, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, dtype=ttnn.uint32)
    valid = (~invalid_mask).float().reshape(1, nb, 128, 1)
    mask_bias = None if mb_d is not None else (1e9 * (mask_trunked - 1)).reshape(1, nb, 1, 32, 128)
    pair_mask_m = None if pm_d is not None else mask_trunked.reshape(1, nb, 32, 128, 1)
    tok_pad = torch.zeros(n_tok_pad, dtype=torch.float32); tok_pad[:n_token] = token_mask.float()

    def ft_col(x):
        # A trailing channel of 1 tile-pads 32x on the host (pm_d: ~40 MB of tilize for 1.3 MB
        # of mask); upload without it and add the unit dim on the card. Same values, same tiles.
        return ttnn.unsqueeze(ft(x.squeeze(-1)), -1)

    tok_pad_tt = ft(tok_pad.reshape(1, n_tok_pad))
    return dict(
        cl0_d=cl0_d, plm0_d=plm0_d,
        amc_d=ft_col(amc), amc_na_d=None if for_many else ft_col(amc_na),
        idx_tt=idx_tt, flat_tt=flat_tt,
        zij_mask_d=ft_col(zij_mask.unsqueeze(0).unsqueeze(-1)),
        kidx_tt=kidx_tt, valid_d=ft_col(valid),
        mb_d=mb_d if mb_d is not None else ft(mask_bias),
        pm_d=pm_d if pm_d is not None else ft_col(pair_mask_m),
        mean_d=None if for_many else ft(atom_to_token_mean.unsqueeze(0)),
        tok_pad_tt=tok_pad_tt,
        tok_col_pad_tt=ttnn.unsqueeze(tok_pad_tt, -1),
    )


class OpenFold3(Module):
    """End-to-end OpenFold3 ``fold()`` on device: trunk -> fresh-rollout SampleDiffusion
    -> atom coordinates.

    Assembles the gated device components into a single forward. The trunk
    (``OF3Trunk``, P10) runs fully on device; its ``(s_trunk, z_trunk)`` feed the
    gated device ``OF3SampleDiffusion`` (P9 leg 2), which runs a *fresh* EDM rollout
    (AF3 Algorithm 18) -- a real noise schedule + per-step random augmentation/noise
    drawn with the caller's seed, NOT a golden-replayed trajectory -- to denoise atom
    positions. Returns ``xl_final`` [n_atom, 3] on host.

    The atom-encoder and template feature preparation remain host-side; the input glue,
    MSA embedder, trunk, diffusion sampler, and confidence Pairformer run on device.
    A searched MSA is supplied as the post-subsample 34-channel ``msa_feat`` input.
    Confidence ranking follows the OF3 architecture score and preserves every sample
    in ``OpenFold3FoldResult`` for auditing.

    Args:
        sd: the full OF3 checkpoint state dict.
        compute_kernel_config: HiFi4 + fp32 dest acc.
        num_cycles: trunk recycle cycles (OF3 default 4 = num_recycles+1).
    """

    def __init__(self, sd, compute_kernel_config, num_cycles: int = 4, levers=None, model="openfold3"):
        """``levers``: the precision levers (``tenstorrent.LEVERS``) this model builds and folds
        under, active only inside its own build and fold, as for Protenix-v2. None takes the
        mode's set (``tenstorrent.model_levers``): ``NORMAL_LEVERS`` / ``FAST_LEVERS`` below (``WH_*`` on Wormhole),
        plus ``NORMAL_MODEL_LEVERS[model]`` (``WH_NORMAL_MODEL_LEVERS`` on Wormhole) in normal mode, or the
        model's own Blackhole pair ``BH_MODEL_LEVERS[model]`` when it has one, and nothing
        else, the older bfp8 trunk is off inside the scope. ``model``: the family id the weights belong to (openfold3, openbind)."""
        if _T.is_wormhole():
            normal, fast = WH_MODEL_LEVERS.get(
                model, (WH_NORMAL_LEVERS | WH_NORMAL_MODEL_LEVERS.get(model, frozenset()), WH_FAST_LEVERS))
        else:
            normal, fast = BH_MODEL_LEVERS.get(
                model, (NORMAL_LEVERS | NORMAL_MODEL_LEVERS.get(model, frozenset()), FAST_LEVERS))
        self._model = model
        self._levers = _T.model_levers(normal, fast, spec=levers)
        self._bh_fast_knobs = (
            not _T.is_wormhole() and model == "openfold3" and _OF3_BH_FAST_2X <= self._levers
        )
        self._ob_bh_fast_t1_fg_b8_knobs = (
            not _T.is_wormhole() and model == "openbind" and _OF3_BH_FAST_2X <= self._levers
        )
        self._bh_normal_sk_knobs = (
            not _T.is_wormhole()
            and model in ("openfold3", "openbind")
            and not (_OF3_BH_FAST_2X <= self._levers)
            and _OB_BH_NORMAL_DITOPT <= self._levers
        )
        _wh_k_env = os.environ.get("TT_BIO_OF3_WH_KNOBS")
        self._wh_fast_knobs = (
            _T.is_wormhole() and model in ("openfold3", "openbind")
            and (_wh_k_env == "1" if _wh_k_env is not None else _OF3_WH_FAST_DIT64 <= self._levers)
        )
        with _T.lever_scope(self._levers), self.bh_fast_scope():
            self._build(sd, compute_kernel_config, num_cycles)

    @contextlib.contextmanager
    def bh_fast_scope(self):
        """Apply verified OF3 Blackhole --fast, OB Blackhole --fast fg_b8, BH normal SK, or opt-in WH module knobs for the duration of a build/fold."""
        if getattr(self, "_bh_fast_knobs", False):
            knobs = _OF3_BH_FAST_KNOBS
            nb_upd = _OF3_T1_NB_8
        elif getattr(self, "_ob_bh_fast_t1_fg_b8_knobs", False):
            knobs = _OB_BH_FAST_T1_FG_B8_KNOBS
            nb_upd = None
        elif getattr(self, "_bh_normal_sk_knobs", False):
            knobs = _OF3_BH_NORMAL_SK_KNOBS
            nb_upd = None
        elif getattr(self, "_wh_fast_knobs", False):
            knobs = _OF3_WH_FAST_KNOBS
            if _OF3_WH_FAST_B2O_LEVERS <= self._levers:
                knobs = knobs + _OF3_WH_FAST_B2O_KNOBS
            # Promoted default-on for WH --fast: S512 44/44 + S11 220/220 bit-identical
            # (0.000 A max dev); ab49a75053 WH 512 -4.4% (9.957 vs 10.417 s), 768 -8.3% (22.218 s).
            nb_upd = _OF3_T1_NB_8 if env_flag("TT_BIO_OF3_WH_NB8", True) else None
        else:
            yield
            return
        saved = []
        for mod_name, attr, value in knobs:
            mod = importlib.import_module(f"tt_bio.{mod_name}")
            saved.append((mod, attr, getattr(mod, attr)))
            if attr == "T1_GATH_WR" and os.environ.get("TT_BIO_OF3_WH_T1_GWR"):
                value = int(os.environ["TT_BIO_OF3_WH_T1_GWR"])
            elif mod_name == "triatt_ln" and attr == "LN_FIDELITY" and value == "LoFi":
                value = ttnn.MathFidelity.LoFi
            setattr(mod, attr, value)
        if nb_upd is not None:
            tt_mod = importlib.import_module("tt_bio.trimul_tail")
            prev_nb = tt_mod.T1_NB
            saved.append((tt_mod, "T1_NB", prev_nb))
            tt_mod.T1_NB = {**dict(prev_nb), **nb_upd}
        try:
            yield
        finally:
            for mod, attr, prev in reversed(saved):
                setattr(mod, attr, prev)

    def _build(self, sd, compute_kernel_config, num_cycles):
        # The `lofi` / `acc_off` levers reach every stage through this one config.
        compute_kernel_config = _T.lpx_compute_kernel_config(compute_kernel_config)
        super().__init__(sd, compute_kernel_config)
        self.sd = sd
        self.ckc = compute_kernel_config
        self.input_glue = InputEmbedderGlue(
            _sub(sd, "input_embedder"), compute_kernel_config)
        # The trunk gets its own config (`trunk_hifi3`), which cannot reach the diffusion module.
        self.trunk = OF3Trunk(sd, _T.trunk_compute_kernel_config(compute_kernel_config),
                              num_cycles=num_cycles)
        self._confidence_sd = _sub(sd, "aux_heads")
        self.confidence_head = None
        fourier_w = sd["diffusion_module.diffusion_conditioning.fourier_emb.w"]
        fourier_b = sd["diffusion_module.diffusion_conditioning.fourier_emb.b"]
        # sigma_data lives under diffusion_module.diffusion_module in the checkpoint.
        sigma_data = float(sd.get("diffusion_module.diffusion_module.sigma_data", 16.0))
        self.sigma_data = sigma_data
        # The diffusion module (weights and activations) runs in fp32 on device by
        # default, matching the reference rollout's fp32 boundary — the same lever
        # that closed the Protenix HSA leg (PROTENIX_DIFFUSION_FP32_DEVICE, also
        # default-on). In bf16 the 9BK6 complex leg misses the all-atom noise floor
        # (X 1.889 > 1.821 threshold); in fp32 it passes (X 1.627, seeds 0-4:
        # 1.35-2.18 A). OF3_DIFFUSION_FP32_DEVICE=0 opts back out to bf16, and so does the
        # shared `diffusion_bf16` lever (fast mode), as it does for Protenix-v2.
        if env_flag("OF3_DIFFUSION_FP32_DEVICE", True) and not _T.lever("diffusion_bf16"):
            with device_dtype_override(ttnn.float32):
                self.sampler = OF3SampleDiffusion(_sub(sd, "diffusion_module"),
                                                  compute_kernel_config,
                                                  fourier_w, fourier_b, sigma_data)
        else:
            self.sampler = OF3SampleDiffusion(_sub(sd, "diffusion_module"), compute_kernel_config,
                                              fourier_w, fourier_b, sigma_data)
        self.device = self.trunk.device
        # AF3 sample_diffusion + noise_schedule defaults (OF3 model_config).
        self.gamma_0 = 0.8
        self.gamma_min = 1.0
        self.noise_scale = 1.003
        self.step_scale = 1.5
        self.ns_cfg = dict(sigma_data=sigma_data, s_max=160.0, s_min=4e-4, p=7)

    def _ft(self, x, dtype=ttnn.bfloat16):
        return _T.upload(x if (dtype == ttnn.bfloat16 and x.dtype == torch.bfloat16) else x.float(),
                         dtype, self.device)

    def _gen_rollout(self, noise_schedule, n_atom, seed):
        """Fresh per-step (rots, trans, noise, t, c_tau) + xl_init for one sample,
        matching AF3 Algorithm 18/19 RNG call order (rots -> trans -> noise).
        Uses a local per-call torch.Generator so concurrent fold_many threads never race."""
        gen = torch.Generator().manual_seed(int(seed))
        xl_init = noise_schedule[0] * torch.randn(n_atom, 3, dtype=torch.float32, generator=gen)
        rots_l, trans_l, noise_l, t_l, c_tau_l = [], [], [], [], []
        for tau in range(len(noise_schedule) - 1):
            c_tau = float(noise_schedule[tau + 1])
            gamma = self.gamma_0 if c_tau > self.gamma_min else 0
            t = float(noise_schedule[tau]) * (gamma + 1)
            rots = sample_rotation(generator=gen)                              # [3, 3]
            trans = 1.0 * torch.randn(3, dtype=torch.float32, generator=gen)   # [3]
            noise = self.noise_scale * math.sqrt(max(t * t - float(noise_schedule[tau]) ** 2, 0.0)) \
                * torch.randn(n_atom, 3, dtype=torch.float32, generator=gen)
            rots_l.append(rots); trans_l.append(trans); noise_l.append(noise)
            t_l.append(t); c_tau_l.append(c_tau)
        return xl_init, rots_l, trans_l, noise_l, t_l, c_tau_l

    def _host_thread(self):
        pool = self.__dict__.get("_host_pool")
        if pool is None:
            from concurrent.futures import ThreadPoolExecutor
            pool = self._host_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="of3-host")
        return pool

    def _sasa_workers(self):
        """The SASA subprocesses `fold` splits the disorder score over, or None (scored in process).
        TT_BIO_OF3_SASA_SPLIT sets how many; 0 turns the split off."""
        n = int(os.environ.get("TT_BIO_OF3_SASA_SPLIT", "4"))
        pool = self.__dict__.get("_sasa_split_pool")
        if (pool is None or not pool._procs) and n > 0:
            try:
                pool = self._sasa_split_pool = _SasaWorkerPool(n)
            except OSError as exc:
                print(f"[of3] no SASA workers ({exc}); scoring in process", flush=True)
        return pool if n > 0 else None

    def _confidence(self, sample, si_input, si_trunk, zij_trunk, aux, shared=None, disorder_fut=None, defer_disorder=False, defer_post=False):
        if self.confidence_head is None:
            self.confidence_head = OF3ConfidenceHead(
                self._confidence_sd, self.device, self.ckc)
        if aux.get("repr_batch") is not None:
            # Reference rule (openfold3 get_token_representative_atoms): CB for
            # protein (CA for glycine), C4/C2 for purine/pyrimidine, first atom for
            # atomized ligands. The token_center_atom (CA/C1') convention shifts
            # representative distances by ~1.5 A on non-glycine residues, flipping
            # contact pairs across distance-bin edges and miscalibrating PAE/pLDDT.
            from ._vendor.openfold3.core.utils.atomize_utils import (
                get_token_representative_atoms)
            representative, _ = get_token_representative_atoms(
                batch=aux["repr_batch"], x=sample,
                atom_mask=aux["repr_batch"]["atom_mask"])
        else:
            representative = sample[aux["representative_atom_indices"].long()]
        n_tok = int(si_input.shape[0])
        vecs = _pae_bin_vectors(n_tok, aux.get("asym_id")) if _T.lever("conf_bins") else None
        # A device trunk pair wider than the token count is the fold's bucketed pair: the head
        # runs at that width behind its token mask and the readings are cut back below.
        z_d = None if shared is None else shared.get("zij_trunk_d")
        pad = 0 if z_d is None else int(z_d.shape[1]) - n_tok
        rows = lambda t, k=1: torch.nn.functional.pad(t.float(), (0, 0) * (t.dim() - 1) + (0, pad * k))
        if disorder_fut is None and aux.get("atom_array") is not None:
            disorder_fut = self._host_thread().submit(_disorder_score, aux["atom_array"], sample)
        atom_slots = aux["max_atom_per_token_mask"].float()
        out = self.confidence_head.forward(
            si_input=rows(si_input),
            si_trunk=None if si_trunk is None else rows(si_trunk),
            zij_trunk=None if zij_trunk is None else zij_trunk.float(), repr_x_pred=rows(representative),
            max_atom_per_token_mask=rows(atom_slots, atom_slots.shape[0] // n_tok),
            use_zij_trunk_embedding=True, shared=shared,
            token_mask=rows(torch.ones(n_tok)) if pad else None,
            bin_vectors=None if vecs is None else torch.stack(vecs, -1),
            need_resolved=False,
        )
        def _finish_post():
            nonlocal out
            if pad:
                cut = {"si_conf": 1, "pae_logits": 2, "pde_logits": 2, "distogram_logits": 2,
                       "zij_conf": 2, "pae_proj": 2, "pde_proj": 2}
                out = {k: v if v is None or k not in cut else v[:n_tok] if cut[k] == 1
                       else v[:n_tok, :n_tok] for k, v in out.items()}
            if "pae_proj" in out:
                out["pae_logits"] = torch.empty(n_tok, n_tok, 64, device="meta")
                pae_probs = _BinProj(out["pae_proj"], vecs)
            else:
                pae_probs = torch.softmax(out["pae_logits"].float(), -1)
            bins = (torch.arange(50, dtype=torch.float32) + 0.5) / 50
            plddt_atom = (torch.softmax(out["plddt_logits"].float(), -1) * bins).sum(-1)
            from .protenix import ConfidenceHead
            has_frame = None
            if aux.get("frame_batch") is not None:
                from ._vendor.openfold3.core.utils.atomize_utils import get_token_frame_atoms
                _, has_frame = get_token_frame_atoms(
                    batch=aux["frame_batch"], x=sample.float(),
                    atom_mask=aux["frame_batch"]["atom_mask"].float())
                has_frame = has_frame.bool()
            ptm, iptm = ConfidenceHead._ptm_iptm(
                out["pae_logits"], aux.get("asym_id"), has_frame=has_frame, probs=pae_probs)
            has_clash = 0.0
            if all(k in aux for k in ("asym_id", "atom_to_token_index", "atom_mask", "polymer_mask")):
                has_clash = _has_clash(
                    sample, aux["atom_to_token_index"], aux["asym_id"],
                    aux["atom_mask"], aux["polymer_mask"])
            if defer_disorder and disorder_fut is not None and not defer_post:
                disorder = None
                ranking_score = None
            else:
                disorder = disorder_fut.result() if disorder_fut is not None else 0.0
                ranking_score = rank.ranking_score(
                    iptm=iptm, ptm=ptm, plddt=float(plddt_atom.mean()),
                    disorder=disorder, has_clash=has_clash)
            centers = (torch.arange(64, dtype=torch.float32) + 0.5) * 0.5
            return {
                **ConfidenceHead._chain_confidence(out["pae_logits"], aux.get("asym_id"),
                                                   has_frame=has_frame, probs=pae_probs),
                "plddt": float(plddt_atom.mean()), "plddt_atom": plddt_atom,
                "ptm": ptm, "iptm": iptm, "disorder": disorder,
                "has_clash": has_clash, "ranking_score": ranking_score,
                "pae": (pae_probs @ centers if "pae_proj" in out else (pae_probs * centers).sum(-1)),
                "pde": (out["pde_proj"] if "pae_proj" in out
                        else (torch.softmax(out["pde_logits"].float(), -1) * centers).sum(-1)),
                "distogram": out["distogram_logits"],
            }
        if defer_post:
            return _finish_post
        return _finish_post()

    @_T.under_lever_scope
    def fold(self, *, template_feat, msa_feat, s_input, relpos, token_bonds,
             token_mask, dm_aux_host, n_atom, n_token, no_rollout_steps, seed,
             no_samples=1, confidence_aux_host=None, progress_fn=None,
             template_slots=None, max_parallel_samples=None, distogram=True,
             after_draws=None):
        with self.bh_fast_scope():
            return self._fold_inner(
                template_feat=template_feat, msa_feat=msa_feat, s_input=s_input,
                relpos=relpos, token_bonds=token_bonds, token_mask=token_mask,
                dm_aux_host=dm_aux_host, n_atom=n_atom, n_token=n_token,
                no_rollout_steps=no_rollout_steps, seed=seed, no_samples=no_samples,
                confidence_aux_host=confidence_aux_host, progress_fn=progress_fn,
                template_slots=template_slots, max_parallel_samples=max_parallel_samples,
                distogram=distogram, after_draws=after_draws)

    def _fold_inner(self, *, template_feat, msa_feat, s_input, relpos, token_bonds,
                    token_mask, dm_aux_host, n_atom, n_token, no_rollout_steps, seed,
                    no_samples=1, confidence_aux_host=None, progress_fn=None,
                    template_slots=None, max_parallel_samples=None, distogram=True,
                    after_draws=None):
        """Run the device input glue + trunk and confidence-rank fresh rollouts.

        ``after_draws`` is called once every sample's noise is drawn. The serving path leases
        and starts preparing its next job there, so that work runs beside the diffusion.

        ``msa_feat`` is the searched, post-subsample 34-channel MSA input. The returned
        result keeps every sample and identifies ``coordinates`` / ``best_index`` using
        the OF3 sample-ranking score (0.8 ipTM + 0.2 pTM + 0.5 disorder - 100 clash).
        ``max_parallel_samples`` caps how many samples share one diffusion-module call
        (default ``protenix.DEFAULT_MAX_PARALLEL_SAMPLES``); it moves memory and time, not a
        sample's draws. ``distogram=False`` skips the trunk distogram (only ``--write_pae``
        reads it), which saves its [N, N, 64] fp32 read-back; the confidence reports None for it.
        """
        import torch.nn.functional as F
        from .token_axis import (TILE, bucket_enabled, bucket_multiple, bucketed_width,
                                 pad_amount, pad_poison, token_pad_masks_tt)
        ft = self._ft
        nb = dm_aux_host["nb"]; NP = dm_aux_host["NP"]
        n_tok_pad = bucketed_width(n_token, TILE)

        # Bucket the TRUNK's token axis. The diffusion half already runs at n_tok_pad behind a
        # real mask (openfold3_diffusion_module.py token_mask_pad_tt); the trunk was the half
        # still running the raw n_token, which is the whole of why openfold3 and openbind sat
        # IMMUNE -- correct only because every ragged call happened to land on ttnn.softmax,
        # which masks its own tail, and one refactor away from the 71-76x SDPA defect.
        #
        # openbind shares OF3Trunk, so it cannot carry a different multiple; assert that rather
        # than pick one of the two rows and hope.
        assert bucket_multiple("openbind") == bucket_multiple("openfold3"), \
            "openbind runs the same OF3Trunk, so the two BUCKET_MULTIPLE rows must agree"
        tok_pad = pad_amount(n_token, bucket_multiple("openfold3")) if bucket_enabled() else 0
        n_tok_trunk = n_token + tok_pad
        pair_mask_pad = attn_mask_pad = None
        # The pair stays at the trunk's bucket through the sampler's pair branch and the
        # confidence head when the sampler's own tile pad is the same width, so no pair op
        # downstream of the trunk sees the exact token count: a length new to the card then
        # reuses the bucket's compiled kernels instead of building its own.
        pair_bucketed = bool(tok_pad) and n_tok_trunk == n_tok_pad

        # Started here so that the workers have imported biotite by the time a sample is ready.
        sasa_pool = (self._sasa_workers() if confidence_aux_host is not None
                     and confidence_aux_host.get("atom_array") is not None else None)
        s_input_d = ft(s_input.unsqueeze(0))
        relpos_dev = None
        if isinstance(relpos, tuple):
            # derive_relpos_codes: the device expands the one-hots, the host keeps them only to pad.
            if not pair_bucketed:
                relpos_dev = pair_lookup_device(*relpos, self.device)
            relpos = relpos[1][relpos[0].long()] if tok_pad else None
        elif not pair_bucketed:
            relpos_dev = ft(relpos.unsqueeze(0))
        token_bonds_dev = ttnn.unsqueeze(ft(token_bonds.unsqueeze(0)), -1)
        if tok_pad:
            # Trunk-local padded copies. The sampler keeps the unpadded s_input / relpos it has
            # always had, so nothing on the diffusion path moves; these are freed after the trunk.
            # Every OF3 trunk feature is already an embedded float here (no index-valued
            # feature survives host prep), so all of them take the poison value.
            q = pad_poison()
            _pad2 = lambda t: F.pad(t, (0, 0, 0, tok_pad, 0, tok_pad), value=q)  # [..., N, N, c]
            s_input_t = ft(F.pad(s_input, (0, 0, 0, tok_pad), value=q).unsqueeze(0))
            relpos_t = ft(_pad2(relpos).unsqueeze(0))
            token_bonds_t = ft(F.pad(token_bonds, (0, tok_pad, 0, tok_pad), value=q)
                               .unsqueeze(0).unsqueeze(-1))
            tmpl_h = {k: _pad2(v) for k, v in template_feat.items()}
            msa_d = F.pad(msa_feat, (0, 0, 0, tok_pad), value=q).unsqueeze(0)
            _, pair_mask_pad, attn_mask_pad = token_pad_masks_tt(
                n_token, n_tok_trunk, self.device)
        else:
            s_input_t, relpos_t, token_bonds_t = s_input_d, relpos_dev, token_bonds_dev
            tmpl_h = template_feat
            msa_d = msa_feat.unsqueeze(0)
        s_init_d, z_init_d = self.input_glue(s_input_t, relpos_t, token_bonds_t)
        # The template features stay on the host like msa_d: the trunk uploads each one, folds
        # it into its projection and frees it (TemplatePairFeatureEmbedder.features).
        # Evict any cached confidence-head trace for a previous token length before
        # the trunk's msa_embed allocates DRAM.
        _ch = self.confidence_head
        if _ch is not None and _ch.__dict__.get("_pf_traces"):
            _want_conf_n = n_tok_trunk if pair_bucketed else n_token
            if any(tr.get("z") is None or tuple(tr["z"].shape)[1] != _want_conf_n
                   for tr in _ch._pf_traces.values()):
                _ch._release_pf_traces(
                    self.device if _ch.__dict__.get("_pf_trace_gen", (None,))[0] == _T.device_generation() else None
                )
        s_trunk_d, z_trunk_d = self.trunk(s_init_d, z_init_d, tmpl_h, msa_d, s_input_t,
                                          progress_fn=progress_fn,
                                          template_slots=template_slots,
                                          pair_mask=pair_mask_pad, attn_mask=attn_mask_pad)
        if sasa_pool is not None and confidence_aux_host is not None:
            # The card is a whole trunk behind this thread now. The disorder score needs these
            # tables after the last denoise step, where building them would delay the result.
            self._host_thread().submit(_sasa_chains_meta, confidence_aux_host["atom_array"])
        if tok_pad:
            # The sampler's single branch wants s at the real n_token. The pair goes on at the
            # bucket (`pair_bucketed`) with the padded relpos, or is sliced back like s.
            s_trunk_d = ttnn.slice(s_trunk_d, (0, 0, 0), (1, n_token, s_trunk_d.shape[2]))
            if pair_bucketed:
                relpos_dev = relpos_t
            else:
                z_trunk_d = ttnn.slice(z_trunk_d, (0, 0, 0, 0),
                                       (1, n_token, n_token, z_trunk_d.shape[3]))
                ttnn.deallocate(relpos_t)
            # msa_d is NOT here: it stays on the host and the trunk's `msa_embed` uploads it,
            # whole or a depth chunk at a time, so it is never held across the trunk.
            for t in (s_input_t, token_bonds_t, pair_mask_pad, attn_mask_pad):
                ttnn.deallocate(t)
        # Fingerprint of the trunk's single track at the real tokens (a no-op unless TT_BIO_TRUNK_TAP is set).
        trunk_tap("trunk_exit:s_trunk", s_trunk_d, always=True)
        si_trunk_d = s_trunk_d
        zij_trunk_d = z_trunk_d

        si_input_dev = s_input_d
        n_tok = token_mask.shape[0]
        tm_pair = F.pad(token_mask, (0, tok_pad)) if pair_bucketed else token_mask
        pair_mask = (tm_pair[:, None] * tm_pair[None, :]).unsqueeze(-1).unsqueeze(0)
        tok_mask = token_mask.reshape(n_tok, 1).unsqueeze(0)
        pair_mask_dev, tok_mask_dev = ft(pair_mask), ft(tok_mask)
        tm_dev = ft(token_mask.reshape(1, n_tok))

        aux = build_dm_device_aux(
            self.device, ft,
            cl0=dm_aux_host["cl0"], plm0=dm_aux_host["plm0"],
            atom_mask=dm_aux_host["atom_mask"],
            atom_to_token_index=dm_aux_host["atom_to_token_index"],
            npe_q_indices=dm_aux_host["npe_q_indices"],
            npe_k_indices=dm_aux_host["npe_k_indices"],
            zij_mask=dm_aux_host["zij_mask"],
            key_block_idxs=dm_aux_host["key_block_idxs"],
            invalid_mask=dm_aux_host["invalid_mask"],
            mask_trunked=dm_aux_host["mask_trunked"],
            atom_to_token_mean=dm_aux_host["atom_to_token_mean"],
            token_mask=token_mask, n_atom=n_atom, n_token=n_token, nb=nb, NP=NP,
            n_tok_pad=n_tok_pad,
            cl0_d=dm_aux_host.get("cl0_d"), plm0_d=dm_aux_host.get("plm0_d"),
            pm_d=dm_aux_host.get("pm_d"), mb_d=dm_aux_host.get("mb_d"))

        dram_peak("of3 diffusion entry")
        noise_schedule = create_noise_schedule(no_rollout_steps, **self.ns_cfg)
        # Every sample's draws up front, each from its own seed, so a sample's numbers do not
        # depend on how many run beside it; then all of them step together (the sampler's list
        # form), max_parallel_samples per diffusion-module call.
        rollouts = [self._gen_rollout(noise_schedule, n_atom, seed + k) for k in range(no_samples)]
        if after_draws is not None:
            after_draws()
        _, _, _, _, t_l, c_tau_l = rollouts[0]
        xl_init_devs = [ft(r[0].unsqueeze(0)) for r in rollouts]
        if max_parallel_samples is None:
            max_parallel_samples = DEFAULT_MAX_PARALLEL_SAMPLES
        xl_final_devs = self.sampler(
            xl_init_devs, si_trunk_d, si_input_dev, zij_trunk_d, relpos_dev,
            tm_dev, pair_mask_dev, tok_mask_dev,
            aux["cl0_d"], aux["plm0_d"], aux["amc_d"], aux["amc_na_d"],
            aux["idx_tt"], aux["flat_tt"], aux["zij_mask_d"], aux["kidx_tt"],
            aux["valid_d"], aux["mb_d"], aux["pm_d"], aux["mean_d"],
            aux["tok_pad_tt"], aux["tok_col_pad_tt"],
            n_atom, NP, nb, n_token, n_tok_pad,
            noise_schedule, [r[1] for r in rollouts], [r[2] for r in rollouts],
            [r[3] for r in rollouts], t_l, c_tau_l,
            self.step_scale, progress_fn=progress_fn, max_parallel_samples=max_parallel_samples,
            many_host=dict(
                token_mask=token_mask,
                **{k: dm_aux_host[k] for k in (
                    "atom_to_token_index", "atom_to_token_mean", "key_block_idxs")}))
        del rollouts
        ttnn.deallocate(relpos_dev)      # the sampler's pair branch was its last reader
        samples = []
        for sample_index, (x0, xf) in enumerate(zip(xl_init_devs, xl_final_devs)):
            xl_final = torch.Tensor(ttnn.to_torch(xf)).float().reshape(n_atom, 3)
            ttnn.deallocate(x0)
            ttnn.deallocate(xf)
            samples.append(xl_final)
            print(f"  [fold] sample {sample_index}: xl_final std={float(xl_final.std()):.4f} "
                  f"range=[{float(xl_final.min()):.2f},{float(xl_final.max()):.2f}]")
        dram_peak("diffusion samples done")

        confidence = []
        if confidence_aux_host is not None:
            if progress_fn is not None:
                progress_fn("confidence", step=0, total=0)
            dev_s = _T.lever("conf_dev_s")
            si_trunk = None if dev_s else torch.Tensor(ttnn.to_torch(si_trunk_d)).float().reshape(n_token, -1)
            shared = {"zij_trunk_d": zij_trunk_d, "si_trunk_d": si_trunk_d, "si_input_d": si_input_dev}
            if not distogram:
                shared["distogram"] = None
            disorder = [None] * len(samples)
            if sasa_pool is not None:
                disorder = [self._host_thread().submit(
                    _disorder_score_split, sasa_pool, confidence_aux_host["atom_array"], sample)
                    for sample in samples]
            confidence = [
                self._confidence(sample, s_input, si_trunk, None, confidence_aux_host,
                                 shared, disorder_fut=fut)
                for sample, fut in zip(samples, disorder)
            ]
            if "z_ij_d" in shared:
                li_d, lj_d, _tables_d = shared["z_ij_d"]
                for t in (li_d, lj_d):
                    ttnn.deallocate(t)
            best_index = max(range(len(samples)), key=lambda i: confidence[i]["ranking_score"])
            dram_peak(f"confidence done [samples={len(samples)}]")
        else:
            best_index = 0
        return OpenFold3FoldResult(samples, confidence, best_index)

    @_T.under_lever_scope
    def fold_many(self, targets: list[dict], *, no_rollout_steps: int,
                  progress_fn=None, distogram: bool = False):
        with self.bh_fast_scope():
            return self._fold_many_inner(
                targets, no_rollout_steps=no_rollout_steps,
                progress_fn=progress_fn, distogram=distogram)

    def _fold_many_inner(self, targets: list[dict], *, no_rollout_steps: int,
                         progress_fn=None, distogram: bool = False):
        """Fold B distinct targets sharing `(n_token, NP, nb)` in ONE batched diffusion rollout.

        Each target runs its own trunk, diffusion conditioning pair, and atom-encoder invariants
        (zero cross-fold contamination), then all B targets step together through ONE traced
        `[B, NP, 3]` `edm_device` rollout (`sampler.rollout_many`), followed by overlapped host
        `_disorder_score` + device confidence heads. Returns `list[OpenFold3FoldResult]`."""
        if len(targets) == 1:
            t0 = targets[0]
            return [self.fold(
                template_feat=t0["template_feat"], msa_feat=t0["msa_feat"],
                s_input=t0["s_input"], relpos=t0["relpos"], token_bonds=t0["token_bonds"],
                token_mask=t0["token_mask"], dm_aux_host=t0["dm_aux_host"],
                n_atom=t0["n_atom"], n_token=t0["n_token"],
                no_rollout_steps=no_rollout_steps, seed=t0["seed"], no_samples=1,
                confidence_aux_host=t0.get("confidence_aux_host"),
                progress_fn=progress_fn, template_slots=t0.get("template_slots"),
                distogram=distogram)]

        import torch.nn.functional as F
        from concurrent.futures import ThreadPoolExecutor
        from .openfold3_sample_diffusion import pad_dim
        from .token_axis import (TILE, bucket_enabled, bucket_multiple, bucketed_width,
                                 pad_amount, pad_poison, token_pad_masks_tt)
        ft = self._ft
        B = len(targets)
        n_token = int(targets[0]["n_token"])
        nb = int(targets[0]["dm_aux_host"]["nb"])
        NP = int(targets[0]["dm_aux_host"]["NP"])
        n_tok_pad = bucketed_width(n_token, TILE)
        assert bucket_multiple("openbind") == bucket_multiple("openfold3")
        tok_pad = pad_amount(n_token, bucket_multiple("openfold3")) if bucket_enabled() else 0
        n_tok_trunk = n_token + tok_pad
        pair_bucketed = bool(tok_pad) and n_tok_trunk == n_tok_pad

        for k, tk in enumerate(targets):
            assert int(tk["n_token"]) == n_token and int(tk["dm_aux_host"]["NP"]) == NP and int(tk["dm_aux_host"]["nb"]) == nb, (
                f"fold_many target {k} bucket mismatch")

        # Launch per-target diffusion RNG draws on CPU while trunks run on device.
        _sw_req = max(B, int(os.environ.get("TT_BIO_OF3_SASA_WORKERS", str(B))))
        pool = self.__dict__.get("_host_pool_many")
        if pool is None or pool._max_workers < _sw_req:
            pool = ThreadPoolExecutor(max_workers=max(1, _sw_req), thread_name_prefix="of3-dis")
            self._host_pool_many = pool
        noise_schedule = create_noise_schedule(no_rollout_steps, **self.ns_cfg)
        n_atoms_pre = [int(tk["n_atom"]) for tk in targets]
        rng_pool = self.__dict__.get("_rng_pool_many")
        if rng_pool is None:
            rng_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="of3-rng")
            self._rng_pool_many = rng_pool
        seeds_pre = [int(tk["seed"]) for tk in targets]
        t_l_pre = []
        c_tau_l_pre = []
        for tau in range(len(noise_schedule) - 1):
            c_tau_ = float(noise_schedule[tau + 1])
            gamma_ = self.gamma_0 if c_tau_ > self.gamma_min else 0
            t_l_pre.append(float(noise_schedule[tau]) * (gamma_ + 1))
            c_tau_l_pre.append(c_tau_)
        use_rng_proc = env_flag("TT_BIO_OF3_RNG_PROC", False)
        if use_rng_proc:
            rw = self.__dict__.get("_rng_worker")
            if rw is None:
                rw = _RngWorker()
                self._rng_worker = rw
            from . import openfold3_sample_diffusion as _of3_sd
            nz_bf16 = (os.environ["TT_BIO_OF3_NZ_BF16"] == "1"
                       if "TT_BIO_OF3_NZ_BF16" in os.environ
                       else bool(_of3_sd.NZ_BF16))
            def _build_pre_smp():
                xl_all, rt_all, tr_all, nz_all = rw.run(
                    seeds_pre, n_atoms_pre, NP, noise_schedule,
                    self.gamma_0, self.gamma_min, self.noise_scale, nz_bf16)
                T_ = len(t_l_pre)
                f32_ = ttnn.float32
                nz_dt_ = ttnn.bfloat16 if nz_bf16 else f32_
                pre_smp_ = [(ttnn.from_torch(rt_all[i].contiguous(), layout=ttnn.TILE_LAYOUT, dtype=f32_),
                             ttnn.from_torch(tr_all[i].contiguous(), layout=ttnn.TILE_LAYOUT, dtype=f32_),
                             ttnn.from_torch(nz_all[i].contiguous(), layout=ttnn.ROW_MAJOR_LAYOUT, dtype=nz_dt_))
                            for i in range(T_)]
                rt_raw_ = rt_all.transpose(-1, -2).contiguous()
                nz_flat_ = nz_all.view(T_, B, NP, 3)
                rls_ = [(xl_all[k, :n_atoms_pre[k]],
                         rt_raw_[:, k],
                         tr_all[:, k, 0],
                         nz_flat_[:, k, :n_atoms_pre[k]],
                         t_l_pre, c_tau_l_pre) for k in range(B)]
                return rls_, pre_smp_
        else:
            def _build_pre_smp():
                rls = [self._gen_rollout(noise_schedule, n_atoms_pre[k], seeds_pre[k]) for k in range(B)]
                return rls, self.sampler.pack_rollout_many_steps(
                    [r[1] for r in rls], [r[2] for r in rls], [r[3] for r in rls], n_atoms_pre, NP)
        pack_fut = rng_pool.submit(_build_pre_smp)

        # 1. Per-target trunk + conditioning pair + NPE/pair-update invariants
        si_trunks, si_inputs, zij_trunks, zij_pads = [], [], [], []
        cl_pads, plms, amcs, kidx_list, valid_list, mb_list = [], [], [], [], [], []
        tok_masks, tok_pads, tok_col_pads = [], [], []
        idxs_host, means_host, atom_masks_host, n_atoms = [], [], [], []
        _to_act = (lambda t: self.sampler.to_act_dtype(t)) if self.sampler._act_dtype != ttnn.bfloat16 else (lambda t: t)

        for k, tk in enumerate(targets):
            prep_fn = tk.get("prepare")
            if prep_fn is not None:
                prep_fn(tk)
            s_input = tk["s_input"]
            relpos = tk["relpos"]
            token_bonds = tk["token_bonds"]
            token_mask = tk["token_mask"]
            template_feat = tk["template_feat"]
            msa_feat = tk["msa_feat"]
            dm_aux_host = tk["dm_aux_host"]
            n_atom = int(tk["n_atom"])
            n_atoms.append(n_atom)

            s_input_d = ft(s_input.unsqueeze(0))
            relpos_dev = None
            if isinstance(relpos, tuple):
                if not pair_bucketed:
                    relpos_dev = pair_lookup_device(*relpos, self.device)
                relpos = relpos[1][relpos[0].long()] if tok_pad else None
            elif not pair_bucketed:
                relpos_dev = ft(relpos.unsqueeze(0))
            token_bonds_dev = ttnn.unsqueeze(ft(token_bonds.unsqueeze(0)), -1)
            if tok_pad:
                q = pad_poison()
                _pad2 = lambda t: F.pad(t, (0, 0, 0, tok_pad, 0, tok_pad), value=q)
                s_input_t = ft(F.pad(s_input, (0, 0, 0, tok_pad), value=q).unsqueeze(0))
                relpos_t = ft(_pad2(relpos).unsqueeze(0))
                token_bonds_t = ttnn.unsqueeze(
                    ft(F.pad(token_bonds, (0, tok_pad, 0, tok_pad), value=q).unsqueeze(0)), -1)
                tmpl_h = {key: _pad2(v) for key, v in template_feat.items()}
                msa_d = F.pad(msa_feat, (0, 0, 0, tok_pad), value=q).unsqueeze(0)
                _, pair_mask_pad, attn_mask_pad = token_pad_masks_tt(n_token, n_tok_trunk, self.device)
            else:
                s_input_t, relpos_t, token_bonds_t = s_input_d, relpos_dev, token_bonds_dev
                tmpl_h = template_feat
                msa_d = msa_feat.unsqueeze(0)
                pair_mask_pad = attn_mask_pad = None

            s_init_d, z_init_d = self.input_glue(s_input_t, relpos_t, token_bonds_t)
            s_trunk_d, z_trunk_d = self.trunk(
                s_init_d, z_init_d, tmpl_h, msa_d, s_input_t,
                progress_fn=progress_fn, template_slots=tk.get("template_slots"),
                pair_mask=pair_mask_pad, attn_mask=attn_mask_pad)
            if tok_pad:
                s_trunk_d = ttnn.slice(s_trunk_d, (0, 0, 0), (1, n_token, s_trunk_d.shape[2]))
                if pair_bucketed:
                    relpos_dev = relpos_t
                else:
                    z_trunk_d = ttnn.slice(z_trunk_d, (0, 0, 0, 0),
                                           (1, n_token, n_token, z_trunk_d.shape[3]))
                    ttnn.deallocate(relpos_t)
                for t in (s_input_t, token_bonds_t, pair_mask_pad, attn_mask_pad):
                    ttnn.deallocate(t)
            else:
                ttnn.deallocate(token_bonds_dev)
            trunk_tap("trunk_exit:s_trunk", s_trunk_d, always=True)

            tm_pair = F.pad(token_mask, (0, tok_pad)) if pair_bucketed else token_mask
            pair_mask_dev = ttnn.unsqueeze(ft((tm_pair[:, None] * tm_pair[None, :]).unsqueeze(0)), -1)
            tok_mask_dev = ft(token_mask.reshape(1, n_token, 1))

            # Build conditioned pair + atom-encoder invariants now and free transient inputs
            zij_in = _to_act(z_trunk_d)
            relp_in = _to_act(relpos_dev)
            zij_cond = self.sampler.dc.pair(zij_in, relp_in, pair_mask_dev)
            if zij_in is not z_trunk_d:
                ttnn.deallocate(zij_in)
            if relp_in is not relpos_dev:
                ttnn.deallocate(relp_in)
            ttnn.deallocate(relpos_dev)
            n_pair = int(zij_cond.shape[1])
            if n_pair != n_token:
                pm_a = pair_mask_dev if self.sampler._act_dtype == ttnn.bfloat16 else _to_act(pair_mask_dev)
                zij_cond = ttnn.multiply_(zij_cond, pm_a)
                if pm_a is not pair_mask_dev:
                    ttnn.deallocate(pm_a)
            ttnn.deallocate(pair_mask_dev)
            zij_pad = pad_dim(zij_cond, self.sampler._act_dtype, n_pair, n_tok_pad, dims=2)
            if zij_pad is not zij_cond:
                ttnn.deallocate(zij_cond)

            prep_dm_fn = tk.get("prepare_dm")
            if prep_dm_fn is not None:
                prep_dm_fn(tk)
            aux = build_dm_device_aux(
                self.device, ft,
                cl0=dm_aux_host["cl0"], plm0=dm_aux_host["plm0"],
                atom_mask=dm_aux_host["atom_mask"],
                atom_to_token_index=dm_aux_host["atom_to_token_index"],
                npe_q_indices=dm_aux_host["npe_q_indices"],
                npe_k_indices=dm_aux_host["npe_k_indices"],
                zij_mask=dm_aux_host["zij_mask"],
                key_block_idxs=dm_aux_host["key_block_idxs"],
                invalid_mask=dm_aux_host["invalid_mask"],
                mask_trunked=dm_aux_host["mask_trunked"],
                atom_to_token_mean=dm_aux_host["atom_to_token_mean"],
                token_mask=token_mask, n_atom=n_atom, n_token=n_token, nb=nb, NP=NP,
                n_tok_pad=n_tok_pad,
                cl0_d=dm_aux_host.get("cl0_d"), plm0_d=dm_aux_host.get("plm0_d"),
                pm_d=dm_aux_host.get("pm_d"), mb_d=dm_aux_host.get("mb_d"), for_many=True)

            cl_pad_k, plm_k = self.sampler.dm._invariants(
                _to_act(aux["cl0_d"]), _to_act(aux["plm0_d"]), _to_act(s_trunk_d), zij_pad,
                _to_act(aux["amc_d"]), aux["idx_tt"], aux["flat_tt"],
                _to_act(aux["zij_mask_d"]), aux["kidx_tt"], _to_act(aux["valid_d"]),
                _to_act(aux["pm_d"]), NP, nb)
            for key in ("cl0_d", "plm0_d", "amc_na_d", "idx_tt", "flat_tt", "zij_mask_d", "pm_d", "mean_d"):
                if aux[key] is not None:
                    ttnn.deallocate(aux[key])

            si_trunks.append(s_trunk_d)
            si_inputs.append(s_input_d)
            zij_trunks.append(z_trunk_d)
            zij_pads.append(zij_pad)
            cl_pads.append(cl_pad_k)
            plms.append(plm_k)
            amcs.append(aux["amc_d"])
            kidx_list.append(aux["kidx_tt"])
            valid_list.append(aux["valid_d"])
            mb_list.append(aux["mb_d"])
            tok_masks.append(tok_mask_dev)
            tok_pads.append(aux["tok_pad_tt"])
            tok_col_pads.append(aux["tok_col_pad_tt"])
            idxs_host.append(dm_aux_host["atom_to_token_index"])
            means_host.append(dm_aux_host["atom_to_token_mean"])
            atom_masks_host.append(dm_aux_host["atom_mask"].float().reshape(n_atom))

        # 2. Batched cross-fold diffusion rollout (ONE traced [B, NP, 3] edm_device loop)
        rollouts, pre_smp_packed = pack_fut.result()
        _, _, _, _, t_l, c_tau_l = rollouts[0]
        kidx_host_list = [t["dm_aux_host"]["key_block_idxs"] for t in targets]
        xl_finals = self.sampler.rollout_many(
            [r[0] for r in rollouts], atom_masks_host,
            si_trunks, si_inputs, zij_pads, cl_pads, plms, amcs,
            idxs_host, kidx_list, valid_list, mb_list, means_host,
            tok_masks, tok_pads, tok_col_pads,
            n_atoms, NP, nb, n_token, n_tok_pad,
            [r[1] for r in rollouts], [r[2] for r in rollouts], [r[3] for r in rollouts],
            t_l, c_tau_l, self.step_scale, progress_fn=progress_fn, pre_smp=pre_smp_packed,
            kidx_host=kidx_host_list, tok_masks_host=[t["token_mask"] for t in targets])
        del rollouts

        # Free diffusion-only device tensors before confidence heads
        for grp in (zij_pads, cl_pads, plms, amcs, kidx_list, valid_list, mb_list,
                    tok_masks, tok_pads, tok_col_pads):
            for t in grp:
                ttnn.deallocate(t)

        # 3. Overlapped non-GIL subprocess _disorder_score + device confidence heads + deferred post-processing
        sasa_pool = self.__dict__.get("_sasa_pool")
        if sasa_pool is None and B > 1:
            try:
                _sw = int(os.environ.get("TT_BIO_OF3_SASA_WORKERS", str(B)))
                sasa_pool = _SasaWorkerPool(max(1, _sw))
                self._sasa_pool = sasa_pool
            except Exception:
                sasa_pool = None
        disorder_futs = []
        for k, tk in enumerate(targets):
            caux = tk.get("confidence_aux_host")
            if caux is not None and caux.get("atom_array") is not None:
                disorder_futs.append(pool.submit(_disorder_score_fast, sasa_pool, caux["atom_array"], xl_finals[k]))
            else:
                disorder_futs.append(None)

        dev_s = _T.lever("conf_dev_s")
        post_futs = []
        for k, tk in enumerate(targets):
            caux = tk.get("confidence_aux_host")
            if caux is not None:
                si_trunk_h = None if dev_s else torch.Tensor(ttnn.to_torch(si_trunks[k])).float().reshape(n_token, -1)
                shared = {"zij_trunk_d": zij_trunks[k], "si_trunk_d": si_trunks[k], "si_input_d": si_inputs[k]}
                if not distogram:
                    shared["distogram"] = None
                post_fn = self._confidence(xl_finals[k], tk["s_input"], si_trunk_h, None,
                                           caux, shared, disorder_fut=disorder_futs[k],
                                           defer_post=True)
                post_futs.append(pool.submit(post_fn))
                if "z_ij_d" in shared:
                    li_d, lj_d, _tables_d = shared["z_ij_d"]
                    ttnn.deallocate(li_d)
                    ttnn.deallocate(lj_d)
            else:
                post_futs.append(None)
            for t in (si_trunks[k], si_inputs[k], zij_trunks[k]):
                ttnn.deallocate(t)
        results = []
        for k, pf in enumerate(post_futs):
            conf = [pf.result()] if pf is not None else []
            results.append(OpenFold3FoldResult([xl_finals[k]], conf, 0))
        return results
