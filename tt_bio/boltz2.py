# Boltz-2: Unified PyTorch model file
# This file combines utilities, potentials, core modules, model components, and Boltz2 class.
# For Tenstorrent-specific modules, see tenstorrent.py
# For CPU/reference fallback modules, see reference.py

from __future__ import annotations

import contextlib
import gc
import os
import sys
from abc import ABC, abstractmethod
from functools import partial
from math import exp, pi, sqrt
from types import SimpleNamespace
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch
import torch._dynamo
import torch.nn.functional as F
from einops import rearrange
from einops.layers.torch import Rearrange
from scipy.stats import truncnorm
from torch import nn, Tensor
from torch.nn import Linear as TorchLinear, Module, ModuleList, Sequential
from torch.nn.functional import one_hot, pad

from tt_bio.data import const
from pathlib import Path
from tt_bio.envflags import env_flag, env_int
from tt_bio.sample_chunks import denoise_in_chunks, resolve_sample_chunk_width
from tt_bio.runtime import serial_host


class _LazyTenstorrent:
    """Lazy handle on tt_bio.tenstorrent, imported on first attribute access.

    A module-scope ``from tt_bio import tenstorrent`` here made ``import
    tt_bio.boltz2`` require the ttnn wheel, which broke ``tt-bio --help`` and the
    Boltz-2 CPU/GPU path on hosts without the Tenstorrent SDK (issue #6). The
    ttnn modules are only ever constructed on the ``use_tenstorrent=True`` path,
    so deferring the import to first use loses nothing."""

    def __getattr__(self, name):
        from tt_bio import tenstorrent as _t

        return getattr(_t, name)


tenstorrent = _LazyTenstorrent()


# Boltz-2's precision levers (tenstorrent.LEVERS) per mode: the shared kernels' switches, graded on
# this model's own accuracy set before a name goes in, so a lever graded only on another model never
# reaches it. A harness grades a candidate through the serving path with TT_BIO_LEVERS.
# Normal: Wormhole 11-set grade PASS, 44 paired folds, same-seed top pose median 0.895 A against the
# A/A seed floor 1.784 A, every paired CI covers 0 or sits on the better side, docking 24/44 both;
# c730 157.98 -> 147.17 s (spd-boltz2 g1/s1, 2026-10-09).
# triatt_tail is not in the normal set: its 11-set normal grade passed on Wormhole (88 paired folds) but failed on
# Blackhole p150a (88 paired, seeds 101-108): ipTM -0.0225 [-0.0409, -0.0059], CA-lDDT -0.0003 [-0.0006, -0.0001]
# (spd-integrate gttbh, 2026-10-12). It was worth ~0.8 s of a 16 s fold at 512 x 1.
# opm_jd (the OPM contracts b in (j d) row order, so its output needs no relayout) moves bytes, not arithmetic, and
# rides in both modes on its digest: CIFs identical on and off, Galaxy chip 512 x 1 (1000 MHz, 5 pairs each), normal
# 31.20 -> 30.68 s (5/5 pairs faster), fast -0.29 s median (spd-gap-small opmj, 2026-10-15).
# atomp_dev (the diffusion conditioning's atom-pair tensor and its bias stacks built on the card instead of the host)
# rides in both modes. Run-to-run deterministic (every stage bit-identical over 4 reps), encoder / decoder rel error vs
# float64 0.0045 / 0.0043. 11-set grade, each mode's set vs the same set + atomp_dev, 44 paired folds per mode, PASS
# on both chips, docking 24 -> 24 in all four: Wormhole (spd-gap-small gapd, 2026-10-17) same-seed top pose median
# 0.689 A normal / 0.631 A fast against A/A floors of 1.697 / 2.008 A; Blackhole (gapdbh, 2026-10-18) CA-lDDT +0.0004
# [-0.0003, +0.0014] normal / -0.0000 [-0.0005, +0.0005] fast. 512 x 1, 6 pairs each: Galaxy chip (1000 MHz) normal
# -0.71 s, fast -0.55 s (apab2); p150a (1331-1350 MHz) normal -0.01 s, fast -0.11 s (apbh).
LEVERS_NORMAL = frozenset({"trimul_ibw", "trimul_tail", "trunk_hifi3", "dit_sdpa32", "silu_f32", "opm_jd",
                           "atomp_dev"})
# Fast: tenstorrent.FAST_LEVERS on the normal path. The process-wide `--fast` switch
# (tenstorrent._FAST_MODE: bfp8 activations, narrower chunks) is off inside Boltz-2, because on
# Wormhole c730 it folds in 159.7 s against 135.5 s for normal mode, while this set folds in 123.4 s
# (l1024: 217.4 / 181.6 / 168.3 s; spd-boltz2 s4, 2026-10-09). Wormhole fast grade against normal, 11-set x 4 seeds:
# PASS, CA-lDDT +0.0018, pLDDT -0.0002, docking 24/44 both (spd-boltz2 gf1).
# triatt_tail (the gate, output projection and residual add of triangle attention in one program) is graded on
# Protenix-v2 in both modes. On Boltz-2 fast at 512 x 1 on p150a it reads 14.60 / 14.67 s against 14.81 / 15.00 s
# (interleaved, 3 warm each), pLDDT 0.852 -> 0.850 (spd-gap-small abK, 2026-10-12). Boltz-2 fast grade on
# Blackhole PASS, 44 paired folds (spd-integrate gttbh/fast, 2026-10-12).
# adaln_mod (each fp32 AdaLN modulates in one addcmul) is graded on Boltz-2 fast against this set without it:
# Wormhole PASS, 42 paired, top pose 0.989 A vs a 1.801 A seed floor (spd-integrate gad); Blackhole PASS, 44 paired,
# top pose median 1.255 A vs a 1.779 A floor, pLDDT within +-0.003 per complex, docking 24/44 both. p150a 512 x 1,
# interleaved: 13.51 / 14.40 s against 14.43 / 14.74 s (spd-gap-small abO, 2026-10-12).
# trimul_t1 / trimul_t2 (the triangle multiplication's in-projection and its tail as fused kernels) are graded on
# Boltz-2 fast against this set without them: Wormhole PASS, top pose 1.10 A vs a 1.81 A floor; Blackhole PASS,
# 44 paired, top pose median 1.251 A vs 1.797 A, docking 24/44 both, pLDDT within 0.004 per complex (spd-integrate
# gb2t). 512 x 1: Wormhole 25.9 -> 24.1 s, p150a 13.58 -> 13.03 s (spd-gap-small). Their normal grade fails the
# 0.6 A kill bar on both (top pose 0.876 / 0.845 A), so normal keeps the incumbent.
# diffusion_bf16, dit_sdpa and atom_sdpa are NOT in this set: no code on Boltz-2's path reads any of them
# (diffusion_bf16 is read by openfold3_fold.py and protenix.py; dit_sdpa by protenix.py; atom_sdpa by
# openfold3_atom_transformer.py and protenix.py). Dropping them folds byte-identical CIFs on the 512 x 1 page cell
# (p300c, one process per arm, bzx-precision-graded screen2 and screen4, 2026-12-16). The same dead names remain in
# the BoltzGen copy (boltzgen/model/models/boltz.py).
LEVERS_FAST = frozenset({"acc_off", "transition_b8", "opm_b8",
                         "trimul_ibw", "trimul_tail", "trimul_gin", "trunk_hifi3", "dit_sdpa32", "silu_f32",
                         "triatt_tail", "adaln_mod", "transition_ws", "trimul_t1", "trimul_t2", "ws_resid",
                         "opm_jd", "atomp_dev"})
# Wormhole --fast adds the pair LayerNorm fused into triangle attention's projections (protenix.TRIATT_LN). Wormhole
# 11-set fast grade, LEVERS_FAST vs + these, 44 paired folds (spd-gap-small gtalb2, 2026-10-15), PASS: CA-lDDT
# -0.0005 [-0.0013, +0.0001], pLDDT within 0.004 per complex, docking 24 -> 24. Galaxy chip 512 x 1 -0.64 s (5/5 pairs).
# It also takes dit_cond_jit (the token DiT's conditioning projected per layer). Wormhole 11-set fast grade, fast vs
# fast+dit_cond_jit, 44 paired folds (spd-gap-small gb2cj, 2026-10-15), PASS: same-seed top pose median 0.744 A
# (A/A floor 1.731 A), CA-lDDT -0.0004 [-0.0011, +0.0003], docking 24 -> 24. Galaxy chip 512 x 1 (1000 MHz) 23.26 ->
# 22.83 s median, every warm pair faster. On p150a it is 0.35 s slower (5/5 pairs), so Blackhole leaves it off.
# And trimul_sig6: Wormhole 11-set fast grade, 44 paired folds (gsig6, 2026-10-15), PASS: top pose median 1.083 A
# (floor 1.731 A), CA-lDDT -0.0006 [-0.0021, +0.0005], docking 24 -> 24; Galaxy chip -0.12 s (3 of 4 pairs).
# dit_shoist (the token DiT's conditioning as three wide linears a step, blocks reading their columns in place) is
# graded on p150a: 11-set fast grade, 44 paired folds (spd-gap-small gshxbh, 2026-10-16), PASS: top pose median
# 0.486 A vs the 1.828 A floor, CA-lDDT +0.0010 [+0.0003, +0.0018], docking 24 -> 24; 5 samples 12.65 -> 12.28 s
# (shxb). On Wormhole it is no faster than dit_cond_jit (shjw: -0.06 s over 3 pairs), so Wormhole keeps dit_cond_jit.
# And dit_cond_jcat: each DiT layer's six conditioning projections as three [768, 1536] linears read in place. Wormhole
# 11-set fast grade, 43 paired folds (spd-gap-small gjcw, 2026-10-18), PASS: top pose median 1.035 A (floor 1.730 A),
# CA-lDDT +0.0015 [+0.0008, +0.0023], docking 24 -> 24; Galaxy chip 512 x 1 (1000 MHz) 20.37 -> 20.15 s, 4/4 warm pairs.
# And triatt_k1 (triangle attention in one k chunk where the trimmed CB set fits): 512-token set fast grade, 44 paired
# folds (gk1b2, 2026-10-19), PASS: top pose median 1.309 A (floor 2.381 A), CA-lDDT -0.0002 [-0.0009, +0.0005], docking
# 24 -> 24; Galaxy chip 512 x 1 (1000 MHz) -0.26 s median, 7/8 warm pairs (k1b2).
# atom_l1 (the atom transformer's intermediates in L1) is placement only: on a Galaxy chip at 512 x 1 (1000 MHz) both
# modes fold byte-identical CIFs with it, normal -0.63 s (6/6 warm pairs), fast -0.54 s (5/6) (spd-gap-small al1,
# 2026-10-19), so it needs no grade. Blackhole leaves it off until a p150a pair reads it.
# trimul_bres in normal (no acc_off there) is the same: byte-identical CIFs, Galaxy chip 512 x 1 (1000 MHz) 28.45 ->
# 28.24 s, -0.21 s median, 7/8 warm pairs (spd-gap-small xf9, 2026-10-21).
# Wormhole normal also takes eleven levers the fast set graded: triatt_tail, triatt_k1, triatt_ln, apb_ln, dit_cond_jit,
# dit_cond_jcat, dit_cond_steps, adaln_mod, transition_ws, ws_resid, trimul_sig6. Galaxy chip 512 x 1 (1000 MHz), 4
# in-process pairs: -5.23 s median (l0, spd-m-boltz2-3, 2026-11-06); transition_ws alone is -2.59 s. 44-fold normal grade
# as a stack (gswh): vs TT_BIO_LEVERS=none top pose median 1.145 A (floor 2.386 A), CA-lDDT +0.0019 [+0.0007, +0.0033],
# DockQ +0.0108 [+0.0035, +0.0189], docking 24 -> 24; vs the previous Wormhole normal set 1.290 A (floor 2.283 A),
# CA-lDDT +0.0018 [+0.0008, +0.0028], docking 24 -> 24.
# trimul_t2 alone (the tail as one fused kernel, without T1's in-projection cut) on top of that set: 44-fold normal
# grade (g2wh, spd-m-boltz2-4, 2026-11-16), PASS vs the set: top pose median 1.353 A (floor 2.359 A), DockQ -0.0063
# [-0.0176, +0.0022], CA-lDDT -0.0003 [-0.0010, +0.0002], docking 24 -> 24; vs TT_BIO_LEVERS=none PASS, CA-lDDT
# +0.0016 [+0.0004, +0.0030]. Galaxy chip 512 x 1 (1000 MHz) -1.29 s median, 4/4 in-process pairs (l1wh). trimul_gin
# fails the same grade (DockQ -0.0084 [-0.0167, -0.0019]), so Wormhole normal stays off it.
# trimul_t1 + triatt_ln_b8 + triatt_ln_b8g on top, graded as a stack (g3wh, spd-m-boltz2-4, 2026-11-16): PASS vs the
# set, top pose median 1.566 A (floor 2.500 A), DockQ +0.0022 [-0.0053, +0.0109], TM -0.0053 [-0.0137, +0.0015],
# docking 24 -> 24; vs TT_BIO_LEVERS=none PASS, DockQ +0.0065 [+0.0008, +0.0129], CA-lDDT +0.0019 [+0.0008, +0.0031].
# Either half alone fails the same grade on TM (t1 -0.0097 [-0.0163, -0.0039], ln_b8 pair -0.0133 [-0.0274, -0.0023]),
# so the stack goes in whole or not at all. Galaxy chip 512 x 1 (1000 MHz), in-process pairs on the set: trimul_t1
# -2.93 s (3/3 warm), the ln_b8 pair -0.75 s (3/4) (l3wh); the stack -3.83 s, 21.49 -> 17.66 s, 4/4 (l4wh).
# Wormhole lean stack (spd-m-boltz2-8, 2026-12-21): drops dit_cond_jit/jcat/steps (which blocked diffusion_trace) and
# enables the graded token-DiT, trimul, atom, and triangle-attention fusions. Galaxy chip 512 x 1 (1000 MHz, traced):
# normal 15.832 -> 13.269 s (-16.19%), fast 15.116 -> 12.614 s (-16.55%, 3.76x GREEN).
# 44-fold normal grade (g1whn_c512_v2, 11 complexes x 4 seeds): PASS, dockq +0.0068 [+0.0019, +0.0124], lddt_ca +0.0057
# [+0.0041, +0.0072], plddt +0.0034 [+0.0022, +0.0047], iptm -0.0540 [-0.1223, +0.0038], docking 24/44 -> 24/44,
# top-pose median 1.446 A (floor 1.907 A), 0/11 complexes exceed own A/A median.
# Isolated dit_fc123g at samples=1 (g1wh_fc123g_n_s1, 44 folds, quad_delta -0.331 s / -2.4% on 512 x 1; declines cleanly
# at samples=5 on WH because 930-964 KB > 900 KB): PASS, dockq +0.0022 [-0.0022, +0.0071], lddt_ca +0.0003
# [-0.0004, +0.0009], plddt +0.0002 [-0.0003, +0.0008], iptm +0.0014 [-0.0187, +0.0250], docking 24/44 -> 24/44,
# top-pose median 0.772 A (floor 2.035 A).
# MEGA + triatt_tail_wh_noc (whx-boltz2-rfd4, 2026-12-21): 9-lever stack (atom_dit_fuse, opm_fused, dit_gres,
# dit_gres_m2, dit_gres_n3, dit_act_l1_tok, dit_cond_l1_b1, dit_fc12g_b2a_96, pair_trans_pb) passed all 4 Wormhole
# 44-fold accuracy panels (0 hangs across 176 folds, docking 24/44 both in every panel):
#   S11 fast:   PASS, dockq -0.0004, lddt_ca -0.0008, plddt +0.0007, iptm -0.0074, top pose 0.956 A (floor 1.339 A)
#   S11 normal: PASS, dockq -0.0060, lddt_ca -0.0001, plddt +0.0017, iptm -0.0061, top pose 1.312 A (floor 1.578 A)
#   S512 fast:  PASS, dockq -0.0006, lddt_ca -0.0005, plddt +0.0004, iptm +0.0084, top pose 1.255 A (floor 2.217 A)
#   S512 norm:  PASS, dockq +0.0078, lddt_ca +0.0006, plddt +0.0016, iptm +0.0167, top pose 1.562 A (floor 1.993 A)
# cdk2x2_512 traced (AICLK 1000 MHz): MEGA fast 12.706 -> 10.772 s (-1.816 s); bit-exact triatt_tail_wh_noc -0.085 s.
# pair_ln + pair_ln_hm + apb_qkvf_bf16 (2026-12-21, WH normal + fast):
#   Timing (.110, 1000 MHz): N w13_med -0.075 s (quad -0.1535 s); F w13_med -0.038 s (quad -0.065 s).
#   44-fold WH grades (0 failed, 0 hangs, docking 24/44 both arms on all 4 panels):
#     S11 normal (norm_sub):  PASS, dockq +0.0016 [-0.0095, +0.0119], lddt_ca -0.0003, plddt +0.0007, pose 0.917 A (floor 1.578 A)
#     S512 normal (norm_sub): PASS, dockq -0.0008 [-0.0042, +0.0023], lddt_ca -0.0002, plddt +0.0016, iptm +0.0284, pose 1.310 A (floor 1.993 A)
#     S11 fast (fast_pln):    PASS, dockq -0.0053 [-0.0155, +0.0019], lddt_ca -0.0007, plddt +0.0005, iptm +0.0054, pose 1.224 A (floor 1.339 A)
#     S512 fast (fast_pln):   PASS, dockq +0.0046 [-0.0020, +0.0137], lddt_ca -0.0011, plddt +0.0007, iptm +0.0057, pose 1.356 A (floor 2.217 A)
#   dit_hifi2 is NOT in WH defaults: it hangs on WH S11 (9HL2 s102, 9TH6 s101, 9TY2 s102, 9W89 s102) in forward_traced.
#   dit_adaln_m5 is NOT in WH defaults: bit-exact on WH normal (-0.032 s med) but flat/slower on --fast (+0.085 s).
WH_LEVERS_NORMAL = LEVERS_NORMAL | {"atom_l1", "trimul_bres", "triatt_tail", "triatt_k1", "triatt_ln", "apb_ln",
                                    "adaln_mod", "transition_ws",
                                    "ws_resid", "trimul_sig6", "trimul_t2", "trimul_t1", "triatt_ln_b8",
                                    "triatt_ln_b8g", "ws_psilu", "atom_kvw", "trimul_x8", "pair_x8t", "pwa_heads",
                                    "dit_qkvf", "dit_qkvf_h2", "dit_shard", "dit_shoist", "dit_qbox", "dit_q128",
                                    "dit_qsplit", "dit_sdpa_rd", "dit_mask_chain", "dit_mask_mcast", "dit_sig_cons",
                                    "dit_sig_bf16", "dit_bias8", "dit_tl1", "dit_cond_l1", "dit_act_l1",
                                    "dit_cond_sh8", "ie_dev", "transition_b8", "adaln_at", "dit_w8",
                                    "trimul_skip_ones_mask", "trimul_t1_psig", "trimul_t2_psig", "trimul_t1_hrr",
                                    "trimul_t1_il4", "trimul_t1_il4g", "trimul_t1_wstream", "trimul_t2_wmc",
                                    "atom_mod", "atom_trans_gres", "triatt_sdpa_tail", "triatt_sdpa_f32s",
                                    "triatt_tail_t_pipe", "triatt_tail_bias", "triatt_head_groups", "dit_fc123g",
                                    "atom_dit_fuse", "opm_fused", "dit_gres", "dit_gres_m2", "dit_gres_n3",
                                    "dit_act_l1_tok", "dit_cond_l1_b1", "dit_fc12g_b2a_96", "pair_trans_pb",
                                    "triatt_tail_wh_noc", "pair_ln", "pair_ln_hm", "apb_qkvf_bf16",
                                    "dit_chunk"}
# atom_kvw + trimul_x8 + pair_x8t on top of that set, graded as a stack (g1wh, spd-m-boltz2-5, 2026-11-20): 44-fold
# normal grade PASS, top pose median 1.332 A (floor 2.355 A), DockQ -0.0041 [-0.0139, +0.0028], CA-lDDT -0.0001
# [-0.0006, +0.0004], docking 24 -> 24. Galaxy chip 512 x 1 (AICLK median 1000 MHz), warm pairs past warm0:
# trimul_x8 + pair_x8t -0.32 s (3/3), atom_kvw -0.17 s (2/3) (n1wh); the three with adaln_at -0.59 s (3/3, n3wh).
# triatt_ln_b8 + triatt_ln_b8g (triatt_ln writes q, k, v and the gate bfp8): 512-token set fast grade, 44 paired folds
# (spd-gap-small gtlb2, 2026-10-19), PASS: top pose median 1.566 A (floor 2.245 A), CA-lDDT +0.0003 [-0.0006, +0.0013],
# docking 24 -> 24; Galaxy chip 512 x 1 (1000 MHz) -0.98 s median, 5/5 warm pairs (tlb2).
# dit_shard (the token DiT transition's hidden products block-sharded in L1): same 44-fold fast grade (gdsh, 2026-10-20),
# PASS: top pose median 1.006 A (floor 2.254 A), CA-lDDT -0.0004 [-0.0010, +0.0002], docking 24 -> 24; 5-sample folds
# -1.21 s median, 44/44 faster (1000 MHz). Normal FAILS the same grade (CA-lDDT -0.0013 [-0.0023, -0.0005]), so fast only.
# trimul_bres (the trimul einsum with b[c] resident in L1, bmm_res, firing under acc_off since it took its own fp32 dest):
# same 44-fold fast grade (gbres, 2026-10-21), PASS: top pose median 1.537 A (floor 2.328 A), CA-lDDT +0.0004
# [-0.0005, +0.0014], docking 24 -> 24; 5-sample folds -0.44 s median, 39/44 faster (1000 MHz); 512 x 1 -0.23 s (xf8).
# ie_dev (the input embedder's atom encoder on the card): same 44-fold fast grade (gief, 2026-10-21), PASS: top pose
# median 0.944 A (floor 2.434 A), CA-lDDT -0.0004 [-0.0013, +0.0006], docking 24 -> 24; Galaxy chip 512 x 1 (1000 MHz)
# -0.20 s paired median, 5/7 warm pairs (ie). Normal FAILS its grade (gie: DockQ -0.0067 [-0.0148, -0.0008], CA-lDDT
# -0.0010 [-0.0018, -0.0002]), so fast only.
# opm_b8cfg (opm_b8's contraction on opm_contract_config's plan at HiFi2, Protenix-v2's lever): same 44-fold fast grade
# (gob2, 2026-10-22), PASS: top pose median 1.323 A (floor 2.280 A), CA-lDDT +0.0003 [-0.0006, +0.0011], docking 24 -> 24;
# 512-token folds (1000 MHz) -0.13 s paired median on 39 folds past the first-fold compile, up to -1 s on the deeper MSAs
# (9LV4, 9W8A); the 35-row page fixture contracts two K tiles, so it gains nothing there.
# dit_cond_steps (the token DiT conditioning of 4096 // tokens steps as one tall linear): Galaxy chip 512 x 1 (1000 MHz)
# -0.36 s paired median, 10/12 pairs faster, CIFs bit-identical in all 12 pairs (cs3, 2026-10-22), so no grade.
# ws_psilu (the pair SwiGLU's silu on the packer thread, overlapping the matmuls) is in both Wormhole sets: CIFs
# identical in all 8 pairs, Galaxy chip 512 x 1 (1000 MHz) on main 3aeb1e4ac, warm pairs fast -0.15/-0.18/-0.17 s,
# normal +0.03/-0.10/-0.10 s (l6wh, spd-m-boltz2-4, 2026-11-16).
# 44-fold fast grade (g1whf_c512_v2, 11 complexes x 4 seeds): PASS, dockq +0.0011 [-0.0060, +0.0079], lddt_ca +0.0056
# [+0.0036, +0.0080], plddt +0.0041 [+0.0025, +0.0056], iptm -0.0319 [-0.0575, -0.0098], docking 24/44 -> 24/44,
# top-pose median 1.464 A (floor 1.985 A). Isolated dit_fc123g at samples=1 (g1wh_fc123g_f_s1, 44 folds, -0.454 s on
# 512 x 1; declines cleanly at samples=5 on WH because 930-964 KB > 900 KB): PASS, dockq -0.0054 [-0.0124, +0.0000],
# lddt_ca -0.0004 [-0.0010, +0.0001], plddt -0.0004 [-0.0012, +0.0003], iptm +0.0130 [-0.0009, +0.0290], docking 24/44
# -> 24/44, top-pose median 0.634 A (floor 2.164 A).
WH_LEVERS_FAST = LEVERS_FAST | {"triatt_ln", "apb_ln", "trimul_sig6", "triatt_k1",
                                "atom_l1", "triatt_ln_b8", "triatt_ln_b8g", "dit_shard", "trimul_bres", "ie_dev", "opm_b8cfg",
                                "ws_psilu", "atom_kvw", "trimul_x8", "pair_x8t", "adaln_at", "pwa_heads",
                                "dit_shoist", "dit_qbox", "dit_q128", "dit_qsplit", "dit_sdpa_rd", "dit_mask_chain",
                                "dit_mask_mcast", "dit_sig_cons", "dit_sig_bf16", "dit_bias8", "dit_tl1",
                                "dit_cond_l1", "dit_act_l1", "dit_cond_sh8", "dit_qkvf", "dit_qkvf_h2",
                                "trimul_t1b8", "trimul_t1g8", "dit_w8", "triatt_sdpa_tail", "triatt_sdpa_f32s",
                                "triatt_tail_t_pipe", "triatt_tail_bias", "triatt_head_groups",
                                "trimul_skip_ones_mask", "trimul_t1_psig", "trimul_t2_psig", "trimul_t1_hrr",
                                "trimul_t1_il4", "trimul_t1_il4g", "trimul_t1_wstream", "trimul_t2_wmc",
                                "atom_mod", "atom_trans_gres", "trimul_t1_fgate", "trimul_t1_fgmask",
                                "trimul_ln_fused", "dit_fc123g",
                                "atom_dit_fuse", "opm_fused", "dit_gres", "dit_gres_m2", "dit_gres_n3",
                                "dit_act_l1_tok", "dit_cond_l1_b1", "dit_fc12g_b2a_96", "pair_trans_pb",
                                "triatt_tail_wh_noc", "pair_ln", "pair_ln_hm", "apb_qkvf_bf16",
                                "dit_gres_64", "dit_qkvg_64", "dit_qkvg_sig", "dit_fc12g_b2a_64",
                                "dit_fc12g_fpu", "dit_mask8", "ws_lut2", "triatt_ln_w8", "dit_chunk"}
# pwa_heads (PairWeightedAveraging's value projection, gate and output projection as two kernels around the stock head
# contraction, tt_bio/pwa_heads.py) is in both Wormhole sets (spd-m-protenix-9, 2026-11-29, tree f9be1f896). Its sums add
# one K tile a dest pass, so they do not carry the Wormhole fp32 dest fault, and inside real folds it sits closer to
# float64 than the path it replaces (rel_rms 0.0024-0.0027 vs 0.0026-0.0029 normal, 0.0040-0.0049 vs 0.0067-0.0086 fast,
# 16 calls each). The head contraction itself stays the stock matmul. Deep-MSA cell (506 tok x 8,192 rows, 1000 MHz,
# 12 paired folds a mode): normal 24.68 -> 22.90 s, fast 23.21 -> 21.29 s. Fast grade, 44 paired folds: PASS, top pose
# median 1.793 A (floor 2.472 A), docking 24 -> 24. Normal grade, 180 paired folds (11 complexes x 12 seeds, plus 24
# more seeds on 9W8A and 9TY2): PASS, ipTM +0.0005 [-0.0091, +0.0131], top pose median 1.761 A, docking 72 -> 72. The
# first 88 of those folds alone fail on ipTM (-0.0194 [-0.0460, -0.0011]), all of it 9W8A, whose ipTM moves 0.12
# between two seeds of the base path; over 36 seeds its delta is -0.005 [-0.056, +0.047].
# atom_kvw + trimul_x8 + pair_x8t + adaln_at on top of that set, graded as a stack (g2wh, spd-m-boltz2-5, 2026-11-20):
# 44-fold fast grade PASS, top pose median 1.155 A (floor 2.365 A), DockQ -0.0004 [-0.0075, +0.0063], CA-lDDT +0.0003
# [-0.0004, +0.0010], docking 24 -> 24. Galaxy chip 512 x 1 (1000 MHz), 3 warm pairs: -0.64 s (-0.64 -0.81 -0.60, n3wh).
# On Blackhole ie_dev reads p300c 512 x 1 fast -0.25 s paired median (5/5 warm pairs, AICLK ~1350; iebh) and passes the
# same 44-fold fast grade (giebh, 2026-10-21): top pose median 1.106 A (floor 2.438 A), CA-lDDT +0.0001 [-0.0006, +0.0007],
# docking 24 -> 24.
# dit_qkvf + dit_qkvf_h4 (the token DiT's attention as one generic SDPA program off the fused q|k|v projection, at
# HiFi4) are on in both Blackhole sets. The stock fused SDPA they replace runs the PV product at HiFi2, which drops low
# mantissa bits of v, and v carries the absolute atom position, so backbone C-N error doubled with each octave of
# distance from the origin. 11-set x seeds 101-104 x 5 on p300c, rms C-N error at |x| 64-128 A: normal 0.134 -> 0.082,
# fast 0.136 -> 0.074. Grades vs main: normal CA-lDDT +0.0067 [+0.0039, +0.0105] (7 cpx), fast +0.0051 [+0.0032,
# +0.0078] (6 cpx), docking unchanged. p300c 512 x 1 normal, AICLK median 1331-1343: 19.49 -> 19.51 s (repeat 19.93 s).
# triatt_ln + triatt_ln_b8 + triatt_ln_b8g (the pair LayerNorm fused into triangle attention's projections, writing
# q, k, v and the gate bfp8, as Wormhole fast runs it): p300c 512 x 1 fast, 4 in-process pairs at AICLK 1325-1350 MHz,
# -0.57 s median, 3/4 pairs (l1bhf). 44-fold fast grade vs the set before dit_qkvf (g3bhf, spd-m-boltz2-4, 2026-11-16):
# PASS, top pose median 1.440 A (floor 2.326 A), DockQ +0.0084 [+0.0013, +0.0174], CA-lDDT -0.0004 [-0.0018, +0.0007],
# docking 24 -> 24.
# atom_kvw + trimul_x8 + pair_x8t + adaln_at (the Wormhole set from spd-m-boltz2-5): p300c 512 x 1 fast, 4 in-process
# pairs at AICLK median 1331-1343 MHz, -0.38 s median (n2bh, 2026-11-20). 44-fold fast grade vs the set before them
# (g2bh): PASS, top pose median 1.042 A (floor 1.584 A), DockQ +0.0052 [-0.0007, +0.0135], CA-lDDT -0.0005
# [-0.0019, +0.0007], docking 24 -> 24.
# Blackhole normal adds the fast set's fusions that change no arithmetic or only regroup an fp32 modulate: triatt_tail,
# adaln_mod, transition_ws, ws_resid. p150a 512 x 1, in-process pairs at AICLK ~1349 MHz: -0.60 s median (l0bh,
# spd-m-boltz2-3, 2026-11-05). 44-fold normal grade on p150a against TT_BIO_LEVERS=none (gsbh): PASS, top pose median
# 1.374 A (A/A seed floor 2.318 A), CA-lDDT +0.0002 [-0.0011, +0.0013], DockQ -0.0050 [-0.0147, +0.0036], pLDDT +0.0008,
# docking 24 -> 24 with no flips. LRMSD moves only on folds neither arm docks (LRMSD 30-120 A); on the 24 docked folds
# its median moves -0.02 A.
# atom_l1 is placement only and folds byte-identical CIFs on Blackhole too: p300c 512 x 1 normal, 4 in-process pairs at
# AICLK 1325-1350 MHz, -1.03 s median, 3/4 pairs -0.9 to -1.4 s (l1bh, spd-m-boltz2-4, 2026-11-16). Fast reads -0.14 s
# (2/4 pairs), inside noise, so fast leaves it off.
# trimul_t2 (triangle multiplication's tail as one fused kernel, as Wormhole normal runs it): p300c 512 x 1 normal, 4
# in-process pairs at AICLK 1325-1350 MHz, -0.30 s median, 4/4 pairs (l1bh). 44-fold normal grade on p300c vs the set
# before dit_qkvf (g3bh, spd-m-boltz2-4, 2026-11-16): PASS, top pose median 1.474 A (floor 2.525 A), DockQ +0.0103
# [+0.0021, +0.0202], CA-lDDT +0.0006 [+0.0001, +0.0012], docking 24 -> 24.
# atom_kvw + trimul_x8 + pair_x8t: p300c 512 x 1 normal, 4 in-process pairs at AICLK median 1331-1343 MHz, -0.24 s
# median (n2bh, 2026-11-20). 44-fold normal grade vs the set before them (g1bh): PASS, top pose median 1.407 A (floor
# 2.366 A), DockQ -0.0028 [-0.0080, +0.0024], CA-lDDT +0.0002 [-0.0006, +0.0012], docking 24 -> 24.
# triatt_k1 + triatt_ln: clean p150a 512 x 1 normal at AICLK 1350 MHz, ~-0.36..-0.67 s (~-3..-5%). 44-fold BH normal
# grade (g1bhn2, spd-m-boltz2-7, 2026-12-10, n2 vs n0): PASS, 0 failed, top pose median 0.973 A (floor 1.772 A),
# DockQ +0.0063 [-0.0004, +0.0135], CA-lDDT -0.0007 [-0.0021, +0.0004], pLDDT -0.0020, ipTM +0.0026, docking 24 -> 24.
# trimul_t1 + ws_l1dest (the triangle multiplication in-projection as one fused kernel, and transition_ws also
# serving the pair transitions whose residual update fits L1) and dit_shoist + adaln_at (the token DiT conditioning
# as three wide linears a step with each block reading its columns in place, and the adaLN modulate reading those
# windows) go into Blackhole normal as ONE stack (bzx, 2026-12-16). Graded as that stack on the 11-complex set,
# 44 paired folds on qb2 p300c (AICLK median 1325): PASS, same-seed top pose median 0.854 A CA / 1.037 A all-atom
# against a 1.479 A A/A seed floor, CA-lDDT +0.0012 [+0.0006, +0.0018], TM +0.0022 [-0.0016, +0.0072], DockQ
# -0.0007 [-0.017, +0.017], docking 24 -> 24, every fold finite. Each half also passed alone (trimul_t1 + ws_l1dest
# 0.787 A, dit_shoist + adaln_at 0.567 A). The 2026-11 trimul_t1 normal grade that failed the 0.60 A bar was taken
# against a different baseline set and is superseded by this one.
# triatt_sdpa_tail (triangle attention's SDPA, gate, out-projection and residual in one program, so o never lands in
# DRAM; it acts at <= 512 tokens and is a no-op above that) is IN since 2026-12-16. Its old TM failure (-0.0069
# [-0.0141, -0.0007]) was taken before trimul_t1, ws_l1dest, dit_shoist, adaln_at, triatt_tail_t_pipe and the bfp8
# trio below were default, and it does not reproduce on that stack: 44 paired folds on the 11 complexes cropped to
# 512 tokens (the only size the lever acts on), TM +0.0003 [-0.0083, +0.0075], DockQ +0.0068 [+0.0020, +0.0124],
# CA-lDDT +0.0001, pLDDT +0.0007, ipTM -0.0090 (interval touches 0), same-seed top pose 1.228 A against a 1.889 A
# seed floor, docking 24/44 both arms, 0 non-finite, AICLK median 1325-1350 on every fold (bzg-sdpa-tail-grade,
# Galaxy chips 16-23). It takes 0.28-0.31 s off the 512-token fold, three timing legs agreeing.
# dit_cond_steps is not in the stack: on top of the DiT pair it costs 0.028 s and the diffusion trace.
# triatt_tail_t_pipe (the ending tail's z^T shuffle on the reader RISC, ring depth 2 at c_z 128) changes no arithmetic:
# torch.equal at the op, byte-identical CIFs. Op at 512: ending tail 1.554 -> 1.344 ms. p300c 512 x 1 normal on
# +trimul_t1,+ws_l1dest, 9 in-process pairs at AICLK 1331-1350 MHz: -0.036 s median, 8/9 pairs (r2a_pipe9, bzx-trunk-roof,
# 2026-12-16).
# triatt_ln_b8 + triatt_ln_b8g + transition_b8 (triangle attention's fused LN projections write q/k/v and the gate
# bfp8, the pair transitions run bfp8): normal grade, 11 complexes x 4 seeds, ipTM -0.0341 (CI touches 0), CA-lDDT
# +0.0000, same-seed pose 1.034 A against a 1.569 A seed floor, docking 24/44 both arms. p300c 512 x 1 at AICLK 1350:
# -0.282 s, 15/15 pairs; -0.297 s on a second die (bzg-precision-graded, 2026-12-16). trimul_t1b8/t1g8 stay out:
# stacked with these they fail ipTM.
# dit_gres + dit_shard + dit_fc123g + atom_mod (the token DiT's gated residual folded into its out-projection matmul,
# its transition's hidden products block-sharded in L1 with SiLU-gate-multiply fused into FC1, the atom transformer's
# adaLN as layer_norm then one addcmul off a per-rollout sigmoid): 180 of 569 device programs a diffusion step at 512
# tokens. Normal grade as one stack on the 11 complexes x 4 seeds: TM +0.0039 [-0.0007, +0.0105], DockQ -0.0001
# [-0.0045, +0.0043], CA-lDDT +0.0011, ipTM -0.0032 (interval covers 0), same-seed top pose 0.669 A against a 1.424 A
# seed floor, docking 24/44 both arms, 0 non-finite, card-independent. Traced cfcb_512 on a Galaxy chip at AICLK
# 1337-1350: -0.113 s a fold, 19 ABBA pairs over three legs, 95 % CI [-0.180, -0.080] (bzg-dit-fuse, 2026-12-16).
# ws_lut2 (Blackhole 5-op SFPLUTFP32 TABLE1 LUT2 SiLU in pair_swiglu_ws, replacing the 19-op degree-6 polynomial;
# Blackhole-only guard): 44-fold normal grade on 11 complexes x 4 seeds (grade2, bzg-kl-swiglu, 2026-12-17), PASS:
# DockQ -0.0017 [-0.0082, +0.0039], CA-lDDT -0.0000 [-0.0014, +0.0010], TM -0.0007 [-0.0028, +0.0014],
# pLDDT +0.0002 [-0.0010, +0.0013], ipTM -0.0020 [-0.0289, +0.0249], same-seed top pose median 1.226 A against a
# 1.639 A A/A seed floor (kill bar 0.60 A), docking 24/44 both arms, 0 non-finite, 20/20 cross-chip CIF SHA-256 match
# (chips 13 vs 14). B=8 cfcb_512 ABBA on Galaxy .33 chip 10 at AICLK median 1343 MHz (min 1250): -0.1679 s/fold
# (6.2356 -> 6.0677 s/fold, 4/4 pairs, combined with bit-exact WS_OPT, permute_back_pk L1 WG=1/RR=1, SKIP_ZERO_ATTN_MASK).
# apb_ln and ws_lofi both FAIL the same normal grade (lrmsd/irmsd and ipTM) and stay off.
# trimul_sig6 + trimul_t2_psig (degree-6 gate sigmoid polynomial in T1/T2 plus T2 packer-thread sigmoid overlap):
# normal grade as one stack on the 11 complexes x 4 seeds (Blackhole .33 chips 22-23, 0 failed folds):
# CA-lDDT +0.0004 [-0.0002, +0.0010], DockQ -0.0055 [-0.0141, +0.0024], TM -0.0034 [-0.0096, +0.0004],
# ipTM -0.0024 [-0.0310, +0.0237], pLDDT -0.0007 [-0.0022, +0.0005] (every 95 % CI covers 0), same-seed top pose
# 1.023 A median against 1.639 A A/A seed floor, docking 24/44 both arms, 2/2 cross-chip card-independent (chips 22 vs 23).
# B=8 cfcb_512 ABBA on Galaxy .33 chip 23 at AICLK median 1300 MHz (min 1212): -0.1126 s/fold paired median
# (5.6864 -> 5.5596 s/fold, 4/4 pairs, combined with bit-exact Blackhole T1/T2 schedules; bzg-kl-trimul, 2026-12-17).
# pair_ln + pair_ln_hm + apb_qkvf_bf16 (Blackhole-only fast pair LayerNorm for pair transitions, fused LayerNorm +
# head-major narrow projection directly to L1/DRAM for AttentionPairBias and PairWeightedAveraging, and bf16
# Pairformer AttentionPairBias fused _sdpa32 with L1 qkv/o/g/bias/s_norm): 44-fold normal grade on 11 complexes x
# 4 seeds (Galaxy .33 chips 20-25, grade1, 2026-12-17), PASS: DockQ +0.0018 [-0.0051, +0.0092], CA-lDDT +0.0004
# [-0.0011, +0.0027], TM -0.0000 [-0.0054, +0.0047], LRMSD +0.0764 [-0.9750, +1.1071], iRMSD +0.2341 [-0.4269, +0.9818],
# pLDDT -0.0010 [-0.0024, +0.0004], ipTM +0.0109 [-0.0170, +0.0395] (every 95 % CI covers 0), same-seed top pose
# median 1.114 A against a 1.703 A A/A seed floor, docking 24/44 both arms, 0 non-finite, 20/20 cross-chip CIF SHA-256
# match (chips 20 vs 21). Each sub-group (pair_ln+pair_ln_hm and apb_qkvf_bf16) also PASSed the same normal grade alone.
# B=8 cfcb_512 ABBA on Galaxy .33 chip 21 at AICLK median 1318 MHz (min 1168, max 1350, 353 samples, loadavg 5.18-9.42):
# -0.1537 s/fold paired median (5.1591 -> 4.9989 s/fold, 4/4 pairs negative, 0 declines; bzg-kl-lnfuse, 2026-12-17).
# ie_dev (Boltz-2 input-embedder atom encoder on device) in Blackhole normal: 44-fold BH normal grade on Galaxy .33
# (chips 5-7, 11 complexes x 4 seeds + l512, grade_stack2.md, 2026-12-17): PASS, 0 failed/non-finite, DockQ -0.0022
# [-0.0143, +0.0077], CA-lDDT +0.0004 [-0.0002, +0.0011], TM -0.0017 [-0.0065, +0.0015], pLDDT -0.0006 [-0.0018, +0.0007],
# ipTM -0.0005 [-0.0429, +0.0373] (every 95 % CI covers 0), same-seed top pose median 1.011 A against 1.639 A seed floor,
# docking 24/44 both arms, l512 CA-lDDT 0.781 vs A/A 0.757, 20/20 cross-chip CIF SHA-256 match (chips 20-21 vs 5,7).
# dit_qsplit + dit_sdpa_rd + dit_sig_cons + dit_sig_bf16 (bit-exact token-DiT levers, bzx-dit-roof, 2026-12-18):
# dit_qsplit picks q=128 on 64 cores at B=1 512 aa (no-op at B=5/8); dit_sdpa_rd sets NO_Q_SUBBLOCK_PUSH=1 and
# READER_BARRIER_T=8 on L1 QKV so Q @ K0^T overlaps the DRAM mask fetch; dit_sig_cons applies the AdaLN hoist
# sigmoid inside ln_split.adaln using the exact bf16 SFPU routine (overlapped with variance all-gather);
# dit_sig_bf16 runs the output-gate hoist sigmoid with deeper CBs (GRAN=8, DEPTH=8). Clean benchlocked traced ABBA
# on cdk2x2_512 (qb2 card 0, n=6, AICLK medians 1325 on / 1334 off, min 1225 MHz): -0.220 s/fold paired median
# (6/6 pairs negative, steady-state 5.211 -> 4.995 s), 12/12 warm folds bit-exact CIF SHA-256 89d30e30138ad90c;
# individually SDPA-ZONE -0.163 s (AICLK 1315/1334) and D3b -0.067 s (AICLK 1325/1334), both bit-exact.
# dit_hifi2 + dit_w8 + dit_qkvf_h2 (token-DiT precision, bzg-dit-stepprec, 2026-12-18): runs the bf16 token-DiT
# linears at HiFi2, caches their weights as bfloat8_b, and runs the 4,800 token-DiT _sdpa32_fused calls at HiFi2
# (overriding dit_qkvf_h4), while keeping the attention mask in bf16 (dit_mask8 stays --fast-only: adding dit_mask8
# caused the earlier grade_bisect pose failure). Graded on the normal bar against the PR #79 ship stack on Galaxy
# .33 (88 paired folds per set, 11 complexes x 8 seeds, 0 failed/non-finite): 11-set PASS (DockQ -0.0073 [-0.0210,
# +0.0029], CA-lDDT -0.0036 [-0.0081, +0.0023], TM -0.0031 [-0.0070, +0.0015], pLDDT -0.0024, worst complex -0.005,
# ipTM +0.0425 [+0.0219, +0.0659], same-seed pose median 1.316 A vs 1.485 A seed floor, docking 48/88 both arms);
# cropped-512 PASS (DockQ -0.0146 [-0.0314, +0.0008], CA-lDDT -0.0049 [-0.0101, +0.0021], TM -0.0064 [-0.0193,
# +0.0056], pLDDT -0.0026, worst complex -0.008, ipTM +0.0688 [+0.0306, +0.1232], pose 1.883 A vs 2.016 A floor,
# docking 48/88 both arms). Multi-size smoke 256..1536 PASS (0 OOM, 0 non-finite). Locked 130 W ABBA on Galaxy .33
# (cfcb_512, AICLK sampled during folds, 0 clock artifacts, stable digests): B=8 13 pairs chips 18-23,25 -0.1943
# s/fold median (3.7649 @ 1234 -> 3.5617 @ 1231 MHz, range -0.2410..-0.1755); width-16 8 pairs chips 0,1,2,29
# -0.2166 s/fold median (3.7337 -> 3.5105 @ 1222 MHz, range -0.2437..-0.1797).
BH_LEVERS_NORMAL = LEVERS_NORMAL | {"triatt_tail", "adaln_mod", "transition_ws", "ws_resid", "atom_l1", "dit_qkvf",
                                   "dit_qkvf_h4", "trimul_t2", "trimul_t2_psig", "trimul_sig6", "atom_kvw",
                                   "trimul_x8", "pair_x8t", "triatt_k1", "triatt_ln", "trimul_t1", "trimul_t1_psig",
                                   "trimul_t1_hrr",
                                   "ws_l1dest", "ws_psilu", "ws_lut2", "dit_shoist", "adaln_at", "triatt_tail_t_pipe",
                                   "triatt_ln_b8", "triatt_ln_b8g", "transition_b8", "triatt_sdpa_tail", "dit_gres",
                                   "dit_gres_n3", "dit_qbox", "dit_shard", "dit_fc123g", "atom_mod", "dit_tl1",
                                   "dit_cond_l1", "dit_act_l1", "pair_ln", "pair_ln_hm", "apb_qkvf_bf16", "ie_dev",
                                   "dit_ew_f32", "dit_cond_sh8", "atom_trans_gres", "dit_bias8", "pair_trans_pb",
                                   "diff_lanes", "dit_qsplit", "dit_sdpa_rd", "dit_sig_cons", "dit_sig_bf16",
                                   "dit_hifi2", "dit_w8", "dit_qkvf_h2", "triatt_lofi_sn", "dit_gres_m2", "dit_gres_96", "dit_fc12g_b2a_96",
                                   "dit_act_l1_tok", "dit_cond_l1_b1", "opm_fused", "atom_dit_fuse", "dit_fc12g_fpu", "dit_qkvg_104",
                                   "trimul_t1_fgate", "trimul_t1_fgmask", "trimul_ln_fused", "trimul_skip_ones_mask",
                                   "opm_prologue", "opm_fused_chunked", "triatt_ln_w8", "trimul_t2_w8",
                                   "trimul_t2_wmc", "trimul_t2fold"}
# opm_prologue + opm_fused_chunked + triatt_ln_w8 + trimul_t2_w8 + trimul_t2_wmc + trimul_t2fold (spd-m-boltz2-9, graded
# 2026-12-30 as one stack): 44-fold BH normal grade (11 complexes x seeds 101-104, 5 samples, qb1/qb2) PASS, 0 failed:
# CA-lDDT +0.0017 [+0.0008, +0.0026], DockQ -0.0027 [-0.0110, +0.0068], TM +0.0028 [-0.0038, +0.0113], lrmsd +0.726
# [-0.076, +1.557], pLDDT +0.0005, docking 24/44 both arms, same-seed pose median 1.468 A vs 2.046 A A/A floor.
# ABBA (b2bh, p300c, AICLK 1350, 5 quads all same sign): -0.101 +- 0.022 s/fold (~-2.3%). Fast measured -0.8% (ns), so
# the four fast-flat members are in _B2_BH_FAST_DROP and fast is unchanged.
# trimul_t1_fgate, trimul_t1_fgmask, trimul_ln_fused (S9 bisect fallback fgate_poly6_lnf, graded 2026-12-20):
# runs Blackhole bh_fg path on pkey=(4,8,4) (il=16, nb=4; l1_out="a" at (1,512) and dram_il at all other S) with
# poly6 sigmoid and fused norm_in on T1/T2. Not bit-exact. trimul_t1_lut2z stays off (S9 FAILED set512 on tm
# -0.0092 [-0.0209, -0.0005] and iptm -0.0162 [-0.0326, -0.0039]). Graded on BOTH panels (qb2 c0, 0 failed):
#   - set512 (11 cropped 512-token complexes x seeds 101-104 + l512, 5 samples) PASS: DockQ +0.0003 [-0.0059, +0.0067],
#     CA-lDDT -0.0003 [-0.0014, +0.0006], TM -0.0021 [-0.0092, +0.0055], lrmsd -0.3990, irmsd -0.4262, pLDDT -0.0006,
#     ipTM +0.0001, docking 24/44 both arms, reproducible subset 0.333 A med / 1.977 A max (bar 0.6 A).
#   - 11-set uncropped (covers dram_il > 512, AICLK med 1337 MHz, min 1318) PASS: TM +0.0020 [+0.0000, +0.0038],
#     CA-lDDT +0.0002 [-0.0006, +0.0013], DockQ -0.0014 [-0.0100, +0.0065], lrmsd -0.8975, irmsd -0.4811, pLDDT -0.0007,
#     ipTM +0.0155, docking 24/44 both arms, reproducible subset 9LV4 0.368 A med / 0.697 A max.
# Confirmatory ABBA on top of origin/main f2c68fa0d (cdk2x2_512 normal, traced, qb2 c0, 4 quads / 8 pairs):
# balanced -0.0975 +- 0.0220 s/fold (4/4 quads, 8/8 pairs neg; clk_A/B=1265/1271.5 MHz, load 4.78), CA 0.1602 A.
# dit_qkvg_104 (bisected from S10 and graded alone, 2026-12-20): fuses token-DiT qkv + gate_proj on
# 8x13=104 cores (11x10) / 8x16=128 cores (13x10) with continuous fp32 accumulation (kb_acc=24) and bias
# fused inside fp32 DST via cb_ones @ cb_bias_b8 (24 fewer programs/step). Not bit-exact.
# S10 (dit_qkvg_104,dit_cond_b8_lofi) FAILED set512 on tm (-0.0082 [-0.0176, -0.0004]). Bisected alone on
# set512 (11 cropped 512-token complexes x seeds 101-104 + l512, 5 samples, --max-parallel-samples 1, qb2 c1,
# 0 failed/non-finite) PASS: same-seed pose 0.738 A median (vs 2.132 A A/A floor, 0/11 over own A/A), most
# reproducible subset 0.203 A median, DockQ +0.0053 [+0.0016, +0.0100], lrmsd -0.7205 [-1.2815, -0.2529],
# CA-lDDT +0.0002 [-0.0001, +0.0006], TM -0.0046 [-0.0112, +0.0014], pLDDT -0.0006, docking 24/44 both arms.
# Ragged 507 smoke clean (0.1051 A prior, deterministic CIF 6ccd454e8eeb5db5). dit_cond_b8_lofi stays off.
# dit_fc12g_fpu (graded alone as S8, 2026-12-20): runs fc12g_b2a_8x12 with FC12G_MUL_FPU=1 instead of
# FC12G_EXACT_PARTIALS=1 (dit_mcast.py:303; overrides dit_fc12g_f32). Acts only on 481..512 tokens. Not bit-exact.
# 44-fold BH normal grade on set512 (11 cropped 512-token complexes x seeds 101-104 + l512, 5 samples,
# --max-parallel-samples 1, qb2 card 1, AICLK median 1318 MHz both arms) PASS, 0 failed/non-finite: same-seed
# pose 0.509 A median (under 0.60 A bar and 2.144 A A/A floor), 0/11 complexes over own A/A, most reproducible
# subset 0.254 A median, CA-lDDT -0.0007 [-0.0021, +0.0004], DockQ +0.0000 [-0.0105, +0.0074], TM +0.0051,
# pLDDT +0.0005 [+0.0001, +0.0010], docking 24/44 both arms. Uncropped 11-set is INVALID (0.000 A, >512 tokens).
# Traced ABBA on cdk2x2_512 (bzx-dit-next): -0.103..-0.109 s/fold (8/8 quads negative across two runs,
# AICLK 1296.5-1309 MHz), grade warm folds -0.265 s/fold median.
# opm_fused + atom_dit_fuse (graded as one stack, 2026-12-19): the MSA OuterProductMean accumulates its [S, N, N]
# outer products in L1 instead of materialising [N, N, 1024] in DRAM (S <= 288; deeper MSAs keep the old path),
# and the atom DiT layer runs as 3 programs instead of 19 (AdaLN + QKV, attention, gated residual). Not bit-exact.
# 44-fold BH normal grade (11 complexes x seeds 101-104 + l512, 5 samples, qb1 p150a, AICLK 1350 MHz) PASS, 0
# failed/non-finite: CA-lDDT -0.0006 [-0.0016, +0.0003], DockQ +0.0065 [-0.0000, +0.0133], pLDDT +0.0008, ipTM
# -0.0140 [-0.0332, +0.0026], docking 24/44 both arms, pose 0.375 A median on the complexes that reproduce
# themselves under re-seed. Traced ABBA on cdk2x2_512, qb1 card 0, AICLK 1343-1350 MHz sampled during the folds,
# 79 quads: -0.177 +- 0.045 s/fold (4.788 -> 4.627 s), pooled A/A -0.010 +- 0.021 (state/bzx/ATOMFUSE.md).
# atom_sdpa_frame (bit-exact, -0.016 +- 0.049 s/fold) stays off: under the 0.03 s bar.
# dit_gres_m2 + dit_act_l1_tok + dit_cond_l1_b1 (bit-exact, 2026-12-18): single-fold token DiT keeps its four [512, 768]
# layer activations and its three conditioning streams in L1 between programs (8x8 mm_gres, LN_FAST AdaLN, 1D-mcast
# G=8 conditioning chunks). qb2 card 1, cdk2x2 512, traced, 8 interleaved pairs: -0.136 s/fold median (off 4.724 s
# @ 1294 MHz -> on 4.552 s @ 1328 MHz, 7/8 pairs faster), one CIF digest across all 16 folds; 256/768/1024 smokes
# bit-exact (state/bzx/DITFUSE.md).
# dit_gres_96 + dit_fc12g_b2a_96 (bit-exact, 2026-12-19): token-DiT o_proj on a 96-core multicast grid and the
# fc12g -> b_to_a transition fused L1-resident on the same 96 cores (tt_bio/dit_mcast.py), both summing K-blocks in
# mm_gres order so the CIF does not move. Act only when the token axis pads to 512. qb2 card 2, cdk2x2 512, traced,
# 8 ABBA pairs: -0.133 s/fold balanced (SE 0.016, AICLK medians 1256-1343 MHz), one CIF digest across all 18 folds
# (state/bzx/DITGRID.md).
# triatt_lofi is fast-only (2026-12-17): it is the whole of the drift that the 88-fold cropped-512 normal grade saw
# between PR #53 and PR #74. Bisected by PR on 88 paired folds per arm (state/bzg/MAINGRADE.md): #65 TM -0.0032
# [-0.0080, +0.0015] passes, #70 (the PR that put triatt_lofi in Blackhole normal) TM -0.0076 [-0.0148, -0.0013]
# excludes 0 and #71-#74 are bit-identical to #70; re-folding #74 with the lever off returns TM to -0.0032
# [-0.0080, +0.0015] and the set PASSes (grade_512set_nolofi_m74.md). Its own 44-fold grade passed, so the earlier
# PASS was a sample-size artifact. It stays in --fast, where the 44-fold fast grade passed it on its own merit.
# diff_lanes (bit-exact, 2026-12-17): >= 16 folds in one predict_many call roll out as two lockstep half-batch
# diffusion lanes, so one lane's 200 host samplers run while the other lane replays. 18/18 ABBA pairs on Galaxy
# chips 0, 2, 27 at AICLK median 1256-1287 MHz: -0.064 s/fold, every one of the 16 per-sample digests equal to the
# same folds run as one batch (state/bzg/DIFFPIPE.md). Below 16 folds it does not engage, see forward_many.
# dit_bias8 (the token DiT bias in bfp8, staged only at 16-aligned lengths) in Blackhole normal: 44-fold full-size normal
# grade PASS, DockQ -0.0022 [-0.0066, 0], same-seed pose median 0.000 A vs 1.686 A floor; 512-crop grade PASS, DockQ
# -0.0038 [-0.0128, +0.0041], pose 2.437 A vs 7.297 A floor. B=8 cfcb_512 Galaxy chips 6, 7, 16 ABBA pairs at AICLK
# 1206-1237 MHz: diffusion stage -0.024 s/fold, 13/16 pairs faster, one digest per arm on both chips (state/bzg/KLSDPADIFF.md).
# dit_sparse_a2t is out of the Blackhole normal set: it collapses 3 of 11 cropped 512-token inputs (9LV4_512,
# 9TY2_512, 9W3L_512 pLDDT 0.90 -> 0.41 on every seed and chip, state/bzg/MAINGRADE.md) and is a wrong transform.
# atom_l1 + dit_chunk + dit_fc123g + dit_hifi2 + dit_mask8 + dit_shard + small_mm (f_h2 stack, with _dit_fc123g_kb
# L1-budget K-block sizing so 5-sample BH diffusion fits at bw=2 <= 900 KB): clean p150a 512 x 1 fast, 4 in-process
# pairs at AICLK 1350 MHz, -0.716 s (-6.9%) median (bh_p150a_ab/f_h2, spd-m-boltz2-7, 2026-12-09). 43/44-fold fast
# grade on qb2 (g1bhf3, 2026-12-10): PASS, 0 failed/non-finite, top pose median 1.684 A (floor 1.716 A), CA-lDDT
# -0.0028 [-0.0075, +0.0039], pLDDT -0.0020 [-0.0033, -0.0007], ipTM +0.0466 [+0.0255, +0.0695], docking 23 -> 23.
# Blackhole --fast is composed additively over BH_LEVERS_NORMAL so it never falls behind normal when new fusions land
# (before this change BH_LEVERS_FAST was built from LEVERS_FAST and missed 16 normal wins, and auto_l1 bmm_res passed
# _trimul_einsum_ckc instead of _trimul_bres_ckc so acc_off declined 1104/1120 contractions per fold). acc_off stays in
# fast paired with trimul_bres_bh: on the 44-fold BH fast grade (run4, 5 samples) dropping acc_off passed accuracy
# (CA-lDDT +0.0016, pose 1.200 A vs 1.854 A floor) but cost +0.84 s/fold median (0.970x). Full 44-fold BH fast grade
# of this composed set vs normal (run5/fnew vs run5/m0, qb2 p300c, AICLK 1325-1350): PASS, 0 failed/non-finite,
# CA-lDDT -0.0049 [-0.0112, +0.0027], DockQ -0.0027 [-0.0122, +0.0059], TM -0.0030 [-0.0079, +0.0026], pLDDT -0.0011
# (worst complex -0.005 vs 0.05 bar), ipTM +0.0741, docking 24 -> 24, pose 1.767 A CA / 1.913 A AA (floor 1.288 A).
# triatt_lofi + dit_w8 + dit_qkvf_h2 (graded precision set, 2026-12-17): triangle attention's fused SDPA at LoFi,
# token-DiT matmul weights cached as bfloat8_b (~83 GB/fold of DRAM reads saved over 200 diffusion steps), and the
# 4,800 token-DiT SDPA calls at HiFi2 instead of the HiFi4 dit_qkvf_h4 pins them to. 44-fold BH fast grade against
# 659e18c1f normal (11 complexes x seeds 101-104, 5 samples, qb2 p300c, run7/f_prec): PASS, 0 failed/non-finite,
# CA-lDDT -0.0053 [-0.0107, +0.0015] against the 0.03 bar, pLDDT -0.0024 (worst complex -0.009 vs the 0.05 bar),
# DockQ -0.0121, ipTM +0.0495, docking 24/44 both arms, same-seed pose 1.632 A against a 1.564 A A/A seed floor.
# Benchlocked 6-pair interleaved ABBA on cdk2x2_512, AICLK min median 1312-1325 MHz: -0.443 s/fold on top of the
# rest of fast and -0.697 s/fold against normal (roughly double what fast bought before), moving the page cell
# 0.375 A CA. The same three FAILED the stricter normal bar as one block (run7/n_prec: DockQ -0.0077
# [-0.0176, -0.0001] excludes 0, pose median 1.587 A vs a 1.564 A floor), so the split grade (run9) priced the two
# halves separately against the same base and only the token-DiT half entered normal; see the normal grade below.
# dit_mask8 stays fast-only: adding the bfp8 attention mask on top of dit_hifi2 + dit_w8 pushed the earlier 44-fold
# grade_bisect pose median above the seed floor (1.698 A vs 1.543 A), whereas dit_hifi2 + dit_w8 + dit_qkvf_h2
# without dit_mask8 passed 88-fold normal grades on both the 11-complex and cropped-512 sets (see BH_LEVERS_NORMAL).
# BXF 3.0x Blackhole --fast stack (cfcb_512 w=16, 160 W, 1337 MHz: 2.3630 min / 2.3645 med s/f = 3.033x vs A100 c55):
# promotes W61 winner (T1_ZPIPE=0, T1_FG_IL=0 auto, t2_pk_all + t2_pk_in2, PF_TRACE + NOCLONE, pair_trans_pb OUT_Z8,
# triatt_ln BIAS_B8/TR_B8, ConfidenceHeadsDevice LOFI/W8/PACK_D2H/SM_INPLACE/ZSYM_INPLACE) with dit_qkvg_104 dropped.
_B2_BH_FAST_EXTRA = frozenset({
    "acc_off", "trimul_bres_bh", "opm_b8", "trimul_gin", "triatt_lofi",
    "dit_chunk", "dit_mask8", "small_mm",
    "trimul_t1_lofi", "trimul_bres_lofi", "pair_trans_pb_lofi", "trimul_t1_gwrp4",
    "triatt_tail_wmc", "trimul_t1_il4", "ws_ln_resid", "dit_qkvg_sig", "dit_10x12",
    "single_track_fuse", "trimul_t2_lofi", "pwa_heads",
    "trimul_t1_lut2z", "trimul_sig_lut2",
    "triatt_bias_prescale", "dit_mask_chain", "dit_mask_mcast",
    "pair_bfp8z", "of3_pair_bfp8z", "t2_z8_fpu", "t2_pk_all", "t2_pk_in2",
    "dit_adaln_lofi",
})
_B2_BH_FAST_DROP = frozenset({"dit_qkvg_104", "opm_prologue", "opm_fused_chunked", "trimul_t2_wmc", "trimul_t2fold"})
BH_LEVERS_FAST = (BH_LEVERS_NORMAL - _B2_BH_FAST_DROP) | _B2_BH_FAST_EXTRA

_B2_T1_NB_8 = {(4, 8, 4): 8}
_B2_BH_FAST_KNOBS = (
    ("tenstorrent", "ConfidenceHeadsDevice__PACK_D2H", True),
    ("tenstorrent", "ConfidenceHeadsDevice__LOFI", True),
    ("tenstorrent", "ConfidenceHeadsDevice__W8", True),
    ("tenstorrent", "ConfidenceHeadsDevice__SM_INPLACE", True),
    ("tenstorrent", "ConfidenceHeadsDevice__ZSYM_INPLACE", True),
    ("tenstorrent", "TrunkModule__PF_TRACE", True),
    ("tenstorrent", "TrunkModule__PF_TRACE_FAST", True),
    ("tenstorrent", "TrunkModule__PF_TRACE_NOCLONE", True),
    ("tenstorrent", "TrunkModule__Z_ADD_INPLACE", True),
    ("trimul_tail", "T1_GATH_WR", 1),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "GIN_MOVE_NB", 8),
    ("trimul_tail", "T1_FG_G8", True),
    ("trimul_tail", "T1_FG_B8", True),
    ("trimul_tail", "T1_FG_AB", True),
    ("trimul_tail", "T1_FG_G_L1", True),
    ("trimul_tail", "T1_LUT2Z_PHALF", 1),
    ("trimul_tail", "T1_XN8", True),
    ("trimul_tail", "T1_LN_BLK", 4),
    ("trimul_tail", "T1_LN_FAST", True),
    ("trimul_tail", "T1_H_OUTER", True),
    ("trimul_tail", "T1_RR", True),
    ("trimul_tail", "T1_Q_ORDER", 1),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T2_STAGE_DBL", True),
    ("trimul_tail", "T2_WOVERLAP", True),
    ("trimul_tail", "T2_RD_GZ", 1),
    ("trimul_tail", "T2_PSIG_FIRST", True),
    ("trimul_tail", "T2_LN_BLK", 4),
    ("trimul_tail", "T2_LN_FAST", True),
    ("trimul_tail", "T2_LN_NO_GB", 1),
    ("trimul_tail", "T2_SBW", 4),
    ("trimul_tail", "T2_ROT_CM", True),
    ("trimul_tail", "T2_RETILE_BATCH", 1),
    ("trimul_tail", "T2_DROP_VAR", 1),
    ("trimul_tail", "T2_MR_ALIAS", 1),
    ("trimul_tail", "T2_XC_P_ALIAS", 1),
    ("trimul_tail", "T2_RT_ALIAS", 1),
    ("trimul_tail", "T2_PK_PREFETCH", 1),
    ("atom_dit_fuse", "W8", True),
    ("atom_dit_fuse", "LIN_LOFI", False),
    ("pair_trans_pb", "B_MODE", 1),
    ("pair_trans_pb", "FC3_SEP", 0),
    ("pair_trans_pb", "R_PACE", 2),
    ("pair_trans_pb", "LN_FIDELITY", "LoFi"),
    ("pair_trans_pb", "PB_FID", "LoFi"),
    ("pair_trans_pb", "LN_RFID", "LoFi"),
    ("pair_trans_pb", "MEAN_FID", "LoFi"),
    ("pair_trans_pb", "GATE_FID", "LoFi"),
    ("pair_trans_pb", "HM_B8", True),
    ("pair_trans_pb", "HM_Z8", True),
    ("pair_trans_pb", "OUT_Z8", True),
    ("pair_trans_pb", "W8", True),
    ("pair_trans_pb", "ACT8", 3),
    ("pair_trans_pb", "INTER_BF16", 1),
    ("pair_trans_pb", "ALL_BF16", 0),
    ("triatt_ln", "BIAS_B8", True),
    ("triatt_ln", "TR_B8", True),
    ("triatt_ln", "L1_OUTS", "qkvb"),
    ("triatt_ln", "MIN_FREE_L1", 400_000),
    ("triatt_sdpa_tail", "K_BUF_OVERRIDE", 2),
    ("triatt_sdpa_tail", "Q_LOOP_GROUPS", True),
    ("triatt_sdpa_tail", "Q_CHUNK_OVERRIDE", 128),
    ("triatt_sdpa_tail", "Q_LOOP_ORDER", 0),
    ("triatt_sdpa_tail", "ZT_NCRISC_TILES", 1),
    ("triatt_sdpa_tail", "READ_PACE", 4),
    ("triatt_sdpa_tail", "FAST_RECIP", 1),
    ("trimul_tail", "T2_XPACE", 4),
    ("bmm_res", "RES_A_KW", {"tail_split": 4, "tail_n_split": 4, "a_pace": 8}),
    ("bmm_res", "TA_B8", True),
    ("bmm_res", "W_TRID", True),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
    ("bmm_res", "WHOLE_CH", True),
    ("pair_ln", "HM_SPLIT", 4),
    ("pair_ln", "R_PACE", 0),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("dit_mcast", "SIG_POLY", True),
    ("dit_mcast", "SILU_POLY", True),
    ("tenstorrent", "AttentionPairBias__QKV_LOFI", True),
    ("tenstorrent", "AttentionPairBias__G_LOFI", True),
    ("tenstorrent", "DIT_LOFI_CLASSES", frozenset({
        "AdaLN", "DiffusionTransformerLayer",
    })),
)

# Wormhole --fast knobs validated in wD2_d4b3435d25 and wE_d4b3435d25 (l512.yaml, 18.6738 -> 17.8371 s, -0.8367 s).
# Strictly no LoFi knobs, no BH-only T1_FG_*/PACK_D2H knobs, no pair_trans_pb.OUT_Z8, and no WH PF/MSA traces.
_B2_WH_FAST_KNOBS = (
    ("dit_mcast", "SIG_POLY", True),
    ("dit_mcast", "SILU_POLY", True),
    ("pair_swiglu_ws", "WS_LN_BLK", 4),
    ("pair_swiglu_ws", "WS_LN_FAST", True),
    ("trimul_tail", "T1_GATH_WR", 1),
    ("trimul_tail", "T1_WPAIR_OP", 1),
    ("trimul_tail", "T1_GOUT_FL", 3),
    ("trimul_tail", "GIN_MOVE_NB", 8),
    ("trimul_tail", "T1_LUT2Z_PHALF", 1),
    ("trimul_tail", "T1_XN8", True),
    ("trimul_tail", "T1_LN_BLK", 4),
    ("trimul_tail", "T1_LN_FAST", True),
    ("trimul_tail", "T1_H_OUTER", True),
    ("trimul_tail", "T1_RR", True),
    ("trimul_tail", "T1_Q_ORDER", 1),
    ("trimul_tail", "T1_PSIG_NOSTALL", True),
    ("trimul_tail", "T1_ZPRE", 3),
    ("trimul_tail", "T1_LN_FUSED", 3),
    ("trimul_tail", "T2_LN_FUSED", 3),
    ("trimul_tail", "T1_LN_BATCH", 2),
    ("trimul_tail", "T2_LN_BATCH", True),
    ("trimul_tail", "T2_GPACE", 2),
    ("trimul_tail", "T2PK_ROT", True),
    ("bmm_res", "DRAM_TAIL_SPLIT", 8),
    ("pair_trans_pb", "B_MODE", 1),
    ("pair_trans_pb", "FC3_SEP", 0),
    ("pair_trans_pb", "R_PACE", 2),
    ("pair_trans_pb", "HM_B8", True),
    ("pair_trans_pb", "HM_Z8", True),
    ("pair_trans_pb", "W8", True),
    ("pair_trans_pb", "ACT8", 3),
    ("pair_trans_pb", "INTER_BF16", 1),
    ("pair_trans_pb", "ALL_BF16", 0),
    ("triatt_ln", "BIAS_B8", True),
    ("triatt_ln", "TR_B8", True),
    ("triatt_ln", "HB8_ALLOW_L1", True),
    ("triatt_sdpa_tail", "WO_B8", True),
    ("tenstorrent", "ConfidenceHeadsDevice__W8", True),
    ("tenstorrent", "ConfidenceHeadsDevice__SM_INPLACE", True),
    ("tenstorrent", "ConfidenceHeadsDevice__ZSYM_INPLACE", True),
)


def _apply_knob_table(table):
    import importlib
    saved = []
    for mod_name, attr, value in table:
        obj = importlib.import_module(f"tt_bio.{mod_name}")
        parts = attr.split("__")
        for part in parts[:-1]:
            obj = getattr(obj, part)
        leaf = parts[-1]
        saved.append((obj, leaf, getattr(obj, leaf)))
        setattr(obj, leaf, value)
    return saved


def _under_levers(method):
    """`tenstorrent.under_lever_scope`, looked up at call time so importing Boltz-2 does not import ttnn."""
    import functools

    @functools.wraps(method)
    def run(self, *a, **kw):
        if getattr(self, "_wh_fast_knobs", False) and hasattr(self, "wh_fast_scope"):
            scope = self.wh_fast_scope()
        elif hasattr(self, "bh_fast_scope"):
            scope = self.bh_fast_scope()
        else:
            scope = contextlib.nullcontext()
        with scope:
            return tenstorrent.under_lever_scope(method)(self, *a, **kw)
    return run


def _dram_peak(tag):
    """tenstorrent.dram_peak without importing ttnn when the census is off (CPU/GPU hosts)."""
    if os.environ.get("TT_BIO_DRAM_PEAK"):
        tenstorrent.dram_peak(tag)

# Lazy imports for fallback modules to avoid circular imports
# These are imported inside classes that use them
def _get_pytorch_modules():
    from tt_bio.reference import (
        DiffusionModule,
        PairformerModule,
        PairformerNoSeqModule,
        MSAModule,
    )
    return DiffusionModule, PairformerModule, PairformerNoSeqModule, MSAModule


# ============================================================================
# BASIC UTILITIES (no dependencies on other sections)
# ============================================================================

def exists(v):
    return v is not None


def default(v, d):
    return v if exists(v) else d


def log(t, eps=1e-20):
    return torch.log(t.clamp(min=eps))


# ============================================================================
# INITIALIZATION FUNCTIONS
# ============================================================================

def _prod(nums):
    out = 1
    for n in nums:
        out = out * n
    return out


def _calculate_fan(linear_weight_shape, fan="fan_in"):
    fan_out, fan_in = linear_weight_shape
    if fan == "fan_in":
        f = fan_in
    elif fan == "fan_out":
        f = fan_out
    elif fan == "fan_avg":
        f = (fan_in + fan_out) / 2
    else:
        raise ValueError("Invalid fan option")
    return f


def trunc_normal_init_(weights, scale=1.0, fan="fan_in"):
    shape = weights.shape
    f = _calculate_fan(shape, fan)
    scale = scale / max(1, f)
    a = -2
    b = 2
    std = sqrt(scale) / truncnorm.std(a=a, b=b, loc=0, scale=1)
    size = _prod(shape)
    samples = truncnorm.rvs(a=a, b=b, loc=0, scale=std, size=size)
    samples = np.reshape(samples, shape)
    with torch.no_grad():
        weights.copy_(torch.tensor(samples, device=weights.device))


def lecun_normal_init_(weights):
    trunc_normal_init_(weights, scale=1.0)


def he_normal_init_(weights):
    trunc_normal_init_(weights, scale=2.0)


def glorot_uniform_init_(weights):
    torch.nn.init.xavier_uniform_(weights, gain=1)


def final_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def gating_init_(weights):
    with torch.no_grad():
        weights.fill_(0.0)


def bias_init_zero_(bias):
    with torch.no_grad():
        bias.fill_(0.0)


def bias_init_one_(bias):
    with torch.no_grad():
        bias.fill_(1.0)


def normal_init_(weights):
    torch.nn.init.kaiming_normal_(weights, nonlinearity="linear")


# Namespace for initialization functions (used throughout the codebase)
init = SimpleNamespace(
    lecun_normal_init_=lecun_normal_init_,
    he_normal_init_=he_normal_init_,
    glorot_uniform_init_=glorot_uniform_init_,
    trunc_normal_init_=trunc_normal_init_,
    normal_init_=normal_init_,
    final_init_=final_init_,
    gating_init_=gating_init_,
    bias_init_zero_=bias_init_zero_,
    bias_init_one_=bias_init_one_,
)
initialize = init  # Alias for backward compatibility


# ============================================================================
# RANDOM AUGMENTATION UTILITIES
# ============================================================================

def _copysign(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    signs_differ = (a < 0) != (b < 0)
    return torch.where(signs_differ, -a, a)


def quaternion_to_matrix(quaternions: torch.Tensor) -> torch.Tensor:
    r, i, j, k = torch.unbind(quaternions, -1)
    two_s = 2.0 / (quaternions * quaternions).sum(-1)
    o = torch.stack(
        (
            1 - two_s * (j * j + k * k),
            two_s * (i * j - k * r),
            two_s * (i * k + j * r),
            two_s * (i * j + k * r),
            1 - two_s * (i * i + k * k),
            two_s * (j * k - i * r),
            two_s * (i * k - j * r),
            two_s * (j * k + i * r),
            1 - two_s * (i * i + j * j),
        ),
        -1,
    )
    return o.reshape(quaternions.shape[:-1] + (3, 3))


def random_quaternions(n: int, dtype=None, device=None, generator=None) -> torch.Tensor:
    if isinstance(device, str):
        device = torch.device(device)
    o = torch.randn((n, 4), dtype=dtype, device=device, generator=generator)
    s = (o * o).sum(1)
    o = o / _copysign(torch.sqrt(s), o[:, 0])[:, None]
    return o


def random_rotations(n: int, dtype=None, device=None, generator=None) -> torch.Tensor:
    quaternions = random_quaternions(n, dtype=dtype, device=device, generator=generator)
    return quaternion_to_matrix(quaternions)


def rotate_points(x, R):
    """`torch.bmm(x, R)` for [B, N, 3] points and [B, 3, 3] rotations, as `bmm(R^T, x^T)^T`: the same products summed
    in the same order (bit-identical), but the [B, N, 3] form sends MKL a 3-wide output it handles ~3x slower.
    Measured on .33 at B=8, N=4128, loadavg 33: 0.354 -> 0.167 ms on one thread, 0.180 -> 0.095 ms on two,
    `.contiguous()` included so every later reduction sees the layout it always saw. Two of these run on the
    critical path of every diffusion step; served B=8 cfcb_512, 4 in-process ABBA pairs a chip, AICLK median
    1225-1243 MHz: -0.022 / -0.004 s a fold (chips 6 / 7), digest unchanged (bzg-kl-diff4, 2026-12-17)."""
    if x.ndim != 3 or R.ndim != 3 or x.shape[-1] != 3 or x.is_cuda:
        return torch.bmm(x, R)
    return torch.bmm(R.transpose(1, 2), x.transpose(1, 2)).transpose(1, 2).contiguous()


def compute_random_augmentation(multiplicity, s_trans=1.0, device=None, dtype=torch.float32):
    R = random_rotations(multiplicity, dtype=dtype, device=device)
    random_trans = torch.randn((multiplicity, 1, 3), dtype=dtype, device=device) * s_trans
    return R, random_trans


_B2_FAST_DIFF_HOST = True
try:
    import numba as _numba

    @_numba.njit(cache=True)
    def _diff_prep_noisy(noisy, t_sum, wsum_denom, c_skip, cskip_noisy, true_c):
        """Overlapped with device trace: compute c_skip * noisy and noisy - (t_sum / w_sum) in one L1 pass."""
        N = noisy.shape[0]
        ws = np.float32(wsum_denom)
        cs = np.float32(c_skip)
        tx = np.float32(t_sum[0] / ws)
        ty = np.float32(t_sum[1] / ws)
        tz = np.float32(t_sum[2] / ws)
        for i in range(N):
            x0, x1, x2 = noisy[i, 0], noisy[i, 1], noisy[i, 2]
            cskip_noisy[i, 0] = np.float32(cs * x0)
            cskip_noisy[i, 1] = np.float32(cs * x1)
            cskip_noisy[i, 2] = np.float32(cs * x2)
            true_c[i, 0] = x0 - tx
            true_c[i, 1] = x1 - ty
            true_c[i, 2] = x2 - tz

    @_numba.njit(cache=True)
    def _diff_mul_w(x, w, out):
        N = x.shape[0]
        for i in range(N):
            wi = w[i]
            out[i, 0] = np.float32(x[i, 0] * wi)
            out[i, 1] = np.float32(x[i, 1] * wi)
            out[i, 2] = np.float32(x[i, 2] * wi)

    @_numba.njit(cache=True)
    def _diff_denoised_add(cskip_noisy, r_upd, c_out, denoised):
        N = r_upd.shape[0]
        co = np.float32(c_out)
        for i in range(N):
            denoised[i, 0] = cskip_noisy[i, 0] + np.float32(co * r_upd[i, 0])
            denoised[i, 1] = cskip_noisy[i, 1] + np.float32(co * r_upd[i, 1])
            denoised[i, 2] = cskip_noisy[i, 2] + np.float32(co * r_upd[i, 2])

    @_numba.njit(cache=True)
    def _diff_pred_center_ones(denoised, p_sum, wsum_denom, pred_c, pc_out):
        N = denoised.shape[0]
        ws = np.float32(wsum_denom)
        px = np.float32(p_sum[0] / ws)
        py = np.float32(p_sum[1] / ws)
        pz = np.float32(p_sum[2] / ws)
        pc_out[0], pc_out[1], pc_out[2] = px, py, pz
        for i in range(N):
            pred_c[i, 0] = denoised[i, 0] - px
            pred_c[i, 1] = denoised[i, 1] - py
            pred_c[i, 2] = denoised[i, 2] - pz

    @_numba.njit(cache=True)
    def _diff_pred_center_weighted(denoised, w, p_sum, wsum_denom, w_pred_c, pc_out):
        N = denoised.shape[0]
        ws = np.float32(wsum_denom)
        px = np.float32(p_sum[0] / ws)
        py = np.float32(p_sum[1] / ws)
        pz = np.float32(p_sum[2] / ws)
        pc_out[0], pc_out[1], pc_out[2] = px, py, pz
        for i in range(N):
            wi = w[i]
            w_pred_c[i, 0] = np.float32(wi * np.float32(denoised[i, 0] - px))
            w_pred_c[i, 1] = np.float32(wi * np.float32(denoised[i, 1] - py))
            w_pred_c[i, 2] = np.float32(wi * np.float32(denoised[i, 2] - pz))

    @_numba.njit(cache=True)
    def _diff_rot_euler(true_c, rot, pc, denoised, t_hat, euler_s, nxt):
        """Bit-exact non-FMA rotate_points(true_c, rot^T) + pc + Euler update."""
        N = true_c.shape[0]
        r00, r01, r02 = rot[0, 0], rot[0, 1], rot[0, 2]
        r10, r11, r12 = rot[1, 0], rot[1, 1], rot[1, 2]
        r20, r21, r22 = rot[2, 0], rot[2, 1], rot[2, 2]
        px, py, pz = pc[0], pc[1], pc[2]
        th = np.float32(t_hat)
        es = np.float32(euler_s)
        for i in range(N):
            x, y, z = true_c[i, 0], true_c[i, 1], true_c[i, 2]
            ax = np.float32(np.float32(np.float32(r00 * x) + np.float32(r01 * y)) + np.float32(r02 * z)) + px
            ay = np.float32(np.float32(np.float32(r10 * x) + np.float32(r11 * y)) + np.float32(r12 * z)) + py
            az = np.float32(np.float32(np.float32(r20 * x) + np.float32(r21 * y)) + np.float32(r22 * z)) + pz
            dx = np.float32(ax - denoised[i, 0]) / th
            dy = np.float32(ay - denoised[i, 1]) / th
            dz = np.float32(az - denoised[i, 2]) / th
            nxt[i, 0] = ax + np.float32(es * dx)
            nxt[i, 1] = ay + np.float32(es * dy)
            nxt[i, 2] = az + np.float32(es * dz)

    @_numba.njit(cache=True)
    def _diff_aug_precond(nxt, m_sum, N_f, R, tr, eps, c_in, next_noisy, r_noisy):
        """Bit-exact non-FMA center + rotate_points(R) + tr + eps + c_in scaling."""
        N = nxt.shape[0]
        nf = np.float32(N_f)
        mx = np.float32(m_sum[0] / nf)
        my = np.float32(m_sum[1] / nf)
        mz = np.float32(m_sum[2] / nf)
        r00, r01, r02 = R[0, 0], R[0, 1], R[0, 2]
        r10, r11, r12 = R[1, 0], R[1, 1], R[1, 2]
        r20, r21, r22 = R[2, 0], R[2, 1], R[2, 2]
        tx, ty, tz = tr[0], tr[1], tr[2]
        ci = np.float32(c_in)
        for i in range(N):
            x = nxt[i, 0] - mx
            y = nxt[i, 1] - my
            z = nxt[i, 2] - mz
            rx = np.float32(np.float32(np.float32(np.float32(x * r00) + np.float32(y * r10)) + np.float32(z * r20)) + tx) + eps[i, 0]
            ry = np.float32(np.float32(np.float32(np.float32(x * r01) + np.float32(y * r11)) + np.float32(z * r21)) + ty) + eps[i, 1]
            rz = np.float32(np.float32(np.float32(np.float32(x * r02) + np.float32(y * r12)) + np.float32(z * r22)) + tz) + eps[i, 2]
            next_noisy[i, 0] = rx
            next_noisy[i, 1] = ry
            next_noisy[i, 2] = rz
            r_noisy[i, 0] = np.float32(ci * rx)
            r_noisy[i, 1] = np.float32(ci * ry)
            r_noisy[i, 2] = np.float32(ci * rz)

    _NUMBA_DIFF_OK = True
except Exception:
    _NUMBA_DIFF_OK = False


def randomly_rotate(coords, return_second_coords=False, second_coords=None, generator=None):
    R = random_rotations(len(coords), coords.dtype, coords.device, generator=generator)
    if return_second_coords:
        return torch.einsum("bmd,bds->bms", coords, R), torch.einsum(
            "bmd,bds->bms", second_coords, R
        ) if second_coords is not None else None
    return torch.einsum("bmd,bds->bms", coords, R)


def center_random_augmentation(
    atom_coords,
    atom_mask,
    s_trans=1.0,
    augmentation=True,
    centering=True,
    return_second_coords=False,
    second_coords=None,
    generator=None,
):
    """Algorithm 19.

    ``generator`` draws the rotation and the translation from an explicit RNG instead of the
    global one, so a caller that runs beside other work (featurisation on a prefetch thread
    while a fold draws its diffusion noise) is reproducible from its own seed alone.
    """
    if centering:
        atom_mean = torch.sum(
            atom_coords * atom_mask[:, :, None], dim=1, keepdim=True
        ) / torch.sum(atom_mask[:, :, None], dim=1, keepdim=True)
        atom_coords = atom_coords - atom_mean
        if second_coords is not None:
            second_coords = second_coords - atom_mean

    if augmentation:
        atom_coords, second_coords = randomly_rotate(
            atom_coords, return_second_coords=True, second_coords=second_coords,
            generator=generator,
        )
        random_trans = torch.randn(atom_coords[:, 0:1, :].shape, dtype=atom_coords.dtype,
                                   device=atom_coords.device, generator=generator) * s_trans
        atom_coords = atom_coords + random_trans
        if second_coords is not None:
            second_coords = second_coords + random_trans

    if return_second_coords:
        return atom_coords, second_coords
    return atom_coords


# ============================================================================
# ALIGNMENT UTILITIES
# ============================================================================

def weighted_rigid_align(true_coords, pred_coords, weights, mask, precomputed_w=None):
    out_shape = torch.broadcast_shapes(true_coords.shape, pred_coords.shape)
    *batch_size, num_points, dim = out_shape
    if precomputed_w is not None:
        if len(precomputed_w) == 3:
            weights, w_sum, w_norm = precomputed_w
        else:
            weights, w_sum = precomputed_w
            w_norm = None
    else:
        weights = (mask * weights).unsqueeze(-1)
        w_sum = weights.sum(dim=-2, keepdim=True)
        w_norm = None

    if w_norm is not None:
        true_centroid = (true_coords * w_norm).sum(dim=-2, keepdim=True)
        pred_centroid = (pred_coords * w_norm).sum(dim=-2, keepdim=True)
    else:
        true_centroid = (true_coords * weights).sum(dim=-2, keepdim=True) / w_sum
        pred_centroid = (pred_coords * weights).sum(dim=-2, keepdim=True) / w_sum
    true_coords_centered = true_coords - true_centroid
    pred_coords_centered = pred_coords - pred_centroid

    if precomputed_w is None and torch.any(mask.sum(dim=-1) < (dim + 1)):
        print("Warning: The size of one of the point clouds is <= dim+1.")

    # Fast 3D bmm path for the common [B, N, D] case (bit-exact with einsum, ~2.4x faster on CPU).
    if (len(batch_size) == 1 and true_coords_centered.ndim == 3 and pred_coords_centered.ndim == 3
            and true_coords_centered.shape[0] == pred_coords_centered.shape[0] == weights.shape[0]):
        cov_matrix = torch.bmm((weights * pred_coords_centered).transpose(1, 2), true_coords_centered)
        original_dtype = cov_matrix.dtype
        cov_matrix_32 = cov_matrix.to(dtype=torch.float32)
        U, S, V = torch.linalg.svd(cov_matrix_32, driver="gesvd" if cov_matrix_32.is_cuda else None)
        V = V.mH
        if (S.abs() <= 1e-15).any() and not (num_points < (dim + 1)):
            print("Warning: Excessively low rank of cross-correlation.")
        Vt = V.transpose(1, 2)
        det = torch.det(torch.bmm(U, Vt))
        U_scaled = U.clone()
        U_scaled[:, :, -1] *= det.unsqueeze(-1)
        rot_matrix = torch.bmm(U_scaled, Vt).to(dtype=original_dtype)
        return rotate_points(true_coords_centered, rot_matrix.transpose(1, 2)) + pred_centroid

    cov_matrix = torch.einsum(
        "... n i, ... n j -> ... i j", weights * pred_coords_centered, true_coords_centered
    )

    original_dtype = cov_matrix.dtype
    cov_matrix_32 = cov_matrix.to(dtype=torch.float32)
    U, S, V = torch.linalg.svd(cov_matrix_32, driver="gesvd" if cov_matrix_32.is_cuda else None)
    V = V.mH

    if (S.abs() <= 1e-15).any() and not (num_points < (dim + 1)):
        print("Warning: Excessively low rank of cross-correlation.")

    rot_matrix = torch.einsum("... i j, ... k j -> ... i k", U, V).to(dtype=torch.float32)

    F_mat = torch.eye(dim, dtype=cov_matrix_32.dtype, device=cov_matrix.device)[None].repeat(*batch_size, 1, 1)
    F_mat[..., -1, -1] = torch.det(rot_matrix)
    rot_matrix = torch.einsum("... i j, ... j k, ... l k -> ... i l", U, F_mat, V)
    rot_matrix = rot_matrix.to(dtype=original_dtype)

    aligned_coords = (
        torch.einsum("... n i, ... j i -> ... n j", true_coords_centered, rot_matrix)
        + pred_centroid
    )
    return aligned_coords


# ============================================================================
# ACTIVATION FUNCTIONS
# ============================================================================

class SwiGLU(Module):
    def forward(self, x):
        x, gates = x.chunk(2, dim=-1)
        return F.silu(gates) * x


# ============================================================================
# DROPOUT AND ATTENTION UTILITIES
# ============================================================================

def get_dropout_mask(
    dropout: float,
    z: Tensor,
    training: bool,
    columnwise: bool = False,
) -> Tensor:
    """Get the dropout mask."""
    dropout = dropout * training
    v = z[:, 0:1, :, 0:1] if columnwise else z[:, :, 0:1, 0:1]
    d = torch.rand(v.shape, dtype=torch.float32, device=v.device) >= dropout
    d = d * 1.0 / (1.0 - dropout)
    return d


class AttentionPairBias(nn.Module):
    """Attention pair bias layer."""

    def __init__(
        self,
        c_s: int,
        c_z: Optional[int] = None,
        num_heads: Optional[int] = None,
        inf: float = 1e6,
        compute_pair_bias: bool = True,
    ) -> None:
        super().__init__()
        assert c_s % num_heads == 0
        self.c_s = c_s
        self.num_heads = num_heads
        self.head_dim = c_s // num_heads
        self.inf = inf

        self.proj_q = nn.Linear(c_s, c_s)
        self.proj_k = nn.Linear(c_s, c_s, bias=False)
        self.proj_v = nn.Linear(c_s, c_s, bias=False)
        self.proj_g = nn.Linear(c_s, c_s, bias=False)

        self.compute_pair_bias = compute_pair_bias
        if compute_pair_bias:
            self.proj_z = nn.Sequential(
                nn.LayerNorm(c_z),
                nn.Linear(c_z, num_heads, bias=False),
                Rearrange("b ... h -> b h ..."),
            )
        else:
            self.proj_z = Rearrange("b ... h -> b h ...")

        self.proj_o = nn.Linear(c_s, c_s, bias=False)
        init.final_init_(self.proj_o.weight)

    def forward(
        self,
        s: Tensor,
        z: Tensor,
        mask: Tensor,
        k_in: Tensor,
        multiplicity: int = 1,
    ) -> Tensor:
        B = s.shape[0]
        q = self.proj_q(s).view(B, -1, self.num_heads, self.head_dim)
        k = self.proj_k(k_in).view(B, -1, self.num_heads, self.head_dim)
        v = self.proj_v(k_in).view(B, -1, self.num_heads, self.head_dim)
        bias = self.proj_z(z)
        bias = bias.repeat_interleave(multiplicity, 0)
        g = self.proj_g(s).sigmoid()

        with torch.autocast("cuda", enabled=False):
            attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
            attn = attn / (self.head_dim**0.5) + bias.float()
            attn = attn + (1 - mask[:, None, None].float()) * -self.inf
            attn = attn.softmax(dim=-1)
            o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype)
        o = o.reshape(B, -1, self.c_s)
        o = self.proj_o(g * o)
        return o


# ============================================================================
# TENSOR TREE MAP AND CHUNK UTILITIES
# ============================================================================

def add(m1, m2, inplace):
    if not inplace:
        m1 = m1 + m2
    else:
        m1 += m2
    return m1


def permute_final_dims(tensor: torch.Tensor, inds: List[int]):
    zero_index = -1 * len(inds)
    first_inds = list(range(len(tensor.shape[:zero_index])))
    return tensor.permute(first_inds + [zero_index + i for i in inds])


def dict_map(fn, dic, leaf_type):
    new_dict = {}
    for k, v in dic.items():
        if type(v) is dict:
            new_dict[k] = dict_map(fn, v, leaf_type)
        else:
            new_dict[k] = tree_map(fn, v, leaf_type)
    return new_dict


def tree_map(fn, tree, leaf_type):
    if isinstance(tree, dict):
        return dict_map(fn, tree, leaf_type)
    elif isinstance(tree, list):
        return [tree_map(fn, x, leaf_type) for x in tree]
    elif isinstance(tree, tuple):
        return tuple([tree_map(fn, x, leaf_type) for x in tree])
    elif isinstance(tree, leaf_type):
        return fn(tree)
    else:
        raise ValueError(f"Tree of type {type(tree)} not supported")


tensor_tree_map = partial(tree_map, leaf_type=torch.Tensor)


def flatten_final_dims(t: torch.Tensor, no_dims: int):
    return t.reshape(t.shape[:-no_dims] + (-1,))


def _fetch_dims(tree):
    shapes = []
    tree_type = type(tree)
    if tree_type is dict:
        for v in tree.values():
            shapes.extend(_fetch_dims(v))
    elif tree_type is list or tree_type is tuple:
        for t in tree:
            shapes.extend(_fetch_dims(t))
    elif tree_type is torch.Tensor:
        shapes.append(tree.shape)
    else:
        raise ValueError("Not supported")
    return shapes


@torch.jit.ignore
def _flat_idx_to_idx(flat_idx: int, dims: Tuple[int]) -> Tuple[int]:
    idx = []
    for d in reversed(dims):
        idx.append(flat_idx % d)
        flat_idx = flat_idx // d
    return tuple(reversed(idx))


@torch.jit.ignore
def _get_minimal_slice_set(
    start: Sequence[int],
    end: Sequence[int],
    dims: int,
    start_edges: Optional[Sequence[bool]] = None,
    end_edges: Optional[Sequence[bool]] = None,
) -> Sequence[Tuple[int]]:
    def reduce_edge_list(l):
        tally = 1
        for i in range(len(l)):
            reversed_idx = -1 * (i + 1)
            l[reversed_idx] *= tally
            tally = l[reversed_idx]

    if start_edges is None:
        start_edges = [s == 0 for s in start]
        reduce_edge_list(start_edges)
    if end_edges is None:
        end_edges = [e == (d - 1) for e, d in zip(end, dims)]
        reduce_edge_list(end_edges)

    if len(start) == 0:
        return [tuple()]
    elif len(start) == 1:
        return [(slice(start[0], end[0] + 1),)]

    slices = []
    path = []
    for s, e in zip(start, end):
        if s == e:
            path.append(slice(s, s + 1))
        else:
            break
    path = tuple(path)
    divergence_idx = len(path)

    if divergence_idx == len(dims):
        return [tuple(path)]

    def upper():
        sdi = start[divergence_idx]
        return [
            path + (slice(sdi, sdi + 1),) + s
            for s in _get_minimal_slice_set(
                start[divergence_idx + 1 :],
                [d - 1 for d in dims[divergence_idx + 1 :]],
                dims[divergence_idx + 1 :],
                start_edges=start_edges[divergence_idx + 1 :],
                end_edges=[1 for _ in end_edges[divergence_idx + 1 :]],
            )
        ]

    def lower():
        edi = end[divergence_idx]
        return [
            path + (slice(edi, edi + 1),) + s
            for s in _get_minimal_slice_set(
                [0 for _ in start[divergence_idx + 1 :]],
                end[divergence_idx + 1 :],
                dims[divergence_idx + 1 :],
                start_edges=[1 for _ in start_edges[divergence_idx + 1 :]],
                end_edges=end_edges[divergence_idx + 1 :],
            )
        ]

    if start_edges[divergence_idx] and end_edges[divergence_idx]:
        slices.append(path + (slice(start[divergence_idx], end[divergence_idx] + 1),))
    elif start_edges[divergence_idx]:
        slices.append(path + (slice(start[divergence_idx], end[divergence_idx]),))
        slices.extend(lower())
    elif end_edges[divergence_idx]:
        slices.extend(upper())
        slices.append(path + (slice(start[divergence_idx] + 1, end[divergence_idx] + 1),))
    else:
        slices.extend(upper())
        middle_ground = end[divergence_idx] - start[divergence_idx]
        if middle_ground > 1:
            slices.append(path + (slice(start[divergence_idx] + 1, end[divergence_idx]),))
        slices.extend(lower())

    return [tuple(s) for s in slices]


@torch.jit.ignore
def _chunk_slice(
    t: torch.Tensor,
    flat_start: int,
    flat_end: int,
    no_batch_dims: int,
) -> torch.Tensor:
    batch_dims = t.shape[:no_batch_dims]
    start_idx = list(_flat_idx_to_idx(flat_start, batch_dims))
    end_idx = list(_flat_idx_to_idx(flat_end - 1, batch_dims))
    slices = _get_minimal_slice_set(start_idx, end_idx, batch_dims)
    sliced_tensors = [t[s] for s in slices]
    return torch.cat([s.view((-1,) + t.shape[no_batch_dims:]) for s in sliced_tensors])


def chunk_layer(
    layer: Callable,
    inputs: Dict[str, Any],
    chunk_size: int,
    no_batch_dims: int,
    low_mem: bool = False,
    _out: Any = None,
    _add_into_out: bool = False,
) -> Any:
    if not (len(inputs) > 0):
        raise ValueError("Must provide at least one input")

    initial_dims = [shape[:no_batch_dims] for shape in _fetch_dims(inputs)]
    orig_batch_dims = tuple([max(s) for s in zip(*initial_dims)])

    def _prep_inputs(t):
        if not low_mem:
            if not sum(t.shape[:no_batch_dims]) == no_batch_dims:
                t = t.expand(orig_batch_dims + t.shape[no_batch_dims:])
            t = t.reshape(-1, *t.shape[no_batch_dims:])
        else:
            t = t.expand(orig_batch_dims + t.shape[no_batch_dims:])
        return t

    prepped_inputs = tensor_tree_map(_prep_inputs, inputs)
    prepped_outputs = None
    if _out is not None:
        reshape_fn = lambda t: t.view([-1] + list(t.shape[no_batch_dims:]))
        prepped_outputs = tensor_tree_map(reshape_fn, _out)

    flat_batch_dim = 1
    for d in orig_batch_dims:
        flat_batch_dim *= d

    no_chunks = flat_batch_dim // chunk_size + (flat_batch_dim % chunk_size != 0)

    i = 0
    out = prepped_outputs
    for _ in range(no_chunks):
        if not low_mem:
            select_chunk = lambda t: t[i : i + chunk_size] if t.shape[0] != 1 else t
        else:
            select_chunk = partial(
                _chunk_slice,
                flat_start=i,
                flat_end=min(flat_batch_dim, i + chunk_size),
                no_batch_dims=len(orig_batch_dims),
            )

        chunks = tensor_tree_map(select_chunk, prepped_inputs)
        output_chunk = layer(**chunks)

        if out is None:
            allocate = lambda t: t.new_zeros((flat_batch_dim,) + t.shape[1:])
            out = tensor_tree_map(allocate, output_chunk)

        out_type = type(output_chunk)
        if out_type is dict:
            def assign(d1, d2):
                for k, v in d1.items():
                    if type(v) is dict:
                        assign(v, d2[k])
                    else:
                        if _add_into_out:
                            v[i : i + chunk_size] += d2[k]
                        else:
                            v[i : i + chunk_size] = d2[k]
            assign(out, output_chunk)
        elif out_type is tuple:
            for x1, x2 in zip(out, output_chunk):
                if _add_into_out:
                    x1[i : i + chunk_size] += x2
                else:
                    x1[i : i + chunk_size] = x2
        elif out_type is torch.Tensor:
            if _add_into_out:
                out[i : i + chunk_size] += output_chunk
            else:
                out[i : i + chunk_size] = output_chunk
        else:
            raise ValueError("Not supported")

        i += chunk_size

    reshape = lambda t: t.view(orig_batch_dims + t.shape[1:])
    out = tensor_tree_map(reshape, out)
    return out


# ============================================================================
# LINEAR & LAYER NORM WITH CUSTOM INITIALIZATION
# ============================================================================

LinearNoBias = partial(TorchLinear, bias=False)


class Linear(nn.Linear):
    """
    A Linear layer with built-in nonstandard initializations. Called just
    like torch.nn.Linear.

    Implements the initializers in 1.11.4, plus some additional ones found
    in the code.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        bias: bool = True,
        init: str = "default",
        init_fn: Optional[Callable[[torch.Tensor, torch.Tensor], None]] = None,
        precision=None,
    ):
        """Initialize the linear layer.

        Parameters
        ----------
        in_dim : int
            The final dimension of inputs to the layer
        out_dim : int
            The final dimension of layer outputs
        bias : bool, default=True
            Whether to learn an additive bias
        init : str, default='default'
            The initializer to use. Choose from:

            - "default": LeCun fan-in truncated normal initialization
            - "relu": He initialization w/ truncated normal distribution
            - "glorot": Fan-average Glorot uniform initialization
            - "gating": Weights=0, Bias=1
            - "normal": Normal initialization with std=1/sqrt(fan_in)
            - "final": Weights=0, Bias=0

            Overridden by init_fn if the latter is not None.
        init_fn : callable, optional
            A custom initializer taking weight and bias as inputs.
            Overrides init if not None.

        """
        super().__init__(in_dim, out_dim, bias=bias)

        if bias:
            with torch.no_grad():
                self.bias.fill_(0)

        with torch.no_grad():
            if init_fn is not None:
                init_fn(self.weight, self.bias)
            else:
                if init == "default":
                    initialize.lecun_normal_init_(self.weight)
                elif init == "relu":
                    initialize.he_normal_init_(self.weight)
                elif init == "glorot":
                    initialize.glorot_uniform_init_(self.weight)
                elif init == "gating":
                    initialize.gating_init_(self.weight)
                    if bias:
                        self.bias.fill_(1.0)
                elif init == "normal":
                    initialize.normal_init_(self.weight)
                elif init == "final":
                    initialize.final_init_(self.weight)
                else:
                    raise ValueError("Invalid init string.")

        self.precision = precision

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        d = input.dtype
        if self.precision is not None:
            with torch.autocast("cuda", enabled=False):
                bias = (
                    self.bias.to(dtype=self.precision)
                    if self.bias is not None
                    else None
                )
                return nn.functional.linear(
                    input.to(dtype=self.precision),
                    self.weight.to(dtype=self.precision),
                    bias,
                ).to(dtype=d)

        if d is torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                bias = self.bias.to(dtype=d) if self.bias is not None else None
                return nn.functional.linear(input, self.weight.to(dtype=d), bias)

        return nn.functional.linear(input, self.weight, self.bias)


# Preserve custom Linear to restore after later imports override it.
LinearWithInit = Linear


class LayerNorm(nn.Module):
    def __init__(self, c_in, eps=1e-5):
        super(LayerNorm, self).__init__()

        self.c_in = (c_in,)
        self.eps = eps

        self.weight = nn.Parameter(torch.ones(c_in))
        self.bias = nn.Parameter(torch.zeros(c_in))

    def forward(self, x):
        d = x.dtype
        if d is torch.bfloat16:
            with torch.autocast("cuda", enabled=False):
                out = nn.functional.layer_norm(
                    x,
                    self.c_in,
                    self.weight.to(dtype=d),
                    self.bias.to(dtype=d),
                    self.eps,
                )
        else:
            out = nn.functional.layer_norm(
                x,
                self.c_in,
                self.weight,
                self.bias,
                self.eps,
            )

        return out


@torch.jit.ignore

def softmax_no_cast(t: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Softmax, but without automatic casting to fp32 when the input is of
    type bfloat16
    """
    d = t.dtype
    if d is torch.bfloat16:
        with torch.autocast("cuda", enabled=False):
            s = torch.nn.functional.softmax(t, dim=dim)
    else:
        s = torch.nn.functional.softmax(t, dim=dim)

    return s


# @torch.jit.script

def _attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    biases: List[torch.Tensor],
) -> torch.Tensor:
    # [*, H, C_hidden, K]
    key = permute_final_dims(key, (1, 0))

    # [*, H, Q, K]
    a = torch.matmul(query, key)

    for b in biases:
        a += b

    a = softmax_no_cast(a, -1)

    # [*, H, Q, C_hidden]
    a = torch.matmul(a, value)

    return a


@torch.compiler.disable

def kernel_triangular_attn(q, k, v, tri_bias, mask, scale):
    from cuequivariance_torch.primitives.triangle import triangle_attention
    return triangle_attention(q, k, v, tri_bias, mask=mask, scale=scale)


def kernel_triangular_mult(
    x,
    direction,
    mask,
    norm_in_weight,
    norm_in_bias,
    p_in_weight,
    g_in_weight,
    norm_out_weight,
    norm_out_bias,
    p_out_weight,
    g_out_weight,
    eps,
):
    from cuequivariance_torch.primitives.triangle import triangle_multiplicative_update
    return triangle_multiplicative_update(
        x,
        direction=direction,
        mask=mask,
        norm_in_weight=norm_in_weight,
        norm_in_bias=norm_in_bias,
        p_in_weight=p_in_weight,
        g_in_weight=g_in_weight,
        norm_out_weight=norm_out_weight,
        norm_out_bias=norm_out_bias,
        p_out_weight=p_out_weight,
        g_out_weight=g_out_weight,
        eps=eps,
    )


def compute_collinear_mask(v1, v2):
    norm1 = torch.norm(v1, dim=1, keepdim=True)
    norm2 = torch.norm(v2, dim=1, keepdim=True)
    v1 = v1 / (norm1 + 1e-6)
    v2 = v2 / (norm2 + 1e-6)
    mask_angle = torch.abs(torch.sum(v1 * v2, dim=1)) < 0.9063
    mask_overlap1 = norm1.reshape(-1) > 1e-2
    mask_overlap2 = norm2.reshape(-1) > 1e-2
    return mask_angle & mask_overlap1 & mask_overlap2


def compute_frame_pred(
    pred_atom_coords,
    frames_idx_true,
    feats,
    multiplicity,
    resolved_mask=None,
    inference=False,
):
    with torch.amp.autocast("cuda", enabled=False):
        asym_id_token = feats["asym_id"]
        asym_id_atom = torch.bmm(
            feats["atom_to_token"].float(), asym_id_token.unsqueeze(-1).float()
        ).squeeze(-1)

    B, N, _ = pred_atom_coords.shape
    pred_atom_coords = pred_atom_coords.reshape(B // multiplicity, multiplicity, -1, 3)
    frames_idx_pred = (
        frames_idx_true.clone()
        .repeat_interleave(multiplicity, 0)
        .reshape(B // multiplicity, multiplicity, -1, 3)
    )

    # Iterate through the batch and modify the frames for nonpolymers
    for i, pred_atom_coord in enumerate(pred_atom_coords):
        token_idx = 0
        atom_idx = 0
        for id in torch.unique(asym_id_token[i]):
            mask_chain_token = (asym_id_token[i] == id) * feats["token_pad_mask"][i]
            mask_chain_atom = (asym_id_atom[i] == id) * feats["atom_pad_mask"][i]
            num_tokens = int(mask_chain_token.sum().item())
            num_atoms = int(mask_chain_atom.sum().item())
            if (
                feats["mol_type"][i, token_idx] != const.chain_type_ids["NONPOLYMER"]
                or num_atoms < 3
            ):
                token_idx += num_tokens
                atom_idx += num_atoms
                continue
            dist_mat = (
                (
                    pred_atom_coord[:, mask_chain_atom.bool()][:, None, :, :]
                    - pred_atom_coord[:, mask_chain_atom.bool()][:, :, None, :]
                )
                ** 2
            ).sum(-1) ** 0.5
            if inference:
                resolved_pair = 1 - (
                    feats["atom_pad_mask"][i][mask_chain_atom.bool()][None, :]
                    * feats["atom_pad_mask"][i][mask_chain_atom.bool()][:, None]
                ).to(torch.float32)
                resolved_pair[resolved_pair == 1] = torch.inf
                indices = torch.sort(dist_mat + resolved_pair, axis=2).indices
            else:
                if resolved_mask is None:
                    resolved_mask = feats["atom_resolved_mask"]
                resolved_pair = 1 - (
                    resolved_mask[i][mask_chain_atom.bool()][None, :]
                    * resolved_mask[i][mask_chain_atom.bool()][:, None]
                ).to(torch.float32)
                resolved_pair[resolved_pair == 1] = torch.inf
                indices = torch.sort(dist_mat + resolved_pair, axis=2).indices
            frames = (
                torch.cat(
                    [
                        indices[:, :, 1:2],
                        indices[:, :, 0:1],
                        indices[:, :, 2:3],
                    ],
                    dim=2,
                )
                + atom_idx
            )
            try:
                frames_idx_pred[i, :, token_idx : token_idx + num_atoms, :] = frames
            except Exception as e:
                print(f"Failed to process {feats['pdb_id']} due to {e}")
            token_idx += num_tokens
            atom_idx += num_atoms

    frames_expanded = pred_atom_coords[
        torch.arange(0, B // multiplicity, 1)[:, None, None, None].to(
            frames_idx_pred.device
        ),
        torch.arange(0, multiplicity, 1)[None, :, None, None].to(
            frames_idx_pred.device
        ),
        frames_idx_pred,
    ].reshape(-1, 3, 3)

    # Compute masks for collinearity / overlap
    mask_collinear_pred = compute_collinear_mask(
        frames_expanded[:, 1] - frames_expanded[:, 0],
        frames_expanded[:, 1] - frames_expanded[:, 2],
    ).reshape(B // multiplicity, multiplicity, -1)
    return frames_idx_pred, mask_collinear_pred * feats["token_pad_mask"][:, None, :]


def bin_centres(num_bins, end=1.0, device=None):
    """The centre of each of ``num_bins`` equal bins over ``[0, end)``.

    Both the aggregated metric and the pTM contraction weight the softmax by this vector, and a
    device port needs the same numbers, so it lives in one place.
    """
    bin_width = end / num_bins
    return torch.arange(start=0.5 * bin_width, end=end, step=bin_width, device=device)


def compute_aggregated_metric(logits, end=1.0):
    # Compute aggregated metric from logits
    bounds = bin_centres(logits.shape[-1], end, logits.device)
    probs = nn.functional.softmax(logits, dim=-1)
    plddt = torch.sum(
        probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape),
        dim=-1,
    )
    return plddt


def tm_function(d, Nres):
    d0 = 1.24 * (torch.clip(Nres, min=19) - 15) ** (1 / 3) - 1.8
    return 1 / (1 + (d / d0) ** 2)


def compute_ptms(logits, x_preds, feats, multiplicity, tm_expected_value=None):
    """``tm_expected_value`` is the ``[B, N, N]`` bin expectation of the TM curve.

    Everything below it is mask arithmetic over ``[N, N]``; the only heavy term is the softmax
    over the 64 pae bins that produces it, so a caller that already has that expectation --
    ``ConfidenceHeadsDevice`` computes it on the card, where the logits are -- passes it in and
    the logits are never needed.
    """
    # It needs to take as input the mask of the frames as they are not used to compute the PTM
    _, mask_collinear_pred = compute_frame_pred(
        x_preds, feats["frames_idx"], feats, multiplicity, inference=True
    )
    # mask overlapping, collinear tokens and ions (invalid frames)
    mask_pad = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    maski = mask_collinear_pred.reshape(-1, mask_collinear_pred.shape[-1])
    pair_mask_ptm = maski[:, :, None] * mask_pad[:, None, :] * mask_pad[:, :, None]
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    pair_mask_iptm = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
    )
    if tm_expected_value is None:
        pae_value = bin_centres(logits.shape[-1], 32.0, logits.device).unsqueeze(0)
        N_res = mask_pad.sum(dim=-1, keepdim=True)
        tm_value = tm_function(pae_value, N_res).unsqueeze(1).unsqueeze(2)
        probs = nn.functional.softmax(logits, dim=-1)
        tm_expected_value = torch.sum(
            probs * tm_value,
            dim=-1,
        )  # shape (B, N, N)
    ptm = torch.max(
        torch.sum(tm_expected_value * pair_mask_ptm, dim=-1)
        / (torch.sum(pair_mask_ptm, dim=-1) + 1e-5),
        dim=1,
    ).values
    iptm = torch.max(
        torch.sum(tm_expected_value * pair_mask_iptm, dim=-1)
        / (torch.sum(pair_mask_iptm, dim=-1) + 1e-5),
        dim=1,
    ).values

    # compute ligand and protein iPTM
    token_type = feats["mol_type"]
    token_type = token_type.repeat_interleave(multiplicity, 0)
    is_ligand_token = (token_type == const.chain_type_ids["NONPOLYMER"]).float()
    is_protein_token = (token_type == const.chain_type_ids["PROTEIN"]).float()

    ligand_iptm_mask = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
        * (
            (is_ligand_token[:, :, None] * is_protein_token[:, None, :])
            + (is_protein_token[:, :, None] * is_ligand_token[:, None, :])
        )
    )
    protein_ipmt_mask = (
        maski[:, :, None]
        * (asym_id[:, None, :] != asym_id[:, :, None])
        * mask_pad[:, None, :]
        * mask_pad[:, :, None]
        * (is_protein_token[:, :, None] * is_protein_token[:, None, :])
    )

    ligand_iptm = torch.max(
        torch.sum(tm_expected_value * ligand_iptm_mask, dim=-1)
        / (torch.sum(ligand_iptm_mask, dim=-1) + 1e-5),
        dim=1,
    ).values
    protein_iptm = torch.max(
        torch.sum(tm_expected_value * protein_ipmt_mask, dim=-1)
        / (torch.sum(protein_ipmt_mask, dim=-1) + 1e-5),
        dim=1,
    ).values

    # Compute pair chain ipTM
    chain_pair_iptm = {}
    asym_ids_list = torch.unique(asym_id).tolist()
    for idx1 in asym_ids_list:
        chain_iptm = {}
        for idx2 in asym_ids_list:
            mask_pair_chain = (
                maski[:, :, None]
                * (asym_id[:, None, :] == idx1)
                * (asym_id[:, :, None] == idx2)
                * mask_pad[:, None, :]
                * mask_pad[:, :, None]
            )

            chain_iptm[idx2] = torch.max(
                torch.sum(tm_expected_value * mask_pair_chain, dim=-1)
                / (torch.sum(mask_pair_chain, dim=-1) + 1e-5),
                dim=1,
            ).values
        chain_pair_iptm[idx1] = chain_iptm

    return ptm, iptm, ligand_iptm, protein_iptm, chain_pair_iptm

# ---- encodersv2.py ----

# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang


class FourierEmbedding(Module):
    """Algorithm 22."""

    def __init__(self, dim):
        super().__init__()
        self.proj = nn.Linear(1, dim)
        torch.nn.init.normal_(self.proj.weight, mean=0, std=1)
        torch.nn.init.normal_(self.proj.bias, mean=0, std=1)
        self.proj.requires_grad_(False)

    def forward(
        self,
        times,  # Float[' b'],
    ):  # -> Float['b d']:
        times = rearrange(times, "b -> b 1")
        rand_proj = self.proj(times)
        return torch.cos(2 * pi * rand_proj)


# --- host-path row blocking -------------------------------------------------------------------
# Between the trunk and the sampler, Boltz-2 runs a series of per-position ops over a
# b*n*n*token_z tensor. At 512 tokens that tensor is 128 MB, so a stage that walks it once per
# layer is bound by DRAM traffic rather than arithmetic: the 24 token-transformer bias
# projections walk it 24 times and then concatenate 384 MB of output. Blocking over rows changes
# only the loop order -- layer-norm statistics are per row and every matmul keeps its K -- so
# the result is bit-identical, checked with torch.equal at fold shapes and pinned end to end by
# the fold's CIF sha256.
#
# The budget is a working-set size read from the machine, not a row count and not a constant: one
# block plus its outputs should fit in last-level cache. Measured on a 16 MB-L3 desktop at 512
# tokens, the curve peaks exactly there (8 MB 1.74x, 16 MB 2.20x, 32 MB 1.90x, 128 MB 1.07x), and
# it is broad enough that reading the real cache size beats picking one number for every host.
def _llc_bytes(default: int = 8 << 20) -> int:
    for idx in (3, 2, 1):
        p = Path(f"/sys/devices/system/cpu/cpu0/cache/index{idx}/size")
        try:
            raw = p.read_text().strip()
        except OSError:
            continue
        mult = {"K": 1 << 10, "M": 1 << 20, "G": 1 << 30}.get(raw[-1].upper())
        try:
            return int(raw[:-1]) * mult if mult else int(raw)
        except (TypeError, ValueError):
            continue
    return default


HOST_BLOCK_BYTES = env_int("TT_BIO_HOST_BLOCK_BYTES", 0) or _llc_bytes()


# Read per call, not at import: an A/B that flips arms inside one process (one device open, one
# program cache, interleaved legs) cannot see a module-level constant. Two or five reads per
# fold of a dict lookup is not a measurable cost next to a 128 MB tensor pass.
def _host_levers() -> bool:
    return env_flag("TT_BIO_HOST_LEVERS", True)


def _block_pairwise() -> bool:
    return _host_levers() and env_flag("TT_BIO_HOST_BLOCK_PAIRWISE", False)


def _fuse_bias_stacks() -> bool:
    # On by default; TT_BIO_FUSE_BIAS_STACKS=0 restores the per-layer stack. Not bit-exact (see
    # _fuse_bias_stack), so it ships on a control rather than on the algebra: cdk2x2_298 moves
    # 0.218 A all-atom against a 0.000 A A/A floor and a 0.35 A bar, with plDDT flat to 0.0026.
    # The second call site this used to wait on does not exist: BoltzGen builds its conditioning
    # from tt_bio/boltzgen/model/modules/diffusion_conditioning.py, which inlines the per-layer
    # loop, so a whole design run makes zero _bias_stack calls against a Boltz-2 fold's three
    # (perf/b2z_levers/reach_qb2c0.json). Read per call for the same reason as _host_levers: an
    # A/B flips arms inside one process.
    return _host_levers() and env_flag("TT_BIO_FUSE_BIAS_STACKS", True)


def _device_conditioning() -> bool:
    # Runs the diffusion conditioning's pair track on the device instead of in torch, which
    # also keeps the conditioned pair tensor and the token bias from ever crossing PCIe. Not
    # bit-exact (bf16 device math against fp32 torch, and it uses the fused bias stack), so it
    # owes the same cdk2x2_298 control TT_BIO_FUSE_BIAS_STACKS ran. Read per call so an A/B can
    # flip arms inside one process.
    #
    # ON by default: 1.04358x on a 512 aa fold, 17.989 s against 18.773 s, benchlocked and
    # interleaved on one card (perf/b2z2_cond/out/timing_qb2c0.json). Native CA-lDDT against
    # 1HCL goes up on both pseudo-domains at 512 aa and is flat at 298 aa over 4 seeds per
    # arm (perf/b2z2_cond/out/score_acc_qb2c1.json). See docs/tuning-flags.md.
    return env_flag("TT_BIO_DEVICE_CONDITIONING", True)


def _device_zinit() -> bool:
    # Builds the trunk's z_init on the device instead of in torch, which also keeps the
    # [b, n, n, token_z] pair tensor off the PCIe bus: the resident trunk consumes it where it
    # was built. Not bit-exact (bf16 device math against fp32 torch, and the terms are summed in
    # a different order), so it owes the cdk2x2_298 control. Read per call so an A/B can flip
    # arms inside one process.
    #
    # ON by default. See docs/tuning-flags.md for the measured Blackhole ratio and the
    # structural reading that carries it.
    return env_flag("TT_BIO_DEVICE_ZINIT", True)


def _device_confidence() -> bool:
    # Runs the confidence head's pair assembly on the device instead of in torch, reading the
    # pair tensor the trunk already left there. Not bit-exact (bf16 device math against fp32
    # torch), but it cannot move a coordinate: the head runs after the sampler and its outputs
    # are scores. Read per call so an A/B can flip arms inside one process.
    return env_flag("TT_BIO_DEVICE_CONFIDENCE", True)


def _device_conf_heads() -> bool:
    # Runs the confidence head's pae/pde projections and their bin contractions on the device,
    # reading the tensor its own pairformer just produced there instead of downloading it.
    # Same argument as `_device_confidence`: the head runs after the sampler, so it cannot move
    # an atom. Read per call so an A/B can flip arms inside one process.
    return env_flag("TT_BIO_DEVICE_CONF_HEADS", True)


def device_conf_heads(conf, multiplicity, label):
    """The device pae/pde heads for a confidence module's call, or ``None`` with a printed reason.

    Shared by Boltz-2's confidence head and BoltzGen's refold confidence head, which carry the
    same ``ConfidenceHeads`` projections. A lever that can decline needs an instrument that says
    it declined: the parent row's gate fell back to torch for two folds because
    `bond_type_feature` arrives from the `Boltz2` constructor and not from
    `confidence_model_args`, and the fold simply read as "the lever did nothing". So every
    operand is named here, and a refusal prints once.
    """
    # A device pairformer exists only if tt_bio.tenstorrent was imported; asking the lazy
    # handle otherwise would import ttnn on a CPU/GPU host that has none (issue #6).
    if not _device_conf_heads() or "tt_bio.tenstorrent" not in sys.modules:
        return None
    heads = conf.confidence_heads
    operands = {
        "pairformer_stack is a device PairformerModule":
            isinstance(getattr(conf, "pairformer_stack", None), tenstorrent.PairformerModule),
        "ConfidenceHeadsDevice.supports(confidence_heads)":
            tenstorrent.ConfidenceHeadsDevice.supports(heads),
        "one sample (multiplicity == 1)": multiplicity == 1,
        "no latent feats asked for (return_latent_feats is False)":
            not getattr(conf, "return_latent_feats", False),
    }
    declined = [k for k, v in operands.items() if not v]
    if declined:
        if not getattr(conf, "_tt_heads_declined", False):
            conf._tt_heads_declined = True
            print(f"[{label}] TT_BIO_DEVICE_CONF_HEADS declines, torch owns the head: "
                  + "; ".join(f"NOT {d}" for d in declined), flush=True)
        return None
    dev = getattr(conf, "_tt_heads", None)
    if dev is None:
        dev = tenstorrent.ConfidenceHeadsDevice(
            heads, conf.pairformer_stack.compute_kernel_config)
        conf._tt_heads = dev
    return dev


def conf_heads_bins(heads_device, mask):
    """``(pae centres, TM curve over them, pde centres)`` for ``ConfidenceHeadsDevice``."""
    pae_c = bin_centres(heads_device.n_pae_bins, 32.0)
    n_res = mask.sum(dim=-1, keepdim=True)
    return (pae_c, tm_function(pae_c.unsqueeze(0), n_res).reshape(-1),
            bin_centres(heads_device.n_pde_bins, 32.0))


def _row_block(bytes_per_row: int) -> int:
    return max(1, HOST_BLOCK_BYTES // max(int(bytes_per_row), 1))


def _fuse_bias_stack(layers):
    """One ``(weight, bias)`` for a whole stack of LayerNorm(C) + Linear(C, H, bias=False).

    Every layer in the stack normalises the SAME tensor, so the normalisation is computed once
    per layer and all but one of them thrown away. With ``xhat = (x - mean) / std`` shared,

        layer_i(x) = (xhat * w_i + b_i) @ W_i.T = xhat @ (w_i * W_i).T + b_i @ W_i.T

    so the stack is one affine-free LayerNorm plus one ``[C, H * len(layers)]`` Linear with a
    constant bias. Exact in real arithmetic; in floating point the products and the summation
    order both move, so it is not bit-exact (2.1e-5 max, 2e-7 mean relative on Boltz-2's
    24-layer token stack at 512 tokens).

    Cached in the ModuleList's ``__dict__`` directly so ``nn.Module``'s attribute machinery
    never sees the tensors: they are derived constants, not parameters or buffers, and must not
    turn up in ``state_dict()``.
    """
    fused = layers.__dict__.get("_fused_bias")
    if fused is None:
        norm, proj = layers[0][0], layers[0][1]
        eps = norm.eps
        assert all(lay[0].eps == eps
                   and lay[0].normalized_shape == norm.normalized_shape
                   and lay[1].out_features == proj.out_features for lay in layers)
        w = torch.cat([lay[1].weight * lay[0].weight for lay in layers], dim=0)
        b = torch.cat([lay[1].weight @ lay[0].bias for lay in layers], dim=0)
        fused = (w, b, norm.normalized_shape, eps)
        layers.__dict__["_fused_bias"] = fused
    return fused


def _bias_stack(layers, x):
    """``cat([layer(x) for layer in layers], dim=-1)`` in one pass over ``x``.

    Each layer is LayerNorm(C) + Linear(C, H, bias=False), so the shipped form reads ``x`` once
    per layer and then copies every output again into the concatenation.
    """
    if not _host_levers():
        return torch.cat([layer(x) for layer in layers], dim=-1)
    if _fuse_bias_stacks() and len(layers) > 1:
        w, b, shape, eps = _fuse_bias_stack(layers)
        return F.linear(F.layer_norm(x, shape, eps=eps), w, b)
    c = x.shape[-1]
    h = layers[0][1].out_features
    w = h * len(layers)
    flat = x.reshape(-1, c)
    rows = _row_block(x.element_size() * (c + w))
    out = flat.new_empty(flat.shape[0], w)
    for s in range(0, flat.shape[0], rows):
        blk = flat[s : s + rows]
        for i, layer in enumerate(layers):
            out[s : s + rows, i * h : (i + 1) * h] = layer(blk)
    return out.reshape(*x.shape[:-1], w)


class RelativePositionEncoder(Module):
    """Algorithm 3."""

    def __init__(
        self, token_z, r_max=32, s_max=2, fix_sym_check=False, cyclic_pos_enc=False
    ):
        super().__init__()
        self.r_max = r_max
        self.s_max = s_max
        self.linear_layer = LinearNoBias(4 * (r_max + 1) + 2 * (s_max + 1) + 1, token_z)
        self.fix_sym_check = fix_sym_check
        self.cyclic_pos_enc = cyclic_pos_enc

    def index_features(self, feats):
        """The four integer maps the projection selects rows with.

        Split out of ``forward`` so a device implementation can upload 4 MB of indices instead
        of the ``[b, n, n, token_z]`` tensor they add up to. ``same_entity`` comes back as a
        0/1 index too, so all four are gathers and there is no broadcast term.
        """
        b_same_chain = torch.eq(
            feats["asym_id"][:, :, None], feats["asym_id"][:, None, :]
        )
        b_same_residue = torch.eq(
            feats["residue_index"][:, :, None], feats["residue_index"][:, None, :]
        )
        b_same_entity = torch.eq(
            feats["entity_id"][:, :, None], feats["entity_id"][:, None, :]
        )

        d_residue = (
            feats["residue_index"][:, :, None] - feats["residue_index"][:, None, :]
        )

        if self.cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
            period = torch.where(
                feats["cyclic_period"] > 0,
                feats["cyclic_period"],
                torch.zeros_like(feats["cyclic_period"]) + 10000,
            )
            d_residue = (d_residue - period * torch.round(d_residue / period)).long()

        d_residue = torch.clip(
            d_residue + self.r_max,
            0,
            2 * self.r_max,
        )
        d_residue = torch.where(
            b_same_chain, d_residue, torch.zeros_like(d_residue) + 2 * self.r_max + 1
        )

        d_token = torch.clip(
            feats["token_index"][:, :, None]
            - feats["token_index"][:, None, :]
            + self.r_max,
            0,
            2 * self.r_max,
        )
        d_token = torch.where(
            b_same_chain & b_same_residue,
            d_token,
            torch.zeros_like(d_token) + 2 * self.r_max + 1,
        )

        d_chain = torch.clip(
            feats["sym_id"][:, :, None] - feats["sym_id"][:, None, :] + self.s_max,
            0,
            2 * self.s_max,
        )
        d_chain = torch.where(
            (~b_same_entity) if self.fix_sym_check else b_same_chain,
            torch.zeros_like(d_chain) + 2 * self.s_max + 1,
            d_chain,
        )
        # Note: added  | (~b_same_entity) based on observation of ProteinX manuscript
        return d_residue, d_token, d_chain, b_same_entity

    def tables(self):
        """``(residue, token, entity, chain)`` gather tables, one row per index value.

        The entity block is a single column in the projection, so it becomes a two-row table
        (``[0, w]``) indexed by the boolean -- the same answer as multiplying by the flag, and a
        gather rather than a broadcast.
        """
        w = self.linear_layer.weight
        n_pos = 2 * self.r_max + 2
        n_chain = 2 * self.s_max + 2
        o_tok, o_ent = n_pos, 2 * n_pos
        o_chain = o_ent + 1
        entity = torch.stack([torch.zeros_like(w[:, o_ent]), w[:, o_ent]])
        return (w[:, 0:n_pos].t(), w[:, o_tok:o_ent].t(), entity,
                w[:, o_chain:o_chain + n_chain].t())

    def joint_index(self, feats):
        """``(index [b, n, n] int32, uniq [U] int64)`` for ``joint_table``.

        Uses a flat integer LUT when the key space fits (52,272 entries at Boltz-2's defaults),
        avoiding ``torch.unique``'s full sort over ``n*n`` int64s while producing identical
        sorted unique keys and 1-based indices.
        """
        d_residue, d_token, d_chain, same_entity = self.index_features(feats)
        n_pos, n_chain = 2 * self.r_max + 2, 2 * self.s_max + 2
        ids = ((d_residue * n_pos + d_token) * 2 + same_entity.long()) * n_chain + d_chain
        max_id = n_pos * n_pos * 2 * n_chain
        if max_id <= 200_000 and not ids.is_cuda:
            flat = ids.reshape(-1)
            present = torch.zeros(max_id, dtype=torch.bool)
            present.index_fill_(0, flat, True)
            uniq = torch.nonzero(present, as_tuple=False).squeeze(1)
            lut = torch.empty(max_id, dtype=torch.int32)
            lut[uniq] = torch.arange(1, uniq.numel() + 1, dtype=torch.int32)
            return lut[flat].reshape(ids.shape), uniq
        uniq, index = torch.unique(ids, return_inverse=True)
        return (index + 1).to(torch.int32), uniq

    def joint_table_from_index(self, uniq):
        """Build the ``[U + 1, token_z]`` fp32 sum table for ``uniq`` from ``joint_index``."""
        n_pos, n_chain = 2 * self.r_max + 2, 2 * self.s_max + 2
        t_res, t_tok, t_ent, t_chain = self.tables()
        rest, d_chain = uniq.div(n_chain, rounding_mode="floor"), uniq % n_chain
        rest, same_entity = rest.div(2, rounding_mode="floor"), rest % 2
        d_residue, d_token = rest.div(n_pos, rounding_mode="floor"), rest % n_pos
        rows = t_res[d_residue]
        rows = rows + t_tok[d_token]
        rows = rows + same_entity.unsqueeze(-1).float() * t_ent[1]
        rows = rows + t_chain[d_chain]
        return torch.cat([rows.new_zeros(1, rows.shape[-1]), rows])

    def joint_table(self, feats, cache=None):
        """``forward(feats)`` as ``(index [b, n, n] int32, table [U + 1, token_z])``.

        Each pair's encoding depends only on its four indices, and a fold has a few hundred
        distinct tuples of them, so the table holds each distinct sum once, added in the order
        ``forward`` adds it, and ``table[index]`` equals ``forward(feats)`` bit for bit. Row 0 is
        zero and no pair reads it, so a zero-padded index reads the zero pad.
        """
        key = ("rel_pos_joint_idx", self.r_max, self.s_max, self.fix_sym_check, self.cyclic_pos_enc)
        if cache is not None and key in cache:
            index, uniq = cache[key]
        else:
            index, uniq = self.joint_index(feats)
            if cache is not None:
                cache[key] = (index, uniq)
        return index, self.joint_table_from_index(uniq)

    def forward(self, feats):
        d_residue, d_token, d_chain, b_same_entity = self.index_features(feats)
        if not _host_levers():
            a_rel_pos = one_hot(d_residue, 2 * self.r_max + 2)
            a_rel_token = one_hot(d_token, 2 * self.r_max + 2)
            a_rel_chain = one_hot(d_chain, 2 * self.s_max + 2)
            return self.linear_layer(
                torch.cat(
                    [
                        a_rel_pos.float(),
                        a_rel_token.float(),
                        b_same_entity.unsqueeze(-1).float(),
                        a_rel_chain.float(),
                    ],
                    dim=-1,
                )
            )

        # Three of the four concatenated blocks are one-hot, so the projection reads four
        # rows of the weight per (i, j) and multiplies 135 of its 139 channels by zero. Gather
        # the rows instead of materialising a b*n*n*139 float tensor (139 MB at 512 tokens) to
        # select from. Bit-identical, signed zeros included.
        t_res, t_tok, t_ent, t_chain = self.tables()
        p = t_res[d_residue]
        p = p + t_tok[d_token]
        p = p + b_same_entity.unsqueeze(-1).float() * t_ent[1]
        p = p + t_chain[d_chain]
        return p


class Transition(nn.Module):
    """Perform a two-layer MLP."""

    def __init__(
        self,
        dim: int = 128,
        hidden: int = 512,
        out_dim: Optional[int] = None,
    ) -> None:
        """Initialize the TransitionUpdate module.

        Parameters
        ----------
        dim: int
            The dimension of the input, default 128
        hidden: int
            The dimension of the hidden, default 512
        out_dim: Optional[int]
            The dimension of the output, default None

        """
        super().__init__()
        if out_dim is None:
            out_dim = dim

        self.norm = nn.LayerNorm(dim, eps=1e-5)
        self.fc1 = nn.Linear(dim, hidden, bias=False)
        self.fc2 = nn.Linear(dim, hidden, bias=False)
        self.fc3 = nn.Linear(hidden, out_dim, bias=False)
        self.silu = nn.SiLU()
        self.hidden = hidden

        init.bias_init_one_(self.norm.weight)
        init.bias_init_zero_(self.norm.bias)

        init.lecun_normal_init_(self.fc1.weight)
        init.lecun_normal_init_(self.fc2.weight)
        init.final_init_(self.fc3.weight)

    def forward(self, x: Tensor, chunk_size: int = None,
                mask: Optional[Tensor] = None) -> Tensor:
        """Perform a forward pass.

        Parameters
        ----------
        x: torch.Tensor
            The input data of shape (..., D)
        mask: Optional[torch.Tensor]
            Zeroes the output on padded positions, broadcasting against x. Upstream
            OpenFold3 always does this (`_mask_trans=True`); our port could not, which is
            D174. None is the shipped behaviour and every non-OpenFold3 caller passes it.

        Returns
        -------
        x: torch.Tensor
            The output data of shape (..., D)

        """
        x = self.norm(x)

        if chunk_size is None or self.training:
            x = self.silu(self.fc1(x)) * self.fc2(x)
            x = self.fc3(x)
            return x if mask is None else x * mask
        else:
            # Compute in chunks
            for i in range(0, self.hidden, chunk_size):
                fc1_slice = self.fc1.weight[i : i + chunk_size, :]
                fc2_slice = self.fc2.weight[i : i + chunk_size, :]
                fc3_slice = self.fc3.weight[:, i : i + chunk_size]
                x_chunk = self.silu((x @ fc1_slice.T)) * (x @ fc2_slice.T)
                if i == 0:
                    x_out = x_chunk @ fc3_slice.T
                else:
                    x_out = x_out + x_chunk @ fc3_slice.T
            return x_out if mask is None else x_out * mask


class SingleConditioning(Module):
    """Algorithm 21."""

    def __init__(
        self,
        sigma_data: float,
        token_s: int = 384,
        dim_fourier: int = 256,
        num_transitions: int = 2,
        transition_expansion_factor: int = 2,
        eps: float = 1e-20,
        disable_times: bool = False,
    ) -> None:
        super().__init__()
        self.eps = eps
        self.sigma_data = sigma_data
        self.disable_times = disable_times

        self.norm_single = nn.LayerNorm(2 * token_s)
        self.single_embed = nn.Linear(2 * token_s, 2 * token_s)
        if not self.disable_times:
            self.fourier_embed = FourierEmbedding(dim_fourier)
            self.norm_fourier = nn.LayerNorm(dim_fourier)
            self.fourier_to_single = LinearNoBias(dim_fourier, 2 * token_s)

        transitions = ModuleList([])
        for _ in range(num_transitions):
            transition = Transition(
                dim=2 * token_s, hidden=transition_expansion_factor * 2 * token_s
            )
            transitions.append(transition)

        self.transitions = transitions

    def forward(
        self,
        times,  # Float[' b'],
        s_trunk,  # Float['b n ts'],
        s_inputs,  # Float['b n ts'],
    ):  # -> Float['b n 2ts']:
        s = torch.cat((s_trunk, s_inputs), dim=-1)
        s = self.single_embed(self.norm_single(s))
        if not self.disable_times:
            fourier_embed = self.fourier_embed(
                times
            )  # note: sigma rescaling done in diffusion module
            normed_fourier = self.norm_fourier(fourier_embed)
            fourier_to_single = self.fourier_to_single(normed_fourier)

            s = rearrange(fourier_to_single, "b d -> b 1 d") + s

        for transition in self.transitions:
            s = transition(s) + s

        return s, normed_fourier if not self.disable_times else None


class PairwiseConditioning(Module):
    """Algorithm 21."""

    def __init__(
        self,
        token_z,
        dim_token_rel_pos_feats,
        num_transitions=2,
        transition_expansion_factor=2,
    ):
        super().__init__()

        self.dim_pairwise_init_proj = nn.Sequential(
            nn.LayerNorm(token_z + dim_token_rel_pos_feats),
            LinearNoBias(token_z + dim_token_rel_pos_feats, token_z),
        )

        transitions = ModuleList([])
        for _ in range(num_transitions):
            transition = Transition(
                dim=token_z, hidden=transition_expansion_factor * token_z
            )
            transitions.append(transition)

        self.transitions = transitions

    def forward(
        self,
        z_trunk,  # Float['b n n tz'],
        token_rel_pos_feats,  # Float['b n n 3'],
    ):  # -> Float['b n n tz']:
        if _block_pairwise():
            # 1.87x, and NOT bit-exact: SiLU's vectorised path and its scalar tail disagree by
            # ~1 ULP inside the transition's gate, and blocking moves that boundary (11351 of
            # 33.5M elements, max 3.8e-6). Off by default; needs a parity control to turn on.
            c = z_trunk.shape[-1]
            zt = z_trunk.reshape(-1, c)
            rp = token_rel_pos_feats.reshape(-1, c)
            rows = _row_block(z_trunk.element_size() * 10 * c)
            out = zt.new_empty(zt.shape)
            for s in range(0, zt.shape[0], rows):
                blk = self.dim_pairwise_init_proj(
                    torch.cat((zt[s : s + rows], rp[s : s + rows]), dim=-1)
                )
                for transition in self.transitions:
                    blk = transition(blk) + blk
                out[s : s + rows] = blk
            return out.reshape(z_trunk.shape)

        z = torch.cat((z_trunk, token_rel_pos_feats), dim=-1)
        z = self.dim_pairwise_init_proj(z)

        for transition in self.transitions:
            z = transition(z) + z

        return z


def get_indexing_matrix(K, W, H, device):
    assert W % 2 == 0
    assert H % (W // 2) == 0

    h = H // (W // 2)
    assert h % 2 == 0

    arange = torch.arange(2 * K, device=device)
    index = ((arange.unsqueeze(0) - arange.unsqueeze(1)) + h // 2).clamp(
        min=0, max=h + 1
    )
    index = index.view(K, 2, 2 * K)[:, 0, :]
    onehot = one_hot(index, num_classes=h + 2)[..., 1:-1].transpose(1, 0)
    return onehot.reshape(2 * K, h * K).float()


def single_to_keys(single, indexing_matrix, W, H):
    B, N, D = single.shape
    K = N // W
    single = single.view(B, 2 * K, W // 2, D)
    return torch.einsum("b j i d, j k -> b k i d", single, indexing_matrix).reshape(
        B, K, H, D
    )  # j = 2K, i = W//2, k = h * K


def _one_hot_index(one_hot_mat, cache=None, cache_key=None):
    """``(idx [B, M] long, has [B, M] bool)`` for a 0/1 one-hot (or zero-padded) matrix."""
    if cache is not None and cache_key is not None and cache_key in cache:
        return cache[cache_key]
    idx = one_hot_mat.argmax(dim=-1)
    has = one_hot_mat.any(dim=-1)
    if cache is not None and cache_key is not None:
        cache[cache_key] = (idx, has)
    return idx, has


def _one_hot_gather(one_hot_mat, values, cache=None, cache_key=None):
    """Bit-exact replacement for ``torch.bmm(one_hot_mat.float(), values)`` on 0/1 one-hot maps."""
    idx, has = _one_hot_index(one_hot_mat, cache=cache, cache_key=cache_key)
    if idx.shape[0] != values.shape[0]:
        mult = values.shape[0] // idx.shape[0]
        idx = idx.repeat_interleave(mult, 0)
        has = has.repeat_interleave(mult, 0)
    out = torch.gather(values, 1, idx.unsqueeze(-1).expand(-1, -1, values.shape[-1]))
    return out * has.unsqueeze(-1)


def atom_window_tokens(atom_to_token, to_keys, K, W, H, cache=None):
    """``(tok_q [B, K, W], tok_k [B, K, H], keep [B, K, W, H])``: each window's query and key token
    index, and 1 where both atoms are real (0 for padding or a key slot past the sequence)."""
    B = atom_to_token.shape[0]
    idx, has = _one_hot_index(atom_to_token, cache=cache, cache_key="atom_to_token_idx")
    dtype = atom_to_token.dtype if atom_to_token.is_floating_point() else torch.float32
    valid = has.to(dtype)                                   # 1 for a real atom, 0 for padding
    tok = idx.to(dtype)                                     # token index, exact in fp32
    tok_q = tok.view(B, K, W).long()
    tok_k = to_keys(tok.unsqueeze(-1)).view(B, K, H).long()
    keep = valid.view(B, K, W, 1) * to_keys(valid.unsqueeze(-1)).view(B, K, 1, H)
    return tok_q, tok_k, keep


def pair_to_atom_windows(z, atom_to_token, to_keys, K, W, H):
    """``einsum("bijd,bwki,bwlj->bwkld", z, queries, keys)`` over the one-hot ``atom_to_token``,
    done as the gather it is: entry (w, k, l) is ``z[token(query k), token(key l)]``, or 0 where
    either atom is padding. Same values (each einsum sum has one nonzero term), without the
    dense contraction over both token axes that cost ~0.2 s per fold on the host."""
    B = z.shape[0]
    tok_q, tok_k, keep = atom_window_tokens(atom_to_token, to_keys, K, W, H)
    b = torch.arange(B, device=z.device).view(B, 1, 1, 1)
    out = z[b, tok_q.unsqueeze(-1), tok_k.unsqueeze(-2)]    # [B, K, W, H, D]
    return out * keep.unsqueeze(-1).to(out.dtype)


class AtomEncoder(Module):
    def __init__(
        self,
        atom_s,
        atom_z,
        token_s,
        token_z,
        atoms_per_window_queries,
        atoms_per_window_keys,
        atom_feature_dim,
        structure_prediction=True,
        use_no_atom_char=False,
        use_atom_backbone_feat=False,
        use_residue_feats_atoms=False,
        add_additional_atom_features=False,
    ):
        super().__init__()

        self.embed_atom_features = Linear(atom_feature_dim, atom_s)
        self.embed_atompair_ref_pos = LinearNoBias(3, atom_z)
        self.embed_atompair_ref_dist = LinearNoBias(1, atom_z)
        self.embed_atompair_mask = LinearNoBias(1, atom_z)
        self.atoms_per_window_queries = atoms_per_window_queries
        self.atoms_per_window_keys = atoms_per_window_keys
        self.use_no_atom_char = use_no_atom_char
        self.use_atom_backbone_feat = use_atom_backbone_feat
        self.use_residue_feats_atoms = use_residue_feats_atoms
        self.add_additional_atom_features = add_additional_atom_features

        self.structure_prediction = structure_prediction
        if structure_prediction:
            self.s_to_c_trans = nn.Sequential(
                nn.LayerNorm(token_s), LinearNoBias(token_s, atom_s)
            )
            init.final_init_(self.s_to_c_trans[1].weight)

            self.z_to_p_trans = nn.Sequential(
                nn.LayerNorm(token_z), LinearNoBias(token_z, atom_z)
            )
            init.final_init_(self.z_to_p_trans[1].weight)

        self.c_to_p_trans_k = nn.Sequential(
            nn.ReLU(),
            LinearNoBias(atom_s, atom_z),
        )
        init.final_init_(self.c_to_p_trans_k[1].weight)

        self.c_to_p_trans_q = nn.Sequential(
            nn.ReLU(),
            LinearNoBias(atom_s, atom_z),
        )
        init.final_init_(self.c_to_p_trans_q[1].weight)

        self.p_mlp = nn.Sequential(
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
            nn.ReLU(),
            LinearNoBias(atom_z, atom_z),
        )
        init.final_init_(self.p_mlp[5].weight)

    def windows(self, feats, cache=None):
        """``(to_keys, K, W, H, d, d_norm, v)``: the atom-pair window geometry ``forward`` embeds.

        ``d`` is the key-minus-query reference offset, ``d_norm`` AF3's ``1 / (1 + |d|^2)`` and ``v``
        the 0/1 same-conformer mask, all ``[B, K, W, H, *]``. They depend on the input alone.
        """
        W, H = self.atoms_per_window_queries, self.atoms_per_window_keys
        cache_key = ("atom_windows", W, H)
        if cache is not None and cache_key in cache:
            return cache[cache_key]
        atom_mask = feats["atom_pad_mask"].bool()  # Bool['b m'],
        atom_ref_pos = feats["ref_pos"]  # Float['b m 3'],
        atom_uid = feats["ref_space_uid"]  # Long['b m'],
        B, N = atom_mask.shape
        K = N // W
        keys_indexing_matrix = get_indexing_matrix(K, W, H, atom_ref_pos.device)
        to_keys = partial(
            single_to_keys, indexing_matrix=keys_indexing_matrix, W=W, H=H
        )

        atom_ref_pos_queries = atom_ref_pos.view(B, K, W, 1, 3)
        atom_ref_pos_keys = to_keys(atom_ref_pos).view(B, K, 1, H, 3)

        d = atom_ref_pos_keys - atom_ref_pos_queries  # Float['b k w h 3']
        d_norm = torch.sum(d * d, dim=-1, keepdim=True)  # Float['b k w h 1']
        d_norm = 1 / (
            1 + d_norm
        )  # AF3 feeds in the reciprocal of the distance norm

        atom_mask_queries = atom_mask.view(B, K, W, 1)
        atom_mask_keys = (
            to_keys(atom_mask.unsqueeze(-1).float()).view(B, K, 1, H).bool()
        )
        atom_uid_queries = atom_uid.view(B, K, W, 1)
        atom_uid_keys = (
            to_keys(atom_uid.unsqueeze(-1).float()).view(B, K, 1, H).long()
        )
        v = (
            (
                atom_mask_queries
                & atom_mask_keys
                & (atom_uid_queries == atom_uid_keys)
            )
            .float()
            .unsqueeze(-1)
        )  # Bool['b k w h 1']
        res = (to_keys, K, W, H, d, d_norm, v)
        if cache is not None:
            cache[cache_key] = res
        return res

    def single(self, feats, s_trunk=None, cache=None):
        """``(q, c)``: the atom single features, ``c`` conditioned on the trunk in the structure model."""
        with torch.autocast("cuda", enabled=False):
            B, N, _ = feats["ref_pos"].shape
            atom_ref_pos = feats["ref_pos"]  # Float['b m 3'],

            atom_feats = [atom_ref_pos]
            if not self.add_additional_atom_features:
                atom_feats.append(feats["ref_charge"].unsqueeze(-1))
            atom_feats.append(feats["ref_element"])
            if not self.use_no_atom_char:
                atom_feats.append(feats["ref_atom_name_chars"].reshape(B, N, 4 * 64))
            if self.add_additional_atom_features:
                # Nesso-1 puts charge after the name chars and adds chirality and
                # hybridization, for atom_feature_dim=390 instead of Boltz-2's 388.
                atom_feats.append(feats["ref_charge"].unsqueeze(-1))
                atom_feats.append(feats["ref_chirality"].unsqueeze(-1))
                atom_feats.append(feats["ref_hybridization"].unsqueeze(-1))
            if self.use_atom_backbone_feat:
                atom_feats.append(feats["atom_backbone_feat"])
            if self.use_residue_feats_atoms:
                res_feats = torch.cat(
                    [
                        feats["res_type"],
                        feats["modified"].unsqueeze(-1),
                        one_hot(feats["mol_type"], num_classes=4).float(),
                    ],
                    dim=-1,
                )
                atom_res_feats = _one_hot_gather(
                    feats["atom_to_token"], res_feats, cache=cache, cache_key="atom_to_token_idx"
                )
                atom_feats.append(atom_res_feats)

            atom_feats = torch.cat(atom_feats, dim=-1)

            c = self.embed_atom_features(atom_feats)
            q = c
            if self.structure_prediction:
                # run only in structure model not in initial encoding
                s_to_c = self.s_to_c_trans(s_trunk.float())
                s_to_c = _one_hot_gather(
                    feats["atom_to_token"], s_to_c, cache=cache, cache_key="atom_to_token_idx"
                )
                c = c + s_to_c.to(c)
        return q, c

    def forward(
        self,
        feats,
        s_trunk=None,  # Float['bm n ts'],
        z=None,  # Float['bm n n tz'],
        z_to_p=None,  # Float['bm n n az'], `z_to_p_trans(z)` already applied
    ):
        # `z` reaches this module through `z_to_p_trans` and nowhere else, so a caller that
        # already has the projection can hand it over and keep the pair tensor where it is.
        with torch.autocast("cuda", enabled=False):
            q, c = self.single(feats, s_trunk)
            to_keys, K, W, H, d, d_norm, v = self.windows(feats)
            B = c.shape[0]

            p = self.embed_atompair_ref_pos(d) * v
            p = p + self.embed_atompair_ref_dist(d_norm) * v
            p = p + self.embed_atompair_mask(v) * v

            if self.structure_prediction:
                atom_to_token = feats["atom_to_token"].float()  # Long['b m n'],
                if z_to_p is None:
                    z_to_p = self.z_to_p_trans(z.float())
                z_to_p = pair_to_atom_windows(z_to_p, atom_to_token, to_keys, K, W, H)
                p = p + z_to_p.to(p)

            p = p + self.c_to_p_trans_q(c.view(B, K, W, 1, c.shape[-1]))
            p = p + self.c_to_p_trans_k(to_keys(c).view(B, K, 1, H, c.shape[-1]))
            p = p + self.p_mlp(p)
        return q, c, p, to_keys


class AtomAttentionEncoder(Module):
    def __init__(
        self,
        atom_s,
        token_s,
        atoms_per_window_queries,
        atoms_per_window_keys,
        atom_encoder_depth=3,
        atom_encoder_heads=4,
        structure_prediction=True,
        activation_checkpointing=False,
        transformer_post_layer_norm=False,
    ):
        super().__init__()

        self.structure_prediction = structure_prediction
        if structure_prediction:
            self.r_to_q_trans = LinearNoBias(3, atom_s)
            init.final_init_(self.r_to_q_trans.weight)

        self.atom_encoder = AtomTransformer(
            dim=atom_s,
            dim_single_cond=atom_s,
            attn_window_queries=atoms_per_window_queries,
            attn_window_keys=atoms_per_window_keys,
            depth=atom_encoder_depth,
            heads=atom_encoder_heads,
            activation_checkpointing=activation_checkpointing,
            post_layer_norm=transformer_post_layer_norm,
        )

        self.atom_to_token_trans = nn.Sequential(
            LinearNoBias(atom_s, 2 * token_s if structure_prediction else token_s),
            nn.ReLU(),
        )

    def forward(
        self,
        feats,
        q,
        c,
        atom_enc_bias,
        to_keys,
        r=None,  # Float['bm m 3'],
        multiplicity=1,
    ):
        B, N, _ = feats["ref_pos"].shape
        atom_mask = feats["atom_pad_mask"].bool()  # Bool['b m'],

        if self.structure_prediction:
            # only here the multiplicity kicks in because we use the different positions r
            q = q.repeat_interleave(multiplicity, 0)
            r_to_q = self.r_to_q_trans(r)
            q = q + r_to_q

        c = c.repeat_interleave(multiplicity, 0)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        q = self.atom_encoder(
            q=q,
            mask=atom_mask,
            c=c,
            bias=atom_enc_bias,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )

        with torch.autocast("cuda", enabled=False):
            q_to_a = self.atom_to_token_trans(q).float()
            atom_to_token = feats["atom_to_token"].float()
            atom_to_token = atom_to_token.repeat_interleave(multiplicity, 0)
            atom_to_token_mean = atom_to_token / (
                atom_to_token.sum(dim=1, keepdim=True) + 1e-6
            )
            a = torch.bmm(atom_to_token_mean.transpose(1, 2), q_to_a)

        a = a.to(q)

        return a, q, c, to_keys


class AtomAttentionDecoder(Module):
    """Algorithm 6."""

    def __init__(
        self,
        atom_s,
        token_s,
        attn_window_queries,
        attn_window_keys,
        atom_decoder_depth=3,
        atom_decoder_heads=4,
        activation_checkpointing=False,
        transformer_post_layer_norm=False,
    ):
        super().__init__()

        self.a_to_q_trans = LinearNoBias(2 * token_s, atom_s)
        init.final_init_(self.a_to_q_trans.weight)

        self.atom_decoder = AtomTransformer(
            dim=atom_s,
            dim_single_cond=atom_s,
            attn_window_queries=attn_window_queries,
            attn_window_keys=attn_window_keys,
            depth=atom_decoder_depth,
            heads=atom_decoder_heads,
            activation_checkpointing=activation_checkpointing,
            post_layer_norm=transformer_post_layer_norm,
        )

        if transformer_post_layer_norm:
            self.atom_feat_to_atom_pos_update = LinearNoBias(atom_s, 3)
            init.final_init_(self.atom_feat_to_atom_pos_update.weight)
        else:
            self.atom_feat_to_atom_pos_update = nn.Sequential(
                nn.LayerNorm(atom_s), LinearNoBias(atom_s, 3)
            )
            init.final_init_(self.atom_feat_to_atom_pos_update[1].weight)

    def forward(
        self,
        a,  # Float['bm n 2ts'],
        q,  # Float['bm m as'],
        c,  # Float['bm m as'],
        atom_dec_bias,  # Float['bm m m az'],
        feats,
        to_keys,
        multiplicity=1,
    ):
        with torch.autocast("cuda", enabled=False):
            atom_to_token = feats["atom_to_token"].float()
            atom_to_token = atom_to_token.repeat_interleave(multiplicity, 0)

            a_to_q = self.a_to_q_trans(a.float())
            a_to_q = torch.bmm(atom_to_token, a_to_q)

        q = q + a_to_q.to(q)
        atom_mask = feats["atom_pad_mask"]  # Bool['b m'],
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        q = self.atom_decoder(
            q=q,
            mask=atom_mask,
            c=c,
            bias=atom_dec_bias,
            multiplicity=multiplicity,
            to_keys=to_keys,
        )

        r_update = self.atom_feat_to_atom_pos_update(q)
        return r_update

# ---- transformersv2.py ----

# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang


class AdaLN(Module):
    """Algorithm 26"""

    def __init__(self, dim, dim_single_cond):
        super().__init__()
        self.a_norm = nn.LayerNorm(dim, elementwise_affine=False, bias=False)
        self.s_norm = nn.LayerNorm(dim_single_cond, bias=False)
        self.s_scale = nn.Linear(dim_single_cond, dim)
        self.s_bias = LinearNoBias(dim_single_cond, dim)

    def forward(self, a, s):
        a = self.a_norm(a)
        s = self.s_norm(s)
        a = F.sigmoid(self.s_scale(s)) * a + self.s_bias(s)
        return a


class ConditionedTransitionBlock(Module):
    """Algorithm 25"""

    def __init__(self, dim_single, dim_single_cond, expansion_factor=2):
        super().__init__()

        self.adaln = AdaLN(dim_single, dim_single_cond)

        dim_inner = int(dim_single * expansion_factor)
        self.swish_gate = Sequential(
            LinearNoBias(dim_single, dim_inner * 2),
            SwiGLU(),
        )
        self.a_to_b = LinearNoBias(dim_single, dim_inner)
        self.b_to_a = LinearNoBias(dim_inner, dim_single)

        output_projection_linear = Linear(dim_single_cond, dim_single)
        nn.init.zeros_(output_projection_linear.weight)
        nn.init.constant_(output_projection_linear.bias, -2.0)

        self.output_projection = nn.Sequential(output_projection_linear, nn.Sigmoid())

    def forward(
        self,
        a,  # Float['... d']
        s,
    ):  # -> Float['... d']:
        a = self.adaln(a, s)
        b = self.swish_gate(a) * self.a_to_b(a)
        a = self.output_projection(s) * self.b_to_a(b)

        return a


class DiffusionTransformer(Module):
    """Algorithm 23"""

    def __init__(
        self,
        depth,
        heads,
        dim=384,
        dim_single_cond=None,
        pair_bias_attn=True,
        activation_checkpointing=False,
        post_layer_norm=False,
    ):
        super().__init__()
        self.activation_checkpointing = activation_checkpointing
        dim_single_cond = default(dim_single_cond, dim)
        self.pair_bias_attn = pair_bias_attn

        self.layers = ModuleList()
        for _ in range(depth):
            self.layers.append(
                DiffusionTransformerLayer(
                    heads,
                    dim,
                    dim_single_cond,
                    post_layer_norm,
                )
            )

    def forward(
        self,
        a,  # Float['bm n d'],
        s,  # Float['bm n ds'],
        bias=None,  # Float['b n n dp']
        mask=None,  # Bool['b n'] | None = None
        to_keys=None,
        multiplicity=1,
    ):
        if self.pair_bias_attn:
            B, N, M, D = bias.shape
            L = len(self.layers)
            bias = bias.view(B, N, M, L, D // L)

        for i, layer in enumerate(self.layers):
            if self.pair_bias_attn:
                bias_l = bias[:, :, :, i]
            else:
                bias_l = None

            if self.activation_checkpointing and self.training:
                a = torch.utils.checkpoint.checkpoint(
                    layer,
                    a,
                    s,
                    bias_l,
                    mask,
                    to_keys,
                    multiplicity,
                )

            else:
                a = layer(
                    a,  # Float['bm n d'],
                    s,  # Float['bm n ds'],
                    bias_l,  # Float['b n n dp']
                    mask,  # Bool['b n'] | None = None
                    to_keys,
                    multiplicity,
                )
        return a


class DiffusionTransformerLayer(Module):
    """Algorithm 23"""

    def __init__(
        self,
        heads,
        dim=384,
        dim_single_cond=None,
        post_layer_norm=False,
    ):
        super().__init__()

        dim_single_cond = default(dim_single_cond, dim)

        self.adaln = AdaLN(dim, dim_single_cond)
        self.pair_bias_attn = AttentionPairBias(
            c_s=dim, num_heads=heads, compute_pair_bias=False
        )

        self.output_projection_linear = Linear(dim_single_cond, dim)
        nn.init.zeros_(self.output_projection_linear.weight)
        nn.init.constant_(self.output_projection_linear.bias, -2.0)

        self.output_projection = nn.Sequential(
            self.output_projection_linear, nn.Sigmoid()
        )
        self.transition = ConditionedTransitionBlock(
            dim_single=dim, dim_single_cond=dim_single_cond
        )

        if post_layer_norm:
            self.post_lnorm = nn.LayerNorm(dim)
        else:
            self.post_lnorm = nn.Identity()

    def forward(
        self,
        a,  # Float['bm n d'],
        s,  # Float['bm n ds'],
        bias=None,  # Float['b n n dp']
        mask=None,  # Bool['b n'] | None = None
        to_keys=None,
        multiplicity=1,
    ):
        b = self.adaln(a, s)

        k_in = b
        if to_keys is not None:
            k_in = to_keys(b)
            mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)

        if self.pair_bias_attn:
            b = self.pair_bias_attn(
                s=b,
                z=bias,
                mask=mask,
                multiplicity=multiplicity,
                k_in=k_in,
            )
        else:
            b = self.no_pair_bias_attn(s=b, mask=mask, k_in=k_in)

        b = self.output_projection(s) * b

        a = a + b
        a = a + self.transition(a, s)

        a = self.post_lnorm(a)
        return a


class AtomTransformer(Module):
    """Algorithm 7"""

    def __init__(
        self,
        attn_window_queries,
        attn_window_keys,
        **diffusion_transformer_kwargs,
    ):
        super().__init__()
        self.attn_window_queries = attn_window_queries
        self.attn_window_keys = attn_window_keys
        self.diffusion_transformer = DiffusionTransformer(
            **diffusion_transformer_kwargs
        )

    def forward(
        self,
        q,  # Float['b m d'],
        c,  # Float['b m ds'],
        bias,  # Float['b m m dp']
        to_keys,
        mask,  # Bool['b m'] | None = None
        multiplicity=1,
    ):
        W = self.attn_window_queries
        H = self.attn_window_keys

        B, N, D = q.shape
        NW = N // W

        # reshape tokens
        q = q.view((B * NW, W, -1))
        c = c.view((B * NW, W, -1))
        mask = mask.view(B * NW, W)
        bias = bias.repeat_interleave(multiplicity, 0)
        bias = bias.view((bias.shape[0] * NW, W, H, -1))

        to_keys_new = lambda x: to_keys(x.view(B, NW * W, -1)).view(B * NW, H, -1)

        # main transformer
        q = self.diffusion_transformer(
            a=q,
            s=c,
            bias=bias,
            mask=mask.float(),
            multiplicity=1, # bias term already expanded with multiplicity
            to_keys=to_keys_new,
        )

        q = q.view((B, NW * W, D))
        return q

# ---- trunkv2.py ----


class ContactConditioning(nn.Module):
    def __init__(self, token_z: int, cutoff_min: float, cutoff_max: float):
        super().__init__()

        self.fourier_embedding = FourierEmbedding(token_z)
        self.encoder = nn.Linear(
            token_z + len(const.contact_conditioning_info) - 1, token_z
        )
        self.encoding_unspecified = nn.Parameter(torch.zeros(token_z))
        self.encoding_unselected = nn.Parameter(torch.zeros(token_z))
        self.cutoff_min = cutoff_min
        self.cutoff_max = cutoff_max

    def forward(self, feats):
        assert const.contact_conditioning_info["UNSPECIFIED"] == 0
        assert const.contact_conditioning_info["UNSELECTED"] == 1
        contact_conditioning = feats["contact_conditioning"][:, :, :, 2:]
        contact_threshold = feats["contact_threshold"]
        contact_threshold_normalized = (contact_threshold - self.cutoff_min) / (
            self.cutoff_max - self.cutoff_min
        )
        contact_threshold_fourier = self.fourier_embedding(
            contact_threshold_normalized.flatten()
        ).reshape(contact_threshold_normalized.shape + (-1,))

        contact_conditioning = torch.cat(
            [
                contact_conditioning,
                contact_threshold_normalized.unsqueeze(-1),
                contact_threshold_fourier,
            ],
            dim=-1,
        )
        contact_conditioning = self.encoder(contact_conditioning)

        contact_conditioning = (
            contact_conditioning
            * (
                1
                - feats["contact_conditioning"][:, :, :, 0:2].sum(dim=-1, keepdim=True)
            )
            + self.encoding_unspecified * feats["contact_conditioning"][:, :, :, 0:1]
            + self.encoding_unselected * feats["contact_conditioning"][:, :, :, 1:2]
        )
        return contact_conditioning


class InputEmbedder(nn.Module):
    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        atoms_per_window_queries: int,
        atoms_per_window_keys: int,
        atom_feature_dim: int,
        atom_encoder_depth: int,
        atom_encoder_heads: int,
        activation_checkpointing: bool = False,
        add_method_conditioning: bool = False,
        add_modified_flag: bool = False,
        add_cyclic_flag: bool = False,
        add_mol_type_feat: bool = False,
        use_no_atom_char: bool = False,
        use_atom_backbone_feat: bool = False,
        use_residue_feats_atoms: bool = False,
        add_additional_atom_features: bool = False,
        use_msa_profile: bool = True,
    ) -> None:
        """Initialize the input embedder.

        Parameters
        ----------
        atom_s : int
            The atom embedding size.
        atom_z : int
            The atom pairwise embedding size.
        token_s : int
            The token embedding size.

        """
        super().__init__()
        self.token_s = token_s
        self.add_method_conditioning = add_method_conditioning
        self.add_modified_flag = add_modified_flag
        self.add_cyclic_flag = add_cyclic_flag
        self.add_mol_type_feat = add_mol_type_feat
        self.use_msa_profile = use_msa_profile

        self.atom_encoder = AtomEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            structure_prediction=False,
            use_no_atom_char=use_no_atom_char,
            use_atom_backbone_feat=use_atom_backbone_feat,
            use_residue_feats_atoms=use_residue_feats_atoms,
            add_additional_atom_features=add_additional_atom_features,
        )

        self.atom_enc_proj_z = nn.Sequential(
            nn.LayerNorm(atom_z),
            nn.Linear(atom_z, atom_encoder_depth * atom_encoder_heads, bias=False),
        )

        self.atom_attention_encoder = AtomAttentionEncoder(
            atom_s=atom_s,
            token_s=token_s,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=atom_encoder_depth,
            atom_encoder_heads=atom_encoder_heads,
            structure_prediction=False,
            activation_checkpointing=activation_checkpointing,
        )

        self.res_type_encoding = nn.Linear(const.num_tokens, token_s, bias=False)
        if use_msa_profile:
            self.msa_profile_encoding = nn.Linear(
                const.num_tokens + 1, token_s, bias=False
            )

        if add_method_conditioning:
            self.method_conditioning_init = nn.Embedding(
                const.num_method_types, token_s
            )
            self.method_conditioning_init.weight.data.fill_(0)
        if add_modified_flag:
            self.modified_conditioning_init = nn.Embedding(2, token_s)
            self.modified_conditioning_init.weight.data.fill_(0)
        if add_cyclic_flag:
            self.cyclic_conditioning_init = nn.Linear(1, token_s, bias=False)
            self.cyclic_conditioning_init.weight.data.fill_(0)
        if add_mol_type_feat:
            self.mol_type_conditioning_init = nn.Embedding(
                len(const.chain_type_ids), token_s
            )
            self.mol_type_conditioning_init.weight.data.fill_(0)

    def forward(self, feats: dict[str, Tensor], affinity: bool = False, atom_dev=None, fold_cache=None) -> Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        feats : dict[str, Tensor]
            Input features
        atom_dev : tenstorrent.InputAtomEncoderDevice, optional
            Runs the atom encoder on the card (``ie_dev``) instead of the host.

        Returns
        -------
        Tensor
            The embedded tokens.

        """
        # Load relevant features
        res_type = feats["res_type"].float()
        if self.use_msa_profile:
            if affinity:
                profile = feats["profile_affinity"]
                deletion_mean = feats["deletion_mean_affinity"].unsqueeze(-1)
            else:
                profile = feats["profile"]
                deletion_mean = feats["deletion_mean"].unsqueeze(-1)

        # Compute input embedding
        if fold_cache is not None and "_precomputed_atom_a" in fold_cache:
            a = fold_cache.pop("_precomputed_atom_a")
        elif atom_dev is not None:
            a = atom_dev(feats, fold_cache=fold_cache)
        else:
            q, c, p, to_keys = self.atom_encoder(feats)
            atom_enc_bias = self.atom_enc_proj_z(p)
            a, _, _, _ = self.atom_attention_encoder(
                feats=feats,
                q=q,
                c=c,
                atom_enc_bias=atom_enc_bias,
                to_keys=to_keys,
            )

        s = a + self.res_type_encoding(res_type)
        if self.use_msa_profile:
            s = s + self.msa_profile_encoding(
                torch.cat([profile, deletion_mean], dim=-1)
            )

        if self.add_method_conditioning:
            s = s + self.method_conditioning_init(feats["method_feature"])
        if self.add_modified_flag:
            s = s + self.modified_conditioning_init(feats["modified"])
        if self.add_cyclic_flag:
            cyclic = feats["cyclic_period"].clamp(max=1.0).unsqueeze(-1)
            s = s + self.cyclic_conditioning_init(cyclic)
        if self.add_mol_type_feat:
            s = s + self.mol_type_conditioning_init(feats["mol_type"])

        return s


class TemplateModule(nn.Module):
    """Template module."""

    def __init__(
        self,
        token_z: int,
        template_dim: int,
        template_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
        min_dist: float = 3.25,
        max_dist: float = 50.75,
        num_bins: int = 38,
        **kwargs,
    ) -> None:
        """Initialize the template module.

        Parameters
        ----------
        token_z : int
            The token pairwise embedding size.

        """
        super().__init__()
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.num_bins = num_bins
        self.relu = nn.ReLU()
        self.z_norm = nn.LayerNorm(token_z)
        self.v_norm = nn.LayerNorm(template_dim)
        self.z_proj = nn.Linear(token_z, template_dim, bias=False)
        self.a_proj = nn.Linear(
            const.num_tokens * 2 + num_bins + 5,
            template_dim,
            bias=False,
        )
        self.u_proj = nn.Linear(template_dim, token_z, bias=False)
        _, _, PairformerNoSeqModule_, _ = _get_pytorch_modules()
        self.pairformer = PairformerNoSeqModule_(
            template_dim,
            num_blocks=template_blocks,
            dropout=dropout,
            pairwise_head_width=pairwise_head_width,
            pairwise_num_heads=pairwise_num_heads,
            post_layer_norm=post_layer_norm,
            activation_checkpointing=activation_checkpointing,
        )

    def forward(
        self,
        z: Tensor,
        feats: dict[str, Tensor],
        pair_mask: Tensor,
        use_kernels: bool = False,
    ) -> Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        z : Tensor
            The pairwise embeddings
        feats : dict[str, Tensor]
            Input features
        pair_mask : Tensor
            The pair mask

        Returns
        -------
        Tensor
            The updated pairwise embeddings.

        """
        # Load relevant features
        asym_id = feats["asym_id"]
        res_type = feats["template_restype"]
        frame_rot = feats["template_frame_rot"]
        frame_t = feats["template_frame_t"]
        frame_mask = feats["template_mask_frame"]
        cb_coords = feats["template_cb"]
        ca_coords = feats["template_ca"]
        cb_mask = feats["template_mask_cb"]
        template_mask = feats["template_mask"].any(dim=2).float()
        num_templates = template_mask.sum(dim=1)
        num_templates = num_templates.clamp(min=1)

        # Compute pairwise masks
        b_cb_mask = cb_mask[:, :, :, None] * cb_mask[:, :, None, :]
        b_frame_mask = frame_mask[:, :, :, None] * frame_mask[:, :, None, :]

        b_cb_mask = b_cb_mask[..., None]
        b_frame_mask = b_frame_mask[..., None]

        # Compute asym mask, template features only attend within the same chain
        B, T = res_type.shape[:2]  # noqa: N806
        asym_mask = (asym_id[:, :, None] == asym_id[:, None, :]).float()
        asym_mask = asym_mask[:, None].expand(-1, T, -1, -1)

        # Compute template features
        with torch.autocast(device_type="cuda", enabled=False):
            # Compute distogram
            cb_dists = torch.cdist(cb_coords, cb_coords)
            boundaries = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1)
            boundaries = boundaries.to(cb_dists.device)
            distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
            distogram = one_hot(distogram, num_classes=self.num_bins)

            # Compute unit vector in each frame
            frame_rot = frame_rot.unsqueeze(2).transpose(-1, -2)
            frame_t = frame_t.unsqueeze(2).unsqueeze(-1)
            ca_coords = ca_coords.unsqueeze(3).unsqueeze(-1)
            vector = torch.matmul(frame_rot, (ca_coords - frame_t))
            norm = torch.norm(vector, dim=-1, keepdim=True)
            unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
            unit_vector = unit_vector.squeeze(-1)

            # Concatenate input features
            a_tij = [distogram, b_cb_mask, unit_vector, b_frame_mask]
            a_tij = torch.cat(a_tij, dim=-1)
            a_tij = a_tij * asym_mask.unsqueeze(-1)

            res_type_i = res_type[:, :, :, None]
            res_type_j = res_type[:, :, None, :]
            res_type_i = res_type_i.expand(-1, -1, -1, res_type.size(2), -1)
            res_type_j = res_type_j.expand(-1, -1, res_type.size(2), -1, -1)
            a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
            a_tij = self.a_proj(a_tij)

        # Expand mask
        pair_mask = pair_mask[:, None].expand(-1, T, -1, -1)
        pair_mask = pair_mask.reshape(B * T, *pair_mask.shape[2:])

        # Compute input projections
        v = self.z_proj(self.z_norm(z[:, None])) + a_tij
        v = v.view(B * T, *v.shape[2:])
        v = v + self.pairformer(v, pair_mask, use_kernels=use_kernels)
        v = self.v_norm(v)
        v = v.view(B, T, *v.shape[1:])

        # Aggregate templates
        template_mask = template_mask[:, :, None, None, None]
        num_templates = num_templates[:, None, None, None]
        u = (v * template_mask).sum(dim=1) / num_templates.to(v)

        # Compute output projection
        u = self.u_proj(self.relu(u))
        return u


class BFactorModule(nn.Module):
    """BFactor Module."""

    def __init__(self, token_s: int, num_bins: int) -> None:
        """Initialize the bfactor module.

        Parameters
        ----------
        token_s : int
            The token embedding size.

        """
        super().__init__()
        self.bfactor = nn.Linear(token_s, num_bins)
        self.num_bins = num_bins

    def forward(self, s: Tensor) -> Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        s : Tensor
            The sequence embeddings

        Returns
        -------
        Tensor
            The predicted bfactor histogram.

        """
        return self.bfactor(s)


class DistogramModule(nn.Module):
    """Distogram Module."""

    def __init__(self, token_z: int, num_bins: int, num_distograms: int = 1) -> None:
        """Initialize the distogram module.

        Parameters
        ----------
        token_z : int
            The token pairwise embedding size.

        """
        super().__init__()
        self.distogram = nn.Linear(token_z, num_distograms * num_bins)
        self.num_distograms = num_distograms
        self.num_bins = num_bins

    def forward(self, z: Tensor) -> Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        z : Tensor
            The pairwise embeddings

        Returns
        -------
        Tensor
            The predicted distogram.

        """
        z = z + z.transpose(1, 2)
        return self.distogram(z).reshape(
            z.shape[0], z.shape[1], z.shape[2], self.num_distograms, self.num_bins
        )

# ---- diffusion_conditioning.py ----


class DiffusionConditioning(Module):
    def __init__(
        self,
        token_s: int,
        token_z: int,
        atom_s: int,
        atom_z: int,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        atom_encoder_depth: int = 3,
        atom_encoder_heads: int = 4,
        token_transformer_depth: int = 24,
        token_transformer_heads: int = 8,
        atom_decoder_depth: int = 3,
        atom_decoder_heads: int = 4,
        atom_feature_dim: int = 128,
        conditioning_transition_layers: int = 2,
        use_no_atom_char: bool = False,
        use_atom_backbone_feat: bool = False,
        use_residue_feats_atoms: bool = False,
    ) -> None:
        super().__init__()

        self.pairwise_conditioner = PairwiseConditioning(
            token_z=token_z,
            dim_token_rel_pos_feats=token_z,
            num_transitions=conditioning_transition_layers,
        )

        self.atom_encoder = AtomEncoder(
            atom_s=atom_s,
            atom_z=atom_z,
            token_s=token_s,
            token_z=token_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_feature_dim=atom_feature_dim,
            structure_prediction=True,
            use_no_atom_char=use_no_atom_char,
            use_atom_backbone_feat=use_atom_backbone_feat,
            use_residue_feats_atoms=use_residue_feats_atoms,
        )

        self.atom_enc_proj_z = nn.ModuleList()
        for _ in range(atom_encoder_depth):
            self.atom_enc_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(atom_z),
                    nn.Linear(atom_z, atom_encoder_heads, bias=False),
                )
            )

        self.atom_dec_proj_z = nn.ModuleList()
        for _ in range(atom_decoder_depth):
            self.atom_dec_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(atom_z),
                    nn.Linear(atom_z, atom_decoder_heads, bias=False),
                )
            )

        self.token_trans_proj_z = nn.ModuleList()
        for _ in range(token_transformer_depth):
            self.token_trans_proj_z.append(
                nn.Sequential(
                    nn.LayerNorm(token_z),
                    nn.Linear(token_z, token_transformer_heads, bias=False),
                )
            )

    def forward(
        self,
        s_trunk,  # Float['b n ts']
        z_trunk,  # Float['b n n tz']
        relative_position_encoding,  # Float['b n n tz']
        feats,
    ):
        z = self.pairwise_conditioner(
            z_trunk,
            relative_position_encoding,
        )

        q, c, p, to_keys = self.atom_encoder(
            feats=feats,
            s_trunk=s_trunk,  # Float['b n ts'],
            z=z,  # Float['b n n tz'],
        )

        atom_enc_bias = _bias_stack(self.atom_enc_proj_z, p)
        atom_dec_bias = _bias_stack(self.atom_dec_proj_z, p)
        token_trans_bias = _bias_stack(self.token_trans_proj_z, z)

        return q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias

    def forward_atoms(self, s_trunk, z_to_p, feats, pair_dev=None, fold_cache=None):
        """The atom track of ``forward``, with the pair track already done on the device.

        ``tenstorrent.PairConditioningDevice`` produces ``z_to_p`` and the token bias; this is
        the rest, and it is the only part of the conditioning that is not a channel map over the
        pair tensor. With ``pair_dev`` (``tenstorrent.AtomPairDevice``) ``z_to_p`` is still on the
        card and the atom-pair tensor and both bias stacks are built there too.
        """
        if pair_dev is not None:
            q, c = self.atom_encoder.single(feats, s_trunk, cache=fold_cache)
            enc, dec, to_keys = pair_dev(self.atom_encoder, feats, c, z_to_p, fold_cache=fold_cache)
            return q, c, to_keys, enc, dec
        q, c, p, to_keys = self.atom_encoder(
            feats=feats, s_trunk=s_trunk, z_to_p=z_to_p,
        )
        return (q, c, to_keys,
                _bias_stack(self.atom_enc_proj_z, p), _bias_stack(self.atom_dec_proj_z, p))

# ---- diffusionv2.py ----

# started from code from https://github.com/lucidrains/alphafold3-pytorch, MIT License, Copyright (c) 2024 Phil Wang


class ConfidenceHeads(nn.Module):
    def __init__(
        self,
        token_s,
        token_z,
        num_plddt_bins=50,
        num_pde_bins=64,
        num_pae_bins=64,
        token_level_confidence=True,
        use_separate_heads: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.max_num_atoms_per_token = 23
        self.token_level_confidence = token_level_confidence
        self.use_separate_heads = use_separate_heads

        if self.use_separate_heads:
            self.to_pae_intra_logits = LinearNoBias(token_z, num_pae_bins)
            self.to_pae_inter_logits = LinearNoBias(token_z, num_pae_bins)
        else:
            self.to_pae_logits = LinearNoBias(token_z, num_pae_bins)

        if self.use_separate_heads:
            self.to_pde_intra_logits = LinearNoBias(token_z, num_pde_bins)
            self.to_pde_inter_logits = LinearNoBias(token_z, num_pde_bins)
        else:
            self.to_pde_logits = LinearNoBias(token_z, num_pde_bins)

        if self.token_level_confidence:
            self.to_plddt_logits = LinearNoBias(token_s, num_plddt_bins)
            self.to_resolved_logits = LinearNoBias(token_s, 2)
        else:
            self.to_plddt_logits = LinearNoBias(
                token_s, num_plddt_bins * self.max_num_atoms_per_token
            )
            self.to_resolved_logits = LinearNoBias(
                token_s, 2 * self.max_num_atoms_per_token
            )

    def forward(
        self,
        s,  # Float['b n ts']
        z,  # Float['b n n tz']
        x_pred,  # Float['bm m 3']
        d,
        feats,
        pred_distogram_logits,
        multiplicity=1,
        pair_dev=None,
        fold_cache=None,
    ):
        # `pair_dev` is {"pae", "pde", "tm"} already reduced over the bins by
        # `tenstorrent.ConfidenceHeadsDevice`, which ran the four projections where the
        # pairformer left z. Nothing here reads the logits themselves, so on that path they are
        # never materialised and `out_dict` does not carry them.
        pae_logits = pde_logits = None
        if pair_dev is None:
            if self.use_separate_heads:
                asym_id_token = feats["asym_id"]
                is_same_chain = asym_id_token.unsqueeze(-1) == asym_id_token.unsqueeze(-2)
                is_different_chain = ~is_same_chain

                pae_intra_logits = self.to_pae_intra_logits(z)
                pae_intra_logits = pae_intra_logits * is_same_chain.float().unsqueeze(-1)

                pae_inter_logits = self.to_pae_inter_logits(z)
                pae_inter_logits = pae_inter_logits * is_different_chain.float().unsqueeze(
                    -1
                )

                pae_logits = pae_inter_logits + pae_intra_logits

                pde_intra_logits = self.to_pde_intra_logits(z + z.transpose(1, 2))
                pde_intra_logits = pde_intra_logits * is_same_chain.float().unsqueeze(-1)

                pde_inter_logits = self.to_pde_inter_logits(z + z.transpose(1, 2))
                pde_inter_logits = pde_inter_logits * is_different_chain.float().unsqueeze(
                    -1
                )

                pde_logits = pde_inter_logits + pde_intra_logits
            else:
                pae_logits = self.to_pae_logits(z)
                pde_logits = self.to_pde_logits(z + z.transpose(1, 2))
        resolved_logits = self.to_resolved_logits(s)
        plddt_logits = self.to_plddt_logits(s)

        ligand_weight = 20
        non_interface_weight = 1
        interface_weight = 10

        token_type = feats["mol_type"]
        token_type = token_type.repeat_interleave(multiplicity, 0)
        is_ligand_token = (token_type == const.chain_type_ids["NONPOLYMER"]).float()

        if self.token_level_confidence:
            plddt = compute_aggregated_metric(plddt_logits)
            token_pad_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
            complex_plddt = (plddt * token_pad_mask).sum(dim=-1) / token_pad_mask.sum(
                dim=-1
            )

            is_contact = (d < 8).float()
            is_different_chain = (
                feats["asym_id"].unsqueeze(-1) != feats["asym_id"].unsqueeze(-2)
            ).float()
            is_different_chain = is_different_chain.repeat_interleave(multiplicity, 0)
            token_interface_mask = torch.max(
                is_contact * is_different_chain * (1 - is_ligand_token).unsqueeze(-1),
                dim=-1,
            ).values
            token_non_interface_mask = (1 - token_interface_mask) * (
                1 - is_ligand_token
            )
            iplddt_weight = (
                is_ligand_token * ligand_weight
                + token_interface_mask * interface_weight
                + token_non_interface_mask * non_interface_weight
            )
            complex_iplddt = (plddt * token_pad_mask * iplddt_weight).sum(
                dim=-1
            ) / torch.sum(token_pad_mask * iplddt_weight, dim=-1)

        else:
            # token to atom conversion for resolved logits
            B, N, _ = resolved_logits.shape
            resolved_logits = resolved_logits.reshape(
                B, N, self.max_num_atoms_per_token, 2
            )

            arange_max_num_atoms = (
                torch.arange(self.max_num_atoms_per_token)
                .reshape(1, 1, -1)
                .to(resolved_logits.device)
            )
            max_num_atoms_mask = (
                feats["atom_to_token"].sum(1).unsqueeze(-1) > arange_max_num_atoms
            )
            resolved_logits = resolved_logits[:, max_num_atoms_mask.squeeze(0)]
            resolved_logits = pad(
                resolved_logits,
                (
                    0,
                    0,
                    0,
                    int(
                        feats["atom_pad_mask"].shape[1]
                        - feats["atom_pad_mask"].sum().item()
                    ),
                ),
                value=0,
            )
            plddt_logits = plddt_logits.reshape(B, N, self.max_num_atoms_per_token, -1)
            plddt_logits = plddt_logits[:, max_num_atoms_mask.squeeze(0)]
            plddt_logits = pad(
                plddt_logits,
                (
                    0,
                    0,
                    0,
                    int(
                        feats["atom_pad_mask"].shape[1]
                        - feats["atom_pad_mask"].sum().item()
                    ),
                ),
                value=0,
            )
            atom_pad_mask = feats["atom_pad_mask"].repeat_interleave(multiplicity, 0)
            plddt = compute_aggregated_metric(plddt_logits)

            complex_plddt = (plddt * atom_pad_mask).sum(dim=-1) / atom_pad_mask.sum(
                dim=-1
            )
            token_type = feats["mol_type"].float()
            chain_id_token = feats["asym_id"].float()
            atom_type = _one_hot_gather(
                feats["atom_to_token"], token_type.unsqueeze(-1),
                cache=fold_cache, cache_key="atom_to_token_idx",
            ).squeeze(-1)
            is_ligand_atom = (atom_type == const.chain_type_ids["NONPOLYMER"]).float()
            d_atom = torch.cdist(x_pred, x_pred)
            is_contact = (d_atom < 8).float()
            chain_id_atom = _one_hot_gather(
                feats["atom_to_token"], chain_id_token.unsqueeze(-1),
                cache=fold_cache, cache_key="atom_to_token_idx",
            ).squeeze(-1)
            is_different_chain = (
                chain_id_atom.unsqueeze(-1) != chain_id_atom.unsqueeze(-2)
            ).float()

            atom_interface_mask = torch.max(
                is_contact * is_different_chain * (1 - is_ligand_atom).unsqueeze(-1),
                dim=-1,
            ).values
            atom_non_interface_mask = (1 - atom_interface_mask) * (1 - is_ligand_atom)
            iplddt_weight = (
                is_ligand_atom * ligand_weight
                + atom_interface_mask * interface_weight
                + atom_non_interface_mask * non_interface_weight
            )

            complex_iplddt = (plddt * feats["atom_pad_mask"] * iplddt_weight).sum(
                dim=-1
            ) / torch.sum(feats["atom_pad_mask"] * iplddt_weight, dim=-1)

        # Compute the gPDE and giPDE
        pde = pair_dev["pde"] if pair_dev is not None else compute_aggregated_metric(
            pde_logits, end=32)
        if pair_dev is not None and "prob_contact" in pair_dev:
            prob_contact = (
                pair_dev["prob_contact"]
                if multiplicity == 1
                else pair_dev["prob_contact"].repeat_interleave(multiplicity, 0)
            )
        else:
            pred_distogram_prob = nn.functional.softmax(
                pred_distogram_logits, dim=-1
            ).repeat_interleave(multiplicity, 0)
            contacts = torch.zeros((1, 1, 1, 64), dtype=pred_distogram_prob.dtype).to(
                pred_distogram_prob.device
            )
            contacts[:, :, :, :20] = 1.0
            prob_contact = (pred_distogram_prob * contacts).sum(-1)
        token_pad_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
        token_pad_pair_mask = (
            token_pad_mask.unsqueeze(-1)
            * token_pad_mask.unsqueeze(-2)
            * (
                1
                - torch.eye(
                    token_pad_mask.shape[1], device=token_pad_mask.device
                ).unsqueeze(0)
            )
        )
        token_pair_mask = token_pad_pair_mask * prob_contact
        complex_pde = (pde * token_pair_mask).sum(dim=(1, 2)) / token_pair_mask.sum(
            dim=(1, 2)
        )
        asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
        token_interface_pair_mask = token_pair_mask * (
            asym_id.unsqueeze(-1) != asym_id.unsqueeze(-2)
        )
        complex_ipde = (pde * token_interface_pair_mask).sum(dim=(1, 2)) / (
            token_interface_pair_mask.sum(dim=(1, 2)) + 1e-5
        )
        out_dict = dict(
            plddt_logits=plddt_logits,
            resolved_logits=resolved_logits,
            pde=pde,
            plddt=plddt,
            complex_plddt=complex_plddt,
            complex_iplddt=complex_iplddt,
            complex_pde=complex_pde,
            complex_ipde=complex_ipde,
        )
        if pair_dev is None:
            out_dict["pde_logits"] = pde_logits
            out_dict["pae_logits"] = pae_logits
        out_dict["pae"] = pair_dev["pae"] if pair_dev is not None else (
            compute_aggregated_metric(pae_logits, end=32))

        try:
            ptm, iptm, ligand_iptm, protein_iptm, pair_chains_iptm = compute_ptms(
                pae_logits, x_pred, feats, multiplicity,
                tm_expected_value=None if pair_dev is None else pair_dev["tm"],
            )
            out_dict["ptm"] = ptm
            out_dict["iptm"] = iptm
            out_dict["ligand_iptm"] = ligand_iptm
            out_dict["protein_iptm"] = protein_iptm
            out_dict["pair_chains_iptm"] = pair_chains_iptm
        except Exception as e:
            print(f"Error in compute_ptms: {e}")
            out_dict["ptm"] = torch.zeros_like(complex_plddt)
            out_dict["iptm"] = torch.zeros_like(complex_plddt)
            out_dict["ligand_iptm"] = torch.zeros_like(complex_plddt)
            out_dict["protein_iptm"] = torch.zeros_like(complex_plddt)
            out_dict["pair_chains_iptm"] = torch.zeros_like(complex_plddt)

        return out_dict

# ---- affinity.py ----


class AffinityHeadsTransformer(nn.Module):
    def __init__(
        self,
        token_z,
        input_token_s,
        num_blocks,
        num_heads,
        activation_checkpointing,
        groups={},
        return_repr=False,
    ):
        super().__init__()
        self.return_repr = return_repr
        self.affinity_out_mlp = nn.Sequential(
            nn.Linear(token_z, token_z),
            nn.ReLU(),
            nn.Linear(token_z, input_token_s),
            nn.ReLU(),
        )

        self.to_affinity_pred_value = nn.Sequential(
            nn.Linear(input_token_s, input_token_s),
            nn.ReLU(),
            nn.Linear(input_token_s, input_token_s),
            nn.ReLU(),
            nn.Linear(input_token_s, 1),
        )

        self.to_affinity_pred_score = nn.Sequential(
            nn.Linear(input_token_s, input_token_s),
            nn.ReLU(),
            nn.Linear(input_token_s, input_token_s),
            nn.ReLU(),
            nn.Linear(input_token_s, 1),
        )
        self.to_affinity_logits_binary = nn.Linear(1, 1)

    def forward(
        self,
        z,
        feats,
        multiplicity=1,
    ):
        pad_token_mask = (
            feats["token_pad_mask"].repeat_interleave(multiplicity, 0).unsqueeze(-1)
        )
        rec_mask = (
            (feats["mol_type"] == 0).repeat_interleave(multiplicity, 0).unsqueeze(-1)
        )
        rec_mask = rec_mask * pad_token_mask
        lig_mask = (
            feats["affinity_token_mask"]
            .repeat_interleave(multiplicity, 0)
            .to(torch.bool)
            .unsqueeze(-1)
        ) * pad_token_mask
        cross_pair_mask = (
            lig_mask[:, :, None] * rec_mask[:, None, :]
            + rec_mask[:, :, None] * lig_mask[:, None, :]
            + (lig_mask[:, :, None] * lig_mask[:, None, :])
        ) * (
            1
            - torch.eye(lig_mask.shape[1], device=lig_mask.device)
            .unsqueeze(-1)
            .unsqueeze(0)
        )

        g = torch.sum(z * cross_pair_mask, dim=(1, 2)) / (
            torch.sum(cross_pair_mask, dim=(1, 2)) + 1e-7
        )

        g = self.affinity_out_mlp(g)

        affinity_pred_value = self.to_affinity_pred_value(g).reshape(-1, 1)
        affinity_pred_score = self.to_affinity_pred_score(g).reshape(-1, 1)
        affinity_logits_binary = self.to_affinity_logits_binary(
            affinity_pred_score
        ).reshape(-1, 1)
        out_dict = {
            "affinity_pred_value": affinity_pred_value,
            "affinity_logits_binary": affinity_logits_binary,
        }
        if self.return_repr:
            out_dict["affinity_repr"] = g
        return out_dict


# ---- diffusionv2 loss helpers ----


def smooth_lddt_loss(
    pred_coords,
    true_coords,
    is_nucleotide,
    coords_mask,
    nucleic_acid_cutoff: float = 30.0,
    other_cutoff: float = 15.0,
    multiplicity: int = 1,
):
    lddt = []
    for i in range(true_coords.shape[0]):
        true_dists = torch.cdist(true_coords[i], true_coords[i])
        is_nucleotide_i = is_nucleotide[i // multiplicity]
        coords_mask_i = coords_mask[i // multiplicity]
        is_nucleotide_pair = is_nucleotide_i.unsqueeze(-1).expand(
            -1, is_nucleotide_i.shape[-1]
        )
        mask = is_nucleotide_pair * (true_dists < nucleic_acid_cutoff).float()
        mask += (1 - is_nucleotide_pair) * (true_dists < other_cutoff).float()
        mask *= 1 - torch.eye(pred_coords.shape[1], device=pred_coords.device)
        mask *= coords_mask_i.unsqueeze(-1)
        mask *= coords_mask_i.unsqueeze(-2)

        valid_pairs = mask.nonzero()
        true_dists_i = true_dists[valid_pairs[:, 0], valid_pairs[:, 1]]
        pred_coords_i1 = pred_coords[i, valid_pairs[:, 0]]
        pred_coords_i2 = pred_coords[i, valid_pairs[:, 1]]
        pred_dists_i = F.pairwise_distance(pred_coords_i1, pred_coords_i2)
        dist_diff_i = torch.abs(true_dists_i - pred_dists_i)
        eps_i = (
            F.sigmoid(0.5 - dist_diff_i)
            + F.sigmoid(1.0 - dist_diff_i)
            + F.sigmoid(2.0 - dist_diff_i)
            + F.sigmoid(4.0 - dist_diff_i)
        ) / 4.0
        lddt_i = eps_i.sum() / (valid_pairs.shape[0] + 1e-5)
        lddt.append(lddt_i)

    return 1.0 - torch.stack(lddt, dim=0).mean(dim=0)


# LinearNoBias defined after Linear
LinearNoBias = partial(TorchLinear, bias=False)

# ============================================================================
# POTENTIALS & SCHEDULES (for steering/guidance)
# ============================================================================

class ParameterSchedule(ABC):
    def compute(self, t):
        raise NotImplementedError


class ExponentialInterpolation(ParameterSchedule):
    def __init__(self, start, end, alpha):
        self.start = start
        self.end = end
        self.alpha = alpha

    def compute(self, t):
        if self.alpha != 0:
            return self.start + (self.end - self.start) * (
                exp(self.alpha * t) - 1
            ) / (exp(self.alpha) - 1)
        else:
            return self.start + (self.end - self.start) * t


class PiecewiseStepFunction(ParameterSchedule):
    def __init__(self, thresholds, values):
        self.thresholds = thresholds
        self.values = values

    def compute(self, t):
        assert len(self.thresholds) > 0
        assert len(self.values) == len(self.thresholds) + 1

        idx = 0
        while idx < len(self.thresholds) and t > self.thresholds[idx]:
            idx += 1
        return self.values[idx]

# ---- potentials.py ----


class Potential(ABC):
    def __init__(
        self,
        parameters: Optional[
            Dict[str, Union[ParameterSchedule, float, int, bool]]
        ] = None,
    ):
        self.parameters = parameters

    def compute(self, coords, feats, parameters):
        index, args, com_args, ref_args, operator_args = self.compute_args(
            feats, parameters
        )

        if index.shape[1] == 0:
            return torch.zeros(coords.shape[:-2], device=coords.device)

        if com_args is not None:
            com_index, atom_pad_mask = com_args
            unpad_com_index = com_index[atom_pad_mask]
            unpad_coords = coords[..., atom_pad_mask, :]
            coords = torch.zeros(
                (*unpad_coords.shape[:-2], unpad_com_index.max() + 1, 3),
                device=coords.device,
            ).scatter_reduce(
                -2,
                unpad_com_index.unsqueeze(-1).expand_as(unpad_coords),
                unpad_coords,
                "mean",
            )
        else:
            com_index, atom_pad_mask = None, None

        if ref_args is not None:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = ref_args
            coords = coords[..., ref_atom_index, :]
        else:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = (
                None,
                None,
                None,
                None,
            )

        if operator_args is not None:
            negation_mask, union_index = operator_args
        else:
            negation_mask, union_index = None, None

        value = self.compute_variable(
            coords,
            index,
            ref_coords=ref_coords,
            ref_mask=ref_mask,
            compute_gradient=False,
        )
        energy = self.compute_function(
            value, *args, negation_mask=negation_mask, compute_derivative=False
        )

        if union_index is not None:
            neg_exp_energy = torch.exp(-1 * parameters["union_lambda"] * energy)
            Z = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(neg_exp_energy),
                neg_exp_energy,
                "sum",
            )
            softmax_energy = neg_exp_energy / Z[..., union_index]
            softmax_energy[Z[..., union_index] == 0] = 0
            return (energy * softmax_energy).sum(dim=-1)

        return energy.sum(dim=tuple(range(1, energy.dim())))

    def compute_gradient(self, coords, feats, parameters):
        index, args, com_args, ref_args, operator_args = self.compute_args(
            feats, parameters
        )
        if index.shape[1] == 0:
            return torch.zeros_like(coords)

        if com_args is not None:
            com_index, atom_pad_mask = com_args
            unpad_coords = coords[..., atom_pad_mask, :]
            unpad_com_index = com_index[atom_pad_mask]
            coords = torch.zeros(
                (*unpad_coords.shape[:-2], unpad_com_index.max() + 1, 3),
                device=coords.device,
            ).scatter_reduce(
                -2,
                unpad_com_index.unsqueeze(-1).expand_as(unpad_coords),
                unpad_coords,
                "mean",
            )
            com_counts = torch.bincount(com_index[atom_pad_mask])
        else:
            com_index, atom_pad_mask = None, None

        if ref_args is not None:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = ref_args
            coords = coords[..., ref_atom_index, :]
        else:
            ref_coords, ref_mask, ref_atom_index, ref_token_index = (
                None,
                None,
                None,
                None,
            )

        if operator_args is not None:
            negation_mask, union_index = operator_args
        else:
            negation_mask, union_index = None, None

        value, grad_value = self.compute_variable(
            coords,
            index,
            ref_coords=ref_coords,
            ref_mask=ref_mask,
            compute_gradient=True,
        )
        energy, dEnergy = self.compute_function(
            value, 
            *args, negation_mask=negation_mask, compute_derivative=True
        )
        if union_index is not None:
            neg_exp_energy = torch.exp(-1 * parameters["union_lambda"] * energy)
            Z = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(energy),
                neg_exp_energy,
                "sum",
            )
            softmax_energy = neg_exp_energy / Z[..., union_index]
            softmax_energy[Z[..., union_index] == 0] = 0
            f = torch.zeros(
                (*energy.shape[:-1], union_index.max() + 1), device=union_index.device
            ).scatter_reduce(
                -1,
                union_index.expand_as(energy),
                energy * softmax_energy,
                "sum",
            )
            dSoftmax = (
                dEnergy
                * softmax_energy
                * (1 + parameters["union_lambda"] * (energy - f[..., union_index]))
            )
            prod = dSoftmax.tile(grad_value.shape[-3]).unsqueeze(
                -1
            ) * grad_value.flatten(start_dim=-3, end_dim=-2)
            if prod.dim() > 3:
                prod = prod.sum(dim=list(range(1, prod.dim() - 2)))
            grad_atom = torch.zeros_like(coords).scatter_reduce(
                -2,
                index.flatten(start_dim=0, end_dim=1)
                .unsqueeze(-1)
                .expand((*coords.shape[:-2], -1, 3)),
                prod,
                "sum",
            )
        else:
            prod = dEnergy.tile(grad_value.shape[-3]).unsqueeze(
                -1
            ) * grad_value.flatten(start_dim=-3, end_dim=-2)
            if prod.dim() > 3:
                prod = prod.sum(dim=list(range(1, prod.dim() - 2)))
            grad_atom = torch.zeros_like(coords).scatter_reduce(
                -2,
                index.flatten(start_dim=0, end_dim=1)
                .unsqueeze(-1)
                .expand((*coords.shape[:-2], -1, 3)),  # 9 x 516 x 3
                prod,
                "sum",
            )

        if com_index is not None:
            grad_atom = grad_atom[..., com_index, :]
        elif ref_token_index is not None:
            grad_atom = grad_atom[..., ref_token_index, :]

        return grad_atom

    def compute_parameters(self, t):
        if self.parameters is None:
            return None
        parameters = {
            name: parameter
            if not isinstance(parameter, ParameterSchedule)
            else parameter.compute(t)
            for name, parameter in self.parameters.items()
        }
        return parameters

    @abstractmethod
    def compute_function(
        self, value, *args, negation_mask=None, compute_derivative=False
    ):
        raise NotImplementedError

    @abstractmethod
    def compute_variable(self, coords, index, compute_gradient=False):
        raise NotImplementedError

    @abstractmethod
    def compute_args(self, t, feats, **parameters):
        raise NotImplementedError

    def get_reference_coords(self, feats, parameters):
        return None, None


class FlatBottomPotential(Potential):
    def compute_function(
        self,
        value,
        k,
        lower_bounds,
        upper_bounds,
        negation_mask=None,
        compute_derivative=False,
    ):
        if lower_bounds is None:
            lower_bounds = torch.full_like(value, float("-inf"))
        if upper_bounds is None:
            upper_bounds = torch.full_like(value, float("inf"))
        lower_bounds = lower_bounds.expand_as(value).clone()
        upper_bounds = upper_bounds.expand_as(value).clone()

        if negation_mask is not None:
            unbounded_below_mask = torch.isneginf(lower_bounds)
            unbounded_above_mask = torch.isposinf(upper_bounds)
            unbounded_mask = unbounded_below_mask + unbounded_above_mask
            assert torch.all(unbounded_mask + negation_mask)
            lower_bounds[~unbounded_above_mask * ~negation_mask] = upper_bounds[
                ~unbounded_above_mask * ~negation_mask
            ]
            upper_bounds[~unbounded_above_mask * ~negation_mask] = float("inf")
            upper_bounds[~unbounded_below_mask * ~negation_mask] = lower_bounds[
                ~unbounded_below_mask * ~negation_mask
            ]
            lower_bounds[~unbounded_below_mask * ~negation_mask] = float("-inf")

        # Ensure all tensors match value dtype to avoid dtype mismatch
        # This is important when using Tenstorrent where features may be bfloat16
        # but value (from distance computation) is float32
        k = k.to(dtype=value.dtype)
        if lower_bounds is not None:
            lower_bounds = lower_bounds.to(dtype=value.dtype)
        if upper_bounds is not None:
            upper_bounds = upper_bounds.to(dtype=value.dtype)

        neg_overflow_mask = value < lower_bounds
        pos_overflow_mask = value > upper_bounds

        energy = torch.zeros_like(value)
        energy[neg_overflow_mask] = (k * (lower_bounds - value))[neg_overflow_mask]
        energy[pos_overflow_mask] = (k * (value - upper_bounds))[pos_overflow_mask]
        if not compute_derivative:
            return energy

        dEnergy = torch.zeros_like(value)
        dEnergy[neg_overflow_mask] = (
            -1 * k.expand_as(neg_overflow_mask)[neg_overflow_mask]
        )
        dEnergy[pos_overflow_mask] = (
            1 * k.expand_as(pos_overflow_mask)[pos_overflow_mask]
        )

        return energy, dEnergy


class ReferencePotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords, ref_mask, compute_gradient=False
    ):
        aligned_ref_coords = weighted_rigid_align(
            ref_coords.float(),
            coords[:, index].float(),
            ref_mask,
            ref_mask,
        )

        r = coords[:, index] - aligned_ref_coords
        r_norm = torch.linalg.norm(r, dim=-1)

        if not compute_gradient:
            return r_norm

        r_hat = r / r_norm.unsqueeze(-1)
        grad = (r_hat * ref_mask.unsqueeze(-1)).unsqueeze(1)
        return r_norm, grad


class DistancePotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_ij_norm = torch.linalg.norm(r_ij, dim=-1)
        r_hat_ij = r_ij / r_ij_norm.unsqueeze(-1)

        if not compute_gradient:
            return r_ij_norm

        grad_i = r_hat_ij
        grad_j = -1 * r_hat_ij
        grad = torch.stack((grad_i, grad_j), dim=1)
        return r_ij_norm, grad


class DihedralPotential(Potential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        r_ij = coords.index_select(-2, index[0]) - coords.index_select(-2, index[1])
        r_kj = coords.index_select(-2, index[2]) - coords.index_select(-2, index[1])
        r_kl = coords.index_select(-2, index[2]) - coords.index_select(-2, index[3])

        n_ijk = torch.cross(r_ij, r_kj, dim=-1)
        n_jkl = torch.cross(r_kj, r_kl, dim=-1)

        r_kj_norm = torch.linalg.norm(r_kj, dim=-1)
        n_ijk_norm = torch.linalg.norm(n_ijk, dim=-1)
        n_jkl_norm = torch.linalg.norm(n_jkl, dim=-1)

        sign_phi = torch.sign(
            r_kj.unsqueeze(-2) @ torch.cross(n_ijk, n_jkl, dim=-1).unsqueeze(-1)
        ).squeeze(-1, -2)
        phi = sign_phi * torch.arccos(
            torch.clamp(
                (n_ijk.unsqueeze(-2) @ n_jkl.unsqueeze(-1)).squeeze(-1, -2)
                / (n_ijk_norm * n_jkl_norm),
                -1 + 1e-8,
                1 - 1e-8,
            )
        )

        if not compute_gradient:
            return phi

        a = (
            (r_ij.unsqueeze(-2) @ r_kj.unsqueeze(-1)).squeeze(-1, -2) / (r_kj_norm**2)
        ).unsqueeze(-1)
        b = (
            (r_kl.unsqueeze(-2) @ r_kj.unsqueeze(-1)).squeeze(-1, -2) / (r_kj_norm**2)
        ).unsqueeze(-1)

        grad_i = n_ijk * (r_kj_norm / n_ijk_norm**2).unsqueeze(-1)
        grad_l = -1 * n_jkl * (r_kj_norm / n_jkl_norm**2).unsqueeze(-1)
        grad_j = (a - 1) * grad_i - b * grad_l
        grad_k = (b - 1) * grad_l - a * grad_i
        grad = torch.stack((grad_i, grad_j, grad_k, grad_l), dim=1)
        return phi, grad


class AbsDihedralPotential(DihedralPotential):
    def compute_variable(
        self, coords, index, ref_coords=None, ref_mask=None, compute_gradient=False
    ):
        if not compute_gradient:
            phi = super().compute_variable(
                coords, index, compute_gradient=compute_gradient
            )
            phi = torch.abs(phi)
            return phi

        phi, grad = super().compute_variable(
            coords, index, compute_gradient=compute_gradient
        )
        grad[(phi < 0)[..., None, :, None].expand_as(grad)] *= -1
        phi = torch.abs(phi)

        return phi, grad


class PoseBustersPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        pair_index = feats["rdkit_bounds_index"][0]
        lower_bounds = feats["rdkit_lower_bounds"][0].clone()
        upper_bounds = feats["rdkit_upper_bounds"][0].clone()
        bond_mask = feats["rdkit_bounds_bond_mask"][0]
        angle_mask = feats["rdkit_bounds_angle_mask"][0]

        lower_bounds[bond_mask * ~angle_mask] *= 1.0 - parameters["bond_buffer"]
        upper_bounds[bond_mask * ~angle_mask] *= 1.0 + parameters["bond_buffer"]
        lower_bounds[~bond_mask * angle_mask] *= 1.0 - parameters["angle_buffer"]
        upper_bounds[~bond_mask * angle_mask] *= 1.0 + parameters["angle_buffer"]
        lower_bounds[bond_mask * angle_mask] *= 1.0 - min(
            parameters["bond_buffer"], parameters["angle_buffer"]
        )
        upper_bounds[bond_mask * angle_mask] *= 1.0 + min(
            parameters["bond_buffer"], parameters["angle_buffer"]
        )
        lower_bounds[~bond_mask * ~angle_mask] *= 1.0 - parameters["clash_buffer"]
        upper_bounds[~bond_mask * ~angle_mask] = float("inf")

        vdw_radii = torch.zeros(
            const.num_elements, dtype=torch.float32, device=pair_index.device
        )
        vdw_radii[1:119] = torch.tensor(
            const.vdw_radii, dtype=torch.float32, device=pair_index.device
        )
        atom_vdw_radii = (
            feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
        ).squeeze(-1)[0]
        bond_cutoffs = 0.35 + atom_vdw_radii[pair_index].mean(dim=0)
        lower_bounds[~bond_mask] = torch.max(lower_bounds[~bond_mask], bond_cutoffs[~bond_mask])
        upper_bounds[bond_mask] = torch.min(upper_bounds[bond_mask], bond_cutoffs[bond_mask])

        k = torch.ones_like(lower_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class ConnectionsPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        pair_index = feats["connected_atom_index"][0]
        lower_bounds = None
        upper_bounds = torch.full(
            (pair_index.shape[1],), parameters["buffer"], device=pair_index.device
        )
        k = torch.ones_like(upper_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class VDWOverlapPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
            )
            .squeeze(-1)
            .long()
        )[0]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()
        chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
        single_ion_mask = (chain_sizes > 1)[atom_chain_id]

        vdw_radii = torch.zeros(
            const.num_elements, dtype=torch.float32, device=atom_chain_id.device
        )
        vdw_radii[1:119] = torch.tensor(
            const.vdw_radii, dtype=torch.float32, device=atom_chain_id.device
        )
        atom_vdw_radii = (
            feats["ref_element"].float() @ vdw_radii.unsqueeze(-1)
        ).squeeze(-1)[0]

        pair_index = torch.triu_indices(
            atom_chain_id.shape[0],
            atom_chain_id.shape[0],
            1,
            device=atom_chain_id.device,
        )

        pair_pad_mask = atom_pad_mask[pair_index].all(dim=0)
        pair_ion_mask = single_ion_mask[pair_index[0]] * single_ion_mask[pair_index[1]]

        num_chains = atom_chain_id.max() + 1
        connected_chain_index = feats["connected_chain_index"][0]
        connected_chain_matrix = torch.eye(
            num_chains, device=atom_chain_id.device, dtype=torch.bool
        )
        connected_chain_matrix[connected_chain_index[0], connected_chain_index[1]] = (
            True
        )
        connected_chain_matrix[connected_chain_index[1], connected_chain_index[0]] = (
            True
        )
        connected_chain_mask = connected_chain_matrix[
            atom_chain_id[pair_index[0]], atom_chain_id[pair_index[1]]
        ]

        pair_index = pair_index[
            :, pair_pad_mask * pair_ion_mask * ~connected_chain_mask
        ]

        lower_bounds = atom_vdw_radii[pair_index].sum(dim=0) * (
            1.0 - parameters["buffer"]
        )
        upper_bounds = None
        k = torch.ones_like(lower_bounds)

        return pair_index, (k, lower_bounds, upper_bounds), None, None, None


class SymmetricChainCOMPotential(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        atom_chain_id = (
            torch.bmm(
                feats["atom_to_token"].float(), feats["asym_id"].unsqueeze(-1).float()
            )
            .squeeze(-1)
            .long()
        )[0]
        atom_pad_mask = feats["atom_pad_mask"][0].bool()
        chain_sizes = torch.bincount(atom_chain_id[atom_pad_mask])
        single_ion_mask = chain_sizes > 1

        pair_index = feats["symmetric_chain_index"][0]
        pair_ion_mask = single_ion_mask[pair_index[0]] * single_ion_mask[pair_index[1]]
        pair_index = pair_index[:, pair_ion_mask]
        lower_bounds = torch.full(
            (pair_index.shape[1],),
            parameters["buffer"],
            dtype=torch.float32,
            device=pair_index.device,
        )
        upper_bounds = None
        k = torch.ones_like(lower_bounds)

        return (
            pair_index,
            (k, lower_bounds, upper_bounds),
            (atom_chain_id, atom_pad_mask),
            None,
            None,
        )


class StereoBondPotential(FlatBottomPotential, AbsDihedralPotential):
    def compute_args(self, feats, parameters):
        stereo_bond_index = feats["stereo_bond_index"][0]
        stereo_bond_orientations = feats["stereo_bond_orientations"][0].bool()

        lower_bounds = torch.zeros(
            stereo_bond_orientations.shape, device=stereo_bond_orientations.device
        )
        upper_bounds = torch.zeros(
            stereo_bond_orientations.shape, device=stereo_bond_orientations.device
        )
        lower_bounds[stereo_bond_orientations] = torch.pi - parameters["buffer"]
        upper_bounds[stereo_bond_orientations] = float("inf")
        lower_bounds[~stereo_bond_orientations] = float("-inf")
        upper_bounds[~stereo_bond_orientations] = parameters["buffer"]

        k = torch.ones_like(lower_bounds)

        return stereo_bond_index, (k, lower_bounds, upper_bounds), None, None, None


class ChiralAtomPotential(FlatBottomPotential, DihedralPotential):
    def compute_args(self, feats, parameters):
        chiral_atom_index = feats["chiral_atom_index"][0]
        chiral_atom_orientations = feats["chiral_atom_orientations"][0].bool()

        lower_bounds = torch.zeros(
            chiral_atom_orientations.shape, device=chiral_atom_orientations.device
        )
        upper_bounds = torch.zeros(
            chiral_atom_orientations.shape, device=chiral_atom_orientations.device
        )
        lower_bounds[chiral_atom_orientations] = parameters["buffer"]
        upper_bounds[chiral_atom_orientations] = float("inf")
        upper_bounds[~chiral_atom_orientations] = -1 * parameters["buffer"]
        lower_bounds[~chiral_atom_orientations] = float("-inf")

        k = torch.ones_like(lower_bounds)
        return chiral_atom_index, (k, lower_bounds, upper_bounds), None, None, None


class PlanarBondPotential(FlatBottomPotential, AbsDihedralPotential):
    def compute_args(self, feats, parameters):
        double_bond_index = feats["planar_bond_index"][0].T
        double_bond_improper_index = torch.tensor(
            [
                [1, 2, 3, 0],
                [4, 5, 0, 3],
            ],
            device=double_bond_index.device,
        ).T
        improper_index = (
            double_bond_index[:, double_bond_improper_index]
            .swapaxes(0, 1)
            .flatten(start_dim=1)
        )
        lower_bounds = None
        upper_bounds = torch.full(
            (improper_index.shape[1],),
            parameters["buffer"],
            device=improper_index.device,
        )
        k = torch.ones_like(upper_bounds)

        return improper_index, (k, lower_bounds, upper_bounds), None, None, None


class TemplateReferencePotential(FlatBottomPotential, ReferencePotential):
    def compute_args(self, feats, parameters):
        if "template_mask_cb" not in feats or "template_force" not in feats:
            return torch.empty([1, 0]), None, None, None, None

        template_mask = feats["template_mask_cb"][feats["template_force"]]
        if template_mask.shape[0] == 0:
            return torch.empty([1, 0]), None, None, None, None

        ref_coords = feats["template_cb"][feats["template_force"]].clone()
        ref_mask = feats["template_mask_cb"][feats["template_force"]].clone()
        ref_atom_index = (
            torch.bmm(
                feats["token_to_rep_atom"].float(),
                torch.arange(
                    feats["atom_pad_mask"].shape[1],
                    device=feats["atom_pad_mask"].device,
                    dtype=torch.float32,
                )[None, :, None],
            )
            .squeeze(-1)
            .long()
        )[0]
        ref_token_index = (
            torch.bmm(
                feats["atom_to_token"].float(),
                feats["token_index"].unsqueeze(-1).float(),
            )
            .squeeze(-1)
            .long()
        )[0]

        index = torch.arange(
            template_mask.shape[-1], dtype=torch.long, device=template_mask.device
        )[None]
        upper_bounds = torch.full(
            template_mask.shape, float("inf"), device=index.device, dtype=torch.float32
        )
        ref_idxs = torch.argwhere(template_mask).T
        upper_bounds[ref_idxs.unbind()] = feats["template_force_threshold"][
            feats["template_force"]
        ][ref_idxs[0]]

        lower_bounds = None
        k = torch.ones_like(upper_bounds)
        return (
            index,
            (k, lower_bounds, upper_bounds),
            None,
            (ref_coords, ref_mask, ref_atom_index, ref_token_index),
            None,
        )


class ContactPotentital(FlatBottomPotential, DistancePotential):
    def compute_args(self, feats, parameters):
        index = feats["contact_pair_index"][0]
        union_index = feats["contact_union_index"][0]
        negation_mask = feats["contact_negation_mask"][0]
        lower_bounds = None
        upper_bounds = feats["contact_thresholds"][0].clone()
        k = torch.ones_like(upper_bounds)
        return (
            index,
            (k, lower_bounds, upper_bounds),
            None,
            None,
            (negation_mask, union_index),
        )


def get_potentials(steering_args, boltz2=False):
    potentials = []
    if steering_args["fk_steering"] or steering_args["physical_guidance_update"]:
        potentials.extend(
            [
                SymmetricChainCOMPotential(
                    parameters={
                        "guidance_interval": 4,
                        "guidance_weight": 0.5
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 0.5,
                        "buffer": ExponentialInterpolation(
                            start=1.0, end=5.0, alpha=-2.0
                        ),
                    }
                ),
                VDWOverlapPotential(
                    parameters={
                        "guidance_interval": 5,
                        "guidance_weight": (
                            PiecewiseStepFunction(thresholds=[0.4], values=[0.125, 0.0])
                            if steering_args["physical_guidance_update"]
                            else 0.0
                        ),
                        "resampling_weight": PiecewiseStepFunction(
                            thresholds=[0.6], values=[0.01, 0.0]
                        ),
                        "buffer": 0.225,
                    }
                ),
                ConnectionsPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.15
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 2.0,
                    }
                ),
                PoseBustersPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.01
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 0.1,
                        "bond_buffer": 0.125,
                        "angle_buffer": 0.125,
                        "clash_buffer": 0.10,
                    }
                ),
                ChiralAtomPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.1
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.52360,
                    }
                ),
                StereoBondPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.05
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.52360,
                    }
                ),
                PlanarBondPotential(
                    parameters={
                        "guidance_interval": 1,
                        "guidance_weight": 0.05
                        if steering_args["physical_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                        "buffer": 0.26180,
                    }
                ),
            ]
        )
    if boltz2 and (
        steering_args["fk_steering"] or steering_args["contact_guidance_update"]
    ):
        potentials.extend(
            [
                ContactPotentital(
                    parameters={
                        "guidance_interval": 4,
                        "guidance_weight": (
                            PiecewiseStepFunction(
                                thresholds=[0.25, 0.75], values=[0.0, 0.5, 1.0]
                            )
                            if steering_args["contact_guidance_update"]
                            else 0.0
                        ),
                        "resampling_weight": 1.0,
                        "union_lambda": ExponentialInterpolation(
                            start=8.0, end=0.0, alpha=-2.0
                        ),
                    }
                ),
                TemplateReferencePotential(
                    parameters={
                        "guidance_interval": 2,
                        "guidance_weight": 0.1
                        if steering_args["contact_guidance_update"]
                        else 0.0,
                        "resampling_weight": 1.0,
                    }
                ),
            ]
        )
    return potentials

# ============================================================================
# HYBRID MODULES (can switch between PyTorch and Tenstorrent)
# ============================================================================

class TemplateV2Module(nn.Module):
    """Template module."""

    def __init__(
        self,
        token_z: int,
        template_dim: int,
        template_blocks: int,
        dropout: float = 0.25,
        pairwise_head_width: int = 32,
        pairwise_num_heads: int = 4,
        post_layer_norm: bool = False,
        activation_checkpointing: bool = False,
        min_dist: float = 3.25,
        max_dist: float = 50.75,
        num_bins: int = 38,
        use_tenstorrent: bool = False,
        **kwargs,
    ) -> None:
        """Initialize the template module.

        Parameters
        ----------
        token_z : int
            The token pairwise embedding size.

        """
        super().__init__()
        self.min_dist = min_dist
        self.max_dist = max_dist
        self.num_bins = num_bins
        self.use_tenstorrent = use_tenstorrent
        self.relu = nn.ReLU()
        self.z_norm = nn.LayerNorm(token_z)
        self.v_norm = nn.LayerNorm(template_dim)
        self.z_proj = nn.Linear(token_z, template_dim, bias=False)
        self.a_proj = nn.Linear(
            const.num_tokens * 2 + num_bins + 5,
            template_dim,
            bias=False,
        )
        self.u_proj = nn.Linear(template_dim, token_z, bias=False)
        _, _, PairformerNoSeqModule_, _ = _get_pytorch_modules()
        self.pairformer = (
            tenstorrent.PairformerModule(2, 32, 4, None, None, False, mask01=True)
            if use_tenstorrent
            else PairformerNoSeqModule_(
                template_dim,
                num_blocks=template_blocks,
                dropout=dropout,
                pairwise_head_width=pairwise_head_width,
                pairwise_num_heads=pairwise_num_heads,
                post_layer_norm=post_layer_norm,
                activation_checkpointing=activation_checkpointing,
            )
        )

    def template_features(self, feats, pair_mask):
        """z-independent template features (depend only on the template inputs, not
        on the pairwise embedding z), so they can be computed once and reused across
        recycling iterations. Returns
        (a_tij, template_mask[B,T], num_templates[B], pair_mask_expanded[B*T,S,S], B, T).
        """
        # Load relevant features
        res_type = feats["template_restype"]
        frame_rot = feats["template_frame_rot"]
        frame_t = feats["template_frame_t"]
        frame_mask = feats["template_mask_frame"]
        cb_coords = feats["template_cb"]
        ca_coords = feats["template_ca"]
        cb_mask = feats["template_mask_cb"]
        visibility_ids = feats["visibility_ids"]
        template_mask = feats["template_mask"].any(dim=2).float()
        num_templates = template_mask.sum(dim=1)
        num_templates = num_templates.clamp(min=1)

        # Compute pairwise masks
        b_cb_mask = cb_mask[:, :, :, None] * cb_mask[:, :, None, :]
        b_frame_mask = frame_mask[:, :, :, None] * frame_mask[:, :, None, :]
        b_cb_mask = b_cb_mask[..., None]
        b_frame_mask = b_frame_mask[..., None]

        # Compute asym mask, template features only attend within the same chain
        B, T = res_type.shape[:2]  # noqa: N806
        tmlp_pair_mask = (
            visibility_ids[:, :, :, None] == visibility_ids[:, :, None, :]
        ).float()

        # Compute template features
        with torch.autocast(device_type="cuda", enabled=False):
            cb_dists = torch.cdist(cb_coords, cb_coords)
            boundaries = torch.linspace(self.min_dist, self.max_dist, self.num_bins - 1)
            boundaries = boundaries.to(cb_dists.device)
            distogram = (cb_dists[..., None] > boundaries).sum(dim=-1).long()
            distogram = one_hot(distogram, num_classes=self.num_bins)

            frame_rot = frame_rot.unsqueeze(2).transpose(-1, -2)
            frame_t = frame_t.unsqueeze(2).unsqueeze(-1)
            ca_coords = ca_coords.unsqueeze(3).unsqueeze(-1)
            vector = torch.matmul(frame_rot, (ca_coords - frame_t))
            norm = torch.norm(vector, dim=-1, keepdim=True)
            unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector))
            unit_vector = unit_vector.squeeze(-1)

            a_tij = [distogram, b_cb_mask, unit_vector, b_frame_mask]
            a_tij = torch.cat(a_tij, dim=-1)
            a_tij = a_tij * tmlp_pair_mask.unsqueeze(-1)

            res_type_i = res_type[:, :, :, None]
            res_type_j = res_type[:, :, None, :]
            res_type_i = res_type_i.expand(-1, -1, -1, res_type.size(2), -1)
            res_type_j = res_type_j.expand(-1, -1, res_type.size(2), -1, -1)
            a_tij = torch.cat([a_tij, res_type_i, res_type_j], dim=-1)
            a_tij = self.a_proj(a_tij)

        # Expand mask for the pairformer ([B,S,S] -> [B*T,S,S])
        pair_mask_exp = pair_mask[:, None].expand(-1, T, -1, -1)
        pair_mask_exp = pair_mask_exp.reshape(B * T, *pair_mask_exp.shape[2:])
        return a_tij, template_mask, num_templates, pair_mask_exp, B, T

    def forward(
        self,
        z: Tensor,
        feats: dict[str, Tensor],
        pair_mask: Tensor,
        use_kernels: bool = False,
    ) -> Tensor:
        """Perform the forward pass.

        Parameters
        ----------
        z : Tensor
            The pairwise embeddings
        feats : dict[str, Tensor]
            Input features
        pair_mask : Tensor
            The pair mask

        Returns
        -------
        Tensor
            The updated pairwise embeddings.

        """
        # z-independent template features (hoistable; see template_features)
        a_tij, template_mask, num_templates, pair_mask, B, T = self.template_features(  # noqa: N806
            feats, pair_mask
        )

        # Compute input projections
        v = self.z_proj(self.z_norm(z[:, None])) + a_tij
        v = v.view(B * T, *v.shape[2:])
        v = v + (self.pairformer(None, v, pair_mask=pair_mask)[1] if self.use_tenstorrent else self.pairformer(v, pair_mask, use_kernels=use_kernels))
        v = self.v_norm(v)
        v = v.view(B, T, *v.shape[1:])

        # Aggregate templates
        template_mask = template_mask[:, :, None, None, None]
        num_templates = num_templates[:, None, None, None]
        u = (v * template_mask).sum(dim=1) / num_templates.to(v)

        # Compute output projection
        u = self.u_proj(self.relu(u))
        return u


def _write_sample_digest(atom_coords, chunk_width):
    """Append a per-sample SHA of the final diffusion coordinates, one line per sample.

    Chunking regroups the sample batch and must not move a single bit of any sample, so
    the acceptance check for every chunking change is "same seed, different width, same
    digests". Per sample and not over the whole tensor, because sample i stays sample i
    at every width -- a per-sample digest says WHICH sample moved, and survives a run
    that folds a different number of samples. Off unless TT_BIO_SAMPLE_DIGEST names a
    file, so a production fold pays nothing; a file and not stdout because the fold runs
    in a spawned worker whose stdout the progress view owns.
    """
    path = os.environ.get("TT_BIO_SAMPLE_DIGEST")
    if not path:
        return
    import hashlib

    coords = atom_coords.detach().to(torch.float32).cpu().contiguous()
    try:
        with open(path, "a") as fp:
            for i in range(coords.shape[0]):
                digest = hashlib.sha256(coords[i].numpy().tobytes()).hexdigest()[:16]
                fp.write(f"width={chunk_width} sample={i} {digest}\n")
    except OSError:
        pass                                 # a diagnostic must never break a fold


class AtomDiffusion(Module):
    def __init__(
        self,
        score_model_args,
        num_sampling_steps: int = 5,  # number of sampling steps
        sigma_min: float = 0.0004,  # min noise level
        sigma_max: float = 160.0,  # max noise level
        sigma_data: float = 16.0,  # standard deviation of data distribution
        rho: float = 7,  # controls the sampling schedule
        P_mean: float = -1.2,  # mean of log-normal distribution from which noise is drawn for training
        P_std: float = 1.5,  # standard deviation of log-normal distribution from which noise is drawn for training
        gamma_0: float = 0.8,
        gamma_min: float = 1.0,
        noise_scale: float = 1.003,
        step_scale: float = 1.5,
        step_scale_random: list = None,
        coordinate_augmentation: bool = True,
        coordinate_augmentation_inference=None,
        compile_score: bool = False,
        alignment_reverse_diff: bool = False,
        synchronize_sigmas: bool = False,
        use_tenstorrent: bool = False,
        diffusion_trace: bool = False,
    ):
        super().__init__()
        self.use_tenstorrent = use_tenstorrent
        # Opt-in ttnn trace replay of the per-step DiT device stream. Boltz-2's
        # diffusion loop is shape-stable across all sampling steps (only the
        # scalar ``times`` and the ``r`` coords change; schedule phases are
        # host-side scalars), so the captured device graph replays every step
        # and collapses the per-step host dispatch. Lossless by construction
        # (bit-identical to the untraced path). See the shared
        # ``DiffusionModule.forward_traced`` in tt_bio/tenstorrent.py.
        self._diffusion_trace = bool(diffusion_trace) and use_tenstorrent
        DiffusionModule_, _, _, _ = _get_pytorch_modules()
        self.score_model = (
            tenstorrent.DiffusionModule()
            if use_tenstorrent
            else DiffusionModule_(
                **score_model_args,
            )
        )
        if compile_score:
            self.score_model = torch.compile(
                self.score_model, dynamic=False, fullgraph=False
            )
        # parameters
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.sigma_data = sigma_data
        self.rho = rho
        self.P_mean = P_mean
        self.P_std = P_std
        self.num_sampling_steps = num_sampling_steps
        self.gamma_0 = gamma_0
        self.gamma_min = gamma_min
        self.noise_scale = noise_scale
        self.step_scale = step_scale
        self.step_scale_random = step_scale_random
        self.coordinate_augmentation = coordinate_augmentation
        self.coordinate_augmentation_inference = (
            coordinate_augmentation_inference
            if coordinate_augmentation_inference is not None
            else coordinate_augmentation
        )
        self.alignment_reverse_diff = alignment_reverse_diff
        self.synchronize_sigmas = synchronize_sigmas

        self.token_s = score_model_args["token_s"]
        self.register_buffer("zero", torch.tensor(0.0), persistent=False)

    @property
    def device(self):
        return self.zero.device

    def c_skip(self, sigma):
        return (self.sigma_data**2) / (sigma**2 + self.sigma_data**2)

    def c_out(self, sigma):
        return sigma * self.sigma_data / torch.sqrt(self.sigma_data**2 + sigma**2)

    def c_in(self, sigma):
        return 1 / torch.sqrt(sigma**2 + self.sigma_data**2)

    def c_noise(self, sigma):
        return log(sigma / self.sigma_data) * 0.25

    def preconditioned_network_forward(
        self,
        noised_atom_coords,  #: Float['b m 3'],
        sigma,  #: Float['b'] | Float[' '] | float,
        network_condition_kwargs: dict,
        during_device=None,
    ):
        padded_sigma, r_noisy, times = self._precondition(noised_atom_coords, sigma)

        if self.use_tenstorrent:
            # forward_traced replays a captured ttnn trace of the per-step DiT
            # device stream (lossless; collapses per-step host dispatch) when
            # diffusion_trace is opted in; otherwise the untraced forward.
            _fn = (
                self.score_model.forward_traced
                if self._diffusion_trace
                else self.score_model
            )
            r_update = _fn(
                r=r_noisy,
                times=times,
                **self._device_conditioning(network_condition_kwargs),
                **({"during_device": during_device} if self._diffusion_trace and during_device is not None else {}),
            )
        else:
            r_update = self.score_model(
                r_noisy=r_noisy,
                times=times,
                **network_condition_kwargs,
            )
        return self._denoised(padded_sigma, noised_atom_coords, r_update)

    def _precondition(self, noised_atom_coords, sigma):
        batch, device = noised_atom_coords.shape[0], noised_atom_coords.device
        if isinstance(sigma, float):
            sigma = torch.full((batch,), sigma, device=device)
        padded_sigma = rearrange(sigma, "b -> b 1 1")
        return padded_sigma, self.c_in(padded_sigma) * noised_atom_coords, self.c_noise(sigma)

    def _denoised(self, padded_sigma, noised_atom_coords, r_update):
        return (
            self.c_skip(padded_sigma) * noised_atom_coords
            + self.c_out(padded_sigma) * r_update
        )

    @staticmethod
    def _device_conditioning(kw):
        dc = kw["diffusion_conditioning"]
        return dict(
            s_inputs=kw["s_inputs"], s_trunk=kw["s_trunk"], q=dc["q"], c=dc["c"],
            bias_encoder=dc["atom_enc_bias"], bias_token=dc["token_trans_bias"], bias_decoder=dc["atom_dec_bias"],
            keys_indexing=dc["to_keys"].keywords["indexing_matrix"],
            mask=kw["feats"]["atom_pad_mask"], atom_to_token=kw["feats"]["atom_to_token"],
        )

    def sample_schedule(self, num_sampling_steps=None):
        num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
        inv_rho = 1 / self.rho

        steps = torch.arange(
            num_sampling_steps, device=self.device, dtype=torch.float32
        )
        sigmas = (
            self.sigma_max**inv_rho
            + steps
            / (num_sampling_steps - 1)
            * (self.sigma_min**inv_rho - self.sigma_max**inv_rho)
        ) ** self.rho

        sigmas = sigmas * self.sigma_data

        sigmas = F.pad(sigmas, (0, 1), value=0.0)  # last step is sigma value of 0.
        return sigmas

    def sample(
        self,
        atom_mask,
        num_sampling_steps=None,
        multiplicity=1,
        max_parallel_samples=None,
        steering_args=None,
        progress_fn=None,
        dump_fn=None,
        member_seeds=None,
        **network_condition_kwargs,
    ):
        if steering_args is not None and (
            steering_args["fk_steering"]
            or steering_args["physical_guidance_update"]
            or steering_args["contact_guidance_update"]
        ):
            potentials = get_potentials(steering_args, boltz2=True)

        if steering_args["fk_steering"]:
            multiplicity = multiplicity * steering_args["num_particles"]
            energy_traj = torch.empty((multiplicity, 0), device=self.device)
            resample_weights = torch.ones(multiplicity, device=self.device).reshape(
                -1, steering_args["num_particles"]
            )
        if (
            steering_args["physical_guidance_update"]
            or steering_args["contact_guidance_update"]
        ):
            scaled_guidance_update = torch.zeros(
                (multiplicity, *atom_mask.shape[1:], 3),
                dtype=torch.float32,
                device=self.device,
            )
        # `structures` > 1 is a cross-fold batch (`Boltz2.forward_many`): one sample of each of several
        # structures, their conditioning stacked on the batch axis. Each row's conditioning is its own, so the
        # batch is one chunk that cannot be split.
        structures = int(atom_mask.shape[0])
        if structures > 1:
            assert multiplicity == 1 and not any(steering_args[k] for k in (
                "fk_steering", "physical_guidance_update", "contact_guidance_update")), (
                "a cross-fold batch runs one unsteered sample per structure")
            chunk_width = narrowest = structures
        else:
            chunk_width = resolve_sample_chunk_width(multiplicity, max_parallel_samples)
            narrowest = 1

        num_sampling_steps = default(num_sampling_steps, self.num_sampling_steps)
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
        rows = int(atom_mask.shape[0])

        shape = (*atom_mask.shape, 3)

        # get the schedule, which is returned as (sigma, gamma) tuple, and pair up with the next sigma and gamma
        sigmas = self.sample_schedule(num_sampling_steps)
        gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
        sigmas_and_gammas = list(zip(sigmas[:-1], sigmas[1:], gammas[1:]))
        if self.training and self.step_scale_random is not None:
            step_scale = np.random.choice(self.step_scale_random)
        else:
            step_scale = self.step_scale

        # atom position is noise at the beginning
        init_sigma = sigmas[0]
        # Integration-parity gate hook (opt-in, off in production). The device (ttnn trunk) and the
        # CPU reference (torch trunk) consume the global RNG DIFFERENTLY between the one seed set in
        # worker.py and this sampler, so a plain single-seed run does NOT give the device and the
        # reference the same diffusion noise — the "shared draws" the envelope test needs are broken
        # by construction (measured 2026-07-23: device vs CPU init noise diverged completely). Re-
        # seeding immediately before the first draw makes every sampler call (structure AND affinity
        # both route through this method) start from an identical RNG state regardless of what the
        # trunk consumed, so device and reference draw byte-identical noise and the only remaining
        # difference is arithmetic. Both sides of the gate set this env to the same value; unset in
        # production, so normal folds are untouched.
        _sds = os.environ.get("TT_BIO_SHARED_DRAW_SEED")
        if _sds:
            torch.manual_seed(int(_sds))
        _per_member = None
        if member_seeds is not None:
            assert len(member_seeds) == rows, (
                f"member_seeds {len(member_seeds)} != rows {rows}")
            _states = []
            for _sd in member_seeds:
                torch.manual_seed(int(_sds) if _sds else (0 if _sd is None else int(_sd)))
                _states.append(torch.get_rng_state())

            def _per_member(fn):
                outs = []
                for _b in range(rows):
                    torch.set_rng_state(_states[_b])
                    outs.append(fn())
                    _states[_b] = torch.get_rng_state()
                return outs

            _row_shape = (1, *shape[1:])
            atom_coords = init_sigma * torch.cat(
                _per_member(lambda: torch.randn(_row_shape, device=self.device)), 0)
        else:
            atom_coords = init_sigma * torch.randn(shape, device=self.device)
        # Optional trajectory hook, off by default: dump_fn(step, coords, denoised) sees the
        # sampler's real coordinates (step -1 is the initial noise). It reads, never writes, so
        # the fold is bit-identical with or without it; an exception from it aborts the fold.
        if dump_fn is not None:
            dump_fn(-1, atom_coords, None)
        token_repr = None
        atom_coords_denoised = None

        # Every step's `times`, as preconditioned_network_forward computes them: `dit_cond_steps` conditions
        # several steps ahead.
        set_schedule = getattr(self.score_model, "set_time_schedule", None) if self.use_tenstorrent else None
        if set_schedule:
            set_schedule([self.c_noise(torch.full((1,), sm.item() * (1 + g.item())))[0].item()
                          for sm, _, g in sigmas_and_gammas])

        # gradually denoise
        _n_steps = len(sigmas_and_gammas)
        _steered = any(steering_args[k] for k in (
            "fk_steering", "physical_guidance_update", "contact_guidance_update"))
        _fast_steered = _steered
        if (
            _fast_steered
            and not steering_args["fk_steering"]
            and not steering_args["physical_guidance_update"]
            and steering_args["contact_guidance_update"]
        ):
            _f = network_condition_kwargs.get("feats")
            if _f is not None and "contact_pair_index" in _f and int(_f["contact_pair_index"].shape[-1]) == 0:
                if "template_mask_cb" not in _f or "template_force" not in _f:
                    _fast_steered = False
                elif int(_f["template_mask_cb"][_f["template_force"]].shape[0]) == 0:
                    _fast_steered = False
        _step_scalars = [(sm.item(), st.item(), g.item()) for sm, st, g in sigmas_and_gammas]
        _precomputed_w = None
        if self.alignment_reverse_diff and not steering_args["fk_steering"]:
            _am_f = atom_mask.float()
            if not torch.any(_am_f.sum(dim=-1) < (atom_coords.shape[-1] + 1)):
                _w = (_am_f * _am_f).unsqueeze(-1)
                _precomputed_w = (_w, _w.sum(dim=-2, keepdim=True))
        _prefetched = [None]
        if (
            _B2_FAST_DIFF_HOST
            and _NUMBA_DIFF_OK
            and self.use_tenstorrent
            and self._diffusion_trace
            and not _fast_steered
            and rows == 1
            and chunk_width == 1
            and self.alignment_reverse_diff
            and _precomputed_w is not None
            and dump_fn is None
            and atom_coords.device.type == "cpu"
            and atom_coords.dtype == torch.float32
            and hasattr(self.score_model, "prepare_traced_fast")
        ):
            _fast_out = self._sample_b1_traced_fast(
                atom_coords, _step_scalars, step_scale, _precomputed_w,
                network_condition_kwargs, progress_fn, _prefetched,
            )
            if _fast_out is not None:
                atom_coords = _fast_out
                _write_sample_digest(atom_coords, chunk_width)
                if set_schedule:
                    set_schedule(None)
                return dict(sample_atom_coords=atom_coords, diff_token_repr=token_repr)
        for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(_step_scalars):
            # Every 10th step, not every step: the progress emit is not free here. A/B on a
            # 20 aa single-sequence fold, 10 warm folds per arm in alternating blocks on one
            # p150a, median 24.1 s at every-10th against 32.3 s at every-step (+34%), with the
            # two arms completely separated (worst every-10th 28.9 s < best every-step 30.6 s).
            # 180 extra queue.put_nowait calls inside the denoise loop cost ~46 ms each, which
            # is the mp.Queue feeder thread contending with the ttnn dispatch loop, not the put
            # itself. A coarse bar is correct, just coarse; 8 s of fold time is not.
            if progress_fn and step_idx % 10 == 0:
                progress_fn("diffusion", step=step_idx, total=_n_steps)
            t_hat = sigma_tm * (1 + gamma)
            steering_t = 1.0 - (step_idx / num_sampling_steps)
            noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            # Atom-sized host math, cheaper on one thread than fanned out (runtime.serial_host).
            with serial_host():
                pf = _prefetched[0]
                if pf is not None:
                    random_R, random_tr, eps = pf
                    _prefetched[0] = None
                else:
                    if _per_member is not None:
                        _aug = _per_member(
                            lambda: compute_random_augmentation(
                                1, device=atom_coords.device, dtype=atom_coords.dtype
                            )
                        )
                        random_R = torch.cat([a[0] for a in _aug], 0)
                        random_tr = torch.cat([a[1] for a in _aug], 0)
                    else:
                        random_R, random_tr = compute_random_augmentation(
                            rows, device=atom_coords.device, dtype=atom_coords.dtype
                        )
                    eps = None
                atom_coords = atom_coords - atom_coords.mean(dim=-2, keepdims=True)
                atom_coords = rotate_points(atom_coords, random_R) + random_tr
                if (
                    steering_args["physical_guidance_update"]
                    or steering_args["contact_guidance_update"]
                ) and scaled_guidance_update is not None:
                    scaled_guidance_update = torch.bmm(scaled_guidance_update, random_R)

            if eps is None:
                if _per_member is not None:
                    _row_shape = (1, *shape[1:])
                    eps = sqrt(noise_var) * torch.cat(
                        _per_member(lambda: torch.randn(_row_shape, device=self.device)), 0)
                else:
                    eps = sqrt(noise_var) * torch.randn(shape, device=self.device)
            atom_coords_noisy = atom_coords + eps

            # Overlap next step's CPU RNG draws (random augmentation + Gaussian noise) with this
            # step's non-blocking device trace execution; identical draw order, bit-exact.
            _during = None
            if (not _steered and chunk_width == rows and self.use_tenstorrent
                    and self._diffusion_trace and step_idx + 1 < _n_steps):
                _n_sm, _, _n_g = _step_scalars[step_idx + 1]
                _n_th = _n_sm * (1 + _n_g)
                _n_nv = self.noise_scale**2 * (_n_th**2 - _n_sm**2)

                def _during(_nv=_n_nv, _dev=atom_coords.device, _dt=atom_coords.dtype):
                    with serial_host():
                        if _per_member is not None:
                            _aug = _per_member(
                                lambda: compute_random_augmentation(1, device=_dev, dtype=_dt)
                            )
                            _r = torch.cat([a[0] for a in _aug], 0)
                            _tr = torch.cat([a[1] for a in _aug], 0)
                        else:
                            _r, _tr = compute_random_augmentation(rows, device=_dev, dtype=_dt)
                    if _per_member is not None:
                        _row_shape = (1, *shape[1:])
                        _e = sqrt(_nv) * torch.cat(
                            _per_member(lambda: torch.randn(_row_shape, device=self.device)), 0)
                    else:
                        _e = sqrt(_nv) * torch.randn(shape, device=self.device)
                    _prefetched[0] = (_r, _tr, _e)

            with torch.no_grad():
                # One width for every chunk, a short tail padded up to it: the device caches
                # the conditioning per sample batch, and not only in the runtime cache -- the
                # DiT keeps the reshaped atom conditioning and the atom layers' output gate as
                # module state. A second width meets those stale caches and dies with a
                # broadcasting TT_FATAL mid-trajectory (measured 2026-07-29, multiplicity=5,
                # mps=3), so a narrower retry drops them first (reset_sample_width).
                def _denoise_chunk(r_chunk, width):
                    n_real = r_chunk.shape[0]
                    if n_real < width:
                        # Repeating a real sample keeps the padded rows in distribution;
                        # they are sliced off below.
                        r_chunk = torch.cat(
                            [r_chunk, r_chunk[-1:].expand(width - n_real, -1, -1)]
                        )
                    out = self.preconditioned_network_forward(
                        r_chunk,
                        t_hat,
                        network_condition_kwargs=dict(
                            multiplicity=width,
                            **network_condition_kwargs,
                        ),
                        during_device=_during if width == rows else None,
                    )[:n_real]
                    _dram_peak(f"diffusion chunk [W={width}]")
                    return out

                atom_coords_denoised, chunk_width = denoise_in_chunks(
                    atom_coords_noisy, chunk_width, _denoise_chunk,
                    reset=self.score_model.reset_sample_width if self.use_tenstorrent else None,
                    narrowest=narrowest, tag="boltz2 diffusion")

                if steering_args["fk_steering"] and (
                    (
                        step_idx % steering_args["fk_resampling_interval"] == 0
                        and noise_var > 0
                    )
                    or step_idx == num_sampling_steps - 1
                ):
                    # Compute energy of x_0 prediction
                    energy = torch.zeros(multiplicity, device=self.device)
                    for potential in potentials:
                        parameters = potential.compute_parameters(steering_t)
                        if parameters["resampling_weight"] > 0:
                            component_energy = potential.compute(
                                atom_coords_denoised,
                                network_condition_kwargs["feats"],
                                parameters,
                            )
                            energy += parameters["resampling_weight"] * component_energy
                    energy_traj = torch.cat((energy_traj, energy.unsqueeze(1)), dim=1)

                    # Compute log G values
                    if step_idx == 0:
                        log_G = -1 * energy
                    else:
                        log_G = energy_traj[:, -2] - energy_traj[:, -1]

                    # Compute ll difference between guided and unguided transition distribution
                    if (
                        steering_args["physical_guidance_update"]
                        or steering_args["contact_guidance_update"]
                    ) and noise_var > 0:
                        ll_difference = (
                            eps**2 - (eps + scaled_guidance_update) ** 2
                        ).sum(dim=(-1, -2)) / (2 * noise_var)
                    else:
                        ll_difference = torch.zeros_like(energy)

                    # Compute resampling weights
                    resample_weights = F.softmax(
                        (ll_difference + steering_args["fk_lambda"] * log_G).reshape(
                            -1, steering_args["num_particles"]
                        ),
                        dim=1,
                    )

                # Compute guidance update to x_0 prediction
                if (
                    steering_args["physical_guidance_update"]
                    or steering_args["contact_guidance_update"]
                ) and step_idx < num_sampling_steps - 1:
                    guidance_update = torch.zeros_like(atom_coords_denoised)
                    for guidance_step in range(steering_args["num_gd_steps"]):
                        energy_gradient = torch.zeros_like(atom_coords_denoised)
                        for potential in potentials:
                            parameters = potential.compute_parameters(steering_t)
                            if (
                                parameters["guidance_weight"] > 0
                                and (guidance_step) % parameters["guidance_interval"]
                                == 0
                            ):
                                energy_gradient += parameters[
                                    "guidance_weight"
                                ] * potential.compute_gradient(
                                    atom_coords_denoised + guidance_update,
                                    network_condition_kwargs["feats"],
                                    parameters,
                                )
                        guidance_update -= energy_gradient
                    atom_coords_denoised += guidance_update
                    scaled_guidance_update = (
                        guidance_update
                        * -1
                        * self.step_scale
                        * (sigma_t - t_hat)
                        / t_hat
                    )

                if steering_args["fk_steering"] and (
                    (
                        step_idx % steering_args["fk_resampling_interval"] == 0
                        and noise_var > 0
                    )
                    or step_idx == num_sampling_steps - 1
                ):
                    resample_indices = (
                        torch.multinomial(
                            resample_weights,
                            (
                                resample_weights.shape[1]
                                if step_idx < num_sampling_steps - 1
                                else 1
                            ),
                            replacement=True,
                        )
                        + resample_weights.shape[1]
                        * torch.arange(
                            resample_weights.shape[0], device=resample_weights.device
                        ).unsqueeze(-1)
                    ).flatten()

                    atom_coords = atom_coords[resample_indices]
                    atom_coords_noisy = atom_coords_noisy[resample_indices]
                    atom_mask = atom_mask[resample_indices]
                    if atom_coords_denoised is not None:
                        atom_coords_denoised = atom_coords_denoised[resample_indices]
                    energy_traj = energy_traj[resample_indices]
                    if (
                        steering_args["physical_guidance_update"]
                        or steering_args["contact_guidance_update"]
                    ):
                        scaled_guidance_update = scaled_guidance_update[
                            resample_indices
                        ]
                    if token_repr is not None:
                        token_repr = token_repr[resample_indices]

            if self.alignment_reverse_diff:
                with torch.autocast("cuda", enabled=False), (
                    serial_host() if rows == 1 else contextlib.nullcontext()
                ):
                    atom_coords_noisy = weighted_rigid_align(
                        atom_coords_noisy.float(),
                        atom_coords_denoised.float(),
                        atom_mask.float(),
                        atom_mask.float(),
                        precomputed_w=_precomputed_w,
                    )

                atom_coords_noisy = atom_coords_noisy.to(atom_coords_denoised)

            denoised_over_sigma = (atom_coords_noisy - atom_coords_denoised) / t_hat
            atom_coords_next = (
                atom_coords_noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma
            )

            atom_coords = atom_coords_next
            if dump_fn is not None:
                dump_fn(step_idx, atom_coords, atom_coords_denoised)

        _write_sample_digest(atom_coords, chunk_width)
        if set_schedule:
            set_schedule(None)
        return dict(sample_atom_coords=atom_coords, diff_token_repr=token_repr)

    def _sample_b1_traced_fast(
        self,
        atom_coords: torch.Tensor,
        step_scalars: list[tuple[float, float, float]],
        step_scale: float,
        precomputed_w: tuple[torch.Tensor, torch.Tensor],
        network_condition_kwargs: dict,
        progress_fn,
        prefetched_fallback: list,
    ) -> torch.Tensor | None:
        """Bit-exact fast host loop for B=1 unsteered traced Blackhole/TT diffusion.

        Eliminates per-step Python dispatch, dict building, host-tilizing of ``times``,
        and temporary ``[1, N, 3]`` allocations, while overlapping step ``t``'s noisy
        centroid/centering/c_skip scaling and step ``t+1``'s RNG draws with the non-blocking
        device trace replay. Reductions (sum, 3x3 cov bmm, 3x3 SVD, det, rot) stay in PyTorch
        for bit-for-bit identity with ``sample()``.
        """
        ttnn = tenstorrent.ttnn

        n_steps = len(step_scalars)
        if n_steps == 0:
            return atom_coords
        sm_mod = self.score_model
        dev_tt = sm_mod.tt_device
        N = int(atom_coords.shape[1])
        shape = (1, N, 3)
        w_t, w_sum_t = precomputed_w
        w_sum_f = float(w_sum_t.item())
        all_ones = bool((w_t == 1.0).all())
        v_w = None if all_ones else w_t[0, :, 0].contiguous().numpy()

        # Precompute exact per-step float32 scalars and cached host-tiled times tensors once.
        sched_info = []
        times_hosts = []
        times_0_torch = None
        for idx, (sigma_tm, sigma_t, gamma) in enumerate(step_scalars):
            t_hat = sigma_tm * (1 + gamma)
            noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            sig_t = torch.full((1,), t_hat, device=atom_coords.device)
            ps = sig_t.view(1, 1, 1)
            c_in_s = float(self.c_in(ps).item())
            c_skip_s = float(self.c_skip(ps).item())
            c_out_s = float(self.c_out(ps).item())
            times_k = self.c_noise(sig_t)
            if idx == 0:
                times_0_torch = times_k
            times_hosts.append(sm_mod._host_tt_time(times_k))
            euler_s = step_scale * (sigma_t - t_hat)
            sched_info.append((t_hat, noise_var, c_in_s, c_skip_s, c_out_s, euler_s))

        # Preallocate persistent host buffers (all fit in L1d/L2 cache for N ~ 4k).
        b_noisy = torch.empty(shape, dtype=torch.float32)
        b_r_noisy = torch.empty(shape, dtype=torch.float32)
        b_rupd = torch.empty(shape, dtype=torch.float32)
        b_cskip = torch.empty(shape, dtype=torch.float32)
        b_den = torch.empty(shape, dtype=torch.float32)
        b_tc = torch.empty(shape, dtype=torch.float32)
        b_pc = torch.empty(shape, dtype=torch.float32)
        b_nxt = torch.empty(shape, dtype=torch.float32)
        b_wtmp = None if all_ones else torch.empty(shape, dtype=torch.float32)
        b_tsum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_psum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_msum = torch.empty((1, 1, 3), dtype=torch.float32)
        b_cov = torch.empty((1, 3, 3), dtype=torch.float32)
        pc_np = np.empty(3, dtype=np.float32)

        v_noisy = b_noisy[0].numpy()
        v_r_noisy = b_r_noisy[0].numpy()
        v_rupd = b_rupd[0].numpy()
        v_cskip = b_cskip[0].numpy()
        v_den = b_den[0].numpy()
        v_tc = b_tc[0].numpy()
        v_pc = b_pc[0].numpy()
        v_nxt = b_nxt[0].numpy()
        v_wtmp = None if all_ones else b_wtmp[0].numpy()
        v_tsum = b_tsum[0, 0].numpy()
        v_psum = b_psum[0, 0].numpy()
        v_msum = b_msum[0, 0].numpy()
        v_pc_t = b_pc.transpose(1, 2)
        N_f = float(N)

        cond_kw = self._device_conditioning(network_condition_kwargs)

        with serial_host():
            # Step 0 RNG draw (identical draw order to sample(); reusable on fallback).
            t_hat_0, nv_0, c_in_0, _, _, _ = sched_info[0]
            R0, tr0 = compute_random_augmentation(1, device=atom_coords.device, dtype=atom_coords.dtype)
            eps0 = sqrt(nv_0) * torch.randn(shape, device=self.device)
            torch.sum(atom_coords, dim=-2, keepdim=True, out=b_msum)
            _diff_aug_precond(
                atom_coords[0].numpy(), v_msum, N_f,
                R0[0].numpy(), tr0[0, 0].numpy(), eps0[0].numpy(),
                c_in_0, v_noisy, v_r_noisy,
            )

            prep = sm_mod.prepare_traced_fast(b_r_noisy, times_0_torch, **cond_kw)
            if prep is None:
                prefetched_fallback[0] = (R0, tr0, eps0)
                return None
            tr, _ = prep
            N_padded = tr["N_padded"]
            pack_shape = tr["pack_shape"]
            in_r = tr["in_r"]
            in_times = tr["in_times"]
            out_tt = tr["out"]
            tid = tr["tid"]

            b_pk = torch.zeros((1, N_padded, 3), dtype=torch.bfloat16)
            b_pk_n = b_pk[:, :N, :]
            b_pk_v = b_pk.reshape(pack_shape)
            b_pk_n.copy_(b_r_noisy)

            for step_idx in range(n_steps):
                if progress_fn and step_idx % 10 == 0:
                    progress_fn("diffusion", step=step_idx, total=n_steps)
                t_hat_k, _, _, c_skip_k, c_out_k, euler_k = sched_info[step_idx]

                # Queue H2D + non-blocking device trace replay.
                ttnn.copy_host_to_device_tensor(
                    ttnn.from_torch(b_pk_v, layout=ttnn.ROW_MAJOR_LAYOUT, dtype=ttnn.bfloat16),
                    in_r,
                )
                ttnn.copy_host_to_device_tensor(times_hosts[step_idx], in_times)
                ttnn.execute_trace(dev_tt, tid, cq_id=0, blocking=False)

                # Overlapped with device execution: next step's RNG + this step's noisy-only terms.
                has_next = step_idx + 1 < n_steps
                if has_next:
                    _, nv_next, c_in_next, _, _, _ = sched_info[step_idx + 1]
                    R_next, tr_next = compute_random_augmentation(1, device=atom_coords.device, dtype=atom_coords.dtype)
                    eps_next = sqrt(nv_next) * torch.randn(shape, device=self.device)
                if all_ones:
                    torch.sum(b_noisy, dim=-2, keepdim=True, out=b_tsum)
                else:
                    _diff_mul_w(v_noisy, v_w, v_wtmp)
                    torch.sum(b_wtmp, dim=-2, keepdim=True, out=b_tsum)
                _diff_prep_noisy(v_noisy, v_tsum, w_sum_f, c_skip_k, v_cskip, v_tc)

                # Blocking D2H + critical-path exact fp32 rigid alignment + Euler + next aug/pack.
                out_bf16 = torch.Tensor(ttnn.to_torch(out_tt)).reshape(1, N_padded, 3)
                b_rupd.copy_(out_bf16[:, :N, :])
                _diff_denoised_add(v_cskip, v_rupd, c_out_k, v_den)

                if all_ones:
                    torch.sum(b_den, dim=-2, keepdim=True, out=b_psum)
                    _diff_pred_center_ones(v_den, v_psum, w_sum_f, v_pc, pc_np)
                else:
                    _diff_mul_w(v_den, v_w, v_wtmp)
                    torch.sum(b_wtmp, dim=-2, keepdim=True, out=b_psum)
                    _diff_pred_center_weighted(v_den, v_w, v_psum, w_sum_f, v_pc, pc_np)

                torch.bmm(v_pc_t, b_tc, out=b_cov)
                U, S, Vh = torch.linalg.svd(b_cov)
                if float(S[0, 2]) <= 1e-15 and not (N < 4):
                    print("Warning: Excessively low rank of cross-correlation.")
                det = torch.det(torch.bmm(U, Vh))
                U[:, :, -1] *= det.unsqueeze(-1)
                rot = torch.bmm(U, Vh)

                _diff_rot_euler(v_tc, rot[0].numpy(), pc_np, v_den, t_hat_k, euler_k, v_nxt)

                if has_next:
                    torch.sum(b_nxt, dim=-2, keepdim=True, out=b_msum)
                    _diff_aug_precond(
                        v_nxt, v_msum, N_f,
                        R_next[0].numpy(), tr_next[0, 0].numpy(), eps_next[0].numpy(),
                        c_in_next, v_noisy, v_r_noisy,
                    )
                    b_pk_n.copy_(b_r_noisy)

        return b_nxt

    def sample_lanes(self, lanes: list, num_sampling_steps=None, progress_fn=None):
        """Several cross-fold batches (each one `sample(**batch)` would take), denoised in lockstep on their own
        DiT lanes, so the device replays one lane's step while the host runs another lane's sampler (the
        rigid align and update consume the step's output, so a single batch leaves the device idle for them).

        Per lane this is `sample` exactly: the same arithmetic in the same order, and the same RNG draws, each
        lane starting from the RNG state `sample` would start from (lanes after the first replay it). The
        device program per lane is the same width-W trace a lone batch replays. Unsteered, trace on, one sample
        per structure: what `forward_many` hands it. Returns one `sample` output per lane."""
        assert self.use_tenstorrent and self._diffusion_trace, "sample_lanes: the traced device sampler"
        for b in lanes:
            st = b["steering_args"]
            assert not any(st[k] for k in ("fk_steering", "physical_guidance_update", "contact_guidance_update")), \
                "sample_lanes: unsteered batches only"
        n_steps = default(num_sampling_steps, self.num_sampling_steps)
        sigmas = self.sample_schedule(n_steps)
        gammas = torch.where(sigmas > self.gamma_min, self.gamma_0, 0.0)
        steps = [(sm.item(), st.item(), g.item()) for sm, st, g in zip(sigmas[:-1], sigmas[1:], gammas[1:])]
        sched = [self.c_noise(torch.full((1,), sm * (1 + g)))[0].item() for sm, _, g in steps]
        step_scale = self.step_scale
        _sds = os.environ.get("TT_BIO_SHARED_DRAW_SEED")
        if _sds:
            torch.manual_seed(int(_sds))
        rng0 = torch.get_rng_state()
        models = getattr(self, "_lane_models", None) or [self.score_model]
        while len(models) < len(lanes):
            models.append(self.score_model.lane())
        self._lane_models = models

        def draw(L, fn):
            torch.set_rng_state(L["rng"])
            out = fn()
            L["rng"] = torch.get_rng_state()
            return out

        state = []
        for b, m in zip(lanes, models):
            am = b["atom_mask"]
            shape = (*am.shape, 3)
            L = dict(model=m, mask=am, rows=int(am.shape[0]), shape=shape, rng=rng0.clone(), pending=None,
                     cond=self._device_conditioning(b))
            L["coords"] = draw(L, lambda: sigmas[0] * torch.randn(shape, device=self.device))
            L["w"] = None
            if self.alignment_reverse_diff:
                _am_f = am.float()
                if not torch.any(_am_f.sum(dim=-1) < (shape[-1] + 1)):
                    _w = (_am_f * _am_f).unsqueeze(-1)
                    _ws = _w.sum(dim=-2, keepdim=True)
                    L["w"] = (_w, _ws, _w / _ws)
            m.set_time_schedule(sched)
            state.append(L)

        def noisy_input(L, sigma_tm, gamma):
            t_hat = sigma_tm * (1 + gamma)
            noise_var = self.noise_scale**2 * (t_hat**2 - sigma_tm**2)
            coords = L["coords"]
            with serial_host():
                random_R, random_tr = draw(L, lambda: compute_random_augmentation(
                    L["rows"], device=coords.device, dtype=coords.dtype))
                coords = coords - coords.mean(dim=-2, keepdims=True)
                coords = rotate_points(coords, random_R) + random_tr
            eps = draw(L, lambda: sqrt(noise_var) * torch.randn(L["shape"], device=self.device))
            return t_hat, coords + eps

        # Precompute per-step host-resident tiled times tensors and EDM scalars once per block.
        ttnn_mod = tenstorrent.ttnn
        sched_info = []
        times_hosts = []
        for idx, (sigma_tm, sigma_t, gamma) in enumerate(steps):
            t_hat = sigma_tm * (1 + gamma)
            sig_t = torch.full((1,), t_hat, device=self.device)
            ps = sig_t.view(1, 1, 1)
            c_in_s = float(self.c_in(ps).item())
            c_skip_s = float(self.c_skip(ps).item())
            c_out_s = float(self.c_out(ps).item())
            b_lane = int(state[0]["coords"].shape[0])
            times_k = self.c_noise(torch.full((b_lane,), t_hat, device=self.device))
            times_hosts.append(models[0]._host_tt_time(times_k))
            sched_info.append((t_hat, self.noise_scale**2 * (t_hat**2 - sigma_tm**2),
                               c_in_s, c_skip_s, c_out_s, step_scale * (sigma_t - t_hat), ps))

        # Try cross-block shared persistent trace across all lanes (skips recapture on every block after block 0).
        p_items = []
        for L in state:
            _, r0, times0 = self._precondition(L["coords"], sched_info[0][0])
            p_items.append((L["model"], r0, times0, L["cond"]))
        prep_lanes = None
        if hasattr(models[0], "prepare_lanes_persistent"):
            prep_lanes = models[0].prepare_lanes_persistent(p_items)
        if prep_lanes is not None:
            for L, (tr_l, N_l) in zip(state, prep_lanes):
                L["tr"] = tr_l
                L["N_tr"] = N_l
                if tr_l.get("rm_in") and tr_l.get("pack_shape") is not None:
                    b_pk = torch.zeros((tr_l["B"], tr_l["N_padded"], 3), dtype=torch.bfloat16)
                    L["b_pk_n"] = b_pk[:, :N_l, :]
                    L["b_pk_v"] = b_pk.reshape(tr_l["pack_shape"])
                else:
                    L["b_pk_n"] = L["b_pk_v"] = None
        else:
            # Prime every lane (conditioning, lazy caches, input buffers) before any lane captures: a trace replays
            # over the DRAM that was free at its capture, which must not hold another lane's persistent state.
            for L, (_, r0, times0, _) in zip(state, p_items):
                L["model"].prime_traced(r0, times0, **L["cond"])

        def finish(L):
            t_hat, sigma_t, padded_sigma, noisy = L["pending"]
            denoised = self._denoised(padded_sigma, noisy, L["model"].collect_traced(L["handle"]))
            if self.alignment_reverse_diff:
                with torch.autocast("cuda", enabled=False):
                    noisy = weighted_rigid_align(noisy.float(), denoised.float(), L["mask"].float(),
                                                 L["mask"].float(), precomputed_w=L["w"])
                noisy = noisy.to(denoised)
            denoised_over_sigma = (noisy - denoised) / t_hat
            L["coords"] = noisy + step_scale * (sigma_t - t_hat) * denoised_over_sigma
            L["pending"] = None

        with torch.no_grad():
            for step_idx, (sigma_tm, sigma_t, gamma) in enumerate(steps):
                if progress_fn and step_idx % 10 == 0:
                    progress_fn("diffusion", step=step_idx, total=len(steps))
                _, _, c_in_k, _, _, _, ps_k = sched_info[step_idx]
                t_host_k = times_hosts[step_idx]
                for L in state:
                    if L["pending"] is not None:
                        finish(L)
                    t_hat, noisy = noisy_input(L, sigma_tm, gamma)
                    if prep_lanes is not None and L["b_pk_v"] is not None and int(noisy.shape[0]) == int(state[0]["coords"].shape[0]):
                        torch.mul(noisy, c_in_k, out=L["b_pk_n"])
                        r_host = ttnn_mod.from_torch(L["b_pk_v"], layout=ttnn_mod.ROW_MAJOR_LAYOUT,
                                                     dtype=ttnn_mod.bfloat16)
                        L["handle"] = L["model"].launch_prepared(L["tr"], L["N_tr"], r_host, t_host_k)
                        padded_sigma = ps_k
                    else:
                        padded_sigma, r_noisy, times = self._precondition(noisy, t_hat)
                        L["handle"] = L["model"].launch_traced(r_noisy, times, **L["cond"])
                    L["pending"] = (t_hat, sigma_t, padded_sigma, noisy)
            for L in state:
                finish(L)
        torch.set_rng_state(state[0]["rng"])
        outs = []
        for L in state:
            _write_sample_digest(L["coords"], L["rows"])
            L["model"].set_time_schedule(None)
            if L["model"] is not self.score_model:   # the first lane is reset with the module, like `sample`'s
                L["model"].reset_static_cache()
            outs.append(dict(sample_atom_coords=L["coords"], diff_token_repr=None))
        return outs

    def loss_weight(self, sigma):
        return (sigma**2 + self.sigma_data**2) / ((sigma * self.sigma_data) ** 2)

    def noise_distribution(self, batch_size):
        return (
            self.sigma_data
            * (
                self.P_mean
                + self.P_std * torch.randn((batch_size,), device=self.device)
            ).exp()
        )

    def forward(
        self,
        s_inputs,
        s_trunk,
        feats,
        diffusion_conditioning,
        multiplicity=1,
    ):
        # training diffusion step
        batch_size = feats["coords"].shape[0] // multiplicity

        if self.synchronize_sigmas:
            sigmas = self.noise_distribution(batch_size).repeat_interleave(
                multiplicity, 0
            )
        else:
            sigmas = self.noise_distribution(batch_size * multiplicity)
        padded_sigmas = rearrange(sigmas, "b -> b 1 1")

        atom_coords = feats["coords"]

        atom_mask = feats["atom_pad_mask"]
        atom_mask = atom_mask.repeat_interleave(multiplicity, 0)

        atom_coords = center_random_augmentation(
            atom_coords, atom_mask, augmentation=self.coordinate_augmentation
        )

        noise = torch.randn_like(atom_coords)
        noised_atom_coords = atom_coords + padded_sigmas * noise

        denoised_atom_coords = self.preconditioned_network_forward(
            noised_atom_coords,
            sigmas,
            network_condition_kwargs={
                "s_inputs": s_inputs,
                "s_trunk": s_trunk,
                "feats": feats,
                "multiplicity": multiplicity,
                "diffusion_conditioning": diffusion_conditioning,
            },
        )

        return {
            "denoised_atom_coords": denoised_atom_coords,
            "sigmas": sigmas,
            "aligned_true_atom_coords": atom_coords,
        }

    def compute_loss(
        self,
        feats,
        out_dict,
        add_smooth_lddt_loss=True,
        nucleotide_loss_weight=5.0,
        ligand_loss_weight=10.0,
        multiplicity=1,
        filter_by_plddt=0.0,
    ):
        with torch.autocast("cuda", enabled=False):
            denoised_atom_coords = out_dict["denoised_atom_coords"].float()
            sigmas = out_dict["sigmas"].float()

            resolved_atom_mask_uni = feats["atom_resolved_mask"].float()

            if filter_by_plddt > 0:
                plddt_mask = feats["plddt"] > filter_by_plddt
                resolved_atom_mask_uni = resolved_atom_mask_uni * plddt_mask.float()

            resolved_atom_mask = resolved_atom_mask_uni.repeat_interleave(
                multiplicity, 0
            )

            align_weights = denoised_atom_coords.new_ones(denoised_atom_coords.shape[:2])
            atom_type = (
                torch.bmm(
                    feats["atom_to_token"].float(),
                    feats["mol_type"].unsqueeze(-1).float(),
                )
                .squeeze(-1)
                .long()
            )
            atom_type_mult = atom_type.repeat_interleave(multiplicity, 0)

            align_weights = (
                align_weights
                * (
                    1
                    + nucleotide_loss_weight
                    * (
                        torch.eq(atom_type_mult, const.chain_type_ids["DNA"]).float()
                        + torch.eq(atom_type_mult, const.chain_type_ids["RNA"]).float()
                    )
                    + ligand_loss_weight
                    * torch.eq(
                        atom_type_mult, const.chain_type_ids["NONPOLYMER"]
                    ).float()
                ).float()
            )

            atom_coords = out_dict["aligned_true_atom_coords"].float()
            atom_coords_aligned_ground_truth = weighted_rigid_align(
                atom_coords.detach(),
                denoised_atom_coords.detach(),
                align_weights.detach(),
                mask=feats["atom_resolved_mask"]
                .float()
                .repeat_interleave(multiplicity, 0)
                .detach(),
            )

            # Cast back
            atom_coords_aligned_ground_truth = atom_coords_aligned_ground_truth.to(
                denoised_atom_coords
            )

            # weighted MSE loss of denoised atom positions
            mse_loss = (
                (denoised_atom_coords - atom_coords_aligned_ground_truth) ** 2
            ).sum(dim=-1)
            mse_loss = torch.sum(
                mse_loss * align_weights * resolved_atom_mask, dim=-1
            ) / (torch.sum(3 * align_weights * resolved_atom_mask, dim=-1) + 1e-5)

            # weight by sigma factor
            loss_weights = self.loss_weight(sigmas)
            mse_loss = (mse_loss * loss_weights).mean()

            total_loss = mse_loss

            # proposed auxiliary smooth lddt loss
            lddt_loss = self.zero
            if add_smooth_lddt_loss:
                lddt_loss = smooth_lddt_loss(
                    denoised_atom_coords,
                    feats["coords"],
                    torch.eq(atom_type, const.chain_type_ids["DNA"]).float()
                    + torch.eq(atom_type, const.chain_type_ids["RNA"]).float(),
                    coords_mask=resolved_atom_mask_uni,
                    multiplicity=multiplicity,
                )

                total_loss = total_loss + lddt_loss

            loss_breakdown = {
                "mse_loss": mse_loss,
                "smooth_lddt_loss": lddt_loss,
            }

        return {"loss": total_loss, "loss_breakdown": loss_breakdown}


class ConfidenceModule(nn.Module):
    """Algorithm 31"""

    def __init__(
        self,
        token_s,
        token_z,
        pairformer_args: dict,
        num_dist_bins=64,
        token_level_confidence=True,
        max_dist=22,
        add_s_to_z_prod=False,
        add_s_input_to_s=False,
        add_z_input_to_z=False,
        maximum_bond_distance=0,
        bond_type_feature=False,
        confidence_args: dict = None,
        compile_pairformer=False,
        fix_sym_check=False,
        cyclic_pos_enc=False,
        return_latent_feats=False,
        conditioning_cutoff_min=None,
        conditioning_cutoff_max=None,
        use_tenstorrent: bool = False,
        **kwargs,
    ):
        super().__init__()
        self.max_num_atoms_per_token = 23
        self.no_update_s = pairformer_args.get("no_update_s", False)
        boundaries = torch.linspace(2, max_dist, num_dist_bins - 1)
        self.register_buffer("boundaries", boundaries)
        self.dist_bin_pairwise_embed = nn.Embedding(num_dist_bins, token_z)
        init.gating_init_(self.dist_bin_pairwise_embed.weight)
        self.token_level_confidence = token_level_confidence

        self.s_to_z = LinearNoBias(token_s, token_z)
        self.s_to_z_transpose = LinearNoBias(token_s, token_z)
        init.gating_init_(self.s_to_z.weight)
        init.gating_init_(self.s_to_z_transpose.weight)

        self.add_s_to_z_prod = add_s_to_z_prod
        if add_s_to_z_prod:
            self.s_to_z_prod_in1 = LinearNoBias(token_s, token_z)
            self.s_to_z_prod_in2 = LinearNoBias(token_s, token_z)
            self.s_to_z_prod_out = LinearNoBias(token_z, token_z)
            init.gating_init_(self.s_to_z_prod_out.weight)

        self.s_inputs_norm = nn.LayerNorm(token_s)
        if not self.no_update_s:
            self.s_norm = nn.LayerNorm(token_s)
        self.z_norm = nn.LayerNorm(token_z)

        self.add_s_input_to_s = add_s_input_to_s
        if add_s_input_to_s:
            self.s_input_to_s = LinearNoBias(token_s, token_s)
            init.gating_init_(self.s_input_to_s.weight)

        self.add_z_input_to_z = add_z_input_to_z
        if add_z_input_to_z:
            self.rel_pos = RelativePositionEncoder(
                token_z, fix_sym_check=fix_sym_check, cyclic_pos_enc=cyclic_pos_enc
            )
            self.token_bonds = nn.Linear(
                1 if maximum_bond_distance == 0 else maximum_bond_distance + 2,
                token_z,
                bias=False,
            )
            self.bond_type_feature = bond_type_feature
            if bond_type_feature:
                self.token_bonds_type = nn.Embedding(len(const.bond_types) + 1, token_z)

            self.contact_conditioning = ContactConditioning(
                token_z=token_z,
                cutoff_min=conditioning_cutoff_min,
                cutoff_max=conditioning_cutoff_max,
            )
        pairformer_args["v2"] = True
        _, PairformerModule_, _, _ = _get_pytorch_modules()
        self.pairformer_stack = (
            tenstorrent.PairformerModule(8, 32, 4, 24, 16, True, mask01=True)
            if use_tenstorrent
            else PairformerModule_(
                token_s,
                token_z,
                **pairformer_args,
            )
        )
        self.return_latent_feats = return_latent_feats

        self.confidence_heads = ConfidenceHeads(
            token_s,
            token_z,
            token_level_confidence=token_level_confidence,
            **confidence_args,
        )

    def _tt_pair_device(self, z_device, multiplicity):
        """The device pair assembly for this call, or ``None`` when torch still owns it.

        Gated on the module, never on a model name: the trunk has to have left its pair tensor
        on the card, the head has to be a configuration ``PairAssemblyDevice`` implements, and
        one sample at a time -- the multi-sample path reaches here through its own sequential
        recursion, and each recursion reads the same device tensor because the assembly does not
        consume it.
        """
        if z_device is None or multiplicity != 1:
            return None
        if not tenstorrent.PairAssemblyDevice.supports_confidence(self):
            return None
        pair = getattr(self, "_tt_pair", None)
        if pair is None:
            pair = tenstorrent.PairAssemblyDevice.for_confidence(
                self, self.pairformer_stack.compute_kernel_config)
            self._tt_pair = pair
        return pair

    def _tt_heads_device(self, multiplicity):
        return device_conf_heads(self, multiplicity, "boltz2")

    def forward(
        self,
        s_inputs,  # Float['b n ts']
        s,  # Float['b n ts']
        z,  # Float['b n n tz'] or None when z_device + device distogram own every reader
        x_pred,  # Float['bm m 3']
        feats,
        pred_distogram_logits,
        multiplicity=1,
        run_sequentially=False,
        use_kernels: bool = False,
        z_device=None,
        distogram_module=None,
        contact_tt=None,
        fold_cache=None,
    ):
        if run_sequentially and multiplicity > 1:
            assert s.shape[0] == 1, "Not supported with batch size > 1"
            owned_contact_tt = None
            if contact_tt is None and distogram_module is not None and z_device is not None:
                heads_dev = self._tt_heads_device(1)
                if heads_dev is not None:
                    owned_contact_tt = heads_dev.contact_from_z(z_device[0], distogram_module)
                    contact_tt = owned_contact_tt
            out_dicts = []
            try:
                for sample_idx in range(multiplicity):
                    out_dicts.append(  # noqa: PERF401
                        self.forward(
                            s_inputs,
                            s,
                            z,
                            x_pred[sample_idx : sample_idx + 1],
                            feats,
                            pred_distogram_logits,
                            multiplicity=1,
                            run_sequentially=False,
                            use_kernels=use_kernels,
                            z_device=z_device,
                            distogram_module=distogram_module if contact_tt is None else None,
                            contact_tt=contact_tt,
                            fold_cache=fold_cache,
                        )
                    )
            finally:
                if owned_contact_tt is not None:
                    tenstorrent.free(owned_contact_tt)

            out_dict = {}
            for key in out_dicts[0]:
                if key != "pair_chains_iptm":
                    out_dict[key] = torch.cat([out[key] for out in out_dicts], dim=0)
                else:
                    pair_chains_iptm = {}
                    for chain_idx1 in out_dicts[0][key]:
                        chains_iptm = {}
                        for chain_idx2 in out_dicts[0][key][chain_idx1]:
                            chains_iptm[chain_idx2] = torch.cat(
                                [out[key][chain_idx1][chain_idx2] for out in out_dicts],
                                dim=0,
                            )
                        pair_chains_iptm[chain_idx1] = chains_iptm
                    out_dict[key] = pair_chains_iptm
            return out_dict

        s_inputs = self.s_inputs_norm(s_inputs)
        if not self.no_update_s:
            s = self.s_norm(s)

        if self.add_s_input_to_s:
            s = s + self.s_input_to_s(s_inputs)

        # Hoisted above the pair assembly. Nothing here reads z, both paths need `d` (the
        # confidence heads read it) and the distogram bucket index it produces, and on the
        # device path the index is what goes up instead of the embedding it selects.
        token_to_rep_atom = feats["token_to_rep_atom"]
        if len(x_pred.shape) == 4:
            B, mult, N, _ = x_pred.shape
            x_pred = x_pred.reshape(B * mult, N, -1)
        else:
            BM, N, _ = x_pred.shape
        x_pred_repr = _one_hot_gather(
            token_to_rep_atom, x_pred, cache=fold_cache, cache_key="token_to_rep_atom_idx"
        )
        d = torch.cdist(x_pred_repr, x_pred_repr)
        dist_index = torch.bucketize(d, self.boundaries, right=False)

        mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
        pair_mask = mask[:, :, None] * mask[:, None, :]

        seq_len = s.shape[1]
        s = s.repeat_interleave(multiplicity, 0)

        pair_device = self._tt_pair_device(z_device, multiplicity)
        heads_device = self._tt_heads_device(multiplicity)
        keep_z = heads_device is not None
        if pair_device is not None:
            z_tt = pair_device(s_inputs, feats, seq_len, z_device[1],
                               z_tt=z_device[0], dist_index=dist_index, fold_cache=fold_cache)
            s_t, z_t = self.pairformer_stack(
                s, None, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels,
                z_device=z_tt, seq_len=seq_len, keep_z_device=keep_z,
            )
        else:
            z = self.z_norm(z)

            if self.add_z_input_to_z:
                relative_position_encoding = self.rel_pos(feats)
                z = z + relative_position_encoding
                z = z + self.token_bonds(feats["token_bonds"].float())
                if self.bond_type_feature:
                    z = z + self.token_bonds_type(feats["type_bonds"].long())
                z = z + self.contact_conditioning(feats)

            z = (
                z
                + self.s_to_z(s_inputs)[:, :, None, :]
                + self.s_to_z_transpose(s_inputs)[:, None, :, :]
            )
            if self.add_s_to_z_prod:
                z = z + self.s_to_z_prod_out(
                    self.s_to_z_prod_in1(s_inputs)[:, :, None, :]
                    * self.s_to_z_prod_in2(s_inputs)[:, None, :, :]
                )

            z = z.repeat_interleave(multiplicity, 0)
            z = z + self.dist_bin_pairwise_embed(dist_index)

            s_t, z_t = self.pairformer_stack(
                s, z, mask=mask, pair_mask=pair_mask, use_kernels=use_kernels,
                **({"keep_z_device": True} if keep_z else {}),
            )

        # AF3 has residual connections, we remove them
        s = s_t
        z = z_t

        pair_dev = None
        if keep_z:
            owned_contact_tt = None
            if contact_tt is None and distogram_module is not None and z_device is not None:
                owned_contact_tt = heads_device.contact_from_z(z_device[0], distogram_module)
                contact_tt = owned_contact_tt
            try:
                # `z` is the device tensor, not a host one: the heads read it in place and hand back
                # the [1, n, n] reductions that are all anyone downstream wants.
                pair_dev = heads_device(z, feats["asym_id"], conf_heads_bins(heads_device, mask),
                                        seq_len, int(z.shape[1]), contact_tt=contact_tt)
            finally:
                if owned_contact_tt is not None:
                    tenstorrent.free(owned_contact_tt)
            z = None

        out_dict = {}

        if self.return_latent_feats:
            out_dict["s_conf"] = s
            out_dict["z_conf"] = z

        # confidence heads
        out_dict.update(
            self.confidence_heads(
                s=s,
                z=z,
                x_pred=x_pred,
                d=d,
                feats=feats,
                multiplicity=multiplicity,
                pred_distogram_logits=pred_distogram_logits,
                pair_dev=pair_dev,
                fold_cache=fold_cache,
            )
        )
        return out_dict


class AffinityModule(nn.Module):
    """Algorithm 31"""

    def __init__(
        self,
        token_s,
        token_z,
        pairformer_args: dict,
        transformer_args: dict,
        num_dist_bins=64,
        max_dist=22,
        groups: dict = {},
        use_tenstorrent: bool = False,
        use_cross_transformer: bool = False,
    ):
        super().__init__()
        # Newer affinity checkpoints carry this flag in their hparams. The public
        # Boltz-2 affinity weights set it to False, and this Tenstorrent port
        # implements only that path; accept the kwarg so load_from_checkpoint
        # doesn't crash, and fail loudly if a checkpoint ever needs the
        # cross-transformer variant.
        if use_cross_transformer:
            raise NotImplementedError(
                "AffinityModule: use_cross_transformer=True is not supported by this implementation."
            )
        self.use_tenstorrent = use_tenstorrent
        boundaries = torch.linspace(2, max_dist, num_dist_bins - 1)
        self.register_buffer("boundaries", boundaries)
        self.dist_bin_pairwise_embed = nn.Embedding(num_dist_bins, token_z)
        init.gating_init_(self.dist_bin_pairwise_embed.weight)

        self.s_to_z_prod_in1 = LinearNoBias(token_s, token_z)
        self.s_to_z_prod_in2 = LinearNoBias(token_s, token_z)

        self.z_norm = nn.LayerNorm(token_z)
        self.z_linear = LinearNoBias(token_z, token_z)

        self.pairwise_conditioner = PairwiseConditioning(
            token_z=token_z,
            dim_token_rel_pos_feats=token_z,
            num_transitions=2,
        )
        _, _, PairformerNoSeqModule_, _ = _get_pytorch_modules()
        self.pairformer_stack = (
            tenstorrent.PairformerModule(
                pairformer_args["num_blocks"], 32, 4, None, None, False, affinity=True, mask01=True
            )
            if use_tenstorrent
            else PairformerNoSeqModule_(token_z, **pairformer_args)
        )
        self.affinity_heads = AffinityHeadsTransformer(
            token_z,
            transformer_args["token_s"],
            transformer_args["num_blocks"],
            transformer_args["num_heads"],
            transformer_args["activation_checkpointing"],
            groups=groups,
        )

    def forward(
        self,
        s_inputs,
        z,
        x_pred,
        feats,
        multiplicity=1,
        use_kernels=False,
    ):
        # Host fp32 path: the trunk ships bf16 tensors off-device; cast to fp32 so
        # the PyTorch pairformer/heads (fp32 weights) run without dtype mismatch
        # and without bf16 accumulation bias in the affinity scalar.
        if not self.use_tenstorrent:
            z = z.float()
            s_inputs = s_inputs.float()
            x_pred = x_pred.float()
        z = self.z_linear(self.z_norm(z))
        z = z.repeat_interleave(multiplicity, 0)

        z = (
            z
            + self.s_to_z_prod_in1(s_inputs)[:, :, None, :]
            + self.s_to_z_prod_in2(s_inputs)[:, None, :, :]
        )

        token_to_rep_atom = feats["token_to_rep_atom"]
        token_to_rep_atom = token_to_rep_atom.repeat_interleave(multiplicity, 0)
        if len(x_pred.shape) == 4:
            B, mult, N, _ = x_pred.shape
            x_pred = x_pred.reshape(B * mult, N, -1)
        else:
            BM, N, _ = x_pred.shape
            B = BM // multiplicity
            mult = multiplicity
        x_pred_repr = torch.bmm(token_to_rep_atom.float(), x_pred)
        d = torch.cdist(x_pred_repr, x_pred_repr)

        distogram = (d.unsqueeze(-1) > self.boundaries).sum(dim=-1).long()
        distogram = self.dist_bin_pairwise_embed(distogram)

        z = z + self.pairwise_conditioner(z_trunk=z, token_rel_pos_feats=distogram)

        pad_token_mask = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
        rec_mask = (feats["mol_type"] == 0).repeat_interleave(multiplicity, 0)
        rec_mask = rec_mask * pad_token_mask
        lig_mask = (
            feats["affinity_token_mask"]
            .repeat_interleave(multiplicity, 0)
            .to(torch.bool)
        )
        lig_mask = lig_mask * pad_token_mask
        cross_pair_mask = (
            lig_mask[:, :, None] * rec_mask[:, None, :]
            + rec_mask[:, :, None] * lig_mask[:, None, :]
            + lig_mask[:, :, None] * lig_mask[:, None, :]
        )
        z = (
            self.pairformer_stack(None, z, pair_mask=cross_pair_mask)[1]
            if self.use_tenstorrent
            else self.pairformer_stack(
                z=z, pair_mask=cross_pair_mask, use_kernels=use_kernels
            )
        )

        out_dict = {}

        # affinity heads
        out_dict.update(
            self.affinity_heads(z=z, feats=feats, multiplicity=multiplicity)
        )

        return out_dict


# ============================================================================
# BOLTZ2 MAIN MODEL
# ============================================================================


def _trajectory_dump_from_env():
    """The command-line switch for AtomDiffusion.sample's trajectory hook.

    TT_BIO_TRAJECTORY_DIR=<dir> saves every sampler state as <dir>/step_NNN.npy (float32,
    [samples, atoms, 3]; step -1 is the initial noise, saved as step_-01) and the network's
    prediction next to it as x0_NNN.npy. Unset, there is no hook at all.
    """
    out = os.environ.get("TT_BIO_TRAJECTORY_DIR")
    if not out:
        return None
    os.makedirs(out, exist_ok=True)

    def dump(step, coords, denoised):
        np.save(os.path.join(out, f"step_{step:03d}.npy"), coords.detach().float().cpu().numpy())
        if denoised is not None:
            np.save(os.path.join(out, f"x0_{step:03d}.npy"), denoised.detach().float().cpu().numpy())
    return dump

class Boltz2(nn.Module):
    """Boltz2 model."""

    def __init__(
        self,
        atom_s: int,
        atom_z: int,
        token_s: int,
        token_z: int,
        num_bins: int,
        training_args: dict[str, Any] = None,
        validation_args: dict[str, Any] = None,
        embedder_args: dict[str, Any] = None,
        msa_args: dict[str, Any] = None,
        pairformer_args: dict[str, Any] = None,
        score_model_args: dict[str, Any] = None,
        diffusion_process_args: dict[str, Any] = None,
        diffusion_loss_args: dict[str, Any] = None,
        confidence_model_args: Optional[dict[str, Any]] = None,
        affinity_model_args: Optional[dict[str, Any]] = None,
        affinity_model_args1: Optional[dict[str, Any]] = None,
        affinity_model_args2: Optional[dict[str, Any]] = None,
        num_val_datasets: int = 1,
        atom_feature_dim: int = 128,
        template_args: Optional[dict] = None,
        confidence_prediction: bool = True,
        affinity_prediction: bool = False,
        affinity_ensemble: bool = False,
        affinity_mw_correction: bool = True,
        run_trunk_and_structure: bool = True,
        skip_run_structure: bool = False,
        token_level_confidence: bool = True,
        alpha_pae: float = 0.0,
        structure_prediction_training: bool = False,
        validate_structure: bool = True,
        atoms_per_window_queries: int = 32,
        atoms_per_window_keys: int = 128,
        compile_pairformer: bool = False,
        compile_structure: bool = False,
        compile_confidence: bool = False,
        compile_affinity: bool = False,
        compile_msa: bool = False,
        exclude_ions_from_lddt: bool = False,
        ema: bool = False,
        ema_decay: float = 0.999,
        min_dist: float = 2.0,
        max_dist: float = 22.0,
        predict_args: Optional[dict[str, Any]] = None,
        fix_sym_check: bool = False,
        cyclic_pos_enc: bool = False,
        aggregate_distogram: bool = True,
        bond_type_feature: bool = False,
        use_no_atom_char: bool = False,
        no_random_recycling_training: bool = False,
        use_atom_backbone_feat: bool = False,
        use_residue_feats_atoms: bool = False,
        conditioning_cutoff_min: float = 4.0,
        conditioning_cutoff_max: float = 20.0,
        steering_args: Optional[dict] = None,
        use_templates: bool = False,
        compile_templates: bool = False,
        predict_bfactor: bool = False,
        log_loss_every_steps: int = 50,
        checkpoint_diffusion_conditioning: bool = False,
        use_templates_v2: bool = False,
        use_kernels: bool = False,
        use_tenstorrent: bool = False,
        trace: bool = False,
        diffusion_trace: bool = False,
    ) -> None:
        super().__init__()
        self._levers = (tenstorrent.model_levers(
            *((WH_LEVERS_NORMAL, WH_LEVERS_FAST) if tenstorrent.is_wormhole() else (BH_LEVERS_NORMAL, BH_LEVERS_FAST)))
                        if use_tenstorrent else frozenset())
        self._bh_fast_knobs = (
            use_tenstorrent
            and not tenstorrent.is_wormhole()
            and {"acc_off", "trimul_bres_bh"} <= self._levers
        )
        self._wh_fast_knobs = (
            use_tenstorrent
            and tenstorrent.is_wormhole()
            and {"acc_off", "dit_gres_64", "dit_qkvg_64"} <= self._levers
        )
        # Reserve the DiT trace region BEFORE any module opens the device: the first
        # get_device() opens, so this must precede module construction.
        if diffusion_trace:
            from tt_bio.tenstorrent import get_device
            get_device(trace="diffusion")
        
        # Store all hyperparameters for checkpoint loading
        self.hparams = {
            "atom_s": atom_s,
            "atom_z": atom_z,
            "token_s": token_s,
            "token_z": token_z,
            "num_bins": num_bins,
            "training_args": training_args or {},
            "validation_args": validation_args or {},
            "embedder_args": embedder_args or {},
            "msa_args": msa_args or {},
            "pairformer_args": pairformer_args or {},
            "score_model_args": score_model_args or {},
            "diffusion_process_args": diffusion_process_args or {},
            "diffusion_loss_args": diffusion_loss_args or {},
            "confidence_model_args": confidence_model_args,
            "affinity_model_args": affinity_model_args,
            "affinity_model_args1": affinity_model_args1,
            "affinity_model_args2": affinity_model_args2,
            "num_val_datasets": num_val_datasets,
            "atom_feature_dim": atom_feature_dim,
            "template_args": template_args,
            "confidence_prediction": confidence_prediction,
            "affinity_prediction": affinity_prediction,
            "affinity_ensemble": affinity_ensemble,
            "affinity_mw_correction": affinity_mw_correction,
            "run_trunk_and_structure": run_trunk_and_structure,
            "skip_run_structure": skip_run_structure,
            "token_level_confidence": token_level_confidence,
            "alpha_pae": alpha_pae,
            "structure_prediction_training": structure_prediction_training,
            "validate_structure": validate_structure,
            "atoms_per_window_queries": atoms_per_window_queries,
            "atoms_per_window_keys": atoms_per_window_keys,
            "compile_pairformer": compile_pairformer,
            "compile_structure": compile_structure,
            "compile_confidence": compile_confidence,
            "compile_affinity": compile_affinity,
            "compile_msa": compile_msa,
            "exclude_ions_from_lddt": exclude_ions_from_lddt,
            "ema": ema,
            "ema_decay": ema_decay,
            "min_dist": min_dist,
            "max_dist": max_dist,
            "predict_args": predict_args,
            "fix_sym_check": fix_sym_check,
            "cyclic_pos_enc": cyclic_pos_enc,
            "aggregate_distogram": aggregate_distogram,
            "bond_type_feature": bond_type_feature,
            "use_no_atom_char": use_no_atom_char,
            "no_random_recycling_training": no_random_recycling_training,
            "use_atom_backbone_feat": use_atom_backbone_feat,
            "use_residue_feats_atoms": use_residue_feats_atoms,
            "conditioning_cutoff_min": conditioning_cutoff_min,
            "conditioning_cutoff_max": conditioning_cutoff_max,
            "steering_args": steering_args,
            "use_templates": use_templates,
            "compile_templates": compile_templates,
            "predict_bfactor": predict_bfactor,
            "log_loss_every_steps": log_loss_every_steps,
            "checkpoint_diffusion_conditioning": checkpoint_diffusion_conditioning,
            "use_templates_v2": use_templates_v2,
            "use_kernels": use_kernels,
            "use_tenstorrent": use_tenstorrent,
            "trace": trace,
            "diffusion_trace": diffusion_trace,
        }
        self.trace = trace
        self.progress_fn = None  # optional callback: fn(stage, step=0, total=0)
        self.dump_fn = _trajectory_dump_from_env()  # None unless TT_BIO_TRAJECTORY_DIR is set

        # Inference configuration
        self.predict_args = predict_args
        self.steering_args = steering_args
        self.use_kernels = use_kernels
        self.use_tenstorrent = use_tenstorrent
        self.bond_type_feature = bond_type_feature
        self.is_pairformer_compiled = False
        self.is_msa_compiled = False
        self.is_template_compiled = False

        # Input embeddings
        full_embedder_args = {
            "atom_s": atom_s,
            "atom_z": atom_z,
            "token_s": token_s,
            "token_z": token_z,
            "atoms_per_window_queries": atoms_per_window_queries,
            "atoms_per_window_keys": atoms_per_window_keys,
            "atom_feature_dim": atom_feature_dim,
            "use_no_atom_char": use_no_atom_char,
            "use_atom_backbone_feat": use_atom_backbone_feat,
            "use_residue_feats_atoms": use_residue_feats_atoms,
            **embedder_args,
        }
        self.input_embedder = InputEmbedder(**full_embedder_args)

        self.s_init = nn.Linear(token_s, token_s, bias=False)
        self.z_init_1 = nn.Linear(token_s, token_z, bias=False)
        self.z_init_2 = nn.Linear(token_s, token_z, bias=False)

        self.rel_pos = RelativePositionEncoder(
            token_z, fix_sym_check=fix_sym_check, cyclic_pos_enc=cyclic_pos_enc
        )

        self.token_bonds = nn.Linear(1, token_z, bias=False)
        self.bond_type_feature = bond_type_feature
        if bond_type_feature:
            self.token_bonds_type = nn.Embedding(len(const.bond_types) + 1, token_z)

        self.contact_conditioning = ContactConditioning(
            token_z=token_z,
            cutoff_min=conditioning_cutoff_min,
            cutoff_max=conditioning_cutoff_max,
        )

        # Normalization layers
        self.s_norm = nn.LayerNorm(token_s)
        self.z_norm = nn.LayerNorm(token_z)

        # Recycling projections
        self.s_recycle = nn.Linear(token_s, token_s, bias=False)
        self.z_recycle = nn.Linear(token_z, token_z, bias=False)
        init.gating_init_(self.s_recycle.weight)
        init.gating_init_(self.z_recycle.weight)

        # Set compile rules
        # Big models hit the default cache limit (8)
        torch._dynamo.config.cache_size_limit = 512  # noqa: SLF001
        torch._dynamo.config.accumulated_cache_size_limit = 512  # noqa: SLF001

        # Pairwise stack
        self.use_templates = use_templates
        # The affinity model re-runs its own 64-block pairformer trunk to make the z
        # that feeds the affinity head, and that head is unusually precision
        # sensitive: the affinity scalar's mean-over-pooled-pair reduction turns
        # bf16 storage rounding in z into a ~0.19 log10(IC50) offset. So the affinity
        # trunk's pairformer runs in fp32 on device (Fp32PairformerModule); MSA,
        # templates, recycle projections, diffusion and confidence take the ordinary
        # device path. The structure model has affinity_prediction=False and is
        # byte-for-byte unchanged.
        self.affinity_trunk_fp32 = affinity_prediction and use_tenstorrent
        if use_templates:
            if use_templates_v2:
                self.template_module = TemplateV2Module(
                    token_z, use_tenstorrent=use_tenstorrent, **template_args
                )
            else:
                self.template_module = TemplateModule(token_z, **template_args)
            if compile_templates:
                self.is_template_compiled = True
                self.template_module = torch.compile(
                    self.template_module,
                    dynamic=False,
                    fullgraph=False,
                )

        _, PairformerModule_, _, MSAModule_ = _get_pytorch_modules()
        self.msa_module = (
            tenstorrent.MSAModule(
                n_blocks=4,
                avg_head_dim=32,
                avg_n_heads=8,
                tri_att_head_dim=32,
                tri_att_n_heads=4,
                mask01=True,
            )
            if use_tenstorrent
            else MSAModule_(
                token_z=token_z,
                token_s=token_s,
                **msa_args,
            )
        )
        if compile_msa:
            self.is_msa_compiled = True
            self.msa_module = torch.compile(
                self.msa_module,
                dynamic=False,
                fullgraph=False,
            )
        self.pairformer_module = (
            tenstorrent.Fp32PairformerModule(64, 32, 4, 24, 16, True)
            if self.affinity_trunk_fp32
            else tenstorrent.PairformerModule(
                64, 32, 4, 24, 16, True,
                tri_att_sdpa_hifi=tenstorrent.triatt_sdpa_hifi_site("boltz2.trunk"),
                mask01=True,
            )
            if use_tenstorrent
            else PairformerModule_(token_s, token_z, **pairformer_args)
        )
        if use_tenstorrent:
            # The trunk's own matmul fidelity (the `trunk_hifi3` lever), as Protenix-v2's trunk
            # takes it. Without the lever or TT_BIO_TRUNK_MATH_FIDELITY it is HiFi4, as before.
            with tenstorrent.levers(self._levers):
                for trunk in (self.msa_module,) + (
                        () if self.affinity_trunk_fp32 else (self.pairformer_module,)):
                    trunk.compute_kernel_config = tenstorrent.trunk_compute_kernel_config(
                        trunk.compute_kernel_config)
        if compile_pairformer:
            self.is_pairformer_compiled = True
            self.pairformer_module = torch.compile(
                self.pairformer_module,
                dynamic=False,
                fullgraph=False,
            )

        self.checkpoint_diffusion_conditioning = checkpoint_diffusion_conditioning
        self.diffusion_conditioning = DiffusionConditioning(
            token_s=token_s,
            token_z=token_z,
            atom_s=atom_s,
            atom_z=atom_z,
            atoms_per_window_queries=atoms_per_window_queries,
            atoms_per_window_keys=atoms_per_window_keys,
            atom_encoder_depth=score_model_args["atom_encoder_depth"],
            atom_encoder_heads=score_model_args["atom_encoder_heads"],
            token_transformer_depth=score_model_args["token_transformer_depth"],
            token_transformer_heads=score_model_args["token_transformer_heads"],
            atom_decoder_depth=score_model_args["atom_decoder_depth"],
            atom_decoder_heads=score_model_args["atom_decoder_heads"],
            atom_feature_dim=atom_feature_dim,
            conditioning_transition_layers=score_model_args[
                "conditioning_transition_layers"
            ],
            use_no_atom_char=use_no_atom_char,
            use_atom_backbone_feat=use_atom_backbone_feat,
            use_residue_feats_atoms=use_residue_feats_atoms,
        )

        # Output modules
        # Pass 3 (release-gated, DEFAULT OFF): the affinity model re-runs its OWN
        # diffusion (5 samples, 200 steps, recycling 5, separate boltz2_aff.ckpt) to
        # produce the coords that condition the affinity head's pairwise rep. Pass 2
        # hypothesized the residual ~0.06 log10(IC50) gap was bf16 bias in those
        # device diffusion coords and that running the affinity diffusion in fp32 on
        # host (conditioning is already host fp32; only the score model moves) would
        # close it. A clean same-session A/B (3 seeds) DISCONFIRMED that: fp32 host
        # diffusion does NOT shrink the systematic offset — it grows X 0.061->0.098
        # and widens per-seed dev variance D 0.028->0.077 (vs ref R=0.010), so the
        # within-noise-floor gate only flips by inflating the floor, not by matching
        # the reference. Default OFF because it regresses the parity distance and
        # ~doubles the affinity-target wall-clock (~116 s -> ~255 s); kept as an A/B
        # lever (set BOLTZ2_AFFINITY_DIFFUSION_FP32_HOST=1) for future investigation.
        # Scoped to the affinity model only (affinity_prediction=True): the
        # structure model has affinity_prediction=False so _diff_use_tt ==
        # use_tenstorrent and its diffusion is byte-for-byte unchanged.
        self.affinity_diffusion_fp32_host = (
            affinity_prediction
            and env_flag("BOLTZ2_AFFINITY_DIFFUSION_FP32_HOST", False)
        )
        _diff_use_tt = use_tenstorrent and not self.affinity_diffusion_fp32_host
        self.structure_module = AtomDiffusion(
            score_model_args={
                "token_s": token_s,
                "atom_s": atom_s,
                "atoms_per_window_queries": atoms_per_window_queries,
                "atoms_per_window_keys": atoms_per_window_keys,
                **score_model_args,
            },
            compile_score=compile_structure,
            use_tenstorrent=_diff_use_tt,
            diffusion_trace=diffusion_trace,
            **diffusion_process_args,
        )
        self.distogram_module = DistogramModule(
            token_z,
            num_bins,
        )
        self.predict_bfactor = predict_bfactor
        if predict_bfactor:
            self.bfactor_module = BFactorModule(token_s, num_bins)

        self.confidence_prediction = confidence_prediction
        self.affinity_prediction = affinity_prediction
        self.affinity_ensemble = affinity_ensemble
        self.affinity_mw_correction = affinity_mw_correction
        self.run_trunk_and_structure = run_trunk_and_structure
        self.skip_run_structure = skip_run_structure
        self.token_level_confidence = token_level_confidence
        self.alpha_pae = alpha_pae
        self.structure_prediction_training = structure_prediction_training

        if self.confidence_prediction:
            self.confidence_module = ConfidenceModule(
                token_s,
                token_z,
                token_level_confidence=token_level_confidence,
                bond_type_feature=bond_type_feature,
                fix_sym_check=fix_sym_check,
                cyclic_pos_enc=cyclic_pos_enc,
                conditioning_cutoff_min=conditioning_cutoff_min,
                conditioning_cutoff_max=conditioning_cutoff_max,
                use_tenstorrent=use_tenstorrent,
                **confidence_model_args,
            )
            if compile_confidence:
                self.confidence_module = torch.compile(
                    self.confidence_module, dynamic=False, fullgraph=False
                )

        if self.affinity_prediction:
            # The affinity pairformer + heads are far more precision-sensitive than
            # the structure trunk: the reference runs the whole affinity module in
            # fp32 (torch.autocast("cuda", enabled=False) in Boltz2.forward), and the
            # affinity scalar is a mean over a pooled pair representation where a
            # small bf16 bias becomes a systematic log10(IC50) shift. Running the
            # affinity pairformer (8 + 4 blocks, small) and heads in fp32 on host
            # removes that bias while the expensive trunk/diffusion stays on device.
            # Gated by BOLTZ2_AFFINITY_FP32_HOST (default on) so it can be A/B'd.
            _aff_host_fp32 = env_flag("BOLTZ2_AFFINITY_FP32_HOST", True)
            _aff_use_tt = False if _aff_host_fp32 else use_tenstorrent
            if self.affinity_ensemble:
                self.affinity_module1 = AffinityModule(
                    token_s,
                    token_z,
                    use_tenstorrent=_aff_use_tt,
                    **affinity_model_args1,
                )
                self.affinity_module2 = AffinityModule(
                    token_s,
                    token_z,
                    use_tenstorrent=_aff_use_tt,
                    **affinity_model_args2,
                )
                if compile_affinity:
                    self.affinity_module1 = torch.compile(
                        self.affinity_module1, dynamic=False, fullgraph=False
                    )
                    self.affinity_module2 = torch.compile(
                        self.affinity_module2, dynamic=False, fullgraph=False
                    )
            else:
                self.affinity_module = AffinityModule(
                    token_s,
                    token_z,
                    use_tenstorrent=use_tenstorrent,
                    **affinity_model_args,
                )
                if compile_affinity:
                    self.affinity_module = torch.compile(
                        self.affinity_module, dynamic=False, fullgraph=False
                    )

        # Remove grad from weights they are not trained for ddp
        if not structure_prediction_training:
            for name, param in self.named_parameters():
                if (
                    name.split(".")[0] not in ["confidence_module", "affinity_module"]
                    and "out_token_feat_update" not in name
                ):
                    param.requires_grad = False

    def _tt_trunk_module(self):
        """Lazily build the device-resident trunk driver (TT path only).

        Reuses the inner MSA/Pairformer device modules owned by the existing
        wrappers (created during state-dict load) plus a TrunkRecycle built from
        the already-loaded recycle weights. Cached after first use.
        """
        trunk = getattr(self, "_tt_trunk", None)
        if trunk is None:
            recycle = tenstorrent.TrunkRecycle(
                self.s_norm, self.z_norm, self.s_recycle, self.z_recycle,
                self.msa_module.compute_kernel_config,
            )
            tmpl_recycle = None
            if getattr(self, "use_templates", False) and getattr(self, "template_module", None) is not None:
                tmpl_mod = (
                    self.template_module._orig_mod  # noqa: SLF001
                    if getattr(self, "is_template_compiled", False)
                    else self.template_module
                )
                tmpl_recycle = tenstorrent.TemplateRecycle(
                    tmpl_mod, self.msa_module.compute_kernel_config
                )
            trunk = tenstorrent.TrunkModule(
                recycle, self.msa_module.module, self.pairformer_module.module,
                template_recycle=tmpl_recycle,
            )
            self._tt_trunk = trunk
        return trunk

    def _tt_zinit_module(self):
        """Lazily build the device z_init assembly (TT path only). Cached."""
        zi = getattr(self, "_tt_zinit", None)
        if zi is None:
            zi = tenstorrent.PairAssemblyDevice.for_trunk(
                self, self.msa_module.compute_kernel_config)
            self._tt_zinit = zi
        return zi

    def _tt_cond_module(self):
        """Lazily build the device pair-conditioning module (TT path only). Cached."""
        cond = getattr(self, "_tt_cond", None)
        if cond is None:
            dc = self.diffusion_conditioning
            weight, bias, _shape, eps = _fuse_bias_stack(dc.token_trans_proj_z)
            cond = tenstorrent.PairConditioningDevice(
                dc.pairwise_conditioner, weight, bias, eps, dc.atom_encoder.z_to_p_trans,
                self.msa_module.compute_kernel_config,
            )
            self._tt_cond = cond
        return cond

    def _tt_atom_pair_module(self):
        """Lazily build the device atom-pair module (``atomp_dev``, TT path only). Cached."""
        mod = getattr(self, "_tt_atom_pair", None)
        if mod is None:
            dc = self.diffusion_conditioning
            mod = tenstorrent.AtomPairDevice(
                dc.atom_encoder, _fuse_bias_stack(dc.atom_enc_proj_z),
                _fuse_bias_stack(dc.atom_dec_proj_z), self.msa_module.compute_kernel_config,
            )
            self._tt_atom_pair = mod
        return mod

    def _tt_input_atom_module(self):
        """Lazily build the input embedder's device atom encoder (``ie_dev``, TT path only). Cached."""
        mod = getattr(self, "_tt_input_atom", None)
        if mod is None:
            mod = tenstorrent.InputAtomEncoderDevice(self.input_embedder, self.msa_module.compute_kernel_config)
            self._tt_input_atom = mod
        return mod

    @contextlib.contextmanager
    def wh_fast_scope(self):
        """Apply Boltz-2 Wormhole --fast non-LoFi module knobs for the duration of a call."""
        if not getattr(self, "_wh_fast_knobs", False):
            yield
            return
        saved = _apply_knob_table(_B2_WH_FAST_KNOBS)
        try:
            yield
        finally:
            for mod, attr, prev in reversed(saved):
                setattr(mod, attr, prev)

    @contextlib.contextmanager
    def bh_fast_scope(self):
        """Apply Boltz-2 Blackhole --fast c_z=128 trunk module knobs for the duration of a call."""
        if not getattr(self, "_bh_fast_knobs", False):
            yield
            return
        import importlib
        saved = _apply_knob_table(_B2_BH_FAST_KNOBS)
        tt_mod = importlib.import_module("tt_bio.trimul_tail")
        prev_nb = tt_mod.T1_NB
        saved.append((tt_mod, "T1_NB", prev_nb))
        tt_mod.T1_NB = {**dict(prev_nb), **_B2_T1_NB_8}
        tln_mod = importlib.import_module("tt_bio.triatt_ln")
        saved.append((tln_mod, "LN_FIDELITY", tln_mod.LN_FIDELITY))
        importlib_ttnn = importlib.import_module("ttnn")
        tln_mod.LN_FIDELITY = importlib_ttnn.MathFidelity.LoFi
        try:
            yield
        finally:
            for mod, attr, prev in reversed(saved):
                setattr(mod, attr, prev)

    @_under_levers
    def load_state_dict(self, *a, **kw):
        # The device modules are built here (TorchWrapper._load_from_state_dict).
        return super().load_state_dict(*a, **kw)

    def program_signature(self, feats, num_sampling_steps=None, diffusion_samples=1,
                          max_parallel_samples=None, run_confidence_sequentially=False) -> tuple:
        """What the device programs of one `forward` depend on: equal signatures, equal programs.

        Every feature tensor's shape (tokens, atoms, MSA rows, templates, batch), the arguments
        that set the sample axis (diffusion samples, their chunking, sequential confidence) and
        the step count, and the model itself: the structure and affinity models share the
        device's one program cache but fold under different lever sets and precisions.
        """
        return (tenstorrent.input_shapes(feats), self._levers, bool(self.affinity_prediction),
                num_sampling_steps, int(diffusion_samples), max_parallel_samples,
                bool(run_confidence_sequentially))

    @_under_levers
    def forward(
        self,
        feats: dict[str, Tensor],
        recycling_steps: int = 0,
        num_sampling_steps: Optional[int] = None,
        diffusion_samples: int = 1,
        max_parallel_samples: Optional[int] = None,
        run_confidence_sequentially: bool = False,
        need_z: bool = True,
        need_pdistogram: bool = True,
    ) -> dict[str, Tensor]:
        steps = self._fold_steps(feats, recycling_steps, num_sampling_steps, diffusion_samples,
                                 max_parallel_samples, run_confidence_sequentially,
                                 need_z=need_z, need_pdistogram=need_pdistogram)
        try:
            sample_kwargs = next(steps)
            while True:
                with torch.autocast("cuda", enabled=False):
                    struct_out = self.structure_module.sample(**sample_kwargs)
                sample_kwargs = steps.send(struct_out)
        except StopIteration as done:
            return done.value

    @_under_levers
    def forward_many(
        self,
        feats_list: list,
        recycling_steps: int = 0,
        num_sampling_steps: Optional[int] = None,
        need_z: bool = True,
        need_pdistogram: bool = True,
        member_seeds: Optional[list] = None,
    ) -> list:
        """Several folds, one sample each, with ONE diffusion rollout for all of them.

        Each fold runs its own trunk and conditioning, exactly as `forward` does; the sampler then
        denoises every fold's structure in the same device calls, its conditioning stacked on the batch
        axis (a diffusion step at one sample leaves most of the chip idle), and each fold finishes with
        its own confidence head. The folds must share token and atom counts. Returns one `forward`
        output per fold, in order.
        """
        if len(feats_list) == 1:
            return [self.forward(feats_list[0], recycling_steps, num_sampling_steps,
                                 need_z=need_z, need_pdistogram=need_pdistogram)]
        assert self.use_tenstorrent and self.run_trunk_and_structure and not self.skip_run_structure \
            and not self.affinity_prediction, "forward_many: the device structure path, no affinity"
        fold_caches = [{} for _ in feats_list]
        ie_bs = int(getattr(tenstorrent.InputAtomEncoderDevice, "BATCH_IE", 0)) if self.use_tenstorrent else 0
        if ie_bs > 1 and tenstorrent.lever("ie_dev") and len(feats_list) > 1:
            ie_mod = self._tt_input_atom_module()
            for start in range(0, len(feats_list), ie_bs):
                end = min(len(feats_list), start + ie_bs)
                a_list = ie_mod.encode_many(feats_list[start:end], fold_caches[start:end])
                for j, a_t in enumerate(a_list):
                    fold_caches[start + j]["_precomputed_atom_a"] = a_t
        runs = [self._fold_steps(f, recycling_steps, num_sampling_steps, 1, None, False,
                                 need_z=need_z, need_pdistogram=need_pdistogram, fold_cache=fc)
                for f, fc in zip(feats_list, fold_caches)]
        kws = [next(r) for r in runs]
        stack = tenstorrent.stack_structures
        k0 = kws[0]
        conds = [k["diffusion_conditioning"] for k in kws]
        keys = conds[0]["to_keys"]
        assert all(c["to_keys"].keywords["indexing_matrix"].shape == keys.keywords["indexing_matrix"].shape
                   for c in conds), "forward_many: the folds' atom counts differ"
        # The served sampler keeps contact guidance on, and its two potentials read one fold's feats. With no
        # contact pair and no forced template they return zeros_like(coords) before anything else
        # (`compute_gradient`), so for such folds turning it off changes no bit; any other batch is refused.
        steer = dict(k0["steering_args"])
        if steer["contact_guidance_update"]:
            free = all(k["feats"]["contact_pair_index"].shape[-1] == 0
                       and not bool(k["feats"].get("template_force", torch.zeros(1)).any()) for k in kws)
            assert free, "forward_many: contact or template constraints need per-fold guidance"
            steer["contact_guidance_update"] = False
        def stacked(ks):
            cs = [k["diffusion_conditioning"] for k in ks]
            return dict(
                k0, steering_args=steer,
                s_trunk=stack([k["s_trunk"] for k in ks]),
                s_inputs=stack([k["s_inputs"] for k in ks]),
                atom_mask=stack([k["atom_mask"] for k in ks]),
                feats={n: stack([k["feats"][n] for k in ks]) for n in ("atom_pad_mask", "atom_to_token")},
                diffusion_conditioning=dict(
                    to_keys=keys,
                    **{n: stack([c[n] for c in cs])
                       for n in ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")}),
            )

        # diff_lanes: an even batch of >= 16 folds rolls out as two half-batches in lockstep, one replaying on the
        # device while the other's sampler runs on the host (`sample_lanes`); per half the same work and draws as
        # that half alone. Each lane must be a full-width batch: the DiT step is per-program bound below 8 folds
        # (a width-4 step replays in 31.9 ms against 46.5 ms at width 8, so two narrow lanes cost +15 ms/step
        # against a 3.4 ms host bubble, state/bzg/DIFFPIPE.md), so splitting anything narrower loses time.
        half = len(kws) // 2
        min_half = int(os.environ.get("TT_BIO_DIFF_LANES_MIN_HALF", "8"))
        with torch.autocast("cuda", enabled=False):
            if (member_seeds is None and tenstorrent.lever("diff_lanes")
                    and len(kws) % 2 == 0 and half >= min_half and self.structure_module._diffusion_trace):
                lanes = self.structure_module.sample_lanes(
                    [stacked(kws[:half]), stacked(kws[half:])], num_sampling_steps=k0.get("num_sampling_steps"),
                    progress_fn=k0.get("progress_fn"))
                out = {n: (torch.cat([o[n] for o in lanes]) if lanes[0][n] is not None else None) for n in lanes[0]}
            else:
                out = self.structure_module.sample(**stacked(kws), member_seeds=member_seeds)
        results = []
        for b, run in enumerate(runs):
            # Each fold's confidence head starts from a clean cache unless opted in and mask matches prior fold.
            skip_reset = (
                getattr(self, "CONF_SKIP_RESET", False)
                and b > 0
                and torch.equal(feats_list[b]["token_pad_mask"], feats_list[b - 1]["token_pad_mask"])
            )
            if not skip_reset:
                for m in self.confidence_module.modules():
                    if hasattr(m, "reset_static_cache"):
                        m.reset_static_cache()
            mine = {n: (v[b:b + 1] if v is not None else None) for n, v in out.items()}
            try:
                run.send(mine)
                raise AssertionError("forward_many: a fold asked for a second rollout")
            except StopIteration as done:
                results.append(done.value)
        return results

    def _fold_steps(
        self,
        feats: dict[str, Tensor],
        recycling_steps: int,
        num_sampling_steps: Optional[int],
        diffusion_samples: int,
        max_parallel_samples: Optional[int],
        run_confidence_sequentially: bool,
        need_z: bool = True,
        need_pdistogram: bool = True,
        fold_cache: Optional[dict] = None,
    ):
        """One fold as a generator: it yields the sampler's arguments and resumes with its output, so
        `forward` runs the sampler at once and `forward_many` can run several folds' in one rollout."""
        if self.use_tenstorrent:
            try:
                # 8859d7e1 clears here to avoid stale program-cache state across
                # variable-shape sweeps (`tenstorrent.program_cache_for`). It clears only when the
                # program signature changes (`program_signature`), as Protenix and OpenDDE do:
                # rebuilding every program for a same-shape fold cost 0.36 s a fold on a .33 Galaxy
                # chip (cfcb_512, AICLK 1337-1350, byte-identical CIF; state/bzg/HOSTFLOOR.md), and
                # a trunk trace needs its programs alive. TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE=1 never
                # clears (screens only).
                if not env_flag("TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE", False):
                    tenstorrent.program_cache_for(self.program_signature(
                        feats, num_sampling_steps, diffusion_samples, max_parallel_samples,
                        run_confidence_sequentially))
            except Exception:
                pass

        # Reset cached static data so masks/biases are recomputed for this protein
        if self.use_tenstorrent:
            for m in self.modules():
                if hasattr(m, 'reset_static_cache'):
                    m.reset_static_cache()

        _pfn = self.progress_fn
        if _pfn:
            _pfn("trunk", step=0, total=recycling_steps + 1)

        if fold_cache is None:
            fold_cache = {}
        if self.trace:
            print("[boltz2] forward: input_embedder")
        
        s_inputs = self.input_embedder(
            feats, atom_dev=self._tt_input_atom_module()
            if self.use_tenstorrent and tenstorrent.lever("ie_dev") else None,
            fold_cache=fold_cache)

        # Initialize the sequence embeddings
        s_init = self.s_init(s_inputs)

        # Initialize pairwise embeddings. Every term is a channel map at each (i, j) over a
        # [b, n, n, token_z] tensor -- 134 MB at 512 tokens, six times over, and the result is
        # then uploaded to the resident trunk. `device_zinit` builds the same sum where the
        # trunk consumes it and the upload never happens; see PairAssemblyDevice.
        # The gate is a property of the model, never a model name: the resident trunk has to be
        # the one consuming z_init, and nothing else on the host may need the relative position
        # encoding this skips. BoltzGen's token-distance recycle does need it; Boltz-2 has no
        # such module, and templates do not read it.
        _zinit_gate = {
            "run_trunk_and_structure": self.run_trunk_and_structure,
            "use_tenstorrent": self.use_tenstorrent,
            "not_msa_compiled": not self.is_msa_compiled,
            "not_pairformer_compiled": not self.is_pairformer_compiled,
            "not_affinity_fp32": not self.affinity_trunk_fp32,
            "no_token_distance": getattr(self, "token_distance_module", None) is None,
            "flag": _device_zinit(),
        }
        device_zinit = all(_zinit_gate.values())
        if _zinit_gate["flag"] and not device_zinit:
            # A lever that can decline needs an instrument that says it declined -- otherwise a
            # silent fallback to torch reads as "the lever did nothing".
            print("[zinit] declined: " + ", ".join(k for k, v in _zinit_gate.items() if not v),
                  flush=True)
        z_init = relative_position_encoding = z_init_build = None
        if device_zinit:
            z_init_build = partial(self._tt_zinit_module(), fold_cache=fold_cache)
        else:
            z_init = (
                self.z_init_1(s_inputs)[:, :, None]
                + self.z_init_2(s_inputs)[:, None, :]
            )
            relative_position_encoding = self.rel_pos(feats)
            z_init = z_init + relative_position_encoding
            z_init = z_init + self.token_bonds(feats["token_bonds"].float())
            if self.bond_type_feature:
                z_init = z_init + self.token_bonds_type(feats["type_bonds"].long())
            z_init = z_init + self.contact_conditioning(feats)

        # Perform rounds of the pairwise stack
        s = torch.zeros_like(s_init)
        z = None if z_init is None else torch.zeros_like(z_init)

        # Compute pairwise mask
        mask = feats["token_pad_mask"].float()
        pair_mask = mask[:, :, None] * mask[:, None, :]
        template_mask = feats.get("template_mask")
        has_templates = (
            self.use_templates
            and template_mask is not None
            and bool(template_mask.any().item())
        )
        # Run the whole recycling loop resident on the Tenstorrent device (no
        # per-iteration host round-trips for MSA/Pairformer). Templates are now
        # supported (the resident loop injects the template delta via a small
        # per-iteration host round-trip); only compiled MSA/Pairformer fall back
        # to the host loop below.
        use_resident_trunk = (
            self.run_trunk_and_structure
            and self.use_tenstorrent
            and not self.is_msa_compiled
            and not self.is_pairformer_compiled
            # The resident trunk builds the bf16 pairformer and has no fp32 variant,
            # so the affinity model runs the host recycle loop with device modules.
            and not self.affinity_trunk_fp32
        )
        # The pair track of the diffusion conditioning is three channel maps over the tensor
        # the resident trunk just produced on the device, so it only makes sense where that
        # tensor is still there: the trunk keeps it alive and the conditioning reads it in
        # place. Nothing but the [n, n, atom_z] projection comes back.
        device_conditioning = (
            use_resident_trunk
            and not self.skip_run_structure
            and _device_conditioning()
        )
        # Same argument one stage later: the confidence head's pair assembly is channel maps
        # over the same tensor, and the pairformer that consumes the result is already on the
        # device, so the [1, n, n, token_z] upload disappears with the host seconds.
        device_confidence = (
            use_resident_trunk
            and self.confidence_prediction
            and _device_confidence()
            and tenstorrent.PairAssemblyDevice.supports_confidence(self.confidence_module)
        )
        # When every consumer of the trunk's pair tensor runs on device and the caller did not
        # ask for `z` or `pdistogram` on host, compute the distogram contact probability on the
        # card (riding ConfidenceHeadsDevice's CH_CONTACT channel) and skip downloading the
        # 134 MB [1, n, n, token_z] tensor altogether.
        device_distogram = (
            device_confidence
            and not need_pdistogram
            and (diffusion_samples == 1 or run_confidence_sequentially)
            and self.distogram_module.num_distograms == 1
            and self.distogram_module.num_bins >= 20
            and self.confidence_module._tt_heads_device(1) is not None
        )
        skip_z_download = (
            use_resident_trunk
            and (device_conditioning or self.skip_run_structure)
            and (not self.confidence_prediction or (device_confidence and device_distogram))
            and not need_z
            and not need_pdistogram
            and not self.affinity_prediction
        )
        device_z = None
        if use_resident_trunk:
            _trunk = self._tt_trunk_module()
            s, z = _trunk(s_inputs, s_init, z_init, feats, recycling_steps,
                          z_init_build=z_init_build, progress_fn=_pfn,
                          keep_device_z=device_conditioning or device_confidence,
                          download_z=not skip_z_download)
            if device_conditioning or device_confidence:
                # Taken once and owned here, because two stages read it: the diffusion
                # conditioning before the sampler and the confidence head after it.
                device_z = _trunk.pop_device_z()
            # The trunk's staged inputs (MSA features, z_init, template statics) are dead once
            # it returns, but the next fold's reset is what used to free them, so they sat
            # through diffusion and confidence: 2.6 GiB at 1728 tokens with a deep MSA.
            _trunk.reset_static_cache()
        elif self.run_trunk_and_structure:
            for i in range(recycling_steps + 1):
                if _pfn:
                    _pfn("trunk", step=i, total=recycling_steps + 1)
                # Apply recycling
                s = s_init + self.s_recycle(self.s_norm(s))
                z = z_init + self.z_recycle(self.z_norm(z))

                # Compute pairwise stack
                if has_templates:
                    if self.trace:
                        print("[boltz2] template_module")
                    if self.is_template_compiled:
                        template_module = self.template_module._orig_mod  # noqa: SLF001
                    else:
                        template_module = self.template_module

                    z = z + template_module(
                        z, feats, pair_mask, use_kernels=self.use_kernels
                    )

                if self.trace:
                    print("[boltz2] msa_module")
                if self.is_msa_compiled:
                    msa_module = self.msa_module._orig_mod  # noqa: SLF001
                else:
                    msa_module = self.msa_module

                z = z + msa_module(
                    z, s_inputs, feats, use_kernels=self.use_kernels
                )

                # Revert to uncompiled version for validation
                if self.trace:
                    print("[boltz2] pairformer_module")
                if self.is_pairformer_compiled:
                    pairformer_module = self.pairformer_module._orig_mod  # noqa: SLF001
                else:
                    pairformer_module = self.pairformer_module

                s, z = pairformer_module(
                    s,
                    z,
                    mask=mask,
                    pair_mask=pair_mask,
                    use_kernels=self.use_kernels,
                )

        pdistogram = (
            None
            if (device_distogram or (z is None and not need_pdistogram))
            else self.distogram_module(z)
        )
        dict_out = {
            "pdistogram": pdistogram,
            "s": s,
            "z": z,
        }

        if self.run_trunk_and_structure and not self.skip_run_structure:
            if _pfn:
                _pfn("diffusion", step=0, total=num_sampling_steps or self.structure_module.num_sampling_steps)
            if self.trace:
                print("[boltz2] diffusion_conditioning")
            if device_conditioning:
                # `device_zinit` built its own on the card and skipped this one; the
                # conditioning gathers it from the encoder's joint table instead.
                pair_dev = self._tt_atom_pair_module() if tenstorrent.lever("atomp_dev") else None
                z_to_p, token_trans_bias = self._tt_cond_module()(
                    device_z[0], relative_position_encoding
                    if relative_position_encoding is not None else (self.rel_pos, feats),
                    s.shape[1], device_z[1], keep_z_to_p=pair_dev is not None,
                    fold_cache=fold_cache,
                )
                q, c, to_keys, atom_enc_bias, atom_dec_bias = (
                    self.diffusion_conditioning.forward_atoms(
                        s_trunk=s, z_to_p=z_to_p, feats=feats, pair_dev=pair_dev,
                        fold_cache=fold_cache,
                    )
                )
            else:
                if relative_position_encoding is None:
                    # `device_zinit` skipped it; the host conditioning is the only other reader.
                    relative_position_encoding = self.rel_pos(feats)
                q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = (
                    self.diffusion_conditioning(
                        s_trunk=s,
                        z_trunk=z,
                        relative_position_encoding=relative_position_encoding,
                        feats=feats,
                    )
                )
            diffusion_conditioning = {
                "q": q,
                "c": c,
                "to_keys": to_keys,
                "atom_enc_bias": atom_enc_bias,
                "atom_dec_bias": atom_dec_bias,
                "token_trans_bias": token_trans_bias,
            }

            # Drop large atom-window host intermediates before yielding to B-way diffusion;
            # keep only compact index maps needed by confidence_module after the sampler.
            for _k in [k for k in fold_cache if k == "atom_feat_p" or k == "atom_key_map" or (isinstance(k, tuple) and k[0] == "atom_windows")]:
                fold_cache.pop(_k, None)

            if self.trace:
                print("[boltz2] structure_module.sample")
            struct_out = yield dict(  # the driver runs the sampler: `forward`, `forward_many`
                s_trunk=s.float(),
                s_inputs=s_inputs.float(),
                feats=feats,
                num_sampling_steps=num_sampling_steps,
                atom_mask=feats["atom_pad_mask"].float(),
                multiplicity=diffusion_samples,
                max_parallel_samples=max_parallel_samples,
                steering_args=self.steering_args,
                diffusion_conditioning=diffusion_conditioning,
                progress_fn=_pfn,
                dump_fn=self.dump_fn,
            )
            dict_out.update(struct_out)
            # Same for the sampler's staged conditioning (the per-layer token bias alone is
            # [n, n, heads * layers]): release it before the confidence head allocates.
            for m in self.structure_module.modules():
                if hasattr(m, "reset_static_cache"):
                    m.reset_static_cache()

            if self.predict_bfactor:
                pbfactor = self.bfactor_module(s)
                dict_out["pbfactor"] = pbfactor

        if self.confidence_prediction:
            if _pfn:
                _pfn("confidence")
            if self.trace:
                print("[boltz2] confidence_module")
            dict_out.update(
                self.confidence_module(
                    s_inputs=s_inputs.detach(),
                    s=s.detach(),
                    z=None if z is None else z.detach(),
                    x_pred=(
                        dict_out["sample_atom_coords"].detach()
                        if not self.skip_run_structure
                        else feats["coords"].repeat_interleave(diffusion_samples, 0)
                    ),
                    feats=feats,
                    pred_distogram_logits=(
                        None
                        if dict_out["pdistogram"] is None
                        else dict_out["pdistogram"][
                            :, :, :, 0
                        ].detach()  # TODO only implemented for 1 distogram
                    ),
                    multiplicity=diffusion_samples,
                    run_sequentially=run_confidence_sequentially,
                    use_kernels=self.use_kernels,
                    z_device=device_z if device_confidence else None,
                    distogram_module=self.distogram_module if device_distogram else None,
                    fold_cache=fold_cache,
                )
            )
            _dram_peak(f"confidence done [samples={diffusion_samples}]")
        if device_z is not None:
            tenstorrent.free(device_z[0])
            device_z = None

        if self.affinity_prediction:
            if self.trace:
                print("[boltz2] affinity_module")
            pad_token_mask = feats["token_pad_mask"][0]
            rec_mask = feats["mol_type"][0] == 0
            rec_mask = rec_mask * pad_token_mask
            lig_mask = feats["affinity_token_mask"][0].to(torch.bool)
            lig_mask = lig_mask * pad_token_mask
            cross_pair_mask = (
                lig_mask[:, None] * rec_mask[None, :]
                + rec_mask[:, None] * lig_mask[None, :]
                + lig_mask[:, None] * lig_mask[None, :]
            )
            z_affinity = z * cross_pair_mask[None, :, :, None]

            argsort = torch.argsort(dict_out["iptm"], descending=True)
            best_idx = argsort[0].item()
            # The affinity scalar rides on a discrete choice: one of diffusion_samples_affinity
            # poses, ranked by an iptm the confidence head produces in bf16. When the top-2 iptm
            # margin is narrower than the per-sample iptm error (~0.003 on Blackhole), device and
            # CPU reference select DIFFERENT poses, and the affinity delta between them reports
            # the inter-pose spread of the scalar rather than any arithmetic residual in the
            # affinity path. Both hooks are off unless their env var is set.
            force_idx = os.environ.get("TT_BIO_AFFINITY_FORCE_IDX")
            if force_idx is not None:
                best_idx = int(force_idx)
            coords_affinity = dict_out["sample_atom_coords"].detach()[best_idx][
                None, None
            ]
            select_trace = os.environ.get("TT_BIO_AFFINITY_SELECT_TRACE")
            if select_trace:
                # Appended to a file rather than printed: the fold runs in a worker whose stdout
                # the progress display swallows. Logs the ranking and a fingerprint of the two
                # inputs both ensemble heads then read, so one run separates a selection flip
                # from drift in the shared input.
                def _fp(t):
                    return tuple(t.shape), t.double().sum().item(), t.abs().max().item()

                with open(select_trace, "a") as fh:
                    fh.write("affinity_select iptm=%r argsort=%r best_idx=%d forced=%r\n"
                             % ([float(v) for v in dict_out["iptm"]], argsort.tolist(),
                                best_idx, force_idx))
                    fh.write("affinity_inputs coords_affinity=%r z_affinity=%r\n"
                             % (_fp(coords_affinity), _fp(z_affinity)))
            s_inputs = self.input_embedder(feats, affinity=True)

            with torch.autocast("cuda", enabled=False):
                if self.affinity_ensemble:
                    dict_out_affinity1 = self.affinity_module1(
                        s_inputs=s_inputs.detach(),
                        z=z_affinity.detach(),
                        x_pred=coords_affinity,
                        feats=feats,
                        multiplicity=1,
                        use_kernels=self.use_kernels,
                    )

                    dict_out_affinity1["affinity_probability_binary"] = (
                        torch.nn.functional.sigmoid(
                            dict_out_affinity1["affinity_logits_binary"]
                        )
                    )
                    dict_out_affinity2 = self.affinity_module2(
                        s_inputs=s_inputs.detach(),
                        z=z_affinity.detach(),
                        x_pred=coords_affinity,
                        feats=feats,
                        multiplicity=1,
                        use_kernels=self.use_kernels,
                    )
                    dict_out_affinity2["affinity_probability_binary"] = (
                        torch.nn.functional.sigmoid(
                            dict_out_affinity2["affinity_logits_binary"]
                        )
                    )

                    dict_out_affinity_ensemble = {
                        "affinity_pred_value": (
                            dict_out_affinity1["affinity_pred_value"]
                            + dict_out_affinity2["affinity_pred_value"]
                        )
                        / 2,
                        "affinity_probability_binary": (
                            dict_out_affinity1["affinity_probability_binary"]
                            + dict_out_affinity2["affinity_probability_binary"]
                        )
                        / 2,
                    }

                    dict_out_affinity1 = {
                        "affinity_pred_value1": dict_out_affinity1[
                            "affinity_pred_value"
                        ],
                        "affinity_probability_binary1": dict_out_affinity1[
                            "affinity_probability_binary"
                        ],
                    }
                    dict_out_affinity2 = {
                        "affinity_pred_value2": dict_out_affinity2[
                            "affinity_pred_value"
                        ],
                        "affinity_probability_binary2": dict_out_affinity2[
                            "affinity_probability_binary"
                        ],
                    }
                    if self.affinity_mw_correction:
                        model_coef = 1.03525938
                        mw_coef = -0.59992683
                        bias = 2.83288489
                        mw_val = feats["affinity_mw"]
                        # affinity_mw is a float (not batched), handle both float and list/tensor cases
                        mw = (mw_val[0] if hasattr(mw_val, '__getitem__') and not isinstance(mw_val, str) else mw_val) ** 0.3
                        dict_out_affinity_ensemble["affinity_pred_value"] = (
                            model_coef
                            * dict_out_affinity_ensemble["affinity_pred_value"]
                            + mw_coef * mw
                            + bias
                        )

                    dict_out.update(dict_out_affinity_ensemble)
                    dict_out.update(dict_out_affinity1)
                    dict_out.update(dict_out_affinity2)
                else:
                    dict_out_affinity = self.affinity_module(
                        s_inputs=s_inputs.detach(),
                        z=z_affinity.detach(),
                        x_pred=coords_affinity,
                        feats=feats,
                        multiplicity=1,
                        use_kernels=self.use_kernels,
                    )
                    dict_out.update(
                        {
                            "affinity_pred_value": dict_out_affinity[
                                "affinity_pred_value"
                            ],
                            "affinity_probability_binary": torch.nn.functional.sigmoid(
                                dict_out_affinity["affinity_logits_binary"]
                            ),
                        }
                    )

        return dict_out

    @classmethod
    def load_from_checkpoint(
        cls,
        checkpoint_path: str,
        map_location: str = "cpu",
        strict: bool = True,
        **kwargs,
    ) -> "Boltz2":
        """Load model from a checkpoint.
        
        Parameters
        ----------
        checkpoint_path : str
            Path to the checkpoint file.
        map_location : str
            Device to load the checkpoint to.
        strict : bool
            Whether to strictly enforce that the keys in checkpoint match.
        **kwargs
            Additional arguments to override checkpoint hyperparameters.
            
        Returns
        -------
        Boltz2
            The loaded model.
        """
        import inspect
        
        checkpoint = torch.load(checkpoint_path, map_location=map_location, weights_only=False)
        
        # Get hyperparameters from checkpoint
        hparams = checkpoint.get("hyper_parameters", {})
        
        # Override with provided kwargs
        hparams.update(kwargs)
        
        # Get valid parameters for __init__
        sig = inspect.signature(cls.__init__)
        valid_params = set(sig.parameters.keys()) - {"self"}
        
        # Filter out unexpected arguments
        filtered_hparams = {k: v for k, v in hparams.items() if k in valid_params}
        
        # Create model
        model = cls(**filtered_hparams)
        
        # Load state dict
        state_dict = checkpoint.get("state_dict", checkpoint)
        
        # Remove 'model.' prefix if present (from Lightning checkpoints)
        new_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith("model."):
                new_state_dict[key[6:]] = value
            else:
                new_state_dict[key] = value
        
        model.load_state_dict(new_state_dict, strict=strict)
        return model

    def predict_step(self, batch: dict[str, Tensor]) -> dict:
        """Run prediction on a single batch.
        
        Parameters
        ----------
        batch : dict[str, Tensor]
            The input batch.
            
        Returns
        -------
        dict
            The prediction dictionary.
        """
        try:
            need_z = bool(self.predict_args.get("need_z", False))
            need_pdistogram = "pdistogram" in self.predict_args.get("keys_dict_out", ())
            out = self(
                batch,
                recycling_steps=self.predict_args["recycling_steps"],
                num_sampling_steps=self.predict_args["sampling_steps"],
                diffusion_samples=self.predict_args["diffusion_samples"],
                max_parallel_samples=self.predict_args["max_parallel_samples"],
                run_confidence_sequentially=True,
                need_z=need_z,
                need_pdistogram=need_pdistogram,
            )
            return self._pred_dict(batch, out)
        except RuntimeError as e:  # catch out of memory exceptions
            if "out of memory" in str(e):
                print("| WARNING: ran out of memory, skipping batch")
                torch.cuda.empty_cache()
                gc.collect()
                return {"exception": True}
            else:
                raise e

    def predict_many(self, batches: list, member_seeds: Optional[list] = None) -> list:
        """`predict_step` for several one-sample folds whose diffusion runs as one batch (`forward_many`)."""
        assert self.predict_args["diffusion_samples"] == 1, "predict_many folds one sample per input"
        need_z = bool(self.predict_args.get("need_z", False))
        need_pdistogram = "pdistogram" in self.predict_args.get("keys_dict_out", ())
        outs = self.forward_many(batches, recycling_steps=self.predict_args["recycling_steps"],
                                 num_sampling_steps=self.predict_args["sampling_steps"],
                                 need_z=need_z, need_pdistogram=need_pdistogram,
                                 member_seeds=member_seeds)
        return [self._pred_dict(b, o) for b, o in zip(batches, outs)]

    def _pred_dict(self, batch: dict[str, Tensor], out: dict) -> dict:
        """The prediction dict `predict_step` returns, from a forward output."""
        pred_dict = {"exception": False}
        if "keys_dict_batch" in self.predict_args:
            for key in self.predict_args["keys_dict_batch"]:
                pred_dict[key] = batch[key]

        pred_dict["masks"] = batch["atom_pad_mask"]
        pred_dict["token_masks"] = batch["token_pad_mask"]
        pred_dict["s"] = out["s"]
        pred_dict["z"] = out["z"]

        if "keys_dict_out" in self.predict_args:
            for key in self.predict_args["keys_dict_out"]:
                pred_dict[key] = out[key]
        pred_dict["coords"] = out["sample_atom_coords"]
        if self.confidence_prediction:
            pred_dict["pde"] = out["pde"]
            pred_dict["plddt"] = out["plddt"]
            pred_dict["confidence_score"] = (
                4 * out["complex_plddt"]
                + (
                    out["iptm"]
                    if not torch.allclose(
                        out["iptm"], torch.zeros_like(out["iptm"])
                    )
                    else out["ptm"]
                )
            ) / 5

            pred_dict["complex_plddt"] = out["complex_plddt"]
            pred_dict["complex_iplddt"] = out["complex_iplddt"]
            pred_dict["complex_pde"] = out["complex_pde"]
            pred_dict["complex_ipde"] = out["complex_ipde"]
            if self.alpha_pae > 0:
                pred_dict["pae"] = out["pae"]
                pred_dict["ptm"] = out["ptm"]
                pred_dict["iptm"] = out["iptm"]
                pred_dict["ligand_iptm"] = out["ligand_iptm"]
                pred_dict["protein_iptm"] = out["protein_iptm"]
                pred_dict["pair_chains_iptm"] = out["pair_chains_iptm"]
        if self.affinity_prediction:
            pred_dict["affinity_pred_value"] = out["affinity_pred_value"]
            pred_dict["affinity_probability_binary"] = out[
                "affinity_probability_binary"
            ]
            if self.affinity_ensemble:
                pred_dict["affinity_pred_value1"] = out["affinity_pred_value1"]
                pred_dict["affinity_probability_binary1"] = out[
                    "affinity_probability_binary1"
                ]
                pred_dict["affinity_pred_value2"] = out["affinity_pred_value2"]
                pred_dict["affinity_probability_binary2"] = out[
                    "affinity_probability_binary2"
                ]
        return pred_dict

