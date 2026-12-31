"""``a [B, C, M, K] @ b [B, C, K, N]`` per channel with ``b[c]`` resident in L1, for the trimul einsum on Wormhole.

The production plan (`tenstorrent._triangle_mul_program_config`, a 2D multicast with a 2x2-tile block per core at
512 tokens) runs the [1, 256, 512, 512] einsum at 3.39 ms on a Wormhole chip at 1000 MHz, 2.5x its ~1.4 ms DRAM floor
(402 MB at 288 GB/s), and neither fidelity nor any ttnn program config moves it (perf/spd/af2_trimul_bmm_sweep.py at 512:
whole-channel plans overflow L1, row-block reuse re-reads b per block). Here each core owns whole channels: it loads
b[c] into L1 once (512 KB bf16 at 512 tokens, two channels deep when L1 allows), streams a[c]'s 32-row tiles through
it and writes out[c], so a, b and out each cross DRAM once. The reader, compute and writer are pair_linear's, keyed
per channel. One fp32 dest pass over all of K.

Where b[c] does not fit (above 704 tokens bf16), BRES_SPLIT (Wormhole; TT_BIO_BRES_SPLIT=0/1 forces it) splits N: a work
unit is (channel, a block of NB of the NT output tile columns), so b[c] is resident one column block at a time and
a[c] is read once per block. At 1024 tokens that is two blocks, a read twice: 8 MB of DRAM traffic a channel against
the 6 MB floor. The blocks are the fewest that fit, all NB = ceil(NT / blocks) wide; where NB does not divide NT the
last block starts at NT - NB and recomputes the columns it shares with the one before it (one of 23 at 736 tokens),
the same bytes written twice. Blocks that had to divide NT gave a prime NT one block per column: 23 reads of a[c] at
736 tokens. A split call streams the transposed a in 4-tile groups and drains the output one dest group (compute's
OG) at a time, so b's block fits L1 beside them. The accumulation order over K is unchanged, so a split call returns
exactly what an unsplit one would.

Under the `bres_ta_hifi3` lever a Wormhole transposed-a call asked for at HiFi2 runs at HiFi3. HiFi2 with the per-row
transpose_wh <-> matmul switch hangs one core (packer never releases the staging CB): bmm_res alone in a loop at
[1, 384, 608, 608] hung after 700 to 97600 calls on six Galaxy chips, with or without draining every thread at the
switch and with a full re-init there; HiFi3, HiFi4 and LoFi transposed-a and HiFi2 transposed-b ran 107k-112k calls
clean (spd-m-opendde bs, bs2, 2026-10-24, bres_soak.py on branch wk/spd-m-opendde-bres). HiFi3 costs ~0.8 % a call (5.50 vs 5.46 ms);
it is the WH LoFi unpacker stall family (`tenstorrent.lofi_allowed`). It is a lever, not a default, because it moves
the fold: OpenDDE WH fast graded PASS with it, OpenDDE WH normal did not (one 9TH6 docking flip). Production later hung
on the untransposed HiFi2 call too, so a Wormhole trunk no longer runs HiFi2 at all (`tenstorrent.hifi2_allowed`).

`transpose_a` / `transpose_b` take ttnn.matmul's meaning (the operand is stored [.., K, M] / [.., N, K]), which is
how the trimul's gin_moved chunks arrive: the reader fetches tiles in the transposed order, the matmul unpacker
transposes each b tile, and compute transposes each a tile into a bf16 staging CB before it multiplies (ttnn's in0
transpose). A tile transpose moves values only and bf16 holds every bfp8 value, so neither changes a number.

BRES_B8 (off) keeps a bf16 b resident as bfp8 where that removes a split: the reader stages b[c] in BG-tile groups
and compute repacks each group into the resident buffer, so at 1024 tokens b[c] (1.06 MB) fits whole and a[c] is
read once (6 MB of DRAM traffic a channel instead of 8). It rounds b to bfp8, as trimul_b8in does at the in-projection.

`rot` writes the output page-rotated: channel c's tile (i, j) lands where tile (i, j) + c would be, wrapping inside
the channel. Interleaved DRAM puts page p on bank p % banks, so where a channel's page count is a multiple of the
bank count every channel's tile (i, j) sits on one bank, and a reader of one (i, j) across all channels (the trimul
tail's moved reader) queues on that bank. Rotated, it spreads over all of them: RFD4's tail at 512 tokens reads its
stage in 1.78 ms a call instead of 1.91 (state/rfd4/bets/stage512.md). Only a reader that undoes the rotation
(`trimul_tail.fused_tail_ln_cm(rot=True)`) may read such a tensor; `rot_pays` says where it moves anything.

The trimul einsum calls it under the `trimul_bres` lever (tenstorrent.py); perf/spd/af2_trimul_bmm_sweep.py --res times it.
`matmul` returns the product or None, and None means the caller keeps its own path.
"""

from __future__ import annotations

import os
from pathlib import Path

import ttnn

from . import core_split
from . import mm_generic as MG
from .envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "bmm_res"
A_CB, B_CB, A_RAW_CB, B_RAW_CB, OUT_CB = 0, 1, 2, 3, 16
A_DEPTH = 2            # row tiles of a in flight per core
SPLIT_GROUP = 4        # a split call's transposed-a read group in tiles (compute's own transpose grouping)
#: None (unset) splits on Wormhole only. On a Blackhole p150a at 1350 MHz the split einsum lost to ttnn.matmul at 1024
#: tokens: ESMFold2-Fast 41.49 -> 42.00 s normal, 31.82 -> 32.30 s --fast, ESMFold2 --fast 54.09 -> 54.72 s.
BRES_SPLIT = None if os.environ.get("TT_BIO_BRES_SPLIT", "").strip() == "" else env_flag("TT_BIO_BRES_SPLIT", True)
BRES_B8 = env_flag("TT_BIO_BRES_B8", False)
#: A/B switch for `rot` (on): False makes `rot_pays` say no, so every caller writes the plain order.
ROT = True
#: A/B switch for reader DRAM bank-conflict avoidance on TB=1 + channel rotation on b reads (bit-exact).
READ_ROT = True
#: Default split policy for T1 L1-operand 512-token contractions ("auto_l1" = 120-core bmm_res; 0 = off).
FORCE_SPLIT = "auto_l1"
#: A/B switch for the a-resident, b-column-streamed kernel under `auto_l1` (bit-exact, overlaps b DRAM with FPU).
RES_A = True
#: Opt-in: keep res_a transposed a_cb in bfloat8_b when a is bfloat8_b (saves 246 KB L1 at 512).
TA_B8 = False
RES_A_KW: dict | None = None  # optional override dict for transposed-a split/pace knobs
#: Opt-in DRAM path switches (all default off so zero default lever sets change).
FORCE_RES_A = False
DRAM_TAIL_SPLIT = 1
ROW_ROT = False
A_BULK = False
DRAM_B_PACE = 0
#: Row-batching for transpose_a (hoists transpose_wh <-> matmul LLK switches across `rb` rows). 1 = off; >1 = explicit.
TA_RB = 1
#: With TA_RB > 1, read `k` outer / `dr` inner across DRAM banks behind one barrier (helps MT multiples of 12 / split).
TA_RINNER = False
#: Auto-select TA_RB/TA_RINNER/a_depth on Wormhole bfp8 transpose_a when TA_RB == 1.
#: Disabled after confirmed Inf/non-determinism on WH mt=11 (336/352 b4 tri_in) from a8703e610d.
TA_RB_AUTO = False
W_TRID = False
#: Per-shape overrides used only when the opt-in `trimul_bres_bh_dram` lever is enabled on Blackhole.
#: Tuned from live qb2 p300c-dev interleaved sweeps (100% bit-equal to default):
#: splits b columns across NOC 0 (reader) and NOC 1 (writer) to balance DRAM traffic, with tail_split=2,
#: b1 read/out-write overlap, and 2x2 output subblocks.
#: On 512 b4 (`[4, 256, 512, 512]` bfloat8_b):
#: - tri_out (ta=False, tb=True): b_split_cols=6, tail_split=2, a_depth=2, b_pace=16, b_ovlp=True, b0_ovlp=True, m2n2=True
#:                                (v4 sweep: 2.5514 -> 2.2407 ms, 381.86 GB/s, +0.0979 s/d, aiclk 1168 med; bit-equal)
#: - tri_in (ta=True, tb=False):  b_split_cols=8, tail_split=3, a_depth=16, a_bulk=True, ta_rows=8,
#:                                out_depth=4, out_batch=True, b_ovlp=True, m2n2=True, a_first=True,
#:                                defer_bwait=True, b_pace=32, a_pace=64
#:                                (v4 sweep: 2.8283 -> 2.4361 ms, 351.23 GB/s, +0.1235 s/d, aiclk 1218 med; bit-equal)
def _bh_dram_512_b4(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 3,
            "a_depth": 16,
            "a_bulk": True,
            "row_rot": False,
            "ta_rows": 8,
            "out_depth": 4,
            "out_batch": True,
            "b_pace": 32,
            "a_pace": 64,
            "b_ovlp": True,
            "m2n2": True,
            "a_first": True,
            "defer_bwait": True,
        }
    return {
        "b_split_cols": 6,
        "tail_split": 2,
        "a_depth": 2,
        "row_rot": False,
        "b_pace": 16,
        "b_ovlp": True,
        "b0_ovlp": True,
        "m2n2": True,
    }


#: On 512 b1 (`[1, 256, 512, 512]` bfloat8_b, Galaxy .33 chip 23, 1350 MHz, 160 W):
#: - bfp8 out (Galaxy .33 chips 20/23, 1350 MHz, 160 W):
#:   - tri_out (ta=False, tb=True): sb6_ts2_ov_ob_od4 = 0.5248 ms (pcc=0.999607 vs bf16 ref 0.7248 ms)
#:   - tri_in  (ta=True,  tb=False): sb8_ts2_bp4_ap8 = 0.5428 ms (pcc=0.999530 vs bf16 ref 0.7753 ms)
#: - bf16 out (bit-exact vs tail_split=8):
#:   - tri_out (ta=False, tb=True): sb10_ts4_abk = 0.6984 ms
#:   - tri_in  (ta=True,  tb=False): sb10_ts4_abk = 0.7404 ms
def _bh_dram_512_b1(transpose_a: bool, transpose_b: bool, out_dtype=None) -> dict:
    if out_dtype == ttnn.bfloat8_b:
        if transpose_a and not transpose_b:
            return {
                "b_split_cols": 8,
                "tail_split": 2,
                "a_depth": 16,
                "a_bulk": True,
                "b_ovlp": True,
                "b0_ovlp": True,
                "m2n2": True,
                "b_pace": 4,
                "a_pace": 8,
            }
        return {
            "b_split_cols": 6,
            "tail_split": 2,
            "b_ovlp": True,
            "b0_ovlp": True,
            "m2n2": True,
            "out_batch": True,
            "out_depth": 4,
        }
    return {
        "b_split_cols": 10,
        "tail_split": 4,
        "a_depth": 16,
        "a_bulk": True,
        "b_ovlp": True,
        "b0_ovlp": True,
        "m2n2": True,
        "out_batch": True,
        "out_depth": 4,
    }


#: Blackhole 512 b1 c_z=320 ([1, 320, 512, 512] bfp8, 12x10=120 cores, Mol-1 Pairformer) split-B configs
#: from perf/bxf_mol1_3x/sweep_mol1_bmm_res.py (.33, 160 W, 15 reps x 3 interleaved rounds, torch.equal bit-exact):
#:   tri_out rot=True:  0.8549 -> 0.7534 ms (354.91 GB/s, 1.135x); rot=False: 0.9521 -> 0.8111 ms (1.174x)
#:   tri_in  rot=True:  0.9913 -> 0.8409 ms (317.98 GB/s, 1.179x); rot=False: 1.0095 -> 0.8575 ms (1.177x)
def _bh_dram_512_c320_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 2,
            "a_depth": 16,
            "a_bulk": True,
            "ta_rows": 8,
            "out_depth": 4,
            "out_batch": True,
            "b_pace": 16,
            "a_pace": 32,
            "b_ovlp": True,
            "m2n2": True,
            "a_first": True,
            "defer_bwait": True,
        }
    return {
        "b_split_cols": 6,
        "tail_split": 1,
        "a_depth": 2,
        "b_ovlp": True,
        "b0_ovlp": True,
        "m2n2": True,
    }


#: Blackhole 512 b1 c_z=448 ([1, 448, 512, 512] bfp8, 12x10=120 cores, Mol-1 PairMixer/MSA/conf) split-B configs
#: from perf/bxf_mol1_3x/sweep_mol1_bmm_res.py (.33, 160 W, 15 reps x 3 interleaved rounds, torch.equal bit-exact):
#:   tri_out rot=True:  1.1448 -> 1.0416 ms (359.39 GB/s, 1.099x)
#:   tri_in  rot=True:  1.3025 -> 1.1612 ms (322.37 GB/s, 1.122x)
def _bh_dram_512_c448_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 2,
            "a_depth": 16,
            "a_bulk": True,
            "ta_rows": 8,
            "out_depth": 4,
            "out_batch": True,
            "b_pace": 32,
            "a_pace": 64,
            "b_ovlp": True,
            "m2n2": True,
            "a_first": True,
            "defer_bwait": True,
        }
    return {
        "b_split_cols": 6,
        "tail_split": 2,
        "a_depth": 2,
        "b_ovlp": True,
        "b0_ovlp": True,
        "m2n2": True,
    }


#: Blackhole 512 b1 c_z=512 ([1, 512, 512, 512] bfp8, 12x10=120 cores, OpenDDE v2) split-B configs
#: from bxf-ddev2-3x bench_bmm.py (.33, 160 W, 20 reps, torch.equal bit-exact):
#:   tri_out rot=True:  1.124 -> 1.023 ms (418.0 GB/s, -0.101 ms/call)
#:   tri_in  rot=True:  1.266 -> 1.061 ms (403.4 GB/s, -0.205 ms/call)
def _bh_dram_512_c512_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 2,
            "a_depth": 16,
            "a_bulk": True,
            "ta_rows": 8,
            "out_depth": 4,
            "out_batch": True,
            "b_pace": 16,
            "a_pace": 32,
            "b_ovlp": True,
            "m2n2": True,
            "a_first": True,
            "defer_bwait": True,
        }
    return {
        "b_split_cols": 6,
        "tail_split": 2,
        "a_depth": 4,
        "b_ovlp": True,
        "b0_ovlp": True,
        "m2n2": True,
    }


BH_DRAM_CFG: dict = {
    (4, 256, 512, 512): _bh_dram_512_b4,
    (1, 320, 512, 512): _bh_dram_512_c320_b1,
    (1, 448, 512, 512): _bh_dram_512_c448_b1,
    (1, 512, 512, 512): _bh_dram_512_c512_b1,
    (1, 256, 512, 512): _bh_dram_512_b1,
}

#: Wormhole 336 b1 ([1, 256, 352, 352] bfp8, 8x9=72 cores) split-B configs from s1_bmm_352_b1
#: (`.108`, AICLK 1000 MHz, max_abs=0.0):
#:   tri_out (ta=False, tb=True):  0.7456 -> 0.6150 ms (-0.1306 ms, -17.5%, 164.40 GB/s; bit-equal)
#:   tri_in  (ta=True,  tb=False): 0.7134 -> 0.6020 ms (-0.1114 ms, -15.6%, 167.95 GB/s; bit-equal)
def _wh_dram_352_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 1,
            "a_depth": 2,
            "b_ovlp": True,
            "b0_ovlp": True,
            "b_pace": 4,
        }
    return {
        "tail_split": 1,
        "a_depth": 2,
        "b_pace": 4,
    }


#: Wormhole 336 b4 ([4, 256, 352, 352] bfp8, 8x9=72 cores) split-B configs from sweep_v4 (`.103`, AICLK 992-1000 MHz):
#:   tri_out (ta=False, tb=True):  2.4714 -> 1.9489 ms (207.51 GB/s, +0.1646 s/d standalone; bit-equal)
#:   tri_in  (ta=True,  tb=False): 2.5644 -> 1.9661 ms (205.70 GB/s, +0.1885 s/d standalone; bit-equal)
def _wh_dram_352_b4(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 7,
            "tail_split": 4,
            "a_depth": 2,
            "b_ovlp": True,
            "b0_ovlp": True,
            "b_pace": 4,
        }
    return {
        "b_split_cols": 9,
        "tail_split": 4,
        "a_depth": 11,
        "a_bulk": True,
        "b_ovlp": True,
        "b0_ovlp": True,
        "b_pace": 10,
        "a_pace": 16,
    }


#: Wormhole 336 b8 ([8, 256, 352, 352] bfp8, 8x9=72 cores) split-B configs from p16_bmm_c28 (`.110`, AICLK 1000 MHz):
#:   tri_out (ta=False, tb=True):  4.7510 -> 3.7605 ms (-0.9905 ms, -20.8%, 215.09 GB/s; max_abs=0.0)
#:   tri_in  (ta=True,  tb=False): 4.9557 -> 3.8275 ms (-1.1282 ms, -22.8%, 211.32 GB/s; max_abs=0.0)
def _wh_dram_352_b8(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {
            "b_split_cols": 7,
            "tail_split": 4,
            "a_depth": 2,
            "b_ovlp": True,
            "b0_ovlp": True,
            "b_pace": 4,
        }
    return {
        "b_split_cols": 8,
        "tail_split": 4,
        "a_depth": 11,
        "a_bulk": True,
        "b_ovlp": True,
        "b0_ovlp": True,
        "b_pace": 8,
        "a_pace": 16,
    }


#: Wormhole 512 b1 ([1, 256, 512, 512] bfp8, 8x9=72 cores) split-B configs from w44-bmm-splitb (`.103`, AICLK 1000 MHz):
#:   tri_out (ta=False, tb=True): 1.3604 -> 1.3016 ms (-4.32%; max_abs=0.0 vs tail_split=8)
#:   tri_in  (ta=True,  tb=True): 1.6122 -> 1.3612 ms (-15.57%; max_abs=0.0 vs tail_split=8)
def _wh_dram_512_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a:
        return {
            "b_split_cols": 8,
            "tail_split": 8,
            "a_depth": 16,
            "a_bulk": True,
            "b_ovlp": True,
            "b0_ovlp": True,
            "b_pace": 8,
        }
    return {
        "b_split_cols": 8,
        "tail_split": 8,
        "a_depth": 16,
        "a_bulk": True,
        "b_ovlp": True,
        "b0_ovlp": True,
        "b_pace": 4,
        "a_pace": 16,
    }


#: Wormhole 768 b1 ([1, 256, 768, 768] bfp8 HiFi3, 8x9=72 cores) 4-way a-sibling-mcast configs
#: from w84a-v2-bmm-768-512 (`.112`, AICLK 1000 MHz, max_abs=0.0, fin=True):
#:   tri_in  b8o   (ta=True,  tb=False): 4.128 -> 3.678 ms (-0.450 ms, -10.9%, mc4_d2_ta24_ad4_bp0)
#:   tri_in  bf16o (ta=True,  tb=False): 4.842 -> 4.266 ms (-0.576 ms, -11.9%, mc4_d2_ad4_bp0)
#:   tri_out b8o   (ta=False, tb=True):  3.706 -> 3.366 ms (-0.340 ms,  -9.2%, mc4_d2_ad4_bp0)
#:   tri_out bf16o (ta=False, tb=True):  3.731 -> 3.410 ms (-0.321 ms,  -8.6%, mc4_d2_ad4_bp0)
#: End-to-end w86a ABBA (`.112`, 1000 MHz, bit-exact): ef2f768_f 15.568 -> 15.470 s (-0.098 s, -0.63%).
def _wh_dram_768_b1(transpose_a: bool, transpose_b: bool, out_dtype=None) -> dict:
    if transpose_a:
        cfg = {"a_mcast": True, "split": 4, "depth": 2, "a_depth": 4, "b_pace": 0}
        if out_dtype == ttnn.bfloat8_b:
            cfg["ta_ag"] = 24
        return cfg
    if transpose_b:
        return {"a_mcast": True, "split": 4, "depth": 2, "a_depth": 4, "b_pace": 0}
    return {"tail_split": 8}


#: Wormhole 1024 b1 ([1, 256, 1024, 1024] bfp8 HiFi3, 8x9=72 cores) a-sibling-mcast configs
#: (`.112`, AICLK 1000 MHz, max_abs=0.0, fin=True):
#:   tri_in  (ta=True,  tb=False): 8.883 -> 8.027 ms (-0.856 ms, -9.6%, mc4_d2_ta32_ad4_bp0, w80a)
#:   tri_out b8o   (ta=False, tb=True):  7.213 -> 6.289 ms (-0.924 ms, -12.8%, mc8_d2_ad16_bp0, w87a)
#:   tri_out bf16o (ta=False, tb=True):  7.573 -> 6.795 ms (-0.778 ms, -10.3%, mc4_d2_ad4_bp0, w80a)
def _wh_dram_1024_b1(transpose_a: bool, transpose_b: bool, out_dtype=None) -> dict:
    if transpose_a:
        return {"a_mcast": True, "split": 4, "depth": 2, "ta_ag": 32, "a_depth": 4, "b_pace": 0}
    if transpose_b:
        if out_dtype == ttnn.bfloat8_b:
            return {"a_mcast": True, "split": 8, "depth": 2, "a_depth": 16, "b_pace": 0}
        return {"a_mcast": True, "split": 4, "depth": 2, "a_depth": 4, "b_pace": 0}
    return {"tail_split": 4}


#: Wormhole 1152 b1 ([1, 256, 1152, 1152] bfp8 HiFi3, 8x9=72 cores) 4-way a-sibling-mcast configs
#: (`.112`, AICLK 1000 MHz, max_abs=0.0, fin=True):
#:   tri_in  (ta=True,  tb=False): 12.902 -> 11.783 ms (-1.119 ms, -8.7%, mc4_d2_ta36_ad4_bp0, w80a)
#:   tri_out (ta=False, tb=True):  10.901 ->  9.443 ms (-1.458 ms, -13.4%, mc4_d2_ad4_bp0_og_rem, w88a)
def _wh_dram_1152_b1(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a:
        return {"a_mcast": True, "split": 4, "depth": 2, "ta_ag": 36, "a_depth": 4, "b_pace": 0}
    if transpose_b:
        return {"a_mcast": True, "split": 4, "depth": 2, "a_depth": 4, "b_pace": 0, "og_rem": True}
    return {"tail_split": 8}


#: Wormhole 1280 b1 ([1, 256, 1280, 1280] bfp8 HiFi3, 8x9=72 cores) a-sibling-mcast configs
#: (`.112`, AICLK 1000 MHz, max_abs=0.0, fin=True):
#:   tri_in  b8o   (ta=True,  tb=False): 15.095 -> 14.294 ms (-0.801 ms, -5.3%, mc4_d2_ta40_ad2_bp0, w80a)
#:   tri_in  bf16o (ta=True,  tb=False): 15.296 -> 14.260 ms (-1.036 ms, -6.8%, mc4_d2_ta40_ad4_bp0, w80a)
#:   tri_out b8o   (ta=False, tb=True):  12.860 -> 12.384 ms (-0.476 ms, -3.7%, mc8_d2_ad8_bp0_og_rem, w88a)
#:   tri_out bf16o (ta=False, tb=True):  14.494 -> 12.767 ms (-1.727 ms, -11.9%, mc4_d2_ad4_bp16_norr, w80a)
def _wh_dram_1280_b1(transpose_a: bool, transpose_b: bool, out_dtype=None) -> dict:
    if transpose_a:
        ad = 2 if out_dtype == ttnn.bfloat8_b else 4
        return {"a_mcast": True, "split": 4, "depth": 2, "ta_ag": 40, "a_depth": ad, "b_pace": 0}
    if transpose_b:
        if out_dtype == ttnn.bfloat8_b:
            return {"a_mcast": True, "split": 8, "depth": 2, "a_depth": 8, "b_pace": 0, "og_rem": True}
        return {"a_mcast": True, "split": 4, "depth": 2, "a_depth": 4, "b_pace": 16, "read_rot": False}
    return {"tail_split": 8}


#: Per-shape overrides used only when the opt-in `trimul_bres_wh_dram` lever is enabled on Wormhole.
WH_DRAM_CFG: dict = {
    (1, 256, 352, 352): _wh_dram_352_b1,
    (4, 256, 352, 352): _wh_dram_352_b4,
    (8, 256, 352, 352): _wh_dram_352_b8,
    (1, 256, 512, 512): _wh_dram_512_b1,
    (1, 256, 768, 768): _wh_dram_768_b1,
    (1, 256, 1024, 1024): _wh_dram_1024_b1,
    (1, 256, 1152, 1152): _wh_dram_1152_b1,
    (1, 256, 1280, 1280): _wh_dram_1280_b1,
}


#: Wormhole 512 b1 ([1, 256, 512, 512] bf16, 8x9=72 cores) split-B config from w44-bmm-splitb (`.103`, AICLK 1000 MHz):
#:   tri_out (ta=False, tb=True): 2.2831 -> 2.0744 ms (-9.14%; max_abs=0.0 vs tail_split=8)
#:   tri_in  (ta=True,  tb=True): 2.4905 -> 2.1559 ms (-13.43%; max_abs=0.0 vs tail_split=8)
def _wh_dram_512_b1_bf16(transpose_a: bool, transpose_b: bool) -> dict:
    return {
        "b_split_cols": 8,
        "tail_split": 8,
        "a_depth": 2,
        "m2n2": True,
        "b_ovlp": True,
    }


#: Wormhole Mol-1 / OpenDDE v2 512 b1 bf16 (8x9=72 cores) split-B config (`max_abs=0.0` vs tail_split=8):
#: - bfp8 out (`.110` w7-triin-sweep, AICLK 1000 MHz):
#:   [1, 320, 512, 512] tri_in:  2.9690 -> 2.6526 ms (-10.66%), tri_out: 2.8840 -> 2.1351 ms (-25.97%)
#:   [1, 448, 512, 512] tri_in:  4.2147 -> 3.6307 ms (-13.86%), tri_out: 4.0654 -> 2.9197 ms (-28.18%)
#:   [1, 512, 512, 512] tri_in:  4.7687 -> 4.0640 ms (-14.78%), tri_out: 4.6788 -> 3.2478 ms (-30.58%)
#: - bf16 out (`.103` sweep-bmm-v2, AICLK 1000 MHz):
#:   [1, 320, 512, 512] tri_out: 2.9843 -> 2.4742 ms (-17.09%); tri_in stays on tail_split=8
#:   [1, 448, 512, 512] tri_out: 4.2676 -> 3.4030 ms (-20.26%); tri_in stays on tail_split=8
#:   [1, 512, 512, 512] tri_out: 4.7900 -> 3.8278 ms (-20.09%); tri_in stays on tail_split=8
def _wh_dram_wide_512_b1_bf16(transpose_a: bool, transpose_b: bool, out_dtype=None) -> dict:
    if out_dtype == ttnn.bfloat8_b and transpose_a and not transpose_b:
        return {
            "b_split_cols": 8,
            "tail_split": 8,
            "a_depth": 2,
            "m2n2": True,
            "b_ovlp": True,
            "b0_ovlp": True,
        }
    if transpose_a or not transpose_b:
        return {}
    cfg = {
        "b_split_cols": 8,
        "tail_split": 4 if out_dtype == ttnn.bfloat8_b else 8,
        "a_depth": 2,
        "m2n2": True,
        "b_ovlp": True,
        "b0_ovlp": True,
        "b_pace": 4,
        "a_pace": 16,
    }
    if out_dtype == ttnn.bfloat8_b:
        cfg["out_depth"] = 4
    return cfg


#: Wormhole bf16 a-sibling-mcast configs (`.112`, AICLK 1000 MHz, HiFi3, `max_abs=0.0`, `fin=True`):
#: - 768 b1  (ns=2, 32 pairs = 64 cores, w77c-amcast-sizes):
#:   tri_in  (ta=True,  tb=False): 8.559 -> 5.528 ms (-3.031, 1.55x)
#:   tri_out (ta=False, tb=True):  7.200 -> 5.050 ms (-2.150, 1.43x)
#: - 1024 b1 (ns=2, 32 pairs = 64 cores, w77c-amcast-sizes):
#:   tri_in  (ta=True,  tb=False): 14.637 -> 10.733 ms (-3.904, 1.36x)
#:   tri_out (ta=False, tb=True):  14.186 -> 10.029 ms (-4.157, 1.41x)
#: - 1280 b1 (ns=4, 18 quads = 72 cores, w77a + w77c + full-fold ABBA w77b2: 71.81 -> 66.541 s, -5.269 s, bit-exact):
#:   tri_in  (ta=True,  tb=False): 34.999 (bp0) / 29.280 (bp8) -> 18.136 ms (w77c: 18.322 ms, 1.91-1.93x)
#:   tri_out (ta=False, tb=True):  33.767 (bp0) / 30.629 (bp8) -> 18.179 ms (1.86x)
#: - 1408 b1 (ns=4, 18 quads = 72 cores, w77c-amcast-sizes):
#:   tri_in  (ta=True,  tb=False): 43.723 -> 27.762 ms (-15.961, 1.58x)
#:   tri_out (ta=False, tb=True):  43.852 -> 25.866 ms (-17.986, 1.70x)
def _wh_dram_768_b1_bf16(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {"a_mcast": True, "a_depth": 16, "b_pace": 16}
    if not transpose_a and transpose_b:
        return {"a_mcast": True, "a_depth": 2, "b_pace": 16}
    return {}


def _wh_dram_1024_b1_bf16(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {"a_mcast": True, "a_depth": 8, "b_pace": 8}
    if not transpose_a and transpose_b:
        return {"a_mcast": True, "a_depth": 2, "b_pace": 16}
    return {}


def _wh_dram_1280_b1_bf16(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {"a_mcast": True, "a_depth": 16, "b_pace": 16}
    if not transpose_a and transpose_b:
        # w88a (`.112`, AICLK 1000 MHz, max_abs=0.0): 18.563 -> 16.732 ms (-1.831 ms, -9.9%, min 16.496).
        return {"a_mcast": True, "split": 4, "depth": 1, "a_depth": 4, "b_pace": 0, "og_rem": True}
    return {}


def _wh_dram_1408_b1_bf16(transpose_a: bool, transpose_b: bool) -> dict:
    if transpose_a and not transpose_b:
        return {"a_mcast": True, "a_depth": 16, "b_pace": 16}
    if not transpose_a and transpose_b:
        return {"a_mcast": True, "a_depth": 2, "b_pace": 0}
    return {}


WH_DRAM_CFG_BF16: dict = {
    (1, 256, 512, 512): _wh_dram_512_b1_bf16,
    (1, 320, 512, 512): _wh_dram_wide_512_b1_bf16,
    (1, 448, 512, 512): _wh_dram_wide_512_b1_bf16,
    (1, 512, 512, 512): _wh_dram_wide_512_b1_bf16,
    (1, 256, 768, 768): _wh_dram_768_b1_bf16,
    (1, 256, 1024, 1024): _wh_dram_1024_b1_bf16,
    (1, 256, 1280, 1280): _wh_dram_1280_b1_bf16,
    (1, 256, 1408, 1408): _wh_dram_1408_b1_bf16,
}

#: Opt-in (`TT_BIO_BRES_WH_EXT=1`) Wormhole DRAM split-B overrides for OpenDDE v2 c_z=384 bf16
#: and bfp8 (pair_bfp8z) Mol-1 / OpenDDE v2 c_z=320/384/448/512. Kept behind env until device-measured.
WH_DRAM_CFG_EXT: dict = {
    (1, 320, 512, 512): _wh_dram_512_b1,
    (1, 384, 512, 512): _wh_dram_512_b1,
    (1, 448, 512, 512): _wh_dram_512_b1,
    (1, 512, 512, 512): _wh_dram_512_b1,
}
WH_DRAM_CFG_BF16_EXT: dict = {
    (1, 384, 512, 512): _wh_dram_wide_512_b1_bf16,
}


WH_EXT = False
WH_AMC512 = False
WH_AMC384 = False
WH_AMC_ALL = False


def dram_kwargs(a, b, transpose_a=False, transpose_b=False, out_dtype=None) -> dict:
    """Return `bmm_res.matmul` kwargs for the opt-in `trimul_bres_bh_dram` / `trimul_bres_wh_dram` levers."""
    base = {"tail_split": DRAM_TAIL_SPLIT, "res_a": bool(FORCE_RES_A)}
    is_wh = _tt().arch_name() == "wormhole_b0"
    wh_ext = is_wh and env_flag("TT_BIO_BRES_WH_EXT", bool(WH_EXT))
    if a.dtype == ttnn.bfloat8_b and b.dtype == ttnn.bfloat8_b:
        table = WH_DRAM_CFG if is_wh else BH_DRAM_CFG
        ext = WH_DRAM_CFG_EXT if wh_ext else None
    elif is_wh and a.dtype == ttnn.bfloat16 and b.dtype == ttnn.bfloat16:
        table = WH_DRAM_CFG_BF16
        ext = WH_DRAM_CFG_BF16_EXT if wh_ext else None
    else:
        return base
    shp = tuple(int(d) for d in a.shape)
    cfg = table.get(shp) or (ext.get(shp) if ext else None)
    if not cfg:
        return base
    if callable(cfg):
        import inspect
        if "out_dtype" in inspect.signature(cfg).parameters:
            res = {**base, **cfg(transpose_a, transpose_b, out_dtype=out_dtype)}
        else:
            res = {**base, **cfg(transpose_a, transpose_b)}
    else:
        res = {**base, **cfg}
    if is_wh and a.dtype == ttnn.bfloat16 and b.dtype == ttnn.bfloat16 and transpose_a and not transpose_b:
        if shp == (1, 512, 512, 512) and out_dtype == ttnn.bfloat16 and env_flag("TT_BIO_BRES_WH_AMC512", bool(WH_AMC512)):
            # S25 .111 (max_abs=0.0): 5.1021 -> 4.1708 ms (1.223x)
            return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 8}
        if shp == (1, 384, 512, 512) and out_dtype == ttnn.bfloat8_b and env_flag("TT_BIO_BRES_WH_AMC384", bool(WH_AMC384)):
            # S25 .111 (max_abs=0.0): 3.1571 -> 3.1026 ms (1.018x)
            return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 4, "row_rot": True}
        if env_flag("TT_BIO_BRES_WH_AMC_ALL", bool(WH_AMC_ALL)):
            # S33/S34 .108 (max_abs=0.0, finite=True):
            #   bf16->bf16: 320 -15.7%, 384 -16.7%, 448 -16.9%, 512 -16.8%
            #   bf16->bfp8: 320 -1.9% vs ext (-15.2% ts1), 448 -0.6% vs ext, 512 -0.3% vs ext
            if out_dtype == ttnn.bfloat16:
                if shp == (1, 320, 512, 512):
                    return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 8}
                if shp in ((1, 384, 512, 512), (1, 448, 512, 512)):
                    return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 8, "row_rot": True}
                if shp == (1, 512, 512, 512):
                    return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 8}
            elif out_dtype == ttnn.bfloat8_b:
                if shp in ((1, 320, 512, 512), (1, 512, 512, 512)):
                    return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 8, "row_rot": True}
                if shp in ((1, 384, 512, 512), (1, 448, 512, 512)):
                    return {**base, "a_mcast": True, "a_depth": 8, "b_pace": 4, "row_rot": True}
    return res
def _parse_whole_ch(v: str) -> bool | int | tuple[int, int]:
    v = v.strip().lower()
    if not v or v in ("0", "false", "no", "off"):
        return False
    if v in ("1", "true", "yes", "on"):
        return True
    if "," in v:
        a, b = v.split(",", 1)
        return (int(a), int(b))
    return int(v)


#: Whole-channel multi-channel batched kernel for small shapes (<= WHOLE_CH_MAX_TILES per channel, e.g. 128/256 tokens).
#: Bit-exact: loads K channels behind one read barrier, hoists TA transpose across all K channels, drains K_WR channels per flush.
#: False = off, True = auto K (up to 4), int = K cap, (k_cap, k_wr) tuple = explicit caps.
WHOLE_CH: bool | int | tuple[int, int] = _parse_whole_ch(os.environ.get("TT_BIO_BRES_WC", ""))
WHOLE_CH_MAX_TILES = 64
#: L1 a core may spend on CBs: b depth * kt * nt + a A_DEPTH * kt (+ kt bf16 staged for transpose_a) + out 2 * nt tiles.
L1_BUDGET = 1200 * 1024
_CACHE: dict = {}
_TT = None


def _tt():
    global _TT
    if _TT is None:
        from . import tenstorrent as tt
        _TT = tt
    return _TT


_OPS = None


def _ops():
    global _OPS
    if _OPS is None:
        from . import ops
        _OPS = ops
    return _OPS


def _groups(kt, nb, ns, transpose_a, small=False, ta_ag=0, og_rem=False):
    """(a read group, output drain) in tiles: whole rows unsplit; split (or `small`, B8's tight L1), the transpose
    group and compute's OG."""
    if ns == 1 and not small:
        return kt, nb
    # compute.cpp transposes 4 tiles per iteration and pops SLOT when AG < KT, so AG must be SPLIT_GROUP (4) or KT.
    if transpose_a and ta_ag not in (0, SPLIT_GROUP, kt):
        raise ValueError(f"ta_ag={ta_ag} must be 0, {SPLIT_GROUP}, or kt={kt}")
    ag = (ta_ag or SPLIT_GROUP) if transpose_a else kt
    if og_rem and ns > 1 and nb >= 3 and nb % 4 != 0:
        return ag, (4 if nb >= 4 else nb)
    return ag, (4 if nb % 4 == 0 else 2 if nb % 2 == 0 else 1)


def _rest_bytes(kt, nb, ns, a_bytes, transpose_a, b8=False, out_bytes=None, a_depth=A_DEPTH, ta_ag=0,
                ta_rb=1, ta_rinner=False, og_rem=False):
    """Every CB but b's: a's row tiles (the raw transposed groups + the bf16 stage), the output and B8's b stage."""
    bf16 = MG.tile_bytes(ttnn.bfloat16)
    ob = bf16 if out_bytes is None else out_bytes
    ag, w = _groups(kt, nb, ns, transpose_a, b8, ta_ag, og_rem=og_rem)
    rb = ta_rb if transpose_a else 1
    ri = bool(ta_rinner) and transpose_a and rb > 1
    raw_tiles = (a_depth * rb * kt) if ri else (a_depth * ag)
    return raw_tiles * a_bytes + transpose_a * rb * kt * bf16 + 2 * w * ob + b8 * 2 * _bg(kt, nb) * bf16


def _auto_ta_rb(mt, kt, nb, ns, depth, a_bytes, b_bytes, ob, budget, ta_ag, og_rem=False):
    """Pick (ta_rb, ta_rinner, a_depth) for Wormhole bfp8 transpose_a when L1 permits (bit-exact)."""
    b_bytes_total = depth * kt * nb * b_bytes
    if ns == 1 and depth == 2:
        for rb in (8, 4):
            if rb <= mt // 2:
                rest = _rest_bytes(kt, nb, ns, a_bytes, True, False, out_bytes=ob, a_depth=2,
                                   ta_ag=ta_ag, ta_rb=rb, ta_rinner=False, og_rem=og_rem)
                if b_bytes_total + rest <= budget:
                    return rb, False, 2
    elif depth == 1:
        for rb in (4, 2):
            if rb * kt <= 104:
                rest = _rest_bytes(kt, nb, ns, a_bytes, True, False, out_bytes=ob, a_depth=1,
                                   ta_ag=ta_ag, ta_rb=rb, ta_rinner=True, og_rem=og_rem)
                if b_bytes_total + rest <= budget:
                    return rb, True, 1
    return 1, False, None


def _bg(kt, nb):
    """BRES_B8's b staging group in tiles: compute repacks b two tiles at a time where the count allows."""
    return 2 if kt * nb % 2 == 0 else 1


def _nb(nt, ns):
    """Width in tiles of each of `ns` column blocks over `nt` columns (the last overlaps where it does not divide)."""
    return -(-nt // ns) if ns else 0


def _plan(kt, nt, a_bytes, b_bytes, budget=L1_BUDGET, transpose_a=False, split=None, b8=False,
          out_bytes=None, a_depth=A_DEPTH, ta_ag=0, og_rem=False):
    """(column blocks ns, b units in flight 2 or 1) for the fewest blocks that fit, or (0, 0). `split` None takes
    BRES_SPLIT; False allows only ns = 1, an int asks for that many (fewer where the same width covers NT in fewer)."""
    if split is None:
        split = BRES_SPLIT if BRES_SPLIT is not None else _tt().arch_name() == "wormhole_b0"
    if split is False:
        cands = (1,)
    elif split is True:
        cands = range(1, nt + 1)
    else:
        cands = (split,)
    for ns in cands:
        nb = _nb(nt, ns)
        ns = _nb(nt, nb)
        rest = _rest_bytes(kt, nb, ns, a_bytes, transpose_a, b8, out_bytes=out_bytes, a_depth=a_depth, ta_ag=ta_ag,
                           og_rem=og_rem)
        for depth in (2, 1):
            if depth * kt * nb * b_bytes + rest <= budget:
                return ns, depth
    return 0, 0


def cb_bytes(kt, nt, a_dtype, b_dtype, transpose_a=False, compute_kernel_config=None, budget=L1_BUDGET) -> int:
    """Static CB bytes per core a call at this shape plans, or 0 where `matmul` declines on these arguments.

    For a caller deciding whether a tensor it is about to place in L1 can sit beside this call: the budget is a
    constant, not a fit test against live L1, so an L1 buffer above `unreserved - cb_bytes` clashes at program
    creation. At 512 tokens that is 1179648 B (1212416 with transpose_a), which no L1 `a` operand fits beside.
    """
    if compute_kernel_config is not None and not compute_kernel_config.fp32_dest_acc_en:
        return 0
    a_bytes, b_bytes = MG.tile_bytes(a_dtype), MG.tile_bytes(b_dtype)
    ns, depth = _plan(kt, nt, a_bytes, b_bytes, budget, transpose_a)
    nb = _nb(nt, ns)
    return depth and depth * kt * nb * b_bytes + _rest_bytes(kt, nb, ns, a_bytes, transpose_a)


_DRAM_BANKS: dict = {}


def rot_pays(device, n) -> bool:
    """Whether `rot` spreads an [.., n, n] output's channel reads: a channel's page count is a multiple of the banks."""
    if not ROT:
        return False
    # `get_memory_view` drains the whole pipeline on every call (~1.7 ms CPU); num_banks is a chip constant.
    k = (device.id(), str(device.arch())) if hasattr(device, "id") and hasattr(device, "arch") else id(device)
    nb = _DRAM_BANKS.get(k)
    if nb is None:
        nb = _DRAM_BANKS[k] = int(ttnn.get_memory_view(device, ttnn.BufferType.DRAM).num_banks)
    return (n // 32) ** 2 % nb == 0


def _plan_a_mcast_groups(dev, g, C, ns, max_cores=0):
    """Build contiguous row-groups of ``ns`` physically-adjacent cores sharing a-reads via multicast.

    Returns ``(grid, groups)`` where each entry in ``groups`` is
    ``(logical_coords, phys_coords, c_first, c_count)``, or ``None`` if physical adjacency fails.
    """
    if ns < 2 or g.x < ns:
        return None
    gpr = g.x // ns
    rows = g.y
    if max_cores:
        max_rows = max_cores // (gpr * ns)
        if max_rows < 1:
            return None
        rows = min(rows, max_rows)
    n_groups = gpr * rows
    if n_groups < 1 or C < n_groups:
        return None
    # If dropping one row yields equal max channels/group with zero tail imbalance, use fewer cores
    # (less DRAM contention, exact same compute wave). e.g. C=256, ns=2 on 8x9 -> 32 pairs (8 ch each) vs 36 (8/7).
    if not max_cores and rows > 1:
        g_less = gpr * (rows - 1)
        if g_less >= 1 and (C + g_less - 1) // g_less == (C + n_groups - 1) // n_groups:
            rows -= 1
            n_groups = g_less
    groups_xy = []
    for y in range(rows):
        for gx in range(gpr):
            log = [ttnn.CoreCoord(gx * ns + s, y) for s in range(ns)]
            try:
                phys = [dev.worker_core_from_logical_core(c) for c in log]
            except Exception:
                return None
            # Require identical physical y and contiguous physical x so one mcast rect covers the exact group.
            if any(p.y != phys[0].y for p in phys):
                return None
            xs = [p.x for p in phys]
            if sorted(xs) != list(range(min(xs), max(xs) + 1)):
                return None
            groups_xy.append((log, phys))
    base = C // n_groups
    rem = C % n_groups
    c_cur = 0
    groups = []
    ranges = []
    for gi, (log, phys) in enumerate(groups_xy):
        cc = base + (1 if gi < rem else 0)
        groups.append((log, phys, c_cur, cc))
        c_cur += cc
    assert c_cur == C
    # Full rectangle when gpr*ns == g.x, otherwise one range per row.
    if gpr * ns == g.x:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, rows - 1)))
    else:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gpr * ns - 1, rows - 1)))
    return ttnn.CoreRangeSet(ranges), groups


def _build(a, b, out, C, mt, kt, nt, ta, tb, ns, depth, fidelity, max_cores, abl=0, b8=False, rot=False,
           tail_split=1, a_depth=A_DEPTH, ta_ag=0, read_rot=None, row_rot=False, a_bulk=False, b_pace=0,
           ta_rb=1, ta_rinner=False, a_mcast=False, og_rem=False):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    total_units = C * ns
    nb = _nb(nt, ns)
    use_og_rem = bool(og_rem) and ns > 1 and nb >= 3 and nb % 4 != 0
    ag, w = _groups(kt, nb, ns, ta, b8, ta_ag, og_rem=use_og_rem)
    avail = min(max_cores, g.x * g.y) if max_cores else g.x * g.y
    rem = total_units % avail
    rb = ta_rb if ta else 1
    ri = bool(ta_rinner) and ta and rb > 1
    use_a_bulk = bool(a_bulk) and ns == 1 and not b8 and a_depth >= mt and ag == kt
    mc_plan = (_plan_a_mcast_groups(dev, g, C, ns, max_cores)
               if (a_mcast and ns > 1 and not b8 and not use_a_bulk and rb == 1) else None)
    use_a_mcast = mc_plan is not None
    ts = tail_split
    if not use_a_mcast and avail == g.x * g.y and total_units >= avail and rem > 0:
        while ts > 1 and (mt % ts != 0 or rem * ts > avail):
            ts //= 2
    use_ts = (not use_a_mcast and ts > 1 and avail == g.x * g.y and total_units >= avail
              and rem > 0 and mt % ts == 0 and rem * ts <= avail)
    if use_a_mcast:
        grid, mc_groups = mc_plan
    elif use_ts:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    else:
        _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, total_units, max_cores)

    def cb(idx, tiles, dtype):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
        return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid,
                                 format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if use_a_mcast:
        for log, phys, c0, cc in mc_groups:
            xs = [p.x for p in phys]
            ys = [p.y for p in phys]
            mx0, my0, mx1, my1 = min(xs), min(ys), max(xs), max(ys)
            sib_xy = [(p.x << 16) | p.y for p in phys]
            for s, coord in enumerate(log):
                cx, cy = coord.x, coord.y
                # compute reads arg 1 (count=cc) and arg 4 (tail_rc=0); reader/writer read args 5..
                base_args = [0, cc, 0, 0, 0, s, c0, cc]
                rd[cx][cy] = base_args + [mx0, my0, mx1, my1] + sib_xy
                cp[cx][cy] = [0, cc, 0, 0, 0]
                wr[cx][cy] = base_args
    elif use_ts:
        base = total_units // avail
        slice_rows = mt // ts
        idx = 0
        for cx in range(g.x):
            for cy in range(g.y):
                first = idx * base
                if idx < rem * ts:
                    tu = avail * base + (idx // ts)
                    tr0 = (idx % ts) * slice_rows
                    trc = slice_rows
                else:
                    tu = tr0 = trc = 0
                rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, base, tu, tr0, trc]
                idx += 1
    else:
        first = 0
        for group, per in ((cg1, work1), (cg2, work2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per, 0, 0, 0]
                        first += per
        assert first == total_units, (first, C, ns)
    bg = _bg(kt, nb) if b8 else 0
    rct = [mt, kt, nt, int(ta), int(tb), nb, ag, bg]
    for t in (a, b):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [mt, nt, nb, w] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    rr = READ_ROT if read_rot is None else read_rot
    r_defs = ([("BRES_NO_A", "1")] * bool(abl & 4) + [("BRES_NO_B", "1")] * bool(abl & 8)
              + [("BRES_READ_ROT", "1")] * bool(rr)
              + [("BRES_ROW_ROT", "1")] * bool(row_rot)
              + [("BRES_A_BULK", "1")] * use_a_bulk
              + [("BRES_A_MCAST", "1")] * use_a_mcast
              + ([("BRES_B_PACE", str(int(b_pace)))] if b_pace else [])
              + ([("BRES_TA_RB", str(rb))] if rb > 1 else [])
              + ([("BRES_TA_RINNER", "1")] if ri else []))
    w_defs = (([("BRES_NO_WRITE", "1")] if abl & 2 else [])
              + ([("BRES_ROT", "1")] if rot else [])
              + ([("BRES_ROW_ROT", "1")] if row_rot else [])
              + ([("BRES_A_MCAST", "1")] if use_a_mcast else []))
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd, common_runtime_args=[0] * 2,
                                   defines=r_defs, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr, common_runtime_args=[0],
                                   defines=w_defs, config=ttnn.WriterConfigDescriptor())
    slot = ag if (ns > 1 or b8) and ag < kt else 0
    same_ab = int((ttnn.bfloat8_b if b8 else b.dtype) == a.dtype)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[mt, kt, nb, int(ta), int(tb), slot, bg, same_ab], runtime_args=cp,
        defines=([("BRES_NO_MM", "1")] if abl & 1 else [])
        + ([("BRES_TA_RB", str(rb))] if rb > 1 else [])
        + ([("BRES_TA_RINNER", "1")] if ri else [])
        + ([("BRES_OG_REM", "1")] if use_og_rem else []),
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    a_cb = cb(A_CB, rb * kt, ttnn.bfloat16) if ta else cb(A_CB, a_depth * kt, a.dtype)
    cbs = [a_cb, cb(B_CB, depth * kt * nb, ttnn.bfloat8_b if b8 else b.dtype), cb(OUT_CB, 2 * w, out.dtype)]
    if ta:
        cbs.append(cb(A_RAW_CB, (a_depth * rb * kt) if ri else (a_depth * ag), a.dtype))
    if b8:
        cbs.append(cb(B_RAW_CB, 2 * bg, b.dtype))
    sems = ([ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1, 2)]
            if use_a_mcast else [])
    return [reader, writer, compute], cbs, sems


def _tail_split_res_a(C, avail, mt, nt, rh, tail_split, tail_n_split):
    """Return (tm, tn) for tail-wave splitting of ``C % avail`` channels, stepping down if needed to fit ``avail``."""
    rem = C % avail if (avail and C >= avail) else 0
    if rem == 0:
        return 1, 1
    tm_ok = lambda m: m >= 1 and mt % m == 0 and (mt // m) % rh == 0  # noqa: E731
    tn_ok = lambda n: n >= 1 and nt % n == 0  # noqa: E731
    cands = [(tail_split, tail_n_split)]
    if tail_split * tail_n_split > 1:
        for m in (tail_split, 2, 1):
            for n in (tail_n_split, 4, 2, 1):
                if (m, n) not in cands:
                    cands.append((m, n))
    best = (1, 1)
    for m, n in cands:
        if m * n > best[0] * best[1] and tm_ok(m) and tn_ok(n) and rem * m * n <= avail:
            best = (m, n)
            if (m, n) == (tail_split, tail_n_split):
                return best
    return best


def _plan_res_a(mt, kt, a_bytes, b_bytes, out_bytes, transpose_a, budget, b_depth=2, out_depth=None,
                ag_raw=None, a_raw_tiles=None, ta_b8=False, a_band=0):
    """Return (out_depth, ag_raw, a_raw_tiles, cb_bytes, mb) if the a-resident kernel fits ``budget``, else None."""
    rh = 4 if mt % 4 == 0 else (2 if mt % 2 == 0 else 1)
    bf16 = MG.tile_bytes(ttnn.bfloat16)
    mb_cands = (int(a_band),) if (isinstance(a_band, int) and a_band > 0) else (
        tuple(m for m in (mt, mt // 2, mt // 4) if m > 0 and mt % m == 0 and m % rh == 0)
        if a_band == "auto" else (mt,))
    b_cb_bytes = b_depth * kt * b_bytes
    od_cands = tuple(d for d in (out_depth, 4, 2, 1) if d is not None and d <= out_depth) if out_depth is not None else (2, 1)
    for mb in mb_cands:
        if mb <= 0 or mb > mt or mb % rh != 0:
            continue
        a_cb_bytes = mb * kt * (bf16 if (transpose_a and not ta_b8) else a_bytes)
        if not transpose_a:
            for od in od_cands:
                tot = a_cb_bytes + b_cb_bytes + od * rh * out_bytes
                if tot <= budget:
                    return od, 1, 0, tot, mb
            continue
        raw_cands = ((a_raw_tiles, ag_raw or a_raw_tiles),) if a_raw_tiles is not None else (
            (4, ag_raw or 2), (2, ag_raw or 2), (1, 1))
        for rt, ag in raw_cands:
            if kt % ag != 0 or ag > rt or ag > 4:
                continue
            for od in od_cands:
                tot = a_cb_bytes + b_cb_bytes + od * rh * out_bytes + rt * a_bytes
                if tot <= budget:
                    return od, ag, rt, tot, mb
    return None


def _build_res_a(a, b, out, C, mt, kt, nt, ta, tb, fidelity, max_cores, abl=0, rot=False,
                 tail_split=1, tail_n_split=1, l1_rot=True, b_depth=2, out_depth=2,
                 a_chunk_rows=4, ag_raw=2, a_raw_tiles=4, a_pace=4, b_pace=0, ta_b8=False, a_band=0):
    g = a.device().compute_with_storage_grid_size()
    rh = 4 if mt % 4 == 0 else (2 if mt % 2 == 0 else 1)
    avail = min(max_cores, g.x * g.y) if max_cores else g.x * g.y
    tm, tn = (_tail_split_res_a(C, avail, mt, nt, rh, tail_split, tail_n_split)
              if avail == g.x * g.y else (1, 1))
    sub_per = tn * tm
    use_ts = sub_per > 1 and avail == g.x * g.y and C >= avail and (C % avail) > 0
    if use_ts:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    else:
        _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, C, max_cores)

    def cb(idx, tiles, dtype):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
        return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid,
                                 format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if use_ts:
        base = C // avail
        rem = C % avail
        slice_rows = mt // tm
        slice_cols = nt // tn
        idx = 0
        for cx in range(g.x):
            for cy in range(g.y):
                first = idx * base
                if idx < rem * sub_per:
                    tc = avail * base + (idx // sub_per)
                    sub = idx % sub_per
                    sn, sm = sub // tm, sub % tm
                    tn0 = sn * slice_cols
                    tnb = slice_cols
                    tr0 = sm * slice_rows
                    trc = slice_rows
                else:
                    tc = tn0 = tnb = tr0 = trc = 0
                rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, base, tc, tn0, tnb, tr0, trc, idx]
                idx += 1
    else:
        first = 0
        idx = 0
        for group, per in ((cg1, work1), (cg2, work2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per, 0, 0, 0, 0, 0, idx]
                        first += per
                        idx += 1
        assert first == C, (first, C)

    rct = [kt, nt, int(tb), b_pace] + list(ttnn.TensorAccessorArgs(b).get_compile_time_args())
    wct = ([mt, kt, nt, int(ta), rh, a_chunk_rows, ag_raw, a_pace]
           + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
           + list(ttnn.TensorAccessorArgs(a).get_compile_time_args()))
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    mb = int(a_band) if (a_band and 0 < int(a_band) < mt) else mt
    mb_def = [("BRES_A_BAND", str(mb))] if mb < mt else []
    r_defs = [("BRES_NO_B", "1")] * bool(abl & 8) + ([("BRES_A_BAND", str(mb)), ("BRES_MT", str(mt))] if mb < mt else [])
    import os as _os
    w_trid = (_os.environ["BR_W_TRID"] == "1" if "BR_W_TRID" in _os.environ else W_TRID) and out_depth >= 2
    w_defs = ([("BRES_NO_WRITE", "1")] * bool(abl & 2) + [("BRES_NO_A", "1")] * bool(abl & 4)
              + [("BRES_ROT", "1")] * bool(rot) + [("BRES_L1_ROT", "1")] * bool(l1_rot)
              + ([("BRES_W_TRID", "1"), ("BRES_W_TRID_OD", str(out_depth))] if w_trid else []) + mb_def)
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader_ra.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd, common_runtime_args=[0],
                                   defines=r_defs, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer_ra.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr, common_runtime_args=[0, 0],
                                   defines=w_defs, config=ttnn.WriterConfigDescriptor())
    same_ab = int(b.dtype == a.dtype)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_ra.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[mt, kt, nt, int(ta), int(tb), rh, a_chunk_rows, ag_raw, same_ab], runtime_args=cp,
        defines=([("BRES_NO_MM", "1")] if abl & 1 else []) + mb_def,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    a_cb_dtype = ttnn.bfloat16 if (ta and not ta_b8) else a.dtype
    cbs = [cb(A_CB, mb * kt, a_cb_dtype), cb(B_CB, b_depth * kt, b.dtype), cb(OUT_CB, out_depth * rh, out.dtype)]
    if ta:
        cbs.append(cb(A_RAW_CB, a_raw_tiles, a.dtype))
    return [reader, writer, compute], cbs


def _plan_whole_ch(mt, kt, nt, a_bytes, b_bytes, out_bytes, transpose_a, budget=L1_BUDGET,
                   k_cap=4, k_wr_cap=None, max_ch_tiles=WHOLE_CH_MAX_TILES):
    """Return (k_max, k_wr, cb_bytes) if whole-channel multi-channel batching fits `budget`, else None."""
    an, bn, on = mt * kt, kt * nt, mt * nt
    if max(an, bn, on) > max_ch_tiles:
        return None
    bf16 = MG.tile_bytes(ttnn.bfloat16)
    cands = []
    for k in (k_cap, 8, 4, 2, 1):
        if 1 <= k <= k_cap and k not in cands:
            cands.append(k)
    for k in cands:
        kw_init = min(k, k_wr_cap) if k_wr_cap is not None else min(k, 4)
        kw_cands = []
        for kw in (kw_init, 4, 2, 1):
            if 1 <= kw <= kw_init and kw not in kw_cands:
                kw_cands.append(kw)
        a_in = 2 * k * an * a_bytes
        b_in = 2 * k * bn * b_bytes
        a_st = (k * an * bf16) if transpose_a else 0
        for kw in kw_cands:
            tot = a_in + b_in + a_st + 2 * kw * on * out_bytes
            if tot <= budget:
                return k, kw, tot
    return None


def _build_whole_ch(a, b, out, C, mt, kt, nt, ta, tb, k_max, k_wr, fidelity, max_cores, abl=0, rot=False):
    g = a.device().compute_with_storage_grid_size()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, C, max_cores)

    def cb(idx, tiles, dtype):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
        return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid,
                                 format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    idx = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per, idx]
                    first += per
                    idx += 1
    assert first == C, (first, C)

    rct = [mt, kt, nt, int(ta), int(tb), k_max]
    for t in (a, b):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [mt, nt, k_wr] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_wc.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=rct, runtime_args=rd, common_runtime_args=[0, 0],
        defines=[("BRES_NO_A", "1")] * bool(abl & 4) + [("BRES_NO_B", "1")] * bool(abl & 8),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_wc.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=wct, runtime_args=wr, common_runtime_args=[0],
        defines=([("BRES_NO_WRITE", "1")] if abl & 2 else []) + ([("BRES_ROT", "1")] if rot else []),
        config=ttnn.WriterConfigDescriptor(),
    )
    same_ab = int(b.dtype == a.dtype)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_wc.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[mt, kt, nt, int(ta), int(tb), k_max, same_ab], runtime_args=cp,
        defines=[("BRES_NO_MM", "1")] if abl & 1 else [],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    an, bn, on = mt * kt, kt * nt, mt * nt
    a_cb = cb(A_CB, k_max * an, ttnn.bfloat16) if ta else cb(A_CB, 2 * k_max * an, a.dtype)
    cbs = [a_cb, cb(B_CB, 2 * k_max * bn, b.dtype), cb(OUT_CB, 2 * k_wr * on, out.dtype)]
    if ta:
        cbs.append(cb(A_RAW_CB, 2 * k_max * an, a.dtype))
    return [reader, writer, compute], cbs


def _tail_slice(mt: int, ts: int, part: int, m2n2: bool = False) -> tuple[int, int]:
    """Return ``(r0, rc)`` for tail-wave slice ``part`` in ``[0, ts)`` (even row counts when ``m2n2`` and even ``mt``)."""
    if m2n2 and mt % 2 == 0:
        q, r = divmod(mt // 2, ts)
        tr0 = sum((q + (1 if s < r else 0)) * 2 for s in range(part))
        trc = (q + (1 if part < r else 0)) * 2
        return tr0, trc
    q, r = divmod(mt, ts)
    tr0 = sum(q + (1 if s < r else 0) for s in range(part))
    trc = q + (1 if part < r else 0)
    return tr0, trc


def _build_b_split(a, b, out, C, mt, kt, nt, ta, tb, nb0, depth, fidelity, max_cores, abl=0, rot=False,
                   tail_split=1, a_depth=A_DEPTH, row_rot=False, a_bulk=False, b_pace=0, out_depth=2,
                   a_pace=0, b_ovlp=False, m2n2=False, ta_rows=1, a_chunk_rows=1, a_first=False,
                   defer_bwait=False, b0_ovlp=False, out_batch=False, a_rot=False, a_half_b0=False):
    g = a.device().compute_with_storage_grid_size()
    nb1 = nt - nb0
    avail = min(max_cores, g.x * g.y) if max_cores else g.x * g.y
    rem = C % avail
    ts = tail_split
    def _ts_ok(cand: int) -> bool:
        if cand <= 1 or rem * cand > avail:
            return False
        if m2n2 and mt % 2 == 0:
            return (mt // 2) >= cand
        return mt >= cand
    if avail == g.x * g.y and C >= avail and rem > 0:
        while ts > 1 and not _ts_ok(ts):
            ts = 2 if ts == 3 else ts // 2
    use_ts = avail == g.x * g.y and C >= avail and rem > 0 and _ts_ok(ts)
    if use_ts:
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    else:
        _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, C, max_cores)

    def cb(idx, tiles, dtype):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
        return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid,
                                 format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tail_rcs: list[int] = []
    if use_ts:
        base = C // avail
        idx = 0
        for cx in range(g.x):
            for cy in range(g.y):
                first = idx * base
                if idx < rem * ts:
                    tu = avail * base + (idx // ts)
                    tr0, trc = _tail_slice(mt, ts, idx % ts, m2n2=bool(m2n2))
                    tail_rcs.append(trc)
                else:
                    tu = tr0 = trc = 0
                rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, base, tu, tr0, trc]
                idx += 1
    else:
        first = 0
        for group, per in ((cg1, work1), (cg2, work2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per, 0, 0, 0]
                        first += per
        assert first == C, (first, C)

    rct = [mt, kt, nt, int(ta), int(tb), nb0]
    for t in (a, b):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [mt, kt, nt, int(tb), nb0, nt]
    for t in (out, b):
        wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    use_a_bulk = bool(a_bulk) and a_depth >= mt
    eff_tr = int(ta_rows) if (ta_rows and int(ta_rows) > 1) else (2 if m2n2 else 1)
    ct_def = 2 if m2n2 else 4
    rt_def = 2 if m2n2 else 1
    even_rows = mt % rt_def == 0 and all(trc % rt_def == 0 for trc in tail_rcs)
    tail_mn = nb0 % ct_def != 0 or nb1 % ct_def != 0 or not even_rows
    use_a_chunk = (
        int(a_chunk_rows)
        if (a_chunk_rows and int(a_chunk_rows) > 1 and a_depth >= int(a_chunk_rows)
            and mt % int(a_chunk_rows) == 0
            and all(trc % int(a_chunk_rows) == 0 for trc in tail_rcs)
            and (use_a_bulk or a_depth % int(a_chunk_rows) == 0))
        else 0
    )
    use_tr_pad = (not bool(ta)) and (not use_a_bulk) and eff_tr > 1 and (a_depth % eff_tr == 0) and (
        mt % eff_tr != 0 or any(trc % eff_tr != 0 for trc in tail_rcs)
    )
    use_a_half_b0 = bool(a_half_b0) and bool(ta) and use_a_bulk and not bool(b0_ovlp) and eff_tr >= 1
    r_defs = ([("BRES_NO_A", "1")] * bool(abl & 4) + [("BRES_NO_B", "1")] * bool(abl & 8)
              + [("BRES_ROW_ROT", "1")] * bool(row_rot)
              + [("BRES_A_BULK", "1")] * use_a_bulk
              + ([("BRES_BS_A_CHUNK", str(use_a_chunk))] if use_a_chunk else [])
              + ([("BRES_BS_TR_PAD", "1"), ("BRES_BS_TR_ROWS", str(eff_tr))] if use_tr_pad else [])
              + [("BRES_BS_A_ROT", "1")] * bool(a_rot)
              + [("BRES_BS_B0_OVLP", "1")] * bool(b0_ovlp)
              + ([("BRES_BS_A_HALF_B0", str(eff_tr))] if use_a_half_b0 else [])
              + [("BRES_BS_A_FIRST", "1")] * (bool(a_first) and not bool(b0_ovlp) and not use_a_half_b0)
              + ([("BRES_B_PACE", str(int(b_pace)))] if b_pace else [])
              + ([("BRES_A_PACE", str(int(a_pace)))] if a_pace else []))
    w_defs = ([("BRES_NO_WRITE", "1")] * bool(abl & 2) + [("BRES_NO_B", "1")] * bool(abl & 8)
              + [("BRES_ROT", "1")] * bool(rot) + [("BRES_ROW_ROT", "1")] * bool(row_rot)
              + [("BRES_BS_OVLP", "1")] * bool(b_ovlp)
              + [("BRES_BS_M2N2", "1")] * bool(m2n2)
              + [("BRES_BS_TAIL_MN", "1")] * bool(tail_mn)
              + [("BRES_BS_OUT_BATCH", "1")] * (bool(out_batch) and bool(m2n2) and even_rows and out_depth >= 4 and out_depth % 2 == 0)
              + ([("BRES_B_PACE", str(int(b_pace)))] if b_pace else []))
    c_defs = ([("BRES_NO_MM", "1")] * bool(abl & 1)
              + [("BRES_BS_M2N2", "1")] * bool(m2n2)
              + [("BRES_BS_TAIL_MN", "1")] * bool(tail_mn)
              + [("BRES_BS_TR_PAD", "1")] * use_tr_pad
              + [("BRES_BS_DEFER_BWAIT", "1")] * bool(defer_bwait)
              + ([("BRES_BS_TA_ROWS", str(eff_tr))] if eff_tr > 1 else []))
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader_bs.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd, common_runtime_args=[0, 0],
                                   defines=r_defs, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer_bs.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr, common_runtime_args=[0, 0],
                                   defines=w_defs, config=ttnn.WriterConfigDescriptor())
    same_ab = int(b.dtype == a.dtype)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bs.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[mt, kt, nt, int(ta), int(tb), nb0, same_ab], runtime_args=cp,
        defines=c_defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    a_cb = cb(A_CB, eff_tr * kt, ttnn.bfloat16) if ta else cb(A_CB, a_depth * kt, a.dtype)
    cbs = [a_cb, cb(OUT_CB, out_depth * nt, out.dtype)]
    if nb0 > 0:
        cbs.append(cb(B_CB, depth * kt * nb0, b.dtype))
    if nb1 > 0:
        cbs.append(cb(B_RAW_CB, depth * kt * nb1, b.dtype))
    if ta:
        cbs.append(cb(A_RAW_CB, a_depth * kt, a.dtype))
    return [reader, writer, compute], cbs


STATS = [0, 0]   # calls served, calls declined (None returned)
RES_A_STATS = [0, 0]   # res_a calls served, declined
WHOLE_CH_STATS = [0, 0]   # whole_ch calls served, declined


def matmul(a, b, compute_kernel_config=None, transpose_a=False, transpose_b=False, budget=L1_BUDGET, max_cores=0,
           depth=None, abl=0, split=None, b8=None, rot=False, out_dtype=ttnn.bfloat16,
           out_memory_config=None, tail_split=1, a_depth=A_DEPTH, ta_ag=0,
           res_a=False, tail_n_split=1, l1_rot=True, a_chunk_rows=4, out_depth=None,
           ag_raw=None, a_raw_tiles=None, a_pace=4, b_pace=0, whole_ch=None,
           read_rot=None, row_rot=None, a_bulk=None, b_split_cols=None,
           b_ovlp=False, m2n2=False, ta_rows=1, a_first=False, defer_bwait=False, bs_a_chunk=1,
           b0_ovlp=False, out_batch=False, a_rot=False, a_half_b0=False, ta_b8=None, a_band=0,
           a_mcast=False, ta_rb=None, ta_rinner=None, og_rem=False):
    """``a @ b`` over the channel axis as a new bf16 DRAM tensor, or None if the call is outside what the kernel does.

    It sums K in an fp32 dest at the caller's fidelity (HiFi4 without a config); a bf16-dest config declines.
    `max_cores` caps the channel split (0 = the whole grid) and `depth` forces b's channel depth; both are bench
    knobs that move scheduling, never a number, and so is `split` (see `_plan`). `b8` (None: BRES_B8) rounds a bf16 b
    to bfp8 in L1 where that plans fewer column blocks than bf16 does, and changes the result as that rounding does. `abl` is a bench-only stage mask that does change the result:
    1 skips the matmuls, 2 the output writes, 4 the reads of a, 8 the reads of b (time attribution, af2_trimul_bmm_sweep --abl,
    perf/rfd4/whbytes/bres_stage.py).
    `rot` (bool, or a callable asked with the allocated output) writes the output page-rotated (module doc).
    `out_dtype` bfloat8_b packs the fp32 dest straight to bfp8 (`trimul_x8`, `pair_x8`).
    `res_a` holds ``a[c]`` resident in L1 and streams ``b[c]`` one column at a time from DRAM into a double-buffered
    CB, overlapping DRAM reads with FPU work (exact same ``k = 0..KT-1`` fp32 sum, bit-identical).
    `whole_ch` (None: WHOLE_CH) batches K whole channels behind one read barrier and hoists TA transpose across all K
    channels (exact same ``k = 0..KT-1`` fp32 sum, bit-identical).
    """
    wc = WHOLE_CH if whole_ch is None else whole_ch
    out = _matmul(a, b, compute_kernel_config, transpose_a, transpose_b, budget, max_cores, depth, abl, split,
                  BRES_B8 if b8 is None else b8, rot, out_dtype, out_memory_config, tail_split, a_depth, ta_ag,
                  res_a=res_a, tail_n_split=tail_n_split, l1_rot=l1_rot, a_chunk_rows=a_chunk_rows,
                  out_depth=out_depth, ag_raw=ag_raw, a_raw_tiles=a_raw_tiles, a_pace=a_pace, b_pace=b_pace,
                  whole_ch=wc, read_rot=READ_ROT if read_rot is None else read_rot,
                  row_rot=ROW_ROT if row_rot is None else row_rot,
                  a_bulk=A_BULK if a_bulk is None else a_bulk,
                  b_split_cols=b_split_cols,
                  b_ovlp=b_ovlp, m2n2=m2n2, ta_rows=ta_rows, a_first=a_first, defer_bwait=defer_bwait,
                  bs_a_chunk=bs_a_chunk, b0_ovlp=b0_ovlp, out_batch=out_batch,
                  a_rot=a_rot, a_half_b0=a_half_b0, ta_b8=TA_B8 if ta_b8 is None else ta_b8,
                  a_band=a_band, a_mcast=a_mcast, ta_rb=ta_rb, ta_rinner=ta_rinner, og_rem=og_rem)
    STATS[out is None] += 1
    if res_a:
        RES_A_STATS[out is None] += 1
    return out


def _matmul(a, b, compute_kernel_config, transpose_a, transpose_b, budget, max_cores, depth, abl, split, b8, rot,
            out_dtype=ttnn.bfloat16, out_memory_config=None, tail_split=1, a_depth=A_DEPTH, ta_ag=0,
            res_a=False, tail_n_split=1, l1_rot=True, a_chunk_rows=4, out_depth=None,
            ag_raw=None, a_raw_tiles=None, a_pace=4, b_pace=0, whole_ch=False,
            read_rot=True, row_rot=False, a_bulk=False, b_split_cols=None,
            b_ovlp=False, m2n2=False, ta_rows=1, a_first=False, defer_bwait=False, bs_a_chunk=1,
            b0_ovlp=False, out_batch=False, a_rot=False, a_half_b0=False, ta_b8=False, a_band=0,
            a_mcast=False, ta_rb=None, ta_rinner=None, og_rem=False):
    if _ops().declines_under_tape("bmm_res", a, b):
        return None
    if compute_kernel_config is not None and not compute_kernel_config.fp32_dest_acc_en:
        return None
    fidelity = ttnn.MathFidelity.HiFi4 if compute_kernel_config is None else compute_kernel_config.math_fidelity
    if transpose_a and fidelity == ttnn.MathFidelity.HiFi2:
        tt = _tt()
        if tt.lever("bres_ta_hifi3") and tt.arch_name() == "wormhole_b0":
            fidelity = ttnn.MathFidelity.HiFi3
    mc_a, mc_b = a.memory_config(), b.memory_config()
    for t, mc in ((a, mc_a), (b, mc_b)):
        if (t.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or t.layout != ttnn.TILE_LAYOUT
                or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or len(t.shape) != 4):
            return None
    bt_a, bt_b = mc_a.buffer_type, mc_b.buffer_type
    sa, sb = [int(d) for d in a.padded_shape], [int(d) for d in b.padded_shape]
    if (transpose_a or transpose_b) and (sa != [int(d) for d in a.shape] or sb != [int(d) for d in b.shape]):
        return None
    M, K = (sa[3], sa[2]) if transpose_a else (sa[2], sa[3])
    K2, N = (sb[3], sb[2]) if transpose_b else (sb[2], sb[3])
    if sa[:2] != sb[:2] or K != K2:
        return None
    # A batch is more channels: [B, C, .., ..] pages are those of [1, B * C, .., ..], and no core reads past its own.
    C, mt, kt, nt = sa[0] * sa[1], M // 32, K // 32, N // 32
    ob = MG.tile_bytes(out_dtype)
    if b_split_cols is not None:
        nb0 = int(b_split_cols)
        nb1 = nt - nb0
        bd = depth or 2
        od = out_depth or 2
        use_m2n2 = bool(m2n2)
        eff_tr = int(ta_rows) if (ta_rows and int(ta_rows) > 1) else (2 if use_m2n2 else 1)
        if not (0 <= nb0 <= nt and bd >= 2 and (not use_m2n2 or (nb0 % 2 == 0 and a_depth >= 2))):
            return None
        need = (bd * kt * (nb0 + nb1) * MG.tile_bytes(b.dtype)
                + a_depth * kt * MG.tile_bytes(a.dtype)
                + (eff_tr * kt * MG.tile_bytes(ttnn.bfloat16) if transpose_a else 0)
                + od * nt * ob)
        if need > budget:
            return None
        use_a_bulk = bool(a_bulk) and a_depth >= mt and a_depth % mt == 0
        # Guard against classic reader/compute deadlock: a_first loads all MT rows of a before b0,
        # which stalls cb_reserve_back(cb_a) against compute's wait_b() unless a_bulk fits all MT rows.
        use_b0_ovlp = bool(b0_ovlp)
        use_a_half_b0 = bool(a_half_b0)
        if use_a_half_b0 and (not transpose_a or not use_a_bulk or use_b0_ovlp):
            return None
        use_a_first = bool(a_first) and not use_b0_ovlp and not use_a_half_b0
        if use_a_first and not use_a_bulk:
            return None
        use_out_batch = bool(out_batch) and use_m2n2 and od >= 4 and od % 2 == 0
        if bool(out_batch) and not use_out_batch:
            return None
        dev = a.device()
        am, bn = (-1 if transpose_a else -2), (-2 if transpose_b else -1)
        shape = [int(d) for d in a.shape][:-2] + [int(a.shape[am]), int(b.shape[bn])]
        out_mc = out_memory_config if out_memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, dev, out_mc)
        rot = bool(rot(out) if callable(rot) else rot)
        bp = int(b_pace or DRAM_B_PACE)
        ap = int(a_pace) if (a_pace and a_pace != 4) else 0
        bs_ac = int(bs_a_chunk) if (bs_a_chunk and int(bs_a_chunk) > 1 and a_depth >= int(bs_a_chunk)) else 1
        key = ("bs", dev.id(), tuple(sa), tuple(sb), a.dtype, b.dtype, bt_a, bt_b, out_mc.buffer_type,
               transpose_a, transpose_b, nb0, bd, od, a_depth, fidelity, max_cores, abl, rot, out_dtype,
               tail_split, bool(row_rot), use_a_bulk, bp, ap, bool(b_ovlp), use_m2n2, eff_tr, bs_ac,
               use_a_first, bool(defer_bwait), use_b0_ovlp, use_out_batch, bool(a_rot), use_a_half_b0)
        entry = _CACHE.get(key)
        if entry is None:
            kernels, cbs = _build_b_split(a, b, out, C, mt, kt, nt, transpose_a, transpose_b, nb0, bd,
                                          fidelity, max_cores, abl=abl, rot=rot, tail_split=tail_split,
                                          a_depth=a_depth, row_rot=row_rot, a_bulk=use_a_bulk, b_pace=bp,
                                          out_depth=od, a_pace=ap, b_ovlp=b_ovlp, m2n2=use_m2n2,
                                          ta_rows=eff_tr, a_chunk_rows=bs_ac, a_first=use_a_first,
                                          defer_bwait=defer_bwait, b0_ovlp=use_b0_ovlp,
                                          out_batch=use_out_batch, a_rot=a_rot, a_half_b0=use_a_half_b0)
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
            entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
        elif isinstance(entry, tuple):
            entry = _CACHE[key] = {"pd": entry[0], "pks": entry[1]}
        addrs = (a.buffer_address(), b.buffer_address(), out.buffer_address())
        mpd = MG.bound_mpd(entry, dev, addrs)
        if mpd is None:
            pks = entry["pks"]
            pks[0].common_runtime_args = [addrs[0], addrs[1]]
            pks[1].common_runtime_args = [addrs[2], addrs[1]]
            mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
        return ttnn.generic_op([a, b, out], mpd)
    if res_a:
        bd = depth or 2
        use_ta_b8 = bool(ta_b8 and transpose_a and a.dtype == ttnn.bfloat8_b)
        plan_ra = _plan_res_a(mt, kt, MG.tile_bytes(a.dtype), MG.tile_bytes(b.dtype), ob, transpose_a, budget,
                              b_depth=bd, out_depth=out_depth, ag_raw=ag_raw, a_raw_tiles=a_raw_tiles,
                              ta_b8=use_ta_b8, a_band=a_band)
        if plan_ra is None:
            return None
        od, ag_r, rt_r, _, eff_mb = plan_ra
        dev = a.device()
        am, bn = (-1 if transpose_a else -2), (-2 if transpose_b else -1)
        shape = [int(d) for d in a.shape][:-2] + [int(a.shape[am]), int(b.shape[bn])]
        out_mc = out_memory_config if out_memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
        out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, dev, out_mc)
        rot = bool(rot(out) if callable(rot) else rot)
        key = ("res_a", dev.id(), tuple(sa), tuple(sb), a.dtype, b.dtype, bt_a, bt_b, out_mc.buffer_type,
               transpose_a, transpose_b, bd, od, a_chunk_rows, ag_r, rt_r, fidelity, max_cores, abl, rot,
               out_dtype, tail_split, tail_n_split, bool(l1_rot), a_pace, b_pace, use_ta_b8, eff_mb)
        entry = _CACHE.get(key)
        if entry is None:
            kernels, cbs = _build_res_a(a, b, out, C, mt, kt, nt, transpose_a, transpose_b, fidelity, max_cores,
                                        abl=abl, rot=rot, tail_split=tail_split, tail_n_split=tail_n_split,
                                        l1_rot=l1_rot, b_depth=bd, out_depth=od, a_chunk_rows=a_chunk_rows,
                                        ag_raw=ag_r, a_raw_tiles=rt_r, a_pace=a_pace, b_pace=b_pace, ta_b8=use_ta_b8,
                                        a_band=eff_mb)
            pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
            entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
        elif isinstance(entry, tuple):
            entry = _CACHE[key] = {"pd": entry[0], "pks": entry[1]}
        addrs = (b.buffer_address(), out.buffer_address(), a.buffer_address())
        mpd = MG.bound_mpd(entry, dev, addrs)
        if mpd is None:
            pks = entry["pks"]
            pks[0].common_runtime_args = [addrs[0]]
            pks[1].common_runtime_args = [addrs[1], addrs[2]]
            mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
        return ttnn.generic_op([a, b, out], mpd)
    if whole_ch and not b8 and split in (None, False, 1) and tail_split == 1 and depth is None:
        if isinstance(whole_ch, tuple):
            k_cap, kw_cap = int(whole_ch[0]), int(whole_ch[1])
        elif isinstance(whole_ch, bool):
            k_cap, kw_cap = 4, None
        else:
            k_cap, kw_cap = int(whole_ch), None
        plan_wc = _plan_whole_ch(mt, kt, nt, MG.tile_bytes(a.dtype), MG.tile_bytes(b.dtype), ob,
                                 transpose_a, budget=budget, k_cap=k_cap, k_wr_cap=kw_cap)
        if plan_wc is not None:
            k_max, k_wr, _ = plan_wc
            dev = a.device()
            am, bn = (-1 if transpose_a else -2), (-2 if transpose_b else -1)
            shape = [int(d) for d in a.shape][:-2] + [int(a.shape[am]), int(b.shape[bn])]
            out_mc = out_memory_config if out_memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
            out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape), out_dtype, ttnn.TILE_LAYOUT, dev, out_mc)
            rot = bool(rot(out) if callable(rot) else rot)
            key = ("wc", dev.id(), tuple(sa), tuple(sb), a.dtype, b.dtype, bt_a, bt_b, out_mc.buffer_type,
                   transpose_a, transpose_b, k_max, k_wr, fidelity, max_cores, abl, rot, out_dtype)
            entry = _CACHE.get(key)
            if entry is None:
                kernels, cbs = _build_whole_ch(a, b, out, C, mt, kt, nt, transpose_a, transpose_b,
                                               k_max, k_wr, fidelity, max_cores, abl=abl, rot=rot)
                pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
                entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
            elif isinstance(entry, tuple):
                entry = _CACHE[key] = {"pd": entry[0], "pks": entry[1]}
            addrs = (a.buffer_address(), b.buffer_address(), out.buffer_address())
            mpd = MG.bound_mpd(entry, dev, addrs)
            if mpd is None:
                pks = entry["pks"]
                pks[0].common_runtime_args = [addrs[0], addrs[1]]
                pks[1].common_runtime_args = [addrs[2]]
                mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
            WHOLE_CH_STATS[0] += 1
            return ttnn.generic_op([a, b, out], mpd)
        WHOLE_CH_STATS[1] += 1
    ns, fit = _plan(kt, nt, MG.tile_bytes(a.dtype), MG.tile_bytes(b.dtype), budget, transpose_a, split,
                    out_bytes=ob, a_depth=a_depth, ta_ag=ta_ag, og_rem=og_rem)
    b8 = bool(b8) and b.dtype == ttnn.bfloat16 and ns != 1
    if b8:
        ns8, fit8 = _plan(kt, nt, MG.tile_bytes(a.dtype), MG.tile_bytes(ttnn.bfloat8_b), budget, transpose_a, split, True,
                          out_bytes=ob, a_depth=a_depth, ta_ag=ta_ag, og_rem=og_rem)
        b8 = bool(fit8) and (not fit or ns8 < ns)
        if b8:
            ns, fit = ns8, fit8
    if depth is not None and depth > fit and ns:
        nb = _nb(nt, ns)
        bb = MG.tile_bytes(ttnn.bfloat8_b if b8 else b.dtype)
        rest = _rest_bytes(kt, nb, ns, MG.tile_bytes(a.dtype), transpose_a, b8, out_bytes=ob, a_depth=a_depth, ta_ag=ta_ag,
                           og_rem=og_rem)
        if depth * kt * nb * bb + rest <= budget:
            fit = depth
    depth = min(depth or fit, fit)
    if not depth:
        return None
    # auto ta_ag=kt only wins for bfp8 split reads; on bf16 it expands a_raw to ~80 KB and regresses +8.4-9.2%.
    if transpose_a and a.dtype == ttnn.bfloat8_b and ns > 1 and ta_ag == 0:
        nb = _nb(nt, ns)
        bb = MG.tile_bytes(ttnn.bfloat8_b if b8 else b.dtype)
        rest_kt = _rest_bytes(kt, nb, ns, MG.tile_bytes(a.dtype), True, b8, out_bytes=ob, a_depth=a_depth, ta_ag=kt,
                              og_rem=og_rem)
        if depth * kt * nb * bb + rest_kt <= budget:
            ta_ag = kt
    eff_ta_rb = TA_RB if ta_rb is None else int(ta_rb)
    eff_ta_ri = bool(TA_RINNER) if ta_rinner is None else bool(ta_rinner)
    ta_rb_v, ta_rinner_v = (eff_ta_rb, eff_ta_ri) if transpose_a else (1, False)
    if (transpose_a and ta_rb_v == 1 and TA_RB_AUTO and not b8
            and a.dtype == ttnn.bfloat8_b and _tt().arch_name() == "wormhole_b0"):
        nb = _nb(nt, ns)
        bb = MG.tile_bytes(b.dtype)
        auto_rb, auto_ri, auto_ad = _auto_ta_rb(mt, kt, nb, ns, depth, MG.tile_bytes(a.dtype), bb, ob, budget, ta_ag,
                                                og_rem=og_rem)
        if auto_rb > 1:
            ta_rb_v, ta_rinner_v = auto_rb, auto_ri
            if auto_ad is not None:
                a_depth = auto_ad
    dev = a.device()
    am, bn = (-1 if transpose_a else -2), (-2 if transpose_b else -1)
    shape = [int(d) for d in a.shape][:-2] + [int(a.shape[am]), int(b.shape[bn])]
    out_mc = out_memory_config if out_memory_config is not None else ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(shape),
                                         out_dtype, ttnn.TILE_LAYOUT, dev, out_mc)
    rot = bool(rot(out) if callable(rot) else rot)
    nb_eff = _nb(nt, ns)
    use_og_rem = bool(og_rem) and ns > 1 and nb_eff >= 3 and nb_eff % 4 != 0
    ag_eff, _ = _groups(kt, nb_eff, ns, transpose_a, b8, ta_ag, og_rem=use_og_rem)
    use_a_bulk = bool(a_bulk) and ns == 1 and not b8 and a_depth >= mt and ag_eff == kt
    use_mc = bool(a_mcast) and ns > 1 and not b8 and not use_a_bulk and ta_rb_v == 1
    bp = int(b_pace or DRAM_B_PACE)
    key = (dev.id(), tuple(sa), tuple(sb), a.dtype, b.dtype, bt_a, bt_b, out_mc.buffer_type,
           transpose_a, transpose_b, ns, depth, fidelity, max_cores, abl, b8, rot, out_dtype,
           tail_split, a_depth, ta_ag, bool(read_rot), bool(row_rot), use_a_bulk, bp, ta_rb_v, ta_rinner_v, use_mc,
           use_og_rem)
    entry = _CACHE.get(key)
    if entry is None:
        kernels, cbs, sems = _build(a, b, out, C, mt, kt, nt, transpose_a, transpose_b, ns, depth, fidelity, max_cores, abl, b8,
                                    rot, tail_split=tail_split, a_depth=a_depth, ta_ag=ta_ag,
                                    read_rot=read_rot, row_rot=row_rot, a_bulk=use_a_bulk, b_pace=bp,
                                    ta_rb=ta_rb_v, ta_rinner=ta_rinner_v, a_mcast=use_mc, og_rem=use_og_rem)
        pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
        entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
    elif isinstance(entry, tuple):
        entry = _CACHE[key] = {"pd": entry[0], "pks": entry[1]}
    addrs = (a.buffer_address(), b.buffer_address(), out.buffer_address())
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pks = entry["pks"]
        pks[0].common_runtime_args = [addrs[0], addrs[1]]
        pks[1].common_runtime_args = [addrs[2]]
        mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
    return ttnn.generic_op([a, b, out], mpd)
