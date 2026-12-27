# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fused triangle-attention SDPA + gated out-projection + residual (`sdpa_tail`).

Replaces `triatt_sdpa.sdpa` + `triatt_qkv.gated_out_proj` with a single program on 96 cores
(6 disjoint 16-core rectangles on a >= 10x10 Blackhole grid):
- Each core owns one (batch_range, head h, q_chunk), keeping its persistent bias mask in L1 and
  forwarding K/V along q_chunks via reader_interleaved.cpp's KV_CHAIN_EVERY_BATCH.
- Compute runs sdpa_standard with GATE_EPILOGUE so NORM multiplies by sigmoid(g) in the same DST
  acquire, writing y_local = o * sigmoid(g) into cb_out (c_16).
- Writer (NOC_1) all-gathers y_local across the 16 head cores of its rectangle into cb_y_all
  (reusing c_24 = cb_qk_im at 512/1024, separate c_18 at 256).
- Each head core h holds Wo[:, n=h] (16 bf16 tiles = 32 KB) resident, contracts y_all @ Wo[:, h]
  in fp32 DST, adds z_in[nb, q_chunk, h] in fp32 DST with round-to-nearest-even, and writes z_new
  (either in-place to z or transposed into z^T, staged in L1 and written a few packets per row).

Eliminates O write + O read (4 passes/block) and start's dual z write (1 pass/block) = 5 full
z-passes and 2 launches per Pairformer block.
"""
from tt_bio.envflags import env_flag

from pathlib import Path
import struct

import ttnn

from . import mm_generic as MG
from . import sdpa_generic as SG

TILE = 32
_KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "triatt_sdpa_tail"
_READER_SRC = str(Path(__file__).resolve().parent / "kernels" / "triatt_sdpa" / "dataflow" / "reader_interleaved.cpp")
_READER_TAIL_SRC = str(_KERNEL_DIR / "dataflow" / "reader_tail.cpp")
_WRITER_SRC = str(_KERNEL_DIR / "dataflow" / "writer_tail.cpp")
_COMPUTE_SRC = str(_KERNEL_DIR / "compute" / "sdpa.cpp")

_CACHE: dict = {}
STATS = [0, 0]  # [served, declined]
DECLINE_WHY: dict = {}


def _decline(why: str):
    STATS[1] += 1
    DECLINE_WHY[why] = DECLINE_WHY.get(why, 0) + 1
    return None

# Bench-only ablation masks (TAIL_ABL: 1 skip Wo+resid, 2 skip AG, 4 skip g+gate, 8 skip z_in/out, 16 skip AG data,
# 32 skip resid add, 64 skip z^T pkts, 128 skip z^T L1 copy, 256 skip g read only)
TAIL_ABL = 0
# Optional bench overrides (0 = auto: z^T R=16 up to 512 and 8 above; k_buf=2 on plain / <=512, 1 on 1024 z^T)
ZT_R_OVERRIDE = 0
K_BUF_OVERRIDE = 0
Q_CHUNK_OVERRIDE = 0
# Q_LOOP_GROUPS: put q_pf=1, batch_pf=min(n_groups, B//8) so each group loops over all q_chunks.
Q_LOOP_GROUPS = False
# Q_LOOP_ORDER: 0 = qi outer (legacy), 1 = r outer / qi inner (K/V resident in L1 across all q_chunks)
Q_LOOP_ORDER = 0
# MASK_ALL: when Q_LOOP_ORDER==1, preload all q_num_chunks masks into cb_mask_in once if L1 fits
MASK_ALL = False
# Bit-exact Blackhole switches for sdpa_tail (0/False reverts to legacy sdpa_standard / unsplit writer)
ALIGN1_PLAIN = True
PACK_ODD_EDGE = True
PACK_H16_EXTRA = False  # opt-in: add 7th 8x2 group in rows 8..9 on 12x10 BH for H=16 (96->112 cores)
PACK_H14_EXTRA = False  # opt-in: add 8th 14-core bent group in x=7..11,y=7..9 on 12x10 BH for H=14 (98->112 cores, batch_pf 3->4)
QK_SEED_SRCB = 4
SUBEXP_SPLIT = 0
SUBEXP_XSGATE = True
QK_TILEWISE_MAX = False
import os
OUT_T_B8 = env_flag("TT_BIO_TRIATT_OUT_T_B8", False)  # Opt-in: allow out_t=True directly on bfloat8_b z_out (bit-exact R=16 half-tile transpose)
TAIL_STREAMING = 4  # 4=v4 (staged zero-reconfig + MATH/PACK split SUBEXP + overlapped GATE/RECIP), 0=sdpa_standard
SUBEXP_MATH_TILES = 6  # tiles of SUBEXP run on TRISC_MATH in v4 (remainder on TRISC_PACK)
ZT_NCRISC_TILES = 3  # q-tiles of z^T (capped at Sq_chunk_t // 2) offloaded from BRISC/NOC_1 to NCRISC/NOC_0
ZT_SPLIT_B8 = False  # opt-in: enable ZT_SPLIT (NCRISC+NOC_0 z^T share) when out_t_b8=True
ZIN_PREFETCH = True  # issue z_in and next g async reads before AG so noc_async_read_barrier overlaps AG
READ_PACE = 8  # NOC read pacing (tiles per noc_async_read_barrier; 0 = legacy 64 / unpaced)
WO_B8 = False  # opt-in: pack cb_out/cb_y_all as bfloat8_b (halves AG NOC_1 bytes and L1)
ZT_VAR_BLK = True  # paced 2-buf R<=8 z^T staging with b_align=1 and stateful NOC_0/NOC_1 packet writes
ZIN_EARLY = True  # issue z_in(nb) DRAM reads right after cb_z_out(nb-1) arrives, overlapping stage_zt_row (BH only)
KV_TRID = True  # forward K/V over KV-chain with TRID_KV=1 so flush never waits on TRID_ZOUT (BH only)
EXP_CONT = True  # continuous multi-tile SFPLOADMACRO EXP without inter-tile CFG/drain stalls (BH only)
FAST_RECIP = 0  # 0=stock 2-NR compat, 1=BH SFPARECIP+1-NR 2-row continuous, 2=SFPARECIP+2-NR
GATE_LUT2 = env_flag("TT_BIO_TRIATT_GATE_LUT2", False)  # opt-in: SFPLUTFP32 LUT2 sigmoid*o (256 cyc/tile vs 616 degree-6 poly)
# 1 is off by default although its float64 relative error on the op is strictly lower than the stock reciprocal
# on all 12 smoke shapes: on the 512-token ground-truth grade (44 paired folds, state/bzg/KLSDPA2.md) it costs
# DockQ -0.0062 CI [-0.0139, -0.0007] and TM -0.0069 CI [-0.0148, -0.0006], both excluding zero. A lower
# isolated-op error does not imply an equal or better fold. The rest of the schedule is bit-exact and the
# `triatt_lofi` fidelity lever passes the same grade on its own, so FAST_RECIP is the one thing held back.
# Largest S the lever serves. On Blackhole at 1024 the unfused SDPA with `triatt_pack_grid` + `triatt_stream` saves more
# of the fold than this kernel does (state/opendde-v2/WC/ZPASS.md), so BH stops at 512. On Wormhole at S=768
# L1 headroom shrinks k_buf/R and regresses +11-15 s/fold (pvd-wh-opendde ab-n768-st3/ab-f768-st3), so WH stops at 512 too.
MAX_S = 512
MAX_S_WH = 512


_TT = None
_CORE_GROUPS_CACHE: dict = {}


def _tt():
    global _TT
    if _TT is None:
        from . import tenstorrent as tt
        _TT = tt
    return _TT


# Opt-in Wormhole dataflow switches (bit-exact, no BH-only instructions; lever `triatt_tail_wh_noc` turns NOC switches on).
WH_ZT_SPLIT = env_flag("TT_BIO_TRIATT_WH_ZT_SPLIT", False)
WH_ZIN_PREFETCH = env_flag("TT_BIO_TRIATT_WH_ZIN_PREFETCH", False)
WH_ZIN_EARLY = env_flag("TT_BIO_TRIATT_WH_ZIN_EARLY", False)
WH_READ_PACE = int(os.environ.get("TT_BIO_TRIATT_WH_READ_PACE", "0"))
WH_QK_SEED_SRCB = int(os.environ.get("TT_BIO_TRIATT_WH_QK_SEED_SRCB", "0"))
WH_GATE_PACK_THREAD = env_flag("TT_BIO_TRIATT_WH_GATE_PACK_THREAD", False)
WH_KV_TRID = False
WH_TAIL_STREAMING = False  # opt-in WH B0 test of TAIL_STREAMING=4 (100% PACK-thread exp, zero-reconfig v4)
WH_H2 = False  # opt-in H=2 support (1x2 pairs, RING_STEPS=0)


def _h2_enabled() -> bool:
    return env_flag("TT_BIO_TRIATT_TAIL_H2", bool(WH_H2))


def max_s() -> int:
    return MAX_S_WH if _tt().is_wormhole() else MAX_S
# Overlap GATE_EPILOGUE sigmoid*mul on TRISC_PACK with FPU run_wo_resid (enabled automatically under bf16 DST)
GATE_PACK_THREAD_EN = True
_UNUSED_ONE_K_CBS = frozenset({4, 25, 27, 29, 31})


def core_groups(grid: tuple[int, int], H: int = 16) -> list[list[tuple[int, int]]]:
    """Disjoint 2x(H/2) (or (H/2)x2) rectangles ordered as h = ring_pos * 2 + pair_lane.

    In every rectangle, ring_pos -> (ring_pos - 1) % (H // 2) is a 1-hop -Y (or -X) step on
    NOC_1 with zero inter-cluster sharing along the ring axis.
    """
    ckey = (grid, H, bool(PACK_ODD_EDGE), bool(PACK_H16_EXTRA), bool(PACK_H14_EXTRA), _h2_enabled())
    cached = _CORE_GROUPS_CACHE.get(ckey)
    if cached is not None:
        return cached
    res = _build_core_groups(grid, H)
    _CORE_GROUPS_CACHE[ckey] = res
    return res


def _build_core_groups(grid: tuple[int, int], H: int = 16) -> list[list[tuple[int, int]]]:
    gx, gy = grid
    if H == 16:
        if gx >= 12 and gy >= 8:
            groups = [[(2 * g + lane, r) for r in range(8) for lane in range(2)] for g in range(6)]
            if PACK_H16_EXTRA and gy >= 10:
                groups.append([(r, 8 + lane) for r in range(8) for lane in range(2)])
            return groups
        if gx >= 10 and gy >= 10:
            groups = [[(2 * g + lane, r) for r in range(8) for lane in range(2)] for g in range(5)]
            groups.append([(r, 8 + lane) for r in range(8) for lane in range(2)])
            return groups
        if gx >= 8 and gy >= 8:
            return [[(2 * g + lane, r) for r in range(8) for lane in range(2)] for g in range(4)]
        return []
    if H == 12:
        if gx == 8 and gy == 9:
            # Six disjoint 4x3 rectangles covering all 72 cores of a WH Galaxy chip:
            # 6-node ring (r=0..5) x 2 adjacent x-lanes (lane=0,1), 1-2 hops per ring step.
            ring = [(0, 0), (0, 1), (0, 2), (2, 2), (2, 1), (2, 0)]
            return [
                [(x0 + dx + lane, y0 + dy) for dx, dy in ring for lane in range(2)]
                for y0 in (0, 3, 6) for x0 in (0, 4)
            ]
        if gx < 8 or gy < 8:
            return []
        groups = [[(2 * g + lane, r) for r in range(6) for lane in range(2)] for g in range(gx // 2)]
        for y0 in range(6, gy - 1, 2):
            for x0 in range(0, gx - 5, 6):
                groups.append([(x0 + r, y0 + lane) for r in range(6) for lane in range(2)])
        return groups
    if H == 8:
        if gx < 2 or gy < 4:
            return []
        groups = [
            [(2 * g + lane, 4 * ry + r) for r in range(4) for lane in range(2)]
            for ry in range(gy // 4) for g in range(gx // 2)
        ]
        for y0 in range(4 * (gy // 4), gy - 1, 2):
            for x0 in range(0, gx - 3, 4):
                groups.append([(x0 + r, y0 + lane) for r in range(4) for lane in range(2)])
        return groups
    if H == 2 and _h2_enabled():
        if gx < 2 or gy < 1:
            return []
        return [[(2 * g, y), (2 * g + 1, y)] for y in range(gy) for g in range(gx // 2)]
    if H == 4:
        if gx < 2 or gy < 2:
            return []
        groups = [
            [(2 * g + lane, 2 * ry + r) for r in range(2) for lane in range(2)]
            for ry in range(gy // 2) for g in range(gx // 2)
        ]
        # Pack leftover odd column / row as 1x4 / 4x1 groups (1-hop pair, 2-hop ring):
        # 11x10: 25->27 groups (batch_pf 12->13), 13x10: 30->32 (batch_pf 15->16, 512/16=32 exact), 8x9: 16->18 (72/72).
        if PACK_ODD_EDGE:
            if gx % 2 == 1 and gy >= 4:
                for ry in range(gy // 4):
                    groups.append([(gx - 1, 4 * ry + r * 2 + lane) for r in range(2) for lane in range(2)])
            if gy % 2 == 1 and gx >= 4:
                for rx in range(gx // 4):
                    groups.append([(4 * rx + r * 2 + lane, gy - 1) for r in range(2) for lane in range(2)])
        return groups
    if H in (10, 14):
        ring = H // 2
        if gx < 2 or gy < ring:
            return []
        groups = [
            [(2 * g + lane, ring * ry + r) for r in range(ring) for lane in range(2)]
            for ry in range(gy // ring) for g in range(gx // 2)
        ]
        for y0 in range(ring * (gy // ring), gy - 1, 2):
            for x0 in range(0, gx - ring + 1, ring):
                groups.append([(x0 + r, y0 + lane) for r in range(ring) for lane in range(2)])
        if H == 14 and PACK_H14_EXTRA and gx >= 12 and gy >= 10:
            # 8th disjoint 14-core group in leftover x=7..11, y=7..9 (max_pair=1, max_ring=4, sum_ring=22),
            # better hop count than standard 7x2 (max_ring=6, sum_ring=24); lifts batch_pf 3->4 on S=512.
            groups.append([
                (7, 7), (7, 8), (8, 7), (8, 8), (9, 7), (9, 8), (10, 7), (10, 8),
                (11, 7), (11, 8), (11, 9), (10, 9), (9, 9), (8, 9),
            ])
        return groups
    return []


def _split_mult(total: int, n: int, align: int = 8) -> list[tuple[int, int]]:
    """Split `total` (a multiple of `align`) into `n` balanced contiguous ranges, each a multiple of `align`."""
    assert total % align == 0 and n >= 1 and total >= n * align, (total, n, align)
    blocks = total // align
    base, rem = divmod(blocks, n)
    out, cur = [], 0
    for i in range(n):
        take = (base + (1 if i < rem else 0)) * align
        out.append((cur, cur + take))
        cur += take
    return out


def _split_mult8(total: int, n: int) -> list[tuple[int, int]]:
    return _split_mult(total, n, 8)


def plan_chunks(S: int, B: int, n_groups: int = 6, allow_q_loop: bool = True) -> tuple[int, int, int, int] | None:
    """Return (q_chunk, k_chunk, batch_pf, q_pf) for sequence S and batch B on n_groups core groups."""
    if S % (2 * TILE) != 0 or B % TILE != 0 or S > 1024 or S < 64 or B < 64 or n_groups < 1:
        return None
    k_chunk = S
    q_chunk = Q_CHUNK_OVERRIDE if Q_CHUNK_OVERRIDE else (192 if S > 512 else min(256, S))
    q_num_chunks = -(-S // q_chunk)
    if allow_q_loop and Q_LOOP_GROUPS and q_num_chunks > 1 and S % q_chunk == 0 and (q_chunk // TILE) >= 2:
        batch_pf = min(n_groups, B // 8)
        if batch_pf < 1:
            return None
        return q_chunk, k_chunk, batch_pf, 1
    q_pf = q_num_chunks
    if q_pf > n_groups:
        return None
    batch_pf = min(n_groups // q_pf, B // 8)
    if batch_pf < 1:
        return None
    return q_chunk, k_chunk, batch_pf, q_pf


def _max_rows(B: int, batch_pf: int, R: int) -> int:
    """Rows of the largest of `batch_pf` row ranges when B rows split in R-row blocks."""
    return -(-(B // R) // batch_pf) * R


def zt_r_choices(B: int, batch_pf: int, out_t: bool) -> tuple[int, ...]:
    """z^T rows per staged block (R), best first. Every core of a group runs its row range, so the call lasts as long
    as the largest range: Boltz-2 at 512 (H=4, 15 row ranges on 12x10) splits 512 rows 48, 48, 32 x 13 in 16-row
    blocks, 40 x 4 + 32 x 11 in 8-row and 36 x 8 + 32 x 7 in 4-row ones. A smaller R writes z^T in smaller packets,
    so it is taken only when it cuts that largest range by more than 1/16. Placement only: values do not change."""
    if not out_t:
        return (8,)
    fits = [r for r in (16, 8, 4) if B % r == 0 and B >= batch_pf * r]
    best = fits[:1]
    for r in fits[1:]:
        if 16 * _max_rows(B, batch_pf, r) < 15 * _max_rows(B, batch_pf, best[0]):
            best.insert(0, r)
        else:
            best.append(r)
    return tuple(best)


def _dram_tile(t, dtypes=(ttnn.bfloat16,), allow_l1: bool = False) -> bool:
    if t.dtype not in dtypes or t.layout != ttnn.TILE_LAYOUT:
        return False
    mc = t.memory_config()
    bufs = (ttnn.BufferType.DRAM, ttnn.BufferType.L1) if allow_l1 else (ttnn.BufferType.DRAM,)
    return (mc.buffer_type in bufs
            and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


def _acc(t) -> list[int]:
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _build(device, q, k, v, mask, g, wo, z_in, z_out, scale: float,
           rows: int | None, out_t: bool, ckc: tuple, grid: tuple[int, int], wh_noc: bool = False,
           wh_seed: bool = False, wh_gpt: bool = False):
    from .tenstorrent import is_wormhole
    B = int(q.shape[0])
    H = int(q.shape[1])
    S = int(rows) if rows is not None else int(q.shape[2])
    DH = int(q.shape[3])
    valid_h = (2, 4, 8, 10, 12, 14, 16) if _h2_enabled() else (4, 8, 10, 12, 14, 16)
    assert H in valid_h and DH == 32, (H, DH)
    groups = core_groups(grid, H)
    wh = is_wormhole()
    wh_stream = wh and (bool(WH_TAIL_STREAMING) or env_flag("TT_BIO_TRIATT_TAIL_WH_STREAM", False))
    can_q_loop = (
        TAIL_STREAMING == 4
        and (not wh or wh_stream)
        and QK_SEED_SRCB > 0
        and mask.dtype == q.dtype
        and not (TAIL_ABL & 4)
        and GATE_PACK_THREAD_EN
    )
    cfg = plan_chunks(S, B, len(groups), allow_q_loop=can_q_loop)
    assert cfg is not None, (S, B, len(groups))
    q_chunk, k_chunk, batch_pf, q_pf = cfg
    assert len(groups) >= batch_pf * q_pf

    gx, gy = grid
    num_cores = gx * gy
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})

    want_streaming = (
        TAIL_STREAMING > 0
        and (not wh or wh_stream)
        and QK_SEED_SRCB > 0
        and mask.dtype == q.dtype
        and not (TAIL_ABL & 4)
        and (q_chunk // TILE) >= 2
    )
    p = SG.plan(q, k, v, mask, q, q_chunk, k_chunk, grid, ckc, scale,
                split=(batch_pf, H, q_pf), kv_buffer_factor=1, rows=rows, streaming=want_streaming)
    assert p["k_num_chunks"] == 1 and p["DHt"] == 1 and p["vDHt"] == 1
    assert p["bcast_batch"] and not p["bcast_heads"]

    St = S // TILE
    Bt = B // TILE
    Sq_chunk_t = p["Sq_chunk_t"]
    Sk_chunk_t = p["Sk_chunk_t"]
    qk_chunk_tiles = Sq_chunk_t * Sk_chunk_t
    g_stride_t = int(g.padded_shape[2]) // TILE
    gate_g = SG.valid_granularity(Sq_chunk_t, max(p["dst_size"] // 2, 1))
    if Q_LOOP_GROUPS and Sq_chunk_t >= 2 and Sq_chunk_t % 2 == 0 and (Sq_chunk_t // 2) < gate_g:
        gate_g = Sq_chunk_t // 2
    use_v4 = (
        want_streaming
        and TAIL_STREAMING == 4
        and not p["fp32_dest_acc"]
        and GATE_PACK_THREAD_EN
        and p["qk_sb_h"] == 1
        and (Sk_chunk_t % p["qk_sb_w"] == 0)
        and p["qk_sb_w"] >= 4
        and (p["qk_sb_w"] % 2 == 0)
        and Sq_chunk_t == 2 * gate_g
        and Sq_chunk_t <= p["dst_size"]
    )
    use_streaming = use_v4
    out_t_b8 = bool(out_t) and (z_out.dtype == ttnn.bfloat8_b)
    if out_t_b8 and (B % 16 != 0 or (bool(Q_LOOP_GROUPS) and int(Q_LOOP_ORDER) == 1)):
        return None
    use_zt_split = bool(out_t) and (ZT_NCRISC_TILES > 0) and (not wh or wh_noc or WH_ZT_SPLIT) and (not out_t_b8 or bool(ZT_SPLIT_B8))
    zt_var_blk = bool(ZT_VAR_BLK) and bool(out_t) and (not out_t_b8 or bool(ZT_SPLIT_B8))
    zin_early = bool(ZIN_EARLY) and (not wh or wh_noc or WH_ZIN_EARLY)
    kv_trid = bool(KV_TRID) and (not wh or WH_KV_TRID)
    read_pace = (int(WH_READ_PACE) if WH_READ_PACE else (int(READ_PACE) if wh_noc else 0)) if wh else int(READ_PACE)
    zin_prefetch = bool(ZIN_PREFETCH) and (not wh or wh_noc or WH_ZIN_PREFETCH)
    q_loop_groups = bool(Q_LOOP_GROUPS) and use_v4 and (q_pf == 1) and (p["q_num_chunks"] > 1) and (S % q_chunk == 0)
    if (q_pf == 1) and (p["q_num_chunks"] > 1) and not q_loop_groups:
        return None
    q_loop_mode = (2 if int(Q_LOOP_ORDER) == 1 else 1) if q_loop_groups else 0
    mask_all = bool(MASK_ALL) and (q_loop_mode == 2)
    use_reader_tail = use_zt_split or (read_pace > 0) or kv_trid or q_loop_groups
    zt_m_lim = St if q_loop_mode == 2 else Sq_chunk_t
    zt_split_m = zt_m_lim - min(int(ZT_NCRISC_TILES), zt_m_lim // 2) if use_zt_split else zt_m_lim
    keep_cbs = {29} if use_v4 else set()  # cb_sum_A for ping-pong deferred GATE(nb-1)
    unused_cbs = _UNUSED_ONE_K_CBS - keep_cbs

    # Circular buffers: base SDPA CBs (one_k_trim + unused A/sink CBs omitted, double-buffered cb_out) + sdpa_tail CBs.
    tile_b = SG.tile_bytes(ttnn.bfloat16)
    y_dtype = ttnn.bfloat8_b if WO_B8 else ttnn.bfloat16
    y_tile_b = SG.tile_bytes(y_dtype)
    persistent = p["k_num_chunks"] * qk_chunk_tiles

    def cb_spec_for(R: int, k_buf: int, v_buf: int, n_stages: int = 2) -> list[tuple]:
        extra_cbs = [
            (11, H, SG.tile_bytes(wo.dtype), wo.dtype),                        # cb_wo: Wo[:, h]
            (12, (2 if use_v4 else 1) * Sq_chunk_t, SG.tile_bytes(g.dtype), g.dtype),  # cb_gate_in
            (13, Sq_chunk_t, SG.tile_bytes(z_in.dtype), z_in.dtype),           # cb_z_in (1-slot, read after cb_z_out)
            (17, Sq_chunk_t, SG.tile_bytes(z_out.dtype), z_out.dtype),         # cb_z_out (1-slot, popped before next wo)
            (18, H * Sq_chunk_t, y_tile_b, y_dtype),                           # cb_y_all (dedicated, enables overlap)
        ]
        if out_t:
            t_m_tiles = St if q_loop_mode == 2 else Sq_chunk_t
            if out_t_b8:
                # Per q-row: 32 B exponents (aligned to rf) + 2 faces * R rows * 16 B mantissas
                q_stride_b = 32 + 32 * R
                st_tiles = (32 * t_m_tiles * q_stride_b + 1087) // 1088
                extra_cbs.append((19, n_stages * st_tiles, SG.tile_bytes(z_out.dtype), z_out.dtype))
            else:
                extra_cbs.append((19, 2 * R * t_m_tiles, tile_b, ttnn.bfloat16))  # cb_t_scratch (z^T staging x 2)
        if not p["fp32_dest_acc"]:
            extra_cbs.append((20, 1, tile_b, ttnn.bfloat16))                   # cb_zero (for add_tiles acc_to_dest z_in)
        mask_tiles = (p["q_num_chunks"] * qk_chunk_tiles) if mask_all else persistent
        spec = SG.cb_table(p, q_dtype=q.dtype, k_dtype=k.dtype, v_dtype=v.dtype,
                           mask_dtype=mask.dtype, out_dtype=y_dtype,
                           mask_cb_tiles=mask_tiles, extra_cbs=extra_cbs, one_k_trim=True)
        # Omit unused one-k CBs, apply k_buf / v_buf (and 2x q_buf when k_buf == 2), and size cb_out (c_16).
        return [(idx,
                 k_buf * Sq_chunk_t * p["DHt"] if idx == 0 else
                 k_buf * Sk_chunk_t if idx == 1 else
                 v_buf * Sk_chunk_t if idx == 2 else
                 (1 if use_v4 else 2) * Sq_chunk_t if idx == 16 else
                 p["statistics_tiles"] if (idx == 29 and use_v4) else
                 1 if idx == 31 else n,
                 page, df)
                for idx, n, page, df in spec if idx not in unused_cbs]

    # Pick the largest (k_buf, R) that fits the active board's L1 budget (BH 1,461,760 B; WH 1,395,424 B),
    # capped by live free L1 when any operand is already resident in L1.
    budget = SG.cb_budget(wormhole=is_wormhole())
    if any(t.memory_config().buffer_type == ttnn.BufferType.L1 for t in (q, k, v, g, mask)):
        lcf = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
        budget = min(budget, min(lcf) if isinstance(lcf, (list, tuple)) else lcf)
    if out_t_b8 and not zt_var_blk:
        r_choices = (16,)
    elif ZT_R_OVERRIDE in (1, 2, 4, 8, 16):
        r_choices = (ZT_R_OVERRIDE,)
    elif zt_var_blk:
        r_choices = (4, 2, 1) if q_loop_mode == 2 else ((16, 8, 4, 2) if out_t_b8 else (8, 4, 2))
    else:
        r_choices = zt_r_choices(B, batch_pf, out_t)
    kb_choices = ((K_BUF_OVERRIDE,) if K_BUF_OVERRIDE in (1, 2)
                  else (1,) if S > 512 and out_t else (2, 1))
    cb_spec = None
    R = 8
    chosen_kb = 1
    zt_stage1 = False
    stage_choices = (2, 1) if (out_t_b8 and not use_zt_split and not zt_var_blk) else (2,)
    for n_st in stage_choices:
        for kb in kb_choices:
            for r_try in r_choices:
                cand = cb_spec_for(r_try, kb, kb, n_stages=n_st)
                if sum(n * page for _, n, page, _ in cand) <= budget:
                    cb_spec, R, chosen_kb, zt_stage1 = cand, r_try, kb, (n_st == 1)
                    break
            if cb_spec is not None:
                break
        if cb_spec is not None:
            break
    if cb_spec is None:
        return None
    if use_zt_split and chosen_kb < 2:
        # ZT_SPLIT's 2-row lag requires double-buffered Q/K/V (k_buf == 2) to avoid reader/writer deadlock.
        use_zt_split = False
        use_reader_tail = (read_pace > 0) or kv_trid or q_loop_groups
        zt_split_m = Sq_chunk_t
    cbs = [ttnn.CBDescriptor(
        total_size=n * page, core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=df, page_size=page)])
        for idx, n, page, df in cb_spec]

    INVALID, VALID = 0, 1
    semaphores = [
        ttnn.SemaphoreDescriptor(id=0, core_ranges=core_grid, initial_value=INVALID),  # KV_CHAIN sender
        ttnn.SemaphoreDescriptor(id=1, core_ranges=core_grid, initial_value=INVALID),  # KV_CHAIN receiver
        ttnn.SemaphoreDescriptor(id=2, core_ranges=core_grid, initial_value=VALID),    # KV_CHAIN valid
        ttnn.SemaphoreDescriptor(id=3, core_ranges=core_grid, initial_value=0),        # tail ready_sem
        ttnn.SemaphoreDescriptor(id=4, core_ranges=core_grid, initial_value=0),        # tail pair_done_sem
        ttnn.SemaphoreDescriptor(id=5, core_ranges=core_grid, initial_value=0),        # tail ring_done_sem
    ]
    if use_zt_split:
        semaphores.extend([
            ttnn.SemaphoreDescriptor(id=6, core_ranges=core_grid, initial_value=0),    # z^T split go (BRISC->NCRISC)
            ttnn.SemaphoreDescriptor(id=7, core_ranges=core_grid, initial_value=0),    # z^T split done (NCRISC->BRISC)
        ])

    # Build core assignment map: logical (x, y) -> work tuple.
    b_align = 1 if (zt_var_blk or (not out_t and ALIGN1_PLAIN)) else (16 if out_t_b8 else (R if out_t else 8))
    b_ranges = _split_mult(B, batch_pf, b_align)
    core_work: dict[tuple[int, int], tuple] = {}
    core_of: dict[tuple[int, int, int], tuple[int, int]] = {}
    group_phys: list[list[tuple[int, int]]] = []
    for g_idx in range(batch_pf * q_pf):
        coords = groups[g_idx]
        p_coords = [device.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for (x, y) in coords]
        group_phys.append([(pc.x, pc.y) for pc in p_coords])

    for b_idx in range(batch_pf):
        lb, lbe = b_ranges[b_idx]
        for q_idx in range(q_pf):
            g_idx = b_idx * q_pf + q_idx
            coords = groups[g_idx]
            valid_q = min(Sq_chunk_t, St - q_idx * Sq_chunk_t)
            assert valid_q > 0 and valid_q % 2 == 0, (St, q_idx, Sq_chunk_t, valid_q)
            for h in range(H):
                xy = coords[h]
                core_of[(b_idx, q_idx, h)] = xy
                core_work[xy] = (b_idx, q_idx, h, lb, lbe, valid_q, g_idx)

    # Compile-time args
    reader_ct = [
        p["B"], p["NQH"], p["NKH"], p["NVH"], p["Sqt"], p["Skt"], p["valid_Sqt"], p["valid_Skt"],
        p["DHt"], p["vDHt"], p["Sq_chunk_t"], p["q_num_chunks"], p["Sk_chunk_t"],
        p["k_num_chunks"], num_cores,
        0,                                   # is_causal
        1,                                   # use_provided_mask
        int(p["bcast_batch"]), int(p["bcast_heads"]), int(p["use_padded_mask"]),
        0, 0, 0, 0, 0, 0,                    # chunked, block_size_t, page_table, sink, mla, overlap
        p["qk_sb_h"],
        0, 1, 2,                             # sender / receiver / valid semaphore ids
        0,                                   # mcast_enabled (KV_CHAIN uses unicast)
    ] + _acc(q) + _acc(k) + _acc(v) + _acc(mask) + ([] if use_zt_split else SG.NULL_ACCESSOR * 3)
    if use_zt_split:
        reader_ct += [Bt, R, 6, 7, zt_split_m] + _acc(z_out)
    writer_ct = [
        B, H, St, Bt, Sq_chunk_t, Sk_chunk_t, g_stride_t, 3, 4, 5,
        SG._packed_identity_scalar(), int(out_t), R,
    ] + _acc(wo) + _acc(g) + _acc(z_in) + _acc(z_out)
    if use_zt_split:
        writer_ct += [6, 7, zt_split_m]

    compute_ct = [
        p["B"], p["NQH"], p["NKH"], p["Skt"], p["DHt"], p["vDHt"], p["Sq_chunk_t"],
        p["q_num_chunks"], p["Sk_chunk_t"], p["k_num_chunks"],
        p["qk_in0_block_w"], p["qk_sb_w"], p["qk_sb_h"], p["qk_in0_ns"], p["qk_in1_ns"],
        p["qk_num_blocks"],
        p["out_in0_block_w"], p["out_sb_w"], p["out_sb_h"], p["out_in0_ns"], p["out_in1_ns"],
        p["out_num_blocks"],
        num_cores,
        0,                                   # is_causal
        1,                                   # use_provided_mask
        int(p["use_padded_mask"]),
        0,                                   # is_chunked
        SG._f32_bits(p["scale"]),
        0,                                   # sliding_window_size
        0,                                   # use_attention_sink
        int(use_streaming),                  # use_streaming_compute
        p["valid_Skt"],
        int(all(t.dtype == ttnn.bfloat16 for t in (q, k, v, mask, g, wo, z_in, z_out))),
    ]

    ds = p["dst_size"]
    common_defs = {
        "STATS_GRANULARITY": str(SG.valid_granularity(Sq_chunk_t, ds)),
        "SUB_EXP_GRANULARITY": str(SG.valid_granularity(Sk_chunk_t, ds)),
        "MUL_BCAST_GRANULARITY": str(SG.valid_granularity(qk_chunk_tiles, ds)),
        "DHT_GRANULARITY": str(SG.dht_granularity(p["DHt"], p["vDHt"], ds)),
        "REDUCE_GRANULARITY": str(SG.valid_granularity(Sq_chunk_t, ds // 2)),
        "ADD_BLOCK_GRANULARITY": str(SG.valid_granularity(Sq_chunk_t, ds)),
        "EXP_APPROX_MODE": "0",
        "PERSISTENT_MASK": "1",
        "QK_MASK_PRELOAD": "1",
    }
    reader_defs = dict(common_defs)
    reader_defs["TRIATT_FAST_READ"] = "1"
    if rows is not None:
        reader_defs["QKV_PITCH_T"] = "1"
    chained = q_pf > 1
    if chained:
        reader_defs["KV_CHAIN_EVERY_BATCH"] = "1"
    if use_zt_split:
        reader_defs["ZT_SPLIT"] = "1"
        if out_t_b8:
            reader_defs["ZT_OUT_B8"] = "1"
        if zt_var_blk:
            reader_defs["ZT_VAR_BLK"] = "1"
        if TAIL_ABL:
            reader_defs["TAIL_ABL"] = str(TAIL_ABL)
    if kv_trid:
        reader_defs["KV_TRID"] = "1"
    if read_pace > 0:
        reader_defs["READ_PACE"] = str(read_pace)
    if q_loop_mode:
        reader_defs["Q_LOOP_GROUPS"] = str(q_loop_mode)
    if mask_all:
        reader_defs["MASK_ALL"] = "1"

    compute_defs = dict(common_defs)
    if q_loop_mode:
        compute_defs["Q_LOOP_GROUPS"] = str(q_loop_mode)
    if mask_all:
        compute_defs["MASK_ALL"] = "1"
    if not p["fp32_dest_acc"]:
        compute_defs["BF16_DST_WO"] = "1"
    if not (TAIL_ABL & 4):
        compute_defs["GATE_EPILOGUE"] = "1"
        compute_defs["GATE_POLY"] = "2"
        if GATE_LUT2:
            compute_defs["GATE_LUT2"] = "1"
        compute_defs["GATE_GRANULARITY"] = str(gate_g)
        if not p["fp32_dest_acc"] and GATE_PACK_THREAD_EN and (not is_wormhole() or wh_gpt or WH_GATE_PACK_THREAD):
            compute_defs["GATE_PACK_THREAD"] = "1"
    if TAIL_ABL:
        compute_defs["TAIL_ABL"] = str(TAIL_ABL)
    if WO_B8:
        compute_defs["WO_B8"] = "1"
    if QK_SEED_SRCB and mask.dtype == q.dtype and (not is_wormhole() or wh_seed or WH_QK_SEED_SRCB or use_v4):
        wh_sv = int(WH_QK_SEED_SRCB) if isinstance(WH_QK_SEED_SRCB, int) and not isinstance(WH_QK_SEED_SRCB, bool) else 1
        sv = (wh_sv if wh_sv in (1, 3) else 1) if is_wormhole() else int(QK_SEED_SRCB)
        compute_defs["QK_SEED_SRCB"] = str(sv)
    if use_v4:
        compute_defs["TRIATT_STREAMING"] = "12"
        compute_defs["TAIL_STREAMING"] = "4"
        compute_defs["SUBEXP_MATH_TILES"] = "0" if wh else str(int(SUBEXP_MATH_TILES))
        compute_defs["TAIL_MATH_APPROX"] = "1" if p["math_approx"] else "0"
        if EXP_CONT and not wh:
            compute_defs["EXP_CONT"] = "1"
        if FAST_RECIP and not wh:
            compute_defs["FAST_RECIP"] = str(int(FAST_RECIP))
    if SUBEXP_SPLIT:
        compute_defs["SUBEXP_SPLIT"] = str(int(SUBEXP_SPLIT))
        if SUBEXP_XSGATE:
            compute_defs["ABLATE_XSGATE"] = "1"
    if QK_TILEWISE_MAX:
        compute_defs["QK_TILEWISE_MAX"] = "1"

    writer_defs = {}
    if not p["fp32_dest_acc"]:
        writer_defs["GEN_ZERO_TILE"] = "1"
    if TAIL_ABL:
        writer_defs["TAIL_ABL"] = str(TAIL_ABL)
    if use_zt_split:
        writer_defs["ZT_SPLIT"] = "1"
    if zt_var_blk:
        writer_defs["ZT_VAR_BLK"] = "1"
    if zin_early:
        writer_defs["ZIN_EARLY"] = "1"
    if zin_prefetch:
        writer_defs["ZIN_PREFETCH"] = "1"
    if use_v4:
        writer_defs["DEFERRED_GATE"] = "1"
    if read_pace > 0:
        writer_defs["READ_PACE"] = str(read_pace)
    if q_loop_mode:
        writer_defs["Q_LOOP_GROUPS"] = str(q_loop_mode)
    if out_t_b8:
        writer_defs["ZT_OUT_B8"] = "1"
    if zt_stage1:
        writer_defs["ZT_STAGE_1"] = "1"

    q_a, k_a, v_a, m_a = q.buffer_address(), k.buffer_address(), v.buffer_address(), mask.buffer_address()
    wo_a, g_a, zin_a, zout_a = wo.buffer_address(), g.buffer_address(), z_in.buffer_address(), z_out.buffer_address()

    rr, wr, cr = [], [], []
    for i in range(num_cores):
        xy = (i % gx, i // gx)
        core = ttnn.CoreCoord(xy[0], xy[1])
        w = core_work.get(xy)
        if w is None:
            r_row = [q_a, k_a, v_a, m_a, zout_a if use_zt_split else 0, 0, 0, i, B, B, H, H, 0, 0, 1, 0, 0] + [0] * 14
            rr.append((core, r_row))
            w_row = [wo_a, g_a, zin_a, zout_a, B, B, 0, 0, 0, 0, 0, 0, 0, 0, 0]
            wr.append((core, w_row))
            cr.append((core, [i, B, B, H, H, 0, 0, 1, 0, 0, 0]))
            continue
        b_idx, q_idx, h, lb, lbe, valid_q, g_idx = w
        if chained:
            prv_xy = core_of[(b_idx, q_idx - 1, h)] if q_idx > 0 else None
            nxt_xy = core_of[(b_idx, q_idx + 1, h)] if q_idx + 1 < q_pf else None
            prv = device.worker_core_from_logical_core(ttnn.CoreCoord(*prv_xy)) if prv_xy else None
            nxt = device.worker_core_from_logical_core(ttnn.CoreCoord(*nxt_xy)) if nxt_xy else None
            c_args = [1, int(q_idx == 0), int(q_idx == q_pf - 1), lb, h, q_idx, 1,
                      prv.x if prv else 0, prv.y if prv else 0,
                      nxt.x if nxt else 0, nxt.y if nxt else 0,
                      int(q_idx + 1 < q_pf), 0, 0]
        else:
            c_args = [0] * 14

        r_row = [q_a, k_a, v_a, m_a, zout_a if use_zt_split else 0, valid_q if use_zt_split else 0,
                 0, i, lb, lbe, h, h + 1, q_idx, q_idx + 1, 1, 0, 0] + c_args
        rr.append((core, r_row))

        p_coords = group_phys[g_idx]
        ring_size = H // 2
        r_pos, lane = h >> 1, h & 1
        pair_x, pair_y = p_coords[h ^ 1]
        prev_x, prev_y = p_coords[((r_pos + 1) % ring_size) * 2 + lane]
        next_x, next_y = p_coords[((r_pos + ring_size - 1) % ring_size) * 2 + lane]
        w_row = [wo_a, g_a, zin_a, zout_a, lb, lbe, h, q_idx, valid_q,
                 pair_x, pair_y, prev_x, prev_y, next_x, next_y]
        wr.append((core, w_row))
        cr.append((core, [i, lb, lbe, h, h + 1, q_idx, q_idx + 1, 1, 0, 0, valid_q]))

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER_TAIL_SRC if use_reader_tail else _READER_SRC,
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid, compile_time_args=reader_ct, defines=sorted(reader_defs.items()),
            runtime_args=rr, config=ttnn.ReaderConfigDescriptor()),
        ttnn.KernelDescriptor(
            kernel_source=_WRITER_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid, compile_time_args=writer_ct, defines=sorted(writer_defs.items()),
            runtime_args=wr, config=ttnn.WriterConfigDescriptor()),
        ttnn.KernelDescriptor(
            kernel_source=_COMPUTE_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid, compile_time_args=compute_ct, defines=sorted(compute_defs.items()),
            runtime_args=cr, config=ttnn.ComputeConfigDescriptor(
                math_fidelity=p["math_fidelity"], math_approx_mode=p["math_approx"],
                fp32_dest_acc_en=p["fp32_dest_acc"], dst_full_sync_en=p["dst_full_sync"])),
    ]
    pd = ttnn.ProgramDescriptor(kernels=kernels, semaphores=semaphores, cbs=cbs)
    addrs = (q_a, k_a, v_a, m_a, wo_a, g_a, zin_a, zout_a)
    return {"pd": pd, "kernels": kernels, "cbs": cbs, "semaphores": semaphores,
            "rt": (rr, wr), "addrs": addrs, "plan": p, "zt_split": use_zt_split}


def sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale: float,
              rows: int | None = None, out_t: bool = False, ckc: tuple | None = None,
              ending: bool | None = None):
    """Run fused SDPA + gated out-projection + residual, returning z_out (or None if declined)."""
    tt = _tt()
    grid = tuple(tt.COMPUTE_GRID_MAIN)
    if (any(not _dram_tile(t, (ttnn.bfloat16, ttnn.bfloat8_b), allow_l1=True) for t in (q, k, v, g, mask))
            or not _dram_tile(wo, (ttnn.bfloat16, ttnn.bfloat8_b))
            or not _dram_tile(z_in, (ttnn.bfloat16, ttnn.bfloat8_b))
            or not _dram_tile(z_out, (ttnn.bfloat16, ttnn.bfloat8_b) if (not out_t or OUT_T_B8) else (ttnn.bfloat16,))):
        return _decline(f"dt_mem:ot={int(out_t)}:q={q.dtype}:wo={wo.dtype}:zi={z_in.dtype}:zo={z_out.dtype}")
    if out_t and z_in.buffer_address() == z_out.buffer_address():
        return _decline("alias_out_t")
    B, H, S_raw, DH = (int(d) for d in q.shape)
    S = int(rows) if rows is not None else S_raw
    groups = core_groups(grid, H)
    valid_h = (2, 4, 8, 10, 12, 14, 16) if _h2_enabled() else (4, 8, 10, 12, 14, 16)
    if H not in valid_h or DH != 32 or S > max_s() or not groups or plan_chunks(S, B, len(groups)) is None:
        return _decline(f"shape:B={B}:H={H}:S={S}:DH={DH}:ng={len(groups)}")
    if int(wo.shape[-2]) != H * TILE or int(wo.shape[-1]) != H * TILE:
        return _decline(f"wo_shape:{tuple(wo.shape)}:H={H}")

    # Default ckc: HiFi2 (or LoFi when `triatt_lofi`, or `triatt_lofi_sn` on a starting-node call, is
    # active on Blackhole), math_approx=True, fp32_dest_acc=False. `ending` is the caller's variant,
    # which only the node-scoped lever reads.
    if ckc is None:
        ckc = (ttnn.MathFidelity.LoFi if tt.triatt_lofi_on(ending) else ttnn.MathFidelity.HiFi2,
               True, False, False)
    buf_key = tuple(t.memory_config().buffer_type for t in (q, k, v, g, mask))
    wh_noc = bool(tt.lever("triatt_tail_wh_noc"))
    wh_seed = bool(tt.lever("triatt_tail_wh_seed"))
    wh_gpt = bool(tt.lever("triatt_tail_wh_gpt"))
    key = (B, H, S_raw, S, q.dtype, k.dtype, v.dtype, g.dtype, mask.dtype, wo.dtype, z_in.dtype, z_out.dtype, buf_key,
           int(g.padded_shape[2]), int(mask.padded_shape[2]), int(mask.padded_shape[3]),
           bool(out_t), grid, ckc, TAIL_ABL, ZT_R_OVERRIDE, K_BUF_OVERRIDE,
           Q_CHUNK_OVERRIDE, bool(Q_LOOP_GROUPS), int(Q_LOOP_ORDER), bool(MASK_ALL), bool(GATE_PACK_THREAD_EN), bool(ALIGN1_PLAIN), int(QK_SEED_SRCB),
           int(SUBEXP_SPLIT), bool(SUBEXP_XSGATE), bool(QK_TILEWISE_MAX),
           int(TAIL_STREAMING), int(SUBEXP_MATH_TILES),
           int(ZT_NCRISC_TILES), bool(ZT_SPLIT_B8), bool(ZIN_PREFETCH), int(READ_PACE),
           bool(ZT_VAR_BLK), bool(ZIN_EARLY), bool(KV_TRID),
           bool(EXP_CONT), int(FAST_RECIP), bool(GATE_LUT2), bool(PACK_ODD_EDGE), bool(PACK_H14_EXTRA), bool(WO_B8),
           wh_noc, wh_seed, wh_gpt,
           bool(WH_ZT_SPLIT), bool(WH_ZIN_PREFETCH), bool(WH_ZIN_EARLY), int(WH_READ_PACE),
           int(WH_QK_SEED_SRCB), bool(WH_GATE_PACK_THREAD), bool(WH_KV_TRID),
           bool(WH_TAIL_STREAMING) or env_flag("TT_BIO_TRIATT_TAIL_WH_STREAM", False),
           _h2_enabled(),
           struct.pack("f", float(scale)))
    if key not in _CACHE:
        _CACHE[key] = _build(q.device(), q, k, v, mask, g, wo, z_in, z_out, scale, rows, out_t, ckc, grid,
                             wh_noc=wh_noc, wh_seed=wh_seed, wh_gpt=wh_gpt)
    e = _CACHE[key]
    if e is None:
        return _decline(f"build_none:B={B}:H={H}:S={S}:ot={int(out_t)}:zo={z_out.dtype}")
    dev = q.device()
    addrs = (q.buffer_address(), k.buffer_address(), v.buffer_address(), mask.buffer_address(),
             wo.buffer_address(), g.buffer_address(), z_in.buffer_address(), z_out.buffer_address())
    mpd = MG.bound_mpd(e, dev, addrs)
    if mpd is None:
        if addrs != e["addrs"]:
            rr, wr = e["rt"]
            q_a, k_a, v_a, m_a, wo_a, g_a, zin_a, zout_a = addrs
            zt_split = e.get("zt_split", False)
            for _c, a in rr:
                a[0], a[1], a[2], a[3] = q_a, k_a, v_a, m_a
                if zt_split:
                    a[4] = zout_a
            for _c, a in wr:
                a[0], a[1], a[2], a[3] = wo_a, g_a, zin_a, zout_a
            e["kernels"][0].runtime_args = rr
            e["kernels"][1].runtime_args = wr
            e["pd"] = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["semaphores"],
                                             cbs=e["cbs"])
            e["addrs"] = addrs
        mpd = MG.remember_bound_mpd(e, dev, addrs, e["pd"])

    ttnn.generic_op([q, k, v, mask, g, wo, z_in, z_out], mpd)
    STATS[0] += 1
    return z_out
