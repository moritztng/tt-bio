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
  (either in-place to z or transposed via R=8 shuffle into z^T).

Eliminates O write + O read (4 passes/block) and start's dual z write (1 pass/block) = 5 full
z-passes and 2 launches per Pairformer block.
"""

from pathlib import Path
import struct

import ttnn

from . import mm_generic as MG
from . import sdpa_generic as SG

TILE = 32
_KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "triatt_sdpa_tail"
_READER_SRC = str(Path(__file__).resolve().parent / "kernels" / "triatt_sdpa" / "dataflow" / "reader_interleaved.cpp")
_WRITER_SRC = str(_KERNEL_DIR / "dataflow" / "writer_tail.cpp")
_COMPUTE_SRC = str(_KERNEL_DIR / "compute" / "sdpa.cpp")

_CACHE: dict = {}
STATS = [0, 0]  # [served, declined]

# Bench-only ablation mask (1: skip Wo+resid compute, 2: skip mcast exchange)
TAIL_ABL = 0
# Optional bench overrides (0 = auto: R=16 when B >= 16*batch_pf else 8; k_buf=2 on plain / <=512, 1 on 1024 R=16)
ZT_R_OVERRIDE = 0
K_BUF_OVERRIDE = 0
# -1 = auto (True for 1024 z^T where k_buf=1 and BRISC would otherwise overflow, False for plain / <=512)
ZOUT_READER_OVERRIDE = -1
# Overlap GATE_EPILOGUE sigmoid*mul on TRISC_PACK with FPU run_wo_resid (enabled automatically under bf16 DST)
GATE_PACK_THREAD_EN = True
_UNUSED_ONE_K_CBS = frozenset({4, 25, 27, 29, 31})


def core_groups(grid: tuple[int, int]) -> list[list[tuple[int, int]]]:
    """Six disjoint 2x8 (or 8x2) rectangles ordered as h = ring_pos * 2 + pair_lane.

    On >= 12x8 (BH Galaxy 13x10): six vertical 2x8 columns in x=[0..11], y=[0..7].
    On >= 10x10 (qb2 11x10 / 10x10): five vertical 2x8 columns in x=[0..9], y=[0..7] plus one
    horizontal 8x2 strip in x=[0..7], y=[8..9].
    In every rectangle, ring_pos -> (ring_pos - 1) % 8 is a 1-hop -Y (or -X) step on NOC_1 with
    zero inter-cluster sharing along the 8-core ring axis.
    """
    gx, gy = grid
    if gx >= 12 and gy >= 8:
        groups = []
        for g in range(6):
            x0 = 2 * g
            groups.append([(x0 + lane, r) for r in range(8) for lane in range(2)])
        return groups
    if gx < 10 or gy < 10:
        return []
    groups = []
    for g in range(5):
        x0 = 2 * g
        groups.append([(x0 + lane, r) for r in range(8) for lane in range(2)])
    groups.append([(r, 8 + lane) for r in range(8) for lane in range(2)])
    return groups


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


def plan_chunks(S: int, B: int) -> tuple[int, int, int, int] | None:
    """Return (q_chunk, k_chunk, batch_pf, q_pf) for sequence S and batch B on 6 x 16-core groups."""
    if S % (2 * TILE) != 0 or B % TILE != 0 or S > 1024 or S < 64 or B < 64:
        return None
    k_chunk = S
    q_chunk = 192 if S > 512 else min(256, S)
    q_pf = -(-S // q_chunk)
    if q_pf > 6:
        return None
    batch_pf = min(6 // q_pf, B // 8)
    if batch_pf < 1:
        return None
    return q_chunk, k_chunk, batch_pf, q_pf


def _dram_tile_bf16(t) -> bool:
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT:
        return False
    mc = t.memory_config()
    return (mc.buffer_type == ttnn.BufferType.DRAM
            and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED)


def _acc(t) -> list[int]:
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _build(device, q, k, v, mask, g, wo, z_in, z_out, scale: float,
           rows: int | None, out_t: bool, ckc: tuple, grid: tuple[int, int]):
    B = int(q.shape[0])
    H = int(q.shape[1])
    S = int(rows) if rows is not None else int(q.shape[2])
    DH = int(q.shape[3])
    assert H == 16 and DH == 32, (H, DH)
    cfg = plan_chunks(S, B)
    assert cfg is not None, (S, B)
    q_chunk, k_chunk, batch_pf, q_pf = cfg

    groups = core_groups(grid)
    assert len(groups) >= batch_pf * q_pf

    gx, gy = grid
    num_cores = gx * gy
    core_grid = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))})

    # Choose z^T row block R and K/V buffer depths to maximize BH L1 utilization (<= 1,461,760 B):
    # - Dropping 5 unused one-k CBs (c_4,25,27,29,31) and single-buffering c_12/c_13/c_17 frees 47 KB at 1024.
    # - Plain 1024 fits k_buf=2, v_buf=2 (1,392,640 B).
    # - z^T 1024 fits R=16 (1024 B contiguous 2-face DRAM writes, 4x fewer txns, 1,458,176 B) at k_buf=1, v_buf=1,
    #   or R=8 with k_buf=2, v_buf=1 (1,425,408 B). At <= 512, R=16 + k_buf=2 + v_buf=2 all fit easily.
    if out_t:
        R = ZT_R_OVERRIDE if ZT_R_OVERRIDE in (8, 16) else (16 if B % 16 == 0 and B >= 16 * batch_pf else 8)
    else:
        R = 8
    if S > 512:
        if out_t:
            k_buf = K_BUF_OVERRIDE if K_BUF_OVERRIDE in (1, 2) else (1 if R == 16 else 2)
            v_buf = 1
        else:
            k_buf = K_BUF_OVERRIDE if K_BUF_OVERRIDE in (1, 2) else 2
            v_buf = 2
    else:
        k_buf, v_buf = 2, 2

    p = SG.plan(q, k, v, mask, q, q_chunk, k_chunk, grid, ckc, scale,
                split=(batch_pf, H, q_pf), kv_buffer_factor=1, rows=rows)
    assert p["k_num_chunks"] == 1 and p["DHt"] == 1 and p["vDHt"] == 1
    assert p["bcast_batch"] and not p["bcast_heads"]

    St = S // TILE
    Bt = B // TILE
    Sq_chunk_t = p["Sq_chunk_t"]
    Sk_chunk_t = p["Sk_chunk_t"]
    qk_chunk_tiles = Sq_chunk_t * Sk_chunk_t
    g_stride_t = int(g.padded_shape[2]) // TILE

    # Circular buffers: base SDPA CBs (one_k_trim + unused A/sink CBs omitted, double-buffered cb_out) + sdpa_tail CBs.
    tile_b = SG.tile_bytes(ttnn.bfloat16)
    zout_in_reader = (ZOUT_READER_OVERRIDE == 1) if ZOUT_READER_OVERRIDE in (0, 1) else (out_t and S > 512)
    extra_cbs = [
        (11, H, tile_b, ttnn.bfloat16),                                    # cb_wo: Wo[:, h]
        (12, Sq_chunk_t, tile_b, ttnn.bfloat16),                           # cb_gate_in (1-slot, read after cb_out)
        (13, Sq_chunk_t, tile_b, ttnn.bfloat16),                           # cb_z_in (1-slot, read after cb_z_out)
        (17, Sq_chunk_t, tile_b, ttnn.bfloat16),                           # cb_z_out (1-slot, popped before next wo)
        (18, H * Sq_chunk_t, tile_b, ttnn.bfloat16),                       # cb_y_all (dedicated, enables overlap)
    ]
    if out_t:
        extra_cbs.append((19, R * Sq_chunk_t, tile_b, ttnn.bfloat16))      # cb_t_scratch (streaming z^T)
    if not p["fp32_dest_acc"]:
        extra_cbs.append((20, 1, tile_b, ttnn.bfloat16))                   # cb_zero (for add_tiles acc_to_dest z_in)

    persistent = p["k_num_chunks"] * qk_chunk_tiles
    cb_spec = SG.cb_table(p, q_dtype=q.dtype, k_dtype=k.dtype, v_dtype=v.dtype,
                          mask_dtype=mask.dtype, out_dtype=ttnn.bfloat16,
                          mask_cb_tiles=persistent, extra_cbs=extra_cbs, one_k_trim=True)
    # Omit unused one-k CBs, apply k_buf / v_buf, and double-buffer cb_out (c_16).
    cb_spec = [
        (idx,
         k_buf * Sk_chunk_t if idx == 1 else
         v_buf * Sk_chunk_t if idx == 2 else
         2 * Sq_chunk_t if idx == 16 else n,
         page, df)
        for idx, n, page, df in cb_spec
        if idx not in _UNUSED_ONE_K_CBS
    ]
    assert sum(n * page for _, n, page, _ in cb_spec) <= SG.cb_budget(wormhole=False), (
        S, out_t, R, k_buf, v_buf, sum(n * page for _, n, page, _ in cb_spec))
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

    # Build core assignment map: logical (x, y) -> work tuple.
    b_ranges = _split_mult(B, batch_pf, R if out_t else 8)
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
    ] + _acc(q) + _acc(k) + _acc(v) + _acc(mask) + SG.NULL_ACCESSOR * 3
    if zout_in_reader:
        reader_ct = reader_ct + [int(out_t), R, St, Bt] + _acc(z_out)

    if zout_in_reader:
        writer_ct = [
            B, H, St, Bt, Sq_chunk_t, Sk_chunk_t, g_stride_t, 3, 4, 5,
            SG._packed_identity_scalar(),
        ] + _acc(wo) + _acc(g) + _acc(z_in)
    else:
        writer_ct = [
            B, H, St, Bt, Sq_chunk_t, Sk_chunk_t, g_stride_t, 3, 4, 5,
            SG._packed_identity_scalar(), int(out_t), R,
        ] + _acc(wo) + _acc(g) + _acc(z_in) + _acc(z_out)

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
        0,                                   # use_streaming_compute
        p["valid_Skt"],
        int(SG._uniform_dataformat(q, k, v, q, mask)),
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
    reader_defs["FAST_READ_BARRIER"] = "64"
    if zout_in_reader:
        reader_defs["TAIL_ZOUT_IN_READER"] = "1"
    if TAIL_ABL:
        reader_defs["TAIL_ABL"] = str(TAIL_ABL)
    if rows is not None:
        reader_defs["QKV_PITCH_T"] = "1"
    chained = q_pf > 1
    if chained:
        reader_defs["KV_CHAIN_EVERY_BATCH"] = "1"

    compute_defs = dict(common_defs)
    if not p["fp32_dest_acc"]:
        compute_defs["BF16_DST_WO"] = "1"
    if not (TAIL_ABL & 4):
        compute_defs["GATE_EPILOGUE"] = "1"
        compute_defs["GATE_POLY"] = "2"
        compute_defs["GATE_GRANULARITY"] = str(SG.valid_granularity(Sq_chunk_t, max(ds // 2, 1)))
        if not p["fp32_dest_acc"] and GATE_PACK_THREAD_EN:
            compute_defs["GATE_PACK_THREAD"] = "1"
    if TAIL_ABL:
        compute_defs["TAIL_ABL"] = str(TAIL_ABL)

    writer_defs = {}
    if zout_in_reader:
        writer_defs["TAIL_ZOUT_IN_READER"] = "1"
    if not p["fp32_dest_acc"]:
        writer_defs["GEN_ZERO_TILE"] = "1"
    if TAIL_ABL:
        writer_defs["TAIL_ABL"] = str(TAIL_ABL)

    q_a, k_a, v_a, m_a = q.buffer_address(), k.buffer_address(), v.buffer_address(), mask.buffer_address()
    wo_a, g_a, zin_a, zout_a = wo.buffer_address(), g.buffer_address(), z_in.buffer_address(), z_out.buffer_address()

    rr, wr, cr = [], [], []
    for i in range(num_cores):
        xy = (i % gx, i // gx)
        core = ttnn.CoreCoord(xy[0], xy[1])
        w = core_work.get(xy)
        if w is None:
            r_row = [q_a, k_a, v_a, m_a, 0, 0, 0, i, B, B, H, H, 0, 0, 1, 0, 0] + [0] * 14
            if zout_in_reader:
                r_row += [zout_a, 0]
            rr.append((core, r_row))
            w_row = [wo_a, g_a, zin_a] + ([] if zout_in_reader else [zout_a]) + [B, B, 0, 0, 0, 0, 0, 0, 0, 0, 0]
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

        r_row = [q_a, k_a, v_a, m_a, 0, 0, 0, i, lb, lbe, h, h + 1, q_idx, q_idx + 1, 1, 0, 0] + c_args
        if zout_in_reader:
            r_row += [zout_a, valid_q]
        rr.append((core, r_row))

        p_coords = group_phys[g_idx]
        r_pos, lane = h >> 1, h & 1
        pair_x, pair_y = p_coords[h ^ 1]
        prev_x, prev_y = p_coords[((r_pos + 1) & 7) * 2 + lane]
        next_x, next_y = p_coords[((r_pos + 7) & 7) * 2 + lane]
        w_row = ([wo_a, g_a, zin_a] + ([] if zout_in_reader else [zout_a]) +
                 [lb, lbe, h, q_idx, valid_q, pair_x, pair_y, prev_x, prev_y, next_x, next_y])
        wr.append((core, w_row))
        cr.append((core, [i, lb, lbe, h, h + 1, q_idx, q_idx + 1, 1, 0, 0, valid_q]))

    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=_READER_SRC, source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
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
            "rt": (rr, wr), "addrs": addrs, "plan": p, "zout_in_reader": zout_in_reader}


def sdpa_tail(q, k, v, mask, g, wo, z_in, z_out, scale: float,
              rows: int | None = None, out_t: bool = False, ckc: tuple | None = None):
    """Run fused SDPA + gated out-projection + residual, returning z_out (or None if declined)."""
    from .tenstorrent import COMPUTE_GRID_MAIN, arch_name
    if arch_name() != "blackhole":
        STATS[1] += 1
        return None
    grid = tuple(COMPUTE_GRID_MAIN)
    if not core_groups(grid):
        STATS[1] += 1
        return None
    if any(not _dram_tile_bf16(t) for t in (q, k, v, mask, g, wo, z_in, z_out)):
        STATS[1] += 1
        return None
    if out_t and z_in.buffer_address() == z_out.buffer_address():
        STATS[1] += 1
        return None
    B, H, S_raw, DH = (int(d) for d in q.shape)
    S = int(rows) if rows is not None else S_raw
    if H != 16 or DH != 32 or plan_chunks(S, B) is None:
        STATS[1] += 1
        return None
    if int(wo.shape[-2]) != 512 or int(wo.shape[-1]) != 512:
        STATS[1] += 1
        return None

    # Default v6 ckc: HiFi2, math_approx=True, fp32_dest_acc=False (ds=8 SDPA + 1-acquire Wo from 0 + add_z_after
    # matches fp32 f64 parity while unlocking pack-thread gate overlap with FPU Wo matmul).
    ckc = ckc or (ttnn.MathFidelity.HiFi2, True, False, False)
    key = (B, H, S_raw, S, int(g.padded_shape[2]), int(mask.padded_shape[2]), int(mask.padded_shape[3]),
           bool(out_t), grid, tuple(str(x) for x in ckc), TAIL_ABL, ZT_R_OVERRIDE, K_BUF_OVERRIDE,
           ZOUT_READER_OVERRIDE, bool(GATE_PACK_THREAD_EN), struct.pack("f", float(scale)))
    e = _CACHE.get(key)
    dev = q.device()
    if e is None:
        e = _CACHE[key] = _build(dev, q, k, v, mask, g, wo, z_in, z_out, scale, rows, out_t, ckc, grid)
    addrs = (q.buffer_address(), k.buffer_address(), v.buffer_address(), mask.buffer_address(),
             wo.buffer_address(), g.buffer_address(), z_in.buffer_address(), z_out.buffer_address())
    if addrs != e["addrs"]:
        pd = MG.bound_descriptor(e, addrs)
        if pd is None:
            MG.remember_bound(e, e["addrs"], e["pd"])
            rr, wr = e["rt"]
            q_a, k_a, v_a, m_a, wo_a, g_a, zin_a, zout_a = addrs
            if e["zout_in_reader"]:
                for _c, a in rr:
                    a[0], a[1], a[2], a[3], a[-2] = q_a, k_a, v_a, m_a, zout_a
                for _c, a in wr:
                    a[0], a[1], a[2] = wo_a, g_a, zin_a
            else:
                for _c, a in rr:
                    a[0], a[1], a[2], a[3] = q_a, k_a, v_a, m_a
                for _c, a in wr:
                    a[0], a[1], a[2], a[3] = wo_a, g_a, zin_a, zout_a
            e["kernels"][0].runtime_args = rr
            e["kernels"][1].runtime_args = wr
            e["pd"] = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["semaphores"],
                                             cbs=e["cbs"])
            MG.remember_bound(e, addrs, e["pd"])
        else:
            e["pd"] = pd
        e["addrs"] = addrs

    ttnn.generic_op([q, k, v, mask, g, wo, z_in, z_out], e["pd"])
    STATS[0] += 1
    return z_out
