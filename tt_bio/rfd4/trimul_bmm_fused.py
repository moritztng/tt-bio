# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fused Blackhole C++ kernels for batched TriangleMultiplication BMM contractions and BFP8 packing.

Attacks the 56x TriMul batched `bmm` contractions per micro-step (`[B, C, N, N] @ [B, C, N, N]`,
typically `[4, 128, 256, 256]` and `[4, 256, 256, 256]` on Blackhole 120-core chips) via five
zero-overlap C++ kernels under `tt_bio/kernels/rfd4_trimul_bmm/`:

  1. `trimul_bmm_fwd`: Whole-channel L1-resident batched `N x N` matmul (double-buffered A and B,
     2x2 fp32 DEST subblocking, single-shot channel-level TA transpose, non-blocking flushed writes).
     Supports both `bfloat16` and `bfloat8_b` inputs and outputs at HiFi4/HiFi2/LoFi.
  2. `trimul_bmm_bwd`: Single-kernel fused backward computing BOTH `(dA, dB)` while reading `dC`
     ONCE from DRAM (double-buffered `dC` + `B`/`A` prefetch; zero `transpose_wh` on `tri_in`).
  3. `trimul_gated_move_bfp8` & `trimul_move_fwd_bfp8`: Batched channel-move kernels that pack
     their `[B, C, N, N]` output directly to `bfloat8_b` inside L1, capturing the ~1.95x BFP8
     contraction speedup with zero separate BF16->BFP8 DRAM cast pass and 47% less write traffic.
  4. `trimul_move_back_bfp8`: Batched `[B, C, N, N]` (`bfloat8_b` or `bfloat16`) -> `[B, N, N, C]`
     (`bfloat16`) inverse channel move without an external BFP8->BF16 typecast.
  5. `trimul_move_back_ln`: Batched (`B >= 1`) fused inverse channel move + fp32 `LayerNorm`
     (`out_norm`) from `bfloat8_b` or `bfloat16` `[B, C, N, N]` -> `[B, N, N, C]` (`bfloat16`),
     eliminating the intermediate `x_out` DRAM round-trip on untaped/checkpointed passes.
"""
from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

from .. import core_split
from ..envflags import env_flag
from .opt_fused import _dev_key

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_trimul_bmm"

TILE = 32
L1_BUDGET = 1280 * 1024  # Safe L1 ceiling per core on Blackhole (1461 KB unreserved bank)

ENABLED = env_flag("TT_BIO_TRIMUL_BMM_FUSED", True)
BFP8_DEFAULT = env_flag("TT_BIO_TRIMUL_BMM_BFP8", False)

_TILE_BYTES = {
    ttnn.bfloat16: 2048,
    ttnn.bfloat8_b: 1088,
    ttnn.float32: 4096,
}

STATS = {
    "bmm_fwd": [0, 0],
    "bmm_bwd": [0, 0],
    "gated_move_bfp8": [0, 0],
    "gated_move_ab_bfp8": [0, 0],
    "move_fwd_bfp8": [0, 0],
    "move_back_bfp8": [0, 0],
    "move_back_ln": [0, 0],
}

_CACHE_FWD: dict = {}
_CACHE_BWD: dict = {}
_CACHE_PACK: dict = {}
_CACHE_BACK: dict = {}
_CACHE_BACK_LN: dict = {}
_WEIGHT_ROWS: dict = {}
_ADDR_WRITE_MODE: str | None = None


def _row_major_ranges(start: int, count: int, width: int) -> list:
    """Merge `count` row-major cores starting at linear index `start` into <= 3 `CoreRange`s."""
    out = []
    y, x = divmod(start, width)
    if count > 0 and x != 0:
        take = min(count, width - x)
        out.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + take - 1, y)))
        count -= take
        y += 1
    if count > 0:
        full, count = divmod(count, width)
        if full:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(width - 1, y + full - 1)))
            y += full
        if count:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(count - 1, y)))
    return out


def _row_major_split(grid_size, units: int):
    """Row-major core split spreading work evenly across all columns of Blackhole 12x10.

    Returns `(num_cores, all_cores_crs, core_list)` where each item is
    `(cx, cy, first_unit, num_units, core_idx)`.
    """
    gx, gy = int(grid_size.x), int(grid_size.y)
    total_cores = gx * gy
    num_cores = min(units, total_cores)
    if num_cores <= 0:
        return 0, ttnn.CoreRangeSet([]), []
    per, rem = divmod(units, num_cores)
    n1 = rem if rem else num_cores
    w1 = per + 1 if rem else per
    w2 = per if rem else 0

    all_crs = ttnn.CoreRangeSet(_row_major_ranges(0, num_cores, gx))
    cores = []
    first = 0
    for idx in range(num_cores):
        cy, cx = divmod(idx, gx)
        n_u = w1 if idx < n1 else w2
        cores.append((cx, cy, first, n_u, idx))
        first += n_u
    assert first == units, (first, units)
    return num_cores, all_crs, cores


def _set_addr_mode(pd) -> None:
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        nargs = len(pd.kernels[0].common_runtime_args)
        pd.kernels[0].common_runtime_args = [probe] + [0] * (nargs - 1)
        _ADDR_WRITE_MODE = (
            "in_place" if pd.kernels[0].common_runtime_args[0] == probe else "rebuild"
        )


def _dispatch_cached(io_tensors, entry, common_r, common_w):
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        rd, wr, cp = entry["kernels"]
        rd.common_runtime_args = common_r
        wr.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=[rd, wr, cp], semaphores=entry.get("sems", []), cbs=entry["cbs"]
        )
    ttnn.generic_op(io_tensors, pd)


def _sems(grid, count: int = 2):
    return [
        ttnn.SemaphoreDescriptor(
            id=i, core_ranges=grid, initial_value=0, core_type=ttnn.CoreType.WORKER
        )
        for i in range(count)
    ]


def _cb(idx: int, tiles: int, dtype, grid):
    tb = _TILE_BYTES[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=tiles * tb, core_ranges=grid, format_descriptors=[fmt])


def _is_interleaved_dram_tile(t, allowed_dtypes) -> bool:
    mc = t.memory_config()
    return (
        t.dtype in allowed_dtypes
        and t.layout == ttnn.TILE_LAYOUT
        and mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and mc.buffer_type == ttnn.BufferType.DRAM
    )


def _subblock_2d(mt: int, nt: int) -> tuple[int, int]:
    """Pick `(sbh, sbw)` with `sbh * sbw <= 4` (fp32 DEST capacity) preferring 2x2."""
    if mt % 2 == 0 and nt % 2 == 0:
        return 2, 2
    if nt % 4 == 0:
        return 1, 4
    if mt % 4 == 0:
        return 4, 1
    if nt % 2 == 0:
        return 1, 2
    if mt % 2 == 0:
        return 2, 1
    return 1, 1


def _fidelity(compute_kernel_config) -> ttnn.MathFidelity:
    if compute_kernel_config is None:
        return ttnn.MathFidelity.HiFi4
    return compute_kernel_config.math_fidelity


def _fwd_mt_top(mt: int, sbh: int) -> int:
    """Split output rows 50/50 (multiple of `sbh`) across NOC0 (`cb_out0`) and NOC1 (`cb_out1`)."""
    return ((mt // sbh) // 2) * sbh


def _bwd_db_top_rows(nt: int, sbh: int, dc_dt, ab_dt, out_dt) -> int:
    """Choose `dB` rows drained by NOC0 (multiple of `sbh`) to balance NOC0/NOC1 traffic 50/50."""
    dcb, abb, ob = _TILE_BYTES[dc_dt], _TILE_BYTES[ab_dt], _TILE_BYTES[out_dt]
    best_r, best_max = 0, float("inf")
    for r in range(0, nt + 1, sbh):
        noc0 = dcb + abb + (r / nt) * ob
        noc1 = abb + ob + ((nt - r) / nt) * ob
        m = max(noc0, noc1)
        if m < best_max:
            best_max, best_r = m, r
    return best_r


def _fwd_l1_depth(mt: int, kt: int, nt: int, a_dt, b_dt, out_dt, ta: bool, sbh: int) -> int:
    """Return channel prefetch depth (3, 2, or 1), or 0 if whole-channel buffers exceed L1."""
    ab, bb, ob = _TILE_BYTES[a_dt], _TILE_BYTES[b_dt], _TILE_BYTES[out_dt]
    out_bytes = mt * nt * ob
    ta_stage = (mt * kt * _TILE_BYTES[ttnn.bfloat16]) if ta else 0
    for depth in (3, 2, 1):
        need = depth * (mt * kt * ab + kt * nt * bb) + ta_stage + out_bytes
        if need <= L1_BUDGET:
            return depth
    return 0


def _bwd_l1_depth(nt: int, dc_dt, ab_dt, out_dt, incoming: bool, sbh: int) -> tuple[int, int]:
    """Return `(dc_depth, b_depth)` in `{(2,2), (1,1)}` or `(0, 0)` if over L1."""
    ch = nt * nt
    dcb, abb, ob = _TILE_BYTES[dc_dt], _TILE_BYTES[ab_dt], _TILE_BYTES[out_dt]
    out_bytes = 2 * ch * ob
    t_stage = 0 if incoming else (ch * _TILE_BYTES[ttnn.bfloat16])
    for dc_d, b_d, a_d in ((2, 2, 1), (1, 1, 1)):
        if dc_d * ch * dcb + (b_d + a_d) * ch * abb + t_stage + out_bytes <= L1_BUDGET:
            return dc_d, b_d
    return 0, 0


# ---------------------------------------------------------------------------
# Eligibility checks
# ---------------------------------------------------------------------------

def eligible_bmm_fwd(a, b, *, transpose_a: bool = False, transpose_b: bool = False,
                     compute_kernel_config=None, out_dtype=None) -> bool:
    if not ENABLED:
        return False
    if compute_kernel_config is not None and not compute_kernel_config.fp32_dest_acc_en:
        STATS["bmm_fwd"][1] += 1
        return False
    allowed = (ttnn.bfloat16, ttnn.bfloat8_b)
    if not (_is_interleaved_dram_tile(a, allowed) and _is_interleaved_dram_tile(b, allowed)):
        STATS["bmm_fwd"][1] += 1
        return False
    sa, sb = [int(d) for d in a.shape], [int(d) for d in b.shape]
    if len(sa) != 4 or len(sb) != 4 or sa[:2] != sb[:2]:
        STATS["bmm_fwd"][1] += 1
        return False
    M, K = (sa[3], sa[2]) if transpose_a else (sa[2], sa[3])
    K2, N = (sb[3], sb[2]) if transpose_b else (sb[2], sb[3])
    if K != K2 or M < TILE or K < TILE or N < TILE or M % TILE or K % TILE or N % TILE:
        STATS["bmm_fwd"][1] += 1
        return False
    odt = out_dtype or a.dtype
    if odt not in allowed:
        STATS["bmm_fwd"][1] += 1
        return False
    mt, kt, nt = M // TILE, K // TILE, N // TILE
    sbh, _ = _subblock_2d(mt, nt)
    ok = _fwd_l1_depth(mt, kt, nt, a.dtype, b.dtype, odt, transpose_a, sbh) > 0
    if not ok:
        STATS["bmm_fwd"][1] += 1
    return ok


def eligible_bmm_bwd(dc, a, b, *, incoming: bool = False,
                     compute_kernel_config=None, out_dtype=None) -> bool:
    if not ENABLED:
        return False
    if compute_kernel_config is not None and not compute_kernel_config.fp32_dest_acc_en:
        STATS["bmm_bwd"][1] += 1
        return False
    allowed = (ttnn.bfloat16, ttnn.bfloat8_b)
    if not all(_is_interleaved_dram_tile(t, allowed) for t in (dc, a, b)):
        STATS["bmm_bwd"][1] += 1
        return False
    if a.dtype != b.dtype:
        STATS["bmm_bwd"][1] += 1
        return False
    s = [int(d) for d in dc.shape]
    if (len(s) != 4 or [int(d) for d in a.shape] != s or [int(d) for d in b.shape] != s
            or s[2] != s[3] or s[2] < TILE or s[2] % TILE != 0):
        STATS["bmm_bwd"][1] += 1
        return False
    odt = out_dtype or ttnn.bfloat16
    if odt not in allowed:
        STATS["bmm_bwd"][1] += 1
        return False
    nt = s[2] // TILE
    sbh, _ = _subblock_2d(nt, nt)
    ok = _bwd_l1_depth(nt, dc.dtype, a.dtype, odt, incoming, sbh)[0] > 0
    if not ok:
        STATS["bmm_bwd"][1] += 1
    return ok


def eligible_pack_bfp8_mask(x, mask) -> bool:
    """True when `mask` can be fused directly into `trimul_gated_move[_ab]_bfp8`."""
    if not ENABLED or mask is None:
        return False
    if not _is_interleaved_dram_tile(mask, (ttnn.bfloat16,)):
        return False
    sx = [int(d) for d in x.shape]
    sm = [int(d) for d in mask.shape]
    return len(sx) == 4 and len(sm) == 3 and sm == [sx[0], sx[1], sx[2]]


def eligible_pack_bfp8(x, slice_c: int | None = None, mask=None) -> bool:
    """Eligibility for `trimul_gated_move_bfp8` (`slice_c` set) or `trimul_move_fwd_bfp8` (`slice_c=None`)."""
    if not ENABLED:
        return False
    if not _is_interleaved_dram_tile(x, (ttnn.bfloat16,)):
        return False
    s = [int(d) for d in x.shape]
    if len(s) != 4 or s[0] < 1 or s[1] != s[2] or s[1] < TILE or s[1] % TILE != 0 or s[3] % TILE != 0:
        return False
    if mask is not None and not eligible_pack_bfp8_mask(x, mask):
        return False
    if slice_c is not None:
        return slice_c >= TILE and slice_c % TILE == 0 and s[3] >= 4 * slice_c
    return s[3] >= TILE


def eligible_move_back_bfp8(x) -> bool:
    if not ENABLED:
        return False
    if not _is_interleaved_dram_tile(x, (ttnn.bfloat8_b, ttnn.bfloat16)):
        STATS["move_back_bfp8"][1] += 1
        return False
    s = [int(d) for d in x.shape]
    ok = (
        len(s) == 4 and s[0] >= 1 and s[2] == s[3]
        and s[2] >= TILE and s[2] % TILE == 0
        and s[1] >= TILE and s[1] % TILE == 0
    )
    if not ok:
        STATS["move_back_bfp8"][1] += 1
    return ok


def eligible_move_back_ln(x) -> bool:
    if not ENABLED:
        return False
    if not _is_interleaved_dram_tile(x, (ttnn.bfloat8_b, ttnn.bfloat16)):
        STATS["move_back_ln"][1] += 1
        return False
    s = [int(d) for d in x.shape]
    C = s[1] if len(s) == 4 else 0
    if not (
        len(s) == 4 and s[0] >= 1 and s[2] == s[3]
        and s[2] >= TILE and s[2] % TILE == 0
        and C >= TILE and C % TILE == 0 and (C & (C - 1)) == 0
    ):
        STATS["move_back_ln"][1] += 1
        return False
    ct = C // TILE
    c_tiles = ct * TILE
    in_bfp8 = x.dtype == ttnn.bfloat8_b
    stage_bytes = c_tiles * 2048
    raw_bytes = (c_tiles * 1088) if in_bfp8 else 0
    work_bytes = (6 * ct) * 2048 + (3 * ct + 3) * 4096
    ok = (raw_bytes + stage_bytes + work_bytes) <= L1_BUDGET
    if not ok:
        STATS["move_back_ln"][1] += 1
    return ok


# ---------------------------------------------------------------------------
# 1. Custom Blackhole C++ Batched Forward BMM (`trimul_bmm_fwd`)
# ---------------------------------------------------------------------------

def _build_bmm_fwd(a, b, out, C_total, mt, kt, nt, ta, tb, sbh, sbw, depth, fidelity):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    _, grid, core_list = _row_major_split(g, C_total)
    mt_top = _fwd_mt_top(mt, sbh)
    mt_bot = mt - mt_top

    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, first, per, cidx in core_list:
        bank_shift = cidx & 7
        rd_rt[cx][cy] = [first, per, bank_shift]
        wr_rt[cx][cy] = [first, per, bank_shift]
        cp_rt[cx][cy] = [first, per]

    a_tiles, b_tiles = mt * kt, kt * nt
    ab, bb, ob = _TILE_BYTES[a.dtype], _TILE_BYTES[b.dtype], _TILE_BYTES[out.dtype]
    ta_stage = (a_tiles * _TILE_BYTES[ttnn.bfloat16]) if ta else 0
    out_d = 2 if (depth * (a_tiles * ab + b_tiles * bb) + ta_stage + 2 * mt * nt * ob <= L1_BUDGET) else 1
    cbs = [
        _cb(0, a_tiles if ta else depth * a_tiles, ttnn.bfloat16 if ta else a.dtype, grid),
        _cb(1, depth * b_tiles, b.dtype, grid),
        _cb(17, out_d * mt_bot * nt, out.dtype, grid),
    ]
    if mt_top > 0:
        cbs.append(_cb(16, out_d * mt_top * nt, out.dtype, grid))
    if ta:
        cbs.append(_cb(2, depth * a_tiles, a.dtype, grid))

    rct = [mt, kt, nt, int(ta), sbh, sbw, mt_top, depth]
    for t in (a, out):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [mt, kt, nt, int(tb), sbh, sbw, mt_top, depth]
    for t in (b, out):
        wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    reconfig_a = int(a.dtype != b.dtype)
    reconfig_out = int(out.dtype != ttnn.bfloat16)

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bmm_fwd.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=rct,
        runtime_args=rd_rt, common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bmm_fwd.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=wct,
        runtime_args=wr_rt, common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bmm_fwd.cpp"),
        source_type=src, core_ranges=grid,
        compile_time_args=[mt, kt, nt, int(ta), int(tb), sbh, sbw, mt_top, reconfig_a, reconfig_out],
        runtime_args=cp_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity, fp32_dest_acc_en=True,
        ),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"kernels": [reader, writer, compute], "cbs": cbs, "pd": pd}


def trimul_bmm_fwd(a, b, *, transpose_a: bool = False, transpose_b: bool = False,
                   compute_kernel_config=None, out_dtype=None):
    """Batched whole-channel L1-resident `op(a) @ op(b)` for `[B, C, N, N]` (BF16 or BFP8)."""
    if not eligible_bmm_fwd(a, b, transpose_a=transpose_a, transpose_b=transpose_b,
                            compute_kernel_config=compute_kernel_config, out_dtype=out_dtype):
        return None
    sa, sb = [int(d) for d in a.shape], [int(d) for d in b.shape]
    M, K = (sa[3], sa[2]) if transpose_a else (sa[2], sa[3])
    N = sb[2] if transpose_b else sb[3]
    mt, kt, nt = M // TILE, K // TILE, N // TILE
    C_total = sa[0] * sa[1]
    odt = out_dtype or a.dtype
    sbh, sbw = _subblock_2d(mt, nt)
    depth = _fwd_l1_depth(mt, kt, nt, a.dtype, b.dtype, odt, transpose_a, sbh)
    fidelity = _fidelity(compute_kernel_config)

    dev = a.device()
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([sa[0], sa[1], M, N]), odt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), tuple(sa), tuple(sb), a.dtype, b.dtype, odt,
           bool(transpose_a), bool(transpose_b), sbh, sbw, depth, fidelity, g.x, g.y)
    entry = _CACHE_FWD.get(key)
    if entry is None:
        entry = _CACHE_FWD[key] = _build_bmm_fwd(
            a, b, out, C_total, mt, kt, nt, transpose_a, transpose_b, sbh, sbw, depth, fidelity
        )
    out_addr = out.buffer_address()
    STATS["bmm_fwd"][0] += 1
    _dispatch_cached(
        [a, b, out], entry,
        [a.buffer_address(), out_addr],
        [b.buffer_address(), out_addr],
    )
    return out


# ---------------------------------------------------------------------------
# 2. Fused Single-Pass Backward BMM (`trimul_bmm_bwd`: dC read ONCE -> dA, dB)
# ---------------------------------------------------------------------------

def _build_bmm_bwd(dc, a, b, da, db, C_total, nt, incoming, sbh, sbw, dc_d, b_d, fidelity):
    dev = dc.device()
    g = dev.compute_with_storage_grid_size()
    _, grid, core_list = _row_major_split(g, C_total)
    db_top = _bwd_db_top_rows(nt, sbh, dc.dtype, a.dtype, da.dtype)

    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, first, per, cidx in core_list:
        bank_shift = cidx & 7
        rd_rt[cx][cy] = [first, per, bank_shift]
        wr_rt[cx][cy] = [first, per, bank_shift]
        cp_rt[cx][cy] = [first, per]

    ch_tiles = nt * nt
    db_bot = nt - db_top
    cbs = [
        _cb(0, dc_d * ch_tiles, dc.dtype, grid),
        _cb(1, b_d * ch_tiles, b.dtype, grid),
        _cb(3, ch_tiles, a.dtype, grid),
        _cb(17, ch_tiles, da.dtype, grid),
    ]
    if db_top > 0:
        cbs.append(_cb(16, db_top * nt, db.dtype, grid))
    if db_bot > 0:
        cbs.append(_cb(18, db_bot * nt, db.dtype, grid))
    if not incoming:
        cbs.append(_cb(2, ch_tiles, ttnn.bfloat16, grid))

    rct = [nt, sbh, sbw, db_top, dc_d]
    for t in (dc, a, db):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [nt, int(incoming), sbh, sbw, db_top, b_d]
    for t in (b, da, db):
        wct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    reconfig_dc_ab = int(dc.dtype != a.dtype)
    reconfig_dc_t = int(dc.dtype != ttnn.bfloat16)
    reconfig_out = int(da.dtype != ttnn.bfloat16)

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bmm_bwd.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=rct,
        runtime_args=rd_rt, common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bmm_bwd.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=wct,
        runtime_args=wr_rt, common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bmm_bwd.cpp"),
        source_type=src, core_ranges=grid,
        compile_time_args=[nt, int(incoming), sbh, sbw, db_top, reconfig_dc_ab, reconfig_dc_t, reconfig_out],
        runtime_args=cp_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity, fp32_dest_acc_en=True,
        ),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"kernels": [reader, writer, compute], "cbs": cbs, "pd": pd}


def trimul_bmm_bwd(dc, a, b, *, incoming: bool = False,
                   compute_kernel_config=None, out_dtype=None):
    """Fused single-pass TriMul BMM backward reading `dC` ONCE to compute `(dA, dB)`.

    - `incoming=False` (`tri_out`, fwd `C = A @ B^T`): `dA = dC @ B`, `dB = dC^T @ A`.
    - `incoming=True`  (`tri_in`,  fwd `C = A^T @ B`): `dA = B @ dC^T`, `dB = A @ dC`.
    """
    if not eligible_bmm_bwd(dc, a, b, incoming=incoming,
                            compute_kernel_config=compute_kernel_config, out_dtype=out_dtype):
        return None
    s = [int(d) for d in dc.shape]
    C_total, nt = s[0] * s[1], s[2] // TILE
    odt = out_dtype or ttnn.bfloat16
    sbh, sbw = _subblock_2d(nt, nt)
    dc_d, b_d = _bwd_l1_depth(nt, dc.dtype, a.dtype, odt, incoming, sbh)
    fidelity = _fidelity(compute_kernel_config)

    dev = dc.device()
    da = ttnn.allocate_tensor_on_device(ttnn.Shape(s), odt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    db = ttnn.allocate_tensor_on_device(ttnn.Shape(s), odt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    g = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), tuple(s), dc.dtype, a.dtype, odt, bool(incoming),
           sbh, sbw, dc_d, b_d, fidelity, g.x, g.y)
    entry = _CACHE_BWD.get(key)
    if entry is None:
        entry = _CACHE_BWD[key] = _build_bmm_bwd(
            dc, a, b, da, db, C_total, nt, incoming, sbh, sbw, dc_d, b_d, fidelity
        )
    db_addr = db.buffer_address()
    STATS["bmm_bwd"][0] += 1
    _dispatch_cached(
        [dc, a, b, da, db], entry,
        [dc.buffer_address(), a.buffer_address(), db_addr],
        [b.buffer_address(), da.buffer_address(), db_addr],
    )
    return da, db


# ---------------------------------------------------------------------------
# 3. Direct-to-BFP8 Channel Moves (`trimul_gated_move_bfp8`, `trimul_move_fwd_bfp8`)
# ---------------------------------------------------------------------------

def _build_pack_bfp8(src_t, outs, B, N, C, Cw, *, gated: bool, dual_ab: bool = False,
                     approx_sigmoid: bool = False, mask=None):
    dev = src_t.device()
    nt, ct, ctw = N // TILE, C // TILE, Cw // TILE
    num_groups = (2 if dual_ab else 1) * B * nt * nt * ct
    if gated:
        # Column-major core indexing keeps adjacent row hops on different GDDR6 banks for dual_ab
        num_cores, grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(
            dev.compute_with_storage_grid_size(), num_groups
        )
        core_list = []
        cidx = 0
        for grp, per in ((cg1, w1), (cg2, w2)):
            for cr in grp.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        core_list.append((cx, cy, 0, per, cidx))
                        cidx += 1
    else:
        num_cores, grid, core_list = _row_major_split(dev.compute_with_storage_grid_size(), num_groups)
    has_mask = mask is not None

    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    total_assigned = 0
    for cx, cy, _first, per, core_idx in core_list:
        assert per == (num_groups - 1 - core_idx) // num_cores + 1
        rd_rt[cx][cy] = [core_idx, per, nt, ct, ctw, num_cores]
        cp_rt[cx][cy] = [per, core_idx, num_cores] if (has_mask and dual_ab) else [per]
        wr_rt[cx][cy] = [core_idx, per, nt, ct, num_cores]
        total_assigned += per
    assert total_assigned == num_groups

    gather_split = 0 if gated else 16
    second_count = TILE - gather_split
    cbs = [
        _cb(0, 16, ttnn.bfloat16, grid),                   # cb_p (4x GRAN_READ)
        _cb(4, second_count if gather_split == 0 else 2 * second_count, ttnn.bfloat16, grid),
        _cb(16, 64, ttnn.bfloat16, grid),                  # cb_mid (double-buffered 2 groups)
        _cb(17, 32, ttnn.bfloat8_b, grid),                 # cb_out_bfp8 (4x GRAN_PACK)
    ]
    if gather_split > 0:
        cbs.append(_cb(3, 2 * gather_split, ttnn.bfloat16, grid))  # cb_gather0 (BRISC NOC0)
    if gated:
        cbs.append(_cb(1, 16, ttnn.bfloat16, grid))        # cb_g (4x GRAN_READ)
    if has_mask:
        cbs.append(_cb(2, 4, ttnn.bfloat16, grid))         # cb_mask (depth 4 for 2-group pipeline)

    rct = [gather_split, 0, 1] + list(ttnn.TensorAccessorArgs(src_t).get_compile_time_args())
    if has_mask:
        rct.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
    wct = [gather_split, 0, 1]
    for o in outs:
        wct.extend(ttnn.TensorAccessorArgs(o).get_compile_time_args())
    defs = []
    if gated:
        defs.append(("PACK_GATED", "1"))
    if dual_ab:
        defs.append(("PACK_AB", "1"))
    if has_mask:
        defs.append(("PACK_MASK", "1"))
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    rd_common = [0, 0, 0, 0, 0] if dual_ab else ([0, 0, 0] if gated else [0])
    if has_mask:
        rd_common.append(0)
    wr_common = [0, 0] if dual_ab else [0]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_pack_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=rct,
        runtime_args=rd_rt, common_runtime_args=rd_common,
        defines=defs, config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_pack_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=wct,
        runtime_args=wr_rt, common_runtime_args=wr_common,
        defines=defs, config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_pack_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=[gather_split],
        runtime_args=cp_rt, defines=defs,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=False,
            math_approx_mode=bool(approx_sigmoid),
        ),
    )
    sems = _sems(grid, 2)
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def trimul_gated_move_bfp8(xw, p_slice: int, g_slice: int, slice_c: int, *,
                           approx_sigmoid: bool = False, mask=None):
    """Fused `permute(p * sigmoid(g), (0, 3, 1, 2))` packed directly to `bfloat8_b` `[B, C, N, N]`."""
    if not eligible_pack_bfp8(xw, slice_c, mask=mask):
        STATS["gated_move_bfp8"][1] += 1
        return None
    dev = xw.device()
    B, N, _, Cw = (int(d) for d in xw.shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, slice_c, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    has_mask = mask is not None
    key = (_dev_key(dev), B, N, slice_c, Cw, True, False, bool(approx_sigmoid), has_mask, g.x, g.y)
    entry = _CACHE_PACK.get(key)
    if entry is None:
        entry = _CACHE_PACK[key] = _build_pack_bfp8(
            xw, [out], B, N, slice_c, Cw, gated=True, dual_ab=False,
            approx_sigmoid=approx_sigmoid, mask=mask,
        )
    rd_args = [xw.buffer_address(), p_slice // TILE, g_slice // TILE]
    io_tensors = [xw, out]
    if has_mask:
        rd_args.append(mask.buffer_address())
        io_tensors = [xw, mask, out]
    STATS["gated_move_bfp8"][0] += 1
    _dispatch_cached(io_tensors, entry, rd_args, [out.buffer_address()])
    return out


def trimul_gated_move_ab_bfp8(xw, a_p_slice: int, a_g_slice: int,
                              b_p_slice: int, b_g_slice: int, slice_c: int, *,
                              approx_sigmoid: bool = False, mask=None):
    """Fused dual-output `(a_bfp8, b_bfp8)` gated move from `xw [B, N, N, 4C]` -> `2x [B, C, N, N]`.

    Interleaves `a` and `b` across cores so all 8 GDDR6 banks on Blackhole stay 100% balanced
    (when `C=128`, `a` lives in banks 0..3 and `b` in banks 4..7). When `mask` (`[B, N, N]` BF16)
    is provided, fuses `a *= mask` via FPU `mul_tiles` before BFP8 packing (zero extra DRAM pass).
    """
    if not eligible_pack_bfp8(xw, slice_c, mask=mask):
        STATS["gated_move_ab_bfp8"][1] += 1
        return None
    dev = xw.device()
    B, N, _, Cw = (int(d) for d in xw.shape)
    out_a = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, slice_c, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    out_b = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, slice_c, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    has_mask = mask is not None
    key = (_dev_key(dev), B, N, slice_c, Cw, True, True, bool(approx_sigmoid), has_mask, g.x, g.y)
    entry = _CACHE_PACK.get(key)
    if entry is None:
        entry = _CACHE_PACK[key] = _build_pack_bfp8(
            xw, [out_a, out_b], B, N, slice_c, Cw,
            gated=True, dual_ab=True, approx_sigmoid=approx_sigmoid, mask=mask,
        )
    rd_args = [
        xw.buffer_address(), a_p_slice // TILE, a_g_slice // TILE,
        b_p_slice // TILE, b_g_slice // TILE,
    ]
    io_tensors = [xw, out_a, out_b]
    if has_mask:
        rd_args.append(mask.buffer_address())
        io_tensors = [xw, mask, out_a, out_b]
    STATS["gated_move_ab_bfp8"][0] += 1
    _dispatch_cached(io_tensors, entry, rd_args, [out_a.buffer_address(), out_b.buffer_address()])
    return out_a, out_b


def trimul_move_fwd_bfp8(x):
    """Fused `permute(x, (0, 3, 1, 2))` packed directly to `bfloat8_b` `[B, C, N, N]` (for bwd `dC`)."""
    if not eligible_pack_bfp8(x, None):
        STATS["move_fwd_bfp8"][1] += 1
        return None
    dev = x.device()
    B, N, _, C = (int(d) for d in x.shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, C, N, N]), ttnn.bfloat8_b, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    g = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), B, N, C, C, False, False, False, g.x, g.y)
    entry = _CACHE_PACK.get(key)
    if entry is None:
        entry = _CACHE_PACK[key] = _build_pack_bfp8(
            x, [out], B, N, C, C, gated=False, dual_ab=False, approx_sigmoid=False
        )
    STATS["move_fwd_bfp8"][0] += 1
    _dispatch_cached([x, out], entry, [x.buffer_address()], [out.buffer_address()])
    return out


# ---------------------------------------------------------------------------
# 4. BFP8/BF16 Inverse Channel Move (`trimul_move_back_bfp8`)
# ---------------------------------------------------------------------------

def _build_move_back_bfp8(x, out, B, C, N, in_bfp8: bool):
    dev = x.device()
    nt, ct = N // TILE, C // TILE
    num_groups = B * nt * nt * ct
    num_cores, grid, core_list = _row_major_split(dev.compute_with_storage_grid_size(), num_groups)

    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, _first, per, cidx in core_list:
        assert per == (num_groups - 1 - cidx) // num_cores + 1
        rd_rt[cx][cy] = [cidx, per, nt, ct, num_cores]
        cp_rt[cx][cy] = [per]
        wr_rt[cx][cy] = [cidx, per, nt, ct, num_cores]

    cbs = [
        _cb(0, 64, x.dtype, grid),            # cb_raw (double-buffered 2 groups)
        _cb(1, 32, ttnn.bfloat16, grid),      # cb_in0 (BRISC NOC0 rows 0..15, double-buffered)
        _cb(2, 32, ttnn.bfloat16, grid),      # cb_in1 (NCRISC NOC1 rows 16..31, double-buffered)
        _cb(16, 64, ttnn.bfloat16, grid),     # cb_out (double-buffered 2 groups)
    ]
    if in_bfp8:
        cbs.append(_cb(24, 64, ttnn.bfloat16, grid))  # cb_stage (double-buffered 2 groups)

    rct = [0, 1] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    wct = [0, 1] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    defs = [("IN_BFP8", "1")] if in_bfp8 else []
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_move_back_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=rct,
        runtime_args=rd_rt, common_runtime_args=[0],
        defines=defs, config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_move_back_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=wct,
        runtime_args=wr_rt, common_runtime_args=[0],
        defines=defs, config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_move_back_bfp8.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=[],
        runtime_args=cp_rt, defines=defs,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
        ),
    )
    sems = _sems(grid, 2)
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def trimul_move_back_bfp8(x):
    """Batched `permute(x, (0, 2, 3, 1))` reading `bfloat8_b` or `bfloat16` `[B, C, N, N]` -> `bfloat16`."""
    if not eligible_move_back_bfp8(x):
        return None
    dev = x.device()
    B, C, N, _ = (int(d) for d in x.shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    in_bfp8 = x.dtype == ttnn.bfloat8_b
    g = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), B, C, N, in_bfp8, g.x, g.y)
    entry = _CACHE_BACK.get(key)
    if entry is None:
        entry = _CACHE_BACK[key] = _build_move_back_bfp8(x, out, B, C, N, in_bfp8)
    STATS["move_back_bfp8"][0] += 1
    _dispatch_cached([x, out], entry, [x.buffer_address()], [out.buffer_address()])
    return out


# ---------------------------------------------------------------------------
# 5. Batched Fused move_back + LayerNorm (`trimul_move_back_ln`)
# ---------------------------------------------------------------------------

def weight_rows(weight, bias, device):
    """Pack 1D LayerNorm `(weight, bias)` into `[32, C]` bf16 tiles (row 0 broadcast), cached per device."""
    key = (id(weight), id(bias), _dev_key(device))
    hit = _WEIGHT_ROWS.get(key)
    if hit is None:
        is_mesh = getattr(device, "get_num_devices", lambda: 1)() > 1
        mm = ttnn.ReplicateTensorToMesh(device) if is_mesh else None
        rows = []
        for w in (weight, bias):
            if isinstance(w, ttnn.Tensor):
                w0 = ttnn.get_device_tensors(w)[0] if is_mesh else w
                v = ttnn.to_torch(w0).reshape(-1).to(torch.bfloat16)
            else:
                v = w.reshape(-1).to(torch.bfloat16)
            t = torch.zeros(TILE, v.numel(), dtype=torch.bfloat16)
            t[0] = v
            kw = {"mesh_mapper": mm} if mm is not None else {}
            rows.append(ttnn.from_torch(
                t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG, **kw,
            ))
        hit = _WEIGHT_ROWS[key] = (rows, weight, bias)
    return hit[0]


def _build_move_back_ln(x, out, gamma, beta, B, C, N, eps, in_bfp8: bool):
    dev = x.device()
    nt, ct = N // TILE, C // TILE
    c_tiles = ct * TILE
    num_units = B * nt * nt
    num_cores, grid, core_list = _row_major_split(dev.compute_with_storage_grid_size(), num_units)

    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, _first, per, cidx in core_list:
        assert per == (num_units - 1 - cidx) // num_cores + 1
        rd_rt[cx][cy] = [cidx, per, num_cores]
        cp_rt[cx][cy] = [cidx, per]
        wr_rt[cx][cy] = [cidx, per, num_cores, cidx & 7]

    bf16, f32 = ttnn.bfloat16, ttnn.float32
    # Double-buffer pillar staging when L1 allows (both C=128 and C=256 fit!)
    work_bytes = (6 * ct) * 2048 + (3 * ct + 3) * 4096
    if in_bfp8:
        raw_depth = 2 if (2 * c_tiles * 1088 + c_tiles * 2048 + work_bytes <= L1_BUDGET) else 1
        stage_depth = 1
    else:
        raw_depth = 0
        stage_depth = 2 if (2 * c_tiles * 2048 + work_bytes <= L1_BUDGET) else 1

    cbs = [
        _cb(1, ct, bf16, grid),               # cb_in0 (even rows from BRISC NOC0)
        _cb(2, ct, bf16, grid),               # cb_gamma (pre-broadcast all 32 rows)
        _cb(3, ct, bf16, grid),               # cb_beta (pre-broadcast all 32 rows)
        _cb(4, 1, bf16, grid),                # cb_scaler (bf16 1/C for fp32 row reduction)
        _cb(5, ct, bf16, grid),               # cb_in1 (odd rows from NCRISC NOC1)
        _cb(6, 1, f32, grid),                 # cb_mean
        _cb(8, 1, f32, grid),                 # cb_rstd
        _cb(9, ct, f32, grid),                # cb_x
        _cb(10, ct, f32, grid),               # cb_xc
        _cb(11, ct, f32, grid),               # cb_tmp
        _cb(16, 2 * ct, bf16, grid),          # cb_out
        _cb(24, stage_depth * c_tiles, bf16, grid),  # cb_stage
    ]
    if in_bfp8:
        cbs.append(_cb(0, raw_depth * c_tiles, ttnn.bfloat8_b, grid))  # cb_raw

    scaler_bf16 = struct.unpack("<I", struct.pack("<f", 1.0 / C))[0] >> 16
    scaler_packed = scaler_bf16 | (scaler_bf16 << 16)
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    rct = [nt, ct, scaler_packed, stage_depth, 0, 1] + acc(x) + acc(gamma) + acc(beta)
    wct = [nt, ct, stage_depth, 0, 1] + acc(out)
    defs = [("IN_BFP8", "1")] if in_bfp8 else []
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_move_back_ln.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=rct,
        runtime_args=rd_rt, common_runtime_args=[0, 0, 0],
        defines=defs, config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_move_back_ln.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=wct,
        runtime_args=wr_rt, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_move_back_ln.cpp"),
        source_type=src, core_ranges=grid, compile_time_args=[ct, eps_bits],
        runtime_args=cp_rt, defines=defs,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
        ),
    )
    sems = _sems(grid, 2)
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def trimul_move_back_ln(x, gamma_row, beta_row, eps: float = 1e-5):
    """Batched fused `layer_norm(permute(x, (0, 2, 3, 1)), gamma, beta, eps)` from BFP8 or BF16."""
    if not eligible_move_back_ln(x):
        return None
    dev = x.device()
    B, C, N, _ = (int(d) for d in x.shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    in_bfp8 = x.dtype == ttnn.bfloat8_b
    g = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), B, C, N, in_bfp8, float(eps), g.x, g.y)
    entry = _CACHE_BACK_LN.get(key)
    if entry is None:
        entry = _CACHE_BACK_LN[key] = _build_move_back_ln(
            x, out, gamma_row, beta_row, B, C, N, eps, in_bfp8
        )
    STATS["move_back_ln"][0] += 1
    _dispatch_cached(
        [x, gamma_row, beta_row, out], entry,
        [x.buffer_address(), gamma_row.buffer_address(), beta_row.buffer_address()],
        [out.buffer_address()],
    )
    return out


# ---------------------------------------------------------------------------
# 6. High-level drop-in contraction helpers (zero overlap with trimul_fused.py)
# ---------------------------------------------------------------------------

def trimul_contraction_fwd(a, b, *, incoming: bool = False,
                           compute_kernel_config=None, out_dtype=None):
    """Drop-in TriMul forward contraction (`A @ B^T` for outgoing, `A^T @ B` for incoming)."""
    return trimul_bmm_fwd(
        a, b, transpose_a=incoming, transpose_b=not incoming,
        compute_kernel_config=compute_kernel_config, out_dtype=out_dtype,
    )


def trimul_contraction_bwd(dc, a, b, *, incoming: bool = False,
                           compute_kernel_config=None, out_dtype=None):
    """Drop-in TriMul backward contraction computing `(dA, dB)` in one fused kernel pass."""
    return trimul_bmm_bwd(
        dc, a, b, incoming=incoming,
        compute_kernel_config=compute_kernel_config, out_dtype=out_dtype,
    )
