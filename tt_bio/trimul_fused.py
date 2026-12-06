"""Batched (B >= 1) fused Tensix channel-move and gated-move kernels for TriangleMultiplication.

Replaces the unfused four-way-split chain in taped TriangleMultiplication at any batch size B >= 1
(in particular mbs=4 `[4, 256, 256, 128]`):
  - `trimul_gated_move`:    `[B, N, N, 4C] -> [B, C, N, N]` computing `permute(p * sigmoid(g), (0, 3, 1, 2))`
  - `trimul_gated_move_bw`: `da [B, C, N, N], xw [B, N, N, 4C] -> (dp, dg)` or packed into `xw.grad_slab()`
  - `trimul_move_back`:     `[B, C, N, N] -> [B, N, N, C]` (`permute(0, 2, 3, 1)`, dual-NOC pipelined)
  - `trimul_move_fwd`:      `[B, N, N, C] -> [B, C, N, N]` (`permute(0, 3, 1, 2)`, VJP of `trimul_move_back`)

All four kernels require tile-aligned `N % 32 == 0`, `C % 32 == 0`, TILE layout, INTERLEAVED DRAM.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from . import core_split, ops
from .envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "trimul_fused"

TILE = 32
FACE = 16
GROUP_TILES = 32
GRAN = 4
_NO_WRAP = 0xFFFFFFFF

_ELEM_BYTES = {ttnn.bfloat16: 2, ttnn.float32: 4}

#: Master switch for batched fused TriangleMultiplication kernels under tape.
FUSED = env_flag("TT_BIO_TRIMUL_FUSED", True)
#: Fuse `g_out` into `in_proj` (`[128 -> 640]`) under tape + `trimul_out_gate` into `grad_slab`,
#: using `trimul_in_proj_gout` so fp32 `dw_2d` gradients slice directly into leaf weights.
FUSED_GOUT = env_flag("TT_BIO_TRIMUL_FUSED_GOUT", True)
#: Write dp and dg directly into `xw.grad_slab()` in `trimul_gated_move_bw` (deletes concat).
PACKED_GRAD = env_flag("TT_BIO_TRIMUL_PACKED_GRAD", True)
#: Dual-NOC stage pipelining in `trimul_move_back`.
BACK_SPLIT = env_flag("TT_BIO_TRIMUL_BACK_SPLIT", False)
#: Fuse `trimul_move_back` + `out_norm` (fwd) and `out_norm_bw` + `trimul_move_fwd` (bwd) under tape.
FUSED_BACK_LN = env_flag("TT_BIO_TRIMUL_FUSED_BACK_LN", True)
#: Fuse `pair_mask` into `trimul_gated_move` + `trimul_gated_move_bw`.
FUSED_MASK = env_flag("TT_BIO_TRIMUL_FUSED_MASK", True)

STATS = {
    "gated_fwd": [0, 0],
    "gated_bw": [0, 0],
    "move_back": [0, 0],
    "move_fwd": [0, 0],
    "out_gate_fwd": [0, 0],
    "out_gate_bw": [0, 0],
    "in_proj_gout": [0, 0],
    "in_proj_gout_pg": [0, 0],
    "back_ln_fwd": [0, 0],
    "back_ln_bw": [0, 0],
}

_CACHE_GATED_FWD: dict = {}
_CACHE_GATED_BW: dict = {}
_CACHE_MOVE_BACK: dict = {}
_CACHE_MOVE_FWD: dict = {}
_CACHE_OUT_GATE_FWD: dict = {}
_CACHE_OUT_GATE_BW: dict = {}
_CACHE_PACK_W: dict = {}
_CACHE_UNPACK_DW: dict = {}
_CACHE_BACK_LN: dict = {}
_CACHE_BACK_LN_BW: dict = {}


def _dev_key(device):
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _row_ranges(start: int, count: int, width: int) -> list:
    """`count` cores in row-major order from linear index `start`, as merged CoreRanges."""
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


def _split(device, num_groups: int):
    grid = device.compute_with_storage_grid_size()
    w, h = int(grid.x), int(grid.y)
    num_cores, n1, w1, w2 = core_split.units_per_core(num_groups, w * h)
    crs = ttnn.CoreRangeSet
    return (
        num_cores,
        crs(_row_ranges(0, num_cores, w)),
        crs(_row_ranges(0, n1, w)),
        crs(_row_ranges(n1, num_cores - n1, w)),
        w1,
        w2,
    )


def _iter_cores(cg1, work1: int, cg2, work2: int):
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cy in range(cr.start.y, cr.end.y + 1):
                for cx in range(cr.start.x, cr.end.x + 1):
                    yield cx, cy, per_core


def _cb(idx: int, depth: int, dtype, core_grid):
    tile_bytes = TILE * TILE * _ELEM_BYTES[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
    return ttnn.CBDescriptor(total_size=depth * tile_bytes, core_ranges=core_grid, format_descriptors=[fmt])


def _walk_blocked(block: int, per_core: int):
    return block, 1, _NO_WRAP, 0


# ---------------------------------------------------------------------------
# Eligibility gates
# ---------------------------------------------------------------------------

def _mask_ok(mask, B: int, N: int) -> bool:
    if mask is None:
        return True
    if getattr(mask, "requires_grad", False):
        return False
    mv = mask.value if hasattr(mask, "value") else mask
    ms = [int(d) for d in mv.shape]
    return (
        ms == [B, N, N]
        and mv.dtype == ttnn.bfloat16
        and mv.layout == ttnn.TILE_LAYOUT
        and mv.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def eligible_gated_move(xw, slice_c: int, memory_config, mask=None) -> bool:
    if not FUSED:
        return False
    if ops.declines_under_tape("trimul_gated_move", xw):
        return False
    s = [int(d) for d in xw.shape]
    ok = (
        len(s) == 4 and s[0] >= 1 and s[1] == s[2]
        and s[1] >= TILE and s[1] % TILE == 0
        and slice_c >= TILE and slice_c % TILE == 0
        and s[3] >= 4 * slice_c and s[3] % TILE == 0
        and xw.dtype == ttnn.bfloat16
        and xw.layout == ttnn.TILE_LAYOUT
        and xw.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
        and _mask_ok(mask, s[0], s[1])
    )
    if not ok:
        STATS["gated_fwd"][1] += 1
    return ok


def eligible_gated_move_bw(da, xw, mask=None) -> bool:
    if not FUSED:
        return False
    sd, sx = [int(d) for d in da.shape], [int(d) for d in xw.shape]
    ok = (
        len(sd) == 4 and len(sx) == 4
        and sd[0] >= 1 and sd[0] == sx[0]
        and sd[2] == sd[3] and sx[1] == sd[2] and sx[2] == sd[2]
        and sd[2] >= TILE and sd[2] % TILE == 0
        and sd[1] >= TILE and sd[1] % TILE == 0
        and sx[3] >= TILE and sx[3] % TILE == 0
        and xw.dtype == ttnn.bfloat16
        and da.dtype in _ELEM_BYTES
        and da.layout == ttnn.TILE_LAYOUT and xw.layout == ttnn.TILE_LAYOUT
        and da.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and xw.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and _mask_ok(mask, sd[0], sd[2])
    )
    if not ok:
        STATS["gated_bw"][1] += 1
    return ok


def eligible_move_back(x, memory_config) -> bool:
    if not FUSED:
        return False
    if ops.declines_under_tape("trimul_move_back", x):
        return False
    s = [int(d) for d in x.shape]
    ok = (
        len(s) == 4 and s[0] >= 1 and s[2] == s[3]
        and s[2] >= TILE and s[2] % TILE == 0
        and s[1] >= TILE and s[1] % TILE == 0
        and x.dtype in _ELEM_BYTES
        and x.layout == ttnn.TILE_LAYOUT
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
    )
    if not ok:
        STATS["move_back"][1] += 1
    return ok


def eligible_move_fwd(x, memory_config) -> bool:
    if not FUSED:
        return False
    s = [int(d) for d in x.shape]
    ok = (
        len(s) == 4 and s[0] >= 1 and s[1] == s[2]
        and s[1] >= TILE and s[1] % TILE == 0
        and s[3] >= TILE and s[3] % TILE == 0
        and x.dtype in _ELEM_BYTES
        and x.layout == ttnn.TILE_LAYOUT
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
    )
    if not ok:
        STATS["move_fwd"][1] += 1
    return ok


# ---------------------------------------------------------------------------
# 1. Batched gated channel move: [B, N, N, 4C] -> [B, C, N, N]
# ---------------------------------------------------------------------------

def _build_gated_move(xw, out, device, reader_ct, writer_ct, has_mask: bool):
    B, N, _, Cw = (int(d) for d in xw.shape)
    C = int(out.shape[1])
    Nt, Ct, Ctw = N // TILE, C // TILE, Cw // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    P_CB, G_CB, SIG_CB, MASK_CB, MSCRATCH_CB, OUT_CB, STAGE_CB = 0, 1, 2, 3, 4, 16, 24
    cbs = [
        _cb(P_CB, GRAN, ttnn.bfloat16, core_grid),
        _cb(G_CB, GRAN, ttnn.bfloat16, core_grid),
        _cb(SIG_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(OUT_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
        _cb(STAGE_CB, 8, ttnn.bfloat16, core_grid),
    ]
    if has_mask:
        cbs += [
            _cb(MASK_CB, GRAN, ttnn.bfloat16, core_grid),
            _cb(MSCRATCH_CB, 1, ttnn.bfloat16, core_grid),
        ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        first, stride, hi, lo = _walk_blocked(block, per_core)
        reader_rt[cx][cy] = [first, per_core, Nt, Ct, Ctw, stride, hi, lo]
        compute_rt[cx][cy] = [per_core * GROUP_TILES]
        writer_rt[cx][cy] = [first, per_core, Nt, Ct, stride, hi, lo]
        block += per_core
    assert block == num_groups

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_gated_move.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_gated_move.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_gated_move.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[P_CB, G_CB, SIG_CB, OUT_CB, GRAN, 1 if has_mask else 0, MASK_CB],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=False,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


@ops.fused_kernel("trimul_gated_move")
def trimul_gated_move(xw, p_slice: int, g_slice: int, slice_c: int, memory_config=None, mask=None):
    """`permute(p * sigmoid(g) * mask, (0, 3, 1, 2))` for batched `[B, N, N, 4C]` -> `[B, C, N, N]`."""
    device = xw.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    B, N = int(xw.shape[0]), int(xw.shape[1])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, slice_c, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    has_mask = mask is not None
    reader_ct = [1 if has_mask else 0]
    reader_ct.extend(ttnn.TensorAccessorArgs(xw).get_compile_time_args())
    reader_ct.extend(ttnn.TensorAccessorArgs(mask if has_mask else xw).get_compile_time_args())
    writer_ct = [2, 16, TILE, TILE, FACE, FACE, 24]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), B, N, slice_c, int(xw.shape[3]), has_mask, g.x, g.y,
           tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_GATED_FWD.get(key)
    if entry is None:
        entry = _CACHE_GATED_FWD[key] = _build_gated_move(xw, out, device, reader_ct, writer_ct, has_mask)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [
        xw.buffer_address(), p_slice // TILE, g_slice // TILE,
        mask.buffer_address() if has_mask else 0,
    ]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["gated_fwd"][0] += 1
    ttnn.generic_op([xw, mask, out] if has_mask else [xw, out], pd)
    return out


# ---------------------------------------------------------------------------
# 2. Batched gated channel move BACKWARD: da [B, C, N, N], xw [B, N, N, 4C] -> dp, dg (or grad_slab)
# ---------------------------------------------------------------------------

def _build_gated_move_bw(da, xw, device, reader_ct, writer_ct, packed: bool, has_mask: bool):
    B, C, N, _ = (int(d) for d in da.shape)
    Nt, Ct, Ctw = N // TILE, C // TILE, int(xw.shape[3]) // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    IN_CB, P_CB, G_CB, MASK_CB, MSCRATCH_CB, ONES_CB, DP_CB, DG_CB, STAGE_CB = (
        0, 1, 2, 3, 4, 5, 16, 17, 24
    )
    in_depth = 16
    cbs = [
        _cb(IN_CB, in_depth, da.dtype, core_grid),
        _cb(STAGE_CB, GROUP_TILES, da.dtype, core_grid),
        _cb(P_CB, in_depth, ttnn.bfloat16, core_grid),
        _cb(G_CB, in_depth, ttnn.bfloat16, core_grid),
        _cb(DP_CB, GROUP_TILES, ttnn.bfloat16, core_grid),
        _cb(DG_CB, GROUP_TILES, ttnn.bfloat16, core_grid),
    ]
    if has_mask:
        cbs += [
            _cb(ONES_CB, 1, ttnn.bfloat16, core_grid),
            _cb(MASK_CB, in_depth, ttnn.bfloat16, core_grid),
            _cb(MSCRATCH_CB, 1, ttnn.bfloat16, core_grid),
        ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        reader_rt[cx][cy] = [block, per_core, Nt, Ct, Ctw]
        compute_rt[cx][cy] = [per_core * GROUP_TILES]
        writer_rt[cx][cy] = [block, per_core, Nt, Ct, Ctw]
        block += per_core
    assert block == num_groups

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_gated_move_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0, 0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_gated_move_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
        defines=[("PACKED_GRAD", "1")] if packed else [],
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_gated_move_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[
            IN_CB, P_CB, G_CB, DP_CB, DG_CB,
            1 if da.dtype == ttnn.float32 else 0,
            1 if has_mask else 0, MASK_CB, ONES_CB,
        ],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def trimul_gated_move_bw(da, xw, p_slice: int, g_slice: int, out=None, mask=None):
    """VJP of `trimul_gated_move(xw, p_slice, g_slice, C, mask=mask)` at `da [B, C, N, N]`."""
    device = da.device()
    B, C, N = int(da.shape[0]), int(da.shape[1]), int(da.shape[2])
    if out is not None:
        dp = dg = out
    else:
        dp, dg = (
            ttnn.allocate_tensor_on_device(
                ttnn.Shape([B, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
            )
            for _ in range(2)
        )
    has_mask = mask is not None
    reader_ct = [_ELEM_BYTES[da.dtype], 24, 0, 1, 2, TILE, TILE, FACE, FACE,
                 1 if has_mask else 0, 3, 4, 5]
    for t in (da, xw, mask if has_mask else xw):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [16, 17]
    for t in (dp, dg):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), B, C, N, int(xw.shape[3]), da.dtype, has_mask, g.x, g.y,
           tuple(reader_ct), tuple(writer_ct), out is not None)
    entry = _CACHE_GATED_BW.get(key)
    if entry is None:
        entry = _CACHE_GATED_BW[key] = _build_gated_move_bw(
            da, xw, device, reader_ct, writer_ct, packed=out is not None, has_mask=has_mask
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [
        da.buffer_address(), xw.buffer_address(), p_slice // TILE, g_slice // TILE,
        mask.buffer_address() if has_mask else 0,
    ]
    writer.common_runtime_args = [
        p_slice // TILE, g_slice // TILE,
        dp.buffer_address(), dg.buffer_address(),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["gated_bw"][0] += 1
    tensors = [da, xw] + ([mask] if has_mask else []) + ([dp] if out is not None else [dp, dg])
    ttnn.generic_op(tensors, pd)
    return dp, dg


# ---------------------------------------------------------------------------
# 3. Batched inverse channel move: [B, C, N, N] -> [B, N, N, C]
# ---------------------------------------------------------------------------

def _build_move_back(x, out, device, reader_ct, writer_ct, split_noc: bool):
    B, C, N, _ = (int(d) for d in x.shape)
    Nt, Ct = N // TILE, C // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    IN_CB, OUT_CB, STAGE_CB = 0, 16, 24
    c_gran = 8 if x.dtype == ttnn.bfloat16 else GRAN
    cbs = [
        _cb(IN_CB, 2 * c_gran, x.dtype, core_grid),
        _cb(OUT_CB, GROUP_TILES * 2, out.dtype, core_grid),
        _cb(STAGE_CB, GROUP_TILES * (2 if split_noc else 1), x.dtype, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        first, stride, hi, lo = _walk_blocked(block, per_core)
        reader_rt[cx][cy] = [first, per_core, Nt, Ct, stride, hi, lo]
        compute_rt[cx][cy] = [per_core * GROUP_TILES]
        writer_rt[cx][cy] = [first, per_core, Nt, Ct, stride, hi, lo]
        block += per_core
    assert block == num_groups

    defs = [("RPB_SPLIT", "1")] if split_noc else []
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_move_back.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
        defines=defs,
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_move_back.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0, 0, 0] if split_noc else [0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
        defines=defs,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_transpose_wh.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[IN_CB, OUT_CB, c_gran],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=(x.dtype == ttnn.float32),
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


@ops.fused_kernel("trimul_move_back")
def trimul_move_back(x, memory_config=None):
    """`permute(x, (0, 2, 3, 1))` for batched `[B, C, N, N]` -> `[B, N, N, C]`."""
    device = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    B, C, N = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, N, N, C]), x.dtype, ttnn.TILE_LAYOUT, device, mc
    )
    split_noc = BACK_SPLIT and x.dtype == ttnn.bfloat16
    eb = _ELEM_BYTES[x.dtype]
    reader_ct = [eb, 24, 0, TILE, TILE, FACE, FACE]
    reader_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = [eb, 16, TILE, TILE]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    if split_noc:
        writer_ct.append(24)
        writer_ct.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), B, C, N, x.dtype, split_noc, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_MOVE_BACK.get(key)
    if entry is None:
        entry = _CACHE_MOVE_BACK[key] = _build_move_back(x, out, device, reader_ct, writer_ct, split_noc)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address()]
    writer.common_runtime_args = (
        [out.buffer_address(), C // TILE, 0, x.buffer_address()]
        if split_noc else [out.buffer_address(), C // TILE, 0]
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["move_back"][0] += 1
    ttnn.generic_op([x, out], pd)
    return out


# ---------------------------------------------------------------------------
# 4. Batched plain forward channel move: [B, N, N, C] -> [B, C, N, N]
# ---------------------------------------------------------------------------

def _build_move_fwd(x, out, device, reader_ct, writer_ct):
    B, N, _, C = (int(d) for d in x.shape)
    Nt, Ct = N // TILE, C // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    IN_CB, OUT_CB, STAGE_CB = 0, 16, 24
    c_gran = 8 if x.dtype == ttnn.bfloat16 else GRAN
    cbs = [
        _cb(IN_CB, 16, x.dtype, core_grid),
        _cb(OUT_CB, GROUP_TILES * 2, out.dtype, core_grid),
        _cb(STAGE_CB, 8, out.dtype, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        first, stride, hi, lo = _walk_blocked(block, per_core)
        reader_rt[cx][cy] = [first, per_core, Nt, Ct, stride, hi, lo]
        compute_rt[cx][cy] = [per_core * GROUP_TILES]
        writer_rt[cx][cy] = [first, per_core, Nt, Ct, stride, hi, lo]
        block += per_core
    assert block == num_groups

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_move_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_gated_move.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_transpose_wh.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[IN_CB, OUT_CB, c_gran],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=(x.dtype == ttnn.float32),
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def trimul_move_fwd(x, memory_config=None):
    """`permute(x, (0, 3, 1, 2))` for batched `[B, N, N, C]` -> `[B, C, N, N]` (raw / VJP)."""
    device = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    B, N, _, C = (int(d) for d in x.shape)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, C, N, N]), x.dtype, ttnn.TILE_LAYOUT, device, mc
    )
    eb = _ELEM_BYTES[x.dtype]
    reader_ct = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = [eb, 16, TILE, TILE, FACE, FACE, 24]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), B, N, C, x.dtype, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_MOVE_FWD.get(key)
    if entry is None:
        entry = _CACHE_MOVE_FWD[key] = _build_move_fwd(x, out, device, reader_ct, writer_ct)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address()]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["move_fwd"][0] += 1
    ttnn.generic_op([x, out], pd)
    return out


# ---------------------------------------------------------------------------
# 5. Fused output gate reading g_out directly from wide [B, N, N, Cw] xw
# ---------------------------------------------------------------------------

def eligible_out_gate(p_out, xw, g_off: int) -> bool:
    if not (FUSED and FUSED_GOUT):
        return False
    if ops.declines_under_tape("trimul_out_gate", p_out, xw):
        return False
    sp, sx = [int(d) for d in p_out.shape], [int(d) for d in xw.shape]
    ok = (
        len(sp) == 4 and len(sx) == 4
        and sp[:3] == sx[:3]
        and sp[1] % TILE == 0 and sp[2] % TILE == 0
        and sp[3] >= TILE and sp[3] % TILE == 0
        and sx[3] % TILE == 0 and g_off % TILE == 0
        and g_off + sp[3] <= sx[3]
        and p_out.dtype == ttnn.bfloat16 and xw.dtype == ttnn.bfloat16
        and p_out.layout == ttnn.TILE_LAYOUT and xw.layout == ttnn.TILE_LAYOUT
        and p_out.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and xw.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )
    if not ok:
        STATS["out_gate_fwd"][1] += 1
    return ok


def eligible_out_gate_bw(d, p_out, xw, g_off: int) -> bool:
    if not (FUSED and FUSED_GOUT):
        return False
    sd, sp, sx = ([int(v) for v in t.shape] for t in (d, p_out, xw))
    ok = (
        len(sd) == 4 and sd == sp and sp[:3] == sx[:3]
        and sp[1] % TILE == 0 and sp[2] % TILE == 0
        and sp[3] >= TILE and sp[3] % TILE == 0
        and sx[3] % TILE == 0 and g_off % TILE == 0
        and g_off + sp[3] <= sx[3]
        and d.dtype in _ELEM_BYTES
        and p_out.dtype == ttnn.bfloat16 and xw.dtype == ttnn.bfloat16
        and all(t.layout == ttnn.TILE_LAYOUT
                and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                for t in (d, p_out, xw))
    )
    if not ok:
        STATS["out_gate_bw"][1] += 1
    return ok


def _build_out_gate(p_out, xw, out, device, reader_ct, writer_ct):
    B, H, W, C = (int(d) for d in p_out.shape)
    Ct, Ctw = C // TILE, int(xw.shape[3]) // TILE
    total_tiles = B * H * (W // TILE) * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, total_tiles)

    P_CB, G_CB, OUT_CB = 0, 1, 16
    cbs = [
        _cb(P_CB, 16, ttnn.bfloat16, core_grid),
        _cb(G_CB, 16, ttnn.bfloat16, core_grid),
        _cb(OUT_CB, 16, ttnn.bfloat16, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tile_off = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        reader_rt[cx][cy] = [tile_off, per_core]
        compute_rt[cx][cy] = [per_core]
        writer_rt[cx][cy] = [tile_off, per_core, Ct, Ctw]
        tile_off += per_core
    assert tile_off == total_tiles

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[P_CB, G_CB, OUT_CB, GRAN],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=False,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


@ops.fused_kernel("trimul_out_gate")
def trimul_out_gate(p_out, xw, g_off: int):
    """`p_out * sigmoid(xw[..., g_off:g_off+C])` without slicing `xw`."""
    device = p_out.device()
    out = ttnn.allocate_tensor_on_device(
        p_out.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    reader_ct = list(ttnn.TensorAccessorArgs(p_out).get_compile_time_args())
    writer_ct = []
    for t in (out, xw):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), tuple(int(d) for d in p_out.shape), int(xw.shape[3]),
           g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_OUT_GATE_FWD.get(key)
    if entry is None:
        entry = _CACHE_OUT_GATE_FWD[key] = _build_out_gate(p_out, xw, out, device, reader_ct, writer_ct)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [p_out.buffer_address()]
    writer.common_runtime_args = [out.buffer_address(), xw.buffer_address(), g_off // TILE]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["out_gate_fwd"][0] += 1
    ttnn.generic_op([p_out, xw, out], pd)
    return out


def _build_out_gate_bw(d, p_out, xw, dp, dg, device, reader_ct, writer_ct, packed: bool):
    B, H, W, C = (int(v) for v in p_out.shape)
    Ct, Ctw = C // TILE, int(xw.shape[3]) // TILE
    Ctw_out = Ctw if packed else Ct
    total_tiles = B * H * (W // TILE) * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, total_tiles)

    D_CB, P_CB, G_CB, DP_CB, DG_CB = 0, 1, 2, 16, 17
    cbs = [
        _cb(D_CB, 16, d.dtype, core_grid),
        _cb(P_CB, 16, ttnn.bfloat16, core_grid),
        _cb(G_CB, 16, ttnn.bfloat16, core_grid),
        _cb(DP_CB, 16, ttnn.bfloat16, core_grid),
        _cb(DG_CB, 16, ttnn.bfloat16, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tile_off = 0
    for cx, cy, per_core in _iter_cores(cg1, work1, cg2, work2):
        reader_rt[cx][cy] = [tile_off, per_core, Ct, Ctw]
        compute_rt[cx][cy] = [per_core]
        writer_rt[cx][cy] = [tile_off, per_core, Ct, Ctw_out]
        tile_off += per_core
    assert tile_off == total_tiles

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_out_gate_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_out_gate_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_out_gate_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[D_CB, P_CB, G_CB, DP_CB, DG_CB, 1 if d.dtype == ttnn.float32 else 0],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def trimul_out_gate_bw(d, p_out, xw, g_off: int, out_dg_slab=None):
    """VJP of `trimul_out_gate(p_out, xw, g_off)`: returns `(dp_out, dg_out)` or writes `dg_out` into `out_dg_slab`."""
    device = p_out.device()
    dp = ttnn.allocate_tensor_on_device(
        p_out.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    packed = out_dg_slab is not None
    dg = out_dg_slab if packed else ttnn.allocate_tensor_on_device(
        p_out.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    reader_ct = []
    for t in (d, p_out, xw):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = []
    for t in (dp, dg):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), tuple(int(v) for v in p_out.shape), int(xw.shape[3]), d.dtype, packed,
           g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_OUT_GATE_BW.get(key)
    if entry is None:
        entry = _CACHE_OUT_GATE_BW[key] = _build_out_gate_bw(
            d, p_out, xw, dp, dg, device, reader_ct, writer_ct, packed
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [
        d.buffer_address(), p_out.buffer_address(), xw.buffer_address(), g_off // TILE
    ]
    writer.common_runtime_args = [
        dp.buffer_address(), dg.buffer_address(), (g_off // TILE) if packed else 0
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["out_gate_bw"][0] += 1
    ttnn.generic_op([d, p_out, xw, dp, dg], pd)
    return dp, dg


# ---------------------------------------------------------------------------
# 6. Fused [gp_in | g_out] projection preserving fp32 leaf weight gradients
# ---------------------------------------------------------------------------

def eligible_in_proj_gout(x, w_gp, w_gout) -> bool:
    if not (FUSED and FUSED_GOUT):
        return False
    if ops.declines_under_tape("trimul_in_proj_gout", x, w_gp, w_gout):
        return False
    return True


@ops.fused_kernel("trimul_in_proj_gout")
def trimul_in_proj_gout(x, w_gp, w_gout, ckc, memory_config, dtype=None):
    """Fused `x @ [w_gp | w_gout]` keeping `w_gp` and `w_gout` as direct leaf parents under tape."""
    from .tenstorrent import _in_proj_matmul
    w_cat = ttnn.concat([w_gp, w_gout], dim=-1)
    out = _in_proj_matmul(x, w_cat, ckc, memory_config, None, dtype=dtype)
    ttnn.deallocate(w_cat)
    STATS["in_proj_gout"][0] += 1
    return out


# ---------------------------------------------------------------------------
# 7. Fused [p_in, g_in, g_out] pack/unpack + direct leaf projection
# ---------------------------------------------------------------------------

def _build_pack_w(p_in, g_in, g_out, out, device, reader_ct, writer_ct, bank_split: int):
    K = int(p_in.shape[0])
    H = int(p_in.shape[1]) // 2
    Cz = int(g_out.shape[1])
    Kt, Ht, Czt = K // TILE, H // TILE, Cz // TILE
    total_tiles = Kt * (4 * Ht + Czt)
    _, core_grid, cg1, cg2, work1, work2 = _split(device, total_tiles)
    cbs = [_cb(0, 8, p_in.dtype, core_grid)]
    rr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    off = 0
    for cx, cy, per in _iter_cores(cg1, work1, cg2, work2):
        rr[cx][cy] = [off, per, Ht, Czt, bank_split]
        wr[cx][cy] = [off, per]
        off += per
    assert off == total_tiles
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_pack_in_proj_w.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_pack_in_proj_w.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, writer], "cbs": cbs}


def pack_in_proj_weights(p_in, g_in, g_out, bank_split: bool):
    """Pack `(p_in [K, 2H], g_in [K, 2H], g_out [K, Cz]) -> w_cat [K, 4H + Cz]` in one op."""
    device = p_in.device()
    K = int(p_in.shape[0])
    H = int(p_in.shape[1]) // 2
    Cz = int(g_out.shape[1])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([K, 4 * H + Cz]), p_in.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    reader_ct = []
    for t in (p_in, g_in, g_out):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    bs = 1 if bank_split else 0
    key = (_dev_key(device), K, H, Cz, p_in.dtype, bs, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_PACK_W.get(key)
    if entry is None:
        entry = _CACHE_PACK_W[key] = _build_pack_w(p_in, g_in, g_out, out, device, reader_ct, writer_ct, bs)
    reader, writer = entry["kernels"]
    reader.common_runtime_args = [p_in.buffer_address(), g_in.buffer_address(), g_out.buffer_address()]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([p_in, g_in, g_out, out], pd)
    return out


def _build_unpack_dw(db, dp_in, dg_in, dg_out, device, reader_ct, writer_ct, bank_split: int):
    K = int(dp_in.shape[0])
    H = int(dp_in.shape[1]) // 2
    Cz = int(dg_out.shape[1])
    Kt, Ht, Czt = K // TILE, H // TILE, Cz // TILE
    total_tiles = Kt * (4 * Ht + Czt)
    _, core_grid, cg1, cg2, work1, work2 = _split(device, total_tiles)
    cbs = [_cb(0, 8, db.dtype, core_grid)]
    rr, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    off = 0
    for cx, cy, per in _iter_cores(cg1, work1, cg2, work2):
        rr[cx][cy] = [off, per]
        wr[cx][cy] = [off, per, Ht, Czt, bank_split]
        off += per
    assert off == total_tiles
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_unpack_in_proj_dw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_unpack_in_proj_dw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, writer], "cbs": cbs}


def unpack_in_proj_dw(db, H: int, Cz: int, bank_split: bool):
    """Unpack `db [K, 4H + Cz]` -> `(dp_in [K, 2H], dg_in [K, 2H], dg_out [K, Cz])` in one op."""
    device = db.device()
    K = int(db.shape[0])
    dt = db.dtype
    dp_in = ttnn.allocate_tensor_on_device(
        ttnn.Shape([K, 2 * H]), dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    dg_in = ttnn.allocate_tensor_on_device(
        ttnn.Shape([K, 2 * H]), dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    dg_out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([K, Cz]), dt, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    reader_ct = list(ttnn.TensorAccessorArgs(db).get_compile_time_args())
    writer_ct = []
    for t in (dp_in, dg_in, dg_out):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    bs = 1 if bank_split else 0
    key = (_dev_key(device), K, H, Cz, dt, bs, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_UNPACK_DW.get(key)
    if entry is None:
        entry = _CACHE_UNPACK_DW[key] = _build_unpack_dw(
            db, dp_in, dg_in, dg_out, device, reader_ct, writer_ct, bs
        )
    reader, writer = entry["kernels"]
    reader.common_runtime_args = [db.buffer_address()]
    writer.common_runtime_args = [dp_in.buffer_address(), dg_in.buffer_address(), dg_out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([db, dp_in, dg_in, dg_out], pd)
    return dp_in, dg_in, dg_out


def eligible_in_proj_gout_pg(x, p_in, g_in, g_out) -> bool:
    if not (FUSED and FUSED_GOUT):
        return False
    if ops.declines_under_tape("trimul_in_proj_gout_pg", x, p_in, g_in, g_out):
        return False
    sp, sg, so = ([int(d) for d in t.shape] for t in (p_in, g_in, g_out))
    return (
        len(sp) == 2 and len(sg) == 2 and len(so) == 2
        and sp == sg and sp[0] == so[0]
        and sp[0] >= TILE and sp[0] % TILE == 0
        and sp[1] >= 2 * TILE and sp[1] % (2 * TILE) == 0
        and so[1] >= TILE and so[1] % TILE == 0
        and p_in.dtype == ttnn.bfloat16 and g_in.dtype == ttnn.bfloat16 and g_out.dtype == ttnn.bfloat16
        and all(t.layout == ttnn.TILE_LAYOUT
                and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                for t in (p_in, g_in, g_out))
    )


@ops.fused_kernel("trimul_in_proj_gout_pg")
def trimul_in_proj_gout_pg(x, p_in, g_in, g_out, bank_split: bool, ckc, memory_config, dtype=None):
    """Fused `x @ pack(p_in, g_in, g_out)` keeping all 3 weights as direct fp32-accumulated leaves."""
    from .tenstorrent import _in_proj_matmul
    w_cat = pack_in_proj_weights(p_in, g_in, g_out, bank_split)
    out = _in_proj_matmul(x, w_cat, ckc, memory_config, None, dtype=dtype)
    ttnn.deallocate(w_cat)
    STATS["in_proj_gout_pg"][0] += 1
    return out


# ---------------------------------------------------------------------------
# 8. Batched fused move_back + out_norm (fwd) and out_norm_bw + move_fwd (bwd)
# ---------------------------------------------------------------------------

def _cb_paged(idx: int, depth: int, dtype, core_grid, page_size: int):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)
    return ttnn.CBDescriptor(total_size=depth * page_size, core_ranges=core_grid, format_descriptors=[fmt])


def _ln_scaler_bits(C: int, eps: float):
    p2 = 1 << (C.bit_length() - 1)
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    mean_fix = 0 if p2 == C else struct.unpack("<I", struct.pack("<f", p2 / C))[0]
    p2_bits = struct.unpack("<I", struct.pack("<f", float(p2)))[0]
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    return scaler, mean_fix, p2_bits, eps_bits


def eligible_back_ln(x, gamma, beta, memory_config) -> bool:
    if not (FUSED and FUSED_BACK_LN):
        return False
    if gamma is None or beta is None:
        return False
    if ops.declines_under_tape("trimul_back_ln", x, gamma, beta):
        return False
    s = [int(d) for d in x.shape]
    gs, bs = [int(d) for d in gamma.shape], [int(d) for d in beta.shape]
    ok = (
        len(s) == 4 and s[0] >= 1 and s[2] == s[3]
        and s[2] >= TILE and s[2] % TILE == 0
        and TILE <= s[1] <= 256 and s[1] % TILE == 0
        and gs[-1] == s[1] and all(d == 1 for d in gs[:-1])
        and bs[-1] == s[1] and all(d == 1 for d in bs[:-1])
        and x.dtype == ttnn.bfloat16 and gamma.dtype == ttnn.bfloat16 and beta.dtype == ttnn.bfloat16
        and all(t.layout == ttnn.TILE_LAYOUT
                and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                for t in (x, gamma, beta))
        and memory_config.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and memory_config.buffer_type == ttnn.BufferType.DRAM
    )
    if not ok:
        STATS["back_ln_fwd"][1] += 1
    return ok


def eligible_back_ln_bw(dy, x, gamma) -> bool:
    if not (FUSED and FUSED_BACK_LN):
        return False
    if gamma is None:
        return False
    sd, sx, sg = ([int(d) for d in t.shape] for t in (dy, x, gamma))
    ok = (
        len(sd) == 4 and len(sx) == 4
        and sx[0] >= 1 and sd == [sx[0], sx[2], sx[3], sx[1]]
        and sx[2] == sx[3] and sx[2] >= TILE and sx[2] % TILE == 0
        and TILE <= sx[1] <= 256 and sx[1] % TILE == 0
        and sg[-1] == sx[1] and all(d == 1 for d in sg[:-1])
        and dy.dtype == ttnn.bfloat16 and x.dtype == ttnn.bfloat16 and gamma.dtype == ttnn.bfloat16
        and all(t.layout == ttnn.TILE_LAYOUT
                and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
                for t in (dy, x, gamma))
    )
    if not ok:
        STATS["back_ln_bw"][1] += 1
    return ok


def _build_back_ln(x, gamma, beta, out, eps: float, device, reader_ct, writer_ct):
    B, C, N, _ = (int(d) for d in x.shape)
    Nt, Ct = N // TILE, C // TILE
    units = B * Nt * Nt * 2
    _, core_grid, cg1, cg2, work1, work2 = _split(device, units)
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    stage_bytes = C * 1024
    stage_depth = reader_ct[6]
    cbs = [
        _cb(0, 4 * Ct, bf16, core_grid),
        _cb(1, 4 * Ct, bf16, core_grid),
        _cb(2, Ct, bf16, core_grid),
        _cb(3, Ct, bf16, core_grid),
        _cb(4, 1, bf16, core_grid),
        _cb(5, 1, f32, core_grid),
        _cb(6, 1, f32, core_grid),
        _cb(7, 1, f32, core_grid),
        _cb(8, 1, f32, core_grid),
        _cb(9, Ct, f32, core_grid),
        _cb(10, Ct, f32, core_grid),
        _cb(11, Ct, f32, core_grid),
        _cb(16, 4 * Ct, bf16, core_grid),
        _cb_paged(24, stage_depth, bf16, core_grid, stage_bytes),
    ]
    _, mean_fix, _, _ = _ln_scaler_bits(C, eps)
    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for cx, cy, per in _iter_cores(cg1, work1, cg2, work2):
        rr[cx][cy] = [first, per]
        wr[cx][cy] = [first, per]
        cr[cx][cy] = [per * 16]
        first += per
    assert first == units
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_back_ln.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_back_ln.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    brisc_rows = reader_ct[5]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_back_ln.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[Ct, mean_fix, brisc_rows],
        runtime_args=cr,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


_BACK_LN_BRISC_ROWS = 8
_BACK_LN_WRITER_NOC_WRITE = 1


@ops.fused_kernel("trimul_back_ln")
def trimul_back_ln(x, gamma, beta, eps: float = 1e-5, memory_config=None):
    """Fused `layer_norm(permute(x, (0, 2, 3, 1)), gamma, beta, eps)` for `[B, C, N, N]` -> `[B, N, N, C]`."""
    device = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    B, C, N = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    Nt, Ct = N // TILE, C // TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, N, N, C]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    scaler, _, _, eps_bits = _ln_scaler_bits(C, eps)
    stage_depth = 2 if C * 1024 * 2 <= 512 * 1024 else 1
    reader_ct = [B, Nt, Ct, scaler, eps_bits, _BACK_LN_BRISC_ROWS, stage_depth]
    for t in (x, gamma, beta):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [B, Nt, Ct, _BACK_LN_BRISC_ROWS, _BACK_LN_WRITER_NOC_WRITE] + list(
        ttnn.TensorAccessorArgs(out).get_compile_time_args()
    )
    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), B, C, N, float(eps), g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_BACK_LN.get(key)
    if entry is None:
        entry = _CACHE_BACK_LN[key] = _build_back_ln(
            x, gamma, beta, out, eps, device, reader_ct, writer_ct
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), gamma.buffer_address(), beta.buffer_address()]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["back_ln_fwd"][0] += 1
    ttnn.generic_op([x, gamma, beta, out], pd)
    return out


def _build_back_ln_bw(dy, x, gamma, out, dg, db, eps: float, device, reader_ct, writer_ct, do_w: bool):
    B, C, N, _ = (int(d) for d in x.shape)
    Nt, Ct = N // TILE, C // TILE
    units = B * Nt * Nt * 2
    _, core_grid, cg1, cg2, work1, work2 = _split(device, units)
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    stage_x_bytes = C * 1024
    stage_slots = reader_ct[4]
    g_sz = device.compute_with_storage_grid_size()
    is_bh = (g_sz.x > 8 or g_sz.y > 8)
    out_mult = 2 if Ct <= (8 if is_bh else 4) else 1
    cbs = [
        _cb(0, 2 * Ct, bf16, core_grid),
        _cb(1, 2 * Ct, bf16, core_grid),
        _cb(2, Ct, bf16, core_grid),
        _cb(3, 1, bf16, core_grid),
        _cb(4, 1, f32, core_grid),
        _cb(5, 1, f32, core_grid),
        _cb(6, Ct, f32, core_grid),
        _cb(7, Ct, f32, core_grid),
        _cb(8, 1, f32, core_grid),
        _cb(9, 1, f32, core_grid),
        _cb(10, Ct, f32, core_grid),
        _cb(12, 1, f32, core_grid),
        _cb(13, 1, f32, core_grid),
        _cb(15, Ct, bf16, core_grid),
        _cb(16, out_mult * 16 * Ct, bf16, core_grid),
        _cb_paged(24, stage_slots, bf16, core_grid, stage_x_bytes),
        _cb_paged(25, 16, bf16, core_grid, 1024),
    ]
    sems = []
    if do_w:
        cbs += [
            _cb(17, 2 * Ct, f32, core_grid),
            _cb(18, 2 * Ct, f32, core_grid),
            _cb(20, Ct, f32, core_grid),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=core_grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=core_grid, initial_value=0),
        ]
    _, mean_fix, p2_bits, _ = _ln_scaler_bits(C, eps)
    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    active = list(_iter_cores(cg1, work1, cg2, work2))

    if do_w:
        by_y = {}
        for cx, cy, per in active:
            by_y.setdefault(cy, []).append((cx, cy, per))
        ys = sorted(by_y.keys())
        row_leaders = {}
        for cy in ys:
            by_y[cy].sort(key=lambda t: t[0])
            row_leaders[cy] = by_y[cy][0][0]
        root_core = (row_leaders[ys[0]], ys[0])
        noc_cache = {}

        def _noc_xy(cx: int, cy: int):
            p = noc_cache.get((cx, cy))
            if p is None:
                c = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                p = noc_cache[(cx, cy)] = (int(c.x), int(c.y))
            return p

        raw_w = []
        first = 0
        for cx, cy, per in active:
            rr[cx][cy] = [first, per]
            is_row_leader = (cx == row_leaders[cy])
            is_root = (cx == root_core[0] and cy == root_core[1])
            role = 2 if is_root else (1 if is_row_leader else 0)
            if role == 0:
                px, py = _noc_xy(row_leaders[cy], cy)
                rank = [t[0] for t in by_y[cy]].index(cx)
                wargs = [first, per, 0, px, py, rank, 0, 0]
                red_stages = 0
            elif role == 1:
                px, py = _noc_xy(root_core[0], root_core[1])
                rank = ys.index(cy)
                row_peers = [(tx, ty) for tx, ty, _ in by_y[cy][1:]]
                wargs = [first, per, 1, px, py, rank, len(row_peers), 0]
                for tx, ty in row_peers:
                    wargs.extend(_noc_xy(tx, ty))
                red_stages = 1 if row_peers else 0
            else:
                row_peers = [(tx, ty) for tx, ty, _ in by_y[cy][1:]]
                col_peers = [(row_leaders[y2], y2) for y2 in ys[1:]]
                wargs = [first, per, 2, 0, 0, 0, len(row_peers), len(col_peers)]
                for tx, ty in row_peers:
                    wargs.extend(_noc_xy(tx, ty))
                for tx, ty in col_peers:
                    wargs.extend(_noc_xy(tx, ty))
                red_stages = (1 if row_peers else 0) + (1 if col_peers else 0)
            raw_w.append((cx, cy, wargs))
            cr[cx][cy] = [per * 16, red_stages]
            first += per
        max_wargs = max(len(w) for _, _, w in raw_w)
        for cx, cy, wargs in raw_w:
            wr[cx][cy] = wargs + [0] * (max_wargs - len(wargs))
    else:
        first = 0
        for cx, cy, per in active:
            rr[cx][cy] = [first, per]
            wr[cx][cy] = [first, per]
            cr[cx][cy] = [per * 16, 0]
            first += per
    assert first == units

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
    )
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_back_ln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_back_ln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_back_ln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[Ct, 1 if do_w else 0, mean_fix, p2_bits],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def trimul_back_ln_bw(dy, x, gamma, eps: float = 1e-5, do_weights: bool = True):
    """VJP of `trimul_back_ln`: returns `(dx [B, C, N, N], dgamma [1, C] | None, dbeta [1, C] | None)`."""
    device = x.device()
    B, C, N = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
    Nt, Ct = N // TILE, C // TILE
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, C, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    dg = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        if do_weights
        else None
    )
    db = (
        ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )
        if do_weights
        else None
    )
    g = device.compute_with_storage_grid_size()
    is_bh = (g.x > 8 or g.y > 8)
    scaler, _, _, eps_bits = _ln_scaler_bits(C, eps)
    stage_slots = 2 if (C * 1024 * 2 <= 512 * 1024 and Ct <= (8 if is_bh else 4)) else 1
    reader_ct = [Nt, Ct, scaler, eps_bits, stage_slots]
    for t in (x, dy, gamma):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [Nt, Ct, 1 if do_weights else 0]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(dg if do_weights else out).get_compile_time_args())
    writer_ct.extend(ttnn.TensorAccessorArgs(db if do_weights else out).get_compile_time_args())
    key = (_dev_key(device), B, C, N, float(eps), bool(do_weights), g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_BACK_LN_BW.get(key)
    if entry is None:
        entry = _CACHE_BACK_LN_BW[key] = _build_back_ln_bw(
            dy, x, gamma, out, dg, db, eps, device, reader_ct, writer_ct, do_weights
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), dy.buffer_address(), gamma.buffer_address()]
    writer.common_runtime_args = [
        out.buffer_address(),
        dg.buffer_address() if do_weights else 0,
        db.buffer_address() if do_weights else 0,
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    STATS["back_ln_bw"][0] += 1
    ttnn.generic_op([x, dy, gamma, out] + ([dg, db] if do_weights else []), pd)
    if not do_weights:
        return out, None, None
    return out, dg, db

