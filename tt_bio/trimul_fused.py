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
BACK_SPLIT = env_flag("TT_BIO_TRIMUL_BACK_SPLIT", True)

STATS = {
    "gated_fwd": [0, 0],
    "gated_bw": [0, 0],
    "move_back": [0, 0],
    "move_fwd": [0, 0],
    "out_gate_fwd": [0, 0],
    "out_gate_bw": [0, 0],
    "in_proj_gout": [0, 0],
}

_CACHE_GATED_FWD: dict = {}
_CACHE_GATED_BW: dict = {}
_CACHE_MOVE_BACK: dict = {}
_CACHE_MOVE_FWD: dict = {}
_CACHE_OUT_GATE_FWD: dict = {}
_CACHE_OUT_GATE_BW: dict = {}


def _split(device, num_groups: int):
    grid = device.compute_with_storage_grid_size()
    return core_split.split_work_to_cores(grid, num_groups)


def _cb(idx: int, depth: int, dtype, core_grid):
    tile_bytes = TILE * TILE * _ELEM_BYTES[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
    return ttnn.CBDescriptor(total_size=depth * tile_bytes, core_ranges=core_grid, format_descriptors=[fmt])


def _walk_blocked(block: int, per_core: int):
    return block, 1, _NO_WRAP, 0


# ---------------------------------------------------------------------------
# Eligibility gates
# ---------------------------------------------------------------------------

def eligible_gated_move(xw, slice_c: int, memory_config) -> bool:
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
    )
    if not ok:
        STATS["gated_fwd"][1] += 1
    return ok


def eligible_gated_move_bw(da, xw) -> bool:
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

def _build_gated_move(xw, out, device, reader_ct, writer_ct):
    B, N, _, Cw = (int(d) for d in xw.shape)
    C = int(out.shape[1])
    Nt, Ct, Ctw = N // TILE, C // TILE, Cw // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    P_CB, G_CB, SIG_CB, OUT_CB, STAGE_CB = 0, 1, 2, 16, 24
    cbs = [
        _cb(P_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(G_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(SIG_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(OUT_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
        _cb(STAGE_CB, 8, ttnn.bfloat16, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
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
        common_runtime_args=[0, 0, 0],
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
        compile_time_args=[P_CB, G_CB, SIG_CB, OUT_CB, GRAN],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=False,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


@ops.fused_kernel("trimul_gated_move")
def trimul_gated_move(xw, p_slice: int, g_slice: int, slice_c: int, memory_config=None):
    """`permute(p * sigmoid(g), (0, 3, 1, 2))` for batched `[B, N, N, 4C]` -> `[B, C, N, N]`."""
    device = xw.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    B, N = int(xw.shape[0]), int(xw.shape[1])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([B, slice_c, N, N]), ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc
    )
    reader_ct = list(ttnn.TensorAccessorArgs(xw).get_compile_time_args())
    writer_ct = [2, 16, TILE, TILE, FACE, FACE, 24]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (device.id(), B, N, slice_c, int(xw.shape[3]), g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_GATED_FWD.get(key)
    if entry is None:
        entry = _CACHE_GATED_FWD[key] = _build_gated_move(xw, out, device, reader_ct, writer_ct)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [xw.buffer_address(), p_slice // TILE, g_slice // TILE]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["gated_fwd"][0] += 1
    ttnn.generic_op([xw, out], pd)
    return out


# ---------------------------------------------------------------------------
# 2. Batched gated channel move BACKWARD: da [B, C, N, N], xw [B, N, N, 4C] -> dp, dg (or grad_slab)
# ---------------------------------------------------------------------------

def _build_gated_move_bw(da, xw, device, reader_ct, writer_ct, packed: bool):
    B, C, N, _ = (int(d) for d in da.shape)
    Nt, Ct, Ctw = N // TILE, C // TILE, int(xw.shape[3]) // TILE
    num_groups = B * Nt * Nt * Ct
    _, core_grid, cg1, cg2, work1, work2 = _split(device, num_groups)

    IN_CB, P_CB, G_CB, DP_CB, DG_CB, STAGE_CB = 0, 1, 2, 16, 17, 24
    cbs = [
        _cb(IN_CB, 8, da.dtype, core_grid),
        _cb(STAGE_CB, GROUP_TILES, da.dtype, core_grid),
        _cb(P_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
        _cb(G_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
        _cb(DP_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
        _cb(DG_CB, GROUP_TILES * 2, ttnn.bfloat16, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    block = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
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
        common_runtime_args=[0, 0, 0, 0],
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
        compile_time_args=[IN_CB, P_CB, G_CB, DP_CB, DG_CB, 1 if da.dtype == ttnn.float32 else 0],
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def trimul_gated_move_bw(da, xw, p_slice: int, g_slice: int, out=None):
    """VJP of `trimul_gated_move(xw, p_slice, g_slice, C)` at `da [B, C, N, N]`."""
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
    reader_ct = [_ELEM_BYTES[da.dtype], 24, 0, 1, 2, TILE, TILE, FACE, FACE]
    for t in (da, xw):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [16, 17]
    for t in (dp, dg):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (device.id(), B, C, N, int(xw.shape[3]), da.dtype, g.x, g.y,
           tuple(reader_ct), tuple(writer_ct), out is not None)
    entry = _CACHE_GATED_BW.get(key)
    if entry is None:
        entry = _CACHE_GATED_BW[key] = _build_gated_move_bw(
            da, xw, device, reader_ct, writer_ct, packed=out is not None
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [da.buffer_address(), xw.buffer_address(), p_slice // TILE, g_slice // TILE]
    writer.common_runtime_args = [
        p_slice // TILE, g_slice // TILE,
        dp.buffer_address(), dg.buffer_address(),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS["gated_bw"][0] += 1
    ttnn.generic_op([da, xw, dp] if out is not None else [da, xw, dp, dg], pd)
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
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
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
    key = (device.id(), B, C, N, x.dtype, split_noc, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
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
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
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
    key = (device.id(), B, N, C, x.dtype, g.x, g.y, tuple(reader_ct), tuple(writer_ct))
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

    P_CB, G_CB, SIG_CB, OUT_CB = 0, 1, 2, 16
    cbs = [
        _cb(P_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(G_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(SIG_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(OUT_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
    ]
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tile_off = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    reader_rt[cx][cy] = [tile_off, per_core, Ct, Ctw]
                    compute_rt[cx][cy] = [per_core]
                    writer_rt[cx][cy] = [tile_off, per_core]
                    tile_off += per_core
    assert tile_off == total_tiles

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_out_gate.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[P_CB, G_CB, SIG_CB, OUT_CB, GRAN],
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
    reader_ct = []
    for t in (p_out, xw):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    g = device.compute_with_storage_grid_size()
    key = (device.id(), tuple(int(d) for d in p_out.shape), int(xw.shape[3]),
           g.x, g.y, tuple(reader_ct), tuple(writer_ct))
    entry = _CACHE_OUT_GATE_FWD.get(key)
    if entry is None:
        entry = _CACHE_OUT_GATE_FWD[key] = _build_out_gate(p_out, xw, out, device, reader_ct, writer_ct)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [p_out.buffer_address(), xw.buffer_address(), g_off // TILE]
    writer.common_runtime_args = [out.buffer_address()]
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
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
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
    key = (device.id(), tuple(int(v) for v in p_out.shape), int(xw.shape[3]), d.dtype, packed,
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

