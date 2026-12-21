"""Fused RMS-AdaLN forward and backward kernels for RFD4 DiT blocks.

Forward (`rms_adaln`): computes `rms_norm(x, eps) * sigmoid(g_pre) + beta` in one Tensix program
(replaces `rms_norm` + `multiply(SIGMOID)` + `add`, eliminating DRAM round-trips for `xn` and `prod`).

Backward (`rms_adaln_bw`): computes `(dx, dg_pre)` in one Tensix program (replaces `gate_bw` + `lnbw`,
eliminating the DRAM round-trip for `dxn`, with `dbeta = dout` directly on the tape).

Blackhole 12x10 optimizations:
  - Dynamic P-way row splitting across the full 12x10 grid when `rh < gx * gy` (e.g. `P=3` -> 96 cores
    on `mbs=4` `[4, 256, 768]`, `P=6` -> 48 cores on `mbs=1` `[1, 256, 768]`) using lightweight 1-tile
    L1 semaphore reduction on NCRISC (NOC1) overlapped with DRAM streaming.
  - Systolic `matmul_tiles` row reduction (`~8x` faster than GAPOOL `reduce_tile`, fills all 32 cols).
  - Full-sync 8-tile fp32 DEST (`dst_full_sync_en=True`) fusing epilogues in-DEST with zero intermediate
    L1 CB spills (`cb_s`/`cb_prod` eliminated) and bank-staggered DRAM reads/writes.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import core_split as _cs
from . import mm_generic as MG
from . import ops as _ops
from .envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "rms_adaln"
TILE = 32
BLK = 4
_MAX_KT = 32
_NUM_CBS = 64

#: Enable fused `rms_adaln` + `rms_adaln_bw` in taped RFD4 `AdaptiveNorm`.
RMS_ADALN_FUSED = env_flag("TT_BIO_RMS_ADALN_FUSED", True)

#: (fwd_served, fwd_declined, bw_served, bw_declined)
STATS = [0, 0, 0, 0]

_FWD_CACHE: dict = {}
_BW_CACHE: dict = {}
ADDR_WRITE_MODE = None


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _scaler_and_fix(k_dim: int) -> tuple[int, int]:
    """Exact bf16 power-of-two scaler (1/p2 packed twice) and fp32 mean_fix (p2/K or 0)."""
    p2 = 1 << (k_dim.bit_length() - 1)
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    scaler = (inv << 16) | inv
    mean_fix = 0 if p2 == k_dim else _bits(p2 / k_dim)
    return scaler, mean_fix


def _dev_key(dev):
    """Hashable cache key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(dev, "get_device_ids", None)
    if callable(get_ids):
        return ("mesh", tuple(int(i) for i in get_ids()))
    did = getattr(dev, "id", None)
    return ("dev", int(did())) if callable(did) else ("id", id(dev))


def _cb(idx: int, grid, tiles: int, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid, format_descriptors=[fmt])


def _set_addr_mode(pd, n_r: int = 3):
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = [0xABCD1234] + [0] * (n_r - 1)
        pd.kernels[0].common_runtime_args = probe
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == 0xABCD1234 else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = [0] * n_r


def _core_plan(dev, rh: int):
    """Legacy 1-core-per-row column-major plan (kept for unit test compatibility)."""
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = min(rh, gx * gy)
    grid = ttnn.CoreRangeSet(_cs.column_ranges(0, ncores, gy))
    base, extra = divmod(rh, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    r0 = 0
    for i in range(ncores):
        cx, cy = divmod(i, gy)
        nr = base + (i < extra)
        rd[cx][cy] = [r0, nr]
        cp[cx][cy] = [nr]
        wr[cx][cy] = [r0, nr]
        r0 += nr
    return grid, rd, cp, wr


def _choose_row_split(rh: int, kt: int, total_cores: int) -> int:
    """Choose P (cores cooperating on one tile-row) maximizing BH grid saturation with kt_local >= 4."""
    if rh >= total_cores or kt < 8:
        return 1
    max_p = min(8, total_cores // rh, kt // 4)
    for p in range(max_p, 1, -1):
        if kt % p == 0:
            return p
    return 1


def _row_major_grid(gx: int, ncores: int):
    full, rem = divmod(ncores, gx)
    ranges = []
    if full:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    return ttnn.CoreRangeSet(ranges)


def _row_split_plan(dev, rh: int, kt: int):
    """Row-major grid plan supporting P-way intra-row reduction across Blackhole 12x10 cores."""
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    total_cores = gx * gy
    p_ways = _choose_row_split(rh, kt, total_cores)
    kt_local = kt // p_ways
    ncores = rh * p_ways if p_ways > 1 else min(rh, total_cores)
    grid = _row_major_grid(gx, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()

    if p_ways == 1:
        base, extra = divmod(rh, ncores)
        r0 = 0
        for i in range(ncores):
            cx, cy = i % gx, i // gx
            nr = base + (i < extra)
            bshift = (i & 7) % kt_local
            rd[cx][cy] = [r0, nr, 0, 0, bshift]
            cp[cx][cy] = [nr, 0]
            wr[cx][cy] = [r0, nr, 0, bshift]
            r0 += nr
        return grid, rd, cp, wr, p_ways, kt_local

    # P > 1: every row r gets P contiguous cores [r*P .. r*P + P - 1]; each core handles nr = 1 row.
    phys = [dev.worker_core_from_logical_core(ttnn.CoreCoord(i % gx, i // gx)) for i in range(ncores)]
    for r in range(rh):
        lead_i = r * p_ways
        lead_p = phys[lead_i]
        worker_coords = []
        for q in range(1, p_ways):
            wp = phys[lead_i + q]
            worker_coords.extend([int(wp.x), int(wp.y)])
        for p in range(p_ways):
            i = lead_i + p
            cx, cy = i % gx, i // gx
            k_start = p * kt_local
            bshift = (i & 7) % kt_local
            if p == 0:
                rd[cx][cy] = [r, 1, k_start, 0, bshift] + worker_coords
            else:
                pad = [0] * (len(worker_coords) - 2)
                rd[cx][cy] = [r, 1, k_start, p, bshift, int(lead_p.x), int(lead_p.y)] + pad
            cp[cx][cy] = [1, p]
            wr[cx][cy] = [r, 1, k_start, bshift]
    return grid, rd, cp, wr, p_ways, kt_local


def eligible_fwd(x, g_pre, beta) -> bool:
    if not RMS_ADALN_FUSED or _ops.declines_under_tape("rms_adaln"):
        return False
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
           for t in (x, g_pre, beta)):
        return False
    shape = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    if (tuple(g_pre.shape) != tuple(shape) or tuple(beta.shape) != tuple(shape)
            or shape[-1] != pad[-1] or pad[-1] % TILE or pad[-2] % TILE):
        return False
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    return 1 <= kt <= _MAX_KT and rh >= 1


def eligible_bw(d, x, g_pre) -> bool:
    if not RMS_ADALN_FUSED:
        return False
    if (d.dtype not in (ttnn.bfloat16, ttnn.float32)
            or x.dtype != ttnn.bfloat16 or g_pre.dtype != ttnn.bfloat16):
        return False
    if any(t.layout != ttnn.TILE_LAYOUT or t.is_sharded() for t in (d, x, g_pre)):
        return False
    shape = [int(d_) for d_ in x.shape]
    pad = [int(d_) for d_ in x.padded_shape]
    if (tuple(d.shape) != tuple(shape) or tuple(g_pre.shape) != tuple(shape)
            or shape[-1] != pad[-1] or pad[-1] % TILE or pad[-2] % TILE):
        return False
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    return 1 <= kt <= _MAX_KT and rh >= 1


def eligible_fwd_packed(x, gb) -> bool:
    if not RMS_ADALN_FUSED or _ops.declines_under_tape("rms_adaln"):
        return False
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
           for t in (x, gb)):
        return False
    shape = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    gshape = [int(d) for d in gb.shape]
    gpad = [int(d) for d in gb.padded_shape]
    if (gshape[:-1] != shape[:-1] or gshape[-1] != 2 * shape[-1]
            or shape[-1] != pad[-1] or gshape[-1] != gpad[-1]
            or pad[-1] % TILE or pad[-2] % TILE):
        return False
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    return 1 <= kt <= _MAX_KT and rh >= 1


def eligible_fwd_bcast(x, gb, col_off: int = 0) -> bool:
    if not RMS_ADALN_FUSED or _ops.declines_under_tape("rms_adaln"):
        return False
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
           for t in (x, gb)):
        return False
    shape = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    gpad = [int(d) for d in gb.padded_shape]
    if (len(shape) < 2 or shape[-1] != pad[-1] or pad[-1] % TILE or pad[-2] % TILE
            or gpad[-1] % TILE or gpad[-2] % TILE):
        return False
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    total_wt = gpad[-1] // TILE
    return 1 <= kt <= _MAX_KT and rh >= 1 and 0 <= col_off and col_off + 2 * kt <= total_wt


def eligible_fwd_bcast_sep(x, all_g, all_b, col_off: int = 0) -> bool:
    if not RMS_ADALN_FUSED or _ops.declines_under_tape("rms_adaln"):
        return False
    if any(t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
           for t in (x, all_g, all_b)):
        return False
    shape = [int(d) for d in x.shape]
    pad = [int(d) for d in x.padded_shape]
    gpad = [int(d) for d in all_g.padded_shape]
    bpad = [int(d) for d in all_b.padded_shape]
    if (len(shape) < 2 or shape[-1] != pad[-1] or pad[-1] % TILE or pad[-2] % TILE
            or gpad != bpad or gpad[-1] % TILE or gpad[-2] % TILE):
        return False
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    total_wt = gpad[-1] // TILE
    return 1 <= kt <= _MAX_KT and rh >= 1 and 0 <= col_off and col_off + kt <= total_wt


def _build_fwd(x, g_pre, beta, out, rh: int, kt: int, eps: float, *, packed: bool = False,
               bcast: bool = False, bcast_sep: bool = False, pre_sigmoid: bool = False,
               post_rms: bool = False):
    dev = x.device()
    grid, rd, cp, wr, p_ways, kt_local = _row_split_plan(dev, rh, kt)
    blk = math.gcd(BLK, kt_local)
    blk2 = 2 if (pre_sigmoid and kt_local % 2 == 0) else 1
    full_sync = bool(blk2 > 1)
    scaler, mean_fix = _scaler_and_fix(kt * TILE)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    n_common_r = 8 if (bcast or bcast_sep) else 3
    if bcast_sep:
        defines = [("BCAST_GB", "1"), ("BCAST_GB_SEP", "1")]
    elif bcast:
        defines = [("BCAST_GB", "1")]
    elif packed:
        defines = [("PACKED_GB", "1")]
    else:
        defines = []
    if post_rms:
        defines.append(("RMS_ADALN_POST_RMS", "1"))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, kt_local, p_ways, scaler] + acc(x) + acc(g_pre) + acc(beta),
        runtime_args=rd, common_runtime_args=[0] * n_common_r,
        defines=defines,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, kt_local, blk] + acc(out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=full_sync,
    )
    if p_ways > 1:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[6] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_partial
        modes[7] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_peer_in
        cfg.unpack_to_dest_mode = modes

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt_local, p_ways, mean_fix, _bits(eps), blk, blk2],
        runtime_args=cp,
        defines=([("RMS_ADALN_PRE_SIGMOID", "1")] if pre_sigmoid else [])
        + ([("RMS_ADALN_POST_RMS", "1")] if post_rms else []),
        config=cfg,
    )
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(0, grid, kt_local, bf16),   # cb_x
        _cb(1, grid, kt_local, bf16),   # cb_g
        _cb(2, grid, kt_local, bf16),   # cb_b
        _cb(3, grid, 1, bf16),          # cb_scaler (1/p2)
        _cb(4, grid, kt_local, f32),    # cb_sq
        _cb(5, grid, 1, f32),           # cb_rstd (all 32 cols filled)
        _cb(16, grid, 2 * blk, out.dtype),  # cb_out
    ]
    if post_rms:
        cbs.append(_cb(9, grid, kt_local, bf16))  # cb_mid: the adaln output, before the second rms
    sems = []
    if p_ways > 1:
        cbs += [
            _cb(6, grid, 1, f32),           # cb_partial
            _cb(7, grid, p_ways - 1, f32),  # cb_peer_in
            _cb(8, grid, 1, f32),           # cb_bcast_out
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
        ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd, n_common_r)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def _build_bw(x, d, g_pre, dx, dg, rh: int, kt: int, eps: float):
    dev = x.device()
    grid, rd, cp, wr, p_ways, kt_local = _row_split_plan(dev, rh, kt)
    blk = math.gcd(BLK, kt_local)
    blk2 = 1
    blk4 = 2 if kt_local % 2 == 0 else 1
    scaler, mean_fix = _scaler_and_fix(kt * TILE)
    d_is_fp32 = int(d.dtype == ttnn.float32)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, kt_local, p_ways, scaler] + acc(x) + acc(d) + acc(g_pre),
        runtime_args=rd, common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, kt_local, blk4, blk] + acc(dx) + acc(dg),
        runtime_args=wr, common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi3,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    if d_is_fp32 or p_ways > 1:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if d_is_fp32:
            modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_d
        if p_ways > 1:
            modes[9] = ttnn.UnpackToDestMode.UnpackToDestFp32   # cb_partial
            modes[10] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_peer_in1
            modes[11] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_peer_in2
        cfg.unpack_to_dest_mode = modes

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt_local, p_ways, mean_fix, _bits(eps), blk, blk2, d_is_fp32, blk4],
        runtime_args=cp, config=cfg,
    )
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(0, grid, kt_local, bf16),     # cb_x
        _cb(1, grid, kt_local, d.dtype),  # cb_d
        _cb(2, grid, kt_local, bf16),     # cb_g
        _cb(3, grid, 1, bf16),            # cb_scaler
        _cb(4, grid, 1, f32),             # cb_rstd (all 32 cols filled)
        _cb(5, grid, 1, f32),             # cb_dot_rstd (all 32 cols filled)
        _cb(6, grid, kt_local, f32),      # cb_norm
        _cb(7, grid, kt_local, f32),      # cb_dxn
        _cb(8, grid, kt_local, f32),      # cb_tmp
        _cb(16, grid, 2 * blk4, bf16),    # cb_dx
        _cb(17, grid, 2 * blk, bf16),     # cb_dg
    ]
    sems = []
    if p_ways > 1:
        cbs += [
            _cb(9, grid, 1, f32),            # cb_partial
            _cb(10, grid, p_ways - 1, f32),  # cb_peer_in1 (rstd reduce)
            _cb(11, grid, p_ways - 1, f32),  # cb_peer_in2 (dot reduce)
            _cb(12, grid, 1, f32),           # cb_bcast_out
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
        ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


@_ops.fused_kernel("rms_adaln")
def rms_adaln(x, g_pre, beta, eps: float = 1e-5, *, pre_sigmoid: bool = False, memory_config=None):
    """`rms_norm(x, eps) * (g_pre if pre_sigmoid else sigmoid(g_pre)) + beta` in one Tensix program, or None."""
    if not eligible_fwd(x, g_pre, beta):
        STATS[1] += 1
        return None
    pad = [int(d) for d in x.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    mc = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
    key = (bool(pre_sigmoid), _dev_key(dev), rh, kt, float(eps), gs.x, gs.y,
           x.memory_config().buffer_type, g_pre.memory_config().buffer_type,
           beta.memory_config().buffer_type, mc.buffer_type)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(x, g_pre, beta, out, rh, kt, eps, pre_sigmoid=pre_sigmoid)
        _FWD_CACHE[key] = entry
    common_r = [x.buffer_address(), g_pre.buffer_address(), beta.buffer_address()]
    common_w = [out.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x, g_pre, beta, out], pd)
    STATS[0] += 1
    return out


@_ops.fused_kernel("rms_adaln_packed")
def rms_adaln_packed(x, gb, eps: float = 1e-5):
    """`rms_norm(x, eps) * sigmoid(gb[..., :C]) + gb[..., C:]` in one Tensix program."""
    if not eligible_fwd_packed(x, gb):
        STATS[1] += 1
        return None
    pad = [int(d) for d in x.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    key = ("packed", _dev_key(dev), rh, kt, float(eps), gs.x, gs.y,
           x.memory_config().buffer_type, gb.memory_config().buffer_type)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(x, gb, gb, out, rh, kt, eps, packed=True)
        _FWD_CACHE[key] = entry
    common_r = [x.buffer_address(), gb.buffer_address(), gb.buffer_address()]
    common_w = [out.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x, gb, out], pd)
    STATS[0] += 1
    return out


@_ops.fused_kernel("rms_adaln_bcast")
def rms_adaln_bcast(x, gb, eps: float = 1e-5, *, row_base: int = 0, row_stride: int = 1, col_off: int = 0):
    """`rms_norm(x, eps) * sigmoid(g) + beta` reading tile-broadcast `(g, beta)` from packed `gb`."""
    if not eligible_fwd_bcast(x, gb, col_off=col_off):
        STATS[1] += 1
        return None
    pad = [int(d) for d in x.padded_shape]
    gpad = [int(d) for d in gb.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    nt_rows = pad[-2] // TILE
    total_wt = gpad[-1] // TILE
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    key = ("bcast", _dev_key(dev), rh, kt, float(eps), gs.x, gs.y,
           x.memory_config().buffer_type, gb.memory_config().buffer_type)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(x, gb, gb, out, rh, kt, eps, bcast=True)
        _FWD_CACHE[key] = entry
    common_r = [
        x.buffer_address(), gb.buffer_address(), gb.buffer_address(),
        int(row_base), int(row_stride), int(total_wt), int(col_off), int(nt_rows),
    ]
    common_w = [out.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x, gb, out], pd)
    STATS[0] += 1
    return out


@_ops.fused_kernel("rms_adaln_bcast_sep")
def rms_adaln_bcast_sep(x, all_g, all_b, eps: float = 1e-5, *, row_base: int = 0, row_stride: int = 1,
                        col_off: int = 0, pre_sigmoid: bool = True, post_rms: bool = False, out_dtype=None):
    """`rms_norm(x, eps) * (all_g if pre_sigmoid else sigmoid(all_g)) + all_b` with tile-broadcast.
    `post_rms=True` applies a second, unweighted `rms_norm(., eps)` to that bf16 result in L1 before
    writing it, so a following weighted norm can fold its weight into the next matmul."""
    if not eligible_fwd_bcast_sep(x, all_g, all_b, col_off=col_off):
        STATS[1] += 1
        return None
    od = out_dtype or ttnn.bfloat16
    if od not in (ttnn.bfloat16, ttnn.bfloat8_b):
        STATS[1] += 1
        return None
    pad = [int(d) for d in x.padded_shape]
    gpad = [int(d) for d in all_g.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    nt_rows = pad[-2] // TILE
    total_wt = gpad[-1] // TILE
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    key = ("bcast_sep", bool(pre_sigmoid), bool(post_rms), od, _dev_key(dev), rh, kt, float(eps), gs.x, gs.y,
           x.memory_config().buffer_type, all_g.memory_config().buffer_type,
           all_b.memory_config().buffer_type)
    out = ttnn.allocate_tensor_on_device(x.shape, od, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(x, all_g, all_b, out, rh, kt, eps, bcast_sep=True, pre_sigmoid=pre_sigmoid,
                           post_rms=post_rms)
        _FWD_CACHE[key] = entry
    common_r = [
        x.buffer_address(), all_g.buffer_address(), all_b.buffer_address(),
        int(row_base), int(row_stride), int(total_wt), int(col_off), int(nt_rows),
    ]
    common_w = [out.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x, all_g, all_b, out], pd)
    STATS[0] += 1
    return out


def rms_adaln_bw(d, x, g_pre, eps: float = 1e-5):
    """`(dx, dg_pre)` for `rms_adaln(x, g_pre, beta, eps)` at cotangent `d`."""
    if not eligible_bw(d, x, g_pre):
        STATS[3] += 1
        return None
    pad = [int(v) for v in x.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    key = (_dev_key(dev), rh, kt, d.dtype, float(eps), gs.x, gs.y,
           x.memory_config().buffer_type, d.memory_config().buffer_type,
           g_pre.memory_config().buffer_type)
    dx = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    dg = ttnn.allocate_tensor_on_device(g_pre.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    entry = _BW_CACHE.get(key)
    if entry is None:
        entry = _build_bw(x, d, g_pre, dx, dg, rh, kt, eps)
        _BW_CACHE[key] = entry
    common_r = [x.buffer_address(), d.buffer_address(), g_pre.buffer_address()]
    common_w = [dx.buffer_address(), dg.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([x, d, g_pre, dx, dg], pd)
    STATS[2] += 1
    return dx, dg
