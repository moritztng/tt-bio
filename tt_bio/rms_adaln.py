"""Fused RMS-AdaLN forward and backward kernels for RFD4 DiT blocks.

Forward (`rms_adaln`): computes `rms_norm(x, eps) * sigmoid(g_pre) + beta` in one Tensix program
(replaces `rms_norm` + `multiply(SIGMOID)` + `add`, eliminating DRAM round-trips for `xn` and `prod`).

Backward (`rms_adaln_bw`): computes `(dx, dg_pre)` in one Tensix program (replaces `gate_bw` + `lnbw`,
eliminating the DRAM round-trip for `dxn`, with `dbeta = dout` directly on the tape).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops as _ops
from .envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "rms_adaln"
TILE = 32
BLK = 4
_NUM_CBS = 64
_MAX_KT = 64

#: Enable fused `rms_adaln` + `rms_adaln_bw` in taped RFD4 `AdaptiveNorm`.
#: Default False until masked-protein consensus divergence is fixed.
RMS_ADALN_FUSED = env_flag("TT_BIO_RMS_ADALN_FUSED", False)

#: (fwd_served, fwd_declined, bw_served, bw_declined)
STATS = [0, 0, 0, 0]

_FWD_CACHE: dict = {}
_BW_CACHE: dict = {}
ADDR_WRITE_MODE = None


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(idx: int, grid, tiles: int, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid, format_descriptors=[fmt])


def _set_addr_mode(pd):
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe, 0, 0]
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )


def _core_plan(dev, rh: int):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    ncores = min(rh, gx * gy)
    cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    base, extra = divmod(rh, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    r0 = 0
    for i, c in enumerate(cores):
        nr = base + (i < extra)
        rd[c.x][c.y] = [r0, nr]
        cp[c.x][c.y] = [nr]
        wr[c.x][c.y] = [r0, nr]
        r0 += nr
    return grid, rd, cp, wr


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


def _build_fwd(x, g_pre, beta, out, rh: int, kt: int, eps: float):
    dev = x.device()
    blk = math.gcd(BLK, kt)
    grid, rd, cp, wr = _core_plan(dev, rh)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, blk] + acc(x) + acc(g_pre) + acc(beta),
        runtime_args=rd, common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, blk] + acc(out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, _bits(1.0 / (kt * TILE)), _bits(eps), blk],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        ),
    )
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(0, grid, kt, bf16),        # cb_x
        _cb(1, grid, 2 * blk, bf16),   # cb_g
        _cb(2, grid, 2 * blk, bf16),   # cb_b
        _cb(3, grid, 1, bf16),         # cb_scaler
        _cb(4, grid, kt, f32),         # cb_sq
        _cb(5, grid, 1, f32),          # cb_rstd
        _cb(16, grid, 2 * blk, bf16),  # cb_out
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _build_bw(x, d, g_pre, dx, dg, rh: int, kt: int, eps: float):
    dev = x.device()
    blk = math.gcd(BLK, kt)
    grid, rd, cp, wr = _core_plan(dev, rh)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt] + acc(x) + acc(d) + acc(g_pre),
        runtime_args=rd, common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, blk] + acc(dx) + acc(dg),
        runtime_args=wr, common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
    )
    if d.dtype == ttnn.float32:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32  # cb_d
        cfg.unpack_to_dest_mode = modes

    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, _bits(1.0 / (kt * TILE)), _bits(eps), blk],
        runtime_args=cp, config=cfg,
    )
    bf16, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [
        _cb(0, grid, kt, bf16),        # cb_x
        _cb(1, grid, kt, d.dtype),     # cb_d
        _cb(2, grid, kt, bf16),        # cb_g
        _cb(3, grid, 1, bf16),         # cb_scaler
        _cb(4, grid, 1, f32),          # cb_rstd
        _cb(5, grid, 1, f32),          # cb_dot
        _cb(6, grid, kt, f32),         # cb_norm
        _cb(7, grid, kt, f32),         # cb_dxn
        _cb(8, grid, kt, f32),         # cb_tmp
        _cb(16, grid, 2 * blk, bf16),  # cb_dx
        _cb(17, grid, 2 * blk, bf16),  # cb_dg
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


@_ops.fused_kernel("rms_adaln")
def rms_adaln(x, g_pre, beta, eps: float = 1e-5):
    """`rms_norm(x, eps) * sigmoid(g_pre) + beta` in one Tensix program, or None on decline."""
    if not eligible_fwd(x, g_pre, beta):
        STATS[1] += 1
        return None
    pad = [int(d) for d in x.padded_shape]
    kt = pad[-1] // TILE
    rh = math.prod(pad[:-1]) // TILE
    dev = x.device()
    key = (dev.id(), rh, kt, float(eps),
           x.memory_config().buffer_type, g_pre.memory_config().buffer_type,
           beta.memory_config().buffer_type)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _build_fwd(x, g_pre, beta, out, rh, kt, eps)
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
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([x, g_pre, beta, out], pd)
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
    key = (dev.id(), rh, kt, d.dtype, float(eps),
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
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([x, d, g_pre, dx, dg], pd)
    STATS[2] += 1
    return dx, dg
