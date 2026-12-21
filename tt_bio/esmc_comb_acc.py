"""Fused ESMC-6B layer-combine kernel: acc = (0 if first else acc) + wk * LayerNorm(x).

Replaces the 4-op per-layer chain (layer_norm -> typecast -> multiply -> add_) across all 81
hidden states with one DRAM pass over x and one in-place read+write pass over acc.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "esmc_comb_acc"
TILE = 32
BLK = 4
_CACHE: dict = {}


def _cb(idx, grid, tiles, dtype):
    ps = MG.tile_bytes(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)
    return ttnn.CBDescriptor(total_size=tiles * ps, core_ranges=grid, format_descriptors=[fmt])


def _get_prog(x, acc, first: bool, eps: float):
    dev = x.device()
    k = int(x.padded_shape[-1])
    kt = k // TILE
    mt = int(x.volume()) // k // TILE
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = min(mt, gx * gy)
    key = (dev.id(), mt, kt, x.dtype, acc.dtype, first, round(eps, 12), ncores)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(gx - 1, y)) for y in range(ncores // gx)]
    if ncores % gx:
        y = ncores // gx
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(ncores % gx - 1, y)))
    grid = ttnn.CoreRangeSet(ranges)

    base, rem = divmod(mt, ncores)
    rd_args, cp_args, wr_args = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    r = 0
    for c in range(ncores):
        nr = base + (1 if c < rem else 0)
        lc = ttnn.CoreCoord(c % gx, c // gx)
        rd_args[lc.x][lc.y] = [r, nr]
        cp_args[lc.x][lc.y] = [nr, 0]
        wr_args[lc.x][lc.y] = [r, nr]
        r += nr

    inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(x.shape[-1])))[0] >> 16
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc_ct = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, scaler, eps_bits, int(first), BLK] + acc_ct(x) + acc_ct(acc),
        runtime_args=rd_args, common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, int(first), BLK],
        runtime_args=cp_args,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi2,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, BLK] + acc_ct(acc),
        runtime_args=wr_args, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    cbs = [
        _cb(0, grid, kt, x.dtype),
        _cb(1, grid, 1 if first else BLK * 2, acc.dtype),
        _cb(2, grid, 1, ttnn.bfloat16),
        _cb(3, grid, 1, ttnn.float32),
        _cb(4, grid, 1, ttnn.float32),
        _cb(5, grid, 1, ttnn.float32),
        _cb(6, grid, 1, ttnn.float32),
        _cb(7, grid, 1, ttnn.float32),
        _cb(8, grid, kt, ttnn.float32),
        _cb(9, grid, 1, ttnn.float32),
        _cb(10, grid, 1 if first else BLK, ttnn.float32),
        _cb(16, grid, BLK * 2, acc.dtype),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, compute, writer], cbs=cbs, semaphores=[])
    _CACHE[key] = (pd, grid, gx, ncores, base, rem)
    return _CACHE[key]


def combine_acc_(x, acc, wk: float, first: bool = False, eps: float = 1e-5) -> bool:
    """In-place: acc = (0 if first else acc) + wk * LayerNorm(x, eps). Returns True if served."""
    if (x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT
            or acc.layout != ttnn.TILE_LAYOUT or acc.dtype not in (ttnn.bfloat16, ttnn.float32)
            or x.is_sharded() or acc.is_sharded()
            or tuple(x.padded_shape) != tuple(acc.padded_shape)):
        return False
    k = int(x.padded_shape[-1])
    if k % TILE != 0 or int(x.shape[-1]) != k or (k // TILE) > 96:
        return False
    kt = k // TILE
    mt = int(x.volume()) // k // TILE
    if mt < 1 or kt < 2 or (kt % 2 != 0):
        return False
    pd, _grid, gx, ncores, base, rem = _get_prog(x, acc, first, eps)
    wk_bits = struct.unpack("<I", struct.pack("<f", float(wk)))[0]
    x_addr = int(x.buffer_address())
    a_addr = int(acc.buffer_address())
    pd.kernels[0].common_runtime_args = [x_addr, a_addr]
    pd.kernels[2].common_runtime_args = [a_addr]
    for c in range(ncores):
        nr = base + (1 if c < rem else 0)
        lc = ttnn.CoreCoord(c % gx, c // gx)
        pd.kernels[1].runtime_args[lc.x][lc.y] = [nr, wk_bits]
    ttnn.generic_op([x, acc], pd)
    return True
