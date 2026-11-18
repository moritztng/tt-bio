"""Layer norm over the last axis of an fp32 TILE tensor with fp32 statistics, as one Tensix program.

`tenstorrent.fp32_layer_norm` needs each row's mean and variance to fp32 precision (a single track's tokens share a
vector ~1e3x their differences) and Wormhole's FPU reductions do not hold it. Composed from ttnn ops that took ~61
programs a norm, two `_fp32_row_sum` folds of slices and fp32 adds; at the perf gate's 20 tokens that dispatch was
~100 ms a Protenix-family fold. Here every step runs on the SFPU in an fp32 DEST with the inputs unpacked straight to
DEST: the column tiles folded by SFPU adds, the 32 columns summed by `sfpu_reduce` (REDUCE_ROW), the statistics
broadcast back over the columns by the reader. Same two-pass formula and order of the final scale as the composed
form, so it matches it to fp32 rounding, not bit for bit.

One core takes a run of row tiles; x is interleaved (DRAM or L1), its last axis whole tiles.

`adaln` is the fp32 token DiT's AdaLN in the same program, `shift + LN(x) * scale`: scale and shift are column windows
of the wide conditioning tensors (`dit_shoist`, the `addcmul_at` window convention), read per row tile as gamma and
beta, so LN(x) is never written to DRAM and read back. Lever `adaln32`.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "fp32_ln"
TILE = 32
CB_X, CB_G, CB_B, CB_XC, CB_S1, CB_M, CB_S2, CB_R, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 7, 16
_CACHE: dict = {}
_ROWS: dict = {}
#: calls served
STATS = [0]


def _bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(idx, grid, tiles, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid, format_descriptors=[fmt])


def _rows(v, k, dev):
    """`v` (k values) as a fp32 (32, k) TILE tensor whose every row is `v`, made once per vector."""
    key = id(v)
    hit = _ROWS.get(key)
    if hit is None or hit[0] is not v:
        v32 = ttnn.reshape(ttnn.typecast(v, ttnn.float32) if v.dtype != ttnn.float32 else v, (1, k))
        zeros = ttnn.zeros((TILE, k), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        hit = _ROWS[key] = (v, ttnn.add(zeros, v32))
    return hit[1]


def _build(x, out, g, b, kt, mt, dtype, eps, win=None):
    """`win`: None for gamma / beta vectors, else the AdaLN windows' (tiles wide, row tiles) of scale then shift."""
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    ncores = min(mt, gs.x * gs.y)
    base, extra = divmod(mt, ncores)
    cores = [ttnn.CoreCoord(c % gs.x, c // gs.x) for c in range(ncores)]
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    r0 = 0
    for i, c in enumerate(cores):
        nr = base + (i < extra)
        rd[c.x][c.y] = [r0, nr]
        wr[c.x][c.y] = [r0, nr]
        cp[c.x][c.y] = [nr]
        r0 += nr
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, int(win is not None)] + list(win or (0, 1, 0, 1)) + acc(x) + acc(g) + acc(b),
        runtime_args=rd, common_runtime_args=[0] * 5,
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt] + acc(out), runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor())
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                       fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * 64  # indexed by CB id; Blackhole has 64
    for i in (CB_X, CB_G, CB_B, CB_XC, CB_M, CB_R):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, _bits(1.0 / (kt * TILE)), _bits(eps), int(dtype == ttnn.bfloat16), int(win is not None)],
        runtime_args=cp, config=cfg)
    f32 = ttnn.float32
    # per-row windows: x, scale and shift double-buffered so the next row's reads overlap this row's compute
    nb = 2 * kt if win is not None else kt
    cbs = [_cb(i, grid, nb, f32) for i in (CB_X, CB_G, CB_B)] + [_cb(CB_XC, grid, kt, f32)]
    cbs += [_cb(i, grid, 1, f32) for i in (CB_S1, CB_M, CB_S2, CB_R)]
    cbs.append(_cb(CB_OUT, grid, 2, dtype))
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def layer_norm(x, weight, bias, epsilon, dtype, memory_config=None):
    """LN(x) * weight + bias over the last axis, written at `dtype` (bfloat16 or float32). `x` fp32 TILE
    interleaved with whole tiles on its last axis; `weight` / `bias` that axis's vectors."""
    pad = [int(d) for d in x.padded_shape]
    k = pad[-1]
    if x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or int(x.shape[-1]) != k:
        raise ValueError(f"fp32_ln: needs an interleaved fp32 TILE tensor with whole last-axis tiles, got "
                         f"{x.dtype} {x.layout} {list(x.shape)} / {pad}")
    dev = x.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    kt = k // TILE
    mt = math.prod(pad) // k // TILE
    g, b = _rows(weight, k, dev), _rows(bias, k, dev)
    out = ttnn.allocate_tensor_on_device(x.shape, dtype, ttnn.TILE_LAYOUT, dev, mc)
    key = (dev.id(), mt, kt, dtype, float(epsilon), x.memory_config().buffer_type, mc.buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, out, g, b, kt, mt, dtype, epsilon)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), g.buffer_address(), b.buffer_address(), 0, 0]
    writer.common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([x, g, b, out], ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[],
                                                           cbs=entry["cbs"]))
    STATS[0] += 1
    return out


def _win(win, rows, k):
    """`(S, RH, first page)` of a `(t, off, width, row)` window over `rows` rows a sample of `k` columns (fp32 TILE
    interleaved, whole tiles, `rows` rows per block, one block or block `row` of several), or None."""
    t, off, width, row = win
    shape = [int(d) for d in t.shape]
    lead = math.prod(shape[:-2])
    if (t.dtype != ttnn.float32 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() or width != k or off % TILE
            or off + width > shape[-1] or shape[-1] % TILE or shape[-2] != rows or rows % TILE
            or not (lead == 1 if row is None else 0 <= row < lead)):
        return None
    s, rh = shape[-1] // TILE, rows // TILE
    return s, rh, off // TILE + (row or 0) * rh * s


def adaln(x, scale, shift, epsilon, dtype):
    """`shift + LN(x) * scale` (no affine of its own) at `dtype` (bfloat16 or float32), scale and shift
    `(t, off, width, row)` windows every sample of fp32 `x` reads; None (nothing allocated) where it declines."""
    pad = [int(d) for d in x.padded_shape]
    k = pad[-1]
    if (x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT or x.is_sharded() or list(x.shape) != pad
            or k % TILE or len(pad) < 2 or dtype not in (ttnn.float32, ttnn.bfloat16)):
        return None
    ws, wb = _win(scale, pad[-2], k), _win(shift, pad[-2], k)
    if ws is None or wb is None:
        return None
    dev = x.device()
    kt, mt = k // TILE, math.prod(pad) // k // TILE
    out = ttnn.allocate_tensor_on_device(x.shape, dtype, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    g, b = scale[0], shift[0]
    win = (ws[0], ws[1], wb[0], wb[1])
    key = (dev.id(), mt, kt, dtype, float(epsilon), x.memory_config().buffer_type, "adaln", win,
           g.memory_config().buffer_type, b.memory_config().buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, out, g, b, kt, mt, dtype, epsilon, win)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), g.buffer_address(), b.buffer_address(), ws[2], wb[2]]
    writer.common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([x, g, b, out], ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=[],
                                                           cbs=entry["cbs"]))
    STATS[0] += 1
    return out
