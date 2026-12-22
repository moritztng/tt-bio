"""LayerNorm of a few wide rows with each row tile split over G cores.

`ttnn.layer_norm` gives each 32-row tile row to one core. The ESMC-6B's [544, 2560] activations are 17 tile rows,
so 17 of Wormhole's 72 cores do the whole norm, 80 tiles each: 0.092 ms a call against ~0.03 ms of DRAM traffic,
161 calls a forward. Here the G cores of a row each read, norm and write KT / G column tiles, and trade one fp32
partial tile twice over the NOC (the row sum, then the row sum of (x - mean)^2) to get the row statistics. Same
two-pass statistics and 1/K scaler as ttnn.layer_norm, so it matches it to rounding, not bit for bit.

Serves one row tile a core (rows x G <= the grid); declines (None) on anything else, the caller then runs
ttnn.layer_norm.

`adaln` is the token DiT's AdaLN in the same program, `shift + layer_norm(a) * scale` with no affine of its own:
scale and shift are column windows of the wide conditioning tensors, read in place per row tile instead of a gamma /
beta vector (the `addcmul_at` window convention), so the normalised activation is never written and re-read.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops as _ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "ln_split"
TILE = 32
_CACHE: dict = {}
#: (served, declined)
STATS = [0, 0]
#: data format of x - mean and the stage scratch (c_16 / c_17)
IM_DTYPE = ttnn.float32
#: Opt-in flags (default False; no behavior change for existing callers)
MULTI_ROW = False
FORCE_FAST = False
G1_FAST = False
FAST_SIG = False
RFID_LOFI = False


def plan(mt, kt, ncores):
    """Column groups a row tile for `mt` row tiles of `kt` column tiles on `ncores` cores: the largest divisor of
    `kt` with mt * G <= ncores, or None. Pays only for G >= 4 on rows of >= 64 tiles (lns4, .110, device ms
    stock -> split: [544, 2560] G 4 0.110 -> 0.085, [256, 2560] G 8 0.106 -> 0.060, [1024, 2560] G 2 0.116 ->
    0.151, [544, 1152] G 4 0.055 -> 0.050): each tile op on the fp32 intermediates costs ~3x ttnn's."""
    if kt < 64:
        return None
    best = None
    for g in range(4, kt + 1):
        if kt % g == 0 and mt * g <= ncores:
            best = g
    return best


def _cb(idx, core_grid, tiles, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=core_grid,
                             format_descriptors=[fmt])


def _vec_ok(v, k):
    return v is None or (v.dtype == ttnn.bfloat16 and v.layout == ttnn.TILE_LAYOUT and int(v.shape[-1]) == k
                         and math.prod(int(d) for d in v.shape) == k and not v.is_sharded())


def _build(x, out, w, b, g, eps, aff=None, sig_w=False, fast=False, g1_fast=False, fast_sig=False, rfid_lofi=False):
    """`aff`: None for gamma / beta vectors, else the AdaLN windows' (tile width, row tiles) of scale then shift."""
    dev = x.device()
    pad = [int(d) for d in x.padded_shape]
    k, kt = pad[-1], pad[-1] // TILE
    mt = int(x.volume()) // k // TILE
    kc = kt // g
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    if fast and mt == 16 and g == 6 and gx >= 10 and gy >= 10:
        # Pack the 16 groups of 6 cores into contiguous rectangles (10 of 6x1 + 6 of 2x3)
        # instead of wrapping across rows, cutting NoC hops during partial all-gather.
        groups = [[ttnn.CoreCoord(x, y) for x in range(6)] for y in range(10)]
        for bx in (6, 8):
            for by in (0, 3, 6):
                groups.append([ttnn.CoreCoord(bx + dx, by + dy) for dy in range(3) for dx in range(2)])
        grid = ttnn.CoreRangeSet([
            ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 9)),
            ttnn.CoreRange(ttnn.CoreCoord(6, 0), ttnn.CoreCoord(9, 8)),
        ])
    else:
        ncores = min(mt, gx * gy) if g == 1 else mt * g
        cores = [ttnn.CoreCoord(c % gx, c // gx) for c in range(ncores)]
        groups = [cores[r * g:(r + 1) * g] for r in range(mt)] if g > 1 else [[c] for c in cores]
        ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(gx - 1, y)) for y in range(ncores // gx)]
        if ncores % gx:
            y = ncores // gx
            ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(ncores % gx - 1, y)))
        grid = ttnn.CoreRangeSet(ranges)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if g == 1:
        base_r, rem_r = divmod(mt, len(groups))
        r0 = 0
        for idx, grp in enumerate(groups):
            nr = base_r + (1 if idx < rem_r else 0)
            lc = grp[0]
            rd[lc.x][lc.y] = [r0, nr]
            wr[lc.x][lc.y] = [r0, nr]
            cp[lc.x][lc.y] = [nr]
            r0 += nr
    else:
        for r, grp in enumerate(groups):
            gnoc = [dev.worker_core_from_logical_core(c) for c in grp]
            peers = sum(([n.x, n.y] for n in gnoc), [])
            for j, lc in enumerate(grp):
                rd[lc.x][lc.y] = [r, j * kc]
                wr[lc.x][lc.y] = [r, j * kc, j] + peers
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(x.shape[-1])))[0] >> 16
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    defs = [("LN_FAST", "1")] if fast else []
    if g1_fast and g == 1 and kc >= 2 and kc % 2 == 0:
        defs.append(("LN_G1_FAST", "1"))
        if rfid_lofi:
            defs.append(("LN_RFID_LOFI", "1"))
    if fast_sig and sig_w:
        defs.append(("LN_FAST_SIG", "1"))
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, kc, (inv << 16) | inv, eps_bits, int(w is not None), int(b is not None)]
        + list(aff or (0, 1, 0, 1)) + acc(x) + acc(w if w is not None else x) + acc(b if b is not None else x),
        runtime_args=rd, common_runtime_args=[0] * 5, defines=defs, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[g, kt, kc] + acc(out), runtime_args=wr, common_runtime_args=[0],
        defines=defs, config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kc, g, int(w is not None), int(b is not None), int(aff is not None), int(sig_w)],
        runtime_args=cp if g == 1 else ttnn.RuntimeArgs(),
        defines=defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                                            fp32_dest_acc_en=True))
    bf, f32 = ttnn.bfloat16, ttnn.float32
    w_dt = w.dtype if (w is not None and aff is not None) else bf
    b_dt = b.dtype if (b is not None and aff is not None) else bf
    cbs = [_cb(2, grid, kc, bf), _cb(7, grid, kc, bf), _cb(10, grid, 1, bf)]
    cbs += [_cb(i, grid, kc, dt) for i, v, dt in ((8, w, w_dt), (9, b, b_dt)) if v is not None]
    cbs += [_cb(i, grid, t, f32) for i, t in ((11, 1), (12, 1), (13, g), (14, 1), (15, 1), (18, g), (19, 1), (20, 1))]
    cbs += [_cb(16, grid, kc, IM_DTYPE), _cb(17, grid, 1 if (g1_fast and g == 1 and kc >= 2 and kc % 2 == 0) else kc, IM_DTYPE)]
    if sig_w and w is not None:
        cbs.append(_cb(21, grid, kc, bf))
    sems = [] if g == 1 else [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def layer_norm(x, weight=None, bias=None, epsilon=1e-5, memory_config=None):
    """`ttnn.layer_norm(x, weight=, bias=, epsilon=)` over the last axis, or None (nothing allocated) when the
    split does not apply: bf16 TILE, interleaved DRAM in, interleaved DRAM or L1 out, whole tiles, rows x G within
    the grid."""
    pad = [int(d) for d in x.padded_shape]
    k = pad[-1]
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if (x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT or x.memory_config() != ttnn.DRAM_MEMORY_CONFIG
            or mc not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or list(x.shape) != pad or k % TILE or not (_vec_ok(weight, k) and _vec_ok(bias, k))):
        STATS[1] += 1
        return None
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    mt = int(x.volume()) // k // TILE
    g = plan(mt, k // TILE, gs.x * gs.y)
    if g is None:
        STATS[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    key = (dev.id(), tuple(pad), weight is not None, bias is not None, float(epsilon), g, IM_DTYPE,
           mc == ttnn.L1_MEMORY_CONFIG)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, out, weight, bias, g, epsilon)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), (weight if weight is not None else x).buffer_address(),
                                  (bias if bias is not None else x).buffer_address(), 0, 0]
    writer.common_runtime_args = [out.buffer_address()]
    ins = [x] + [v for v in (weight, bias) if v is not None]
    ttnn.generic_op(ins + [out], ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"],
                                                        cbs=entry["cbs"]))
    STATS[0] += 1
    return out


def _win(win, rows, k, a_lead=1):
    """An AdaLN window `(t, off, width, row)` (`tenstorrent._ColWin`) as (tile width, row tiles, page offset), or
    None: bf16 TILE interleaved, `k` columns at a tile-aligned offset, one sample's `rows` a block, and either one
    block (broadcast), block `row` of several, or `a_lead` matching blocks (per-sample)."""
    t, off, width, row = win
    shape = [int(d) for d in t.shape]
    lead = math.prod(shape[:-2])
    if (t.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() or width != k or off % TILE
            or off + width > shape[-1] or shape[-1] % TILE):
        return None
    s = shape[-1] // TILE
    if shape[-2] != rows:
        if row is None and lead == 1 and rows % TILE == 0 and shape[-2] == a_lead * rows:
            return s, a_lead * (rows // TILE), off // TILE
        return None
    if row is not None:
        if not (0 <= row < lead):
            return None
        rh = -(-rows // TILE)
        return s, rh, off // TILE + row * rh * s
    if lead == 1:
        return s, -(-rows // TILE), off // TILE
    if lead == a_lead and rows % TILE == 0:
        return s, lead * (rows // TILE), off // TILE
    return None



def can_adaln(a):
    """True when `adaln(a, scale, shift)` will accept `a` (shape/dtype/memcfg/grid/tape)."""
    pad = [int(d) for d in a.padded_shape]
    k = pad[-1]
    if (a.dtype != ttnn.bfloat16 or a.layout != ttnn.TILE_LAYOUT
            or a.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or list(a.shape) != pad or k % TILE or _ops.declines_under_tape("adaln")):
        return False
    gs = a.device().compute_with_storage_grid_size()
    kt, mt = k // TILE, int(a.volume()) // k // TILE
    return mt <= gs.x * gs.y or bool(MULTI_ROW)


def adaln(a, scale, shift, epsilon=1e-5, sig_w=False, memory_config=None, fast=False, g1_fast=False, fast_sig=False, rfid_lofi=False):
    """`shift + layer_norm(a) * scale` (no affine), scale and shift `(t, off, width, row)` windows every sample of
    `a` reads; bf16 out in `memory_config` (default DRAM, or L1 interleaved). None (nothing allocated) where it
    declines: as `layer_norm`, plus the window rules (`_win`) and a grid that cannot split each row tile over at least
    two cores."""
    pad = [int(d) for d in a.padded_shape]
    k = pad[-1]
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    if (a.dtype != ttnn.bfloat16 or a.layout != ttnn.TILE_LAYOUT
            or a.memory_config() not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or mc not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or list(a.shape) != pad or k % TILE or _ops.declines_under_tape("adaln")):
        STATS[1] += 1
        return None
    a_lead = math.prod([int(d) for d in a.shape][:-2])
    ws, wb = _win(scale, pad[-2], k, a_lead=a_lead), _win(shift, pad[-2], k, a_lead=a_lead)
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    kt, mt = k // TILE, int(a.volume()) // k // TILE
    g = max((d for d in range(2, kt + 1) if kt % d == 0 and mt * d <= gs.x * gs.y), default=None)
    if g is None and (mt <= gs.x * gs.y or MULTI_ROW):
        g = 1
    if ws is None or wb is None or g is None:
        STATS[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    aff = (ws[0], ws[1], wb[0], wb[1])
    key = (dev.id(), tuple(pad), "adaln", aff, float(epsilon), g, IM_DTYPE,
           a.memory_config().buffer_type, mc.buffer_type,
           scale[0].memory_config().buffer_type, shift[0].memory_config().buffer_type,
           scale[0].dtype, shift[0].dtype,
           bool(sig_w), bool(fast or FORCE_FAST), bool(g1_fast or G1_FAST),
           bool(fast_sig or FAST_SIG), bool(rfid_lofi or RFID_LOFI))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(
            a, out, scale[0], shift[0], g, epsilon, aff, sig_w=bool(sig_w),
            fast=bool(fast or FORCE_FAST), g1_fast=bool(g1_fast or G1_FAST),
            fast_sig=bool(fast_sig or FAST_SIG), rfid_lofi=bool(rfid_lofi or RFID_LOFI))
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [a.buffer_address(), scale[0].buffer_address(), shift[0].buffer_address(),
                                  ws[2], wb[2]]
    writer.common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([a, scale[0], shift[0], out],
                    ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"]))
    STATS[0] += 1
    return out
