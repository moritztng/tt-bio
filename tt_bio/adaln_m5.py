"""FPU-fused, 1x-conditioning-read AdaLN for multi-sample fp32 token DiT activations.

Computes `shift + LN(x, eps) * scale` over the last axis (`K = KT * 32`) into `bf16` or `fp32`,
where `x` is `[M, N, K]` fp32 TILE interleaved and `scale` / `shift` are shared `[1, N, S_w]` fp32
column windows (`_ColWin`). Reads each token row's `scale` and `shift` ONCE from DRAM across all
`M` samples instead of `M` times, and fuses `layer_norm` + modulation in-DEST (no DRAM round-trip
for `LN(x)`). Two grid modes:
  - `mcast=False`: `min(RH, ncores)` cores each keep `scale`/`shift` resident in L1 over `s = 0..M-1`.
  - `mcast=True`: disjoint `M`-core strips on the compute grid where core 0 reads `scale`/`shift`
    once from DRAM and multicasts them to the `M-1` sibling sample cores while all cores run LN.
Lever `dit_adaln_m5`.
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "adaln_m5"
TILE = 32
BLK = 4
_CACHE: dict = {}
ADDR_WRITE_MODE = None
#: (served, declined)
STATS = [0, 0]


def _bits(v: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _cb(idx: int, grid, tiles: int, dtype):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=grid, format_descriptors=[fmt])


def _win(win, a_shape, k: int, in_dtype):
    """Validate an interleaved `_ColWin` `(t, off, width, row)` -> `(s_tiles, rh_tiles, page_off, per_row)`.

    Supports both shared conditioning (`lead == 1` or stepped `row`, `shape[-2] == a_shape[-2]`,
    broadcast across leading samples `m`) and per-row conditioning (`shape[:-1] == a_shape[:-1]`,
    `row is None`, flattened into `m = 1, rh = prod(pad[:-1]) // 32`).
    """
    t, off, width, row = win
    shape = [int(d) for d in t.shape]
    if (t.dtype != in_dtype or t.layout != ttnn.TILE_LAYOUT or t.is_sharded() or width != k
            or off % TILE or off + width > shape[-1] or shape[-1] % TILE):
        return None
    s = shape[-1] // TILE
    if row is None and shape[:-1] == a_shape[:-1]:
        rh = math.prod(shape[:-1]) // TILE
        if math.prod(shape[:-1]) % TILE:
            return None
        return s, rh, off // TILE, True
    lead = math.prod(shape[:-2])
    if shape[-2] != a_shape[-2] or not (lead == 1 if row is None else 0 <= row < lead):
        return None
    rh = -(-a_shape[-2] // TILE)
    return s, rh, off // TILE + (row or 0) * rh * s, False


def _pack_strips(m: int, gx: int, gy: int, dev):
    """Pack disjoint 1D strips of length `m` on `(gx, gy)`, verifying physical bounding-box exclusivity."""
    if m < 2 or m > max(gx, gy):
        return []
    raw = []
    hx = (gx // m) * m
    for y in range(gy):
        for x0 in range(0, hx, m):
            raw.append([y * gx + x0 + k for k in range(m)])
    vy = (gy // m) * m
    for x in range(hx, gx):
        for y0 in range(0, vy, m):
            raw.append([(y0 + k) * gx + x for k in range(m)])
    phys = {i: dev.worker_core_from_logical_core(ttnn.CoreCoord(i % gx, i // gx)) for i in range(gx * gy)}
    strips = []
    for slot in raw:
        recs = [phys[ci] for ci in slot[1:]]
        rx0, ry0 = min(c.x for c in recs), min(c.y for c in recs)
        rx1, ry1 = max(c.x for c in recs), max(c.y for c in recs)
        inside = {i for i, c in phys.items() if rx0 <= c.x <= rx1 and ry0 <= c.y <= ry1}
        if inside == set(slot[1:]):
            strips.append((slot, phys[slot[0]], (rx0, ry0, rx1, ry1)))
    return strips


def _build(x, out, g, b, m: int, rh: int, kt: int, dtype, eps: float, win_ct, mcast: bool):
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = gs.x, gs.y
    blk = math.gcd(BLK, kt)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    sems = []

    if mcast:
        strips = _pack_strips(m, gx, gy, dev)
        if not strips:
            return None
        nstrips = min(rh, len(strips))
        strips = strips[:nstrips]
        cores = [ttnn.CoreCoord(ci % gx, ci // gx) for slot, _, _ in strips for ci in slot]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        base, extra = divmod(rh, nstrips)
        r0 = 0
        for p, (slot, inj, (rx0, ry0, rx1, ry1)) in enumerate(strips):
            nr = base + (p < extra)
            for k, ci in enumerate(slot):
                c = ttnn.CoreCoord(ci % gx, ci // gx)
                if k == 0:
                    rd[c.x][c.y] = [r0, nr, 0, 0, rx0, ry0, rx1, ry1, m - 1]
                else:
                    rd[c.x][c.y] = [r0, nr, k, 1, inj.x, inj.y, 0, 0, 0]
                cp[c.x][c.y] = [nr]
                wr[c.x][c.y] = [r0, nr, k]
            r0 += nr
        m_loop = 1
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=grid, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=grid, initial_value=1),
        ]
    else:
        ncores = min(rh, gx * gy)
        cores = [ttnn.CoreCoord(i % gx, i // gx) for i in range(ncores)]
        grid = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])
        base, extra = divmod(rh, ncores)
        r0 = 0
        for i, c in enumerate(cores):
            nr = base + (i < extra)
            rd[c.x][c.y] = [r0, nr, 0]
            cp[c.x][c.y] = [nr]
            wr[c.x][c.y] = [r0, nr, 0]
            r0 += nr
        m_loop = m

    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, rh, m_loop, int(mcast)] + list(win_ct) + acc(x) + acc(g) + acc(b),
        runtime_args=rd, common_runtime_args=[0] * 5,
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, rh, m_loop, blk] + acc(out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, _bits(1.0 / (kt * TILE)), _bits(eps), int(dtype == ttnn.bfloat16), m_loop, blk],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True))

    in_dtype = x.dtype
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    cbs = [
        _cb(0, grid, 2 * kt, in_dtype),     # cb_x (double-buffered)
        _cb(1, grid, kt, in_dtype),         # cb_g (single-buffered, fixed addr for mcast)
        _cb(2, grid, kt, in_dtype),         # cb_b (single-buffered, fixed addr for mcast)
        _cb(3, grid, 1, bf16),              # cb_scaler (1.0f)
        _cb(5, grid, 1, f32),               # cb_mean
        _cb(7, grid, 1, f32),               # cb_rstd
        _cb(24, grid, kt, f32),             # cb_xc
        _cb(25, grid, kt, f32),             # cb_tmp
        _cb(16, grid, 2 * blk, dtype),      # cb_out (double-buffered BLK tiles)
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe] + [0] * 4
        ADDR_WRITE_MODE = ("in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe
                           else "rebuild_pd")
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def adaln(a, scale, shift, epsilon: float = 1e-5, dtype=None, mcast: bool | None = None,
          memory_config=ttnn.DRAM_MEMORY_CONFIG):
    """`shift + LN(a, epsilon) * scale` written at `dtype` (`bfloat16` or `float32`) into `memory_config`.

    Returns None (nothing allocated) when shape/dtype/layout is unsupported so the caller falls back.
    Supports both `float32` and `bfloat16` inputs (exact fp32 mean/var/rsqrt and RNE bf16 pack).
    When `mcast` is None, uses multicast (`True`) whenever `m >= 2` (falling back to the per-row
    sample loop if the grid cannot pack disjoint `m`-core strips): beats the sample loop at 512,
    1024 and 2048 rows on Blackhole.
    """
    in_dtype = a.dtype
    dtype = dtype or in_dtype
    pad = [int(d) for d in a.padded_shape]
    shape = [int(d) for d in a.shape]
    k = pad[-1]
    if (in_dtype not in (ttnn.float32, ttnn.bfloat16) or dtype not in (ttnn.bfloat16, ttnn.float32)
            or a.layout != ttnn.TILE_LAYOUT or a.is_sharded() or shape[-1] != k or k % TILE
            or pad[-2] % TILE):
        STATS[1] += 1
        return None
    kt = k // TILE
    ws, wb = _win(scale, shape, k, in_dtype), _win(shift, shape, k, in_dtype)
    if ws is None or wb is None or ws[3] != wb[3]:
        STATS[1] += 1
        return None
    if ws[3]:
        # Per-row conditioning (e.g. batched B=8 token DiT): flatten all leading dims into rh across all cores.
        if shape[:-1] != pad[:-1]:
            STATS[1] += 1
            return None
        m = 1
        rh = math.prod(pad[:-1]) // TILE
    else:
        m = math.prod(pad[:-2])
        rh = pad[-2] // TILE
    if m < 1 or rh < 1:
        STATS[1] += 1
        return None
    use_mcast = (m >= 2) if mcast is None else bool(mcast and m >= 2)
    dev = a.device()
    win_ct = (ws[0], ws[1], wb[0], wb[1])
    key = (dev.id(), m, rh, kt, in_dtype, dtype, float(epsilon), win_ct, use_mcast,
           a.memory_config().buffer_type, scale[0].memory_config().buffer_type,
           shift[0].memory_config().buffer_type, memory_config.buffer_type)
    out = ttnn.allocate_tensor_on_device(a.shape, dtype, ttnn.TILE_LAYOUT, dev, memory_config)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _build(a, out, scale[0], shift[0], m, rh, kt, dtype, epsilon, win_ct, use_mcast)
        if entry is None and use_mcast:
            use_mcast = False
            key = (dev.id(), m, rh, kt, in_dtype, dtype, float(epsilon), win_ct, False,
                   a.memory_config().buffer_type, scale[0].memory_config().buffer_type,
                   shift[0].memory_config().buffer_type, memory_config.buffer_type)
            entry = _CACHE.get(key) or _build(a, out, scale[0], shift[0], m, rh, kt, dtype, epsilon, win_ct, False)
        if entry is None:
            ttnn.deallocate(out)
            STATS[1] += 1
            return None
        _CACHE[key] = entry
    common_r = [a.buffer_address(), scale[0].buffer_address(), shift[0].buffer_address(), ws[2], wb[2]]
    common_w = [out.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"],
                                                  cbs=entry["cbs"])
    ttnn.generic_op([a, scale[0], shift[0], out], pd)
    STATS[0] += 1
    return out
