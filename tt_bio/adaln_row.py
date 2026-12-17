"""Zero-sync per-row fused bf16 AdaLN (`shift + layer_norm(a) * scale`) for wide batched DiT.

Complements `ln_split.adaln` (which splits each row tile across G >= 2 cores when mt * 2 <= ncores):
at batched token DiT (B=8, S=512 -> mt=128 >= 120 cores) and atom DiT (mt=1120), every core owns
whole tile rows with zero peer NOC sync. Splits `a`+`scale` reads on NCRISC and `shift` read + `out`
write on BRISC, writing directly to L1 or DRAM. Intermediates stay fp32 (closer to float64 than
stock bf16 layer_norm + addcmul_at).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops as _ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "adaln_row"
TILE = 32
_CACHE: dict = {}
STATS = [0, 0]   # served, declined


def _win(w, mt: int, k: int):
    if isinstance(w, tuple):
        t, off, width, row = w
    else:
        t, off, width, row = w, 0, int(w.shape[-1]), None
    ps = [int(d) for d in t.padded_shape]
    if (t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.is_sharded()
            or list(t.shape) != ps or width != k or off % TILE or off + width > ps[-1] or ps[-1] % TILE):
        return None
    wt = ps[-1] // TILE
    tot_rows = math.prod(ps[:-1]) // TILE
    rh = tot_rows if row is None else tot_rows // ps[0]
    if not rh or mt % rh:
        return None
    page0 = (0 if row is None else row * rh * wt) + off // TILE
    return t, wt, rh, page0


def _build(x, sc, sc_wt, sc_rh, sh, sh_wt, sh_rh, out, eps: float):
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    pad = [int(d) for d in x.padded_shape]
    k, kt = pad[-1], pad[-1] // TILE
    mt = int(x.volume()) // k // TILE
    use_nc = min(gx * gy, mt)
    cores = [ttnn.CoreCoord(c % gx, c // gx) for c in range(use_nc)]
    ranges = [ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(gx - 1, y)) for y in range(use_nc // gx)]
    if use_nc % gx:
        y = use_nc // gx
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(use_nc % gx - 1, y)))
    grid = ttnn.CoreRangeSet(ranges)
    base, rem = divmod(mt, use_nc)
    rd_rt, wr_rt, cp_rt = [], [], []
    r0 = 0
    for c, lc in enumerate(cores):
        nr = base + (1 if c < rem else 0)
        rd_rt.append((lc, [r0, nr]))
        wr_rt.append((lc, [r0, nr]))
        cp_rt.append((lc, [nr]))
        r0 += nr
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(x.shape[-1])))[0] >> 16
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    cb = lambda idx, tiles, dt: ttnn.CBDescriptor(  # noqa: E731
        total_size=tiles * MG.tile_bytes(dt), core_ranges=grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=MG.tile_bytes(dt))],
    )
    bf, f32 = ttnn.bfloat16, ttnn.float32
    cbs = [cb(2, kt, bf), cb(7, kt, bf), cb(8, kt, bf), cb(9, kt, bf), cb(10, 1, bf),
           cb(11, 1, f32), cb(14, 1, f32), cb(19, 1, f32), cb(20, 1, f32),
           cb(16, kt, f32), cb(17, kt, f32)]
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    rd = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, (inv << 16) | inv, eps_bits, sc_wt, sc_rh] + acc(x) + acc(sc),
        runtime_args=rd_rt, common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    wr = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt, sh_wt, sh_rh] + acc(sh) + acc(out),
        runtime_args=wr_rt, common_runtime_args=[0, 0, 0], config=ttnn.WriterConfigDescriptor(),
    )
    cp = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=grid,
        compile_time_args=[kt], runtime_args=cp_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True,
        ),
    )
    return {"kernels": [rd, wr, cp], "cbs": cbs}


def adaln(a, scale, shift, epsilon: float = 1e-5, memory_config=None):
    """Fused `shift + layer_norm(a) * scale` into `memory_config` (default L1), or None on decline."""
    dev = a.device()
    pad = [int(d) for d in a.padded_shape]
    k = pad[-1]
    mc = memory_config or ttnn.L1_MEMORY_CONFIG
    if (dev.arch() == ttnn.Arch.WORMHOLE_B0 or a.dtype != ttnn.bfloat16 or a.layout != ttnn.TILE_LAYOUT
            or a.is_sharded() or list(a.shape) != pad or k % TILE or k > 1024
            or mc not in (ttnn.DRAM_MEMORY_CONFIG, ttnn.L1_MEMORY_CONFIG)
            or _ops.declines_under_tape("adaln_row")):
        STATS[1] += 1
        return None
    mt = int(a.volume()) // k // TILE
    if mt < 64:
        STATS[1] += 1
        return None
    ws, wb = _win(scale, mt, k), _win(shift, mt, k)
    if ws is None or wb is None:
        STATS[1] += 1
        return None
    sc_t, sc_wt, sc_rh, sc_off = ws
    sh_t, sh_wt, sh_rh, sh_off = wb
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    key = (dev.id(), tuple(pad), sc_wt, sc_rh, sh_wt, sh_rh, float(epsilon),
           a.memory_config().buffer_type, sc_t.memory_config().buffer_type,
           sh_t.memory_config().buffer_type, mc.buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(a, sc_t, sc_wt, sc_rh, sh_t, sh_wt, sh_rh, out, epsilon)
    rd, wr, cp = entry["kernels"]
    rd.common_runtime_args = [a.buffer_address(), sc_t.buffer_address(), sc_off]
    wr.common_runtime_args = [sh_t.buffer_address(), out.buffer_address(), sh_off]
    pd = ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"])
    ttnn.generic_op([a, sc_t, sh_t, out], pd)
    STATS[0] += 1
    return out
