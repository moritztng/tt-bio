"""The trimul's back channel move with the packer doing the re-tiling.

`reblock_permute_back` moves the einsum's channel-major `[1, C, N, N]` result to `[1, N, N, H]` with a
reader-side L1 gather of 64 NOC packets per output tile: ~2.2 ms a call at 512 c256 on Wormhole, ~116 GB/s.
Here compute does it (kernels/permute_back_pk): untilize 32 channel tiles as one row, tilize each 2 KB page,
transpose in the unpacker. Bit-exact by construction (a copy through a 16-bit dest). `reblock_permute_back` routes
here on Wormhole.

`tile_rows` is the same compute without the transpose: it turns each 32x32 tile of a matmul product into one row of
1024, the move ESMFold2's outer-product mean needs between its outer product and Wout.
"""
from __future__ import annotations

from pathlib import Path

import ttnn

from . import mm_generic as MG
from .tenstorrent import is_wormhole

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "permute_back_pk"
ABL = 0            # stage ablation bits (see each .cpp). Diagnostic only.
# out_cb tiles and writer tiles per flush: 16/8 through 128/32 all read 1.61-1.65 ms at 512 c256 (bpk7), so the smallest.
OUT_TILES = 16
WB = 8
# Units the writer holds and writes row by row across, so a core's consecutive writes go to WG different pages
# (consecutive under ORD 1) instead of 32 to one bank. 1 = a unit at a time, WB per flush. Bit-identical. None = 4 on
# DRAM output (both Blackhole: -3.7 to -8.3 % at c320/c448, 256-1024, p300 AICLK 1175-1350, mol1-bh-mulroof wg/;
# and Wormhole: 1.4619 -> 1.2539 ms at 352 b4 c256, AICLK 1000, -0.131 s/design, state/rfn/WH-FUSE.md); L1 output keeps 1.
WG = None
# Units run channel tile fastest. Channel tile slowest put a unit's 32 reads (stride N^2/1024 pages) and 32 writes
# (stride N*H/1024) on 3 of Wormhole's 12 DRAM banks: 1.62 vs 1.48 ms at 512 c256, 6.18 vs 5.67 at 1024 (bpk8).
ORD = 1
# Units dealt round-robin (core c runs c, c + ncores, ...) instead of in contiguous ranges. A unit's 32 writes share one
# DRAM bank wherever St * Ht is a multiple of the bank count, so what spreads the banks is which units run at once;
# round-robin runs consecutive units side by side. Same units per core, same tiles: bit-identical. A/B knob.
RR = 0
_CACHE: dict = {}
TILE = 32


def _cb(idx, core_grid, tiles, dtype=ttnn.bfloat16):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=MG.tile_bytes(dtype))
    return ttnn.CBDescriptor(total_size=tiles * MG.tile_bytes(dtype), core_ranges=core_grid,
                             format_descriptors=[fmt])


def ok(x, out, c_off=0):
    xs, os_ = [int(d) for d in x.shape], [int(d) for d in out.shape]
    return (len(xs) == 4 and len(os_) == 4 and xs[0] == os_[0] >= 1 and xs[2] == xs[3] == os_[1] == os_[2]
            and xs[2] % TILE == 0 and xs[1] % TILE == 0 and c_off % TILE == 0 and c_off + xs[1] <= os_[3]
            and os_[3] % TILE == 0 and out.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
            and x.layout == out.layout == ttnn.TILE_LAYOUT)


def permute_back_pk(x, out, grid, c_off=0):
    """out[b, i, j, c_off + c] = x[b, c, i, j]. x may be bfp8 (RFD4's `pair_x8`): the unpacker widens it. out may be bfp8
    too (`pair_x8t`): the packer narrows the transposed tile, blocks now running along channels."""
    xs, os_ = [int(d) for d in x.shape], [int(d) for d in out.shape]
    assert (len(xs) == 4 and len(os_) == 4 and xs[0] == os_[0] >= 1 and xs[2] == xs[3] == os_[1] == os_[2]
            and xs[2] % TILE == 0 and xs[1] % TILE == 0 and c_off % TILE == 0 and c_off + xs[1] <= os_[3]
            and os_[3] % TILE == 0 and out.dtype in (ttnn.bfloat16, ttnn.bfloat8_b) and x.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
            and x.layout == out.layout == ttnn.TILE_LAYOUT)
    return _launch_pk(x, out, grid, c_off, xs, os_, x.memory_config(), out.memory_config())


def _launch_pk(x, out, grid, c_off, xs, os_, x_mc, out_mc):
    B, C, N, H = xs[0], xs[1], xs[2], os_[3]
    St, CT, Ht = N // TILE, C // TILE, H // TILE
    l1_out = out_mc.buffer_type == ttnn.BufferType.L1
    wg = WG if WG is not None else (1 if l1_out else 4)
    rr = 1 if (not RR and WG is None and not is_wormhole() and l1_out) else RR
    # The accessor args differ by buffer type (DRAM / L1) and bank layout, so the memory configs are part of the key.
    key = (B, C, N, H, c_off, tuple(grid), x.dtype, out.dtype, x_mc, out_mc, ABL, OUT_TILES,
           WB, ORD, rr, wg)
    entry = _CACHE.get(key)
    if entry is None:
        gx, gy = grid
        ncores = gx * gy
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        nu = B * CT * St * St
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0 = 0
        for c in range(ncores):
            n = nu // ncores + (c < nu % ncores)
            rd[c % gx][c // gx] = wr[c % gx][c // gx] = [c, n, ncores] if rr else [u0, n, 1]
            cp[c % gx][c // gx] = [n]
            u0 += n
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        src = ttnn.KernelDescriptor.SourceType.FILE_PATH
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[St, ABL, CT, ORD] + acc(x), runtime_args=rd, common_runtime_args=[0],
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[St, Ht, c_off // TILE, ABL, WB, CT, ORD, wg] + acc(out), runtime_args=wr, common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[ABL, 1, int(x.dtype != ttnn.bfloat16), int(out.dtype != ttnn.bfloat16)], runtime_args=cp,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False))
        cbs = [_cb(0, core_grid, 16, x.dtype), _cb(1, core_grid, 32), _cb(2, core_grid, 32),
               _cb(16, core_grid, OUT_TILES if wg == 1 else 2 * 32 * wg, out.dtype)]
        pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
        entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
    dev = x.device()
    addrs = (x.buffer_address(), out.buffer_address())
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pks = entry["pks"]
        pks[0].common_runtime_args = [addrs[0]]
        pks[1].common_runtime_args = [addrs[1]]
        mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
    ttnn.generic_op([x, out], mpd)
    return out


def tile_rows_ok(x, out):
    xs, os_ = [int(d) for d in x.shape], [int(d) for d in out.shape]
    return (len(xs) == 3 and len(os_) == 4 and xs[0] == os_[0] == 1 and os_[3] == TILE * TILE
            and xs[1] == os_[1] * TILE and xs[2] == os_[2] * TILE and os_[2] % TILE == 0
            and x.dtype == out.dtype == ttnn.bfloat16 and x.layout == out.layout == ttnn.TILE_LAYOUT
            and x.memory_config().memory_layout == out.memory_config().memory_layout
            == ttnn.TensorMemoryLayout.INTERLEAVED)


def tile_rows(x, out, grid):
    """out[0, i, j, p*32 + q] = x[0, i*32 + p, j*32 + q]: every 32x32 tile of x becomes one row of 1024."""
    assert tile_rows_ok(x, out)
    R, L = int(out.shape[1]), int(out.shape[2])
    key = ("rows", R, L, tuple(grid), x.memory_config(), out.memory_config(), OUT_TILES, WB)
    entry = _CACHE.get(key)
    if entry is None:
        gx, gy = grid
        ncores = gx * gy
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        nu = R * (L // TILE)  # unit (i, jb): 32 input tiles in, 32 output tiles out, both consecutive pages
        rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        u0 = 0
        for c in range(ncores):
            n = nu // ncores + (c < nu % ncores)
            rd[c % gx][c // gx] = wr[c % gx][c // gx] = [c, n, ncores] if RR else [u0, n, 1]
            cp[c % gx][c // gx] = [n]
            u0 += n
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        src = ttnn.KernelDescriptor.SourceType.FILE_PATH
        reader = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_rows.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=acc(x), runtime_args=rd, common_runtime_args=[0],
            config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer_rows.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[WB] + acc(out), runtime_args=wr, common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
            compile_time_args=[0, 0, 0, 0], runtime_args=cp,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False))
        cbs = [_cb(0, core_grid, 16), _cb(1, core_grid, 32), _cb(16, core_grid, OUT_TILES)]
        pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
        entry = _CACHE[key] = {"pd": pd, "pks": list(pd.kernels)}
    dev = x.device()
    addrs = (x.buffer_address(), out.buffer_address())
    mpd = MG.bound_mpd(entry, dev, addrs)
    if mpd is None:
        pks = entry["pks"]
        pks[0].common_runtime_args = [addrs[0]]
        pks[1].common_runtime_args = [addrs[1]]
        mpd = MG.remember_bound_mpd(entry, dev, addrs, entry["pd"])
    ttnn.generic_op([x, out], mpd)
    return out
