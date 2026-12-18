"""`sigmoid(x)` on a bfloat16 tile tensor as one Tensix program, bit-identical to `ttnn.sigmoid`.

The token DiT's hoisted conditioning (`dit_shoist`) runs two [rows, 36864] linears a diffusion step whose sigmoid
ttnn applies as a separate unary pass. That pass reads and writes 72 MB at 512 rows, and on a p150a it takes 318 us
where a plain copy of the same bytes takes 201 us: the stock unary program hands one tile at a time between reader,
compute and writer through two-tile buffers, so the SFPU work cannot hide behind the DRAM stream.

This program runs the same SFPU routine (`sigmoid_tile` with a 16-bit DEST and exact mode, which is what ttnn's
unary uses for a bfloat16 tensor) on blocks of `GRAN` tiles with `DEPTH` blocks buffered each side, so the result is
the same bits and the reader keeps DRAM busy while the SFPU works. Declines (returns None) on anything but a
bfloat16 TILE interleaved tensor; the caller then runs `ttnn.sigmoid`.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import core_split

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "sig_bf16"
GRAN = 8      # tiles per DEST acquire: half of a 16-bit DEST
DEPTH = 8     # blocks buffered per side: 8 x 8 bf16 tiles = 128 KB a CB (4: 243 us, 8: 228, 12-16: no better)
_TILE = 2048
_CACHE: dict = {}
#: (served, declined), cumulative.
STATS = [0, 0]


def _build(device, num_tiles, src_bt, out_bt, x, out, gran, depth):
    g = device.compute_with_storage_grid_size()
    _, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, num_tiles, 0)

    def cb(idx):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=_TILE)
        return ttnn.CBDescriptor(total_size=depth * gran * _TILE, core_ranges=core_grid, format_descriptors=[fmt])

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    reader_rt[cx][cy] = [first, per_core]
                    compute_rt[cx][cy] = [per_core]
                    writer_rt[cx][cy] = [first, per_core]
                    first += per_core
    assert first == num_tiles, (first, num_tiles)
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid, compile_time_args=[gran] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()),
        runtime_args=reader_rt, common_runtime_args=[0], config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid, compile_time_args=[gran] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        runtime_args=writer_rt, common_runtime_args=[0], config=ttnn.WriterConfigDescriptor())
    # ttnn's unary program for a bfloat16 tensor: 16-bit DEST, exact (non-approximate) SFPU routines.
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=False,
                                       math_approx_mode=False)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid, compile_time_args=[gran], runtime_args=compute_rt, config=cfg)
    cbs = [cb(0), cb(16)]
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def sigmoid(x, memory_config=None, gran=GRAN, depth=DEPTH, in_place=False):
    """`ttnn.sigmoid(x)` as this program, a new tensor of x's shape (or `x` mutated when `in_place=True`);
    None where it declines."""
    mc = x.memory_config()
    if (x.dtype != ttnn.bfloat16 or x.layout != ttnn.TILE_LAYOUT
            or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        STATS[1] += 1
        return None
    ps = [int(d) for d in x.padded_shape]
    num_tiles = 1
    for d in ps[:-2]:
        num_tiles *= d
    num_tiles *= (ps[-2] // 32) * (ps[-1] // 32)
    if num_tiles == 0:
        STATS[1] += 1
        return None
    device = x.device()
    out_mc = mc if in_place else (memory_config or mc)
    out = x if in_place else ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, out_mc)
    key = (device.id(), num_tiles, mc.buffer_type, out_mc.buffer_type, gran, depth)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(device, num_tiles, mc.buffer_type, out_mc.buffer_type, x, out, gran, depth)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address()]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    STATS[0] += 1
    ttnn.generic_op([x, out], pd)
    return out
