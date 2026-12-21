"""Pack the first K columns (K in {1, 2, 4}) of a bf16 TILE [1, N, N_pad, 32] tensor
into a compact bf16 ROW_MAJOR [N, N_pad * K] tensor before D2H transfer.

Avoids PCIe transfer of the 30-31 padded zero columns in each tile (16x-32x smaller D2H)
and skips stock untilize_with_unpadding overhead on narrow 4D tensors. Bit-exact.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import core_split

KERNEL = Path(__file__).resolve().parent / "kernels" / "pack_cols" / "pack_cols.cpp"
TILE = 32
CB_IN = 0
CB_OUT = 1
HALF_TILE_BYTES = 1024  # Face 0 (512 B) + Face 2 (512 B)

STATS = [0, 0]  # (calls, fallback_or_skip)
_CACHE: dict = {}


def ok(t, k: int) -> bool:
    if k not in (1, 2, 4):
        return False
    if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or len(t.shape) != 4:
        return False
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return False
    b, n, w, c = (int(x) for x in t.shape)
    ps = t.padded_shape
    if b != 1 or n < 32 or int(ps[3]) != TILE or c < k or c > TILE:
        return False
    w_pad = int(ps[2])
    if w_pad % TILE != 0 or w_pad < TILE or (w_pad // TILE) > 32:
        return False
    # Output row bytes must be a multiple of 64 B (guaranteed for w_pad >= 32, k >= 1).
    return (w_pad * k * 2) % 64 == 0 and int(ps[1]) == n


def _build(src, dst, n: int, mt: int, k: int):
    dev = src.device()
    g = dev.compute_with_storage_grid_size()
    out_row_bytes = mt * TILE * k * 2
    _num_cores, core_grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, n)
    rt = ttnn.RuntimeArgs()
    r0 = 0
    for group, per in ((cg1, w1), (cg2, w2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rt[cx][cy] = [r0, per]
                    r0 += per
    assert r0 == n, (r0, n)
    acc = (ttnn.TensorAccessorArgs(src).get_compile_time_args()
           + ttnn.TensorAccessorArgs(dst).get_compile_time_args())
    fmt_in = ttnn.CBFormatDescriptor(buffer_index=CB_IN, data_format=ttnn.bfloat16, page_size=HALF_TILE_BYTES)
    fmt_out = ttnn.CBFormatDescriptor(buffer_index=CB_OUT, data_format=ttnn.bfloat16, page_size=out_row_bytes)
    # Double-buffer both CBs so reader prefetches row i+1 while writer packs+writes row i.
    cbs = [
        ttnn.CBDescriptor(total_size=2 * mt * HALF_TILE_BYTES, core_ranges=core_grid, format_descriptors=[fmt_in]),
        ttnn.CBDescriptor(total_size=2 * out_row_bytes, core_ranges=core_grid, format_descriptors=[fmt_out]),
    ]
    ks = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=core_grid,
            runtime_args=rt,
            common_runtime_args=[0, 0],
            config=config,
            compile_time_args=[writer, CB_IN, CB_OUT, mt, k, out_row_bytes, *acc],
        )
        for writer, config in ((0, ttnn.ReaderConfigDescriptor()), (1, ttnn.WriterConfigDescriptor()))
    ]
    return {"ks": ks, "cbs": cbs}


def pack(src, k: int):
    """Return a compact ROW_MAJOR bf16 tensor of shape [N, N_pad * K]."""
    if not ok(src, k):
        STATS[1] += 1
        return None
    ps = src.padded_shape
    n = int(ps[1])
    w_pad = int(ps[2])
    mt = w_pad // TILE
    dev = src.device()
    dst = ttnn.empty([n, w_pad * k], dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev)
    key = (dev.id(), n, mt, k,
           tuple(ttnn.TensorAccessorArgs(src).get_compile_time_args()),
           tuple(ttnn.TensorAccessorArgs(dst).get_compile_time_args()))
    e = _CACHE.get(key)
    if e is None:
        e = _CACHE[key] = _build(src, dst, n, mt, k)
    for kd in e["ks"]:
        kd.common_runtime_args = [src.buffer_address(), dst.buffer_address()]
    STATS[0] += 1
    ttnn.generic_op([src, dst], ttnn.ProgramDescriptor(kernels=e["ks"], semaphores=[], cbs=e["cbs"]))
    return dst
