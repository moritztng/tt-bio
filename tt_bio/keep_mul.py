"""ESMFold2's LM dropout mask applied straight from the packed keep words: `t` where the row's keep bit is set, else 0.

`_unpack_keep_dev` rebuilds the bfloat16 0/1 mask from the int32 words in 32 slabs (a shift, an and and a
typecast each), concatenates them into a pair-sized tensor and then multiplies the pair into it: ~100 ttnn calls
and two extra pair-sized passes a loop. This program reads each word tile once, then the pair tiles it covers (up
to 32), and writes the selected values, so the mask is never built. The select moves bits and does no arithmetic, so the result is
`mask * t` exactly (the 1/(1-p) scale stays the caller's ttnn multiply). Declines (returns None) on anything but
a bfloat16 TILE interleaved pair and an int32 TILE word tensor of the same last two dims.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import core_split

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "keep_mul"
DEPTH = 4
_NUM_CBS = 64
_CACHE: dict = {}
#: (served, declined), cumulative.
STATS = [0, 0]


def _build(device, units, tp, w, halves, n, t, wt, out):
    g = device.compute_with_storage_grid_size()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, units, 0)

    def cb(idx, fmt, page):
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page)
        return ttnn.CBDescriptor(total_size=DEPTH * page, core_ranges=grid, format_descriptors=[f])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per_core]
                    first += per_core
    assert first == units, (first, units)
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[tp, w, halves, n] + list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        + list(ttnn.TensorAccessorArgs(wt).get_compile_time_args()),
        runtime_args=rd, common_runtime_args=[0, 0], config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[tp, w, halves, n] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()),
        runtime_args=wr, common_runtime_args=[0], config=ttnn.WriterConfigDescriptor())
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    modes[1] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[tp, w, halves, n], runtime_args=cp, config=cfg)
    cbs = [cb(0, ttnn.bfloat16, 2048), cb(1, ttnn.int32, 4096), cb(16, ttnn.bfloat16, 2048)]
    return [reader, writer, compute], cbs


def keep_mul(t, wt, halves):
    """`concat(slabs of wt) * t` as `_unpack_keep_dev` + `ttnn.multiply_` compute it, a new tensor; None to decline.

    `t` is the [B, n, n, C] bfloat16 pair, `wt` the [B, W, n, C] int32 words on the device, `halves` the
    `_unpack_keep_dev` slab-to-bit stride (2 for `_fold_words` pairs, 1 for plain 16-bit words)."""
    ok = (t.dtype == ttnn.bfloat16 and wt.dtype == ttnn.int32 and t.layout == wt.layout == ttnn.TILE_LAYOUT
          and len(t.shape) == len(wt.shape) == 4 and int(t.shape[0]) == int(wt.shape[0]) == 1
          and list(t.padded_shape)[2:] == list(wt.padded_shape)[2:]
          and t.memory_config().memory_layout == wt.memory_config().memory_layout
          == ttnn.TensorMemoryLayout.INTERLEAVED)
    if not ok:
        STATS[1] += 1
        return None
    ps = [int(d) for d in t.padded_shape]
    tp = (ps[2] // 32) * (ps[3] // 32)
    w = int(wt.shape[1])
    n = ps[1]
    if w > n:
        STATS[1] += 1
        return None
    device = t.device()
    out = ttnn.allocate_tensor_on_device(t.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, t.memory_config())
    key = (device.id(), n, tp, w, halves)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(device, w * tp, tp, w, halves, n, t, wt, out)
    (reader, writer, compute), cbs = entry
    reader.common_runtime_args = [t.buffer_address(), wt.buffer_address()]
    writer.common_runtime_args = [out.buffer_address()]
    STATS[0] += 1
    return ttnn.generic_op([t, wt, out], ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs))
