"""A recycle's pair input as one program: `rne_bf16(init + rms0(z) * g @ W)` for the pair tensors [B, n, n, C].

The composed path is rms_norm, a projection and `rne_add`, three programs that each cross DRAM with a pair-sized
tensor. This one reads z and init once and writes the sum (kernels/pair_recycle/compute.cpp): the norm weight g
folds into the projection on the host, the norm's scale follows the projection, and the add is rounded to even
once, as `rne_add` does. Not bit-identical to the composed path, which rounds the norm and the projection to
bfloat16 on the way; both are graded against float64 by perf/rfd4/e2e/recycle_fused.py. z and init are each
bfloat16 or bfloat8_b; the output takes z's dtype, and a bfloat8_b output is packed from the float32 sum.
"""
from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from . import core_split
from . import ops as _ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_recycle"
W_CB, Z_CB, ONE_CB, I_CB, SQ_CB, S_CB, OUT_CB = 0, 1, 2, 3, 4, 5, 16
_TILE = 32 * 32 * 2
_PAGE = {ttnn.bfloat16: _TILE, ttnn.bfloat8_b: 32 * 32 + 64, ttnn.float32: 2 * _TILE}
_DEPTH = 2            # units of z, init and out in flight per core
_L1_BUDGET = 1100 * 1024
_NUM_CBS = 64         # `unpack_to_dest_mode` is indexed by CB id
_CACHE: dict = {}


def weight(norm_w, proj_w, device):
    """W' [1, 1, C, C] bf16 from the RMSNorm weight [C] and the projection's torch weight [C_out, C_in]:
    W'[ci, co] = g[ci] * W[co, ci], formed in float64."""
    w = (norm_w.double()[:, None] * proj_w.double().t()).float()
    return ttnn.from_torch(w.reshape(1, 1, *w.shape), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


def _l1(kt: int) -> int:
    return (kt * kt + 1 + 2 * _DEPTH * kt + kt + 2 + _DEPTH * kt) * _TILE


def eligible(z, init, wt) -> bool:
    """z [B, n, n, C] bf16 and init bf16 or bfp8, TILE in DRAM, n and C tile multiples, no padding; W' [1, 1, C, C] bf16."""
    if _ops.declines_under_tape("pair_recycle", z, init, wt):
        return False
    # A bfloat8_b z returns non-finite values on Wormhole (recycle_fused.py --probe; init and the output as
    # bfloat8_b are right), so the bfp8 pair stream keeps the composed path until that is found.
    if wt.dtype != ttnn.bfloat16 or z.dtype != ttnn.bfloat16 or init.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return False
    if any(t.layout != ttnn.TILE_LAYOUT
           or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
           or t.memory_config().buffer_type != ttnn.BufferType.DRAM for t in (z, init, wt)):
        return False
    zs, ws = [int(d) for d in z.padded_shape], [int(d) for d in wt.padded_shape]
    if zs != [int(d) for d in z.shape] or zs != [int(d) for d in init.padded_shape] or len(zs) != 4:
        return False
    return zs[2] % 32 == 0 and zs[3] % 32 == 0 and ws[-2:] == [zs[3], zs[3]] and _l1(zs[3] // 32) <= _L1_BUDGET


def pair_recycle(z, init, wt, eps, fidelity=ttnn.MathFidelity.HiFi4, out_dtype=None):
    """`init + rms0(z) @ W'` rounded once into a new tensor shaped like z, in z's dtype unless `out_dtype` (bfloat16 or
    bfloat8_b) says otherwise. Check `eligible` first."""
    device = z.device()
    B, rows, n, c = (int(d) for d in z.padded_shape)
    kt, nt = c // 32, n // 32
    zd, idt, od = z.dtype, init.dtype, out_dtype or z.dtype
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, rows, n, c]), od, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    key = (device.id(), B, rows, n, c, float(eps), fidelity, zd, idt, od)
    if key not in _CACHE:
        g = device.compute_with_storage_grid_size()
        units = B * rows * nt
        _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, units, 0)

        def cb(idx, tiles, dt=ttnn.bfloat16):
            size = _PAGE[dt]
            fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=size)
            return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=grid, format_descriptors=[fmt])

        cbs = [cb(W_CB, kt * kt), cb(Z_CB, _DEPTH * kt, zd), cb(ONE_CB, 1), cb(I_CB, _DEPTH * kt, idt), cb(SQ_CB, kt),
               cb(S_CB, 1, ttnn.float32), cb(OUT_CB, _DEPTH * kt, od)]
        rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
        first = 0
        for group, per in ((cg1, work1), (cg2, work2)):
            for cr in group.ranges():
                for cx in range(cr.start.x, cr.end.x + 1):
                    for cy in range(cr.start.y, cr.end.y + 1):
                        rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per]
                        first += per
        assert first == units, (first, units)
        bits = lambda f: struct.unpack("<I", struct.pack("<f", f))[0]  # noqa: E731
        acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
        path = ttnn.KernelDescriptor.SourceType.FILE_PATH
        src = lambda f: str(KERNEL_DIR / f)  # noqa: E731
        cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[S_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32   # the float32 scale reaches DEST whole
        cfg.unpack_to_dest_mode = modes
        reader = ttnn.KernelDescriptor(kernel_source=src("reader.cpp"), source_type=path, core_ranges=grid,
                                       compile_time_args=[kt] + acc(z) + acc(init) + acc(wt), runtime_args=rd,
                                       common_runtime_args=[0] * 3, config=ttnn.ReaderConfigDescriptor())
        writer = ttnn.KernelDescriptor(kernel_source=src("writer.cpp"), source_type=path, core_ranges=grid,
                                       compile_time_args=[kt] + acc(out), runtime_args=wr,
                                       common_runtime_args=[0], config=ttnn.WriterConfigDescriptor())
        compute = ttnn.KernelDescriptor(kernel_source=src("compute.cpp"), source_type=path, core_ranges=grid,
                                        compile_time_args=[kt, bits(1.0 / c), bits(float(eps))], runtime_args=cp,
                                        defines=[("PR_RNE", str(int(od == ttnn.bfloat16)))], config=cfg)
        _CACHE[key] = [reader, writer, compute], cbs
    kernels, cbs = _CACHE[key]
    kernels[0].common_runtime_args = [z.buffer_address(), init.buffer_address(), wt.buffer_address()]
    kernels[1].common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([z, init, wt, out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))
    return out
