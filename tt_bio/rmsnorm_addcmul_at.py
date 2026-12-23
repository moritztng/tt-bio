"""Fused ``x[.., x_off:x_off+W] + rms_norm(a, eps) * (sigmoid(z) if sig_z else z)[.., z_off:z_off+W]``.

Replaces the DiT's ``ttnn.rms_norm(a)`` + ``addcmul_at(sb, an, sc, ...)`` pair in ``_adaln_at``
(72 calls/step) with one kernel: one row of ``WT`` bf16 tiles stays resident in ``CB_A`` while
``rstd`` is reduced via ``acc_to_dest`` + single-tile matmul scaler, then ``an = a * rstd`` is
rounded to bf16 and combined with ``x`` and ``z`` windows in ``GRAN``-tile chunks.
"""

from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

from . import core_split
from . import mm_generic as _MMG
from . import ops as _ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "rmsnorm_addcmul_at"

TILE = 32
_GRAN = 4
CB_A, CB_SCALER, CB_TMP, CB_RSTD, CB_AN, CB_X, CB_Z, CB_OUT = 0, 1, 2, 3, 4, 5, 6, 16
_TILE_BYTES = {ttnn.float32: 4096, ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}

_CACHE: dict = {}
_SCALERS: dict = {}
STATS = [0, 0]


def _facts(t):
    shape = [int(d) for d in t.shape]
    lead = 1
    for d in shape[:-2]:
        lead *= d
    return (
        shape,
        lead * ((shape[-2] + TILE - 1) // TILE),
        (shape[-1] + TILE - 1) // TILE,
        lead,
        t.dtype,
        t.layout,
        t.memory_config(),
    )


def _scaler(device, width: int):
    key = (device.id(), width)
    t = _SCALERS.get(key)
    if t is None:
        v = torch.full((1, 1, TILE, TILE), 1.0 / float(width), dtype=torch.float32)
        t = ttnn.from_torch(v, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device,
                            memory_config=ttnn.DRAM_MEMORY_CONFIG)
        _SCALERS[key] = t
    return t


def _rows(f, ht: int) -> int:
    return ht if f[1] == ht else -(-f[0][-2] // TILE)


def _ok(f, fa, ht: int, is_a: bool) -> bool:
    rows = f[1] == ht or (not is_a and f[0][-2] == fa[0][-2] and f[3] >= 1)
    dt = f[4] == ttnn.bfloat16 if is_a else f[4] in (ttnn.bfloat16, ttnn.bfloat8_b)
    return (
        dt
        and f[5] == ttnn.TILE_LAYOUT
        and rows
        and f[6].memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _build(a, x, z, out, scaler, device, ht: int, wt: int, fa, fx, fz, eps: float, sig_z: bool):
    g = device.compute_with_storage_grid_size()
    num_cores, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, ht, 0)

    def cb(idx, dt, n_tiles):
        b = _TILE_BYTES[dt]
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=b)
        return ttnn.CBDescriptor(total_size=n_tiles * b, core_ranges=core_grid, format_descriptors=[fmt])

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
    assert first == ht, (first, ht)

    reader_ct = [_GRAN, wt, fa[2], fx[2], fz[2], _rows(fa, ht), _rows(fx, ht), _rows(fz, ht)]
    for t in (a, x, z, scaler):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [_GRAN, wt] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * 6,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    defines = [("RMS_ADDCMUL_SIG_Z", "1")] if sig_z else []
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=core_grid,
        compile_time_args=[_GRAN, wt, eps_bits],
        defines=defines,
        runtime_args=compute_rt,
        config=cfg,
    )
    cbs = [
        cb(CB_A, ttnn.bfloat16, wt),
        cb(CB_SCALER, ttnn.float32, 1),
        cb(CB_TMP, ttnn.float32, 1),
        cb(CB_RSTD, ttnn.float32, 1),
        cb(CB_AN, ttnn.bfloat16, _GRAN),
        cb(CB_X, x.dtype, 2 * _GRAN),
        cb(CB_Z, z.dtype, 2 * _GRAN),
        cb(CB_OUT, out.dtype, 2 * _GRAN),
    ]
    return {"kernels": [reader, writer, compute], "cbs": cbs}


@_ops.fused_kernel("rmsnorm_addcmul_at")
def rmsnorm_addcmul_at(a, x, z, width, x_off=0, z_off=0, eps=1e-6, sig_z=False,
                       out_dtype=None, memory_config=None):
    """Fused ``x[.., x_off:x_off+width] + rms_norm(a, eps) * (sig(z) if sig_z else z)[.., z_off:z_off+width]``.

    Returns None when the operands are not eligible; caller falls back to rms_norm + addcmul_at.
    """
    fa, fx, fz = _facts(a), _facts(x), _facts(z)
    ht = fa[1]
    if (
        width % TILE
        or x_off % TILE
        or z_off % TILE
        or fa[0][-1] != width
        or width > 32 * TILE
        or not (_ok(fa, fa, ht, True) and _ok(fx, fa, ht, False) and _ok(fz, fa, ht, False))
        or x_off + width > fx[0][-1]
        or z_off + width > fz[0][-1]
        or (out_dtype or ttnn.bfloat16) not in _TILE_BYTES
        or _ops.declines_under_tape("rmsnorm_addcmul_at")
    ):
        STATS[1] += 1
        return None
    STATS[0] += 1
    wt = width // TILE
    device = a.device()
    out_dtype = out_dtype or ttnn.bfloat16
    out_mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    scaler = _scaler(device, width)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(fa[0]), out_dtype, ttnn.TILE_LAYOUT, device, out_mc
    )
    key = (
        device.id(), ht, wt, fa[2], fx[1:3], fz[1:3],
        fx[4], fz[4], out_dtype,
        fa[6].buffer_type, fx[6].buffer_type, fz[6].buffer_type,
        scaler.memory_config().buffer_type, out_mc.buffer_type,
        float(eps), bool(sig_z),
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(a, x, z, out, scaler, device, ht, wt, fa, fx, fz, eps, bool(sig_z))
    common_r = [
        a.buffer_address(), x.buffer_address(), x_off // TILE,
        z.buffer_address(), z_off // TILE, scaler.buffer_address(),
    ]
    common_w = [out.buffer_address()]
    addrs = tuple(common_r) + tuple(common_w)
    mpd = _MMG.bound_mpd(entry, device, addrs)
    if mpd is None:
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
        mpd = _MMG.remember_bound_mpd(entry, device, addrs, pd)
    return ttnn.generic_op([a, x, z, scaler, out], mpd)
