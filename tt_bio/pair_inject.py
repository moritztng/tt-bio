# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fused Blackhole parcae pair injection: znew = a * zt + LayerNorm(base + refined) @ b_t.

Replaces five 4D pair ops per recycle (add, layer_norm, _pair_mm, multiply, add) with one
resident-weight program writing zt in place: 1,608 MB -> 536 MB DRAM traffic per recycle.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from . import core_split
from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_inject"
TILE = 32
BF16_TILE = 2048
FP32_TILE = 4096

MB = 2
MCAST = True
LN_FAST = True
LN_BLK = 4

_CACHE: dict = {}
STATS = [0, 0]  # served, declined


def _cb(idx, core_grid, tiles, dtype=ttnn.bfloat16):
    tb = MG.tile_bytes(dtype)
    return ttnn.CBDescriptor(
        total_size=tiles * tb,
        core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)],
    )


def _mcast_args(device, gx, gy):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return (
        [lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
        [ttnn.SemaphoreDescriptor(id=i, core_type=ttnn.CoreType.WORKER, core_ranges=grid, initial_value=0)
         for i in (0, 1)],
    )


def _scaler_bits(k):
    import torch

    b = int(torch.tensor(1.0 / k, dtype=torch.bfloat16).view(torch.uint16).item())
    return (b << 16) | b


def _eps_bits(eps):
    return struct.unpack("<I", struct.pack("<f", float(eps)))[0]


def _build(base, refined, ln_w, ln_b, b_t, at, zt, ckc, eps):
    dev = base.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    K, N = int(b_t.padded_shape[-2]), int(b_t.padded_shape[-1])
    kt, nt = K // TILE, N // TILE
    mt = int(base.padded_shape[-3]) * int(base.padded_shape[-2]) // TILE
    if len(base.padded_shape) == 4:
        mt *= int(base.padded_shape[0])
    mb = MB if mt % MB == 0 else 1
    sbw = 4 if nt % 4 == 0 else (2 if nt % 2 == 0 else 1)
    nblk_total = mt // mb

    mcast = bool(MCAST) and gx * gy > 1 and nblk_total >= gx * gy
    if mcast:
        ncores = gx * gy
        core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
        mc_args, sems = _mcast_args(dev, gx, gy)
        splits = []
        off = 0
        for c in range(ncores):
            n = nblk_total // ncores + (c < nblk_total % ncores)
            splits.append((c // gy, c % gy, off * mb, n))
            off += n
    else:
        ncores, core_grid, cg1, cg2, w1, w2 = core_split.split_work_to_cores(g, nblk_total, gx * gy)
        mc_args, sems = [], []
        splits = []
        off = 0
        for c in range(ncores):
            n = w1 if c < (nblk_total % ncores if w1 != w2 else ncores) else w2
            splits.append((c // gy, c % gy, off * mb, n))
            off += n

    rd_args = ttnn.RuntimeArgs()
    cp_args = ttnn.RuntimeArgs()
    wr_args = ttnn.RuntimeArgs()
    for idx, (cx, cy, m0, nb) in enumerate(splits):
        rd_args[cx][cy] = [m0, nb, 1 if idx == 0 else 0] if mcast else [m0, nb]
        cp_args[cx][cy] = [nb]
        wr_args[cx][cy] = [m0, nb]

    mk, mn = mb * kt, mb * nt
    cbs = [
        _cb(0, core_grid, kt * nt, ttnn.bfloat16),       # cb_w
        _cb(1, core_grid, 2 * mk, ttnn.bfloat16),        # cb_b
        _cb(2, core_grid, 2 * mn, ttnn.bfloat16),        # cb_out
        _cb(3, core_grid, 2 * mk, ttnn.bfloat16),        # cb_ref
        _cb(4, core_grid, mk, ttnn.bfloat16),            # cb_s
        _cb(5, core_grid, mk, ttnn.bfloat16),            # cb_ln
        _cb(6, core_grid, mn, ttnn.bfloat16),            # cb_p
        _cb(7, core_grid, 2 * mn, ttnn.bfloat16),        # cb_z
        _cb(8, core_grid, kt, ttnn.bfloat16),            # cb_gamma
        _cb(9, core_grid, kt, ttnn.bfloat16),            # cb_beta
        _cb(10, core_grid, 1, ttnn.bfloat16),            # cb_scaler
        _cb(11, core_grid, 1, ttnn.float32),             # cb_eps
        _cb(12, core_grid, 1, ttnn.float32),             # cb_mean
        _cb(13, core_grid, 1, ttnn.float32),             # cb_var
        _cb(14, core_grid, 1, ttnn.float32),             # cb_rstd
        _cb(16, core_grid, kt, ttnn.float32),            # cb_xc
        _cb(17, core_grid, kt, ttnn.float32),            # cb_tmp
        _cb(18, core_grid, nt, ttnn.bfloat16),           # cb_a
    ]

    rd_ct = [kt, nt, mb, _scaler_bits(K), _eps_bits(eps)]
    for t in (base, refined, b_t, ln_w, ln_b, at):
        rd_ct += list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wr_ct = [nt, mb] + list(ttnn.TensorAccessorArgs(zt).get_compile_time_args())
    cp_ct = [kt, nt, mb, sbw]

    rd_def = [("PI_MCAST", "1" if mcast else "0")]
    cp_def = [
        ("REDUCE_OP", "PoolType::SUM"),
        ("REDUCE_DIM", "ReduceDim::REDUCE_ROW"),
        ("LN_BLK", str(int(LN_BLK))),
        ("LN_PACK_BLK", "1"),
        ("LN_FAST_MEAN", "1" if LN_FAST else "0"),
        ("LN_FAST_VAR", "1" if LN_FAST else "0"),
    ]
    fid, fp32_acc, _ = ckc[:3]
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        core_ranges=core_grid,
        compile_time_args=rd_ct,
        defines=rd_def,
        runtime_args=rd_args,
        common_runtime_args=[base.buffer_address(), refined.buffer_address(), b_t.buffer_address(),
                             ln_w.buffer_address(), ln_b.buffer_address(), at.buffer_address()] + mc_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        core_ranges=core_grid,
        compile_time_args=wr_ct,
        runtime_args=wr_args,
        common_runtime_args=[zt.buffer_address()],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        core_ranges=core_grid,
        compile_time_args=cp_ct,
        defines=cp_def,
        runtime_args=cp_args,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid,
            fp32_dest_acc_en=bool(fp32_acc),
            dst_full_sync_en=False,
            math_approx_mode=False,
        ),
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "mc": mc_args}


def fused_inject(base, refined, ln_w, ln_b, b_t, at, zt, ckc, eps=1e-5):
    """Update zt in place: zt = at * zt + LayerNorm(base + refined) @ b_t. Returns zt or None."""
    if ops.taping():
        STATS[1] += 1
        return None
    if (base.dtype != ttnn.bfloat16 or refined.dtype != ttnn.bfloat16 or zt.dtype != ttnn.bfloat16
            or b_t.dtype != ttnn.bfloat16 or ln_w.dtype != ttnn.bfloat16 or ln_b.dtype != ttnn.bfloat16
            or at.dtype != ttnn.bfloat16):
        STATS[1] += 1
        return None
    if tuple(base.padded_shape) != tuple(refined.padded_shape) or tuple(base.padded_shape) != tuple(zt.padded_shape):
        STATS[1] += 1
        return None
    K, N = int(b_t.padded_shape[-2]), int(b_t.padded_shape[-1])
    if K != N or K % TILE != 0 or K > 512 or int(base.padded_shape[-1]) != K:
        STATS[1] += 1
        return None
    ckc_t = MG.ckc_args(ckc)
    spec = lambda t: (tuple(int(d) for d in t.padded_shape), str(t.dtype), str(t.memory_config()))
    key = (base.device().id(), spec(base), spec(refined), spec(b_t), spec(ln_w), spec(ln_b), spec(at), spec(zt),
           tuple(str(c) for c in ckc_t), float(eps), MB, bool(MCAST), bool(LN_FAST), int(LN_BLK))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(base, refined, ln_w, ln_b, b_t, at, zt, ckc_t, eps)
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [base.buffer_address(), refined.buffer_address(), b_t.buffer_address(),
                                  ln_w.buffer_address(), ln_b.buffer_address(), at.buffer_address()] + entry["mc"]
    writer.common_runtime_args = [zt.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    ttnn.generic_op([base, refined, b_t, ln_w, ln_b, at, zt], pd)
    STATS[0] += 1
    return zt
