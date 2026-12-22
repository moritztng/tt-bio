"""Fused C++ EDM pre/post step kernels (`tt_bio/kernels/edm_step/`).

Shared across diffusion models (ESMFold2, OpenFold3, Boltz-2, Mol-1) using exact
host 3x3 Kabsch SVD (`np.linalg.svd` on `[B, 3, 3]`, ~0.02 ms/step):
- `edm_step_pre`: rigid align + Euler update + masked center + random rot/trans + noise +
  direct bf16 TILE_LAYOUT pack into `r_in [B, Na, 6]` (padded `[B, Na, 32]`).
  Also supports `finalize_only=1` to write the final aligned coords once.
- `edm_step_post`: `x_den = c_skip * x_noisy + c_out * r_up` + weighted centroids +
  cross-covariance `H = (w_u * (x_den - mu_gt))^T @ (x_noisy - mu)` -> `[B, 16]` fp32 RM.

All coordinates are stored in `[B, Na // 32, 96]` fp32 ROW_MAJOR (384 B/page, 16 B aligned).
"""
from __future__ import annotations

from pathlib import Path

import ttnn

KDIR = Path(__file__).resolve().parent / "kernels" / "edm_step"
K_PRE = str(KDIR / "pre.cpp")
K_POST = str(KDIR / "post.cpp")

_PRE_CACHE: dict = {}
_POST_CACHE: dict = {}


def _cb(idx: int, crs, dtype, page_size: int, total_size: int):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)],
    )


def _plan_cores(dev, B: int, nt_a: int):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = gx * gy
    cpb = max(1, min(ncores // B, nt_a))
    used = B * cpb
    ranges = []
    # Build contiguous CoreRangeSet for logical cores 0..used-1 in row-major order
    full_rows, rem = divmod(used, gx)
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    crs = ttnn.CoreRangeSet(ranges)
    q, r = divmod(nt_a, cpb)
    max_tr = q + (1 if r else 0)
    per_batch = []
    for b in range(B):
        coords = []
        for bi in range(cpb):
            idx = b * cpb + bi
            coords.append((idx % gx, idx // gx))
        per_batch.append(coords)
    # Build per-core runtime args
    rta = ttnn.RuntimeArgs()
    for b in range(B):
        coords = per_batch[b]
        red_lx, red_ly = coords[0]
        rp = dev.worker_core_from_logical_core(ttnn.CoreCoord(red_lx, red_ly))
        flat_phys = []
        for lx, ly in coords:
            pc = dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
            flat_phys.extend([int(pc.x), int(pc.y)])
        cur = 0
        for bi, (lx, ly) in enumerate(coords):
            cnt = q + (1 if bi < r else 0)
            args = [b, bi, cur, cnt, int(rp.x), int(rp.y), cpb]
            if cpb > 1:
                args.extend(flat_phys if bi == 0 else [0] * (2 * cpb))
            rta[lx][ly] = args
            cur += cnt
    return crs, cpb, max_tr, rta, (gx, gy)


def _evict_stale(cache: dict, gen: int):
    for k in [k for k in cache if k[0] != gen]:
        cache.pop(k, None)


def edm_step_pre(xc, xd, mu_gt, mask, noise, meta, x_noisy_out, r_in_out, B: int, Na: int):
    """Run fused fp32 `edm_step_pre` into preallocated `x_noisy_out` and `r_in_out`."""
    assert Na % 32 == 0
    nt_a = Na // 32
    dev = xc.device()
    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    gs = dev.compute_with_storage_grid_size()
    key = (
        gen, id(dev), int(gs.x), int(gs.y), B, nt_a,
        xc.memory_config().buffer_type, xd.memory_config().buffer_type,
        mu_gt.memory_config().buffer_type, mask.memory_config().buffer_type,
        noise.memory_config().buffer_type, meta.memory_config().buffer_type,
        x_noisy_out.memory_config().buffer_type, r_in_out.memory_config().buffer_type,
    )
    prog = _PRE_CACHE.get(key)
    cras = [
        xc.buffer_address(), xd.buffer_address(), mu_gt.buffer_address(), mask.buffer_address(),
        noise.buffer_address(), meta.buffer_address(), x_noisy_out.buffer_address(), r_in_out.buffer_address(),
    ]
    if prog is None:
        _evict_stale(_PRE_CACHE, gen)
        crs, cpb, max_tr, rta, _ = _plan_cores(dev, B, nt_a)
        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cbs = [
            _cb(0, crs, f32, 384, max(1, max_tr) * 384),
            _cb(1, crs, f32, 384, max(1, max_tr) * 384),
            _cb(2, crs, f32, 384, max(1, max_tr) * 384),
            _cb(3, crs, f32, 128, max(1, max_tr) * 128),
            _cb(4, crs, f32, 16, 16),
            _cb(5, crs, f32, 128, 128),
            _cb(6, crs, bf16, 2048, max(1, max_tr) * 2048),
            _cb(7, crs, f32, 32, (cpb + 1) * 32),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        ct = [nt_a, cpb]
        for t in (xc, xd, mu_gt, mask, noise, meta, x_noisy_out, r_in_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        k = ttnn.KernelDescriptor(
            kernel_source=K_PRE, core_ranges=crs, compile_time_args=ct,
            runtime_args=rta, common_runtime_args=cras,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=sems)
        _PRE_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = cras
    return ttnn.generic_op([xc, xd, mu_gt, mask, noise, meta, x_noisy_out, r_in_out], prog)


def edm_step_post(r_up, x_noisy, w_u, meta, xd_out, xc_out, mu_gt_out, H_out, B: int, Na: int):
    """Run fused fp32 `edm_step_post` into preallocated `xd_out`, `xc_out`, `mu_gt_out`, `H_out`."""
    assert Na % 32 == 0
    nt_a = Na // 32
    dev = r_up.device()
    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    gs = dev.compute_with_storage_grid_size()
    key = (
        gen, id(dev), int(gs.x), int(gs.y), B, nt_a,
        r_up.memory_config().buffer_type, x_noisy.memory_config().buffer_type,
        w_u.memory_config().buffer_type, meta.memory_config().buffer_type,
        xd_out.memory_config().buffer_type, xc_out.memory_config().buffer_type,
        mu_gt_out.memory_config().buffer_type, H_out.memory_config().buffer_type,
    )
    prog = _POST_CACHE.get(key)
    cras = [
        r_up.buffer_address(), x_noisy.buffer_address(), w_u.buffer_address(), meta.buffer_address(),
        xd_out.buffer_address(), xc_out.buffer_address(), mu_gt_out.buffer_address(), H_out.buffer_address(),
    ]
    if prog is None:
        _evict_stale(_POST_CACHE, gen)
        crs, cpb, max_tr, rta, _ = _plan_cores(dev, B, nt_a)
        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        cbs = [
            _cb(0, crs, f32, 384, max(1, max_tr) * 384),
            _cb(1, crs, f32, 384, max(1, max_tr) * 384),
            _cb(2, crs, f32, 128, max(1, max_tr) * 128),
            _cb(3, crs, bf16, 2048, max(1, max_tr) * 2048),
            _cb(4, crs, f32, 128, 128),
            _cb(5, crs, f32, 384, max(1, max_tr) * 384),
            _cb(6, crs, f32, 48, cpb * 48 + 96),
        ]
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=2, core_ranges=crs, initial_value=0),
        ]
        ct = [nt_a, cpb]
        for t in (r_up, x_noisy, w_u, meta, xd_out, xc_out, mu_gt_out, H_out):
            ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        k = ttnn.KernelDescriptor(
            kernel_source=K_POST, core_ranges=crs, compile_time_args=ct,
            runtime_args=rta, common_runtime_args=cras,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=sems)
        _POST_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = cras
    return ttnn.generic_op([r_up, x_noisy, w_u, meta, xd_out, xc_out, mu_gt_out, H_out], prog)
