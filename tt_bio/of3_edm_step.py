"""Fused fp32 OpenFold3 EDM pre/post step kernels (`tt_bio/kernels/of3_edm_step/`).

Replaces ~20 fp32 elementwise/matmul/layout/copy ops per diffusion step in
`rollout_many` with two 120-core kernels (zero Kabsch SVD, trace-safe):
- `of3_edm_pre`: masked mean reduction across `cpb` cores per batch item,
  `x_noisy = ((x - mean) @ rt + tr) * m + nz`, `x_nm = x_noisy * m`, and
  direct bf16 TILE_LAYOUT pack into `rl_out [B, NP, 3]` (padded `[B, NP, 32]`).
- `of3_edm_post`: updates `xl_buf` in-place from `ru` (bf16 TILE), `xn`, `xnm`,
  `m`, and `meta` (`alg_upd=True` for `alpha * xnm + beta * (ru * m)` or
  `alg_upd=False` for standard Euler step).

Coordinates are stored in `[B, NP // 32, 96]` fp32 ROW_MAJOR (384 B/page).
Both `fpu=True` (3-kernel TRISC hardware FPU, zero soft-float, compact RM I/O)
and `fpu=False` (1-kernel BRISC reference) paths are supported.
"""
from __future__ import annotations
from tt_bio.envflags import env_flag

import os
from pathlib import Path

import ttnn

KDIR = Path(__file__).resolve().parent / "kernels" / "of3_edm_step"
K_PRE = str(KDIR / "pre.cpp")
K_POST = str(KDIR / "post.cpp")
K_PRE_R = str(KDIR / "reader_pre.cpp")
K_PRE_W = str(KDIR / "writer_pre.cpp")
K_PRE_C = str(KDIR / "compute_pre.cpp")
K_POST_R = str(KDIR / "reader_post.cpp")
K_POST_W = str(KDIR / "writer_post.cpp")
K_POST_C = str(KDIR / "compute_post.cpp")

_PRE_CACHE: dict = {}
_POST_CACHE: dict = {}


def _cb(idx: int, crs, dtype, page_size: int, total_size: int):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)],
    )


def _evict_stale(cache: dict, gen: int):
    for k in [k for k in cache if k[0] != gen]:
        cache.pop(k, None)


def _plan_cores(dev, B: int, nt_a: int, with_peers: bool):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    ncores = gx * gy
    cpb = max(1, min(ncores // B, nt_a))
    used = B * cpb
    ranges = []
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
        per_batch.append([((b * cpb + bi) % gx, (b * cpb + bi) // gx) for bi in range(cpb)])
    rta_r = ttnn.RuntimeArgs()
    rta_w = ttnn.RuntimeArgs()
    rta_c = ttnn.RuntimeArgs()
    for b in range(B):
        coords = per_batch[b]
        red_lx, red_ly = coords[0]
        rp = dev.worker_core_from_logical_core(ttnn.CoreCoord(red_lx, red_ly))
        flat_phys = []
        if with_peers:
            for lx, ly in coords:
                pc = dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
                flat_phys.extend([int(pc.x), int(pc.y)])
        cur = 0
        for bi, (lx, ly) in enumerate(coords):
            cnt = q + (1 if bi < r else 0)
            rta_r[lx][ly] = [b, cur, cnt]
            rta_c[lx][ly] = [cnt]
            if with_peers:
                args = [b, bi, cur, cnt, int(rp.x), int(rp.y), cpb]
                if cpb > 1:
                    args.extend(flat_phys if bi == 0 else [0] * (2 * cpb))
                rta_w[lx][ly] = args
            else:
                rta_w[lx][ly] = [b, cur, cnt]
            cur += cnt
    return crs, cpb, max_tr, rta_r, rta_w, rta_c


def _default_fpu(fpu):
    if fpu is not None:
        return bool(fpu)
    return env_flag("TT_BIO_OF3_EDM_FPU", False)


def of3_edm_pre(x, m, nz, meta, xn_out, xnm_out, rl_out, B: int, NP: int, *, fpu: bool | None = None,
                bulk=None):
    """Run fused fp32 `of3_edm_pre` into preallocated `xn_out`, `xnm_out`, `rl_out`."""
    assert NP % 32 == 0
    nt_a = NP // 32
    nz_bf16 = 1 if nz.dtype == ttnn.bfloat16 else 0
    is_bulk = bulk is not None
    use_fpu = False if is_bulk else _default_fpu(fpu)
    dev = x.device()
    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    gs = dev.compute_with_storage_grid_size()
    if is_bulk:
        step_idx, st_meta, nproj_bulk, st_nproj, np_tiles = bulk
        extra_bt = (
            step_idx.memory_config().buffer_type, st_meta.memory_config().buffer_type,
            nproj_bulk.memory_config().buffer_type, st_nproj.memory_config().buffer_type,
            int(np_tiles),
        )
    else:
        extra_bt = None
    key = (
        gen, id(dev), int(gs.x), int(gs.y), B, nt_a, nz_bf16, use_fpu, is_bulk, extra_bt,
        x.memory_config().buffer_type, m.memory_config().buffer_type,
        nz.memory_config().buffer_type, meta.memory_config().buffer_type,
        xn_out.memory_config().buffer_type, xnm_out.memory_config().buffer_type,
        rl_out.memory_config().buffer_type,
    )
    prog = _PRE_CACHE.get(key)
    if prog is None:
        _evict_stale(_PRE_CACHE, gen)
        crs, cpb, max_tr, rta_r, rta_w, rta_c = _plan_cores(dev, B, nt_a, with_peers=True)
        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        nz_dt = bf16 if nz_bf16 else f32
        nz_ps = 192 if nz_bf16 else 384
        sems = [
            ttnn.SemaphoreDescriptor(id=0, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=crs, initial_value=0),
        ]
        if use_fpu:
            mt_tr = max(1, max_tr)
            st_bytes = 128 + mt_tr * (384 + 128 + nz_ps)
            st_bytes = (st_bytes + 15) & ~15
            cm_bytes = (cpb + 1) * 32 + 128 + mt_tr * 768
            cm_bytes = (cm_bytes + 15) & ~15
            cbs = [
                _cb(0, crs, f32, 4096, mt_tr * 4096),
                _cb(1, crs, f32, 4096, mt_tr * 4096),
                _cb(2, crs, f32, 4096, mt_tr * 4096),
                _cb(3, crs, f32, 4096, 4096),
                _cb(4, crs, f32, 4096, 4096),
                _cb(5, crs, f32, 4096, 4096),
                _cb(6, crs, bf16, 2048, 2048),
                _cb(7, crs, f32, st_bytes, st_bytes),
                _cb(8, crs, f32, 4096, 4096),
                _cb(9, crs, f32, 4096, 4096),
                _cb(10, crs, f32, 4096, 4096),
                _cb(11, crs, f32, 4096, 4096),
                _cb(12, crs, f32, 4096, 4096),
                _cb(13, crs, bf16, 2048, 2048),
                _cb(14, crs, f32, cm_bytes, cm_bytes),
            ]
            ct_r = [nt_a, nz_bf16]
            for t in (x, m, nz, meta):
                ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_w = [nt_a, cpb]
            for t in (meta, xn_out, xnm_out, rl_out):
                ct_w.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            k_r = ttnn.KernelDescriptor(
                kernel_source=K_PRE_R, core_ranges=crs, compile_time_args=ct_r,
                runtime_args=rta_r,
                common_runtime_args=[x.buffer_address(), m.buffer_address(), nz.buffer_address(), meta.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            )
            k_w = ttnn.KernelDescriptor(
                kernel_source=K_PRE_W, core_ranges=crs, compile_time_args=ct_w,
                runtime_args=rta_w,
                common_runtime_args=[meta.buffer_address(), xn_out.buffer_address(), xnm_out.buffer_address(), rl_out.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
            )
            k_c = ttnn.KernelDescriptor(
                kernel_source=K_PRE_C, core_ranges=crs, compile_time_args=[],
                runtime_args=rta_c,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                    math_approx_mode=False, dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        else:
            cbs = [
                _cb(0, crs, f32, 384, max(1, max_tr) * 384),
                _cb(1, crs, f32, 128, max(1, max_tr) * 128),
                _cb(2, crs, nz_dt, nz_ps, max(1, max_tr) * nz_ps),
                _cb(3, crs, f32, 80, 80),
                _cb(4, crs, f32, 384, max(1, max_tr) * 384),
                _cb(5, crs, f32, 384, max(1, max_tr) * 384),
                _cb(6, crs, bf16, 2048, max(1, max_tr) * 2048),
                _cb(7, crs, f32, 32, (cpb + 1) * 32),
            ]
            ct = [nt_a, cpb, nz_bf16]
            in_ts = (x, m, nz, meta, xn_out, xnm_out, rl_out)
            if is_bulk:
                cbs.append(_cb(8, crs, ttnn.uint32, 128, 128))
                cbs.append(_cb(9, crs, bf16, 2048, 2048))
                in_ts = in_ts + (step_idx, st_meta, nproj_bulk, st_nproj)
            for t in in_ts:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            if is_bulk:
                ct.extend([B, int(np_tiles)])
            k = ttnn.KernelDescriptor(
                kernel_source=K_PRE, core_ranges=crs, compile_time_args=ct,
                defines=([("BULK_MODE", "1")] if is_bulk else []),
                runtime_args=rta_w,
                common_runtime_args=[t.buffer_address() for t in in_ts],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=sems)
        _PRE_CACHE[key] = prog
    else:
        if use_fpu:
            prog.kernels[0].common_runtime_args = [
                x.buffer_address(), m.buffer_address(), nz.buffer_address(), meta.buffer_address(),
            ]
            prog.kernels[1].common_runtime_args = [
                meta.buffer_address(), xn_out.buffer_address(), xnm_out.buffer_address(), rl_out.buffer_address(),
            ]
        else:
            cargs = [
                x.buffer_address(), m.buffer_address(), nz.buffer_address(), meta.buffer_address(),
                xn_out.buffer_address(), xnm_out.buffer_address(), rl_out.buffer_address(),
            ]
            if is_bulk:
                cargs.extend([step_idx.buffer_address(), st_meta.buffer_address(),
                              nproj_bulk.buffer_address(), st_nproj.buffer_address()])
            prog.kernels[0].common_runtime_args = cargs
    tensors = [x, m, nz, meta, xn_out, xnm_out, rl_out]
    if is_bulk:
        tensors.extend([step_idx, st_meta, nproj_bulk, st_nproj])
    return ttnn.generic_op(tensors, prog)


def of3_edm_post(ru, xn, xnm, m, meta, xl_out, B: int, NP: int, *, alg_upd: bool = False, fpu: bool | None = None,
                 step_idx=None):
    """Run fused fp32 `of3_edm_post`, updating `xl_out` in-place."""
    assert NP % 32 == 0
    nt_a = NP // 32
    alg = 1 if alg_upd else 0
    is_bulk = step_idx is not None
    use_fpu = False if is_bulk else _default_fpu(fpu)
    dev = ru.device()
    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    gs = dev.compute_with_storage_grid_size()
    key = (
        gen, id(dev), int(gs.x), int(gs.y), B, nt_a, alg, use_fpu, is_bulk,
        step_idx.memory_config().buffer_type if is_bulk else None,
        ru.memory_config().buffer_type, xn.memory_config().buffer_type,
        xnm.memory_config().buffer_type, m.memory_config().buffer_type,
        meta.memory_config().buffer_type, xl_out.memory_config().buffer_type,
    )
    prog = _POST_CACHE.get(key)
    if prog is None:
        _evict_stale(_POST_CACHE, gen)
        crs, _, max_tr, rta_r, rta_w, rta_c = _plan_cores(dev, B, nt_a, with_peers=False)
        f32 = ttnn.float32
        bf16 = ttnn.bfloat16
        if use_fpu:
            mt_tr = max(1, max_tr)
            st_bytes = 128 + mt_tr * (384 + 128 + (0 if alg else 384))
            st_bytes = (st_bytes + 15) & ~15
            cbs = [
                _cb(0, crs, bf16, 2048, mt_tr * 2048),
                _cb(1, crs, f32, 4096, mt_tr * 4096),
                _cb(2, crs, f32, 4096, mt_tr * 4096),
                _cb(3, crs, f32, 4096, 4096 if alg else mt_tr * 4096),
                _cb(4, crs, f32, 4096, 4096),
                _cb(5, crs, f32, 4096, 4096),
                _cb(6, crs, f32, 4096, 4096),
                _cb(7, crs, f32, st_bytes, st_bytes),
                _cb(8, crs, f32, 4096, 4096),
                _cb(9, crs, f32, 384, mt_tr * 384),
            ]
            ct_r = [nt_a, alg]
            for t in (ru, xn, xnm, m, meta):
                ct_r.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            ct_w = [nt_a]
            ct_w.extend(ttnn.TensorAccessorArgs(xl_out).get_compile_time_args())
            k_r = ttnn.KernelDescriptor(
                kernel_source=K_POST_R, core_ranges=crs, compile_time_args=ct_r,
                runtime_args=rta_r,
                common_runtime_args=[ru.buffer_address(), xn.buffer_address(), xnm.buffer_address(),
                                     m.buffer_address(), meta.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            )
            k_w = ttnn.KernelDescriptor(
                kernel_source=K_POST_W, core_ranges=crs, compile_time_args=ct_w,
                runtime_args=rta_w,
                common_runtime_args=[xl_out.buffer_address()],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
            )
            k_c = ttnn.KernelDescriptor(
                kernel_source=K_POST_C, core_ranges=crs, compile_time_args=[alg],
                runtime_args=rta_c,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
                    math_approx_mode=False, dst_full_sync_en=False,
                ),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=[])
        else:
            cbs = [
                _cb(0, crs, bf16, 2048, max(1, max_tr) * 2048),
                _cb(1, crs, f32, 384, max(1, max_tr) * 384),
                _cb(2, crs, f32, 384, max(1, max_tr) * 384),
                _cb(3, crs, f32, 128, max(1, max_tr) * 128),
                _cb(4, crs, f32, 80, 80),
                _cb(5, crs, f32, 384, max(1, max_tr) * 384),
            ]
            ct = [nt_a, alg]
            in_ts = (ru, xn, xnm, m, meta, xl_out)
            if is_bulk:
                cbs.append(_cb(6, crs, ttnn.uint32, 128, 128))
                in_ts = in_ts + (step_idx,)
            for t in in_ts:
                ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
            k = ttnn.KernelDescriptor(
                kernel_source=K_POST, core_ranges=crs, compile_time_args=ct,
                defines=([("BULK_MODE", "1")] if is_bulk else []),
                runtime_args=rta_w,
                common_runtime_args=[t.buffer_address() for t in in_ts],
                config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
            )
            prog = ttnn.ProgramDescriptor(kernels=[k], cbs=cbs, semaphores=[])
        _POST_CACHE[key] = prog
    else:
        if use_fpu:
            prog.kernels[0].common_runtime_args = [
                ru.buffer_address(), xn.buffer_address(), xnm.buffer_address(),
                m.buffer_address(), meta.buffer_address(),
            ]
            prog.kernels[1].common_runtime_args = [xl_out.buffer_address()]
        else:
            cargs = [
                ru.buffer_address(), xn.buffer_address(), xnm.buffer_address(),
                m.buffer_address(), meta.buffer_address(), xl_out.buffer_address(),
            ]
            if is_bulk:
                cargs.append(step_idx.buffer_address())
            prog.kernels[0].common_runtime_args = cargs
    tensors = [ru, xn, xnm, m, meta, xl_out]
    if is_bulk:
        tensors.append(step_idx)
    return ttnn.generic_op(tensors, prog)
