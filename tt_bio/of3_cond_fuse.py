"""Fused 120-core Blackhole C++ kernels for OpenFold3 diffusion conditioning and confidence head:

- `dc_pair_rstd_267(zij, relpos)`: single-pass fp32 `rsqrt(var + 1e-5)` over
  `cat([zij [1,N,N,128], relpos [1,N,N,139]], dim=-1)` (1 dispatch replaces 14 ops + 302 MB DRAM).
- `conf_dist_embed_add(x_fp32, table, lo_up, z0, li, lj)`: exact device-side pairwise distance bin
  lookup + embedding tilize + `z0 + li + lj + e` in 1 dispatch (replaces CPU `_distance_bins` +
  H2D + `embedding` + `to_layout` + 3 adds).
"""
from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

from tt_bio.dit_mcast import _cb, _evict_stale
from tt_bio.mm_generic import tile_bytes

KDIR = Path(__file__).resolve().parent / "kernels" / "of3_cond"
K_RSTD_R = str(KDIR / "pair_rstd_reader.cpp")
K_RSTD_W = str(KDIR / "pair_rstd_writer.cpp")
K_RSTD_C = str(KDIR / "pair_rstd_compute.cpp")
K_CDE_R = str(KDIR / "conf_dist_embed_reader.cpp")
K_CDE_W = str(KDIR / "conf_dist_embed_writer.cpp")
K_CDE_C = str(KDIR / "conf_dist_embed_compute.cpp")
K_PLP_R = str(KDIR / "pair_ln_proj_reader.cpp")
K_PLP_W = str(KDIR / "pair_ln_proj_writer.cpp")
K_PLP_C = str(KDIR / "pair_ln_proj_compute.cpp")

_INV_267_BITS = struct.unpack("<I", struct.pack("<f", 1.0 / 267.0))[0]
_EPS_1E5_BITS = struct.unpack("<I", struct.pack("<f", 1e-5))[0]

STATS_RSTD = [0, 0]
STATS_CDE = [0, 0]
STATS_PLP = [0, 0]

_RSTD_CACHE: dict = {}
_CDE_CACHE: dict = {}
_PLP_CACHE: dict = {}


def _is_interleaved(t: ttnn.Tensor) -> bool:
    return t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED


def _full_grid(gx: int, gy: int):
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return crs, gx * gy


def _core_id_rtas(gx: int, gy: int):
    # One uint32 runtime arg per core: linear core index cid in [0, gx*gy).
    return [[ttnn.CoreCoord(x, y), [y * gx + x]] for y in range(gy) for x in range(gx)]


def dc_pair_rstd_267(zij: ttnn.Tensor, relpos: ttnn.Tensor):
    """Return rstd [1, N, N, 1] bf16 TILE for cat([zij, relpos], -1) with K=267, or None."""
    dev = zij.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    sh_z = tuple(int(d) for d in zij.shape)
    sh_r = tuple(int(d) for d in relpos.shape)
    if (
        len(sh_z) != 4 or len(sh_r) != 4
        or sh_z[0] != 1 or sh_r[0] != 1
        or sh_z[1] != sh_r[1] or sh_z[2] != sh_r[2]
        or sh_z[3] != 128 or sh_r[3] != 139
        or sh_z[2] % 32 != 0 or sh_z[1] == 0 or sh_z[2] == 0
        or zij.dtype != ttnn.bfloat16 or relpos.dtype != ttnn.bfloat16
        or zij.layout != ttnn.TILE_LAYOUT or relpos.layout != ttnn.TILE_LAYOUT
        or not _is_interleaved(zij) or not _is_interleaved(relpos)
    ):
        STATS_RSTD[1] += 1
        return None

    n1, n2 = sh_z[1], sh_z[2]
    n_rows = n1 * (n2 // 32)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, n1, n2, 1]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, zij.memory_config()
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, n1, n2,
        zij.memory_config().buffer_type, relpos.memory_config().buffer_type,
        out.memory_config().buffer_type,
    )
    prog = _RSTD_CACHE.get(key)
    if prog is None:
        _evict_stale(_RSTD_CACHE, gen)
        crs, n_cores = _full_grid(gx, gy)
        rtas = _core_id_rtas(gx, gy)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        f32_ts = tile_bytes(ttnn.float32)
        nt_z, nt_r, tail_c = 4, 5, 11
        nt_tot = nt_z + nt_r
        cbs = [
            _cb(0, crs, ttnn.bfloat16, bf16_ts, 2 * nt_tot * bf16_ts),
            _cb(1, crs, ttnn.bfloat16, bf16_ts, bf16_ts),
            _cb(2, crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(3, crs, ttnn.bfloat16, bf16_ts, 4 * bf16_ts),
        ]
        ta_z = list(ttnn.TensorAccessorArgs(zij).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(relpos).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        k_r = ttnn.KernelDescriptor(
            kernel_source=K_RSTD_R, core_ranges=crs,
            compile_time_args=[nt_z, nt_r, tail_c, n_rows, n_cores] + ta_z + ta_r,
            common_runtime_args=[zij.buffer_address(), relpos.buffer_address()],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
            ),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_RSTD_W, core_ranges=crs,
            compile_time_args=[n_rows, n_cores] + ta_o,
            common_runtime_args=[out.buffer_address()],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
            ),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_RSTD_C, core_ranges=crs,
            compile_time_args=[nt_tot, n_rows, n_cores, _INV_267_BITS, _EPS_1E5_BITS],
            runtime_args=rtas,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=[])
        _RSTD_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [zij.buffer_address(), relpos.buffer_address()]
        prog.kernels[1].common_runtime_args = [out.buffer_address()]

    STATS_RSTD[0] += 1
    return ttnn.generic_op([zij, relpos, out], prog)


def conf_dist_embed_add(
    x_fp32_d: ttnn.Tensor,
    table_rm_d: ttnn.Tensor,
    lo_up_d: ttnn.Tensor,
    z0: ttnn.Tensor,
    li: ttnn.Tensor,
    lj: ttnn.Tensor,
    *,
    no_bin: int = 39,
):
    """Return `z0 + li + lj + table[dist_bin(x_fp32)]` as [1, N, N, 128] bf16 TILE, or None."""
    dev = z0.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    sh = tuple(int(d) for d in z0.shape)
    if (
        len(sh) != 4 or sh[0] != 1 or sh[1] != sh[2] or sh[3] != 128
        or sh[1] == 0 or sh[1] % 32 != 0
        or tuple(int(d) for d in li.shape) != (1, sh[1], 1, 128)
        or tuple(int(d) for d in lj.shape) != (1, 1, sh[1], 128)
        or tuple(int(d) for d in x_fp32_d.shape) != (1, sh[1] * 4)
        or tuple(int(d) for d in table_rm_d.shape) != (1, (no_bin + 1) * 128)
        or tuple(int(d) for d in lo_up_d.shape) != (1, 128)
        or no_bin != 39
        or z0.dtype != ttnn.bfloat16 or li.dtype != ttnn.bfloat16 or lj.dtype != ttnn.bfloat16
        or x_fp32_d.dtype != ttnn.float32 or lo_up_d.dtype != ttnn.float32
        or table_rm_d.dtype != ttnn.bfloat16
        or z0.layout != ttnn.TILE_LAYOUT or li.layout != ttnn.TILE_LAYOUT or lj.layout != ttnn.TILE_LAYOUT
        or x_fp32_d.layout != ttnn.ROW_MAJOR_LAYOUT
        or table_rm_d.layout != ttnn.ROW_MAJOR_LAYOUT
        or lo_up_d.layout != ttnn.ROW_MAJOR_LAYOUT
        or any(not _is_interleaved(t) for t in (x_fp32_d, table_rm_d, lo_up_d, z0, li, lj))
    ):
        STATS_CDE[1] += 1
        return None

    n = sh[1]
    nt_j = n // 32
    nt_c = 4
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, n, n, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, z0.memory_config()
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, n, no_bin,
        z0.memory_config().buffer_type, li.memory_config().buffer_type, lj.memory_config().buffer_type,
        x_fp32_d.memory_config().buffer_type, table_rm_d.memory_config().buffer_type,
        lo_up_d.memory_config().buffer_type, out.memory_config().buffer_type,
    )
    prog = _CDE_CACHE.get(key)
    if prog is None:
        _evict_stale(_CDE_CACHE, gen)
        crs, n_cores = _full_grid(gx, gy)
        rtas = _core_id_rtas(gx, gy)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        x_bytes = n * 16
        tb_bytes = (no_bin + 1) * 256
        b_bytes = 128 * 4
        cbs = [
            _cb(0, crs, ttnn.bfloat16, bf16_ts, 2 * nt_c * bf16_ts),
            _cb(1, crs, ttnn.bfloat16, bf16_ts, 2 * nt_c * bf16_ts),
            _cb(2, crs, ttnn.bfloat16, bf16_ts, 2 * nt_c * bf16_ts),
            _cb(3, crs, ttnn.bfloat16, bf16_ts, 2 * nt_c * bf16_ts),
            _cb(4, crs, ttnn.bfloat16, bf16_ts, 4 * nt_c * bf16_ts),
            _cb(5, crs, ttnn.float32, x_bytes, x_bytes),
            _cb(6, crs, ttnn.bfloat16, tb_bytes, tb_bytes),
            _cb(7, crs, ttnn.float32, b_bytes, b_bytes),
            _cb(8, crs, ttnn.uint8, ((n * 16 + 512 + n + 15) // 16) * 16, ((n * 16 + 512 + n + 15) // 16) * 16),
        ]
        ta_z0 = list(ttnn.TensorAccessorArgs(z0).get_compile_time_args())
        ta_li = list(ttnn.TensorAccessorArgs(li).get_compile_time_args())
        ta_lj = list(ttnn.TensorAccessorArgs(lj).get_compile_time_args())
        ta_x = list(ttnn.TensorAccessorArgs(x_fp32_d).get_compile_time_args())
        ta_tb = list(ttnn.TensorAccessorArgs(table_rm_d).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(lo_up_d).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        k_r = ttnn.KernelDescriptor(
            kernel_source=K_CDE_R, core_ranges=crs,
            compile_time_args=[n, nt_j, nt_c, n_cores] + ta_z0 + ta_li + ta_lj,
            common_runtime_args=[z0.buffer_address(), li.buffer_address(), lj.buffer_address()],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
            ),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_CDE_W, core_ranges=crs,
            compile_time_args=[n, nt_j, nt_c, no_bin, n_cores] + ta_x + ta_tb + ta_b + ta_o,
            common_runtime_args=[
                x_fp32_d.buffer_address(), table_rm_d.buffer_address(),
                lo_up_d.buffer_address(), out.buffer_address(),
            ],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
            ),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_CDE_C, core_ranges=crs,
            compile_time_args=[n, nt_j, nt_c, n_cores],
            runtime_args=rtas,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=[])
        _CDE_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [z0.buffer_address(), li.buffer_address(), lj.buffer_address()]
        prog.kernels[1].common_runtime_args = [
            x_fp32_d.buffer_address(), table_rm_d.buffer_address(),
            lo_up_d.buffer_address(), out.buffer_address(),
        ]

    STATS_CDE[0] += 1
    return ttnn.generic_op([x_fp32_d, table_rm_d, lo_up_d, z0, li, lj, out], prog)


def dc_pair_ln_proj_267(zij: ttnn.Tensor, relpos: ttnn.Tensor, wgc_d: ttnn.Tensor):
    """Fused single-pass LN+linear on cat([zij [1,N1,N2,128], relpos [1,N1,N2,139]]).

    wgc_d must be [288, 128] bf16 TILE INTERLEAVED containing pre-centered weights
    lnw * wz - mean_k(lnw * wz) in rows 0..266 and zeros in rows 267..287.
    Reads zij+relpos once, keeps wgc (72 KB) L1-resident, writes out [1,N1,N2,128] once.
    """
    dev = zij.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    sh_z = tuple(int(d) for d in zij.shape)
    sh_r = tuple(int(d) for d in relpos.shape)
    sh_w = tuple(int(d) for d in wgc_d.shape)
    if (
        len(sh_z) != 4 or len(sh_r) != 4
        or sh_z[0] != 1 or sh_r[0] != 1
        or sh_z[1] != sh_r[1] or sh_z[2] != sh_r[2]
        or sh_z[3] != 128 or sh_r[3] != 139
        or sh_w != (288, 128)
        or sh_z[2] % 32 != 0 or sh_z[1] == 0 or sh_z[2] == 0
        or zij.dtype != ttnn.bfloat16 or relpos.dtype != ttnn.bfloat16 or wgc_d.dtype != ttnn.bfloat16
        or zij.layout != ttnn.TILE_LAYOUT or relpos.layout != ttnn.TILE_LAYOUT or wgc_d.layout != ttnn.TILE_LAYOUT
        or not _is_interleaved(zij) or not _is_interleaved(relpos) or not _is_interleaved(wgc_d)
    ):
        STATS_PLP[1] += 1
        return None

    n1, n2 = sh_z[1], sh_z[2]
    n_rows = n1 * (n2 // 32)
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, n1, n2, 128]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, zij.memory_config()
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, n1, n2,
        zij.memory_config().buffer_type, relpos.memory_config().buffer_type,
        wgc_d.memory_config().buffer_type, out.memory_config().buffer_type,
    )
    prog = _PLP_CACHE.get(key)
    if prog is None:
        _evict_stale(_PLP_CACHE, gen)
        crs, n_cores = _full_grid(gx, gy)
        rtas = _core_id_rtas(gx, gy)
        bf16_ts = tile_bytes(ttnn.bfloat16)
        f32_ts = tile_bytes(ttnn.float32)
        nt_z, nt_r, nt_o, tail_c = 4, 5, 4, 11
        nt_tot = nt_z + nt_r
        cbs = [
            _cb(0, crs, ttnn.bfloat16, bf16_ts, 2 * nt_tot * bf16_ts),
            _cb(1, crs, ttnn.bfloat16, bf16_ts, bf16_ts),
            _cb(2, crs, ttnn.bfloat16, bf16_ts, nt_tot * nt_o * bf16_ts),
            _cb(3, crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(4, crs, ttnn.float32, f32_ts, nt_o * f32_ts),
            _cb(5, crs, ttnn.float32, f32_ts, f32_ts),
            _cb(6, crs, ttnn.bfloat16, bf16_ts, 2 * nt_o * bf16_ts),
        ]
        ta_z = list(ttnn.TensorAccessorArgs(zij).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(relpos).get_compile_time_args())
        ta_w = list(ttnn.TensorAccessorArgs(wgc_d).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
        k_r = ttnn.KernelDescriptor(
            kernel_source=K_PLP_R, core_ranges=crs,
            compile_time_args=[nt_z, nt_r, nt_o, tail_c, n_rows, n_cores] + ta_z + ta_r + ta_w,
            common_runtime_args=[zij.buffer_address(), relpos.buffer_address(), wgc_d.buffer_address()],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1
            ),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_PLP_W, core_ranges=crs,
            compile_time_args=[nt_o, n_rows, n_cores] + ta_o,
            common_runtime_args=[out.buffer_address()],
            runtime_args=rtas,
            config=ttnn.DataMovementConfigDescriptor(
                processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0
            ),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_PLP_C, core_ranges=crs,
            compile_time_args=[nt_tot, nt_o, n_rows, n_cores, _INV_267_BITS, _EPS_1E5_BITS],
            runtime_args=rtas,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
                dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=[])
        _PLP_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [zij.buffer_address(), relpos.buffer_address(), wgc_d.buffer_address()]
        prog.kernels[1].common_runtime_args = [out.buffer_address()]

    STATS_PLP[0] += 1
    return ttnn.generic_op([zij, relpos, wgc_d, out], prog)
