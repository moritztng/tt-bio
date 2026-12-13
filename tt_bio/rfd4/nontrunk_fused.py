# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fused Blackhole C++ kernels for RFD4 non-trunk training hotspots.

Zero top-level ``autograd`` import so inference modules stay decoupled.
All program caches are keyed via MeshDevice-safe ``_dev_key(device)``.

Provides:
1. ``pair_norm_adaln_fwd(x, lnw, gamma, beta, eps1, eps2, out_dtype=...)``:
   Single-pass fused double-RMSNorm + AdaLN forward for ``PairReprBuilder``
   (systolic matmul row-reduction, in-DEST fused epilogue, 8/8 GDDR6 bank stagger).
2. ``pair_norm_adaln_bw(x, g, lnw, gamma, eps1, eps2, ...)``:
   Single-pass recomputing double-RMSNorm + AdaLN backward + fused RNE 2-part bf16
   split ``(dx_hi, dx_lo)`` + 3*Wt-core parallel exact fp32 ``(dBl, dGl, d_lnw)`` reduction.
3. ``pair_embed_pack(packed_idx, k_pack, oh_specs, ...)``:
   Dual-RISC (BRISC NOC0 + NCRISC NOC1 = 240 RISCs) compact index decoder with batched
   16-page prefetch, hardware L1-DMA zeroing, and bank-staggered bf16 TILE writes.
4. ``transpose_f32_exact(x)``:
   Dual-RISC bit-exact IEEE-754 float32 2-D / batched 3-D TILE transpose (0.0 ULP error).
5. ``sum_dim1_batch3d_f32(x)``:
   Batched 3-tile exact IEEE-754 fp32 dim-1 sum with bank-staggered reads.
6. ``heads_fm_seq_loss_grad(ca_raw, ll_raw, packed_all, seq_raw=None)``:
   Hardware-SFPU exact IEEE-754 fp32 flow-matching + sequence CE loss & gradient seeds.
"""
from __future__ import annotations

import collections
import struct
from pathlib import Path
from typing import Sequence

try:
    import ttnn
except ImportError:  # pragma: no cover - CPU-only environments without ttnn
    ttnn = None

from ..envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_nontrunk"

_TILE = 32
_MAX_OH = 8
_MAX_BIN = 16

PAIR_NORM_FUSED = env_flag("TT_BIO_PAIR_NORM_FUSED", True)
PAIR_EMBED_FUSED = env_flag("TT_BIO_PAIR_EMBED_FUSED", True)
TRANSPOSE_F32_FUSED = env_flag("TT_BIO_TRANSPOSE_F32_FUSED", True)
SUM_DIM1_F32_FUSED = env_flag("TT_BIO_SUM_DIM1_F32_FUSED", True)
HEADS_LOSS_FUSED = env_flag("TT_BIO_HEADS_LOSS_FUSED", True)

STATS: collections.Counter = collections.Counter()

_CACHE_PAIR_FWD: dict = {}
_CACHE_PAIR_BW: dict = {}
_CACHE_PAIR_RED: dict = {}
_CACHE_PAIR_EMBED: dict = {}
_CACHE_TRANSPOSE_F32: dict = {}
_CACHE_SUM_DIM1_F32: dict = {}
_CACHE_HEADS_LOSS: dict = {}


def _dev_key(device):
    """Hashable key for both single ``Device`` and ``MeshDevice``."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _is_real_device(device) -> bool:
    if ttnn is None or device is None:
        return False
    mod = type(device).__module__
    if mod.startswith("tests.") or mod == "builtins":
        return False
    return hasattr(ttnn, "generic_op") and hasattr(device, "compute_with_storage_grid_size")


is_real_device = _is_real_device


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat16:
        return 2048
    if dtype == ttnn.float32:
        return 4096
    raise ValueError(f"unsupported dtype for nontrunk_fused: {dtype}")


def _cb(idx: int, depth: int, dtype, grid, *, page_size: int | None = None):
    ps = _tile_bytes(dtype) if page_size is None else int(page_size)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=ps)
    return ttnn.CBDescriptor(total_size=depth * ps, core_ranges=grid, format_descriptors=[fmt])


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _ln_scalers(K: int) -> tuple[int, int, int]:
    """Return ``(scaler_packed_bf16, mean_fix_f32_bits, p2_f32_bits)``."""
    p2 = 1 << (K.bit_length() - 1)
    inv_bf16 = _f32_bits(1.0 / p2) >> 16
    scaler = (inv_bf16 << 16) | inv_bf16
    mean_fix = 0 if p2 == K else _f32_bits(p2 / K)
    p2_bits = _f32_bits(float(p2))
    return scaler, mean_fix, p2_bits


def _grid_coords(device) -> tuple[object, list[object]]:
    """Return ``(CoreRangeSet, list[CoreCoord])`` covering the full compute grid."""
    gs = device.compute_with_storage_grid_size()
    nx, ny = int(gs.x), int(gs.y)
    crs = ttnn.CoreRangeSet({ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nx - 1, ny - 1))})
    coords = [ttnn.CoreCoord(x, y) for y in range(ny) for x in range(nx)]
    return crs, coords


def _row_major_ranges(n: int, gx: int):
    """Cover the first ``n`` cores in row-major order with <= 2 CoreRanges."""
    full_rows, rem = divmod(n, gx)
    ranges = []
    if full_rows:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _batch_core_split(B: int, R_b: int, n_cores: int) -> tuple[int, list[tuple[int, int, int, int]]]:
    """Assign ``cpb = max(1, n_cores // B)`` exclusive cores per batch ``b in 0..B-1``.

    Returns ``(cpb, per_core_tuples)`` where each tuple is
    ``(first_row, num_rows, batch_idx, active_core_id)``.
    """
    cpb = max(1, min(n_cores // B, R_b))
    out: list[tuple[int, int, int, int]] = []
    cid = 0
    for b in range(B):
        base = R_b // cpb
        rem = R_b % cpb
        row_off = b * R_b
        for lc in range(cpb):
            nr = base + (1 if lc < rem else 0)
            out.append((row_off, nr, b, cid))
            row_off += nr
            cid += 1
    while len(out) < n_cores:
        out.append((0, 0, 0, 0))
    return cpb, out


def _linear_core_split(total_units: int, n_cores: int) -> list[tuple[int, int]]:
    """Evenly split ``total_units`` across ``n_cores`` -> ``[(first, count), ...]``."""
    base = total_units // n_cores
    rem = total_units % n_cores
    out: list[tuple[int, int]] = []
    off = 0
    for i in range(n_cores):
        cnt = base + (1 if i < rem else 0)
        out.append((off, cnt))
        off += cnt
    return out


def _empty_like_dev(shape: Sequence[int], dtype, device, layout=None):
    lay = ttnn.TILE_LAYOUT if layout is None else layout
    if hasattr(ttnn, "allocate_tensor_on_device"):
        return ttnn.allocate_tensor_on_device(
            ttnn.Shape(list(shape)), dtype, lay, device, ttnn.DRAM_MEMORY_CONFIG,
        )
    return ttnn.empty(
        list(shape),
        dtype=dtype,
        layout=lay,
        device=device,
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )


# ---------------------------------------------------------------------------
# 1. PairBuilder double-RMSNorm + AdaLN forward
# ---------------------------------------------------------------------------

def pair_norm_adaln_fwd(
    x,
    lnw,
    gamma,
    beta,
    eps1: float,
    eps2: float,
    *,
    out_dtype=None,
):
    """Fused single-pass ``PairReprBuilder`` double-RMSNorm + AdaLN forward.

    Expects ``x`` ``[B, N, N, C]`` fp32 TILE, ``lnw`` ``[1, 1, 1, C]`` fp32 TILE,
    ``gamma``/``beta`` ``[B, 1, 1, C]`` fp32 TILE, with ``(N*N) % 32 == 0`` and ``C % 32 == 0``.
    """
    dev = x.device()
    if not _is_real_device(dev):
        raise RuntimeError("pair_norm_adaln_fwd requires a real ttnn device")
    B, N1, N2, C = (int(d) for d in x.shape)
    R_b = (N1 * N2) // _TILE
    Wt = C // _TILE
    if (N1 * N2) % _TILE != 0 or C % _TILE != 0 or Wt > 16:
        raise ValueError(f"pair_norm_adaln_fwd unsupported shape {tuple(x.shape)}")

    dst_dt = x.dtype if out_dtype is None else out_dtype
    if dst_dt not in (ttnn.float32, ttnn.bfloat16):
        raise ValueError(f"pair_norm_adaln_fwd supports float32/bfloat16, got {dst_dt}")
    out_bf16 = 1 if dst_dt == ttnn.bfloat16 else 0
    z = _empty_like_dev((B, N1, N2, C), dst_dt, dev)

    crs, coords = _grid_coords(dev)
    n_cores = len(coords)
    if B > n_cores:
        raise ValueError(f"pair_norm_adaln_fwd B={B} > n_cores={n_cores}")

    eps1_bits = _f32_bits(eps1)
    eps2_bits = _f32_bits(eps2)
    key = (_dev_key(dev), B, R_b, Wt, eps1_bits, eps2_bits, out_bf16)
    prog = _CACHE_PAIR_FWD.get(key)
    if prog is None:
        scaler, mean_fix, _ = _ln_scalers(C)
        _, splits = _batch_core_split(B, R_b, n_cores)

        rd_rt = [
            [coords[i], [fr, nr, b, (((i & 7) - (fr * Wt)) & 7) if Wt >= 8 else (i % Wt)]]
            for i, (fr, nr, b, _cid) in enumerate(splits)
        ]
        co_rt = [[coords[i], [nr]] for i, (_fr, nr, _b, _cid) in enumerate(splits)]
        wr_rt = [
            [coords[i], [fr, nr, (((i & 7) - (fr * Wt)) & 7) if Wt >= 8 else (i % Wt)]]
            for i, (fr, nr, _b, _cid) in enumerate(splits)
        ]

        cbs = [
            _cb(0, 2 * Wt, ttnn.float32, crs),    # cb_x
            _cb(1, Wt, ttnn.float32, crs),        # cb_lnw (pre-broadcast 32x32)
            _cb(2, Wt, ttnn.float32, crs),        # cb_gam (pre-broadcast 32x32)
            _cb(3, Wt, ttnn.float32, crs),        # cb_bet (pre-broadcast 32x32)
            _cb(4, 1, ttnn.float32, crs),         # cb_scaler (full 32x32 fp32 1/C for matmul_tiles)
            _cb(5, Wt, ttnn.float32, crs),        # cb_sq
            _cb(6, 1, ttnn.float32, crs),         # cb_stat
            _cb(7, 3 * Wt, ttnn.float32, crs),    # cb_raw (startup lnw/gam/bet for TRISC unary_bcast<ROW>)
            _cb(8, Wt, ttnn.float32, crs),        # cb_a
            _cb(16, 2 * Wt, dst_dt, crs),         # cb_out
        ]

        inv_c_bits = _f32_bits(1.0 / float(C))
        rd_ct = [Wt, inv_c_bits]
        for t in (x, lnw, gamma, beta):
            rd_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wr_ct = [Wt, *ttnn.TensorAccessorArgs(z).get_compile_time_args()]
        co_ct = [Wt, 0, eps1_bits, eps2_bits, out_bf16]

        rd_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_pair_norm_fwd.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            common_runtime_args=[0, 0, 0, 0],
            config=ttnn.ReaderConfigDescriptor(),
        )
        co_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute_pair_norm_fwd.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=co_ct,
            runtime_args=co_rt,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi3,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            ),
        )
        wr_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer_pair_norm_fwd.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[rd_k, co_k, wr_k], semaphores=[], cbs=cbs)
        _CACHE_PAIR_FWD[key] = prog

    prog.kernels[0].common_runtime_args = [
        x.buffer_address(), lnw.buffer_address(), gamma.buffer_address(), beta.buffer_address(),
    ]
    prog.kernels[2].common_runtime_args = [z.buffer_address()]
    ttnn.generic_op([x, lnw, gamma, beta, z], prog)
    STATS["pair_norm_fwd"] += 1
    return z


# ---------------------------------------------------------------------------
# 2. PairBuilder double-RMSNorm + AdaLN backward + exact partial reduction
# ---------------------------------------------------------------------------

def pair_norm_adaln_bw(
    x,
    g,
    lnw,
    gamma,
    eps1: float,
    eps2: float,
    *,
    do_bl: bool = True,
    do_gl: bool = True,
    do_lnw: bool = True,
    do_dx: bool = True,
):
    """Fused single-pass ``PairReprBuilder`` double-RMSNorm + AdaLN backward.

    Recomputes ``n1, bb`` in L1 from ``x`` (fp32), consumes ``g`` directly in ``bf16`` or ``fp32``,
    emits 2-part RNE ``bf16`` ``(dx_hi, dx_lo)`` of shape ``[B*N*N, C]``, and reduces exact fp32
    per-core partials into ``dBl`` ``[B, C]``, ``dGl`` ``[B, C]``, and ``d_lnw`` ``[C]``.
    """
    dev = x.device()
    if not _is_real_device(dev):
        raise RuntimeError("pair_norm_adaln_bw requires a real ttnn device")
    B, N1, N2, C = (int(d) for d in x.shape)
    R_b = (N1 * N2) // _TILE
    Wt = C // _TILE
    if (N1 * N2) % _TILE != 0 or C % _TILE != 0 or Wt > 16 or B > _TILE:
        raise ValueError(f"pair_norm_adaln_bw unsupported shape {tuple(x.shape)}")

    crs, coords = _grid_coords(dev)
    n_cores = len(coords)
    cpb, splits = _batch_core_split(B, R_b, n_cores)
    n_active = B * cpb

    dx_hi = _empty_like_dev((B * N1 * N2, C), ttnn.bfloat16, dev) if do_dx else _empty_like_dev((32, C), ttnn.bfloat16, dev)
    dx_lo = _empty_like_dev((B * N1 * N2, C), ttnn.bfloat16, dev) if do_dx else _empty_like_dev((32, C), ttnn.bfloat16, dev)
    p_bl = _empty_like_dev((n_active * _TILE, C), ttnn.float32, dev)
    p_gl = _empty_like_dev((n_active * _TILE, C), ttnn.float32, dev)
    p_lnw = _empty_like_dev((n_active * _TILE, C), ttnn.float32, dev)

    eps1_bits = _f32_bits(eps1)
    eps2_bits = _f32_bits(eps2)
    flags = (int(do_bl), int(do_gl), int(do_lnw), int(do_dx))
    key = (_dev_key(dev), B, R_b, Wt, g.dtype, eps1_bits, eps2_bits, flags)
    prog = _CACHE_PAIR_BW.get(key)
    if prog is None:
        scaler, mean_fix, p2_bits = _ln_scalers(C)
        rd_rt = [
            [coords[i], [fr, nr, b, (((i & 7) - (fr * Wt)) & 7) if Wt >= 8 else (i % Wt)]]
            for i, (fr, nr, b, _cid) in enumerate(splits)
        ]
        co_rt = [[coords[i], [nr]] for i, (_fr, nr, _b, _cid) in enumerate(splits)]
        wr_rt = [
            [coords[i], [fr, nr, cid, (((i & 7) - (fr * Wt)) & 7) if Wt >= 8 else (i % Wt)]]
            for i, (fr, nr, _b, cid) in enumerate(splits)
        ]

        cbs = [
            _cb(0, 2 * Wt, ttnn.float32, crs),    # cb_x
            _cb(1, 2 * Wt, g.dtype, crs),         # cb_g
            _cb(2, Wt, ttnn.float32, crs),        # cb_lnw (pre-broadcast 32x32)
            _cb(3, Wt, ttnn.float32, crs),        # cb_gam (pre-broadcast 32x32)
            _cb(4, 1, ttnn.float32, crs),         # cb_scaler (full 32x32 fp32 1/C)
            _cb(5, Wt, ttnn.float32, crs),        # cb_n1
            _cb(6, Wt, ttnn.float32, crs),        # cb_bb
            _cb(7, 1, ttnn.float32, crs),         # cb_r1
            _cb(8, 1, ttnn.float32, crs),         # cb_r2
            _cb(9, Wt, ttnn.float32, crs),        # cb_work1
            _cb(10, Wt, ttnn.float32, crs),       # cb_work2
            _cb(11, 2 * Wt, ttnn.float32, crs),   # cb_acc_bl  (UnpackToDestFp32)
            _cb(12, 2 * Wt, ttnn.float32, crs),   # cb_acc_gl  (UnpackToDestFp32)
            _cb(13, 2 * Wt, ttnn.float32, crs),   # cb_acc_lnw (UnpackToDestFp32)
            _cb(14, 2 * Wt, ttnn.float32, crs),   # cb_raw (startup lnw/gam for TRISC unary_bcast<ROW>)
            _cb(15, 1, ttnn.float32, crs),        # cb_stat
            _cb(16, 2 * Wt, ttnn.bfloat16, crs),  # cb_dx_hi
            _cb(17, 2 * Wt, ttnn.bfloat16, crs),  # cb_dx_lo
            _cb(20, Wt, ttnn.float32, crs),       # cb_wo
        ]

        inv_c_bits = _f32_bits(1.0 / float(C))
        rd_ct = [Wt, inv_c_bits]
        for t in (x, g, lnw, gamma):
            rd_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wr_ct = [Wt, flags[0], flags[1], flags[2], flags[3]]
        for t in (dx_hi, dx_lo, p_bl):
            wr_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        co_ct = [Wt, 0, p2_bits, eps1_bits, eps2_bits, flags[0], flags[1], flags[2], flags[3]]

        u2d = [ttnn.UnpackToDestMode.Default] * 64
        u2d[11] = ttnn.UnpackToDestMode.UnpackToDestFp32
        u2d[12] = ttnn.UnpackToDestMode.UnpackToDestFp32
        u2d[13] = ttnn.UnpackToDestMode.UnpackToDestFp32

        rd_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_pair_norm_bw.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=rd_ct,
            runtime_args=rd_rt,
            common_runtime_args=[0, 0, 0, 0],
            config=ttnn.ReaderConfigDescriptor(),
        )
        co_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi3,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        co_cfg.unpack_to_dest_mode = u2d
        co_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute_pair_norm_bw.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=co_ct,
            runtime_args=co_rt,
            config=co_cfg,
        )
        wr_k = ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer_pair_norm_bw.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=crs,
            compile_time_args=wr_ct,
            runtime_args=wr_rt,
            common_runtime_args=[0, 0, 0, 0, 0],
            config=ttnn.WriterConfigDescriptor(),
        )
        prog = ttnn.ProgramDescriptor(kernels=[rd_k, co_k, wr_k], semaphores=[], cbs=cbs)
        _CACHE_PAIR_BW[key] = prog

    prog.kernels[0].common_runtime_args = [
        x.buffer_address(), g.buffer_address(), lnw.buffer_address(), gamma.buffer_address(),
    ]
    prog.kernels[2].common_runtime_args = [
        dx_hi.buffer_address(), dx_lo.buffer_address(),
        p_bl.buffer_address(), p_gl.buffer_address(), p_lnw.buffer_address(),
    ]
    ttnn.generic_op([x, g, lnw, gamma, dx_hi, dx_lo, p_bl, p_gl, p_lnw], prog)

    # Exact fp32 reduction of per-core partials parallelized across 3 * Wt cores (1 col/core!).
    out_bl = _empty_like_dev((B, C), ttnn.float32, dev) if do_bl else _empty_like_dev((1, C), ttnn.float32, dev)
    out_gl = _empty_like_dev((B, C), ttnn.float32, dev) if do_gl else _empty_like_dev((1, C), ttnn.float32, dev)
    out_lnw = _empty_like_dev((C,), ttnn.float32, dev) if do_lnw else _empty_like_dev((C,), ttnn.float32, dev)

    if do_bl or do_gl or do_lnw:
        rkey = (_dev_key(dev), B, cpb, Wt, flags[:3])
        rprog = _CACHE_PAIR_RED.get(rkey)
        if rprog is None:
            gs = dev.compute_with_storage_grid_size()
            gx = int(gs.x)
            n_red = 3 * Wt
            rcrs = _row_major_ranges(n_red, gx)
            rcoords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_red)]

            rd_rt, co_rt, wr_rt = [], [], []
            specs = [
                (0, B if do_bl else 0, cpb),
                (1, B if do_gl else 0, cpb),
                (2, 1 if do_lnw else 0, n_active),
            ]
            for cid in range(n_red):
                which = cid // Wt
                col_j = cid % Wt
                _, ng, gsz = specs[which]
                c = rcoords[cid]
                rd_rt.append([c, [which, col_j, ng, gsz, cid]])
                co_rt.append([c, [ng, gsz]])
                wr_rt.append([c, [which, col_j, ng, gsz]])

            rcbs = [
                _cb(0, 6, ttnn.float32, rcrs),   # cb_in (UnpackToDestFp32, 2 * RED_BATCH=3)
                _cb(16, 2, ttnn.float32, rcrs),  # cb_out
                _cb(17, 1, ttnn.float32, rcrs),  # cb_pack (1 tile writer scratch)
            ]
            ru2d = [ttnn.UnpackToDestMode.Default] * 64
            ru2d[0] = ttnn.UnpackToDestMode.UnpackToDestFp32

            rd_ct = [Wt, *ttnn.TensorAccessorArgs(p_bl).get_compile_time_args()]
            wr_ct = [*ttnn.TensorAccessorArgs(out_bl).get_compile_time_args()]
            rco_cfg = ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi4,
                fp32_dest_acc_en=True,
                math_approx_mode=False,
            )
            rco_cfg.unpack_to_dest_mode = ru2d
            rprog = ttnn.ProgramDescriptor(
                kernels=[
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "reader_pair_bw_red.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=rcrs,
                        compile_time_args=rd_ct,
                        runtime_args=rd_rt,
                        common_runtime_args=[0, 0, 0],
                        config=ttnn.ReaderConfigDescriptor(),
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "compute_pair_bw_red.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=rcrs,
                        compile_time_args=[],
                        runtime_args=co_rt,
                        config=rco_cfg,
                    ),
                    ttnn.KernelDescriptor(
                        kernel_source=str(KERNEL_DIR / "writer_pair_bw_red.cpp"),
                        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                        core_ranges=rcrs,
                        compile_time_args=wr_ct,
                        runtime_args=wr_rt,
                        common_runtime_args=[0, 0, 0],
                        config=ttnn.WriterConfigDescriptor(),
                    ),
                ],
                semaphores=[],
                cbs=rcbs,
            )
            _CACHE_PAIR_RED[rkey] = rprog

        rprog.kernels[0].common_runtime_args = [
            p_bl.buffer_address(), p_gl.buffer_address(), p_lnw.buffer_address(),
        ]
        rprog.kernels[2].common_runtime_args = [
            out_bl.buffer_address(), out_gl.buffer_address(), out_lnw.buffer_address(),
        ]
        ttnn.generic_op([p_bl, p_gl, p_lnw, out_bl, out_gl, out_lnw], rprog)

    ttnn.deallocate(p_bl)
    ttnn.deallocate(p_gl)
    ttnn.deallocate(p_lnw)

    if not do_bl:
        ttnn.deallocate(out_bl)
        out_bl = None
    if not do_gl:
        ttnn.deallocate(out_gl)
        out_gl = None
    if not do_lnw:
        ttnn.deallocate(out_lnw)
        out_lnw = None
    if not do_dx:
        ttnn.deallocate(dx_hi)
        ttnn.deallocate(dx_lo)
        dx_hi, dx_lo = None, None

    STATS["pair_norm_bw"] += 1
    return out_bl, out_gl, out_lnw, dx_hi, dx_lo


# ---------------------------------------------------------------------------
# 3. PairBuilder compact uint16-packed-in-uint32 -> bf16 TILE_LAYOUT F_all
# ---------------------------------------------------------------------------

def pair_embed_pack(
    packed_idx,
    k_pack: int,
    oh_specs: Sequence[tuple[int, int]],
    *,
    has_scalar: bool = False,
    misc_off: int = 0,
    bin_slots: Sequence[int] = (),
    tern_slot: int | None = None,
    pack_bytes: int = 2,
):
    """Decode compact ``[1, total_trs, 32 * w_u32]`` uint32 ROW_MAJOR indices into ``[1, total_trs*32, k_pack]`` bf16 TILE.

    Dual-RISC (BRISC NOC0 + NCRISC NOC1 = 240 RISCs) with batched 16-page index prefetch,
    hardware local L1-DMA zeroing, and bank-staggered DRAM tile writes.
    """
    dev = packed_idx.device()
    if not _is_real_device(dev):
        raise RuntimeError("pair_embed_pack requires a real ttnn device")
    if pack_bytes not in (1, 2, 3):
        raise ValueError(f"pair_embed_pack pack_bytes must be 1, 2, or 3, got {pack_bytes}")
    shape = tuple(int(d) for d in packed_idx.shape)
    total_trs = int(shape[-2])
    row_u32 = int(shape[-1])
    if row_u32 % _TILE != 0:
        raise ValueError(f"packed_idx last dim must be multiple of 32, got {shape}")
    w_u32 = row_u32 // _TILE
    n_oh = len(oh_specs)
    n_bin = len(bin_slots)
    if pack_bytes == 3:
        if w_u32 != 1 or n_oh != 3 or not has_scalar or k_pack % _TILE != 0 or n_bin > _MAX_BIN:
            raise ValueError(
                f"pair_embed_pack pack_bytes=3 requires w_u32=1, n_oh=3, has_scalar=True, got "
                f"w_u32={w_u32}, n_oh={n_oh}, has_scalar={has_scalar}, k_pack={k_pack}"
            )
        w_fields = 4
        page_bytes = _TILE * 4
    else:
        fields_per_u32 = 4 // pack_bytes
        w_fields = w_u32 * fields_per_u32
        if n_oh > _MAX_OH or n_bin > _MAX_BIN or (n_oh + int(has_scalar)) > w_fields or k_pack % _TILE != 0:
            raise ValueError(
                f"pair_embed_pack unsupported descriptor: n_oh={n_oh}, n_bin={n_bin}, "
                f"w_fields={w_fields}, pack_bytes={pack_bytes}, k_pack={k_pack}"
            )
        page_bytes = _TILE * w_fields * pack_bytes

    Wt = k_pack // _TILE
    out = _empty_like_dev((1, total_trs * _TILE, k_pack), ttnn.bfloat16, dev)
    crs, coords = _grid_coords(dev)
    n_cores = len(coords)

    tern_val = 0xFFFF if tern_slot is None else int(tern_slot)
    oh_key = tuple((int(o), int(d)) for o, d in oh_specs)
    bin_key = tuple(int(s) for s in bin_slots)
    key = (_dev_key(dev), total_trs, Wt, w_fields, pack_bytes, oh_key, int(has_scalar), int(misc_off), bin_key, tern_val)
    prog = _CACHE_PAIR_EMBED.get(key)
    if prog is None:
        # Split across 2 * n_cores independent RISC workers (BRISC on NOC0, NCRISC on NOC1).
        splits = _linear_core_split(total_trs, 2 * n_cores)
        rd_rt = [[coords[i], [splits[2 * i][0], splits[2 * i][1], (2 * i) % Wt]] for i in range(n_cores)]
        wr_rt = [[coords[i], [splits[2 * i + 1][0], splits[2 * i + 1][1], (2 * i + 1) % Wt]] for i in range(n_cores)]

        idx_batch = 16
        cbs = [
            _cb(0, idx_batch, ttnn.uint32, crs, page_size=page_bytes),  # cb_idx (BRISC)
            _cb(1, idx_batch, ttnn.uint32, crs, page_size=page_bytes),  # cb_idx (NCRISC)
            _cb(2, Wt, ttnn.bfloat16, crs),                             # cb_zero (BRISC)
            _cb(3, Wt, ttnn.bfloat16, crs),                             # cb_zero (NCRISC)
            _cb(16, 2 * Wt, ttnn.bfloat16, crs),                        # cb_out (BRISC)
            _cb(17, 2 * Wt, ttnn.bfloat16, crs),                        # cb_out (NCRISC)
        ]

        ct = [Wt, w_fields, n_oh, int(has_scalar), int(misc_off), n_bin, tern_val, int(pack_bytes)]
        for k in range(_MAX_OH):
            if k < n_oh:
                ct.extend([int(oh_specs[k][0]), int(oh_specs[k][1])])
            else:
                ct.extend([0, 0])
        for b in range(_MAX_BIN):
            ct.append(int(bin_slots[b]) if b < n_bin else 0)
        ct.extend(ttnn.TensorAccessorArgs(packed_idx).get_compile_time_args())
        ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "reader_pair_embed.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=rd_rt,
                    common_runtime_args=[0, 0],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "compute_noop.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=[],
                    runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.LoFi,
                        fp32_dest_acc_en=False,
                        math_approx_mode=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "writer_pair_embed.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=wr_rt,
                    common_runtime_args=[0, 0],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _CACHE_PAIR_EMBED[key] = prog

    common = [packed_idx.buffer_address(), out.buffer_address()]
    prog.kernels[0].common_runtime_args = common
    prog.kernels[2].common_runtime_args = common
    ttnn.generic_op([packed_idx, out], prog)
    STATS["pair_embed_pack"] += 1
    return out


# ---------------------------------------------------------------------------
# 4. Bit-exact IEEE-754 float32 2-D / batched 3-D TILE transpose
# ---------------------------------------------------------------------------

def transpose_f32_exact(x):
    """Single-op dual-RISC bit-exact IEEE-754 float32 transpose of last 2 dims on TILE_LAYOUT tensors.

    Supports any rank >= 2 (``[..., H, W] -> [..., W, H]``), including non-32-aligned H or W.
    0.0 ULP error across all finite, subnormal, -0.0, Inf, and NaN bit patterns.
    """
    dev = x.device()
    if not _is_real_device(dev):
        raise RuntimeError("transpose_f32_exact requires a real ttnn device")
    shape = tuple(int(d) for d in x.shape)
    if len(shape) < 2 or x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"transpose_f32_exact expects fp32 TILE rank>=2, got {shape} {x.dtype} {x.layout}")

    H, W = shape[-2], shape[-1]
    Ht = (H + _TILE - 1) // _TILE
    Wt = (W + _TILE - 1) // _TILE
    B = 1
    for d in shape[:-2]:
        B *= d
    total_tiles = B * Ht * Wt

    out_shape = (*shape[:-2], W, H)
    out = _empty_like_dev(out_shape, ttnn.float32, dev)
    crs, coords = _grid_coords(dev)
    n_cores = len(coords)

    key = (_dev_key(dev), B, Ht, Wt)
    prog = _CACHE_TRANSPOSE_F32.get(key)
    if prog is None:
        splits = _linear_core_split(total_tiles, 2 * n_cores)
        rd_rt = [[coords[i], [splits[2 * i][0], splits[2 * i][1]]] for i in range(n_cores)]
        wr_rt = [[coords[i], [splits[2 * i + 1][0], splits[2 * i + 1][1]]] for i in range(n_cores)]

        cbs = [
            _cb(0, 2, ttnn.float32, crs),   # cb_in  (BRISC)
            _cb(1, 2, ttnn.float32, crs),   # cb_in  (NCRISC)
            _cb(16, 2, ttnn.float32, crs),  # cb_out (BRISC)
            _cb(17, 2, ttnn.float32, crs),  # cb_out (NCRISC)
        ]
        ct = [
            Ht, Wt,
            *ttnn.TensorAccessorArgs(x).get_compile_time_args(),
            *ttnn.TensorAccessorArgs(out).get_compile_time_args(),
        ]

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "reader_t_f32.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=rd_rt,
                    common_runtime_args=[0, 0],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "compute_noop.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=[],
                    runtime_args=[],
                    config=ttnn.ComputeConfigDescriptor(
                        math_fidelity=ttnn.MathFidelity.LoFi,
                        fp32_dest_acc_en=False,
                        math_approx_mode=False,
                    ),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "writer_t_f32.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=ct,
                    runtime_args=wr_rt,
                    common_runtime_args=[0, 0],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _CACHE_TRANSPOSE_F32[key] = prog

    common = [x.buffer_address(), out.buffer_address()]
    prog.kernels[0].common_runtime_args = common
    prog.kernels[2].common_runtime_args = common
    ttnn.generic_op([x, out], prog)
    STATS["transpose_f32_exact"] += 1
    return out


# ---------------------------------------------------------------------------
# 5. Exact IEEE-754 float32 dim-1 sum of 3-D [K, M, N] -> [K, 1, N]
# ---------------------------------------------------------------------------

def sum_dim1_batch3d_f32(x):
    """Single-op exact IEEE-754 fp32 sum along dim 1 of ``[K, M, N]`` -> ``[K, 1, N]``.

    Batched RED_BATCH=3 reads with bank-staggered dim-1 indexing + 3-tile SFPU DST accumulation.
    """
    dev = x.device()
    if not _is_real_device(dev):
        raise RuntimeError("sum_dim1_batch3d_f32 requires a real ttnn device")
    shape = tuple(int(d) for d in x.shape)
    if len(shape) != 3 or x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT:
        raise ValueError(f"sum_dim1_batch3d_f32 expects 3-D fp32 TILE, got {shape} {x.dtype}")
    K, M, N = shape
    if M % _TILE != 0 or N % _TILE != 0:
        raise ValueError(f"sum_dim1_batch3d_f32 requires M,N % 32 == 0, got {shape}")

    Mt = M // _TILE
    Wt = N // _TILE
    total_out = K * Wt
    out = _empty_like_dev((K, 1, N), ttnn.float32, dev)
    crs, coords = _grid_coords(dev)
    n_cores = len(coords)

    key = (_dev_key(dev), K, Mt, Wt)
    prog = _CACHE_SUM_DIM1_F32.get(key)
    if prog is None:
        splits = _linear_core_split(total_out, n_cores)
        rd_rt = [[coords[i], [fo, no, i]] for i, (fo, no) in enumerate(splits)]
        co_rt = [[coords[i], [no]] for i, (_fo, no) in enumerate(splits)]
        wr_rt = [[coords[i], [fo, no]] for i, (fo, no) in enumerate(splits)]

        cbs = [
            _cb(0, 6, ttnn.float32, crs),   # double-buffered RED_BATCH=3
            _cb(16, 2, ttnn.float32, crs),
        ]
        u2d = [ttnn.UnpackToDestMode.Default] * 64
        u2d[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        co_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        co_cfg.unpack_to_dest_mode = u2d

        rd_ct = [Mt, Wt, *ttnn.TensorAccessorArgs(x).get_compile_time_args()]
        wr_ct = [*ttnn.TensorAccessorArgs(out).get_compile_time_args()]
        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "reader_sum_dim1_f32.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    common_runtime_args=[0],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "compute_sum_dim1_f32.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=[Mt],
                    runtime_args=co_rt,
                    config=co_cfg,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "writer_sum_dim1_f32.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    common_runtime_args=[0],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _CACHE_SUM_DIM1_F32[key] = prog

    prog.kernels[0].common_runtime_args = [x.buffer_address()]
    prog.kernels[2].common_runtime_args = [out.buffer_address()]
    ttnn.generic_op([x, out], prog)
    STATS["sum_dim1_batch3d_f32"] += 1
    return out


# ---------------------------------------------------------------------------
# 6. Fused RFD4 Heads Flow-Matching + Sequence CE loss & gradient seeds
# ---------------------------------------------------------------------------

def heads_fm_seq_loss_grad(ca_raw, ll_raw, packed_all, seq_raw=None):
    """Single-op hardware-SFPU exact IEEE-754 fp32 ``bb_ca`` + ``local_latents`` + optional ``sequence`` loss & seeds.

    ``packed_all`` has shape ``[B, N, 64]`` fp32 TILE_LAYOUT (2 tiles wide):
      Tile 0 (cols 0..31):
        0..D_ca-1: dx_ca (D_ca <= 32, typically 3)
        3..5     : (omt, alpha, gscale)_ca
        6..8     : (omt, alpha, gscale)_ll
        9..11    : (tgt, scale_loss, scale_grad)_seq
      Tile 1 (cols 32..63):
        0..D_ll-1: dx_ll (1 <= D_ll <= 32)

    Supports arbitrary ``1 <= C_seq <= 512`` across ``SEQ_WT = ceil(C_seq / 32)`` tiles.
    Returns ``(loss_packed, d_ca, d_ll, d_seq_or_None)`` where ``loss_packed`` has
    shape ``[B, (2 + do_seq) * N, 1]`` fp32 TILE_LAYOUT.
    """
    dev = ca_raw.device()
    if not _is_real_device(dev):
        raise RuntimeError("heads_fm_seq_loss_grad requires a real ttnn device")
    B, N, d_ca = (int(d) for d in ca_raw.shape)
    d_ll = int(ll_raw.shape[-1])
    if d_ca <= 0 or d_ca > 3 or d_ll <= 0 or d_ll > _TILE or N % _TILE != 0:
        raise ValueError(f"heads_fm_seq_loss_grad unsupported shapes ca={ca_raw.shape} ll={ll_raw.shape}")
    if int(packed_all.shape[-1]) != 64:
        raise ValueError(f"heads_fm_seq_loss_grad expects packed_all [B, N, 64], got {packed_all.shape}")
    do_seq = 1 if seq_raw is not None else 0
    c_seq = int(seq_raw.shape[-1]) if do_seq else 0
    seq_wt = (c_seq + _TILE - 1) // _TILE if do_seq else 1
    if do_seq and (c_seq <= 0 or seq_wt > 16):
        raise ValueError(f"heads_fm_seq_loss_grad unsupported seq classes {c_seq}")

    Nt = N // _TILE
    total_trs = B * Nt
    d_ca_out = _empty_like_dev((B, N, d_ca), ttnn.float32, dev)
    d_ll_out = _empty_like_dev((B, N, d_ll), ttnn.float32, dev)
    d_seq_out = _empty_like_dev((B, N, c_seq), ttnn.float32, dev) if do_seq else _empty_like_dev((1, _TILE, _TILE), ttnn.float32, dev)
    seq_in = seq_raw if do_seq else ca_raw
    loss_out = _empty_like_dev((B, (2 + do_seq) * N, 1), ttnn.float32, dev)

    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    n_cores = min(total_trs, gx * gy)
    crs = _row_major_ranges(n_cores, gx)
    coords = [ttnn.CoreCoord(i % gx, i // gx) for i in range(n_cores)]

    key = (_dev_key(dev), B, Nt, do_seq, c_seq, d_ca, d_ll, seq_wt)
    prog = _CACHE_HEADS_LOSS.get(key)
    if prog is None:
        splits = _linear_core_split(total_trs, n_cores)
        rd_rt = [[coords[i], [ft, nt]] for i, (ft, nt) in enumerate(splits)]
        co_rt = [[coords[i], [nt]] for i, (_ft, nt) in enumerate(splits)]
        wr_rt = [[coords[i], [ft, nt]] for i, (ft, nt) in enumerate(splits)]

        n_params = 10 if do_seq else 6
        seq_cb_pages = (2 * seq_wt) if (do_seq and seq_wt <= 8) else seq_wt
        cbs = [
            _cb(0, 2, ttnn.float32, crs),            # cb_ca
            _cb(1, 2, ttnn.float32, crs),            # cb_ll
            _cb(2, seq_wt, ttnn.float32, crs),       # cb_seq
            _cb(3, 4, ttnn.float32, crs),            # cb_pack (2 tiles, double-buffered)
            _cb(4, n_params, ttnn.float32, crs),     # cb_params
            _cb(16, 2, ttnn.float32, crs),           # cb_dca
            _cb(17, 2, ttnn.float32, crs),           # cb_dll
            _cb(18, seq_cb_pages, ttnn.float32, crs),  # cb_dseq
            _cb(19, 2, ttnn.float32, crs),           # cb_lca
            _cb(20, 2, ttnn.float32, crs),           # cb_lll
            _cb(21, 2, ttnn.float32, crs),           # cb_lseq
        ]
        if do_seq:
            cbs.extend([
                _cb(5, seq_wt, ttnn.float32, crs),   # cb_onehot
                _cb(6, seq_wt, ttnn.float32, crs),   # cb_exp
                _cb(7, 1, ttnn.float32, crs),        # cb_se_col
                _cb(8, 1, ttnn.float32, crs),        # cb_se_bcast
                _cb(9, 1, ttnn.float32, crs),        # cb_scale
            ])

        u2d = [ttnn.UnpackToDestMode.Default] * 64
        for idx in (0, 1, 2, 3, 4, 5, 6, 8, 9):
            u2d[idx] = ttnn.UnpackToDestMode.UnpackToDestFp32
        co_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            fp32_dest_acc_en=True,
            math_approx_mode=False,
        )
        co_cfg.unpack_to_dest_mode = u2d

        rd_ct = [do_seq, c_seq, d_ca, d_ll, seq_wt]
        for t in (ca_raw, ll_raw, seq_in, packed_all):
            rd_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
        wr_ct = [do_seq, Nt, seq_wt]
        for t in (d_ca_out, d_ll_out, d_seq_out, loss_out):
            wr_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

        prog = ttnn.ProgramDescriptor(
            kernels=[
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "reader_heads_loss.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=rd_ct,
                    runtime_args=rd_rt,
                    common_runtime_args=[0, 0, 0, 0],
                    config=ttnn.ReaderConfigDescriptor(),
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "compute_heads_loss.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=[do_seq, seq_wt],
                    runtime_args=co_rt,
                    config=co_cfg,
                ),
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / "writer_heads_loss.cpp"),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=crs,
                    compile_time_args=wr_ct,
                    runtime_args=wr_rt,
                    common_runtime_args=[0, 0, 0, 0],
                    config=ttnn.WriterConfigDescriptor(),
                ),
            ],
            semaphores=[],
            cbs=cbs,
        )
        _CACHE_HEADS_LOSS[key] = prog

    prog.kernels[0].common_runtime_args = [
        ca_raw.buffer_address(), ll_raw.buffer_address(),
        seq_in.buffer_address(), packed_all.buffer_address(),
    ]
    prog.kernels[2].common_runtime_args = [
        d_ca_out.buffer_address(), d_ll_out.buffer_address(),
        d_seq_out.buffer_address(), loss_out.buffer_address(),
    ]
    ttnn.generic_op([ca_raw, ll_raw, seq_in, packed_all, d_ca_out, d_ll_out, d_seq_out, loss_out], prog)
    if not do_seq:
        ttnn.deallocate(d_seq_out)
        d_seq_out = None
    STATS["heads_fm_seq_loss_grad"] += 1
    return loss_out, d_ca_out, d_ll_out, d_seq_out
