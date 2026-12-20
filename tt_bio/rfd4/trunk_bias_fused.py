# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""Fused Blackhole kernels for RFD4 Trunk pair bias, masked residuals, pair outer write, and AdaLN."""

from __future__ import annotations

from pathlib import Path
import struct
from typing import Dict, List, Optional, Tuple

try:
    import ttnn
except Exception:  # pragma: no cover - CPU-only unit test environments
    ttnn = None

from ..envflags import env_flag

#: Per-lever switches:
#:   MRES_FUSED, GB_FUSED, SEQ_MM_FUSED: ON by default (verified bit-exact / PCC>=0.99999 vs fp64).
#:   OPM_FUSED: opt-in via TT_BIO_RFD4_OPM_FUSED=1 (standalone bit-exact fwd, but single-example pair
#:              checkpointing shows multi-mode step-1 loss drift; disabled by default for determinism).
#:   ADALN_PACKED_FUSED: opt-in via TT_BIO_RFD4_ADALN_PACKED_FUSED=1 (uses exact fp32 sigmoid; untaped
#:                       win_pre baseline uses metal's approx LUT sigmoid ~2e-2).
MRES_FUSED = env_flag("TT_BIO_RFD4_MRES_FUSED", True)
OPM_FUSED = env_flag("TT_BIO_RFD4_OPM_FUSED", False)
GB_FUSED = env_flag("TT_BIO_RFD4_GB_FUSED", True)
SEQ_MM_FUSED = env_flag("TT_BIO_RFD4_SEQ_MM_FUSED", True)
SEQ_MM_UNTAPED = False  # bench switch: allow seq_linear outside ops.taping()
ADALN_PACKED_FUSED = env_flag("TT_BIO_RFD4_ADALN_PACKED_FUSED", False)

_KDIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_trunk_bias"
_PROG_CACHE: Dict[tuple, ttnn.ProgramDescriptor] = {}
_GRID_CACHE: Dict[tuple, Tuple[int, int]] = {}


def _dev_key(device) -> tuple:
    """Stable per-device / per-MeshDevice cache key."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        try:
            return ("mesh", tuple(int(i) for i in get_ids()))
        except Exception:
            pass
    did = getattr(device, "id", None)
    if callable(did):
        try:
            return ("dev", int(did()))
        except Exception:
            pass
    return ("id", id(device))


def _exact_fp32_active() -> bool:
    if ttnn is None:
        return False
    fn = getattr(ttnn, "layer_norm", None)
    return getattr(fn, "__module__", "").startswith("tt_bio.train.exact_fp32")


def _grid_dims(device) -> Tuple[int, int]:
    key = _dev_key(device)
    dims = _GRID_CACHE.get(key)
    if dims is None:
        g = device.compute_with_storage_grid_size()
        dims = (int(g.x), int(g.y))
        _GRID_CACHE[key] = dims
    return dims


def _is_tile_dram(t: ttnn.Tensor) -> bool:
    if t.layout != ttnn.TILE_LAYOUT:
        return False
    mc = t.memory_config()
    return (
        mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
        and mc.buffer_type == ttnn.BufferType.DRAM
    )


def _dtype_to_cb(dt: ttnn.DataType) -> Tuple[ttnn.DataType, int]:
    if dt == ttnn.float32:
        return ttnn.float32, 4096
    return ttnn.bfloat16, 2048


def _choose_gran(wt: int, max_gran: int = 12) -> int:
    for g in (12, 8, 4, 2, 1):
        if g <= max_gran and wt % g == 0:
            return g
    return 1


def _row_split(
    num_rows: int, gx: int, gy: int, *, include_cid: bool = False
) -> Tuple[ttnn.CoreRangeSet, list]:
    """Split num_rows evenly across up to gx * gy cores."""
    ncores = min(num_rows, gx * gy)
    base, rem = divmod(num_rows, ncores)
    coords = []
    args = []
    row = 0
    for idx in range(ncores):
        cnt = base + (1 if idx < rem else 0)
        cx, cy = idx % gx, idx // gx
        cc = ttnn.CoreCoord(cx, cy)
        coords.append(ttnn.CoreRange(cc, cc))
        args.append((cc, [row, cnt, idx] if include_cid else [row, cnt]))
        row += cnt
    return ttnn.CoreRangeSet(coords), args


def _full_grid_crs(gx: int, gy: int, ncores: int) -> ttnn.CoreRangeSet:
    if ncores == gx * gy:
        return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    full_rows, rem_cols = divmod(ncores, gx)
    ranges = []
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem_cols > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem_cols - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _cb_desc(
    buf_idx: int,
    n_tiles: int,
    dtype: ttnn.DataType,
    tile_bytes: int,
    core_ranges: ttnn.CoreRangeSet,
) -> ttnn.CBDescriptor:
    return ttnn.CBDescriptor(
        total_size=n_tiles * tile_bytes,
        core_ranges=core_ranges,
        format_descriptors=[
            ttnn.CBFormatDescriptor(
                buffer_index=buf_idx,
                data_format=dtype,
                page_size=tile_bytes,
            )
        ],
    )


def _fp32_compute_cfg(unpack_modes: list) -> ttnn.ComputeConfigDescriptor:
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
        math_approx_mode=False,
    )
    if any(m != ttnn.UnpackToDestMode.Default for m in unpack_modes):
        cfg.unpack_to_dest_mode = unpack_modes
    return cfg


def _unpack_modes_for(fp32_cbs: set, max_cb: int = 64) -> list:
    return [
        ttnn.UnpackToDestMode.UnpackToDestFp32 if i in fp32_cbs else ttnn.UnpackToDestMode.Default
        for i in range(64)
    ]


# ---------------------------------------------------------------------------
# 1. Masked Residual Dual: y = x + u * col0(mask), lo = rne_bf16(y)
# ---------------------------------------------------------------------------


def can_fuse_mres(
    x: ttnn.Tensor,
    u: ttnn.Tensor,
    mask: Optional[ttnn.Tensor],
    *,
    low: Optional[ttnn.DataType] = None,
) -> bool:
    if not MRES_FUSED or mask is None or _exact_fp32_active():
        return False
    if not (_is_tile_dram(x) and _is_tile_dram(u) and _is_tile_dram(mask)):
        return False
    if x.shape != u.shape:
        return False
    xs = tuple(int(d) for d in x.shape)
    ms = tuple(int(d) for d in mask.shape)
    xps = tuple(int(d) for d in x.padded_shape)
    mps = tuple(int(d) for d in mask.padded_shape)
    if xs[-1] % 32 != 0 or xs[-1] <= 0:
        return False
    if ms[:-1] != xs[:-1] or ms[-1] != 1:
        return False
    if mps[:-1] != xps[:-1]:
        return False
    prod = 1
    for d in xps[:-1]:
        prod *= d
    if prod % 32 != 0 or prod <= 0:
        return False
    if u.dtype != ttnn.bfloat16 or mask.dtype != ttnn.bfloat16:
        return False
    if x.dtype not in (ttnn.float32, ttnn.bfloat16):
        return False
    if low is not None and low not in (ttnn.bfloat16, x.dtype):
        return False
    return True


def _mres_dims(x: ttnn.Tensor) -> Tuple[int, int]:
    ps = list(x.padded_shape)
    wt = int(ps[-1]) // 32
    prod = 1
    for d in ps[:-1]:
        prod *= int(d)
    num_rows = prod // 32
    return num_rows, wt


def _build_mres_fwd_prog(
    x: ttnn.Tensor,
    u: ttnn.Tensor,
    mask: ttnn.Tensor,
    y: ttnn.Tensor,
    lo: Optional[ttnn.Tensor],
    num_rows: int,
    wt: int,
    dual: bool,
) -> ttnn.ProgramDescriptor:
    device = x.device()
    gx, gy = _grid_dims(device)
    gran = _choose_gran(wt, 12 if dual else 4)
    crs_exact, rt_args = _row_split(num_rows, gx, gy, include_cid=True)
    crs = _full_grid_crs(gx, gy, len(rt_args))
    x_dt, x_tb = _dtype_to_cb(x.dtype)
    y_dt, y_tb = _dtype_to_cb(y.dtype)
    bf_dt, bf_tb = ttnn.bfloat16, 2048
    y_bf16 = 1 if y.dtype == ttnn.bfloat16 else 0
    buf_mult = 3

    cbs = [
        _cb_desc(0, buf_mult * gran, x_dt, x_tb, crs),
        _cb_desc(1, buf_mult * gran, bf_dt, bf_tb, crs),
        _cb_desc(2, 2, bf_dt, bf_tb, crs),
        _cb_desc(16, buf_mult * gran, y_dt, y_tb, crs),
    ]
    if dual:
        cbs.append(_cb_desc(17, buf_mult * gran, bf_dt, bf_tb, crs))

    r_cta = [wt, gran]
    r_cta.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(u).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_mres_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        common_runtime_args=[x.buffer_address(), u.buffer_address(), mask.buffer_address()],
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    c_cta = [wt, gran, 1 if dual else 0, y_bf16]
    fp32_cbs = {0} if x.dtype == ttnn.float32 else set()
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_mres_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=c_cta,
        runtime_args=rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for(fp32_cbs, 4)),
    )

    w_cta = [wt, gran]
    w_cta.extend(ttnn.TensorAccessorArgs(y).get_compile_time_args())
    w_common = [y.buffer_address()]
    if dual:
        assert lo is not None
        w_cta.extend(ttnn.TensorAccessorArgs(lo).get_compile_time_args())
        w_common.append(lo.buffer_address())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_mres_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=[("DUAL_OUT", "1" if dual else "0")],
        common_runtime_args=w_common,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def masked_residual_dual_fwd(
    x: ttnn.Tensor,
    u: ttnn.Tensor,
    mask: ttnn.Tensor,
    *,
    dual: bool = True,
) -> Tuple[ttnn.Tensor, Optional[ttnn.Tensor]]:
    device = x.device()
    num_rows, wt = _mres_dims(x)
    y = ttnn.allocate_tensor_on_device(x.spec, device)
    lo = None
    if dual:
        lo_spec = ttnn.TensorSpec(
            shape=x.shape,
            dtype=ttnn.bfloat16,
            layout=ttnn.TILE_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        )
        lo = ttnn.allocate_tensor_on_device(lo_spec, device)

    key = ("mres_fwd", _dev_key(device), num_rows, wt, x.dtype, dual)
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_mres_fwd_prog(x, u, mask, y, lo, num_rows, wt, dual)
        _PROG_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            x.buffer_address(),
            u.buffer_address(),
            mask.buffer_address(),
        ]
        prog.kernels[1].common_runtime_args = (
            [y.buffer_address(), lo.buffer_address()] if dual else [y.buffer_address()]
        )

    io = [x, u, mask, y, lo] if dual else [x, u, mask, y]
    ttnn.generic_op(io, prog)
    return y, lo


def _build_mres_bw_prog(
    gy: ttnn.Tensor,
    glo: Optional[ttnn.Tensor],
    mask: ttnn.Tensor,
    du: ttnn.Tensor,
    dx: Optional[ttnn.Tensor],
    num_rows: int,
    wt: int,
) -> ttnn.ProgramDescriptor:
    device = gy.device()
    gx, gy_dim = _grid_dims(device)
    dual_in = glo is not None
    write_dx = dx is not None
    gy_fp32 = gy.dtype == ttnn.float32
    need_ones = dual_in or write_dx or gy_fp32
    dx_bf16 = 1 if (dx is not None and dx.dtype == ttnn.bfloat16) else 0
    gran = _choose_gran(wt, 12 if (dual_in or write_dx) else 4)
    _, rt_args = _row_split(num_rows, gx, gy_dim, include_cid=True)
    crs = _full_grid_crs(gx, gy_dim, len(rt_args))
    buf_mult = 3

    gy_dt, gy_tb = _dtype_to_cb(gy.dtype)
    bf_dt, bf_tb = ttnn.bfloat16, 2048

    cbs = [
        _cb_desc(0, buf_mult * gran, gy_dt, gy_tb, crs),
        _cb_desc(2, 2, bf_dt, bf_tb, crs),
        _cb_desc(16, buf_mult * gran, bf_dt, bf_tb, crs),
    ]
    if dual_in:
        glo_dt, glo_tb = _dtype_to_cb(glo.dtype)
        cbs.append(_cb_desc(1, buf_mult * gran, glo_dt, glo_tb, crs))
    if need_ones:
        cbs.append(_cb_desc(3, 1, bf_dt, bf_tb, crs))
        cbs.append(_cb_desc(4, 2, bf_dt, bf_tb, crs))  # cb_m_full (row-broadcast mask)
    if write_dx:
        dx_dt, dx_tb = _dtype_to_cb(dx.dtype)
        cbs.append(_cb_desc(17, buf_mult * gran, dx_dt, dx_tb, crs))

    defines = [
        ("DUAL_IN", "1" if dual_in else "0"),
        ("WRITE_DX", "1" if write_dx else "0"),
        ("NEED_ONES", "1" if need_ones else "0"),
        ("GY_FP32", "1" if gy_fp32 else "0"),
    ]

    r_cta = [wt, gran]
    r_cta.extend(ttnn.TensorAccessorArgs(gy).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
    r_common = [gy.buffer_address(), mask.buffer_address()]
    if dual_in:
        r_cta.extend(ttnn.TensorAccessorArgs(glo).get_compile_time_args())
        r_common.append(glo.buffer_address())
    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_mres_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    fp32_cbs = set()
    if gy.dtype == ttnn.float32:
        fp32_cbs.add(0)
    if dual_in and glo.dtype == ttnn.float32:
        fp32_cbs.add(1)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_mres_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[wt, gran, dx_bf16],
        defines=defines,
        runtime_args=rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for(fp32_cbs, 4)),
    )

    w_cta = [wt, gran]
    w_cta.extend(ttnn.TensorAccessorArgs(du).get_compile_time_args())
    w_common = [du.buffer_address()]
    if write_dx:
        w_cta.extend(ttnn.TensorAccessorArgs(dx).get_compile_time_args())
        w_common.append(dx.buffer_address())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_mres_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=defines,
        common_runtime_args=w_common,
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def masked_residual_dual_bw(
    gy: ttnn.Tensor,
    glo: Optional[ttnn.Tensor],
    mask: ttnn.Tensor,
    *,
    dx_dtype: Optional[ttnn.DataType] = None,
) -> Tuple[Optional[ttnn.Tensor], ttnn.Tensor]:
    """Compute backward of masked_residual_dual.

    Returns (dx, du). If dx_dtype is None, dx is not materialized (caller aliases dx = gy).
    """
    device = gy.device()
    num_rows, wt = _mres_dims(gy)
    du_spec = ttnn.TensorSpec(
        shape=gy.shape,
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    du = ttnn.allocate_tensor_on_device(du_spec, device)
    dx = None
    if dx_dtype is not None:
        dx_spec = ttnn.TensorSpec(
            shape=gy.shape,
            dtype=dx_dtype,
            layout=ttnn.TILE_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        )
        dx = ttnn.allocate_tensor_on_device(dx_spec, device)

    glo_dt = glo.dtype if glo is not None else None
    key = ("mres_bw", _dev_key(device), num_rows, wt, gy.dtype, glo_dt, dx_dtype)
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_mres_bw_prog(gy, glo, mask, du, dx, num_rows, wt)
        _PROG_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = (
            [gy.buffer_address(), mask.buffer_address(), glo.buffer_address()]
            if glo is not None
            else [gy.buffer_address(), mask.buffer_address()]
        )
        prog.kernels[1].common_runtime_args = (
            [du.buffer_address(), dx.buffer_address()] if dx is not None else [du.buffer_address()]
        )

    io = [gy, mask]
    if glo is not None:
        io.append(glo)
    io.append(du)
    if dx is not None:
        io.append(dx)
    ttnn.generic_op(io, prog)
    return dx, du


def masked_residual_dual(
    x,
    u,
    mask,
    *,
    low: Optional[ttnn.DataType] = None,
):
    """Taped/untaped fused y = x + u * col0(mask) with optional bf16 dual output lo = rne_bf16(y).

    Returns ``(y, lo)`` (with ``lo is y`` when not dual), or ``None`` if ineligible.
    """
    from .. import ops

    if not MRES_FUSED:
        return None
    if not ops.taping():
        if not can_fuse_mres(x, u, mask, low=low):
            return None
        dual = (low is not None) and (low != x.dtype) and (x.dtype == ttnn.float32)
        y, lo = masked_residual_dual_fwd(x, u, mask, dual=dual)
        return y, (lo if dual else y)

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]

    tx, tu, tm = ag._wrap(x), ag._wrap(u), ag._wrap(mask)
    xv, uv, mv = tx.value, tu.value, tm.value
    if not can_fuse_mres(xv, uv, mv, low=low):
        return None
    dual = (low is not None) and (low != xv.dtype) and (xv.dtype == ttnn.float32)
    with ops.suspend_tape():
        y_v, lo_v = masked_residual_dual_fwd(xv, uv, mv, dual=dual)

    if not ag.is_grad_enabled() or not (tx.requires_grad or tu.requires_grad):
        y_t = ag.Tensor(y_v, requires_grad=False)
        lo_t = ag.Tensor(lo_v, requires_grad=False) if dual else y_t
        return y_t, lo_t

    x_dt = xv.dtype
    parents = [tx, tu, tm]

    if dual:
        assert lo_v is not None
        seeds = [None, None]

        def fire():
            g_y, g_lo = seeds[0], seeds[1]
            seeds[0] = seeds[1] = None
            if g_y is None and g_lo is None:
                return
            m_cur = tm.value
            need_dx = tx.requires_grad
            need_du = tu.requires_grad
            if g_y is not None and g_lo is not None:
                if need_du:
                    dx, du = masked_residual_dual_bw(
                        g_y, g_lo, m_cur, dx_dtype=x_dt if need_dx else None
                    )
                    if need_dx:
                        tx.add_grad(dx)
                    tu.add_grad(du)
                elif need_dx:
                    tx.add_grad(g_y)
                    tx.add_grad(g_lo)
                return
            g = g_y if g_y is not None else g_lo
            assert g is not None
            if need_du:
                need_cast = need_dx and (g.dtype != x_dt)
                dx, du = masked_residual_dual_bw(
                    g, None, m_cur, dx_dtype=x_dt if need_cast else None
                )
                if need_dx:
                    tx.add_grad(dx if dx is not None else g)
                tu.add_grad(du)
            elif need_dx:
                tx.add_grad(g if g.dtype == x_dt else ttnn.typecast(g, x_dt))

        y_t = ag._tape(y_v, parents, lambda: (lambda g: seeds.__setitem__(0, g)), reads=(2,))
        lo_t = ag._tape(lo_v, parents, lambda: (lambda g: seeds.__setitem__(1, g)), reads=(2,))
        if y_t.node is not None:
            y_t.node.group = fire
        if lo_t.node is not None:
            lo_t.node.group = fire
        return y_t, lo_t

    def make_single():
        def bw(g_y):
            m_cur = tm.value
            need_dx = tx.requires_grad
            need_du = tu.requires_grad
            if need_du:
                need_cast = need_dx and (g_y.dtype != x_dt)
                dx, du = masked_residual_dual_bw(
                    g_y, None, m_cur, dx_dtype=x_dt if need_cast else None
                )
                if need_dx:
                    tx.add_grad(dx if dx is not None else g_y)
                tu.add_grad(du)
            elif need_dx:
                tx.add_grad(g_y if g_y.dtype == x_dt else ttnn.typecast(g_y, x_dt))
        return bw

    y_t = ag._tape(y_v, parents, make_single, reads=(2,))
    return y_t, y_t


# ---------------------------------------------------------------------------
# 2. Pair Outer Hadamard: out[b, i, j, c] = (pi[b, j, c]*m[b, j]) * (pj[b, i, c]*m[b, i])
#    Supports arbitrary C (including C=384!), packed xij [B, N, 2*C] or split (pi, pj),
#    single-pass in-kernel all-to-all L1 reduction backward!
# ---------------------------------------------------------------------------


def _choose_opm_bw_kt_sub(b: int, nt: int, kt: int, max_cores: int) -> Optional[int]:
    """Pick KT_SUB dividing kt so B * NT * (kt // KT_SUB) <= max_cores and NT * KT_SUB <= 48."""
    best = None
    for n_chunks in range(kt, 0, -1):
        if kt % n_chunks != 0:
            continue
        kt_sub = kt // n_chunks
        if b * nt * n_chunks > max_cores:
            continue
        if nt * kt_sub > 48:
            continue
        best = kt_sub
        break
    return best


def can_fuse_opm(
    xij_or_pi: ttnn.Tensor,
    pj: Optional[ttnn.Tensor] = None,
    mask: Optional[ttnn.Tensor] = None,
) -> bool:
    if _exact_fp32_active():
        return False
    if not _is_tile_dram(xij_or_pi) or xij_or_pi.dtype != ttnn.bfloat16:
        return False
    if len(xij_or_pi.shape) != 3:
        return False
    b, n, w = [int(d) for d in xij_or_pi.shape]
    if n % 32 != 0 or n <= 0:
        return False
    if pj is None:
        if w % 64 != 0 or w <= 0:
            return False
        c = w // 2
    else:
        if not _is_tile_dram(pj) or pj.dtype != ttnn.bfloat16:
            return False
        if tuple(pj.shape) != (b, n, w):
            return False
        if w % 32 != 0 or w <= 0:
            return False
        c = w
    if mask is not None:
        if not _is_tile_dram(mask) or mask.dtype != ttnn.bfloat16:
            return False
        if tuple(mask.shape) != (b, n, 1):
            return False
    nt = n // 32
    kt = c // 32
    # Forward holds NT * KT bf16 tiles in cb_pi (x2 when masked -> 4*NT*KT KB <= ~768 KB)
    if nt * kt > 160:
        return False
    gx, gy = _grid_dims(xij_or_pi.device())
    if _choose_opm_bw_kt_sub(b, nt, kt, gx * gy) is None:
        return False
    return True


def _opm_fwd_row_split(b: int, n: int, gx: int, gy: int) -> Tuple[ttnn.CoreRangeSet, list]:
    """Split B * N rows across cores, keeping each core inside a single batch b when possible."""
    max_cores = gx * gy
    if max_cores >= b:
        c_per_b = min(n, max_cores // b)
        coords = []
        args = []
        idx = 0
        for bi_batch in range(b):
            base, rem = divmod(n, c_per_b)
            r = 0
            for j in range(c_per_b):
                cnt = base + (1 if j < rem else 0)
                cx, cy = idx % gx, idx // gx
                cc = ttnn.CoreCoord(cx, cy)
                coords.append(ttnn.CoreRange(cc, cc))
                args.append((cc, [bi_batch * n + r, cnt]))
                r += cnt
                idx += 1
        return _full_grid_crs(gx, gy, len(args)), args
    _, args = _row_split(b * n, gx, gy)
    return _full_grid_crs(gx, gy, len(args)), args


def _build_opm_fwd_prog(
    xij_or_pi: ttnn.Tensor,
    pj: Optional[ttnn.Tensor],
    mask: Optional[ttnn.Tensor],
    out: ttnn.Tensor,
    b: int,
    n: int,
    c: int,
) -> ttnn.ProgramDescriptor:
    device = xij_or_pi.device()
    gx, gy = _grid_dims(device)
    nt = n // 32
    kt = c // 32
    gran = _choose_gran(kt, 4)
    packed = pj is None
    masked = mask is not None
    crs, rt_args = _opm_fwd_row_split(b, n, gx, gy)
    bf_dt, bf_tb = ttnn.bfloat16, 2048
    row_tiles = nt * kt

    cbs = [
        _cb_desc(0, row_tiles, bf_dt, bf_tb, crs),      # cb_pi_in
        _cb_desc(1, 2 * kt, bf_dt, bf_tb, crs),         # cb_pj
        _cb_desc(2, kt, bf_dt, bf_tb, crs),             # cb_pjt (reader scratch)
        _cb_desc(16, 2 * gran, bf_dt, bf_tb, crs),      # cb_out
    ]
    if masked:
        cbs.append(_cb_desc(3, 2 * nt, bf_dt, bf_tb, crs))         # cb_m
        cbs.append(_cb_desc(4, row_tiles, bf_dt, bf_tb, crs))      # cb_pi_m

    defines = [
        ("PACKED", "1" if packed else "0"),
        ("MASKED", "1" if masked else "0"),
    ]

    r_cta = [kt, nt, n]
    r_cta.extend(ttnn.TensorAccessorArgs(xij_or_pi).get_compile_time_args())
    r_common = [xij_or_pi.buffer_address()]
    if not packed:
        assert pj is not None
        r_cta.extend(ttnn.TensorAccessorArgs(pj).get_compile_time_args())
        r_common.append(pj.buffer_address())
    if masked:
        assert mask is not None
        r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
        r_common.append(mask.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_opm_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_opm_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[kt, nt, n, gran],
        defines=defines,
        runtime_args=rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for(set(), 8)),
    )

    w_cta = [kt, nt, gran]
    w_cta.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_opm_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        common_runtime_args=[out.buffer_address()],
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def pair_outer_hadamard_fwd(
    xij_or_pi: ttnn.Tensor,
    pj: Optional[ttnn.Tensor] = None,
    mask: Optional[ttnn.Tensor] = None,
) -> ttnn.Tensor:
    device = xij_or_pi.device()
    b, n, w = [int(d) for d in xij_or_pi.shape]
    c = (w // 2) if pj is None else w
    out_spec = ttnn.TensorSpec(
        shape=[b, n, n, c],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    out = ttnn.allocate_tensor_on_device(out_spec, device)

    key = ("opm_fwd", _dev_key(device), b, n, c, pj is None, mask is not None)
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_opm_fwd_prog(xij_or_pi, pj, mask, out, b, n, c)
        _PROG_CACHE[key] = prog
    else:
        r_common = [xij_or_pi.buffer_address()]
        if pj is not None:
            r_common.append(pj.buffer_address())
        if mask is not None:
            r_common.append(mask.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = [out.buffer_address()]

    io = [xij_or_pi]
    if pj is not None:
        io.append(pj)
    if mask is not None:
        io.append(mask)
    io.append(out)
    ttnn.generic_op(io, prog)
    return out


def _build_opm_bw_prog(
    g: ttnn.Tensor,
    xij_or_pi: ttnn.Tensor,
    pj: Optional[ttnn.Tensor],
    mask: Optional[ttnn.Tensor],
    dxij_or_dpi: ttnn.Tensor,
    dpj: Optional[ttnn.Tensor],
    b: int,
    n: int,
    c: int,
) -> ttnn.ProgramDescriptor:
    device = g.device()
    gx, gy = _grid_dims(device)
    nt = n // 32
    kt = c // 32
    kt_sub = _choose_opm_bw_kt_sub(b, nt, kt, gx * gy)
    assert kt_sub is not None
    n_chunks = kt // kt_sub
    ncores = b * nt * n_chunks
    crs = _full_grid_crs(gx, gy, ncores)

    packed = pj is None
    masked = mask is not None
    g_fp32 = g.dtype == ttnn.float32
    sub_tiles = nt * kt_sub

    # Assign core index for each (bi, cc, ib) -> contiguous peer groups for fast NoC all-to-all!
    group_nocs: Dict[Tuple[int, int], list] = {}
    core_map = []
    idx = 0
    for bi in range(b):
        for ch in range(n_chunks):
            peers = []
            for ib in range(nt):
                cx, cy = idx % gx, idx // gx
                lc = ttnn.CoreCoord(cx, cy)
                nc = device.worker_core_from_logical_core(lc)
                peers.append((int(nc.x), int(nc.y)))
                core_map.append((lc, bi, ib, ch))
                idx += 1
            group_nocs[(bi, ch)] = peers

    rc_rt_args = []
    w_rt_args = []
    for lc, bi, ib, ch in core_map:
        ct_start = ch * kt_sub
        rc_rt_args.append((lc, [bi, ib, ct_start]))
        w_arg = [bi, ib, ct_start]
        for px, py in group_nocs[(bi, ch)]:
            w_arg.extend([px, py])
        w_rt_args.append((lc, w_arg))

    g_dt, g_tb = _dtype_to_cb(g.dtype)
    bf_dt, bf_tb = ttnn.bfloat16, 2048
    fp_dt, fp_tb = ttnn.float32, 4096

    cbs = [
        _cb_desc(0, 2 * kt_sub, g_dt, g_tb, crs),            # cb_g
        _cb_desc(1, sub_tiles, bf_dt, bf_tb, crs),           # cb_pi_in
        _cb_desc(2, 2 * kt_sub, bf_dt, bf_tb, crs),          # cb_pj
        _cb_desc(3, kt_sub, bf_dt, bf_tb, crs),              # cb_pjt (reader scratch)
        _cb_desc(5, 1, bf_dt, bf_tb, crs),                   # cb_ones
        _cb_desc(7, sub_tiles + kt_sub, fp_dt, fp_tb, crs),  # cb_dpi (FIFO)
        _cb_desc(8, 2 * kt_sub, fp_dt, fp_tb, crs),          # cb_dpj_acc (FIFO)
        _cb_desc(9, 2, bf_dt, bf_tb, crs),                   # cb_dpj_red (hi+lo)
        _cb_desc(16, sub_tiles, fp_dt, fp_tb, crs),          # cb_dpi_out
        _cb_desc(17, 2 * kt_sub, fp_dt, fp_tb, crs),         # cb_dpj_row
        _cb_desc(18, kt_sub, fp_dt, fp_tb, crs),             # cb_dpj_tile
        _cb_desc(19, sub_tiles, fp_dt, fp_tb, crs),          # cb_recv
        _cb_desc(20, kt_sub, bf_dt, bf_tb, crs),             # cb_dpj_out
        _cb_desc(21, kt_sub, bf_dt, bf_tb, crs),             # cb_dpi_final
    ]
    if masked:
        cbs.append(_cb_desc(4, nt, bf_dt, bf_tb, crs))         # cb_m
        cbs.append(_cb_desc(6, sub_tiles, bf_dt, bf_tb, crs))  # cb_pi_m

    defines = [
        ("PACKED", "1" if packed else "0"),
        ("MASKED", "1" if masked else "0"),
        ("G_FP32", "1" if g_fp32 else "0"),
    ]

    r_cta = [kt, nt, n, kt_sub]
    r_cta.extend(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(xij_or_pi).get_compile_time_args())
    r_common = [g.buffer_address(), xij_or_pi.buffer_address()]
    if not packed:
        assert pj is not None
        r_cta.extend(ttnn.TensorAccessorArgs(pj).get_compile_time_args())
        r_common.append(pj.buffer_address())
    if masked:
        assert mask is not None
        r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
        r_common.append(mask.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_opm_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=rc_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    fp32_cbs = {7, 8, 18, 19}
    if g_fp32:
        fp32_cbs.add(0)
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_opm_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[nt, kt_sub],
        defines=defines,
        runtime_args=rc_rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for(fp32_cbs, 22)),
    )

    sem_id = 0
    w_cta = [kt, nt, kt_sub, sem_id]
    w_cta.extend(ttnn.TensorAccessorArgs(dxij_or_dpi).get_compile_time_args())
    w_common = [dxij_or_dpi.buffer_address()]
    if not packed:
        assert dpj is not None
        w_cta.extend(ttnn.TensorAccessorArgs(dpj).get_compile_time_args())
        w_common.append(dpj.buffer_address())

    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_opm_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=defines,
        common_runtime_args=w_common,
        runtime_args=w_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    sems = [ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=crs, initial_value=0)]
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def pair_outer_hadamard_bw(
    g: ttnn.Tensor,
    xij_or_pi: ttnn.Tensor,
    pj: Optional[ttnn.Tensor] = None,
    mask: Optional[ttnn.Tensor] = None,
) -> Tuple[ttnn.Tensor, Optional[ttnn.Tensor]]:
    device = g.device()
    b, n, w = [int(d) for d in xij_or_pi.shape]
    c = (w // 2) if pj is None else w
    packed = pj is None

    dxij_or_dpi = ttnn.allocate_tensor_on_device(xij_or_pi.spec, device)
    dpj = None if packed else ttnn.allocate_tensor_on_device(pj.spec, device)

    key = ("opm_bw", _dev_key(device), b, n, c, g.dtype, packed, mask is not None)
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_opm_bw_prog(g, xij_or_pi, pj, mask, dxij_or_dpi, dpj, b, n, c)
        _PROG_CACHE[key] = prog
    else:
        r_common = [g.buffer_address(), xij_or_pi.buffer_address()]
        if pj is not None:
            r_common.append(pj.buffer_address())
        if mask is not None:
            r_common.append(mask.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = (
            [dxij_or_dpi.buffer_address()]
            if packed
            else [dxij_or_dpi.buffer_address(), dpj.buffer_address()]
        )

    io = [g, xij_or_pi]
    if pj is not None:
        io.append(pj)
    if mask is not None:
        io.append(mask)
    io.append(dxij_or_dpi)
    if dpj is not None:
        io.append(dpj)
    ttnn.generic_op(io, prog)
    return dxij_or_dpi, dpj


def pair_outer_hadamard(
    xij_or_pi,
    pj=None,
    mask=None,
):
    """Taped/untaped fused outer Hadamard write: out[b, i, j, c] = (pi*m)[b, j, c] * (pj*m)[b, i, c].

    Returns ``None`` if ineligible.
    """
    from .. import ops

    if not OPM_FUSED:
        return None
    if not ops.taping():
        if not can_fuse_opm(xij_or_pi, pj, mask):
            return None
        return pair_outer_hadamard_fwd(xij_or_pi, pj, mask)

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]

    tx = ag._wrap(xij_or_pi)
    tpj = ag._wrap(pj) if pj is not None else None
    tm = ag._wrap(mask) if mask is not None else None
    xv = tx.value
    pjv = tpj.value if tpj is not None else None
    mv = tm.value if tm is not None else None
    if not can_fuse_opm(xv, pjv, mv):
        return None

    with ops.suspend_tape():
        out_v = pair_outer_hadamard_fwd(xv, pjv, mv)

    needs_grad = tx.requires_grad or (tpj is not None and tpj.requires_grad)
    if not ag.is_grad_enabled() or not needs_grad:
        return ag.Tensor(out_v, requires_grad=False)

    parents = [tx]
    if tpj is not None:
        parents.append(tpj)
    if tm is not None:
        parents.append(tm)
    reads = tuple(range(len(parents)))

    def make():
        def bw(g_in):
            g_bf = g_in if g_in.dtype == ttnn.bfloat16 else ttnn.typecast(g_in, ttnn.bfloat16)
            dpi, dpj = pair_outer_hadamard_bw(
                g_bf,
                tx.value,
                tpj.value if tpj is not None else None,
                tm.value if tm is not None else None,
            )
            if g_bf is not g_in:
                ttnn.deallocate(g_bf)
            if tpj is None:
                if tx.requires_grad:
                    tx.add_grad(dpi)
                else:
                    ttnn.deallocate(dpi)
            else:
                if tx.requires_grad:
                    tx.add_grad(dpi)
                else:
                    ttnn.deallocate(dpi)
                if tpj.requires_grad:
                    tpj.add_grad(dpj)
                else:
                    ttnn.deallocate(dpj)
        return bw

    return ag._tape(out_v, parents, make, reads=reads)


# ---------------------------------------------------------------------------
# 3. Group Pair Biases (RMSNorm + narrow projection + permute + optional mask_scaled)
#    Single-pass forward & single-pass backward with 2-level in-kernel L1 dW reduction!
# ---------------------------------------------------------------------------


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def can_fuse_gb_fwd(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    n_heads: int,
    n_out: int,
    mask_scaled: Optional[ttnn.Tensor] = None,
) -> bool:
    if _exact_fp32_active():
        return False
    if n_out not in (1, 2):
        return False
    h_tot = n_heads * n_out
    if h_tot <= 0 or h_tot > 32:
        return False
    if not (_is_tile_dram(zb) and _is_tile_dram(w)):
        return False
    if zb.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16:
        return False
    if len(zb.shape) != 4 or len(w.shape) != 2:
        return False
    b, n1, n2, c = [int(d) for d in zb.shape]
    if n1 != n2 or n1 % 32 != 0 or c % 32 != 0:
        return False
    if int(w.shape[0]) != c or int(w.shape[1]) != h_tot:
        return False
    if mask_scaled is not None:
        if not _is_tile_dram(mask_scaled) or mask_scaled.dtype != ttnn.bfloat16:
            return False
        if tuple(mask_scaled.shape) != (b, 1, n1, n2):
            return False
    return True


def can_fuse_gb_bw(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    g0: ttnn.Tensor,
    g1: Optional[ttnn.Tensor],
    *,
    split_r: int = 8,
) -> bool:
    if _exact_fp32_active():
        return False
    n_out = 2 if g1 is not None else 1
    if not (_is_tile_dram(zb) and _is_tile_dram(w) and _is_tile_dram(g0)):
        return False
    if g1 is not None and not _is_tile_dram(g1):
        return False
    if zb.dtype != ttnn.bfloat16 or w.dtype != ttnn.bfloat16 or g0.dtype != ttnn.bfloat16:
        return False
    if g1 is not None and g1.dtype != ttnn.bfloat16:
        return False
    if len(zb.shape) != 4 or len(w.shape) != 2 or len(g0.shape) != 4:
        return False
    b, n1, n2, c = [int(d) for d in zb.shape]
    if n1 != n2 or n1 % 32 != 0 or c % 32 != 0:
        return False
    hv = int(g0.shape[1])
    h_tot = hv * n_out
    if h_tot <= 0 or h_tot > 32:
        return False
    if tuple(g0.shape) != (b, hv, n1, n2):
        return False
    if g1 is not None and tuple(g1.shape) != (b, hv, n1, n2):
        return False
    if int(w.shape[0]) != c or int(w.shape[1]) != h_tot:
        return False
    nt = n1 // 32
    kt = c // 32
    if split_r not in (1, 2, 4, 8, 16):
        return False
    total_units = b * nt * nt * split_r
    if total_units < kt:
        return False
    return True


def _choose_gb_fwd_split_r(nunits_total: int, max_cores: int, h_tot: int) -> int:
    """Pick cooperative row-split factor in {1, 2, 4, 8} maximizing chip utilization with h_cnt >= 1."""
    best_sr = 1
    best_util = -1.0
    for sr in (1, 2, 4, 8):
        if sr > h_tot:
            continue
        ngroups = min(nunits_total, max_cores // sr)
        if ngroups <= 0:
            continue
        max_u = (nunits_total + ngroups - 1) // ngroups
        util = (nunits_total * sr) / (max_u * max_cores)
        if util > best_util + 1e-9:
            best_util = util
            best_sr = sr
    return best_sr


def _build_gb_fwd_prog(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    mask_scaled: Optional[ttnn.Tensor],
    outs: List[ttnn.Tensor],
    eps: float,
    n_heads: int,
    fidelity: ttnn.MathFidelity,
) -> ttnn.ProgramDescriptor:
    device = zb.device()
    gx, gy = _grid_dims(device)
    b, n, _, c = [int(d) for d in zb.shape]
    nt = n // 32
    kt = c // 32
    n_out = len(outs)
    h_tot = n_heads * n_out
    masked = mask_scaled is not None

    nunits_total = b * nt * nt
    max_cores = gx * gy
    split_r = _choose_gb_fwd_split_r(nunits_total, max_cores, h_tot)
    ngroups = min(nunits_total, max_cores // split_r)
    ncores = ngroups * split_r
    crs = _full_grid_crs(gx, gy, ncores)
    r_per = 32 // split_r
    h_base, h_rem = divmod(h_tot, split_r)
    h_max = (h_tot + split_r - 1) // split_r
    if split_r > 1:
        sw = (3 if (h_base % 3 == 0 and h_base % 4 != 0) else _choose_gran(h_base, 4)) if (h_rem == 0) else 1
    else:
        sw = _choose_gran(h_tot, 4)

    lcs = [ttnn.CoreCoord(cid % gx, cid // gx) for cid in range(ncores)]
    nocs = []
    for lc in lcs:
        nc = device.worker_core_from_logical_core(lc)
        nocs.append((int(nc.x), int(nc.y)))

    h_slices = []
    hc = 0
    for s in range(split_r):
        cnt = h_base + (1 if s < h_rem else 0)
        h_slices.append((hc, cnt))
        hc += cnt

    u_base, u_rem = divmod(nunits_total, ngroups)
    r_rt_args = []
    c_rt_args = []
    w_rt_args = []
    u_cur = 0
    for gid in range(ngroups):
        nu = u_base + (1 if gid < u_rem else 0)
        g_start = gid * split_r
        peer_xy = []
        for s in range(split_r):
            px, py = nocs[g_start + s]
            peer_xy.extend([px, py])
        for s in range(split_r):
            cid = g_start + s
            lc = lcs[cid]
            h0, hcnt = h_slices[s]
            r_rt_args.append((lc, [u_cur, nu, s, cid]))
            c_rt_args.append((lc, [u_cur, nu, hcnt]))
            if split_r == 1:
                w_rt_args.append((lc, [u_cur, nu, 0, 0, h_tot]))
            else:
                w_rt_args.append((lc, [u_cur, nu, s, h0, hcnt] + peer_xy))
        u_cur += nu

    bf_dt, bf_tb = ttnn.bfloat16, 2048
    rm_tiles = (2 * h_max) if split_r > 1 else 32

    cbs = [
        _cb_desc(0, kt, bf_dt, bf_tb, crs),          # cb_w_raw
        _cb_desc(1, 8 * kt, bf_dt, bf_tb, crs),      # cb_z (4-step deep pipeline, ROWS=2)
        _cb_desc(2, 1, bf_dt, bf_tb, crs),           # cb_one
        _cb_desc(3, rm_tiles, bf_dt, bf_tb, crs),    # cb_rm (double-buffered h_max when SPLIT_R > 1)
        _cb_desc(4, 2 * kt, bf_dt, bf_tb, crs),      # cb_sq
        _cb_desc(6, kt, bf_dt, bf_tb, crs),          # cb_wt (transposed W)
        _cb_desc(16, 2 * sw, bf_dt, bf_tb, crs),     # cb_out
    ]
    if masked:
        cbs.append(_cb_desc(5, 4, bf_dt, bf_tb, crs))         # cb_ms (4-deep for 1-unit pipeline)
        cbs.append(_cb_desc(7, h_max, bf_dt, bf_tb, crs))     # cb_til
    if split_r > 1:
        cbs.append(_cb_desc(8, 2 * r_per, bf_dt, bf_tb, crs))  # cb_rm_part
        cbs.append(_cb_desc(9, 2, bf_dt, bf_tb, crs))          # cb_sync_out

    defines = [
        ("MASKED", "1" if masked else "0"),
        ("N_OUT", str(n_out)),
    ]

    r_cta = [kt, nt, split_r]
    r_cta.extend(ttnn.TensorAccessorArgs(zb).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    r_common = [zb.buffer_address(), w.buffer_address()]
    if masked:
        assert mask_scaled is not None
        r_cta.extend(ttnn.TensorAccessorArgs(mask_scaled).get_compile_time_args())
        r_common.append(mask_scaled.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_gb_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=r_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    comp_cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
        math_approx_mode=False,
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_gb_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[kt, _f32_bits(1.0 / c), _f32_bits(eps), h_tot, split_r, h_max, sw],
        defines=defines,
        runtime_args=c_rt_args,
        config=comp_cfg,
    )

    sem_val0_id, sem_val1_id, sem_free0_id, sem_free1_id = 0, 1, 2, 3
    w_cta = [
        nt,
        n_heads,
        h_tot,
        sw,
        split_r,
        h_max,
        sem_val0_id,
        sem_val1_id,
        sem_free0_id,
        sem_free1_id,
    ]
    w_cta.extend(ttnn.TensorAccessorArgs(outs[0]).get_compile_time_args())
    w_common = [o.buffer_address() for o in outs]
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_gb_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=defines,
        common_runtime_args=w_common,
        runtime_args=w_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    sems = (
        [
            ttnn.SemaphoreDescriptor(id=sem_val0_id, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=sem_val1_id, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=sem_free0_id, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=sem_free1_id, core_ranges=crs, initial_value=0),
        ]
        if split_r > 1
        else []
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def group_biases_fwd(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    eps: float,
    n_heads: int,
    *,
    n_out: int = 1,
    mask_scaled: Optional[ttnn.Tensor] = None,
    fidelity: Optional[ttnn.MathFidelity] = None,
) -> List[ttnn.Tensor]:
    if fidelity is None:
        fidelity = ttnn.MathFidelity.HiFi3
    """Single-pass RMSNorm + narrow projection + permute + optional mask_scaled add."""
    device = zb.device()
    b, n, _, c = [int(d) for d in zb.shape]
    out_spec = ttnn.TensorSpec(
        shape=[b, n_heads, n, n],
        dtype=ttnn.bfloat16,
        layout=ttnn.TILE_LAYOUT,
        buffer_type=ttnn.BufferType.DRAM,
    )
    outs = [ttnn.allocate_tensor_on_device(out_spec, device) for _ in range(n_out)]

    key = (
        "gb_fwd",
        _dev_key(device),
        b,
        n,
        c,
        n_heads,
        n_out,
        _f32_bits(eps),
        mask_scaled is not None,
        fidelity,
    )
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_gb_fwd_prog(zb, w, mask_scaled, outs, eps, n_heads, fidelity)
        _PROG_CACHE[key] = prog
    else:
        r_common = [zb.buffer_address(), w.buffer_address()]
        if mask_scaled is not None:
            r_common.append(mask_scaled.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = [o.buffer_address() for o in outs]

    io = [zb, w]
    if mask_scaled is not None:
        io.append(mask_scaled)
    io.extend(outs)
    ttnn.generic_op(io, prog)
    return outs


def _build_gb_bw_prog(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    g0: ttnn.Tensor,
    g1: Optional[ttnn.Tensor],
    dzb: Optional[ttnn.Tensor],
    dw: Optional[ttnn.Tensor],
    eps: float,
    split_r: int,
    fidelity: Optional[ttnn.MathFidelity] = None,
) -> ttnn.ProgramDescriptor:
    if fidelity is None:
        fidelity = ttnn.MathFidelity.HiFi4
    device = zb.device()
    gx, gy = _grid_dims(device)
    b, n, _, c = [int(d) for d in zb.shape]
    nt = n // 32
    kt = c // 32
    hv = int(g0.shape[1])
    n_out = 2 if g1 is not None else 1
    h_tot = hv * n_out
    need_dz = dzb is not None
    need_dw = dw is not None

    # Auto-upgrade split_r=8 -> 16: with reader bij-caching, split_r=16 keeps G reads ~1x
    # while improving 120-core balance on both B=4 (97.1% vs 94.8%) and B=1 (94.8% vs 85.3%).
    eff_split_r = 16 if split_r == 8 else split_r

    total_units = b * nt * nt * eff_split_r
    ncores = min(total_units, gx * gy)
    crs = _full_grid_crs(gx, gy, ncores)

    # 2-level reduction group layout (every group has >= kt cores so in_grp < kt covers all kt tiles).
    n_grp = max(1, min(10, ncores // kt))
    grp_base, grp_rem = divmod(ncores, n_grp)
    max_grp_len = grp_base + (1 if grp_rem > 0 else 0)

    # Logical & NoC coordinates for every active core cid = 0..ncores-1
    lcs = [ttnn.CoreCoord(cid % gx, cid // gx) for cid in range(ncores)]
    nocs = []
    for lc in lcs:
        nc = device.worker_core_from_logical_core(lc)
        nocs.append((int(nc.x), int(nc.y)))

    # Group membership
    grp_slices = []
    cur = 0
    for gid in range(n_grp):
        glen = grp_base + (1 if gid < grp_rem else 0)
        grp_slices.append((cur, glen))
        cur += glen

    # Unit split across ncores
    u_base, u_rem = divmod(total_units, ncores)
    r_rt_args = []
    c_rt_args = []
    w_rt_args = []
    u_cur = 0
    for gid, (g_start, g_len) in enumerate(grp_slices):
        l1_peer_xy = []
        for t in range(kt):
            px, py = nocs[g_start + t]
            l1_peer_xy.extend([px, py])
        for in_grp in range(g_len):
            cid = g_start + in_grp
            lc = lcs[cid]
            nu = u_base + (1 if cid < u_rem else 0)
            l1_cnt = g_len if (need_dw and in_grp < kt) else 0
            l2_cnt = n_grp if (need_dw and gid == 0 and in_grp < kt) else 0
            l2_x, l2_y = nocs[in_grp] if in_grp < kt else (0, 0)

            r_rt_args.append((lc, [u_cur, nu, cid]))
            c_rt_args.append((lc, [u_cur, nu, l1_cnt, l2_cnt]))
            w_arg = [u_cur, nu, l1_cnt, l2_cnt, in_grp, gid, l2_x, l2_y, cid]
            w_arg.extend(l1_peer_xy)
            w_rt_args.append((lc, w_arg))
            u_cur += nu

    bf_dt, bf_tb = ttnn.bfloat16, 2048
    fp_dt, fp_tb = ttnn.float32, 4096

    cbs = [
        _cb_desc(0, kt, bf_dt, bf_tb, crs),           # cb_w
        _cb_desc(1, 4 * kt, bf_dt, bf_tb, crs),       # cb_z (4-row deep stream)
        _cb_desc(2, 1, bf_dt, bf_tb, crs),            # cb_one
        _cb_desc(3, 4, bf_dt, bf_tb, crs),            # cb_ghj (4-row deep stream)
        _cb_desc(4, h_tot, bf_dt, bf_tb, crs),        # cb_gbuf (reader scratch)
        _cb_desc(6, kt, bf_dt, bf_tb, crs),           # cb_sq
        _cb_desc(7, 1, fp_dt, fp_tb, crs),            # cb_r
        _cb_desc(10, 1, bf_dt, bf_tb, crs),           # cb_gr
    ]
    fp32_cbs = {7}
    if need_dz:
        cbs.extend([
            _cb_desc(5, kt, bf_dt, bf_tb, crs),       # cb_wt
            _cb_desc(8, 1, fp_dt, fp_tb, crs),        # cb_r2c (-R^2/C)
            _cb_desc(9, 1, fp_dt, fp_tb, crs),        # cb_gr_f32
            _cb_desc(12, 2, bf_dt, bf_tb, crs),       # cb_gp_hl
            _cb_desc(13, 1, fp_dt, fp_tb, crs),       # cb_nbeta (-beta, read by FPU mul_tiles)
            _cb_desc(16, 4 * kt, bf_dt, bf_tb, crs),  # cb_dz (4-row deep stream)
        ])
        fp32_cbs.update({8, 9})
    if need_dw:
        cbs.extend([
            _cb_desc(11, 1, bf_dt, bf_tb, crs),            # cb_grt
            _cb_desc(15, 1, bf_dt, bf_tb, crs),            # cb_dw_bf
            _cb_desc(17, kt, fp_dt, fp_tb, crs),           # cb_dwt_out (packer_l1_acc)
            _cb_desc(18, max_grp_len, fp_dt, fp_tb, crs),  # cb_recv1
            _cb_desc(19, 1, fp_dt, fp_tb, crs),            # cb_l1_out
            _cb_desc(20, n_grp, fp_dt, fp_tb, crs),        # cb_recv2
            _cb_desc(21, 1, bf_dt, bf_tb, crs),            # cb_dw_out
        ])
        fp32_cbs.update({18, 20})

    defines = [
        ("N_OUT", str(n_out)),
        ("NEED_DZ", "1" if need_dz else "0"),
        ("NEED_DW", "1" if need_dw else "0"),
    ]

    r_cta = [kt, nt, hv, h_tot, eff_split_r]
    r_cta.extend(ttnn.TensorAccessorArgs(zb).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(w).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(g0).get_compile_time_args())
    r_common = [zb.buffer_address(), w.buffer_address(), g0.buffer_address()]
    if g1 is not None:
        r_cta.extend(ttnn.TensorAccessorArgs(g1).get_compile_time_args())
        r_common.append(g1.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_gb_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=r_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    comp_cfg = _fp32_compute_cfg(_unpack_modes_for(fp32_cbs, 64))
    comp_cfg.math_fidelity = fidelity
    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_gb_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[kt, _f32_bits(1.0 / c), _f32_bits(-1.0 / c), _f32_bits(eps), eff_split_r],
        defines=defines,
        runtime_args=c_rt_args,
        config=comp_cfg,
    )

    sem0_id, sem1_id = 0, 1
    w_cta = [kt, nt, eff_split_r, sem0_id, sem1_id]
    w_common = []
    if need_dz:
        assert dzb is not None
        w_cta.extend(ttnn.TensorAccessorArgs(dzb).get_compile_time_args())
        w_common.append(dzb.buffer_address())
    if need_dw:
        assert dw is not None
        w_cta.extend(ttnn.TensorAccessorArgs(dw).get_compile_time_args())
        w_common.append(dw.buffer_address())

    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_gb_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=defines,
        common_runtime_args=w_common,
        runtime_args=w_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    sems = (
        [
            ttnn.SemaphoreDescriptor(id=sem0_id, core_ranges=crs, initial_value=0),
            ttnn.SemaphoreDescriptor(id=sem1_id, core_ranges=crs, initial_value=0),
        ]
        if need_dw
        else []
    )
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def group_biases_bw(
    zb: ttnn.Tensor,
    w: ttnn.Tensor,
    g0: ttnn.Tensor,
    g1: Optional[ttnn.Tensor],
    eps: float,
    *,
    need_dz: bool = True,
    need_dw: bool = True,
    split_r: int = 8,
    fidelity: Optional[ttnn.MathFidelity] = None,
) -> Tuple[Optional[ttnn.Tensor], Optional[ttnn.Tensor]]:
    """Single-pass backward of RMSNorm + narrow projection + permute (0 intermediate DRAM round-trips)."""
    if fidelity is None:
        fidelity = ttnn.MathFidelity.HiFi4
    device = zb.device()
    b, n, _, c = [int(d) for d in zb.shape]
    hv = int(g0.shape[1])
    n_out = 2 if g1 is not None else 1

    dzb = ttnn.allocate_tensor_on_device(zb.spec, device) if need_dz else None
    dw = ttnn.allocate_tensor_on_device(w.spec, device) if need_dw else None

    key = (
        "gb_bw",
        _dev_key(device),
        b,
        n,
        c,
        hv,
        n_out,
        _f32_bits(eps),
        need_dz,
        need_dw,
        split_r,
        fidelity,
    )
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_gb_bw_prog(zb, w, g0, g1, dzb, dw, eps, split_r, fidelity)
        _PROG_CACHE[key] = prog
    else:
        r_common = [zb.buffer_address(), w.buffer_address(), g0.buffer_address()]
        if g1 is not None:
            r_common.append(g1.buffer_address())
        w_common = []
        if dzb is not None:
            w_common.append(dzb.buffer_address())
        if dw is not None:
            w_common.append(dw.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = w_common

    io = [zb, w, g0]
    if g1 is not None:
        io.append(g1)
    if dzb is not None:
        io.append(dzb)
    if dw is not None:
        io.append(dw)
    ttnn.generic_op(io, prog)
    return dzb, dw


def group_biases(
    zb,
    w,
    n_heads: int,
    n_out: int,
    eps: float,
    mask_scaled=None,
    *,
    split_r: int = 8,
    fidelity=None,
):
    """Taped/untaped single-pass RMSNorm + narrow bias projection + permute + optional mask_scaled.

    Returns a list of ``n_out`` ``[B, n_heads, N, N]`` tensors, or ``None`` if ineligible.
    """
    from .. import ops

    if not GB_FUSED:
        return None
    if not ops.taping():
        if not can_fuse_gb_fwd(zb, w, n_heads, n_out, mask_scaled):
            return None
        return group_biases_fwd(zb, w, eps, n_heads, n_out=n_out, mask_scaled=mask_scaled, fidelity=fidelity)

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]; from .. import lnbw as _lnbw

    zb_t = ag._wrap(zb)
    w_t = ag._wrap(w)
    zb_v = zb_t.value
    w_v = w_t.value
    ms_v = getattr(mask_scaled, "value", mask_scaled)
    if not can_fuse_gb_fwd(zb_v, w_v, n_heads, n_out, ms_v):
        return None

    with ops.suspend_tape():
        outs_v = group_biases_fwd(zb_v, w_v, eps, n_heads, n_out=n_out, mask_scaled=ms_v, fidelity=fidelity)

    if not ag.is_grad_enabled() or not (zb_t.requires_grad or w_t.requires_grad):
        return [ag.Tensor(o, requires_grad=False) for o in outs_v]

    parents = [zb_t, w_t]

    def _run_bw(g0, g1):
        need_dz = zb_t.requires_grad
        need_dw = w_t.requires_grad
        if not (need_dz or need_dw):
            return
        zb_cur = zb_t.value
        w_cur = w_t.value
        g0_bf = g0 if g0.dtype == ttnn.bfloat16 else ttnn.typecast(g0, ttnn.bfloat16)
        g1_bf = None
        if g1 is not None:
            g1_bf = g1 if g1.dtype == ttnn.bfloat16 else ttnn.typecast(g1, ttnn.bfloat16)
        # Pick the highest valid split_r <= requested split_r
        sr = split_r
        while sr > 1 and not can_fuse_gb_bw(zb_cur, w_cur, g0_bf, g1_bf, split_r=sr):
            sr //= 2
        if can_fuse_gb_bw(zb_cur, w_cur, g0_bf, g1_bf, split_r=sr):
            dzb, dw = group_biases_bw(
                zb_cur, w_cur, g0_bf, g1_bf, eps,
                need_dz=need_dz, need_dw=need_dw, split_r=sr,
            )
            if g0_bf is not g0:
                ttnn.deallocate(g0_bf)
            if g1_bf is not None and g1_bf is not g1:
                ttnn.deallocate(g1_bf)
            if dzb is not None:
                zb_t.add_grad(dzb)
            if dw is not None:
                w_t.add_grad(dw)
            return
        if g0_bf is not g0:
            ttnn.deallocate(g0_bf)
        if g1_bf is not None and g1_bf is not g1:
            ttnn.deallocate(g1_bf)
        # Fallback for tiny / non-eligible shapes
        bwcfg = ag.precise_config()
        if g1 is None:
            db_hn = g0
            own_hn = False
        else:
            db_hn = ttnn.concat([g0, g1], dim=1)
            own_hn = True
        mid = ttnn.transpose(db_hn, -3, -2)
        db = ttnn.transpose(mid, -2, -1)
        ttnn.deallocate(mid)
        if own_hn:
            ttnn.deallocate(db_hn)
        zn = ttnn.rms_norm(zb_cur, epsilon=eps, compute_kernel_config=bwcfg)
        if need_dw:
            dw = ag._matmul(ag._flat2d(zn), ag._flat2d(db), transpose_a=True, compute_kernel_config=bwcfg)
            w_t.add_grad(dw)
        ttnn.deallocate(zn)
        if need_dz:
            dzn = ag._via2d(db, lambda v: ag._matmul(v, w_cur, transpose_b=True, compute_kernel_config=bwcfg))
            dzb = _lnbw.layer_norm_bw(zb_cur, dzn, None, eps, center=False)
            ttnn.deallocate(dzn)
            zb_t.add_grad(dzb)
        ttnn.deallocate(db)

    if n_out == 1:
        def make1():
            return lambda g: _run_bw(g, None)
        return [ag._tape(outs_v[0], parents, make1, reads=(0, 1))]

    seeds = [None, None]

    def fire():
        g0, g1 = seeds[0], seeds[1]
        seeds[0] = seeds[1] = None
        if g0 is None and g1 is None:
            return
        if g0 is None:
            z0 = ttnn.zeros_like(g1)
            _run_bw(z0, g1)
            ttnn.deallocate(z0)
        elif g1 is None:
            z1 = ttnn.zeros_like(g0)
            _run_bw(g0, z1)
            ttnn.deallocate(z1)
        else:
            _run_bw(g0, g1)

    o0 = ag._tape(outs_v[0], parents, lambda: (lambda g: seeds.__setitem__(0, g)), reads=(0, 1))
    o1 = ag._tape(outs_v[1], parents, lambda: (lambda g: seeds.__setitem__(1, g)), reads=(0, 1))
    if o0.node is not None:
        o0.node.group = fire
    if o1.node is not None:
        o1.node.group = fire
    return [o0, o1]


# ---------------------------------------------------------------------------
# 4. Packed Masked RMS-AdaLN:
#    y = (rms_norm(x, eps) * sigmoid(gb[..., :C] + gamma_b) + gb[..., C:]) * mask
#    Single-pass fwd & single-pass bwd (with in-kernel L1 dgamma_b reduction).
# ---------------------------------------------------------------------------


def can_fuse_adaln_packed(
    x: ttnn.Tensor,
    gb: ttnn.Tensor,
    gamma_b: ttnn.Tensor,
    mask: Optional[ttnn.Tensor] = None,
) -> bool:
    if _exact_fp32_active():
        return False
    if not (_is_tile_dram(x) and _is_tile_dram(gb) and _is_tile_dram(gamma_b)):
        return False
    if x.dtype != ttnn.bfloat16 or gb.dtype != ttnn.bfloat16 or gamma_b.dtype != ttnn.bfloat16:
        return False
    if len(x.shape) < 2 or len(gb.shape) != len(x.shape):
        return False
    xs = tuple(int(d) for d in x.shape)
    gbs = tuple(int(d) for d in gb.shape)
    gbis = tuple(int(d) for d in gamma_b.shape)
    c = xs[-1]
    if c % 32 != 0 or c <= 0 or c > 1536:
        return False
    if gbs[:-1] != xs[:-1] or gbs[-1] != 2 * c:
        return False
    if gbis[-1] != c or len(gbis) not in (1, 2):
        return False
    if len(gbis) == 2 and gbis[0] != 1:
        return False
    if mask is not None:
        if not _is_tile_dram(mask) or mask.dtype != ttnn.bfloat16:
            return False
        ms = tuple(int(d) for d in mask.shape)
        if ms[:-1] != xs[:-1] or ms[-1] != 1:
            return False
    prod = 1
    for d in tuple(int(v) for v in x.padded_shape)[:-1]:
        prod *= d
    if prod % 32 != 0:
        return False
    return True


def _build_adaln_fwd_prog(
    x: ttnn.Tensor,
    gb: ttnn.Tensor,
    gamma_b: ttnn.Tensor,
    mask: Optional[ttnn.Tensor],
    y: ttnn.Tensor,
    eps: float,
) -> ttnn.ProgramDescriptor:
    device = x.device()
    gx, gy = _grid_dims(device)
    num_rows, kt = _mres_dims(x)
    c = int(x.shape[-1])
    masked = mask is not None

    _, rt_args = _row_split(num_rows, gx, gy)
    crs = _full_grid_crs(gx, gy, len(rt_args))
    bf_dt, bf_tb = ttnn.bfloat16, 2048
    fp_dt, fp_tb = ttnn.float32, 4096

    cbs = [
        _cb_desc(0, 2 * kt, bf_dt, bf_tb, crs),      # cb_x
        _cb_desc(1, 2 * kt, bf_dt, bf_tb, crs),      # cb_g
        _cb_desc(2, 2 * kt, bf_dt, bf_tb, crs),      # cb_b
        _cb_desc(3, kt, bf_dt, bf_tb, crs),          # cb_gbias
        _cb_desc(4, 1, bf_dt, bf_tb, crs),           # cb_one
        _cb_desc(6, kt, bf_dt, bf_tb, crs),          # cb_sq
        _cb_desc(7, 1, fp_dt, fp_tb, crs),           # cb_r
        _cb_desc(16, 2 * kt, bf_dt, bf_tb, crs),     # cb_y
    ]
    if masked:
        cbs.append(_cb_desc(5, 2, bf_dt, bf_tb, crs))

    defines = [("MASKED", "1" if masked else "0")]

    r_cta = [kt]
    r_cta.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(gb).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(gamma_b).get_compile_time_args())
    r_common = [x.buffer_address(), gb.buffer_address(), gamma_b.buffer_address()]
    if masked:
        assert mask is not None
        r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
        r_common.append(mask.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_adaln_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_adaln_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[kt, _f32_bits(1.0 / c), _f32_bits(eps)],
        defines=defines,
        runtime_args=rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for({7}, 64)),
    )

    w_cta = [kt]
    w_cta.extend(ttnn.TensorAccessorArgs(y).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_adaln_fwd.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        common_runtime_args=[y.buffer_address()],
        runtime_args=rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)


def rms_adaln_packed_fwd(
    x: ttnn.Tensor,
    gb: ttnn.Tensor,
    gamma_b: ttnn.Tensor,
    mask: Optional[ttnn.Tensor],
    eps: float,
) -> ttnn.Tensor:
    device = x.device()
    num_rows, kt = _mres_dims(x)
    y = ttnn.allocate_tensor_on_device(x.spec, device)

    key = ("adaln_fwd", _dev_key(device), num_rows, kt, _f32_bits(eps), mask is not None)
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_adaln_fwd_prog(x, gb, gamma_b, mask, y, eps)
        _PROG_CACHE[key] = prog
    else:
        r_common = [x.buffer_address(), gb.buffer_address(), gamma_b.buffer_address()]
        if mask is not None:
            r_common.append(mask.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = [y.buffer_address()]

    io = [x, gb, gamma_b]
    if mask is not None:
        io.append(mask)
    io.append(y)
    ttnn.generic_op(io, prog)
    return y


def _build_adaln_bw_prog(
    dy: ttnn.Tensor,
    x: ttnn.Tensor,
    gb: ttnn.Tensor,
    gamma_b: ttnn.Tensor,
    mask: Optional[ttnn.Tensor],
    dx: ttnn.Tensor,
    dgb: ttnn.Tensor,
    dgamma_b: Optional[ttnn.Tensor],
    eps: float,
) -> ttnn.ProgramDescriptor:
    device = x.device()
    gx, gy = _grid_dims(device)
    num_rows, kt = _mres_dims(x)
    c = int(x.shape[-1])
    masked = mask is not None
    need_gbias = dgamma_b is not None

    _, base_rt = _row_split(num_rows, gx, gy)
    ncores = len(base_rt)
    crs = _full_grid_crs(gx, gy, ncores)

    nocs = []
    for lc, _ in base_rt:
        nc = device.worker_core_from_logical_core(lc)
        nocs.append((int(nc.x), int(nc.y)))
    peer_xy = []
    for px, py in nocs:
        peer_xy.extend([px, py])

    n_own_max = (kt + ncores - 1) // ncores if need_gbias else 0

    r_rt_args = []
    c_rt_args = []
    w_rt_args = []
    for cid, (lc, (row0, nrows)) in enumerate(base_rt):
        n_own = ((kt - cid + ncores - 1) // ncores) if (need_gbias and cid < kt) else 0
        r_rt_args.append((lc, [row0, nrows]))
        c_rt_args.append((lc, [row0, nrows, n_own, ncores]))
        w_arg = [row0, nrows, n_own, ncores, cid]
        if need_gbias:
            w_arg.extend(peer_xy)
        w_rt_args.append((lc, w_arg))

    bf_dt, bf_tb = ttnn.bfloat16, 2048
    fp_dt, fp_tb = ttnn.float32, 4096

    cbs = [
        _cb_desc(0, 2 * kt, bf_dt, bf_tb, crs),      # cb_dy
        _cb_desc(1, 2 * kt, bf_dt, bf_tb, crs),      # cb_x
        _cb_desc(2, 2 * kt, bf_dt, bf_tb, crs),      # cb_g
        _cb_desc(3, kt, bf_dt, bf_tb, crs),          # cb_gbias
        _cb_desc(4, 1, bf_dt, bf_tb, crs),           # cb_one
        _cb_desc(6, kt, bf_dt, bf_tb, crs),          # cb_sq
        _cb_desc(7, 1, fp_dt, fp_tb, crs),           # cb_r
        _cb_desc(8, 1, fp_dt, fp_tb, crs),           # cb_r3c
        _cb_desc(9, kt, fp_dt, fp_tb, crs),          # cb_dxn
        _cb_desc(10, 2, fp_dt, fp_tb, crs),          # cb_dot_acc
        _cb_desc(11, 2, bf_dt, bf_tb, crs),          # cb_hl
        _cb_desc(12, 1, fp_dt, fp_tb, crs),          # cb_beta
        _cb_desc(14, 1, fp_dt, fp_tb, crs),          # cb_s_tmp
        _cb_desc(16, 2 * kt, bf_dt, bf_tb, crs),     # cb_dx
        _cb_desc(17, 2 * kt, bf_dt, bf_tb, crs),     # cb_dg
        _cb_desc(18, 2 * kt, bf_dt, bf_tb, crs),     # cb_dbeta
    ]
    fp32_cbs = {7, 8, 9, 10, 12, 14}
    if masked:
        cbs.append(_cb_desc(5, 2, bf_dt, bf_tb, crs))
    if need_gbias:
        cbs.extend([
            _cb_desc(13, kt + 1, fp_dt, fp_tb, crs),                  # cb_dgb_acc
            _cb_desc(19, kt, fp_dt, fp_tb, crs),                      # cb_dgb_loc
            _cb_desc(20, max(1, n_own_max) * ncores, fp_dt, fp_tb, crs),  # cb_recv
            _cb_desc(21, max(1, n_own_max), bf_dt, bf_tb, crs),       # cb_dgb_out
        ])
        fp32_cbs.update({13, 20})

    defines = [
        ("MASKED", "1" if masked else "0"),
        ("NEED_GBIAS", "1" if need_gbias else "0"),
    ]

    r_cta = [kt]
    r_cta.extend(ttnn.TensorAccessorArgs(dy).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(gb).get_compile_time_args())
    r_cta.extend(ttnn.TensorAccessorArgs(gamma_b).get_compile_time_args())
    r_common = [dy.buffer_address(), x.buffer_address(), gb.buffer_address(), gamma_b.buffer_address()]
    if masked:
        assert mask is not None
        r_cta.extend(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
        r_common.append(mask.buffer_address())

    reader = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "reader_adaln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=r_cta,
        defines=defines,
        common_runtime_args=r_common,
        runtime_args=r_rt_args,
        config=ttnn.ReaderConfigDescriptor(),
    )

    compute = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "compute_adaln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=[kt, _f32_bits(1.0 / c), _f32_bits(eps)],
        defines=defines,
        runtime_args=c_rt_args,
        config=_fp32_compute_cfg(_unpack_modes_for(fp32_cbs, 64)),
    )

    sem_id = 0
    w_cta = [kt, sem_id]
    w_cta.extend(ttnn.TensorAccessorArgs(dx).get_compile_time_args())
    w_cta.extend(ttnn.TensorAccessorArgs(dgb).get_compile_time_args())
    w_common = [dx.buffer_address(), dgb.buffer_address()]
    if need_gbias:
        assert dgamma_b is not None
        w_cta.extend(ttnn.TensorAccessorArgs(dgamma_b).get_compile_time_args())
        w_common.append(dgamma_b.buffer_address())

    writer = ttnn.KernelDescriptor(
        kernel_source=str(_KDIR / "writer_adaln_bw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=crs,
        compile_time_args=w_cta,
        defines=defines,
        common_runtime_args=w_common,
        runtime_args=w_rt_args,
        config=ttnn.WriterConfigDescriptor(),
    )

    sems = [ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=crs, initial_value=0)] if need_gbias else []
    return ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)


def rms_adaln_packed_bw(
    dy: ttnn.Tensor,
    x: ttnn.Tensor,
    gb: ttnn.Tensor,
    gamma_b: ttnn.Tensor,
    mask: Optional[ttnn.Tensor],
    eps: float,
    *,
    need_gbias: bool = True,
) -> Tuple[ttnn.Tensor, ttnn.Tensor, Optional[ttnn.Tensor]]:
    device = x.device()
    num_rows, kt = _mres_dims(x)
    dx = ttnn.allocate_tensor_on_device(x.spec, device)
    dgb = ttnn.allocate_tensor_on_device(gb.spec, device)
    dgamma_b = ttnn.allocate_tensor_on_device(gamma_b.spec, device) if need_gbias else None

    key = (
        "adaln_bw",
        _dev_key(device),
        num_rows,
        kt,
        _f32_bits(eps),
        mask is not None,
        need_gbias,
    )
    prog = _PROG_CACHE.get(key)
    if prog is None:
        prog = _build_adaln_bw_prog(dy, x, gb, gamma_b, mask, dx, dgb, dgamma_b, eps)
        _PROG_CACHE[key] = prog
    else:
        r_common = [dy.buffer_address(), x.buffer_address(), gb.buffer_address(), gamma_b.buffer_address()]
        if mask is not None:
            r_common.append(mask.buffer_address())
        w_common = [dx.buffer_address(), dgb.buffer_address()]
        if dgamma_b is not None:
            w_common.append(dgamma_b.buffer_address())
        prog.kernels[0].common_runtime_args = r_common
        prog.kernels[1].common_runtime_args = w_common

    io = [dy, x, gb, gamma_b]
    if mask is not None:
        io.append(mask)
    io.extend([dx, dgb])
    if dgamma_b is not None:
        io.append(dgamma_b)
    ttnn.generic_op(io, prog)
    return dx, dgb, dgamma_b


def rms_adaln_packed(
    x,
    gb,
    gamma_b,
    mask,
    eps: float,
    *,
    force: bool = False,
):
    """Taped/untaped fused packed masked RMS-AdaLN. Returns ``None`` if ineligible."""
    from .. import ops

    if not (ADALN_PACKED_FUSED or force):
        return None
    if not ops.taping():
        if not can_fuse_adaln_packed(x, gb, gamma_b, mask):
            return None
        return rms_adaln_packed_fwd(x, gb, gamma_b, mask, eps)

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]

    tx, tgb, tgbias = ag._wrap(x), ag._wrap(gb), ag._wrap(gamma_b)
    tm = ag._wrap(mask) if mask is not None else None
    xv, gbv, gbiasv = tx.value, tgb.value, tgbias.value
    mv = tm.value if tm is not None else None
    if not can_fuse_adaln_packed(xv, gbv, gbiasv, mv):
        return None

    with ops.suspend_tape():
        y_v = rms_adaln_packed_fwd(xv, gbv, gbiasv, mv, eps)

    needs_grad = tx.requires_grad or tgb.requires_grad or tgbias.requires_grad
    if not ag.is_grad_enabled() or not needs_grad:
        return ag.Tensor(y_v, requires_grad=False)

    parents = [tx, tgb, tgbias]
    if tm is not None:
        parents.append(tm)
    reads = tuple(range(len(parents)))

    def make():
        def bw(dy):
            dy_bf = dy if dy.dtype == ttnn.bfloat16 else ttnn.typecast(dy, ttnn.bfloat16)
            need_gbias = tgbias.requires_grad
            dx, dgb, dgbias = rms_adaln_packed_bw(
                dy_bf,
                tx.value,
                tgb.value,
                tgbias.value,
                tm.value if tm is not None else None,
                eps,
                need_gbias=need_gbias,
            )
            if dy_bf is not dy:
                ttnn.deallocate(dy_bf)
            if tx.requires_grad:
                tx.add_grad(dx)
            else:
                ttnn.deallocate(dx)
            if tgb.requires_grad:
                tgb.add_grad(dgb)
            else:
                ttnn.deallocate(dgb)
            if dgbias is not None:
                tgbias.add_grad(dgbias)
        return bw

    return ag._tape(y_v, parents, make, reads=reads)


# ---------------------------------------------------------------------------
# 5. Sequence-Token Linear Wrapper (delegating to `tt_bio.rfd4.seq_mm` BH 12x10)
# ---------------------------------------------------------------------------


def seq_linear(
    x,
    w,
    bias=None,
    *,
    dtype=None,
    activation=None,
    memory_config=None,
    compute_kernel_config=None,
):
    """Taped BH 12x10 large-FFN sequence linear (`seq_mm_fwd` + `seq_mm_dx` + `seq_mm_dw`).

    Untaped inference returns ``None`` so served inference stays untouched; taped large-FFN
    contractions (`max(K, N) >= 2048`, `bias is None`) use swept BH `12x10` `seq_mm_fwd`,
    `seq_mm_dx`, and `seq_mm_dw` (`768->6144`, `3072->768`, `768->4096`, `2048->768`).

    Returns ``None`` when ineligible so the caller falls back to `Module._lin`.
    """
    if not SEQ_MM_FUSED or activation is not None or memory_config is not None or bias is not None or _exact_fp32_active():
        return None
    if ttnn is None:
        return None
    if dtype is not None and dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return None

    from .. import ops
    if not ops.taping() and not SEQ_MM_UNTAPED:
        return None

    from . import seq_mm as _seq_mm
    if not _seq_mm.SEQ_MM_ENABLED:
        return None

    # autograd is already imported here (ops.taping() is on above); reach it through sys.modules
    # like every other taped site in this file, so the inference path keeps no static import of it.
    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
    from .. import tenstorrent as TT

    tx, tw = ag._wrap(x), ag._wrap(w)
    xv, wv = tx.value, tw.value
    if len(xv.shape) < 2 or len(wv.shape) != 2:
        return None
    k, n = int(xv.shape[-1]), int(wv.shape[-1])
    if max(k, n) < 2048:
        return None
    if not _seq_mm.eligible(xv, wv, op="fwd"):
        return None

    out_dt = TT._dtype(ttnn.bfloat16) if dtype is None else dtype
    with ops.suspend_tape():
        out_v = _seq_mm.seq_mm_fwd(
            xv,
            wv,
            dtype=out_dt,
            compute_kernel_config=compute_kernel_config,
        )

    needs_grad = tx.requires_grad or tw.requires_grad
    if not ag.is_grad_enabled() or not needs_grad:
        return ag.Tensor(out_v, requires_grad=False)

    bwcfg = ag.bw_matmul_config(xv, wv)
    xshape, wshape = xv.shape, wv.shape

    def make():
        def bw(g):
            if tx.requires_grad:
                if _seq_mm.eligible(g, tw.value, op="dx"):
                    dx = _seq_mm.seq_mm_dx(
                        g,
                        tw.value,
                        compute_kernel_config=bwcfg,
                        dtype=(tx.value.dtype if tx.value.dtype == ttnn.bfloat16 else None),
                    )
                else:
                    dx = ag._via2d(
                        g,
                        lambda v: ag._matmul(v, tw.value, transpose_b=True, compute_kernel_config=bwcfg),
                    )
                tx.add_grad(ag._reduce_to(dx, xshape))

            if tw.requires_grad:
                if _seq_mm.eligible(tx.value, g, op="dw", return_db=False):
                    dw = _seq_mm.seq_mm_dw(
                        tx.value,
                        g,
                        compute_kernel_config=bwcfg,
                        return_db=False,
                    )
                    tw.add_grad(ag._reduce_to(dw, wshape))
                else:
                    xf, gf = ag._flat2d(tx.value), ag._flat2d(g)
                    tw.add_grad(
                        ag._reduce_to(
                            ag._matmul(xf, gf, transpose_a=True, compute_kernel_config=bwcfg, dtype=ttnn.float32),
                            wshape,
                        )
                    )

        return bw

    return ag._tape(out_v, [tx, tw], make, reads=ag._cross_reads(tx, tw))

