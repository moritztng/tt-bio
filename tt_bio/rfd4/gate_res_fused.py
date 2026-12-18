"""Fused Blackhole C++ kernels for RFD4 `AdaptiveScale + Residual` forward & backward.

Forward (`gate_res_fwd`): computes in one Tensix program (fp32 DEST accumulation):
  u  = h * phi(g) * mask       where phi(g) = sigmoid(g) if use_sigmoid else g
  y  = x + u                   (or just u when x is None)
  lo = round_rne_bf16(y)       (optional dual bf16 output when x is fp32 and dual=True)

Replaces 2-4 separate DRAM passes (`multiply(SIGMOID)` + `multiply(mask)` + `residual_dual` or
`typecast` + `add`) with 1 single Tensix kernel.

Backward (`gate_res_bw`): computes in one Tensix program (fp32 DEST accumulation):
  d  = f32(g_y) + f32(g_lo)    (when dual cotangents arrive; else f32(g_y))
  dx = d                       (written when write_dx=True; zero-copy alias dx = g_y otherwise!)
  dm = d * mask                (if mask is given)
  dh = dm * s, dg = dm * h * s * (1 - s)   (use_sigmoid=True; or dh = dm * g, dg = dm * h)

Supports both full `[B, N, D]` gates (100% tile-parallel across the full BH core grid) and
row-broadcast `[B, 1, D]` gates (in-kernel column reduction via `REDUCE_COL`, zero `_sum_leading`).
"""

from __future__ import annotations

import math
from pathlib import Path

import ttnn

from .. import genq
from .. import ops as _ops
from ..envflags import env_flag
from ..rne_add import _NUM_CBS, _split_plan, _tile_count, _tile_grid

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_gate_res"

TILE = 32
GRAN = 4
_ELEM = {ttnn.bfloat16: 2, ttnn.float32: 4}

# Forward CB indices (must match kernels/rfd4_gate_res/*_fwd.cpp)
_F_H_CB, _F_G_CB, _F_X_CB, _F_M_CB, _F_ONES_CB = 0, 1, 2, 3, 4
_F_Y_CB, _F_LO_CB = 16, 17

# Backward CB indices (must match kernels/rfd4_gate_res/*_bw.cpp)
_B_GY_CB, _B_H_CB, _B_G_CB, _B_GLO_CB, _B_M_CB, _B_ONES_CB = 0, 1, 2, 3, 4, 5
_B_DG_ACC_CB, _B_DG_RED_CB = 7, 8
_B_DH_CB, _B_DG_CB, _B_DX_CB = 16, 17, 18

#: Master lever (default ON once verified; set TT_BIO_GATE_RES_FUSED=0 for A/B stock baseline).
GATE_RES_FUSED = env_flag("TT_BIO_GATE_RES_FUSED", True)

#: Cumulative dispatch telemetry.
STATS = {"fwd": 0, "fwd_decline": 0, "bw": 0, "bw_decline": 0}
REJECTS: dict = {}

_FWD_CACHE: dict = {}
_BW_CACHE: dict = {}
ADDR_WRITE_MODE = None


def reset_stats() -> None:
    for k in STATS:
        STATS[k] = 0
    REJECTS.clear()


def _reject(kind: str, reason: str, shape=None) -> bool:
    STATS[f"{kind}_decline"] += 1
    key = (kind, reason, tuple(int(d) for d in shape) if shape is not None else ())
    REJECTS[key] = REJECTS.get(key, 0) + 1
    return False


def _set_addr_mode(pd) -> None:
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        nargs = len(pd.kernels[0].common_runtime_args)
        pd.kernels[0].common_runtime_args = [probe] + [0] * (nargs - 1)
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = [0] * nargs


def _dev_key(device):
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _cb(idx: int, depth: int, dtype, core_grid):
    tb = TILE * TILE * _ELEM[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=depth * tb, core_ranges=core_grid, format_descriptors=[fmt])


def _is_interleaved_tile(t) -> bool:
    return (
        t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _dims_3d(shape) -> tuple[int, int, int] | None:
    """Normalise `[..., N, D]` to `(B, N, D)` where `B = prod(shape[:-2])`."""
    s = [int(d) for d in shape]
    if len(s) < 2:
        return None
    b = math.prod(s[:-2]) if len(s) > 2 else 1
    return (b, s[-2], s[-1])


def _parse_gate_and_mask(h, g, mask):
    """Validate `(h, g, mask)` geometry. Returns `(B, Nt, Wt, bcast_g, masked)` or None."""
    hd = _dims_3d(h.shape)
    gd = _dims_3d(g.shape)
    if hd is None or gd is None:
        return None
    b, n, d = hd
    gb, gn, gd_ = gd
    if b <= 0 or n <= 0 or d <= 0 or gb != b or gd_ != d:
        return None
    hp = _dims_3d(h.padded_shape)
    if hp is None or hp[2] != d or hp[2] % TILE != 0 or hp[1] % TILE != 0:
        return None
    nt = hp[1] // TILE
    wt = hp[2] // TILE
    if gn == n:
        bcast_g = False
        if _tile_grid(g) != _tile_grid(h):
            return None
    elif gn == 1:
        # Broadcast gate `[B, 1, D]` requires aligned N (no unmasked ragged rows in reduction).
        if hp[1] != n:
            return None
        gp = _dims_3d(g.padded_shape)
        if gp is None or gp[0] != b or gp[1] != TILE or gp[2] != d:
            return None
        bcast_g = True
    else:
        return None

    masked = mask is not None
    if masked:
        if mask.dtype != ttnn.bfloat16 or not _is_interleaved_tile(mask):
            return None
        md = _dims_3d(mask.shape)
        mp = _dims_3d(mask.padded_shape)
        if md is None or mp is None or md[0] != b or md[1] != n or md[2] != 1:
            return None
        if mp[1] != hp[1] or mp[2] != TILE:
            return None
    return (b, nt, wt, bcast_g, masked)


def eligible_fwd(x, h, g, *, mask=None, dual: bool = False) -> bool:
    if not GATE_RES_FUSED:
        return False
    if h.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16:
        return _reject("fwd", "hg_dtype", h.shape)
    if not _is_interleaved_tile(h) or not _is_interleaved_tile(g):
        return _reject("fwd", "hg_layout", h.shape)
    if x is not None:
        if x.dtype not in _ELEM or not _is_interleaved_tile(x):
            return _reject("fwd", "x_fmt", x.shape)
        if tuple(int(d) for d in x.shape) != tuple(int(d) for d in h.shape):
            return _reject("fwd", "x_shape", x.shape)
        if _tile_grid(x) != _tile_grid(h):
            return _reject("fwd", "x_grid", x.shape)
    if dual and (x is None or x.dtype != ttnn.float32):
        return _reject("fwd", "dual_requires_f32_x", h.shape)
    if _parse_gate_and_mask(h, g, mask) is None:
        return _reject("fwd", "geom", h.shape)
    return True


def eligible_bw(g_y, h, g, *, g_lo=None, mask=None, write_dx: bool = False) -> bool:
    if not GATE_RES_FUSED:
        return False
    if g_y.dtype not in _ELEM or h.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16:
        return _reject("bw", "dtype", h.shape)
    if not (_is_interleaved_tile(g_y) and _is_interleaved_tile(h) and _is_interleaved_tile(g)):
        return _reject("bw", "layout", h.shape)
    if tuple(int(d) for d in g_y.shape) != tuple(int(d) for d in h.shape) or _tile_grid(g_y) != _tile_grid(h):
        return _reject("bw", "gy_shape", g_y.shape)
    if g_lo is not None:
        if g_lo.dtype != ttnn.bfloat16 or not _is_interleaved_tile(g_lo):
            return _reject("bw", "glo_fmt", g_lo.shape)
        if tuple(int(d) for d in g_lo.shape) != tuple(int(d) for d in h.shape) or _tile_grid(g_lo) != _tile_grid(h):
            return _reject("bw", "glo_shape", g_lo.shape)
    if write_dx and g_lo is None:
        # When g_lo is None, dx is a zero-copy alias of g_y; kernel only writes dx when summing dual cotangents.
        return _reject("bw", "write_dx_without_glo", h.shape)
    if _parse_gate_and_mask(h, g, mask) is None:
        return _reject("bw", "geom", h.shape)
    return True


def _make_split(device, num_units: int):
    num_cores, core_grid, cg1, cg2, work1, work2 = _split_plan(device, num_units)
    assign, placed = {}, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    assign[(cx, cy)] = (placed, per_core)
                    placed += per_core
    assert (len(assign), placed) == (num_cores, num_units), (len(assign), placed, num_units)
    plan_ct = genq.compact_plan(assign, core_grid) if genq.compact() else None
    genq_ct = [1] + plan_ct if plan_ct else [0] * 8
    rd_rt, cp_rt, wr_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if plan_ct is None:
        for (cx, cy), (fst, per_core) in assign.items():
            rd_rt[cx][cy] = [fst, per_core]
            cp_rt[cx][cy] = [fst, per_core]
            wr_rt[cx][cy] = [fst, per_core]
    return core_grid, genq_ct, rd_rt, cp_rt, wr_rt


def _acc_args(t) -> list[int]:
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _build_fwd(x, h, g, mask, y, lo, *, use_sigmoid: bool, bcast_g: int, nt: int, wt: int):
    dev = h.device()
    has_res = x is not None
    masked = mask is not None
    dual = lo is not None
    rne_y = (y.dtype == ttnn.bfloat16)
    num_tiles = _tile_count(h)
    bcast_mode = int(bcast_g)
    bcast_compute = int(bcast_mode == 1)

    core_grid, genq_ct, rd_rt, cp_rt, wr_rt = _make_split(dev, num_tiles)

    reader_ct = (
        [GRAN, int(has_res), int(masked), bcast_mode, wt, nt]
        + _acc_args(h)
        + _acc_args(g)
        + _acc_args(x if has_res else h)
        + _acc_args(mask if masked else h)
        + genq_ct
    )
    writer_ct = (
        [GRAN, int(dual), int(masked or bcast_compute), wt]
        + _acc_args(y)
        + _acc_args(lo if dual else y)
        + genq_ct
    )
    compute_ct = (
        [GRAN, int(has_res), int(dual), int(use_sigmoid), int(masked), bcast_compute, int(rne_y), wt]
        + genq_ct
    )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    if has_res and x.dtype == ttnn.float32:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[_F_X_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    n_common_r = 8 if bcast_mode == 2 else 4
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=reader_ct, runtime_args=rd_rt,
        common_runtime_args=[0] * n_common_r, config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=writer_ct, runtime_args=wr_rt,
        common_runtime_args=[0, 0], config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=compute_ct, runtime_args=cp_rt,
        config=cfg,
    )

    cbs = [
        _cb(_F_H_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(_F_G_CB, 2 * GRAN, ttnn.bfloat16, core_grid),
        _cb(_F_Y_CB, 2 * GRAN, y.dtype, core_grid),
    ]
    if has_res:
        cbs.append(_cb(_F_X_CB, 2 * GRAN, x.dtype, core_grid))
    if masked:
        cbs.append(_cb(_F_M_CB, 2, ttnn.bfloat16, core_grid))
    if bcast_compute:
        cbs.append(_cb(_F_ONES_CB, 1, ttnn.bfloat16, core_grid))
    if dual:
        cbs.append(_cb(_F_LO_CB, 2 * GRAN, ttnn.bfloat16, core_grid))

    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _build_bw(g_y, h, g, g_lo, mask, dh, dg, dx, *, use_sigmoid: bool, bcast_g: bool, b: int, nt: int, wt: int):
    dev = h.device()
    dual_in = g_lo is not None
    write_dx = dx is not None
    masked = mask is not None
    num_units = (b * wt) if bcast_g else _tile_count(h)

    core_grid, genq_ct, rd_rt, cp_rt, wr_rt = _make_split(dev, num_units)

    reader_ct = (
        [GRAN, int(dual_in), int(masked), int(bcast_g), wt, nt]
        + _acc_args(g_y)
        + _acc_args(h)
        + _acc_args(g)
        + _acc_args(g_lo if dual_in else h)
        + _acc_args(mask if masked else h)
        + genq_ct
    )
    writer_ct = (
        [GRAN, int(write_dx), int(masked), int(bcast_g), wt, nt]
        + _acc_args(dh)
        + _acc_args(dg)
        + _acc_args(dx if write_dx else dh)
        + genq_ct
    )
    compute_ct = (
        [GRAN, int(dual_in), int(write_dx), int(use_sigmoid), int(masked), int(bcast_g), wt, nt]
        + genq_ct
    )

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    need_modes = False
    if g_y.dtype == ttnn.float32:
        modes[_B_GY_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        need_modes = True
    if bcast_g:
        modes[_B_DG_ACC_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        need_modes = True
    if need_modes:
        cfg.unpack_to_dest_mode = modes

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bw.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=reader_ct, runtime_args=rd_rt,
        common_runtime_args=[0, 0, 0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bw.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=writer_ct, runtime_args=wr_rt,
        common_runtime_args=[0, 0, 0], config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"), source_type=src,
        core_ranges=core_grid, compile_time_args=compute_ct, runtime_args=cp_rt,
        config=cfg,
    )

    d_depth = 2 if bcast_g else (2 * GRAN)
    cbs = [
        _cb(_B_GY_CB, d_depth, g_y.dtype, core_grid),
        _cb(_B_H_CB, d_depth, ttnn.bfloat16, core_grid),
        _cb(_B_G_CB, 2 if bcast_g else (2 * GRAN), ttnn.bfloat16, core_grid),
        _cb(_B_DH_CB, d_depth, ttnn.bfloat16, core_grid),
        _cb(_B_DG_CB, 2 if bcast_g else (2 * GRAN), ttnn.bfloat16, core_grid),
    ]
    if dual_in:
        cbs.append(_cb(_B_GLO_CB, d_depth, ttnn.bfloat16, core_grid))
    if masked:
        cbs.append(_cb(_B_M_CB, 2, ttnn.bfloat16, core_grid))
    if masked or bcast_g:
        cbs.append(_cb(_B_ONES_CB, 1, ttnn.bfloat16, core_grid))
    if write_dx:
        cbs.append(_cb(_B_DX_CB, d_depth, dx.dtype, core_grid))
    if bcast_g:
        cbs.append(_cb(_B_DG_ACC_CB, 2, ttnn.float32, core_grid))
        cbs.append(_cb(_B_DG_RED_CB, 2, ttnn.bfloat16, core_grid))

    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def gate_res_fwd(x, h, g, *, mask=None, use_sigmoid: bool = True, dual: bool = False):
    """Raw fused forward: `y = (x +) h * phi(g) * mask`, optional dual bf16 `lo`. None on decline."""
    if not eligible_fwd(x, h, g, mask=mask, dual=dual):
        return None
    b, nt, wt, bcast_g, masked = _parse_gate_and_mask(h, g, mask)
    dev = h.device()
    y_dtype = x.dtype if x is not None else ttnn.bfloat16
    mc = ttnn.DRAM_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(h.shape, y_dtype, ttnn.TILE_LAYOUT, dev, mc)
    lo = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc) if dual else None

    gs = dev.compute_with_storage_grid_size()
    key = (
        _dev_key(dev), b, nt, wt, bcast_g, masked, bool(use_sigmoid),
        None if x is None else x.dtype, y_dtype, dual,
        h.memory_config().buffer_type, g.memory_config().buffer_type,
        None if x is None else x.memory_config().buffer_type,
        None if mask is None else mask.memory_config().buffer_type,
        gs.x, gs.y, genq.compact(),
    )
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _FWD_CACHE[key] = _build_fwd(
            x, h, g, mask, y, lo, use_sigmoid=use_sigmoid, bcast_g=bcast_g, nt=nt, wt=wt,
        )

    common_r = [
        h.buffer_address(), g.buffer_address(),
        0 if x is None else x.buffer_address(),
        0 if mask is None else mask.buffer_address(),
    ]
    common_w = [y.buffer_address(), 0 if lo is None else lo.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        rd, wr, cp = entry["kernels"]
        rd.common_runtime_args = common_r
        wr.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"])

    io = [h, g]
    if x is not None:
        io.append(x)
    if mask is not None:
        io.append(mask)
    io.append(y)
    if lo is not None:
        io.append(lo)
    ttnn.generic_op(io, pd)
    STATS["fwd"] += 1
    return (y, lo) if dual else y


def gate_res_bw(g_y, h, g, *, g_lo=None, mask=None, use_sigmoid: bool = True, write_dx: bool = False):
    """Raw fused backward: `(dx, dh, dg)`. When `g_lo is None` and `not write_dx`, `dx is g_y` (zero copy!)."""
    if not eligible_bw(g_y, h, g, g_lo=g_lo, mask=mask, write_dx=write_dx):
        return None
    b, nt, wt, bcast_g, masked = _parse_gate_and_mask(h, g, mask)
    dev = h.device()
    mc = ttnn.DRAM_MEMORY_CONFIG
    dh = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    dg = ttnn.allocate_tensor_on_device(g.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    dx = (
        ttnn.allocate_tensor_on_device(g_y.shape, g_y.dtype, ttnn.TILE_LAYOUT, dev, mc)
        if write_dx else None
    )

    gs = dev.compute_with_storage_grid_size()
    key = (
        _dev_key(dev), b, nt, wt, bcast_g, masked, bool(use_sigmoid),
        g_y.dtype, g_lo is not None, write_dx,
        g_y.memory_config().buffer_type, h.memory_config().buffer_type, g.memory_config().buffer_type,
        None if g_lo is None else g_lo.memory_config().buffer_type,
        None if mask is None else mask.memory_config().buffer_type,
        gs.x, gs.y, genq.compact(),
    )
    entry = _BW_CACHE.get(key)
    if entry is None:
        entry = _BW_CACHE[key] = _build_bw(
            g_y, h, g, g_lo, mask, dh, dg, dx,
            use_sigmoid=use_sigmoid, bcast_g=bcast_g, b=b, nt=nt, wt=wt,
        )

    common_r = [
        g_y.buffer_address(), h.buffer_address(), g.buffer_address(),
        0 if g_lo is None else g_lo.buffer_address(),
        0 if mask is None else mask.buffer_address(),
    ]
    common_w = [dh.buffer_address(), dg.buffer_address(), 0 if dx is None else dx.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        rd, wr, cp = entry["kernels"]
        rd.common_runtime_args = common_r
        wr.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"])

    io = [g_y, h, g]
    if g_lo is not None:
        io.append(g_lo)
    if mask is not None:
        io.append(mask)
    io.extend([dh, dg])
    if dx is not None:
        io.append(dx)
    ttnn.generic_op(io, pd)
    STATS["bw"] += 1
    return (dx if write_dx else g_y), dh, dg


def _gate_res_taped(x, h, g, *, mask=None, use_sigmoid: bool = True, res_dtype=None, low_dtype=None):
    """Taped wrapper for `gate_res_fwd` / `gate_res_bw` (lazy autograd import, zero inference coupling)."""
    import sys as _sys
    ag = _sys.modules["tt_bio.autograd"]
    tt = _sys.modules["tt_bio.taped_ttnn"]

    tx = tt._wrap(x) if x is not None else None
    th = tt._wrap(h)
    tg = tt._wrap(g)
    tm = tt._wrap(mask) if mask is not None else None
    if tm is not None and tm.requires_grad:
        return None

    xv = None if tx is None else tx.value
    hv, gv = th.value, tg.value
    mv = None if tm is None else tm.value
    if xv is not None and res_dtype is not None and xv.dtype != res_dtype:
        return None
    dual = (xv is not None and xv.dtype == ttnn.float32 and low_dtype == ttnn.bfloat16)

    res = gate_res_fwd(xv, hv, gv, mask=mv, use_sigmoid=use_sigmoid, dual=dual)
    if res is None:
        return None
    out_v, lo_v = res if dual else (res, None)

    parents = ([tx] if tx is not None else []) + [th, tg] + ([tm] if tm is not None else [])
    if not ag.is_grad_enabled() or not any(p.requires_grad for p in parents):
        if dual:
            return ag.Tensor(out_v), ag.Tensor(lo_v)
        if low_dtype is not None and xv is not None and xv.dtype == low_dtype:
            t_out = ag.Tensor(out_v)
            return t_out, t_out
        return ag.Tensor(out_v)

    # `x` is NEVER read in backward (not in `reads`), dropping 3.15 MB/sublayer from the tape.
    off = 1 if tx is not None else 0
    read_idxs = []
    if th.requires_grad or tg.requires_grad:
        read_idxs.extend([off, off + 1])
        if tm is not None:
            read_idxs.append(off + 2)
    reads = tuple(read_idxs)

    def _run_bw_and_scatter(g_y, g_lo):
        if g_y is None and g_lo is None:
            return
        if g_y is not None and g_lo is not None:
            want_dx = (tx is not None and tx.requires_grad)
            if th.requires_grad or tg.requires_grad:
                bw = gate_res_bw(
                    g_y, th.value, tg.value, g_lo=g_lo, mask=None if tm is None else tm.value,
                    use_sigmoid=use_sigmoid, write_dx=want_dx,
                )
                if bw is not None:
                    dx, dh, dg = bw
                    if want_dx:
                        tx.add_grad(dx)
                    if th.requires_grad:
                        th.add_grad(dh)
                    else:
                        ttnn.deallocate(dh)
                    if tg.requires_grad:
                        tg.add_grad(dg)
                    else:
                        ttnn.deallocate(dg)
                    return
            # Fallback if only tx wants grad or bw declined
            if want_dx:
                tx.add_grad(g_y)
                tx.add_grad(g_lo)
            if th.requires_grad or tg.requires_grad:
                d_sum = ttnn.add(g_y, ttnn.typecast(g_lo, g_y.dtype))
                _fallback_gate_bw(d_sum, th, tg, tm, use_sigmoid)
                ttnn.deallocate(d_sum)
            return

        g_single = g_y if g_y is not None else g_lo
        if tx is not None and tx.requires_grad:
            # Zero-copy alias when cotangent already matches residual dtype!
            tx.add_grad(
                g_single if g_single.dtype == tx.value.dtype else ttnn.typecast(g_single, tx.value.dtype)
            )
        if not (th.requires_grad or tg.requires_grad):
            return
        bw = gate_res_bw(
            g_single, th.value, tg.value, g_lo=None, mask=None if tm is None else tm.value,
            use_sigmoid=use_sigmoid, write_dx=False,
        )
        if bw is not None:
            _, dh, dg = bw
            if th.requires_grad:
                th.add_grad(dh)
            else:
                ttnn.deallocate(dh)
            if tg.requires_grad:
                tg.add_grad(dg)
            else:
                ttnn.deallocate(dg)
            return
        _fallback_gate_bw(g_single, th, tg, tm, use_sigmoid)

    if dual:
        seeds = [None, None]

        def fire():
            g0, g1 = seeds[0], seeds[1]
            seeds[0] = seeds[1] = None
            _run_bw_and_scatter(g0, g1)

        out = ag._tape(out_v, parents, lambda: (lambda g_: seeds.__setitem__(0, g_)), reads=reads)
        lo = ag._tape(lo_v, parents, lambda: (lambda g_: seeds.__setitem__(1, g_)), reads=reads)
        if out.node is not None:
            out.node.group = fire
        if lo.node is not None:
            lo.node.group = fire
        return out, lo

    def make():
        def bw(g_):
            _run_bw_and_scatter(g_, None)
        return bw

    out = ag._tape(out_v, parents, make, reads=reads)
    if low_dtype is not None and xv is not None and xv.dtype == low_dtype:
        return out, out
    return out


def _fallback_gate_bw(d, th, tg, tm, use_sigmoid: bool) -> None:
    """Composed fallback for backward if `gate_res_bw` ever declines."""
    import sys as _sys; tt = _sys.modules["tt_bio.taped_ttnn"]

    dm = ttnn.multiply(d, tm.value) if tm is not None else d
    gv, hv = tg.value, th.value
    s = ttnn.sigmoid(gv) if use_sigmoid else gv
    if th.requires_grad:
        th.add_grad(tt._reduce_to(ttnn.multiply(dm, s), hv.shape))
    if tg.requires_grad:
        if use_sigmoid:
            ds = ttnn.multiply(s, ttnn.rsub(s, 1.0))
            dg_full = ttnn.multiply(ttnn.multiply(dm, hv), ds)
            ttnn.deallocate(ds)
        else:
            dg_full = ttnn.multiply(dm, hv)
        tg.add_grad(tt._reduce_to(dg_full, gv.shape))
    if use_sigmoid:
        ttnn.deallocate(s)
    if dm is not d:
        ttnn.deallocate(dm)


def gate_res(x, h, g, *, mask=None, use_sigmoid: bool = True, res_dtype=None, low_dtype=None):
    """Unified fused `AdaptiveScale (+ Residual)` for both taped training and untaped inference.

    - `x is not None`: computes `y = x + h * phi(g) * mask`, returning `(y, lo)` when `low_dtype`
      is requested (with `lo` = bf16 copy for fp32 `x`, or `lo is y` for bf16 `x`), else `y`.
    - `x is None`: computes `y = h * phi(g) * mask`, returning `y`.
    Returns `None` when disabled or ineligible so callers fall back cleanly to stock ops.
    """
    if not GATE_RES_FUSED:
        return None
    if _ops.taping():
        if not _ops.recording():
            # Grad-off forward under open tape (e.g. `recycle_region`): unwrap and run raw.
            import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
            args, kw = _ops.grad_hook().raw((x, h, g, mask), {})
            xv, hv, gv, mv = args
            if xv is not None and res_dtype is not None and xv.dtype != res_dtype:
                return None
            dual = (xv is not None and xv.dtype == ttnn.float32 and low_dtype == ttnn.bfloat16)
            res = gate_res_fwd(xv, hv, gv, mask=mv, use_sigmoid=use_sigmoid, dual=dual)
            if res is None:
                return None
            if dual:
                return ag.Tensor(res[0]), ag.Tensor(res[1])
            t_out = ag.Tensor(res)
            return (t_out, t_out) if (low_dtype is not None and xv is not None and xv.dtype == low_dtype) else t_out
        return _gate_res_taped(
            x, h, g, mask=mask, use_sigmoid=use_sigmoid, res_dtype=res_dtype, low_dtype=low_dtype,
        )

    if x is not None and res_dtype is not None and x.dtype != res_dtype:
        return None
    dual = (x is not None and x.dtype == ttnn.float32 and low_dtype == ttnn.bfloat16)
    res = gate_res_fwd(x, h, g, mask=mask, use_sigmoid=use_sigmoid, dual=dual)
    if res is None:
        return None
    if dual:
        return res
    if low_dtype is not None and x is not None and x.dtype == low_dtype:
        return res, res
    return res


def gate_res_fwd_packed(x, h, g_packed, *, row_base: int = 0, row_stride: int = 1, col_off: int = 0,
                        use_sigmoid: bool = False, dual: bool = False):
    """Fused forward reading tile-broadcast gate `g_packed` (`[U, 32, total_D]`, all 32 rows equal)."""
    if not GATE_RES_FUSED or _ops.taping():
        return None
    if h.dtype != ttnn.bfloat16 or g_packed.dtype != ttnn.bfloat16:
        return None
    if not _is_interleaved_tile(h) or not _is_interleaved_tile(g_packed):
        return None
    hd = _dims_3d(h.shape)
    hp = _dims_3d(h.padded_shape)
    gp = _dims_3d(g_packed.padded_shape)
    if hd is None or hp is None or gp is None:
        return None
    b, n, d = hd
    if hp[1] != n or hp[2] != d or hp[1] % TILE != 0 or hp[2] % TILE != 0:
        return None
    nt, wt = hp[1] // TILE, hp[2] // TILE
    g_total_wt = gp[2] // TILE
    if col_off < 0 or col_off + wt > g_total_wt:
        return None
    if x is not None:
        if x.dtype not in _ELEM or not _is_interleaved_tile(x):
            return None
        if tuple(int(v) for v in x.shape) != tuple(int(v) for v in h.shape) or _tile_grid(x) != _tile_grid(h):
            return None
    if dual and (x is None or x.dtype != ttnn.float32):
        return None
    dev = h.device()
    y_dtype = x.dtype if x is not None else ttnn.bfloat16
    mc = ttnn.DRAM_MEMORY_CONFIG
    y = ttnn.allocate_tensor_on_device(h.shape, y_dtype, ttnn.TILE_LAYOUT, dev, mc)
    lo = ttnn.allocate_tensor_on_device(h.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc) if dual else None
    gs = dev.compute_with_storage_grid_size()
    key = (
        "packed", _dev_key(dev), b, nt, wt, 2, False, bool(use_sigmoid),
        None if x is None else x.dtype, y_dtype, dual,
        h.memory_config().buffer_type, g_packed.memory_config().buffer_type,
        None if x is None else x.memory_config().buffer_type, None,
        gs.x, gs.y, genq.compact(),
    )
    entry = _FWD_CACHE.get(key)
    if entry is None:
        entry = _FWD_CACHE[key] = _build_fwd(
            x, h, g_packed, None, y, lo, use_sigmoid=use_sigmoid, bcast_g=2, nt=nt, wt=wt,
        )
    common_r = [
        h.buffer_address(), g_packed.buffer_address(),
        0 if x is None else x.buffer_address(), 0,
        int(row_base), int(row_stride), int(g_total_wt), int(col_off),
    ]
    common_w = [y.buffer_address(), 0 if lo is None else lo.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        rd, wr, cp = entry["kernels"]
        rd.common_runtime_args = common_r
        wr.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"])
    io = [h, g_packed]
    if x is not None:
        io.append(x)
    io.append(y)
    if lo is not None:
        io.append(lo)
    ttnn.generic_op(io, pd)
    STATS["fwd"] += 1
    return (y, lo) if dual else y


def gate_res_packed(x, h, g_packed, *, row_base: int = 0, row_stride: int = 1, col_off: int = 0,
                    use_sigmoid: bool = False, res_dtype=None, low_dtype=None):
    """Untaped fused `AdaptiveScale (+ Residual)` reading from packed tile-broadcast `g_packed`."""
    if not GATE_RES_FUSED or _ops.taping():
        return None
    if x is not None and res_dtype is not None and x.dtype != res_dtype:
        return None
    dual = (x is not None and x.dtype == ttnn.float32 and low_dtype == ttnn.bfloat16)
    res = gate_res_fwd_packed(
        x, h, g_packed, row_base=row_base, row_stride=row_stride, col_off=col_off,
        use_sigmoid=use_sigmoid, dual=dual,
    )
    if res is None:
        return None
    if dual:
        return res
    if low_dtype is not None and x is not None and x.dtype == low_dtype:
        return res, res
    return res
