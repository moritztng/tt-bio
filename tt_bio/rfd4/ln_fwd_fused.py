# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Custom Blackhole 12x10 single-pass C++ `LayerNorm` & `RMSNorm` forward kernels.

Designed to saturate Blackhole's 435 GB/s GDDR6 DRAM roofline on RFD4 pair and
sequence shapes (`[4, 256, 256, 384]`, `[1, 256, 256, 384]`, `[4, 256, 256, 256]`,
`[4, 256, 768]`) while remaining MeshDevice-safe and drop-in compatible with
`ttnn.layer_norm` and `ttnn.rms_norm`.

Key capabilities of `ln_fwd_fused`:
- Single-pass DRAM read of `x`, keeping row tiles in L1 with exact fp32 statistics.
- Unified LayerNorm (`rms=False`) and RMSNorm (`rms=True`), with optional `weight` and `bias`.
- Direct `bfloat16`, `bfloat8_b`, or `float32` output packing (halving write traffic
  and eliminating a separate `ttnn.typecast` pass when `out_dtype=ttnn.bfloat8_b`).
- Optional fused residual add (`res_in` -> writes `z_out = x + res_in` and `ln(z_out)`
  in one kernel pass, saving a full DRAM round-trip).
- Optional per-row fp32 `rstd` and/or `mean` tile outputs (`out_rstd=True`, `out_mean=True`,
  logical shape `(*x.shape[:-1], 1)` in `TILE_LAYOUT`) for backward reuse.
- Row-major core split across the full compute grid (spreading small row counts across
  all 12 Blackhole columns), bank-staggered GDDR6 access, and in-place cached
  `ProgramDescriptor` address updates.
"""
from __future__ import annotations

import collections
import math
import struct
from pathlib import Path

try:
    import ttnn
except ImportError:  # pragma: no cover - CPU-only environments without ttnn
    ttnn = None

from ..envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_ln_fwd"

_TILE = 32
_NUM_CBS = 64
_L1_LIMIT = 1_250_000

#: Master switch (default ON; set TT_BIO_RFD4_LN_FWD_FUSED=0 to force stock fallback).
LN_FWD_FUSED = env_flag("TT_BIO_RFD4_LN_FWD_FUSED", True)

STATS: collections.Counter = collections.Counter()
_CACHE: dict = {}
_ADDR_WRITE_MODE: str | None = None


def reset_stats() -> None:
    """Clear cumulative dispatch counters."""
    STATS.clear()


def clear_cache() -> None:
    """Clear cached `ProgramDescriptor` entries (e.g. after device close/reopen)."""
    _CACHE.clear()


def _dev_key(device):
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat16:
        return 2048
    if dtype == ttnn.float32:
        return 4096
    if dtype == ttnn.bfloat8_b:
        return 1088
    raise ValueError(f"unsupported dtype for ln_fwd_fused: {dtype}")


def _cb(idx: int, depth: int, dtype, grid):
    tb = _tile_bytes(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=depth * tb, core_ranges=grid, format_descriptors=[fmt])


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _ln_scalers(K: int, eps: float) -> tuple[int, int, int]:
    """Return `(scaler_packed_bf16, mean_fix_f32_bits, eps_f32_bits)`.

    Uses exact power-of-2 `1/p2` in bf16 for `reduce_tile` (zero mantissa loss), then
    applies exact fp32 `p2/K` via `mul_unary_tile` when `K` is not a power of two.
    """
    p2 = 1 << (K.bit_length() - 1)
    inv_bf16 = _f32_bits(1.0 / p2) >> 16
    scaler = (inv_bf16 << 16) | inv_bf16
    mean_fix = 0 if p2 == K else _f32_bits(p2 / K)
    eps_bits = _f32_bits(eps)
    return scaler, mean_fix, eps_bits


def _is_interleaved_tile(t) -> bool:
    return (
        t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _pad_shape(t) -> tuple[int, ...]:
    ps = getattr(t, "padded_shape", None)
    return tuple(int(d) for d in (ps if ps is not None else t.shape))


def _tile_rows_and_wt(t) -> tuple[int, int]:
    ps = _pad_shape(t)
    wt = ps[-1] // _TILE
    rows = math.prod(ps[:-1]) // _TILE
    return rows, wt


def _row_major_ranges(start: int, count: int, width: int) -> list:
    """Merge `count` row-major cores starting at linear index `start` into <= 3 `CoreRange`s."""
    out = []
    y, x = divmod(start, width)
    if count > 0 and x != 0:
        take = min(count, width - x)
        out.append(ttnn.CoreRange(ttnn.CoreCoord(x, y), ttnn.CoreCoord(x + take - 1, y)))
        count -= take
        y += 1
    if count > 0:
        full, count = divmod(count, width)
        if full:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(width - 1, y + full - 1)))
            y += full
        if count:
            out.append(ttnn.CoreRange(ttnn.CoreCoord(0, y), ttnn.CoreCoord(count - 1, y)))
    return out


def _row_major_split(grid_size, units: int):
    """Row-major core split immune to `ttnn.split_work_to_cores`'s group-2 bug.

    Returns `(num_cores, all_cores_crs, core_list)` where `core_list` is a list of
    `(cx, cy, first_row, num_rows, core_idx)` covering `[0, units)`.
    """
    gx, gy = int(grid_size.x), int(grid_size.y)
    total_cores = gx * gy
    num_cores = min(units, total_cores)
    if num_cores <= 0:
        return 0, ttnn.CoreRangeSet([]), []
    per, rem = divmod(units, num_cores)
    n1 = rem if rem else num_cores
    w1 = per + 1 if rem else per
    w2 = per if rem else 0

    all_crs = ttnn.CoreRangeSet(_row_major_ranges(0, num_cores, gx))
    cores = []
    first = 0
    for idx in range(num_cores):
        cy, cx = divmod(idx, gx)
        nrows = w1 if idx < n1 else w2
        cores.append((cx, cy, first, nrows, idx))
        first += nrows
    assert first == units, (first, units)
    return num_cores, all_crs, cores


def _set_addr_mode(pd) -> None:
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        nargs = len(pd.kernels[0].common_runtime_args)
        pd.kernels[0].common_runtime_args = [probe] + [0] * (nargs - 1)
        _ADDR_WRITE_MODE = (
            "in_place" if pd.kernels[0].common_runtime_args[0] == probe else "rebuild"
        )


def _l1_estimate(
    wt: int,
    x_dt,
    out_dt,
    res_dt,
    w_dt,
    b_dt,
    *,
    rms: bool,
    write_res: bool,
    out_rstd: bool,
    out_mean: bool,
) -> tuple[int, int]:
    """Return `(base_l1, io_one_row_l1)` in bytes."""
    x_tb = _tile_bytes(x_dt)
    out_tb = _tile_bytes(out_dt)
    res_tb = _tile_bytes(res_dt) if res_dt is not None else 0
    do_res = res_dt is not None
    xbuf_tb = (
        max(x_tb, res_tb) if write_res else (4096 if do_res else 0)
    )
    base = (
        (wt * (_tile_bytes(w_dt) + 4096) if w_dt is not None else 0)  # raw + f32 bcast
        + (wt * (_tile_bytes(b_dt) + 4096) if b_dt is not None else 0)
        + (wt * xbuf_tb if do_res else 0)
        + (wt * 4096 if not rms else 0)  # cb_xc
        + wt * 4096                      # cb_tmp
        + 2048                           # cb_scaler (bf16)
        + (4096 if not rms else 0)       # cb_mean
        + 4096                           # cb_rstd
    )
    io_one = (
        wt * (x_tb + out_tb + res_tb + (max(x_tb, res_tb) if write_res else 0))
        + (4096 if out_rstd else 0)
        + (4096 if (out_mean and not rms) else 0)
    )
    return base, io_one


def eligible_ln_fwd(
    x,
    weight=None,
    bias=None,
    *,
    out_dtype=None,
    rms: bool = False,
    res_in=None,
    return_residual: bool = True,
    out_rstd: bool = False,
    out_mean: bool = False,
    memory_config=None,
) -> bool:
    """Return True when `ln_fwd_fused` can serve the given operands in one BH/WH pass."""
    if not LN_FWD_FUSED or ttnn is None:
        return False
    allowed_in = (ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b)
    allowed_out = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32)
    allowed_param = (ttnn.bfloat16, ttnn.float32)

    if x.dtype not in allowed_in or not _is_interleaved_tile(x):
        STATS["declined:x"] += 1
        return False
    if memory_config is not None and memory_config.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS["declined:memory_config"] += 1
        return False
    out_dt = x.dtype if out_dtype is None else out_dtype
    if out_dt not in allowed_out:
        STATS["declined:out_dtype"] += 1
        return False

    xs = tuple(int(d) for d in x.shape)
    xp = _pad_shape(x)
    if len(xs) < 2 or xs[-1] != xp[-1] or xp[-1] % _TILE or xp[-2] % _TILE:
        STATS["declined:shape"] += 1
        return False
    rows, wt = _tile_rows_and_wt(x)
    if rows < 1 or wt < 1:
        STATS["declined:empty"] += 1
        return False
    K = xs[-1]

    if res_in is not None:
        if (
            res_in.dtype not in (ttnn.bfloat16, ttnn.float32)
            or not _is_interleaved_tile(res_in)
            or tuple(int(d) for d in res_in.shape) != xs
            or _pad_shape(res_in) != xp
        ):
            STATS["declined:res_in"] += 1
            return False

    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None:
            psh = tuple(int(d) for d in p.shape)
            if (
                p.dtype not in allowed_param
                or not _is_interleaved_tile(p)
                or psh[-1] != K
                or any(d != 1 for d in psh[:-1])
            ):
                STATS[f"declined:{name}"] += 1
                return False

    write_res = (res_in is not None) and bool(return_residual)
    base_l1, io_one = _l1_estimate(
        wt,
        x.dtype,
        out_dt,
        None if res_in is None else res_in.dtype,
        None if weight is None else weight.dtype,
        None if bias is None else bias.dtype,
        rms=rms,
        write_res=write_res,
        out_rstd=out_rstd,
        out_mean=out_mean,
    )
    if base_l1 + io_one > _L1_LIMIT:
        STATS["declined:l1"] += 1
        return False
    return True


def _build_ln_fwd(
    x,
    res_in,
    weight,
    bias,
    out,
    out_res,
    out_rstd_t,
    out_mean_t,
    eps: float,
    rms: bool,
    device,
):
    rows, wt = _tile_rows_and_wt(x)
    K = wt * _TILE
    grid_size = device.compute_with_storage_grid_size()
    _, core_grid, core_list = _row_major_split(grid_size, rows)
    max_work = core_list[0][3] if core_list else 0

    is_rms = int(bool(rms))
    do_res = int(res_in is not None)
    write_res = int(out_res is not None)
    do_gamma = int(weight is not None)
    do_beta = int(bias is not None)
    write_rstd = int(out_rstd_t is not None)
    write_mean = int(out_mean_t is not None)
    x_is_f32 = x.dtype == ttnn.float32 or (res_in is not None and res_in.dtype == ttnn.float32)

    f32, bf16 = ttnn.float32, ttnn.bfloat16
    CB_X, CB_RES, CB_GAMMA_RAW, CB_BETA_RAW, CB_SCALER = 0, 1, 2, 3, 4
    CB_XBUF, CB_MEAN, CB_XC, CB_TMP, CB_RSTD = 5, 6, 7, 8, 9
    CB_GAMMA, CB_BETA = 10, 11
    CB_OUT, CB_OUT_RES, CB_OUT_RSTD, CB_OUT_MEAN = 16, 17, 18, 19

    res_out_dt = out_res.dtype if write_res else f32
    inter_dt = f32 if x_is_f32 else bf16
    # Keep cb_rstd in fp32 ALWAYS: Stage 4a multiplies norm_src * rstd ONCE per row
    # (outside the chunk loop), preserving full fp32 rstd accuracy with zero inner-loop
    # reconfig cost, while Stage 4b (cb_tmp * gamma + beta) shares inter_dt!
    rstd_cb_dt = f32
    gamma_cb_dt = f32 if (x_is_f32 or (do_gamma and weight.dtype == f32)) else bf16
    beta_cb_dt = f32 if (x_is_f32 or (do_beta and bias.dtype == f32)) else bf16
    epi_same_fmt = int(
        (not do_gamma or gamma_cb_dt == inter_dt)
        and (not do_beta or beta_cb_dt == inter_dt)
    )
    base_l1, io_one = _l1_estimate(
        wt,
        x.dtype,
        out.dtype,
        None if res_in is None else res_in.dtype,
        None if weight is None else weight.dtype,
        None if bias is None else bias.dtype,
        rms=rms,
        write_res=bool(write_res),
        out_rstd=bool(write_rstd),
        out_mean=bool(write_mean),
    )

    if max_work <= 1:
        io_mult = 1
    elif max_work >= 4 and (base_l1 + 4 * io_one <= 900_000):
        io_mult = 4
    elif max_work >= 3 and (base_l1 + 3 * io_one <= _L1_LIMIT):
        io_mult = 3
    elif base_l1 + 2 * io_one <= _L1_LIMIT:
        io_mult = 2
    else:
        io_mult = 1

    scaler_tiles = 2 if (do_gamma or do_beta) else 1
    cbs = [
        _cb(CB_X, io_mult * wt, x.dtype, core_grid),
        _cb(CB_SCALER, scaler_tiles, bf16, core_grid),
        _cb(CB_TMP, wt, inter_dt, core_grid),
        _cb(CB_RSTD, 1, rstd_cb_dt, core_grid),
        _cb(CB_OUT, io_mult * wt, out.dtype, core_grid),
    ]
    if not is_rms:
        cbs.append(_cb(CB_MEAN, 1, f32, core_grid))
        cbs.append(_cb(CB_XC, wt, inter_dt, core_grid))
    if do_res:
        cbs.append(_cb(CB_RES, io_mult * wt, res_in.dtype, core_grid))
        cbs.append(_cb(CB_XBUF, wt, res_out_dt, core_grid))
    if write_res:
        cbs.append(_cb(CB_OUT_RES, io_mult * wt, out_res.dtype, core_grid))
    if do_gamma:
        cbs.append(_cb(CB_GAMMA_RAW, wt, weight.dtype, core_grid))
        cbs.append(_cb(CB_GAMMA, wt, gamma_cb_dt, core_grid))
    if do_beta:
        cbs.append(_cb(CB_BETA_RAW, wt, bias.dtype, core_grid))
        cbs.append(_cb(CB_BETA, wt, beta_cb_dt, core_grid))
    if write_rstd:
        cbs.append(_cb(CB_OUT_RSTD, io_mult, f32, core_grid))
    if write_mean:
        cbs.append(_cb(CB_OUT_MEAN, io_mult, f32, core_grid))

    scaler, mean_fix, eps_bits = _ln_scalers(K, eps)
    reader_ct = [wt, do_res, do_gamma, do_beta, scaler]
    for t in (
        x,
        res_in if do_res else x,
        weight if do_gamma else x,
        bias if do_beta else x,
    ):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    writer_ct = [wt, write_res, write_rstd, write_mean]
    for t in (
        out,
        out_res if write_res else out,
        out_rstd_t if write_rstd else out,
        out_mean_t if write_mean else out,
    ):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, first, nrows, cidx in core_list:
        bank_shift = cidx % wt
        rr[cx][cy] = [first, nrows, bank_shift]
        wr[cx][cy] = [first, nrows, bank_shift]
        cr[cx][cy] = [nrows]

    fidelity = ttnn.MathFidelity.HiFi4 if x_is_f32 else ttnn.MathFidelity.HiFi3
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    cfg.unpack_to_dest_mode = [ttnn.UnpackToDestMode.Default] * _NUM_CBS

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_ln_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_ln_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_ln_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[
            wt,
            is_rms,
            do_res,
            write_res,
            do_gamma,
            do_beta,
            write_rstd,
            write_mean,
            mean_fix,
            eps_bits,
            epi_same_fmt,
        ],
        runtime_args=cr,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd)
    return {"kernels": [reader, writer, compute], "cbs": cbs, "pd": pd}


def _fallback_ln_fwd(
    x,
    weight,
    bias,
    eps: float,
    out_dtype,
    rms: bool,
    res_in,
    return_residual: bool,
    out_rstd: bool,
    out_mean: bool,
    memory_config=None,
):
    """Exact stock-ttnn fallback when an input is ineligible or fusion is disabled."""
    if res_in is not None:
        z_in = ttnn.add(x, res_in)
        z_owned = True
    else:
        z_in = x
        z_owned = False

    if rms:
        y = ttnn.rms_norm(z_in, weight=weight, epsilon=eps,
                          **({"memory_config": memory_config} if memory_config is not None else {}))
        if bias is not None:
            yb = ttnn.add(y, bias)
            ttnn.deallocate(y)
            y = yb
    else:
        y = ttnn.layer_norm(z_in, weight=weight, bias=bias, epsilon=eps,
                            **({"memory_config": memory_config} if memory_config is not None else {}))

    if out_dtype is not None and y.dtype != out_dtype:
        yc = ttnn.typecast(y, out_dtype)
        ttnn.deallocate(y)
        y = yc

    rstd_t = None
    mean_t = None
    if out_rstd or (out_mean and not rms):
        z_f32 = z_in if z_in.dtype == ttnn.float32 else ttnn.typecast(z_in, ttnn.float32)
        if not rms:
            mean_t = ttnn.mean(z_f32, dim=-1, keepdim=True)
            xc = ttnn.subtract(z_f32, mean_t)
            sq = ttnn.multiply(xc, xc)
            ttnn.deallocate(xc)
        else:
            sq = ttnn.multiply(z_f32, z_f32)
        if z_f32 is not z_in:
            ttnn.deallocate(z_f32)
        var = ttnn.mean(sq, dim=-1, keepdim=True)
        ttnn.deallocate(sq)
        if out_rstd:
            ve = ttnn.add(var, eps)
            rstd_t = ttnn.rsqrt(ve)
            ttnn.deallocate(ve)
        ttnn.deallocate(var)
        if not out_mean and mean_t is not None:
            ttnn.deallocate(mean_t)
            mean_t = None

    write_res = (res_in is not None) and bool(return_residual)
    if z_owned and not write_res:
        ttnn.deallocate(z_in)

    if not write_res and not out_rstd and not out_mean:
        return y
    res_tuple = [y]
    if write_res:
        res_tuple.append(z_in)
    if out_rstd:
        res_tuple.append(rstd_t)
    if out_mean:
        res_tuple.append(None if rms else mean_t)
    return tuple(res_tuple)


def ln_fwd_fused(
    x,
    weight=None,
    bias=None,
    eps: float = 1e-5,
    out_dtype=None,
    rms: bool = False,
    *,
    res_in=None,
    return_residual: bool = True,
    out_rstd: bool = False,
    out_mean: bool = False,
    memory_config=None,
):
    """Single-pass Blackhole C++ `LayerNorm` / `RMSNorm` forward kernel.

    Args:
        x: Interleaved tiled input tensor `[..., C]` (`bf16`, `bfp8`, or `fp32`),
            with `C % 32 == 0` (ragged sequence/batch rows are supported).
        weight: Optional affine scale `[1, ..., 1, C]` or `[C]` (`bf16` or `fp32`).
        bias: Optional affine bias `[1, ..., 1, C]` or `[C]` (`bf16` or `fp32`).
        eps: Numerical stability epsilon (default `1e-5`).
        out_dtype: Output dtype (`None` -> `x.dtype`, or `ttnn.bfloat16`,
            `ttnn.bfloat8_b`, `ttnn.float32`).
        rms: If `True`, compute RMSNorm (`x * rsqrt(mean(x^2) + eps) * weight (+ bias)`);
            otherwise exact two-pass LayerNorm.
        res_in: Optional residual tensor of same shape as `x`; fuses `z_out = x + res_in`
            before normalization.
        return_residual: When `res_in is not None`, also write and return `z_out`.
        out_rstd: Also write and return per-row fp32 `rstd` (`[*x.shape[:-1], 1]`, tiled).
        out_mean: Also write and return per-row fp32 `mean` (`[*x.shape[:-1], 1]`, tiled;
            returns `None` when `rms=True`).

    Returns:
        `y` when `res_in is None` (or `not return_residual`) and neither `out_rstd` nor
        `out_mean` is requested; otherwise a tuple `(y, [z_out], [rstd], [mean])`
        containing only the requested extra outputs in that order.
    """
    if not eligible_ln_fwd(
        x,
        weight,
        bias,
        out_dtype=out_dtype,
        rms=rms,
        res_in=res_in,
        return_residual=return_residual,
        out_rstd=out_rstd,
        out_mean=out_mean,
        memory_config=memory_config,
    ):
        return _fallback_ln_fwd(
            x, weight, bias, eps, out_dtype, rms, res_in, return_residual, out_rstd, out_mean,
            memory_config=memory_config,
        )

    device = x.device()
    gs = device.compute_with_storage_grid_size()
    mc = ttnn.DRAM_MEMORY_CONFIG if memory_config is None else memory_config
    dram_mc = ttnn.DRAM_MEMORY_CONFIG
    out_dt = x.dtype if out_dtype is None else out_dtype
    write_res = (res_in is not None) and bool(return_residual)
    write_rstd = bool(out_rstd)
    write_mean = bool(out_mean) and not bool(rms)

    out = ttnn.allocate_tensor_on_device(x.shape, out_dt, ttnn.TILE_LAYOUT, device, mc)
    res_out_dt = (
        ttnn.float32
        if (x.dtype == ttnn.float32 or (res_in is not None and res_in.dtype == ttnn.float32))
        else ttnn.bfloat16
    )
    out_res = (
        ttnn.allocate_tensor_on_device(x.shape, res_out_dt, ttnn.TILE_LAYOUT, device, dram_mc)
        if write_res else None
    )
    stat_shape = ttnn.Shape([*tuple(int(d) for d in x.shape)[:-1], 1])
    out_rstd_t = (
        ttnn.allocate_tensor_on_device(stat_shape, ttnn.float32, ttnn.TILE_LAYOUT, device, dram_mc)
        if write_rstd else None
    )
    out_mean_t = (
        ttnn.allocate_tensor_on_device(stat_shape, ttnn.float32, ttnn.TILE_LAYOUT, device, dram_mc)
        if write_mean else None
    )

    key = (
        _dev_key(device),
        _pad_shape(x),
        x.dtype,
        out_dt,
        bool(rms),
        None if res_in is None else res_in.dtype,
        write_res,
        None if weight is None else weight.dtype,
        None if bias is None else bias.dtype,
        write_rstd,
        write_mean,
        float(eps),
        x.memory_config().buffer_type,
        mc.buffer_type,
        None if res_in is None else res_in.memory_config().buffer_type,
        None if weight is None else weight.memory_config().buffer_type,
        None if bias is None else bias.memory_config().buffer_type,
        gs.x,
        gs.y,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_ln_fwd(
            x,
            res_in,
            weight,
            bias,
            out,
            out_res,
            out_rstd_t,
            out_mean_t,
            eps,
            rms,
            device,
        )

    common_r = [
        x.buffer_address(),
        0 if res_in is None else res_in.buffer_address(),
        0 if weight is None else weight.buffer_address(),
        0 if bias is None else bias.buffer_address(),
    ]
    common_w = [
        out.buffer_address(),
        0 if out_res is None else out_res.buffer_address(),
        0 if out_rstd_t is None else out_rstd_t.buffer_address(),
        0 if out_mean_t is None else out_mean_t.buffer_address(),
    ]
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        rd, wr, cp = entry["kernels"]
        rd.common_runtime_args = common_r
        wr.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"],
        )

    io = [x]
    if res_in is not None:
        io.append(res_in)
    if weight is not None:
        io.append(weight)
    if bias is not None:
        io.append(bias)
    io.append(out)
    if out_res is not None:
        io.append(out_res)
    if out_rstd_t is not None:
        io.append(out_rstd_t)
    if out_mean_t is not None:
        io.append(out_mean_t)

    ttnn.generic_op(io, pd)
    STATS["rms_fwd_served" if rms else "ln_fwd_served"] += 1

    if not write_res and not out_rstd and not out_mean:
        return out
    res_tuple = [out]
    if write_res:
        res_tuple.append(out_res)
    if out_rstd:
        res_tuple.append(out_rstd_t)
    if out_mean:
        res_tuple.append(None if rms else out_mean_t)
    return tuple(res_tuple)
