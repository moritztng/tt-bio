"""The layer-norm / RMSNorm backward as one kernel: read x, g and gamma once, write dx once.

`autograd._layer_norm_bw` composes it from ~20 ttnn calls, about fourteen of them full passes over
the activation (two-pass statistics, then the three-term dx), because `moreh_layer_norm_backward`
is wrong on Blackhole. A BindCraft 2 round runs 384 pair-sized ones at 288 tokens. This computes
the same expression, with the same two-pass statistics, one tile-row (32 rows x K) at a time in
L1: float32 intermediates, float32 DEST, systolic matmul row reductions, pure-FPU CH4 streaming
dx epilogue, and bank-staggered GDDR6 streaming.

`layer_norm_bw` is x-only (BindCraft 2 differentiates the sequence, never the weights).
`layer_norm_bw_weights` is the training form: the same kernel also returns gamma's and beta's
gradients in `[1, K]` float32 via exact 24-bit fp32 `CH4` FPU `acc_to_dest` per-core accumulation
and in-kernel cross-core L1 semaphore reduction (zero intermediate `[n_cores, 1, K]` DRAM buffers
and zero `lead_sum` dispatches).
"""
from __future__ import annotations

import collections
import math
import pathlib
import struct

import ttnn

from tt_bio import core_split
from tt_bio.envflags import env_flag

KERNEL_DIR = pathlib.Path(__file__).parent / "kernels" / "rfd4_lnbw"

#: The lever. Off unless armed; `bindcraft2.fast_round()` arms it for the round it was graded on.
FUSED = env_flag("TT_BIO_LNBW_FUSED", False)
#: The training lever (weights' gradients from the kernel). Off unless armed; graded in perf/r4t_perf.
WEIGHTS = env_flag("TT_BIO_LNBW_WEIGHTS", False)
#: RMSNorm backward fusion (CENTER=0, no beta): serves both weight-free and gamma-weighted RMSNorms.
RMS = env_flag("TT_BIO_RMSBW_FUSED", True)
#: Allow float32 RMSNorm backward (e.g. RFD4 QK-norm) in `lnbw` (HiFi4 FPU + fp32 DEST).
RMS_FP32 = env_flag("TT_BIO_RMSBW_FP32", True)

#: Served and declined calls by reason, cumulative; sample at a round boundary.
REACH: collections.Counter = collections.Counter()

_CACHE: dict = {}
_ADDR_WRITE_MODE: str | None = None
_TILE = 32
_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}
CB_X, CB_G, CB_GAMMA_RAW, CB_SCALER, CB_ZERO = 0, 1, 2, 3, 4
CB_MEAN, CB_XC, CB_TMP, CB_RSTD, CB_NORM, CB_DN, CB_A, CB_B, CB_GAMMA, CB_OUT = (
    5, 6, 7, 8, 9, 10, 11, 12, 13, 16,
)
CB_ACC_GN, CB_ACC_B, CB_WO_GN = 17, 18, 20
CB_RED_GN, CB_RED_B, CB_RED_OUT = 21, 22, 23
_SEM_ID = 0
#: L1 a core may spend on the weights form's circular buffers (BH has ~1.5 MB per core).
_L1_W = 1_200_000


def _dev_key(device):
    """Hashable device key safe for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _decline(reason: str) -> bool:
    REACH["declined: " + reason] += 1
    return False


def _red_params(num_cores: int, wt: int) -> tuple[int, int, int, int]:
    """Return `(in_kernel_red, n_red_cores, n_red_tiles, rounds)`."""
    if num_cores <= 1:
        return 0, 1, 1, 1
    n_red_cores = min(num_cores, wt)
    n_red_tiles = (num_cores + _TILE - 1) // _TILE
    rounds = (wt + n_red_cores - 1) // n_red_cores
    return 1, n_red_cores, n_red_tiles, rounds


def _split_row_major(grid_size, units: int):
    """Row-major core split spreading small row counts across all BH columns."""
    gx, gy = int(grid_size.x), int(grid_size.y)
    total_cores = gx * gy
    num_cores, n1, w1, w2 = core_split.units_per_core(units, total_cores)
    if num_cores == total_cores:
        full_rng = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))
        grid = ttnn.CoreRangeSet([full_rng])
    else:
        full_rows, rem = divmod(num_cores, gx)
        rngs = []
        if full_rows:
            rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
        if rem:
            rngs.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem - 1, full_rows)))
        grid = ttnn.CoreRangeSet(rngs)
    coords = []
    for idx in range(num_cores):
        cy, cx = divmod(idx, gx)
        per = w1 if idx < n1 else w2
        coords.append((cx, cy, per))
    return num_cores, grid, coords, w1


def eligible(x, g, gamma, *, weights: bool = False, center: bool = True, do_beta: bool | None = None) -> bool:
    """With ``weights``, the training form: armed by WEIGHTS instead of FUSED, and the per-core
    buffers (two 2*Wt float32 accumulators + small cross-core reduction tiles on top of the x-only
    set) must fit in L1. With ``center=False`` (RMSNorm), armed by RMS, skipping mean/beta CBs so
    widths up to K=768 fit in L1."""
    if center:
        if not (WEIGHTS if weights else FUSED):
            return False
    else:
        if not RMS:
            return False
    if do_beta is None:
        do_beta = center
    if center:
        if x.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16:
            return _decline("dtype")
    else:
        if x.dtype not in _BYTES or g.dtype not in _BYTES:
            return _decline("dtype")
        if (x.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16) and not RMS_FP32:
            return _decline("dtype")
    if x.layout != ttnn.TILE_LAYOUT or g.layout != ttnn.TILE_LAYOUT:
        return _decline("layout")
    xs, gs = [int(d) for d in x.shape], [int(d) for d in g.shape]
    if xs != gs:
        return _decline("shape")
    K = xs[-1]
    if K % _TILE or len(xs) < 2 or xs[-2] % _TILE:
        return _decline("width")
    if any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (x, g)):
        return _decline("sharded")
    if gamma is not None:
        gsh = [int(d) for d in gamma.shape]
        gdt_ok = (gamma.dtype == ttnn.bfloat16) if center else (gamma.dtype in _BYTES)
        if not gdt_ok or gamma.layout != ttnn.TILE_LAYOUT or gsh[-1] != K or any(d != 1 for d in gsh[:-1]):
            return _decline("gamma")
    if weights or not center:
        wt = xs[-1] // _TILE
        if center:
            row_cbs = 3  # CB_XC, CB_TMP, CB_NORM
        else:
            row_cbs = 1 + (1 if weights else 0) + (1 if gamma is not None else 0)  # CB_TMP [+ CB_NORM] [+ CB_DN]
        scalar_tiles = 7 if center else 3  # zero, mean, rstd, a(2), b(2) vs rstd, b(2)
        out_dt = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
        io_bytes = wt * (_BYTES[x.dtype] + _BYTES[g.dtype] + _BYTES[out_dt])
        gm_bytes = (2 * wt * _BYTES[gamma.dtype]) if gamma is not None else 0
        base = gm_bytes + scalar_tiles * 4096 + 4096 + row_cbs * wt * 4096
        if weights:
            w_cbs = 5 if do_beta else 3  # acc_gn(2), wo(1) [+ acc_b(2)]
            dev = x.device() if hasattr(x, "device") else None
            if dev is not None:
                n_cores = _cores(x, dev)
                in_red, _, n_red_tiles, rounds = _red_params(n_cores, wt)
                red_tiles = (rounds * n_red_tiles * (2 if do_beta else 1) + 1) if in_red else 0
            else:
                red_tiles = 4 * (2 if do_beta else 1) + 1
            base += (w_cbs * wt + red_tiles) * 4096
        if base + io_bytes > _L1_W:
            return _decline("l1")
    return True


def _cb(idx, depth, dtype, grid):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=_BYTES[dtype])
    return ttnn.CBDescriptor(total_size=depth * _BYTES[dtype], core_ranges=grid, format_descriptors=[fmt])


def _build(x, g, gamma, out, eps, device, w_outs=None, *, center: bool = True, do_beta: bool = True):
    K = int(x.shape[-1])
    Wt = K // _TILE
    rows = math.prod(int(d) for d in x.padded_shape) // (K * _TILE)
    grid_size = device.compute_with_storage_grid_size()
    num_cores, grid, coords, work1 = _split_row_major(grid_size, rows)
    do_gamma = int(gamma is not None)
    do_center = int(bool(center))
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    do_w = int(w_outs is not None)
    do_b = int(bool(do_beta)) if do_w else 0
    in_red, n_red_cores, n_red_tiles, rounds = _red_params(num_cores, Wt) if do_w else (0, 1, 1, 1)

    row_ids = [CB_TMP]
    if do_center:
        row_ids.extend([CB_XC, CB_NORM])
    else:
        if do_w:
            row_ids.append(CB_NORM)
        if do_gamma:
            row_ids.append(CB_DN)

    scalar_tiles = 8 if do_center else 5  # zero(1), rstd(2), b(2) [+ mean(1), a(2)]
    base_bytes = (
        (2 * Wt * _BYTES[gamma.dtype] if do_gamma else 0)
        + scalar_tiles * 4096
        + 4096  # 2-tile bf16 cb_scaler
        + len(row_ids) * Wt * 4096
    )
    if do_w:
        base_bytes += (5 if do_b else 3) * Wt * 4096
        if in_red:
            base_bytes += (rounds * n_red_tiles * (2 if do_b else 1) + 1) * 4096
    io_one = Wt * (_BYTES[x.dtype] + _BYTES[g.dtype] + _BYTES[out.dtype])
    if work1 <= 1 or base_bytes + 2 * io_one > _L1_W:
        io_mult = 1
    elif work1 >= 3 and base_bytes + 3 * io_one <= _L1_W:
        io_mult = 3
    else:
        io_mult = 2

    cbs = [
        _cb(CB_X, io_mult * Wt, x.dtype, grid),
        _cb(CB_G, io_mult * Wt, g.dtype, grid),
        _cb(CB_SCALER, 2, bf16, grid),
        _cb(CB_ZERO, 1, f32, grid),
        _cb(CB_RSTD, 2, f32, grid),
        _cb(CB_B, 2, f32, grid),
        _cb(CB_OUT, io_mult * Wt, out.dtype, grid),
    ]
    if do_center:
        cbs.append(_cb(CB_MEAN, 1, f32, grid))
        cbs.append(_cb(CB_A, 2, f32, grid))
    if do_gamma:
        cbs.append(_cb(CB_GAMMA_RAW, Wt, gamma.dtype, grid))
        cbs.append(_cb(CB_GAMMA, Wt, gamma.dtype, grid))
    cbs += [_cb(i, Wt, f32, grid) for i in row_ids]
    if do_w:
        cbs += [_cb(CB_ACC_GN, 2 * Wt, f32, grid), _cb(CB_WO_GN, Wt, f32, grid)]
        if do_b:
            cbs.append(_cb(CB_ACC_B, 2 * Wt, f32, grid))
        if in_red:
            cbs.append(_cb(CB_RED_GN, rounds * n_red_tiles, f32, grid))
            if do_b:
                cbs.append(_cb(CB_RED_B, rounds * n_red_tiles, f32, grid))
            cbs.append(_cb(CB_RED_OUT, 1, f32, grid))

    p2 = 1 << (K.bit_length() - 1)  # largest power of two <= K: 1/p2 is exact in bf16
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    mean_fix = 0 if p2 == K else struct.unpack("<I", struct.pack("<f", p2 / K))[0]
    p2_bits = struct.unpack("<I", struct.pack("<f", float(p2)))[0]
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    reader_ct = [Wt, do_gamma, scaler]
    for t in (x, g, gamma if gamma is not None else x):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [Wt, do_w, do_b, in_red, num_cores, n_red_cores, n_red_tiles, rounds, _SEM_ID]
    writer_ct += list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer_ct += list(ttnn.TensorAccessorArgs(w_outs[0] if do_w else out).get_compile_time_args())

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    red_packed_xy = []
    first = 0
    for core, (cx, cy, per) in enumerate(coords):
        if in_red and core < n_red_cores:
            pc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
            red_packed_xy.append((int(pc.x) << 16) | int(pc.y))
        rr[cx][cy] = [first, per, core % Wt]
        wr[cx][cy] = [first, per, core] if do_w else [first, per]
        cr[cx][cy] = [per, core] if (do_w and in_red) else [per]
        first += per
    assert first == rows, (first, rows)

    any_fp32_in = (x.dtype == f32) or (g.dtype == f32) or (gamma is not None and gamma.dtype == f32)
    fid = ttnn.MathFidelity.HiFi4 if any_fp32_in else ttnn.MathFidelity.HiFi3
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fid, fp32_dest_acc_en=True)
    if do_w:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_ACC_GN] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if in_red:
            modes[CB_RED_GN] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if do_b:
                modes[CB_RED_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    sems = [ttnn.SemaphoreDescriptor(id=_SEM_ID, core_ranges=grid, initial_value=0)] if (do_w and in_red) else []

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0] + red_packed_xy,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=grid,
        compile_time_args=[Wt, do_gamma, do_w, mean_fix, do_center, do_b, p2_bits, eps_bits, in_red, n_red_cores, n_red_tiles, rounds],
        runtime_args=cr,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        try:
            pd.kernels[0].common_runtime_args = [0, 0, 0]
            _ADDR_WRITE_MODE = "in_place"
        except Exception:
            _ADDR_WRITE_MODE = "rebuild"
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "pd": pd, "red_xy": red_packed_xy, "cores": num_cores}


def _dispatch(entry, common_r, common_w):
    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
        return pd
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = common_r
    writer.common_runtime_args = common_w
    pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    return pd


def layer_norm_bw(x, g, gamma, eps, *, center: bool = True):
    """dx of `layer_norm(x) * gamma (+ beta)` (or RMSNorm when ``center=False``) for cotangent g,
    in the dtype `autograd._layer_norm_bw` returns (float32 if g is, else bfloat16). Nothing is deallocated."""
    device = x.device()
    gs = device.compute_with_storage_grid_size()
    out_dtype = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(x.shape, out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    key = (
        "x",
        bool(center),
        _dev_key(device),
        (int(gs.x), int(gs.y)),
        tuple(int(d) for d in x.padded_shape),
        x.dtype,
        g.dtype,
        None if gamma is None else gamma.dtype,
        float(eps),
        x.memory_config().buffer_type,
        g.memory_config().buffer_type,
        None if gamma is None else gamma.memory_config().buffer_type,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, g, gamma, out, eps, device, center=center, do_beta=False)
    pd = _dispatch(
        entry,
        [x.buffer_address(), g.buffer_address(), gamma.buffer_address() if gamma is not None else 0],
        [out.buffer_address(), 0, 0],
    )
    REACH["served" if center else "served: rms"] += 1
    ins = [x, g] + ([gamma] if gamma is not None else [])
    return ttnn.generic_op(ins + [out], pd)


def _cores(x, device):
    rows = math.prod(int(d) for d in x.padded_shape) // (int(x.shape[-1]) * _TILE)
    gs = device.compute_with_storage_grid_size()
    return min(rows, int(gs.x) * int(gs.y))


def layer_norm_bw_weights(x, g, gamma, eps, config, *, center: bool = True, do_beta: bool | None = None):
    """``(dx, dgamma, dbeta)`` of ``layer_norm(x) * gamma + beta`` (or RMSNorm when ``center=False``,
    ``dbeta=None`` when ``do_beta=False``) for cotangent g. dx in the dtype `layer_norm_bw` returns;
    dgamma and dbeta float32 of shape `[1, K]` reduced in-kernel across all active cores."""
    device = x.device()
    gs = device.compute_with_storage_grid_size()
    K = int(x.shape[-1])
    if do_beta is None:
        do_beta = center
    out_dtype = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(x.shape, out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    dg = ttnn.allocate_tensor_on_device(ttnn.Shape([1, K]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    db = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, K]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        if do_beta
        else None
    )
    w_outs = [dg, db] if do_beta else [dg]
    key = (
        "w",
        bool(center),
        bool(do_beta),
        _dev_key(device),
        (int(gs.x), int(gs.y)),
        tuple(int(d) for d in x.padded_shape),
        x.dtype,
        g.dtype,
        None if gamma is None else gamma.dtype,
        float(eps),
        x.memory_config().buffer_type,
        g.memory_config().buffer_type,
        None if gamma is None else gamma.memory_config().buffer_type,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, g, gamma, out, eps, device, w_outs, center=center, do_beta=do_beta)
    pd = _dispatch(
        entry,
        [x.buffer_address(), g.buffer_address(), gamma.buffer_address() if gamma is not None else 0],
        [out.buffer_address(), dg.buffer_address(), db.buffer_address() if do_beta else 0] + entry["red_xy"],
    )
    REACH["served: weights" if center else "served: rms_weights"] += 1
    ins = [x, g] + ([gamma] if gamma is not None else [])
    ttnn.generic_op(ins + [out] + w_outs, pd)
    return out, dg, db
