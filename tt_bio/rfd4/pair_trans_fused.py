# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fused Blackhole C++ kernels for RFD4 `PairTransition` forward and backward.

Provides drop-in single-pass Tensix kernels for the dominant non-matmul ops in
`PairTransition` (`[B, N, N, C] <-> [B, N, N, H]`, e.g. `[4, 256, 256, 128 <-> 512]`
and `[4, 256, 256, 384 <-> 768]`):

1. `relu_bw_fused(dout, h, *, return_bias_grad=False, in_place=False)`:
   Single-pass `dh = (h > 0) ? dout : 0` (bit-exact vs float64/bf16 PyTorch), supporting
   `bf16`/`fp32` `dout` and `bf16`/`bfp8`/`fp32` `h`. With `return_bias_grad=True`, also
   accumulates `db = sum_leading(dh)` in exact fp32 L1 in the same pass, eliminating both
   the intermediate `gtz` mask DRAM round-trip and the separate `ag._sum_leading` DRAM read.

2. `pair_ln_res_fwd(z, residual, weight, bias, eps=1e-5, *, return_residual=True)`:
   Single-pass two-pass-fp32 `LayerNorm` with optional fused `z_new = z + residual`. When
   `residual` is provided and `return_residual=True`, writes `(z_new, ln(z_new))` in one
   kernel pass, avoiding a full `[B, N, N, C]` DRAM round-trip.

3. `pair_ln_res_bw(z, g_zn, g_res, gamma, eps=1e-5, *, do_weights=True, do_beta=True)`:
   Single-pass `LayerNorm` backward with optional fused residual gradient add
   `dz = ln_bw(z, g_zn, gamma) + g_res` and exact fp32 `(dgamma, dbeta)` partials.

4. `pair_transition_fused(...)`:
   Drop-in taped and untaped `PairTransition` wiring the fused kernels with
   `ttnn.experimental.minimal_matmul` (and optional fused residual add).
"""
from __future__ import annotations

import collections
import math
import struct
from pathlib import Path

try:
    import ttnn
    from .. import core_split
except ImportError:  # pragma: no cover - CPU-only environments without ttnn
    ttnn = None
    core_split = None

from ..envflags import env_flag

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_pair_trans"

_TILE = 32
_NUM_CBS = 64
_L1_LIMIT = 1_200_000


def _dev_key(device):
    """Hashable key for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)

#: Master switches for each fused kernel family (default ON for eligible shapes).
RELU_BW_FUSED = env_flag("TT_BIO_PAIR_TRANS_RELU_BW_FUSED", True)
COL_SUM_FUSED = env_flag("TT_BIO_PAIR_TRANS_COL_SUM_FUSED", True)
LN_RES_FUSED = env_flag("TT_BIO_PAIR_TRANS_LN_RES_FUSED", True)
PAIR_TRANSITION_FUSED = env_flag("TT_BIO_PAIR_TRANSITION_FUSED", True)

#: Minimum flattened row count for `minimal_matmul` in `pair_transition_fused`.
MIN_ROWS = 128 * 128

#: (kt, nt) -> (M_block, K_block, N_block, subblock_h, subblock_w) for pair transitions.
#: Blackhole 12x10 swept winners for [262144, 384 <-> 768] and [262144, 128 <-> 512].
_BLOCK_BF16 = {
    (4, 16): (4, 4, 4, 1, 4),
    (16, 4): (8, 8, 1, 4, 1),
    (12, 24): (8, 4, 4, 1, 4),
    (24, 12): (16, 4, 3, 4, 1),
}
_BLOCK_B8 = {
    (4, 16): (4, 4, 4, 1, 4),
    (16, 4): (8, 8, 1, 4, 1),
    (12, 24): (8, 4, 3, 4, 1),
    (24, 12): (16, 6, 3, 4, 1),
}
_BLOCK_SWEEP = {
    (12, 24, False, True, True): (8, 4, 3, 4, 1, 11, 10),
    (12, 24, False, False, True): (16, 4, 4, 2, 2, 12, 10),
    (12, 24, False, False, False): (8, 4, 3, 4, 1, 11, 10),
    (24, 12, True, False, True): (16, 6, 3, 4, 1, 11, 10),
    (24, 12, False, False, True): (16, 8, 4, 1, 4, 12, 10),
    (24, 12, False, False, False): (16, 4, 3, 4, 1, 12, 10),
}

_SEM_ID = 0

STATS: collections.Counter = collections.Counter()

_CACHE_RELU_BW: dict = {}
_CACHE_RELU_BW_BIAS: dict = {}
_CACHE_COL_SUM: dict = {}
_CACHE_LN_FWD: dict = {}
_CACHE_LN_BW: dict = {}


def _red_params(num_cores: int, wt: int) -> tuple[int, int, int, int]:
    """Return `(in_kernel_red, n_red_cores, n_red_tiles, rounds)` for L1 semaphore reduction."""
    if num_cores <= 1:
        return 0, 1, 1, 1
    n_red_cores = min(num_cores, wt)
    n_red_tiles = (num_cores + _TILE - 1) // _TILE
    rounds = (wt + n_red_cores - 1) // n_red_cores
    return 1, n_red_cores, n_red_tiles, rounds


def _pick_relu_bias_blk(wt: int, d_tb: int, h_tb: int, out_tb: int, red_tiles: int) -> int:
    """Choose streaming chunk size (prefer 8 tiles so all 8 BH GDDR6 banks stagger evenly)."""
    base = (4 * wt + red_tiles) * 4096 + 4096
    io_per_tile = 2 * (d_tb + h_tb + out_tb)
    for b in (8, 4, 2, 1):
        if b <= wt and wt % b == 0 and base + b * io_per_tile <= _L1_LIMIT:
            return b
    return 1


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.bfloat16:
        return 2048
    if dtype == ttnn.float32:
        return 4096
    if dtype == ttnn.bfloat8_b:
        return 1088
    raise ValueError(f"unsupported dtype for pair_trans_fused: {dtype}")


def _cb(idx: int, depth: int, dtype, grid):
    tb = _tile_bytes(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=depth * tb, core_ranges=grid, format_descriptors=[fmt])


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _ln_scalers(K: int, eps: float) -> tuple[int, int, int, int]:
    """Return `(scaler_packed_bf16, mean_fix_f32_bits, p2_f32_bits, eps_f32_bits)`."""
    p2 = 1 << (K.bit_length() - 1)
    inv_bf16 = _f32_bits(1.0 / p2) >> 16
    scaler = (inv_bf16 << 16) | inv_bf16
    mean_fix = 0 if p2 == K else _f32_bits(p2 / K)
    p2_bits = _f32_bits(float(p2))
    eps_bits = _f32_bits(eps)
    return scaler, mean_fix, p2_bits, eps_bits


def _is_interleaved_tile(t) -> bool:
    return (
        t.layout == ttnn.TILE_LAYOUT
        and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _pad_shape(t) -> tuple[int, ...]:
    ps = getattr(t, "padded_shape", None)
    return tuple(int(d) for d in (ps if ps is not None else t.shape))


def _total_tiles(t) -> int:
    ps = _pad_shape(t)
    return math.prod(ps) // (_TILE * _TILE)


def _tile_rows_and_wt(t) -> tuple[int, int]:
    ps = _pad_shape(t)
    wt = ps[-1] // _TILE
    rows = math.prod(ps[:-1]) // _TILE
    return rows, wt


# ---------------------------------------------------------------------------
# 1. Single-pass fused ReLU backward (+ optional bias gradient)
# ---------------------------------------------------------------------------

def eligible_relu_bw(dout, h, *, return_bias_grad: bool = False) -> bool:
    """True when `relu_bw_fused` can serve `(dout, h)` on Blackhole/Wormhole."""
    if not RELU_BW_FUSED or ttnn is None:
        return False
    if dout.dtype not in (ttnn.bfloat16, ttnn.float32):
        STATS["relu_bw_declined:dtype"] += 1
        return False
    if h.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.float32):
        STATS["relu_bw_declined:h_dtype"] += 1
        return False
    if not (_is_interleaved_tile(dout) and _is_interleaved_tile(h)):
        STATS["relu_bw_declined:layout"] += 1
        return False
    sd = tuple(int(d) for d in dout.shape)
    sh = tuple(int(d) for d in h.shape)
    if sd != sh or len(sd) < 2:
        STATS["relu_bw_declined:shape"] += 1
        return False
    pd = _pad_shape(dout)
    if pd[-1] % _TILE or pd[-2] % _TILE:
        STATS["relu_bw_declined:align"] += 1
        return False
    if return_bias_grad:
        # Bias grad requires non-ragged rows/cols so padding zeros do not need masking,
        # and Wt fp32 accumulator CBs + cross-core reduction tiles must fit cleanly inside L1.
        if sd[-1] != pd[-1] or sd[-2] != pd[-2]:
            STATS["relu_bw_declined:ragged_bias"] += 1
            return False
        wt = pd[-1] // _TILE
        dev = dout.device() if hasattr(dout, "device") else None
        if dev is not None:
            rows = math.prod(pd[:-1]) // _TILE
            n_cores = core_split.split_work_to_cores(dev.compute_with_storage_grid_size(), rows, 0)[0]
            in_red, _, n_red_tiles, rounds = _red_params(n_cores, wt)
            red_tiles = (rounds * n_red_tiles + 1) if in_red else 0
        else:
            red_tiles = 5
        mask_bytes = _tile_bytes(ttnn.bfloat16) if dout.dtype == ttnn.bfloat16 else 0
        dh_min_bytes = (wt * _tile_bytes(ttnn.bfloat16)) if dout.dtype == ttnn.bfloat16 else 0
        blk = _pick_relu_bias_blk(
            wt, _tile_bytes(dout.dtype), _tile_bytes(h.dtype), _tile_bytes(dout.dtype) + mask_bytes, red_tiles,
        )
        l1 = (
            (4 * wt + red_tiles) * 4096
            + 2 * blk * (_tile_bytes(dout.dtype) + _tile_bytes(h.dtype) + _tile_bytes(dout.dtype))
            + blk * mask_bytes
            + dh_min_bytes
            + 4096
        )
        if wt < 1 or l1 > _L1_LIMIT:
            STATS["relu_bw_declined:l1"] += 1
            return False
    return True


def _build_relu_bw(dout, h, out, device):
    total_tiles = _total_tiles(dout)
    grid_size = device.compute_with_storage_grid_size()
    _, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, total_tiles, 0)

    fp32_acc = (dout.dtype == ttnn.float32) or (h.dtype == ttnn.float32)
    ch = 2 if fp32_acc else 4
    io_gran = ch
    mixed_dt = int(dout.dtype != h.dtype)

    CB_D, CB_H, CB_OUT = 0, 1, 16
    cbs = [
        _cb(CB_D, 2 * io_gran, dout.dtype, core_grid),
        _cb(CB_H, 2 * io_gran, h.dtype, core_grid),
        _cb(CB_OUT, 2 * io_gran, out.dtype, core_grid),
    ]

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    tile_off = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    rr[cx][cy] = [tile_off, per_core]
                    wr[cx][cy] = [tile_off, per_core]
                    cr[cx][cy] = [per_core]
                    tile_off += per_core
    assert tile_off == total_tiles, (tile_off, total_tiles)

    reader_ct = [io_gran]
    for t in (dout, h):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [io_gran] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=fp32_acc,
    )
    if fp32_acc:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if dout.dtype == ttnn.float32:
            modes[CB_D] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if h.dtype == ttnn.float32:
            modes[CB_H] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_relu_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_relu_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_relu_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[io_gran, ch, mixed_dt],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def _build_relu_bw_bias(dout, h, out, db, device):
    rows, wt = _tile_rows_and_wt(dout)
    grid_size = device.compute_with_storage_grid_size()
    num_cores, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, rows, 0)
    in_red, n_red_cores, n_red_tiles, rounds = _red_params(num_cores, wt)
    red_tiles = (rounds * n_red_tiles + 1) if in_red else 0
    fpu_fast = int(dout.dtype == ttnn.bfloat16)
    mask_bytes = _tile_bytes(ttnn.bfloat16) if fpu_fast else 0
    blk = _pick_relu_bias_blk(
        wt,
        _tile_bytes(dout.dtype),
        _tile_bytes(h.dtype),
        _tile_bytes(out.dtype) + mask_bytes,
        red_tiles,
    )
    base_l1 = (
        (4 * wt + red_tiles) * 4096
        + 4096
        + 2 * blk * (_tile_bytes(dout.dtype) + _tile_bytes(h.dtype) + _tile_bytes(out.dtype))
        + blk * mask_bytes
    )
    rblk = 1
    if fpu_fast:
        for cand in (4, 2, 1):
            if base_l1 + cand * wt * _tile_bytes(ttnn.bfloat16) <= _L1_LIMIT:
                rblk = cand
                break

    CB_D, CB_H, CB_SCALER, CB_ACC, CB_TMP, CB_MASK, CB_DH = 0, 1, 2, 3, 4, 5, 6
    CB_OUT, CB_WO, CB_RED, CB_RED_OUT = 16, 17, 18, 19
    cbs = [
        _cb(CB_D, 2 * blk, dout.dtype, core_grid),
        _cb(CB_H, 2 * blk, h.dtype, core_grid),
        _cb(CB_SCALER, 2, ttnn.bfloat16, core_grid),
        _cb(CB_ACC, 2 * wt, ttnn.float32, core_grid),
        _cb(CB_TMP, wt, ttnn.float32, core_grid),
        _cb(CB_OUT, 2 * blk, out.dtype, core_grid),
        _cb(CB_WO, wt, ttnn.float32, core_grid),
    ]
    if fpu_fast:
        cbs.append(_cb(CB_MASK, blk, ttnn.bfloat16, core_grid))
        cbs.append(_cb(CB_DH, rblk * wt, ttnn.bfloat16, core_grid))
    if in_red:
        cbs.append(_cb(CB_RED, rounds * n_red_tiles, ttnn.float32, core_grid))
        cbs.append(_cb(CB_RED_OUT, 1, ttnn.float32, core_grid))

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    red_packed_xy = []
    first, core = 0, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    if in_red and core < n_red_cores:
                        pc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                        red_packed_xy.append((int(pc.x) << 16) | int(pc.y))
                    rr[cx][cy] = [first, per_core, core % blk]
                    wr[cx][cy] = [first, per_core, core]
                    cr[cx][cy] = [per_core, core] if in_red else [per_core]
                    first += per_core
                    core += 1
    assert first == rows and core == num_cores, (first, rows, core, num_cores)

    reader_ct = [wt, blk]
    for t in (dout, h):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [wt, blk, in_red, num_cores, n_red_cores, n_red_tiles, rounds, _SEM_ID]
    for t in (out, db):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    modes[CB_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if in_red:
        modes[CB_RED] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if dout.dtype == ttnn.float32:
        modes[CB_D] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if h.dtype == ttnn.float32:
        modes[CB_H] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes

    sems = [ttnn.SemaphoreDescriptor(id=_SEM_ID, core_ranges=core_grid, initial_value=0)] if in_red else []
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_relu_bw_bias.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_relu_bw_bias.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0] + red_packed_xy,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_relu_bw_bias.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[wt, blk, in_red, n_red_cores, n_red_tiles, rounds, fpu_fast, rblk],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "red_xy": red_packed_xy}


def relu_bw_fused(dout, h, *, return_bias_grad: bool = False, in_place: bool = False):
    """Compute `dh = (h > 0) ? dout : 0` in one Tensix pass.

    When `return_bias_grad=True`, returns `(dh, db)` where `db` is `[1, H]` float32 equal to
    `sum_leading(dh)` reduced in-kernel across cores (zero `lead_sum` dispatch).
    When `in_place=True`, writes `dh` back into `dout`'s DRAM buffer.
    Falls back cleanly to `gtz + multiply` (+ `ag._sum_leading`) if ineligible.
    """
    if not eligible_relu_bw(dout, h, return_bias_grad=return_bias_grad):
        mask = ttnn.gtz(h)
        dh = ttnn.multiply(dout, mask)
        ttnn.deallocate(mask)
        if not return_bias_grad:
            return dh
        import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
        db = ag._sum_leading(dh, (1, int(dout.shape[-1])))
        return dh, db

    device = dout.device()
    gs = device.compute_with_storage_grid_size()
    out = dout if in_place else ttnn.allocate_tensor_on_device(
        dout.shape, dout.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )

    if not return_bias_grad:
        key = (
            _dev_key(device),
            _total_tiles(dout),
            dout.dtype,
            h.dtype,
            dout.memory_config().buffer_type,
            h.memory_config().buffer_type,
            out.memory_config().buffer_type,
            gs.x,
            gs.y,
        )
        entry = _CACHE_RELU_BW.get(key)
        if entry is None:
            entry = _CACHE_RELU_BW[key] = _build_relu_bw(dout, h, out, device)
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = [dout.buffer_address(), h.buffer_address()]
        writer.common_runtime_args = [out.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
        io = [dout, h] if in_place else [dout, h, out]
        ttnn.generic_op(io, pd)
        STATS["relu_bw_served"] += 1
        return out

    rows, wt = _tile_rows_and_wt(dout)
    H = int(dout.shape[-1])
    db = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, H]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    key = (
        _dev_key(device),
        rows,
        wt,
        dout.dtype,
        h.dtype,
        dout.memory_config().buffer_type,
        h.memory_config().buffer_type,
        out.memory_config().buffer_type,
        gs.x,
        gs.y,
    )
    entry = _CACHE_RELU_BW_BIAS.get(key)
    if entry is None:
        entry = _CACHE_RELU_BW_BIAS[key] = _build_relu_bw_bias(dout, h, out, db, device)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [dout.buffer_address(), h.buffer_address()]
    writer.common_runtime_args = [out.buffer_address(), db.buffer_address()] + entry["red_xy"]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    io = [dout, h, db] if in_place else [dout, h, out, db]
    ttnn.generic_op(io, pd)
    STATS["relu_bw_bias_served"] += 1
    return out, db


# ---------------------------------------------------------------------------
# 1b. Single-pass fused leading-dimension column sum (+ optional cast output)
# ---------------------------------------------------------------------------

def eligible_col_sum(x, *, cast_dtype=None) -> bool:
    """True when `col_sum_fused` can compute `sum_leading(x)` in one Tensix pass."""
    if not COL_SUM_FUSED or ttnn is None:
        return False
    if x.dtype not in (ttnn.bfloat16, ttnn.float32) or not _is_interleaved_tile(x):
        STATS["col_sum_declined:dtype"] += 1
        return False
    if cast_dtype is not None and cast_dtype not in (ttnn.bfloat16, ttnn.float32):
        STATS["col_sum_declined:cast_dtype"] += 1
        return False
    xs = tuple(int(d) for d in x.shape)
    xp = _pad_shape(x)
    if len(xs) < 2 or xs != xp or xp[-1] % _TILE or xp[-2] % _TILE:
        STATS["col_sum_declined:shape"] += 1
        return False
    wt = xp[-1] // _TILE
    dev = x.device() if hasattr(x, "device") else None
    if dev is not None:
        rows = math.prod(xp[:-1]) // _TILE
        n_cores = core_split.split_work_to_cores(dev.compute_with_storage_grid_size(), rows, 0)[0]
        in_red, _, n_red_tiles, rounds = _red_params(n_cores, wt)
        red_tiles = (rounds * n_red_tiles + 1) if in_red else 0
    else:
        red_tiles = 5
    do_cast = cast_dtype is not None and cast_dtype != x.dtype
    io_one = wt * (_tile_bytes(x.dtype) + (_tile_bytes(cast_dtype) if do_cast else 0))
    l1 = (4 * wt + red_tiles) * 4096 + 2 * io_one + 4096
    if wt < 1 or l1 > _L1_LIMIT:
        STATS["col_sum_declined:l1"] += 1
        return False
    return True


def _build_col_sum(x, out_sum, out_cast, device):
    rows, wt = _tile_rows_and_wt(x)
    grid_size = device.compute_with_storage_grid_size()
    num_cores, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, rows, 0)
    do_cast = int(out_cast is not None)
    in_red, n_red_cores, n_red_tiles, rounds = _red_params(num_cores, wt)
    red_tiles = (rounds * n_red_tiles + 1) if in_red else 0

    CB_X, CB_SCALER, CB_ACC, CB_TMP = 0, 1, 2, 3
    CB_CAST, CB_WO, CB_RED, CB_RED_OUT = 16, 17, 18, 19
    base_l1 = (4 * wt + red_tiles) * 4096 + 4096
    rblk = 1
    if not do_cast and x.dtype == ttnn.bfloat16:
        for cand in (8, 4, 2):
            if work1 >= cand and base_l1 + 2 * cand * wt * _tile_bytes(x.dtype) <= _L1_LIMIT:
                rblk = cand
                break
    io_mult = 1 if work1 <= 1 else 2
    cbs = [
        _cb(CB_X, io_mult * rblk * wt, x.dtype, core_grid),
        _cb(CB_SCALER, 1, ttnn.bfloat16, core_grid),
        _cb(CB_ACC, 2 * wt, ttnn.float32, core_grid),
        _cb(CB_TMP, wt, ttnn.float32, core_grid),
        _cb(CB_WO, wt, ttnn.float32, core_grid),
    ]
    if do_cast:
        cbs.append(_cb(CB_CAST, io_mult * wt, out_cast.dtype, core_grid))
    if in_red:
        cbs.append(_cb(CB_RED, rounds * n_red_tiles, ttnn.float32, core_grid))
        cbs.append(_cb(CB_RED_OUT, 1, ttnn.float32, core_grid))

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    red_packed_xy = []
    first, core = 0, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    if in_red and core < n_red_cores:
                        pc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                        red_packed_xy.append((int(pc.x) << 16) | int(pc.y))
                    rr[cx][cy] = [first, per_core, core % wt]
                    wr[cx][cy] = [first, per_core, core]
                    cr[cx][cy] = [per_core, core] if in_red else [per_core]
                    first += per_core
                    core += 1
    assert first == rows and core == num_cores, (first, rows, core, num_cores)

    reader_ct = [wt, rblk] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    writer_ct = [wt, do_cast, in_red, num_cores, n_red_cores, n_red_tiles, rounds, _SEM_ID]
    for t in (out_sum, out_cast if do_cast else out_sum):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    modes[CB_ACC] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if x.dtype == ttnn.float32:
        modes[CB_X] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if in_red:
        modes[CB_RED] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes

    sems = [ttnn.SemaphoreDescriptor(id=_SEM_ID, core_ranges=core_grid, initial_value=0)] if in_red else []
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_col_sum.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_col_sum.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0] + red_packed_xy,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_col_sum.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[wt, do_cast, in_red, n_red_cores, n_red_tiles, rounds, rblk],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "red_xy": red_packed_xy}


def col_sum_fused(x, *, cast_dtype=None):
    """Compute exact fp32 `[1, C]` leading-dim sum of `x` in one Tensix pass.

    When `cast_dtype` is provided and differs from `x.dtype`, returns `(out_sum, out_cast)`
    where `out_cast` is `ttnn.typecast(x, cast_dtype)` written in the same pass.
    Otherwise returns `out_sum`.
    """
    do_cast = cast_dtype is not None and cast_dtype != x.dtype
    if not eligible_col_sum(x, cast_dtype=cast_dtype):
        import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
        s = ag._sum_leading(x, (1, int(x.shape[-1])))
        if do_cast:
            return s, ttnn.typecast(x, cast_dtype)
        return s

    device = x.device()
    gs = device.compute_with_storage_grid_size()
    rows, wt = _tile_rows_and_wt(x)
    C = int(x.shape[-1])
    out_sum = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, C]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    out_cast = (
        ttnn.allocate_tensor_on_device(x.shape, cast_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        if do_cast
        else None
    )
    key = (
        _dev_key(device),
        rows,
        wt,
        x.dtype,
        cast_dtype if do_cast else None,
        x.memory_config().buffer_type,
        gs.x,
        gs.y,
    )
    entry = _CACHE_COL_SUM.get(key)
    if entry is None:
        entry = _CACHE_COL_SUM[key] = _build_col_sum(x, out_sum, out_cast, device)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address()]
    writer.common_runtime_args = [
        out_sum.buffer_address(),
        out_cast.buffer_address() if do_cast else 0,
    ] + entry["red_xy"]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    io = [x, out_sum, out_cast] if do_cast else [x, out_sum]
    ttnn.generic_op(io, pd)
    STATS["col_sum_cast_served" if do_cast else "col_sum_served"] += 1
    return (out_sum, out_cast) if do_cast else out_sum


# ---------------------------------------------------------------------------
# 2. Single-pass fused LayerNorm (+ optional Residual Add) forward
# ---------------------------------------------------------------------------

def eligible_ln_res_fwd(z, residual, weight, bias) -> bool:
    """True when `pair_ln_res_fwd` can serve `z` (+ optional `residual`, `weight`, `bias`)."""
    if not LN_RES_FUSED or ttnn is None:
        return False
    if z.dtype not in (ttnn.bfloat16, ttnn.float32) or not _is_interleaved_tile(z):
        STATS["ln_fwd_declined:z"] += 1
        return False
    zs = tuple(int(d) for d in z.shape)
    zp = _pad_shape(z)
    if len(zs) < 2 or zs[-1] != zp[-1] or zp[-1] % _TILE or zp[-2] % _TILE:
        STATS["ln_fwd_declined:shape"] += 1
        return False
    K = zs[-1]
    wt = K // _TILE
    if residual is not None:
        if (
            residual.dtype != z.dtype
            or not _is_interleaved_tile(residual)
            or tuple(int(d) for d in residual.shape) != zs
        ):
            STATS["ln_fwd_declined:residual"] += 1
            return False
    for name, p in (("weight", weight), ("bias", bias)):
        if p is not None:
            psh = tuple(int(d) for d in p.shape)
            if (
                p.dtype not in (ttnn.bfloat16, ttnn.float32)
                or p.layout != ttnn.TILE_LAYOUT
                or psh[-1] != K
                or any(d != 1 for d in psh[:-1])
            ):
                STATS[f"ln_fwd_declined:{name}"] += 1
                return False
    # Check L1 budget (at least single-buffered IO must fit).
    io_one = wt * _tile_bytes(z.dtype) * (2 + (2 if residual is not None else 0))
    aux = (
        (wt * _tile_bytes(weight.dtype) if weight is not None else 0)
        + (wt * _tile_bytes(bias.dtype) if bias is not None else 0)
        + (3 if residual is not None else 2) * wt * 4096
        + 6 * 4096
    )
    if aux + io_one > _L1_LIMIT:
        STATS["ln_fwd_declined:l1"] += 1
        return False
    return True


def _build_ln_res_fwd(z, residual, weight, bias, out, out_res, eps: float, device):
    rows, wt = _tile_rows_and_wt(z)
    K = wt * _TILE
    grid_size = device.compute_with_storage_grid_size()
    _, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, rows, 0)

    do_res = int(residual is not None)
    write_res = int(out_res is not None)
    do_gamma = int(weight is not None)
    do_beta = int(bias is not None)
    f32, bf16 = ttnn.float32, ttnn.bfloat16

    CB_Z, CB_RES, CB_GAMMA, CB_BETA, CB_SCALER, CB_EPS = 0, 1, 2, 3, 4, 5
    CB_XBUF, CB_MEAN, CB_XC, CB_TMP, CB_VAR, CB_RSTD = 6, 7, 8, 9, 10, 11
    CB_OUT, CB_OUT_RES = 16, 17

    io_one = wt * _tile_bytes(z.dtype) * (2 + do_res + write_res)
    xbuf_dt = z.dtype if write_res else f32
    base_l1 = (
        (wt * _tile_bytes(weight.dtype) if do_gamma else 0)
        + (wt * _tile_bytes(bias.dtype) if do_beta else 0)
        + (wt * _tile_bytes(xbuf_dt) if do_res else 0)
        + 2 * wt * 4096  # cb_xc, cb_tmp
        + 5 * 4096       # scaler, eps, mean, var, rstd
    )
    io_mult = 1 if (base_l1 + 2 * io_one > _L1_LIMIT or work1 <= 1) else 2

    cbs = [
        _cb(CB_Z, io_mult * wt, z.dtype, core_grid),
        _cb(CB_SCALER, 1, bf16, core_grid),
        _cb(CB_EPS, 1, f32, core_grid),
        _cb(CB_MEAN, 1, f32, core_grid),
        _cb(CB_XC, wt, f32, core_grid),
        _cb(CB_TMP, wt, f32, core_grid),
        _cb(CB_VAR, 1, f32, core_grid),
        _cb(CB_RSTD, 1, f32, core_grid),
        _cb(CB_OUT, io_mult * wt, out.dtype, core_grid),
    ]
    if do_res:
        cbs.append(_cb(CB_RES, io_mult * wt, residual.dtype, core_grid))
        cbs.append(_cb(CB_XBUF, wt, xbuf_dt, core_grid))
    if write_res:
        cbs.append(_cb(CB_OUT_RES, io_mult * wt, out_res.dtype, core_grid))
    if do_gamma:
        cbs.append(_cb(CB_GAMMA, wt, weight.dtype, core_grid))
    if do_beta:
        cbs.append(_cb(CB_BETA, wt, bias.dtype, core_grid))

    scaler, mean_fix, _, eps_bits = _ln_scalers(K, eps)
    reader_ct = [wt, do_res, do_gamma, do_beta, scaler, eps_bits]
    for t in (
        z,
        residual if do_res else z,
        weight if do_gamma else z,
        bias if do_beta else z,
    ):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    writer_ct = [wt, write_res]
    for t in (out, out_res if write_res else out):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    rr[cx][cy] = [first, per_core]
                    wr[cx][cy] = [first, per_core]
                    cr[cx][cy] = [per_core]
                    first += per_core
    assert first == rows, (first, rows)

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_ln_res_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_ln_res_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_ln_res_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[wt, do_res, write_res, do_gamma, do_beta, mean_fix],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def pair_ln_res_fwd(z, residual=None, weight=None, bias=None, eps: float = 1e-5, *, return_residual: bool = True):
    """Single-pass LayerNorm with optional fused residual add `z_new = z + residual`.

    - If `residual is None`: returns `layer_norm(z, weight, bias, eps)`.
    - If `residual is not None` and `return_residual=True`: returns `(z_new, layer_norm(z_new, ...))`.
    - If `residual is not None` and `return_residual=False`: returns `layer_norm(z + residual, ...)`.
    """
    if not eligible_ln_res_fwd(z, residual, weight, bias):
        if residual is not None:
            z_new = ttnn.add(z, residual)
            zn = ttnn.layer_norm(z_new, weight=weight, bias=bias, epsilon=eps)
            if return_residual:
                return z_new, zn
            ttnn.deallocate(z_new)
            return zn
        return ttnn.layer_norm(z, weight=weight, bias=bias, epsilon=eps)

    device = z.device()
    gs = device.compute_with_storage_grid_size()
    write_res = (residual is not None) and bool(return_residual)
    out = ttnn.allocate_tensor_on_device(
        z.shape, z.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    out_res = (
        ttnn.allocate_tensor_on_device(z.shape, z.dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
        if write_res else None
    )

    key = (
        _dev_key(device),
        _pad_shape(z),
        z.dtype,
        residual is not None,
        write_res,
        None if weight is None else weight.dtype,
        None if bias is None else bias.dtype,
        float(eps),
        z.memory_config().buffer_type,
        None if residual is None else residual.memory_config().buffer_type,
        None if weight is None else weight.memory_config().buffer_type,
        None if bias is None else bias.memory_config().buffer_type,
        gs.x,
        gs.y,
    )
    entry = _CACHE_LN_FWD.get(key)
    if entry is None:
        entry = _CACHE_LN_FWD[key] = _build_ln_res_fwd(z, residual, weight, bias, out, out_res, eps, device)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [
        z.buffer_address(),
        residual.buffer_address() if residual is not None else 0,
        weight.buffer_address() if weight is not None else 0,
        bias.buffer_address() if bias is not None else 0,
    ]
    writer.common_runtime_args = [
        out.buffer_address(),
        out_res.buffer_address() if write_res else 0,
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    io = [z]
    if residual is not None:
        io.append(residual)
    if weight is not None:
        io.append(weight)
    if bias is not None:
        io.append(bias)
    io.append(out)
    if write_res:
        io.append(out_res)
    ttnn.generic_op(io, pd)
    STATS["ln_res_fwd_served" if residual is not None else "ln_fwd_served"] += 1
    return (out_res, out) if write_res else out


# ---------------------------------------------------------------------------
# 3. Single-pass fused LayerNorm + Residual-Grad backward
# ---------------------------------------------------------------------------

def eligible_ln_res_bw(z, g_zn, g_res, gamma, *, do_weights: bool = True, do_beta: bool = True) -> bool:
    """True when `pair_ln_res_bw` can serve `(z, g_zn, g_res, gamma)`."""
    if not LN_RES_FUSED or ttnn is None:
        return False
    if z.dtype != ttnn.bfloat16 or g_zn.dtype != ttnn.bfloat16:
        STATS["ln_bw_declined:dtype"] += 1
        return False
    if not (_is_interleaved_tile(z) and _is_interleaved_tile(g_zn)):
        STATS["ln_bw_declined:layout"] += 1
        return False
    zs = tuple(int(d) for d in z.shape)
    zp = _pad_shape(z)
    if (
        tuple(int(d) for d in g_zn.shape) != zs
        or len(zs) < 2
        or zs[-1] != zp[-1]
        or zp[-1] % _TILE
        or zp[-2] % _TILE
    ):
        STATS["ln_bw_declined:shape"] += 1
        return False
    K = zs[-1]
    wt = K // _TILE
    if g_res is not None:
        if (
            g_res.dtype not in (ttnn.bfloat16, ttnn.float32)
            or not _is_interleaved_tile(g_res)
            or tuple(int(d) for d in g_res.shape) != zs
        ):
            STATS["ln_bw_declined:g_res"] += 1
            return False
    if gamma is not None:
        gsh = tuple(int(d) for d in gamma.shape)
        if (
            gamma.dtype != ttnn.bfloat16
            or gamma.layout != ttnn.TILE_LAYOUT
            or gsh[-1] != K
            or any(d != 1 for d in gsh[:-1])
        ):
            STATS["ln_bw_declined:gamma"] += 1
            return False
    io_one = wt * (2048 + 2048 + 2048 + (_tile_bytes(g_res.dtype) if g_res is not None else 0))
    row_cbs = 4 if gamma is not None else 3
    w_cbs = (5 if do_beta else 3) if do_weights else 0
    red_tiles = 0
    if do_weights:
        dev = z.device() if hasattr(z, "device") else None
        if dev is not None:
            rows = math.prod(zp[:-1]) // _TILE
            n_cores = core_split.split_work_to_cores(dev.compute_with_storage_grid_size(), rows, 0)[0]
            in_red, _, n_red_tiles, rounds = _red_params(n_cores, wt)
            red_tiles = (rounds * n_red_tiles * (2 if do_beta else 1) + 1) if in_red else 0
        else:
            red_tiles = 4 * (2 if do_beta else 1) + 1
    base_l1 = (wt * 2048 if gamma is not None else 0) + ((row_cbs + w_cbs) * wt + red_tiles) * 4096 + 7 * 4096
    if base_l1 + io_one > _L1_LIMIT:
        STATS["ln_bw_declined:l1"] += 1
        return False
    return True


def _build_ln_res_bw(z, g_zn, g_res, gamma, out, w_outs, eps: float, device, *, do_beta: bool):
    rows, wt = _tile_rows_and_wt(z)
    K = wt * _TILE
    grid_size = device.compute_with_storage_grid_size()
    num_cores, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, rows, 0)

    do_gamma = int(gamma is not None)
    do_res = int(g_res is not None)
    do_w = int(w_outs is not None)
    do_b = int(bool(do_beta)) if do_w else 0
    in_red, n_red_cores, n_red_tiles, rounds = _red_params(num_cores, wt) if do_w else (0, 1, 1, 1)
    f32, bf16 = ttnn.float32, ttnn.bfloat16

    CB_X, CB_G, CB_GAMMA, CB_SCALER, CB_EPS = 0, 1, 2, 3, 4
    CB_MEAN, CB_XC, CB_TMP, CB_VAR, CB_RSTD, CB_NORM = 5, 6, 7, 8, 9, 10
    CB_GRES, CB_A, CB_B, CB_T, CB_OUT = 11, 12, 13, 14, 16
    CB_ACC_GN, CB_ACC_B, CB_WO_GN = 17, 18, 20
    CB_RED_GN, CB_RED_B, CB_RED_OUT = 21, 22, 23

    io_one = wt * (2048 + 2048 + _tile_bytes(out.dtype) + (_tile_bytes(g_res.dtype) if do_res else 0))
    row_ids = (CB_XC, CB_TMP, CB_NORM, CB_T) if do_gamma else (CB_XC, CB_TMP, CB_NORM)
    w_cbs = (5 if do_b else 3) if do_w else 0
    red_tiles = (rounds * n_red_tiles * (2 if do_b else 1) + 1) if (do_w and in_red) else 0
    base_l1 = (wt * 2048 if do_gamma else 0) + ((len(row_ids) + w_cbs) * wt + red_tiles) * 4096 + 7 * 4096
    io_mult = 1 if (base_l1 + 2 * io_one > _L1_LIMIT or work1 <= 1) else 2

    cbs = [
        _cb(CB_X, io_mult * wt, z.dtype, core_grid),
        _cb(CB_G, io_mult * wt, g_zn.dtype, core_grid),
        _cb(CB_SCALER, 1, bf16, core_grid),
        _cb(CB_EPS, 1, f32, core_grid),
        _cb(CB_OUT, io_mult * wt, out.dtype, core_grid),
    ]
    if do_gamma:
        cbs.append(_cb(CB_GAMMA, wt, gamma.dtype, core_grid))
    if do_res:
        cbs.append(_cb(CB_GRES, io_mult * wt, g_res.dtype, core_grid))
    for cid in (CB_MEAN, CB_VAR, CB_RSTD, CB_A, CB_B):
        cbs.append(_cb(cid, 1, f32, core_grid))
    for cid in row_ids:
        cbs.append(_cb(cid, wt, f32, core_grid))
    if do_w:
        cbs.append(_cb(CB_ACC_GN, 2 * wt, f32, core_grid))
        cbs.append(_cb(CB_WO_GN, wt, f32, core_grid))
        if do_b:
            cbs.append(_cb(CB_ACC_B, 2 * wt, f32, core_grid))
        if in_red:
            cbs.append(_cb(CB_RED_GN, rounds * n_red_tiles, f32, core_grid))
            if do_b:
                cbs.append(_cb(CB_RED_B, rounds * n_red_tiles, f32, core_grid))
            cbs.append(_cb(CB_RED_OUT, 1, f32, core_grid))

    scaler, mean_fix, p2_bits, eps_bits = _ln_scalers(K, eps)
    reader_ct = [wt, do_gamma, do_res, scaler, eps_bits]
    for t in (
        z,
        g_zn,
        gamma if do_gamma else z,
        g_res if do_res else z,
    ):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    writer_ct = [wt, do_w, do_b, in_red, num_cores, n_red_cores, n_red_tiles, rounds, _SEM_ID]
    for t in (out, w_outs[0] if do_w else out):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    red_packed_xy = []
    first, core = 0, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    if do_w and in_red and core < n_red_cores:
                        pc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
                        red_packed_xy.append((int(pc.x) << 16) | int(pc.y))
                    rr[cx][cy] = [first, per_core]
                    wr[cx][cy] = [first, per_core, core] if do_w else [first, per_core]
                    cr[cx][cy] = [per_core, core] if (do_w and in_red) else [per_core]
                    first += per_core
                    core += 1
    assert first == rows and core == num_cores, (first, rows, core, num_cores)

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    if do_w or (do_res and g_res.dtype == ttnn.float32):
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        if do_w:
            modes[CB_ACC_GN] = ttnn.UnpackToDestMode.UnpackToDestFp32
            if in_red:
                modes[CB_RED_GN] = ttnn.UnpackToDestMode.UnpackToDestFp32
                if do_b:
                    modes[CB_RED_B] = ttnn.UnpackToDestMode.UnpackToDestFp32
        if do_res and g_res.dtype == ttnn.float32:
            modes[CB_GRES] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    sems = [ttnn.SemaphoreDescriptor(id=_SEM_ID, core_ranges=core_grid, initial_value=0)] if (do_w and in_red) else []
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_ln_res_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=rr,
        common_runtime_args=[0, 0, 0, 0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_ln_res_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=wr,
        common_runtime_args=[0, 0, 0] + red_packed_xy,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_ln_res_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[wt, do_gamma, do_w, mean_fix, do_b, p2_bits, do_res, in_red, n_red_cores, n_red_tiles, rounds],
        runtime_args=cr,
        config=cfg,
    )
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "red_xy": red_packed_xy}


def pair_ln_res_bw(
    z,
    g_zn,
    g_res=None,
    gamma=None,
    eps: float = 1e-5,
    *,
    do_weights: bool = True,
    do_beta: bool = True,
):
    """Compute `dz = ln_bw(z, g_zn, gamma, eps) (+ g_res)` (and optional fp32 `dgamma, dbeta`).

    - When `do_weights=True`: returns `(dz, dgamma, dbeta)` with `dgamma, dbeta` shape `[1, C]` fp32
      reduced in-kernel across cores (`dbeta=None` if `do_beta=False`).
    - When `do_weights=False`: returns `dz`.
    """
    if not eligible_ln_res_bw(z, g_zn, g_res, gamma, do_weights=do_weights, do_beta=do_beta):
        from .. import lnbw as _lnbw
        if do_weights:
            dx, dg, db = _lnbw.layer_norm_bw_weights(z, g_zn, gamma, eps, None, center=True, do_beta=do_beta)
        else:
            dx, dg, db = _lnbw.layer_norm_bw(z, g_zn, gamma, eps, center=True), None, None
        if g_res is not None:
            dz = ttnn.add(dx, g_res)
            ttnn.deallocate(dx)
        else:
            dz = dx
        return (dz, dg, db) if do_weights else dz

    device = z.device()
    gs = device.compute_with_storage_grid_size()
    K = int(z.shape[-1])
    out_dtype = ttnn.float32 if (g_res is not None and g_res.dtype == ttnn.float32) else ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(
        z.shape, out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
    )
    dg = db = None
    w_outs = None
    if do_weights:
        dg = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, K]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
        )
        if do_beta:
            db = ttnn.allocate_tensor_on_device(
                ttnn.Shape([1, K]), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG,
            )
            w_outs = [dg, db]
        else:
            w_outs = [dg]

    key = (
        _dev_key(device),
        _pad_shape(z),
        z.dtype,
        g_zn.dtype,
        None if g_res is None else g_res.dtype,
        None if gamma is None else gamma.dtype,
        bool(do_weights),
        bool(do_beta),
        float(eps),
        z.memory_config().buffer_type,
        g_zn.memory_config().buffer_type,
        None if g_res is None else g_res.memory_config().buffer_type,
        None if gamma is None else gamma.memory_config().buffer_type,
        gs.x,
        gs.y,
    )
    entry = _CACHE_LN_BW.get(key)
    if entry is None:
        entry = _CACHE_LN_BW[key] = _build_ln_res_bw(
            z, g_zn, g_res, gamma, out, w_outs, eps, device, do_beta=do_beta,
        )
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [
        z.buffer_address(),
        g_zn.buffer_address(),
        gamma.buffer_address() if gamma is not None else 0,
        g_res.buffer_address() if g_res is not None else 0,
    ]
    writer.common_runtime_args = [
        out.buffer_address(),
        dg.buffer_address() if do_weights else 0,
        db.buffer_address() if (do_weights and do_beta) else 0,
    ] + entry["red_xy"]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"])
    io = [z, g_zn]
    if gamma is not None:
        io.append(gamma)
    if g_res is not None:
        io.append(g_res)
    io.append(out)
    if w_outs is not None:
        io.extend(w_outs)
    ttnn.generic_op(io, pd)
    STATS["ln_res_bw_served" if g_res is not None else "ln_bw_served"] += 1

    if not do_weights:
        return out
    return out, dg, db


# ---------------------------------------------------------------------------
# 4. Drop-in taped & untaped `pair_transition_fused(...)`
# ---------------------------------------------------------------------------

def _mm_config(x, w, *, out_dtype=None, ckc=None, has_act: bool = False):
    """Return a `MinimalMatmulConfig` for `x @ w` if eligible, else `None`."""
    if ttnn is None:
        return None
    dts = (x.dtype, w.dtype)
    if (
        not set(dts) <= {ttnn.bfloat16, ttnn.bfloat8_b}
        or len(w.shape) != 2
        or x.layout != ttnn.TILE_LAYOUT
        or w.layout != ttnn.TILE_LAYOUT
        or x.memory_config().buffer_type != ttnn.BufferType.DRAM
    ):
        return None
    bf16 = dts == (ttnn.bfloat16, ttnn.bfloat16)
    shape = [int(d) for d in x.shape]
    K, N = int(w.shape[0]), int(w.shape[1])
    if shape[-1] != K or K % _TILE or N % _TILE:
        return None
    rows = math.prod(shape[:-1])
    kt, nt = K // _TILE, N // _TILE
    x_b8 = x.dtype == ttnn.bfloat8_b
    out_b8 = (out_dtype == ttnn.bfloat8_b) if out_dtype is not None else False
    is_hifi2 = ckc is not None and getattr(ckc, "math_fidelity", None) == ttnn.MathFidelity.HiFi2
    swept = _BLOCK_SWEEP.get((kt, nt, x_b8, out_b8, is_hifi2))
    cap_gx = cap_gy = None
    if swept is not None:
        Mb, Kb, Nb, sh, sw, cap_gx, cap_gy = swept
        if has_act and (kt, nt, x_b8, out_b8, is_hifi2) == (12, 24, False, False, False):
            Mb, Kb, Nb, sh, sw, cap_gx, cap_gy = 8, 4, 4, 1, 4, 12, 10
    else:
        blk = _BLOCK_BF16.get((kt, nt)) if bf16 else _BLOCK_B8.get((kt, nt))
        if blk is None:
            return None
        Mb, Kb, Nb, sh, sw = blk
    if rows < MIN_ROWS:
        return None
    ragged = shape[-2] % _TILE != 0
    if kt % Kb or nt % Nb:
        return None
    if not ragged:
        if rows % _TILE:
            return None
        mt = rows // _TILE
        while Mb > sh and mt % Mb:
            Mb //= 2
        if mt % Mb:
            return None
    from ..tenstorrent import COMPUTE_GRID_MAIN, _mm_core_coord
    dev = x.device() if hasattr(x, "device") else None
    if dev is not None:
        gs = dev.compute_with_storage_grid_size()
        gx, gy = int(gs.x), int(gs.y)
    else:
        gx, gy = COMPUTE_GRID_MAIN
    if cap_gx is not None:
        gx = min(gx, cap_gx)
    if cap_gy is not None:
        gy = min(gy, cap_gy)
    return ttnn.MinimalMatmulConfig(
        M_block_size=Mb,
        K_block_size=Kb,
        N_block_size=Nb,
        subblock_h=sh,
        subblock_w=sw,
        compute_with_storage_grid_size=_mm_core_coord(gx, gy),
    )


def _minimal_mm(x, w, *, bias=None, activation: str | None = None, ckc=None, dtype=None):
    """Run `x @ w (+ bias)` on `minimal_matmul` with fallback to `ttnn.linear`."""
    from ..tenstorrent import CORE_GRID_MAIN
    cfg = _mm_config(x, w, out_dtype=dtype, ckc=ckc, has_act=activation is not None)
    if cfg is not None:
        fused_act = ttnn.UnaryWithParam(ttnn.UnaryOpType.RELU) if activation == "relu" else None
        try:
            return ttnn.experimental.minimal_matmul(
                input_tensor=x,
                weight_tensor=w,
                bias_tensor=bias,
                compute_kernel_config=ckc,
                fused_activation=fused_act,
                dtype=dtype,
                config=cfg,
            )
        except Exception:
            pass
    return ttnn.linear(
        x,
        w,
        bias=bias,
        activation=activation,
        compute_kernel_config=ckc,
        dtype=dtype,
        core_grid=CORE_GRID_MAIN,
    )


def eligible_pair_transition(z, w1, w2) -> bool:
    """True when `pair_transition_fused` can accelerate `LayerNorm -> fc1+ReLU -> fc2`."""
    if not PAIR_TRANSITION_FUSED or ttnn is None:
        return False
    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
    zv = z.value if isinstance(z, ag.Tensor) else z
    w1v = w1.value if isinstance(w1, ag.Tensor) else w1
    w2v = w2.value if isinstance(w2, ag.Tensor) else w2
    if _mm_config(zv, w1v) is None:
        return False
    H, C = int(w2v.shape[0]), int(w2v.shape[1])
    if H != int(w1v.shape[1]) or C != int(w1v.shape[0]):
        return False
    bf16 = w2v.dtype == ttnn.bfloat16
    table = _BLOCK_BF16 if bf16 else _BLOCK_B8
    return (H // _TILE, C // _TILE) in table


def pair_transition_fused(
    z,
    ln_w,
    ln_b,
    w1,
    b1,
    w2,
    b2,
    *,
    eps: float = 1e-5,
    ckc=None,
    mm_ckc=None,
    dtype=None,
    hidden_dtype=None,
    add_residual: bool = False,
):
    """Drop-in fused `PairTransition` (`(z +) fc2(relu(fc1(layer_norm(z))))`) fwd + bwd.

    Uses our single-pass Blackhole C++ kernels:
    - `pair_ln_res_fwd` for forward LayerNorm,
    - `relu_bw_fused(..., return_bias_grad=need_b1, in_place=True)` for single-pass ReLU bwd + `db1`,
    - `pair_ln_res_bw` for single-pass LayerNorm bwd (+ fused residual grad add when `add_residual=True`).

    Returns `None` when not eligible so the caller falls back to its composed path.
    """
    if not eligible_pair_transition(z, w1, w2):
        return None

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
    from .. import ops
    from ..tenstorrent import CORE_GRID_MAIN, bfp8_fidelity

    zv = z.value if isinstance(z, ag.Tensor) else z
    ln_wv = ln_w.value if isinstance(ln_w, ag.Tensor) else ln_w
    ln_bv = ln_b.value if isinstance(ln_b, ag.Tensor) else ln_b
    w1v = w1.value if isinstance(w1, ag.Tensor) else w1
    b1v = b1.value if isinstance(b1, ag.Tensor) else b1
    w2v = w2.value if isinstance(w2, ag.Tensor) else w2
    b2v = b2.value if isinstance(b2, ag.Tensor) else b2

    out_dtype = dtype or zv.dtype
    hid_dtype = hidden_dtype or out_dtype
    mm_cfg = mm_ckc or ckc
    w1_ckc = bfp8_fidelity(mm_cfg, zv, w1v) if mm_cfg is not None else None

    taped = ops.taping() and ag.is_grad_enabled()
    if taped:
        z_t = ag._wrap(z)
        ln_wt, ln_bt = ag._wrap(ln_w), ag._wrap(ln_b)
        w1_t, b1_t = ag._wrap(w1), ag._wrap(b1)
        w2_t, b2_t = ag._wrap(w2), ag._wrap(b2)
        parents = [t for t in (z_t, ln_wt, ln_bt, w1_t, b1_t, w2_t, b2_t) if t is not None]
        if not any(t.requires_grad for t in parents):
            taped = False

    with ag._no_param_scan():
        zn = ttnn.layer_norm(zv, weight=ln_wv, bias=ln_bv, epsilon=eps, compute_kernel_config=ckc)
        h = _minimal_mm(zn, w1v, bias=b1v, activation="relu", ckc=w1_ckc, dtype=hid_dtype)
        if not taped:
            ttnn.deallocate(zn)
        w2_ckc = bfp8_fidelity(mm_cfg, h, w2v) if mm_cfg is not None else None
        fc2_out = _minimal_mm(h, w2v, bias=b2v, activation=None, ckc=w2_ckc, dtype=out_dtype)
        if not taped:
            ttnn.deallocate(h)
        if add_residual:
            out_v = ttnn.add(zv, fc2_out)
            ttnn.deallocate(fc2_out)
        else:
            out_v = fc2_out

    if not taped:
        return ag.Tensor(out_v) if isinstance(z, ag.Tensor) else out_v

    bwcfg1 = ag.bw_matmul_config(zn, w1v)
    bwcfg2 = ag.bw_matmul_config(h, w2v)
    pcfg = ag.precise_config()
    zshape = zv.shape
    w1shape, w2shape = w1v.shape, w2v.shape

    def make():
        def bw(g):
            g_in = g
            need_b2 = b2_t is not None and b2_t.requires_grad
            if need_b2 and eligible_col_sum(g_in, cast_dtype=out_dtype if g_in.dtype != out_dtype else None):
                if g_in.dtype != out_dtype:
                    db2, dy = col_sum_fused(g_in, cast_dtype=out_dtype)
                    dy_owned = True
                else:
                    db2 = col_sum_fused(g_in)
                    dy = g_in
                    dy_owned = False
                b2_t.add_grad(ag._reduce_to(db2, b2_t.value.shape))
            else:
                dy = g if g.dtype == out_dtype else ttnn.typecast(g, out_dtype)
                dy_owned = dy is not g
                if need_b2:
                    b2_t.add_grad(ag._sum_leading(g_in, b2_t.value.shape))

            if w2_t.requires_grad:
                hf = ag._flat2d(h)
                gf = ag._flat2d(dy)
                dw2 = ag._mmvjp_dw(hf, gf, bwcfg2) or ag._matmul(
                    hf,
                    gf,
                    transpose_a=True,
                    dtype=ttnn.float32,
                    compute_kernel_config=bwcfg2,
                )
                w2_t.add_grad(ag._reduce_to(dw2, w2shape))

            need_h_path = (
                z_t.requires_grad
                or w1_t.requires_grad
                or (b1_t is not None and b1_t.requires_grad)
                or (ln_wt is not None and ln_wt.requires_grad)
                or (ln_bt is not None and ln_bt.requires_grad)
            )
            if not need_h_path:
                ttnn.deallocate(h)
                ttnn.deallocate(zn)
                if dy_owned:
                    ttnn.deallocate(dy)
                return

            w2_cur = w2_t.value
            w2_tr = ttnn.transpose(w2_cur, -2, -1)
            dh = _minimal_mm(dy, w2_tr, ckc=bwcfg2, dtype=out_dtype)
            ttnn.deallocate(w2_tr)
            if dy_owned:
                ttnn.deallocate(dy)

            need_b1 = b1_t is not None and b1_t.requires_grad
            if need_b1:
                dh_pre, db1 = relu_bw_fused(dh, h, return_bias_grad=True, in_place=True)
                ttnn.deallocate(h)
                if dh_pre is not dh:
                    ttnn.deallocate(dh)
                b1_t.add_grad(ag._reduce_to(db1, b1_t.value.shape))
            else:
                dh_pre = relu_bw_fused(dh, h, return_bias_grad=False, in_place=True)
                ttnn.deallocate(h)
                if dh_pre is not dh:
                    ttnn.deallocate(dh)

            if w1_t.requires_grad:
                znf = ag._flat2d(zn)
                dhf = ag._flat2d(dh_pre)
                dw1 = ag._mmvjp_dw(znf, dhf, bwcfg1) or ag._matmul(
                    znf,
                    dhf,
                    transpose_a=True,
                    dtype=ttnn.float32,
                    compute_kernel_config=bwcfg1,
                )
                w1_t.add_grad(ag._reduce_to(dw1, w1shape))
            ttnn.deallocate(zn)

            need_ln_w = ln_wt is not None and ln_wt.requires_grad
            need_ln_b = ln_bt is not None and ln_bt.requires_grad
            need_ln_path = z_t.requires_grad or need_ln_w or need_ln_b
            if not need_ln_path:
                ttnn.deallocate(dh_pre)
                return

            w1_cur = w1_t.value
            w1_tr = ttnn.transpose(w1_cur, -2, -1)
            dzn = _minimal_mm(dh_pre, w1_tr, ckc=bwcfg1, dtype=out_dtype)
            ttnn.deallocate(w1_tr)
            ttnn.deallocate(dh_pre)

            if tuple(int(d) for d in dzn.shape) != tuple(int(d) for d in zshape):
                dzn_r = ttnn.reshape(dzn, list(zshape))
                if dzn_r is not dzn:
                    ttnn.deallocate(dzn)
                dzn = dzn_r

            g_res = g_in if (add_residual and z_t.requires_grad) else None
            ln_w_cur = ln_wt.value if ln_wt is not None else None
            if eligible_ln_res_bw(
                z_t.value,
                dzn,
                g_res,
                ln_w_cur,
                do_weights=(need_ln_w or need_ln_b),
                do_beta=need_ln_b,
            ):
                if need_ln_w or need_ln_b:
                    dz, dg, db = pair_ln_res_bw(
                        z_t.value,
                        dzn,
                        g_res,
                        ln_w_cur,
                        eps=eps,
                        do_weights=True,
                        do_beta=need_ln_b,
                    )
                    if z_t.requires_grad:
                        z_t.add_grad(dz)
                    else:
                        ttnn.deallocate(dz)
                    if need_ln_w:
                        ln_wt.add_grad(ag._reduce_to(dg, ln_wt.value.shape))
                    else:
                        ttnn.deallocate(dg)
                    if need_ln_b and db is not None:
                        ln_bt.add_grad(ag._reduce_to(db, ln_bt.value.shape))
                else:
                    dz = pair_ln_res_bw(
                        z_t.value,
                        dzn,
                        g_res,
                        ln_w_cur,
                        eps=eps,
                        do_weights=False,
                    )
                    z_t.add_grad(dz)
            else:
                ag._layer_norm_bw(z_t, ln_wt, ln_bt, eps, pcfg, center=True)(dzn)
                if g_res is not None:
                    z_t.add_grad(g_res)
            ttnn.deallocate(dzn)

        return bw

    return ag._tape(out_v, parents, make, reads=(0,))
