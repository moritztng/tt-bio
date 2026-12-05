"""The layer-norm backward as one kernel: read x, g and gamma once, write dx once.

`autograd._layer_norm_bw` composes it from ~20 ttnn calls, about fourteen of them full passes over
the activation (two-pass statistics, then the three-term dx), because `moreh_layer_norm_backward`
is wrong on Blackhole. A BindCraft 2 round runs 384 pair-sized ones at 288 tokens. This computes
the same expression, with the same two-pass statistics, one tile-row (32 rows x K) at a time in
L1: float32 intermediates, float32 DEST for the row reductions.

`layer_norm_bw` is x-only (BindCraft 2 differentiates the sequence, never the weights).
`layer_norm_bw_weights` is the training form: the same kernel also returns gamma's and beta's
gradients, from float32 per-core running sums of g * norm and g (r4t-perf L2: with trainable
gamma/beta the composed path was 46 % of an RFD4 PairUpdate backward at crop 256).
"""
from __future__ import annotations

import collections
import math
import pathlib
import struct

import ttnn

from tt_bio import core_split
from tt_bio.envflags import env_flag

KERNEL_DIR = pathlib.Path(__file__).parent / "kernels" / "lnbw"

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
_TILE = 32
_BYTES = {ttnn.bfloat16: 2048, ttnn.float32: 4096}
CB_X, CB_G, CB_GAMMA, CB_SCALER, CB_EPS = 0, 1, 2, 3, 4
CB_MEAN, CB_XC, CB_TMP, CB_VAR, CB_RSTD, CB_NORM, CB_DN, CB_A, CB_B, CB_T, CB_OUT = \
    5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16
CB_ACC_GN, CB_ACC_B, CB_T2, CB_WO_GN, CB_WO_B = 17, 18, 19, 20, 21
#: L1 a core may spend on the weights form's circular buffers (BH has ~1.5 MB per core).
_L1_W = 1_200_000


def _decline(reason: str) -> bool:
    REACH["declined: " + reason] += 1
    return False


def eligible(x, g, gamma, *, weights: bool = False, center: bool = True, do_beta: bool | None = None) -> bool:
    """With ``weights``, the training form: armed by WEIGHTS instead of FUSED, and the per-core
    buffers (two 2*Wt float32 accumulators on top of the x-only set) must fit in L1. With
    ``center=False`` (RMSNorm), armed by RMS (or WEIGHTS when ``weights`` is True and RMS is set),
    skipping mean/beta CBs so widths up to K=768 fit in L1."""
    if center:
        if not (WEIGHTS if weights else FUSED):
            return False
    else:
        if not RMS:
            return False
    if do_beta is None:
        do_beta = center
    # A float32 cotangent on LayerNorm is declined: the composed path computes that case in exact
    # float32. For RMSNorm (`center=False`), `RMS_FP32` enables float32 x/g/gamma (e.g. RFD4 QK-norm).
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
    # The x-only LayerNorm form keeps its graded domain (power-of-two K); the weights and RMSNorm forms
    # also take any multiple of 32, their mean finished by an exact fp32 SFPU multiply (`_mean_fix`).
    if K % _TILE or (K & (K - 1) and not weights and center) or len(xs) < 2 or xs[-2] % _TILE:
        return _decline("width")
    if any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (x, g)):
        return _decline("sharded")
    if gamma is not None:
        gsh = [int(d) for d in gamma.shape]
        gdt_ok = (gamma.dtype == ttnn.bfloat16) if center else (gamma.dtype in _BYTES)
        if not gdt_ok or gamma.layout != ttnn.TILE_LAYOUT or gsh[-1] != K or \
                any(d != 1 for d in gsh[:-1]):
            return _decline("gamma")
    if weights or not center:
        wt = xs[-1] // _TILE
        row_cbs = (4 if center else (4 if gamma is not None else 3))
        scalar_cbs = 5 if center else 3
        out_dt = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
        io_bytes = wt * (_BYTES[x.dtype] + _BYTES[g.dtype] + _BYTES[out_dt])
        gm_bytes = (wt * _BYTES[gamma.dtype]) if gamma is not None else 0
        base = gm_bytes + (scalar_cbs + 1) * 4096 + 2048 + row_cbs * wt * 4096
        if weights:
            w_cbs = 5 if do_beta else 3  # acc_gn(2), wo(1) [+ acc_b(2)]
            base += w_cbs * wt * 4096
        # Use single-buffered IO CBs when double-buffered IO would exceed _L1_W.
        if base + io_bytes > _L1_W:
            return _decline("l1")
    return True


def _cb(idx, depth, dtype, grid):
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=_BYTES[dtype])
    return ttnn.CBDescriptor(total_size=depth * _BYTES[dtype], core_ranges=grid,
                             format_descriptors=[fmt])


def _build(x, g, gamma, out, eps, device, parts=None, *, center: bool = True, do_beta: bool = True):
    K = int(x.shape[-1])
    Wt = K // _TILE
    rows = math.prod(int(d) for d in x.padded_shape) // (K * _TILE)
    grid_size = device.compute_with_storage_grid_size()
    num_cores, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(grid_size, rows, 0)
    do_gamma = int(gamma is not None)
    do_center = int(bool(center))
    f32, bf16 = ttnn.float32, ttnn.bfloat16
    do_w = int(parts is not None)
    do_b = int(bool(do_beta)) if do_w else 0
    scalar_ids = (CB_MEAN, CB_VAR, CB_RSTD, CB_A, CB_B) if do_center else (CB_VAR, CB_RSTD, CB_B)
    row_ids = (CB_XC, CB_TMP, CB_NORM, CB_T) if do_center else (
        (CB_XC, CB_TMP, CB_NORM, CB_DN) if do_gamma else (CB_XC, CB_TMP, CB_NORM))
    base_bytes = (Wt * _BYTES[gamma.dtype] if do_gamma else 0) + (len(scalar_ids) + 1) * 4096 + 2048 + len(row_ids) * Wt * 4096
    if do_w:
        base_bytes += (5 if do_b else 3) * Wt * 4096
    io_one = Wt * (_BYTES[x.dtype] + _BYTES[g.dtype] + _BYTES[out.dtype])
    io_mult = 1 if (base_bytes + 2 * io_one > _L1_W or work1 <= 1) else 2
    cbs = [_cb(CB_X, io_mult * Wt, x.dtype, grid), _cb(CB_G, io_mult * Wt, g.dtype, grid),
           _cb(CB_SCALER, 1, bf16, grid), _cb(CB_EPS, 1, f32, grid),
           _cb(CB_OUT, io_mult * Wt, out.dtype, grid)]
    if do_gamma:
        cbs.append(_cb(CB_GAMMA, Wt, gamma.dtype, grid))
    cbs += [_cb(i, 1, f32, grid) for i in scalar_ids]
    cbs += [_cb(i, Wt, f32, grid) for i in row_ids]
    if do_w:
        cbs += [_cb(CB_ACC_GN, 2 * Wt, f32, grid), _cb(CB_WO_GN, Wt, f32, grid)]
        if do_b:
            cbs += [_cb(CB_ACC_B, 2 * Wt, f32, grid)]

    p2 = 1 << (K.bit_length() - 1)  # largest power of two <= K: 1/p2 is exact in bf16
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / p2))[0] >> 16
    mean_fix = 0 if p2 == K else struct.unpack("<I", struct.pack("<f", p2 / K))[0]
    p2_bits = struct.unpack("<I", struct.pack("<f", float(p2)))[0]
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]

    reader_ct = [Wt, do_gamma, scaler, eps_bits]
    for t in (x, g, gamma if gamma is not None else x):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [Wt, do_w, do_b] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    # Always present: `if constexpr` outside a template does not discard, so the x-only writer still
    # instantiates the partials' accessor and needs args at that offset (dx's stand in, never read).
    writer_ct += list(ttnn.TensorAccessorArgs(parts[0] if do_w else out).get_compile_time_args())

    rr, wr, cr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first, core = 0, 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for rng in group.ranges():
            for cx in range(rng.start.x, rng.end.x + 1):
                for cy in range(rng.start.y, rng.end.y + 1):
                    rr[cx][cy] = [first, per]
                    wr[cx][cy] = [first, per, core]
                    cr[cx][cy] = [per]
                    first += per
                    core += 1
    assert first == rows, (first, rows)
    assert not do_w or int(parts[0].shape[0]) == core, (parts[0].shape, core)

    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True)
    if do_w:
        modes = [ttnn.UnpackToDestMode.Default] * 64
        modes[CB_ACC_GN] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
        compile_time_args=reader_ct, runtime_args=rr, common_runtime_args=[0, 0, 0],
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
        compile_time_args=writer_ct, runtime_args=wr, common_runtime_args=[0, 0, 0],
        config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_lnbw.cpp"),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=grid,
        compile_time_args=[0, Wt, do_gamma, do_w, mean_fix, do_center, do_b, p2_bits], runtime_args=cr, config=cfg)
    return {"kernels": [reader, writer, compute], "cbs": cbs, "cores": core}


def layer_norm_bw(x, g, gamma, eps, *, center: bool = True):
    """dx of `layer_norm(x) * gamma (+ beta)` (or RMSNorm when ``center=False``) for cotangent g,
    in the dtype `autograd._layer_norm_bw` returns (float32 if g is, else bfloat16). Nothing is deallocated."""
    device = x.device()
    out_dtype = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(x.shape, out_dtype, ttnn.TILE_LAYOUT, device,
                                         ttnn.DRAM_MEMORY_CONFIG)
    key = ("x", bool(center), device.id(), tuple(int(d) for d in x.padded_shape), x.dtype, g.dtype,
           None if gamma is None else gamma.dtype, float(eps), x.memory_config().buffer_type,
           g.memory_config().buffer_type,
           None if gamma is None else gamma.memory_config().buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, g, gamma, out, eps, device, center=center, do_beta=False)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), g.buffer_address(),
                                  gamma.buffer_address() if gamma is not None else 0]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    REACH["served" if center else "served: rms"] += 1
    ins = [x, g] + ([gamma] if gamma is not None else [])
    return ttnn.generic_op(ins + [out], pd)


def _cores(x, device):
    rows = math.prod(int(d) for d in x.padded_shape) // (int(x.shape[-1]) * _TILE)
    return core_split.split_work_to_cores(device.compute_with_storage_grid_size(), rows, 0)[0]


def layer_norm_bw_weights(x, g, gamma, eps, config, *, center: bool = True, do_beta: bool | None = None):
    """``(dx, dgamma, dbeta)`` of ``layer_norm(x) * gamma + beta`` (or RMSNorm when ``center=False``,
    ``dbeta=None`` when ``do_beta=False``) for cotangent g. dx in the dtype `layer_norm_bw` returns;
    dgamma and dbeta float32 of shape [1, K] (the caller reshapes to its weight), each the device sum
    over rows of this kernel's per-core float32 partials."""
    device = x.device()
    K = int(x.shape[-1])
    if do_beta is None:
        do_beta = center
    out_dtype = ttnn.float32 if g.dtype == ttnn.float32 else ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(x.shape, out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    n_cores = _cores(x, device)
    nparts = 2 if do_beta else 1
    parts = [ttnn.allocate_tensor_on_device(ttnn.Shape([n_cores, 1, K]), ttnn.float32, ttnn.TILE_LAYOUT, device,
                                            ttnn.DRAM_MEMORY_CONFIG) for _ in range(nparts)]
    key = ("w", bool(center), bool(do_beta), device.id(), tuple(int(d) for d in x.padded_shape), x.dtype, g.dtype,
           None if gamma is None else gamma.dtype, float(eps), x.memory_config().buffer_type,
           g.memory_config().buffer_type,
           None if gamma is None else gamma.memory_config().buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(x, g, gamma, out, eps, device, parts, center=center, do_beta=do_beta)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [x.buffer_address(), g.buffer_address(),
                                  gamma.buffer_address() if gamma is not None else 0]
    writer.common_runtime_args = [out.buffer_address(), parts[0].buffer_address(),
                                  parts[1].buffer_address() if do_beta else 0]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    REACH["served: weights" if center else "served: rms_weights"] += 1
    ins = [x, g] + ([gamma] if gamma is not None else [])
    ttnn.generic_op(ins + [out] + parts, pd)  # returns the LAST io tensor (a partial), not dx
    dx = out
    from . import lead_sum as _ls
    red = []
    for t in parts:
        if n_cores == 1:
            red.append(ttnn.reshape(t, [1, K]))
        else:
            s = _ls.lead_sum(t)
            ttnn.deallocate(t)
            red.append(ttnn.reshape(s, [1, K]))
    return dx, red[0], (red[1] if do_beta else None)
