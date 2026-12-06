"""Single-pass fused Blackhole C++ kernels for RFD4 optimizer updates (AdamW + Muon + EMA + sq_norm).

Eliminates multi-op DRAM round-trips and MeshTrace dispatch bloat in ``DeviceOptimizer`` and
``SPMDZero1Step._try_traced_opt_body``:

- :func:`adamw_ema_fused`: single-pass in-place fp32 AdamW + optional EMA + optional bit-exact RNE
  bf16 shadow (reads each tile once, writes updated tiles once: ~5.5x less DRAM traffic and 22x
  fewer ops than unfused ``ttnn`` AdamW + EMA).
- :func:`muon_ema_fused`: single-pass in-place fp32 Muon master update + optional EMA + optional
  bit-exact RNE bf16 shadow in one DEST acquire.
- :func:`muon_momentum_fused`: single-pass in-place fp32 Muon momentum + Nesterov pre-NS update
  (collapses 7 ops + 4 intermediates into 1 kernel).
- :func:`sq_norm_fused`: single-pass exact IEEE fp32 sum-of-squares (global ``[1, 1, 1]`` or
  per-slice ``[k, 1, 1]``) with exact tail masking on non-32-aligned shapes and zero TF32
  truncation (replaces the 15-op split-bf16 matmul reduction in ``_sum_sq_last2_exact_f32``).

All kernels use full Blackhole compute core grids (e.g. 13x10 = 130 cores), 32-bit fp32 DEST
(``UnpackToDestFp32`` + SFPU), ``genq`` compact work splits where applicable, and cached
``ProgramDescriptor``s. Dynamic per-step scalars can be passed either as Python floats (eager) or
via a ``[S, 1, 1]`` fp32 TILE device tensor (``scalars=...``) for ``MeshTrace`` replay.

Zero ``ttnn`` import at module load (preserves ``tests/test_training_opt_in.py``).
"""
from __future__ import annotations

import math
import struct
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

__all__ = [
    "KERNEL_DIR",
    "STATS",
    "adamw_ema_eligible",
    "adamw_ema_fused",
    "adamw_ema_ref",
    "clear_cache",
    "gather_pack_tiles_f32",
    "muon_ema_eligible",
    "muon_ema_fused",
    "muon_ema_ref",
    "muon_momentum_eligible",
    "muon_momentum_fused",
    "muon_momentum_ref",
    "scatter_unpack_tiles_f32",
    "sq_norm_eligible",
    "sq_norm_fused",
    "sq_norm_ref",
    "tile_pack_unpack_eligible",
    "tree_reduce_dim1_eligible",
    "tree_reduce_dim1_f32",
    "tree_reduce_dim1_ref",
]

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_opt_fused"

TILE = 32
_NUM_CBS = 64
_F32_TILE_BYTES = TILE * TILE * 4   # 4096 B
_BF16_TILE_BYTES = TILE * TILE * 2  # 2048 B
_GRAN = 4                           # 4 tiles per reader/writer burst, depth 2*GRAN double-buffered

_CACHE: Dict[tuple, dict] = {}
_SPLIT_CACHE: Dict[tuple, tuple] = {}
_ADDR_WRITE_MODE: Optional[str] = None

STATS: Dict[str, int] = {
    "adamw_ema": 0,
    "muon_ema": 0,
    "muon_momentum": 0,
    "sq_norm": 0,
    "tree_reduce_dim1": 0,
    "gather_pack_tiles": 0,
    "scatter_unpack_tiles": 0,
}


def clear_cache() -> None:
    """Clear cached ``ProgramDescriptor`` entries (e.g. after closing/reopening a device)."""
    _CACHE.clear()
    _SPLIT_CACHE.clear()


def _f32_bits(val: float) -> int:
    """IEEE-754 float32 bit pattern as unsigned 32-bit int."""
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _dev_key(device) -> tuple:
    try:
        if hasattr(device, "get_device_ids"):
            return ("mesh", tuple(int(x) for x in device.get_device_ids()))
        if hasattr(device, "id"):
            return ("dev", int(device.id()))
    except Exception:
        pass
    return ("obj", id(device))


def _shape_list(t) -> List[int]:
    return [int(d) for d in t.shape]


def _tile_dims(shape: Sequence[int]) -> Tuple[int, int, int, int, int]:
    """Return ``(K, Ht, Wt, rem_h, rem_w)`` for TILE-layout tensor of logical ``shape``."""
    dims = [int(d) for d in shape]
    if len(dims) == 0:
        return (1, 1, 1, 1, 1)
    if len(dims) == 1:
        h, w, k = 1, dims[0], 1
    else:
        h, w = dims[-2], dims[-1]
        k = 1
        for d in dims[:-2]:
            k *= d
    ht = (h + TILE - 1) // TILE
    wt = (w + TILE - 1) // TILE
    rem_h = h - (ht - 1) * TILE if h > 0 else 0
    rem_w = w - (wt - 1) * TILE if w > 0 else 0
    return (k, ht, wt, rem_h, rem_w)


def _tile_count(t) -> int:
    k, ht, wt, _, _ = _tile_dims(_shape_list(t))
    return k * ht * wt


def _is_interleaved_tile(t, expected_dtype) -> bool:
    import ttnn

    if t is None or getattr(t, "dtype", None) != expected_dtype or getattr(t, "layout", None) != ttnn.TILE_LAYOUT:
        return False
    mc_fn = getattr(t, "memory_config", None)
    tml = getattr(ttnn, "TensorMemoryLayout", None)
    if mc_fn is None or tml is None:
        return False
    return mc_fn().memory_layout == tml.INTERLEAVED


def _split_plan(device, units: int):
    from .. import core_split

    g = device.compute_with_storage_grid_size()
    key = (_dev_key(device), int(g.x), int(g.y), int(units))
    hit = _SPLIT_CACHE.get(key)
    if hit is None:
        hit = core_split.split_work_to_cores(g, int(units), 0)
        _SPLIT_CACHE[key] = hit
    return hit


def _make_cb(idx: int, depth: int, dtype, core_grid):
    import ttnn

    tile_bytes = _F32_TILE_BYTES if dtype == ttnn.float32 else _BF16_TILE_BYTES
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
    return ttnn.CBDescriptor(
        total_size=depth * tile_bytes,
        core_ranges=core_grid,
        format_descriptors=[fmt],
    )


def _fp32_compute_cfg(fp32_cbs: Sequence[int]):
    import ttnn

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    for cb in fp32_cbs:
        modes[cb] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    return cfg


def _assign_work(device, num_tiles: int):
    import ttnn
    from .. import genq

    num_cores, core_grid, cg1, cg2, work1, work2 = _split_plan(device, num_tiles)
    assign: Dict[Tuple[int, int], Tuple[int, int]] = {}
    placed = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    assign[(cx, cy)] = (placed, per_core)
                    placed += per_core
    assert len(assign) == num_cores and placed == num_tiles, (len(assign), num_cores, placed, num_tiles)

    plan_ct = genq.compact_plan(assign, core_grid) if genq.compact() else None
    genq_ct = [1] + plan_ct if plan_ct is not None else [0] * 8

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if plan_ct is None:
        for (cx, cy), (fst, per_core) in assign.items():
            reader_rt[cx][cy] = [fst, per_core]
            compute_rt[cx][cy] = [per_core]
            writer_rt[cx][cy] = [fst, per_core]
    return core_grid, genq_ct, reader_rt, compute_rt, writer_rt


def _probe_addr_mode(pd) -> str:
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        old = list(pd.kernels[0].common_runtime_args)
        probe = 0xABCD1234
        test = list(old)
        test[0] = probe
        pd.kernels[0].common_runtime_args = test
        _ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = old
    return _ADDR_WRITE_MODE


def _dispatch_entry(entry: dict, common_r: list, common_w: list, common_c: Optional[list], io_tensors: list):
    import ttnn

    if _ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
        if common_c is not None:
            pd.kernels[2].common_runtime_args = common_c
    else:
        kernels = entry["kernels"]
        kernels[0].common_runtime_args = common_r
        kernels[1].common_runtime_args = common_w
        if common_c is not None:
            kernels[2].common_runtime_args = common_c
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=kernels,
            semaphores=entry["sems"],
            cbs=entry["cbs"],
        )
    ttnn.generic_op(io_tensors, pd)


# ---------------------------------------------------------------------------
# 1. Fused AdamW + EMA (+ optional bf16 shadow)
# ---------------------------------------------------------------------------

def adamw_ema_eligible(p, g, m, v, ema=None, bf16_shadow=None, scalars=None) -> bool:
    """Return True iff all operands meet the fused AdamW + EMA kernel contract."""
    import ttnn

    for t in (p, g, m, v):
        if not _is_interleaved_tile(t, ttnn.float32):
            return False
    nt = _tile_count(p)
    if nt <= 0:
        return False
    for t in (g, m, v):
        if _tile_count(t) != nt:
            return False
    if ema is not None:
        if not _is_interleaved_tile(ema, ttnn.float32) or _tile_count(ema) != nt:
            return False
    if bf16_shadow is not None:
        if not _is_interleaved_tile(bf16_shadow, ttnn.bfloat16) or _tile_count(bf16_shadow) != nt:
            return False
    if scalars is not None:
        if not _is_interleaved_tile(scalars, ttnn.float32):
            return False
    return True


def _build_adamw_ema(
    p, g, m, v, ema, bf16_shadow, scalars,
    device, has_ema: bool, has_bf16: bool, has_wd: bool, has_grad_scale: bool,
    use_scalar_tensor: bool, sc_idx: Tuple[int, int, int, int],
) -> dict:
    import ttnn

    num_tiles = _tile_count(p)
    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_work(device, num_tiles)

    gran = _GRAN
    cbs = [
        _make_cb(0, 2 * gran, ttnn.float32, core_grid),
        _make_cb(1, 2 * gran, ttnn.float32, core_grid),
        _make_cb(2, 2 * gran, ttnn.float32, core_grid),
        _make_cb(3, 2 * gran, ttnn.float32, core_grid),
        _make_cb(16, 2 * gran, ttnn.float32, core_grid),
        _make_cb(17, 2 * gran, ttnn.float32, core_grid),
        _make_cb(18, 2 * gran, ttnn.float32, core_grid),
    ]
    fp32_in_cbs = [0, 1, 2, 3]
    if has_ema:
        cbs.append(_make_cb(4, 2 * gran, ttnn.float32, core_grid))
        cbs.append(_make_cb(19, 2 * gran, ttnn.float32, core_grid))
        fp32_in_cbs.append(4)
    if use_scalar_tensor:
        cbs.append(_make_cb(5, 4, ttnn.float32, core_grid))
        fp32_in_cbs.append(5)
    if has_ema or has_bf16:
        cbs.append(_make_cb(6, 2 * gran, ttnn.float32, core_grid))
        fp32_in_cbs.append(6)
    if has_bf16:
        cbs.append(_make_cb(20, 2 * gran, ttnn.bfloat16, core_grid))

    ema_t = ema if has_ema else p
    bf16_t = bf16_shadow if has_bf16 else p
    sc_t = scalars if use_scalar_tensor else p

    reader_ct = [gran, int(has_ema), int(use_scalar_tensor), sc_idx[0], sc_idx[1], sc_idx[2], sc_idx[3]]
    for t in (p, g, m, v, ema_t, sc_t):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_ct.extend(genq_ct)

    writer_ct = [gran, int(has_ema), int(has_bf16)]
    for t in (p, m, v, ema_t, bf16_t):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct.extend(genq_ct)

    compute_ct = [
        gran,
        int(has_ema),
        int(has_bf16),
        int(has_wd),
        int(has_grad_scale),
        int(use_scalar_tensor),
    ] + genq_ct

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_adamw_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * 6,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_adamw_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * 5,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_adamw_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        common_runtime_args=[0] * 11,
        config=_fp32_compute_cfg(fp32_in_cbs),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": []}


def adamw_ema_fused(
    p,
    g,
    m,
    v,
    ema=None,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    wd: float = 0.0,
    ema_decay: float = 0.999,
    grad_scale: float = 1.0,
    *,
    bc1: Optional[float] = None,
    bc2: Optional[float] = None,
    step: Optional[int] = None,
    bf16_shadow=None,
    scalars=None,
    scalar_indices: Optional[Tuple[int, int, int, int]] = None,
):
    """Single-pass in-place fp32 AdamW + optional EMA + optional bf16 shadow cast on Blackhole.

    Updates ``p``, ``m``, ``v`` (and ``ema``, ``bf16_shadow`` if provided) in place and returns ``p``:
      ``g_eff = g * grad_scale``
      ``m = beta1 * m + (1 - beta1) * g_eff``
      ``v = beta2 * v + (1 - beta2) * g_eff^2``
      ``p = p - lr * ((m / bc1) / (sqrt(v / bc2) + eps) + wd * p)``
      ``ema = ema + (1 - ema_decay) * (p - ema)``           (if ``ema is not None``)
      ``bf16_shadow = round_rne_bf16(p)``                    (if ``bf16_shadow is not None``)

    If ``step`` is given (1-indexed), ``bc1 = 1 - beta1**step`` and ``bc2 = 1 - beta2**step``.
    If neither ``step`` nor ``bc1``/``bc2`` is given, ``bc1 = bc2 = 1.0``.
    For ``MeshTrace`` replay, pass ``scalars`` (a ``[S, 1, 1]`` fp32 TILE device tensor) and
    ``scalar_indices=(clip_idx, inv_bc1_idx, inv_bc2_idx, lr_idx)`` (default ``(2, 3, 4, 5)``
    matching ``SPMDZero1Step._try_traced_opt_body``'s ``scalars_dev`` layout).
    """
    from .. import genq

    if not adamw_ema_eligible(p, g, m, v, ema=ema, bf16_shadow=bf16_shadow, scalars=scalars):
        raise ValueError("adamw_ema_fused: operands must be matching fp32 TILE INTERLEAVED tensors")

    if step is not None:
        if step < 1:
            raise ValueError(f"step must be >= 1, got {step}")
        if bc1 is None:
            bc1 = 1.0 - (float(beta1) ** int(step))
        if bc2 is None:
            bc2 = 1.0 - (float(beta2) ** int(step))
    inv_bc1 = 1.0 / float(bc1) if bc1 is not None else 1.0
    inv_bc2 = 1.0 / float(bc2) if bc2 is not None else 1.0

    use_sc = scalars is not None
    sc_idx = tuple(int(x) for x in (scalar_indices if scalar_indices is not None else (2, 3, 4, 5)))
    if use_sc and len(sc_idx) != 4:
        raise ValueError(f"scalar_indices must be a 4-tuple (clip, inv_bc1, inv_bc2, lr), got {sc_idx}")

    has_ema = ema is not None
    has_bf16 = bf16_shadow is not None
    has_wd = float(wd) != 0.0
    has_grad_scale = (float(grad_scale) != 1.0) and (not use_sc)

    device = p.device()
    cg = device.compute_with_storage_grid_size()
    key = (
        "adamw_ema",
        _dev_key(device),
        _tile_count(p),
        int(cg.x),
        int(cg.y),
        p.memory_config().buffer_type,
        g.memory_config().buffer_type,
        m.memory_config().buffer_type,
        v.memory_config().buffer_type,
        ema.memory_config().buffer_type if has_ema else None,
        bf16_shadow.memory_config().buffer_type if has_bf16 else None,
        scalars.memory_config().buffer_type if use_sc else None,
        has_ema,
        has_bf16,
        has_wd,
        has_grad_scale,
        use_sc,
        sc_idx if use_sc else (),
        genq.compact(),
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_adamw_ema(
            p, g, m, v, ema, bf16_shadow, scalars,
            device, has_ema, has_bf16, has_wd, has_grad_scale, use_sc, sc_idx,
        )

    ema_addr = ema.buffer_address() if has_ema else 0
    bf16_addr = bf16_shadow.buffer_address() if has_bf16 else 0
    sc_addr = scalars.buffer_address() if use_sc else 0

    common_r = [p.buffer_address(), g.buffer_address(), m.buffer_address(), v.buffer_address(), ema_addr, sc_addr]
    common_w = [p.buffer_address(), m.buffer_address(), v.buffer_address(), ema_addr, bf16_addr]
    common_c = [
        _f32_bits(lr),
        _f32_bits(beta1),
        _f32_bits(1.0 - float(beta1)),
        _f32_bits(beta2),
        _f32_bits(1.0 - float(beta2)),
        _f32_bits(eps),
        _f32_bits(inv_bc1),
        _f32_bits(inv_bc2),
        _f32_bits(wd),
        _f32_bits(1.0 - float(ema_decay)),
        _f32_bits(grad_scale),
    ]
    io = [p, g, m, v]
    if has_ema:
        io.append(ema)
    if has_bf16:
        io.append(bf16_shadow)
    if use_sc:
        io.append(scalars)
    _dispatch_entry(entry, common_r, common_w, common_c, io)
    STATS["adamw_ema"] += 1
    return p


# ---------------------------------------------------------------------------
# 2. Fused Muon + EMA (+ optional bf16 shadow)
# ---------------------------------------------------------------------------

def muon_ema_eligible(p, u, ema=None, bf16_shadow=None, scalars=None) -> bool:
    """Return True iff all operands meet the fused Muon + EMA kernel contract."""
    import ttnn

    for t in (p, u):
        if not _is_interleaved_tile(t, ttnn.float32):
            return False
    nt = _tile_count(p)
    if nt <= 0 or _tile_count(u) != nt:
        return False
    if ema is not None:
        if not _is_interleaved_tile(ema, ttnn.float32) or _tile_count(ema) != nt:
            return False
    if bf16_shadow is not None:
        if not _is_interleaved_tile(bf16_shadow, ttnn.bfloat16) or _tile_count(bf16_shadow) != nt:
            return False
    if scalars is not None:
        if not _is_interleaved_tile(scalars, ttnn.float32):
            return False
    return True


def _build_muon_ema(
    p, u, ema, bf16_shadow, scalars,
    device, has_ema: bool, has_bf16: bool, has_wd: bool,
    use_scalar_tensor: bool, sc_idx: Tuple[int, int],
) -> dict:
    import ttnn

    num_tiles = _tile_count(p)
    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_work(device, num_tiles)

    gran = _GRAN
    cbs = [
        _make_cb(0, 2 * gran, ttnn.float32, core_grid),
        _make_cb(1, 2 * gran, ttnn.float32, core_grid),
        _make_cb(16, 2 * gran, ttnn.float32, core_grid),
    ]
    fp32_in_cbs = [0, 1]
    if has_ema:
        cbs.append(_make_cb(2, 2 * gran, ttnn.float32, core_grid))
        cbs.append(_make_cb(17, 2 * gran, ttnn.float32, core_grid))
        fp32_in_cbs.append(2)
    if use_scalar_tensor:
        cbs.append(_make_cb(3, 2, ttnn.float32, core_grid))
        fp32_in_cbs.append(3)
    if has_bf16:
        cbs.append(_make_cb(18, 2 * gran, ttnn.bfloat16, core_grid))

    ema_t = ema if has_ema else p
    bf16_t = bf16_shadow if has_bf16 else p
    sc_t = scalars if use_scalar_tensor else p

    reader_ct = [gran, int(has_ema), int(use_scalar_tensor), sc_idx[0], sc_idx[1]]
    for t in (p, u, ema_t, sc_t):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_ct.extend(genq_ct)

    writer_ct = [gran, int(has_ema), int(has_bf16)]
    for t in (p, ema_t, bf16_t):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct.extend(genq_ct)

    compute_ct = [gran, int(has_ema), int(has_bf16), int(has_wd), int(use_scalar_tensor)] + genq_ct

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_muon_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * 4,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_muon_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * 3,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_muon_ema.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        common_runtime_args=[0] * 3,
        config=_fp32_compute_cfg(fp32_in_cbs),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": []}


def muon_ema_fused(
    p,
    u,
    ema=None,
    lr: float = 1e-4,
    wd: float = 0.1,
    ema_decay: float = 0.999,
    *,
    lr_ratio: float = 1.0,
    bf16_shadow=None,
    scalars=None,
    scalar_indices: Optional[Tuple[int, int]] = None,
):
    """Single-pass in-place fp32 Muon master update + optional EMA + optional bf16 shadow.

    Computes in one DEST acquire:
      ``p = p * (1 - lr * wd) - (lr * lr_ratio) * u``
      ``ema = ema + (1 - ema_decay) * (p - ema)``           (if ``ema is not None``)
      ``bf16_shadow = round_rne_bf16(p)``                    (if ``bf16_shadow is not None``)

    For ``MeshTrace`` replay, pass ``scalars`` (``[S, 1, 1]`` fp32 TILE) and
    ``scalar_indices=(decay_muon_idx, step_scale_idx)`` where ``scalars[decay_muon_idx] = 1 - lr*wd``
    and ``scalars[step_scale_idx] = -lr * ratio``.
    """
    from .. import genq

    if not muon_ema_eligible(p, u, ema=ema, bf16_shadow=bf16_shadow, scalars=scalars):
        raise ValueError("muon_ema_fused: operands must be matching fp32 TILE INTERLEAVED tensors")

    use_sc = scalars is not None
    sc_idx = tuple(int(x) for x in (scalar_indices if scalar_indices is not None else (1, 7)))
    if use_sc and len(sc_idx) != 2:
        raise ValueError(f"scalar_indices must be a 2-tuple (decay_idx, step_scale_idx), got {sc_idx}")

    has_ema = ema is not None
    has_bf16 = bf16_shadow is not None
    decay_scale = 1.0 - float(lr) * float(wd)
    step_scale = -float(lr) * float(lr_ratio)
    has_wd = (decay_scale != 1.0) and (not use_sc)

    device = p.device()
    cg = device.compute_with_storage_grid_size()
    key = (
        "muon_ema",
        _dev_key(device),
        _tile_count(p),
        int(cg.x),
        int(cg.y),
        p.memory_config().buffer_type,
        u.memory_config().buffer_type,
        ema.memory_config().buffer_type if has_ema else None,
        bf16_shadow.memory_config().buffer_type if has_bf16 else None,
        scalars.memory_config().buffer_type if use_sc else None,
        has_ema,
        has_bf16,
        has_wd,
        use_sc,
        sc_idx if use_sc else (),
        genq.compact(),
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_muon_ema(
            p, u, ema, bf16_shadow, scalars,
            device, has_ema, has_bf16, has_wd, use_sc, sc_idx,
        )

    ema_addr = ema.buffer_address() if has_ema else 0
    bf16_addr = bf16_shadow.buffer_address() if has_bf16 else 0
    sc_addr = scalars.buffer_address() if use_sc else 0

    common_r = [p.buffer_address(), u.buffer_address(), ema_addr, sc_addr]
    common_w = [p.buffer_address(), ema_addr, bf16_addr]
    common_c = [_f32_bits(decay_scale), _f32_bits(step_scale), _f32_bits(1.0 - float(ema_decay))]
    io = [p, u]
    if has_ema:
        io.append(ema)
    if has_bf16:
        io.append(bf16_shadow)
    if use_sc:
        io.append(scalars)
    _dispatch_entry(entry, common_r, common_w, common_c, io)
    STATS["muon_ema"] += 1
    return p


# ---------------------------------------------------------------------------
# 3. Fused Muon Momentum + Nesterov (pre-Newton-Schulz)
# ---------------------------------------------------------------------------

def muon_momentum_eligible(g, m, u_out=None, scalars=None) -> bool:
    """Return True iff operands meet the fused Muon momentum + Nesterov kernel contract."""
    import ttnn

    for t in (g, m):
        if not _is_interleaved_tile(t, ttnn.float32):
            return False
    nt = _tile_count(g)
    if nt <= 0 or _tile_count(m) != nt:
        return False
    if u_out is not None:
        if not _is_interleaved_tile(u_out, ttnn.float32) or _tile_count(u_out) != nt:
            return False
    if scalars is not None:
        if not _is_interleaved_tile(scalars, ttnn.float32):
            return False
    return True


def _build_muon_momentum(
    g, m, u_out, scalars, device, nesterov: bool, has_grad_scale: bool,
    use_scalar_tensor: bool, clip_idx: int,
) -> dict:
    import ttnn

    num_tiles = _tile_count(g)
    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_work(device, num_tiles)

    gran = _GRAN
    cbs = [
        _make_cb(0, 2 * gran, ttnn.float32, core_grid),
        _make_cb(1, 2 * gran, ttnn.float32, core_grid),
        _make_cb(16, 2 * gran, ttnn.float32, core_grid),
        _make_cb(17, 2 * gran, ttnn.float32, core_grid),
    ]
    fp32_in_cbs = [0, 1]
    if use_scalar_tensor:
        cbs.append(_make_cb(2, 1, ttnn.float32, core_grid))
        fp32_in_cbs.append(2)

    sc_t = scalars if use_scalar_tensor else g
    reader_ct = [gran, int(use_scalar_tensor), int(clip_idx)]
    for t in (g, m, sc_t):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    reader_ct.extend(genq_ct)

    writer_ct = [gran]
    for t in (m, u_out):
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct.extend(genq_ct)

    compute_ct = [gran, int(nesterov), int(has_grad_scale), int(use_scalar_tensor)] + genq_ct

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_muon_mom.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * 3,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_muon_mom.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * 2,
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_muon_mom.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        common_runtime_args=[0] * 2,
        config=_fp32_compute_cfg(fp32_in_cbs),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": []}


def muon_momentum_fused(
    g,
    m,
    u_out=None,
    *,
    momentum: float = 0.95,
    nesterov: bool = True,
    grad_scale: float = 1.0,
    scalars=None,
    clip_idx: int = 0,
):
    """Single-pass fp32 Muon momentum (in-place on ``m``) + Nesterov lookahead ``u_out``.

    Matches ``DeviceOptimizer`` / ``torch.optim.Muon`` op order:
      ``g_eff = g * grad_scale``
      ``m = m + (1 - momentum) * (g_eff - m)``
      ``u_out = m - (1 - momentum) * (m - g_eff)`` (if ``nesterov``, else ``m``)
    """
    import ttnn
    from .. import genq

    if not muon_momentum_eligible(g, m, u_out=u_out, scalars=scalars):
        raise ValueError("muon_momentum_fused: operands must be matching fp32 TILE INTERLEAVED tensors")

    device = g.device()
    if u_out is None:
        u_out = ttnn.allocate_tensor_on_device(
            g.shape, ttnn.float32, ttnn.TILE_LAYOUT, device, g.memory_config()
        )

    use_sc = scalars is not None
    has_grad_scale = (float(grad_scale) != 1.0) and (not use_sc)
    cg = device.compute_with_storage_grid_size()
    key = (
        "muon_mom",
        _dev_key(device),
        _tile_count(g),
        int(cg.x),
        int(cg.y),
        g.memory_config().buffer_type,
        m.memory_config().buffer_type,
        u_out.memory_config().buffer_type,
        scalars.memory_config().buffer_type if use_sc else None,
        bool(nesterov),
        has_grad_scale,
        use_sc,
        int(clip_idx) if use_sc else 0,
        genq.compact(),
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_muon_momentum(
            g, m, u_out, scalars, device, bool(nesterov), has_grad_scale, use_sc, int(clip_idx),
        )

    sc_addr = scalars.buffer_address() if use_sc else 0
    common_r = [g.buffer_address(), m.buffer_address(), sc_addr]
    common_w = [m.buffer_address(), u_out.buffer_address()]
    common_c = [_f32_bits(1.0 - float(momentum)), _f32_bits(grad_scale)]
    io = [g, m, u_out]
    if use_sc:
        io.append(scalars)
    _dispatch_entry(entry, common_r, common_w, common_c, io)
    STATS["muon_momentum"] += 1
    return u_out


# ---------------------------------------------------------------------------
# 4. Exact IEEE fp32 single-pass sum-of-squares (sq_norm_fused)
# ---------------------------------------------------------------------------

def sq_norm_eligible(g) -> bool:
    """Return True iff ``g`` is a non-empty fp32 TILE INTERLEAVED tensor."""
    import ttnn

    if not _is_interleaved_tile(g, ttnn.float32):
        return False
    return _tile_count(g) > 0


def _plan_sq_norm_cores(gx: int, gy: int, k_out: int, tiles_per_out: int):
    """Pure-Python work assignment for ``sq_norm_fused`` (unit-testable on CPU).

    Returns ``(used_cores, peers, assignments)`` where ``assignments`` is a list of tuples
    ``(cx, cy, n_groups, first_tile, tiles_per_group, first_out_page, peer_idx, leader_cx, leader_cy)``.
    """
    max_cores = gx * gy
    coords = [(cx, cy) for cy in range(gy) for cx in range(gx)]
    assignments = []

    if k_out >= max_cores or tiles_per_out == 1:
        # Case 1: peers = 1; each core reduces >=1 whole output slice directly to DRAM.
        used = min(k_out, max_cores)
        base = k_out // used
        rem = k_out % used
        s_off = 0
        for idx in range(used):
            ng = base + (1 if idx < rem else 0)
            cx, cy = coords[idx]
            assignments.append((cx, cy, ng, s_off * tiles_per_out, tiles_per_out, s_off, 0, cx, cy))
            s_off += ng
        return used, 1, assignments

    # Case 2: each of k_out slices gets `peers = min(tiles_per_out, max_cores // k_out)` cores.
    peers = max(1, min(tiles_per_out, max_cores // k_out))
    used = k_out * peers
    core_i = 0
    for s in range(k_out):
        base_tile = s * tiles_per_out
        q = tiles_per_out // peers
        r = tiles_per_out % peers
        lx, ly = coords[core_i]
        t_off = 0
        for p in range(peers):
            nt = q + (1 if p < r else 0)
            cx, cy = coords[core_i]
            assignments.append((cx, cy, 1, base_tile + t_off, nt, s, p, lx, ly))
            t_off += nt
            core_i += 1
    return used, peers, assignments


def _core_range_set_for_count(gx: int, gy: int, used: int):
    import ttnn

    assert 1 <= used <= gx * gy
    full_rows = used // gx
    rem_cols = used % gx
    ranges = []
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem_cols > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem_cols - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _build_sq_norm(g, out, device, k_out: int, ht: int, wt: int, rem_h: int, rem_w: int, tiles_per_out: int) -> dict:
    import ttnn

    cg = device.compute_with_storage_grid_size()
    gx, gy = int(cg.x), int(cg.y)
    used, peers, assignments = _plan_sq_norm_cores(gx, gy, k_out, tiles_per_out)
    core_grid = _core_range_set_for_count(gx, gy, used)

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    noc_cache: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for cx, cy, ng, first_tile, tpg, first_out, peer_idx, lx, ly in assignments:
        l_noc = noc_cache.get((lx, ly))
        if l_noc is None:
            nc = device.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))
            l_noc = noc_cache[(lx, ly)] = (int(nc.x), int(nc.y))
        reader_rt[cx][cy] = [ng, first_tile, tpg]
        compute_rt[cx][cy] = [ng, tpg]
        writer_rt[cx][cy] = [ng, first_out, peers, peer_idx, l_noc[0], l_noc[1]]

    gran = _GRAN
    cbs = [
        _make_cb(0, 2 * gran, ttnn.float32, core_grid),
        _make_cb(16, 2, ttnn.float32, core_grid),
        _make_cb(17, 1, ttnn.float32, core_grid),  # L1 gather scratch (identical base across cores)
        _make_cb(18, 1, ttnn.float32, core_grid),  # formatted [1, 1, 1] output tile buffer
    ]
    sem_id = 0
    sems = [ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=core_grid, initial_value=0)]

    reader_ct = [gran, ht, wt, rem_h, rem_w] + list(ttnn.TensorAccessorArgs(g).get_compile_time_args())
    writer_ct = [sem_id] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    compute_ct = [gran]

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_sq_norm.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_sq_norm.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_sq_norm.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        config=_fp32_compute_cfg([0]),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": sems}


def sq_norm_fused(g, *, per_slice: bool = False, out=None):
    """Exact IEEE fp32 single-pass sum of squares of ``g`` across all Blackhole compute cores.

    - ``per_slice=False`` (default): returns a ``[1, 1, 1]`` fp32 TILE tensor holding total ``sum(g^2)``.
    - ``per_slice=True``: reduces the last two dimensions of ``g`` (shape ``[K, H, W]`` or 1D/2D)
      into a ``[K, 1, 1]`` fp32 TILE tensor (drop-in replacement for ``_sum_sq_last2_exact_f32``).

    Masks padded tile tails on non-32-aligned shapes to exact 0.0 and accumulates in full 32-bit
    fp32 DEST + fp64 scalar final reduction (zero TF32 truncation).
    """
    import ttnn

    if not sq_norm_eligible(g):
        raise ValueError("sq_norm_fused: input must be a non-empty fp32 TILE INTERLEAVED tensor")

    k, ht, wt, rem_h, rem_w = _tile_dims(_shape_list(g))
    k_out = k if per_slice else 1
    tiles_per_out = (ht * wt) if per_slice else (k * ht * wt)

    device = g.device()
    out_shape = ttnn.Shape([k_out, 1, 1])
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            out_shape, ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
        )

    cg = device.compute_with_storage_grid_size()
    key = (
        "sq_norm",
        _dev_key(device),
        k_out,
        ht,
        wt,
        rem_h,
        rem_w,
        tiles_per_out,
        int(cg.x),
        int(cg.y),
        g.memory_config().buffer_type,
        out.memory_config().buffer_type,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_sq_norm(g, out, device, k_out, ht, wt, rem_h, rem_w, tiles_per_out)

    _dispatch_entry(entry, [g.buffer_address()], [out.buffer_address()], None, [g, out])
    STATS["sq_norm"] += 1
    return out


# ---------------------------------------------------------------------------
# 5. Exact IEEE fp32 dim-1 binary-tree reduction (tree_reduce_dim1_f32)
# ---------------------------------------------------------------------------

def tree_reduce_dim1_eligible(x) -> bool:
    """Return True iff ``x`` is a 4D ``[1, N, R, C]`` fp32 TILE INTERLEAVED tensor with ``N in {2, 4, 8}``."""
    import ttnn

    if not _is_interleaved_tile(x, ttnn.float32):
        return False
    shp = _shape_list(x)
    if len(shp) != 4 or shp[0] != 1 or shp[1] not in (2, 4, 8):
        return False
    return shp[2] > 0 and shp[3] > 0 and (shp[2] % TILE == 0) and (shp[3] % TILE == 0)


def _build_tree_reduce_dim1(
    x, out, device, n_slices: int, tiles_per_slice: int, has_scale: bool
) -> dict:
    import ttnn

    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_work(device, tiles_per_slice)
    gran = 8
    cbs = [
        _make_cb(0, 2 * n_slices, ttnn.float32, core_grid),
        _make_cb(16, 2 * gran, ttnn.float32, core_grid),
    ]
    reader_ct = [n_slices, tiles_per_slice] + list(ttnn.TensorAccessorArgs(x).get_compile_time_args()) + genq_ct
    writer_ct = [gran] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args()) + genq_ct
    compute_ct = [n_slices, int(has_scale)] + genq_ct

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_tree_reduce_dim1.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_tree_reduce_dim1.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_tree_reduce_dim1.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=compute_ct,
        runtime_args=compute_rt,
        common_runtime_args=[0] if has_scale else [],
        config=_fp32_compute_cfg([0]),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs, "sems": []}


def tree_reduce_dim1_f32(x, out=None, *, scale: float = 1.0):
    """Exact 0.0-ULP IEEE fp32 halving-tree sum along dim 1 of ``[1, N, R, C]`` -> ``[1, 1, R, C]``.

    Matches ``tt_bio.train.ccl._tree_reduce_dim_tt(x, dim=1, n_slices=N)`` bit-for-bit in a single
    DRAM pass across all Blackhole compute cores (for ``N in {2, 4, 8}``), with optional fused
    fp32 scalar multiply ``scale`` (0.0 ULP vs separate ``ttnn.multiply``).
    """
    import ttnn
    from .. import genq

    if not tree_reduce_dim1_eligible(x):
        raise ValueError("tree_reduce_dim1_f32: input must be [1, {2,4,8}, R, C] tile-aligned fp32 INTERLEAVED")

    _, n_slices, r, c = _shape_list(x)
    tiles_per_slice = (r // TILE) * (c // TILE)
    has_scale = float(scale) != 1.0
    device = x.device()
    if out is None:
        out = ttnn.allocate_tensor_on_device(
            ttnn.Shape([1, 1, r, c]), ttnn.float32, ttnn.TILE_LAYOUT, device, x.memory_config()
        )

    cg = device.compute_with_storage_grid_size()
    key = (
        "tree_reduce_dim1",
        _dev_key(device),
        n_slices,
        tiles_per_slice,
        has_scale,
        int(cg.x),
        int(cg.y),
        x.memory_config().buffer_type,
        out.memory_config().buffer_type,
        genq.compact(),
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_tree_reduce_dim1(
            x, out, device, n_slices, tiles_per_slice, has_scale
        )

    common_c = [_f32_bits(scale)] if has_scale else None
    _dispatch_entry(entry, [x.buffer_address()], [out.buffer_address()], common_c, [x, out])
    STATS["tree_reduce_dim1"] += 1
    return out


# ---------------------------------------------------------------------------
# 6. Pure-dataflow bit-exact tile gather/scatter (gather_pack / scatter_unpack)
# ---------------------------------------------------------------------------

_PACK_MAX_SEGS_COMPACT = 64
_PACK_MAX_SEGS_COMPACT_NO_TOFF = 96
_PACK_MAX_SEGS_WIDE = 32
_PACK_MAX_SEGS_WIDE_TOFF = 48
_PACK_GRAN = 8


def _is_dram_interleaved_f32_tile(t) -> bool:
    import ttnn

    if not _is_interleaved_tile(t, ttnn.float32):
        return False
    return t.memory_config().buffer_type == ttnn.BufferType.DRAM


def tile_pack_unpack_eligible(packed, tensors: Sequence[object]) -> bool:
    """Return True iff ``packed`` and all non-None ``tensors`` are DRAM INTERLEAVED fp32 TILE."""
    if not _is_dram_interleaved_f32_tile(packed):
        return False
    for t in tensors:
        if t is not None and not _is_dram_interleaved_f32_tile(t):
            return False
    return True


def _build_tile_pack_unpack(
    packed,
    device,
    is_scatter: bool,
    total_tiles: int,
    num_segs: int,
    compact_meta: bool,
    has_tensor_off: bool,
) -> dict:
    import ttnn

    core_grid, genq_ct, reader_rt, _compute_rt, writer_rt = _assign_work(device, total_tiles)
    gran = _PACK_GRAN
    cbs = [_make_cb(0, 2 * gran, ttnn.float32, core_grid)]
    acc_ct = list(ttnn.TensorAccessorArgs(packed).get_compile_time_args())
    if compact_meta:
        n_common = 1 + (3 if has_tensor_off else 2) * num_segs
    else:
        n_common = 1 + (4 if has_tensor_off else 3) * num_segs

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "tile_pack_unpack.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[0, int(is_scatter), gran, num_segs, int(compact_meta), int(has_tensor_off)] + acc_ct + genq_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * n_common,
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "tile_pack_unpack.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[1, int(is_scatter), gran, num_segs, int(compact_meta), int(has_tensor_off)] + acc_ct + genq_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * n_common,
        config=ttnn.WriterConfigDescriptor(),
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer], semaphores=[], cbs=cbs)
    _probe_addr_mode(pd)
    return {"pd": pd, "kernels": [reader, writer], "cbs": cbs, "sems": []}


def _run_tile_pack_unpack(
    packed,
    entries: Sequence[Tuple],
    *,
    is_scatter: bool,
) -> None:
    import ttnn
    from .. import genq

    clean = []
    has_tensor_off = False
    for e in entries:
        if len(e) == 3:
            t, off, nt = e
            toff = 0
        else:
            t, off, nt, toff = e
        nt_i = int(nt)
        if nt_i <= 0:
            continue
        toff_i = int(toff)
        if toff_i != 0:
            has_tensor_off = True
        clean.append((t, int(off), nt_i, toff_i))
    if not clean:
        return
    device = packed.device()
    cg = device.compute_with_storage_grid_size()
    acc_ct = tuple(ttnn.TensorAccessorArgs(packed).get_compile_time_args())
    packed_addr = int(packed.buffer_address())
    compact_meta = all(off < (1 << 18) and nt < (1 << 14) for _, off, nt, _ in clean)
    if compact_meta:
        max_segs = _PACK_MAX_SEGS_COMPACT if has_tensor_off else _PACK_MAX_SEGS_COMPACT_NO_TOFF
    else:
        max_segs = _PACK_MAX_SEGS_WIDE_TOFF if has_tensor_off else _PACK_MAX_SEGS_WIDE

    for start in range(0, len(clean), max_segs):
        batch = clean[start:start + max_segs]
        num_segs = len(batch)
        total_tiles = sum(nt for _, _, nt, _ in batch)
        key = (
            "tile_pack_unpack",
            _dev_key(device),
            bool(is_scatter),
            total_tiles,
            num_segs,
            compact_meta,
            has_tensor_off,
            int(cg.x),
            int(cg.y),
            acc_ct,
            genq.compact(),
        )
        entry = _CACHE.get(key)
        if entry is None:
            entry = _CACHE[key] = _build_tile_pack_unpack(
                packed, device, bool(is_scatter), total_tiles, num_segs, compact_meta, has_tensor_off
            )
        common = [packed_addr]
        common.extend(int(t.buffer_address()) if t is not None else 0 for t, _, _, _ in batch)
        if compact_meta:
            for _, off, nt, _ in batch:
                common.append((off << 14) | nt)
            if has_tensor_off:
                for _, _, _, toff in batch:
                    common.append(toff)
        elif has_tensor_off:
            for _, off, nt, toff in batch:
                common.append(off)
                common.append(nt)
                common.append(toff)
        else:
            for _, off, nt, _ in batch:
                common.append(off)
                common.append(nt)
        io_tensors = [packed]
        seen_ids = {id(packed)}
        for t, _, _, _ in batch:
            if t is not None and id(t) not in seen_ids:
                seen_ids.add(id(t))
                io_tensors.append(t)
        _dispatch_entry(entry, common, common, None, io_tensors)


def gather_pack_tiles_f32(
    entries: Sequence[Tuple[Optional[object], int, int]],
    dst_packed,
):
    """Bit-exact pure-dataflow gather of ``(src_or_None, dst_tile_off, num_tiles)`` into ``dst_packed``.

    Entries with ``src is None`` zero-fill ``num_tiles`` tiles at ``dst_tile_off`` in L1 (exact +0.0f).
    """
    _run_tile_pack_unpack(dst_packed, entries, is_scatter=False)
    STATS["gather_pack_tiles"] += 1
    return dst_packed


def scatter_unpack_tiles_f32(
    src_packed,
    entries: Sequence[Tuple[Optional[object], int, int]],
) -> None:
    """Bit-exact pure-dataflow scatter from ``src_packed`` to ``(dst_or_None, src_tile_off, num_tiles)``."""
    _run_tile_pack_unpack(src_packed, entries, is_scatter=True)
    STATS["scatter_unpack_tiles"] += 1


# ---------------------------------------------------------------------------
# Pure PyTorch / float64 reference implementations (CPU unit testing & parity)
# ---------------------------------------------------------------------------

def adamw_ema_ref(
    p,
    g,
    m,
    v,
    ema=None,
    lr: float = 1e-4,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    wd: float = 0.0,
    ema_decay: float = 0.999,
    grad_scale: float = 1.0,
    *,
    bc1: Optional[float] = None,
    bc2: Optional[float] = None,
    step: Optional[int] = None,
    dtype=None,
):
    """Reference AdamW + EMA update in torch (float64 by default for gold parity grading)."""
    import torch

    dt = torch.float64 if dtype is None else dtype
    p_t = p.to(dt)
    g_t = g.to(dt) * float(grad_scale)
    m_t = m.to(dt)
    v_t = v.to(dt)

    if step is not None:
        if bc1 is None:
            bc1 = 1.0 - (float(beta1) ** int(step))
        if bc2 is None:
            bc2 = 1.0 - (float(beta2) ** int(step))
    inv_bc1 = 1.0 / float(bc1) if bc1 is not None else 1.0
    inv_bc2 = 1.0 / float(bc2) if bc2 is not None else 1.0

    m_new = float(beta1) * m_t + (1.0 - float(beta1)) * g_t
    v_new = float(beta2) * v_t + (1.0 - float(beta2)) * (g_t * g_t)
    ratio = (m_new * inv_bc1) / (torch.sqrt(v_new * inv_bc2) + float(eps))
    if float(wd) != 0.0:
        ratio = ratio + float(wd) * p_t
    p_new = p_t - float(lr) * ratio

    ema_new = None
    if ema is not None:
        e_t = ema.to(dt)
        ema_new = e_t + (1.0 - float(ema_decay)) * (p_new - e_t)
    return p_new, m_new, v_new, ema_new


def muon_ema_ref(
    p,
    u,
    ema=None,
    lr: float = 1e-4,
    wd: float = 0.1,
    ema_decay: float = 0.999,
    *,
    lr_ratio: float = 1.0,
    dtype=None,
):
    """Reference Muon + EMA update in torch (float64 by default)."""
    import torch

    dt = torch.float64 if dtype is None else dtype
    p_t = p.to(dt)
    u_t = u.to(dt)
    p_new = p_t * (1.0 - float(lr) * float(wd)) - (float(lr) * float(lr_ratio)) * u_t
    ema_new = None
    if ema is not None:
        e_t = ema.to(dt)
        ema_new = e_t + (1.0 - float(ema_decay)) * (p_new - e_t)
    return p_new, ema_new


def muon_momentum_ref(g, m, *, momentum: float = 0.95, nesterov: bool = True, grad_scale: float = 1.0, dtype=None):
    """Reference Muon momentum + Nesterov update in torch (float64 by default)."""
    import torch

    dt = torch.float64 if dtype is None else dtype
    g_eff = g.to(dt) * float(grad_scale)
    m_t = m.to(dt)
    om = 1.0 - float(momentum)
    m_new = m_t + om * (g_eff - m_t)
    u_out = (m_new - om * (m_new - g_eff)) if nesterov else m_new.clone()
    return m_new, u_out


def sq_norm_ref(g, *, per_slice: bool = False):
    """Reference float64 exact sum of squares in torch."""
    import torch

    x = g.to(torch.float64)
    if not per_slice:
        return (x * x).sum().reshape(1, 1, 1)
    if x.ndim <= 2:
        return (x * x).sum().reshape(1, 1, 1)
    k = math.prod(x.shape[:-2])
    return (x.reshape(k, -1) ** 2).sum(dim=-1).reshape(k, 1, 1)


def tree_reduce_dim1_ref(x, *, scale: float = 1.0):
    """Exact IEEE fp32 halving-tree reduction along dim 1 matching ``tree_reduce_dim1_f32``."""
    import torch

    cur = x.float()
    while int(cur.shape[1]) > 1:
        n = int(cur.shape[1])
        half = n // 2
        s = cur[:, :half] + cur[:, half:2 * half]
        if n % 2 == 1:
            s = torch.cat([s, cur[:, 2 * half:]], dim=1)
        cur = s
    if float(scale) != 1.0:
        cur = cur * torch.tensor(float(scale), dtype=torch.float32)
    return cur
