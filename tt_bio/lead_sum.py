"""Blackhole 12x10 single-pass leading-axis sum kernels (`lead_sum` and `sum_leading`).

Provides two entry points backed by one unified 2D-parallel dual-NOC C++ kernel
(`kernels/lead_sum/*_lead_sum_2d.cpp`) with in-kernel L1 semaphore cross-core reduction,
8/8 GDDR6 bank stagger, batched `RED_BATCH=3` exact IEEE-754 fp32 SFPU accumulation,
MeshDevice-safe `_dev_key`, and in-place cached `ProgramDescriptor` dispatch:

1. ``lead_sum(x, pairwise=False)``:
   Sums ``[G, ...] -> [1, ...]`` float32 TILE tensors along dim 0. For `pairwise=False`
   (e.g. `lnbw`, `trimul_fused`, `pair_trans_fused`, `triatt_bw`), fans out across all
   `12x10 = 120` Blackhole cores via `P x T` 2D slab splitting + L1 semaphore reduction,
   eliminating the 10-20% core underutilization of 1D tile splitting. `pairwise=True`
   preserves the bit-exact halving tree order for `split_k`.
2. ``sum_leading(x, out_shape, out_dtype=None)``:
   Single-pass reduction of any ``[..., C] -> out_shape`` (`TILE_LAYOUT`, interleaved DRAM,
   `bf16`/`fp32` input and output, exact fp32 accumulation with RNE bf16 output rounding and
   exact ragged-row masking) for bias/norm/gate gradients (`ag._sum_leading`).
"""

from __future__ import annotations

import math
from pathlib import Path

try:
    import ttnn
except ImportError:  # pragma: no cover - CPU-only environments without ttnn
    ttnn = None

from . import genq
from .envflags import env_flag

if ttnn is not None:
    from .rne_add import _NUM_CBS, _split_plan, _tile_grid
else:  # pragma: no cover - CPU-only unit test environments without ttnn
    _NUM_CBS = 64
    _split_plan = None
    _tile_grid = None

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "lead_sum"
WRITER = Path(__file__).resolve().parent / "kernels" / "rne_add" / "writer_rne_add.cpp"

IN_CB, OUT_CB = 0, 16
_IN1_CB, _RECV_CB, _LOC_CB = 1, 2, 17
_RED_BATCH = 3
_TILE = 32
_MAX_P = 64

TILE_BYTES = _TILE * _TILE * 4
_BF16_TILE_BYTES = _TILE * _TILE * 2

#: Legacy lever for `triatt_bw` (`lead_sum.eligible`). Default OFF and release-gated.
LEAD_SUM_FUSED = env_flag("TT_BIO_LEAD_SUM_FUSED", False)

#: Unified 2D Blackhole 12x10 path for `lead_sum(x, pairwise=False)`. Default ON.
LEAD_SUM_2D = env_flag("TT_BIO_LEAD_SUM_2D", True)

#: Single-pass Blackhole 12x10 kernel switch for `sum_leading`. Default ON.
SUM_LEADING_FUSED = env_flag("TT_BIO_SUM_LEADING_FUSED", True)

#: (calls served, calls declined) for `lead_sum`, cumulative.
STATS = [0, 0]

#: Cumulative counters for `sum_leading`.
SUM_LEADING_STATS = {"served": 0, "declined": 0}

_CACHE: dict = {}
_CACHE_2D: dict = {}
_ADDR_WRITE_MODE: str | None = None


def reset_stats() -> None:
    """Clear cumulative dispatch counters."""
    STATS[0] = STATS[1] = 0
    SUM_LEADING_STATS["served"] = SUM_LEADING_STATS["declined"] = 0


def clear_cache() -> None:
    """Clear cached `ProgramDescriptor` entries (e.g. after device close/reopen)."""
    _CACHE.clear()
    _CACHE_2D.clear()


def _dev_key(device):
    """Hashable key safe for both single `Device` and `MeshDevice`."""
    get_ids = getattr(device, "get_device_ids", None)
    if callable(get_ids):
        return tuple(int(i) for i in get_ids())
    did = getattr(device, "id", None)
    return int(did()) if callable(did) else id(device)


def _gran(G: int) -> int:
    """Reader block size for legacy pairwise path: largest of 4, 3, 2, 1 dividing G."""
    return next(g for g in (4, 3, 2, 1) if G % g == 0)


def _tile_bytes(dtype) -> int:
    if dtype == ttnn.float32:
        return TILE_BYTES
    if dtype == ttnn.bfloat16:
        return _BF16_TILE_BYTES
    raise ValueError(f"unsupported dtype for lead_sum: {dtype}")


def _cb_desc(idx: int, depth: int, dtype, core_grid):
    tb = _tile_bytes(dtype)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)
    return ttnn.CBDescriptor(total_size=depth * tb, core_ranges=core_grid, format_descriptors=[fmt])


def _row_major_core_ranges(ncores: int, gx: int):
    """Row-major CoreRangeSet for `ncores` cores across width `gx` (1 or 2 rectangles)."""
    full_rows, rem_cols = divmod(ncores, gx)
    ranges = []
    if full_rows > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, full_rows - 1)))
    if rem_cols > 0:
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(0, full_rows), ttnn.CoreCoord(rem_cols - 1, full_rows)))
    return ttnn.CoreRangeSet(ranges)


def _choose_p(rows: int, T: int, n_grid: int) -> int:
    """Parallel row-workers per output tile `t` (`1 <= P <= _MAX_P`)."""
    if T <= 0 or rows < 8 or T >= n_grid:
        return 1
    # Avoid cross-core L1 semaphore overhead when each worker would only read 1-3 tiles
    # and we already have enough columns to keep the chip busy.
    if rows <= 8 and T >= 16:
        return 1
    p = min(_MAX_P, n_grid // T, rows // 2)
    return max(1, p)


def _probe_addr_write_mode(pd) -> str:
    global _ADDR_WRITE_MODE
    if _ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        orig = list(pd.kernels[0].common_runtime_args)
        pd.kernels[0].common_runtime_args = [probe] + orig[1:]
        _ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = orig
    return _ADDR_WRITE_MODE


def _dispatch_cached(entry: dict, x, out, extra_io=()):
    src_addr = x.buffer_address()
    dst_addr = out.buffer_address()
    mode = _probe_addr_write_mode(entry["pd"])
    if mode == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = [src_addr]
        pd.kernels[1].common_runtime_args = (
            [src_addr, dst_addr] if entry["dual_reader"] else [dst_addr, 0]
        )
    else:
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = [src_addr]
        writer.common_runtime_args = (
            [src_addr, dst_addr] if entry["dual_reader"] else [dst_addr, 0]
        )
        pd = entry["pd"] = ttnn.ProgramDescriptor(
            kernels=[reader, writer, compute], semaphores=entry["sems"], cbs=entry["cbs"]
        )
    io = [x, *extra_io, out]
    ttnn.generic_op(io, pd)
    return out


# ---------------------------------------------------------------------------
# Legacy pairwise / fallback `lead_sum` (bit-exact halving tree for `split_k`)
# ---------------------------------------------------------------------------

#: Slabs the pairwise form takes: a power of two whose partial-sum stack (log2 G + 1 float32
#: tiles) fits the 8 a float32 DST holds.
PAIR_MAX = 128


def eligible(x) -> bool:
    """Float32 TILE interleaved, rank 4, a leading axis worth summing."""
    if not LEAD_SUM_FUSED or ttnn is None:
        return False
    ok = (
        x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and len(x.shape) == 4
        and int(x.shape[0]) > 1
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )
    if not ok:
        STATS[1] += 1
    return ok


def pair_eligible(x) -> bool:
    """What `lead_sum(x, pairwise=True)` serves. Reproduces the halving slice/add loop bit for bit."""
    if ttnn is None:
        return False
    G = int(x.shape[0])
    return (
        x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and len(x.shape) >= 3
        and 2 <= G <= PAIR_MAX
        and not G & (G - 1)
        and x.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
    )


def _build_legacy(x, out, device, G: int, T: int, pairwise: bool) -> dict:
    num_cores, core_grid, cg1, cg2, work1, work2 = _split_plan(device, T)
    assign, placed = {}, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    assign[(cx, cy)] = (placed, per_core)
                    placed += per_core
    assert (len(assign), placed) == (num_cores, T), (len(assign), placed, T)
    plan_ct = genq.compact_plan(assign, core_grid) if genq.compact() else None
    genq_ct = [1] + plan_ct if plan_ct else [0] * 8
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if plan_ct is None:
        for (cx, cy), (fst, per_core) in assign.items():
            reader_rt[cx][cy] = [fst, per_core]
            compute_rt[cx][cy] = [per_core]
            writer_rt[cx][cy] = [fst, per_core]
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    modes[IN_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_lead_sum.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[_gran(G), G, T]
        + list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        + genq_ct
        + [int(pairwise)],
        runtime_args=reader_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    out_ct = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(WRITER),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[1] + out_ct + genq_ct + [0] + out_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_lead_sum.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[IN_CB, OUT_CB, G] + genq_ct + [int(pairwise)],
        runtime_args=compute_rt,
        config=cfg,
    )
    cbs = [
        _cb_desc(IN_CB, 2 * _gran(G), ttnn.float32, core_grid),
        _cb_desc(OUT_CB, 2, ttnn.float32, core_grid),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    return {
        "pd": pd,
        "kernels": [reader, writer, compute],
        "cbs": cbs,
        "sems": [],
        "dual_reader": False,
    }


# ---------------------------------------------------------------------------
# Unified BH 12x10 2D-parallel dual-NOC kernel builder (`lead_sum` & `sum_leading`)
# ---------------------------------------------------------------------------

def _pack_u8_lut(vals: list[int]) -> list[int]:
    """Pack up to 16 byte values into 4 little-endian uint32 compile-time words."""
    assert len(vals) <= 16
    words = [0, 0, 0, 0]
    for i, v in enumerate(vals):
        words[i >> 2] |= (int(v) & 0xFF) << ((i & 3) * 8)
    return words


def _build_2d(
    x,
    out,
    device,
    rows: int,
    T: int,
    reduce_col: bool,
    rem_rows: int = 0,
    ht_per_b: int = 1,
) -> dict:
    g = device.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    n_grid = gx * gy
    P = _choose_p(rows, T, n_grid)

    if P > 1:
        ncores = P * T
    else:
        ncores = min(T, n_grid)
    core_grid = _row_major_core_ranges(ncores, gx)

    in_is_fp32 = 1 if x.dtype == ttnn.float32 else 0
    out_is_bf16 = 1 if out.dtype == ttnn.bfloat16 else 0
    sem_id = 0

    # Pack Cartesian logical->physical NOC LUT into 8 uint32 compile-time words so all three
    # RISCs run with ZERO per-core runtime_args (eliminates host->device arg scatter latency).
    phys_x = [int(device.worker_core_from_logical_core(ttnn.CoreCoord(cx, 0)).x) for cx in range(gx)]
    phys_y = [int(device.worker_core_from_logical_core(ttnn.CoreCoord(0, cy)).y) for cy in range(gy)]
    if P > 1:
        for t in range(T):
            lcid = t * P
            lcx, lcy = lcid % gx, lcid // gx
            nc = device.worker_core_from_logical_core(ttnn.CoreCoord(lcx, lcy))
            assert (int(nc.x), int(nc.y)) == (phys_x[lcx], phys_y[lcy]), (
                "non-Cartesian worker core grid",
                (lcx, lcy),
                (int(nc.x), int(nc.y)),
                (phys_x[lcx], phys_y[lcy]),
            )
    lut_cta = _pack_u8_lut(phys_x) + _pack_u8_lut(phys_y)

    cbs = [
        _cb_desc(IN_CB, 2 * _RED_BATCH, x.dtype, core_grid),
        _cb_desc(_IN1_CB, 2 * _RED_BATCH, x.dtype, core_grid),
        _cb_desc(OUT_CB, 2, out.dtype, core_grid),
    ]
    sems = []
    if P > 1:
        cbs.append(_cb_desc(_RECV_CB, P - 1, ttnn.float32, core_grid))
        cbs.append(_cb_desc(_LOC_CB, 1, ttnn.float32, core_grid))
        sems.append(ttnn.SemaphoreDescriptor(id=sem_id, core_ranges=core_grid, initial_value=0))

    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True
    )
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    if in_is_fp32:
        modes[IN_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
        modes[_IN1_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    if P > 1:
        modes[_RECV_CB] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    src_cta = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
    dst_cta = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    empty_rt = ttnn.RuntimeArgs()

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_lead_sum_2d.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[T, rows, P, gx, ncores, in_is_fp32, rem_rows, ht_per_b] + src_cta,
        runtime_args=empty_rt,
        common_runtime_args=[0],
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_lead_sum_2d.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[
            T,
            rows,
            P,
            gx,
            ncores,
            int(reduce_col),
            in_is_fp32,
            out_is_bf16,
            rem_rows,
            ht_per_b,
            sem_id,
        ]
        + lut_cta
        + src_cta
        + dst_cta,
        runtime_args=empty_rt,
        common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_lead_sum_2d.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[T, rows, P, gx, ncores, int(reduce_col), in_is_fp32, out_is_bf16],
        runtime_args=empty_rt,
        config=cfg,
    )
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=sems, cbs=cbs)
    return {
        "pd": pd,
        "kernels": [reader, writer, compute],
        "cbs": cbs,
        "sems": sems,
        "dual_reader": True,
        "P": P,
        "ncores": ncores,
    }


def lead_sum(x, pairwise: bool = False):
    """``sum(x, dim=0, keepdim=True)``, float32, in DRAM.

    When `pairwise=False` (default), uses the 2D-parallel dual-NOC Blackhole 12x10 kernel
    with in-kernel L1 semaphore reduction. `pairwise=True` preserves the bit-exact halving
    slice/add tree order (`pair_eligible`).
    """
    device = x.device()
    G = int(x.shape[0])
    ht, wt = _tile_grid(x)
    T = ht * wt // G
    shape = [1] + [int(d) for d in list(x.shape)[1:]]
    out = ttnn.empty(
        ttnn.Shape(shape), ttnn.float32, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g_ = device.compute_with_storage_grid_size()
    dk = _dev_key(device)
    if not pairwise and LEAD_SUM_2D and G >= 2 and T >= 1:
        key = (
            "ls2d",
            dk,
            G,
            T,
            False,
            x.dtype,
            out.dtype,
            x.memory_config().buffer_type,
            int(g_.x),
            int(g_.y),
            0,
            1,
        )
        entry = _CACHE_2D.get(key)
        if entry is None:
            entry = _CACHE_2D[key] = _build_2d(x, out, device, G, T, reduce_col=False)
        STATS[0] += 1
        return _dispatch_cached(entry, x, out)

    key = (dk, G, T, x.memory_config().buffer_type, int(g_.x), int(g_.y), genq.compact(), pairwise)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build_legacy(x, out, device, G, T, pairwise)
    STATS[0] += 1
    return _dispatch_cached(entry, x, out)


# ---------------------------------------------------------------------------
# Single-pass BH 12x10 `sum_leading(x, out_shape, out_dtype=None)`
# ---------------------------------------------------------------------------

def _sum_leading_plan(x, out_shape, out_dtype=None):
    """Validate and extract `(rows, wt, C, rem_rows, ht_per_b, target_dtype)` or `None`."""
    if not SUM_LEADING_FUSED or ttnn is None:
        return None
    if x.dtype not in (ttnn.bfloat16, ttnn.float32):
        return None
    if x.layout != ttnn.TILE_LAYOUT:
        return None
    mc = x.memory_config()
    if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return None
    target_dtype = x.dtype if out_dtype is None else out_dtype
    if target_dtype not in (ttnn.bfloat16, ttnn.float32):
        return None

    in_shape = [int(d) for d in x.shape]
    os_list = [int(d) for d in out_shape]
    if len(in_shape) < 2 or not os_list:
        return None
    C = in_shape[-1]
    if C == 0 or C % _TILE != 0:
        return None
    if math.prod(os_list) != C or os_list[-1] != C:
        return None

    # Physical tile layout: leading dims * ceil(H / 32) tile-rows by (C // 32) tile-cols.
    H = in_shape[-2]
    if H <= 0:
        return None
    lead = math.prod(in_shape[:-2]) if len(in_shape) > 2 else 1
    if lead <= 0:
        return None
    ht_per_b = (H + _TILE - 1) // _TILE
    rows = lead * ht_per_b
    wt = C // _TILE
    rem_rows = H % _TILE
    # Confirm physical tile count matches logical expectation (no unexpected extra padding).
    ps = getattr(x, "padded_shape", None)
    if ps is not None:
        ps_list = [int(d) for d in ps]
        if ps_list[-1] != C or ps_list[-2] != ht_per_b * _TILE:
            return None
        if len(ps_list) > 2 and math.prod(ps_list[:-2]) != lead:
            return None
    return rows, wt, C, rem_rows, ht_per_b, target_dtype


def sum_leading_eligible(x, out_shape, out_dtype=None) -> bool:
    """True when `sum_leading` can execute in a single custom Blackhole 12x10 kernel pass."""
    ok = _sum_leading_plan(x, out_shape, out_dtype=out_dtype) is not None
    if not ok:
        SUM_LEADING_STATS["declined"] += 1
    return ok


def sum_leading(x, out_shape, out_dtype=None):
    """Single-pass leading-axis sum reducing `x` (`[..., C]`) to `out_shape` (`prod == C`).

    Accumulates all leading rows in exact IEEE-754 fp32 DST across all 12x10 Blackhole cores
    with dual-NOC reads, 8/8 GDDR6 bank stagger, and in-kernel L1 semaphore reduction.
    Supports `bf16->bf16`, `bf16->fp32`, `fp32->fp32`, and `fp32->bf16` (RNE rounded),
    plus exact masking of ragged trailing rows (`H % 32 != 0`).
    """
    plan = _sum_leading_plan(x, out_shape, out_dtype=out_dtype)
    if plan is None:
        SUM_LEADING_STATS["declined"] += 1
        raise ValueError(
            f"sum_leading ineligible for shape={tuple(int(d) for d in x.shape)} "
            f"out_shape={tuple(int(d) for d in out_shape)} dtype={x.dtype} out_dtype={out_dtype}"
        )
    rows, wt, C, rem_rows, ht_per_b, target_dtype = plan
    target_shape = [int(d) for d in out_shape]
    device = x.device()
    out = ttnn.empty(
        ttnn.Shape(target_shape), target_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG
    )
    g_ = device.compute_with_storage_grid_size()
    dk = _dev_key(device)
    key = (
        "ls2d",
        dk,
        rows,
        wt,
        True,
        x.dtype,
        target_dtype,
        x.memory_config().buffer_type,
        int(g_.x),
        int(g_.y),
        rem_rows,
        ht_per_b if rem_rows else 1,
    )
    entry = _CACHE_2D.get(key)
    if entry is None:
        entry = _CACHE_2D[key] = _build_2d(
            x,
            out,
            device,
            rows,
            wt,
            reduce_col=True,
            rem_rows=rem_rows,
            ht_per_b=ht_per_b if rem_rows else 1,
        )
    SUM_LEADING_STATS["served"] += 1
    return _dispatch_cached(entry, x, out)
