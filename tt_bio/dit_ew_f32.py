"""120-core fp32-DST elementwise/activation kernels for bf16 DiT L1/DRAM tensors.

Uses a minimax-exp + Newton reciprocal in fp32 DEST (`fp32_dest_acc_en=True`) with IEEE
nearest-even bf16 rounding before pack. All four ops run in-place on `a` (each core owns a
disjoint contiguous tile range and reads each `gran`-tile chunk into CBs before writing back,
zero extra L1 allocation):
  - `sigmoid_inplace(a)`          : `a <- sigmoid(a)`
  - `mul_sigmoid_inplace(a, g)`   : `a <- a * sigmoid(g)`
  - `mul_silu_inplace(a, g)`      : `a <- a * silu(g)`
  - `swiglu3_inplace(a, b, g)`    : `a <- (a * b) * silu(g)` (zero inner-loop re-inits)
"""
from __future__ import annotations

from pathlib import Path

import ttnn

from . import genq
from .rne_add import _split_plan, _tile_count

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "dit_ew_f32"
TILE = 32
DEFAULT_GRAN = 1
DEFAULT_NEWTON = 2
TILE_BYTES = TILE * TILE * 2

_CACHE: dict = {}
ADDR_WRITE_MODE: str | None = None
#: (served, declined)
STATS = [0, 0]


def _dev_key(dev):
    try:
        if hasattr(dev, "get_device_ids"):
            return ("mesh", tuple(dev.get_device_ids()))
        if hasattr(dev, "id"):
            return ("dev", int(dev.id()))
    except Exception:
        pass
    return id(dev)


def _cb(idx: int, core_grid, gran: int):
    depth = max(4, 2 * gran)
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
    return ttnn.CBDescriptor(total_size=depth * TILE_BYTES, core_ranges=core_grid, format_descriptors=[fmt])


def _assign_tiles(device, num_tiles: int):
    num_cores, core_grid, cg1, cg2, work1, work2 = _split_plan(device, num_tiles)
    assign, placed = {}, 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    assign[(cx, cy)] = (placed, per_core)
                    placed += per_core
    assert (len(assign), placed) == (num_cores, num_tiles), (len(assign), placed, num_tiles)
    plan_ct = genq.compact_plan(assign, core_grid) if genq.compact() else None
    genq_ct = [1] + plan_ct if plan_ct else [0] * 8
    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    if plan_ct is None:
        for (cx, cy), (fst, per_core) in assign.items():
            reader_rt[cx][cy] = [fst, per_core]
            compute_rt[cx][cy] = [per_core]
            writer_rt[cx][cy] = [fst, per_core]
    return core_grid, genq_ct, reader_rt, compute_rt, writer_rt


def _eligible(*tensors) -> bool:
    ps0 = tuple(int(d) for d in tensors[0].padded_shape)
    for t in tensors:
        if (t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or tuple(int(d) for d in t.padded_shape) != ps0):
            return False
    return _tile_count(tensors[0]) > 0


def _build(dev, mode: int, tensors, gran: int, newton: int):
    n_in = len(tensors)
    num_tiles = _tile_count(tensors[0])
    core_grid, genq_ct, rd_rt, cp_rt, wr_rt = _assign_tiles(dev, num_tiles)
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    rd_ct = [gran, n_in]
    for t in tensors:
        rd_ct += acc(t)
    rd_ct += genq_ct

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=rd_ct, runtime_args=rd_rt, common_runtime_args=[0] * n_in,
        config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[gran] + acc(tensors[0]) + genq_ct, runtime_args=wr_rt, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[gran, mode, newton] + genq_ct, runtime_args=cp_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=True))

    cbs = [_cb(i, core_grid, gran) for i in range(n_in)] + [_cb(16, core_grid, gran)]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)

    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe] + [0] * (n_in - 1)
        ADDR_WRITE_MODE = ("in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe
                           else "rebuild_pd")
        pd.kernels[0].common_runtime_args = [0] * n_in
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _run(mode: int, *tensors, gran: int = DEFAULT_GRAN, newton: int = DEFAULT_NEWTON):
    if not _eligible(*tensors):
        STATS[1] += 1
        return None
    a = tensors[0]
    dev = a.device()
    num_tiles = _tile_count(a)
    key = (_dev_key(dev), mode, num_tiles, gran, newton, genq.compact(),
           tuple(t.memory_config().buffer_type for t in tensors))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(dev, mode, tensors, gran, newton)
    common_r = [t.buffer_address() for t in tensors]
    common_w = [a.buffer_address()]
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
    else:
        reader, writer, compute = entry["kernels"]
        reader.common_runtime_args = common_r
        writer.common_runtime_args = common_w
        pd = entry["pd"] = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    io = list(tensors) if len(tensors) >= 2 else [a, a]
    ttnn.generic_op(io, pd)
    STATS[0] += 1
    return a


def sigmoid_inplace(a, *, gran: int = DEFAULT_GRAN, newton: int = DEFAULT_NEWTON):
    """In-place `a <- sigmoid(a)` in fp32 DEST with RNE bf16; returns `a` or None on decline."""
    return _run(0, a, gran=gran, newton=newton)


def mul_sigmoid_inplace(a, g, *, gran: int = DEFAULT_GRAN, newton: int = DEFAULT_NEWTON):
    """In-place `a <- a * sigmoid(g)` in fp32 DEST with RNE bf16; returns `a` or None on decline."""
    return _run(1, a, g, gran=gran, newton=newton)


def mul_silu_inplace(a, g, *, gran: int = DEFAULT_GRAN, newton: int = DEFAULT_NEWTON):
    """In-place `a <- a * silu(g)` in fp32 DEST with RNE bf16; returns `a` or None on decline."""
    return _run(2, a, g, gran=gran, newton=newton)


def swiglu3_inplace(a, b, g, *, gran: int = DEFAULT_GRAN, newton: int = DEFAULT_NEWTON):
    """In-place `a <- (a * b) * silu(g)` in fp32 DEST with RNE bf16; returns `a` or None on decline."""
    return _run(3, a, b, g, gran=gran, newton=newton)
