"""Blackhole bank-local fused L1 elementwise ops for DiT (kernels/dit_ew).

Serves three hot DiT L1 elementwise sites using Blackhole SFPLUTFP32 TABLE1 tanh(0.5*x)
(5 SFPU instructions/row, same table as pair_swiglu_ws ws_lut2) + FPU mul_tiles:
  - sigmoid(x):           MODE=0 (token dit_cond_l1 scale/gate sigmoid)
  - sig_mul(a, g):        MODE=1 (attention output gate: a * sigmoid(g))
  - silu_mul3(g, a, b):   MODE=2 (transition gated SwiGLU: silu(g) * a * b)

Declines (returns None) on Wormhole, non-bf16, non-TILE, sharded, or mismatched shapes so callers
fall back to stock ttnn ops cleanly.
"""

from __future__ import annotations

from pathlib import Path

import ttnn

from . import ops as _ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "dit_ew"
_CACHE: dict = {}
STATS = [0, 0]   # served, declined
_BLK = 4


def _ok(t, shape=None):
    return (t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and not t.is_sharded()
            and (shape is None or tuple(t.padded_shape) == shape))


def _build(dev, mode: int, nt: int, t0, t1, t2, out, fast: bool = False):
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    nc = gx * gy
    stride = nc
    crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    ts = 2048
    cb = lambda idx, tiles: ttnn.CBDescriptor(  # noqa: E731
        total_size=tiles * ts, core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=ts)],
    )
    cbs = [cb(0, _BLK * 2), cb(16, _BLK * 2)]
    if mode >= 1:
        cbs += [cb(1, _BLK * 2), cb(24, _BLK)]
    if mode >= 2:
        cbs += [cb(2, _BLK * 2), cb(25, _BLK)]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    rd_rt, wr_rt, cp_rt = [], [], []
    for c in range(nc):
        core = ttnn.CoreCoord(c % gx, c // gx)
        n = (nt - c + nc - 1) // nc if c < nt else 0
        rd_rt.append((core, [c, n]))
        wr_rt.append((core, [c, n]))
        cp_rt.append((core, [n]))
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    rd = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=crs,
        compile_time_args=[mode, _BLK, stride] + acc(t0) + acc(t1) + acc(t2),
        runtime_args=rd_rt, common_runtime_args=[0, 0, 0], config=ttnn.ReaderConfigDescriptor(),
    )
    wr = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=crs,
        compile_time_args=[_BLK, stride] + acc(out),
        runtime_args=wr_rt, common_runtime_args=[0], config=ttnn.WriterConfigDescriptor(),
    )
    cp = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=crs,
        compile_time_args=[mode, _BLK, int(bool(fast))], runtime_args=cp_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False, fp32_dest_acc_en=False,
        ),
    )
    return {"kernels": [rd, wr, cp], "cbs": cbs}


def _launch(mode: int, t0, t1, t2, memory_config=None, out=None, fast: bool = False):
    dev = t0.device()
    if dev.arch() == ttnn.Arch.WORMHOLE_B0 or _ops.declines_under_tape("dit_ew"):
        STATS[1] += 1
        return None
    ps = tuple(t0.padded_shape)
    if not (_ok(t0) and _ok(t1, ps) and _ok(t2, ps)):
        STATS[1] += 1
        return None
    nt = 1
    for d in ps:
        nt *= int(d)
    if nt % 1024:
        STATS[1] += 1
        return None
    nt //= 1024
    mc = memory_config or t0.memory_config()
    if out is None:
        out = ttnn.allocate_tensor_on_device(t0.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc)
    elif not _ok(out, ps):
        STATS[1] += 1
        return None
    key = (dev.id(), mode, nt, bool(fast), t0.memory_config().buffer_type, t1.memory_config().buffer_type,
           t2.memory_config().buffer_type, out.memory_config().buffer_type)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(dev, mode, nt, t0, t1, t2, out, fast=fast)
    rd, wr, cp = entry["kernels"]
    rd.common_runtime_args = [t0.buffer_address(), t1.buffer_address(), t2.buffer_address()]
    wr.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[rd, wr, cp], semaphores=[], cbs=entry["cbs"])
    ins = [t0] if mode == 0 else ([t0, t1] if mode == 1 else [t0, t1, t2])
    ttnn.generic_op(ins + ([out] if out is not t0 and out is not t1 and out is not t2 else []), pd)
    STATS[0] += 1
    return out


def sigmoid(x, memory_config=None, fast: bool = True):
    return _launch(0, x, x, x, memory_config=memory_config, fast=fast)


def sig_mul(a, g, memory_config=None, out=None, fast: bool = False):
    return _launch(1, g, a, a, memory_config=memory_config, out=out, fast=fast)


def silu_mul3(g, a, b, memory_config=None, out=None, fast: bool = False):
    return _launch(2, g, a, b, memory_config=memory_config, out=out, fast=fast)
