"""Fused Blackhole C++ kernels for RFD4 `Transition` SwiGLU forward and backward.

Supports two layouts through the same compute kernels:
  - Packed (`PACKED=1`, default for `Transition`): reads both halves `(a, g)` directly from a
    single `[..., 2*H]` projection `xg = x @ W12^T` and writes `h = a * silu(g)` (`[..., H]`)
    without `ttnn.split` / `ttnn.slice`. Backward reads `(dout, xg)` and writes `dxg = [da | dg]`
    (`[..., 2*H]`) directly for a single `W12` `dX` + `dW` matmul (eliminating the second forward
    linear, the second `dX` linear, the `dx1 + dx2` add, the second `dW` linear, and fold
    slice/concat).
  - Split (`PACKED=0`): takes separate `(a, g)` tensors (`[..., H]`) and returns `h` in forward,
    `(da, dg)` in backward.

Both compute kernels accumulate in fp32 DST using a single minimax-exp + 2-step Newton SFPU pass
(relative error <= 6.5e-6 over [-88, 88]) with a cancellation-free `dsilu(g) = s + silu(g)*(1-s)`
and nearest-even bf16 rounding before pack.
"""
from __future__ import annotations

from pathlib import Path

import ttnn

from .. import genq, ops
from ..envflags import env_flag
from ..rne_add import _NUM_CBS, _split_plan, _tile_count, _tile_grid
from .opt_fused import _dev_key

KERNEL_DIR = Path(__file__).resolve().parent.parent / "kernels" / "rfd4_swiglu"

TILE = 32
GRAN = 4
_ELEM = {ttnn.bfloat16: 2, ttnn.float32: 4}

#: Master switch for fused RFD4 SwiGLU C++ kernels (fwd + bwd, taped + untaped).
SWIGLU_FUSED = env_flag("TT_BIO_RFD4_SWIGLU_FUSED", True)
#: Fuse `fc_x` and `fc_g` into a single `fc_xg` (`[D, 2*H]`) projection in `Transition`.
SWIGLU_PACKED_W12 = env_flag("TT_BIO_RFD4_SWIGLU_PACKED_W12", True)

#: Cumulative stats: `[served, declined]` per path.
STATS = {
    "fwd_packed": [0, 0],
    "bw_packed": [0, 0],
    "fwd_split": [0, 0],
    "bw_split": [0, 0],
}
REJECTS: dict = {}

_CACHE_FWD: dict = {}
_CACHE_BW: dict = {}
ADDR_WRITE_MODE: str | None = None


def _set_addr_mode(pd, n_common_r: int) -> None:
    global ADDR_WRITE_MODE
    if ADDR_WRITE_MODE is None:
        probe = 0xABCD1234
        pd.kernels[0].common_runtime_args = [probe] + [0] * (n_common_r - 1)
        ADDR_WRITE_MODE = (
            "in_place" if list(pd.kernels[0].common_runtime_args)[0] == probe else "rebuild_pd"
        )
        pd.kernels[0].common_runtime_args = [0] * n_common_r


def _apply_addrs(entry: dict, common_r: list[int], common_w: list[int]):
    if ADDR_WRITE_MODE == "in_place":
        pd = entry["pd"]
        pd.kernels[0].common_runtime_args = common_r
        pd.kernels[1].common_runtime_args = common_w
        return pd
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = common_r
    writer.common_runtime_args = common_w
    pd = entry["pd"] = ttnn.ProgramDescriptor(
        kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"]
    )
    return pd


def _reject(kind: str, reason: str, shape):
    k = (kind, reason, tuple(int(x) for x in shape))
    REJECTS[k] = REJECTS.get(k, 0) + 1
    STATS[kind][1] += 1
    return False


def _cb(idx: int, dtype, core_grid):
    tile_bytes = TILE * TILE * _ELEM[dtype]
    fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
    return ttnn.CBDescriptor(
        total_size=2 * GRAN * tile_bytes,
        core_ranges=core_grid,
        format_descriptors=[fmt],
    )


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


# ---------------------------------------------------------------------------
# Eligibility gates
# ---------------------------------------------------------------------------

def packed_w12_eligible(dtype, inner: int) -> bool:
    """Whether `Transition` should load a single `[D, 2*H]` weight `fc_xg`."""
    return bool(
        SWIGLU_FUSED
        and SWIGLU_PACKED_W12
        and dtype == ttnn.bfloat16
        and int(inner) >= TILE
        and int(inner) % TILE == 0
    )


def eligible_fwd_packed(xg) -> bool:
    if not SWIGLU_FUSED:
        return False
    shape = [int(d) for d in xg.shape]
    if len(shape) < 2 or shape[-1] < 2 * TILE or shape[-1] % (2 * TILE) != 0:
        return _reject("fwd_packed", "shape", shape)
    if xg.dtype != ttnn.bfloat16:
        return _reject("fwd_packed", "dtype", shape)
    if xg.layout != ttnn.TILE_LAYOUT:
        return _reject("fwd_packed", "layout", shape)
    if xg.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        return _reject("fwd_packed", "sharded", shape)
    return True


def eligible_bw_packed(d, xg) -> bool:
    if not SWIGLU_FUSED:
        return False
    sd = [int(v) for v in d.shape]
    sx = [int(v) for v in xg.shape]
    if len(sd) < 2 or len(sd) != len(sx) or sd[:-1] != sx[:-1] or sx[-1] != 2 * sd[-1] or sd[-1] % TILE != 0:
        return _reject("bw_packed", "shape", sd)
    if xg.dtype != ttnn.bfloat16 or d.dtype not in _ELEM:
        return _reject("bw_packed", "dtype", sd)
    if d.layout != ttnn.TILE_LAYOUT or xg.layout != ttnn.TILE_LAYOUT:
        return _reject("bw_packed", "layout", sd)
    if (d.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or xg.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        return _reject("bw_packed", "sharded", sd)
    return True


def eligible_fwd_split(a, g) -> bool:
    if not SWIGLU_FUSED:
        return False
    sa = [int(v) for v in a.shape]
    sg = [int(v) for v in g.shape]
    if len(sa) < 2 or sa != sg:
        return _reject("fwd_split", "shape", sa)
    if a.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16:
        return _reject("fwd_split", "dtype", sa)
    if a.layout != ttnn.TILE_LAYOUT or g.layout != ttnn.TILE_LAYOUT:
        return _reject("fwd_split", "layout", sa)
    if (a.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            or g.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED):
        return _reject("fwd_split", "sharded", sa)
    return True


def eligible_bw_split(d, a, g) -> bool:
    if not SWIGLU_FUSED:
        return False
    sd = [int(v) for v in d.shape]
    sa = [int(v) for v in a.shape]
    sg = [int(v) for v in g.shape]
    if len(sd) < 2 or not (sd == sa == sg):
        return _reject("bw_split", "shape", sd)
    if a.dtype != ttnn.bfloat16 or g.dtype != ttnn.bfloat16 or d.dtype not in _ELEM:
        return _reject("bw_split", "dtype", sd)
    if any(t.layout != ttnn.TILE_LAYOUT for t in (d, a, g)):
        return _reject("bw_split", "layout", sd)
    if any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (d, a, g)):
        return _reject("bw_split", "sharded", sd)
    return True


# ---------------------------------------------------------------------------
# Program builders & raw kernel launchers
# ---------------------------------------------------------------------------

def _build_fwd(inputs, out, device, *, packed: bool, kt: int):
    num_tiles = _tile_count(out)
    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_tiles(device, num_tiles)

    reader_ct = [GRAN, int(packed), kt]
    for t in inputs:
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [GRAN]
    writer_ct.extend(ttnn.TensorAccessorArgs(out).get_compile_time_args())

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct + genq_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * len(inputs),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct + genq_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    rne_bf16 = 1 if out.dtype == ttnn.bfloat16 else 0
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_fwd.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[GRAN, rne_bf16] + genq_ct,
        runtime_args=compute_rt,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=ttnn.MathFidelity.HiFi4,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
        ),
    )
    cbs = [
        _cb(0, ttnn.bfloat16, core_grid),
        _cb(1, ttnn.bfloat16, core_grid),
        _cb(16, out.dtype, core_grid),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, len(inputs))
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def _build_bw(d, inputs, outs, device, *, packed: bool, kt: int):
    num_tiles = _tile_count(d)
    core_grid, genq_ct, reader_rt, compute_rt, writer_rt = _assign_tiles(device, num_tiles)

    reader_ct = [GRAN, int(packed), kt]
    for t in inputs:
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [GRAN, int(packed), kt]
    for t in outs:
        writer_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())

    d_is_fp32 = 1 if d.dtype == ttnn.float32 else 0
    cfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=ttnn.MathFidelity.HiFi4,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
    )
    if d_is_fp32:
        modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
        modes[0] = ttnn.UnpackToDestMode.UnpackToDestFp32
        cfg.unpack_to_dest_mode = modes

    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=reader_ct + genq_ct,
        runtime_args=reader_rt,
        common_runtime_args=[0] * len(inputs),
        config=ttnn.ReaderConfigDescriptor(),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=writer_ct + genq_ct,
        runtime_args=writer_rt,
        common_runtime_args=[0] * len(outs),
        config=ttnn.WriterConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_bw.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[GRAN, d_is_fp32] + genq_ct,
        runtime_args=compute_rt,
        config=cfg,
    )
    cbs = [
        _cb(0, d.dtype, core_grid),
        _cb(1, ttnn.bfloat16, core_grid),
        _cb(2, ttnn.bfloat16, core_grid),
        _cb(16, d.dtype, core_grid),
        _cb(17, d.dtype, core_grid),
    ]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=cbs)
    _set_addr_mode(pd, len(inputs))
    return {"pd": pd, "kernels": [reader, writer, compute], "cbs": cbs}


def swiglu_fwd_packed(xg, memory_config=None):
    """Raw single-pass fused SwiGLU forward: `xg [..., 2*H] -> h = a * silu(g) [..., H]`."""
    device = xg.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    sx = [int(d) for d in xg.shape]
    h_dim = sx[-1] // 2
    kt = h_dim // TILE
    out_shape = ttnn.Shape(sx[:-1] + [h_dim])
    out = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    g = device.compute_with_storage_grid_size()
    key = ("packed", _dev_key(device), _tile_grid(out), kt, xg.memory_config().buffer_type,
           mc.buffer_type, g.x, g.y, genq.compact())
    entry = _CACHE_FWD.get(key)
    if entry is None:
        entry = _CACHE_FWD[key] = _build_fwd([xg], out, device, packed=True, kt=kt)
    pd = _apply_addrs(entry, [xg.buffer_address()], [out.buffer_address()])
    ttnn.generic_op([xg, out], pd)
    STATS["fwd_packed"][0] += 1
    return out


def swiglu_bw_packed(d, xg, memory_config=None):
    """Raw single-pass fused SwiGLU backward: `(d [..., H], xg [..., 2*H]) -> dxg [..., 2*H]`."""
    device = d.device()
    mc = memory_config or d.memory_config()
    kt = int(d.shape[-1]) // TILE
    dxg = ttnn.allocate_tensor_on_device(xg.shape, d.dtype, ttnn.TILE_LAYOUT, device, mc)

    g = device.compute_with_storage_grid_size()
    key = ("packed", _dev_key(device), _tile_grid(d), kt, d.dtype, d.memory_config().buffer_type,
           xg.memory_config().buffer_type, mc.buffer_type, g.x, g.y, genq.compact())
    entry = _CACHE_BW.get(key)
    if entry is None:
        entry = _CACHE_BW[key] = _build_bw(d, [d, xg], [dxg], device, packed=True, kt=kt)
    pd = _apply_addrs(entry, [d.buffer_address(), xg.buffer_address()], [dxg.buffer_address()])
    ttnn.generic_op([d, xg, dxg], pd)
    STATS["bw_packed"][0] += 1
    return dxg


def swiglu_fwd_split(a, g, memory_config=None):
    """Raw single-pass fused SwiGLU forward: `(a, g) [..., H] -> h = a * silu(g) [..., H]`."""
    device = a.device()
    mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(a.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, device, mc)

    gs = device.compute_with_storage_grid_size()
    key = ("split", _dev_key(device), _tile_grid(out), a.memory_config().buffer_type,
           g.memory_config().buffer_type, mc.buffer_type, gs.x, gs.y, genq.compact())
    entry = _CACHE_FWD.get(key)
    if entry is None:
        entry = _CACHE_FWD[key] = _build_fwd([a, g], out, device, packed=False, kt=0)
    pd = _apply_addrs(entry, [a.buffer_address(), g.buffer_address()], [out.buffer_address()])
    ttnn.generic_op([a, g, out], pd)
    STATS["fwd_split"][0] += 1
    return out


def swiglu_bw_split(d, a, g, memory_config=None):
    """Raw single-pass fused SwiGLU backward: `(d, a, g) -> (da, dg)` in `d.dtype`."""
    device = d.device()
    mc = memory_config or d.memory_config()
    da = ttnn.allocate_tensor_on_device(d.shape, d.dtype, ttnn.TILE_LAYOUT, device, mc)
    dg = ttnn.allocate_tensor_on_device(d.shape, d.dtype, ttnn.TILE_LAYOUT, device, mc)

    gs = device.compute_with_storage_grid_size()
    key = ("split", _dev_key(device), _tile_grid(d), d.dtype, d.memory_config().buffer_type,
           a.memory_config().buffer_type, g.memory_config().buffer_type, mc.buffer_type,
           gs.x, gs.y, genq.compact())
    entry = _CACHE_BW.get(key)
    if entry is None:
        entry = _CACHE_BW[key] = _build_bw(d, [d, a, g], [da, dg], device, packed=False, kt=0)
    pd = _apply_addrs(
        entry,
        [d.buffer_address(), a.buffer_address(), g.buffer_address()],
        [da.buffer_address(), dg.buffer_address()],
    )
    ttnn.generic_op([d, a, g, da, dg], pd)
    STATS["bw_split"][0] += 1
    return da, dg


# ---------------------------------------------------------------------------
# Taped + untaped unified wrappers & `Transition` hooks
# ---------------------------------------------------------------------------

def swiglu_packed(xg):
    """Fused SwiGLU `a * silu(g)` from packed `xg [..., 2*H] -> [..., H]`, taped or untaped."""
    if not ops.taping():
        if eligible_fwd_packed(xg):
            return swiglu_fwd_packed(xg)
        return _unfused_packed(xg)

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
    xg_t = ag._wrap(xg)
    xg_v = xg_t.value
    if not eligible_fwd_packed(xg_v):
        return _unfused_packed(xg)

    with ops.suspend_tape():
        out_v = swiglu_fwd_packed(xg_v)
    if not xg_t.requires_grad:
        return ag.Tensor(out_v, requires_grad=False)

    def make():
        def bw(g_in):
            xv = xg_t.value
            if eligible_bw_packed(g_in, xv):
                dxg = swiglu_bw_packed(g_in, xv)
            else:
                sx = [int(v) for v in xv.shape]
                h = sx[-1] // 2
                beg_a, end_a = [0] * len(sx), list(sx)
                end_a[-1] = h
                beg_g, end_g = [0] * len(sx), list(sx)
                beg_g[-1] = h
                av = ttnn.slice(xv, beg_a, end_a)
                gv = ttnn.slice(xv, beg_g, end_g)
                sg = ttnn.silu(gv)
                da = ttnn.multiply(g_in, sg)
                ttnn.deallocate(sg)
                ga = ttnn.multiply(g_in, av)
                dg = ttnn.silu_bw(ga, gv)[0]
                ttnn.deallocate(ga)
                ttnn.deallocate(av)
                ttnn.deallocate(gv)
                dxg = ttnn.concat([da, dg], dim=-1)
                ttnn.deallocate(da)
                ttnn.deallocate(dg)
            xg_t.add_grad(dxg)
        return bw

    return ag._tape(out_v, [xg_t], make, reads=(0,))


def swiglu_split(a, g):
    """Fused SwiGLU `a * silu(g)` from separate `(a, g)`, taped or untaped."""
    if not ops.taping():
        if eligible_fwd_split(a, g):
            return swiglu_fwd_split(a, g)
        sg = ttnn.silu(g)
        out = ttnn.multiply(a, sg)
        ttnn.deallocate(sg)
        return out

    import sys as _sys; ag = _sys.modules["tt_bio.autograd"]
    a_t, g_t = ag._wrap(a), ag._wrap(g)
    av, gv = a_t.value, g_t.value
    if not eligible_fwd_split(av, gv):
        sg = ttnn.silu(g)
        out = ttnn.multiply(a, sg)
        ttnn.deallocate(sg)
        return out

    with ops.suspend_tape():
        out_v = swiglu_fwd_split(av, gv)
    if not (a_t.requires_grad or g_t.requires_grad):
        return ag.Tensor(out_v, requires_grad=False)

    def make():
        def bw(g_in):
            a_cur, g_cur = a_t.value, g_t.value
            if a_t.requires_grad and g_t.requires_grad and eligible_bw_split(g_in, a_cur, g_cur):
                da, dg = swiglu_bw_split(g_in, a_cur, g_cur)
                a_t.add_grad(da)
                g_t.add_grad(dg)
                return
            if a_t.requires_grad:
                sg = ttnn.silu(g_cur)
                a_t.add_grad(ttnn.multiply(g_in, sg))
                ttnn.deallocate(sg)
            if g_t.requires_grad:
                ga = ttnn.multiply(g_in, a_cur)
                g_t.add_grad(ttnn.silu_bw(ga, g_cur)[0])
                ttnn.deallocate(ga)
        return bw

    reads = tuple(i for i, need in ((0, g_t.requires_grad), (1, a_t.requires_grad or g_t.requires_grad)) if need)
    return ag._tape(out_v, [a_t, g_t], make, reads=reads)


def _unfused_packed(xg):
    sx = [int(v) for v in xg.shape]
    h = sx[-1] // 2
    beg_a, end_a = [0] * len(sx), list(sx)
    end_a[-1] = h
    beg_g, end_g = [0] * len(sx), list(sx)
    beg_g[-1] = h
    a = ttnn.slice(xg, beg_a, end_a)
    g = ttnn.slice(xg, beg_g, end_g)
    sg = ttnn.silu(g)
    out = ttnn.multiply(a, sg)
    ttnn.deallocate(a)
    ttnn.deallocate(g)
    ttnn.deallocate(sg)
    return out


def _fc_mm_gate_plan(x, w12, ckc, allow_padded_m: bool = False):
    """`(cfg, grid, ckc, rfd4_sfpu, gate_group)` for pairwise-interleaved `mm_gate.gated` on `Transition`, or None.

    Uses fp32 DEST + single-pass `rfd4_swiglu_fwd_f32_tile` (RNE bf16) so numerics match `swiglu_packed`
    unless `tok_min_mm_f16` opts into bf16 accumulation (`gate_group=4`, 8 DEST slots). Block sizes are chosen
    for minimal padding under `n_align=2` (`layout_pair`)."""
    from .. import mm_gate as _MG
    from ..tenstorrent import lever as _lever
    if (x.layout != ttnn.TILE_LAYOUT or w12.layout != ttnn.TILE_LAYOUT
            or x.is_sharded() or w12.is_sharded() or len(w12.shape) != 2):
        return None
    mmg_b8 = _lever("tok_mmgate_lofi_b8")
    if x.dtype not in ((ttnn.bfloat16, ttnn.bfloat8_b) if mmg_b8 else (ttnn.bfloat16,)):
        return None
    if w12.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b):
        return None
    x_s = [int(d) for d in x.shape]
    x_ps = [int(d) for d in x.padded_shape]
    w_ps = [int(d) for d in w12.padded_shape]
    if [int(d) for d in w12.shape] != w_ps:
        return None
    if allow_padded_m:
        if x_s[:-2] != x_ps[:-2] or x_s[-1] != x_ps[-1]:
            return None
        rows = 1
        for d in x_ps[:-1]:
            rows *= d
    else:
        if x_s != x_ps:
            return None
        rows = x.volume() // x_ps[-1]
    n2 = w_ps[-1]
    kt = w_ps[0] // TILE
    if rows % TILE or kt <= 0 or n2 % (2 * TILE):
        return None
    gs = x.device().compute_with_storage_grid_size()
    grid = (int(gs.x), int(gs.y))
    lay = _MG.layout_pair(rows, n2, grid)
    if lay is None:
        return None
    _, nt_core, mt_core = lay
    # Default: fp32 DEST + exact single-pass RFD4 SwiGLU SFPU (parity-preserving).
    # `tok_min_mm_f16` stays opt-in only via explicit probe; keep fp32 acc here so Rg does not drift.
    fp32_acc = bool(getattr(ckc, "fp32_dest_acc_en", True))
    dmax = 4 if fp32_acc else 8
    # Exact M-tile divisor (zero tail waste):
    # - mt_core <= 6: run the whole share in one block (WH 8x9 336 b4 mt_core=5: 371.9 us vs 493.0 at mb=4).
    # - mt_core > 6: largest even divisor in (4, 2) (BH 11x10 mt_core=26 -> mb=2: 672.2 us vs 739.8 at mb=8).
    mb = (mt_core if mt_core <= 6
          else next((b for b in (4, 2) if mt_core % b == 0), 4))
    # Largest even N_block <= 12 dividing nt_core (WH 8x9 nt_core=24 -> nb=12; BH 11x10 nt_core=18 -> nb=6).
    nb = next((b for b in (12, 10, 8, 6, 4, 2) if nt_core % b == 0), 8 if nt_core >= 8 else 4)
    kb = 8 if (gx := grid[0] * grid[1]) > 80 and kt % 8 == 0 else (4 if kt % 4 == 0 else 2)
    # Legal sub-block tiling (mb, nb) within DEST capacity.
    sh, sw = 1, 1
    for h in range(min(mb, dmax), 0, -1):
        if mb % h:
            continue
        for w in range(min(nb, dmax // h), 0, -1):
            if nb % w == 0 and h * w > sh * sw:
                sh, sw = h, w
    rfd4_sfpu = fp32_acc
    gate_group = 2 if fp32_acc else 4
    if mmg_b8 and gx > 80 and fp32_acc:
        # M=8192 (128 b128 l64, mt_core=26, nt_core=18, kt=24): (4,12,6,4,1) LoFi beats (2,8,6,2,2)
        # 0.5101 vs 0.5895 ms @1350 with identical rel_rms=0.036695 (screen_r2_8192.jsonl).
        if mt_core == 26 and nt_core == 18 and kt == 24:
            mb, kb, nb, sh, sw = 4, 12, 6, 4, 1
        ckc = type(ckc)(
            math_fidelity=ttnn.MathFidelity.LoFi,
            math_approx_mode=ckc.math_approx_mode,
            fp32_dest_acc_en=True,
            packer_l1_acc=ckc.packer_l1_acc,
        )
    return (mb, kb, nb, sh, sw), grid, ckc, rfd4_sfpu, gate_group


def init_transition_weights(mod, inner: int, wd) -> None:
    """Attach pairwise `fc_mm_gate`, packed `fc_xg` (`[D, 2*H]`), or split `(fc_x, fc_g)` to `Transition`."""
    from ..tenstorrent import lever as _lever
    if _lever("tok_fc_mm_gate") and not ops.taping() and packed_w12_eligible(mod.dtype, inner):
        from .. import mm_gate as _MG
        # mm_gate computes silu(x @ W1) * (x @ W2); Transition computes a * silu(g) where a = w[:inner], g = w[inner:].
        def _interleave(w):
            return _MG.interleave(w[inner:].t().contiguous(), w[:inner].t().contiguous(), TILE)
        mod.fc_mm_gate = mod.torch_to_tt("swish_linear.0.weight", transform=_interleave, dtype=wd)
        mod.fc_xg = None
        mod.fc_x = None
        mod.fc_g = None
        return
    mod.fc_mm_gate = None
    if packed_w12_eligible(mod.dtype, inner):
        mod.fc_xg = mod.torch_to_tt("swish_linear.0.weight", transform=lambda w: w.t(), dtype=wd)
        mod.fc_x = None
        mod.fc_g = None
    else:
        mod.fc_xg = None
        mod.fc_x = mod.torch_to_tt("swish_linear.0.weight", transform=lambda w: w[:inner].t(), dtype=wd)
        mod.fc_g = mod.torch_to_tt("swish_linear.0.weight", transform=lambda w: w[inner:].t(), dtype=wd)


def transition_hidden(mod, x, gate_fuse_taped: bool, mul_silu_fn):
    """Compute SwiGLU hidden activation `h` for `Transition` (mm_gate, packed W12, or split fallback)."""
    c = mod.wckc
    if getattr(mod, "fc_mm_gate", None) is not None and not ops.taping():
        plan = _fc_mm_gate_plan(x, mod.fc_mm_gate, c)
        if plan is not None:
            from .. import mm_gate as _MG
            from ..tenstorrent import lever as _lever
            cfg, grid, ckc, rfd4_sfpu, gate_group = plan
            out_dt = (
                ttnn.bfloat8_b
                if (_lever("tok_mmgate_lofi_b8") and grid[0] * grid[1] > 80 and rfd4_sfpu)
                else mod.dtype
            )
            out = _MG.gated(
                x, mod.fc_mm_gate, cfg, ckc, grid, out_dtype=out_dt,
                pair_interleave=True, rfd4_sfpu=rfd4_sfpu, gate_group=gate_group,
            )
            if out is not None:
                return out
        raise RuntimeError("tok_fc_mm_gate: mm_gate.gated declined a Transition call with pairwise weight")
    if getattr(mod, "fc_xg", None) is not None:
        xg = mod._lin(x, mod.fc_xg, dtype=mod.dtype, compute_kernel_config=c)
        h = swiglu_packed(xg)
        ttnn.deallocate(xg)
        return h
    a = mod._lin(x, mod.fc_x, dtype=mod.dtype, compute_kernel_config=c)
    if gate_fuse_taped and ops.taping():
        g = mod._lin(x, mod.fc_g, dtype=mod.dtype, activation=None, compute_kernel_config=c)
        if SWIGLU_FUSED and eligible_fwd_split(getattr(a, "value", a), getattr(g, "value", g)):
            h = swiglu_split(a, g)
        else:
            h = mul_silu_fn(a, g)
    else:
        g = mod._lin(x, mod.fc_g, dtype=mod.dtype, activation="silu", compute_kernel_config=c)
        h = ttnn.multiply(g, a)
    ttnn.deallocate(a)
    ttnn.deallocate(g)
    return h
