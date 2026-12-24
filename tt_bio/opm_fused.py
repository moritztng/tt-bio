"""Fused non-materialised OuterProductMean (`kernels/opm_fused`).

Computes::

    O[i, j, c, d] = sum_{s} a[i, c, s] * b[j, d, s]
    z_out[0, i, j, k] = (z_in[0, i, j, k] +) bias[k] + sum_{c,d} O[i, j, c, d] * W_o[c*32 + d, k]

for C = D = 32 in one Blackhole program without materialising the `[I, J, 1024]` outer-product
intermediate or its relayout copy to DRAM (saving ~2.2 GB/call at I = J = 512). Keeps the exact
`(a @ b^T) @ W_o` contraction order of standard OPM. Safe for in-place `z_out == z_in`.
"""
from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "opm_fused"
W_CB, BIAS_CB, B_CB, A_CB, Z_CB, O_ACC_CB = 0, 1, 2, 3, 4, 5
O_CB, Y_CB, SYNC_CB, DONE_CB, OUT_CB = 24, 25, 26, 27, 16
TILE = 32
TILE_BYTES = 2048
FP32_TILE_BYTES = 4096
_L1_BUDGET = 1200 * 1024  # headroom below BH 1.5 MB L1
_WH_L1_BUDGET = 1150 * 1024  # headroom below WH B0 ~1.18 MiB usable CB cap (1186110 B)
# On WH B0, reader_chunked.cpp re-reads b[jt, 0..31, 0..ST-1] from DRAM per (jt, ig) item
# (N_IGROUPS ~ 22-25 at I=512). Across all 5 .103 grade sets (1000 MHz, 46 complexes total),
# opm_fused_chunked flips from win (-0.14%..-0.70% at msa=3359..3388, -2.7%..-4.6% at S=35)
# to monotonic regression (+0.08%..+0.91% at msa=4759..5444 up to +1.68%..+1.97% at 10.6k..13.2k).
_WH_CHUNKED_MAX_ST = 128  # S <= 4096
_CACHE: dict = {}

STATS = [0, 0]
CHUNKED_STATS = [0, 0]
R_PACE = 8
MCAST = True
STAGGER = True


def _l1_budget() -> int:
    from .tenstorrent import is_wormhole
    return _WH_L1_BUDGET if is_wormhole() else _L1_BUDGET


def _pick_jb(jt: int, st: int, kt: int, has_resid: bool, ncores: int) -> int:
    """Largest j-tile group width `jb` fitting `_l1_budget()` with enough groups for good balance."""
    fixed_tiles = 32 * kt + kt + 2 * st + 64 + 64 + (4 * kt if has_resid else 0) + 4 * kt
    max_b_tiles = (_l1_budget() // TILE_BYTES) - fixed_tiles
    if max_b_tiles < 32 * st:
        return 0
    max_jb = min(jt, max_b_tiles // (32 * st))
    for cand in (4, 2, 1):
        if cand <= max_jb:
            return cand
    return 0


def _chunked_l1_bytes(ib: int, sb: int, kb: int, kt: int, has_resid: bool) -> int:
    w_res = kt <= kb
    w_tiles = 32 * kt if w_res else 32 * kb
    y_tiles = 32 if w_res else ib * 32
    io_tiles = 2 * kt if w_res else 2 * kb
    bf16_tiles = (
        w_tiles
        + kt
        + 2 * 32 * sb
        + 2 * ib * sb
        + 32
        + y_tiles
        + 4
        + io_tiles
        + (io_tiles if has_resid else 0)
    )
    return ib * 32 * FP32_TILE_BYTES + bf16_tiles * TILE_BYTES


def _pick_chunked_cfg(kt: int, has_resid: bool) -> tuple[int, int, int] | None:
    """Pick `(ib, sb, kb)` fitting `_l1_budget()` for the chunked-S + chunked-K kernel."""
    budget = _l1_budget()
    cands = (
        ((3, 2, kt), (4, 1, kt), (2, 2, kt), (2, 1, kt))
        if kt <= 4
        else ((3, 2, 2), (4, 1, 2), (2, 4, 2), (2, 2, 2), (2, 1, 2), (1, 1, 2), (1, 1, 1))
    )
    for ib, sb, kb in cands:
        if _chunked_l1_bytes(ib, sb, kb, kt, has_resid) <= budget:
            return (ib, sb, kb)
    return None


def eligible_chunked(a, b, w, bias_rep, z_in, I: int, J: int, c_z: int,
                     chunked_cfg: tuple[int, int, int] | None = None) -> str | None:
    """Eligibility check for the chunked-S + chunked-K OPM kernel (BH and WH)."""
    why = _eligible_common(a, b, w, bias_rep, z_in, I, J, c_z)
    if why is not None:
        return why
    from .tenstorrent import is_wormhole
    st = int(a.padded_shape[2]) // TILE
    if is_wormhole() and st > _WH_CHUNKED_MAX_ST:
        return "wh_st"
    kt = c_z // TILE
    has_resid = z_in is not None
    cfg = chunked_cfg if chunked_cfg is not None else _pick_chunked_cfg(kt, has_resid)
    if cfg is None or _chunked_l1_bytes(*cfg, kt, has_resid) > _l1_budget():
        return "l1"
    return None


def _eligible_common(a, b, w, bias_rep, z_in, I: int, J: int, c_z: int) -> str | None:
    if a is None or a.device() is None:
        return "nodev"
    if I < TILE or J < TILE or c_z < TILE:
        return "range"
    if I % TILE or J % TILE or c_z % TILE:
        return "align"
    if z_in is not None and tuple(z_in.shape) != (1, I, J, c_z):
        return "zshape"
    checks = (("a", a), ("b", b), ("w", w), ("bias", bias_rep))
    if z_in is not None:
        checks += (("z_in", z_in),)
    for name, t in checks:
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            return f"fmt:{name}"
    if int(a.padded_shape[0]) != I or int(a.padded_shape[1]) != TILE:
        return "ashape"
    st = int(a.padded_shape[2]) // TILE
    if st < 1 or int(b.padded_shape[0]) != J * TILE or int(b.padded_shape[1]) != st * TILE:
        return "bshape"
    if int(w.padded_shape[0]) != TILE * TILE or int(w.padded_shape[1]) != c_z:
        return "wshape"
    return None


def eligible(a, b, w, bias_rep, z_in, I: int, J: int, c_z: int) -> str | None:
    why = _eligible_common(a, b, w, bias_rep, z_in, I, J, c_z)
    if why is not None:
        return why
    st = int(a.padded_shape[2]) // TILE
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    jb = _pick_jb(J // TILE, st, c_z // TILE, z_in is not None, g.x * g.y)
    if jb == 0:
        return "l1"
    return None


def _mcast_args(device, gx: int, gy: int):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return ([lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
            [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)])


def _assign_cores(I: int, jt: int, jb_cap: int, ncores: int):
    groups = []
    j0 = 0
    while j0 < jt:
        nj = min(jb_cap, jt - j0)
        groups.append((j0, nj))
        j0 += nj
    total_w = sum(nj for _, nj in groups)
    c_alloc = [max(1, (ncores * nj) // total_w) for _, nj in groups]
    while sum(c_alloc) > ncores:
        idx = max(range(len(groups)), key=lambda g: c_alloc[g] / groups[g][1])
        c_alloc[idx] -= 1
    while sum(c_alloc) < ncores:
        idx = min(range(len(groups)), key=lambda g: c_alloc[g] / groups[g][1])
        c_alloc[idx] += 1
    plan = []
    for (jt0, njt), nc in zip(groups, c_alloc):
        total_u = I * njt
        base, rem = divmod(total_u, nc)
        u = 0
        for ci in range(nc):
            nu = base + (1 if ci < rem else 0)
            plan.append((jt0, njt, u, nu))
            u += nu
    while len(plan) < ncores:
        plan.append((0, 0, 0, 0))
    return plan


def _build(a, b, w, bias_rep, z_in, z_out, I: int, J: int, c_z: int, st: int, fidelity,
           r_pace: int, mcast: bool, stagger: bool):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    ncores = gx * gy
    jt, kt = J // TILE, c_z // TILE
    has_resid = z_in is not None
    jb_cap = _pick_jb(jt, st, kt, has_resid, ncores)
    use_mcast = bool(mcast) and ncores > 1
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, tiles):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
        return ttnn.CBDescriptor(total_size=tiles * TILE_BYTES, core_ranges=core_grid, format_descriptors=[fmt])

    cbs = [
        cb(W_CB, 32 * kt),
        cb(BIAS_CB, kt),
        cb(B_CB, jb_cap * 32 * st),
        cb(A_CB, 2 * st),
        cb(O_CB, 64),
        cb(Y_CB, 64),
        cb(SYNC_CB, 2),
        cb(DONE_CB, 2),
        cb(OUT_CB, 4 * kt),
    ]
    if has_resid:
        cbs.append(cb(Z_CB, 4 * kt))

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (jt0, njt, u0, nu) in enumerate(_assign_cores(I, jt, jb_cap, ncores)):
        cx, cy = c % gx, c // gx
        rot = (c % nu) if (stagger and nu > 1) else 0
        rd[cx][cy] = [jt0, njt, u0, nu, rot, int(c == 0)]
        cp[cx][cy] = [njt, u0, nu, rot]
        wr[cx][cy] = [jt0, njt, u0, nu, rot]

    mc_args, sems = _mcast_args(dev, gx, gy) if use_mcast else ([], [])
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    z_acc_t = z_in if has_resid else z_out
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[st, jt, kt, int(has_resid), int(r_pace), int(use_mcast)]
        + acc(a) + acc(b) + acc(w) + acc(bias_rep) + acc(z_acc_t),
        runtime_args=rd, common_runtime_args=[0, 0, 0, 0, 0] + mc_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[st, kt, int(has_resid)],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[jt, kt] + acc(z_out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc": mc_args}


def _build_chunked(a, b, w, bias_rep, z_in, z_out, I: int, J: int, c_z: int, st: int, fidelity,
                   r_pace: int, cfg: tuple[int, int, int]):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    jt, kt = J // TILE, c_z // TILE
    has_resid = z_in is not None
    ib, sb, kb = cfg
    w_res = kt <= kb
    n_igroups = (I + gy * ib - 1) // (gy * ib)
    total_items = jt * n_igroups
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, tiles, dtype=ttnn.bfloat16, tile_bytes=TILE_BYTES):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
        return ttnn.CBDescriptor(total_size=tiles * tile_bytes, core_ranges=core_grid, format_descriptors=[fmt])

    w_tiles = 32 * kt if w_res else 32 * kb
    y_tiles = 32 if w_res else ib * 32
    io_tiles = 2 * kt if w_res else 2 * kb
    cbs = [
        cb(W_CB, w_tiles),
        cb(BIAS_CB, kt),
        cb(B_CB, 2 * 32 * sb),
        cb(A_CB, 2 * ib * sb),
        cb(O_ACC_CB, ib * 32, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(O_CB, 32),
        cb(Y_CB, y_tiles),
        cb(SYNC_CB, 2),
        cb(DONE_CB, 2),
        cb(OUT_CB, io_tiles),
    ]
    if has_resid:
        cbs.append(cb(Z_CB, io_tiles))

    phys = lambda cx, cy: dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    y0 = phys(0, 0).y
    y1 = phys(0, gy - 1).y
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    base, rem = divmod(total_items, gx)
    item0 = 0
    for cx in range(gx):
        n_items = base + (1 if cx < rem else 0)
        px = phys(cx, 0).x
        for cy in range(gy):
            rd[cx][cy] = [item0, n_items, cy, px]
            cp[cx][cy] = [item0, n_items, cy]
            wr[cx][cy] = [item0, n_items, cy]
        item0 += n_items

    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in (0, 1)]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    z_acc_t = z_in if has_resid else z_out
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader_chunked.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[st, jt, kt, int(has_resid), sb, kb, ib, I, gy, n_igroups, int(r_pace)]
        + acc(a) + acc(b) + acc(w) + acc(bias_rep) + acc(z_acc_t),
        runtime_args=rd, common_runtime_args=[0, 0, 0, 0, 0, y0, y1],
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute_chunked.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[st, kt, int(has_resid), sb, kb, ib, I, gy, n_igroups],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer_chunked.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[jt, kt, kb, ib, I, gy, n_igroups] + acc(z_out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc": [y0, y1]}


def run(a, b, w, bias_rep, z_in, I: int, J: int, c_z: int, compute_kernel_config=None,
        in_place: bool = False, r_pace: int | None = None, mcast: bool | None = None,
        stagger: bool | None = None, allow_chunked: bool = False,
        chunked_cfg: tuple[int, int, int] | None = None):
    """Run fused non-materialised OPM kernel, returning `[1, I, J, c_z]` DRAM bf16 tensor or None."""
    use_chunked = False
    why = eligible(a, b, w, bias_rep, z_in, I, J, c_z)
    if why is not None:
        if not allow_chunked:
            STATS[1] += 1
            return None
        why_c = eligible_chunked(a, b, w, bias_rep, z_in, I, J, c_z, chunked_cfg=chunked_cfg)
        if why_c is not None:
            CHUNKED_STATS[1] += 1
            return None
        use_chunked = True
    dev = a.device()
    st = int(a.padded_shape[2]) // TILE
    z_out = (z_in if (in_place and z_in is not None)
             else ttnn.allocate_tensor_on_device(ttnn.Shape([1, I, J, c_z]), ttnn.bfloat16,
                                                 ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG))
    fid = (getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
           if compute_kernel_config is not None else ttnn.MathFidelity.HiFi4)
    rp = R_PACE if r_pace is None else int(r_pace)
    from .tenstorrent import device_generation
    g = dev.compute_with_storage_grid_size()
    if use_chunked:
        rp = 0 if r_pace is None else int(r_pace)
        cfg = chunked_cfg if chunked_cfg is not None else _pick_chunked_cfg(c_z // TILE, z_in is not None)
        key = ("chunked", device_generation(), st, I, J, c_z, z_in is not None, str(fid), rp, cfg, g.x, g.y)
        e = _CACHE.get(key)
        if e is None:
            e = _CACHE[key] = _build_chunked(a, b, w, bias_rep, z_in, z_out, I, J, c_z, st, fid, rp, cfg)
    else:
        mc = MCAST if mcast is None else bool(mcast)
        st_flag = STAGGER if stagger is None else bool(stagger)
        key = (device_generation(), st, I, J, c_z, z_in is not None, str(fid), rp, mc, st_flag, g.x, g.y)
        e = _CACHE.get(key)
        if e is None:
            e = _CACHE[key] = _build(a, b, w, bias_rep, z_in, z_out, I, J, c_z, st, fid, rp, mc, st_flag)
    reader, _, writer = e["kernels"]
    z_in_addr = z_in.buffer_address() if z_in is not None else z_out.buffer_address()
    reader.common_runtime_args = [
        a.buffer_address(), b.buffer_address(), w.buffer_address(), bias_rep.buffer_address(), z_in_addr,
    ] + e["mc"]
    writer.common_runtime_args = [z_out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["sems"], cbs=e["cbs"])
    io = [a, b, w, bias_rep, z_out] if (z_in is None or z_in is z_out) else [a, b, w, bias_rep, z_in, z_out]
    ttnn.generic_op(io, pd)
    if use_chunked:
        CHUNKED_STATS[0] += 1
    else:
        STATS[0] += 1
    return z_out
