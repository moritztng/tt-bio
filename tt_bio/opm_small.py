"""Fused shallow-MSA OuterProductMean contraction + bias + residual (`kernels/opm_small`).

Computes::

    z_out[0, i, j, k] = (z_in[0, i, j, k] +) bias[k] + sum_{s=0..R-1} sum_{d=0..31} b[s, j, d] * A[s, i, d, k]

in one Blackhole 120-core program, eliminating `ttnn.repeat(b)`, the 67 MB intermediate `part`,
the separate `bias` add, and the separate residual `add_`. Safe for in-place `z_out == z_in`
(each core owns disjoint `(i, jt)` units and reads `z_in` before computing and writing `z_out`).
"""
from __future__ import annotations

from pathlib import Path

import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "opm_small"
B_CB, BIAS_CB, A_CB, Z_CB, OUT_CB = 0, 1, 2, 3, 16
TILE = 32
TILE_BYTES = 2048
_L1_BUDGET = 900 * 1024  # generous headroom below BH 1.5 MB L1
_CACHE: dict = {}

STATS = [0, 0]  # [served, declined]
R_PACE = 4      # tiles per NOC read barrier (4 = 1 unit for c_z=128)
MCAST = True
STAGGER = True


def cb_bytes(R: int, jt: int, kt: int, has_resid: bool, pipe: int = 4) -> int:
    """L1 CB bytes per core for `(R, jt, kt, has_resid)`."""
    tiles = R * jt + kt + 2 * R * kt + (pipe * kt if has_resid else 0) + pipe * kt
    return tiles * TILE_BYTES


def split_units(total_units: int, ncores: int) -> list[tuple[int, int]]:
    """Even contiguous split of `total_units` across `ncores`: `[(u0, nu), ...]`."""
    base, rem = divmod(total_units, ncores)
    out, u = [], 0
    for c in range(ncores):
        nu = base + (1 if c < rem else 0)
        out.append((u, nu))
        u += nu
    return out


def eligible(b, A, bias_rep, z_in, R: int, I: int, J: int, c_z: int) -> str | None:
    """Return None when `opm_small` can serve the call, else a short reason string."""
    from .tenstorrent import is_wormhole
    if is_wormhole():
        return "wormhole"
    if b is None or b.device() is None:
        return "nodev"
    if R < 1 or R > 8 or I < TILE or J < TILE or c_z < TILE:
        return "range"
    if I % TILE or J % TILE or c_z % TILE:
        return "align"
    if z_in is not None and tuple(z_in.shape) != (1, I, J, c_z):
        return "zshape"
    checks = (("b", b), ("bias", bias_rep))
    if A is not None:
        checks += (("A", A),)
    if z_in is not None:
        checks += (("z_in", z_in),)
    for name, t in checks:
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            return f"fmt:{name}"
    if int(b.padded_shape[-1]) != TILE:
        return "d32"
    if A is not None and int(A.padded_shape[-2]) != TILE:
        return "d32"
    jt, kt = J // TILE, c_z // TILE
    if cb_bytes(R, jt, kt, z_in is not None) > _L1_BUDGET:
        return "l1"
    return None


def _mcast_args(device, gx: int, gy: int):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return ([lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
            [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)])


def _build(b, A, bias_rep, z_in, z_out, R: int, I: int, J: int, c_z: int, fidelity, r_pace: int,
           mcast: bool, stagger: bool):
    dev = b.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    ncores = gx * gy
    jt, kt = J // TILE, c_z // TILE
    has_resid = z_in is not None
    pipe = 4
    use_mcast = bool(mcast) and ncores > 1
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, tiles):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=TILE_BYTES)
        return ttnn.CBDescriptor(total_size=tiles * TILE_BYTES, core_ranges=core_grid, format_descriptors=[fmt])

    cbs = [cb(B_CB, R * jt), cb(BIAS_CB, kt), cb(A_CB, 2 * R * kt), cb(OUT_CB, pipe * kt)]
    if has_resid:
        cbs.append(cb(Z_CB, pipe * kt))

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (u0, nu) in enumerate(split_units(I * jt, ncores)):
        cx, cy = c % gx, c // gx
        rot = (c % nu) if (stagger and nu > 1) else 0
        rd[cx][cy] = [u0, nu, rot, int(c == 0)]
        cp[cx][cy] = [u0, nu, rot]
        wr[cx][cy] = [u0, nu, rot]

    mc_args, sems = _mcast_args(dev, gx, gy) if use_mcast else ([], [])
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    z_acc_t = z_in if has_resid else z_out
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[R, I, jt, kt, int(has_resid), int(r_pace), int(use_mcast)]
        + acc(b) + acc(bias_rep) + acc(A) + acc(z_acc_t),
        runtime_args=rd, common_runtime_args=[0, 0, 0, 0] + mc_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[R, jt, kt, int(has_resid)],
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt] + acc(z_out),
        runtime_args=wr, common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc": mc_args}


def run(b, A, bias_rep, z_in, R: int, I: int, J: int, c_z: int, compute_kernel_config=None,
        in_place: bool = False, r_pace: int | None = None, mcast: bool | None = None,
        stagger: bool | None = None):
    """Run fused shallow-MSA OPM kernel, returning `[1, I, J, c_z]` DRAM bf16 tensor or None if declined."""
    why = eligible(b, A, bias_rep, z_in, R, I, J, c_z)
    if why is not None:
        STATS[1] += 1
        return None
    dev = b.device()
    z_out = (z_in if (in_place and z_in is not None)
             else ttnn.allocate_tensor_on_device(ttnn.Shape([1, I, J, c_z]), ttnn.bfloat16,
                                                 ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG))
    fid = (getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
           if compute_kernel_config is not None else ttnn.MathFidelity.HiFi4)
    rp = R_PACE if r_pace is None else int(r_pace)
    mc = MCAST if mcast is None else bool(mcast)
    st = STAGGER if stagger is None else bool(stagger)
    g = dev.compute_with_storage_grid_size()
    key = (R, I, J, c_z, z_in is not None, str(fid), rp, mc, st, g.x, g.y)
    e = _CACHE.get(key)
    if e is None:
        e = _CACHE[key] = _build(b, A, bias_rep, z_in, z_out, R, I, J, c_z, fid, rp, mc, st)
    reader, _, writer = e["kernels"]
    z_in_addr = z_in.buffer_address() if z_in is not None else z_out.buffer_address()
    reader.common_runtime_args = [b.buffer_address(), bias_rep.buffer_address(), A.buffer_address(), z_in_addr] + e["mc"]
    writer.common_runtime_args = [z_out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["sems"], cbs=e["cbs"])
    io = [b, bias_rep, A, z_out] if (z_in is None or z_in is z_out) else [b, bias_rep, A, z_in, z_out]
    ttnn.generic_op(io, pd)
    STATS[0] += 1
    return z_out
