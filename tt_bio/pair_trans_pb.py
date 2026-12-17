"""Fused Blackhole Pairformer Transition(z) + optional AttentionPairBias._pair_bias kernel.

Replaces the 3-op sequence:
  pair_ln(z) -> pair_swiglu_ws(x_norm, resid=z) -> pair_ln_proj_hm(z')
with ONE single-pass Blackhole kernel (`kernels/pair_trans_pb/`):
  - Cuts DRAM traffic 2x (268.4 MB -> 134.2 MB/call: read z once, write z' once; pb_hm -> L1).
  - Uses uniform bf16 resident weights (2D multicast) -> ZERO reconfig_data_format across SwiGLU+fc3.
  - Stage-major batched (`CMP_BATCH = 2 or 4`): 1-2 mm_block_init_short for ALL fc1+fc2 across B rows,
    1-2 mul_tiles_init for gate, 1 mm_block_init_short for fc3, fused (xc*rstd)*gamma+beta LN tail.
  - Also serves standalone Transition(z) (`HM = 0`, e.g. MSA / Confidence / PairConditioning).
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_trans_pb"
TILE = 32

# Tunables (bench-swept on Blackhole .33)
CMP_BATCH = 4
J_CHUNK = 8
RB = 4
WB = 4
R_PACE = 1
W_MCAST = True
STAGGER = True
HM_SPLIT = None       # None -> 2 for L1 pb_hm, 4 for DRAM
HM_U_STRIDE = 17
FC2_SEP = 1
FC3_SEP = 1
LN_FUSE_TAIL = 1
LN_FIDELITY = "HiFi4"
LN_RFID = "HiFi2"
LN_QFID = None
LN_CFID = None
LN_GFID = None
ABL = 0               # bench-only: 1=skip compute, 2=skip reader x DRAM, 4=skip writer DRAM/L1

_CACHE: dict = {}
STATS = [0, 0, 0]     # (trans_only served, trans_pb served, declined)


def _cb(idx, core_grid, tiles, dtype=ttnn.bfloat16):
    tb = MG.tile_bytes(dtype)
    return ttnn.CBDescriptor(
        total_size=tiles * tb,
        core_ranges=core_grid,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tb)],
    )


def _mcast_args(device, gx, gy):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return (
        [lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
        [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)],
    )


def _lcf(dev):
    if not hasattr(ttnn, "get_memory_view") or not hasattr(dev, "id"):
        return 1 << 30
    lcf = ttnn.get_memory_view(dev, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    return min(lcf) if isinstance(lcf, (list, tuple)) else lcf


def _split_rows(m, ncores, step=1):
    chunks = m // step
    base, rem = divmod(chunks, ncores)
    out, cur = [], 0
    for c in range(ncores):
        n = (base + (c < rem)) * step
        out.append((cur, n))
        cur += n
    return out


def _u_stride(n_units: int, req: int) -> int:
    if req <= 1 or n_units <= 1:
        return 1
    s = req | 1
    while math.gcd(s, n_units) != 1:
        s += 2
    return s


def _cb_bytes(kt: int, nh: int, ct: int, mb: int, j_chunk: int, hm: int, rb: int, wb: int,
              fc2_sep: int, fc3_sep: int, do_resid: bool) -> int:
    bf = (
        kt * 2 * nh                         # cb_w12
        + nh * ct                           # cb_w3
        + max(2 * wb, mb + wb) * ct         # cb_out
        + mb * j_chunk                      # cb_gate
        + (mb * j_chunk if fc2_sep else 0)  # cb_fc2
        + mb * nh                           # cb_hid
        + mb * kt                           # cb_x
        + max(2 * rb, mb + rb) * kt         # cb_xraw
        + 2 * kt                            # cb_gamma, cb_beta
        + 1                                 # cb_scaler
    )
    if hm:
        bf += (
            hm                              # cb_stage (c_15)
            + mb * ct                       # cb_zb
            + 3 * kt                        # cb_wpb, cb_gpb, cb_bpb
            + mb                            # cb_pbtmp
            + max(2 * wb, mb + wb)          # cb_pbout
        )
    fp = (
        1                                   # cb_eps
        + 3 * mb                            # cb_mean, cb_var, cb_rstd
        + 2 * mb * kt                       # cb_xc, cb_tmp
        + (mb * ct if (do_resid and fc3_sep) else 0)  # cb_fc3
    )
    return bf * MG.tile_bytes(ttnn.bfloat16) + fp * MG.tile_bytes(ttnn.float32)


def _hm_step(pb_out, hm: int, m: int) -> int:
    if not hm:
        return 1
    req = HM_SPLIT
    if req is None:
        req = 2 if pb_out.memory_config().buffer_type == ttnn.BufferType.L1 else 4
    return req if (req > 0 and m % req == 0) else 16


def _build(z, w12, w3, gz, bz, z_out, pb_args, grid, fidelity, eps, kt, nh, ct, mt, hm,
           mb, j_chunk, rb, wb, r_pace, mcast, u_stride, fc2_sep, fc3_sep, ln_fuse_tail, do_resid):
    m = 1
    for d in list(z.padded_shape)[:-1]:
        m *= int(d)
    m //= TILE
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    pb_out = pb_args[3] if pb_args is not None else None
    step = _hm_step(pb_out, hm, m)
    splits = _split_rows(m, ncores, step)
    mc, mc_sems = _mcast_args(z.device(), gx, gy) if mcast else ([], [])

    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(ncores):
        r0, n = splits[c]
        cx, cy = c % gx, c // gx
        s = (c % n) if (STAGGER and not hm and n > 0) else 0
        rd[cx][cy] = [r0, n, s, int(c == 0)]
        wr[cx][cy] = [r0, n, s]
        cp[cx][cy] = [n]

    inv = struct.unpack("<I", struct.pack("<f", 1.0 / (kt * TILE)))[0] >> 16
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    rct = [kt, nh, ct, mt, rb, (inv << 16) | inv, eps_bits, u_stride]
    rct += acc(z) + acc(w12) + acc(w3) + acc(gz) + acc(bz)
    if pb_args is not None:
        wpb, gpb, bpb, _ = pb_args
        rct += acc(wpb) + acc(gpb) + acc(bpb)

    rdefs = ([("R_PACE", str(r_pace))] if r_pace else [("R_PACE", "0")])
    rdefs += [("W_MCAST", "1" if mcast else "0"), ("HM", "1" if hm else "0")]
    if ABL:
        rdefs += [("ABL", str(ABL))]

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=rct,
        defines=rdefs,
        runtime_args=rd,
        common_runtime_args=[0] * (8 + len(mc)),
        config=ttnn.ReaderConfigDescriptor(),
    )

    wct = [ct, mt, hm, u_stride] + acc(z_out) + (acc(pb_out) if pb_out is not None else [])
    wdefs = [("W_BATCH", str(wb)), ("HM", "1" if hm else "0")]
    if ABL:
        wdefs += [("ABL", str(ABL))]
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=wct,
        defines=wdefs,
        runtime_args=wr,
        common_runtime_args=[0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )

    cdefs = [
        ("CMP_BATCH", str(mb)),
        ("J_CHUNK", str(j_chunk)),
        ("FC2_SEP", str(fc2_sep)),
        ("FC3_SEP", str(fc3_sep)),
        ("LN_FUSE_TAIL", str(ln_fuse_tail)),
        ("DO_RESID", "1" if do_resid else "0"),
        ("HM", "1" if hm else "0"),
        ("LN_FIDELITY", f"MathFidelity::{LN_FIDELITY}"),
        ("LN_RFID", f"MathFidelity::{LN_RFID}"),
        ("LN_QFID", f"MathFidelity::{LN_QFID or LN_FIDELITY}"),
        ("LN_CFID", f"MathFidelity::{LN_CFID or LN_FIDELITY}"),
        ("LN_GFID", f"MathFidelity::{LN_GFID or LN_FIDELITY}"),
    ]
    if ABL:
        cdefs += [("ABL", str(ABL))]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[kt, nh, ct],
        defines=cdefs,
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
        ),
    )

    cbs = [
        _cb(0, core_grid, kt * 2 * nh),
        _cb(1, core_grid, nh * ct),
        _cb(2, core_grid, max(2 * wb, mb + wb) * ct),
        _cb(3, core_grid, mb * j_chunk),
        _cb(5, core_grid, mb * nh),
        _cb(6, core_grid, mb * kt),
        _cb(7, core_grid, max(2 * rb, mb + rb) * kt),
        _cb(8, core_grid, kt),
        _cb(9, core_grid, kt),
        _cb(10, core_grid, 1),
        _cb(11, core_grid, 1, ttnn.float32),
        _cb(12, core_grid, mb, ttnn.float32),
        _cb(13, core_grid, mb, ttnn.float32),
        _cb(14, core_grid, mb, ttnn.float32),
        _cb(16, core_grid, mb * kt, ttnn.float32),
        _cb(17, core_grid, mb * kt, ttnn.float32),
    ]
    if fc2_sep:
        cbs.append(_cb(4, core_grid, mb * j_chunk))
    if do_resid and fc3_sep:
        cbs.append(_cb(18, core_grid, mb * ct, ttnn.float32))
    if hm:
        cbs += [
            _cb(15, core_grid, hm),
            _cb(19, core_grid, mb * ct),
            _cb(20, core_grid, kt),
            _cb(21, core_grid, kt),
            _cb(22, core_grid, kt),
            _cb(23, core_grid, mb),
            _cb(24, core_grid, max(2 * wb, mb + wb)),
        ]
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": mc_sems, "mc": mc}


def pair_trans_pb(
    z, w12, w3, gz, bz, grid,
    fidelity=ttnn.MathFidelity.HiFi2,
    eps: float = 1e-5,
    resid: bool = True,
    pb=None,
    pb_l1: bool = True,
):
    """Fused Transition(z) (+ optional APB._pair_bias).

    `pb`: optional `(w_pb, gamma_pb, beta_pb)` (all bf16 TILE DRAM, `w_pb` `[C, H]` with `1 <= H <= 32`).
    Returns:
      - if `pb is None`: `z_out` (`z` updated in-place if `resid`, else new DRAM tensor) or None if declined.
      - if `pb is not None`: `(z_out, pb_hm)` where `pb_hm` is `[1, H, S, S]` bf16 TILE (L1 if fits, else DRAM),
        or None if declined.
    """
    from .tenstorrent import _PAIR_L1_CONSUMER_RESERVE, _l1_bank_share, is_wormhole
    if is_wormhole() or ops.taping():
        STATS[2] += 1
        return None
    if (z.dtype != ttnn.bfloat16 or z.layout != ttnn.TILE_LAYOUT
            or z.memory_config().buffer_type != ttnn.BufferType.DRAM
            or w12.dtype != ttnn.bfloat16 or w3.dtype != ttnn.bfloat16
            or gz.dtype != ttnn.bfloat16 or bz.dtype != ttnn.bfloat16):
        STATS[2] += 1
        return None
    kt = int(z.shape[-1]) // TILE
    nh = int(w3.shape[0]) // TILE
    ct = int(w3.shape[-1]) // TILE
    if kt != 4 or ct != 4 or int(z.padded_shape[-1]) != 128 or nh % 4 != 0:
        STATS[2] += 1
        return None

    dev = z.device()
    hm = 0
    mt = 1
    pb_out = None
    pb_args = None
    if pb is not None:
        wpb, gpb, bpb = pb
        shp = [int(d) for d in z.shape]
        if (len(shp) != 4 or shp[0] != 1 or shp[1] != shp[2] or shp[1] % TILE != 0
                or wpb.dtype != ttnn.bfloat16 or gpb.dtype != ttnn.bfloat16 or bpb.dtype != ttnn.bfloat16
                or int(wpb.padded_shape[-1]) != TILE or not (1 <= int(wpb.shape[-1]) <= TILE)):
            STATS[2] += 1
            return None
        hm = int(wpb.shape[-1])
        mt = shp[1] // TILE

    mb = max(1, min(4, int(CMP_BATCH)))
    j_chunk = min(nh, max(4, int(J_CHUNK)))
    if nh % j_chunk != 0:
        j_chunk = 4
    rb = max(1, int(RB))
    wb = max(1, int(WB))
    r_pace = int(R_PACE)
    mcast = bool(W_MCAST) and grid[0] * grid[1] > 1
    u_stride = _u_stride(2 * mt * mt, int(HM_U_STRIDE)) if hm else 1
    fc2_sep = int(FC2_SEP)
    fc3_sep = int(FC3_SEP)
    ln_fuse_tail = int(LN_FUSE_TAIL)

    cb_req = _cb_bytes(kt, nh, ct, mb, j_chunk, hm, rb, wb, fc2_sep, fc3_sep, resid)
    if hm:
        pb_shape = ttnn.Shape([1, hm, mt * TILE, mt * TILE])
        pb_mc = ttnn.L1_MEMORY_CONFIG if pb_l1 else ttnn.DRAM_MEMORY_CONFIG
        share = 0
        if pb_mc.buffer_type == ttnn.BufferType.L1:
            share = _l1_bank_share(pb_shape, 2)
            reserve = max(65536, _PAIR_L1_CONSUMER_RESERVE)
            if _lcf(dev) < share + cb_req + reserve:
                pb_mc = ttnn.DRAM_MEMORY_CONFIG
                share = 0
        if _lcf(dev) < cb_req + share:
            STATS[2] += 1
            return None
        pb_out = ttnn.allocate_tensor_on_device(pb_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, pb_mc)
        pb_args = (wpb, gpb, bpb, pb_out)
    else:
        if _lcf(dev) < cb_req:
            STATS[2] += 1
            return None

    z_out = z if resid else ttnn.allocate_tensor_on_device(
        z.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = (
        dev.id(), tuple(int(d) for d in z.padded_shape),
        kt, nh, ct, mt, hm,
        str(pb_out.memory_config().buffer_type) if pb_out is not None else "none",
        tuple(grid), str(fidelity), float(eps),
        mb, j_chunk, rb, wb, r_pace, mcast, STAGGER, HM_SPLIT, u_stride,
        fc2_sep, fc3_sep, ln_fuse_tail, resid,
        LN_FIDELITY, LN_RFID, LN_QFID, LN_CFID, LN_GFID, ABL,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(
            z, w12, w3, gz, bz, z_out, pb_args, grid, fidelity, eps,
            kt, nh, ct, mt, hm, mb, j_chunk, rb, wb, r_pace, mcast, u_stride,
            fc2_sep, fc3_sep, ln_fuse_tail, resid,
        )
    reader, writer, _ = entry["kernels"]
    reader.common_runtime_args = [
        z.buffer_address(), w12.buffer_address(), w3.buffer_address(),
        gz.buffer_address(), bz.buffer_address(),
        pb_args[0].buffer_address() if pb_args is not None else 0,
        pb_args[1].buffer_address() if pb_args is not None else 0,
        pb_args[2].buffer_address() if pb_args is not None else 0,
    ] + entry["mc"]
    writer.common_runtime_args = [
        z_out.buffer_address(),
        pb_out.buffer_address() if pb_out is not None else 0,
    ]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    tensors = [z, w12, w3, gz, bz]
    if pb_args is not None:
        tensors += [pb_args[0], pb_args[1], pb_args[2], pb_out]
    if not resid:
        tensors.append(z_out)
    else:
        tensors.append(z)
    try:
        ttnn.generic_op(tensors, pd)
    except RuntimeError as exc:
        if "circular buffers" not in str(exc):
            raise
        if pb_out is not None:
            ttnn.deallocate(pb_out)
        if not resid:
            ttnn.deallocate(z_out)
        STATS[2] += 1
        return None
    STATS[1 if hm else 0] += 1
    return (z_out, pb_out) if hm else z_out
