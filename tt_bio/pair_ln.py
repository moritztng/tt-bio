"""Fast Blackhole pair LayerNorm and fused LayerNorm + head-major narrow projection.

Two modes sharing one stage-major batched fp32-statistics LayerNorm kernel (`kernels/pair_ln/`):
  - `pair_ln`: standalone `DRAM -> L1/DRAM` LayerNorm for Boltz-2's pair Transition (`ws_swiglu`)
    with 2D `gamma`/`beta` multicast, bank-staggered row order, NOC read pacing, `CMP_BATCH=4`,
    `BBLK=4` (for `Kt=4`, all 4 channel tiles fit in one fp32 DEST acquire), and batched writes.
  - `pair_ln_proj_hm`: fused `LayerNorm + [K, H] projection + head-major transpose/gather` writing
    `[1, H, S, S]` (or `[H, S, S]` for PWA) directly to L1 or DRAM, replacing `_l1_layer_norm` +
    `_narrow_proj_linear` + `permute` in AttentionPairBias `_pair_bias` and PairWeightedAveraging.
"""

from __future__ import annotations
from tt_bio.envflags import env_flag

import math
import struct
from pathlib import Path

import ttnn

from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_ln"
TILE = 32

# Tunables (bench-swept on Blackhole .33; defaults for production)
CMP_BATCH = 4
RB = 4
W_BATCH = 4
R_PACE = 1
W_MCAST = True
STAGGER = True
HM_SPLIT = None    # None -> 2 for L1 outputs (64 B aligned, 70 max rows @ 512), 4 for DRAM (128 B aligned)
HM_U_STRIDE = 17   # coprime unit stride for bank staggering in HM mode (1 = off)
LN_FIDELITY = "HiFi4"
LN_RFID = "HiFi2"
LN_QFID = None      # None -> LN_FIDELITY
LN_CFID = None      # None -> LN_FIDELITY
LN_GFID = None      # None -> LN_FIDELITY
ABL = 0             # bench-only ablation: 1=skip compute body, 2=skip reader x DRAM reads
import os as _os
HM_FOLD = env_flag("TT_BIO_PAIR_LN_FOLD", False)     # fold gamma/beta into w_g/b_w for HM&&NW==1

_CACHE: dict = {}
_FOLD_CACHE: dict = {}
STATS = [0, 0, 0]   # (pair_ln served, pair_ln_proj_hm served, declined)


def _folded_wb(gamma, beta, w, kt: int, h: int):
    dev = w.device()
    from .tenstorrent import device_generation
    gen = device_generation()
    key = (gen, dev.id(), gamma.buffer_address(), beta.buffer_address(), w.buffer_address(), kt, h)
    pair = _FOLD_CACHE.get(key)
    if pair is not None:
        return pair
    for k in [k for k in _FOLD_CACHE if k[0] != gen]:
        _FOLD_CACHE.pop(k, None)
    import torch
    k = kt * TILE
    g_t = ttnn.to_torch(gamma).float().reshape(-1)[:k]
    b_t = ttnn.to_torch(beta).float().reshape(-1)[:k]
    w_t = ttnn.to_torch(w).float().reshape(k, h)
    wg = (g_t[:, None] * w_t).contiguous()
    bw_pad = torch.zeros(1, k, dtype=torch.float32)
    bw_pad[0, :h] = b_t @ w_t
    wg_d = ttnn.from_torch(wg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
    bw_d = ttnn.from_torch(bw_pad, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev,
                          memory_config=ttnn.DRAM_MEMORY_CONFIG)
    _FOLD_CACHE[key] = (wg_d, bw_d)
    return wg_d, bw_d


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


def _cb_bytes(kt: int, nw: int, mb: int, hm: int, rb: int, wb: int) -> int:
    out_tiles = kt if nw == 0 else nw
    bf = (
        kt * nw
        + (mb * kt if nw > 0 else 0)
        + max(2 * wb, mb + wb) * out_tiles
        + max(2 * rb, mb + rb) * kt
        + 2 * kt
        + 1
        + (hm + mb if hm else 0)
    )
    fp = (1 + 3 * mb + 2 * mb * kt) * MG.tile_bytes(ttnn.float32)
    return bf * MG.tile_bytes(ttnn.bfloat16) + fp


def _check_common(x, gamma, beta, max_kt=8) -> bool:
    if ops.taping():
        return False
    if x.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or x.layout != ttnn.TILE_LAYOUT:
        return False
    if gamma.dtype != ttnn.bfloat16 or gamma.layout != ttnn.TILE_LAYOUT:
        return False
    if beta.dtype != ttnn.bfloat16 or beta.layout != ttnn.TILE_LAYOUT:
        return False
    if gamma.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return False
    if beta.memory_config().buffer_type != ttnn.BufferType.DRAM:
        return False
    k = int(x.shape[-1])
    if k != int(x.padded_shape[-1]) or k % TILE != 0 or k // TILE > max_kt or k // TILE < 1:
        return False
    if int(gamma.padded_shape[-1]) != k or int(beta.padded_shape[-1]) != k:
        return False
    return True


def _hm_step(out, hm: int, m: int) -> int:
    if not hm:
        return 1
    req = HM_SPLIT
    if req is None:
        req = 2 if out.memory_config().buffer_type == ttnn.BufferType.L1 else 4
    return req if (req > 0 and m % req == 0) else 16


def _build(x, w, gamma, beta, out, grid, ckc, eps, kt, nw, mt, hm, mb, bblk, rb, wb, r_pace, mcast, u_stride, hm_fold=False):
    m = 1
    for d in list(x.padded_shape)[:-1]:
        m *= int(d)
    m //= TILE
    gx, gy = grid
    ncores = gx * gy
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    step = _hm_step(out, hm, m)
    splits = _split_rows(m, ncores, step)
    mc, mc_sems = _mcast_args(x.device(), gx, gy) if mcast else ([], [])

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
    w_tok = w if w is not None else gamma

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[kt, nw, mt, rb, (inv << 16) | inv, eps_bits, u_stride]
        + acc(x) + acc(w_tok) + acc(gamma) + acc(beta),
        defines=([("R_PACE", str(r_pace))] if r_pace else [])
        + ([("W_MCAST", "1")] if mcast else [])
        + ([("HM", "1")] if hm else [])
        + ([("ABL", str(ABL))] if ABL else []),
        runtime_args=rd,
        common_runtime_args=[0] * (4 + len(mc)),
        config=ttnn.ReaderConfigDescriptor(),
    )
    out_tiles = kt if nw == 0 else nw
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[out_tiles, mt, hm, u_stride] + acc(out),
        defines=[("W_BATCH", str(wb))] + ([("HM", "1")] if hm else []),
        runtime_args=wr,
        common_runtime_args=[0],
        config=ttnn.WriterConfigDescriptor(),
    )
    fid, approx, _, full = ckc
    from .tenstorrent import is_wormhole
    rfid = "HiFi3" if (is_wormhole() and LN_RFID == "HiFi2") else LN_RFID
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[kt, nw],
        defines=[
            ("CMP_BATCH", str(mb)),
            ("BBLK", str(bblk)),
            ("LN_FIDELITY", f"MathFidelity::{LN_FIDELITY}"),
            ("LN_RFID", f"MathFidelity::{rfid}"),
            ("LN_QFID", f"MathFidelity::{LN_QFID or LN_FIDELITY}"),
            ("LN_CFID", f"MathFidelity::{LN_CFID or LN_FIDELITY}"),
            ("LN_GFID", f"MathFidelity::{LN_GFID or LN_FIDELITY}"),
        ] + ([("HM", "1")] if hm else []) + ([("HM_FOLD", "1")] if hm_fold else []) + ([("ABL", str(ABL))] if ABL else []),
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fid,
            math_approx_mode=approx,
            fp32_dest_acc_en=True,
            dst_full_sync_en=full,
        ),
    )

    cbs = [
        _cb(2, core_grid, max(2 * wb, mb + wb) * out_tiles),
        _cb(7, core_grid, max(2 * rb, mb + rb) * kt, x.dtype),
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
    if nw > 0:
        cbs += [_cb(0, core_grid, kt * nw), _cb(1, core_grid, mb * kt)]
    if hm:
        cbs += [_cb(15, core_grid, hm), _cb(18, core_grid, mb)]
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": mc_sems, "mc": mc}


def _launch(x, w, gamma, beta, out, grid, ckc, eps, kt, nw, mt, hm):
    mb = max(1, min(4, int(CMP_BATCH)))
    bblk = min(4, kt)
    rb = max(1, int(RB))
    wb = max(1, int(W_BATCH))
    r_pace = int(R_PACE)
    mcast = bool(W_MCAST) and grid[0] * grid[1] > 1
    u_stride = _u_stride(2 * mt * mt, int(HM_U_STRIDE)) if hm else 1
    hm_fold = bool(hm and nw == 1 and HM_FOLD)
    if hm_fold:
        w, beta = _folded_wb(gamma, beta, w, kt, hm)
    dev = x.device()
    from .tenstorrent import is_wormhole
    if _cb_bytes(kt, nw, mb, hm, rb, wb) > _lcf(dev):
        STATS[2] += 1
        ttnn.deallocate(out)
        return None
    key = (
        dev.id(),
        str(x.memory_config().buffer_type),
        str(out.memory_config().buffer_type),
        tuple(int(d) for d in x.padded_shape),
        tuple(int(d) for d in out.padded_shape),
        x.dtype,
        kt, nw, mt, hm, hm_fold, tuple(grid),
        tuple(str(a) for a in ckc),
        float(eps), mb, bblk, rb, wb, r_pace, mcast, STAGGER, HM_SPLIT, u_stride,
        LN_FIDELITY, LN_RFID, is_wormhole(), LN_QFID, LN_CFID, LN_GFID, ABL,
    )
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(
            x, w, gamma, beta, out, grid, ckc, eps, kt, nw, mt, hm,
            mb, bblk, rb, wb, r_pace, mcast, u_stride, hm_fold=hm_fold,
        )
    reader, writer, _ = entry["kernels"]
    w_tok = w if w is not None else gamma
    reader.common_runtime_args = [
        x.buffer_address(), w_tok.buffer_address(), gamma.buffer_address(), beta.buffer_address(),
    ] + entry["mc"]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
    tensors = ([x, w, gamma, beta, out] if w is not None else [x, gamma, beta, out])
    try:
        ttnn.generic_op(tensors, pd)
    except RuntimeError as exc:
        if "circular buffers" not in str(exc):
            raise
        STATS[2] += 1
        ttnn.deallocate(out)
        return None
    STATS[1 if hm else 0] += 1
    return out


def pair_ln(x, gamma, beta, grid, eps=1e-5, memory_config=ttnn.L1_MEMORY_CONFIG, ckc=None):
    """Fast pair LayerNorm `x -> out` (same shape, bf16 TILE), or None if declined."""
    from .tenstorrent import _l1_bank_share
    if not _check_common(x, gamma, beta, max_kt=14):
        STATS[2] += 1
        return None
    kt = int(x.shape[-1]) // TILE
    dev = x.device()
    if memory_config.buffer_type == ttnn.BufferType.L1:
        share = _l1_bank_share(x.padded_shape, 2)
        if _lcf(dev) < share + _cb_bytes(kt, 0, CMP_BATCH, 0, RB, W_BATCH) + 65536:
            STATS[2] += 1
            return None
    ckc = ckc or (ttnn.MathFidelity.HiFi4, False, True, False)
    out = ttnn.allocate_tensor_on_device(x.shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config)
    return _launch(x, None, gamma, beta, out, grid, ckc, eps, kt, 0, 1, 0)


def pair_ln_proj_hm(
    x, gamma, beta, w, ckc, grid, eps=1e-5,
    memory_config=ttnn.DRAM_MEMORY_CONFIG, rank4=True,
):
    """Fused `permute(layer_norm(x) @ w)` -> `[1, H, S, S]` (if rank4) or `[H, S, S]`, bf16 TILE.

    `x`: `[S, S, K]` (3D) or `[1, S, S, K]` (4D), bf16 TILE, `S % 32 == 0`, `K <= 448`.
    `w`: `[K, H]` bf16 TILE DRAM, `1 <= H <= 32`. Returns None if declined.
    """
    from .tenstorrent import _PAIR_L1_CONSUMER_RESERVE, _l1_bank_share
    if not _check_common(x, gamma, beta, max_kt=14):
        STATS[2] += 1
        return None
    if w.dtype != ttnn.bfloat16 or w.layout != ttnn.TILE_LAYOUT:
        STATS[2] += 1
        return None
    if w.memory_config().buffer_type != ttnn.BufferType.DRAM:
        STATS[2] += 1
        return None
    shp = [int(d) for d in x.shape]
    if len(shp) == 4:
        if shp[0] != 1:
            STATS[2] += 1
            return None
        s0, s1, k = shp[1], shp[2], shp[3]
    elif len(shp) == 3:
        s0, s1, k = shp[0], shp[1], shp[2]
    else:
        STATS[2] += 1
        return None
    h = int(w.shape[-1])
    if s0 != s1 or s0 % TILE != 0 or int(w.shape[0]) != k or not (1 <= h <= TILE) or int(w.padded_shape[-1]) != TILE:
        STATS[2] += 1
        return None
    kt = k // TILE
    mt = s0 // TILE
    dev = x.device()
    out_shape = ttnn.Shape([1, h, s0, s0] if rank4 else [h, s0, s0])
    if memory_config.buffer_type == ttnn.BufferType.L1:
        share = _l1_bank_share(out_shape, 2)
        reserve = max(65536, _PAIR_L1_CONSUMER_RESERVE)
        if _lcf(dev) < share + _cb_bytes(kt, 1, CMP_BATCH, h, RB, W_BATCH) + reserve:
            memory_config = ttnn.DRAM_MEMORY_CONFIG
    out = ttnn.allocate_tensor_on_device(out_shape, ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, memory_config)
    return _launch(x, w, gamma, beta, out, grid, ckc, eps, kt, 1, mt, h)
