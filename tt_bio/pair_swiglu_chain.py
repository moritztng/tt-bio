"""Fused 4-stage RMSNorm + SwiGLU + residual chain over a bf16 pair tensor.

Runs ``z1 = z0 + tr0(z0)``, ``z2 = z1 + tr1(z1)``, ``z3 = z2 + tr2(z2)``,
``z4 = z3 + tr3(z3)`` in a single Tensix program with all 4 stages' weights
resident in L1, writing only ``z3`` and ``z4`` to DRAM. Bit-exact to four
sequential ``pair_swiglu_ws.pair_swiglu`` calls with ``WS_RMS``, ``WS_RES_X``,
and ``pack_silu=True``.
"""

from __future__ import annotations

from pathlib import Path
import os
import struct

import ttnn

from . import core_split
from . import mm_generic as _MMG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_swiglu_chain"
_TILE = 32 * 32 * 2
_SW = 4

X_CB, W12_CB, W3_CB, GATE_CB, HID_CB, ZA_CB = 0, 1, 2, 3, 4, 5
GAMMA_CB, SCALER_CB, EPS_CB, VAR_CB, RSTD_CB = 8, 10, 11, 13, 14
OUT_CB, TMP_CB, ZB_CB, IN_CB = 16, 18, 19, 20
LIST_CB_R, LIST_CB_W = 26, 27

_CACHE: dict = {}


def _l1_bytes(kt: int, ct: int, nhs: tuple[int, ...], list_page: int = 0) -> int:
    sum_nh = sum(nhs)
    max_nh = max(nhs)
    bf16_tiles = (
        kt                   # X_CB
        + kt * 2 * sum_nh    # W12_CB
        + sum_nh * ct        # W3_CB
        + 2 * _SW            # GATE_CB
        + 2 * max_nh         # HID_CB (double-buffered)
        + kt                 # ZA_CB
        + 4 * kt             # GAMMA_CB
        + 1                  # SCALER_CB
        + 2 * ct             # OUT_CB (double-buffered)
        + kt                 # ZB_CB
        + 2 * kt             # IN_CB (double-buffered prefetch)
    )
    fp32_tiles = 1 + 1 + 1 + kt  # EPS, VAR, RSTD, TMP
    return bf16_tiles * _TILE + fp32_tiles * 2 * _TILE + 2 * list_page


def eligible(z0, stages, z3, z4, rows=None) -> bool:
    """True when the 4-stage chain fits L1 and all tensors match the kernel contract."""
    if len(stages) != 4:
        return False
    for t in (z0, z3, z4):
        if (t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or t.memory_config().buffer_type != ttnn.BufferType.DRAM):
            return False
    ps = [int(d) for d in z0.padded_shape]
    if ([int(d) for d in z3.padded_shape] != ps or [int(d) for d in z4.padded_shape] != ps):
        return False
    kt = ps[-1] // 32
    ct = kt
    if kt > 4 or kt == 0:
        return False
    nhs = []
    for w12, w3, g in stages:
        for t in (w12, w3, g):
            if (t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT
                    or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                    or t.memory_config().buffer_type != ttnn.BufferType.DRAM):
                return False
        nh = int(w3.shape[0]) // 32
        if (nh % _SW != 0 or int(w12.shape[0]) // 32 != kt
                or int(w12.shape[1]) != 2 * int(w3.shape[0])
                or int(w3.shape[-1]) // 32 != ct
                or int(g.shape[-1]) != 32 * kt):
            return False
        nhs.append(nh)
    list_page = 0 if rows is None else int(rows[0].shape[1]) * 4
    from .tenstorrent import _l1_bank_bytes
    # Leave a small 32 KiB margin for firmware/kernel metadata inside the L1 bank.
    return _l1_bytes(kt, ct, tuple(nhs), list_page) + 32 * 1024 <= _l1_bank_bytes()


def _build(z0, stages, z3, z4, device, mt, kt, ct, nhs, fidelity, silu_poly, rows_tensor, el_fid=None, v2=False):
    g = device.compute_with_storage_grid_size()
    num_cores, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, mt, 0)

    def cb(idx, tiles, dtype=ttnn.bfloat16):
        size = _TILE if dtype == ttnn.bfloat16 else 2 * _TILE
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=size)
        return ttnn.CBDescriptor(total_size=tiles * size, core_ranges=grid, format_descriptors=[fmt])

    sum_nh = sum(nhs)
    max_nh = max(nhs)
    cbs = [
        cb(X_CB, kt),
        cb(W12_CB, kt * 2 * sum_nh),
        cb(W3_CB, sum_nh * ct),
        cb(GATE_CB, 2 * _SW),
        cb(HID_CB, 2 * max_nh),
        cb(ZA_CB, kt),
        cb(GAMMA_CB, 4 * kt),
        cb(SCALER_CB, 1),
        cb(EPS_CB, 1, ttnn.float32),
        cb(VAR_CB, 1, ttnn.float32),
        cb(RSTD_CB, 1, ttnn.float32),
        cb(OUT_CB, 2 * ct),
        cb(TMP_CB, kt, ttnn.float32),
        cb(ZB_CB, kt),
        cb(IN_CB, 2 * kt),
    ]

    inv = struct.unpack("<I", struct.pack("<f", 1.0 / (32 * kt)))[0] >> 16
    scaler = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", 1e-6))[0]

    from .tenstorrent import is_wormhole
    wh = is_wormhole()
    defs = [("WS_PACK_SILU", "1")]
    if silu_poly == 3:
        defs.append(("WS_SILU_LUT2", "1"))
    if not wh:
        defs.append(("WS_PSILU_NOSTALL", "1"))
    fv2 = v2 or os.environ.get("RFD3_PAIR_CHAIN_FV2", "0") == "1"
    no_gamma = v2 or os.environ.get("RFD3_PAIR_CHAIN_NO_GAMMA", "0") == "1"
    silu_batch = v2 or os.environ.get("RFD3_PAIR_CHAIN_SILU_BATCH", "0") == "1"
    hoist_reconfig = v2 or os.environ.get("RFD3_PAIR_CHAIN_HOIST_RECONFIG", "0") == "1"
    all_bf16 = v2 or os.environ.get("RFD3_PAIR_CHAIN_ALL_BF16", "0") == "1"
    fast_rsqrt = v2 or os.environ.get("RFD3_PAIR_CHAIN_FAST_RSQRT", "0") == "1"
    w1_half = v2 or os.environ.get("RFD3_PAIR_CHAIN_W1_HALF", "0") == "1"
    ln_lofi = os.environ.get("RFD3_PAIR_CHAIN_LN_LOFI", "0") == "1"
    if fv2:
        defs += [
            ("CHAIN_FAST_VAR_V2", "1"),
            ("LN_MMRED", "1"),
            ("LN_FUSE_RSTD", "1"),
            ("LN_EPS_BITS", f"0x{eps_bits:08x}"),
        ]
    if no_gamma:
        defs.append(("CHAIN_NO_GAMMA", "1"))
        cbs = [c for c in cbs if c.format_descriptors[0].buffer_index != GAMMA_CB]
    if all_bf16:
        defs.append(("CHAIN_ALL_BF16", "1"))
        cbs = [
            cb(TMP_CB, 1, ttnn.bfloat16) if c.format_descriptors[0].buffer_index == TMP_CB else
            cb(RSTD_CB, 1, ttnn.bfloat16) if c.format_descriptors[0].buffer_index == RSTD_CB else
            c for c in cbs
        ]
    if fast_rsqrt:
        defs.append(("CHAIN_FAST_RSQRT", "1"))
    if w1_half:
        defs.append(("CHAIN_W1_HALF", "1"))
    if silu_batch:
        defs.append(("CHAIN_SILU_BATCH", "1"))
    if hoist_reconfig:
        defs.append(("CHAIN_HOIST_RECONFIG", "1"))

    mcast = num_cores == g.x * g.y and num_cores > 1
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = ordinal = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    f = ordinal if rows_tensor is not None else first
                    cp[cx][cy] = wr[cx][cy] = [f, per]
                    rd[cx][cy] = [f, per, int(cx == 0 and cy == 0)]
                    first += per
                    ordinal += 1
    assert first == mt, (first, mt)
    assert rows_tensor is None or int(rows_tensor.shape[0]) == num_cores

    mc_args, sems = [], []
    if mcast:
        phys = lambda x, y: device.worker_core_from_logical_core(ttnn.CoreCoord(x, y))  # noqa: E731
        lo, hi = phys(0, 0), phys(g.x - 1, g.y - 1)
        mc_args = [lo.x, lo.y, hi.x, hi.y, num_cores, (lo.x << 16) | lo.y]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)]
        defs.append(("WS_MCAST", "1"))

    w12_0, w3_0, g_0 = stages[0]
    rct = [kt, ct, nhs[0], nhs[1], nhs[2], nhs[3], scaler, eps_bits]
    for t in (z0, w12_0, w3_0, g_0):
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = [ct] + list(ttnn.TensorAccessorArgs(z3).get_compile_time_args())
    rdef, wdef, cdef = list(defs), list(defs), list(defs)
    if el_fid is not None:
        _fid_cpp = {
            ttnn.MathFidelity.LoFi: "MathFidelity::LoFi",
            ttnn.MathFidelity.HiFi2: "MathFidelity::HiFi2",
            ttnn.MathFidelity.HiFi4: "MathFidelity::HiFi4",
        }[el_fid]
        cdef += [("LN_FIDELITY", _fid_cpp), ("GATE_FID", _fid_cpp)]
    if ln_lofi:
        cdef += [("LN_QFID", "MathFidelity::LoFi"), ("LN_RFID", "MathFidelity::LoFi"), ("LN_CFID", "MathFidelity::LoFi")]

    if rows_tensor is not None:
        page = int(rows_tensor.shape[1]) * 4
        lfmt = lambda i: ttnn.CBFormatDescriptor(buffer_index=i, data_format=ttnn.uint32, page_size=page)  # noqa: E731
        cbs += [ttnn.CBDescriptor(total_size=page, core_ranges=grid, format_descriptors=[lfmt(i)])
                for i in (LIST_CB_R, LIST_CB_W)]
        lb = [("WS_LIST_BYTES", str(page))]
        rdef += lb + [("WS_ROWLIST", str(len(rct)))]
        wdef += lb + [("WS_ROWLIST", str(len(wct)))]
        cdef += [("WS_ROWLIST", "1")]
        rct.extend(ttnn.TensorAccessorArgs(rows_tensor).get_compile_time_args())
        wct.extend(ttnn.TensorAccessorArgs(rows_tensor).get_compile_time_args())
        mc_args = mc_args or [0] * 6

    src = lambda n: str(KERNEL_DIR / n)  # noqa: E731
    ptype = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(
        kernel_source=src("reader.cpp"), source_type=ptype, core_ranges=grid,
        compile_time_args=rct, runtime_args=rd,
        common_runtime_args=[0] * 13 + mc_args + ([0, 0, 0] if rows_tensor is not None else []),
        defines=rdef, config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(
        kernel_source=src("writer.cpp"), source_type=ptype, core_ranges=grid,
        compile_time_args=wct, runtime_args=wr,
        common_runtime_args=[0, 0] + ([0, 0, 0] if rows_tensor is not None else []),
        defines=wdef, config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=src("compute.cpp"), source_type=ptype, core_ranges=grid,
        compile_time_args=[kt, ct, nhs[0], nhs[1], nhs[2], nhs[3], silu_poly],
        runtime_args=cp, common_runtime_args=[0, 0] if rows_tensor is not None else [],
        defines=cdef,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": sems, "mc_args": mc_args}


def run(z0, stages, z3, z4, fidelity=ttnn.MathFidelity.HiFi4, silu_poly=2, rows=None, el_fid=None, v2=False):
    """Run the 4-stage chain writing `z3` (after stage 2) and `z4` (after stage 3).

    `stages` is a 4-tuple of `(w12, w3, gamma)` tuples. When `v2=True`, `w12` must have
    `gamma` folded into all rows and `0.5` folded into the gate half (`[:, :H]`). Returns `(z3, z4)`.
    """
    device = z0.device()
    ps = [int(d) for d in z0.padded_shape]
    mt = 1
    for d in ps[:-1]:
        mt *= d
    mt //= 32
    kt = ct = ps[-1] // 32
    nhs = tuple(int(w3.shape[0]) // 32 for _, w3, _ in stages)
    rshape = None if rows is None else tuple(rows[0].shape)
    fv2 = v2 or os.environ.get("RFD3_PAIR_CHAIN_FV2", "0") == "1"
    no_gamma = v2 or os.environ.get("RFD3_PAIR_CHAIN_NO_GAMMA", "0") == "1"
    silu_batch = v2 or os.environ.get("RFD3_PAIR_CHAIN_SILU_BATCH", "0") == "1"
    hoist_reconfig = v2 or os.environ.get("RFD3_PAIR_CHAIN_HOIST_RECONFIG", "0") == "1"
    all_bf16 = v2 or os.environ.get("RFD3_PAIR_CHAIN_ALL_BF16", "0") == "1"
    fast_rsqrt = v2 or os.environ.get("RFD3_PAIR_CHAIN_FAST_RSQRT", "0") == "1"
    w1_half = v2 or os.environ.get("RFD3_PAIR_CHAIN_W1_HALF", "0") == "1"
    ln_lofi = os.environ.get("RFD3_PAIR_CHAIN_LN_LOFI", "0") == "1"
    key = (device.id(), tuple(ps), nhs, fidelity, silu_poly, rshape, el_fid,
           fv2, no_gamma, silu_batch, hoist_reconfig, all_bf16, fast_rsqrt, w1_half, ln_lofi)
    ent = _CACHE.get(key)
    if ent is None:
        ent = _CACHE[key] = _build(z0, stages, z3, z4, device, mt, kt, ct, nhs, fidelity, silu_poly,
                                   None if rows is None else rows[0], el_fid=el_fid, v2=v2)

    mc_args = ent["mc_args"]
    w12_addrs = tuple(s[0].buffer_address() for s in stages)
    w3_addrs = tuple(s[1].buffer_address() for s in stages)
    g_addrs = tuple(s[2].buffer_address() for s in stages)
    tail = () if rows is None else (rows[0].buffer_address(), rows[1], int(rows[0].shape[0]))
    r_args = (z0.buffer_address(),) + w12_addrs + w3_addrs + g_addrs + tuple(mc_args) + tail
    w_args = (z3.buffer_address(), z4.buffer_address()) + tail
    c_args = () if rows is None else tail[1:]
    addrs = (r_args, w_args, c_args)

    mpd = _MMG.bound_mpd(ent, device, addrs)
    if mpd is None:
        ks = ent["kernels"]
        ks[0].common_runtime_args = list(r_args)
        ks[1].common_runtime_args = list(w_args)
        ks[2].common_runtime_args = list(c_args)
        pd = ttnn.ProgramDescriptor(kernels=ks, semaphores=ent["sems"], cbs=ent["cbs"])
        mpd = _MMG.remember_bound_mpd(ent, device, addrs, pd)

    io = [z0]
    for w12, w3, g in stages:
        io.extend((w12, w3, g))
    if rows is not None:
        io.append(rows[0])
    io.extend((z3, z4))
    ttnn.generic_op(io, mpd)
    return z3, z4
