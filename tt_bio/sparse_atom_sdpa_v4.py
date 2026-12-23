"""Indexed sparse atom SDPA v4: interleaved 128B [K_j|V_j] dual-RISC gather + packed [16, 128] softmax.

Fixes BOTH v3 bottlenecks identified by p39/p40 diagnostics on BH:
  1. Gather (v3 1602 us -> v4 target ~310 us):
     TRISC untilizes [K_t, V_t] (width 2 tiles) once at init into contiguous 128B [K_j|V_j] rows.
     BRISC gathers keys 0..K/2-1 and NCRISC gathers keys K/2..K-1 using 1x 128B NOC one-packet reads
     (4x fewer packets/RISC than v3 t2t_noc32).
  2. Softmax (v3 2120 us exact / 1030 us approx -> v4 target ~132 us exact / ~65 us approx):
     Packs R_BLK=16 query rows into 4 [32, 32] tiles before bias add + softmax (16x fewer tiles),
     scales Q once per 32-row tile, and keeps tilized V across Phase A -> C (zero re-gather/re-tilize).
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from .sdpa_generic import L1_PER_CORE, PROGRAM_RESERVE

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "sparse_atom_sdpa_v4"

CB_KV_RES = 0
CB_KV_IN = 1
CB_KV_RM_0 = 2
CB_KV_RM_1 = 3
CB_KV_T_0 = 4
CB_KV_T_1 = 5
CB_Q_IN = 6
CB_Q_SC = 7
CB_B_IN = 8
CB_SC_ROW = 9
CB_SC_PACKED = 10
CB_SC2 = 11
CB_MAX = 12
CB_EXP = 13
CB_SUM = 14
CB_ATTN_PACKED = 15
CB_O = 16
CB_O_OUT = 17
CB_ONE = 18
CB_IDX_0 = 19
CB_IDX_1 = 20

_BF16_TILE_B = 32 * 32 * 2
_CACHE: dict = {}


def _l1_bytes(nt: int, k: int, batch: int, r_blk: int) -> int:
    kt = k // 32
    kt_half = kt // 2
    t_per_half = 2 * kt_half
    tiles = (
        2 * nt  # cb_kv_res
        + 16  # cb_kv_in (U_PAIRS=8)
        + 2 * batch * t_per_half  # cb_kv_rm_0
        + 2 * batch * t_per_half  # cb_kv_rm_1
        + r_blk * t_per_half  # cb_kv_t_0
        + r_blk * t_per_half  # cb_kv_t_1
        + 1  # cb_q_in
        + 1  # cb_q_sc
        + kt  # cb_b_in
        + batch * kt  # cb_sc_row
        + kt  # cb_sc_packed
        + kt  # cb_sc2
        + 1  # cb_max
        + kt  # cb_exp
        + 1  # cb_sum
        + kt  # cb_attn_packed
        + batch  # cb_o
        + 2  # cb_o_out
        + 1  # cb_one
    )
    return tiles * _BF16_TILE_B + 2 * 2 * batch * (k // 2) * 4


def fits(n_key: int, k: int, batch: int = 4, r_blk: int = 16) -> bool:
    if n_key <= 0 or n_key % 32 != 0 or k != 128:
        return False
    return _l1_bytes(n_key // 32, k, batch, r_blk) + PROGRAM_RESERVE <= L1_PER_CORE


def eligible(q, k, v, bias_t, idx_rm, length: int) -> bool:
    if (
        q.dtype != ttnn.bfloat16
        or k.dtype != ttnn.bfloat16
        or v.dtype != ttnn.bfloat16
        or bias_t.dtype != ttnn.bfloat16
    ):
        return False
    if (
        q.layout != ttnn.TILE_LAYOUT
        or k.layout != ttnn.TILE_LAYOUT
        or v.layout != ttnn.TILE_LAYOUT
        or bias_t.layout != ttnn.TILE_LAYOUT
    ):
        return False
    if int(q.shape[0]) != 1 or int(q.shape[3]) != 32:
        return False
    n_key = int(q.padded_shape[2])
    if (
        int(k.padded_shape[2]) != n_key
        or int(v.padded_shape[2]) != n_key
        or int(bias_t.padded_shape[2]) != n_key
    ):
        return False
    k_nn = int(idx_rm.shape[3])
    if int(bias_t.padded_shape[3]) != k_nn or int(idx_rm.shape[2]) < length:
        return False
    if length <= 0 or length > n_key:
        return False
    return fits(n_key, k_nn)


def _split_cores_tiled(grid_x: int, grid_y: int, H: int, nt: int):
    cores = [(cx, cy) for cx in range(grid_x) for cy in range(grid_y)]
    nc = len(cores)
    if nc < H:
        return []
    base_c, rem_c = divmod(nc, H)
    plan = []
    ci = 0
    for h in range(H):
        ch = base_c + (1 if h < rem_c else 0)
        base_t, rem_t = divmod(nt, ch)
        rt0 = 0
        for i in range(ch):
            nrt = base_t + (1 if i < rem_t else 0)
            cx, cy = cores[ci]
            plan.append((cx, cy, h, rt0, nrt))
            rt0 += nrt
            ci += 1
        assert rt0 == nt
    return plan


def _build_mcast_rects(device, peer_cores):
    """Decompose peer_cores into axis-aligned physical-coordinate rectangles (same phys_x, contiguous phys_y)."""
    by_x: dict[int, list[int]] = {}
    for cx, cy in peer_cores:
        pc = device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))
        by_x.setdefault(int(pc.x), []).append(int(pc.y))
    rects = []
    for px in sorted(by_x):
        ys = sorted(by_x[px])
        y0 = y1 = ys[0]
        for y in ys[1:]:
            if y == y1 + 1:
                y1 = y
            else:
                rects.append((px, y0, px, y1, y1 - y0 + 1))
                y0 = y1 = y
        rects.append((px, y0, px, y1, y1 - y0 + 1))
    return rects


def _build(
    device,
    H: int,
    n_key: int,
    L: int,
    K: int,
    scale: float,
    fidelity,
    acc_args,
    batch: int,
    r_blk: int,
    diag: int,
    exp_approx: bool,
    n_leaders: int = 0,
):
    nt = n_key // 32
    kt = K // 32
    kt_half = kt // 2
    t_per_half = 2 * kt_half
    scale_bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    g = device.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    plan = _split_cores_tiled(gx, gy, H, nt)
    assert plan, f"grid {gx}x{gy} too small for H={H}"
    assert n_leaders in (0, 1, 2, 4), f"unsupported n_leaders={n_leaders}"
    active_cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, fmt, page_size, num_pages):
        return ttnn.CBDescriptor(
            total_size=page_size * num_pages,
            core_ranges=active_cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=page_size)],
        )

    cbs = [
        cb(CB_KV_RES, ttnn.bfloat16, _BF16_TILE_B, 2 * nt),
        cb(CB_KV_IN, ttnn.bfloat16, _BF16_TILE_B, 16),
        cb(CB_KV_RM_0, ttnn.bfloat16, _BF16_TILE_B, 2 * batch * t_per_half),
        cb(CB_KV_RM_1, ttnn.bfloat16, _BF16_TILE_B, 2 * batch * t_per_half),
        cb(CB_KV_T_0, ttnn.bfloat16, _BF16_TILE_B, r_blk * t_per_half),
        cb(CB_KV_T_1, ttnn.bfloat16, _BF16_TILE_B, r_blk * t_per_half),
        cb(CB_Q_IN, ttnn.bfloat16, _BF16_TILE_B, 1),
        cb(CB_Q_SC, ttnn.bfloat16, _BF16_TILE_B, 1),
        cb(CB_B_IN, ttnn.bfloat16, _BF16_TILE_B, kt),
        cb(CB_SC_ROW, ttnn.bfloat16, _BF16_TILE_B, batch * kt),
        cb(CB_SC_PACKED, ttnn.bfloat16, _BF16_TILE_B, kt),
        cb(CB_SC2, ttnn.bfloat16, _BF16_TILE_B, kt),
        cb(CB_MAX, ttnn.bfloat16, _BF16_TILE_B, 1),
        cb(CB_EXP, ttnn.bfloat16, _BF16_TILE_B, kt),
        cb(CB_SUM, ttnn.bfloat16, _BF16_TILE_B, 1),
        cb(CB_ATTN_PACKED, ttnn.bfloat16, _BF16_TILE_B, kt),
        cb(CB_O, ttnn.bfloat16, _BF16_TILE_B, batch),
        cb(CB_O_OUT, ttnn.bfloat16, _BF16_TILE_B, 2),
        cb(CB_ONE, ttnn.bfloat16, _BF16_TILE_B, 1),
        cb(CB_IDX_0, ttnn.uint32, (K // 2) * 4, 2 * batch),
        cb(CB_IDX_1, ttnn.uint32, (K // 2) * 4, 2 * batch),
    ]

    # Build per-head leader ranges and multicast rectangles (max 8 rects per leader).
    head_cores: dict[int, list[tuple[int, int]]] = {}
    for cx, cy, h, _, _ in plan:
        head_cores.setdefault(h, []).append((cx, cy))
    leader_info: dict[tuple[int, int], tuple[int, int, int, list]] = {}
    if n_leaders > 0:
        for h, hcs in head_cores.items():
            assert len(hcs) >= n_leaders
            base_nt, rem_nt = divmod(nt, n_leaders)
            t0 = 0
            for lid in range(n_leaders):
                cnt_nt = base_nt + (1 if lid < rem_nt else 0)
                lx, ly = hcs[lid]
                peers = [c for c in hcs if c != (lx, ly)]
                rects = _build_mcast_rects(device, peers)
                assert len(rects) <= 8, f"head {h} leader {lid} has {len(rects)} rects"
                leader_info[(lx, ly)] = (lid, t0, t0 + cnt_nt, rects)
                t0 += cnt_nt
            assert t0 == nt

    rt_rk = ttnn.RuntimeArgs()
    rt_rv = ttnn.RuntimeArgs()
    rt_cp = ttnn.RuntimeArgs()
    for cx, cy, h, rt0, nrt in plan:
        if n_leaders == 0:
            rt_rk[cx][cy] = [h, rt0, nrt]
            rt_rv[cx][cy] = [h, rt0, nrt]
            rt_cp[cx][cy] = [h, rt0, nrt]
        else:
            li = leader_info.get((cx, cy))
            if li is None:
                lid, t0, t1, rects = 0xFFFFFFFF, 0, 0, []
            else:
                lid, t0, t1, rects = li
            rt_rk[cx][cy] = [h, rt0, nrt, lid, t0, t1]
            rt_cp[cx][cy] = [h, rt0, nrt, lid, t0, t1]
            flat_rects = [len(rects)]
            for x0, y0, x1, y1, nd in rects:
                flat_rects.extend([x0, y0, x1, y1, nd])
            if len(rects) < 8:
                flat_rects.extend([0] * (5 * (8 - len(rects))))
            rt_rv[cx][cy] = [h, rt0, nrt, lid, t0, t1] + flat_rects

    sems = []
    if n_leaders > 0:
        for sid in range(n_leaders + 2):
            sems.append(
                ttnn.SemaphoreDescriptor(
                    id=sid,
                    core_ranges=active_cores,
                    initial_value=1 if sid == n_leaders + 1 else 0,
                )
            )

    a_q, a_k, a_v, a_b, a_idx, a_o = acc_args
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_k.cpp"),
            source_type=src,
            core_ranges=active_cores,
            compile_time_args=[K, kt, nt, L, batch, r_blk, int(diag), int(n_leaders)] + a_q + a_k + a_v + a_b + a_idx,
            runtime_args=rt_rk,
            common_runtime_args=[0] * 6,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader_v.cpp"),
            source_type=src,
            core_ranges=active_cores,
            compile_time_args=[K, kt, nt, L, batch, r_blk, int(diag), int(n_leaders)] + a_idx + a_o,
            runtime_args=rt_rv,
            common_runtime_args=[0] * 6,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"),
            source_type=src,
            core_ranges=active_cores,
            compile_time_args=[kt, scale_bits, batch, r_blk, nt, L, int(diag), 1 if exp_approx else 0, int(n_leaders)],
            runtime_args=rt_cp,
            common_runtime_args=[],
            config=ccfg,
        ),
    ]
    return {"kernels": kernels, "cbs": cbs, "sems": sems}


def sdpa_tile(
    q,
    k,
    v,
    bias_t,
    idx_rm,
    length: int,
    scale: float,
    fidelity=ttnn.MathFidelity.HiFi4,
    batch: int = 4,
    r_blk: int = 16,
    diag: int = 0,
    exp_approx: bool = False,
    n_leaders: int = 0,
):
    dev = q.device()
    H = int(q.shape[1])
    n_key = int(q.padded_shape[2])
    K = int(idx_rm.shape[3])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, H, n_key, 32]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    acc_args = tuple(
        list(ttnn.TensorAccessorArgs(t).get_compile_time_args()) for t in (q, k, v, bias_t, idx_rm, out)
    )
    ck = (
        dev.id(), H, n_key, length, K, float(scale), fidelity,
        int(batch), int(r_blk), int(diag), bool(exp_approx), int(n_leaders),
        tuple(tuple(a) for a in acc_args),
    )
    ent = _CACHE.get(ck)
    if ent is None:
        ent = _CACHE[ck] = _build(
            dev, H, n_key, length, K, scale, fidelity, acc_args,
            batch=int(batch), r_blk=int(r_blk), diag=int(diag),
            exp_approx=bool(exp_approx), n_leaders=int(n_leaders),
        )
    addrs = [
        q.buffer_address(),
        k.buffer_address(),
        v.buffer_address(),
        bias_t.buffer_address(),
        idx_rm.buffer_address(),
        out.buffer_address(),
    ]
    for kd in ent["kernels"][:2]:
        kd.common_runtime_args = addrs
    from . import mm_generic as _MMG

    mpd = _MMG.bound_mpd(ent, dev, tuple(addrs))
    if mpd is None:
        pd = ttnn.ProgramDescriptor(kernels=ent["kernels"], semaphores=ent["sems"], cbs=ent["cbs"])
        mpd = _MMG.remember_bound_mpd(ent, dev, tuple(addrs), pd)
    ttnn.generic_op([q, k, v, bias_t, idx_rm, out], mpd)
    return out


def sdpa(
    q,
    k,
    v,
    bias_t,
    idx_rm,
    length: int,
    scale: float,
    fidelity=ttnn.MathFidelity.HiFi4,
    exp_approx: bool = False,
    n_leaders: int = 0,
):
    o = sdpa_tile(
        q, k, v, bias_t, idx_rm, length, scale,
        fidelity=fidelity, exp_approx=exp_approx, n_leaders=n_leaders,
    )
    if length != int(o.shape[2]):
        o_s = ttnn.slice(o, [0, 0, 0, 0], [1, int(o.shape[1]), length, 32])
        ttnn.deallocate(o)
        return o_s
    return o
