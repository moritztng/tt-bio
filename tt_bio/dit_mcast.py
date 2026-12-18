#!/usr/bin/env python3
"""96-core hardware-multicast Token-DiT kernels (24 N-groups x 4 M-rows on 11x10 / 12x10 Blackhole).

dit_mcast_gres: resid + gate * (x @ w), replacing 64-core serial-chain mm_gres for o_proj and b_to_a.
"""
from __future__ import annotations

from pathlib import Path
import ttnn

from .mm_generic import TILE_HW, ckc_args, tile_bytes

KDIR = Path(__file__).resolve().parent / "kernels" / "dit_mcast"
K_IN0_GRES = str(KDIR / "reader_in0_gres.cpp")
K_IN1_GRES = str(KDIR / "mcast_in1_writer.cpp")
K_CMP_GRES = str(KDIR / "compute_gres.cpp")

_GRES_CACHE: dict = {}


def _cb(buf_id, cores, dt, page_size, total_size):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=buf_id, data_format=dt, page_size=page_size)],
    )


def _layout_24x4(grid_x: int, grid_y: int):
    """Return (in1_groups, in0_groups) on >=11x10 grid.
    in1_groups: 24 4-core lines (n_col -> [core_r0, core_r1, core_r2, core_r3]).
    in0_groups: 1D multicast lines for in0 sharing the same M-row r.
    """
    assert grid_x >= 11 and grid_y >= 10, (grid_x, grid_y)
    in1_groups: list[list[tuple[int, int]]] = []
    in0_groups: list[list[tuple[int, int]]] = []
    if grid_x >= 12:
        # 12x10 (p150a): two 12x4 bands
        for x in range(12):
            in1_groups.append([(x, y) for y in range(0, 4)])
        for x in range(12):
            in1_groups.append([(x, y) for y in range(4, 8)])
        for y in range(0, 4):
            in0_groups.append([(x, y) for x in range(12)])
        for y in range(4, 8):
            in0_groups.append([(x, y) for x in range(12)])
    else:
        # 11x10 (p300c): two 11x4 vertical bands + two 4x1 horizontal lines on y=8,9
        for x in range(11):
            in1_groups.append([(x, y) for y in range(0, 4)])
        for x in range(11):
            in1_groups.append([(x, y) for y in range(4, 8)])
        in1_groups.append([(x, 8) for x in range(0, 4)])
        in1_groups.append([(x, 9) for x in range(0, 4)])
        # in0 1D mcast groups: rows 0..7 horizontal (11 cores each), plus 4 vertical pairs (x,8)->(x,9)
        for y in range(0, 4):
            in0_groups.append([(x, y) for x in range(11)])
        for y in range(4, 8):
            in0_groups.append([(x, y) for x in range(11)])
        for x in range(0, 4):
            in0_groups.append([(x, 8), (x, 9)])
    assert len(in1_groups) == 24
    return in1_groups, in0_groups


def _crs(coords: list[tuple[int, int]]) -> ttnn.CoreRangeSet:
    # Merge into maximal axis-aligned rectangles so CQ dispatch sees 2-3 CoreRanges instead of 96.
    pts = set(coords)
    rects = []
    while pts:
        x0, y0 = min(pts, key=lambda c: (c[1], c[0]))
        x1 = x0
        while (x1 + 1, y0) in pts:
            x1 += 1
        y1 = y0
        while all((x, y1 + 1) in pts for x in range(x0, x1 + 1)):
            y1 += 1
        for y in range(y0, y1 + 1):
            for x in range(x0, x1 + 1):
                pts.remove((x, y))
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1)))
    return ttnn.CoreRangeSet(rects)


def can_mcast_gres(x, w, gate_win, resid) -> bool:
    if x.layout != ttnn.TILE_LAYOUT or w.layout != ttnn.TILE_LAYOUT:
        return False
    if x.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16:
        return False
    if isinstance(gate_win, tuple) and len(gate_win) >= 4 and gate_win[3] is not None:
        return False
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    if int(gs.x) < 11 or int(gs.y) < 10:
        return False
    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    return Nt == 24 and Mt >= 4 and Mt % 4 == 0 and Kt % 4 == 0


def matmul_gate_add_96(x, w, gate_win, resid, ckc, *, memory_config=None, kb=None):
    """96-core 24x4 dual-1D hardware-multicast resid + gate * (x @ w)."""
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)

    gate_t, g_off_el, g_w_el = gate_win[0], int(gate_win[1]), int(gate_win[2])
    assert g_off_el % TILE_HW == 0 and g_w_el == 768, (g_off_el, g_w_el)
    g_col_off = g_off_el // TILE_HW
    g_stride = int(gate_t.padded_shape[-1]) // TILE_HW

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    assert Nt == 24 and Mt % 4 == 0, (Mt, Kt, Nt)

    pm = Mt // 4
    pm_chunk = min(pm, 4)
    if kb is None:
        kb = 8 if Kt % 8 == 0 else 4
    assert Kt % kb == 0, (Kt, kb)
    nb = Kt // kb

    mc_out = resid.memory_config() if memory_config is None else memory_config
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    fid, approx, fp32, dst_full = ckc_args(ckc)
    key = (
        id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_CACHE.get(key)
    if prog is None:
        in1_groups, in0_groups = _layout_24x4(gx, gy)
        all_coords = [c for g in in1_groups for c in g]
        in1_senders = [g[0] for g in in1_groups]
        in1_recvs = [c for g in in1_groups for c in g[1:]]
        in0_senders = [g[0] for g in in0_groups]
        in0_recvs = [c for g in in0_groups for c in g[1:]]

        all_crs = _crs(all_coords)
        in1_s_crs, in1_r_crs = _crs(in1_senders), _crs(in1_recvs)
        in0_s_crs, in0_r_crs = _crs(in0_senders), _crs(in0_recvs)

        def phys(xy):
            p = dev.worker_core_from_logical_core(ttnn.CoreCoord(xy[0], xy[1]))
            return int(p.x), int(p.y)

        # Map each core -> (r_idx, n_col)
        core_rn = {}
        for n_col, grp in enumerate(in1_groups):
            for r_idx, xy in enumerate(grp):
                core_rn[xy] = (r_idx, n_col)

        in0_ts = tile_bytes(x.dtype)
        in1_ts = tile_bytes(w.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)

        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * pm_chunk * kb * in0_ts),
            _cb(1, all_crs, w.dtype, in1_ts, db * kb * in1_ts),
            _cb(2, all_crs, gate_t.dtype, g_ts, pm_chunk * g_ts),
            _cb(3, all_crs, resid.dtype, r_ts, pm_chunk * r_ts),
            _cb(4, all_crs, out.dtype, o_ts, pm_chunk * o_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_s_ct = [Kt, kb, nb, Nt, g_stride, pm_chunk, 1] + ta_x + ta_g + ta_r
        in0_r_ct = [Kt, kb, nb, Nt, g_stride, pm_chunk, 0] + ta_x + ta_g + ta_r
        in1_s_ct = [Kt, kb, nb, Nt, pm_chunk, 1] + ta_w + ta_o
        in1_r_ct = [Kt, kb, nb, Nt, pm_chunk, 0] + ta_w + ta_o
        cmp_ct = [kb, nb, pm_chunk]

        rt_in0_s, rt_in0_r = [], []
        for grp in in0_groups:
            sx, sy = phys(grp[0])
            recvs_phys = [phys(c) for c in grp[1:]]
            rx0 = min(p[0] for p in recvs_phys)
            ry0 = min(p[1] for p in recvs_phys)
            rx1 = max(p[0] for p in recvs_phys)
            ry1 = max(p[1] for p in recvs_phys)
            assert rx0 == rx1 or ry0 == ry1, recvs_phys
            nd = len(recvs_phys)
            for idx, xy in enumerate(grp):
                r_idx, n_col = core_rn[xy]
                cc = ttnn.CoreCoord(xy[0], xy[1])
                m_start = r_idx * pm
                if idx == 0:
                    rt_in0_s.append((cc, [m_start, pm, n_col, rx0, ry0, rx1, ry1, nd]))
                else:
                    rt_in0_r.append((cc, [m_start, pm, n_col, sx, sy, 0, 0, 0]))

        rt_in1_s, rt_in1_r, rt_cmp = [], [], []
        for n_col, grp in enumerate(in1_groups):
            sx, sy = phys(grp[0])
            recvs_phys = [phys(c) for c in grp[1:]]
            rx0 = min(p[0] for p in recvs_phys)
            ry0 = min(p[1] for p in recvs_phys)
            rx1 = max(p[0] for p in recvs_phys)
            ry1 = max(p[1] for p in recvs_phys)
            assert rx0 == rx1 or ry0 == ry1, recvs_phys
            nd = len(recvs_phys)
            for r_idx, xy in enumerate(grp):
                cc = ttnn.CoreCoord(xy[0], xy[1])
                m_start = r_idx * pm
                rt_cmp.append((cc, [pm]))
                if r_idx == 0:
                    rt_in1_s.append((cc, [m_start, pm, n_col, rx0, ry0, rx1, ry1, nd]))
                else:
                    rt_in1_r.append((cc, [m_start, pm, n_col, sx, sy, 0, 0, 0]))

        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]

        k_in0_s = ttnn.KernelDescriptor(
            kernel_source=K_IN0_GRES, core_ranges=in0_s_crs, compile_time_args=in0_s_ct,
            common_runtime_args=in0_common, runtime_args=rt_in0_s,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in0_r = ttnn.KernelDescriptor(
            kernel_source=K_IN0_GRES, core_ranges=in0_r_crs, compile_time_args=in0_r_ct,
            common_runtime_args=in0_common, runtime_args=rt_in0_r,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1_s = ttnn.KernelDescriptor(
            kernel_source=K_IN1_GRES, core_ranges=in1_s_crs, compile_time_args=in1_s_ct,
            common_runtime_args=in1_common, runtime_args=rt_in1_s,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_in1_r = ttnn.KernelDescriptor(
            kernel_source=K_IN1_GRES, core_ranges=in1_r_crs, compile_time_args=in1_r_ct,
            common_runtime_args=in1_common, runtime_args=rt_in1_r,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=K_CMP_GRES, core_ranges=all_crs, compile_time_args=cmp_ct,
            runtime_args=rt_cmp,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[k_in0_s, k_in0_r, k_in1_s, k_in1_r, k_cmp], cbs=cbs, semaphores=sems,
        )
        _GRES_CACHE[key] = prog
    else:
        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]
        prog.kernels[0].common_runtime_args = in0_common
        prog.kernels[1].common_runtime_args = in0_common
        prog.kernels[2].common_runtime_args = in1_common
        prog.kernels[3].common_runtime_args = in1_common

    return ttnn.generic_op([x, w, gate_t, resid, out], prog)

K_IN0_8X12 = str(KDIR / "reader_in0_8x12.cpp")
K_IN1_8X12 = str(KDIR / "mcast_in1_8x12.cpp")
K_CMP_8X12 = str(KDIR / "compute_8x12.cpp")
_GRES_8X12_CACHE: dict = {}


def matmul_gate_add_8x12(x, w, gate_win, resid, ckc, *, memory_config=None, kb=None):
    """96-core 8x12 2-sender split hardware-multicast resid + gate * (x @ w).
    Each M-row uses 2 senders (1 tile-row each); each N-col uses 2 senders (24 DRAM readers total!).
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    assert gx >= 11 and gy >= 9, (gx, gy)

    gate_t, g_off_el, g_w_el = gate_win[0], int(gate_win[1]), int(gate_win[2])
    assert g_off_el % TILE_HW == 0 and g_w_el == 768, (g_off_el, g_w_el)
    g_col_off = g_off_el // TILE_HW
    g_stride = int(gate_t.padded_shape[-1]) // TILE_HW

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    assert Nt == 24 and Mt % 16 == 0, (Mt, Kt, Nt)
    m_chunks = Mt // 16

    if kb is None:
        kb = 8 if Kt % 8 == 0 else 4
    assert Kt % kb == 0, (Kt, kb)
    nb = Kt // kb

    mc_out = resid.memory_config() if memory_config is None else memory_config
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    fid, approx, fp32, dst_full = ckc_args(ckc)
    key = (
        id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_8X12_CACHE.get(key)
    if prog is None:
        # 8 M-rows (r=0..7) x 12 N-cols (c=0..11)
        # On 12x10: (c, r) for c=0..11, r=0..7
        # On 11x10: (c, r) for c=0..10, r=0..7; c=11 -> (r, 8) for r=0..7
        w_band = 12 if gx >= 12 else 11
        has_extra = 1 if w_band == 11 else 0

        def coord(r, c):
            return (c, r) if c < w_band else (r, 8)

        def phys(xy):
            p = dev.worker_core_from_logical_core(ttnn.CoreCoord(xy[0], xy[1]))
            return int(p.x), int(p.y)

        all_coords = [coord(r, c) for r in range(8) for c in range(12)]
        all_crs = _crs(all_coords)

        in0_ts = tile_bytes(x.dtype)
        in1_ts = tile_bytes(w.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * kb * in0_ts),
            _cb(1, all_crs, x.dtype, in0_ts, db * kb * in0_ts),
            _cb(2, all_crs, w.dtype, in1_ts, db * kb * in1_ts),
            _cb(3, all_crs, w.dtype, in1_ts, db * kb * in1_ts),
            _cb(4, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(5, all_crs, resid.dtype, r_ts, 4 * r_ts),
            _cb(6, all_crs, out.dtype, o_ts, 4 * o_ts),
            _cb(7, all_crs, ttnn.float32, f32_ts, f32_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(8)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_ct = [Kt, kb, nb, Nt, g_stride, m_chunks] + ta_x + ta_g + ta_r
        in1_ct = [Kt, kb, nb, Nt, m_chunks] + ta_w + ta_o
        cmp_ct = [kb, nb, m_chunks]

        rt_in0, rt_in1 = [], []
        for r in range(8):
            # Row r: in0 r0 sender = (0, r) -> mcast (1..w_band-1, r) [+ unicast (r, 8)]
            #        in0 r1 sender = (w_band-1, r) -> mcast (0..w_band-2, r) [+ unicast (r, 8)]
            r0_s_xy = coord(r, 0)
            r1_s_xy = coord(r, w_band - 1)
            r0_sx, r0_sy = phys(r0_s_xy)
            r1_sx, r1_sy = phys(r1_s_xy)
            r0_recvs = [phys(coord(r, cc)) for cc in range(1, w_band)]
            r1_recvs = [phys(coord(r, cc)) for cc in range(0, w_band - 1)]
            r0_rx0, r0_ry0 = min(p[0] for p in r0_recvs), min(p[1] for p in r0_recvs)
            r0_rx1, r0_ry1 = max(p[0] for p in r0_recvs), max(p[1] for p in r0_recvs)
            r1_rx0, r1_ry0 = min(p[0] for p in r1_recvs), min(p[1] for p in r1_recvs)
            r1_rx1, r1_ry1 = max(p[0] for p in r1_recvs), max(p[1] for p in r1_recvs)
            ex_x, ex_y = phys((r, 8)) if has_extra else (0, 0)

            for c in range(12):
                xy = coord(r, c)
                cc = ttnn.CoreCoord(xy[0], xy[1])
                m_start = r * 2 * m_chunks
                n_start = c * 2

                # in0 role
                if c == 0:
                    in0_role = 1
                    args_r0 = [r0_rx0, r0_ry0, r0_rx1, r0_ry1, len(r0_recvs)]
                    args_r1 = [r1_sx, r1_sy, 0, 0, 0]
                    he = has_extra
                elif c == w_band - 1:
                    in0_role = 2
                    args_r0 = [r0_sx, r0_sy, 0, 0, 0]
                    args_r1 = [r1_rx0, r1_ry0, r1_rx1, r1_ry1, len(r1_recvs)]
                    he = has_extra
                else:
                    in0_role = 0
                    args_r0 = [r0_sx, r0_sy, 0, 0, 0]
                    args_r1 = [r1_sx, r1_sy, 0, 0, 0]
                    he = 0
                rt_in0.append((cc, [in0_role, m_start, n_start] + args_r0 + args_r1 + [he, ex_x, ex_y]))

                # in1 role (col c: c0 sender = coord(0, c) -> mcast r=1..7; c1 sender = coord(7, c) -> mcast r=0..6)
                c0_sx, c0_sy = phys(coord(0, c))
                c1_sx, c1_sy = phys(coord(7, c))
                c0_recvs = [phys(coord(rr, c)) for rr in range(1, 8)]
                c1_recvs = [phys(coord(rr, c)) for rr in range(0, 7)]
                c0_rx0, c0_ry0 = min(p[0] for p in c0_recvs), min(p[1] for p in c0_recvs)
                c0_rx1, c0_ry1 = max(p[0] for p in c0_recvs), max(p[1] for p in c0_recvs)
                c1_rx0, c1_ry0 = min(p[0] for p in c1_recvs), min(p[1] for p in c1_recvs)
                c1_rx1, c1_ry1 = max(p[0] for p in c1_recvs), max(p[1] for p in c1_recvs)
                if r == 0:
                    in1_role = 1
                    args_c0 = [c0_rx0, c0_ry0, c0_rx1, c0_ry1, len(c0_recvs)]
                    args_c1 = [c1_sx, c1_sy, 0, 0, 0]
                elif r == 7:
                    in1_role = 2
                    args_c0 = [c0_sx, c0_sy, 0, 0, 0]
                    args_c1 = [c1_rx0, c1_ry0, c1_rx1, c1_ry1, len(c1_recvs)]
                else:
                    in1_role = 0
                    args_c0 = [c0_sx, c0_sy, 0, 0, 0]
                    args_c1 = [c1_sx, c1_sy, 0, 0, 0]
                rt_in1.append((cc, [in1_role, m_start, n_start] + args_c0 + args_c1))

        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]

        k_in0 = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X12, core_ranges=all_crs, compile_time_args=in0_ct,
            common_runtime_args=in0_common, runtime_args=rt_in0,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1 = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X12, core_ranges=all_crs, compile_time_args=in1_ct,
            common_runtime_args=in1_common, runtime_args=rt_in1,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=K_CMP_8X12, core_ranges=all_crs, compile_time_args=cmp_ct,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_in0, k_in1, k_cmp], cbs=cbs, semaphores=sems)
        _GRES_8X12_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off
        ]
        prog.kernels[1].common_runtime_args = [w.buffer_address(), out.buffer_address()]

    return ttnn.generic_op([x, w, gate_t, resid, out], prog)

K_IN0_8X12V2 = str(KDIR / "reader_in0_8x12v2.cpp")
K_IN1_8X12V2 = str(KDIR / "mcast_in1_8x12v2.cpp")
K_CMP_8X12V2 = str(KDIR / "compute_8x12v2.cpp")
_GRES_8X12V2_CACHE: dict = {}


def matmul_gate_add_8x12v2(x, w, gate_win, resid, ckc, *, memory_config=None, kb=None):
    """96-core 8x12 single-sender torus-aligned hardware-multicast resid + gate * (x @ w),
    using matmul_block (2x2), linked semaphore multicast (no writes_flushed in K-loop),
    and overlapped gate/resid reads. Works on both 11x10 (p300c) and 12x10 (p150a).
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    assert gx >= 11 and gy >= 9, (gx, gy)

    gate_t, g_off_el, g_w_el = gate_win[0], int(gate_win[1]), int(gate_win[2])
    assert g_off_el % TILE_HW == 0 and g_w_el == 768, (g_off_el, g_w_el)
    g_col_off = g_off_el // TILE_HW
    g_stride = int(gate_t.padded_shape[-1]) // TILE_HW

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    assert Nt == 24 and Mt % 16 == 0, (Mt, Kt, Nt)
    m_chunks = Mt // 16

    if kb is None:
        kb = 8 if Kt % 8 == 0 else 4
    assert Kt % kb == 0, (Kt, kb)
    nb = Kt // kb

    mc_out = resid.memory_config() if memory_config is None else memory_config
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    fid, approx, fp32, dst_full = ckc_args(ckc)
    key = (
        id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_8X12V2_CACHE.get(key)
    if prog is None:
        w_band = 12 if gx >= 12 else 11
        has_extra = 1 if w_band == 11 else 0

        def coord(r, c):
            return (c, r) if c < w_band else (r, 8)

        def phys(xy):
            p = dev.worker_core_from_logical_core(ttnn.CoreCoord(xy[0], xy[1]))
            return int(p.x), int(p.y)

        all_coords = [coord(r, c) for r in range(8) for c in range(12)]
        in0_s_coords = [coord(r, w_band - 1) for r in range(8)]
        in0_r_coords = [coord(r, c) for r in range(8) for c in range(12) if c != w_band - 1]
        in1_s_coords = [coord(0, c) for c in range(12)]
        in1_r_coords = [coord(r, c) for r in range(1, 8) for c in range(12)]

        all_crs = _crs(all_coords)
        in0_s_crs, in0_r_crs = _crs(in0_s_coords), _crs(in0_r_coords)
        in1_s_crs, in1_r_crs = _crs(in1_s_coords), _crs(in1_r_coords)

        in0_ts = tile_bytes(x.dtype)
        in1_ts = tile_bytes(w.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * 2 * kb * in0_ts),
            _cb(1, all_crs, w.dtype, in1_ts, db * 2 * kb * in1_ts),
            _cb(2, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(3, all_crs, resid.dtype, r_ts, 4 * r_ts),
            _cb(4, all_crs, out.dtype, o_ts, 4 * o_ts),
            _cb(5, all_crs, ttnn.float32, f32_ts, f32_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_s_ct = [Kt, kb, nb, Nt, g_stride, m_chunks, 1] + ta_x + ta_g + ta_r
        in0_r_ct = [Kt, kb, nb, Nt, g_stride, m_chunks, 0] + ta_x + ta_g + ta_r
        in1_s_ct = [Kt, kb, nb, Nt, m_chunks, 1] + ta_w + ta_o
        in1_r_ct = [Kt, kb, nb, Nt, m_chunks, 0] + ta_w + ta_o
        cmp_ct = [kb, nb, m_chunks]

        rt_in0_s, rt_in0_r, rt_in1_s, rt_in1_r = [], [], [], []
        for r in range(8):
            in0_sx, in0_sy = phys(coord(r, w_band - 1))
            recvs = [phys(coord(r, cc)) for cc in range(0, w_band - 1)]
            rx0, ry0 = min(p[0] for p in recvs), min(p[1] for p in recvs)
            rx1, ry1 = max(p[0] for p in recvs), max(p[1] for p in recvs)
            ex_x, ex_y = phys((r, 8)) if has_extra else (0, 0)
            m_start = r * 2 * m_chunks

            for c in range(12):
                xy = coord(r, c)
                cc = ttnn.CoreCoord(xy[0], xy[1])
                n_start = c * 2
                if c == w_band - 1:
                    rt_in0_s.append((cc, [m_start, n_start, rx0, ry0, rx1, ry1, len(recvs), has_extra, ex_x, ex_y]))
                else:
                    rt_in0_r.append((cc, [m_start, n_start, in0_sx, in0_sy, 0, 0, 0, 0, 0, 0]))

                in1_sx, in1_sy = phys(coord(0, c))
                c_recvs = [phys(coord(rr, c)) for rr in range(1, 8)]
                cx0, cy0 = min(p[0] for p in c_recvs), min(p[1] for p in c_recvs)
                cx1, cy1 = max(p[0] for p in c_recvs), max(p[1] for p in c_recvs)
                if r == 0:
                    rt_in1_s.append((cc, [m_start, n_start, cx0, cy0, cx1, cy1, len(c_recvs)]))
                else:
                    rt_in1_r.append((cc, [m_start, n_start, in1_sx, in1_sy, 0, 0, 0]))

        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]

        k_in0_s = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X12V2, core_ranges=in0_s_crs, compile_time_args=in0_s_ct,
            common_runtime_args=in0_common, runtime_args=rt_in0_s,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in0_r = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X12V2, core_ranges=in0_r_crs, compile_time_args=in0_r_ct,
            common_runtime_args=in0_common, runtime_args=rt_in0_r,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1_s = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X12V2, core_ranges=in1_s_crs, compile_time_args=in1_s_ct,
            common_runtime_args=in1_common, runtime_args=rt_in1_s,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_in1_r = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X12V2, core_ranges=in1_r_crs, compile_time_args=in1_r_ct,
            common_runtime_args=in1_common, runtime_args=rt_in1_r,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=K_CMP_8X12V2, core_ranges=all_crs, compile_time_args=cmp_ct,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(
            kernels=[k_in0_s, k_in0_r, k_in1_s, k_in1_r, k_cmp], cbs=cbs, semaphores=sems,
        )
        _GRES_8X12V2_CACHE[key] = prog
    else:
        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]
        prog.kernels[0].common_runtime_args = in0_common
        prog.kernels[1].common_runtime_args = in0_common
        prog.kernels[2].common_runtime_args = in1_common
        prog.kernels[3].common_runtime_args = in1_common

    return ttnn.generic_op([x, w, gate_t, resid, out], prog)

K_IN0_8X12V3 = str(KDIR / "reader_in0_8x12v3.cpp")
K_IN1_8X12V3 = str(KDIR / "mcast_in1_8x12v3.cpp")
_GRES_8X12V3_CACHE: dict = {}


def matmul_gate_add_8x12v3(x, w, gate_win, resid, ckc, *, memory_config=None, kb=None):
    """Zero-RTA 3-kernel 96-core 8x12 hardware-multicast resid + gate * (x @ w).
    Uses compile-time PHYS_X/PHYS_Y LUT (zero per-core runtime args!), 2x2 matmul_block,
    linked semaphore multicast, col-11 self-read on 11x10, and overlapped gate/resid reads.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    assert gx >= 11 and gy >= 9, (gx, gy)

    gate_t, g_off_el, g_w_el = gate_win[0], int(gate_win[1]), int(gate_win[2])
    assert g_off_el % TILE_HW == 0 and g_w_el == 768, (g_off_el, g_w_el)
    g_col_off = g_off_el // TILE_HW
    g_stride = int(gate_t.padded_shape[-1]) // TILE_HW

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    assert Nt == 24 and Mt % 16 == 0, (Mt, Kt, Nt)
    m_chunks = Mt // 16

    if kb is None:
        kb = 8 if Kt % 8 == 0 else 4
    assert Kt % kb == 0, (Kt, kb)
    nb = Kt // kb

    mc_out = resid.memory_config() if memory_config is None else memory_config
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    fid, approx, fp32, dst_full = ckc_args(ckc)
    key = (
        id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_8X12V3_CACHE.get(key)
    if prog is None:
        w_band = 12 if gx >= 12 else 11
        phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)] + ([0] if w_band == 11 else [])
        phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(9)]

        if w_band == 12:
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 7))])
        else:
            all_crs = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)),
            ])

        in0_ts = tile_bytes(x.dtype)
        in1_ts = tile_bytes(w.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * 2 * kb * in0_ts),
            _cb(1, all_crs, w.dtype, in1_ts, db * 2 * kb * in1_ts),
            _cb(2, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(3, all_crs, resid.dtype, r_ts, 4 * r_ts),
            _cb(4, all_crs, out.dtype, o_ts, 4 * o_ts),
            _cb(5, all_crs, ttnn.float32, f32_ts, f32_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_ct = [Kt, kb, nb, Nt, g_stride, m_chunks, w_band] + phys_x + phys_y + ta_x + ta_g + ta_r
        in1_ct = [Kt, kb, nb, Nt, m_chunks, w_band] + phys_x + phys_y + ta_w + ta_o
        cmp_ct = [kb, nb, m_chunks]

        in0_common = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        in1_common = [w.buffer_address(), out.buffer_address()]

        k_in0 = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X12V3, core_ranges=all_crs, compile_time_args=in0_ct,
            common_runtime_args=in0_common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1 = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X12V3, core_ranges=all_crs, compile_time_args=in1_ct,
            common_runtime_args=in1_common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_cmp = ttnn.KernelDescriptor(
            kernel_source=K_CMP_8X12V2, core_ranges=all_crs, compile_time_args=cmp_ct,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_in0, k_in1, k_cmp], cbs=cbs, semaphores=sems)
        _GRES_8X12V3_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off
        ]
        prog.kernels[1].common_runtime_args = [w.buffer_address(), out.buffer_address()]

    return ttnn.generic_op([x, w, gate_t, resid, out], prog)

K_FC12G_B2A_R = str(KDIR / "reader_fc12g_b2a_8x12.cpp")
K_FC12G_B2A_W = str(KDIR / "writer_fc12g_b2a_8x12.cpp")
K_FC12G_B2A_C = str(KDIR / "compute_fc12g_b2a_8x12.cpp")
_FC12G_B2A_CACHE: dict = {}


def interleave_w3_8x12(w_gt, w_sw, w_ab):
    """Interleave [K, 1536] weights (w_gt, w_sw, w_ab) into [K, 4608] for 8x12 fc12g_b2a:
    per core col c=0..11 (4 output tile-cols = 128 elems, split into 2 sub-cols of 64 elems):
    [gt(c,sc0) | sw(c,sc0) | ab(c,sc0) | gt(c,sc1) | sw(c,sc1) | ab(c,sc1)].
    """
    import torch
    K, N = w_gt.shape
    assert N == 1536 and w_sw.shape == (K, N) and w_ab.shape == (K, N)
    # Reshape each to [K, 12, 2, 64] -> stack products along dim=3 -> [K, 12, 2, 3, 64] -> [K, 4608]
    g = w_gt.reshape(K, 12, 2, 64)
    s = w_sw.reshape(K, 12, 2, 64)
    a = w_ab.reshape(K, 12, 2, 64)
    return torch.stack([g, s, a], dim=3).reshape(K, 3 * N).contiguous()


def fc12g_b2a_8x12(a, w3_12, w_ba, gate_win, resid, ckc, *, memory_config=None, exact_partials=True):
    """Zero-RTA 96-core 8x12 fused L1-resident transition:
    out = resid + gate * ((silu(a @ w_gt) * (a @ w_sw) * (a @ w_ab)) @ w_ba).
    Supports M=512 (Mt=16), K1=768 (Kt1=24), H=1536 (48t), N2=768 (24t) on 11x10 and 12x10 Blackhole.
    """
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    assert gx >= 11 and gy >= 9, (gx, gy)

    gate_t, g_off_el, g_w_el = gate_win[0], int(gate_win[1]), int(gate_win[2])
    assert g_off_el % TILE_HW == 0 and g_w_el == 768, (g_off_el, g_w_el)
    g_col_off = g_off_el // TILE_HW
    g_stride = int(gate_t.padded_shape[-1]) // TILE_HW

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w3_12.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    assert Mt == 16 and Kt1 == 24 and Nt1_tot == 144 and Nt2 == 24, (Mt, Kt1, Nt1_tot, Nt2)

    mc_out = resid.memory_config() if memory_config is None else memory_config
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    fid, approx, fp32, dst_full = ckc_args(ckc)
    key = (
        id(dev), gx, gy, g_stride, bool(exact_partials),
        a.dtype, w3_12.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w3_12.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_CACHE.get(key)
    if prog is None:
        w_band = 12 if gx >= 12 else 11
        phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)] + (
            [0] if w_band == 11 else []
        )
        phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(9)]

        if w_band == 12:
            all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 7))])
        else:
            all_crs = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)),
            ])

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w3_12.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),         # cb_a (96 KB)
            _cb(1, all_crs, w3_12.dtype, w1_ts, 96 * w1_ts),   # cb_w1 (db=2 x 48t = 104 KB)
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),          # cb_gate1 (16 KB)
            _cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),          # cb_b_local (16 KB)
            _cb(4, all_crs, a.dtype, a_ts, 16 * a_ts),         # cb_b_mcast (db=2 x 8t = 32 KB)
            _cb(5, all_crs, w_ba.dtype, w2_ts, 16 * w2_ts),    # cb_w2 (db=2 x 8t = 17 KB)
            _cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),     # cb_gate2 (8 KB)
            _cb(7, all_crs, resid.dtype, r_ts, 4 * r_ts),      # cb_resid (8 KB)
            _cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),        # cb_out (8 KB)
            _cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts), # cb_f32 (16 KB)
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w3_12).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride, w_band] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, 144, 24, w_band] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_ct = [8, 3]
        c_defs = [("FC12G_EXACT_PARTIALS", "1")] if exact_partials else []

        r_common = [a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off]
        w_common = [w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=r_common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=w_common,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_C, core_ranges=all_crs, compile_time_args=c_ct, defines=c_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        _FC12G_B2A_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_col_off
        ]
        prog.kernels[1].common_runtime_args = [w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    return ttnn.generic_op([a, w3_12, w_ba, gate_t, resid, out], prog)
