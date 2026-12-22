"""Zero-RTA 96-core (8x12) Blackhole token-DiT kernels:
- `matmul_gate_add_8x12v3`: 96-core hardware-multicast gated-residual linear (`resid + gate * (x @ w)`),
  for token-DiT `o_proj` (1024->768) and standalone `b_to_a` (1536->768), with optional in-kernel fp32-DST
  sigmoid (`sig_gate=True`, bit-exact with `mm_gres`).
- `fc12g_b2a_8x12`: 96-core L1-resident fused transition (`fc12g -> 1-hop Ring All-Gather -> b_to_a + gres`),
  eliminating the intermediate L1 tensor and 24 programs/step (bit-exact with `fc12g` + `mm_gres` when
  `exact_partials=True, mul_fpu=False`).

Both kernels compute `(r_idx, c_idx)` on-device from `my_x[0]/my_y[0]` and a compile-time `phys_x/phys_y`
LUT (zero per-core runtime args) and run on both 11x10 (p300c) and 12x10 (p150a) Blackhole grids.
"""
import os
from pathlib import Path

SIG_POLY = False
SILU_POLY = False
QKVG_M_BLK = 0


def _sig_poly_on() -> bool:
    return os.environ["TT_BIO_DIT_SIG_POLY"] == "1" if "TT_BIO_DIT_SIG_POLY" in os.environ else bool(SIG_POLY)


def _silu_poly_on() -> bool:
    return os.environ["TT_BIO_DIT_SILU_POLY"] == "1" if "TT_BIO_DIT_SILU_POLY" in os.environ else bool(SILU_POLY)

import torch
import ttnn

from tt_bio import mm_gres
from tt_bio.mm_generic import ckc_args, tile_bytes

KDIR = Path(__file__).resolve().parent / "kernels" / "dit_mcast"
K_IN0_8X12V3 = str(KDIR / "reader_in0_8x12v3.cpp")
K_IN1_8X12V3 = str(KDIR / "mcast_in1_8x12v3.cpp")
K_CMP_8X12V2 = str(KDIR / "compute_8x12v2.cpp")
K_IN0_8X8 = str(KDIR / "reader_in0_8x8.cpp")
K_IN1_8X8 = str(KDIR / "mcast_in1_8x8.cpp")
K_CMP_8X8 = str(KDIR / "compute_8x8.cpp")
K_FC12G_B2A_R = str(KDIR / "reader_fc12g_b2a_8x12.cpp")
K_FC12G_B2A_W = str(KDIR / "writer_fc12g_b2a_8x12.cpp")
K_FC12G_B2A_C = str(KDIR / "compute_fc12g_b2a_8x12.cpp")
K_FC12G_B2A_8X8_R = str(KDIR / "reader_fc12g_b2a_8x8.cpp")
K_FC12G_B2A_8X8_W = str(KDIR / "writer_fc12g_b2a_8x8.cpp")
K_FC12G_B2A_8X8_C = str(KDIR / "compute_fc12g_b2a_8x8.cpp")
K_FC12G_B2A_8X8_2B_R = str(KDIR / "reader_fc12g_b2a_8x8_2b.cpp")
K_FC12G_B2A_8X8_2B_W = str(KDIR / "writer_fc12g_b2a_8x8_2b.cpp")
K_FC12G_B2A_8X8_2B_C = str(KDIR / "compute_fc12g_b2a_8x8_2b.cpp")
K_FC12G_B2A_W2_8X8_R = str(KDIR / "reader_fc12g_b2a_w2_8x8.cpp")
K_FC12G_B2A_W2_8X8_W = str(KDIR / "writer_fc12g_b2a_w2_8x8.cpp")
K_FC12G_B2A_W2_8X8_C = str(KDIR / "compute_fc12g_b2a_w2_8x8.cpp")
K_IN0_10X12 = str(KDIR / "reader_in0_10x12.cpp")
K_IN1_10X12 = str(KDIR / "mcast_in1_10x12.cpp")
K_CMP_10X12 = str(KDIR / "compute_10x12.cpp")
K_FC12G_B2A_10X12_R = str(KDIR / "reader_fc12g_b2a_10x12.cpp")
K_FC12G_B2A_10X12_W = str(KDIR / "writer_fc12g_b2a_10x12.cpp")
K_FC12G_B2A_10X12_C = str(KDIR / "compute_fc12g_b2a_10x12.cpp")
K_FC12G_B2A_ADALN_10X12_R = str(KDIR / "reader_fc12g_b2a_adaln_10x12.cpp")
K_FC12G_B2A_ADALN_10X12_C = str(KDIR / "compute_fc12g_b2a_adaln_10x12.cpp")
K_QKVG_ADALN_10X12_R = str(KDIR / "reader_qkvg_adaln_10x12.cpp")
K_QKVG_ADALN_10X12_W = str(KDIR / "writer_qkvg_adaln_10x12.cpp")
K_QKVG_ADALN_10X12_C = str(KDIR / "compute_qkvg_adaln_10x12.cpp")
K_APB_QKVG_384_R = str(KDIR / "reader_apb_qkvg_384.cpp")
K_APB_QKVG_384_W = str(KDIR / "writer_apb_qkvg_384.cpp")
K_APB_QKVG_384_C = str(KDIR / "compute_apb_qkvg_384.cpp")
K_QKVG_104_R = str(KDIR / "reader_qkvg_104.cpp")
K_QKVG_104_W = str(KDIR / "writer_qkvg_104.cpp")
K_QKVG_104_C = str(KDIR / "compute_qkvg_104.cpp")
K_QKVG_8X8_R = str(KDIR / "reader_qkvg_8x8.cpp")
K_QKVG_8X8_W = str(KDIR / "writer_qkvg_8x8.cpp")
K_QKVG_ADALN_8X8_R = str(KDIR / "reader_qkvg_adaln_8x8.cpp")
K_QKVG_ADALN_8X8_W = str(KDIR / "writer_qkvg_adaln_8x8.cpp")
K_QKVG_ADALN_8X8_C = str(KDIR / "compute_qkvg_adaln_8x8.cpp")
K_FC12G_B2A_ADALN_8X8_R = str(KDIR / "reader_fc12g_b2a_adaln_8x8.cpp")
K_FC12G_B2A_ADALN_8X8_C = str(KDIR / "compute_fc12g_b2a_adaln_8x8.cpp")

TILE_HW = 32
STATS_GRES = [0, 0]   # served, declined
STATS_FUSED = [0, 0]  # served, declined
STATS_QKVG = [0, 0]   # served, declined
_GRES_8X12V3_CACHE: dict = {}
_GRES_8X8_CACHE: dict = {}
_FC12G_B2A_CACHE: dict = {}
_FC12G_B2A_8X8_CACHE: dict = {}
_FC12G_B2A_8X8_2B_CACHE: dict = {}
_FC12G_B2A_W2_8X8_CACHE: dict = {}
_GRES_10X12_CACHE: dict = {}
_FC12G_B2A_10X12_CACHE: dict = {}
_FC12G_B2A_ADALN_10X12_CACHE: dict = {}
_QKVG_ADALN_10X12_CACHE: dict = {}
_QKVG_ADALN_8X8_CACHE: dict = {}
_FC12G_B2A_ADALN_8X8_CACHE: dict = {}
STATS_APB_QKVG = [0, 0]
_APB_QKVG_384_CACHE: dict = {}
_QKVG_104_CACHE: dict = {}
_QKVG_8X8_CACHE: dict = {}
_QKVG_BQ_B8_CACHE: dict = {}


def _cb(idx, crs, dtype, page_size, total_size):
    return ttnn.CBDescriptor(
        total_size=total_size,
        core_ranges=crs,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page_size)],
    )


def _evict_stale(cache: dict, gen: int):
    for k in [k for k in cache if k[0] != gen]:
        cache.pop(k, None)


def _grid_96(dev, gx: int):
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
    return w_band, phys_x, phys_y, all_crs


def _grid_8x8(dev):
    phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(8)]
    phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(8)]
    all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))])
    return phys_x, phys_y, all_crs


def matmul_gate_add_8x8(x, w, gate, resid, ckc, *, memory_config=None, kb=None, sig_gate=False, sig_bf16=False,
                        in_gate=None, in_gate_presig=False):
    """Zero-RTA 3-kernel 64-core (8x8) Wormhole/Blackhole hardware-multicast `resid + gate * (x @ w)`.
    Covers Nt=24 (CW=3 -> 2x3=6 tiles/core) and Mt % 16 == 0 (e.g. 512x768 o_proj / b_to_a).
    Bit-exact with mm_gres (2, 4, 3, 1, 3) when CW=3, KB=4. Returns None if ineligible.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8:
        STATS_GRES[1] += 1
        return None

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    cw = Nt // 8
    if (Nt % 8 != 0 or cw not in (2, 3) or Mt == 0 or Mt % 16 != 0
            or x.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != Nt * TILE_HW
            or resid.dtype not in (ttnn.bfloat16, ttnn.float32)):
        STATS_GRES[1] += 1
        return None

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != Nt * TILE_HW
            or not bool(fp32) or (sig_gate and win[0].dtype not in (ttnn.bfloat16, ttnn.float32))):
        STATS_GRES[1] += 1
        return None
    gate_t, g_page0, g_stride, g_shared = win

    m_chunks = Mt // 16
    if kb is None:
        kb = 4 if Kt % 4 == 0 else (8 if Kt % 8 == 0 else 2)
    if Kt % kb != 0:
        STATS_GRES[1] += 1
        return None
    nb = Kt // kb

    has_ig = in_gate is not None
    if has_ig:
        if (nb > 8 or in_gate.layout != ttnn.TILE_LAYOUT
                or list(in_gate.padded_shape) != a_sh
                or in_gate.dtype != x.dtype
                or in_gate.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or (not in_gate_presig and (x.dtype != ttnn.bfloat16 or in_gate.dtype != ttnn.bfloat16))):
            STATS_GRES[1] += 1
            return None

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (x.memory_config(), w.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_GRES[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    _sig_poly = _sig_poly_on() and sig_gate and sig_bf16
    key = (
        gen, id(dev), gx, gy, Mt, Kt, Nt, cw, kb, g_stride, bool(sig_gate), bool(sig_bf16), bool(_sig_poly),
        bool(has_ig), bool(in_gate_presig),
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        in_gate.dtype if has_ig else None,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        in_gate.memory_config().buffer_type if has_ig else None,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_8X8_CACHE.get(key)
    if prog is None:
        _evict_stale(_GRES_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)

        in0_ts = tile_bytes(x.dtype)
        in1_ts = tile_bytes(w.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        out_tiles = 2 * cw
        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * 2 * kb * in0_ts),
            _cb(1, all_crs, w.dtype, in1_ts, db * cw * kb * in1_ts),
            _cb(2, all_crs, gate_t.dtype, g_ts, out_tiles * g_ts),
            _cb(3, all_crs, resid.dtype, r_ts, out_tiles * r_ts),
            _cb(4, all_crs, out.dtype, o_ts, out_tiles * o_ts),
            _cb(5, all_crs, ttnn.float32, f32_ts, out_tiles * f32_ts),
        ]
        if sig_gate:
            cbs.append(_cb(6, all_crs, gate_t.dtype, g_ts, out_tiles * g_ts))
        if has_ig:
            ig_bytes = 2 * kb * in0_ts
            cbs.append(_cb(7, all_crs, x.dtype, in0_ts, ig_bytes))
            cbs.append(_cb(8, all_crs, in_gate.dtype, in0_ts, ig_bytes))
            cbs.append(_cb(9, all_crs, x.dtype, in0_ts, ig_bytes))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_ig = list(ttnn.TensorAccessorArgs(in_gate).get_compile_time_args()) if has_ig else []
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_ct = [Kt, kb, nb, Nt, g_stride, m_chunks, cw] + phys_x + phys_y + ta_x + ta_g + ta_r + ta_ig
        in1_ct = [Kt, kb, nb, Nt, m_chunks, cw] + phys_x + phys_y + ta_w + ta_o
        cmp_ct = [kb, nb, m_chunks, cw]
        sig_defs = [("MM_GRES_SIG", "1")] if sig_gate else []
        ig_defs = (
            [("MM_GRES_IN_GATE", "1")] + ([("MM_GRES_IN_GATE_PRESIG", "1")] if in_gate_presig else [])
            if has_ig else []
        )
        in0_defs = sig_defs + ig_defs
        cmp_defs = (sig_defs
                    + ([("MM_GRES_SIG_BF16", "1")] if (sig_gate and sig_bf16) else [])
                    + ([("MM_GRES_SIG_POLY", "1")] if _sig_poly else []))

        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0, g_shared]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        k_in0 = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X8, core_ranges=all_crs, compile_time_args=in0_ct,
            common_runtime_args=in0_cras,
            defines=in0_defs,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1 = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X8, core_ranges=all_crs, compile_time_args=in1_ct,
            common_runtime_args=[w.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        if has_ig:
            crs_ig = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 7))])
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_8X8, core_ranges=crs_ig, compile_time_args=cmp_ct,
                    defines=cmp_defs + ig_defs, config=c_cfg,
                )
            ]
            if nb < 8:
                crs_rest = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(nb, 0), ttnn.CoreCoord(7, 7))])
                k_cmps.append(
                    ttnn.KernelDescriptor(
                        kernel_source=K_CMP_8X8, core_ranges=crs_rest, compile_time_args=cmp_ct,
                        defines=cmp_defs, config=c_cfg,
                    )
                )
        else:
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_8X8, core_ranges=all_crs, compile_time_args=cmp_ct,
                    defines=cmp_defs, config=c_cfg,
                )
            ]
        prog = ttnn.ProgramDescriptor(kernels=[k_in0, k_in1] + k_cmps, cbs=cbs, semaphores=sems)
        _GRES_8X8_CACHE[key] = prog
    else:
        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0, g_shared]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        prog.kernels[0].common_runtime_args = in0_cras
        prog.kernels[1].common_runtime_args = [w.buffer_address(), out.buffer_address()]

    STATS_GRES[0] += 1
    inputs = [x, w, gate_t, resid, in_gate, out] if has_ig else [x, w, gate_t, resid, out]
    return ttnn.generic_op(inputs, prog)


def _grid_120(dev, gx: int, gy: int):
    if gx < 12 or gy < 10:
        return None
    phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(12)]
    phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(10)]
    all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 9))])
    return phys_x, phys_y, all_crs


def _pair_groups_10(total_pairs: int, x_lo: int = 0, x_hi: int = 11):
    base_p, rem_p = divmod(total_pairs, 10)
    if rem_p == 0:
        return [(ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x_lo, 0), ttnn.CoreCoord(x_hi, 9))]), base_p)]
    return [
        (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x_lo, 0), ttnn.CoreCoord(x_hi, rem_p - 1))]), base_p + 1),
        (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x_lo, rem_p), ttnn.CoreCoord(x_hi, 9))]), base_p),
    ]


def matmul_gate_add_10x12(x, w, gate, resid, ckc, *, memory_config=None, kb=None,
                          sig_gate=False, sig_bf16=False, in_gate=None, in_gate_presig=False):
    """Zero-RTA 3-kernel 120-core 10x12 L1-resident-weight fp32-dest `resid + gate * (x @ w)`.
    Optional `in_gate`: fuses `(x * (in_gate if in_gate_presig else sigmoid(in_gate))) @ w`
    with parallel-row preload/gate on columns `0..nb-1`.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 12 or gy < 10:
        return None

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    if (Nt != 24 or Mt < 20 or Mt % 2 != 0
            or x.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768
            or resid.dtype not in (ttnn.bfloat16, ttnn.float32)):
        return None
    total_pairs = Mt // 2

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype not in (ttnn.bfloat16, ttnn.float32))):
        return None
    gate_t, g_page0, g_stride, _ = win

    if kb is None:
        kb = 4 if Kt % 4 == 0 else (8 if Kt % 8 == 0 else 2)
    if Kt % kb != 0:
        return None
    nb = Kt // kb

    has_ig = in_gate is not None
    if has_ig:
        if (nb > 12 or in_gate.layout != ttnn.TILE_LAYOUT
                or list(in_gate.padded_shape) != a_sh
                or in_gate.dtype != ttnn.bfloat16 or x.dtype != ttnn.bfloat16
                or in_gate.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                or (not in_gate_presig and (2 * kb) % 2 != 0)):
            return None

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (x.memory_config(), w.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        return None

    in1_ts = tile_bytes(w.dtype)
    if 2 * Kt * in1_ts > 262144:
        return None

    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride, bool(sig_gate), bool(sig_bf16),
        _sig_poly_on(),
        has_ig, bool(in_gate_presig) if has_ig else False,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        in_gate.dtype if has_ig else None,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        out.memory_config().buffer_type,
        in_gate.memory_config().buffer_type if has_ig else None,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_10X12_CACHE.get(key)
    if prog is None:
        _evict_stale(_GRES_10X12_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_120(dev, gx, gy)

        in0_ts = tile_bytes(x.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)

        db = 2 if nb > 1 else 1
        cbs = [
            _cb(0, all_crs, x.dtype, in0_ts, db * 2 * kb * in0_ts),
            _cb(1, all_crs, w.dtype, in1_ts, 2 * Kt * in1_ts),
            _cb(2, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(3, all_crs, resid.dtype, r_ts, 4 * r_ts),
            _cb(4, all_crs, out.dtype, o_ts, 4 * o_ts),
        ]
        if sig_gate:
            cbs.append(_cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts))
        if has_ig:
            sender_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 9))])
            ig_ts = tile_bytes(in_gate.dtype)
            cbs.append(_cb(7, sender_crs, x.dtype, in0_ts, 2 * kb * in0_ts))
            cbs.append(_cb(8, sender_crs, in_gate.dtype, ig_ts, 2 * kb * ig_ts))
            cbs.append(_cb(9, sender_crs, x.dtype, in0_ts, 2 * kb * in0_ts))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5 if has_ig else 4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_ig = list(ttnn.TensorAccessorArgs(in_gate).get_compile_time_args()) if has_ig else []
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_ct = [Kt, kb, nb, Nt, g_stride, total_pairs] + phys_x + phys_y + ta_x + ta_g + ta_r + ta_ig
        in1_ct = [Kt, Nt, total_pairs] + phys_x + phys_y + ta_w + ta_o
        sig_defs = [("MM_GRES_SIG", "1")] if sig_gate else []
        ig_defs = (
            [("MM_GRES_IN_GATE", "1")] + ([("MM_GRES_IN_GATE_PRESIG", "1")] if in_gate_presig else [])
            if has_ig else []
        )
        in0_defs = sig_defs + ig_defs
        _sig_poly = _sig_poly_on() and sig_gate and sig_bf16
        cmp_base_defs = (sig_defs
                         + ([("MM_GRES_SIG_BF16", "1")] if (sig_gate and sig_bf16) else [])
                         + ([("MM_GRES_SIG_POLY", "1")] if _sig_poly else []))

        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        k_in0 = ttnn.KernelDescriptor(
            kernel_source=K_IN0_10X12, core_ranges=all_crs, compile_time_args=in0_ct,
            common_runtime_args=in0_cras,
            defines=in0_defs,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1 = ttnn.KernelDescriptor(
            kernel_source=K_IN1_10X12, core_ranges=all_crs, compile_time_args=in1_ct,
            common_runtime_args=[w.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        if has_ig:
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_10X12, core_ranges=crs,
                    compile_time_args=[Kt, kb, nb, mp], defines=cmp_base_defs + ig_defs, config=c_cfg,
                )
                for crs, mp in _pair_groups_10(total_pairs, 0, nb - 1)
            ]
            if nb < 12:
                k_cmps += [
                    ttnn.KernelDescriptor(
                        kernel_source=K_CMP_10X12, core_ranges=crs,
                        compile_time_args=[Kt, kb, nb, mp], defines=cmp_base_defs, config=c_cfg,
                    )
                    for crs, mp in _pair_groups_10(total_pairs, nb, 11)
                ]
        else:
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_10X12, core_ranges=crs,
                    compile_time_args=[Kt, kb, nb, mp], defines=cmp_base_defs, config=c_cfg,
                )
                for crs, mp in _pair_groups_10(total_pairs)
            ]
        prog = ttnn.ProgramDescriptor(kernels=[k_in0, k_in1] + k_cmps, cbs=cbs, semaphores=sems)
        _GRES_10X12_CACHE[key] = prog
    else:
        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        prog.kernels[0].common_runtime_args = in0_cras
        prog.kernels[1].common_runtime_args = [w.buffer_address(), out.buffer_address()]

    STATS_GRES[0] += 1
    inputs = [x, w, gate_t, resid, in_gate, out] if has_ig else [x, w, gate_t, resid, out]
    return ttnn.generic_op(inputs, prog)


def fc12g_b2a_10x12(a, w3_12, w_ba, gate, resid, ckc, *, memory_config=None,
                    exact_partials=True, sig_gate=False, mul_fpu=False, sig_bf16=False,
                    two_prod=False):
    """Zero-RTA 120-core 10x12 fused L1-resident transition (straight 12-core ring + resident w1/w2)."""
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 12 or gy < 10:
        return None

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w3_12.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    nt1_expect = 96 if two_prod else 144
    if (Mt < 20 or Mt % 2 != 0 or Kt1 != 24 or Nt1_tot != nt1_expect or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or a.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768):
        return None
    total_pairs = Mt // 2

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), w3_12.memory_config(), w_ba.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, total_pairs, g_stride, bool(exact_partials), bool(sig_gate), bool(mul_fpu), bool(sig_bf16), bool(two_prod),
        _sig_poly_on(), _silu_poly_on(),
        a.dtype, w3_12.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w3_12.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_10X12_CACHE.get(key)
    if prog is None:
        _evict_stale(_FC12G_B2A_10X12_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_120(dev, gx, gy)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w3_12.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, w3_12.dtype, w1_ts, (192 if two_prod else 288) * w1_ts),
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
            _cb(5, all_crs, w_ba.dtype, w2_ts, 96 * w2_ts),
            _cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(7, all_crs, resid.dtype, r_ts, 4 * r_ts),
            _cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(10, all_crs, ttnn.bfloat16, 2048, 2048),
        ]
        if sig_gate:
            cbs.append(_cb(11, all_crs, gate_t.dtype, g_ts, 4 * g_ts))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w3_12).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride, total_pairs] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, nt1_expect, 24, total_pairs] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_defs = [("FC12G_M_CHUNKS", "2")]
        w_defs = []
        if two_prod:
            c_defs.append(("FC12G_TWO_PROD", "1"))
            w_defs.append(("FC12G_TWO_PROD", "1"))
        if exact_partials and not mul_fpu:
            c_defs.append(("FC12G_EXACT_PARTIALS", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
                if _sig_poly_on():
                    c_defs.append(("MM_GRES_SIG_POLY", "1"))
        if _silu_poly_on():
            c_defs.append(("FC12G_SILU_POLY", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_10X12_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_10X12_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_FC12G_B2A_10X12_C, core_ranges=crs,
                compile_time_args=[8, 3, mp], defines=c_defs, config=c_cfg,
            )
            for crs, mp in _pair_groups_10(total_pairs)
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _FC12G_B2A_10X12_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0
        ]
        prog.kernels[1].common_runtime_args = [w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, w3_12, w_ba, gate_t, resid, out], prog)

def fc12g_b2a_adaln_10x12(a, sc_sb, sc_col_off_el, sb_col_off_el, w3_12, w_ba, gate, ckc, *,
                          sb_tensor=None, eps=1e-5, memory_config=None, exact_partials=False,
                          sig_gate=True, mul_fpu=True, sig_bf16=True, two_prod=True, adaln_sig_poly=False):
    """Zero-RTA 120-core 10x12 fused AdaLN (12-core distributed 2-pass LN + affine) + fc12g -> b_to_a.
    Reuses input `a` (un-normalized residual stream) directly as the residual operand.
    `sc_col_off_el` and `sb_col_off_el` are column offsets in elements (multiples of 32).
    """
    import struct
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 12 or gy < 10:
        return None
    sb_t = sc_sb if sb_tensor is None else sb_tensor

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w3_12.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    nt1_expect = 96 if two_prod else 144
    if (Mt < 20 or Mt % 2 != 0 or Kt1 != 24 or Nt1_tot != nt1_expect or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or a.dtype != ttnn.bfloat16
            or sc_sb.layout != ttnn.TILE_LAYOUT or sc_sb.dtype != ttnn.bfloat16
            or sb_t.layout != ttnn.TILE_LAYOUT or sb_t.dtype != ttnn.bfloat16
            or sc_col_off_el % TILE_HW != 0 or sb_col_off_el % TILE_HW != 0
            or sc_col_off_el + 768 > int(sc_sb.padded_shape[-1])
            or sb_col_off_el + 768 > int(sb_t.padded_shape[-1])):
        return None
    total_pairs = Mt // 2
    sc_sh = [int(d) for d in sc_sb.padded_shape]
    sb_sh = [int(d) for d in sb_t.padded_shape]
    sc_rows = (1 if len(sc_sh) < 3 else sc_sh[-3]) * (sc_sh[-2] // TILE_HW)
    sb_rows = (1 if len(sb_sh) < 3 else sb_sh[-3]) * (sb_sh[-2] // TILE_HW)
    if sc_rows == 0 or sb_rows == 0 or Mt % sc_rows != 0 or Mt % sb_rows != 0:
        return None
    sc_stride = sc_sh[-1] // TILE_HW
    sb_stride = sb_sh[-1] // TILE_HW

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = a.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), sc_sb.memory_config(), sb_t.memory_config(), w3_12.memory_config(),
            w_ba.memory_config(), gate_t.memory_config(), mc_out)):
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a.shape)), a.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / int(a.shape[-1])))[0] >> 16
    scaler_bits = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    key = (
        gen, id(dev), gx, gy, total_pairs, g_stride, sc_stride, sc_rows, sb_stride, sb_rows,
        scaler_bits, eps_bits,
        bool(exact_partials), bool(sig_gate), bool(mul_fpu), bool(sig_bf16), bool(two_prod), bool(adaln_sig_poly),
        a.dtype, w3_12.dtype, w_ba.dtype, gate_t.dtype, out.dtype,
        a.memory_config().buffer_type, sc_sb.memory_config().buffer_type, sb_t.memory_config().buffer_type,
        w3_12.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_ADALN_10X12_CACHE.get(key)
    sc_col_off = sc_col_off_el // TILE_HW
    sb_col_off = sb_col_off_el // TILE_HW
    if prog is None:
        _evict_stale(_FC12G_B2A_ADALN_10X12_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_120(dev, gx, gy)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w3_12.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, w3_12.dtype, w1_ts, (192 if two_prod else 288) * w1_ts),
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
            _cb(5, all_crs, w_ba.dtype, w2_ts, 96 * w2_ts),
            _cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(7, all_crs, a.dtype, a_ts, 4 * a_ts),
            _cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(10, all_crs, ttnn.bfloat16, 2048, 4096),
            _cb(11, all_crs, gate_t.dtype, g_ts, 4 * g_ts),
            _cb(12, all_crs, sc_sb.dtype, a_ts, 4 * a_ts),
            _cb(13, all_crs, sb_t.dtype, a_ts, 4 * a_ts),
            _cb(14, all_crs, ttnn.bfloat16, 2048, 2048),
            _cb(15, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(16, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(17, all_crs, ttnn.float32, f32_ts, 24 * f32_ts),
            _cb(18, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(19, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(20, all_crs, a.dtype, a_ts, 4 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_sc = list(ttnn.TensorAccessorArgs(sc_sb).get_compile_time_args())
        ta_sb = list(ttnn.TensorAccessorArgs(sb_t).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w3_12).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = ([24, 8, 3, 24, g_stride, sc_stride, sc_rows, sb_stride, sb_rows, scaler_bits, eps_bits, total_pairs]
                + phys_x + phys_y + ta_a + ta_sc + ta_sb + ta_g)
        w_ct = [24, 8, 3, nt1_expect, 24, total_pairs] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_defs = [("FC12G_M_CHUNKS", "2")]
        w_defs = []
        if two_prod:
            c_defs.append(("FC12G_TWO_PROD", "1"))
            w_defs.append(("FC12G_TWO_PROD", "1"))
        if exact_partials and not mul_fpu:
            c_defs.append(("FC12G_EXACT_PARTIALS", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))
        if adaln_sig_poly:
            c_defs.append(("ADALN_SIG_POLY", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_ADALN_10X12_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
                                 gate_t.buffer_address(), sc_col_off, sb_col_off, g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_10X12_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_FC12G_B2A_ADALN_10X12_C, core_ranges=crs,
                compile_time_args=[8, 3, mp], defines=c_defs, config=c_cfg,
            )
            for crs, mp in _pair_groups_10(total_pairs)
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _FC12G_B2A_ADALN_10X12_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
            gate_t.buffer_address(), sc_col_off, sb_col_off, g_page0,
        ]
        prog.kernels[1].common_runtime_args = [w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, sc_sb, sb_t, w3_12, w_ba, gate_t, out], prog)


def qkvg_adaln_10x12(a, sc_sb, sc_col_off_el, sb_col_off_el, wq, bq, wg, ckc, *,
                     sb_tensor=None, eps=1e-5, memory_config=None, sig_gate=False, adaln_sig_poly=False):
    """Zero-RTA 120-core 10x12 fused AdaLN (12-core distributed 2-pass LN + affine) + qkvg.
    `sc_col_off_el` and `sb_col_off_el` are column offsets in elements (multiples of 32).
    Returns `(qkv, gate)` or `None` if ineligible.
    """
    import struct
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 12 or gy < 10:
        return None
    sb_t = sc_sb if sb_tensor is None else sb_tensor

    a_sh = [int(d) for d in a.shape]
    a_pad = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_pad[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    if (Mt < 20 or Mt % 2 != 0 or a_pad[-1] != 768
            or tuple(int(d) for d in wq.shape) != (768, 3072)
            or tuple(int(d) for d in wg.shape) != (768, 1024)
            or int(bq.shape[-1]) != 3072
            or a.layout != ttnn.TILE_LAYOUT or a.dtype != ttnn.bfloat16
            or sc_sb.layout != ttnn.TILE_LAYOUT or sc_sb.dtype != ttnn.bfloat16
            or sb_t.layout != ttnn.TILE_LAYOUT or sb_t.dtype != ttnn.bfloat16
            or wq.layout != ttnn.TILE_LAYOUT or wq.dtype != ttnn.bfloat8_b
            or wg.layout != ttnn.TILE_LAYOUT or wg.dtype != ttnn.bfloat8_b
            or bq.layout != ttnn.TILE_LAYOUT or bq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or sc_col_off_el % TILE_HW != 0 or sb_col_off_el % TILE_HW != 0
            or sc_col_off_el + 768 > int(sc_sb.padded_shape[-1])
            or sb_col_off_el + 768 > int(sb_t.padded_shape[-1])):
        return None
    total_pairs = Mt // 2
    sc_sh = [int(d) for d in sc_sb.padded_shape]
    sb_sh = [int(d) for d in sb_t.padded_shape]
    sc_rows = (1 if len(sc_sh) < 3 else sc_sh[-3]) * (sc_sh[-2] // TILE_HW)
    sb_rows = (1 if len(sb_sh) < 3 else sb_sh[-3]) * (sb_sh[-2] // TILE_HW)
    if sc_rows == 0 or sb_rows == 0 or Mt % sc_rows != 0 or Mt % sb_rows != 0:
        return None
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not bool(fp32):
        return None
    mc_out = a.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), sc_sb.memory_config(), sb_t.memory_config(),
            wq.memory_config(), wg.memory_config(), bq.memory_config(), mc_out)):
        return None

    from tt_bio.tenstorrent import device_generation, CAPTURING
    gen = device_generation()
    if bq.dtype != ttnn.bfloat8_b:
        bk = (gen, id(dev), bq.buffer_address())
        bq_b8 = _QKVG_BQ_B8_CACHE.get(bk)
        if bq_b8 is None:
            if CAPTURING[0]:
                return None
            _evict_stale(_QKVG_BQ_B8_CACHE, gen)
            bq_b8 = ttnn.typecast(bq, ttnn.bfloat8_b)
            _QKVG_BQ_B8_CACHE[bk] = bq_b8
        bq = bq_b8

    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(list(a_sh[:-1]) + [3072]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(list(a_sh[:-1]) + [1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    sc_stride = sc_sh[-1] // TILE_HW
    sb_stride = sb_sh[-1] // TILE_HW
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / 768.0))[0] >> 16
    scaler_bits = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    key = (
        gen, id(dev), gx, gy, total_pairs, sc_stride, sc_rows, sb_stride, sb_rows,
        scaler_bits, eps_bits, bool(sig_gate), bool(adaln_sig_poly),
        a.memory_config().buffer_type, sc_sb.memory_config().buffer_type, sb_t.memory_config().buffer_type,
        wq.memory_config().buffer_type, wg.memory_config().buffer_type, bq.memory_config().buffer_type,
        mc_out.buffer_type, fid, approx, fp32, dst_full,
    )
    prog = _QKVG_ADALN_10X12_CACHE.get(key)
    sc_col_off = sc_col_off_el // TILE_HW
    sb_col_off = sb_col_off_el // TILE_HW
    if prog is None:
        _evict_stale(_QKVG_ADALN_10X12_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_120(dev, gx, gy)
        a_ts = tile_bytes(a.dtype)
        w_ts = tile_bytes(wq.dtype)
        b_ts = tile_bytes(bq.dtype)
        o_ts = tile_bytes(oq.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, wq.dtype, w_ts, 288 * w_ts),
            _cb(2, all_crs, bq.dtype, b_ts, 8 * b_ts),
            _cb(4, all_crs, oq.dtype, o_ts, 8 * o_ts),
            _cb(5, all_crs, ttnn.bfloat16, 2048, 4096),
            _cb(7, all_crs, a.dtype, a_ts, 4 * a_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(10, all_crs, ttnn.bfloat16, 2048, 4096),
            _cb(11, all_crs, a.dtype, a_ts, 4 * a_ts),
            _cb(12, all_crs, sc_sb.dtype, a_ts, 4 * a_ts),
            _cb(13, all_crs, sb_t.dtype, a_ts, 4 * a_ts),
            _cb(14, all_crs, ttnn.bfloat16, 2048, 2048),
            _cb(15, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(16, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(17, all_crs, ttnn.float32, f32_ts, 24 * f32_ts),
            _cb(18, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(19, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
            _cb(20, all_crs, a.dtype, a_ts, 4 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_sc = list(ttnn.TensorAccessorArgs(sc_sb).get_compile_time_args())
        ta_sb = list(ttnn.TensorAccessorArgs(sb_t).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(bq).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(wq).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [96, 24, sc_stride, sc_rows, sb_stride, sb_rows, scaler_bits, eps_bits, total_pairs] + phys_x + phys_y + ta_a + ta_sc + ta_sb + ta_b
        w_ct = [24, 8, 3, 96, 32, total_pairs] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og
        c_defs = []
        if sig_gate:
            c_defs.append(("QKVG_SIG_GATE", "1"))
        if adaln_sig_poly:
            c_defs.append(("ADALN_SIG_POLY", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_ADALN_10X12_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
                                 bq.buffer_address(), sc_col_off, sb_col_off],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_ADALN_10X12_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        # Split compute kernels by column group (0..7: 6 sub-cols, 8..11: 4 sub-cols) x row-pair count.
        base_p, rem_p = divmod(total_pairs, 10)
        k_cs = []
        for x_lo, x_hi, n_sub in ((0, 7, 6), (8, 11, 4)):
            if rem_p:
                crs_hi = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x_lo, 0), ttnn.CoreCoord(x_hi, rem_p - 1))])
                k_cs.append(ttnn.KernelDescriptor(
                    kernel_source=K_QKVG_ADALN_10X12_C, core_ranges=crs_hi,
                    compile_time_args=[8, 3, base_p + 1, n_sub], defines=c_defs, config=c_cfg))
            if base_p:
                crs_lo = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x_lo, rem_p), ttnn.CoreCoord(x_hi, 9))])
                k_cs.append(ttnn.KernelDescriptor(
                    kernel_source=K_QKVG_ADALN_10X12_C, core_ranges=crs_lo,
                    compile_time_args=[8, 3, base_p, n_sub], defines=c_defs, config=c_cfg))
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _QKVG_ADALN_10X12_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
            bq.buffer_address(), sc_col_off, sb_col_off,
        ]
        prog.kernels[1].common_runtime_args = [
            wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address(),
        ]

    STATS_QKVG[0] += 1
    ttnn.generic_op([a, sc_sb, sb_t, wq, bq, wg, oq, og], prog)
    return oq, og

def matmul_gate_add_8x12v3(x, w, gate, resid, ckc, *, memory_config=None, kb=None, sig_gate=False, sig_bf16=False, in_gate=None, in_gate_presig=False):
    """Zero-RTA 3-kernel 96-core 8x12 hardware-multicast `resid + gate * (x @ w)`.
    Returns None if the shape/grid/window/dtype is not eligible.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 11 or gy < 9:
        if gx >= 8 and gy >= 8:
            return matmul_gate_add_8x8(
                x, w, gate, resid, ckc,
                memory_config=memory_config, kb=kb, sig_gate=sig_gate, sig_bf16=sig_bf16,
            )
        STATS_GRES[1] += 1
        return None

    a_sh = [int(d) for d in x.padded_shape]
    b_sh = [int(d) for d in w.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt = a_sh[-1] // TILE_HW
    Nt = b_sh[-1] // TILE_HW
    has_ig = in_gate is not None
    if (Nt != 24 or Mt == 0 or Mt % 16 != 0
            or x.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768
            or resid.dtype not in (ttnn.bfloat16, ttnn.float32)
            or (has_ig and (
                in_gate.dtype != ttnn.bfloat16 or x.dtype != ttnn.bfloat16
                or in_gate.layout != ttnn.TILE_LAYOUT
                or [int(d) for d in in_gate.padded_shape] != a_sh
                or in_gate.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
            ))):
        STATS_GRES[1] += 1
        return None

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype not in (ttnn.bfloat16, ttnn.float32))):
        STATS_GRES[1] += 1
        return None
    gate_t, g_page0, g_stride, _ = win

    m_chunks = Mt // 16
    if kb is None:
        kb = 4 if Kt % 4 == 0 else (8 if Kt % 8 == 0 else 2)
    if Kt % kb != 0:
        STATS_GRES[1] += 1
        return None
    nb = Kt // kb

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (x.memory_config(), w.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_GRES[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, Mt, Kt, Nt, kb, g_stride, bool(sig_gate), bool(sig_bf16),
        has_ig, bool(in_gate_presig) if has_ig else False,
        x.dtype, w.dtype, gate_t.dtype, resid.dtype, out.dtype,
        x.memory_config().buffer_type, w.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type,
        in_gate.memory_config().buffer_type if has_ig else None,
        out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _GRES_8X12V3_CACHE.get(key)
    if prog is None:
        _evict_stale(_GRES_8X12V3_CACHE, gen)
        w_band, phys_x, phys_y, all_crs = _grid_96(dev, gx)
        if has_ig and (w_band != 12 or nb > 12):
            STATS_GRES[1] += 1
            return None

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
            _cb(5, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),
        ]
        if sig_gate:
            cbs.append(_cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts))
        if has_ig:
            sender_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(nb - 1, 7))])
            recv_crs = (
                ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(nb, 0), ttnn.CoreCoord(11, 7))])
                if nb < 12 else None
            )
            ig_ts = tile_bytes(in_gate.dtype)
            cbs.append(_cb(7, sender_crs, x.dtype, in0_ts, 2 * kb * in0_ts))
            cbs.append(_cb(8, sender_crs, in_gate.dtype, ig_ts, 2 * kb * ig_ts))
            cbs.append(_cb(9, sender_crs, x.dtype, in0_ts, 2 * kb * in0_ts))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5 if has_ig else 4)]

        ta_x = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_ig = list(ttnn.TensorAccessorArgs(in_gate).get_compile_time_args()) if has_ig else []
        ta_w = list(ttnn.TensorAccessorArgs(w).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        in0_ct = [Kt, kb, nb, Nt, g_stride, m_chunks, w_band] + phys_x + phys_y + ta_x + ta_g + ta_r + ta_ig
        in1_ct = [Kt, kb, nb, Nt, m_chunks, w_band] + phys_x + phys_y + ta_w + ta_o
        cmp_ct = [kb, nb, m_chunks]
        sig_defs = [("MM_GRES_SIG", "1")] if sig_gate else []
        ig_defs = (
            [("MM_GRES_IN_GATE", "1")] + ([("MM_GRES_IN_GATE_PRESIG", "1")] if in_gate_presig else [])
            if has_ig else []
        )
        in0_defs = sig_defs + ig_defs
        cmp_defs = sig_defs + ([("MM_GRES_SIG_BF16", "1")] if (sig_gate and sig_bf16) else [])

        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        k_in0 = ttnn.KernelDescriptor(
            kernel_source=K_IN0_8X12V3, core_ranges=all_crs, compile_time_args=in0_ct,
            common_runtime_args=in0_cras,
            defines=in0_defs,
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_in1 = ttnn.KernelDescriptor(
            kernel_source=K_IN1_8X12V3, core_ranges=all_crs, compile_time_args=in1_ct,
            common_runtime_args=[w.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        if has_ig:
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_8X12V2, core_ranges=sender_crs, compile_time_args=cmp_ct,
                    defines=cmp_defs + ig_defs, config=c_cfg,
                ),
            ]
            if recv_crs is not None:
                k_cmps.append(ttnn.KernelDescriptor(
                    kernel_source=K_CMP_8X12V2, core_ranges=recv_crs, compile_time_args=cmp_ct,
                    defines=cmp_defs, config=c_cfg,
                ))
        else:
            k_cmps = [
                ttnn.KernelDescriptor(
                    kernel_source=K_CMP_8X12V2, core_ranges=all_crs, compile_time_args=cmp_ct,
                    defines=cmp_defs, config=c_cfg,
                ),
            ]
        prog = ttnn.ProgramDescriptor(kernels=[k_in0, k_in1] + k_cmps, cbs=cbs, semaphores=sems)
        _GRES_8X12V3_CACHE[key] = prog
    else:
        in0_cras = [x.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0]
        if has_ig:
            in0_cras.append(in_gate.buffer_address())
        prog.kernels[0].common_runtime_args = in0_cras
        prog.kernels[1].common_runtime_args = [w.buffer_address(), out.buffer_address()]

    STATS_GRES[0] += 1
    tensors = [x, w, gate_t, resid, in_gate, out] if has_ig else [x, w, gate_t, resid, out]
    return ttnn.generic_op(tensors, prog)


def interleave_w3_8x12(w_gt, w_sw, w_ab):
    """Interleave [K, 1536] weights (w_gt, w_sw, w_ab) into [K, 4608] for 8x12 fc12g_b2a:
    per core col c=0..11 (4 output tile-cols = 128 elems, split into 2 sub-cols of 64 elems):
    [gt(c,sc0) | sw(c,sc0) | ab(c,sc0) | gt(c,sc1) | sw(c,sc1) | ab(c,sc1)].
    """
    K, N = w_gt.shape
    assert N == 1536 and w_sw.shape == (K, N) and w_ab.shape == (K, N)
    g = w_gt.reshape(K, 12, 2, 64)
    s = w_sw.reshape(K, 12, 2, 64)
    a = w_ab.reshape(K, 12, 2, 64)
    return torch.stack([g, s, a], dim=3).reshape(K, 3 * N).contiguous()


def interleave_w3_8x8(w_gt, w_sw, w_ab):
    """Interleave [K, 1536] weights (w_gt, w_sw, w_ab) into [K, 4608] for 8x8 Wormhole fc12g_b2a:
    per core col c=0..7 (6 output tile-cols = 192 elems, split into 2 sub-cols of 96 elems):
    [gt(c,sc0) | sw(c,sc0) | ab(c,sc0) | gt(c,sc1) | sw(c,sc1) | ab(c,sc1)].
    """
    K, N = w_gt.shape
    assert N == 1536 and w_sw.shape == (K, N) and w_ab.shape == (K, N)
    g = w_gt.reshape(K, 8, 2, 96)
    s = w_sw.reshape(K, 8, 2, 96)
    a = w_ab.reshape(K, 8, 2, 96)
    return torch.stack([g, s, a], dim=3).reshape(K, 3 * N).contiguous()


def fc12g_b2a_8x8(a, w3_8, w_ba, gate, resid, ckc, *, memory_config=None,
                  sig_gate=False, sig_bf16=False, mul_fpu=False):
    """Zero-RTA 64-core (8x8) Wormhole/Blackhole fused L1-resident transition (1-hop Ring All-Gather):
    `out = resid + gate * ((silu(a @ w_gt) * (a @ w_sw) * (a @ w_ab)) @ w_ba)`.
    Uses ~716 KiB L1 (470 KiB spare on WH). Returns None if ineligible.
    """
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8:
        STATS_FUSED[1] += 1
        return None

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w3_8.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    if (Mt != 16 or Kt1 != 24 or Nt1_tot != 144 or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or a.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768):
        STATS_FUSED[1] += 1
        return None

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        STATS_FUSED[1] += 1
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), w3_8.memory_config(), w_ba.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_FUSED[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, g_stride, bool(sig_gate), bool(sig_bf16), bool(mul_fpu),
        a.dtype, w3_8.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w3_8.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_8X8_CACHE.get(key)
    if prog is None:
        _evict_stale(_FC12G_B2A_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w3_8.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, w3_8.dtype, w1_ts, 144 * w1_ts),
            _cb(2, all_crs, a.dtype, a_ts, 6 * a_ts),
            _cb(3, all_crs, a.dtype, a_ts, 12 * a_ts),
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
            _cb(5, all_crs, w_ba.dtype, w2_ts, 144 * w2_ts),
            _cb(6, all_crs, gate_t.dtype, g_ts, 6 * g_ts),
            _cb(7, all_crs, resid.dtype, r_ts, 6 * r_ts),
            _cb(8, all_crs, out.dtype, o_ts, 6 * o_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(10, all_crs, ttnn.bfloat16, 2048, 2048),
            _cb(12, all_crs, a.dtype, a_ts, 6 * a_ts),
        ]
        if sig_gate:
            cbs.append(_cb(11, all_crs, gate_t.dtype, g_ts, 6 * g_ts))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w3_8).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, 144, 24] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_ct = [8, 3]
        c_defs = []
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[w3_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_C, core_ranges=all_crs, compile_time_args=c_ct, defines=c_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        _FC12G_B2A_8X8_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0
        ]
        prog.kernels[1].common_runtime_args = [w3_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, w3_8, w_ba, gate_t, resid, out], prog)


def interleave_w2_8x12(w_la: torch.Tensor, w_lb: torch.Tensor) -> torch.Tensor:
    """Interleave 2-branch SwiGLU [K, 1536] weights across 12 N-cols x 2 sub-cols x 64 cols for FC12G_TWO_PROD."""
    K, N = w_la.shape
    a = w_la.reshape(K, 12, 2, 64)
    b = w_lb.reshape(K, 12, 2, 64)
    return torch.stack([a, b], dim=3).reshape(K, 2 * N).contiguous()


def fc12g_b2a_8x12(a, w3_12, w_ba, gate, resid, ckc, *, memory_config=None,
                   exact_partials=True, sig_gate=False, mul_fpu=False, sig_bf16=False,
                   two_prod=False):
    """Zero-RTA 96-core 8x12 fused L1-resident transition (1-hop Ring All-Gather + pipelined blk=0):
    `out = resid + gate * ((silu(a @ w_gt) * (a @ w_sw) * (a @ w_ab)) @ w_ba)`.
    Returns None if the shape/grid/window/dtype is not eligible.
    """
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 11 or gy < 9:
        STATS_FUSED[1] += 1
        return None

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w3_12.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    nt1_expect = 96 if two_prod else 144
    m_ok = (Mt >= 16 and Mt % 16 == 0)
    if (not m_ok or Kt1 != 24 or Nt1_tot != nt1_expect or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or a.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768):
        STATS_FUSED[1] += 1
        return None
    m_chunks = Mt // 16

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        STATS_FUSED[1] += 1
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), w3_12.memory_config(), w_ba.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_FUSED[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, m_chunks, g_stride, bool(exact_partials), bool(sig_gate), bool(mul_fpu), bool(sig_bf16), bool(two_prod),
        a.dtype, w3_12.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w3_12.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_CACHE.get(key)
    if prog is None:
        _evict_stale(_FC12G_B2A_CACHE, gen)
        w_band, phys_x, phys_y, all_crs = _grid_96(dev, gx)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w3_12.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),          # cb_a (96 KB)
            _cb(1, all_crs, w3_12.dtype, w1_ts, ((192 if two_prod else 288) if m_chunks > 1 else 96) * w1_ts),  # cb_w1 (resident 192t/288t for m_chunks>1)
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),           # cb_gate1 (16 KB)
            _cb(3, all_crs, a.dtype, a_ts, 8 * a_ts),           # cb_b_local (16 KB)
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),          # cb_b_mcast (12 x 8t = 192 KB)
            _cb(5, all_crs, w_ba.dtype, w2_ts, 96 * w2_ts),     # cb_w2 (2 x 48t = 104 KB)
            _cb(6, all_crs, gate_t.dtype, g_ts, 4 * g_ts),      # cb_gate2 (8 KB)
            _cb(7, all_crs, resid.dtype, r_ts, 4 * r_ts),       # cb_resid (8 KB)
            _cb(8, all_crs, out.dtype, o_ts, 4 * o_ts),         # cb_out (8 KB)
            _cb(9, all_crs, ttnn.float32, f32_ts, 4 * f32_ts),  # cb_f32 (16 KB)
            _cb(10, all_crs, ttnn.bfloat16, 2048, 2048),        # cb_flags (24 x 16B = 2 KB)
        ]
        if sig_gate:
            cbs.append(_cb(11, all_crs, gate_t.dtype, g_ts, 4 * g_ts))  # cb_sig2 (8 KB)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w3_12).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride, w_band] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, nt1_expect, 24, w_band] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_ct = [8, 3]
        r_defs = []
        c_defs = []
        w_defs = []
        if m_chunks > 1:
            mc_def = ("FC12G_M_CHUNKS", str(m_chunks))
            r_defs.append(mc_def)
            w_defs.append(mc_def)
            c_defs.append(mc_def)
        if two_prod:
            c_defs.append(("FC12G_TWO_PROD", "1"))
            w_defs.append(("FC12G_TWO_PROD", "1"))
        if exact_partials and not mul_fpu:
            c_defs.append(("FC12G_EXACT_PARTIALS", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_R, core_ranges=all_crs, compile_time_args=r_ct, defines=r_defs,
            common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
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
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0
        ]
        prog.kernels[1].common_runtime_args = [w3_12.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, w3_12, w_ba, gate_t, resid, out], prog)


def qkvg_104(
    x: ttnn.Tensor,
    wq: ttnn.Tensor,
    bq: ttnn.Tensor,
    wg: ttnn.Tensor,
    ckc,
    *,
    kb_acc: int = 24,
    ovlp_out: bool = True,
    m_blk: int | None = None,
    sig_gate: bool = False,
    memory_config=None,
):
    """Zero-RTA fused `qkv + gate_proj` on 8x13=104 cores (11x10) or 8x16=128 cores (13x10).

    Serves `[1, 512, 768] @ [768, 3072] + bq` and `[1, 512, 768] @ [768, 1024]` in one dispatch,
    emitting `(qkv, gate)` in L1 interleaved. Uses continuous fp32 accumulation (kb_acc=24) and
    fuses qkv bias inside fp32 DST via `cb_ones @ cb_bias_b8` (zero cb_f32, zero reconfig).
    Declines cleanly with `None` for any other shape, dtype, layout, or grid.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    x_sh = tuple(int(d) for d in x.shape)
    x_pad = tuple(int(d) for d in x.padded_shape)
    m_tot = 1
    for d in x_pad[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    m_chunks = Mt // 16 if (Mt >= 16 and Mt % 16 == 0) else 0
    if (
        gx < 11 or gy < 10
        or m_chunks < 1 or m_chunks > 8
        or x_pad[-1] != 768
        or tuple(int(d) for d in wq.shape) != (768, 3072)
        or tuple(int(d) for d in wg.shape) != (768, 1024)
        or int(bq.shape[-1]) != 3072
        or x.dtype != ttnn.bfloat16 or bq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or wq.dtype != ttnn.bfloat8_b or wg.dtype != ttnn.bfloat8_b
        or x.layout != ttnn.TILE_LAYOUT or bq.layout != ttnn.TILE_LAYOUT
        or wq.layout != ttnn.TILE_LAYOUT or wg.layout != ttnn.TILE_LAYOUT
        or any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (x, wq, bq, wg))
    ):
        STATS_QKVG[1] += 1
        return None

    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_QKVG[1] += 1
        return None

    mc_out = (ttnn.L1_MEMORY_CONFIG if m_chunks == 1 else ttnn.DRAM_MEMORY_CONFIG) if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_QKVG[1] += 1
        return None
    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [3072]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation, CAPTURING
    gen = device_generation()
    if bq.dtype != ttnn.bfloat8_b:
        bk = (gen, id(dev), bq.buffer_address())
        bq_b8 = _QKVG_BQ_B8_CACHE.get(bk)
        if bq_b8 is None:
            if CAPTURING[0]:
                ttnn.deallocate(oq)
                ttnn.deallocate(og)
                STATS_QKVG[1] += 1
                return None
            _evict_stale(_QKVG_BQ_B8_CACHE, gen)
            bq_b8 = ttnn.typecast(bq, ttnn.bfloat8_b)
            _QKVG_BQ_B8_CACHE[bk] = bq_b8
        bq = bq_b8
    if m_blk is None:
        import os as _os
        _mb_env = int(_os.environ["TT_BIO_OF3_QKVG_M_BLK"]) if "TT_BIO_OF3_QKVG_M_BLK" in _os.environ else int(QKVG_M_BLK)
        if _mb_env > 0 and m_chunks % _mb_env == 0:
            m_blk = _mb_env
        elif m_chunks <= 4:
            m_blk = m_chunks
        else:
            m_blk = 4 if m_chunks % 4 == 0 else (3 if m_chunks % 3 == 0 else (2 if m_chunks % 2 == 0 else 1))
    if m_blk <= 0 or m_blk > m_chunks or m_chunks % m_blk != 0:
        ttnn.deallocate(oq)
        ttnn.deallocate(og)
        STATS_QKVG[1] += 1
        return None
    key = (
        gen, id(dev), gx, gy, m_chunks, m_blk, bool(ovlp_out), bool(sig_gate),
        x.memory_config().buffer_type, bq.memory_config().buffer_type,
        wq.memory_config().buffer_type, wg.memory_config().buffer_type,
        mc_out.buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _QKVG_104_CACHE.get(key)
    if prog is None:
        _evict_stale(_QKVG_104_CACHE, gen)
        if gx >= 13 and gy >= 10:
            w_band, c_grid, n_stride = 13, 16, 8
            all_crs = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(12, 8)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(10, 9)),
            ])
            c_groups = [
                (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(11, 7))]), 0, 4, 8),
                (ttnn.CoreRangeSet([
                    ttnn.CoreRange(ttnn.CoreCoord(12, 0), ttnn.CoreCoord(12, 7)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(12, 8)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(10, 9)),
                ]), 96, 4, 0),
            ]
        else:
            w_band, c_grid, n_stride = 11, 13, 10
            all_crs = ttnn.CoreRangeSet([
                ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7)),
                ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 9)),
            ])
            c_groups = [
                (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(8, 7))]), 0, 5, 10),
                (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(9, 0), ttnn.CoreCoord(9, 7))]), 90, 5, 6),
                (ttnn.CoreRangeSet([
                    ttnn.CoreRange(ttnn.CoreCoord(10, 0), ttnn.CoreCoord(10, 7)),
                    ttnn.CoreRange(ttnn.CoreCoord(0, 8), ttnn.CoreCoord(7, 8)),
                ]), 96, 5, 0),
                (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 9), ttnn.CoreCoord(7, 9))]), 96, 4, 0),
            ]
        phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)]
        phys_x += [0] * (13 - len(phys_x))
        phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(10)]

        a_ts = tile_bytes(x.dtype)
        w_ts = tile_bytes(wq.dtype)
        b_ts = tile_bytes(bq.dtype)
        o_ts = tile_bytes(oq.dtype)
        n_sub_max = n_stride // 2

        out_slots = max(n_sub_max, 2 * m_blk) if m_blk > 1 else n_sub_max
        cbs = [
            _cb(0, all_crs, x.dtype, a_ts, 48 * m_blk * a_ts),
            _cb(1, all_crs, wq.dtype, w_ts, 48 * w_ts),
            _cb(2, all_crs, bq.dtype, b_ts, n_stride * b_ts),
            _cb(3, all_crs, wq.dtype, w_ts, 48 * w_ts),
            _cb(4, all_crs, oq.dtype, o_ts, out_slots * 4 * o_ts),
            _cb(5, all_crs, ttnn.bfloat16, a_ts, 2 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]

        ta_a = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(bq).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(wq).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [24, 8, 3, 96, n_stride, w_band, c_grid, 128] + phys_x + phys_y + ta_a + ta_b
        w_ct = [24, 8, 3, 96, 32, n_stride, w_band, c_grid, 128, 1 if ovlp_out else 0] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og

        q_defs = ([("QKVG_M_CHUNKS", str(m_chunks))] if m_chunks > 1 else []) + (
            [("QKVG_M_BLK", str(m_blk))] if m_blk != m_chunks else []
        ) + ([("QKVG_SIG_GATE", "1")] if sig_gate else [])
        k_r = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_104_R, core_ranges=all_crs, compile_time_args=r_ct, defines=q_defs,
            common_runtime_args=[x.buffer_address(), bq.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_104_W, core_ranges=all_crs, compile_time_args=w_ct, defines=q_defs,
            common_runtime_args=[wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_QKVG_104_C, core_ranges=crs,
                compile_time_args=[24, 8, 3, 96, ns0, nsub, nq], defines=q_defs,
                config=c_cfg,
            )
            for crs, ns0, nsub, nq in c_groups
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _QKVG_104_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [x.buffer_address(), bq.buffer_address()]
        prog.kernels[1].common_runtime_args = [wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()]

    STATS_QKVG[0] += 1
    ttnn.generic_op([x, wq, bq, wg, oq, og], prog)
    return oq, og


def interleave_w2_8x8(w_la: torch.Tensor, w_lb: torch.Tensor) -> torch.Tensor:
    """Interleave 2-branch SwiGLU [K, 1536] weights across 8 N-cols x 3 sub-cols x 64 cols for 8x8 fc12g_b2a_8x8_2b."""
    K, N = w_la.shape
    assert N == 1536 and w_lb.shape == (K, N)
    a = w_la.reshape(K, 8, 3, 64)
    b = w_lb.reshape(K, 8, 3, 64)
    return torch.stack([a, b], dim=3).reshape(K, 2 * N).contiguous()


def fc12g_b2a_8x8_2b(a, w2_8, w_ba, gate, resid, ckc, *, memory_config=None,
                     exact_partials=True, sig_gate=False, mul_fpu=False, sig_bf16=False):
    """Zero-RTA 64-core (8x8) Wormhole fused L1-resident transition (2-branch SwiGLU + 8-core Ring All-Gather + b_to_a + gres).
    Returns None if the shape/grid/window/dtype is not eligible.
    """
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8:
        STATS_FUSED[1] += 1
        return None

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w2_8.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    m_chunks = Mt // 16 if (Mt >= 16 and Mt % 16 == 0) else 0
    # On Wormhole, FC12G_EXACT_PARTIALS (mul_fpu=False) regressed both speed (+5.4..+7.8%)
    # and pLDDT (-0.18..-0.26) in wh_dit64_{f,n}_ab. Require mul_fpu=True (full FP32 DST
    # accumulation + FPU ELWMUL), which measured -3.07%/-3.87% at dp=-0.00020/-0.00254.
    if (m_chunks < 1 or not mul_fpu or Kt1 != 24 or Nt1_tot != 96 or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or a.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768
            or (m_chunks > 1 and w2_8.dtype != ttnn.bfloat8_b)):
        STATS_FUSED[1] += 1
        return None

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        STATS_FUSED[1] += 1
        return None
    gate_t, g_page0, g_stride, g_shared = win

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), w2_8.memory_config(), w_ba.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_FUSED[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, m_chunks, g_stride, bool(exact_partials), bool(sig_gate), bool(mul_fpu), bool(sig_bf16),
        a.dtype, w2_8.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w2_8.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_8X8_2B_CACHE.get(key)
    if prog is None:
        _evict_stale(_FC12G_B2A_8X8_2B_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w2_8.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, w2_8.dtype, w1_ts, (288 if m_chunks > 1 else 96) * w1_ts),
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(3, all_crs, a.dtype, a_ts, 12 * a_ts),
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
            _cb(5, all_crs, w_ba.dtype, w2_ts, 144 * w2_ts),
            _cb(6, all_crs, gate_t.dtype, g_ts, 6 * g_ts),
            _cb(7, all_crs, resid.dtype, r_ts, 6 * r_ts),
            _cb(8, all_crs, out.dtype, o_ts, 6 * o_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(10, all_crs, ttnn.bfloat16, 2048, 2048),
        ]
        if sig_gate:
            cbs.append(_cb(11, all_crs, gate_t.dtype, g_ts, 6 * g_ts))
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w2_8).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, 96, 24] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_ct = [8, 3]
        r_defs = []
        w_defs = []
        c_defs = []
        if m_chunks > 1:
            mc_def = ("FC12G_M_CHUNKS", str(m_chunks))
            r_defs.append(mc_def)
            w_defs.append(mc_def)
            c_defs.append(mc_def)
        if exact_partials and not mul_fpu:
            c_defs.append(("FC12G_EXACT_PARTIALS", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_2B_R, core_ranges=all_crs, compile_time_args=r_ct, defines=r_defs,
            common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0, g_shared],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_2B_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_8X8_2B_C, core_ranges=all_crs, compile_time_args=c_ct, defines=c_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        _FC12G_B2A_8X8_2B_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0, g_shared
        ]
        prog.kernels[1].common_runtime_args = [w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, w2_8, w_ba, gate_t, resid, out], prog)


def qkvg_8x8(
    x: ttnn.Tensor,
    wq: ttnn.Tensor,
    bq: ttnn.Tensor,
    wg: ttnn.Tensor,
    ckc,
    *,
    ovlp_out: bool = True,
    m_blk: int | None = None,
    sig_gate: bool = False,
    memory_config=None,
):
    """Zero-RTA 64-core (8x8) Wormhole/Blackhole fused `qkv + gate_proj`.

    Serves `[1, 512*m_chunks, 768] @ [768, 3072] + bq` and `[..., 768] @ [768, 1024]` in one
    dispatch (~285 KiB L1/core), reusing `compute_qkvg_104.cpp`. Declines cleanly with `None`
    for any other shape, dtype, layout, or grid.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    x_sh = tuple(int(d) for d in x.shape)
    x_pad = tuple(int(d) for d in x.padded_shape)
    m_tot = 1
    for d in x_pad[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    m_chunks = Mt // 16 if (Mt >= 16 and Mt % 16 == 0) else 0
    if (
        gx < 8 or gy < 8
        or m_chunks < 1 or m_chunks > 8
        or x_pad[-1] != 768
        or tuple(int(d) for d in wq.shape) != (768, 3072)
        or tuple(int(d) for d in wg.shape) != (768, 1024)
        or int(bq.shape[-1]) != 3072
        or x.dtype != ttnn.bfloat16 or bq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or wq.dtype != ttnn.bfloat8_b or wg.dtype != ttnn.bfloat8_b
        or x.layout != ttnn.TILE_LAYOUT or bq.layout != ttnn.TILE_LAYOUT
        or wq.layout != ttnn.TILE_LAYOUT or wg.layout != ttnn.TILE_LAYOUT
        or any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (x, wq, bq, wg))
    ):
        STATS_QKVG[1] += 1
        return None

    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_QKVG[1] += 1
        return None

    mc_out = (ttnn.L1_MEMORY_CONFIG if m_chunks == 1 else ttnn.DRAM_MEMORY_CONFIG) if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_QKVG[1] += 1
        return None
    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [3072]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation, CAPTURING
    gen = device_generation()
    if bq.dtype != ttnn.bfloat8_b:
        bk = (gen, id(dev), bq.buffer_address())
        bq_b8 = _QKVG_BQ_B8_CACHE.get(bk)
        if bq_b8 is None:
            if CAPTURING[0]:
                ttnn.deallocate(oq)
                ttnn.deallocate(og)
                STATS_QKVG[1] += 1
                return None
            _evict_stale(_QKVG_BQ_B8_CACHE, gen)
            bq_b8 = ttnn.typecast(bq, ttnn.bfloat8_b)
            _QKVG_BQ_B8_CACHE[bk] = bq_b8
        bq = bq_b8
    if m_blk is None:
        m_blk = min(m_chunks, 2) if m_chunks % 2 == 0 else 1
    if m_blk <= 0 or m_blk > m_chunks or m_chunks % m_blk != 0:
        ttnn.deallocate(oq)
        ttnn.deallocate(og)
        STATS_QKVG[1] += 1
        return None

    key = (
        gen, id(dev), gx, gy, m_chunks, m_blk, bool(ovlp_out), bool(sig_gate),
        x.memory_config().buffer_type, bq.memory_config().buffer_type,
        wq.memory_config().buffer_type, wg.memory_config().buffer_type,
        mc_out.buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _QKVG_8X8_CACHE.get(key)
    if prog is None:
        _evict_stale(_QKVG_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)
        c_groups = [
            (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(5, 7))]), 0, 8, 16),
            (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(6, 0), ttnn.CoreCoord(7, 7))]), 96, 8, 0),
        ]

        a_ts = tile_bytes(x.dtype)
        w_ts = tile_bytes(wq.dtype)
        b_ts = tile_bytes(bq.dtype)
        o_ts = tile_bytes(oq.dtype)
        out_slots = max(8, 2 * m_blk) if m_blk > 1 else 8
        cbs = [
            _cb(0, all_crs, x.dtype, a_ts, 48 * m_blk * a_ts),
            _cb(1, all_crs, wq.dtype, w_ts, 48 * w_ts),
            _cb(2, all_crs, bq.dtype, b_ts, 16 * b_ts),
            _cb(3, all_crs, wq.dtype, w_ts, 48 * w_ts),
            _cb(4, all_crs, oq.dtype, o_ts, out_slots * 4 * o_ts),
            _cb(5, all_crs, ttnn.bfloat16, a_ts, 2 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]

        ta_a = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(bq).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(wq).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [24, 8, 3, 96] + phys_x + phys_y + ta_a + ta_b
        w_ct = [24, 8, 3, 96, 32, 1 if ovlp_out else 0] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og

        q_defs = ([("QKVG_M_CHUNKS", str(m_chunks))] if m_chunks > 1 else []) + (
            [("QKVG_M_BLK", str(m_blk))] if m_blk != m_chunks else []
        ) + ([("QKVG_SIG_GATE", "1")] if sig_gate else [])
        k_r = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_8X8_R, core_ranges=all_crs, compile_time_args=r_ct, defines=q_defs,
            common_runtime_args=[x.buffer_address(), bq.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_8X8_W, core_ranges=all_crs, compile_time_args=w_ct, defines=q_defs,
            common_runtime_args=[wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_QKVG_104_C, core_ranges=crs,
                compile_time_args=[24, 8, 3, 96, ns0, nsub, nq], defines=q_defs,
                config=c_cfg,
            )
            for crs, ns0, nsub, nq in c_groups
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _QKVG_8X8_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [x.buffer_address(), bq.buffer_address()]
        prog.kernels[1].common_runtime_args = [wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()]

    STATS_QKVG[0] += 1
    ttnn.generic_op([x, wq, bq, wg, oq, og], prog)
    return oq, og


def fc12g_b2a_w2_8x8(a, w2_8, w_ba, gate, resid, ckc, *, memory_config=None,
                  exact_partials=True, sig_gate=False, mul_fpu=False, sig_bf16=False):
    """Zero-RTA 64-core (8x8) Wormhole fused L1-resident transition (2-branch SwiGLU + 8-core Ring All-Gather + b_to_a + gres).
    Returns None if the shape/grid/window/dtype is not eligible.
    """
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8:
        STATS_FUSED[1] += 1
        return None

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w2_8.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    m_chunks = Mt // 16 if (Mt >= 16 and Mt % 16 == 0) else 0
    # On Wormhole, FC12G_EXACT_PARTIALS (mul_fpu=False) regressed both speed (+5.4..+7.8%)
    # and pLDDT (-0.18..-0.26) in wh_dit64_{f,n}_ab. Require mul_fpu=True (full FP32 DST
    # accumulation + FPU ELWMUL), which measured -3.07%/-3.87% at dp=-0.00020/-0.00254.
    if (m_chunks < 1 or not mul_fpu or Kt1 != 24 or Nt1_tot != 96 or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or resid.layout != ttnn.TILE_LAYOUT
            or a.dtype != ttnn.bfloat16 or resid.dtype != ttnn.bfloat16
            or list(resid.padded_shape)[:-1] != a_sh[:-1] or int(resid.padded_shape[-1]) != 768
            or (m_chunks > 1 and w2_8.dtype != ttnn.bfloat8_b)):
        STATS_FUSED[1] += 1
        return None

    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        STATS_FUSED[1] += 1
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = resid.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), w2_8.memory_config(), w_ba.memory_config(), gate_t.memory_config(), resid.memory_config(), mc_out)):
        STATS_FUSED[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(resid.shape)), resid.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    _sig_poly = _sig_poly_on() and sig_gate and sig_bf16
    _silu_poly = _silu_poly_on()
    key = (
        gen, id(dev), gx, gy, m_chunks, g_stride, bool(exact_partials), bool(sig_gate), bool(mul_fpu), bool(sig_bf16),
        bool(_sig_poly), bool(_silu_poly),
        a.dtype, w2_8.dtype, w_ba.dtype, gate_t.dtype, resid.dtype, out.dtype,
        a.memory_config().buffer_type, w2_8.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, resid.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_W2_8X8_CACHE.get(key)
    if prog is None:
        _evict_stale(_FC12G_B2A_W2_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)

        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w2_8.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        r_ts = tile_bytes(resid.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),          # cb_a (96 KB)
            _cb(1, all_crs, w2_8.dtype, w1_ts, (288 if m_chunks > 1 else 96) * w1_ts),  # cb_w1
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),           # cb_gate1 (16 KB)
            _cb(3, all_crs, a.dtype, a_ts, 12 * a_ts),          # cb_b_local (24 KB)
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),          # cb_b_mcast (8 x 12t = 192 KB)
            _cb(5, all_crs, w_ba.dtype, w2_ts, 144 * w2_ts),    # cb_w2 (2 x 72t)
            _cb(6, all_crs, gate_t.dtype, g_ts, 6 * g_ts),      # cb_gate2 (12 KB)
            _cb(7, all_crs, resid.dtype, r_ts, 6 * r_ts),       # cb_resid (12 KB)
            _cb(8, all_crs, out.dtype, o_ts, 6 * o_ts),         # cb_out (12 KB)
            _cb(9, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),  # cb_f32 (24 KB)
            _cb(10, all_crs, ttnn.bfloat16, 2048, 2048),        # cb_flags (24 x 16B = 2 KB)
        ]
        if sig_gate:
            cbs.append(_cb(11, all_crs, gate_t.dtype, g_ts, 6 * g_ts))  # cb_sig2 (12 KB)
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_r = list(ttnn.TensorAccessorArgs(resid).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w2_8).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 8, 3, 24, g_stride] + phys_x + phys_y + ta_a + ta_g + ta_r
        w_ct = [24, 8, 3, 96, 24] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        c_ct = [8, 3]
        r_defs = []
        w_defs = []
        c_defs = []
        if m_chunks > 1:
            mc_def = ("FC12G_M_CHUNKS", str(m_chunks))
            r_defs.append(mc_def)
            w_defs.append(mc_def)
            c_defs.append(mc_def)
        if exact_partials and not mul_fpu:
            c_defs.append(("FC12G_EXACT_PARTIALS", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
                if _sig_poly:
                    c_defs.append(("MM_GRES_SIG_POLY", "1"))
        if _silu_poly:
            c_defs.append(("FC12G_SILU_POLY", "1"))
        if mul_fpu:
            c_defs.append(("FC12G_MUL_FPU", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W2_8X8_R, core_ranges=all_crs, compile_time_args=r_ct, defines=r_defs,
            common_runtime_args=[a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W2_8X8_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W2_8X8_C, core_ranges=all_crs, compile_time_args=c_ct, defines=c_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        _FC12G_B2A_W2_8X8_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), gate_t.buffer_address(), resid.buffer_address(), g_page0
        ]
        prog.kernels[1].common_runtime_args = [w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, w2_8, w_ba, gate_t, resid, out], prog)


def qkvg_adaln_8x8(a, sc_sb, sc_col_off_el, sb_col_off_el, wq, bq, wg, ckc, *,
                   sb_tensor=None, eps=1e-5, memory_config=None, sig_gate=False, adaln_sig_poly=None):
    """Zero-RTA 64-core (8x8) Wormhole fused AdaLN (8-core distributed 2-pass LN, 3 K-tiles/core) + qkvg.
    All 64 cores compute 6 QKV 2-tile sub-cols (12t) and 2 G 2-tile sub-cols (4t) for balanced work.
    `sc_col_off_el` and `sb_col_off_el` are column offsets in elements (multiples of 32).
    Returns `(qkv, gate)` or `None` if ineligible.
    """
    import struct
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8:
        STATS_QKVG[1] += 1
        return None
    sb_t = sc_sb if sb_tensor is None else sb_tensor

    a_sh = [int(d) for d in a.shape]
    a_pad = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_pad[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    if (Mt < 16 or Mt % 2 != 0 or a_pad[-1] != 768
            or tuple(int(d) for d in wq.shape) != (768, 3072)
            or tuple(int(d) for d in wg.shape) != (768, 1024)
            or int(bq.shape[-1]) != 3072
            or a.layout != ttnn.TILE_LAYOUT or a.dtype != ttnn.bfloat16
            or sc_sb.layout != ttnn.TILE_LAYOUT or sc_sb.dtype != ttnn.bfloat16
            or sb_t.layout != ttnn.TILE_LAYOUT or sb_t.dtype != ttnn.bfloat16
            or wq.layout != ttnn.TILE_LAYOUT or wq.dtype != ttnn.bfloat8_b
            or wg.layout != ttnn.TILE_LAYOUT or wg.dtype != ttnn.bfloat8_b
            or bq.layout != ttnn.TILE_LAYOUT or bq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or sc_col_off_el % TILE_HW != 0 or sb_col_off_el % TILE_HW != 0
            or sc_col_off_el + 768 > int(sc_sb.padded_shape[-1])
            or sb_col_off_el + 768 > int(sb_t.padded_shape[-1])):
        STATS_QKVG[1] += 1
        return None
    total_pairs = Mt // 2
    resident_w = total_pairs > 8
    sc_sh = [int(d) for d in sc_sb.padded_shape]
    sb_sh = [int(d) for d in sb_t.padded_shape]
    sc_rows = (1 if len(sc_sh) < 3 else sc_sh[-3]) * (sc_sh[-2] // TILE_HW)
    sb_rows = (1 if len(sb_sh) < 3 else sb_sh[-3]) * (sb_sh[-2] // TILE_HW)
    if sc_rows == 0 or sb_rows == 0 or Mt % sc_rows != 0 or Mt % sb_rows != 0:
        STATS_QKVG[1] += 1
        return None
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not bool(fp32):
        STATS_QKVG[1] += 1
        return None
    mc_out = (ttnn.L1_MEMORY_CONFIG if Mt == 16 else ttnn.DRAM_MEMORY_CONFIG) if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), sc_sb.memory_config(), sb_t.memory_config(),
            wq.memory_config(), wg.memory_config(), bq.memory_config(), mc_out)):
        STATS_QKVG[1] += 1
        return None

    from tt_bio.tenstorrent import device_generation, CAPTURING
    gen = device_generation()
    if bq.dtype != ttnn.bfloat8_b:
        bk = (gen, id(dev), bq.buffer_address())
        bq_b8 = _QKVG_BQ_B8_CACHE.get(bk)
        if bq_b8 is None:
            if CAPTURING[0]:
                STATS_QKVG[1] += 1
                return None
            _evict_stale(_QKVG_BQ_B8_CACHE, gen)
            bq_b8 = ttnn.typecast(bq, ttnn.bfloat8_b)
            _QKVG_BQ_B8_CACHE[bk] = bq_b8
        bq = bq_b8

    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(list(a_sh[:-1]) + [3072]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(list(a_sh[:-1]) + [1024]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    sc_stride = sc_sh[-1] // TILE_HW
    sb_stride = sb_sh[-1] // TILE_HW
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / 768.0))[0] >> 16
    scaler_bits = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    _sig_poly = _sig_poly_on() if adaln_sig_poly is None else bool(adaln_sig_poly)
    key = (
        gen, id(dev), gx, gy, total_pairs, bool(resident_w), sc_stride, sc_rows, sb_stride, sb_rows,
        scaler_bits, eps_bits, bool(sig_gate), bool(_sig_poly),
        a.memory_config().buffer_type, sc_sb.memory_config().buffer_type, sb_t.memory_config().buffer_type,
        wq.memory_config().buffer_type, wg.memory_config().buffer_type, bq.memory_config().buffer_type,
        mc_out.buffer_type, fid, approx, fp32, dst_full,
    )
    prog = _QKVG_ADALN_8X8_CACHE.get(key)
    sc_col_off = sc_col_off_el // TILE_HW
    sb_col_off = sb_col_off_el // TILE_HW
    if prog is None:
        _evict_stale(_QKVG_ADALN_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)
        a_ts = tile_bytes(a.dtype)
        w_ts = tile_bytes(wq.dtype)
        b_ts = tile_bytes(bq.dtype)
        o_ts = tile_bytes(oq.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        w_tiles = 384 if resident_w else 96
        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, wq.dtype, w_ts, w_tiles * w_ts),
            _cb(2, all_crs, bq.dtype, b_ts, 12 * b_ts),
            _cb(4, all_crs, oq.dtype, o_ts, 8 * o_ts),
            _cb(5, all_crs, ttnn.bfloat16, 2048, 4096),
            _cb(7, all_crs, a.dtype, a_ts, 6 * a_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(11, all_crs, a.dtype, a_ts, 6 * a_ts),
            _cb(12, all_crs, sc_sb.dtype, a_ts, 6 * a_ts),
            _cb(13, all_crs, sb_t.dtype, a_ts, 6 * a_ts),
            _cb(14, all_crs, ttnn.bfloat16, 2048, 2048),
            _cb(15, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(16, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(17, all_crs, ttnn.float32, f32_ts, 16 * f32_ts),
            _cb(18, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(19, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(20, all_crs, a.dtype, a_ts, 6 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_sc = list(ttnn.TensorAccessorArgs(sc_sb).get_compile_time_args())
        ta_sb = list(ttnn.TensorAccessorArgs(sb_t).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(bq).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(wq).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [96, 24, sc_stride, sc_rows, sb_stride, sb_rows, scaler_bits, eps_bits, total_pairs] + phys_x + phys_y + ta_a + ta_sc + ta_sb + ta_b
        w_ct = [24, 3, 8, 96, 32, total_pairs, int(resident_w)] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og
        c_defs = []
        if sig_gate:
            c_defs.append(("QKVG_SIG_GATE", "1"))
        if _sig_poly:
            c_defs.append(("ADALN_SIG_POLY", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_ADALN_8X8_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
                                 bq.buffer_address(), sc_col_off, sb_col_off],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_QKVG_ADALN_8X8_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        base_p, rem_p = divmod(total_pairs, 8)
        k_cs = []
        if rem_p:
            crs_hi = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, rem_p - 1))])
            k_cs.append(ttnn.KernelDescriptor(
                kernel_source=K_QKVG_ADALN_8X8_C, core_ranges=crs_hi,
                compile_time_args=[3, 8, base_p + 1, int(resident_w)], defines=c_defs, config=c_cfg))
        if base_p:
            crs_lo = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, rem_p), ttnn.CoreCoord(7, 7))])
            k_cs.append(ttnn.KernelDescriptor(
                kernel_source=K_QKVG_ADALN_8X8_C, core_ranges=crs_lo,
                compile_time_args=[3, 8, base_p, int(resident_w)], defines=c_defs, config=c_cfg))
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _QKVG_ADALN_8X8_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
            bq.buffer_address(), sc_col_off, sb_col_off,
        ]
        prog.kernels[1].common_runtime_args = [
            wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address(),
        ]

    STATS_QKVG[0] += 1
    ttnn.generic_op([a, sc_sb, sb_t, wq, bq, wg, oq, og], prog)
    return oq, og


def fc12g_b2a_adaln_8x8(a, sc_sb, sc_col_off_el, sb_col_off_el, w2_8, w_ba, gate, ckc, *,
                        sb_tensor=None, eps=1e-5, memory_config=None, sig_gate=True,
                        mul_fpu=True, sig_bf16=True, adaln_sig_poly=None, silu_poly=None):
    """Zero-RTA 64-core (8x8) Wormhole fused AdaLN (8-core distributed 2-pass LN, 3 K-tiles/core) + fc12g -> b_to_a.
    Serves Mt=16 (512 aa); reuses input `a` directly as `a_loc` and residual operand.
    Reuses `writer_fc12g_b2a_w2_8x8.cpp` unchanged. Returns None if ineligible.
    """
    import struct
    dev = a.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    if gx < 8 or gy < 8 or not mul_fpu:
        STATS_FUSED[1] += 1
        return None
    sb_t = sc_sb if sb_tensor is None else sb_tensor

    a_sh = [int(d) for d in a.padded_shape]
    m_tot = 1
    for d in a_sh[:-1]:
        m_tot *= d
    Mt = m_tot // TILE_HW
    Kt1 = a_sh[-1] // TILE_HW
    Nt1_tot = int(w2_8.padded_shape[-1]) // TILE_HW
    Nt2 = int(w_ba.padded_shape[-1]) // TILE_HW
    if (Mt != 16 or Kt1 != 24 or Nt1_tot != 96 or Nt2 != 24
            or a.layout != ttnn.TILE_LAYOUT or a.dtype != ttnn.bfloat16
            or sc_sb.layout != ttnn.TILE_LAYOUT or sc_sb.dtype != ttnn.bfloat16
            or sb_t.layout != ttnn.TILE_LAYOUT or sb_t.dtype != ttnn.bfloat16
            or sc_col_off_el % TILE_HW != 0 or sb_col_off_el % TILE_HW != 0
            or sc_col_off_el + 768 > int(sc_sb.padded_shape[-1])
            or sb_col_off_el + 768 > int(sb_t.padded_shape[-1])):
        STATS_FUSED[1] += 1
        return None
    sc_sh = [int(d) for d in sc_sb.padded_shape]
    sb_sh = [int(d) for d in sb_t.padded_shape]
    sc_rows = (1 if len(sc_sh) < 3 else sc_sh[-3]) * (sc_sh[-2] // TILE_HW)
    sb_rows = (1 if len(sb_sh) < 3 else sb_sh[-3]) * (sb_sh[-2] // TILE_HW)
    if sc_rows == 0 or sb_rows == 0 or Mt % sc_rows != 0 or Mt % sb_rows != 0:
        STATS_FUSED[1] += 1
        return None
    win = mm_gres.gate_window(gate, Mt)
    fid, approx, fp32, dst_full = ckc_args(ckc)
    if (win is None or win[3] != 0
            or (gate[2] if isinstance(gate, tuple) else int(gate.shape[-1])) != 768
            or not bool(fp32) or (sig_gate and win[0].dtype != ttnn.bfloat16)):
        STATS_FUSED[1] += 1
        return None
    gate_t, g_page0, g_stride, _ = win

    mc_out = a.memory_config() if memory_config is None else memory_config
    if any(m.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for m in
           (a.memory_config(), sc_sb.memory_config(), sb_t.memory_config(),
            w2_8.memory_config(), w_ba.memory_config(), gate_t.memory_config(), mc_out)):
        STATS_FUSED[1] += 1
        return None
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape(list(a.shape)), a.dtype, ttnn.TILE_LAYOUT, dev, mc_out
    )

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    sc_stride = sc_sh[-1] // TILE_HW
    sb_stride = sb_sh[-1] // TILE_HW
    inv = struct.unpack("<I", struct.pack("<f", 1.0 / 768.0))[0] >> 16
    scaler_bits = (inv << 16) | inv
    eps_bits = struct.unpack("<I", struct.pack("<f", float(eps)))[0]
    _sig_poly = _sig_poly_on() if adaln_sig_poly is None else bool(adaln_sig_poly)
    _silu_poly = _silu_poly_on() if silu_poly is None else bool(silu_poly)
    key = (
        gen, id(dev), gx, gy, g_stride, sc_stride, sc_rows, sb_stride, sb_rows,
        scaler_bits, eps_bits, bool(sig_gate), bool(sig_bf16), bool(_sig_poly), bool(_silu_poly),
        a.dtype, w2_8.dtype, w_ba.dtype, gate_t.dtype, out.dtype,
        a.memory_config().buffer_type, sc_sb.memory_config().buffer_type, sb_t.memory_config().buffer_type,
        w2_8.memory_config().buffer_type, w_ba.memory_config().buffer_type,
        gate_t.memory_config().buffer_type, out.memory_config().buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _FC12G_B2A_ADALN_8X8_CACHE.get(key)
    sc_col_off = sc_col_off_el // TILE_HW
    sb_col_off = sb_col_off_el // TILE_HW
    if prog is None:
        _evict_stale(_FC12G_B2A_ADALN_8X8_CACHE, gen)
        phys_x, phys_y, all_crs = _grid_8x8(dev)
        a_ts = tile_bytes(a.dtype)
        w1_ts = tile_bytes(w2_8.dtype)
        w2_ts = tile_bytes(w_ba.dtype)
        g_ts = tile_bytes(gate_t.dtype)
        o_ts = tile_bytes(out.dtype)
        f32_ts = tile_bytes(ttnn.float32)

        cbs = [
            _cb(0, all_crs, a.dtype, a_ts, 48 * a_ts),
            _cb(1, all_crs, w2_8.dtype, w1_ts, 96 * w1_ts),
            _cb(2, all_crs, a.dtype, a_ts, 8 * a_ts),
            _cb(3, all_crs, a.dtype, a_ts, 12 * a_ts),
            _cb(4, all_crs, a.dtype, a_ts, 96 * a_ts),
            _cb(5, all_crs, w_ba.dtype, w2_ts, 144 * w2_ts),
            _cb(6, all_crs, gate_t.dtype, g_ts, 6 * g_ts),
            _cb(7, all_crs, a.dtype, a_ts, 6 * a_ts),
            _cb(8, all_crs, out.dtype, o_ts, 6 * o_ts),
            _cb(9, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(11, all_crs, a.dtype, a_ts, 6 * a_ts),
            _cb(12, all_crs, sc_sb.dtype, a_ts, 6 * a_ts),
            _cb(13, all_crs, sb_t.dtype, a_ts, 6 * a_ts),
            _cb(14, all_crs, ttnn.bfloat16, 2048, 2048),
            _cb(15, all_crs, ttnn.float32, f32_ts, f32_ts),
            _cb(16, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(17, all_crs, ttnn.float32, f32_ts, 16 * f32_ts),
            _cb(18, all_crs, ttnn.float32, f32_ts, 2 * f32_ts),
            _cb(19, all_crs, ttnn.float32, f32_ts, 6 * f32_ts),
            _cb(20, all_crs, a.dtype, a_ts, 6 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(5)]

        ta_a = list(ttnn.TensorAccessorArgs(a).get_compile_time_args())
        ta_sc = list(ttnn.TensorAccessorArgs(sc_sb).get_compile_time_args())
        ta_sb = list(ttnn.TensorAccessorArgs(sb_t).get_compile_time_args())
        ta_g = list(ttnn.TensorAccessorArgs(gate_t).get_compile_time_args())
        ta_w1 = list(ttnn.TensorAccessorArgs(w2_8).get_compile_time_args())
        ta_w2 = list(ttnn.TensorAccessorArgs(w_ba).get_compile_time_args())
        ta_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())

        r_ct = [24, 24, g_stride, sc_stride, sc_rows, sb_stride, sb_rows, scaler_bits, eps_bits] + phys_x + phys_y + ta_a + ta_sc + ta_sb + ta_g
        w_ct = [24, 8, 3, 96, 24] + phys_x + phys_y + ta_w1 + ta_w2 + ta_o
        w_defs = [("FC12G_M_CHUNKS", "1")]
        c_defs = [("FC12G_MUL_FPU", "1")]
        if _silu_poly:
            c_defs.append(("FC12G_SILU_POLY", "1"))
        if _sig_poly:
            c_defs.append(("ADALN_SIG_POLY", "1"))
        if sig_gate:
            c_defs.append(("MM_GRES_SIG", "1"))
            if sig_bf16:
                c_defs.append(("MM_GRES_SIG_BF16", "1"))
                if _sig_poly:
                    c_defs.append(("MM_GRES_SIG_POLY", "1"))

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_ADALN_8X8_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
                                 gate_t.buffer_address(), sc_col_off, sb_col_off, g_page0],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_W2_8X8_W, core_ranges=all_crs, compile_time_args=w_ct, defines=w_defs,
            common_runtime_args=[w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        k_c = ttnn.KernelDescriptor(
            kernel_source=K_FC12G_B2A_ADALN_8X8_C, core_ranges=all_crs,
            compile_time_args=[3, 8], defines=c_defs,
            config=ttnn.ComputeConfigDescriptor(
                math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=False,
            ),
        )
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w, k_c], cbs=cbs, semaphores=sems)
        _FC12G_B2A_ADALN_8X8_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [
            a.buffer_address(), sc_sb.buffer_address(), sb_t.buffer_address(),
            gate_t.buffer_address(), sc_col_off, sb_col_off, g_page0,
        ]
        prog.kernels[1].common_runtime_args = [w2_8.buffer_address(), w_ba.buffer_address(), out.buffer_address()]

    STATS_FUSED[0] += 1
    return ttnn.generic_op([a, sc_sb, sb_t, w2_8, w_ba, gate_t, out], prog)


def apb_qkvg_384(
    x: ttnn.Tensor,
    wq: ttnn.Tensor,
    bq: ttnn.Tensor,
    wg: ttnn.Tensor,
    ckc,
    *,
    ovlp_out: bool = True,
    memory_config=None,
):
    """Zero-RTA fused Pairformer APB `qkv + gate_proj` on pure 11x8=88 Blackhole cores.

    Serves `[1, 512, 384] @ [384, 1536] + bq` and `[1, 512, 384] @ [384, 512]` in one dispatch,
    emitting `(qkv, gate)` in L1 interleaved (or `memory_config`). Continuous fp32 DST accumulation.
    Works on any 11x8+ Blackhole grid (11x10, 12x10, 13x10). Declines cleanly with `None` otherwise.
    """
    dev = x.device()
    gs = dev.compute_with_storage_grid_size()
    gx, gy = int(gs.x), int(gs.y)
    x_sh = tuple(int(d) for d in x.shape)
    x_pad = tuple(int(d) for d in x.padded_shape)
    m_tot = 1
    for d in x_pad[:-1]:
        m_tot *= d
    if (
        gx < 11 or gy < 8
        or m_tot != 512
        or x_pad[-1] != 384
        or tuple(int(d) for d in wq.shape) != (384, 1536)
        or tuple(int(d) for d in wg.shape) != (384, 512)
        or int(bq.shape[-1]) != 1536
        or x.dtype != ttnn.bfloat16
        or wq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or wg.dtype != wq.dtype
        or bq.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
        or x.layout != ttnn.TILE_LAYOUT or bq.layout != ttnn.TILE_LAYOUT
        or wq.layout != ttnn.TILE_LAYOUT or wg.layout != ttnn.TILE_LAYOUT
        or any(t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED for t in (x, wq, bq, wg))
    ):
        STATS_APB_QKVG[1] += 1
        return None

    fid, approx, fp32, dst_full = ckc_args(ckc)
    if not fp32:
        STATS_APB_QKVG[1] += 1
        return None

    mc_out = ttnn.L1_MEMORY_CONFIG if memory_config is None else memory_config
    if mc_out.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
        STATS_APB_QKVG[1] += 1
        return None
    oq = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [1536]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)
    og = ttnn.allocate_tensor_on_device(ttnn.Shape(list(x_sh[:-1]) + [512]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mc_out)

    from tt_bio.tenstorrent import device_generation
    gen = device_generation()
    key = (
        gen, id(dev), gx, gy, bool(ovlp_out),
        wq.dtype, bq.dtype,
        x.memory_config().buffer_type, bq.memory_config().buffer_type,
        wq.memory_config().buffer_type, wg.memory_config().buffer_type,
        mc_out.buffer_type,
        fid, approx, fp32, dst_full,
    )
    prog = _APB_QKVG_384_CACHE.get(key)
    if prog is None:
        _evict_stale(_APB_QKVG_384_CACHE, gen)
        w_band, n_stride = 11, 6
        all_crs = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(10, 7))])
        c_groups = [
            (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(7, 7))]), 0, 3, 6),
            (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(8, 0), ttnn.CoreCoord(9, 7))]), 48, 3, 0),
            (ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(10, 0), ttnn.CoreCoord(10, 7))]), 60, 2, 0),
        ]
        phys_x = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(ix, 0)).x) for ix in range(w_band)]
        phys_y = [int(dev.worker_core_from_logical_core(ttnn.CoreCoord(0, iy)).y) for iy in range(8)]

        a_ts = tile_bytes(x.dtype)
        w_ts = tile_bytes(wq.dtype)
        b_ts = tile_bytes(bq.dtype)
        o_ts = tile_bytes(oq.dtype)
        cbs = [
            _cb(0, all_crs, x.dtype, a_ts, 24 * a_ts),
            _cb(1, all_crs, wq.dtype, w_ts, 24 * w_ts),
            _cb(2, all_crs, bq.dtype, b_ts, n_stride * b_ts),
            _cb(3, all_crs, wq.dtype, w_ts, 24 * w_ts),
            _cb(4, all_crs, oq.dtype, o_ts, 12 * o_ts),
            _cb(5, all_crs, ttnn.bfloat16, a_ts, 2 * a_ts),
        ]
        sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=all_crs, initial_value=0) for i in range(7)]

        ta_a = list(ttnn.TensorAccessorArgs(x).get_compile_time_args())
        ta_b = list(ttnn.TensorAccessorArgs(bq).get_compile_time_args())
        ta_wq = list(ttnn.TensorAccessorArgs(wq).get_compile_time_args())
        ta_wg = list(ttnn.TensorAccessorArgs(wg).get_compile_time_args())
        ta_oq = list(ttnn.TensorAccessorArgs(oq).get_compile_time_args())
        ta_og = list(ttnn.TensorAccessorArgs(og).get_compile_time_args())

        r_ct = [12, 6, 2, 48, n_stride, w_band, 64] + phys_x + phys_y + ta_a + ta_b
        w_ct = [12, 6, 2, 48, 16, n_stride, w_band, 64, 1 if ovlp_out else 0] + phys_x + phys_y + ta_wq + ta_wg + ta_oq + ta_og

        k_r = ttnn.KernelDescriptor(
            kernel_source=K_APB_QKVG_384_R, core_ranges=all_crs, compile_time_args=r_ct,
            common_runtime_args=[x.buffer_address(), bq.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_1, noc=ttnn.NOC.NOC_1),
        )
        k_w = ttnn.KernelDescriptor(
            kernel_source=K_APB_QKVG_384_W, core_ranges=all_crs, compile_time_args=w_ct,
            common_runtime_args=[wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()],
            config=ttnn.DataMovementConfigDescriptor(processor=ttnn.DataMovementProcessor.RISCV_0, noc=ttnn.NOC.NOC_0),
        )
        c_cfg = ttnn.ComputeConfigDescriptor(
            math_fidelity=fid, fp32_dest_acc_en=fp32, math_approx_mode=approx, dst_full_sync_en=dst_full,
        )
        k_cs = [
            ttnn.KernelDescriptor(
                kernel_source=K_APB_QKVG_384_C, core_ranges=crs,
                compile_time_args=[12, 6, 48, ns0, nsub, nq],
                config=c_cfg,
            )
            for crs, ns0, nsub, nq in c_groups
        ]
        prog = ttnn.ProgramDescriptor(kernels=[k_r, k_w] + k_cs, cbs=cbs, semaphores=sems)
        _APB_QKVG_384_CACHE[key] = prog
    else:
        prog.kernels[0].common_runtime_args = [x.buffer_address(), bq.buffer_address()]
        prog.kernels[1].common_runtime_args = [wq.buffer_address(), wg.buffer_address(), oq.buffer_address(), og.buffer_address()]

    STATS_APB_QKVG[0] += 1
    ttnn.generic_op([x, wq, bq, wg, oq, og], prog)
    return oq, og
