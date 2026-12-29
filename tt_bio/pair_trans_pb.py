"""Fused Blackhole Pairformer Transition(z) + optional AttentionPairBias._pair_bias kernel."""

from __future__ import annotations
from tt_bio.envflags import env_flag

import math
import struct
from pathlib import Path

import torch
import ttnn

from . import mm_generic as MG
from . import ops

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pair_trans_pb"
TILE = 32

# Tunables (bench-swept on Blackhole .33)
CMP_BATCH = 4
J_CHUNK = 16
RB = 4
WB = 4
R_PACE = 1
W_MCAST = True
STAGGER = True
HM_SPLIT = None
HM_U_STRIDE = 17
B_MODE = 0          # 0=interleaved 1x4, 1=in-DST gate (no cb_fc2), 2=interleaved 2x2
FC3_SEP = 1         # 0=seed_res in DST (no cb_fc3), 1=batched fc3 + add_tiles
MM2X2_FC3 = 0
LN1P = 2            # 0=2-pass LN, 1=1-pass + in-DST affine, 2=1-pass + batched affine,
                    # 3=2 with the variance taken from the centered values (no E[z^2]-E[z]^2)
                    # 4=3 with E[z] from the row reduce instead of the ones-matmul (exact mean)
SQ_BF16 = 1         # 0=fp32 cb_tmp, 1=bf16 cb_tmp
ALL_BF16 = 1        # 1=all intermediate CBs bf16 (zero reconfig_data_format when z/w12/w3 are bf16)
W8 = False          # True -> pack C=128 pair_trans_pb weights as bfloat8_b in tenstorrent.py
HM_B8 = False       # True -> allow W8/ACT8 with pb != None when pb_fold == 1 (INTER_BF16=1, ALL_BF16=0)
HM_Z8 = False       # True -> allow bfloat8_b residual z with pb != None when pb_fold == 1
OUT_Z8 = False      # True -> with HM_Z8 + pb != None + resid, bf16 z writes bf8 z_out (skips trailing typecast)
ACT8 = 0            # bitmask: bit0=cb_x in bfp8, bit1=cb_hid in bfp8 (true bfp8 x bfp8 LoFi on BH)
INTER_BF16 = 0      # 1 -> bf16 LN/fc3 intermediates even under bfp8 z/w (saves L1 + unlocks fc3_sep=1)
BFP8_PRECISE = None # None -> True when z_out is bfp8
W1_HALF = 1         # 1=w1 pre-scaled by 0.5 (4-instr/row pipelined SFPLUTFP32 SiLU)
FAST_RSQRT = 1      # 1=10-bit approx + 1 Newton step (~20-bit fp32), 0=23-bit SQRT body,
                    # 2=stock cb_eps add + rsqrt_tile (LN1P 3/4 only; diagnostic reference)
GATE_FID = "HiFi2"
FC1_FID = None      # None -> inherit kernel fidelity
FC2_FID = None
FC3_FID = None
PB_FID = "HiFi3"
MEAN_FID = "HiFi2"
PB_FOLD = 1
LN_FIDELITY = "HiFi2"
LN_RFID = "HiFi2"
LN_QFID = None
LN_CFID = None
LN_GFID = None
ABL = 0
STAGE_MASK = 63

_CACHE: dict = {}
STATS = [0, 0, 0]     # (trans_only served, trans_pb served, declined)
TRACE_CFG = 0         # 1 -> record every launch's derived configuration in LAST (diagnostic only)
LAST: dict = {}

# Verified Blackhole S=512 C_Z=256 C_H=1024 bfp8 config (1350 MHz: 1.2588 ms, pcc=0.999101, mae=0.03373).
# Always keep rb >= cmp_batch (rb < cmp_batch produces NaN/Inf in reader/compute staging).
C256_B8_CFG = dict(
    cmp_batch=4, j_chunk=16, rb=4, wb=4, r_pace=1,
    b_mode=1, fc3_sep=1, mm2x2_fc3=0, ln1p=2, sq_bf16=1, all_bf16=0, inter_bf16=1,
    act8=3, bfp8_precise=True,
    gate_fid="LoFi", fc1_fid="LoFi", fc2_fid="LoFi", fc3_fid="LoFi", mean_fid="HiFi2",
    ln_fid="HiFi2", ln_rfid="HiFi2", ln_qfid="HiFi2", ln_cfid="HiFi2", ln_gfid="HiFi2",
)


# Verified Wormhole S=512/1280 C_Z=256 C_H=1024 bfp8-weights HiFi2 config (ln1p=4 exact row-reduce mean +
# centered variance, act8=0 bf16 activations, b_mode=0, j_chunk=16, fc3_sep=0, r_pace=4, bfp8_precise=False).
# Promoted after w70i/w70m/w70k/w70n: 4/4 fast-bar PASS (11x5=55 pairs each, 0 non-finite); 1000 MHz WH ABBA
# ef2f-512 7.851->7.739 s (-1.43%), ef2f-1280 47.856->46.950 s (-1.89%), esmf-512 13.028->12.923 s (-0.81%).
# Verified Wormhole normal-mode C_Z=256 C_H=1024 bfp8-weights config (w96g/w96d/w96f ib2h2, r_pace=1):
# inter_bf16=2 keeps fp32 LN/mean/var/rstd/pb stats and sq/tmp while placing inter_dt in bf16;
# bfp8_precise=True, HiFi4 LN/mean, HiFi2 fc1/fc2/fc3/gate, b_mode=0, j_chunk=16, mb=2.
# Graded PASS on full esmfold2 normal mode (esmfold2-fast remains excluded pending w96h follow-up grade):
#   w96g-esmf512 vs sig6 (44f):   PASS (dockq -0.0187, lddt -0.0022, plddt +0.0016, iptm -0.0111, pose 1.108 vs 3.445 A)
#   w96g-esmf512 vs exact (44f):  PASS (dockq -0.0159, lddt -0.0010, plddt +0.0035, iptm +0.0023, pose 1.277 vs 2.403 A)
#   w96g-esmffull vs sig6 (44f):  PASS (dockq -0.0049, lddt -0.0014, plddt -0.0017, iptm -0.0046, pose 0.584 vs 1.497 A,
#                                       docking 33->33/44, med 48.337->46.371 s -4.07%)
#   w96g-esmffull vs exact (44f): PASS (dockq -0.0184, lddt -0.0023, plddt -0.0024, iptm -0.0262, pose 0.500 vs 1.351 A)
# Clean ABBA (1000 MHz WH): esmf512 15.001->14.353 s (-4.32%, w96d),
#   esmf768 33.362->32.387 s (-2.92%, w96f), esmf1024 60.255->58.462 s (-2.98%, w96f).
C256_WH_NORM_CFG = dict(
    cmp_batch=2, j_chunk=16, rb=2, wb=2, r_pace=1, w_mcast=True,
    b_mode=0, fc3_sep=0, mm2x2_fc3=0, ln1p=4, sq_bf16=1, all_bf16=0, inter_bf16=2,
    act8=0, bfp8_precise=True,
    gate_fid="HiFi2", fc1_fid="HiFi2", fc2_fid="HiFi2", fc3_fid="HiFi2", mean_fid="HiFi4",
    ln_fid="HiFi4", ln_rfid="HiFi4", ln_qfid="HiFi4", ln_cfid="HiFi4", ln_gfid="HiFi4",
)


C256_WH_CFG = dict(
    cmp_batch=2, j_chunk=16, rb=2, wb=2, r_pace=4, w_mcast=True,
    b_mode=0, fc3_sep=0, mm2x2_fc3=0, ln1p=4, sq_bf16=1, all_bf16=0, inter_bf16=1,
    act8=0, bfp8_precise=None,  # None: precise only when z out is bfp8 (WH --fast z8 trunk); bf16 z unchanged
    gate_fid="HiFi2", fc1_fid="HiFi2", fc2_fid="HiFi2", fc3_fid="HiFi2", mean_fid="HiFi2",
    ln_fid="HiFi2", ln_rfid="HiFi2", ln_qfid="HiFi2", ln_cfid="HiFi2", ln_gfid="HiFi2",
)


def weights(w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor, device, dtype=ttnn.bfloat16, half_w1: bool = True):
    """Pack (w1, w2, w3) into resident DRAM TILE tensors (w12, w3), optionally pre-scaling w1 by 0.5."""
    w1_s = (w1.float() * 0.5) if half_w1 else w1.float()
    w12_pt = torch.cat([w1_s, w2.float()], dim=-1).contiguous()
    w3_pt = w3.float().contiguous()
    up = lambda t: ttnn.from_torch(
        t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return up(w12_pt), up(w3_pt)


def fold_pb_weights(gamma_pb: torch.Tensor, beta_pb: torch.Tensor, w_pb: torch.Tensor, device):
    """Pre-fold APB._pair_bias LayerNorm into (W_pb_c [C, H], b_pb [1, 1, 1, 32]) bf16 TILE DRAM.

    Exact math: LN(z') @ W_pb = ((z' @ W_pb_c) * rstd) + b_pb,
    where W_g = diag(gamma_pb) @ W_pb, W_pb_c = W_g - mean(W_g, dim=0), b_pb = beta_pb @ W_pb.
    """
    g64 = gamma_pb.double().reshape(-1)
    b64 = beta_pb.double().reshape(-1)
    w64 = w_pb.double()  # [C, H]
    wg = g64[:, None] * w64
    wc = wg - wg.mean(dim=0, keepdim=True)
    bw = b64 @ w64  # [H]
    bw32 = torch.zeros(1, 1, 1, TILE, dtype=torch.bfloat16)
    bw32[0, 0, 0, : bw.shape[0]] = bw.to(torch.bfloat16)
    up = lambda t: ttnn.from_torch(
        t.contiguous(), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return up(wc.to(torch.bfloat16)), up(bw32)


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


def _fid_name(fid) -> str:
    if isinstance(fid, str):
        return fid
    s = str(fid)
    return s.split(".")[-1]


def _cb_bytes(kt: int, nh: int, ct: int, wdtype, mb: int, j_chunk: int, hm: int, rb: int, wb: int,
              b_mode: int, fc3_sep: int, ln1p: int, sq_bf16: int, all_bf16: int, pb_fold: int, do_resid: bool,
              zdtype=ttnn.bfloat16, act8: int = 0, inter_bf16: int = 0) -> int:
    tb_bf = MG.tile_bytes(ttnn.bfloat16)
    tb_fp = MG.tile_bytes(ttnn.float32)
    tb_z = MG.tile_bytes(zdtype)
    tb_x = MG.tile_bytes(ttnn.bfloat8_b if (act8 & 1) else ttnn.bfloat16)
    tb_h = MG.tile_bytes(ttnn.bfloat8_b if (act8 & 2) else ttnn.bfloat16)
    w_bytes = (kt * 2 * nh + nh * ct) * MG.tile_bytes(wdtype)
    z_bytes = (max(2 * wb, mb + wb) * ct + max(2 * rb, mb + rb) * kt) * tb_z
    act_bytes = mb * nh * tb_h + mb * kt * tb_x
    gate_tiles = 8 if b_mode == 1 else (mb * j_chunk)
    fc2_tiles = 0 if b_mode == 1 else (mb * j_chunk)
    need_eps = (ln1p == 0) or (int(FAST_RSQRT) == 2) or (hm > 0 and not pb_fold)
    need_xc = (ln1p != 1) or (hm > 0 and not pb_fold)
    bf = gate_tiles + fc2_tiles + 2 * kt + 1
    fp = 1 if need_eps else 0
    if all_bf16 or inter_bf16 == 1:
        bf += 3 * mb + (mb * kt if need_xc else 0) + mb * kt + (mb * ct if (do_resid and fc3_sep) else 0)
    elif inter_bf16 == 2:
        fp += 3 * mb + (0 if sq_bf16 else mb * kt)
        bf += (mb * kt if need_xc else 0) + (mb * kt if sq_bf16 else 0) + (mb * ct if (do_resid and fc3_sep) else 0)
    else:
        fp += 3 * mb + (mb * kt if need_xc else 0) + (0 if sq_bf16 else mb * kt) + (mb * ct if (do_resid and fc3_sep) else 0)
        if sq_bf16:
            bf += mb * kt
    if hm:
        bf += (
            hm
            + mb * ct
            + kt + (1 if pb_fold else 2 * kt)
            + max(2 * wb, mb + wb)
            + (mb if pb_fold else 0)
        )
        if pb_fold and not (all_bf16 or inter_bf16 == 1):
            fp += mb
        else:
            bf += mb
    return w_bytes + z_bytes + act_bytes + bf * tb_bf + fp * tb_fp


def _hm_step(pb_out, hm: int, m: int) -> int:
    if not hm:
        return 1
    req = HM_SPLIT
    if req is None:
        req = 2 if pb_out.memory_config().buffer_type == ttnn.BufferType.L1 else 4
    return req if (req > 0 and m % req == 0) else 16


def _build(z, w12, w3, gz, bz, z_out, pb_args, grid, fidelity, eps, kt, nh, ct, mt, hm,
           mb, j_chunk, rb, wb, r_pace, mcast, u_stride, b_mode, fc3_sep, mm2x2_fc3,
           ln1p, sq_bf16, all_bf16, z_b8, w1_half, fast_rsqrt, gate_fid, fc1_fid, fc2_fid, fc3_fid,
           pb_fid, mean_fid, pb_fold, do_resid, act8, bfp8_precise,
           inter_bf16=0, ln_fid=None, ln_rfid=None, ln_qfid=None, ln_cfid=None, ln_gfid=None):
    ln_fid = ln_fid or LN_FIDELITY
    ln_rfid = ln_rfid or LN_RFID
    ln_qfid = ln_qfid or LN_QFID or ln_fid
    ln_cfid = ln_cfid or LN_CFID or ln_fid
    ln_gfid = ln_gfid or LN_GFID or ln_fid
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

    rdefs = [
        ("R_PACE", str(r_pace)),
        ("W_MCAST", "1" if mcast else "0"),
        ("HM", "1" if hm else "0"),
        ("PB_FOLD", str(pb_fold)),
        ("LN1P", str(ln1p)),
        ("FAST_RSQRT", str(fast_rsqrt)),
    ]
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
        ("B_MODE", str(b_mode)),
        ("FC3_SEP", str(fc3_sep)),
        ("MM2X2_FC3", str(mm2x2_fc3)),
        ("LN1P", str(ln1p)),
        ("SQ_BF16", str(sq_bf16)),
        ("ALL_BF16", str(all_bf16)),
        ("Z_B8", str(z_b8)),
        ("W_B8", str(int(w12.dtype == ttnn.bfloat8_b))),
        ("ACT8", str(act8)),
        ("W1_HALF", str(w1_half)),
        ("FAST_RSQRT", str(fast_rsqrt)),
        ("GATE_FID", f"MathFidelity::{gate_fid}"),
        ("FC1_FID", f"MathFidelity::{fc1_fid}"),
        ("FC2_FID", f"MathFidelity::{fc2_fid}"),
        ("FC3_FID", f"MathFidelity::{fc3_fid}"),
        ("PB_FID", f"MathFidelity::{pb_fid}"),
        ("MEAN_FID", f"MathFidelity::{mean_fid}"),
        ("PB_FOLD", str(pb_fold)),
        ("DO_RESID", "1" if do_resid else "0"),
        ("HM", "1" if hm else "0"),
        ("STAGE_MASK", str(STAGE_MASK)),
        ("LN_FIDELITY", f"MathFidelity::{ln_fid}"),
        ("LN_RFID", f"MathFidelity::{ln_rfid}"),
        ("LN_QFID", f"MathFidelity::{ln_qfid}"),
        ("LN_CFID", f"MathFidelity::{ln_cfid}"),
        ("LN_GFID", f"MathFidelity::{ln_gfid}"),
    ]
    if ABL:
        cdefs += [("ABL", str(ABL))]
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"),
        source_type=src,
        core_ranges=core_grid,
        compile_time_args=[kt, nh, ct, eps_bits],
        defines=cdefs,
        runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(
            math_fidelity=fidelity,
            math_approx_mode=False,
            fp32_dest_acc_en=True,
            dst_full_sync_en=False,
            bfp8_pack_precise=bool(bfp8_precise),
        ),
    )

    need_eps = (ln1p == 0) or (int(FAST_RSQRT) == 2) or (hm > 0 and not pb_fold)
    need_xc = (ln1p != 1) or (hm > 0 and not pb_fold)
    gate_tiles = 8 if b_mode == 1 else (mb * j_chunk)
    stat_dt = ttnn.bfloat16 if (all_bf16 or inter_bf16 == 1) else ttnn.float32
    inter_dt = ttnn.bfloat16 if (all_bf16 or inter_bf16) else ttnn.float32
    tmp_dt = ttnn.bfloat16 if (all_bf16 or inter_bf16 == 1 or sq_bf16) else ttnn.float32

    x_dt = ttnn.bfloat8_b if (act8 & 1) else ttnn.bfloat16
    hid_dt = ttnn.bfloat8_b if (act8 & 2) else ttnn.bfloat16
    cbs = [
        _cb(0, core_grid, kt * 2 * nh, w12.dtype),
        _cb(1, core_grid, nh * ct, w3.dtype),
        _cb(2, core_grid, max(2 * wb, mb + wb) * ct, z_out.dtype),
        _cb(3, core_grid, gate_tiles),
        _cb(5, core_grid, mb * nh, hid_dt),
        _cb(6, core_grid, mb * kt, x_dt),
        _cb(7, core_grid, max(2 * rb, mb + rb) * kt, z.dtype),
        _cb(8, core_grid, kt),
        _cb(9, core_grid, kt),
        _cb(10, core_grid, 1),
        _cb(12, core_grid, mb, stat_dt),
        _cb(13, core_grid, mb, stat_dt),
        _cb(14, core_grid, mb, stat_dt),
        _cb(17, core_grid, mb * kt, tmp_dt),
    ]
    if b_mode != 1:
        cbs.append(_cb(4, core_grid, mb * j_chunk))
    if need_eps:
        cbs.append(_cb(11, core_grid, 1, ttnn.float32))
    if need_xc:
        cbs.append(_cb(16, core_grid, mb * kt, inter_dt))
    if do_resid and fc3_sep:
        cbs.append(_cb(18, core_grid, mb * ct, inter_dt))
    if hm:
        cbs += [
            _cb(15, core_grid, hm),
            _cb(19, core_grid, mb * ct),
            _cb(20, core_grid, kt),
            _cb(22, core_grid, 1 if pb_fold else kt),
            _cb(23, core_grid, mb, stat_dt if pb_fold else ttnn.bfloat16),
            _cb(24, core_grid, max(2 * wb, mb + wb)),
        ]
        if pb_fold:
            cbs.append(_cb(25, core_grid, mb, ttnn.bfloat16))
        else:
            cbs.append(_cb(21, core_grid, kt))
    return {"kernels": [reader, writer, compute], "cbs": cbs, "sems": mc_sems, "mc": mc}


def pair_trans_pb(
    z, w12, w3, gz, bz, grid,
    fidelity=ttnn.MathFidelity.HiFi2,
    eps: float = 1e-5,
    resid: bool = True,
    pb=None,
    pb_l1: bool = True,
    lofi: bool = False,
    *,
    cmp_batch=None,
    j_chunk=None,
    rb=None,
    wb=None,
    r_pace=None,
    w_mcast=None,
    b_mode=None,
    fc3_sep=None,
    mm2x2_fc3=None,
    ln1p=None,
    sq_bf16=None,
    all_bf16=None,
    inter_bf16=None,
    act8=None,
    bfp8_precise=None,
    gate_fid=None,
    fc1_fid=None,
    fc2_fid=None,
    fc3_fid=None,
    mean_fid=None,
    ln_fid=None,
    ln_rfid=None,
    ln_qfid=None,
    ln_cfid=None,
    ln_gfid=None,
):
    """Fused Transition(z) (+ optional APB._pair_bias)."""
    from .tenstorrent import _PAIR_L1_CONSUMER_RESERVE, _l1_bank_share, is_wormhole
    import os as _os
    if ops.taping():
        STATS[2] += 1
        return None
    if is_wormhole() and lofi and (not env_flag("TT_BIO_WH_PTPB_LOFI", False)):
        lofi = False
    if (z.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b) or z.layout != ttnn.TILE_LAYOUT
            or z.memory_config().buffer_type != ttnn.BufferType.DRAM
            or w12.dtype != w3.dtype or w12.dtype not in (ttnn.bfloat16, ttnn.bfloat8_b)
            or gz.dtype != ttnn.bfloat16 or bz.dtype != ttnn.bfloat16):
        STATS[2] += 1
        return None
    kt = int(z.shape[-1]) // TILE
    nh = int(w3.shape[0]) // TILE
    ct = int(w3.shape[-1]) // TILE
    if (kt != ct or kt < 4 or kt % 4 != 0
            or int(z.padded_shape[-1]) != kt * TILE
            or int(w12.shape[0]) // TILE != kt
            or int(w12.shape[1]) // TILE != 2 * nh
            or nh % 4 != 0):
        STATS[2] += 1
        return None

    dev = z.device()
    hm = 0
    mt = 1
    pb_out = None
    pb_args = None
    act8 = int(ACT8 if act8 is None else act8)
    pb_fold = int(PB_FOLD) if pb is not None else 0
    if pb is not None:
        _hm_b8 = bool(HM_B8) and (pb_fold == 1 or len(pb) == 2)
        _hm_z8 = bool(HM_Z8) and (pb_fold == 1 or len(pb) == 2)
        _z_ok = (z.dtype == ttnn.bfloat16) or (_hm_z8 and z.dtype == ttnn.bfloat8_b)
        if (kt != 4 or not _z_ok
                or (not _hm_b8 and (w12.dtype != ttnn.bfloat16 or int(ACT8 if act8 is None else act8) != 0))):
            STATS[2] += 1
            return None
        if len(pb) == 2:
            pb_fold = 1
            wpb, bpb = pb
            gpb = bpb
        else:
            pb_fold = 0
            wpb, gpb, bpb = pb
        shp = [int(d) for d in z.shape]
        if (len(shp) != 4 or shp[0] != 1 or shp[1] != shp[2] or shp[1] % TILE != 0
                or wpb.dtype != ttnn.bfloat16 or gpb.dtype != ttnn.bfloat16 or bpb.dtype != ttnn.bfloat16
                or int(wpb.padded_shape[-1]) != TILE or not (1 <= int(wpb.shape[-1]) <= TILE)):
            STATS[2] += 1
            return None
        hm = int(wpb.shape[-1])
        mt = shp[1] // TILE

    mb = max(1, min(4, int(CMP_BATCH if cmp_batch is None else cmp_batch)))
    j_chunk = min(nh, max(4, int(J_CHUNK if j_chunk is None else j_chunk)))
    if nh % j_chunk != 0:
        j_chunk = 4
    rb = max(mb, int(RB if rb is None else rb))
    wb = max(1, int(WB if wb is None else wb))
    r_pace = int(R_PACE if r_pace is None else r_pace)
    mcast = bool(W_MCAST if w_mcast is None else w_mcast) and grid[0] * grid[1] > 1
    u_stride = _u_stride(2 * mt * mt, int(HM_U_STRIDE)) if hm else 1
    b_mode = int(B_MODE if b_mode is None else b_mode)
    fc3_sep = int(FC3_SEP if fc3_sep is None else fc3_sep)
    mm2x2_fc3 = int(MM2X2_FC3 if mm2x2_fc3 is None else mm2x2_fc3)
    ln1p = int(LN1P if ln1p is None else ln1p)
    sq_bf16 = int(SQ_BF16 if sq_bf16 is None else sq_bf16)
    act8 = int(ACT8 if act8 is None else act8)
    inter_bf16_i = int(INTER_BF16 if inter_bf16 is None else inter_bf16)
    z_b8 = int(z.dtype == ttnn.bfloat8_b)
    req_all_bf16 = ALL_BF16 if all_bf16 is None else all_bf16
    use_out_z8 = bool(OUT_Z8 and HM_Z8 and hm > 0 and (pb_fold == 1 or (pb is not None and len(pb) == 2)) and resid and z.dtype == ttnn.bfloat16)
    z_out_dt = ttnn.bfloat8_b if use_out_z8 else z.dtype
    z_b8 = int(z_out_dt == ttnn.bfloat8_b)
    all_bf16 = int(req_all_bf16) if (
        z.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
        and w12.dtype in (ttnn.bfloat16, ttnn.bfloat8_b)
        and ln1p != 0 and (hm == 0 or pb_fold == 1)
    ) else 0
    req_precise = BFP8_PRECISE if bfp8_precise is None else bfp8_precise
    bfp8_precise = (z_out_dt == ttnn.bfloat8_b) if req_precise is None else bool(req_precise)
    w1_half = int(W1_HALF)
    fast_rsqrt = int(FAST_RSQRT)
    base_fid = _fid_name(fidelity)
    fc_default = "LoFi" if lofi else base_fid
    gate_fid = _fid_name(GATE_FID if gate_fid is None else gate_fid)
    fc1_fid = _fid_name((FC1_FID if fc1_fid is None else fc1_fid) or fc_default)
    fc2_fid = _fid_name((FC2_FID if fc2_fid is None else fc2_fid) or fc_default)
    fc3_fid = _fid_name((FC3_FID if fc3_fid is None else fc3_fid) or fc_default)
    pb_fid = _fid_name(PB_FID)
    mean_fid = _fid_name(MEAN_FID if mean_fid is None else mean_fid)
    ln_fid_n = _fid_name(LN_FIDELITY if ln_fid is None else ln_fid)
    ln_rfid_n = _fid_name(LN_RFID if ln_rfid is None else ln_rfid)
    ln_qfid_n = _fid_name((LN_QFID if ln_qfid is None else ln_qfid) or ln_fid_n)
    ln_cfid_n = _fid_name((LN_CFID if ln_cfid is None else ln_cfid) or ln_fid_n)
    ln_gfid_n = _fid_name((LN_GFID if ln_gfid is None else ln_gfid) or ln_fid_n)

    cb_req = _cb_bytes(
        kt, nh, ct, w12.dtype, mb, j_chunk, hm, rb, wb,
        b_mode, fc3_sep, ln1p, sq_bf16, all_bf16, pb_fold, resid,
        zdtype=z.dtype, act8=act8, inter_bf16=inter_bf16_i,
    )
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

    z_out = z if (resid and not use_out_z8) else ttnn.allocate_tensor_on_device(
        z.shape, z_out_dt, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    key = (
        dev.id(), tuple(int(d) for d in z.padded_shape),
        kt, nh, ct, str(z.dtype), str(z_out_dt), str(w12.dtype), act8, int(bfp8_precise), mt, hm,
        str(pb_out.memory_config().buffer_type) if pb_out is not None else "none",
        tuple(grid), base_fid, float(eps),
        mb, j_chunk, rb, wb, r_pace, mcast, STAGGER, HM_SPLIT, u_stride,
        b_mode, fc3_sep, mm2x2_fc3, ln1p, sq_bf16, all_bf16, w1_half, fast_rsqrt,
        gate_fid, fc1_fid, fc2_fid, fc3_fid, pb_fid, mean_fid, pb_fold, resid,
        inter_bf16_i, z_b8, ln_fid_n, ln_rfid_n, ln_qfid_n, ln_cfid_n, ln_gfid_n, ABL, STAGE_MASK,
    )
    entry = _CACHE.get(key)
    entry_was_built = entry is None
    if entry is None:
        entry = _CACHE[key] = _build(
            z, w12, w3, gz, bz, z_out, pb_args, grid, fidelity, eps,
            kt, nh, ct, mt, hm, mb, j_chunk, rb, wb, r_pace, mcast, u_stride,
            b_mode, fc3_sep, mm2x2_fc3, ln1p, sq_bf16, all_bf16, z_b8, w1_half, fast_rsqrt,
            gate_fid, fc1_fid, fc2_fid, fc3_fid, pb_fid, mean_fid, pb_fold, resid, act8, bfp8_precise,
            inter_bf16=inter_bf16_i,
            ln_fid=ln_fid_n, ln_rfid=ln_rfid_n, ln_qfid=ln_qfid_n, ln_cfid=ln_cfid_n, ln_gfid=ln_gfid_n,
        )
    addrs = (
        z.buffer_address(), w12.buffer_address(), w3.buffer_address(),
        gz.buffer_address(), bz.buffer_address(),
        pb_args[0].buffer_address() if pb_args is not None else 0,
        pb_args[1].buffer_address() if pb_args is not None else 0,
        pb_args[2].buffer_address() if pb_args is not None else 0,
        z_out.buffer_address(),
        pb_out.buffer_address() if pb_out is not None else 0,
    )
    pd = MG.bound_descriptor(entry, addrs)
    pd_was_rebound = pd is None
    if pd is None:
        reader, writer, _ = entry["kernels"]
        reader.common_runtime_args = list(addrs[:8]) + entry["mc"]
        writer.common_runtime_args = [addrs[8], addrs[9]]
        pd = ttnn.ProgramDescriptor(kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"])
        MG.remember_bound(entry, addrs, pd)

    if TRACE_CFG:
        LAST.clear()
        LAST.update(key=repr(key), cb_req=int(cb_req), lcf=int(_lcf(dev)),
                    built=entry_was_built, addrs=[int(a) for a in addrs],
                    rebound=pd_was_rebound, z_is_out=bool(z_out is z),
                    cb_names=[c for c in sorted(entry.get("cb_debug", {}))] if isinstance(entry, dict) else [],
                    grid=[int(g) for g in grid], mt=int(mt), hm=int(hm), kt=int(kt), nh=int(nh), ct=int(ct),
                    mb=int(mb), j_chunk=int(j_chunk), rb=int(rb), wb=int(wb), ln1p=int(ln1p),
                    sq_bf16=int(sq_bf16), all_bf16=int(all_bf16), fast_rsqrt=int(fast_rsqrt),
                    resid=bool(resid), serial=entry.get("serial"))

    tensors = [z, w12, w3, gz, bz]
    if pb_args is not None:
        tensors += [pb_args[0], pb_args[1], pb_args[2], pb_out]
    tensors.append(z_out)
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
