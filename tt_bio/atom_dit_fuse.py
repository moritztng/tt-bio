"""Fused Atom DiT layer kernels (`kernels/atom_dit_fuse`): 19 programs/layer -> 3 programs/layer.

1. `adaln_qkvg`: Attention AdaLN + zero-framed Q|K|V projection + G projection (5 -> 1 program).
   Writer (NOC 1) loads and multicasts weights in parallel (2 senders) while Reader (NOC 0) +
   Compute execute row 0 AdaLN, hiding weight DRAM/mcast latency.
2. `sdpa_generic.sdpa(..., atom_frame=...)`: QKV-fused windowed SDPA with compact output (3 -> 1 program).
3. `post_sdpa_trans`: o*sigmoid(g) -> o_proj -> gated residual -> Transition AdaLN ->
   in-DST fused SwiGLU3 (w123 + swiglu3) -> b_to_a -> gated residual (11 -> 1 program).
   Writer (NOC 1) loads and multicasts w123+wb2a in parallel (4 senders) while Reader (NOC 0) +
   Compute execute o*sigmoid(g) -> o_proj -> residual -> Transition AdaLN.
"""
from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "atom_dit_fuse"
TILE = 32
W8 = False       # opt-in: pack atom_dit_fuse matmul weights as bfloat8_b
LIN_LOFI = False # opt-in: run atom_dit_fuse matmuls at LoFi (fp32_dest_acc_en=True)
BF16_TB = 2048
BFP8_TB = 1088
FP32_TB = 4096
_CACHE_QKV: dict = {}
_CACHE_POST: dict = {}
STATS = [0, 0]


def _packed_bf16_scaler(dim: int) -> int:
    b = torch.tensor([1.0 / dim], dtype=torch.bfloat16).view(torch.uint16).item()
    return (int(b) << 16) | int(b)


def _fp32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _mcast_rect(device, gx: int, gy: int):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    return [lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y]


def _split(total: int, ncores: int) -> list[tuple[int, int]]:
    base, rem = divmod(total, ncores)
    out, pos = [], 0
    for c in range(ncores):
        n = base + (1 if c < rem else 0)
        out.append((pos, n))
        pos += n
    return out


def _mem_tag(t) -> int:
    return 1 if t.memory_config().buffer_type == ttnn.BufferType.L1 else 0


def _build_qkvg(a, sc, sh, w_qkvg, qb_rep, qkv_out, g_out, B: int, K: int, D: int, lead_t: int, cond_rows: int, fidelity, sc_k=None, sh_k=None, seq_dual: bool = False):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    ncores = gx * gy
    kt = D // TILE
    use_mcast = ncores >= 2
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    w_dt = w_qkvg.dtype
    w_tb = BFP8_TB if w_dt == ttnn.bfloat8_b else BF16_TB
    w_defs = [("W_TB", str(w_tb))] if w_tb != BF16_TB else []

    def cb(idx, tiles, fp32=False, dtype=None):
        dt = ttnn.float32 if fp32 else (dtype or ttnn.bfloat16)
        ps = FP32_TB if dt == ttnn.float32 else (BFP8_TB if dt == ttnn.bfloat8_b else BF16_TB)
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)
        return ttnn.CBDescriptor(total_size=tiles * ps, core_ranges=core_grid, format_descriptors=[fmt])

    cbs = [
        cb(0, kt * 4 * kt, dtype=w_dt),
        cb(1, kt),
        cb(2, 2 * kt),
        cb(3, kt if sc_k is not None else 2 * kt),
        cb(4, kt if sc_k is not None else 2 * kt),
    ] + ([cb(5, kt), cb(6, kt), cb(27, kt), cb(28, kt, fp32=True)] if sc_k is not None else []) + [
        cb(10, 1),
        cb(11, 1, fp32=True),
        cb(12, 1, fp32=True),
        cb(13, 1, fp32=True),
        cb(14, 1, fp32=True),
        cb(15, kt, fp32=True),
        cb(24, kt, fp32=True),
        cb(25, kt),
        cb(26, 1),
        cb(16, 2 * 3 * kt),
        cb(17, 2 * kt),
    ]

    rows_split = _split(B * K, ncores)
    z_split = _split(B * 2 * lead_t, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(ncores):
        cx, cy = c % gx, c // gx
        r0, nr = rows_split[c]
        z0, zn = z_split[c]
        sender_id = c if (use_mcast and c < 2) else 255
        rd[cx][cy] = [r0, nr]
        cp[cx][cy] = [nr]
        wr[cx][cy] = [r0, nr, z0, zn, sender_id]

    mc_args = _mcast_rect(dev, gx, gy) if use_mcast else []
    sems = ([ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in (0, 1, 2)]
            if use_mcast else [])
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    scaler = _packed_bf16_scaler(D)
    eps = _fp32_bits(1e-5)

    dual = sc_k is not None and sh_k is not None
    q_defs = [("DUAL_ADALN", "1")] if dual else []
    c_defs = q_defs + ([("SEQ_DUAL_ADALN", "1")] if (dual and seq_dual) else [])
    q_acc = acc(a) + acc(sc) + acc(sh) + (acc(sc_k) + acc(sh_k) if dual else [])
    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "adaln_qkvg_reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, scaler, eps, cond_rows] + q_acc,
        runtime_args=rd, common_runtime_args=[0] * (5 if dual else 3),
        defines=q_defs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "adaln_qkvg_compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt],
        runtime_args=cp, defines=c_defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "adaln_qkvg_writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, K, lead_t, int(use_mcast)]
        + acc(qkv_out) + acc(g_out) + acc(w_qkvg) + acc(qb_rep),
        runtime_args=wr, common_runtime_args=[0, 0, 0, 0] + mc_args,
        defines=w_defs,
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc": mc_args}


def adaln_qkvg(a, sc, sh, w_qkvg, qb_rep, B: int, K: int, D: int, lead: int,
               out_mc, compute_kernel_config=None, sc_k=None, sh_k=None, seq_dual: bool = False):
    """Run fused Attention AdaLN + framed Q|K|V + G projection. Returns `(qkv_frame, g_out)`.
    When `sc_k`/`sh_k` are provided, applies separate Q/G and K/V AdaLN modulations sharing one LN(x) pass
    (or sequential `kv = AdaLN(q_norm)` when `seq_dual=True`)."""
    dual = sc_k is not None and sh_k is not None
    dev = a.device()
    lead_t = lead // TILE
    F = 2 * lead + K * TILE
    qkv_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, F, 3 * D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    g_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, 1, K * TILE, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    cond_rows = K if int(sc.shape[0]) == 1 and B > 1 else 0
    fid = (getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
           if compute_kernel_config is not None else ttnn.MathFidelity.HiFi4)
    from .tenstorrent import device_generation
    g = dev.compute_with_storage_grid_size()
    m_tags = (_mem_tag(a), _mem_tag(sc), _mem_tag(sh), _mem_tag(sc_k) if dual else -1, _mem_tag(sh_k) if dual else -1,
              _mem_tag(qkv_out), _mem_tag(g_out))
    key = (device_generation(), B, K, D, lead_t, cond_rows, dual, bool(dual and seq_dual), str(fid), str(w_qkvg.dtype), m_tags, g.x, g.y)
    e = _CACHE_QKV.get(key)
    if e is None:
        e = _CACHE_QKV[key] = _build_qkvg(a, sc, sh, w_qkvg, qb_rep, qkv_out, g_out, B, K, D, lead_t, cond_rows, fid,
                                          sc_k=sc_k, sh_k=sh_k, seq_dual=bool(dual and seq_dual))
    reader, _, writer = e["kernels"]
    reader.common_runtime_args = ([a.buffer_address(), sc.buffer_address(), sh.buffer_address(),
                                   sc_k.buffer_address(), sh_k.buffer_address()] if dual
                                  else [a.buffer_address(), sc.buffer_address(), sh.buffer_address()])
    writer.common_runtime_args = [
        qkv_out.buffer_address(), g_out.buffer_address(),
        w_qkvg.buffer_address(), qb_rep.buffer_address(),
    ] + e["mc"]
    pd = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["sems"], cbs=e["cbs"])
    ins = [a, sc, sh] + ([sc_k, sh_k] if dual else []) + [w_qkvg, qb_rep, qkv_out, g_out]
    ttnn.generic_op(ins, pd)
    return qkv_out, g_out


def _build_post(o, g_in, a, aso, tsc, tsh, tso, wo, w123, wb2a, a_out, B: int, K: int, D: int, cond_rows: int, fidelity, two_prod: bool = False):
    dev = a.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    ncores = gx * gy
    kt = D // TILE
    use_mcast_wo = ncores >= 2
    use_mcast_w = ncores >= 5
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    w_dt = wo.dtype
    assert w123.dtype == w_dt and wb2a.dtype == w_dt, (wo.dtype, w123.dtype, wb2a.dtype)
    w_tb = BFP8_TB if w_dt == ttnn.bfloat8_b else BF16_TB
    w_defs = [("W_TB", str(w_tb))] if w_tb != BF16_TB else []

    def cb(idx, tiles, fp32=False, dtype=None):
        dt = ttnn.float32 if fp32 else (dtype or ttnn.bfloat16)
        ps = FP32_TB if dt == ttnn.float32 else (BFP8_TB if dt == ttnn.bfloat8_b else BF16_TB)
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=ps)
        return ttnn.CBDescriptor(total_size=tiles * ps, core_ranges=core_grid, format_descriptors=[fmt])

    cbs = [
        cb(0, kt * kt, dtype=w_dt),
        cb(1, kt * (4 if two_prod else 6) * kt, dtype=w_dt),
        cb(2, 2 * kt * kt, dtype=w_dt),
        cb(3, 2 * kt),
        cb(4, 2 * kt),
        cb(5, 2 * kt),
        cb(6, 2 * kt),
        cb(7, 2 * kt),
        cb(8, 2 * kt),
        cb(9, 2 * kt),
        cb(10, 1),
        cb(11, 1, fp32=True),
        cb(12, 1, fp32=True),
        cb(13, 1, fp32=True),
        cb(14, 1, fp32=True),
        cb(15, kt, fp32=True),
        cb(24, kt, fp32=True),
        cb(25, kt),
        cb(26, kt),
        cb(27, kt),
        cb(30, 2 * kt),
        cb(16, 2 * kt),
    ]

    rows_split = _split(B * K, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(ncores):
        cx, cy = c % gx, c // gx
        r0, nr = rows_split[c]
        # Writer senders for w123+wb2a: cores 1..4 (1..3 for two_prod), so core 0 handles wo on NOC 0
        n_send = 3 if two_prod else 4
        w_sid = (c - 1) if (use_mcast_w and 1 <= c <= n_send) else 255
        rd[cx][cy] = [r0, nr, int(c == 0)]
        cp[cx][cy] = [nr]
        wr[cx][cy] = [r0, nr, w_sid]

    mc_wo = _mcast_rect(dev, gx, gy) if use_mcast_wo else []
    if use_mcast_w:
        phys = lambda cx, cy: dev.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
        lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
        s0 = phys(1 % gx, 1 // gx)
        mc_w = [lo.x, lo.y, hi.x, hi.y, ncores, (s0.x << 16) | s0.y]
    else:
        mc_w = []
    sem_ids = list(range(6 if two_prod else 7)) if use_mcast_w else ([0, 1] if use_mcast_wo else [])
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=core_grid, initial_value=0) for i in sem_ids]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    scaler = _packed_bf16_scaler(D)
    eps = _fp32_bits(1e-5)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "post_trans_reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, scaler, eps, int(use_mcast_wo), cond_rows]
        + acc(o) + acc(g_in) + acc(a) + acc(aso) + acc(tsc) + acc(tsh) + acc(tso) + acc(wo),
        runtime_args=rd, common_runtime_args=[0] * 8 + mc_wo,
        defines=w_defs,
        config=ttnn.ReaderConfigDescriptor(),
    )
    p_defs = [("TWO_PROD", "1")] if two_prod else []
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "post_trans_compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt],
        runtime_args=cp, defines=p_defs,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "post_trans_writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[kt, int(use_mcast_w)] + acc(a_out) + acc(w123) + acc(wb2a),
        runtime_args=wr, common_runtime_args=[0, 0, 0] + mc_w, defines=p_defs + w_defs,
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc_wo": mc_wo, "mc_w": mc_w}


def post_sdpa_trans(o, g_in, a, aso, tsc, tsh, tso, wo, w123, wb2a, B: int, K: int, D: int,
                    out_mc, compute_kernel_config=None, two_prod: bool = False):
    """Run fused post-SDPA gate + o_proj + residual + Transition AdaLN + SwiGLU (3-branch, or 2-branch when
    `two_prod=True` with `[linear_b, linear_a]`) + b_to_a + residual."""
    dev = a.device()
    a_out = ttnn.allocate_tensor_on_device(ttnn.Shape([B, K, TILE, D]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, out_mc)
    cond_rows = K if int(aso.shape[0]) == 1 and B > 1 else 0
    fid = (getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
           if compute_kernel_config is not None else ttnn.MathFidelity.HiFi4)
    from .tenstorrent import device_generation
    g = dev.compute_with_storage_grid_size()
    key = (device_generation(), B, K, D, cond_rows, bool(two_prod), str(fid), str(wo.dtype), _mem_tag(o), _mem_tag(g_in), _mem_tag(a), _mem_tag(a_out), g.x, g.y)
    e = _CACHE_POST.get(key)
    if e is None:
        e = _CACHE_POST[key] = _build_post(o, g_in, a, aso, tsc, tsh, tso, wo, w123, wb2a, a_out, B, K, D, cond_rows, fid, two_prod=bool(two_prod))
    reader, _, writer = e["kernels"]
    reader.common_runtime_args = [
        o.buffer_address(), g_in.buffer_address(), a.buffer_address(), aso.buffer_address(),
        tsc.buffer_address(), tsh.buffer_address(), tso.buffer_address(), wo.buffer_address(),
    ] + e["mc_wo"]
    writer.common_runtime_args = [
        a_out.buffer_address(), w123.buffer_address(), wb2a.buffer_address(),
    ] + e["mc_w"]
    pd = ttnn.ProgramDescriptor(kernels=e["kernels"], semaphores=e["sems"], cbs=e["cbs"])
    ttnn.generic_op([o, g_in, a, aso, tsc, tsh, tso, wo, w123, wb2a, a_out], pd)
    return a_out
