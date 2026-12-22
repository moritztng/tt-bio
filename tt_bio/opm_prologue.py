"""Fused OuterProductMean prologue (`kernels/opm_prologue`).

Computes per MSA chunk::

    a_out[i, c, s_offset + s] = (LN(x[s, i, :]) @ W_a + a_bias)[c] * mask[s, i] * scale
    b_out[j*32 + d, s_offset + s] = (LN(x[s, j, :]) @ W_b + b_bias)[d]

emitting transposed `(I, 32, S_total)` and `(I*32, S_total)` directly into pre-allocated full-depth
DRAM buffers. Eliminates intermediate LayerNorm DRAM writes, `a`/`b` chunk materialization,
`concat`, `permute_120`, `opm_flat_b`, and `multiply_(a, scale)`.
"""
from __future__ import annotations

import struct
from pathlib import Path

import torch
import ttnn

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "opm_prologue"
TILE = 32
TILE_BYTES = 2048
FP32_TILE_BYTES = 4096

W_CB, BIAS_CB, SCALER_CB, EPS_CB = 0, 1, 2, 3
X_CB, MASK_CB = 4, 5
MEAN_CB, VAR_CB, RSTD_CB, XC_CB, TMP_CB, XN_CB = 6, 7, 8, 9, 10, 11
A_PRE_CB, A_RAW_CB, B_RAW_CB, A_STAGE_CB, OUT_CB, B_STAGE_CB = 12, 13, 14, 15, 16, 24

W_MCAST = True
BG_CPU = False
READ_BATCH = 4
_CACHE: dict = {}
STATS = [0, 0]  # [hits, fallbacks]


def _f32_bits(val: float) -> int:
    return struct.unpack("<I", struct.pack("<f", float(val)))[0]


def _bf16_pair(val: float) -> int:
    hi = (_f32_bits(val) + 0x8000) >> 16
    return (hi << 16) | hi


def prepare_weights(
    norm_weight: ttnn.Tensor,
    norm_bias: ttnn.Tensor,
    a_weight: ttnn.Tensor,
    b_weight: ttnn.Tensor,
    a_bias: ttnn.Tensor | None = None,
    b_bias: ttnn.Tensor | None = None,
) -> tuple[ttnn.Tensor, ttnn.Tensor]:
    """Fold LayerNorm gamma/beta into [W_a | W_b] and replicated [bias_a | bias_b] on device."""
    dev = a_weight.device()
    c_m = int(a_weight.shape[0])
    g = ttnn.to_torch(norm_weight).reshape(c_m).float()
    be = ttnn.to_torch(norm_bias).reshape(c_m).float()
    wa = ttnn.to_torch(a_weight).reshape(c_m, TILE).float()
    wb = ttnn.to_torch(b_weight).reshape(c_m, TILE).float()

    w_ab_t = torch.cat([g[:, None] * wa, g[:, None] * wb], dim=1).contiguous()
    ba = be @ wa
    bb = be @ wb
    if a_bias is not None:
        ba = ba + ttnn.to_torch(a_bias).reshape(TILE).float()
    if b_bias is not None:
        bb = bb + ttnn.to_torch(b_bias).reshape(TILE).float()
    bias_ab_t = torch.cat([ba, bb], dim=0).unsqueeze(0).expand(TILE, 2 * TILE).contiguous()

    w_ab = ttnn.from_torch(
        w_ab_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    bias_ab = ttnn.from_torch(
        bias_ab_t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return w_ab, bias_ab


def _mask_mode(mask: ttnn.Tensor | None, Sc: int, I: int) -> int:
    if mask is None:
        return 0
    sh = tuple(mask.shape)
    if sh == (Sc, 1, 1):
        return 1
    if sh == (Sc, I, 1):
        return 2
    return -1


def _cb_bytes(kt: int, mask_mode: int) -> int:
    bf16_tiles = kt * 2 + 2 + 1 + 2 * READ_BATCH * kt + kt + 2 + 2 + 32 + 32 + 16
    if mask_mode > 0:
        bf16_tiles += 2 * READ_BATCH + 1
    fp32_tiles = 4 + 2 * kt
    return bf16_tiles * TILE_BYTES + fp32_tiles * FP32_TILE_BYTES


def eligible(x: ttnn.Tensor, mask: ttnn.Tensor | None, w_ab: ttnn.Tensor, bias_ab: ttnn.Tensor) -> str | None:
    if x is None or x.device() is None:
        return "nodev"
    if len(x.shape) != 3:
        return "xrank"
    Sc, I, c_m = (int(d) for d in x.shape)
    if Sc < 1 or I < TILE or c_m < TILE:
        return "range"
    if I % TILE or c_m % TILE or c_m > 8 * TILE:
        return "align"
    mm = _mask_mode(mask, Sc, I)
    if mm < 0:
        return "mshape"
    from .tenstorrent import _l1_bank_bytes
    try:
        bank = int(_l1_bank_bytes())
    except Exception:
        bank = 0
    if bank > 0 and _cb_bytes(c_m // TILE, mm) + 65536 > int(0.85 * bank):
        return "l1"
    checks = (("x", x), ("w", w_ab), ("bias", bias_ab))
    if mask is not None:
        checks += (("mask", mask),)
    for name, t in checks:
        if t.dtype != ttnn.bfloat16 or t.layout != ttnn.TILE_LAYOUT or t.memory_config() != ttnn.DRAM_MEMORY_CONFIG:
            return f"fmt:{name}"
    if tuple(w_ab.shape) != (c_m, 2 * TILE) or tuple(bias_ab.shape) != (TILE, 2 * TILE):
        return "wshape"
    return None


def _mcast_args(device, gx: int, gy: int):
    phys = lambda cx, cy: device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))  # noqa: E731
    lo, hi = phys(0, 0), phys(gx - 1, gy - 1)
    grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])
    return ([lo.x, lo.y, hi.x, hi.y, gx * gy, (lo.x << 16) | lo.y],
            [ttnn.SemaphoreDescriptor(id=i, core_ranges=grid, initial_value=0) for i in (0, 1)])


def _build(x, mask, w_ab, bias_ab, a_out, b_out, It: int, Kt: int, st_chunk: int,
           mask_mode: int, fidelity, w_mcast: bool, bg_cpu: bool):
    dev = x.device()
    g = dev.compute_with_storage_grid_size()
    gx, gy = g.x, g.y
    ncores = gx * gy
    use_mcast = bool(w_mcast) and ncores > 1
    core_grid = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, tiles, dtype=ttnn.bfloat16, tile_bytes=TILE_BYTES):
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=tile_bytes)
        return ttnn.CBDescriptor(total_size=tiles * tile_bytes, core_ranges=core_grid, format_descriptors=[fmt])

    cbs = [
        cb(W_CB, Kt * 2),
        cb(BIAS_CB, 2),
        cb(SCALER_CB, 1),
        cb(EPS_CB, 1, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(X_CB, 2 * READ_BATCH * Kt),
        cb(MEAN_CB, 1, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(VAR_CB, 1, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(RSTD_CB, 1, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(XC_CB, Kt, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(TMP_CB, Kt, dtype=ttnn.float32, tile_bytes=FP32_TILE_BYTES),
        cb(XN_CB, Kt),
        cb(A_RAW_CB, 2),
        cb(B_RAW_CB, 2),
        cb(A_STAGE_CB, 32),
        cb(B_STAGE_CB, 32),
        cb(OUT_CB, 16),
    ]
    if mask_mode > 0:
        cbs.append(cb(MASK_CB, 2 * READ_BATCH))
        cbs.append(cb(A_PRE_CB, 1))

    total_u = st_chunk * It
    base, rem = divmod(total_u, ncores)
    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    u = 0
    for c in range(ncores):
        cx, cy = c % gx, c // gx
        nu = base + (1 if c < rem else 0)
        rd[cx][cy] = [u, nu, int(c == 0)]
        cp[cx][cy] = [u, nu]
        wr[cx][cy] = [u, nu]
        u += nu

    mc_args, sems = _mcast_args(dev, gx, gy) if use_mcast else ([], [])
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    m_acc_t = mask if mask is not None else x
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH

    scaler_bits = _bf16_pair(1.0 / (Kt * TILE))
    eps_bits = _f32_bits(1e-5)
    ln_blk = min(Kt, 4)

    reader = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[Kt, mask_mode, scaler_bits, eps_bits, int(use_mcast)]
        + acc(x) + acc(w_ab) + acc(bias_ab) + acc(m_acc_t),
        runtime_args=rd, common_runtime_args=[0, 0, 0, 0, 0, 0, 0] + mc_args,
        config=ttnn.ReaderConfigDescriptor(),
    )
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=[Kt, mask_mode],
        defines=[("LN_BLK_VAL", str(ln_blk))],
        runtime_args=cp, common_runtime_args=[0, 0, 0],
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True),
    )
    writer = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=src, core_ranges=core_grid,
        compile_time_args=acc(a_out) + acc(b_out),
        defines=[("BG_CPU", "1" if bg_cpu else "0")],
        runtime_args=wr, common_runtime_args=[0, 0, 0, 0, 0, 0],
        config=ttnn.WriterConfigDescriptor(),
    )
    return {"kernels": [reader, compute, writer], "cbs": cbs, "sems": sems, "mc": mc_args}


def run_chunk(
    x: ttnn.Tensor,
    mask: ttnn.Tensor | None,
    w_ab: ttnn.Tensor,
    bias_ab: ttnn.Tensor,
    a_out: ttnn.Tensor,
    b_out: ttnn.Tensor,
    *,
    sb_offset: int = 0,
    st_total: int | None = None,
    scale: float = 1.0,
    compute_kernel_config=None,
    w_mcast: bool | None = None,
    bg_cpu: bool | None = None,
) -> bool:
    """Run fused opm_prologue for one chunk `x` `(Sc, I, c_m)` into `a_out` / `b_out` at `sb_offset`."""
    if eligible(x, mask, w_ab, bias_ab) is not None:
        STATS[1] += 1
        return False
    Sc, I, c_m = (int(d) for d in x.shape)
    It, Kt = I // TILE, c_m // TILE
    st_chunk = (Sc + TILE - 1) // TILE
    if st_total is None:
        st_total = int(a_out.padded_shape[2]) // TILE
    mask_mode = _mask_mode(mask, Sc, I)

    dev = x.device()
    g = dev.compute_with_storage_grid_size()
    fidelity = getattr(compute_kernel_config, "math_fidelity", ttnn.MathFidelity.HiFi4)
    mc = W_MCAST if w_mcast is None else bool(w_mcast)
    cpu = BG_CPU if bg_cpu is None else bool(bg_cpu)
    key = (id(dev), g.x, g.y, It, Kt, st_chunk, mask_mode, fidelity, mc, cpu)
    entry = _CACHE.get(key)
    if entry is None:
        entry = _build(x, mask, w_ab, bias_ab, a_out, b_out, It, Kt, st_chunk,
                       mask_mode, fidelity, mc, cpu)
        _CACHE[key] = entry

    m_addr = mask.buffer_address() if mask is not None else x.buffer_address()
    scale_bits = _f32_bits(scale)
    entry["kernels"][0].common_runtime_args = [
        x.buffer_address(), w_ab.buffer_address(), bias_ab.buffer_address(), m_addr,
        Sc, It, st_chunk,
    ] + entry["mc"]
    entry["kernels"][1].common_runtime_args = [scale_bits, Sc, It]
    entry["kernels"][2].common_runtime_args = [
        a_out.buffer_address(), b_out.buffer_address(), Sc, It, st_total, sb_offset,
    ]

    io = [x, w_ab, bias_ab]
    if mask is not None:
        io.append(mask)
    io.extend([a_out, b_out])
    ttnn.generic_op(io, ttnn.ProgramDescriptor(
        kernels=entry["kernels"], semaphores=entry["sems"], cbs=entry["cbs"],
    ))
    STATS[0] += 1
    return True


def run_all(
    chunks,
    S_total: int,
    I: int,
    w_ab: ttnn.Tensor,
    bias_ab: ttnn.Tensor,
    *,
    scale: float = 1.0,
    compute_kernel_config=None,
) -> tuple[ttnn.Tensor, ttnn.Tensor] | None:
    """Allocate `(I, 32, S_total)` and `(I*32, S_total)` and fill them from an iterable of `(xc, maskc)`."""
    dev = w_ab.device()
    st_total = (S_total + TILE - 1) // TILE
    a_out = ttnn.empty(
        (I, TILE, S_total), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    b_out = ttnn.empty(
        (I * TILE, S_total), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
        device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    s_done = 0
    try:
        for xc, maskc in chunks:
            Sc = int(xc.shape[0])
            if s_done % TILE != 0:
                raise RuntimeError(f"opm_prologue requires chunk offset % 32 == 0, got {s_done}")
            ok = run_chunk(
                xc, maskc, w_ab, bias_ab, a_out, b_out,
                sb_offset=s_done // TILE, st_total=st_total, scale=scale,
                compute_kernel_config=compute_kernel_config,
            )
            if not ok:
                ttnn.deallocate(a_out)
                ttnn.deallocate(b_out)
                return None
            s_done += Sc
        return a_out, b_out
    except BaseException:
        for t in (a_out, b_out):
            try:
                ttnn.deallocate(t)
            except BaseException:
                pass
        raise
