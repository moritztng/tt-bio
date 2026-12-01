"""`AttentionPairBias._recentre` on the concatenated heads as one Tensix program: o + (1 - o[.., d]) v per head.

The ttnn composition is six programs a call, each a full fp32 pass over [S, N, H * P] (rsub, two ones-lane
matmuls, a v slice copy, multiply, add); on the 512-token OpenDDE v2 DiT that is 15.8 ms of a 108 ms Blackhole step.
Here o and v are read once and the output written once. The arithmetic is the composition's: 1 - x on the SFPU,
the complement broadcast over the head's first d lanes by a matmul against selector tiles at the caller's fidelity
(rounding only the complement, as the host path does, and summing exact zeros), then an fp32 multiply and add on
the SFPU. v is read in place from the fused qkv projection (bfloat16 or float32).

With `gate` (lever dit_rec_g) the program also applies the attention's output gate, `out * sigmoid(g)`, in the same
DEST pass: g read once at fp32, ttnn's default sigmoid_tile and an fp32 SFPU multiply, the ops `ttnn.multiply(o, g,
input_tensor_b_activations=[SIGMOID])` runs on fp32 operands, so the gated output is not written and re-read.
`g_off` (lever apb_qkvg) reads that gate in place from the fused projection, columns g_off .. g_off + H P of qkv at
its own format (bf16 under dit_qkv16: the gate is then rounded to bf16 before the sigmoid, GATED), as v is read; `out_dtype` bfloat16 packs the gated output once at bf16, as the shipped multiply writes it.

Declines (returns None) unless o is float32 [.., H * P] TILE interleaved with P a tile multiple and d inside the
last pad tile's range, and qkv has o's row tiles.
"""

from __future__ import annotations

import math
from pathlib import Path

import torch
import ttnn

from . import core_split

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "recentre"
TILE = 32
O_CB, S_CB, V_CB, G_CB, D_CB, C_CB, OUT_CB = 0, 1, 2, 3, 24, 25, 16
_TILE_BYTES = {ttnn.float32: 4096, ttnn.bfloat16: 2048}
_CACHE: dict = {}
_SEL: dict = {}
#: (served, declined), cumulative.
STATS = [0, 0]


def _sel(device, P, d):
    """[32, P] fp32: tile t has row d % 32 set over the lanes 32 t + j < d (the head's real lanes), zero elsewhere."""
    key = (id(device), P, d)
    if key not in _SEL:
        s = torch.zeros(TILE, P)
        s[d % TILE, :d] = 1.0
        _SEL[key] = (device, ttnn.from_torch(s, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device))
    return _SEL[key][1]


def _rows(shape):
    """Row tiles over all leading dims."""
    return math.prod(shape[:-2]) * (shape[-2] // TILE)


def _build(o, qkv, sel, gate, out, device, units, PT, H, ZW, DT, fidelity, GW):
    g = device.compute_with_storage_grid_size()
    num_cores, core_grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(g, units, 0)

    def cb(idx, dt, n):
        b = _TILE_BYTES[dt]
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dt, page_size=b)
        return ttnn.CBDescriptor(total_size=n * b, core_ranges=core_grid, format_descriptors=[fmt])

    reader_rt, compute_rt, writer_rt = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per_core in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    reader_rt[cx][cy] = [first, per_core]
                    compute_rt[cx][cy] = [per_core]
                    writer_rt[cx][cy] = [first, per_core]
                    first += per_core
    assert first == units, (first, units)

    GATE = int(gate is not None)
    reader_ct = [PT, H, ZW, GATE, GW]
    for t in (o, qkv, sel, gate if GATE else o):
        reader_ct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    writer_ct = [PT] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    src = lambda n: str(KERNEL_DIR / n)  # noqa: E731
    reader = ttnn.KernelDescriptor(kernel_source=src("reader_recentre.cpp"),
                                   source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core_grid,
                                   compile_time_args=reader_ct, runtime_args=reader_rt, common_runtime_args=[0] * 6,
                                   config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=src("writer_recentre.cpp"),
                                   source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core_grid,
                                   compile_time_args=writer_ct, runtime_args=writer_rt, common_runtime_args=[0],
                                   config=ttnn.WriterConfigDescriptor())
    cfg = ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True)
    from .rne_add import _NUM_CBS
    modes = [ttnn.UnpackToDestMode.Default] * _NUM_CBS
    # o and c are copied straight into DEST at fp32; the matmul operands (complement, selectors) and a bf16 v go
    # through the source registers.
    for i in (O_CB, C_CB) + tuple(c for c, t in ((V_CB, qkv), (G_CB, gate)) if t is not None and t.dtype == ttnn.float32):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = ttnn.KernelDescriptor(kernel_source=src("compute_recentre.cpp"),
                                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH, core_ranges=core_grid,
                                    compile_time_args=[PT, DT, GATE, int(out.dtype == ttnn.bfloat16)], runtime_args=compute_rt,
                                    config=cfg)
    f32 = ttnn.float32
    cbs = [cb(O_CB, f32, 2 * PT), cb(S_CB, f32, PT), cb(V_CB, qkv.dtype, 2 * PT), cb(D_CB, f32, 1),
           cb(C_CB, f32, PT), cb(OUT_CB, out.dtype, 2 * PT)] + ([cb(G_CB, gate.dtype, 2 * PT)] if GATE else [])
    return {"kernels": [reader, writer, compute], "cbs": cbs}


def recentre_at(o, qkv, v_off: int, n_heads: int, padded_head_dim: int, head_dim: int, fidelity, gate=None,
                g_off: int | None = None, out_dtype=ttnn.float32):
    """o + (1 - o[.., h P + d]) * v over each head h's first d lanes, v = qkv[.., v_off : v_off + H P], times
    sigmoid(gate) when `gate` (float32, o's row tiles and width) is given, or sigmoid(qkv[.., g_off : g_off + H P])
    when `g_off` is; a new `out_dtype` (float32 or bfloat16) tensor shaped like o, or None when the
    kernel declines. No operand is deallocated."""
    if g_off is not None:
        if gate is not None or g_off % TILE or g_off + n_heads * padded_head_dim > int(qkv.shape[-1]):
            STATS[1] += 1
            return None
        gate = qkv
    P, H, d = padded_head_dim, n_heads, head_dim
    os_, zs = [int(x) for x in o.shape], [int(x) for x in qkv.shape]
    if (o.dtype != ttnn.float32 or qkv.dtype not in _TILE_BYTES or P % TILE or not (0 < d < P)
            or os_[-1] != H * P or os_[-2] % TILE or zs[-2] != os_[-2] or _rows(os_) != _rows(zs)
            or v_off % TILE or v_off + H * P > zs[-1] or zs[-1] % TILE
            or out_dtype not in (ttnn.float32, ttnn.bfloat16)
            or (gate is not None and g_off is None and (gate.dtype != ttnn.float32 or int(gate.shape[-1]) != H * P
                                                        or _rows([int(x) for x in gate.padded_shape]) != _rows(os_)))
            or any(t.layout != ttnn.TILE_LAYOUT or t.memory_config().memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED
                   for t in (o, qkv) + ((gate,) if gate is not None else ()))):
        STATS[1] += 1
        return None
    STATS[0] += 1
    device = o.device()
    PT, ZW, DT = P // TILE, zs[-1] // TILE, d // TILE
    units = _rows(os_) * H
    sel = _sel(device, P, d)
    GW = ZW if g_off is not None else H * PT
    out = ttnn.allocate_tensor_on_device(ttnn.Shape(os_), out_dtype, ttnn.TILE_LAYOUT, device, ttnn.DRAM_MEMORY_CONFIG)
    key = (device.id(), units, PT, H, ZW, DT, qkv.dtype, fidelity, gate is not None, GW, out_dtype,
           *(t.memory_config().buffer_type for t in (o, qkv) + ((gate,) if gate is not None else ())))
    entry = _CACHE.get(key)
    if entry is None:
        entry = _CACHE[key] = _build(o, qkv, sel, gate, out, device, units, PT, H, ZW, DT, fidelity, GW)
    reader, writer, compute = entry["kernels"]
    reader.common_runtime_args = [o.buffer_address(), qkv.buffer_address(), v_off // TILE, sel.buffer_address(),
                                  gate.buffer_address() if gate is not None else 0, (g_off or 0) // TILE]
    writer.common_runtime_args = [out.buffer_address()]
    pd = ttnn.ProgramDescriptor(kernels=[reader, writer, compute], semaphores=[], cbs=entry["cbs"])
    return ttnn.generic_op([o, qkv, sel] + ([gate] if gate is not None and g_off is None else []) + [out], pd)
