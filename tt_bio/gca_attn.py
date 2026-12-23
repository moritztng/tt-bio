"""Fused single-tile multi-head cross-attention for RFD3 GatedCrossAttention.

Computes, for H <= 4, head_dim == 32, n_query <= 32, n_key <= 32 (all bf16 TILE_LAYOUT):
    scores[t, h] = (Q[t, h] @ K[t, h]^T) * scale + mask[t]
    O[t, h]      = softmax(scores[t, h], dim=-1) @ V[t, h]

Inputs:
    q:    [BT, 1, n_query, H*32] bf16 TILE
    kv:   [BT, 1, n_key, 2*H*32] bf16 TILE (K concatenated with V on last dim)
    mask: [BT, 1, n_query, n_key] bf16 TILE (broadcast over heads)
Output:
    out:  [BT, 1, n_query, H*32] bf16 TILE

Replaces concat/reshape + nlp_create_qkv_heads + 2x reshape + matmul + multiply + add + softmax
+ matmul + _merge_heads with a single kernel keeping all intermediates in L1 with fp32 DEST.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn

from .core_split import even_split

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "gca_attn"

CB_Q, CB_K, CB_V, CB_M = 0, 1, 2, 3
CB_SC, CB_SC2, CB_MAX, CB_SUM, CB_EXP, CB_ATTN = 10, 11, 12, 13, 14, 15
CB_O, CB_ONE = 16, 17
_TILE_B = 32 * 32 * 2

_CACHE: dict = {}
STATS = [0, 0]


def eligible(q, kv, mask, n_head: int, head_dim: int) -> bool:
    if head_dim != 32 or n_head <= 0 or n_head > 4:
        return False
    if q.dtype != ttnn.bfloat16 or kv.dtype != ttnn.bfloat16 or mask.dtype != ttnn.bfloat16:
        return False
    if q.layout != ttnn.TILE_LAYOUT or kv.layout != ttnn.TILE_LAYOUT or mask.layout != ttnn.TILE_LAYOUT:
        return False
    if len(q.shape) != 4 or len(kv.shape) != 4 or len(mask.shape) != 4:
        return False
    bt, q1, nq, c_q = (int(d) for d in q.shape)
    bt2, k1, nk, c_kv = (int(d) for d in kv.shape)
    bt3, m1, mq, mk = (int(d) for d in mask.shape)
    if q1 != 1 or k1 != 1 or m1 != 1 or bt != bt2 or bt != bt3:
        return False
    if c_q != n_head * 32 or c_kv != 2 * n_head * 32:
        return False
    if nq <= 0 or nq > 32 or nk <= 0 or nk > 32 or mq != nq or mk != nk:
        return False
    if int(q.padded_shape[2]) != 32 or int(kv.padded_shape[2]) != 32 or int(mask.padded_shape[2]) != 32:
        return False
    return int(mask.padded_shape[3]) == 32


def _build(device, bt: int, n_head: int, nk: int, scale: float, fidelity, acc_args):
    scale_bits = struct.unpack("<I", struct.pack("<f", float(scale)))[0]
    g = device.compute_with_storage_grid_size()
    gx, gy = int(g.x), int(g.y)
    cores = [(cx, cy) for cx in range(gx) for cy in range(gy)]
    counts = even_split(bt, cores)
    core_range = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))])

    def cb(idx, pages):
        return ttnn.CBDescriptor(
            total_size=pages * _TILE_B,
            core_ranges=core_range,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=_TILE_B)],
        )

    cbs = [
        cb(CB_Q, 2 * n_head),
        cb(CB_K, 2 * n_head),
        cb(CB_V, 2 * n_head),
        cb(CB_M, 2),
        cb(CB_SC, n_head),
        cb(CB_SC2, n_head),
        cb(CB_MAX, n_head),
        cb(CB_SUM, n_head),
        cb(CB_EXP, n_head),
        cb(CB_ATTN, n_head),
        cb(CB_O, 2 * n_head),
        cb(CB_ONE, 1),
    ]

    rt_rw = ttnn.RuntimeArgs()
    rt_c = ttnn.RuntimeArgs()
    t0 = 0
    for (cx, cy), nt in zip(cores, counts):
        rt_rw[cx][cy] = [t0, nt]
        rt_c[cx][cy] = [nt]
        t0 += nt
    assert t0 == bt

    a_q, a_kv, a_m, a_o = acc_args
    src = ttnn.KernelDescriptor.SourceType.FILE_PATH
    ccfg = ttnn.ComputeConfigDescriptor(
        math_fidelity=fidelity,
        math_approx_mode=False,
        fp32_dest_acc_en=True,
        dst_full_sync_en=False,
    )
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "reader.cpp"),
            source_type=src,
            core_ranges=core_range,
            compile_time_args=[n_head, nk] + a_q + a_kv + a_m,
            runtime_args=rt_rw,
            common_runtime_args=[0, 0, 0],
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "compute.cpp"),
            source_type=src,
            core_ranges=core_range,
            compile_time_args=[n_head, scale_bits],
            runtime_args=rt_c,
            config=ccfg,
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / "writer.cpp"),
            source_type=src,
            core_ranges=core_range,
            compile_time_args=[n_head] + a_o,
            runtime_args=rt_rw,
            common_runtime_args=[0],
            config=ttnn.WriterConfigDescriptor(),
        ),
    ]
    return {"kernels": kernels, "cbs": cbs}


def attn(q, kv, mask, scale: float, n_head: int = 4, fidelity=None):
    dev = q.device()
    bt, _, nq, c_q = (int(d) for d in q.shape)
    nk = int(kv.shape[2])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([bt, 1, nq, c_q]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG
    )
    if fidelity is None:
        fidelity = ttnn.MathFidelity.HiFi4
    a_q = list(ttnn.TensorAccessorArgs(q).get_compile_time_args())
    a_kv = list(ttnn.TensorAccessorArgs(kv).get_compile_time_args())
    a_m = list(ttnn.TensorAccessorArgs(mask).get_compile_time_args())
    a_o = list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    acc_tuple = (tuple(a_q), tuple(a_kv), tuple(a_m), tuple(a_o))
    key = (dev.id(), bt, n_head, nk, float(scale), str(fidelity), acc_tuple)
    ent = _CACHE.get(key)
    if ent is None:
        ent = _CACHE[key] = _build(dev, bt, n_head, nk, scale, fidelity, [a_q, a_kv, a_m, a_o])
    from . import mm_generic as _MMG
    addrs = (q.buffer_address(), kv.buffer_address(), mask.buffer_address(), out.buffer_address())
    mpd = _MMG.bound_mpd(ent, dev, addrs)
    if mpd is None:
        ent["kernels"][0].common_runtime_args = [q.buffer_address(), kv.buffer_address(), mask.buffer_address()]
        ent["kernels"][2].common_runtime_args = [out.buffer_address()]
        pd = ttnn.ProgramDescriptor(kernels=ent["kernels"], semaphores=[], cbs=ent["cbs"])
        mpd = _MMG.remember_bound_mpd(ent, dev, addrs, pd)
    STATS[0] += 1
    ttnn.generic_op([q, kv, mask, out], mpd)
    return out
