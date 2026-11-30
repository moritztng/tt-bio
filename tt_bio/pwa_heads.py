"""PairWeightedAveraging's head path as two kernels around the stock head contraction.

Per block of MSA rows the op is  v = m W_v,  o[h] = v[h] . w[h]^T  (the head contraction, a batched ttnn.matmul over
the token weights),  out = (o * sigmoid(m W_g)) W_o.  ttnn runs the projections, the gate and the moves between the
row-major and the head-major layout as separate ops, each a pass over a [rows, T, heads*head_dim] tensor. Here

* `head` reads m [rows, T, c_m] and writes v straight in the layout the contraction takes, [heads, rows*head_dim, T];
* `tail` reads that layout back together with m, forms the gate in dest, multiplies, sums the heads against W_o held
  in L1 and writes [rows, c_m, T],

so m is read twice, o once, and nothing is written except the contraction's operand and the result.

A work unit is (row group, token tile). A tile of the head-major layout holds 32 / head_dim MSA rows of one head, so a
group is RG = 32 / head_dim rows (1 for 32-wide heads, 4 for 8-wide ones) and the weights are laid out per group:
`expand` builds w_v / w_g as [heads*32, RG*c_m] with head h's rows for group row i at h*32 + i*head_dim and columns
i*c_m.., and w_o as its mirror [RG*c_m, heads*32]. Every entry is a checkpoint value or an exact zero, so the padding
adds zeros to the dest sums and nothing else.

Each function returns its tensor or None, and None means the caller keeps its own path.
"""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

from . import core_split
from . import mm_generic as MG

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "pwa_heads"
M_CB, O_CB, W0_CB, W1_CB, X_CB, ACC_CB, OUT_CB = 0, 1, 2, 3, 4, 5, 16
ACC_SLOT = 4           # fp32 tiles of the accumulator CB: one dest half
DEPTH = 2              # units in flight per core
#: L1 a core may spend on CBs; the weights are the bulk (2 * heads * RG * c_m / 32 tiles for the tail).
L1_BUDGET = 1200 * 1024
#: The gate's sigmoid: the degree-8 polynomial the trimul and triatt gates ship (trimul_tail.SIGPOLY).
SIG = 1
RNE = 4
#: One K tile a dest pass, the passes added by the packer in the fp32 ACC_CB. All of K in an fp32 dest is the Wormhole
#: fault of dest_guard.py: on real MSA rows it wrote 1 to 4 outputs a call low by 8 or 16 (perf/spd/pwa_fold_check.py).
ACC = 1
_CACHE: dict = {}
STATS = [0, 0]         # calls served, calls declined


def expand(w_v, w_g, w_o, heads, head_dim):
    """Host weights for `head` / `tail` from the checkpoint's [c_m, heads*head_dim] value and gate projections and
    [heads*head_dim, c_m] output projection (torch, as `x @ w` applies them): `(wv, wg, wo)`."""
    rg, cm = 32 // head_dim, int(w_v.shape[0])
    wv, wg = (torch.zeros(heads * 32, rg * cm, dtype=w_v.dtype) for _ in range(2))
    wo = torch.zeros(rg * cm, heads * 32, dtype=w_o.dtype)
    for h in range(heads):
        cols = slice(h * head_dim, (h + 1) * head_dim)
        for i in range(rg):
            r = slice(h * 32 + i * head_dim, h * 32 + (i + 1) * head_dim)
            c = slice(i * cm, (i + 1) * cm)
            wv[r, c], wg[r, c], wo[c, r] = w_v[:, cols].t(), w_g[:, cols].t(), w_o[cols].t()
    return wv, wg, wo


def _g(*ns):
    return next(g for g in (4, 2, 1) if all(n % g == 0 for n in ns))


def _build(tensors, out, rows, qr, tt, km, ht, rg, tail_, fidelity, max_cores, sig, rne, acc):
    dev = out.device()
    _, grid, cg1, cg2, work1, work2 = core_split.split_work_to_cores(dev.compute_with_storage_grid_size(), qr * tt,
                                                                     max_cores)
    tile = MG.tile_bytes(ttnn.bfloat16)
    rk = rg * km
    g = _g(ht, rk) if tail_ else _g(ht)

    def cb(idx, tiles, dtype=ttnn.bfloat16):
        page = MG.tile_bytes(dtype)
        fmt = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=dtype, page_size=page)
        return ttnn.CBDescriptor(total_size=tiles * page, core_ranges=grid, format_descriptors=[fmt])

    rd, cp, wr = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    first = 0
    for group, per in ((cg1, work1), (cg2, work2)):
        for cr in group.ranges():
            for cx in range(cr.start.x, cr.end.x + 1):
                for cy in range(cr.start.y, cr.end.y + 1):
                    rd[cx][cy] = cp[cx][cy] = wr[cx][cy] = [first, per]
                    first += per
    assert first == qr * tt, (first, qr, tt)
    dims = [qr, tt, km, ht, rg, int(tail_), rows]
    rct = list(dims)
    for t in (tensors * 2)[:4]:      # the reader declares four accessors; a head call's last two are never read
        rct.extend(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    wct = dims + [g] + list(ttnn.TensorAccessorArgs(out).get_compile_time_args())
    path = ttnn.KernelDescriptor.SourceType.FILE_PATH
    reader = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "reader.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=rct, runtime_args=rd, common_runtime_args=[0] * 4,
                                   config=ttnn.ReaderConfigDescriptor())
    writer = ttnn.KernelDescriptor(kernel_source=str(KERNEL_DIR / "writer.cpp"), source_type=path, core_ranges=grid,
                                   compile_time_args=wct, runtime_args=wr, common_runtime_args=[0],
                                   config=ttnn.WriterConfigDescriptor())
    compute = ttnn.KernelDescriptor(
        kernel_source=str(KERNEL_DIR / "compute.cpp"), source_type=path, core_ranges=grid,
        compile_time_args=[rk, ht, g, int(tail_), sig, rne, acc], runtime_args=cp,
        config=ttnn.ComputeConfigDescriptor(math_fidelity=fidelity, fp32_dest_acc_en=True))
    cbs = [cb(M_CB, DEPTH * rk), cb(W0_CB, ht * rk), cb(OUT_CB, DEPTH * (rk if tail_ else ht))]
    if acc:
        cbs.append(cb(ACC_CB, ACC_SLOT, ttnn.float32))
    if tail_:
        cbs += [cb(O_CB, DEPTH * ht), cb(W1_CB, ht * rk), cb(X_CB, ht)]
    return [reader, writer, compute], cbs


def _plain(t, nd):
    return (t.dtype == ttnn.bfloat16 and t.layout == ttnn.TILE_LAYOUT and len(t.shape) == nd
            and t.memory_config().memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED
            and [int(d) for d in t.padded_shape] == [int(d) for d in t.shape])


def _run(m, w0, o, w1, compute_kernel_config, max_cores, sig, rne):
    acc = int(ACC)
    tail_ = o is not None
    # fp32 accumulation always, and never below HiFi3 (the unpacker-transpose matmul below it is bmm_res's Wormhole
    # hang family): a mode that asks for less (acc_off, HiFi2 in --fast) gets the more exact kernel, not the stock path.
    fidelity = ttnn.MathFidelity.HiFi4 if compute_kernel_config is None else compute_kernel_config.math_fidelity
    if fidelity != ttnn.MathFidelity.HiFi4:
        fidelity = ttnn.MathFidelity.HiFi3
    if not (_plain(m, 3) and _plain(w0, 2) and (not tail_ or (_plain(o, 3) and _plain(w1, 2)))):
        return None
    rows, T, cm = (int(d) for d in m.shape)
    heads, rk32 = int(w0.shape[0]) // 32, int(w0.shape[1])
    if cm % 32 or T % 32 or rk32 % cm or int(w0.shape[0]) % 32:
        return None
    rg = rk32 // cm
    qr, km, tt = -(-rows // rg), cm // 32, T // 32
    tile = MG.tile_bytes(ttnn.bfloat16)
    rk = rg * km
    if ((2 * DEPTH * rk + (2 * heads * rk + (DEPTH + 1) * heads if tail_ else heads * rk + DEPTH * heads)
         + 2 * ACC_SLOT * acc) * tile > L1_BUDGET):
        return None
    if tail_ and ([int(d) for d in o.shape] != [heads, qr * 32, T]
                  or [int(d) for d in w1.shape] != [rk32, heads * 32]):
        return None
    dev = m.device()
    out = ttnn.allocate_tensor_on_device(ttnn.Shape([rows, cm, T] if tail_ else [heads, qr * 32, T]), ttnn.bfloat16,
                                         ttnn.TILE_LAYOUT, dev, ttnn.DRAM_MEMORY_CONFIG)
    tensors = [m, w0, o, w1] if tail_ else [m, w0]
    key = (dev.id(), rows, T, cm, heads, rg, tail_, fidelity, max_cores, sig, rne, acc,
           tuple(t.memory_config().buffer_type for t in tensors))
    if key not in _CACHE:
        _CACHE[key] = _build(tensors, out, rows, qr, tt, km, heads, rg, tail_, fidelity, max_cores, sig, rne, acc)
    kernels, cbs = _CACHE[key]
    kernels[0].common_runtime_args = [t.buffer_address() for t in tensors] + [0] * (4 - len(tensors))
    kernels[1].common_runtime_args = [out.buffer_address()]
    return ttnn.generic_op(tensors + [out], ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs))


def head(m, wv, compute_kernel_config=None, max_cores=0, rne=RNE):
    """The value projection of `m` [rows, T, c_m] in the head contraction's layout, [heads, QR*32, T] with QR the
    row groups: rows*head_dim rows a head, zero rows after them where the last group is ragged."""
    out = _run(m, wv, None, None, compute_kernel_config, max_cores, 0, rne)
    STATS[out is None] += 1
    return out


def tail(m, o, wg, wo, compute_kernel_config=None, max_cores=0, sig=SIG, rne=RNE):
    """``(o * sigmoid(m W_g)) W_o`` as [rows, c_m, T] (channel-major), `o` being the head contraction's output.

    `sig` picks the sigmoid: 0 metal's bf16 one (what the stock gate multiply runs), 1 / 2 the degree-8 / degree-6
    polynomial of kernels/trimul_gin_moved/sigmoid_poly.hpp (3.0e-4 / 7.4e-4), 3 metal's fp32 one, 4 none (time
    attribution only). `rne` rounds to nearest even before a pack, which otherwise truncates: bit 0 the kernel's
    output, bit 1 the gated product ahead of the head sum, bit 2 the sigmoid ahead of the gate multiply.
    """
    out = _run(m, wg, o, wo, compute_kernel_config, max_cores, sig, rne)
    STATS[out is None] += 1
    return out
