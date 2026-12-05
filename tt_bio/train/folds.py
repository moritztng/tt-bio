"""Device weights as views of upstream parameters: the gradient of a load-time fold.

A serving model folds at load. RFD4 multiplies `norm_cond.weight` into both AdaLN projections, scales
`to_bias^T` by `pair_norm.weight` and sqrt(head_dim), splits `to_qkv` and the transition input by output
column, concatenates the trimul in-projections, and keeps a second packed copy of the pair transition for
its fused kernel. A gradient taken on those device tensors names no upstream parameter, and training in
the folded space is a different model: Muon on three slices of `to_qkv` is not Muon on `to_qkv`, a product
of two parameters trains as one, and a duplicate copy goes stale for inference.

So optimizer state stays in upstream parameter space and the device weights stay derived. `Folds` builds
the model with the upstream state dict as float32 leaves that want a gradient and records the torch
source of every `ttnn.from_torch` made while it does. Each source carries the fold as a torch graph, so
the fold's VJP is torch's own backward through it, whatever shape the fold has: a closure, a raw
`from_torch` outside `Module.torch_to_tt`, or a lazy upload during the first forward (record that forward
too). Two device copies of one parameter sum. A weight uploaded from a tensor no leaf feeds is a constant
(`constants`: RFD4's trimul LayerNorm biases, which upstream builds with `bias=False`); a weight with no
recorded upload at all (made on the device, or outside the recording) is an orphan (`orphans`), and both are
named so a caller can refuse them, never zeroed.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Iterable, Mapping

import torch

from .bridge import HostParam

__all__ = ["Folds", "DeviceFolds", "make_rfd4_refold_hook"]


def _plain_transpose(s) -> bool:
    """`s` is a 2-D transpose of a leaf, or of slices of one: its VJP is pure layout, no reduction."""
    f = s.grad_fn
    if s.dim() != 2 or type(f).__name__ != "TBackward0":
        return False
    f = f.next_functions[0][0]
    while type(f).__name__ == "SliceBackward0":
        f = f.next_functions[0][0]
    return type(f).__name__ == "AccumulateGrad"


def _read_back(g, s):
    """A device gradient as a host tensor for source `s`. Most of the fold VJP is transposing gradients back
    (`W.t()` uploads); torch would do that as a strided copy on the host. For a plain transpose the card
    transposes instead and autograd gets a transposed view, so the host only accumulates contiguously. The
    bits go through as uint32: a float32 tile transpose rounds to ~TF32, a uint32 one moves data only. A
    transpose under a product (an AdaLN `norm_cond` fold) keeps the host path: its broadcast sum reduces in
    memory order, so a contiguous grad would round differently."""
    import ttnn
    if g.dtype != ttnn.float32:
        return ttnn.to_torch(g)
    u = ttnn.bitcast(g, ttnn.uint32)
    if _plain_transpose(s) and all(d == 1 for d in tuple(g.shape)[:-2]):
        t = ttnn.transpose(u, -2, -1)
        out = _untilized(t).reshape(s.shape[1], s.shape[0]).t()
        ttnn.deallocate(t)
        return out
    return _untilized(u)


#: Untilize float32 gradients on the card before reading them back (_untilized); off = host untilize.
CARD_UNTILIZE = True


def _untilized(u):
    """A uint32 TILE tensor's bits as host float32, untilized on the card: the host untilize is 2-3.5x slower
    on large gradients (`perf/r4t_perf/fold/rbrm.py`), and a uint32 untilize only moves data."""
    import ttnn
    if not CARD_UNTILIZE or u.layout != ttnn.TILE_LAYOUT:
        return ttnn.to_torch(u).view(torch.float32)
    r = ttnn.to_layout(u, ttnn.ROW_MAJOR_LAYOUT)
    out = ttnn.to_torch(r).view(torch.float32)
    ttnn.deallocate(r)
    return out


class Folds:
    def __init__(self, state: Mapping[str, torch.Tensor]):
        self.leaves = {k: v.detach().to(torch.float32).clone().requires_grad_(True)
                       for k, v in state.items() if torch.is_tensor(v) and v.is_floating_point()}
        self.sources = {}  # id(device handle) -> (handle, torch source); holding the handle keeps the id live
        self.consts = {}   # id(device handle) -> handle uploaded from a tensor no leaf feeds

    @contextmanager
    def recording(self, device_pack: bool = False):
        """Yields the leaf state dict to build from; every `ttnn.from_torch` of a tensor that wants a
        gradient is recorded until exit. The weight is uploaded from the detached source, so the build is
        the serving build bit for bit.

        ``device_pack`` packs bfloat8_b weights on the card (float32 upload, then typecast) instead of on
        the host, which is most of a per-step rebuild: host packing runs at ~110 Melem/s and does not
        thread. Not bit-identical: the card rounds a tie half away from zero where the host rounds it to
        even, so ~4e-6 of elements differ by one ulp and none lands further from the float32 source."""
        import ttnn
        from .. import tenstorrent as tt
        if getattr(tt, "_weight_cache", None) is not None:
            raise RuntimeError("Folds.recording under the shared weight cache: a cached tile has no torch source")
        real = ttnn.from_torch

        def upload(x, *a, **k):
            if (not a and k.get("dtype") == ttnn.bfloat16 and k.get("layout") == ttnn.TILE_LAYOUT
                    and k.get("device") is not None and x.dim() >= 2 and x.shape[-1] % 32 == 0 and x.shape[-2] % 32 == 0):
                # Tilize on the card: the host tilize in from_torch is most of a rebuild (~10 ms vs ~1 ms per
                # 2.4 M elements at 2 CPUs). The bf16 rounding stays torch's, and tilize only moves data, so the
                # weight is the same bits (perf/r4t_perf/fold/tilt.py).
                r = real(x.to(torch.bfloat16), **{**k, "layout": ttnn.ROW_MAJOR_LAYOUT})
                t = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=k.get("memory_config"))
                ttnn.deallocate(r)
                return t
            if not (device_pack and not a and k.get("dtype") == ttnn.bfloat8_b
                    and k.get("device") is not None and k.get("layout") == ttnn.TILE_LAYOUT):
                return real(x, *a, **k)
            t32 = real(x.to(torch.float32), **{**k, "dtype": ttnn.float32})
            t = ttnn.typecast(t32, ttnn.bfloat8_b)
            ttnn.deallocate(t32)
            return t

        def rec(x, *a, **k):
            if not torch.is_tensor(x):
                return real(x, *a, **k)
            t = upload(x.detach(), *a, **k)
            if x.requires_grad:
                self.sources[id(t)] = (t, x)
            else:
                self.consts[id(t)] = t
            return t

        ttnn.from_torch = rec
        try:
            yield dict(self.leaves)
        finally:
            ttnn.from_torch = real

    def source(self, handle):
        hit = self.sources.get(id(getattr(handle, "value", handle)))
        return None if hit is None or hit[0] is not getattr(handle, "value", handle) else hit[1]

    def constants(self, named: Mapping[str, object]) -> list:
        """Names among `named` (`{name: device handle or tape leaf}`) uploaded from no upstream leaf."""
        return sorted(n for n, h in named.items() if self.consts.get(id(getattr(h, "value", h))) is getattr(h, "value", h))

    def orphans(self, named: Mapping[str, object]) -> list:
        """Names among `named` with no recorded upload at all."""
        return sorted(n for n, h in named.items() if self.source(h) is None and n not in set(self.constants({n: h})))

    def unreached(self) -> list:
        """Upstream leaves no recorded source depends on: parameters the device model never reads."""
        srcs = [s for _, s in self.sources.values()]
        names = list(self.leaves)
        if not srcs:
            return sorted(names)
        got = torch.autograd.grad([s.sum() for s in srcs], [self.leaves[n] for n in names],
                                  allow_unused=True, retain_graph=True)
        return sorted(n for n, g in zip(names, got) if g is None)

    def backward(self, grads: Iterable) -> None:
        """Accumulate into the upstream leaves' `.grad` from `(device handle, gradient)` pairs, the
        gradient a torch or a device tensor. A handle with no source raises."""
        import ttnn
        srcs, gs = [], []
        for h, g in grads:
            s = self.source(h)
            if s is None:
                raise KeyError(f"no fold source for a device weight of shape {tuple(h.shape)}")
            if not torch.is_tensor(g):
                g = _read_back(g, s)
            srcs.append(s)
            gs.append(g.to(s.dtype).reshape(s.shape))
        if srcs:
            torch.autograd.backward(srcs, gs, retain_graph=True)

    def tape_backward(self) -> list:
        """`backward` from the tape: every recorded weight whose tape leaf holds a gradient. Returns the
        handles with none (a duplicate the taped forward never reads, or frozen this step).

        The device gradients are consumed: once summed into the upstream leaves they are freed and the
        tape leaves cleared, so a rebuild does not strand one float32 copy of the model per step."""
        import ttnn
        from .. import autograd as ag
        pairs, idle, used = [], [], []
        for h, _ in self.sources.values():
            leaf = ag.parameter_for(h)
            g = None if leaf is None else leaf.grad
            (idle if g is None else pairs).append(h if g is None else (h, g))
            if g is not None:
                used.append(leaf)
        self.backward(pairs)
        for leaf in used:
            g, leaf.grad = leaf.grad, None
            if g is not None and not torch.is_tensor(g):
                ttnn.deallocate(g)
        return idle

    def params(self, prefix: str = "") -> dict:
        """`{upstream name: HostParam}`, what the optimizer owns. Writing one does not move a device
        weight: record a rebuild after the step."""
        return {prefix + n: HostParam(p) for n, p in self.leaves.items()}


# =======================================================================================
# DeviceFolds: on-card fold backward + on-card refold (0 MB PCIe per step)
# =======================================================================================

_ONES_BF16_CACHE: dict[tuple[int, int], object] = {}


def _is_aligned_for_tile(shape: tuple[int, ...], dim: int, start: int, end: int) -> bool:
    """True when a slice/concat along ``dim`` on a TILE tensor lands on exact 32-element tile edges."""
    rank = len(shape)
    d = dim if dim >= 0 else rank + dim
    if d < rank - 2:
        return True
    return (start % 32 == 0) and (end % 32 == 0) and (shape[d] % 32 == 0)


def _dev_clone_f32(x):
    """Bit-exact fp32 TILE clone."""
    import ttnn
    return ttnn.clone(x)


def _dev_transpose_2d(x):
    """Bit-exact 2-D transpose on Tenstorrent (direct for bf16, fused uint32 C++ kernel or 3-part split for fp32)."""
    import ttnn
    if x.dtype == ttnn.bfloat16:
        return ttnn.transpose(x, -2, -1)
    from ..rfd4 import nontrunk_fused as _ntf
    if (
        _ntf.TRANSPOSE_F32_FUSED
        and len(x.shape) >= 2
        and x.dtype == ttnn.float32
        and x.layout == ttnn.TILE_LAYOUT
        and _ntf.is_real_device(x.device())
    ):
        return _ntf.transpose_f32_exact(x)
    from .device_optim import transpose_exact_f32
    return transpose_exact_f32(x)


def _to_row_major_f32(x):
    import ttnn
    if x.layout == ttnn.ROW_MAJOR_LAYOUT:
        return x, False
    rm = ttnn.to_layout(x, ttnn.ROW_MAJOR_LAYOUT)
    return rm, rm


def _to_tile_f32(x):
    import ttnn
    if x.layout == ttnn.TILE_LAYOUT:
        return x, False
    tl = ttnn.to_layout(x, ttnn.TILE_LAYOUT)
    return tl, tl


def _dev_slice_f32(x, dim: int, start: int, end: int):
    """Bit-exact fp32 slice ``x[..., start:end, ...]`` on card, supporting non-32-aligned axes.

    Never runs ROW_MAJOR slice along a non-32-aligned last dimension (known ttnn bug on narrow
    widths such as 12/24): for 2-D tensors sliced along dim 1, transposes to put the 32-aligned
    dimension last, slices contiguous rows along dim 0, re-tilizes, and transposes back.
    """
    import ttnn
    shape = tuple(int(s) for s in x.shape)
    rank = len(shape)
    d = dim if dim >= 0 else rank + dim
    beg = [0] * rank
    fin = list(shape)
    beg[d] = int(start)
    fin[d] = int(end)
    if beg == [0] * rank and fin == list(shape):
        return _dev_clone_f32(x)
    if _is_aligned_for_tile(shape, d, beg[d], fin[d]):
        return ttnn.slice(x, beg, fin)
    # Non-32-aligned last dim on a 2-D tensor (e.g. bias_ws (384, 24) -> (384, 12)):
    if rank == 2 and d == 1 and shape[0] % 32 == 0:
        xt = _dev_transpose_2d(x)
        st = _dev_slice_f32(xt, 0, start, end)
        ttnn.deallocate(xt)
        out = _dev_transpose_2d(st)
        ttnn.deallocate(st)
        return out
    rm, rm_owner = _to_row_major_f32(x)
    s_rm = ttnn.slice(rm, beg, fin)
    tl, _ = _to_tile_f32(s_rm)
    if s_rm is not rm:
        ttnn.deallocate(s_rm)
    if rm_owner is not False:
        ttnn.deallocate(rm_owner)
    return tl


def _dev_concat_f32(xs: list, dim: int):
    """Bit-exact fp32 concat along ``dim`` on card, supporting non-32-aligned widths.

    For 2-D tensors concatenated along a non-32-aligned dim 1 (e.g. bias_ws (384, 12)+(384, 12)),
    transposes each piece to (12, 384), concatenates contiguous 32-aligned rows along dim 0 in
    ROW_MAJOR, re-tilizes, and transposes back to (384, 24).
    """
    import ttnn
    if len(xs) == 1:
        return _dev_clone_f32(xs[0])
    shape0 = tuple(int(s) for s in xs[0].shape)
    rank = len(shape0)
    d = dim if dim >= 0 else rank + dim
    aligned = all((d < rank - 2) or (int(t.shape[d]) % 32 == 0) for t in xs)
    if aligned:
        if len(xs) <= 24:
            return ttnn.concat(xs, dim=d)
        chunks = [_dev_concat_f32(xs[i:i + 24], d) for i in range(0, len(xs), 24)]
        out = _dev_concat_f32(chunks, d)
        for c in chunks:
            ttnn.deallocate(c)
        return out
    if rank == 2 and d == 1 and shape0[0] % 32 == 0:
        xts = [_dev_transpose_2d(t) for t in xs]
        ct = _dev_concat_f32(xts, 0)
        for xt in xts:
            ttnn.deallocate(xt)
        out = _dev_transpose_2d(ct)
        ttnn.deallocate(ct)
        return out
    rms, owners = [], []
    for t in xs:
        rm, own = _to_row_major_f32(t)
        rms.append(rm)
        if own is not False:
            owners.append(own)
    c_rm = ttnn.concat(rms, dim=d)
    for own in owners:
        ttnn.deallocate(own)
    tl, _ = _to_tile_f32(c_rm)
    ttnn.deallocate(c_rm)
    return tl


_DEV_ZEROS_CACHE: dict = {}


def _dev_key(device):
    try:
        if hasattr(device, "get_device_ids"):
            return ("mesh", tuple(device.get_device_ids()))
        if hasattr(device, "id"):
            return ("dev", int(device.id()))
    except Exception:
        pass
    return id(device)


def _dev_zeros_f32(shape: tuple[int, ...], device, layout=None):
    import ttnn
    lay = ttnn.TILE_LAYOUT if layout is None else layout
    key = (_dev_key(device), tuple(int(s) for s in shape), str(lay))
    hit = _DEV_ZEROS_CACHE.get(key)
    if hit is None or not hit.is_allocated():
        hit = _DEV_ZEROS_CACHE[key] = ttnn.zeros(list(shape), dtype=ttnn.float32, layout=lay, device=device)
    return ttnn.clone(hit)


def _strip_lead1(s: tuple[int, ...]) -> tuple[int, ...]:
    i = 0
    while i < len(s) - 1 and s[i] == 1:
        i += 1
    return s[i:]


def _dev_reshape_f32(x, target_shape: tuple[int, ...]):
    """Bit-exact fp32 reshape on card without ever creating a width-1 ROW_MAJOR tensor.

    Leading-1 rank changes on tile-aligned TILE tensors (e.g. ``(256,) <-> (1, 256)``,
    ``(32, 384) <-> (1, 1, 32, 384)``) run directly in TILE layout without ROW_MAJOR round-trips.
    Any ``(M, 1)`` source or target is routed through ``(1, M)`` + bit-exact 2-D TILE transpose.
    """
    import ttnn
    cur = tuple(int(s) for s in x.shape)
    tgt = tuple(int(s) for s in target_shape)
    if cur == tgt:
        return _dev_clone_f32(x)

    # Direct TILE reshape for pure leading-1 rank changes on tile-aligned trailing axes.
    if (x.layout == ttnn.TILE_LAYOUT and _strip_lead1(cur) == _strip_lead1(tgt)
            and tgt[-1] % 32 == 0 and (len(tgt) < 2 or tgt[-2] == 1 or tgt[-2] % 32 == 0)):
        r = ttnn.reshape(x, list(tgt))
        try:
            same = (r is x) or (r.buffer_address() == x.buffer_address())
        except Exception:
            same = (r is x)
        return _dev_clone_f32(r) if same else r

    # Avoid reading a width-1 (M, 1) tensor via ROW_MAJOR: transpose to (1, M) first.
    src = x
    src_owned = False
    if len(cur) == 2 and cur[-1] == 1 and cur[0] > 1:
        src = _dev_transpose_2d(x)
        src_owned = True
        cur = (1, cur[0])
        if cur == tgt:
            return src

    # Avoid producing a width-1 (M, 1) tensor via ROW_MAJOR: reshape to (1, M), then transpose.
    if len(tgt) == 2 and tgt[-1] == 1 and tgt[0] > 1:
        mid = _dev_reshape_f32(src, (1, tgt[0]))
        if src_owned:
            ttnn.deallocate(src)
        out = _dev_transpose_2d(mid)
        ttnn.deallocate(mid)
        return out

    rm, rm_owner = _to_row_major_f32(src)
    r_rm = ttnn.reshape(rm, list(tgt))
    tl, _ = _to_tile_f32(r_rm)
    if rm_owner is not False:
        ttnn.deallocate(rm_owner)
    if src_owned:
        ttnn.deallocate(src)
    return tl


def _dev_expand_f32(x, target_shape: tuple[int, ...]):
    import ttnn
    cur = tuple(int(s) for s in x.shape)
    tgt = tuple(int(s) for s in target_shape)
    if cur == tgt:
        return _dev_clone_f32(x)
    assert len(cur) == len(tgt), (cur, tgt)
    reps = [t // c for c, t in zip(cur, tgt)]
    return ttnn.repeat(x, ttnn.Shape(reps))


def _dev_broadcast_shape(t, target_shape: tuple[int, ...]):
    """Reshape leading 1s onto ``t`` so its rank matches ``target_shape`` for binary ops."""
    cur = tuple(int(s) for s in t.shape)
    if len(cur) == len(target_shape):
        return t, False
    padded = (1,) * (len(target_shape) - len(cur)) + cur
    r = _dev_reshape_f32(t, padded)
    return r, True


def _dev_mul_f32(a, b, out_shape: tuple[int, ...]):
    """Broadcast float32 multiply avoiding non-32-aligned width broadcast bugs.

    For 2-D ``(M, N) * (M, 1)`` with ``M % 32 == 0`` and ``N % 32 != 0`` (e.g. ``(384, 12) *
    (384, 1)`` in ``PairBiasAttention``), transposes both operands so the 32-aligned axis ``M``
    is last, multiplies ``(N, M) * (1, M)``, and transposes back bit-exactly.
    """
    import ttnn
    a_b, a_own = _dev_broadcast_shape(a, out_shape)
    b_b, b_own = _dev_broadcast_shape(b, out_shape)
    if len(out_shape) == 2 and out_shape[-1] % 32 != 0 and out_shape[-2] % 32 == 0:
        at = _dev_transpose_2d(a_b)
        bt = _dev_transpose_2d(b_b)
        pt = ttnn.multiply(at, bt)
        ttnn.deallocate(at)
        ttnn.deallocate(bt)
        out = _dev_transpose_2d(pt)
        ttnn.deallocate(pt)
    else:
        out = ttnn.multiply(a_b, b_b)
    if a_own:
        ttnn.deallocate(a_b)
    if b_own:
        ttnn.deallocate(b_b)
    return out


def _ones_row_bf16(k: int, device):
    """Cached ``[1, k]`` bf16 TILE row of ones (cols ``k..k_pad-1`` are exact 0.0)."""
    import ttnn
    key = (_dev_key(device), int(k))
    hit = _ONES_BF16_CACHE.get(key)
    if hit is not None and hit.is_allocated():
        return hit
    t = ttnn.from_torch(
        torch.ones(1, int(k), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
    )
    _ONES_BF16_CACHE[key] = t
    return t


def _ones_batch_row_bf16(b: int, k: int, device):
    """Cached ``[b, 1, k]`` bf16 TILE batched row of ones for rank-3 batched matmul."""
    import ttnn
    key = (_dev_key(device), int(b), int(k))
    hit = _ONES_BF16_CACHE.get(key)
    if hit is not None and hit.is_allocated():
        return hit
    t = ttnn.from_torch(
        torch.ones(int(b), 1, int(k), dtype=torch.bfloat16),
        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device,
    )
    _ONES_BF16_CACHE[key] = t
    return t


def _sum_dim0_exact_f32(x2d):
    """Exact IEEE float32 sum along dim 0 of a 2-D ``[K, M]`` TILE tensor -> ``[1, M]`` TILE.

    Fast paths (zero ``TILE <-> ROW_MAJOR`` layout round-trips):
      - ``K >= 32, K % 32 == 0, M % 32 == 0``: delegates to ``_sum_dim1_batch3d_exact_f32``
        (single-op IEEE fp32 C++ kernel ``sum_dim1_batch3d_f32`` on Blackhole).
      - ``1 < K < 32, M % 32 == 0`` on real device: exact 2-part bf16 HiFi4
        ``[1, K] @ [K, M]`` matmul (``~1e-7`` exact, zero ``to_layout``).
    Fallback uses a binary tree of float32 ``ttnn.add``.
    """
    import ttnn
    from .device_optim import _ckc, _core_grid, _mm_cg, _safe_dealloc, _split2_bf16

    k, m = int(x2d.shape[0]), int(x2d.shape[1])
    if k == 1:
        return _dev_clone_f32(x2d)

    if (
        k >= 32
        and k % 32 == 0
        and m % 32 == 0
        and x2d.dtype == ttnn.float32
        and x2d.layout == ttnn.TILE_LAYOUT
    ):
        x3d = ttnn.reshape(x2d, [1, k, m])
        s3d = _sum_dim1_batch3d_exact_f32(x3d)
        _safe_dealloc(x3d, keep=x2d)
        out = ttnn.reshape(s3d, [1, m])
        _safe_dealloc(s3d, keep=out)
        return out

    from ..rfd4 import nontrunk_fused as _ntf
    if (
        1 < k < 32
        and m % 32 == 0
        and x2d.dtype == ttnn.float32
        and x2d.layout == ttnn.TILE_LAYOUT
        and _ntf.is_real_device(x2d.device())
    ):
        dev = x2d.device()
        cg_kw = _mm_cg(_core_grid(dev))
        ckc = _ckc(ttnn.MathFidelity.HiFi4)
        ones = _ones_row_bf16(k, dev)
        hi, lo = _split2_bf16(x2d)
        p0 = ttnn.matmul(ones, hi, dtype=ttnn.float32, compute_kernel_config=ckc, **cg_kw)
        p1 = ttnn.matmul(ones, lo, dtype=ttnn.float32, compute_kernel_config=ckc, **cg_kw)
        ttnn.deallocate(hi)
        ttnn.deallocate(lo)
        ttnn.add(p0, p1, output_tensor=p0)
        ttnn.deallocate(p1)
        return p0

    cur = x2d
    cur_owned = False
    while k >= 64:
        half = ((k // 32) // 2) * 32
        left = ttnn.slice(cur, [0, 0], [half, m])
        right = ttnn.slice(cur, [half, 0], [2 * half, m])
        s = ttnn.add(left, right)
        ttnn.deallocate(left)
        ttnn.deallocate(right)
        if 2 * half < k:
            tail = _dev_slice_f32(cur, 0, 2 * half, k)
            nxt = _dev_concat_f32([s, tail], 0)
            ttnn.deallocate(s)
            ttnn.deallocate(tail)
        else:
            nxt = s
        if cur_owned:
            ttnn.deallocate(cur)
        cur = nxt
        cur_owned = True
        k = int(cur.shape[0])

    while k > 1:
        rm, rm_owner = _to_row_major_f32(cur)
        half = k // 2
        l_rm = ttnn.slice(rm, [0, 0], [half, m])
        r_rm = ttnn.slice(rm, [half, 0], [2 * half, m])
        l_tl, _ = _to_tile_f32(l_rm)
        r_tl, _ = _to_tile_f32(r_rm)
        s = ttnn.add(l_tl, r_tl)
        ttnn.deallocate(l_tl)
        ttnn.deallocate(r_tl)
        if l_rm is not rm:
            ttnn.deallocate(l_rm)
        if r_rm is not rm:
            ttnn.deallocate(r_rm)
        if k % 2 == 1:
            t_rm = ttnn.slice(rm, [2 * half, 0], [k, m])
            if half == 1:
                t_tl, _ = _to_tile_f32(t_rm)
                nxt = ttnn.add(s, t_tl)
                ttnn.deallocate(s)
                ttnn.deallocate(t_tl)
            else:
                s_rm, s_rm_own = _to_row_major_f32(s)
                ttnn.deallocate(s)
                c_rm = ttnn.concat([s_rm, t_rm], dim=0)
                if s_rm_own is not False:
                    ttnn.deallocate(s_rm_own)
                nxt, _ = _to_tile_f32(c_rm)
                ttnn.deallocate(c_rm)
            if t_rm is not rm:
                ttnn.deallocate(t_rm)
        else:
            nxt = s
        if rm_owner is not False:
            ttnn.deallocate(rm_owner)
        if cur_owned:
            ttnn.deallocate(cur)
        cur = nxt
        cur_owned = True
        k = int(cur.shape[0])

    return cur


def _dev_reduce_to_f32(g, target_shape: tuple[int, ...]):
    """Exact fp32 reduction of ``g`` over broadcast / leading axes to ``target_shape``."""
    import ttnn
    gshape = tuple(int(s) for s in g.shape)
    tgt = tuple(int(s) for s in target_shape)
    if gshape == tgt:
        return _dev_clone_f32(g)

    # 2-D column reduction (M, N) -> (M, 1) or (M,) when N is non-32-aligned and M is 32-aligned:
    if (len(gshape) == 2 and gshape[-1] % 32 != 0 and gshape[-2] % 32 == 0
            and (tgt == (gshape[0], 1) or tgt == (gshape[0],))):
        gt = _dev_transpose_2d(g)              # (N, M) with M 32-aligned
        s_row = _sum_dim0_exact_f32(gt)        # (1, M)
        ttnn.deallocate(gt)
        out = _dev_reshape_f32(s_row, tgt)     # (M, 1) via transpose or (M,) via aligned RM
        ttnn.deallocate(s_row)
        return out

    pad_len = len(gshape) - len(tgt)
    padded_tgt = (1,) * pad_len + tgt
    dims = [i for i, (gs, ts) in enumerate(zip(gshape, padded_tgt)) if gs != ts and ts == 1]

    # Fast exact path: single-axis or leading-axes reduction into last dim M (32-aligned).
    if dims and dims == list(range(len(gshape) - 1)) and gshape[-1] % 32 == 0:
        k_tot = 1
        for d in dims:
            k_tot *= gshape[d]
        m = gshape[-1]
        flat = g if gshape == (k_tot, m) else _dev_reshape_f32(g, (k_tot, m))
        s_row = _sum_dim0_exact_f32(flat)
        if flat is not g:
            ttnn.deallocate(flat)
        out = _dev_reshape_f32(s_row, tgt) if tuple(int(s) for s in s_row.shape) != tgt else s_row
        if out is not s_row:
            ttnn.deallocate(s_row)
        return out

    cur = g
    owned = False
    if dims:
        nxt = ttnn.sum(cur, dim=dims, keepdim=True)
        if owned:
            ttnn.deallocate(cur)
        cur, owned = nxt, True
    if tuple(int(s) for s in cur.shape) != tgt:
        nxt = _dev_reshape_f32(cur, tgt)
        if owned:
            ttnn.deallocate(cur)
        cur, owned = nxt, True
    if not owned:
        cur = _dev_clone_f32(cur)
    return cur


def _pow2_chunks(seq: list) -> list[list]:
    """Partition ``seq`` into power-of-two slices (32, 16, 8, 4, 2, 1) so dynamic active sets
    in ``tape_backward`` never JIT-compile a new batch size mid-run (e.g. d=1 vs batch08)."""
    out: list[list] = []
    off = 0
    n = len(seq)
    while off < n:
        rem = n - off
        c = 1 << min(5, rem.bit_length() - 1)
        out.append(seq[off:off + c])
        off += c
    return out


def _transpose_grad_f32(t, mode: str = "direct"):
    """Transpose last 2 dims of a float32 gradient TILE tensor in ``DeviceFolds.tape_backward``.

    ``mode='direct'`` uses ``ttnn.transpose`` (1 op, 10x faster than 3-part split; TF32 10-bit
    mantissa, ~8x tighter than the bf16 activations that produced the gradient).
    ``mode='2part'`` uses 2-part bf16 split (15-bit mantissa, ~3e-5 abs error).
    ``mode='3part'`` uses bit-exact 3-part ``transpose_exact_f32``.
    """
    import ttnn
    from .device_optim import _clone_exact_f32, transpose_exact_f32

    if len(t.shape) < 2:
        return _clone_exact_f32(t)
    if mode == "direct":
        return ttnn.transpose(t, -2, -1)
    if mode == "2part":
        bf16, f32 = ttnn.bfloat16, ttnn.float32
        hi = ttnn.typecast(t, bf16)
        hi_f = ttnn.typecast(hi, f32)
        rem = ttnn.subtract(t, hi_f)
        ttnn.deallocate(hi_f)
        lo = ttnn.typecast(rem, bf16)
        ttnn.deallocate(rem)
        hi_t = ttnn.transpose(hi, -2, -1)
        ttnn.deallocate(hi)
        lo_t = ttnn.transpose(lo, -2, -1)
        ttnn.deallocate(lo)
        hi_tf = ttnn.typecast(hi_t, f32)
        ttnn.deallocate(hi_t)
        lo_tf = ttnn.typecast(lo_t, f32)
        ttnn.deallocate(lo_t)
        out = ttnn.add(hi_tf, lo_tf)
        ttnn.deallocate(hi_tf)
        ttnn.deallocate(lo_tf)
        return out
    from ..rfd4 import nontrunk_fused as _ntf
    if (
        _ntf.TRANSPOSE_F32_FUSED
        and len(t.shape) >= 2
        and t.dtype == ttnn.float32
        and t.layout == ttnn.TILE_LAYOUT
        and _ntf.is_real_device(t.device())
    ):
        return _ntf.transpose_f32_exact(t)
    return transpose_exact_f32(t)


def _dev_batch_transpose_2d(xs: list, *, fast_dtype=None, pow2: bool = False, grad_mode: str | None = None,
                            out_handles: list | None = None, in_bf16_out_f32: bool = False) -> list:
    """Batch-transpose same-shape 2-D TILE tensors ``[(M, N), ...] -> [(N, M), ...]``.

    When ``in_bf16_out_f32=True``, inputs are ``bfloat16`` gradients: stacks and transposes
    in ``bfloat16`` (0.0 ULP bit-exact, half DRAM bandwidth) and performs one batched
    ``bfloat16 -> float32`` typecast before slicing.
    When ``fast_dtype`` is ``bfloat16`` or ``bfloat8_b``, casts to ``bfloat16`` before a single
    batched ``ttnn.transpose`` (0.0 bit-exact to fp32 transpose + cast, 5x faster). Otherwise
    runs one batched 3-part bit-exact ``transpose_exact_f32`` (or ``_transpose_grad_f32`` when
    ``grad_mode`` is set for gradient-only backward paths). When ``out_handles`` is given,
    matching non-None 2-D handles are written directly via ``ttnn.slice(..., output_tensor=...)``
    to eliminate a redundant follow-up ``ttnn.copy``.
    """
    import ttnn
    from .device_optim import _concat_dim0_exact_f32, _safe_dealloc, transpose_exact_f32

    if not xs:
        return []
    if pow2 and len(xs) > 1:
        out_p: list = []
        off = 0
        for chunk in _pow2_chunks(xs):
            oh_chunk = None if out_handles is None else out_handles[off:off + len(chunk)]
            out_p.extend(_dev_batch_transpose_2d(
                chunk, fast_dtype=fast_dtype, pow2=False, grad_mode=grad_mode,
                out_handles=oh_chunk, in_bf16_out_f32=in_bf16_out_f32,
            ))
            off += len(chunk)
        return out_p
    m, n = int(xs[0].shape[0]), int(xs[0].shape[1])
    k = len(xs)
    # In tape_backward (no in-place out_handles), direct per-tensor bf16 transpose+typecast and
    # direct 1-op fp32 transpose avoid concat+slice DRAM round-trips (~1.75x faster traced).
    if out_handles is None and (in_bf16_out_f32 or grad_mode == "direct"):
        out_direct = []
        for x in xs:
            if in_bf16_out_f32:
                xt = ttnn.transpose(x, -2, -1)
                x32 = xt if xt.dtype == ttnn.float32 else ttnn.typecast(xt, ttnn.float32)
                if x32 is not xt:
                    ttnn.deallocate(xt)
                out_direct.append(x32)
            else:
                out_direct.append(_transpose_grad_f32(x, "direct"))
        return out_direct

    if k == 1 or ((m % 32 != 0) and (n % 32 != 0)):
        out_single = []
        for x in xs:
            if in_bf16_out_f32:
                xt = ttnn.transpose(x, -2, -1)
                x32 = xt if xt.dtype == ttnn.float32 else ttnn.typecast(xt, ttnn.float32)
                if x32 is not xt:
                    ttnn.deallocate(xt)
                out_single.append(x32)
            elif fast_dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
                x16 = x if x.dtype == ttnn.bfloat16 else ttnn.typecast(x, ttnn.bfloat16)
                xt = ttnn.transpose(x16, -2, -1)
                if x16 is not x:
                    ttnn.deallocate(x16)
                if fast_dtype == ttnn.bfloat8_b:
                    x8 = ttnn.typecast(xt, ttnn.bfloat8_b)
                    ttnn.deallocate(xt)
                    out_single.append(x8)
                else:
                    out_single.append(xt)
            elif grad_mode is not None:
                out_single.append(_transpose_grad_f32(x, grad_mode))
            else:
                out_single.append(_dev_transpose_2d(x))
        return out_single

    views = [ttnn.reshape(x, [1, m, n]) for x in xs]
    if in_bf16_out_f32:
        stacked = _dev_concat_f32(views, 0)
    else:
        stacked = _concat_dim0_exact_f32(views)
    for v, orig in zip(views, xs):
        _safe_dealloc(v, keep=orig)

    if in_bf16_out_f32:
        st_bf = ttnn.transpose(stacked, -2, -1)
        ttnn.deallocate(stacked)
        st = st_bf if st_bf.dtype == ttnn.float32 else ttnn.typecast(st_bf, ttnn.float32)
        if st is not st_bf:
            ttnn.deallocate(st_bf)
    elif fast_dtype in (ttnn.bfloat16, ttnn.bfloat8_b):
        s16 = stacked if stacked.dtype == ttnn.bfloat16 else ttnn.typecast(stacked, ttnn.bfloat16)
        if s16 is not stacked:
            ttnn.deallocate(stacked)
        st = ttnn.transpose(s16, -2, -1)
        ttnn.deallocate(s16)
        if fast_dtype == ttnn.bfloat8_b:
            s8 = ttnn.typecast(st, ttnn.bfloat8_b)
            ttnn.deallocate(st)
            st = s8
    elif grad_mode is not None:
        st = _transpose_grad_f32(stacked, grad_mode)
        ttnn.deallocate(stacked)
    else:
        from ..rfd4 import nontrunk_fused as _ntf
        if (
            _ntf.TRANSPOSE_F32_FUSED
            and stacked.dtype == ttnn.float32
            and stacked.layout == ttnn.TILE_LAYOUT
            and _ntf.is_real_device(stacked.device())
        ):
            st = _ntf.transpose_f32_exact(stacked)
        else:
            st = transpose_exact_f32(stacked)
        ttnn.deallocate(stacked)

    out = []
    for i in range(k):
        dst = None if out_handles is None else out_handles[i]
        wrote_direct = False
        if (
            dst is not None
            and dst.dtype == st.dtype
            and dst.memory_config() == st.memory_config()
            and n % 32 == 0
            and m % 32 == 0
            and tuple(int(d) for d in dst.shape) == (n, m)
            and tuple(int(d) for d in dst.padded_shape) == (n, m)
        ):
            dst_v = ttnn.reshape(dst, [1, n, m])
            try:
                same_buf = (dst_v is dst) or (dst_v.buffer_address() == dst.buffer_address())
            except Exception:
                same_buf = False
            if same_buf:
                ttnn.slice(st, [i, 0, 0], [i + 1, n, m], output_tensor=dst_v)
                _safe_dealloc(dst_v, keep=dst)
                out.append(dst)
                wrote_direct = True
            else:
                _safe_dealloc(dst_v, keep=dst)
        if not wrote_direct:
            sl = ttnn.slice(st, [i, 0, 0], [i + 1, n, m])
            r = ttnn.reshape(sl, [n, m])
            _safe_dealloc(sl, keep=r)
            out.append(r)
    ttnn.deallocate(st)
    return out


def _sum_dim1_batch3d_exact_f32(x3d):
    """Exact IEEE fp32 sum along dim 1 of 3-D ``[K, M, N]`` (``M % 32 == 0, N % 32 == 0``) -> ``[K, 1, N]``.

    Halves tile-aligned ``M`` via IEEE float32 ``ttnn.add`` down to ``<= 32`` rows (one tile),
    then sums the final single tile via split-bf16 HiFi4 ``[1, m] @ [K, m, N]`` (zero multi-tile
    L1 packer drift, ``~1e-7`` exact).
    """
    import ttnn
    from .device_optim import _ckc, _core_grid, _mm_cg, _ones_row_bf16, _split2_bf16

    k, m, n = (int(d) for d in x3d.shape)
    from ..rfd4 import nontrunk_fused as _ntf
    if (
        _ntf.SUM_DIM1_F32_FUSED
        and m >= 32
        and m % 32 == 0
        and n % 32 == 0
        and x3d.dtype == ttnn.float32
        and x3d.layout == ttnn.TILE_LAYOUT
        and _ntf.is_real_device(x3d.device())
    ):
        return _ntf.sum_dim1_batch3d_f32(x3d)
    cur = x3d
    owned = False
    while m >= 64:
        half = ((m // 32) // 2) * 32
        left = ttnn.slice(cur, [0, 0, 0], [k, half, n])
        right = ttnn.slice(cur, [0, half, 0], [k, 2 * half, n])
        s = ttnn.add(left, right)
        ttnn.deallocate(left)
        ttnn.deallocate(right)
        if 2 * half < m:
            tail = ttnn.slice(cur, [0, 2 * half, 0], [k, m, n])
            nxt = ttnn.concat([s, tail], dim=1)
            ttnn.deallocate(s)
            ttnn.deallocate(tail)
        else:
            nxt = s
        if owned:
            ttnn.deallocate(cur)
        cur, owned = nxt, True
        m = int(cur.shape[1])

    if m == 1:
        return cur if owned else _dev_clone_f32(cur)

    dev = cur.device()
    cg_kw = _mm_cg(_core_grid(dev))
    ckc = _ckc(ttnn.MathFidelity.HiFi4)
    ones = _ones_batch_row_bf16(k, m, dev)
    hi, lo = _split2_bf16(cur)
    if owned:
        ttnn.deallocate(cur)
    p0 = ttnn.matmul(ones, hi, dtype=ttnn.float32, compute_kernel_config=ckc, **cg_kw)
    p1 = ttnn.matmul(ones, lo, dtype=ttnn.float32, compute_kernel_config=ckc, **cg_kw)
    ttnn.deallocate(hi)
    ttnn.deallocate(lo)
    out = ttnn.add(p0, p1)
    ttnn.deallocate(p0)
    ttnn.deallocate(p1)
    return out


class _FoldNode:
    __slots__ = ("nid", "op", "inputs", "attrs", "shape")

    def __init__(self, nid: int, op: str, inputs: tuple[int, ...], attrs: dict, shape: tuple[int, ...]):
        self.nid = nid
        self.op = op
        self.inputs = inputs
        self.attrs = attrs
        self.shape = tuple(int(s) for s in shape)


class _OutputSpec:
    __slots__ = ("nid", "handle", "dtype", "layout", "memory_config", "shape", "sites")

    def __init__(self, nid: int, handle, dtype, layout, memory_config, shape: tuple[int, ...]):
        self.nid = nid
        self.handle = handle
        self.dtype = dtype
        self.layout = layout
        self.memory_config = memory_config
        self.shape = tuple(int(s) for s in shape)
        self.sites: list = []


class DeviceFolds:
    """Graph-compiled on-card weight folds: zero-PCIe ``tape_backward`` and ``refold``.

    Records the exact PyTorch aten fold DAG under ``with dfolds.recording() as leaves:``
    via ``TorchDispatchMode``, binds every uploaded device weight handle to its live
    model slot(s) via :meth:`bind`, then executes both fold VJP (:meth:`tape_backward`)
    and post-optimizer weight refresh (:meth:`refold`) 100% on device in float32.
    """

    def __init__(self, state: Mapping[str, torch.Tensor], device):
        self.device = device
        self.leaves = {
            k: v.detach().to(torch.float32).clone().requires_grad_(True)
            for k, v in state.items()
            if torch.is_tensor(v) and v.is_floating_point()
        }
        self.nodes: list[_FoldNode] = []
        self.leaf_nid: dict[str, int] = {}
        self.specs: list[_OutputSpec] = []
        self.sources: dict[int, tuple[object, torch.Tensor]] = {}
        self.consts: dict[int, object] = {}
        self._tuple_bindings: list = []
        self._bound = False
        self._bwd_plan_cache: dict[tuple[int, ...], tuple] = {}
        self._refold_plan = None

    def _add_node(self, op: str, inputs: tuple[int, ...], attrs: dict, shape: tuple[int, ...]) -> int:
        nid = len(self.nodes)
        self.nodes.append(_FoldNode(nid, op, inputs, attrs, shape))
        return nid

    @contextmanager
    def recording(self, device_pack: bool = False):
        """Record the fold DAG + device weight uploads while building the model."""
        import ttnn
        from torch.utils._python_dispatch import TorchDispatchMode
        from .. import tenstorrent as tt

        if getattr(tt, "_weight_cache", None) is not None:
            raise RuntimeError("DeviceFolds.recording under the shared weight cache: a cached tile has no fold source")

        self.nodes.clear()
        self.leaf_nid.clear()
        self.specs.clear()
        self.sources.clear()
        self.consts.clear()
        self._tuple_bindings.clear()
        self._bound = False
        self._bwd_plan_cache.clear()

        keepalive: list[torch.Tensor] = []
        node_of: dict[int, int] = {}
        zero_bufs: dict[int, tuple[int, tuple[int, ...]]] = {}
        zero_aliases: dict[int, set[int]] = {}
        slice_views: dict[int, tuple[int, int, int, int]] = {}
        scatter_writes: dict[int, list[tuple[int, int, int, int]]] = {}

        for name, leaf in self.leaves.items():
            nid = self._add_node("leaf", (), {"name": name}, tuple(leaf.shape))
            self.leaf_nid[name] = nid
            node_of[id(leaf)] = nid
            keepalive.append(leaf)

        def pin(t: torch.Tensor, nid: int):
            node_of[id(t)] = nid
            keepalive.append(t)

        def _norm_dim(dim: int, rank: int) -> int:
            return dim if dim >= 0 else rank + dim

        class _FoldTrace(TorchDispatchMode):
            def __torch_dispatch__(self, func, types, args=(), kwargs=None):
                kwargs = kwargs or {}
                out = func(*args, **kwargs)
                opname = str(func)

                if opname == "aten.zeros.default" and isinstance(out, torch.Tensor):
                    tid = id(out)
                    zero_bufs[tid] = (tid, tuple(int(s) for s in out.shape))
                    zero_aliases[tid] = {tid}
                    keepalive.append(out)
                    return out

                if opname in (
                    "aten.detach.default",
                    "aten.alias.default",
                    "aten._to_copy.default",
                    "aten.to.dtype",
                    "aten.to.dtype_layout",
                    "aten.contiguous.default",
                ):
                    x = args[0]
                    if isinstance(x, torch.Tensor) and isinstance(out, torch.Tensor):
                        if id(x) in node_of:
                            pin(out, node_of[id(x)])
                        if id(x) in zero_bufs:
                            rtid, rshape = zero_bufs[id(x)]
                            zero_bufs[id(out)] = (rtid, rshape)
                            zero_aliases[rtid].add(id(out))
                            keepalive.append(out)
                    return out

                if opname == "aten.clone.default":
                    x = args[0]
                    if isinstance(x, torch.Tensor) and id(x) in node_of and isinstance(out, torch.Tensor):
                        nid = outer._add_node("clone", (node_of[id(x)],), {}, tuple(out.shape))
                        pin(out, nid)
                    return out

                if opname == "aten.t.default":
                    x = args[0]
                    if isinstance(x, torch.Tensor) and id(x) in node_of and isinstance(out, torch.Tensor):
                        nid = outer._add_node("t", (node_of[id(x)],), {}, tuple(out.shape))
                        pin(out, nid)
                    return out

                if opname == "aten.slice.Tensor":
                    x = args[0]
                    dim = _norm_dim(int(args[1]) if len(args) > 1 else 0, x.dim())
                    dim_sz = int(x.shape[dim])
                    raw_start = args[2] if len(args) > 2 else None
                    raw_end = args[3] if len(args) > 3 else None
                    step = int(args[4]) if len(args) > 4 else 1
                    start = 0 if raw_start is None else int(raw_start)
                    if start < 0:
                        start = max(0, dim_sz + start)
                    end = dim_sz if raw_end is None else int(raw_end)
                    if end < 0:
                        end = max(0, dim_sz + end)
                    end = min(end, dim_sz)
                    if isinstance(x, torch.Tensor) and isinstance(out, torch.Tensor):
                        if id(x) in zero_bufs:
                            rtid, _ = zero_bufs[id(x)]
                            slice_views[id(out)] = (rtid, dim, start, end)
                            keepalive.append(out)
                        elif id(x) in node_of:
                            if step != 1:
                                raise NotImplementedError(f"DeviceFolds: slice step={step} != 1")
                            if start == 0 and end == dim_sz:
                                pin(out, node_of[id(x)])
                            else:
                                nid = outer._add_node(
                                    "slice", (node_of[id(x)],),
                                    {"dim": dim, "start": start, "end": end},
                                    tuple(out.shape),
                                )
                                pin(out, nid)
                    return out

                if opname == "aten.copy_.default":
                    dst, src = args[0], args[1]
                    if (isinstance(dst, torch.Tensor) and isinstance(src, torch.Tensor)
                            and id(dst) in slice_views and id(src) in node_of):
                        rtid, dim, start, end = slice_views[id(dst)]
                        writes = scatter_writes.setdefault(rtid, [])
                        writes.append((dim, start, end, node_of[id(src)]))
                        _, shape = zero_bufs[rtid]
                        nid = outer._add_node(
                            "scatter_slices",
                            tuple(w[3] for w in writes),
                            {"shape": shape, "writes": list(writes)},
                            shape,
                        )
                        for atid in zero_aliases[rtid]:
                            node_of[atid] = nid
                    return out

                if opname == "aten.cat.default":
                    xs = args[0]
                    dim = _norm_dim(int(args[1]) if len(args) > 1 else 0, out.dim())
                    if any(isinstance(t, torch.Tensor) and id(t) in node_of for t in xs):
                        in_nids = []
                        for t in xs:
                            if id(t) not in node_of:
                                raise NotImplementedError(
                                    f"DeviceFolds: cat mixing tracked and untracked tensors ({tuple(t.shape)})")
                            in_nids.append(node_of[id(t)])
                        nid = outer._add_node("cat", tuple(in_nids), {"dim": dim}, tuple(out.shape))
                        pin(out, nid)
                    return out

                if opname in ("aten.mul.Tensor", "aten.mul.Scalar"):
                    a, b = args[0], args[1]
                    a_tr = isinstance(a, torch.Tensor) and id(a) in node_of
                    b_tr = isinstance(b, torch.Tensor) and id(b) in node_of
                    if a_tr and b_tr:
                        nid = outer._add_node("mul", (node_of[id(a)], node_of[id(b)]), {}, tuple(out.shape))
                        pin(out, nid)
                    elif a_tr:
                        if isinstance(b, torch.Tensor):
                            if b.numel() != 1:
                                raise NotImplementedError(f"DeviceFolds: non-scalar const mul {tuple(b.shape)}")
                            sc = float(b.detach().item())
                        else:
                            sc = float(b)
                        nid = outer._add_node("mul_scalar", (node_of[id(a)],), {"scalar": sc}, tuple(out.shape))
                        pin(out, nid)
                    elif b_tr:
                        if isinstance(a, torch.Tensor):
                            if a.numel() != 1:
                                raise NotImplementedError(f"DeviceFolds: non-scalar const mul {tuple(a.shape)}")
                            sc = float(a.detach().item())
                        else:
                            sc = float(a)
                        nid = outer._add_node("mul_scalar", (node_of[id(b)],), {"scalar": sc}, tuple(out.shape))
                        pin(out, nid)
                    return out

                if opname in ("aten.view.default", "aten.reshape.default", "aten._unsafe_view.default",
                              "aten.unsqueeze.default"):
                    x = args[0]
                    if isinstance(x, torch.Tensor) and id(x) in node_of and isinstance(out, torch.Tensor):
                        nid = outer._add_node(
                            "view", (node_of[id(x)],), {"shape": tuple(int(s) for s in out.shape)},
                            tuple(out.shape),
                        )
                        pin(out, nid)
                    return out

                if opname == "aten.expand.default":
                    x = args[0]
                    if isinstance(x, torch.Tensor) and id(x) in node_of and isinstance(out, torch.Tensor):
                        nid = outer._add_node(
                            "expand", (node_of[id(x)],), {"shape": tuple(int(s) for s in out.shape)},
                            tuple(out.shape),
                        )
                        pin(out, nid)
                    return out

                def _any_tracked(v):
                    if isinstance(v, torch.Tensor):
                        return id(v) in node_of
                    if isinstance(v, (list, tuple)):
                        return any(_any_tracked(u) for u in v)
                    return False

                if isinstance(out, torch.Tensor) and _any_tracked(args):
                    if opname not in (
                        "aten.zeros_like.default",
                        "aten.ones_like.default",
                        "aten.empty_like.default",
                        "aten.new_zeros.default",
                    ):
                        raise NotImplementedError(
                            f"DeviceFolds: unsupported tracked fold op {opname} -> shape {tuple(out.shape)}")
                return out

        outer = self
        real = ttnn.from_torch

        def upload(x, *a, **k):
            if (not a and k.get("dtype") == ttnn.bfloat16 and k.get("layout") == ttnn.TILE_LAYOUT
                    and k.get("device") is not None and x.dim() >= 2
                    and x.shape[-1] % 32 == 0 and x.shape[-2] % 32 == 0):
                r = real(x.to(torch.bfloat16), **{**k, "layout": ttnn.ROW_MAJOR_LAYOUT})
                t = ttnn.to_layout(r, ttnn.TILE_LAYOUT, memory_config=k.get("memory_config"))
                ttnn.deallocate(r)
                return t
            if not (device_pack and not a and k.get("dtype") == ttnn.bfloat8_b
                    and k.get("device") is not None and k.get("layout") == ttnn.TILE_LAYOUT):
                return real(x, *a, **k)
            t32 = real(x.to(torch.float32), **{**k, "dtype": ttnn.float32})
            t = ttnn.typecast(t32, ttnn.bfloat8_b)
            ttnn.deallocate(t32)
            return t

        def rec(x, *a, **k):
            if not torch.is_tensor(x):
                return real(x, *a, **k)
            nid = node_of.get(id(x))
            t = upload(x.detach(), *a, **k)
            if nid is not None:
                self.sources[id(t)] = (t, x)
                spec = _OutputSpec(
                    nid=nid,
                    handle=t,
                    dtype=k.get("dtype", t.dtype),
                    layout=k.get("layout", t.layout),
                    memory_config=k.get("memory_config", None),
                    shape=tuple(int(s) for s in x.shape),
                )
                self.specs.append(spec)
            elif x.requires_grad:
                raise RuntimeError(
                    f"DeviceFolds: uploaded tensor with requires_grad=True was not tracked in fold DAG "
                    f"(shape={tuple(x.shape)}, grad_fn={x.grad_fn})")
            else:
                self.consts[id(t)] = t
            return t

        ttnn.from_torch = rec
        try:
            with _FoldTrace():
                yield dict(self.leaves)
        finally:
            ttnn.from_torch = real
            keepalive.clear()

    def unreached(self) -> list[str]:
        """Upstream leaves no recorded device weight spec depends on."""
        needed: set[int] = set()
        stack = [s.nid for s in self.specs]
        while stack:
            nid = stack.pop()
            if nid in needed:
                continue
            needed.add(nid)
            stack.extend(self.nodes[nid].inputs)
        return sorted(name for name, lid in self.leaf_nid.items() if lid not in needed)

    def bind(self, *roots, tensor_types=None) -> int:
        """Bind every recorded device handle to its live slot(s) on ``roots``."""
        import ttnn

        t_types = (ttnn.Tensor,) if tensor_types is None else tensor_types
        spec_by_id = {id(s.handle): s for s in self.specs}
        for s in self.specs:
            s.sites.clear()
        self._tuple_bindings.clear()
        self._refold_plan = None

        tuple_owners: dict[int, tuple[object, object, str, tuple]] = {}
        tuple_members: dict[int, list[tuple[int, _OutputSpec]]] = {}
        seen: set[int] = set()

        def walk(obj, parent=None, pkey=None, pkind=None, depth: int = 0):
            if depth > 14 or id(obj) in seen:
                return
            if isinstance(obj, t_types):
                spec = spec_by_id.get(id(obj))
                if spec is not None:
                    if pkind == "tuple":
                        tuple_members.setdefault(id(parent), []).append((pkey, spec))
                    else:
                        spec.sites.append((pkind, parent, pkey))
                return
            seen.add(id(obj))
            if isinstance(obj, list):
                for i, v in enumerate(obj):
                    walk(v, obj, i, "list", depth + 1)
            elif isinstance(obj, tuple):
                tuple_owners[id(obj)] = (parent, pkey, pkind, obj)
                for i, v in enumerate(obj):
                    walk(v, obj, i, "tuple", depth + 1)
            elif isinstance(obj, dict):
                for k, v in obj.items():
                    walk(v, obj, k, "dict", depth + 1)
            elif hasattr(obj, "__dict__") and not isinstance(obj, (torch.Tensor, type)):
                for k, v in vars(obj).items():
                    if k in ("weights", "state_dict", "leaves", "sources", "consts"):
                        continue
                    walk(v, obj, k, "attr", depth + 1)

        for r in roots:
            walk(r)

        for tid, members in tuple_members.items():
            parent, pkey, pkind, orig = tuple_owners[tid]
            if pkind not in ("attr", "list", "dict"):
                raise RuntimeError(f"DeviceFolds.bind: nested tuple weight container unsupported ({pkind})")
            tb = {
                "parent": parent,
                "pkey": pkey,
                "pkind": pkind,
                "items": list(orig),
                "members": members,
            }
            self._tuple_bindings.append(tb)
            for idx, spec in members:
                spec.sites.append(("tuple_slot", tb, idx))

        missing = [s for s in self.specs if not s.sites]
        if missing:
            raise RuntimeError(
                f"DeviceFolds.bind: {len(missing)}/{len(self.specs)} recorded handles unreachable from roots "
                f"(first shape={missing[0].shape}, dtype={missing[0].dtype})")
        self._bound = True
        return len(self.specs)

    def _eval_node(self, node: _FoldNode, vals: dict[int, object], dev_masters: Mapping[str, object]):
        import ttnn

        op = node.op
        if op == "leaf":
            return dev_masters[node.attrs["name"]]
        if op == "clone":
            return _dev_clone_f32(vals[node.inputs[0]])
        if op == "t":
            return _dev_transpose_2d(vals[node.inputs[0]])
        if op == "slice":
            return _dev_slice_f32(
                vals[node.inputs[0]], node.attrs["dim"], node.attrs["start"], node.attrs["end"])
        if op == "cat":
            return _dev_concat_f32([vals[i] for i in node.inputs], node.attrs["dim"])
        if op == "mul_scalar":
            return ttnn.multiply(vals[node.inputs[0]], float(node.attrs["scalar"]))
        if op == "mul":
            return _dev_mul_f32(vals[node.inputs[0]], vals[node.inputs[1]], node.shape)
        if op == "view":
            return _dev_reshape_f32(vals[node.inputs[0]], node.attrs["shape"])
        if op == "expand":
            return _dev_expand_f32(vals[node.inputs[0]], node.attrs["shape"])
        if op == "scatter_slices":
            shape = node.attrs["shape"]
            writes = sorted(node.attrs["writes"], key=lambda w: w[1])
            dim = writes[0][0]
            assert all(w[0] == dim for w in writes), "scatter_slices across multiple dims unsupported"
            parts = []
            owned_zeros = []
            cur = 0
            for _d, start, end, src_nid in writes:
                if start > cur:
                    zshape = list(shape)
                    zshape[dim] = start - cur
                    z = _dev_zeros_f32(tuple(zshape), self.device)
                    parts.append(z)
                    owned_zeros.append(z)
                parts.append(vals[src_nid])
                cur = end
            if cur < shape[dim]:
                zshape = list(shape)
                zshape[dim] = shape[dim] - cur
                z = _dev_zeros_f32(tuple(zshape), self.device)
                parts.append(z)
                owned_zeros.append(z)
            out = _dev_concat_f32(parts, dim)
            for z in owned_zeros:
                ttnn.deallocate(z)
            return out
        raise NotImplementedError(f"DeviceFolds._eval_node: unknown op {op}")

    def _eval_batch_muls(self, mul_nids: list[int], vals: dict[int, object]) -> None:
        """Batch same-shape 2-D ``(M, N) * (N,)/(1, N)`` and ``(M, N) * (M, 1)`` ``mul`` nodes."""
        import ttnn
        from .device_optim import _concat_dim0_exact_f32, _safe_dealloc

        groups: dict[tuple, list[tuple[int, int, int]]] = {}
        col_groups: dict[tuple, list[tuple[int, int, int]]] = {}
        fallback: list[int] = []
        for nid in mul_nids:
            node = self.nodes[nid]
            aid, bid = node.inputs
            ash, bsh, osh = self.nodes[aid].shape, self.nodes[bid].shape, node.shape
            if len(osh) == 2 and osh[0] % 32 == 0 and osh[1] % 32 == 0:
                m, n = osh
                if ash == (m, n) and bsh in ((n,), (1, n)):
                    groups.setdefault((m, n), []).append((nid, aid, bid))
                    continue
                if bsh == (m, n) and ash in ((n,), (1, n)):
                    groups.setdefault((m, n), []).append((nid, bid, aid))
                    continue
            elif len(osh) == 2 and osh[0] % 32 == 0 and osh[1] % 32 != 0:
                m, n = osh
                if ash == (m, n) and bsh == (m, 1):
                    col_groups.setdefault((m, n), []).append((nid, aid, bid))
                    continue
                if bsh == (m, n) and ash == (m, 1):
                    col_groups.setdefault((m, n), []).append((nid, bid, aid))
                    continue
            fallback.append(nid)

        for (m, n), items in groups.items():
            if len(items) < 2:
                for nid, _, _ in items:
                    fallback.append(nid)
                continue
            k = len(items)
            a_views, b_views = [], []
            for _nid, fid, vid in items:
                a_views.append(ttnn.reshape(vals[fid], [1, m, n]))
                b_views.append(ttnn.reshape(vals[vid], [1, 1, n]))
            a_b = _concat_dim0_exact_f32(a_views)
            b_b = _concat_dim0_exact_f32(b_views)
            for v, (_nid, fid, _vid) in zip(a_views, items):
                _safe_dealloc(v, keep=vals[fid])
            for v, (_nid, _fid, vid) in zip(b_views, items):
                _safe_dealloc(v, keep=vals[vid])
            p_b = ttnn.multiply(a_b, b_b)
            ttnn.deallocate(a_b)
            ttnn.deallocate(b_b)
            for i, (nid, _, _) in enumerate(items):
                sl = ttnn.slice(p_b, [i, 0, 0], [i + 1, m, n])
                r = ttnn.reshape(sl, [m, n])
                _safe_dealloc(sl, keep=r)
                vals[nid] = r
            ttnn.deallocate(p_b)

        for (m, n), items in col_groups.items():
            if len(items) < 2:
                for nid, _, _ in items:
                    fallback.append(nid)
                continue
            a_views, b_views = [], []
            for _nid, fid, vid in items:
                a_views.append(ttnn.reshape(vals[fid], [1, m, n]))
                b_views.append(ttnn.reshape(vals[vid], [1, m, 1]))
            a_b = _concat_dim0_exact_f32(a_views)
            b_b = _concat_dim0_exact_f32(b_views)
            for v, (_nid, fid, _vid) in zip(a_views, items):
                _safe_dealloc(v, keep=vals[fid])
            for v, (_nid, _fid, vid) in zip(b_views, items):
                _safe_dealloc(v, keep=vals[vid])
            at_b = _dev_transpose_2d(a_b)
            ttnn.deallocate(a_b)
            bt_b = _dev_transpose_2d(b_b)
            ttnn.deallocate(b_b)
            pt_b = ttnn.multiply(at_b, bt_b)
            ttnn.deallocate(at_b)
            ttnn.deallocate(bt_b)
            p_b = _dev_transpose_2d(pt_b)
            ttnn.deallocate(pt_b)
            for i, (nid, _, _) in enumerate(items):
                sl = ttnn.slice(p_b, [i, 0, 0], [i + 1, m, n])
                r = ttnn.reshape(sl, [m, n])
                _safe_dealloc(sl, keep=r)
                vals[nid] = r
            ttnn.deallocate(p_b)

        for nid in fallback:
            node = self.nodes[nid]
            vals[nid] = _dev_mul_f32(vals[node.inputs[0]], vals[node.inputs[1]], node.shape)

    def refold(self, dev_masters: Mapping[str, object], *, on_refold=None, in_place: bool = False) -> None:
        """Recompute every bound serving weight on card from ``dev_masters`` (0 PCIe bytes).

        When ``in_place=True``, copies each recomputed weight directly into its existing
        ``spec.handle`` buffer (preserving buffer addresses and registered ``ag.parameter``
        leaves across steps so ``MeshTrace`` captures stay valid).
        """
        import ttnn
        from .. import autograd as ag

        if not self._bound:
            raise RuntimeError("DeviceFolds.refold called before bind()")

        if not in_place:
            ag.release_pins()
            ag.forget_parameters()

        from .device_optim import _concat_dim0_exact_f32, _safe_dealloc

        plan = self._refold_plan
        if plan is None:
            needed: set[int] = set()
            stack = [s.nid for s in self.specs]
            while stack:
                nid = stack.pop()
                if nid in needed:
                    continue
                needed.add(nid)
                stack.extend(self.nodes[nid].inputs)

            op_consumers: dict[int, int] = {nid: 0 for nid in needed}
            base_rem: dict[int, int] = {nid: 0 for nid in needed}
            for nid in needed:
                for inp in self.nodes[nid].inputs:
                    base_rem[inp] += 1
                    op_consumers[inp] += 1
            specs_by_nid: dict[int, list[_OutputSpec]] = {}
            for spec in self.specs:
                specs_by_nid.setdefault(spec.nid, []).append(spec)
                base_rem[spec.nid] += 1

            # Compute forward topological depth so independent same-shape ops execute in batches.
            depth_of: dict[int, int] = {}
            by_level: dict[int, list[int]] = {}
            for nid in sorted(needed):
                inps = self.nodes[nid].inputs
                lv = 0 if not inps else 1 + max(depth_of[i] for i in inps)
                depth_of[nid] = lv
                by_level.setdefault(lv, []).append(nid)

            # Propagate pure-bf16 consumer property backwards through lossless data-movement ops
            # (t/slice/view/cat/clone/expand) so 2-D transposes feeding only bf16 serving weights
            # avoid the 3-part fp32 transpose decomposition while staying 100% bit-exact.
            _consumers_of: dict[int, list[int]] = {nid: [] for nid in needed}
            for nid in needed:
                for inp in self.nodes[nid].inputs:
                    _consumers_of[inp].append(nid)
            _LOSSLESS_OPS = frozenset({"t", "slice", "view", "cat", "clone", "expand"})
            pure_bf16: dict[int, bool] = {}
            for lv in sorted(by_level, reverse=True):
                for nid in by_level[lv]:
                    ok = True
                    if nid in specs_by_nid:
                        if not all(sp.dtype == ttnn.bfloat16 for sp in specs_by_nid[nid]):
                            ok = False
                    if ok:
                        for c_nid in _consumers_of[nid]:
                            if self.nodes[c_nid].op not in _LOSSLESS_OPS or not pure_bf16.get(c_nid, False):
                                ok = False
                                break
                    pure_bf16[nid] = ok

            # Detect fusable 2-D tile-aligned `cat(slice(p, ...), ...)` groups (e.g. 14x TriangleMultiplication
            # 64-col interleaves: 224 slices + 14 cats -> 2 stacks + 16 slices + 1 cat + 14 direct slices).
            fused_cat_groups: dict[int, list[tuple[tuple, list[int], list[list[int]], list[tuple[int, int, int]]]]] = {}
            fused_cat_nids: set[int] = set()
            fused_slice_nids: set[int] = set()
            fused_cat_parent_reads: dict[int, list[int]] = {}
            for lv, level_nids_raw in by_level.items():
                cand: dict[tuple, list[tuple[int, list[int], list[tuple[int, int, int]]]]] = {}
                for nid in level_nids_raw:
                    node = self.nodes[nid]
                    if node.op != "cat" or len(node.shape) != 2 or node.attrs["dim"] != 1:
                        continue
                    if node.shape[0] % 32 != 0 or node.shape[1] % 32 != 0 or len(node.inputs) < 2:
                        continue
                    ok = True
                    parents: list[int] = []
                    parent_idx: dict[int, int] = {}
                    pattern: list[tuple[int, int, int]] = []
                    parent_shapes: list[tuple[int, ...]] = []
                    for inp in node.inputs:
                        sn = self.nodes[inp]
                        if (
                            sn.op != "slice"
                            or op_consumers[inp] != 1
                            or inp in specs_by_nid
                            or sn.attrs["dim"] != 1
                            or len(sn.shape) != 2
                            or sn.attrs["start"] % 32 != 0
                            or sn.attrs["end"] % 32 != 0
                        ):
                            ok = False
                            break
                        pid = sn.inputs[0]
                        if pid not in parent_idx:
                            parent_idx[pid] = len(parents)
                            parents.append(pid)
                            parent_shapes.append(self.nodes[pid].shape)
                        pattern.append((parent_idx[pid], int(sn.attrs["start"]), int(sn.attrs["end"])))
                    if not ok:
                        continue
                    key = (node.shape, tuple(parent_shapes), tuple(pattern))
                    cand.setdefault(key, []).append((nid, parents, pattern))
                for key, items in cand.items():
                    if len(items) < 2:
                        continue
                    cnids = [it[0] for it in items]
                    plist = [it[1] for it in items]
                    pat = items[0][2]
                    fused_cat_groups.setdefault(lv, []).append((key, cnids, plist, pat))
                    for cnid in cnids:
                        fused_cat_nids.add(cnid)
                        preads: list[int] = []
                        for snid in self.nodes[cnid].inputs:
                            fused_slice_nids.add(snid)
                            preads.append(self.nodes[snid].inputs[0])
                        fused_cat_parent_reads[cnid] = preads

            levels_plan = []
            for lv in sorted(by_level):
                level_nids = [nid for nid in by_level[lv] if nid not in fused_slice_nids]
                t_groups: dict[tuple, list[int]] = {}
                v_col_grp: dict[tuple, list[int]] = {}
                nonaligned_cat_grp: dict[tuple, list[int]] = {}
                mul_nids: list[int] = []
                other_nids: list[int] = []

                for nid in level_nids:
                    if nid in fused_cat_nids:
                        continue
                    node = self.nodes[nid]
                    if node.op == "t" and len(node.shape) == 2:
                        in_shp = self.nodes[node.inputs[0]].shape
                        fast_dt = None
                        if op_consumers[nid] == 0 and nid in specs_by_nid:
                            dts = {sp.dtype for sp in specs_by_nid[nid]}
                            if len(dts) == 1:
                                dt0 = next(iter(dts))
                                if dt0 in (ttnn.bfloat16, ttnn.bfloat8_b):
                                    fast_dt = dt0
                        elif pure_bf16.get(nid, False):
                            fast_dt = ttnn.bfloat16
                        t_groups.setdefault((in_shp, fast_dt), []).append(nid)
                    elif (
                        node.op == "view"
                        and len(node.shape) == 2
                        and node.shape[1] == 1
                        and node.shape[0] % 32 == 0
                        and self.nodes[node.inputs[0]].shape == (node.shape[0],)
                    ):
                        fast_dt = ttnn.bfloat16 if pure_bf16.get(nid, False) else None
                        v_col_grp.setdefault((node.shape[0], fast_dt), []).append(nid)
                    elif (
                        node.op == "cat"
                        and len(node.shape) == 2
                        and node.attrs["dim"] == 1
                        and node.shape[0] % 32 == 0
                        and len(node.inputs) >= 2
                        and any(self.nodes[i].shape[1] % 32 != 0 for i in node.inputs)
                        and len({self.nodes[i].shape for i in node.inputs}) == 1
                    ):
                        in0_shp = self.nodes[node.inputs[0]].shape
                        fast_dt = ttnn.bfloat16 if pure_bf16.get(nid, False) else None
                        nonaligned_cat_grp.setdefault((in0_shp, len(node.inputs), fast_dt), []).append(nid)
                    elif node.op == "mul":
                        mul_nids.append(nid)
                    else:
                        other_nids.append(nid)

                for key in list(v_col_grp):
                    if len(v_col_grp[key]) < 2:
                        other_nids.extend(v_col_grp.pop(key))
                for key in list(nonaligned_cat_grp):
                    if len(nonaligned_cat_grp[key]) < 2:
                        other_nids.extend(nonaligned_cat_grp.pop(key))

                levels_plan.append((
                    lv, level_nids, t_groups, v_col_grp, nonaligned_cat_grp,
                    fused_cat_groups.get(lv, ()), mul_nids, other_nids,
                ))

            plan = (
                op_consumers, base_rem, specs_by_nid, levels_plan,
                fused_cat_nids, fused_cat_parent_reads,
            )
            self._refold_plan = plan
        else:
            (
                op_consumers, base_rem, specs_by_nid, levels_plan,
                fused_cat_nids, fused_cat_parent_reads,
            ) = plan

        rem: dict[int, int] = dict(base_rem)
        vals: dict[int, object] = {}
        owned_val: set[int] = set()

        def _direct_spec_handle(nid: int, expect_dtype=None):
            if not in_place or op_consumers[nid] != 0 or nid not in specs_by_nid:
                return None
            sp_list = specs_by_nid[nid]
            if len(sp_list) != 1:
                return None
            sp = sp_list[0]
            if expect_dtype is not None and sp.dtype != expect_dtype:
                return None
            if sp.memory_config is not None and sp.handle.memory_config() != sp.memory_config:
                return None
            return sp.handle

        for _lv, level_nids, t_groups, v_col_grp, nonaligned_cat_grp, lv_fused_cats, mul_nids, other_nids in levels_plan:
            for (_in_shp, fast_dt), nids in t_groups.items():
                xs = [vals[self.nodes[nid].inputs[0]] for nid in nids]
                exp_dt = fast_dt if fast_dt is not None else ttnn.float32
                ohs = [_direct_spec_handle(nid, exp_dt) for nid in nids]
                outs = _dev_batch_transpose_2d(xs, fast_dtype=fast_dt, out_handles=ohs)
                for nid, out_t, oh in zip(nids, outs, ohs):
                    vals[nid] = out_t
                    if out_t is not oh:
                        owned_val.add(nid)

            for (m_dim, fast_dt), nids in v_col_grp.items():
                rows = [ttnn.reshape(vals[self.nodes[nid].inputs[0]], [1, m_dim]) for nid in nids]
                cols = _dev_batch_transpose_2d(rows, fast_dtype=fast_dt)
                for r, nid in zip(rows, nids):
                    _safe_dealloc(r, keep=vals[self.nodes[nid].inputs[0]])
                for nid, out_t in zip(nids, cols):
                    vals[nid] = out_t
                    owned_val.add(nid)

            for (_in0_shp, n_in, fast_dt), nids in nonaligned_cat_grp.items():
                flat_in = [vals[inp] for nid in nids for inp in self.nodes[nid].inputs]
                trans_in = _dev_batch_transpose_2d(flat_in, fast_dtype=fast_dt)
                catted = []
                for gi in range(len(nids)):
                    chunk = trans_in[gi * n_in:(gi + 1) * n_in]
                    catted.append(_dev_concat_f32(chunk, 0))
                    for t_i in chunk:
                        ttnn.deallocate(t_i)
                exp_dt = fast_dt if fast_dt is not None else ttnn.float32
                ohs = [_direct_spec_handle(nid, exp_dt) for nid in nids]
                outs = _dev_batch_transpose_2d(catted, fast_dtype=fast_dt, out_handles=ohs)
                for c_i in catted:
                    ttnn.deallocate(c_i)
                for nid, out_t, oh in zip(nids, outs, ohs):
                    vals[nid] = out_t
                    if out_t is not oh:
                        owned_val.add(nid)

            for (osh, pshapes, _pat_key), cnids, plist, pat in lv_fused_cats:
                k = len(cnids)
                m, n_out = osh
                n_parents = len(pshapes)
                p_stacked = []
                for pi in range(n_parents):
                    pm, pn = pshapes[pi]
                    p_xs = [vals[plist[ci][pi]] for ci in range(k)]
                    p_views = [ttnn.reshape(x, [1, pm, pn]) for x in p_xs]
                    p_st = _concat_dim0_exact_f32(p_views)
                    for v, orig in zip(p_views, p_xs):
                        _safe_dealloc(v, keep=orig)
                    p_stacked.append(p_st)
                pieces = []
                for p_slot, s0, s1 in pat:
                    pieces.append(ttnn.slice(p_stacked[p_slot], [0, 0, s0], [k, m, s1]))
                for p_st in p_stacked:
                    ttnn.deallocate(p_st)
                cat_st = ttnn.concat(pieces, dim=2)
                for pc in pieces:
                    ttnn.deallocate(pc)
                for ci, cnid in enumerate(cnids):
                    dst = _direct_spec_handle(cnid, cat_st.dtype)
                    wrote_direct = False
                    if (
                        dst is not None
                        and dst.memory_config() == cat_st.memory_config()
                        and tuple(int(d) for d in dst.shape) == (m, n_out)
                    ):
                        dst_v = ttnn.reshape(dst, [1, m, n_out])
                        try:
                            same_buf = (dst_v is dst) or (dst_v.buffer_address() == dst.buffer_address())
                        except Exception:
                            same_buf = False
                        if same_buf:
                            ttnn.slice(cat_st, [ci, 0, 0], [ci + 1, m, n_out], output_tensor=dst_v)
                            _safe_dealloc(dst_v, keep=dst)
                            vals[cnid] = dst
                            wrote_direct = True
                        else:
                            _safe_dealloc(dst_v, keep=dst)
                    if not wrote_direct:
                        sl = ttnn.slice(cat_st, [ci, 0, 0], [ci + 1, m, n_out])
                        r = ttnn.reshape(sl, [m, n_out])
                        _safe_dealloc(sl, keep=r)
                        vals[cnid] = r
                        owned_val.add(cnid)
                ttnn.deallocate(cat_st)

            if mul_nids:
                self._eval_batch_muls(mul_nids, vals)
                for nid in mul_nids:
                    owned_val.add(nid)

            for nid in other_nids:
                node = self.nodes[nid]
                if node.op == "clone" and in_place and op_consumers[nid] == 0:
                    vals[nid] = vals[node.inputs[0]]
                    continue
                if node.op == "slice" and in_place and op_consumers[nid] == 0:
                    src = vals[node.inputs[0]]
                    dst = _direct_spec_handle(nid, src.dtype)
                    if dst is not None and dst.memory_config() == src.memory_config():
                        shp = tuple(int(s) for s in src.shape)
                        rank = len(shp)
                        d = node.attrs["dim"] if node.attrs["dim"] >= 0 else rank + node.attrs["dim"]
                        st_i, en_i = int(node.attrs["start"]), int(node.attrs["end"])
                        if (
                            rank >= 2
                            and shp[-1] % 32 == 0
                            and shp[-2] % 32 == 0
                            and _is_aligned_for_tile(shp, d, st_i, en_i)
                        ):
                            beg = [0] * rank
                            fin = list(shp)
                            beg[d] = st_i
                            fin[d] = en_i
                            if tuple(int(x) for x in dst.padded_shape) == tuple(fin[k] - beg[k] for k in range(rank)):
                                ttnn.slice(src, beg, fin, output_tensor=dst)
                                vals[nid] = dst
                                continue
                vals[nid] = self._eval_node(node, vals, dev_masters)
                if node.op != "leaf":
                    owned_val.add(nid)

            # Bind output specs produced at this level before releasing level inputs
            # (so zero-op clone aliases remain live through spec copy/typecast).
            for nid in level_nids:
                if nid not in specs_by_nid:
                    continue
                v = vals[nid]
                sp_list = specs_by_nid[nid]
                for spec in sp_list:
                    rem[nid] -= 1
                    if (
                        in_place
                        and (spec.memory_config is None or spec.handle.memory_config() == spec.memory_config)
                        and v.memory_config() == spec.handle.memory_config()
                    ):
                        if v.dtype == spec.dtype:
                            if v is not spec.handle:
                                ttnn.copy(v, spec.handle)
                        else:
                            ttnn.typecast(v, spec.dtype, output_tensor=spec.handle)
                        continue
                    if v.dtype == spec.dtype and rem[nid] == 0 and nid in owned_val:
                        new_h = vals.pop(nid)
                        owned_val.discard(nid)
                    elif v.dtype == spec.dtype:
                        new_h = ttnn.clone(v)
                    else:
                        new_h = ttnn.typecast(v, spec.dtype)
                    if spec.memory_config is not None:
                        cur_mc = new_h.memory_config()
                        if cur_mc != spec.memory_config:
                            moved = ttnn.to_memory_config(new_h, spec.memory_config)
                            ttnn.deallocate(new_h)
                            new_h = moved
                    if in_place:
                        if new_h is not spec.handle:
                            ttnn.copy(new_h, spec.handle)
                            ttnn.deallocate(new_h)
                    else:
                        old_h = spec.handle
                        spec.handle = new_h
                        for kind, owner, key in spec.sites:
                            if kind == "attr":
                                setattr(owner, key, new_h)
                            elif kind in ("list", "dict"):
                                owner[key] = new_h
                            elif kind == "tuple_slot":
                                owner["items"][key] = new_h
                        ttnn.deallocate(old_h)
                        ag.parameter(new_h)
                if rem[nid] == 0 and nid in owned_val:
                    ttnn.deallocate(vals.pop(nid))
                    owned_val.discard(nid)

            # Release inputs whose remaining consumer count hit 0.
            for nid in level_nids:
                inps_to_dec = fused_cat_parent_reads[nid] if nid in fused_cat_nids else self.nodes[nid].inputs
                for inp in inps_to_dec:
                    rem[inp] -= 1
                    if rem[inp] == 0 and inp in owned_val:
                        ttnn.deallocate(vals.pop(inp))
                        owned_val.discard(inp)

        if not in_place:
            for tb in self._tuple_bindings:
                new_tup = tuple(tb["items"])
                p, k, pk = tb["parent"], tb["pkey"], tb["pkind"]
                if pk == "attr":
                    setattr(p, k, new_tup)
                else:
                    p[k] = new_tup

            self.sources = {id(s.handle): (s.handle, None) for s in self.specs}

        if on_refold is not None:
            on_refold(dev_masters)

    def tape_backward(self, dev_masters: Mapping[str, object]) -> tuple[dict[str, object], list]:
        """Reverse-mode fold VJP on card from taped weight gradients (0 PCIe bytes).

        Consumes and frees every taped ``leaf.grad``. Returns ``(dev_grads, idle_handles)``
        where ``dev_grads`` maps upstream leaf name -> fp32 ``ttnn.Tensor`` on card.
        """
        import os
        import ttnn
        from .. import autograd as ag
        from .device_optim import _concat_dim0_exact_f32, _safe_dealloc
        gmode = os.environ.get("TT_BIO_FOLDS_BWD_TRANSPOSE", "direct")

        grads: dict[int, object] = {}
        idle: list = []

        def add_grad(nid: int, g):
            if g.dtype != ttnn.float32:
                g32 = ttnn.typecast(g, ttnn.float32)
                ttnn.deallocate(g)
                g = g32
            if nid not in grads:
                grads[nid] = g
            else:
                old = grads[nid]
                if old.dtype != ttnn.float32:
                    old32 = ttnn.typecast(old, ttnn.float32)
                    ttnn.deallocate(old)
                    old = old32
                grads[nid] = ttnn.add(old, g)
                ttnn.deallocate(old)
                ttnn.deallocate(g)

        for spec in self.specs:
            leaf = ag.parameter_for(spec.handle)
            g = None if leaf is None else leaf.grad
            if g is None:
                idle.append(spec.handle)
                continue
            leaf.grad = None
            node_s = self.nodes[spec.nid]
            # Defer bf16 -> fp32 cast for 2-D tile-aligned `t` specs into batched bf16 transpose:
            # 0.0 ULP bit-exact (transpose commutes with zero-extending mantissa), half DRAM, and
            # replaces ~240 per-tensor typecasts with ~10 batched casts per microbatch.
            if (
                g.dtype == ttnn.bfloat16
                and g.layout == ttnn.TILE_LAYOUT
                and spec.nid not in grads
                and node_s.op == "t"
                and len(node_s.shape) == 2
                and node_s.shape[0] % 32 == 0
                and node_s.shape[1] % 32 == 0
            ):
                grads[spec.nid] = g
                continue
            add_grad(spec.nid, g)

        if not grads:
            return {}, idle

        plan_key = tuple(sorted(grads.keys()))
        plan = self._bwd_plan_cache.get(plan_key)
        if plan is None:
            active: set[int] = set()
            stack = list(plan_key)
            while stack:
                nid = stack.pop()
                if nid in active:
                    continue
                active.add(nid)
                stack.extend(self.nodes[nid].inputs)

            need_fwd: set[int] = set()
            for nid in active:
                node = self.nodes[nid]
                if node.op == "mul":
                    need_fwd.update(node.inputs)
            if need_fwd:
                fstack = list(need_fwd)
                while fstack:
                    fnid = fstack.pop()
                    for inp in self.nodes[fnid].inputs:
                        if inp not in need_fwd:
                            need_fwd.add(inp)
                            fstack.append(inp)

            flevels_sorted: list[tuple[dict[tuple, list[int]], dict[int, list[int]], list[int], list[int]]] = []
            if need_fwd:
                fdepth: dict[int, int] = {}
                flevels: dict[int, list[int]] = {}
                for nid in sorted(need_fwd):
                    inps = self.nodes[nid].inputs
                    lv = 0 if not inps else 1 + max(fdepth[i] for i in inps)
                    fdepth[nid] = lv
                    flevels.setdefault(lv, []).append(nid)
                for lv in sorted(flevels):
                    t_grp: dict[tuple, list[int]] = {}
                    v_col_grp: dict[int, list[int]] = {}
                    m_nids: list[int] = []
                    o_nids: list[int] = []
                    for nid in flevels[lv]:
                        nd = self.nodes[nid]
                        if nd.op == "t" and len(nd.shape) == 2:
                            t_grp.setdefault(self.nodes[nd.inputs[0]].shape, []).append(nid)
                        elif (nd.op == "view" and len(nd.shape) == 2 and nd.shape[1] == 1
                              and nd.shape[0] % 32 == 0 and self.nodes[nd.inputs[0]].shape == (nd.shape[0],)):
                            v_col_grp.setdefault(nd.shape[0], []).append(nid)
                        elif nd.op == "mul":
                            m_nids.append(nid)
                        else:
                            o_nids.append(nid)
                    for m_dim in list(v_col_grp):
                        if len(v_col_grp[m_dim]) < 2:
                            o_nids.extend(v_col_grp.pop(m_dim))
                    flevels_sorted.append((t_grp, v_col_grp, m_nids, o_nids))

            slice_consumers: dict[int, list[_FoldNode]] = {}
            for nid in active:
                node = self.nodes[nid]
                if node.op == "slice":
                    slice_consumers.setdefault(node.inputs[0], []).append(node)

            fused_slice_parents: dict[int, tuple[int, list[_FoldNode]]] = {}
            fused_slice_nids: set[int] = set()
            for pid, snodes in slice_consumers.items():
                dims = {sn.attrs["dim"] for sn in snodes}
                if len(dims) != 1:
                    continue
                dim = next(iter(dims))
                ordered = sorted(snodes, key=lambda sn: sn.attrs["start"])
                dim_sz = self.nodes[pid].shape[dim]
                cur = 0
                ok = True
                for sn in ordered:
                    if sn.attrs["start"] != cur:
                        ok = False
                        break
                    cur = sn.attrs["end"]
                if ok and cur == dim_sz and len(ordered) >= 2:
                    fused_slice_parents[pid] = (dim, ordered)
                    for sn in ordered:
                        fused_slice_nids.add(sn.nid)

            children: dict[int, list[int]] = {nid: [] for nid in active}
            for nid in active:
                for inp in self.nodes[nid].inputs:
                    if inp in active:
                        children[inp].append(nid)
            rdepth: dict[int, int] = {}
            rlevels: dict[int, list[int]] = {}
            for nid in sorted(active, reverse=True):
                ch = children[nid]
                rlv = 0 if not ch else 1 + max(rdepth[c] for c in ch)
                rdepth[nid] = rlv
                rlevels.setdefault(rlv, []).append(nid)
            rlevels_sorted = [rlevels[rlv] for rlv in sorted(rlevels)]

            plan = (flevels_sorted, fused_slice_parents, fused_slice_nids, rlevels_sorted)
            self._bwd_plan_cache[plan_key] = plan
        else:
            flevels_sorted, fused_slice_parents, fused_slice_nids, rlevels_sorted = plan

        fvals: dict[int, object] = {}
        owned_fval: set[int] = set()
        for t_grp, v_col_grp, m_nids, o_nids in flevels_sorted:
            for _shp, nids in t_grp.items():
                xs = [fvals[self.nodes[nid].inputs[0]] for nid in nids]
                for nid, out_t in zip(nids, _dev_batch_transpose_2d(xs, pow2=True, grad_mode=gmode)):
                    fvals[nid] = out_t
                    owned_fval.add(nid)
            for m_dim, nids in v_col_grp.items():
                rows = [ttnn.reshape(fvals[self.nodes[nid].inputs[0]], [1, m_dim]) for nid in nids]
                cols = _dev_batch_transpose_2d(rows, pow2=True, grad_mode=gmode)
                for r, nid in zip(rows, nids):
                    _safe_dealloc(r, keep=fvals[self.nodes[nid].inputs[0]])
                for nid, out_t in zip(nids, cols):
                    fvals[nid] = out_t
                    owned_fval.add(nid)
            if m_nids:
                self._eval_batch_muls(m_nids, fvals)
                for nid in m_nids:
                    owned_fval.add(nid)
            for nid in o_nids:
                nd = self.nodes[nid]
                fvals[nid] = self._eval_node(nd, fvals, dev_masters)
                if nd.op != "leaf":
                    owned_fval.add(nid)

        pending_slices: dict[int, dict[int, object]] = {pid: {} for pid in fused_slice_parents}

        for rlv_nids in rlevels_sorted:
            t_batch: dict[tuple, list[tuple[int, object]]] = {}
            t_batch_bf16: dict[tuple, list[tuple[int, object]]] = {}
            expand_batch: dict[tuple, list[tuple[int, object]]] = {}
            mul_batch: dict[tuple, list[tuple[int, int, int, tuple, object]]] = {}
            mul_batch_col: dict[tuple, list[tuple[int, int, int, object]]] = {}
            view_col_batch: dict[int, list[tuple[int, object]]] = {}
            others: list[tuple[int, object]] = []

            for nid in rlv_nids:
                g = grads.pop(nid, None)
                if g is None:
                    continue
                node = self.nodes[nid]
                op = node.op
                if op == "leaf":
                    if g.dtype != ttnn.float32:
                        g32 = ttnn.typecast(g, ttnn.float32)
                        ttnn.deallocate(g)
                        g = g32
                    grads[nid] = g
                elif op == "t" and len(node.shape) == 2:
                    if g.dtype == ttnn.bfloat16:
                        t_batch_bf16.setdefault(node.shape, []).append((nid, g))
                    else:
                        t_batch.setdefault(node.shape, []).append((nid, g))
                elif (op == "expand" and len(node.shape) == 2
                      and node.shape[0] >= 32 and node.shape[0] % 32 == 0 and node.shape[1] % 32 == 0
                      and self.nodes[node.inputs[0]].shape == (1, node.shape[1])):
                    if g.dtype != ttnn.float32:
                        g32 = ttnn.typecast(g, ttnn.float32)
                        ttnn.deallocate(g)
                        g = g32
                    expand_batch.setdefault(node.shape, []).append((nid, g))
                elif (op == "view" and len(node.shape) == 2 and node.shape[1] == 1
                      and node.shape[0] % 32 == 0 and self.nodes[node.inputs[0]].shape == (node.shape[0],)):
                    view_col_batch.setdefault(node.shape[0], []).append((nid, g))
                elif op == "mul" and len(node.shape) == 2 and node.shape[0] % 32 == 0 and node.shape[1] % 32 == 0:
                    aid, bid = node.inputs
                    ash, bsh = self.nodes[aid].shape, self.nodes[bid].shape
                    m, n = node.shape
                    if ash == (m, n) and bsh in ((n,), (1, n)):
                        mul_batch.setdefault((m, n), []).append((nid, aid, bid, bsh, g))
                    elif bsh == (m, n) and ash in ((n,), (1, n)):
                        mul_batch.setdefault((m, n), []).append((nid, bid, aid, ash, g))
                    else:
                        others.append((nid, g))
                elif op == "mul" and len(node.shape) == 2 and node.shape[0] % 32 == 0 and node.shape[1] % 32 != 0:
                    aid, bid = node.inputs
                    ash, bsh = self.nodes[aid].shape, self.nodes[bid].shape
                    m, n = node.shape
                    if ash == (m, n) and bsh == (m, 1):
                        mul_batch_col.setdefault((m, n), []).append((nid, aid, bid, g))
                    elif bsh == (m, n) and ash == (m, 1):
                        mul_batch_col.setdefault((m, n), []).append((nid, bid, aid, g))
                    else:
                        others.append((nid, g))
                else:
                    others.append((nid, g))

            # 1. Batched exact 2-D transposes at this reverse level (pow2 chunks avoid mid-run JIT spikes).
            for _shp, items in t_batch_bf16.items():
                gs = [g for _, g in items]
                dts = _dev_batch_transpose_2d(gs, pow2=True, in_bf16_out_f32=True)
                for (nid, g), dt in zip(items, dts):
                    ttnn.deallocate(g)
                    add_grad(self.nodes[nid].inputs[0], dt)

            for _shp, items in t_batch.items():
                gs = [g for _, g in items]
                dts = _dev_batch_transpose_2d(gs, pow2=True, grad_mode=gmode)
                for (nid, g), dt in zip(items, dts):
                    ttnn.deallocate(g)
                    add_grad(self.nodes[nid].inputs[0], dt)

            # 1a. Batched exact fp32 (K, M) -> (1, M) expand VJPs via single-op sum_dim1_batch3d_f32.
            for (k_exp, m_exp), all_items in expand_batch.items():
                for chunk in _pow2_chunks(all_items):
                    if len(chunk) == 1:
                        nid, g = chunk[0]
                        others.append((nid, g))
                        continue
                    g_vs = [ttnn.reshape(g, [1, k_exp, m_exp]) for _, g in chunk]
                    g_b = _concat_dim0_exact_f32(g_vs)
                    for gv, (_, g) in zip(g_vs, chunk):
                        _safe_dealloc(gv, keep=g)
                        ttnn.deallocate(g)
                    s_b = _sum_dim1_batch3d_exact_f32(g_b)  # [B, 1, m_exp]
                    ttnn.deallocate(g_b)
                    for i, (nid, _g) in enumerate(chunk):
                        sl = ttnn.slice(s_b, [i, 0, 0], [i + 1, 1, m_exp])
                        de = ttnn.reshape(sl, [1, m_exp])
                        _safe_dealloc(sl, keep=de)
                        add_grad(self.nodes[nid].inputs[0], de)
                    ttnn.deallocate(s_b)

            # 1b. Batched (M, 1) -> (M,) view VJPs (e.g. 14x (384, 1) -> (384,) pair-bias norm gains).
            for m_dim, items in view_col_batch.items():
                if len(items) < 2:
                    others.extend(items)
                    continue
                gs = [g for _, g in items]
                rows = _dev_batch_transpose_2d(gs, pow2=True, grad_mode=gmode)
                for (nid, g), row in zip(items, rows):
                    ttnn.deallocate(g)
                    vec = ttnn.reshape(row, [m_dim])
                    _safe_dealloc(row, keep=vec)
                    add_grad(self.nodes[nid].inputs[0], vec)

            # 2. Batched 2-D (M, N) * (N,)/(1, N) mul VJPs (e.g. 56x (768, 256) AdaLN gain folds).
            for (m, n), items in mul_batch.items():
                if len(items) < 2:
                    for nid, _, _, _, g in items:
                        others.append((nid, g))
                    continue
                k = len(items)
                g_vs, f_vs, v_vs = [], [], []
                for _nid, fid, vid, _vsh, g in items:
                    g_vs.append(ttnn.reshape(g, [1, m, n]))
                    f_vs.append(ttnn.reshape(fvals[fid], [1, m, n]))
                    v_vs.append(ttnn.reshape(fvals[vid], [1, 1, n]))
                g_b = _concat_dim0_exact_f32(g_vs)
                f_b = _concat_dim0_exact_f32(f_vs)
                v_b = _concat_dim0_exact_f32(v_vs)
                for gv, fv, vv, (_nid, fid, vid, _vsh, g) in zip(g_vs, f_vs, v_vs, items):
                    _safe_dealloc(gv, keep=g)
                    _safe_dealloc(fv, keep=fvals[fid])
                    _safe_dealloc(vv, keep=fvals[vid])
                    ttnn.deallocate(g)

                df_b = ttnn.multiply(g_b, v_b)
                ttnn.deallocate(v_b)
                dv_full = ttnn.multiply(g_b, f_b)
                ttnn.deallocate(g_b)
                ttnn.deallocate(f_b)
                dv_b = _sum_dim1_batch3d_exact_f32(dv_full)  # [k, 1, n]
                ttnn.deallocate(dv_full)

                for i, (_nid, fid, vid, vsh, _g) in enumerate(items):
                    slf = ttnn.slice(df_b, [i, 0, 0], [i + 1, m, n])
                    df_i = ttnn.reshape(slf, [m, n])
                    _safe_dealloc(slf, keep=df_i)
                    add_grad(fid, df_i)

                    slv = ttnn.slice(dv_b, [i, 0, 0], [i + 1, 1, n])
                    dv_i = ttnn.reshape(slv, list(vsh))
                    _safe_dealloc(slv, keep=dv_i)
                    add_grad(vid, dv_i)
                ttnn.deallocate(df_b)
                ttnn.deallocate(dv_b)

            # 2b. Batched 2-D (M, N) * (M, 1) mul VJPs with M%32==0, N%32!=0 (e.g. 14x (384, 12) * (384, 1)).
            for (m, n), all_items in mul_batch_col.items():
                if len(all_items) < 2:
                    for nid, _, _, g in all_items:
                        others.append((nid, g))
                    continue
                for chunk in _pow2_chunks(all_items):
                    if len(chunk) == 1:
                        nid, _, _, g = chunk[0]
                        others.append((nid, g))
                        continue
                    k = len(chunk)
                    g_vs, f_vs, v_vs = [], [], []
                    for _nid, fid, vid, g in chunk:
                        g_vs.append(ttnn.reshape(g, [1, m, n]))
                        f_vs.append(ttnn.reshape(fvals[fid], [1, m, n]))
                        v_vs.append(ttnn.reshape(fvals[vid], [1, m, 1]))
                    g_b = _concat_dim0_exact_f32(g_vs)
                    f_b = _concat_dim0_exact_f32(f_vs)
                    v_b = _concat_dim0_exact_f32(v_vs)
                    for gv, fv, vv, (_nid, fid, vid, g) in zip(g_vs, f_vs, v_vs, chunk):
                        _safe_dealloc(gv, keep=g)
                        _safe_dealloc(fv, keep=fvals[fid])
                        _safe_dealloc(vv, keep=fvals[vid])
                        ttnn.deallocate(g)

                    g_t = _transpose_grad_f32(g_b, gmode)
                    ttnn.deallocate(g_b)
                    f_t = _transpose_grad_f32(f_b, gmode)
                    ttnn.deallocate(f_b)
                    v_t = _transpose_grad_f32(v_b, gmode)
                    ttnn.deallocate(v_b)

                    df_t = ttnn.multiply(g_t, v_t)
                    ttnn.deallocate(v_t)
                    dv_full_t = ttnn.multiply(g_t, f_t)
                    ttnn.deallocate(g_t)
                    ttnn.deallocate(f_t)
                    dv_t = _sum_dim1_batch3d_exact_f32(dv_full_t)  # [k, 1, m]
                    ttnn.deallocate(dv_full_t)

                    df_b = _transpose_grad_f32(df_t, gmode)
                    ttnn.deallocate(df_t)
                    dv_b = _transpose_grad_f32(dv_t, gmode)
                    ttnn.deallocate(dv_t)

                    for i, (_nid, fid, vid, _g) in enumerate(chunk):
                        slf = ttnn.slice(df_b, [i, 0, 0], [i + 1, m, n])
                        df_i = ttnn.reshape(slf, [m, n])
                        _safe_dealloc(slf, keep=df_i)
                        add_grad(fid, df_i)

                        slv = ttnn.slice(dv_b, [i, 0, 0], [i + 1, m, 1])
                        dv_i = ttnn.reshape(slv, [m, 1])
                        _safe_dealloc(slv, keep=dv_i)
                        add_grad(vid, dv_i)
                    ttnn.deallocate(df_b)
                    ttnn.deallocate(dv_b)

            # 3. Remaining ops at this level.
            for nid, g in others:
                node = self.nodes[nid]
                op = node.op

                if op == "clone":
                    add_grad(node.inputs[0], g)
                    continue

                if op == "t":
                    dt = _transpose_grad_f32(g, gmode)
                    ttnn.deallocate(g)
                    add_grad(node.inputs[0], dt)
                    continue

                if op == "view":
                    dv = _dev_reshape_f32(g, self.nodes[node.inputs[0]].shape)
                    ttnn.deallocate(g)
                    add_grad(node.inputs[0], dv)
                    continue

                if op == "expand":
                    de = _dev_reduce_to_f32(g, self.nodes[node.inputs[0]].shape)
                    ttnn.deallocate(g)
                    add_grad(node.inputs[0], de)
                    continue

                if op == "mul_scalar":
                    ds = ttnn.multiply(g, float(node.attrs["scalar"]))
                    ttnn.deallocate(g)
                    add_grad(node.inputs[0], ds)
                    continue

                if op == "mul":
                    aid, bid = node.inputs
                    av, bv = fvals[aid], fvals[bid]
                    ga_full = _dev_mul_f32(g, bv, node.shape)
                    gb_full = _dev_mul_f32(g, av, node.shape)
                    ttnn.deallocate(g)
                    da = _dev_reduce_to_f32(ga_full, self.nodes[aid].shape)
                    ttnn.deallocate(ga_full)
                    db = _dev_reduce_to_f32(gb_full, self.nodes[bid].shape)
                    ttnn.deallocate(gb_full)
                    add_grad(aid, da)
                    add_grad(bid, db)
                    continue

                if op == "cat":
                    dim = node.attrs["dim"]
                    off = 0
                    for inp in node.inputs:
                        w = self.nodes[inp].shape[dim]
                        gi = _dev_slice_f32(g, dim, off, off + w)
                        add_grad(inp, gi)
                        off += w
                    ttnn.deallocate(g)
                    continue

                if op == "slice":
                    pid = node.inputs[0]
                    if nid in fused_slice_nids:
                        bucket = pending_slices[pid]
                        bucket[nid] = g
                        dim, ordered = fused_slice_parents[pid]
                        if len(bucket) == len(ordered):
                            pieces = [bucket.pop(sn.nid) for sn in ordered]
                            joined = _dev_concat_f32(pieces, dim)
                            for p in pieces:
                                ttnn.deallocate(p)
                            add_grad(pid, joined)
                    else:
                        dim = node.attrs["dim"]
                        start, end = node.attrs["start"], node.attrs["end"]
                        pshape = self.nodes[pid].shape
                        parts = []
                        owned_z = []
                        if start > 0:
                            zs = list(pshape); zs[dim] = start
                            z = _dev_zeros_f32(tuple(zs), self.device)
                            parts.append(z); owned_z.append(z)
                        parts.append(g)
                        if end < pshape[dim]:
                            zs = list(pshape); zs[dim] = pshape[dim] - end
                            z = _dev_zeros_f32(tuple(zs), self.device)
                            parts.append(z); owned_z.append(z)
                        padded = _dev_concat_f32(parts, dim)
                        ttnn.deallocate(g)
                        for z in owned_z:
                            ttnn.deallocate(z)
                        add_grad(pid, padded)
                    continue

                if op == "scatter_slices":
                    for dim, start, end, src_nid in node.attrs["writes"]:
                        gi = _dev_slice_f32(g, dim, start, end)
                        add_grad(src_nid, gi)
                    ttnn.deallocate(g)
                    continue

                raise NotImplementedError(f"DeviceFolds.tape_backward: unknown op {op}")

        for pid, bucket in pending_slices.items():
            if not bucket:
                continue
            dim, ordered = fused_slice_parents[pid]
            pshape = self.nodes[pid].shape
            parts = []
            for sn in ordered:
                if sn.nid in bucket:
                    parts.append(bucket.pop(sn.nid))
                else:
                    zs = list(pshape); zs[dim] = sn.attrs["end"] - sn.attrs["start"]
                    parts.append(_dev_zeros_f32(tuple(zs), self.device))
            joined = _dev_concat_f32(parts, dim)
            for p in parts:
                ttnn.deallocate(p)
            add_grad(pid, joined)

        for fnid in owned_fval:
            ttnn.deallocate(fvals[fnid])

        out_grads: dict[str, object] = {}
        for name, lid in self.leaf_nid.items():
            g = grads.pop(lid, None)
            if g is None:
                continue
            if not self.leaves[name].requires_grad:
                ttnn.deallocate(g)
                continue
            out_grads[name] = g
        return out_grads, idle


def make_rfd4_refold_hook(trunk, glue=None, *, host_glue_params: Mapping[str, torch.Tensor] | None = None,
                          pair_card_ref: list | None = None, device=None,
                          in_place: bool = False, sync_host: bool = True):
    """Build an ``on_refold(dev_masters)`` callback refreshing lazy serving caches on RFD4.

    Refreshes:
      1. ``TriangleMultiplication._t1_w`` (K14 lazy serving weights) strictly on card (0 PCIe bytes).
      2. ``TokenAttention._bias_w`` lazy fallback cleared if ever populated.
      3. Optional host-only ``glue`` parameters (cond_factory, init_repr_factory, pair_repr_builder;
         ~1.87 M non-pair-sized params = ~7.5 MB) synced from ``dev_masters`` so host glue and
         ``PairSplit``/``PairOnCard`` stay in lockstep with ``DeviceOptimizer``.
    """
    def _hook(dev_masters: Mapping[str, object]) -> None:
        import ttnn

        # 1. Refresh lazy TriangleMultiplication._t1_w on card (0 PCIe bytes).
        # If `_t1_w` is still empty (e.g. right after `--resume` before any forward pass),
        # populate the active `(w8, 0)` key from `dev_masters` now so `_t1_in` never
        # lazily materialises stale step-0 host weights (`_g_in_t`/`_p_in_t`/`weights`).
        levers = getattr(trunk, "_levers", ())
        default_t1_keys = ((("trimul_t1w8" in levers), 0),) if "trimul_t1" in levers else ()
        for idx, pu in trunk.pair_updates.items():
            for attr, tag in (("tri_out", "tri_mult_out"), ("tri_in", "tri_mult_in")):
                tri = getattr(pu, attr, None)
                t1_map = None if tri is None else getattr(tri, "_t1_w", None)
                if t1_map is None:
                    continue
                keys = list(t1_map.keys()) if t1_map else list(default_t1_keys)
                if not keys:
                    continue
                pfx = (f"nn.pair_update_layers.{idx}.{tag}."
                       if f"nn.pair_update_layers.{idx}.{tag}.linear_a_p.weight" in dev_masters
                       else f"pair_update_layers.{idx}.{tag}.")
                pa = dev_masters.get(pfx + "linear_a_p.weight")
                pb = dev_masters.get(pfx + "linear_b_p.weight")
                ga = dev_masters.get(pfx + "linear_a_g.weight")
                gb = dev_masters.get(pfx + "linear_b_g.weight")
                go = dev_masters.get(pfx + "linear_g.weight")
                if any(t is None for t in (pa, pb, ga, gb, go)):
                    continue
                wp_f32 = _dev_concat_f32([pa, pb], 0)
                wg_f32 = _dev_concat_f32([ga, gb], 0)
                need_w8 = any(
                    (bool(k[0]) if isinstance(k, tuple) else bool(k))
                    and (int(k[1]) if isinstance(k, tuple) and len(k) > 1 else 0) == 0
                    for k in keys
                )
                wgo16 = None
                if need_w8:
                    go16 = ttnn.typecast(go, ttnn.bfloat16)
                    wgo16 = ttnn.transpose(go16, -2, -1)
                    ttnn.deallocate(go16)
                for key in keys:
                    w8 = bool(key[0]) if isinstance(key, tuple) else bool(key)
                    gx = int(key[1]) if isinstance(key, tuple) and len(key) > 1 else 0
                    if gx != 0:
                        if not in_place:
                            old_triple = t1_map.pop(key, None)
                            if old_triple is not None:
                                for old_t in old_triple:
                                    if old_t is not None:
                                        ttnn.deallocate(old_t)
                        continue
                    old_triple = t1_map.get(key)
                    dt = ttnn.bfloat8_b if w8 else ttnn.bfloat16
                    if in_place and old_triple is not None and old_triple[0] is not None and old_triple[1] is not None:
                        ttnn.typecast(wp_f32, dt, output_tensor=old_triple[0])
                        ttnn.typecast(wg_f32, dt, output_tensor=old_triple[1])
                        if w8 and old_triple[2] is not None and wgo16 is not None:
                            ttnn.typecast(wgo16, ttnn.bfloat8_b, output_tensor=old_triple[2])
                    else:
                        wp_new = ttnn.typecast(wp_f32, dt)
                        wg_new = ttnn.typecast(wg_f32, dt)
                        wgo_new = ttnn.typecast(wgo16, ttnn.bfloat8_b) if (w8 and wgo16 is not None) else None
                        t1_map[key] = (wp_new, wg_new, wgo_new)
                        if old_triple is not None:
                            for old_t in old_triple:
                                if old_t is not None:
                                    ttnn.deallocate(old_t)
                ttnn.deallocate(wp_f32)
                ttnn.deallocate(wg_f32)
                if wgo16 is not None:
                    ttnn.deallocate(wgo16)

        # 2. Clear lazy TokenAttention._bias_w fallback if ever created
        for blk in getattr(trunk, "blocks", ()):
            mha = getattr(getattr(blk, "mhba", None), "mha", None)
            bw = getattr(mha, "_bias_w", None) if mha is not None else None
            if bw is not None:
                ttnn.deallocate(bw)
                mha._bias_w = None

        # 3. Sync small host-only glue params (non-pair-sized) and refresh PairSplit/PairOnCard
        if sync_host and host_glue_params:
            from .mesh_dp import read_rep0
            with torch.no_grad():
                for name, p in host_glue_params.items():
                    dm = dev_masters.get(name)
                    if dm is None:
                        continue
                    arr = read_rep0(dm).float().reshape(p.shape).to(p.dtype)
                    p.copy_(arr)
            if glue is not None and pair_card_ref is not None:
                from ..rfd4.pair import PairOnCard, PairSplit
                if pair_card_ref:
                    pair_card_ref.pop().release()
                glue.pair_split = PairSplit(glue.pair_repr_builder)
                dev_use = device if device is not None else trunk.device
                pair_card_ref.append(PairOnCard(glue.pair_split, dev_use))

    return _hook
