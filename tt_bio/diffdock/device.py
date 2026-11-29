"""DiffDock's edge convolution on a Tenstorrent card: FC block plus tensor product as GEMMs.

The host module (:mod:`tt_bio.diffdock.tensor_product`) contracts four small tensors per path
per edge. That is the right golden and the wrong device program: a per-edge einsum over
3 x 1 x 3 blocks is nothing a tile engine can run. Here the same arithmetic is rewritten so
that every op is a row-wise GEMM over the edge axis against a constant matrix, or an
elementwise product of two ``[E, width]`` blocks, all widths padded to a multiple of 32.

Every path ``(i, j, k)`` of the released checkpoint has ``v = 1`` (the edge harmonics carry
one copy of each ``l``), so for one edge

    out[w, k] = pw * sum_u W[u, w] * Y[u, k],     Y[u, k] = sum_{i,j} a[u, i] b[j] C[i, j, k]

and per path the device runs:

1. ``Y`` for every ``(u, k)``: ``((a @ G) * (b @ E)) @ Q``. ``G`` holds the 3j entries,
   ``E`` copies each harmonic component across its block, ``Q`` sums over ``j`` and
   repeats ``Y[u, k]`` across ``w`` so the result lands on the term axis ``(k, u, w)``.
2. The per-edge weights straight onto the same term axis: ``h @ W2d + b2d``, where ``W2d`` is
   the checkpoint's second FC layer with its columns reordered, repeated over ``k`` and
   scaled by the path normalisation. The weight block upstream materialises is never built
   in upstream's layout, and the reorder costs nothing at run time.
3. ``(weights * Y) @ S``, where ``S`` sums over ``u`` and drops each ``(w, k)`` into e3nn's
   output column ``w * (2l + 1) + k``.

The constants are built in float64 from the shipped 3j table and cast once. A pad column of
a constant matrix is zero, so padding never reaches a real output column.
"""

from __future__ import annotations

import logging

import torch
from torch import Tensor

from tt_bio.diffdock.conv import blocks, bucket, node_blocks
from tt_bio.diffdock.edge_tile import per_block

log = logging.getLogger(__name__)
from tt_bio.diffdock.tensor_product import FullyConnectedTensorProduct

TILE = 32


def pad32(n: int) -> int:
    return ((n + TILE - 1) // TILE) * TILE


def exact01_dtype(device, working):
    """The dtype of a 0/1 matrix that multiplies a *working*-dtype operand on *device*.

    0/1 is exact in bf16, and Blackhole keeps the other operand of an fp32 x bf16 matmul at full
    width, so bf16 is free there. Wormhole runs that operand at bf16 width: the tensor product's
    error went from Blackhole's 4e-3 to 1.1e-2 (state/dfd/WH.md), so there the matrix carries the
    working dtype.
    """
    import ttnn
    return ttnn.bfloat16 if device.arch() == ttnn.Arch.BLACKHOLE else working


class _Path:
    """The host-side float64 constants of one tensor-product path."""

    def __init__(self, tp: FullyConnectedTensorProduct, n: int, w2: Tensor, b2: Tensor,
                 weight_start: int):
        i, j, k = tp.paths[n]
        ti, tj, tk = tp.in_irreps.terms[i], tp.sh_irreps.terms[j], tp.out_irreps.terms[k]
        U, V, Wm = tp.weight_shapes[n]
        if V != 1:
            raise NotImplementedError(
                f"path {n} has sh multiplicity {V}; the device form assumes v = 1, which every "
                f"DiffDock-L signature satisfies")
        I, J, K = 2 * ti.l + 1, 2 * tj.l + 1, 2 * tk.l + 1
        C = tp._w3j64[n]                                   # [I, J, K], float64
        in_off = tp._in_slices[i].start
        sh_off = tp._sh_slices[j].start
        out_off = tp._out_slices[k].start
        pw = tp.path_weights[n]

        in_pad, sh_pad, out_pad = pad32(tp.in_irreps.dim), pad32(tp.sh_irreps.dim), pad32(tp.out_irreps.dim)
        uk = pad32(U * K)
        T = pad32(K * U * Wm)
        f64 = torch.float64

        G = torch.zeros(in_pad, J * uk, dtype=f64)
        E = torch.zeros(sh_pad, J * uk, dtype=f64)
        Q = torch.zeros(J * uk, T, dtype=f64)
        S = torch.zeros(T, out_pad, dtype=f64)
        W2d = torch.zeros(w2.shape[1], T, dtype=f64)
        b2d = torch.zeros(T, dtype=f64)
        for jj in range(J):
            E[sh_off + jj, jj * uk:jj * uk + U * K] = 1.0
            for uu in range(U):
                for ii in range(I):
                    for kk in range(K):
                        G[in_off + uu * I + ii, jj * uk + uu * K + kk] = C[ii, jj, kk]
        for kk in range(K):
            for uu in range(U):
                for ww in range(Wm):
                    t = (kk * U + uu) * Wm + ww
                    for jj in range(J):
                        Q[jj * uk + uu * K + kk, t] = 1.0
                    S[t, out_off + ww * K + kk] = 1.0
                    col = weight_start + uu * Wm + ww
                    W2d[:, t] = pw * w2[col].to(f64)
                    b2d[t] = pw * b2[col].to(f64)
        self.G, self.E, self.Q, self.S, self.W2d, self.b2d = G, E, Q, S, W2d, b2d


def path_constants(tp: FullyConnectedTensorProduct, fc) -> list[_Path]:
    """Per-path constants for *tp* fed by the two-layer FC block *fc* (``fc[0]``, ``fc[3]``)."""
    w2, b2 = fc[-1].weight.detach(), fc[-1].bias.detach()
    out, start = [], 0
    for n, (u, v, w) in enumerate(tp.weight_shapes):
        out.append(_Path(tp, n, w2, b2, start))
        start += u * v * w
    if start != tp.weight_numel:
        raise AssertionError(f"walked {start} weights, tp has {tp.weight_numel}")
    return out


def host_emulation(tp, fc, edge_attr: Tensor, x1: Tensor, x2: Tensor) -> Tensor:
    """The device program run in float64 torch: proves the rewrite before a card is involved."""
    f64 = torch.float64
    paths = path_constants(tp, fc)
    a = torch.nn.functional.pad(x1.to(f64), (0, pad32(x1.shape[1]) - x1.shape[1]))
    b = torch.nn.functional.pad(x2.to(f64), (0, pad32(x2.shape[1]) - x2.shape[1]))
    h = torch.relu(edge_attr.to(f64) @ fc[0].weight.to(f64).T + fc[0].bias.to(f64))
    out = 0
    for p in paths:
        y = ((a @ p.G) * (b @ p.E)) @ p.Q
        out = out + ((h @ p.W2d + p.b2d) * y) @ p.S
    return out[:, :tp.out_irreps.dim]


class DeviceEdgeTP:
    """``(edge_attr, x1, x2) -> tp(x1, x2, fc(edge_attr))`` on a ttnn device, per edge.

    *x1* is the destination node's features gathered per edge, *x2* the edge harmonics, both
    already on the device as ``[E, pad32(width)]`` TILE tensors; the result is
    ``[E, pad32(out_dim)]`` with zeros in the pad columns.
    """

    def __init__(self, device, tp: FullyConnectedTensorProduct, fc, *, dtype=None,
                 weight_dtype=None):
        import ttnn
        self.ttnn = ttnn
        self.device = device
        self.tp = tp
        self.dtype = dtype or ttnn.float32
        wdt = weight_dtype or self.dtype
        self.in_pad = pad32(tp.in_irreps.dim)
        self.sh_pad = pad32(tp.sh_irreps.dim)
        self.out_pad = pad32(tp.out_irreps.dim)
        self.hidden = fc[0].weight.shape[0]
        self.n_edge_features = fc[0].weight.shape[1]

        def up(t: Tensor, dt=wdt):
            t = t.to(torch.float32)
            if t.dim() == 1:
                t = t.reshape(1, -1)
            return ttnn.from_torch(t, dtype=dt, layout=ttnn.TILE_LAYOUT, device=device)

        # The edge-feature and hidden widths (144 at ns=48) are not tile multiples; zero rows
        # and columns keep the pad lanes at relu(0) = 0, so they never feed a weight.
        hp, fp = pad32(self.hidden), pad32(self.n_edge_features)
        self.w1 = up(_pad2(fc[0].weight.detach().T, fp, hp))
        self.b1 = up(_pad2(fc[0].bias.detach().reshape(1, -1), 1, hp))
        # The 0/1 placement matrices are exact in bf16; the 3j values and the FC weights are not.
        pdt = exact01_dtype(device, self.dtype)
        self.paths = [
            dict(G=up(p.G), E=up(p.E, pdt), Q=up(p.Q, pdt),
                 S=up(p.S, pdt), W2d=up(_pad2(p.W2d, hp, p.W2d.shape[1])),
                 b2d=up(p.b2d))
            for p in path_constants(tp, fc)
        ]
        self.ckc = ttnn.types.BlackholeComputeKernelConfig(
            math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
            fp32_dest_acc_en=True, packer_l1_acc=True)

    row_keyed = True      # every op is a matmul, compiled per row count

    def __call__(self, edge_attr, x1, x2, h=None):
        """*h*, when given, is the FC block's hidden layer already built (``[E, pad32(hidden)]``)
        and *edge_attr* is not read."""
        ttnn = self.ttnn
        mm = lambda x, w: ttnn.matmul(x, w, compute_kernel_config=self.ckc, dtype=self.dtype)
        if h is None:
            h = ttnn.relu(ttnn.linear(edge_attr, self.w1, bias=self.b1,
                                      compute_kernel_config=self.ckc, dtype=self.dtype))
        out = None
        for p in self.paths:
            y = mm(ttnn.multiply(mm(x1, p["G"]), mm(x2, p["E"])), p["Q"])
            wt = ttnn.linear(h, p["W2d"], bias=p["b2d"], compute_kernel_config=self.ckc,
                             dtype=self.dtype)
            part = mm(ttnn.multiply(wt, y), p["S"])
            out = part if out is None else ttnn.add(out, part)
        return out


def _pad2(t: Tensor, rows: int, cols: int) -> Tensor:
    return torch.nn.functional.pad(t, (0, cols - t.shape[1], 0, rows - t.shape[0]))


def fc1_blocks(fc, ns: int, in_pad: int, plan=None):
    """``(W1a, W1s, W1d, b1)`` in float64 with ``cat([ea, x[src, :ns], x[dst, :ns]]) @ W1 + b =
    ea @ W1a + x[src] @ W1s + x[dst] @ W1d + b1`` for zero-padded ``ea`` and node rows ``x`` of
    width *in_pad*. With an edge-tile *plan*, the hidden width and bias are the kernel's (its
    folded-bias lane included); otherwise ``pad32(hidden)`` and the FC bias.
    """
    f64 = torch.float64
    W = fc[0].weight.detach().to(f64).T                 # [F, hidden]
    F, hidden = W.shape
    a = F - 2 * ns
    if a <= 0:
        raise ValueError(f"edge features {F} cannot hold two node blocks of {ns}")
    hp = plan.hidden_pad if plan is not None else pad32(hidden)
    b1 = torch.zeros(hp, dtype=f64)
    if plan is not None:
        b1[:] = plan.b1
    else:
        b1[:hidden] = fc[0].bias.detach().to(f64)
    blocks = []
    for rows, lo, hi in ((pad32(a), 0, a), (in_pad, a, a + ns), (in_pad, a + ns, F)):
        w = torch.zeros(rows, hp, dtype=f64)
        w[:hi - lo, :hidden] = W[lo:hi]
        blocks.append(w)
    return (*blocks, b1.reshape(1, -1))


def to_device(device, x: Tensor, dtype=None):
    """``[E, n]`` host block -> ``[E, pad32(n)]`` TILE tensor on *device*."""
    import ttnn
    x = torch.nn.functional.pad(x.to(torch.float32), (0, pad32(x.shape[1]) - x.shape[1]))
    return ttnn.from_torch(x, dtype=dtype or ttnn.float32, layout=ttnn.TILE_LAYOUT,
                           device=device)


def gather_rows(table, idx, slices: int = 3):
    """``table[idx]`` for a TILE ``[N, d]`` table. *idx* is a list of ``(index, n)`` row blocks,
    each a ``[1, n]`` uint32 row index: one embedding per block (its kernel is compiled per
    row count), stacked, so the table is split once however many blocks read it.

    ``ttnn.embedding`` only takes a bf16 table. A bf16 table goes straight through; a float32
    one is split into bf16 *slices*, ``hi + mid + lo``, each the rounding of what the ones
    before it left. Three carry all 24 mantissa bits of float32 and the gather is an exact
    copy; one is the table rounded to bf16, for a third of the embeddings. The split runs on
    the card, so a table the previous layer produced never leaves it.
    """
    import ttnn
    bf, d = ttnn.bfloat16, table.shape[-1]

    def take(part):
        part = ttnn.to_layout(part, ttnn.ROW_MAJOR_LAYOUT)
        return _stack(ttnn.reshape(ttnn.embedding(i, part, layout=ttnn.TILE_LAYOUT), (n, d))
                      for i, n in idx)
    if table.dtype == bf:
        return take(table)
    out, rest = None, table
    for k in range(slices):
        part = ttnn.typecast(rest, bf)
        if k < slices - 1:
            rest = ttnn.subtract(rest, ttnn.typecast(part, ttnn.float32))
        got = ttnn.typecast(take(part), ttnn.float32)
        out = got if out is None else ttnn.add(out, got)
    return out


class DeviceConvLayer:
    """:class:`tt_bio.diffdock.conv.TensorProductConvLayer` on the card, score-network order.

    ``gather node_attr[edge_dst] -> per-group FC + tensor product -> mask -> scatter-mean onto
    edge_src -> batch norm -> residual``. The scatter is a dense ``[N, E]`` one-hot matmul
    built once per static graph (tt-atom's form, ``tt_atom/model.py``); the mask scales the
    messages and is what the divisor sums, so a node with every edge masked gets
    ``0 / eps = 0`` rather than NaN, which is the all-masked rule of D-dfd-orch-10.

    *edge_tp* picks the per-edge FC + tensor product: ``"gemm"`` (:class:`DeviceEdgeTP`) or
    ``"tile"`` (:class:`~tt_bio.diffdock.edge_tile.DeviceEdgeTile`, one fused Blackhole kernel).
    The tile kernel writes its own column order; the 0/1 permutation back to e3nn's commutes
    with the scatter, so it is applied on node rows after it.
    """

    def __init__(self, device, layer, *, dtype=None, edge_tp: str = "gemm"):
        import ttnn
        if layer.residual_first:
            raise NotImplementedError("the confidence model's residual-first order is not ported yet")
        self.ttnn, self.device, self.layer = ttnn, device, layer
        self.dtype = dtype or ttnn.float32
        self.fcs = fcs = list(layer.fc) if layer.edge_groups > 1 else [layer.fc]
        self.in_dim, self.out_dim = layer.in_irreps.dim, layer.out_irreps.dim
        self.out_pad = pad32(self.out_dim)
        self.perm = None
        # The tile kernel reads its node rows and its FC activations at bf16, so a tile layer
        # gathers both from tables rounded to it. gemm layers keep the exact three-slice gather.
        self.slices = 1 if edge_tp == "tile" else 3
        if edge_tp == "gemm":
            self.tps = [DeviceEdgeTP(device, layer.tp, fc, dtype=self.dtype) for fc in fcs]
            self.ckc = self.tps[0].ckc
        elif edge_tp == "tile":
            from tt_bio.diffdock.edge_tile import DeviceEdgeTile
            if device.arch() != ttnn.Arch.BLACKHOLE:
                raise NotImplementedError("the fused edge-tile kernel is Blackhole only")
            self.tps = [DeviceEdgeTile(device, layer.tp, fc) for fc in fcs]
            perm = self.tps[0].plan.perm
            if any(not torch.equal(t.plan.perm, perm) for t in self.tps[1:]):
                raise ValueError("edge groups disagree on the kernel column order")
            self.perm = ttnn.from_torch(_pad2(perm, perm.shape[0], self.out_pad).float(),
                                        dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT,
                                        device=device)
            self.ckc = ttnn.types.BlackholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True)
        else:
            raise ValueError(f"edge_tp must be gemm or tile, not {edge_tp!r}")
        bn = layer.batch_norm
        scale = torch.ones(self.out_pad, dtype=torch.float64)
        shift = torch.zeros(self.out_pad, dtype=torch.float64)
        if bn is not None:
            im = iv = 0
            for term, sl in zip(bn.irreps, bn.irreps.slices()):
                norm = (bn.running_var[iv:iv + term.mul].double() + bn.eps).pow(-0.5)
                if bn.affine:
                    norm = norm * bn.weight[iv:iv + term.mul].double()
                s = norm.repeat_interleave(2 * term.l + 1)
                scale[sl] = s
                if term.l == 0 and term.p == 1:
                    b = bn.bias[im:im + term.mul].double() if bn.affine else 0.0
                    shift[sl] = b - bn.running_mean[im:im + term.mul].double() * norm
                    im += term.mul
                iv += term.mul
        up = lambda t: ttnn.from_torch(t.float().reshape(1, -1), dtype=self.dtype,
                                       layout=ttnn.TILE_LAYOUT, device=device)
        self.bn_scale, self.bn_shift = up(scale), up(shift)
        self._split = {}

    def graph(self, edge_index: Tensor, n_out: int, n_in: int):
        """A static graph; its card half is uploaded per edge group by :meth:`_groups`."""
        E = edge_index.shape[1]
        if E % TILE or n_out % TILE:
            raise ValueError(f"edges {E} and nodes {n_out} must be multiples of {TILE}")
        return dict(E=E, n_out=n_out, edge_index=edge_index)

    def fc1_split(self, ns: int):
        """The first FC layer of every edge group cut into its three input blocks.

        The score network's edge input is ``cat([edge_attr, x[src, :ns], x[dst, :ns]])``, so
        ``e @ W1 = edge_attr @ W1a + (x @ W1s)[src] + (x @ W1d)[dst]``: the node halves are
        multiplied on node rows and gathered, and the concatenated edge block never exists.
        ``W1s``/``W1d`` take the whole padded node row and are zero past ``ns``. The bias is the
        edge TP's own, including the tile kernel's folded-bias lane.
        """
        if ns not in self._split:
            up = lambda t: self.ttnn.from_torch(t.float(), dtype=self.dtype,
                                                layout=self.ttnn.TILE_LAYOUT, device=self.device)
            self._split[ns] = [
                tuple(up(t) for t in fc1_blocks(fc, ns, pad32(self.in_dim),
                                                getattr(tp, "plan", None)))
                for fc, tp in zip(self.fcs, self.tps)]
        return self._split[ns]

    def _groups(self, g, sizes):
        """Per edge group, per power-of-two block of it: ``(start, rows, src, dst, S)`` with the
        uint32 gather indices and the dense scatter as one ``[node block, rows]`` piece per
        node block, uploaded once per graph.

        One scatter over the whole edge axis would be a matmul keyed on the sum of the group
        sizes and on the node count, so every complex would compile its own. The blocks
        partition the edges and the nodes (:func:`blocks`), so the sum over edge blocks of the
        stacked node blocks is the same reduction and every matmul is keyed on powers of two.
        """
        key = ("groups", sizes)
        if key not in g:
            ttnn, out, lo = self.ttnn, [], 0
            up = lambda r: ttnn.from_torch(r.to(torch.int32).reshape(1, -1), dtype=ttnn.uint32,
                                           layout=ttnn.ROW_MAJOR_LAYOUT, device=self.device)
            for n in sizes:
                group = []
                for a, k in blocks(n):
                    src, dst = (r[lo + a:lo + a + k] for r in g["edge_index"])
                    S = torch.zeros(g["n_out"], k)
                    S[src, torch.arange(k)] = 1.0
                    # 0/1, and the scatter is a sum of exact products.
                    group.append((a, k, up(src), up(dst), [
                        ttnn.from_torch(S[b:b + m], dtype=exact01_dtype(self.device, self.dtype),
                                        layout=ttnn.TILE_LAYOUT, device=self.device)
                        for b, m in node_blocks(g["n_out"])]))
                out.append(group)
                lo += n
            g[key] = out
        return g[key]

    def pose_graph(self, lay: dict, cut: int):
        """Upload the blocks of a :func:`pose_layout` a layer cut at padded row *cut* sees.

        Per block the one-pose 0/1 scatter ``S [n_out, e]`` and the gathers of each edge's
        source and destination row, ``S.T`` and ``G [e, n_in]``, each held once per pose
        because ``ttnn.matmul`` wants equal batch dimensions.
        """
        ttnn, P = self.ttnn, lay["P"]
        dt = exact01_dtype(self.device, self.dtype)
        up = lambda m: ttnn.from_torch(m.expand(P, *m.shape).contiguous(), dtype=dt,
                                       layout=ttnn.TILE_LAYOUT, device=self.device)
        blocks, nbytes = [], 0
        for b in lay["blocks"]:
            if b["at"] >= cut:
                break
            k, e = b["src"].numel(), b["e"]
            n_o, n_i = lay["sets"][b["out_set"]], lay["sets"][b["in_set"]]
            S, G = torch.zeros(n_o, e), torch.zeros(e, n_i)
            S[b["src"], torch.arange(k)] = 1.0
            G[torch.arange(k), b["dst"]] = 1.0
            blocks.append(dict(b, S=up(S), src=up(S.T), dst=up(G)))
            nbytes += P * e * (2 * n_o + n_i) * (2 if dt == ttnn.bfloat16 else 4)
        return dict(blocks=blocks, P=P, E=cut, sets=lay["sets"], node_at=lay["node_at"],
                    nbytes=nbytes)

    def gather(self, g, table, side: str, lo: int, n: int, idx=None):
        """Rows of *table* at the *side* (``src`` or ``dst``) node of edges ``[lo, lo + n)``.

        A dense graph gathers through *idx*, its row blocks (:func:`gather_rows`). A pose graph
        multiplies each block's one-pose 0/1 matrix into that pose's rows of the table, which
        rounds an fp32 table to bf16 as one slice does.
        """
        if "blocks" not in g:
            return gather_rows(table, idx, self.slices)
        ttnn, P, d, parts = self.ttnn, g["P"], table.shape[-1], []
        for b in g["blocks"]:
            if not lo <= b["at"] < lo + n:
                continue
            k = b["out_set" if side == "src" else "in_set"]
            a, rows = g["node_at"][k], g["sets"][k]
            tab = ttnn.reshape(table[a:a + P * rows, :], (P, rows, d))
            got = ttnn.matmul(b[side], tab, compute_kernel_config=self.ckc, dtype=table.dtype)
            parts.append(ttnn.reshape(got, (P * b["e"], d)))
        return parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=0)

    def _cut(self, g, x, sizes):
        """*x* cut into the row blocks of :meth:`_groups`, in order."""
        out, lo = [], 0
        for n, group in zip(sizes, self._groups(g, sizes)):
            out += [x if k == x.shape[0] else x[lo + a:lo + a + k, :] for a, k, *_ in group]
            lo += n
        return out

    def scatter(self, g, parts, sizes):
        """Sum edge rows onto their source nodes: ``[n_out, d]``.

        *parts* are the row blocks of :meth:`_groups` in order on a dense graph, and the edge
        groups in order on a pose graph.
        """
        ttnn = self.ttnn
        mm = lambda s, m: ttnn.matmul(s, m, compute_kernel_config=self.ckc, dtype=self.dtype)
        if "blocks" not in g:
            s = None
            for x, S in zip(parts, (S for group in self._groups(g, sizes) for *_, S in group)):
                part = _stack(mm(Sb, x) for Sb in S)
                s = part if s is None else ttnn.add(s, part)
            return s
        x = _stack(parts)
        P, d, out = g["P"], x.shape[-1], [None] * len(g["sets"])
        for b in g["blocks"]:
            rows = g["sets"][b["out_set"]]
            s = mm(b["S"], ttnn.reshape(x[b["at"]:b["at"] + P * b["e"], :], (P, b["e"], d)))
            s = ttnn.reshape(s, (P * rows, d))
            out[b["out_set"]] = s if out[b["out_set"]] is None else ttnn.add(out[b["out_set"]], s)
        out = [ttnn.zeros((P * rows, d), dtype=self.dtype, layout=ttnn.TILE_LAYOUT,
                          device=self.device) if t is None else t
               for t, rows in zip(out, g["sets"])]
        return _stack(out)

    def inv_degree(self, g, edge_mask, sizes):
        """``1 / max(sum of the mask over a node's edges, eps)``, ``[n_out, 1]``.

        It depends on the graph and the mask only, so layers that share both share it. *sizes*
        are the edge group sizes of the layer asking, which name the blocks already uploaded.
        """
        ttnn = self.ttnn
        parts = [edge_mask] if "blocks" in g else self._cut(g, edge_mask, sizes)
        return ttnn.reciprocal(ttnn.clamp(self.scatter(g, parts, sizes),
                                          min=float(torch.finfo(torch.float32).eps)))

    def _mm(self, x, w):
        """``x @ w`` for node rows *x*, in power-of-two blocks (:func:`node_blocks`)."""
        return per_block(lambda t: self.ttnn.matmul(t, w, compute_kernel_config=self.ckc,
                                                    dtype=self.dtype), x, node_blocks)

    def warm(self, ns=None, graphs=None):
        """One pass over zeros with a block of every size on every row axis, so every kernel
        this layer can ask for is compiled. *ns* as in :meth:`__call__`. The edge groups share
        their shapes, so the first carries the blocks and the rest are one tile. *graphs* holds
        the graph per group count across layers; the caller frees it. Needs ``conv.BLOCK_CAP``
        and ``conv.NODE_CAP``: without a largest block the set of sizes has no end.
        """
        from tt_bio.diffdock import conv
        if not (conv.BLOCK_CAP and conv.NODE_CAP):
            raise ValueError("no largest row block (conv.BLOCK_CAP, conv.NODE_CAP), so no finite "
                             "set to warm")
        n, G = (2 * conv.NODE_CAP - 1) * TILE, len(self.tps)
        sizes = [(2 * conv.BLOCK_CAP - 1) * TILE] + [TILE] * (G - 1)
        E = sum(sizes)
        graphs = {} if graphs is None else graphs
        if G not in graphs:
            graphs[G] = self.graph(torch.zeros(2, E, dtype=torch.long), n, n)
        zeros = lambda rows, width: to_device(self.device, torch.zeros(rows, width))
        width = self.fcs[0][0].weight.shape[1] - 2 * (ns or 0)
        mask = self.ttnn.from_torch(torch.zeros(E, 1), dtype=self.ttnn.float32,
                                    layout=self.ttnn.TILE_LAYOUT, device=self.device)
        self(zeros(n, self.in_dim), graphs[G], [zeros(k, width) for k in sizes],
             zeros(E, self.layer.sh_irreps.dim), mask, ns=ns)

    def __call__(self, node_attr, g, edge_attr_groups, edge_sh, edge_mask, ns=None,
                 out_attr=None, inv_degree=None):
        """*node_attr* is ``[N, pad32(in_dim)]`` TILE.

        *edge_attr_groups* are TILE ``[E_g, pad32(F)]`` blocks partitioning the edges in order,
        *edge_sh* ``[E, pad32(sh)]`` TILE and *edge_mask* ``[E, 1]`` TILE. With *ns* set they
        are the bare edge attributes instead, and the node halves of the edge input are built
        here from *node_attr* (:meth:`fc1_split`), so a stack of layers never leaves the card.
        *out_attr* is the table the messages land in when it is not *node_attr* (a cross group
        of the confidence model): the ``x[src]`` half of the edge input is read from it.
        *inv_degree* is :meth:`inv_degree` of this graph and mask when the caller already has it.
        """
        ttnn = self.ttnn
        ckc = self.ckc
        # Rounding the table first gives the kernel the bits it would round an exact copy to.
        x1 = ttnn.typecast(node_attr, ttnn.bfloat16) if self.slices == 1 else node_attr
        sizes = tuple(int(ea.shape[0]) for ea in edge_attr_groups)
        # A pose graph takes each edge group whole; a dense one in power-of-two row blocks.
        groups = ([[(0, n, None, None)] for n in sizes] if "blocks" in g
                  else self._groups(g, sizes))
        msgs, lo = [], 0
        for gi, (tp, ea, group) in enumerate(zip(self.tps, edge_attr_groups, groups)):
            if ns is not None:
                w1a, w1s, w1d, b1 = self.fc1_split(ns)[gi]
                at_src = self._mm(node_attr if out_attr is None else out_attr, w1s)
                at_dst = self._mm(node_attr, w1d)
            # A kernel compiled per row count runs per power-of-two block: the first FC layer,
            # the gathers, the scatter and a gemm product. The tile kernel takes its row count
            # at run time, so it and the eltwise ops around it run once over the edge group.
            for span in ([[b] for b in group] if tp.row_keyed else [group]):
                a, n = span[0][0], sum(b[1] for b in span)
                cut = lambda t: [_rows(t, b[0] - a, b[1]) for b in span]
                take = lambda table, side: self.gather(
                    g, table, side, lo + a, n, [(b[2 + (side == "dst")], b[1]) for b in span])
                e, h = _rows(ea, a, n), None
                if ns is not None:
                    h = _stack(ttnn.linear(x, w1a, bias=b1, compute_kernel_config=ckc,
                                           dtype=self.dtype) for x in cut(e))
                    h = ttnn.add(h, take(at_src, "src"))
                    h = ttnn.relu(ttnn.add(h, take(at_dst, "dst")))
                msg = tp(e, take(x1, "dst"), _rows(edge_sh, lo + a, n), h=h)
                msgs += cut(ttnn.multiply(msg, _rows(edge_mask, lo + a, n)))
            lo += sizes[gi]
        s = self.scatter(g, msgs, sizes)
        if self.perm is not None:
            s = self._mm(s, self.perm)
        out = ttnn.multiply(s, self.inv_degree(g, edge_mask, sizes) if inv_degree is None
                            else inv_degree)
        if self.layer.batch_norm is not None:
            out = ttnn.add(ttnn.multiply(out, self.bn_scale), self.bn_shift)
        if self.layer.residual:
            res = node_attr
            if res.shape[-1] != self.out_pad:
                res = ttnn.pad(res, [(0, 0), (0, self.out_pad - res.shape[-1])], value=0.0)
            out = ttnn.add(out, res)
        return out


def _rows(t, at: int, n: int):
    """Rows ``[at, at + n)`` of *t*, which is *t* itself when that is all of it."""
    return t if n == t.shape[0] else t[at:at + n, :]


def _stack(parts):
    """Row blocks back into one tensor."""
    import ttnn
    parts = list(parts)
    return parts[0] if len(parts) == 1 else ttnn.concat(parts, dim=0)


def pose_blocks(edge_index: Tensor, lo: int, hi: int, node_sets, n_poses: int):
    """Edges ``[lo, hi)`` as *n_poses* copies of one graph, or None when they are not.

    The static graph is one pose tiled over the poses, so the dense ``[N, E]`` scatter of a
    block is the same ``[n, e]`` matrix *n_poses* times on the diagonal, and the gather its
    transpose. This finds that one matrix. *node_sets* are ``(start, n)`` per node type: pose
    ``p`` owns nodes ``start + p * n .. start + (p + 1) * n``. Edges that touch a node outside
    every set are the layout's dead padding and are left out.

    Returns ``rows`` (``[n_poses, e]``, the edge rows of each pose in order), the pose-local
    ``src`` and ``dst`` (``[e]``) and the node set each indexes, ``out_set`` and ``in_set``.
    """
    def locate(nodes):
        which = torch.full_like(nodes, -1)
        pose, local = torch.zeros_like(nodes), torch.zeros_like(nodes)
        for k, (start, n) in enumerate(node_sets):
            hit = (nodes >= start) & (nodes < start + n * n_poses)
            which[hit] = k
            pose[hit] = (nodes[hit] - start) // n
            local[hit] = (nodes[hit] - start) % n
        return which, pose, local

    (ws, ps, ls), (wd, pd, ld) = locate(edge_index[0, lo:hi]), locate(edge_index[1, lo:hi])
    real = (ws >= 0) & (wd >= 0)
    if not real.any() or (ps != pd)[real].any():
        return None
    out_set, in_set = int(ws[real][0]), int(wd[real][0])
    if (ws[real] != out_set).any() or (wd[real] != in_set).any():
        return None
    at = torch.nonzero(real).reshape(-1)
    order = at[torch.sort(ps[at], stable=True).indices]
    if order.numel() % n_poses:
        return None
    rows = order.reshape(n_poses, -1)
    src, dst = ls[rows], ld[rows]
    if (ps[rows] != torch.arange(n_poses)[:, None]).any() or (src != src[0]).any() \
            or (dst != dst[0]).any():
        return None
    return dict(rows=rows + lo, src=src[0], dst=dst[0], out_set=out_set, in_set=in_set)


def stack_layout(edge_index: Tensor, n_p: int, plan, n_in_p: int | None = None):
    """The padded edge layout a stack of convolutions runs over: ``(ei, pos)``.

    A layer sees edges ``[:cut]`` split into FC groups at *splits*, and every block a layer
    reads has to start on a multiple of 32, so the blocks between consecutive cut/split
    boundaries are each padded onto the row grid (:func:`~tt_bio.diffdock.conv.bucket`) with dead ``pad -> pad`` edges. *pos* maps an unpadded
    boundary to its row in the padded layout; *ei* is the padded edge index.

    A dead row points at the pad node of each side: *n_p* out, *n_in_p* in, which differ only
    for a convolution whose destination node set is not its source (the centre head scatters
    into poses, the torsion head into bonds). *n_in_p* defaults to *n_p*.

    Shared by :meth:`DeviceConvModule.run_stack`, which uploads host edge features into this
    layout, and :class:`tt_bio.diffdock.device_loop.ResidentStack`, which keeps them on the
    card -- the two cannot drift apart because the layout is computed in one place.

    Also returns ``blocks``, ``(lo, hi, extra)`` per block: the source rows and the dead rows
    after them.
    """
    n_in_p = n_p if n_in_p is None else n_in_p
    E = edge_index.shape[1]
    bounds = sorted({0, E} | {c for c, _ in plan} | {x for _, sp in plan for x in sp or ()})
    pos, cols, blocks, at = {}, [], [], 0
    for lo, hi in zip(bounds, bounds[1:]):
        pos[lo] = at
        n = hi - lo
        extra = bucket(n) - n
        cols.append(torch.cat([edge_index[:, lo:hi],
                               torch.tensor([[n_p - 1], [n_in_p - 1]]).expand(2, extra)], 1))
        blocks.append((lo, hi, extra))
        at += n + extra
    pos[E] = at
    return torch.cat(cols, 1), pos, blocks


def pose_layout(edge_index: Tensor, plan, node_sets, n_poses: int):
    """The per-pose form of :func:`stack_layout`, or None when a block is not a tiling.

    Every block between consecutive cut/split boundaries is laid out pose-major with each
    pose's edges padded to a multiple of 32, and every node set pose-major with each pose's
    nodes padded likewise, so a block of edge rows or a set of node rows reshapes to
    ``[P, rows, d]`` on tile boundaries and one ``[P, n, e]`` matmul scatters all poses.

    ``edges`` and ``nodes`` give the source row of every layout row (-1: a dead row),
    ``pos`` maps an unpadded edge boundary to its layout row, ``node_at`` is the first row of
    each node set and ``sets`` its padded rows per pose. ``blocks`` are :func:`pose_blocks`
    results with ``at`` (first layout row) and ``e`` (padded edges per pose).
    """
    P, E = n_poses, edge_index.shape[1]
    bounds = sorted({0, E} | {c for c, _ in plan} | {x for _, sp in plan for x in sp or ()})
    sets = [pad32(n) for _, n in node_sets]
    node_at = [P * sum(sets[:k]) for k in range(len(sets))]
    nodes = torch.full((P * sum(sets),), -1)
    for (start, n), at, rows in zip(node_sets, node_at, sets):
        nodes.view(-1)[at:at + P * rows].view(P, rows)[:, :n] = start + torch.arange(P * n).view(P, n)
    pos, edges, blocks, at = {}, [], [], 0
    for lo, hi in zip(bounds, bounds[1:]):
        b = pose_blocks(edge_index, lo, hi, node_sets, P)
        if b is None:
            return None
        e = pad32(b["src"].numel())
        rows = torch.full((P, e), -1)
        rows[:, :b["src"].numel()] = b["rows"]
        pos[lo] = at
        blocks.append(dict(at=at, e=e, src=b["src"], dst=b["dst"], out_set=b["out_set"],
                           in_set=b["in_set"]))
        edges.append(rows.reshape(-1))
        at += P * e
    pos[E] = at
    return dict(P=P, edges=torch.cat(edges), nodes=nodes, pos=pos, node_at=node_at, sets=sets,
                blocks=blocks, nbytes=0)


class GraphCache:
    """Uploaded static graphs (gather index + dense ``[n_out, E]`` bf16 scatter), keyed by shape
    and checked by content, least recently used out first.

    The static network reuses one edge index across layers and steps (masks carry what moves),
    so the conv modules of one network share a cache and each graph crosses to the card once
    per rollout instead of once per call. A dense rollout touches six: the receptor, ligand and main
    stacks, the main stack's last layer and the two heads. A screening run brings new shapes
    with every complex, so past *size* entries the oldest is freed on the card.
    """

    def __init__(self, size: int = 16):
        from collections import OrderedDict
        self.size, self.entries = size, OrderedDict()

    def get(self, key, edge_index: Tensor, build) -> dict:
        hit = self.entries.get(key)
        if hit is None or not torch.equal(hit[0], edge_index):
            if hit is not None:
                _free(hit[1])
            hit = self.entries[key] = (edge_index, build())
        self.entries.move_to_end(key)
        while len(self.entries) > self.size:
            _free(self.entries.popitem(last=False)[1][1])
        return hit[1]

    def clear(self) -> None:
        """Free every graph on the card."""
        while self.entries:
            _free(self.entries.popitem()[1][1])

    def nbytes(self) -> int:
        """Card bytes held: per edge group the bf16 scatter and its two uint32 indices; a pose
        graph or a host layout reports its own."""
        return sum(g["nbytes"] if "nbytes" in g else
                   sum(g["n_out"] * n * 2 + n * 8 for k in g if isinstance(k, tuple) for n in k[1])
                   for _, g in self.entries.values())


def _free(g) -> None:
    import ttnn
    if isinstance(g, ttnn.Tensor):
        ttnn.deallocate(g)
    elif isinstance(g, (dict, list, tuple)):
        for v in (g.values() if isinstance(g, dict) else g):
            _free(v)


class DeviceConvModule(torch.nn.Module):
    """A host :class:`~tt_bio.diffdock.conv.TensorProductConvLayer` whose arithmetic runs on
    the card: same call signature, so it drops into :class:`~tt_bio.diffdock.score_model.ScoreModel`
    in place of the host layer and the rest of the network does not change.

    Each call pads the node axes to :func:`~tt_bio.diffdock.graph.pad_count` and every edge
    group to a multiple of 32 with dead edges ``pad -> pad`` (mask 0), uploads, runs
    :class:`DeviceConvLayer` and reads the result back. With *grade* set it also runs the host
    layer in float64 on the same inputs and appends ``{pcc, max_rel_err, rel_frobenius}`` to
    :attr:`log`, so a full forward reports every convolution against its own golden.
    """

    def __init__(self, device, layer, *, dtype=None, grade: bool = False, name: str = "",
                 graphs: GraphCache | None = None, edge_tp: str = "gemm"):
        super().__init__()
        import copy
        self.name, self.log = name, []
        #: uploaded static graphs, shared by the modules built together (:class:`GraphCache`)
        self.graphs = GraphCache() if graphs is None else graphs
        #: wall seconds spent inside :meth:, summed over calls. Upload, the device ops
        #: and the read-back: everything this module owns. The rest of a step is host glue, so
        #: 1 - sum(secs) / step is the card's idle fraction in the untraced form.
        self.secs = 0.0
        #: Per-layer device seconds and rows, filled only when :attr: is on.
        self.layer_secs, self.layer_rows = 0.0, 0
        self.host = copy.deepcopy(layer).double() if grade else None
        #: :meth:`run_stack` may carry this layer. Grading needs every layer's input on the host.
        self.resident = not grade
        self.layer = layer
        self.dev = DeviceConvLayer(device, copy.deepcopy(layer).float(), dtype=dtype,
                                   edge_tp=edge_tp)

    #: Set by an attribution script: time and synchronise around every layer of a stack, so
    #: ``layer_secs`` is that layer's own device time rather than the stack's. Off by default,
    #: because the synchronisation is itself a cost no shipped rollout should pay.
    time_layers = False

    #: Run a tile stack over :func:`pose_layout` when the caller names the poses. Off until the
    #: card A/B against the dense form is in (state/dfd/PERF.md).
    pose_stack = False

    def _graph(self, ei: Tensor, n_out_p: int, n_in_p: int) -> dict:
        return self.graphs.get((tuple(ei.shape), n_out_p, n_in_p), ei,
                               lambda: self.dev.graph(ei, n_out_p, n_in_p))

    @staticmethod
    def run_stack(mods, node_attr, edge_index, edge_attr, edge_sh, edge_mask, ns, plan,
                  poses=None):
        """A stack of convolutions with the node features on the card from first to last.

        The host form (:func:`tt_bio.diffdock.static_net.run_stack`) concatenates
        ``[edge_attr, x[src, :ns], x[dst, :ns]]`` per layer, pads it, uploads it and reads the
        nodes back. Here the edge attributes, harmonics and mask cross once per stack, the edge
        input is built on the card (:meth:`DeviceConvLayer.fc1_split`) and one read-back ends
        it. *plan* is ``[(cut, splits)]`` per layer: the layer sees edges ``[:cut]``, split into
        FC groups at the offsets *splits* (None: one group). Out nodes = in nodes.

        *poses* is ``(node_sets, n_poses)`` of :func:`pose_blocks` when the graph is one pose
        tiled. A stack of tile layers then gathers and scatters per pose (:func:`pose_layout`),
        a tenth of the dense scatter's products at ten poses.
        """
        import time
        import ttnn
        from tt_bio.diffdock.graph import pad_count
        t0 = time.perf_counter()
        E, N = edge_index.shape[1], node_attr.shape[0]
        n_p = pad_count(N)
        graphs, lay = mods[0].graphs, None
        if poses is not None and DeviceConvModule.pose_stack and all(
                mod.dev.slices == 1 for mod in mods):
            key = ("layout", E, N, tuple((c, tuple(sp or ())) for c, sp in plan))
            lay = graphs.get(key, edge_index,
                             lambda: pose_layout(edge_index, plan, *poses) or {"nbytes": 0})
        if lay and "blocks" in lay:
            pos, edges, nodes = lay["pos"], lay["edges"], lay["nodes"]
        else:
            lay = None
            ei, pos, blocks = stack_layout(edge_index, n_p, plan)
            edges = torch.cat([torch.cat([torch.arange(lo, hi), torch.full((extra,), -1)])
                               for lo, hi, extra in blocks])
            nodes = torch.cat([torch.arange(N), torch.full((n_p - N,), -1)])
        # index -1 picks the zero row appended here: a dead row carries zeros and mask 0
        take = lambda t, at: torch.cat([t.float(), t.new_zeros(1, t.shape[1]).float()])[at]
        d = mods[0].dev.device
        ea, sh = to_device(d, take(edge_attr, edges)), to_device(d, take(edge_sh, edges))
        m = ttnn.from_torch(take(edge_mask.reshape(E, 1), edges), dtype=ttnn.float32,
                            layout=ttnn.TILE_LAYOUT, device=d)
        x = to_device(d, take(node_attr, nodes))
        rows, inv = {}, {}
        rows_of = lambda a, b: rows.setdefault((a, b), (ea[a:b, :], sh[a:b, :], m[a:b, :]))
        for mod, (cut, splits) in zip(mods, plan):
            c = pos[cut]
            edges = [0, *(pos[x] for x in splits or ()), c]
            if len(edges) - 1 != len(mod.dev.tps):
                raise ValueError(f"{mod.name}: {len(edges) - 1} edge groups for "
                                 f"{len(mod.dev.tps)} FC blocks")
            if lay is None:
                g = mod._graph(ei[:, :c], n_p, n_p)
            else:
                g = graphs.get(("poses", E, N, cut), edge_index[:, :cut],
                               lambda: mod.dev.pose_graph(lay, c))
            t1 = time.perf_counter() if DeviceConvModule.time_layers else None
            if c not in inv:  # layers over the same cut share the graph and the mask
                inv[c] = mod.dev.inv_degree(g, rows_of(0, c)[2],
                                            tuple(b - a for a, b in zip(edges, edges[1:])))
            x = mod.dev(x, g, [rows_of(a, b)[0] for a, b in zip(edges, edges[1:])],
                        rows_of(0, c)[1], rows_of(0, c)[2], ns=ns, inv_degree=inv[c])
            if t1 is not None:
                # attribution only: without the sync a layer is charged for queueing, not work
                ttnn.synchronize_device(d)
                mod.layer_secs += time.perf_counter() - t1
                mod.layer_rows += c
        dim, real = mods[-1].layer.out_irreps.dim, nodes >= 0
        out = node_attr.new_zeros(N, dim)
        out[nodes[real]] = ttnn.to_torch(x)[real, :dim].to(node_attr.dtype)
        mods[0].secs += time.perf_counter() - t0
        return out

    def forward(self, node_attr, edge_index, edge_attr, edge_sh, out_nodes=None,
                reduce="mean", edge_weight=1.0, edge_mask=None, edge_chunk=None):
        import time
        import ttnn
        from tt_bio.diffdock.graph import pad_count
        _t0 = time.perf_counter()
        if reduce != "mean" or not (isinstance(edge_weight, float) and edge_weight == 1.0):
            raise NotImplementedError("the card layer is the released model's: mean, unweighted")
        E = edge_index.shape[1]
        if E == 0:
            return self.layer(node_attr, edge_index, edge_attr, edge_sh, out_nodes=out_nodes)
        N = node_attr.shape[0]
        n_out = out_nodes or N
        n_in_p, n_out_p = pad_count(N), pad_count(n_out)
        groups = list(edge_attr) if isinstance(edge_attr, (list, tuple)) else [edge_attr]
        mask = torch.ones(E) if edge_mask is None else edge_mask.reshape(E).float()
        cols, attrs, shs, masks, lo = [], [], [], [], 0
        for a in groups:
            n = a.shape[0]
            extra = bucket(n) - n
            ei = torch.cat([edge_index[:, lo:lo + n],
                            torch.tensor([[n_out_p - 1], [n_in_p - 1]]).expand(2, extra)], 1)
            cols.append(ei)
            attrs.append(torch.nn.functional.pad(a.float(), (0, 0, 0, extra)))
            shs.append(torch.nn.functional.pad(edge_sh[lo:lo + n].float(), (0, 0, 0, extra)))
            masks.append(torch.nn.functional.pad(mask[lo:lo + n], (0, extra)))
            lo += n
        ei, sh, m = torch.cat(cols, 1), torch.cat(shs), torch.cat(masks)
        d = self.dev.device
        table = torch.nn.functional.pad(node_attr.float(),
                                        (0, pad32(node_attr.shape[1]) - node_attr.shape[1],
                                         0, n_in_p - N))
        g = self._graph(ei, n_out_p, n_in_p)
        out = self.dev(ttnn.from_torch(table, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT,
                                       device=d),
                       g, [to_device(d, a) for a in attrs], to_device(d, sh),
                       ttnn.from_torch(m.reshape(-1, 1), dtype=ttnn.float32,
                                       layout=ttnn.TILE_LAYOUT, device=d))
        out = ttnn.to_torch(out)[:n_out, :self.layer.out_irreps.dim].to(node_attr.dtype)
        self.secs += time.perf_counter() - _t0
        if self.host is not None:
            with torch.no_grad():
                ref = self.host(node_attr.double(), edge_index,
                                [a.double() for a in groups] if len(groups) > 1
                                else groups[0].double(), edge_sh.double(), out_nodes=out_nodes,
                                edge_mask=edge_mask)
            r, o = ref.flatten(), out.double().flatten()
            self.log.append(dict(
                edges=E, nodes=N, out_nodes=n_out,
                pcc=float(torch.corrcoef(torch.stack([r, o]))[0, 1]) if r.numel() > 1 else None,
                max_rel_err=float((o - r).abs().max() / r.abs().max().clamp_min(1e-30)),
                rel_frobenius=float((o - r).norm() / r.norm().clamp_min(1e-30))))
        return out


def convs_on_device(model, device, *, dtype=None, grade: bool = False,
                    edge_tp: str = "gemm", gemm_modules=(), graphs: int = 16) -> dict:
    """Swap every convolution in *model* for a :class:`DeviceConvModule`, in place.

    *edge_tp* is the edge tensor-product form of every convolution except those whose path ends
    in one of *gemm_modules*, which keep the fp32 GEMM form. Returns ``{module path:
    DeviceConvModule}`` so a caller can read each one's grade log. *graphs* sizes the shared
    :class:`GraphCache`.
    """
    from tt_bio.diffdock.conv import TensorProductConvLayer
    swapped, graphs = {}, GraphCache(graphs)
    for path, mod in list(model.named_modules()):
        for name, child in list(mod._modules.items()):
            if isinstance(child, TensorProductConvLayer):
                full = f"{path}.{name}" if path else name
                mod._modules[name] = swapped[full] = DeviceConvModule(
                    device, child, dtype=dtype, grade=grade, name=full, graphs=graphs,
                    edge_tp="gemm" if full.endswith(tuple(gemm_modules)) else edge_tp)
    return swapped


#: Convolutions that keep the fp32 GEMM form when the rest run the edge-tile kernel. The torsion
#: head's bf16 kernel error broke the SE(3) check at step 18 (2 of 51 legs against a float64
#: reference); on GEMM every leg passes (state/dfd/PERF.md, D-dfd-orch-19).
TILE_GEMM_MODULES = ("tor_bond_conv",)


class DeviceScoreNetwork:
    """The score network with its 19 convolutions on a card, every pose of a step in one forward.

    Same interface as :class:`tt_bio.diffdock.score_model.HostScoreNetwork` (``config``,
    ``score_fn``, ``confidence``), so the rollout does not know a card is involved. Two things
    differ from the host class: the convolutions run through :class:`DeviceConvModule`, as one
    device-resident stack per edge set, and a step is one :func:`~tt_bio.diffdock.static_net.static_forward`
    over fixed-shape graphs instead of a loop over poses, which is what makes the shapes the same
    every step. The confidence model's 45 convolutions are swapped the same way, so the ranking
    pass runs the same device layers; its host glue (graph build, encoders, head) is unchanged.
    """

    on_device = True

    def __init__(self, host, device, *, edge_tp: str = "gemm",
                 confidence_edge_tp: str | None = None):
        self.host, self.device = host, device
        self.model, self.config = host.model, host.config
        form = lambda tp: dict(edge_tp=tp, gemm_modules=TILE_GEMM_MODULES if tp == "tile" else ())
        self.convs = convs_on_device(host.model, device, **form(edge_tp))
        # The ranking pass takes the rollout's form unless told otherwise: on the tile kernel its
        # card time is 2.1-2.5x lower and it ranked three graded pose sets exactly as the host does.
        self.confidence_convs = ({} if host.confidence_model is None
                                 else convs_on_device(host.confidence_model, device,
                                                      graphs=CONFIDENCE_GRAPHS,
                                                      **form(confidence_edge_tp or edge_tp)))
        self._confidence = (None if host.confidence_model is None
                            else DeviceConfidence(host.confidence_model, self.confidence_convs))

    def warm(self):
        """Compile every kernel a dock of any complex can ask this card for
        (:meth:`DeviceConvLayer.warm`). The two heads take their edge input whole; every other
        convolution builds it on the card."""
        graphs = {}
        for name, mod in self.convs.items():
            mod.dev.warm(None if name.endswith(("final_conv", "tor_bond_conv")) else self.model.ns,
                         graphs)
        for mod in self.confidence_convs.values():
            mod.dev.warm(self.host.confidence_model.ns, graphs)
        for g in graphs.values():
            _free(g)

    def score_fn(self, graph):
        from tt_bio.diffdock.conv import pad_nodes
        from tt_bio.diffdock.static_net import StaticComplex, static_forward

        lig, rec = graph.ligand, graph.receptor
        n_lig = lig["pos"].shape[0]
        rec_x = self.host._receptor_x(rec)
        built = {}

        def score(step):
            P = step.lig_pos.shape[0]
            if P not in built:      # one layout per batch size; the rollout keeps it fixed
                built[P] = StaticComplex.build(lig, rec_x, rec["pos"].float(),
                                               rec["edge_index"], P)
            c = built[P]
            lp = pad_nodes(step.lig_pos.reshape(P * n_lig, 3).float(), c.sg.n_lig_padded)
            with torch.no_grad():
                return static_forward(self.model, c, lp, step.t_tr, step.tr_sigma,
                                      step.rot_sigma, step.tor_sigma,
                                      crop_cutoff=step.crop_cutoff)

        return score

    def trace_body(self, graph, start: Tensor, cfg, bounds, noise):
        """``(body, read_poses)`` for a whole rollout on the card: what a trace capture records.

        ``body(t)`` issues step *t* -- score, guard, perturb and pose update -- into one pose
        buffer on the card and reads nothing back; ``read_poses()`` is the single read after the
        last step. *start* is the ``[n_poses, n_lig, 3]`` randomised start and *noise* the
        sampler's generator, drawn here in `sampling.sample`'s order, so a replay and
        ``sample(self.score_fn(graph), ...)`` take the same trajectory.
        """
        r = self._resident(graph, start, cfg, bounds, noise)
        return r.body, r.read_poses

    def _resident(self, graph, start: Tensor, cfg, bounds, noise):
        from tt_bio.diffdock.device_loop import DeviceRollout
        from tt_bio.diffdock.static_net import StaticComplex

        lig, rec = graph.ligand, graph.receptor
        c = StaticComplex.build(lig, self.host._receptor_x(rec), rec["pos"].float(),
                                rec["edge_index"], start.shape[0])
        return DeviceRollout(self.device, self.model, c, self.convs, start, lig["mask_rotate"],
                             cfg, bounds, noise, self.config.crop_beyond)

    def rollout(self, graph, start: Tensor, cfg, bounds, noise):
        """`sampling.sample` on the card: every step of :meth:`trace_body`, then one read.

        Poses, edge features and noise stay on the card for the whole rollout, where
        ``sample(self.score_fn(graph), ...)`` uploads every pose's edge features each step.
        Same seed, same trajectory. A pose held on an off-schedule score is marked failed where
        it stopped; one that comes back non-finite is marked failed and handed back at its
        start coordinates, the last finite ones the host holds.
        """
        from tt_bio.diffdock.sampling import Rollout, _nonfinite_rows

        r = self._resident(graph, start, cfg, bounds, noise)
        for t in range(cfg.steps):
            r.body(t)
        poses = r.read_poses()
        lost = _nonfinite_rows(poses, poses.shape[0])
        return Rollout(poses=torch.where(lost[:, None, None], start.float(), poses),
                       failed=lost | r.read_failed())

    def confidence(self, graph, poses: Tensor):
        """The host ranking pass with its interaction layers in :class:`DeviceConfidence`.

        The rollout's graphs stay on the card for the next ligand of the receptor. When the card
        refuses the ranking pass beside them, every cached graph is freed and the pass runs
        again, outside the handler so the refused attempt's tensors are gone too.
        """
        from tt_bio.size_limits import is_alloc_refusal
        run = lambda: self.host.confidence(graph, poses, convolve=self._confidence)
        try:
            return run()
        except Exception as exc:  # noqa: BLE001 -- anything but a refusal is re-raised
            if not is_alloc_refusal(exc):
                raise
        log.warning("the card refused the ranking pass beside the cached graphs; freeing them "
                    "and ranking again")
        for mod in (*self.convs.values(), *self.confidence_convs.values()):
            mod.graphs.clear()
        return run()


#: The confidence edge sets a pose changes: the ligand's radius graph and its two cross sets.
#: The receptor's three are the same for every pose and sit on the fine grid.
POSE_EDGES = ("lig", "lr", "la")

#: Grid bits for the pose-dependent sets: one bit is the next power of two. Their size moves
#: with every pose, and on a finer grid nearly every pose is a new shape, so a new set of
#: device programs. The padding is masked edges, at most as many as the real ones.
POSE_BITS = 1

#: A confidence pose touches nine graphs per layer, four of them the receptor's; an LRU of 8
#: would evict each one just before it is needed again.
CONFIDENCE_GRAPHS = 16


class DeviceConfidence:
    """The confidence model's interaction layers with every node table on the card.

    :meth:`ConfidenceModel.convolve <tt_bio.diffdock.confidence_model.ConfidenceModel.convolve>`
    walks the wiring; this object is its executor. Per pose the ligand's node table and its
    three edge sets cross to the card once, the receptor's two node tables and three edge sets
    once per receptor (the same host tensors for every pose and ligand), and one read-back of the
    ligand features ends the pass. The 41 convolutions are the :class:`DeviceConvModule`
    layers :func:`convs_on_device` put on the model, so nothing here is a second implementation.

    A group with no edges contributes zeros, as the host layer does (D-dfd-orch-10).
    """

    def __init__(self, model, convs: dict):
        from tt_bio.diffdock.confidence_model import WIRING
        self.model = model
        self.mods = [convs[f"conv_layers.{i}"] for i in range(len(model.conv_layers))]
        self.device = self.mods[0].dev.device
        #: edge set -> (out set, source set) in its stored direction
        self.ends = {es: (out, src) for out, src, es, flip in WIRING if not flip}
        self._held = {}
        self.first_layer = len(WIRING)
        self._same = {}                   # conv -> (out, src, edges, update), see _conv

    def _keep(self, key, src: Tensor, build):
        """*build()*'s upload for *key*, rebuilt only when *src* is a different host tensor."""
        hit = self._held.get(key)
        if hit is None or hit[0] is not src:
            if hit is not None and hit[1] is not None:
                _free(hit[1] if isinstance(hit[1], dict) else {"t": hit[1]})
            hit = self._held[key] = (src, build())
        return hit[1]

    def _edges(self, es, edges, rows):
        import ttnn
        ei, attr, sh = edges
        E = ei.shape[1]
        if E == 0:
            return None
        a, b = self.ends[es]
        extra = bucket(E, bits=POSE_BITS if es in POSE_EDGES else None) - E
        pad = lambda t: torch.nn.functional.pad(t.float(), (0, 0, 0, extra))
        return dict(
            ei=torch.cat([ei, torch.tensor([[rows[a] - 1], [rows[b] - 1]]).expand(2, extra)], 1),
            attr=to_device(self.device, pad(attr)), sh=to_device(self.device, pad(sh)),
            mask=ttnn.from_torch(pad(torch.ones(E, 1)), dtype=ttnn.float32,
                                 layout=ttnn.TILE_LAYOUT, device=self.device))

    def _conv(self, i, out, src, e, flip):
        """Convolution *i*, or the update it gave last time for these same card tensors.

        Only the first layer can repeat: its receptor groups read the receptor's own tables and
        edges, which :meth:`_keep` holds across poses and ligands, so four of its nine
        convolutions (the three largest edge sets) run once per receptor. Every later layer
        reads tables the layer before it made.
        """
        hit = self._same.get(i)
        if hit is None or hit[0] is not out or hit[1] is not src or hit[2] is not e:
            hit = (out, src, e, self._run(i, out, src, e, flip))
            if i < self.first_layer:
                self._same[i] = hit
        return hit[3]

    def _run(self, i, out, src, e, flip):
        import ttnn
        mod = self.mods[i]
        if e is None:
            return ttnn.zeros((int(out.shape[0]), mod.dev.out_pad), dtype=ttnn.float32,
                              layout=ttnn.TILE_LAYOUT, device=self.device)
        ei = torch.flip(e["ei"], dims=[0]) if flip else e["ei"]
        g = mod._graph(ei, int(out.shape[0]), int(src.shape[0]))
        return mod.dev(src, g, [e["attr"]], e["sh"], e["mask"], ns=self.model.ns, out_attr=out)

    @staticmethod
    def _combine(x, updates):
        import ttnn
        width = int(updates[0].shape[-1])
        if int(x.shape[-1]) < width:
            x = ttnn.pad(x, [(0, 0), (0, width - int(x.shape[-1]))], value=0.0)
        for u in updates:
            x = ttnn.add(x, u)
        return x

    def __call__(self, g: dict) -> Tensor:
        """Final ligand features ``[n_lig, width]`` on the host for one pose's graph *g*
        (:meth:`ConfidenceModel.ligand_side`)."""
        import time
        import ttnn
        from tt_bio.diffdock.graph import pad_count
        t0 = time.perf_counter()
        rows = {s: pad_count(x.shape[0]) for s, x in g["nodes"].items()}
        nodes = {s: self._keep(("node", s), x, lambda x=x, s=s: to_device(
                     self.device, torch.nn.functional.pad(x, (0, 0, 0, rows[s] - x.shape[0]))))
                 for s, x in g["nodes"].items()}
        edges = {es: self._keep(("edge", es), e[1], lambda es=es, e=e: self._edges(es, e, rows))
                 for es, e in g["edges"].items()}
        lig = self.model.convolve(nodes, edges, conv=self._conv, combine=self._combine)
        n_lig = g["nodes"]["lig"].shape[0]
        width = self.mods[-1].layer.out_irreps.dim
        out = ttnn.to_torch(lig)[:n_lig, :width].to(g["nodes"]["lig"].dtype)
        self.mods[0].secs += time.perf_counter() - t0
        return out
