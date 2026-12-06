"""RFD4-Proteina autoencoder on the device: encoder (structure -> 32-d local latent) and decoder
(latent + CA -> all-atom coordinates and 147-class residue logits).

Each half is the plain 12-block transformer `ae_fold` reduces the checkpoint to. The device runs the
blocks and the fused output head; the host builds the input features, projects them to the 768-d
stream in fp32, and does the head post-processing (`ae_fold.decode_heads` / `finish_decode`), so the
residue masking, argmax and atom masks are upstream's own arithmetic in fp32.

The input projection and the final LayerNorm + output head stay on the host. The head is N x 768 x 295,
and on the host it is exact; on the card it added a small common-mode logit error (every token's final
stream is nearly the same vector, so the result rounding repeats for every token).
The input projection because the card's matmul accumulates to about 2^-11 of the
summed |terms|, and the features mix absolute CA coordinates (nm) with a unit-scale 32-d latent: on
the device the coordinate terms swamp the latent's contribution. It is N x 214 x 768 (decoder) or
N x 1587 x 768 (encoder), milliseconds on the host, and the upload shrinks to 768 columns.

Precision: bf16 weights, an fp32 residual stream, fp32 attention scores with a HiFi4 fp32 softmax.
The token axis buckets to 32 (`token_axis`); padded and in-context keys carry upstream's additive
-1e4, so a valid row never reads a masked one and the stack needs no per-layer mask multiply (masked
rows stay finite and are dropped by the emit mask after the head).
"""

from __future__ import annotations

from typing import Any

import torch
import ttnn

from .. import ops
from ..tenstorrent import Module, fused_sdpa
from ..token_axis import TILE, bucketed_width
from . import ae_fold as AF
from .gate_res_fused import gate_res_fwd
from .ln_fwd_fused import ln_fwd_fused
from .swiglu_fused import swiglu_fwd_packed

_PRECISE = dict(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True)
_BLK_HIFI2 = dict(math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=False,
                  fp32_dest_acc_en=True, packer_l1_acc=True)


def _ckc():
    return ttnn.WormholeComputeKernelConfig(**_PRECISE)


def _mesh_world(device) -> int:
    if device is None:
        return 1
    fn = getattr(device, "get_num_devices", None)
    return int(fn()) if callable(fn) else 1


def _read_sharded(tt_tensor, device=None):
    dev = tt_tensor.device() if device is None else device
    if _mesh_world(dev) > 1:
        return ttnn.to_torch(tt_tensor, mesh_composer=ttnn.ConcatMeshToTensor(dev, dim=0))
    return ttnn.to_torch(tt_tensor)


def _ckc_hifi2():
    return ttnn.WormholeComputeKernelConfig(**_BLK_HIFI2)


class AEHalf(Module):
    """One folded AE half (`ae_fold.fold(sd, part)`) resident on the device."""

    def __init__(self, folded: dict, *, fast_on_device: bool = False):
        super().__init__({}, _ckc())
        dev = self.device
        self._fast_dev = bool(fast_on_device or _mesh_world(dev) > 1)
        self._tracer = None
        self._ae_seen: dict[tuple[int, int], int] = {}
        self._ae_traces: dict[tuple[int, int], Any] = {}
        w = lambda t, dt=ttnn.bfloat16: ttnn.from_torch(t.float().contiguous(), dtype=dt,  # noqa: E731
                                                       layout=ttnn.TILE_LAYOUT, device=dev)
        row = lambda t: w(t.reshape(1, -1), ttnn.float32)  # noqa: E731  (a linear's bias)
        vec = row  # a layer norm's affine, [1, D] fp32 like a bias
        self.ones = w(torch.ones(TILE, 1))  # the last 32-term reduction of `_row_mean`
        in_w_t = folded["in_w"].float().T.contiguous()  # [F, D]
        self.n_feat = int(in_w_t.shape[0])
        self.layers = []

        if self._fast_dev:
            self._ckc_ln = ttnn.WormholeComputeKernelConfig(
                math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=False,
            )
            self._ckc_blk = _ckc()
            self._qkvg_out_bf16 = True
            self._bf16_io = False
            self._shard_mapper = ttnn.ShardTensorToMesh(dev, dim=0) if _mesh_world(dev) > 1 else None
            self._concat_composer = ttnn.ConcatMeshToTensor(dev, dim=0) if _mesh_world(dev) > 1 else None
            gs = dev.compute_with_storage_grid_size()
            self._grid_size = gs
            self._core_grid = ttnn.CoreGrid(y=gs.y, x=gs.x) if hasattr(ttnn, "CoreGrid") else None
            self._sdpa_cfgs: dict[int, Any] = {}
            _minmm_cls = getattr(ttnn, "MinimalMatmulConfig", None)
            _has_minmm = _minmm_cls is not None and hasattr(getattr(ttnn, "experimental", None), "minimal_matmul")
            if _has_minmm:
                self._mm_cfg = _minmm_cls(
                    M_block_size=2, K_block_size=4, N_block_size=4,
                    subblock_h=2, subblock_w=2,
                    compute_with_storage_grid_size=gs,
                )
                self._mm_cfg_w12 = _minmm_cls(
                    M_block_size=2, K_block_size=4, N_block_size=8,
                    subblock_h=2, subblock_w=2,
                    compute_with_storage_grid_size=gs,
                )
                self._mm_cfg_768 = _minmm_cls(
                    M_block_size=4, K_block_size=4, N_block_size=2,
                    subblock_h=2, subblock_w=2,
                    compute_with_storage_grid_size=gs,
                )
                self._mm_cfg_w2 = _minmm_cls(
                    M_block_size=4, K_block_size=8, N_block_size=2,
                    subblock_h=2, subblock_w=2,
                    compute_with_storage_grid_size=gs,
                )
                self._mm_cfg_head = _minmm_cls(
                    M_block_size=2, K_block_size=4, N_block_size=1,
                    subblock_h=2, subblock_w=1,
                    compute_with_storage_grid_size=gs,
                )
            else:
                self._mm_cfg = None
                self._mm_cfg_w12 = None
                self._mm_cfg_768 = None
                self._mm_cfg_w2 = None
                self._mm_cfg_head = None
            row_bf16 = lambda t: w(t.reshape(1, -1), ttnn.bfloat16)  # noqa: E731

            def _split_hilo(t_f32: torch.Tensor):
                t_f32 = t_f32.float().contiguous()
                hi = t_f32.to(torch.bfloat16)
                lo = (t_f32 - hi.float()).to(torch.bfloat16)
                return (
                    ttnn.from_torch(hi, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
                    ttnn.from_torch(lo, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev),
                )

            self.f_pad = bucketed_width(self.n_feat, TILE)
            in_w_pad = torch.zeros(self.f_pad, in_w_t.shape[1], dtype=torch.float32)
            in_w_pad[:self.n_feat] = in_w_t
            self.in_w_hi, self.in_w_lo = _split_hilo(in_w_pad)
            for L in folded["layers"]:
                qkvg_w = torch.cat([L["qkv_w"], L["g_w"]], dim=0)
                qkvg_b = torch.cat([L["qkv_b"], L["g_b"]], dim=0)
                layer = {
                    "ln1_w": vec(L["ln1_w"]), "ln1_b": vec(L["ln1_b"]),
                    "node_w": vec(L["node_w"]), "node_b": vec(L["node_b"]),
                    "q_ln_w": vec(L["q_ln_w"]), "q_ln_b": vec(L["q_ln_b"]),
                    "k_ln_w": vec(L["k_ln_w"]), "k_ln_b": vec(L["k_ln_b"]),
                    "ln2_w": vec(L["ln2_w"]), "ln2_b": vec(L["ln2_b"]),
                    "qkvg_w": w(qkvg_w.T),
                    "qkvg_b": row_bf16(qkvg_b) if self._mm_cfg is not None else row(qkvg_b),
                    "o_w": w(L["o_w"].T),
                    "o_b": row_bf16(L["o_b"]) if self._mm_cfg is not None else row(L["o_b"]),
                    "w12": w(L["w1"].T),
                    "w2": w(L["w2"].T),
                }
                self.layers.append(layer)
            self.head_w_hi, self.head_w_lo = _split_hilo(folded["head_w"].T)
            self.head_b = row(folded["head_b"])
            return

        self.in_w = in_w_t  # host fp32, see the module docstring
        hw = lambda t: t.float().T.contiguous()  # noqa: E731  (host fp32 copy for the common rows)
        for L in folded["layers"]:
            q_w, k_w, v_w = L["qkv_w"].chunk(3)
            q_b, k_b, v_b = L["qkv_b"].chunk(3)
            w1a, w1g = L["w1"].chunk(2)  # upstream chunks [a | gate]; two projections keep each tile-aligned
            # Each linear runs twice over: the device takes the per-token part (x - c), the host the
            # token-common row c @ W + b in fp32, see `_split_common`.
            mats = {"q": (q_w, q_b), "k": (k_w, k_b), "v": (v_w, v_b), "g": (L["g_w"], L["g_b"]),
                    "o": (L["o_w"], L["o_b"]), "w1a": (w1a, None), "w1g": (w1g, None), "w2": (L["w2"], None)}
            layer = {
                "ln1_w": vec(L["ln1_w"]), "ln1_b": vec(L["ln1_b"]),
                "node_w": vec(L["node_w"]), "node_b": vec(L["node_b"]),
                "q_ln_w": vec(L["q_ln_w"]), "q_ln_b": vec(L["q_ln_b"]),
                "k_ln_w": vec(L["k_ln_w"]), "k_ln_b": vec(L["k_ln_b"]),
                "ln2_w": vec(L["ln2_w"]), "ln2_b": vec(L["ln2_b"]),
            }
            for n, (wt, bt) in mats.items():
                layer[n] = w(wt.T)
                if bt is not None:
                    layer[n + "_b"] = row(bt)
                layer[n + "_h"] = (hw(wt), None if bt is None else bt.float())
            self.layers.append(layer)
        self.head_w = folded["head_w"].float().T.contiguous()  # host fp32, see the module docstring
        self.head_b = folded["head_b"].float()

    def _lin32(self, x, w, b=None, activation=None):
        return self._lin(x, w, bias=b, dtype=ttnn.float32, activation=activation)

    def _row_mean(self, x):
        """Mean over the last (768) dim, [.., D] fp32 -> [.., 1], to fp32 rather than FPU accuracy.

        The card's FPU accumulates to about 2^-11 of the summed |terms| (`ttnn.mean`, `layer_norm` and
        a matmul against ones all read 5e-4..3e-3), while fp32 elementwise adds are exact. So the 24
        column tiles fold to one with elementwise adds, and only the last 32 terms go through a matmul,
        split into exact bf16 hi and lo parts."""
        d = x.shape[-1]
        while d > TILE and d % (2 * TILE) == 0:
            d //= 2
            x = ttnn.add(x[..., :d], x[..., d:])
        acc = x[..., :TILE]
        for i in range(1, d // TILE):
            acc = ttnn.add(acc, x[..., i * TILE:(i + 1) * TILE])
        hi = ttnn.typecast(acc, ttnn.bfloat16)
        lo = ttnn.typecast(ttnn.subtract(acc, ttnn.typecast(hi, ttnn.float32)), ttnn.bfloat16)
        ckc = self.compute_kernel_config
        s = ttnn.add(ttnn.matmul(hi, self.ones, dtype=ttnn.float32, compute_kernel_config=ckc),
                     ttnn.matmul(lo, self.ones, dtype=ttnn.float32, compute_kernel_config=ckc))
        return ttnn.multiply(s, 1.0 / AF.D)

    def _ln(self, x, w=None, b=None):
        """LayerNorm with `_row_mean` statistics: `ttnn.layer_norm` on fp32 is off by ~2.5e-3 (Welford
        too), and it is the largest single loss in the stack (perf/rfd4/vae/debug_block.py)."""
        xc = ttnn.subtract(x, self._row_mean(x))
        y = ttnn.multiply(xc, ttnn.rsqrt(ttnn.add(self._row_mean(ttnn.multiply(xc, xc)), AF.LN_EPS)))
        if w is not None:
            y = ttnn.multiply(y, w)
        if b is not None:
            y = ttnn.add(y, b)
        return y

    def _split_common(self, x, kmean):
        """x -> (x - c on the device, c on the host) with c the mean attended row, [B, 1, D].

        Every token's stream is nearly the same vector (a real batch's final stream: token-common part
        27.50 of a 27.71 row norm), so a matmul over it rounds the same way for every token, and the
        card keeps 10 mantissa bits of a result: the error does not average out, it is a common-mode
        shift (logit25 - logit23 moved -0.14 on all 240 RNA tokens of real_rna_pk). W x = W (x - c) + W c
        holds for ANY c, so the device multiplies the small per-token part and the host adds W c in fp32."""
        c = ttnn.matmul(kmean, x, dtype=ttnn.float32, compute_kernel_config=self.compute_kernel_config)
        ch = ttnn.to_torch(c).float()
        xc = ttnn.subtract(x, c)
        ttnn.deallocate(c)
        return xc, ch

    def _row(self, ch, wb):
        """The host's token-common row c @ W (+ b), fp32, on the device as [B, 1, out]."""
        w, b = wb
        r = ch @ w if b is None else ch @ w + b
        return ttnn.from_torch(r.contiguous(), dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=self.device)

    def _lin_cm(self, xc, ch, L, n, row=True):
        y = self._lin32(xc, L[n])
        return ttnn.add(y, self._row(ch, L[n + "_h"])) if row else y

    def _block(self, L, x, bias, kmean):
        ckc = self.compute_kernel_config
        if ops.taping():
            dt = getattr(self, "_train_dtype", ttnn.float32)
            tckc = getattr(self, "_train_ckc", ckc)
            if dt == ttnn.float32:
                lin = self._lin32
            else:
                lin = lambda a, w, b=None: ttnn.linear(a, w, bias=b, dtype=dt, compute_kernel_config=tckc)  # noqa: E731
            h1 = ttnn.layer_norm(x, weight=L["ln1_w"], bias=L["ln1_b"], epsilon=AF.LN_EPS)
            h = ttnn.layer_norm(h1, weight=L["node_w"], bias=L["node_b"], epsilon=AF.LN_EPS)
            q = ttnn.layer_norm(self._lin32(h, L["q"], L["q_b"]), weight=L["q_ln_w"], bias=L["q_ln_b"], epsilon=AF.LN_EPS)
            k = ttnn.layer_norm(self._lin32(h, L["k"], L["k_b"]), weight=L["k_ln_w"], bias=L["k_ln_b"], epsilon=AF.LN_EPS)
            if dt != ttnn.float32:
                q = ttnn.typecast(q, dt)
                k = ttnn.typecast(k, dt)
            v = lin(h, L["v"], L["v_b"])
            qkv = ttnn.concat([q, k, v], dim=-1)
            q, k, v = self._split_heads(qkv, AF.HEADS)
            if getattr(self, "_train_sdpa", False):
                b_sdpa = ttnn.typecast(bias, ttnn.bfloat16) if getattr(bias, "dtype", None) == ttnn.float32 else bias
                o = self._merge_heads(
                    fused_sdpa(
                        q, k, v, attn_mask=b_sdpa, is_causal=False, scale=AF.DH ** -0.5,
                        compute_kernel_config=tckc,
                    )
                )
            else:
                kt = ttnn.permute(k, (0, 1, 3, 2))
                s = ttnn.matmul(q, kt, dtype=dt, compute_kernel_config=tckc)
                s = ttnn.add(ttnn.multiply(s, AF.DH ** -0.5), bias)
                p = ttnn.softmax(s, dim=-1, numeric_stable=True, compute_kernel_config=tckc)
                o = self._merge_heads(ttnn.matmul(p, v, dtype=dt, compute_kernel_config=tckc))
            g = ttnn.sigmoid(lin(h, L["g"], L["g_b"]))
            x2 = ttnn.add(x, lin(ttnn.multiply(o, g), L["o"], L["o_b"]))
            t = ttnn.layer_norm(x2, weight=L["ln2_w"], bias=L["ln2_b"], epsilon=AF.LN_EPS)
            u = lin(t, L["w1a"])
            gate = ttnn.silu(lin(t, L["w1g"]))
            return ttnn.add(x2, lin(ttnn.multiply(u, gate), L["w2"]))
        h1 = self._ln(x, L["ln1_w"], L["ln1_b"])  # the folded adaLN
        h0 = self._ln(h1, L["node_w"], L["node_b"])
        ttnn.deallocate(h1)
        h, ch = self._split_common(h0, kmean)
        ttnn.deallocate(h0)
        # qk-LayerNorm runs on the full 768 inner dim, before the heads are split, so the three
        # projections stay separate and are re-packed for `_split_heads` -- the tile-aware split
        # (`nlp_create_qkv_heads`), never a reshape to [B, N, 12, 64]: 12 is not tile-aligned.
        q = self._ln(self._lin_cm(h, ch, L, "q"), L["q_ln_w"], L["q_ln_b"])
        k = self._ln(self._lin_cm(h, ch, L, "k"), L["k_ln_w"], L["k_ln_b"])
        # Subtract the mean attended key. Softmax is invariant to a per-row constant and q.(k - c) is
        # q.k - q.c for ANY c, so this is exact; it matters because the card's matmul keeps 10 mantissa
        # bits of its result. The keys share a large common part: on a real batch block 0's scores reach
        # |s| 824 with a row span of 5.2, so tf32 rounding alone moved them ~0.4; centred they reach 3.1.
        k = ttnn.subtract(k, ttnn.matmul(kmean, k, dtype=ttnn.float32, compute_kernel_config=ckc))
        # Softmax rows sum to 1, so p @ v = p @ (v - v_row) + v_row: attention averages only the
        # per-token part of v and the common row is added back after the heads merge.
        v = self._lin_cm(h, ch, L, "v", row=False)
        qkv = ttnn.concat([q, k, v], dim=-1)
        for t in (q, k, v):
            ttnn.deallocate(t)
        q, k, v = self._split_heads(qkv, AF.HEADS)
        kt = ttnn.permute(k, (0, 1, 3, 2))
        ttnn.deallocate(k)
        s = ttnn.matmul(q, kt, dtype=ttnn.float32, compute_kernel_config=ckc)
        ttnn.deallocate(q); ttnn.deallocate(kt)
        s = ttnn.add(ttnn.multiply(s, AF.DH ** -0.5), bias)
        p = ttnn.softmax(s, dim=-1, numeric_stable=True, compute_kernel_config=ckc)
        ttnn.deallocate(s)
        o = ttnn.matmul(p, v, dtype=ttnn.float32, compute_kernel_config=ckc)
        ttnn.deallocate(p); ttnn.deallocate(v)
        o = ttnn.add(self._merge_heads(o), self._row(ch, L["v_h"]))
        g = ttnn.sigmoid(self._lin_cm(h, ch, L, "g"))
        ttnn.deallocate(h)
        og0 = ttnn.multiply(o, g)
        ttnn.deallocate(o); ttnn.deallocate(g)
        og, cog = self._split_common(og0, kmean)
        ttnn.deallocate(og0)
        x2 = ttnn.add(x, self._lin_cm(og, cog, L, "o"))
        ttnn.deallocate(og)

        t0 = self._ln(x2, L["ln2_w"], L["ln2_b"])
        t, ct = self._split_common(t0, kmean)
        ttnn.deallocate(t0)
        u = self._lin_cm(t, ct, L, "w1a")
        gate = ttnn.silu(self._lin_cm(t, ct, L, "w1g"))
        ttnn.deallocate(t)
        ug0 = ttnn.multiply(u, gate)
        ttnn.deallocate(u); ttnn.deallocate(gate)
        ug, cug = self._split_common(ug0, kmean)
        ttnn.deallocate(ug0)
        out = ttnn.add(x2, self._lin_cm(ug, cug, L, "w2"))
        ttnn.deallocate(ug); ttnn.deallocate(x2)
        return out

    def forward_blocks(self, x, bias, kmean=None):
        """Run the 12 transformer blocks on a device tensor x [B, Np, D]."""
        for L in self.layers:
            x = self._block(L, x, bias, kmean)
        return x

    def forward_full_taped(self, feats, in_w, att_dev, bias, head_w, head_b, dt):
        """Run in_w -> blocks -> final LN -> head_w+head_b wholly on device under tape."""
        x = ttnn.multiply(self._lin(feats, in_w, dtype=dt), att_dev)
        out = self.forward_blocks(x, bias)
        out_ln = ttnn.layer_norm(out, epsilon=AF.LN_EPS)
        return self._lin(out_ln, head_w, bias=head_b, dtype=ttnn.float32)

    # ------------------------------------------------------------------
    # Pure on-device common-mode + bf16 hi/lo path (SPMD & MeshTrace safe)
    # ------------------------------------------------------------------

    def set_tracer(self, tracer) -> None:
        """Attach an ``SPMDMeshTracer`` so ``forward_prepared`` captures a MeshTrace once the DRAM hole is ready."""
        self._tracer = tracer

    def _minmm(self, a, wt, bias=None, *, out_dt=ttnn.bfloat16, act=None, cfg=None, ckc=None):
        """fp32-acc minimal_matmul on the full compute grid (fallback to ttnn.linear)."""
        use_ckc = self.compute_kernel_config if ckc is None else ckc
        use_cfg = self._mm_cfg if cfg is None else cfg
        if use_cfg is not None:
            a_in = ttnn.typecast(a, ttnn.bfloat16) if a.dtype != ttnn.bfloat16 else a
            kw = {"fused_activation": ttnn.UnaryWithParam(act)} if act is not None else {}
            y = ttnn.experimental.minimal_matmul(
                a_in, wt, bias_tensor=bias, config=use_cfg,
                compute_kernel_config=use_ckc, dtype=out_dt, **kw,
            )
            if a_in is not a:
                ttnn.deallocate(a_in)
            return y
        y = ttnn.linear(a, wt, bias=bias, dtype=out_dt, compute_kernel_config=use_ckc)
        if act == ttnn.UnaryOpType.SIGMOID:
            y2 = ttnn.sigmoid(y); ttnn.deallocate(y); return y2
        if act == ttnn.UnaryOpType.SILU:
            y2 = ttnn.silu(y); ttnn.deallocate(y); return y2
        return y

    def _mm_hilo(self, a, w_hi, w_lo, bias=None, *, cfg=None, ckc=None):
        """fp32-accurate linear ``a @ (w_hi + w_lo) (+ bias)`` 100% on device via bf16 hi/lo split."""
        use_ckc = self.compute_kernel_config if ckc is None else ckc
        use_cfg = self._mm_cfg if cfg is None else cfg
        a_hi = ttnn.typecast(a, ttnn.bfloat16)
        a_hi_f = ttnn.typecast(a_hi, ttnn.float32)
        a_diff = ttnn.subtract(a, a_hi_f)
        ttnn.deallocate(a_hi_f)
        a_lo = ttnn.typecast(a_diff, ttnn.bfloat16)
        ttnn.deallocate(a_diff)
        if use_cfg is not None:
            p1 = ttnn.experimental.minimal_matmul(
                a_hi, w_hi, config=use_cfg, compute_kernel_config=use_ckc, dtype=ttnn.float32,
            )
            p2 = ttnn.experimental.minimal_matmul(
                a_hi, w_lo, config=use_cfg, compute_kernel_config=use_ckc, dtype=ttnn.float32,
            )
            p3 = ttnn.experimental.minimal_matmul(
                a_lo, w_hi, config=use_cfg, compute_kernel_config=use_ckc, dtype=ttnn.float32,
            )
            ttnn.deallocate(a_hi); ttnn.deallocate(a_lo)
            y = ttnn.add(p1, p2)
            ttnn.deallocate(p1); ttnn.deallocate(p2)
            y2 = ttnn.add(y, p3)
            ttnn.deallocate(y); ttnn.deallocate(p3)
            if bias is not None:
                y3 = ttnn.add(y2, bias)
                ttnn.deallocate(y2)
                return y3
            return y2
        p1 = ttnn.linear(a_hi, w_hi, bias=bias, dtype=ttnn.float32, compute_kernel_config=use_ckc)
        p2 = ttnn.matmul(a_hi, w_lo, dtype=ttnn.float32, compute_kernel_config=use_ckc)
        p3 = ttnn.matmul(a_lo, w_hi, dtype=ttnn.float32, compute_kernel_config=use_ckc)
        ttnn.deallocate(a_hi); ttnn.deallocate(a_lo)
        y = ttnn.add(p1, p2)
        ttnn.deallocate(p1); ttnn.deallocate(p2)
        y2 = ttnn.add(y, p3)
        ttnn.deallocate(y); ttnn.deallocate(p3)
        return y2

    def _sdpa_cfg(self, np_len: int):
        cfg = self._sdpa_cfgs.get(np_len)
        if cfg is None and hasattr(ttnn, "SDPAProgramConfig"):
            q_chunk = min(128, max(TILE, int(np_len)))
            k_chunk = min(256, max(TILE, int(np_len)))
            cfg = ttnn.SDPAProgramConfig(
                compute_with_storage_grid_size=self._grid_size,
                q_chunk_size=q_chunk,
                k_chunk_size=k_chunk,
                exp_approx_mode=False,
            )
            self._sdpa_cfgs[np_len] = cfg
        return cfg

    def _block_dev(self, L, x, prev_res, bias, kmean):
        """One AE transformer block 100% on device (fused LN/SwiGLU/Gate + 4 matmuls + tuned SDPA)."""
        ckc = self.compute_kernel_config
        blk_ckc = self._ckc_blk
        if prev_res is not None:
            x_old = x
            h1, x = ln_fwd_fused(
                x_old, L["ln1_w"], L["ln1_b"], eps=AF.LN_EPS,
                res_in=prev_res, return_residual=True, out_dtype=ttnn.bfloat16,
            )
            ttnn.deallocate(x_old); ttnn.deallocate(prev_res)
        else:
            h1 = ln_fwd_fused(x, L["ln1_w"], L["ln1_b"], eps=AF.LN_EPS, out_dtype=ttnn.bfloat16)
        h_bf = ttnn.layer_norm(
            h1, weight=L["node_w"], bias=L["node_b"], epsilon=AF.LN_EPS,
            compute_kernel_config=self._ckc_ln,
        )
        ttnn.deallocate(h1)

        qkvg_dt = ttnn.bfloat16 if self._qkvg_out_bf16 else ttnn.float32
        qkvg = self._minmm(h_bf, L["qkvg_w"], L["qkvg_b"], out_dt=qkvg_dt, cfg=self._mm_cfg, ckc=blk_ckc)
        ttnn.deallocate(h_bf)
        B, Np, _ = (int(d) for d in qkvg.shape)
        q0 = ttnn.slice(qkvg, [0, 0, 0], [B, Np, AF.D])
        k0 = ttnn.slice(qkvg, [0, 0, AF.D], [B, Np, 2 * AF.D])
        v0 = ttnn.slice(qkvg, [0, 0, 2 * AF.D], [B, Np, 3 * AF.D])
        g0 = ttnn.slice(qkvg, [0, 0, 3 * AF.D], [B, Np, 4 * AF.D])
        ttnn.deallocate(qkvg)

        if q0.dtype == ttnn.bfloat16:
            q_bf = ttnn.layer_norm(
                q0, weight=L["q_ln_w"], bias=L["q_ln_b"], epsilon=AF.LN_EPS,
                compute_kernel_config=self._ckc_ln,
            )
        else:
            q_bf = ln_fwd_fused(q0, L["q_ln_w"], L["q_ln_b"], eps=AF.LN_EPS, out_dtype=ttnn.bfloat16)
        ttnn.deallocate(q0)
        k = ln_fwd_fused(k0, L["k_ln_w"], L["k_ln_b"], eps=AF.LN_EPS, out_dtype=ttnn.float32)
        ttnn.deallocate(k0)
        km_kw = {"core_grid": self._core_grid} if self._core_grid is not None else {}
        k_mean = ttnn.matmul(kmean, k, dtype=ttnn.float32, compute_kernel_config=ckc, **km_kw)
        k_c = ttnn.subtract(k, k_mean)
        ttnn.deallocate(k_mean); ttnn.deallocate(k)
        k_c_bf = ttnn.typecast(k_c, ttnn.bfloat16)
        ttnn.deallocate(k_c)

        if v0.dtype != ttnn.bfloat16:
            v_bf = ttnn.typecast(v0, ttnn.bfloat16)
            ttnn.deallocate(v0)
        else:
            v_bf = v0
        qkv2_bf = ttnn.concat([q_bf, k_c_bf, v_bf], dim=-1)
        ttnn.deallocate(q_bf); ttnn.deallocate(k_c_bf); ttnn.deallocate(v_bf)
        q, k, v = self._split_heads(qkv2_bf, AF.HEADS)
        ttnn.deallocate(qkv2_bf)
        sdpa_pcfg = self._sdpa_cfg(Np)
        if sdpa_pcfg is not None:
            o_h = ttnn.transformer.scaled_dot_product_attention(
                q, k, v, attn_mask=bias, is_causal=False, scale=AF.DH ** -0.5,
                program_config=sdpa_pcfg, compute_kernel_config=blk_ckc,
            )
        else:
            o_h = fused_sdpa(
                q, k, v, attn_mask=bias, is_causal=False, scale=AF.DH ** -0.5, compute_kernel_config=blk_ckc
            )
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        o = self._merge_heads(o_h)
        ttnn.deallocate(o_h)

        if g0.dtype != ttnn.bfloat16:
            g_raw = ttnn.typecast(g0, ttnn.bfloat16)
            ttnn.deallocate(g0)
        else:
            g_raw = g0
        og = gate_res_fwd(None, o, g_raw, use_sigmoid=True)
        if og is None:
            g_s = ttnn.sigmoid(g_raw)
            og = ttnn.multiply(o, g_s)
            ttnn.deallocate(g_s)
        ttnn.deallocate(o); ttnn.deallocate(g_raw)
        o_proj = self._minmm(og, L["o_w"], L["o_b"], out_dt=ttnn.float32, cfg=self._mm_cfg_768, ckc=blk_ckc)
        ttnn.deallocate(og)

        t_bf, x2 = ln_fwd_fused(
            x, L["ln2_w"], L["ln2_b"], eps=AF.LN_EPS,
            res_in=o_proj, return_residual=True, out_dtype=ttnn.bfloat16,
        )
        ttnn.deallocate(x); ttnn.deallocate(o_proj)

        xg = self._minmm(t_bf, L["w12"], out_dt=ttnn.bfloat16, cfg=self._mm_cfg_w12, ckc=blk_ckc)
        ttnn.deallocate(t_bf)
        ug = swiglu_fwd_packed(xg)
        ttnn.deallocate(xg)
        mlp_out = self._minmm(ug, L["w2"], out_dt=ttnn.float32, cfg=self._mm_cfg_w2, ckc=blk_ckc)
        ttnn.deallocate(ug)
        return x2, mlp_out

    def _forward_on_device_cm(self, fd, att_d, bias_d, kmean_d):
        """Run ``in_w -> 12 blocks -> final LN -> head_w`` 100% on device."""
        if fd.dtype == ttnn.bfloat16:
            p1 = self._minmm(fd, self.in_w_hi, out_dt=ttnn.float32, cfg=self._mm_cfg_768)
            p2 = self._minmm(fd, self.in_w_lo, out_dt=ttnn.float32, cfg=self._mm_cfg_768)
            x0 = ttnn.add(p1, p2)
            ttnn.deallocate(p1); ttnn.deallocate(p2)
        else:
            x0 = self._mm_hilo(fd, self.in_w_hi, self.in_w_lo, cfg=self._mm_cfg_768)
        x = ttnn.multiply(x0, att_d)
        ttnn.deallocate(x0)
        prev_res = None
        for L in self.layers:
            x, prev_res = self._block_dev(L, x, prev_res, bias_d, kmean_d)
        xf = ln_fwd_fused(
            x, eps=AF.LN_EPS, res_in=prev_res, return_residual=False, out_dtype=ttnn.float32,
        )
        ttnn.deallocate(x)
        if prev_res is not None:
            ttnn.deallocate(prev_res)
        raw = self._mm_hilo(xf, self.head_w_hi, self.head_w_lo, self.head_b, cfg=self._mm_cfg_head)
        ttnn.deallocate(xf)
        if self._bf16_io:
            raw_bf = ttnn.typecast(raw, ttnn.bfloat16)
            ttnn.deallocate(raw)
            return raw_bf
        return raw

    def _forward_from_rm(self, fd_rm, ad_rm, bd_rm, kd_rm):
        """Tilize ROW_MAJOR device inputs on-chip and expand 1-tile-tall bias to [B, 1, Np, Np]."""
        fd = ttnn.tilize(fd_rm)
        ad = ttnn.tilize_with_zero_padding(ad_rm)
        bd_t = ttnn.tilize(bd_rm)
        np_tiles = int(fd_rm.shape[-2]) // TILE
        if np_tiles > 1:
            bd = ttnn.repeat(bd_t, [1, 1, np_tiles, 1])
            ttnn.deallocate(bd_t)
        else:
            bd = bd_t
        kd = ttnn.tilize_with_zero_padding(kd_rm)
        raw = self._forward_on_device_cm(fd, ad, bd, kd)
        ttnn.deallocate(fd); ttnn.deallocate(ad); ttnn.deallocate(bd); ttnn.deallocate(kd)
        return raw

    def prepare_inputs_from_batch(self, batch: dict, emb: dict, attend: torch.Tensor):
        """Pure-CPU direct feature extraction + padding into ``feats_pad`` (0.0 ULP bit-exact)."""
        B, N = int(attend.shape[0]), int(attend.shape[1])
        F = int(self.n_feat)
        w = _mesh_world(self.device)
        B_pad = B if w <= 1 or (B % w == 0) else ((B + w - 1) // w) * w
        Np = bucketed_width(N, TILE)
        io_torch_dt = torch.bfloat16 if getattr(self, "_bf16_io", False) else torch.float32
        feats_pad = torch.empty((B_pad, Np, self.f_pad), dtype=io_torch_dt)
        AF.encoder_features_into(batch, emb, feats_pad[:B, :N, :F])
        if self.f_pad > F:
            feats_pad[:B, :N, F:] = 0
        if Np > N:
            feats_pad[:B, N:, :] = 0
        if B_pad > B:
            feats_pad[B:, :, :] = 0
        att = torch.zeros(B_pad, Np, dtype=torch.bool)
        att[:B, :N] = attend
        att_f = att.float().unsqueeze(-1).contiguous()
        key_valid = att | (~att.any(-1, keepdim=True))
        bias_row = torch.where(
            key_valid,
            torch.zeros((), dtype=torch.bfloat16),
            torch.full((), AF.NEG_INF, dtype=torch.bfloat16),
        )
        bias_h = bias_row[:, None, None, :].expand(B_pad, 1, TILE, Np).contiguous()
        kmean_h = (att / att.sum(-1, keepdim=True).clamp_min(1)).float()[:, None, :].contiguous()
        return (feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np)

    def prepare_inputs(self, feats: torch.Tensor, attend: torch.Tensor):
        """Pure-CPU input padding & mask construction (thread-safe for background prefetch)."""
        B, N, F = feats.shape
        assert F == self.n_feat, (F, self.n_feat)
        w = _mesh_world(self.device)
        B_pad = B if w <= 1 or (B % w == 0) else ((B + w - 1) // w) * w
        Np = bucketed_width(N, TILE)
        # Allocate uninitialized and zero only the small pad tail (avoids zeroing ~210 MB).
        io_torch_dt = torch.bfloat16 if getattr(self, "_bf16_io", False) else torch.float32
        feats_pad = torch.empty((B_pad, Np, self.f_pad), dtype=io_torch_dt)
        feats_pad[:B, :N, :F] = feats if feats.dtype == io_torch_dt else feats.to(io_torch_dt)
        if self.f_pad > F:
            feats_pad[:B, :N, F:] = 0
        if Np > N:
            feats_pad[:B, N:, :] = 0
        if B_pad > B:
            feats_pad[B:, :, :] = 0
        att = torch.zeros(B_pad, Np, dtype=torch.bool)
        att[:B, :N] = attend
        att_f = att.float().unsqueeze(-1).contiguous()
        # Upload a single tile-row [B_pad, 1, 32, Np] bf16 (8x smaller H2D) and repeat on device.
        key_valid = att | (~att.any(-1, keepdim=True))
        bias_row = torch.where(
            key_valid,
            torch.zeros((), dtype=torch.bfloat16),
            torch.full((), AF.NEG_INF, dtype=torch.bfloat16),
        )
        bias_h = bias_row[:, None, None, :].expand(B_pad, 1, TILE, Np).contiguous()
        kmean_h = (att / att.sum(-1, keepdim=True).clamp_min(1)).float()[:, None, :].contiguous()
        return (feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np)

    def forward_prepared(self, prepped) -> torch.Tensor:
        """Execute ``prepare_inputs`` output on device (traced when ``SPMDMeshTracer`` hole is ready).

        Uploads inputs in ROW_MAJOR layout via ``copy_host_to_device_tensor`` (skipping ~300 ms
        single-threaded CPU tilization) and runs ``ttnn.tilize`` / ``ttnn.untilize`` on device
        inside the MeshTrace (~0.14 ms across 32 chips).
        """
        feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np = prepped
        dev = self.device
        io_bf16 = bool(getattr(self, "_bf16_io", False) and feats_pad.dtype == torch.bfloat16)
        io_tt_dt = ttnn.bfloat16 if io_bf16 else ttnn.float32
        io_torch_dt = torch.bfloat16 if io_bf16 else torch.float32
        key = (B_pad, Np, io_bf16)
        tracer = self._tracer
        can_trace = bool(tracer is not None and getattr(tracer, "enabled", False) and getattr(tracer, "_hole_ready", False))
        mapper_kw = {"mesh_mapper": self._shard_mapper} if self._shard_mapper is not None else {}
        composer = self._concat_composer
        n_head = int(self.head_b.shape[-1])
        use_rm_out = (n_head % TILE == 0)

        def _put_rm(t_h: torch.Tensor, dt):
            t_c = t_h if t_h.is_contiguous() else t_h.contiguous()
            return ttnn.from_torch(t_c, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, device=dev, **mapper_kw)

        def _h2d_rm(t_h: torch.Tensor, dt, dst_dev) -> None:
            t_c = t_h if t_h.is_contiguous() else t_h.contiguous()
            ht = ttnn.from_torch(t_c, dtype=dt, layout=ttnn.ROW_MAJOR_LAYOUT, **mapper_kw)
            ttnn.copy_host_to_device_tensor(ht, dst_dev)

        def _finish_out(out_t):
            if composer is not None:
                out = ttnn.to_torch(out_t, mesh_composer=composer)
            else:
                out = _read_sharded(out_t, dev)
            if out.dtype != torch.float32:
                out = out.float()
            return out if (B == B_pad and N == Np) else out[:B, :N]

        if can_trace:
            tr = self._ae_traces.get(key)
            if tr is not None and tr != "eager":
                _h2d_rm(feats_pad, io_tt_dt, tr["fd"])
                _h2d_rm(att_f, ttnn.float32, tr["ad"])
                _h2d_rm(bias_h, ttnn.bfloat16, tr["bd"])
                _h2d_rm(kmean_h, ttnn.float32, tr["kd"])
                ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
                tracer.stats["ae_replay"] = tracer.stats.get("ae_replay", 0) + 1
                return _finish_out(tr["out"])

            if tr != "eager" and self._ae_seen.get(key, 0) >= 1:
                bufs = []
                try:
                    fd_buf = _put_rm(feats_pad, io_tt_dt); bufs.append(fd_buf)
                    ad_buf = _put_rm(att_f, ttnn.float32); bufs.append(ad_buf)
                    bd_buf = _put_rm(bias_h, ttnn.bfloat16); bufs.append(bd_buf)
                    kd_buf = _put_rm(kmean_h, ttnn.float32); bufs.append(kd_buf)
                    out_layout = ttnn.ROW_MAJOR_LAYOUT if use_rm_out else ttnn.TILE_LAYOUT
                    out_buf = ttnn.from_torch(
                        torch.zeros(B_pad, Np, n_head, dtype=io_torch_dt),
                        dtype=io_tt_dt, layout=out_layout, device=dev, **mapper_kw,
                    ); bufs.append(out_buf)
                    # Warm tilize/untilize + copy for exact shapes before fenced trace capture.
                    w_raw = self._forward_from_rm(fd_buf, ad_buf, bd_buf, kd_buf)
                    if use_rm_out:
                        w_u = ttnn.untilize(w_raw)
                        ttnn.copy(w_u, out_buf)
                        ttnn.deallocate(w_u)
                    else:
                        ttnn.copy(w_raw, out_buf)
                    ttnn.deallocate(w_raw)
                    ttnn.synchronize_device(dev)

                    def _cap_ae():
                        raw_c = self._forward_from_rm(fd_buf, ad_buf, bd_buf, kd_buf)
                        if use_rm_out:
                            u_c = ttnn.untilize(raw_c)
                            ttnn.deallocate(raw_c)
                            ttnn.copy(u_c, out_buf)
                            ttnn.deallocate(u_c)
                        else:
                            ttnn.copy(raw_c, out_buf)
                            ttnn.deallocate(raw_c)

                    # Capture inside SPMDTracer's fenced TraceScratch hole so replay
                    # intermediates never overlap eager tensors (e.g. acc_dev_grads).
                    tid = tracer._capture_runs([_cap_ae])[0]
                    for sl in bufs:
                        tracer._owned_slots.append(sl)
                        tracer._owned_ids.add(id(sl))
                    self._ae_traces[key] = {
                        "tid": tid, "fd": fd_buf, "ad": ad_buf, "bd": bd_buf, "kd": kd_buf, "out": out_buf,
                    }
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    return _finish_out(out_buf)
                except Exception as exc:
                    for sl in bufs:
                        try:
                            ttnn.deallocate(sl)
                        except Exception:
                            pass
                    self._ae_traces[key] = "eager"
                    if hasattr(tracer, "refusal_reasons"):
                        tracer.refusal_reasons.append(f"ae_encode{key}: {type(exc).__name__}: {exc}")

        self._ae_seen[key] = self._ae_seen.get(key, 0) + 1
        fd = _put_rm(feats_pad, io_tt_dt)
        ad = _put_rm(att_f, ttnn.float32)
        bd = _put_rm(bias_h, ttnn.bfloat16)
        kd = _put_rm(kmean_h, ttnn.float32)
        raw_d = self._forward_from_rm(fd, ad, bd, kd)
        ttnn.deallocate(fd); ttnn.deallocate(ad); ttnn.deallocate(bd); ttnn.deallocate(kd)
        if use_rm_out:
            out_u = ttnn.untilize(raw_d)
            ttnn.deallocate(raw_d)
            out = _finish_out(out_u)
            ttnn.deallocate(out_u)
        else:
            out = _finish_out(raw_d)
            ttnn.deallocate(raw_d)
        return out

    def __call__(self, feats: torch.Tensor, attend: torch.Tensor) -> torch.Tensor:
        """`feats` [B, N, n_feat], `attend` [B, N] bool -> raw head output [B, N, n_head] fp32 (host).

        Pads the token axis to the 32-bucket; padded tokens are masked keys, so the valid rows equal
        the unpadded forward."""
        if self._fast_dev:
            return self.forward_prepared(self.prepare_inputs(feats, attend))
        B, N, F = feats.shape
        assert F == self.n_feat, (F, self.n_feat)
        Np = bucketed_width(N, TILE)
        f = torch.zeros(B, Np, AF.D, dtype=torch.float32)
        f[:, :N] = (feats.float() @ self.in_w) * attend[..., None]
        att = torch.zeros(B, Np, dtype=torch.bool)
        att[:, :N] = attend
        dev = self.device
        bias = AF.key_bias(att, torch.float32).expand(B, AF.HEADS, Np, Np).contiguous()
        bias = ttnn.from_torch(bias, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        kmean = (att / att.sum(-1, keepdim=True).clamp_min(1)).float()[:, None, :]  # [B, 1, Np]
        kmean = ttnn.from_torch(kmean, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        x = ttnn.from_torch(f, dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=dev)
        x = self.forward_blocks(x, bias, kmean)
        ttnn.deallocate(bias)
        ttnn.deallocate(kmean)
        out = ttnn.to_torch(x).float()[:, :N]
        ttnn.deallocate(x)
        return AF._ln(out) @ self.head_w + self.head_b


class RFD4AutoEncoder:
    """The sampler's view of the AE: `encode` a structure batch, `decode` a latent batch.

    Batches are upstream's (the keys `ae_fold.encoder_features` / `decoder_features` read), any
    number of designs along dim 0."""

    def __init__(self, state_dict: dict, parts=("encoder", "decoder"), *, fast_encoder: bool = False):
        self.tab = AF.tables()
        self.folded = {p: AF.fold(state_dict, p, torch.float32) for p in parts}
        self.dev = {p: AEHalf(self.folded[p], fast_on_device=(fast_encoder and p == "encoder")) for p in parts}
        #: Designs the decoder ran a forward on, counted per call (`DesignEngine.counted`).
        self.decoded = 0

    @classmethod
    def from_checkpoint(cls, path: str, parts=("encoder", "decoder"), *, fast_encoder: bool = False):
        # The released .ckpt is a Lightning pickle with an omegaconf config, as upstream loads it.
        sd = torch.load(path, map_location="cpu", weights_only=False)["state_dict"]
        return cls(sd, parts, fast_encoder=fast_encoder)

    def set_tracer(self, tracer) -> None:
        if "encoder" in self.dev:
            self.dev["encoder"].set_tracer(tracer)

    def prepare_encode(self, batch: dict):
        """Pure-CPU feature extraction + padding for ``encode_prepared`` (thread-safe)."""
        attend, emit = AF.ae_masks(batch)
        enc = self.dev["encoder"]
        if enc._fast_dev:
            return (enc.prepare_inputs_from_batch(batch, self.folded["encoder"]["emb"], attend), emit, True)
        feats = AF.encoder_features(batch, self.folded["encoder"]["emb"])
        return ((feats, attend), emit, False)

    def encode_prepared(self, prepared, noise: torch.Tensor | None = None) -> dict:
        payload, emit, is_fast = prepared
        enc = self.dev["encoder"]
        raw = enc.forward_prepared(payload) if is_fast else enc(*payload)
        raw = raw * emit[..., None]
        mean, log_scale = raw.chunk(2, -1)
        z = mean if noise is None else mean + noise.float() * torch.exp(log_scale)
        return {"mean": mean, "log_scale": log_scale, "z_latent": z * emit[..., None], "emit_mask": emit}

    def encode(self, batch: dict, noise: torch.Tensor | None = None) -> dict:
        return self.encode_prepared(self.prepare_encode(batch), noise=noise)

    def decode_raw(self, batch: dict) -> dict:
        """`DecoderTransformer.forward`'s outputs."""
        attend, emit = AF.ae_masks(batch)
        feats = AF.decoder_features(batch, self.folded["decoder"]["emb"], self.tab["mask_token"])
        out = self.dev["decoder"](feats, attend)
        self.decoded += int(feats.shape[0])
        return AF.decode_heads(out, batch, emit, self.tab)

    def decode(self, batch: dict, required_atom_mask=None) -> dict:
        """`AutoEncoder.decode`: coordinates (nm), residue type and atom mask per token."""
        return AF.finish_decode(self.decode_raw(batch), batch, self.tab, required_atom_mask)
