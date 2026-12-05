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

_PRECISE = dict(math_fidelity=ttnn.MathFidelity.HiFi4, math_approx_mode=False,
                fp32_dest_acc_en=True, packer_l1_acc=True)


def _ckc():
    return ttnn.WormholeComputeKernelConfig(**_PRECISE)


class AEHalf(Module):
    """One folded AE half (`ae_fold.fold(sd, part)`) resident on the device."""

    def __init__(self, folded: dict, *, fast_on_device: bool = False):
        super().__init__({}, _ckc())
        from ..train.mesh_dp import is_multi_chip

        dev = self.device
        self._fast_dev = bool(fast_on_device or is_multi_chip(dev))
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
                q_w, k_w, v_w = L["qkv_w"].chunk(3)
                q_b, k_b, v_b = L["qkv_b"].chunk(3)
                w1a, w1g = L["w1"].chunk(2)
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
                    layer[n + "_hi"], layer[n + "_lo"] = _split_hilo(wt.T)
                    if bt is not None:
                        layer[n + "_b"] = row(bt)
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

    def _mm_hilo(self, a, w_hi, w_lo, bias=None):
        """fp32-accurate linear ``a @ (w_hi + w_lo) (+ bias)`` 100% on device via bf16 hi/lo split."""
        ckc = self.compute_kernel_config
        a_hi = ttnn.typecast(a, ttnn.bfloat16)
        a_lo = ttnn.typecast(ttnn.subtract(a, ttnn.typecast(a_hi, ttnn.float32)), ttnn.bfloat16)
        p1 = ttnn.linear(a_hi, w_hi, bias=bias, dtype=ttnn.float32, compute_kernel_config=ckc)
        p2 = ttnn.matmul(a_hi, w_lo, dtype=ttnn.float32, compute_kernel_config=ckc)
        p3 = ttnn.matmul(a_lo, w_hi, dtype=ttnn.float32, compute_kernel_config=ckc)
        ttnn.deallocate(a_hi); ttnn.deallocate(a_lo)
        y = ttnn.add(p1, p2)
        ttnn.deallocate(p1); ttnn.deallocate(p2)
        y2 = ttnn.add(y, p3)
        ttnn.deallocate(y); ttnn.deallocate(p3)
        return y2

    def _split_common_dev(self, x, kmean):
        """Split ``x`` into ``(x - c, c)`` 100% on device (zero host round-trips)."""
        c = ttnn.matmul(kmean, x, dtype=ttnn.float32, compute_kernel_config=self.compute_kernel_config)
        xc = ttnn.subtract(x, c)
        return xc, c

    def _lin_cm_dev(self, xc, c, L, name, add_common=True):
        """Compute ``(xc + c) @ W (+ b)`` on device: ``xc @ W_hi`` + exact hi/lo ``c @ W (+ b)``."""
        y = self._lin32(xc, L[name + "_hi"])
        if not add_common:
            return y
        row = self._mm_hilo(c, L[name + "_hi"], L[name + "_lo"], L.get(name + "_b"))
        out = ttnn.add(y, row)
        ttnn.deallocate(y); ttnn.deallocate(row)
        return out

    def _block_dev(self, L, x, bias, kmean):
        """One AE transformer block 100% on device (SPMD + MeshTrace safe, PCC >= 0.99995)."""
        ckc = self.compute_kernel_config
        h1 = self._ln(x, L["ln1_w"], L["ln1_b"])
        h0 = self._ln(h1, L["node_w"], L["node_b"])
        ttnn.deallocate(h1)
        h, ch = self._split_common_dev(h0, kmean)
        ttnn.deallocate(h0)
        q = self._ln(self._lin_cm_dev(h, ch, L, "q"), L["q_ln_w"], L["q_ln_b"])
        k = self._ln(self._lin_cm_dev(h, ch, L, "k"), L["k_ln_w"], L["k_ln_b"])
        k_mean = ttnn.matmul(kmean, k, dtype=ttnn.float32, compute_kernel_config=ckc)
        k = ttnn.subtract(k, k_mean)
        ttnn.deallocate(k_mean)
        v = self._lin_cm_dev(h, ch, L, "v", add_common=False)
        qkv = ttnn.concat([q, k, v], dim=-1)
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        q, k, v = self._split_heads(qkv, AF.HEADS)
        ttnn.deallocate(qkv)
        o_h = fused_sdpa(
            q, k, v, attn_mask=bias, is_causal=False, scale=AF.DH ** -0.5, compute_kernel_config=ckc
        )
        ttnn.deallocate(q); ttnn.deallocate(k); ttnn.deallocate(v)
        o_m = self._merge_heads(o_h)
        ttnn.deallocate(o_h)
        v_row = self._mm_hilo(ch, L["v_hi"], L["v_lo"], L.get("v_b"))
        o = ttnn.add(o_m, v_row)
        ttnn.deallocate(o_m); ttnn.deallocate(v_row)
        g = ttnn.sigmoid(self._lin_cm_dev(h, ch, L, "g"))
        ttnn.deallocate(h); ttnn.deallocate(ch)
        og0 = ttnn.multiply(o, g)
        ttnn.deallocate(o); ttnn.deallocate(g)
        og, cog = self._split_common_dev(og0, kmean)
        ttnn.deallocate(og0)
        o_proj = self._lin_cm_dev(og, cog, L, "o")
        ttnn.deallocate(og); ttnn.deallocate(cog)
        x2 = ttnn.add(x, o_proj)
        ttnn.deallocate(o_proj)

        t0 = self._ln(x2, L["ln2_w"], L["ln2_b"])
        t, ct = self._split_common_dev(t0, kmean)
        ttnn.deallocate(t0)
        u = self._lin_cm_dev(t, ct, L, "w1a")
        gate = ttnn.silu(self._lin_cm_dev(t, ct, L, "w1g"))
        ttnn.deallocate(t); ttnn.deallocate(ct)
        ug0 = ttnn.multiply(u, gate)
        ttnn.deallocate(u); ttnn.deallocate(gate)
        ug, cug = self._split_common_dev(ug0, kmean)
        ttnn.deallocate(ug0)
        mlp_out = self._lin_cm_dev(ug, cug, L, "w2")
        ttnn.deallocate(ug); ttnn.deallocate(cug)
        out = ttnn.add(x2, mlp_out)
        ttnn.deallocate(mlp_out); ttnn.deallocate(x2)
        return out

    def _forward_on_device_cm(self, fd, att_d, bias_d, kmean_d):
        """Run ``in_w -> 12 blocks -> final LN -> head_w`` 100% on device."""
        x0 = self._mm_hilo(fd, self.in_w_hi, self.in_w_lo)
        x = ttnn.multiply(x0, att_d)
        ttnn.deallocate(x0)
        for L in self.layers:
            x = self._block_dev(L, x, bias_d, kmean_d)
        xf = self._ln(x)
        ttnn.deallocate(x)
        raw = self._mm_hilo(xf, self.head_w_hi, self.head_w_lo, self.head_b)
        ttnn.deallocate(xf)
        return raw

    def prepare_inputs(self, feats: torch.Tensor, attend: torch.Tensor):
        """Pure-CPU input padding & mask construction (thread-safe for background prefetch)."""
        from ..train.mesh_dp import mesh_world

        B, N, F = feats.shape
        assert F == self.n_feat, (F, self.n_feat)
        w = mesh_world(self.device)
        B_pad = B if w <= 1 or (B % w == 0) else ((B + w - 1) // w) * w
        Np = bucketed_width(N, TILE)
        feats_pad = torch.zeros(B_pad, Np, self.f_pad, dtype=torch.float32)
        feats_pad[:B, :N, :F] = feats.float()
        att = torch.zeros(B_pad, Np, dtype=torch.bool)
        att[:B, :N] = attend
        att_f = att.float().unsqueeze(-1).contiguous()
        bias_h = AF.key_bias(att, torch.bfloat16).contiguous()  # [B_pad, 1, Np, Np] bf16
        kmean_h = (att / att.sum(-1, keepdim=True).clamp_min(1)).float()[:, None, :].contiguous()
        return (feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np)

    def forward_prepared(self, prepped) -> torch.Tensor:
        """Execute ``prepare_inputs`` output on device (traced when ``SPMDMeshTracer`` hole is ready)."""
        from ..train.mesh_dp import put_sharded, read_sharded

        feats_pad, att_f, bias_h, kmean_h, B, B_pad, N, Np = prepped
        dev = self.device
        key = (B_pad, Np)
        tracer = self._tracer
        can_trace = bool(tracer is not None and getattr(tracer, "enabled", False) and getattr(tracer, "_hole_ready", False))

        if can_trace:
            tr = self._ae_traces.get(key)
            if tr is not None and tr != "eager":
                fd_t = put_sharded(feats_pad, dev, dtype=ttnn.float32)
                ad_t = put_sharded(att_f, dev, dtype=ttnn.float32)
                bd_t = put_sharded(bias_h, dev, dtype=ttnn.bfloat16)
                kd_t = put_sharded(kmean_h, dev, dtype=ttnn.float32)
                ttnn.copy(fd_t, tr["fd"])
                ttnn.copy(ad_t, tr["ad"])
                ttnn.copy(bd_t, tr["bd"])
                ttnn.copy(kd_t, tr["kd"])
                ttnn.deallocate(fd_t); ttnn.deallocate(ad_t); ttnn.deallocate(bd_t); ttnn.deallocate(kd_t)
                ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=False)
                tracer.stats["ae_replay"] = tracer.stats.get("ae_replay", 0) + 1
                return read_sharded(tr["out"], dev).float()[:B, :N]

            if tr != "eager" and self._ae_seen.get(key, 0) >= 1:
                tid = None
                try:
                    fd_buf = put_sharded(feats_pad, dev, dtype=ttnn.float32)
                    ad_buf = put_sharded(att_f, dev, dtype=ttnn.float32)
                    bd_buf = put_sharded(bias_h, dev, dtype=ttnn.bfloat16)
                    kd_buf = put_sharded(kmean_h, dev, dtype=ttnn.float32)
                    n_head = int(self.head_b.shape[-1])
                    out_buf = put_sharded(
                        torch.zeros(B_pad, Np, n_head, dtype=torch.float32), dev, dtype=ttnn.float32
                    )
                    # Warm ttnn.copy for out_buf's exact shape/dtype before trace capture.
                    ttnn.copy(out_buf, out_buf)
                    ttnn.synchronize_device(dev)
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    raw_c = self._forward_on_device_cm(fd_buf, ad_buf, bd_buf, kd_buf)
                    ttnn.copy(raw_c, out_buf)
                    ttnn.deallocate(raw_c)
                    ttnn.end_trace_capture(dev, tid, cq_id=0)
                    tracer._tids.append(tid)
                    for sl in (fd_buf, ad_buf, bd_buf, kd_buf, out_buf):
                        tracer._owned_slots.append(sl)
                        tracer._owned_ids.add(id(sl))
                    tracer.stats["captures"] = tracer.stats.get("captures", 0) + 1
                    self._ae_traces[key] = {
                        "tid": tid, "fd": fd_buf, "ad": ad_buf, "bd": bd_buf, "kd": kd_buf, "out": out_buf,
                    }
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    return read_sharded(out_buf, dev).float()[:B, :N]
                except Exception as exc:
                    if tid is not None:
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        try:
                            ttnn.release_trace(dev, tid)
                        except Exception:
                            pass
                    self._ae_traces[key] = "eager"
                    if hasattr(tracer, "refusal_reasons"):
                        tracer.refusal_reasons.append(f"ae_encode{key}: {type(exc).__name__}: {exc}")

        self._ae_seen[key] = self._ae_seen.get(key, 0) + 1
        fd = put_sharded(feats_pad, dev, dtype=ttnn.float32)
        ad = put_sharded(att_f, dev, dtype=ttnn.float32)
        bd = put_sharded(bias_h, dev, dtype=ttnn.bfloat16)
        kd = put_sharded(kmean_h, dev, dtype=ttnn.float32)
        raw_d = self._forward_on_device_cm(fd, ad, bd, kd)
        ttnn.deallocate(fd); ttnn.deallocate(ad); ttnn.deallocate(bd); ttnn.deallocate(kd)
        out = read_sharded(raw_d, dev).float()[:B, :N]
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
        feats = AF.encoder_features(batch, self.folded["encoder"]["emb"])
        enc = self.dev["encoder"]
        if enc._fast_dev:
            return (enc.prepare_inputs(feats, attend), emit, True)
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
