"""OF3 DiffusionConditioning device port (P8, leg 2).

OF3 ``DiffusionConditioning`` (AF3 Algorithm 21): produces the conditioned single
``si`` [N, c_s=384] and pair ``zij`` [N, N, c_z=128] that drive the diffusion
transformer, from the trunk outputs plus a noise level ``t``.

    zij = linear_z(LN_z(cat([zij_trunk, relpos])))            # 267 -> 128
    zij = zij + SwiGLUTransition_z(zij) x2                     # masked by pair_token_mask
    si  = linear_s(LN_s(cat([si_trunk, si_input])))            # 833 -> 384
    n   = fourier_emb(0.25 * log(t / sigma_data))              # host, captured in golden
    si  = si + linear_n(LN_n(n)).unsqueeze(-2)                 # 256 -> 384, broadcast
    si  = si + SwiGLUTransition_s(si) x2                       # masked by token_mask

All linears are bias-free in the OF3 checkpoint; the three top LNs (``layer_norm_z``/
``layer_norm_s``/``layer_norm_n``) are weight-only (``create_offset=False``); the four
transition LNs carry weight+bias. The SwiGLU transition is ``silu(linear_a(x)) *
linear_b(x) -> linear_out``, masked, added as a residual -- the same SwiGLU math the
trunk transition and the P7 AtomTransformer conditioned transition use.

The mask-derived relpos (``relpos_complex``, 139-dim) and the Fourier noise embedding
``n`` (256-dim) are host-computed and captured in the golden
(``scripts/of3_diffusion_conditioning_golden.py``), so this module is PCC-gated against
the exact reference artifacts -- isolating the device linear/LN/SwiGLU precision from
the relpos/Fourier host math, the same discipline as the other OF3 golden legs.

This is a fresh OF3 port, NOT a key-remap onto ``protenix.DiffusionConditioning``: OF3's
diffusion conditioning carries its own relpos bin concat and weight-only top LNs, and
feeds the OF3 DiffusionTransformer (ported separately) -- the dims (c_s=384, c_z=128,
c_fourier_emb=256, relpos=139) match but the topology is OF3's.
"""
from __future__ import annotations
from tt_bio.envflags import env_flag

import os

DC_PAIR_FUSE = False
DC_PAIR_SPLIT = False
DC_WS = "0"

import ttnn

from .tenstorrent import Module, _cached, pair_row_blocks, row_block_after_refusal

# Pair shapes whose single-pass conditioning DRAM refused, and the row block they settled at.
_PAIR_ROWS_REFUSED: dict = {}


class _SwiGLUTransition(Module):
    """OF3 ``SwiGLUTransition`` (AF3 Algorithm 11) on device: LN -> SwiGLU -> linear_out,
    masked. Residual add is the caller's responsibility (this returns the update only)."""

    def __init__(self, state_dict, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.ln_w = self.torch_to_tt("layer_norm.weight")
        self.ln_b = self.torch_to_tt("layer_norm.bias")
        self.la = self.torch_to_tt("swiglu.linear_a.weight")
        self.lb = self.torch_to_tt("swiglu.linear_b.weight")
        self.lo = self.torch_to_tt("linear_out.weight")

    def _ws_parts(self, dtype):
        cache = self.__dict__.setdefault("_ws_parts_cache", {})
        parts = cache.get(dtype)
        if parts is None:
            import torch
            from . import pair_swiglu_ws as _pws
            w1 = torch.Tensor(ttnn.to_torch(self.la)).float()
            w2 = torch.Tensor(ttnn.to_torch(self.lb)).float()
            w3 = torch.Tensor(ttnn.to_torch(self.lo)).float()
            parts = _pws.weights(w1, w2, w3, self.device, dtype=dtype)
            cache[dtype] = parts
        return parts

    def fused_add(self, x, lofi=False, bfp8=False):
        """In-place `x += SwiGLU(LN(x))` via `pair_swiglu_ws` (unmasked; caller zeros pad if ragged).
        Returns `x` when served, else None."""
        from . import pair_swiglu_ws as _pws
        from .tenstorrent import is_wormhole
        if is_wormhole() or x.dtype != ttnn.bfloat16 or int(x.padded_shape[-1]) > 128:
            return None
        wdt = ttnn.bfloat8_b if bfp8 else ttnn.bfloat16
        parts = self._ws_parts(wdt)
        if len(parts) != 1 or not _pws.eligible(x, *parts[0], ln=(self.ln_w, self.ln_b), resid=x):
            return None
        fid = ttnn.MathFidelity.LoFi if (lofi and bfp8) else ttnn.MathFidelity.HiFi2
        _pws.pair_swiglu(x, *parts[0], fid, silu_poly=3, ln=(self.ln_w, self.ln_b, 1e-5),
                         resid=x, pack_silu=True)
        return x

    def __call__(self, x, mask_col):
        x = ttnn.layer_norm(x, weight=self.ln_w, bias=self.ln_b, epsilon=1e-5,
                            compute_kernel_config=self.compute_kernel_config)
        a = self._lin(x, self.la, activation="silu")
        b = self._lin(x, self.lb)
        ttnn.deallocate(x)
        h = ttnn.multiply(a, b)
        ttnn.deallocate(a); ttnn.deallocate(b)
        out = self._lin(h, self.lo)
        ttnn.deallocate(h)
        out = ttnn.multiply(out, mask_col)
        return out


class OF3DiffusionConditioning(Module):
    """OF3 ``DiffusionConditioning`` (Algorithm 21) on device.

    Inputs (device bf16):
        zij_trunk: [1, N, N, 128]   trunk pair representation
        relpos:    [1, N, N, 139]   reference relpos_complex (captured)
        si_trunk:  [1, N, 384]      trunk single representation
        si_input:  [1, N, 449]      InputEmbedder s_input
        n_emb:     [1, 1, 256]      post-Fourier noise embedding (captured)
        pair_mask: [1, N, N, 1]     pair token mask (token_mask * token_mask)
        tok_mask:  [1, N, 1]        token mask

    Outputs (device bf16):
        si:  [1, N, 384]
        zij: [1, N, N, 128]
    """

    def __init__(self, state_dict, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self.ln_z = self.torch_to_tt("layer_norm_z.weight")
        self.w_lin_z = self.torch_to_tt("linear_z.weight")
        self.ln_s = self.torch_to_tt("layer_norm_s.weight")
        self.w_lin_s = self.torch_to_tt("linear_s.weight")
        self.ln_n = self.torch_to_tt("layer_norm_n.weight")
        self.w_lin_n = self.torch_to_tt("linear_n.weight")
        self.tr_z = [_SwiGLUTransition(self.scope(f"transition_z.{i}"), compute_kernel_config)
                     for i in range(2)]
        self.tr_s = [_SwiGLUTransition(self.scope(f"transition_s.{i}"), compute_kernel_config)
                     for i in range(2)]

    def pair(self, zij_trunk, relpos, pair_mask):
        """Pair branch: cat([zij_trunk, relpos]) -> LN_z -> linear_z -> 2x SwiGLU.

        Nothing here depends on the noise level, so a diffusion rollout computes it once
        rather than once per step.

        Every op is per pair position, so row blocks are bit-exact. They are only taken after
        DRAM refuses the single pass: at 1216 tokens the 267-channel concat alone is
        1703411712 B and a Wormhole chip holding the trunk's outputs has no run that long."""
        return row_block_after_refusal(
            _PAIR_ROWS_REFUSED, tuple(zij_trunk.padded_shape),
            lambda: self._pair(zij_trunk, relpos, pair_mask),
            lambda rows: pair_row_blocks(self._pair, (zij_trunk, relpos, pair_mask), rows),
            rows=256, tag="of3 diffusion pair")

    def _pair_proj_split(self, zij_trunk, relpos):
        """Exact algebraic split of linear_z(LN_z(cat([zij_trunk, relpos]))), no concat.

        Folds LN_z weight and mean-centering directly into Wg0/Wg1:
            (x - mu*1)^T Wg = x^T (Wg - mean_k(Wg)).
        Avoids ttnn.concat on non-32 dim=-1 (139), cutting 19.8 -> 6.1 ms/f on BH.
        """
        import os as _os
        from .tenstorrent import is_wormhole
        fuse_plp = _os.environ["TT_BIO_OF3_DC_PAIR_FUSE"] == "1" if "TT_BIO_OF3_DC_PAIR_FUSE" in _os.environ else bool(DC_PAIR_FUSE)
        _pair_split = _os.environ["TT_BIO_OF3_DC_PAIR_SPLIT"] == "1" if "TT_BIO_OF3_DC_PAIR_SPLIT" in _os.environ else bool(DC_PAIR_SPLIT)
        if (not fuse_plp and not _pair_split) or is_wormhole():
            return None
        if (
            zij_trunk.dtype != ttnn.bfloat16 or relpos.dtype != ttnn.bfloat16
            or zij_trunk.layout != ttnn.TILE_LAYOUT or relpos.layout != ttnn.TILE_LAYOUT
            or int(zij_trunk.shape[-1]) != 128 or int(relpos.shape[-1]) != 139
            or int(self.ln_z.shape[-1]) != 267
        ):
            return None
        if fuse_plp:
            wgc_d = self.__dict__.get("_pair_wgc_288_cache")
            if wgc_d is None:
                import torch as _torch
                lnw = ttnn.to_torch(self.ln_z).double().reshape(267)
                wz = ttnn.to_torch(self.w_lin_z).double()
                if wz.shape != (267, 128):
                    return None
                wg = lnw[:, None] * wz
                wgc = _torch.zeros(288, 128, dtype=_torch.float32)
                wgc[:267] = (wg - wg.mean(dim=0, keepdim=True)).float()
                wgc_d = ttnn.from_torch(wgc, dtype=ttnn.bfloat16,
                                        layout=ttnn.TILE_LAYOUT, device=self.device)
                self._pair_wgc_288_cache = wgc_d
            from .of3_cond_fuse import dc_pair_ln_proj_267
            out = dc_pair_ln_proj_267(zij_trunk, relpos, wgc_d)
            if out is not None:
                return out
        cache = self.__dict__.get("_pair_split_cache")
        if cache is None:
            lnw = ttnn.to_torch(self.ln_z).double().reshape(267)
            wz = ttnn.to_torch(self.w_lin_z).double()
            if wz.shape != (267, 128):
                return None
            wg = lnw[:, None] * wz
            wgc = (wg - wg.mean(dim=0, keepdim=True)).float()
            wg0 = ttnn.from_torch(wgc[:128].contiguous(), dtype=ttnn.bfloat16,
                                  layout=ttnn.TILE_LAYOUT, device=self.device)
            wg1 = ttnn.from_torch(wgc[128:].contiguous(), dtype=ttnn.bfloat16,
                                  layout=ttnn.TILE_LAYOUT, device=self.device)
            gs = self.device.compute_with_storage_grid_size()
            cg = ttnn.CoreGrid(y=int(gs.y), x=int(gs.x))
            ckc_sum = ttnn.init_device_compute_kernel_config(
                self.device.arch(), math_fidelity=ttnn.MathFidelity.HiFi2,
                math_approx_mode=False, fp32_dest_acc_en=True, packer_l1_acc=True)
            cache = (wg0, wg1, cg, ckc_sum)
            self._pair_split_cache = cache
        wg0, wg1, cg, ckc_sum = cache
        rstd = None
        if env_flag("TT_BIO_OF3_DC_PAIR_RSTD_FUSE", False):
            from .of3_cond_fuse import dc_pair_rstd_267
            rstd = dc_pair_rstd_267(zij_trunk, relpos)
        if rstd is None:
            inv_k = 1.0 / 267.0
            s0 = ttnn.typecast(ttnn.sum(zij_trunk, dim=-1, keepdim=True, compute_kernel_config=ckc_sum), ttnn.float32)
            s1 = ttnn.typecast(ttnn.sum(relpos, dim=-1, keepdim=True, compute_kernel_config=ckc_sum), ttnn.float32)
            mu = ttnn.multiply_(ttnn.add_(s0, s1), inv_k); ttnn.deallocate(s1)
            q0 = ttnn.square(zij_trunk)
            sq0 = ttnn.typecast(ttnn.sum(q0, dim=-1, keepdim=True, compute_kernel_config=ckc_sum), ttnn.float32); ttnn.deallocate(q0)
            q1 = ttnn.square(relpos)
            sq1 = ttnn.typecast(ttnn.sum(q1, dim=-1, keepdim=True, compute_kernel_config=ckc_sum), ttnn.float32); ttnn.deallocate(q1)
            sq = ttnn.multiply_(ttnn.add_(sq0, sq1), inv_k); ttnn.deallocate(sq1)
            m2 = ttnn.square(mu); ttnn.deallocate(mu)
            var_raw = ttnn.subtract_(sq, m2); ttnn.deallocate(m2)
            var = ttnn.relu(var_raw); ttnn.deallocate(var_raw)
            rstd = ttnn.typecast(ttnn.rsqrt(ttnn.add_(var, 1e-5)), ttnn.bfloat16); ttnn.deallocate(var)
        y0 = ttnn.linear(zij_trunk, wg0, core_grid=cg, compute_kernel_config=self.compute_kernel_config, dtype=ttnn.bfloat16)
        y1 = ttnn.linear(relpos, wg1, core_grid=cg, compute_kernel_config=self.compute_kernel_config, dtype=ttnn.bfloat16)
        y = ttnn.add_(y0, y1); ttnn.deallocate(y1)
        return ttnn.multiply_(y, rstd)

    def _pair(self, zij_trunk, relpos, pair_mask):
        lin = self._lin
        z = self._pair_proj_split(zij_trunk, relpos)
        if z is None:
            zc = ttnn.concat([zij_trunk, relpos], dim=-1)    # [1, N, N, 267]
            z = ttnn.layer_norm(zc, weight=self.ln_z, epsilon=1e-5,
                                compute_kernel_config=self.compute_kernel_config)
            ttnn.deallocate(zc)
            z = lin(z, self.w_lin_z)                          # [1, N, N, 128]
        dc_ws = os.environ["TT_BIO_OF3_DC_WS"] if "TT_BIO_OF3_DC_WS" in os.environ else str(DC_WS)
        for tr in self.tr_z:
            if dc_ws in ("1", "2", "3"):
                out = tr.fused_add(z, lofi=(dc_ws == "3"), bfp8=(dc_ws in ("2", "3")))
                if out is not None:
                    z = out
                    continue
            z = ttnn.add(z, tr(z, pair_mask))
        return z

    def single_proj(self, si_trunk, si_input):
        """Noise-independent half of ``single``: cat([si_trunk, si_input]) -> LN_s -> linear_s."""
        sc = ttnn.concat([si_trunk, si_input], dim=-1)   # [B, N, 833]
        s = ttnn.layer_norm(sc, weight=self.ln_s, epsilon=1e-5,
                            compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(sc)
        return self._lin(s, self.w_lin_s)                 # [B, N, 384]

    def project_noise(self, n_emb):
        """Protein-independent half of ``single``: LN_n(n_emb) -> linear_n."""
        n_ln = ttnn.layer_norm(n_emb, weight=self.ln_n, epsilon=1e-5,
                               compute_kernel_config=self.compute_kernel_config)
        out = self._lin(n_ln, self.w_lin_n)               # [1, 1, 384]
        ttnn.deallocate(n_ln)
        return out
    def single(self, si_trunk, si_input, n_emb, tok_mask, cache=None, n_proj=None):
        """Single branch: cat([si_trunk, si_input]) -> LN_s -> linear_s, plus the
        Fourier noise embedding. This is the half that depends on the noise level; the
        projection before it does not, so a rollout's ``cache`` holds it (`_cached`)."""
        lin = self._lin
        s = _cached(cache, (id(self), "single_proj"), lambda: self.single_proj(si_trunk, si_input))
        # Noise embedding: LN_n(n) -> linear_n, broadcast-added over the token dim.
        own_np = n_proj is None
        if own_np:
            n_proj = self.project_noise(n_emb)                # [1, 1, 384]
        s_t = ttnn.add(s, n_proj)
        if own_np:
            ttnn.deallocate(n_proj)
        if cache is None:
            ttnn.deallocate(s)
        s = s_t
        for tr in self.tr_s:
            s = ttnn.add(s, tr(s, tok_mask))
        return s

    def __call__(self, zij_trunk, relpos, si_trunk, si_input, n_emb, pair_mask, tok_mask):
        z = self.pair(zij_trunk, relpos, pair_mask)
        return self.single(si_trunk, si_input, n_emb, tok_mask), z
