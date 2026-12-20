"""OpenFold3 ``AtomAttentionDecoder`` (AF3 Algorithm 6) on device.

The exit leg of ``DiffusionModule.forward``: maps the token-level DiT output ``ai`` back
to a per-atom coordinate update ``rl_update`` [N_atom, 3]. Topology (reference
``openfold3.core.model.layers.sequence_local_atom_attention.AtomAttentionDecoder``):

    ql'  = ql + broadcast_to_atoms(linear_q_in(ai))   # token -> atom broadcast
    ql'' = AtomTransformer(ql', cl, plm, atom_mask)    # 3-block cross-attention (Alg 5 L15)
    rl_update = linear_q_out(layer_norm(ql''))         # weight-only LN + c_atom->3

The 3-block cross-attention is the *same* ``DiffusionTransformer`` (non-cross, windowed)
topology as the encoder's and is reused verbatim via ``OF3AtomTransformer`` (separate
decoder weights ``diffusion_module.atom_attn_dec.atom_transformer.*``). The fresh device
work here is therefore just:

  * ``linear_q_in`` (c_token=768 -> c_atom=128, bias-free) + the token->atom broadcast
    (host gather index ``atom_to_token_index`` replayed on device via ``ttnn.embedding``,
    same discipline as the P7 atom-transformer key gather);
  * a weight-only ``layer_norm`` (c_atom=128, eps=1e-5, no offset);
  * ``linear_q_out`` (c_atom=128 -> 3, bias-free).

The mask-derived atom windowing (``convert_single_rep_to_blocks`` ->
``key_block_idxs`` / ``invalid_mask`` / ``mask_trunked``) is precomputed on host in the
golden and replayed on device -- identical isolation to the encoder leg. Padded atom
positions (n_atom -> NP = nb*N_QUERY) are zeroed via ``atom_mask_col`` so the additive
broadcast and the per-row layer_norm do not leak into real atoms.
"""
import ttnn

from .tenstorrent import Module, CORE_GRID_MAIN, _cached, _dtype, pad_dim
from .openfold3_atom_transformer import OF3AtomTransformer, sample_offset_index
from .openfold3_weights import _sub


class OF3AtomAttentionDecoder(Module):
    """Device port of OF3 ``AtomAttentionDecoder`` (Algorithm 6).

    Inputs (device bf16):
        ai:  [1, N_tok_pad, 768]  token rep (LN_a(DiT(ai))), seq-padded to a tile.
        ql:  [1, NP, 128]         encoder atom single rep, atom-padded (zeros at pad).
        cl:  [1, NP, 128]         atom conditioning, atom-padded (zeros at pad).
        plm: [1, nb, 32, 128, 16] blocked atom pair (fixed across decoder blocks).
        atom_mask_col:        [1, NP, 1] device.
        atom_to_token_index:  [1, NP] uint32 device (real atoms -> real token idx;
                                   padded atoms -> 0, zeroed by atom_mask_col).
        key_block_idxs_tt:    [1, nb*128] uint32 device.
        valid_mask:           [1, nb, 128, 1] device.
        mask_bias:            [1, nb, 1, 32, 128] device.
        n_atom, NP, nb: ints.

    Output (device bf16):
        rl_update: [1, n_atom, 3]

    ``ai`` and ``ql`` may carry S samples on the leading dim; ``rl_update`` then does too.
    """

    def __init__(self, state_dict, compute_kernel_config):
        super().__init__(state_dict, compute_kernel_config)
        self._act_dtype = _dtype(ttnn.bfloat16)
        self.w_q_in = self.torch_to_tt("linear_q_in.weight")    # (128, 768) tiled
        self.w_q_out = self.torch_to_tt("linear_q_out.weight")  # (3, 128) tiled
        self.ln_w = self.torch_to_tt("layer_norm.weight", transform=lambda x: x)
        self.at = OF3AtomTransformer(_sub(state_dict, "atom_transformer"),
                                     compute_kernel_config)

    def __call__(self, ai, ql, cl, plm, atom_mask_col, atom_to_token_index_tt,
                 key_block_idxs_tt, valid_mask, mask_bias, n_atom, NP, nb, cache=None,
                 return_padded=False, kidx_host=None):
        # token -> atom broadcast: linear_q_in(ai) then gather by atom_to_token_index.
        q_in_tok = ttnn.linear(ai, self.w_q_in,
                               compute_kernel_config=self.compute_kernel_config,
                               core_grid=CORE_GRID_MAIN)  # [1, N_tok_pad, 128]
        if self._act_dtype != ttnn.bfloat16:
            _bf = ttnn.typecast(q_in_tok, ttnn.bfloat16)
            ttnn.deallocate(q_in_tok)
            q_in_tok = _bf
        S, n_tok_pad = q_in_tok.shape[0], q_in_tok.shape[1]
        tok_idx = (atom_to_token_index_tt
                   if S == 1 or int(atom_to_token_index_tt.shape[-1]) == S * NP else _cached(
            cache, (id(self), "tok_idx", S),
            lambda: sample_offset_index(atom_to_token_index_tt, S, n_tok_pad)))
        q_in_2d = ttnn.reshape(ttnn.to_layout(q_in_tok, ttnn.ROW_MAJOR_LAYOUT),
                               (S * n_tok_pad, 128))
        bcast = ttnn.embedding(tok_idx, q_in_2d,
                               layout=ttnn.ROW_MAJOR_LAYOUT,
                               memory_config=ttnn.DRAM_MEMORY_CONFIG)  # [S*NP, 128]
        if cache is None and tok_idx is not atom_to_token_index_tt:
            ttnn.deallocate(tok_idx)
        bcast = ttnn.to_layout(ttnn.reshape(bcast, (S, NP, 128)), ttnn.TILE_LAYOUT)
        if self._act_dtype != ttnn.bfloat16:
            bcast = ttnn.typecast(bcast, self._act_dtype)
        bcast = ttnn.multiply(bcast, atom_mask_col)  # zero padded atoms
        ttnn.deallocate(q_in_tok)

        ql_aug = ttnn.add(ql, bcast)
        ttnn.deallocate(bcast)

        # 3-block windowed cross-attention (reuses the gated OF3AtomTransformer).
        at_n = NP if return_padded else n_atom
        ql_out = self.at(ql_aug, cl, plm, atom_mask_col, key_block_idxs_tt,
                         valid_mask, mask_bias, at_n, NP, nb,
                         cache=cache, kidx_host=kidx_host)  # [S, at_n, 128]
        ttnn.deallocate(ql_aug)

        # weight-only layer_norm + linear_q_out (c_atom -> 3); pad to NP for tiling,
        # slice back to n_atom unless return_padded=True (edm_device masks with m_dev).
        ql_out_pad = ql_out if at_n == NP else pad_dim(ql_out, self._act_dtype, n_atom, NP)
        if ql_out_pad is not ql_out:
            ttnn.deallocate(ql_out)
        ln = ttnn.layer_norm(ql_out_pad, weight=self.ln_w, epsilon=1e-5,
                             compute_kernel_config=self.compute_kernel_config)
        ttnn.deallocate(ql_out_pad)
        rl = ttnn.linear(ln, self.w_q_out,
                         compute_kernel_config=self.compute_kernel_config,
                         core_grid=CORE_GRID_MAIN)  # [S, NP, 3]
        ttnn.deallocate(ln)
        if return_padded:
            return rl
        rl = ttnn.to_layout(rl, ttnn.ROW_MAJOR_LAYOUT)
        rl = ttnn.slice(rl, [0, 0, 0], [S, n_atom, 3])
        return ttnn.to_layout(rl, ttnn.TILE_LAYOUT)

