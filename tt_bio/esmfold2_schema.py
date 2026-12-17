"""Name mapping between the two ESMFold2 checkpoint layouts Biohub has published.

tt-bio pins the pre-2026-09-14 layout (`biohub/ESMFold2@8fc3ff47`, one `model.safetensors`,
`d_single`-style config). Everything upstream has published since, including both ESMFold2.1
repos, uses the re-uploaded layout: modules renamed, some projections fused or split, the 6B
ESMC language model bundled in. The weights themselves are the same training run, so the two
layouts are the same model and this module is the bridge.

`build_plan` is deliberately strict: it refuses a checkpoint it cannot account for tensor by
tensor, because a silent partial load is how the 2026-09-14 outage reached production (see the
comment above `HF_REVISIONS` in `weights.py`).
"""
from __future__ import annotations

import re

SUBS = [
    # module paths that lose or gain a level
    (r"^inputs_embedder\.atom_attention_encoder\.", "input_embedder.atom_encoder."),
    (r"^inputs_embedder\.", "input_embedder."),
    (r"^structure_head\.diffusion_module\.", "structure_head."),
    (r"^parcae_coda\.blocks\.", "parcae.output_stack.layers."),
    (r"^parcae_input_norm\.", "parcae.input_norm."),
    (r"^parcae_readout\.", "parcae.out_proj."),
    (r"^parcae_b_cont$", "parcae.input_matrix_continuous"),
    (r"^parcae_log_delta$", "parcae.log_delta"),
    (r"^parcae_log_a$", "parcae.log_state_decay"),
    (r"^rel_pos\.", "input_embedder.rel_pos."),
    (r"^z_init_1\.", "input_embedder.pair_init_1."),
    (r"^z_init_2\.", "input_embedder.pair_init_2."),
    (r"^token_bonds\.", "input_embedder.token_bonds."),
    # the atom transformer drops its own level and renames its attention
    (r"\.atom_transformer\.blocks\.", ".layers."),
    (r"\.adaln_modulation\.1\.", ".adaln_linear."),
    (r"\.attn\.gate_proj\.", ".self_attn.gate_proj."),
    (r"\.attn\.out_proj\.", ".self_attn.o_proj."),
    # generic block -> layer, after the specific paths above
    (r"\.blocks\.", ".layers."),
    (r"\.tri_mul_(in|out)\._engine\.", r".tri_mul_\1."),
    # transitions
    (r"\.ffn\.w12\.", ".mlp.gate_up_proj."),
    (r"\.ffn\.w3\.", ".mlp.down_proj."),
    (r"\.ffn\.w_up\.", ".mlp.gate_up_proj."),
    (r"\.ffn\.w_down\.", ".mlp.down_proj."),
    # msa encoder
    (r"\.msa_pair_weighted_averaging\.Wgate\.", ".msa_pair_weighted_averaging.gate_proj."),
    (r"\.msa_pair_weighted_averaging\.Wout\.", ".msa_pair_weighted_averaging.o_proj."),
    (r"\.msa_pair_weighted_averaging\.Wv\.", ".msa_pair_weighted_averaging.v_proj."),
    (r"\.msa_pair_weighted_averaging\.compute_bias\.0\.", ".msa_pair_weighted_averaging.bias_norm."),
    (r"\.msa_pair_weighted_averaging\.compute_bias\.1\.", ".msa_pair_weighted_averaging.bias_proj."),
    (r"\.outer_product_mean\.W\.", ".outer_product_mean.input_proj."),
    (r"\.outer_product_mean\.Wout\.", ".outer_product_mean.output_proj."),
    # language-model pair track
    (r"^language_model\.base_z_combine$", "language_model.layer_weights"),
    (r"^language_model\.base_z_linear\.0\.", "language_model.pair_input_norm."),
    (r"^language_model\.base_z_linear\.1\.", "language_model.pair_proj."),
    (r"^language_model\.base_z_mlp\.1\.", "language_model.pair_output_norm."),
    (r"^language_model\.base_z_mlp\.0\.downproject\.", "language_model.single_to_pair.downproject."),
    (r"^language_model\.base_z_mlp\.0\.output_mlp\.0\.", "language_model.single_to_pair.output_fc1."),
    (r"^language_model\.base_z_mlp\.0\.output_mlp\.2\.", "language_model.single_to_pair.output_fc2."),
    # structure-head conditioning
    (r"^structure_head\.atom_encoder\.coords_linear\.", "structure_head.coords_linear."),
    (r"\.conditioning\.fourier\.w$", ".conditioning.fourier.frequencies"),
    (r"\.conditioning\.fourier\.b$", ".conditioning.fourier.phases"),
    (r"\.conditioning\.s_input_norm\.", ".conditioning.single_input_norm."),
    (r"\.conditioning\.s_proj\.", ".conditioning.single_proj."),
    (r"\.conditioning\.z_input_norm\.", ".conditioning.pair_input_norm."),
    (r"\.conditioning\.z_proj\.", ".conditioning.pair_proj."),
    (r"\.conditioning\.s_transitions\.(\d+)\.", r".conditioning.single_transition_\1."),
    (r"\.conditioning\.z_transitions\.(\d+)\.", r".conditioning.pair_transition_\1."),
    (r"\.(single|pair)_transition_(\d+)\.out_proj\.weight$", r".\1_transition_\2.mlp.down_proj.weight"),
    (r"^structure_head\.s_step_norm\.", "structure_head.single_step_norm."),
    (r"^structure_head\.s_to_token\.", "structure_head.single_to_token."),
    # token transformer: old parallel attn_blocks/transition_blocks lists interleave into layers.N
    (r"\.token_transformer\.attn_blocks\.(\d+)\.", r".token_transformer.layers.\1.@A@"),
    (r"\.token_transformer\.transition_blocks\.(\d+)\.", r".token_transformer.layers.\1.@T@"),
    (r"@A@adaln\.s_gate\.", "input_layernorm.gate_proj."),
    (r"@A@adaln\.s_shift\.", "input_layernorm.shift_proj."),
    (r"@A@adaln\.s_scale$", "input_layernorm.cond_norm.weight"),
    (r"@A@q_proj\.", "self_attn.q_proj."),
    (r"@A@kv_proj\.weight$", "self_attn.kv_proj.weight"),
    (r"@A@g_proj\.", "self_attn.gate_proj."),
    (r"@A@out_proj\.", "self_attn.o_proj."),
    (r"@A@out_gate\.", "attn_gate."),
    (r"@T@adaln\.s_gate\.", "post_attention_layernorm.gate_proj."),
    (r"@T@adaln\.s_shift\.", "post_attention_layernorm.shift_proj."),
    (r"@T@adaln\.s_scale$", "post_attention_layernorm.cond_norm.weight"),
    (r"@T@lin_swish\.", "mlp.gate_up_proj."),
    (r"@T@lin_out\.", "mlp.down_proj."),
    (r"@T@output_gate\.", "mlp_gate."),
    (r"@[AT]@", ""),
    (r"\.attn\.Wqkv\.weight$", ".self_attn.qkv_proj.weight"),
    # confidence head
    (r"^confidence_head\.pae_ln\.", "confidence_head.pae_layernorm."),
    (r"^confidence_head\.pde_ln\.", "confidence_head.pde_layernorm."),
    (r"^confidence_head\.plddt_ln\.", "confidence_head.plddt_layernorm."),
    (r"^confidence_head\.resolved_ln\.", "confidence_head.resolved_layernorm."),
    (r"^confidence_head\.s_inputs_norm\.", "confidence_head.input_embedder.single_inputs_norm."),
    (r"^confidence_head\.z_norm\.", "confidence_head.input_embedder.pair_norm."),
    (r"^confidence_head\.s_to_z_prod_", "confidence_head.input_embedder.single_to_pair_prod_"),
    (r"^confidence_head\.s_to_z_transpose\.", "confidence_head.input_embedder.single_to_pair_transpose."),
    (r"^confidence_head\.s_to_z\.", "confidence_head.input_embedder.single_to_pair."),
]

# A fused tensor, named after remapping -> the tensors it splits into along dim 0.
SPLITS = {
    ".self_attn.qkv_proj.weight": (".self_attn.q_proj.weight", ".self_attn.k_proj.weight",
                                   ".self_attn.v_proj.weight"),
    ".self_attn.kv_proj.weight": (".self_attn.k_proj.weight", ".self_attn.v_proj.weight"),
}

# Two old tensors -> the one new tensor they concatenate into, in this order along dim 0.
MERGES = {".a_proj.weight": (".mlp.gate_up_proj.weight", 0),
          ".b_proj.weight": (".mlp.gate_up_proj.weight", 1)}

#: Declared in the reference (`modeling_esmfold2.py:131-138`) but never called in its forward
#: pass, and dropped by the re-upload. Nothing reads them, so they carry no information.
DEAD = ("confidence_head.s_norm.weight", "confidence_head.s_norm.bias",
        "confidence_head.s_input_to_s.weight", "confidence_head.s_inputs_to_single.weight")


def remap(name: str) -> str:
    """An old-layout tensor name, rewritten into the re-uploaded layout."""
    for pat, rep in SUBS:
        name = re.sub(pat, rep, name)
    return name


def build_plan(old: dict, new: dict) -> dict:
    """How to rebuild every old-layout tensor from the re-uploaded one.

    ``old`` and ``new`` map a tensor name to anything exposing ``shape``; a safetensors header
    entry or a dict with a ``"shape"`` key both work. Raises ``ValueError`` when either side has
    a tensor the plan does not account for.
    """
    def shape(e):
        return list(e["shape"] if isinstance(e, dict) else e.shape)

    rename, split, merge, missing = {}, {}, {}, []
    for k in old:
        if k in DEAD:
            continue
        n = remap(k)
        mg = next((m for m in MERGES if k.endswith(m)), None)
        if mg:
            tgt, part = MERGES[mg]
            cand = n[: -len(mg)] + tgt
            if cand in new and shape(new[cand])[0] == 2 * shape(old[k])[0]:
                merge.setdefault(cand, {})[part] = k
                continue
        hit = next((s for s in SPLITS if n.endswith(s)), None)
        if hit:
            parts = [n[: -len(hit)] + p for p in SPLITS[hit]]
            if all(p in new for p in parts) and \
                    sum(shape(new[p])[0] for p in parts) == shape(old[k])[0]:
                split[k] = parts
                continue
        if n in new and shape(new[n]) == shape(old[k]):
            rename[k] = n
        else:
            missing.append(k)

    covered = set(rename.values()) | {p for ps in split.values() for p in ps} | set(merge)
    extra = sorted(set(new) - covered - {k for k in new if k.startswith("esmc.")})
    if missing or extra:
        raise ValueError(
            f"schema map does not account for {len(missing)} old and {len(extra)} new tensors; "
            f"first old {missing[:3]}, first new {extra[:3]}")
    return {"rename": rename, "split": split, "merge": merge, "dead": list(DEAD)}
