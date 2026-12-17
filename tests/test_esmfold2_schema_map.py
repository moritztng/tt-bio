"""The map between Biohub's two ESMFold2 checkpoint layouts, and its refusal to guess.

Upstream re-uploaded ESMFold2 on 2026-09-14 in a renamed layout and has published everything
since, both ESMFold2.1 repos included, only in that one. tt-bio pins the old layout. Verified
against the real checkpoints (1590 of 1594 pinned tensors byte-equal through this map, 0
mismatches), so these cases pin the rules that result depended on.

The strictness matters more than the renames: `build_plan` must raise on a tensor it cannot
account for. A state dict that silently loads nothing is what took folding down for six hours
when the hub schema moved under the pin.
"""
from __future__ import annotations

import pytest

from tt_bio.esmfold2_schema import DEAD, build_plan, remap

# one per rule family, taken from the real checkpoints
RENAMES = [
    ("folding_trunk.blocks.0.pair_transition.ffn.w12.weight",
     "folding_trunk.layers.0.pair_transition.mlp.gate_up_proj.weight"),
    ("folding_trunk.blocks.47.tri_mul_out._engine.proj_emit.weight",
     "folding_trunk.layers.47.tri_mul_out.proj_emit.weight"),
    ("msa_encoder.blocks.2.outer_product_mean.Wout.bias",
     "msa_encoder.layers.2.outer_product_mean.output_proj.bias"),
    ("msa_encoder.blocks.0.msa_pair_weighted_averaging.compute_bias.1.weight",
     "msa_encoder.layers.0.msa_pair_weighted_averaging.bias_proj.weight"),
    ("inputs_embedder.atom_attention_encoder.atom_transformer.blocks.1.ffn.w_down.weight",
     "input_embedder.atom_encoder.layers.1.mlp.down_proj.weight"),
    ("structure_head.diffusion_module.conditioning.z_transitions.1.norm.bias",
     "structure_head.conditioning.pair_transition_1.norm.bias"),
    ("structure_head.diffusion_module.conditioning.fourier.w",
     "structure_head.conditioning.fourier.frequencies"),
    ("language_model.base_z_mlp.0.output_mlp.2.weight",
     "language_model.single_to_pair.output_fc2.weight"),
    ("parcae_coda.blocks.1.tri_mul_in._engine.norm_mix.weight",
     "parcae.output_stack.layers.1.tri_mul_in.norm_mix.weight"),
    ("confidence_head.s_to_z_prod_in1.weight",
     "confidence_head.input_embedder.single_to_pair_prod_in1.weight"),
    # the token transformer is the one real re-layout: two parallel block lists interleave
    ("structure_head.diffusion_module.token_transformer.attn_blocks.3.adaln.s_gate.bias",
     "structure_head.token_transformer.layers.3.input_layernorm.gate_proj.bias"),
    ("structure_head.diffusion_module.token_transformer.transition_blocks.3.lin_swish.weight",
     "structure_head.token_transformer.layers.3.mlp.gate_up_proj.weight"),
    ("structure_head.diffusion_module.token_transformer.attn_blocks.11.out_gate.weight",
     "structure_head.token_transformer.layers.11.attn_gate.weight"),
]


@pytest.mark.parametrize("old,new", RENAMES)
def test_remap_matches_the_published_layout(old, new):
    assert remap(old) == new


def _entry(*shape):
    return {"shape": list(shape)}


def test_plan_splits_fused_projections_and_merges_paired_ones():
    old = {
        "structure_head.diffusion_module.token_transformer.attn_blocks.0.kv_proj.weight":
            _entry(1536, 768),
        "structure_head.diffusion_module.conditioning.z_transitions.0.a_proj.weight":
            _entry(512, 256),
        "structure_head.diffusion_module.conditioning.z_transitions.0.b_proj.weight":
            _entry(512, 256),
    }
    new = {
        "structure_head.token_transformer.layers.0.self_attn.k_proj.weight": _entry(768, 768),
        "structure_head.token_transformer.layers.0.self_attn.v_proj.weight": _entry(768, 768),
        "structure_head.conditioning.pair_transition_0.mlp.gate_up_proj.weight": _entry(1024, 256),
    }
    plan = build_plan(old, new)
    assert plan["rename"] == {}
    (fused, parts), = plan["split"].items()
    assert fused.endswith("kv_proj.weight")
    assert parts == ["structure_head.token_transformer.layers.0.self_attn.k_proj.weight",
                     "structure_head.token_transformer.layers.0.self_attn.v_proj.weight"]
    (target, pair), = plan["merge"].items()
    assert target.endswith("pair_transition_0.mlp.gate_up_proj.weight")
    assert pair[0].endswith("a_proj.weight") and pair[1].endswith("b_proj.weight")


def test_dead_tensors_are_skipped_not_mapped():
    plan = build_plan({name: _entry(8) for name in DEAD}, {})
    assert plan["rename"] == {} and plan["split"] == {} and plan["merge"] == {}


def test_plan_refuses_a_tensor_it_cannot_account_for():
    old = {"folding_trunk.blocks.0.pair_transition.norm.weight": _entry(256)}
    new = {"folding_trunk.layers.0.pair_transition.norm.weight": _entry(256),
           "folding_trunk.layers.0.something_upstream_added.weight": _entry(256)}
    with pytest.raises(ValueError, match="does not account for"):
        build_plan(old, new)

    with pytest.raises(ValueError, match="does not account for"):
        build_plan({"a_tensor_nobody_renamed.weight": _entry(4)}, {})


def test_bundled_language_model_is_not_the_maps_business():
    """The re-upload bundles ESMC-6B; tt-bio loads it from its own pinned repo instead."""
    old = {"folding_trunk.blocks.0.pair_transition.norm.weight": _entry(256)}
    new = {"folding_trunk.layers.0.pair_transition.norm.weight": _entry(256),
           "esmc.layers.0.input_layernorm.weight": _entry(2560)}
    assert build_plan(old, new)["rename"] == {
        "folding_trunk.blocks.0.pair_transition.norm.weight":
            "folding_trunk.layers.0.pair_transition.norm.weight"}
