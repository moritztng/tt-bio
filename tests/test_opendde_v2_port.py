"""OpenDDE-v2 weights map + config, card-free.

The synthetic tests build a state dict with the trained checkpoint's head shapes (no device, no file). The
trained-checkpoint test runs where a custody copy exists (OPENDDE_V2_CKPT, default ~/conf/opendde-v2/drop/...)."""
import os
from pathlib import Path

import pytest
import torch

from tt_bio.opendde-v2 import ConstraintEmbedder, opendde_config, route_opendde_weights
from tt_bio.opendde import OPENDDE_CONFIG


def _shapes(c_s, c_z, tri, att_ref, constraint):
    sd = {
        "linear_no_bias_sinit.weight": torch.zeros(c_s, 449),
        "layernorm_z_cycle.weight": torch.zeros(c_z),
        "pairformer_stack.blocks.0.tri_att_start.linear.weight": torch.zeros(tri, c_z),
        "structural_token_refiner.blocks.0.tri_att_start.linear.weight": torch.zeros(tri, c_z),
        "structural_token_refiner.blocks.0.attention_pair_bias.linear_nobias_z.weight": torch.zeros(att_ref, c_z),
        "structural_token_expander.role_embedding.weight": torch.zeros(7, c_s),
    }
    if constraint:
        sd["constraint_embedder.distance_z_embedder.weight"] = torch.zeros(c_z, 5)
    return sd


def test_v1_shapes_read_as_the_shipped_config():
    assert opendde_config(_shapes(384, 384, 12, 8, False)) == OPENDDE_CONFIG


def test_wide_shapes_read_their_own_widths():
    c = opendde_config(_shapes(512, 512, 16, 8, True))
    assert (c["c_s"], c["c_z"], c["pairformer_tri_heads"], c["refiner_tri_heads"], c["refiner_att_heads"]) == (512, 512, 16, 16, 8)
    assert c["c_z"] // c["refiner_tri_heads"] == 32 and c["c_s"] // c["refiner_att_heads"] == 64


def test_constraint_embedder_matches_a_float64_linear():
    g = torch.Generator().manual_seed(0)
    w = torch.randn(512, 5, generator=g)
    d = torch.randn(37, 37, 5, generator=g)
    emb = ConstraintEmbedder({"distance_z_embedder.weight": w})
    out = emb(d)
    ref = d.double() @ w.double().T
    assert out.shape == (37, 37, 512)
    assert ((out.double() - ref).norm() / ref.norm()).item() < 1e-6
    assert emb(None) is None


CKPT = Path(os.environ.get("OPENDDE_V2_CKPT", Path.home() / "conf/opendde-v2/drop/opendde_v2_rc_bf16.pt"))


@pytest.mark.skipif(not CKPT.exists(), reason="no OpenDDE-v2 checkpoint on this host")
def test_trained_checkpoint_routes_every_key_and_reads_its_widths():
    from tt_bio.opendde-v2 import load_opendde-v2_checkpoint
    sd = load_opendde-v2_checkpoint(CKPT)
    c = opendde_config(sd)
    assert (c["c_s"], c["c_z"], c["c_s_inputs"], c["pairformer_tri_heads"], c["refiner_tri_heads"], c["refiner_att_heads"]) \
        == (512, 512, 449, 16, 16, 8)
    r = route_opendde_weights(sd)
    # Every key lands in exactly one subtree, except the training-only design-condition embedder.
    n = len(r["expander"]) + len(r["constraint"]) + len(r["shared"]) \
        + sum(1 for k in sd if k.startswith("structural_token_refiner."))
    training_only = [k for k in sd if k.startswith("design_condition_embedder.")]
    assert len(training_only) == 2 and n + len(training_only) == len(sd)
    assert r["refiner_blocks"] == 4
    assert r["shared"]["diffusion_module.diffusion_conditioning.linear_no_bias_z.weight"].shape == (256, 512)
    assert list(r["constraint"]) == ["distance_z_embedder.weight"]
    assert not any(k.startswith("constraint_embedder.") for k in r["shared"])
    assert ConstraintEmbedder(r["constraint"]).c_z == 512
    # Without the constraint embedder (the v1 layout) the subtree is empty and nothing else moves.
    r1 = route_opendde_weights({k: v for k, v in sd.items() if not k.startswith("constraint_embedder.")})
    assert r1["constraint"] == {} and r1["shared"].keys() == r["shared"].keys()
