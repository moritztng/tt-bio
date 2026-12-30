"""A cond spec must send a warm worker back to the checkpoint, not reuse its registry.

`--cond-spec` crosses to a worker as `config["conditioning"]` (rfd4/fleet.design_via_controller),
and `worker.py` reads it in exactly one place: the `eng_kw` it builds *when it rebuilds the
engine*. What decides a rebuild is `run_config_hash`. While `conditioning` was outside that
hash, a design job carrying a cond spec hashed the same as the plain job before it, the warm
worker kept the engine it already held, and the spec never reached
`rfd4/network.apply_training_checkpoint`. The job still ran, still billed, and came back
byte-identical to the unconditioned run: accepted and silently dropped, with no error anywhere
to say so. That is what these tests pin.
"""

from tt_bio.host_controller import run_config_hash

BASE = {
    "kind": "design",
    "engine": "rfd4",
    "recipe": "thinking_medium",
    "checkpoint": "/weights/ema_step_124000.ckpt",
}

SPEC_A = {"channels": [{"name": "rlt_res_sap", "kind": "sequence", "in_dim": 1}]}
SPEC_B = {"channels": [{"name": "rlt_binder_pI", "kind": "sequence", "in_dim": 17}]}


def test_a_cond_spec_does_not_hash_like_the_plain_run_before_it():
    """The regression itself: same weights, same recipe, one carries a cond spec."""
    assert run_config_hash(BASE) != run_config_hash({**BASE, "conditioning": SPEC_A})


def test_two_different_cond_specs_do_not_share_a_hash():
    """Two specs name different channels, so they load different projector weights."""
    assert run_config_hash({**BASE, "conditioning": SPEC_A}) != \
           run_config_hash({**BASE, "conditioning": SPEC_B})


def test_a_factory_spec_is_hashed_like_any_other_conditioning():
    """`module.path:factory_fn` crosses as itself and still decides the registry."""
    factory = "tt_bio.train.conditioning:renal_clearance_channels"
    assert run_config_hash({**BASE, "conditioning": factory}) != run_config_hash(BASE)
    assert run_config_hash({**BASE, "conditioning": factory}) == \
           run_config_hash({**BASE, "conditioning": factory})


def test_the_same_cond_spec_still_keeps_a_worker_warm():
    """The point of the hash: a second job with the same spec must not force a reload."""
    assert run_config_hash({**BASE, "conditioning": SPEC_A}) == \
           run_config_hash({**BASE, "conditioning": dict(SPEC_A)})


def test_a_run_that_names_no_conditioning_keeps_the_hash_it_had_before():
    """A controller and its agents may run different versions, so an absent or empty
    `conditioning` must hash exactly as it did before this key existed."""
    for empty in (None, {}, ""):
        assert run_config_hash({**BASE, "conditioning": empty}) == run_config_hash(BASE)


def test_dropping_a_cond_spec_also_reloads():
    """Symmetric: a plain job behind a conditioned one must not inherit its registry."""
    assert run_config_hash({**BASE, "conditioning": SPEC_A}) != run_config_hash(BASE)
