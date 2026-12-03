"""Unit tests for tt_bio.train.conditioning (CPU, card-free)."""

from __future__ import annotations

import sys
import unittest

import numpy as np
import torch

from tt_bio.train.conditioning import (
    ChannelSpec,
    ConditioningRegistry,
    developability_channels,
    load_registry,
)


class TestConditioningRegistry(unittest.TestCase):
    def test_empty_registry_zero_overhead_identity(self):
        reg = ConditioningRegistry()
        self.assertEqual(len(reg), 0)
        self.assertFalse(bool(reg))
        s = torch.randn(2, 8, 16)
        z = torch.randn(2, 8, 8, 12)
        c = torch.randn(2, 8, 10)
        batch = {}
        self.assertIs(reg.apply_sequence(s, batch), s)
        self.assertIs(reg.apply_pair(z, batch), z)
        self.assertIs(reg.apply_cond(c, batch), c)
        self.assertIsNone(reg.delta_sequence(batch))
        self.assertIsNone(reg.delta_pair(batch))
        self.assertIsNone(reg.delta_cond(batch))

    def test_missing_key_raises_never_zeros(self):
        reg = ConditioningRegistry()
        reg.register("charge", "sequence", in_dim=1, out_dim=8)
        with self.assertRaises(KeyError) as ctx:
            reg.apply_sequence(torch.zeros(1, 4, 8), {})
        self.assertIn("charge", str(ctx.exception))

    def test_shape_validation(self):
        reg = ConditioningRegistry()
        reg.register("seq_c", "sequence", in_dim=3, out_dim=8)
        reg.register("pair_c", "pair", in_dim=2, out_dim=4)
        reg.register("glob_c", "global", in_dim=2, out_dim=6)

        with self.assertRaises(ValueError):
            reg.delta_sequence({"seq_c": torch.zeros(2, 3)})  # 2D instead of 3D
        with self.assertRaises(ValueError):
            reg.delta_sequence({"seq_c": torch.zeros(2, 4, 5)})  # wrong in_dim
        with self.assertRaises(ValueError):
            reg.delta_pair({"pair_c": torch.zeros(1, 4, 5, 2)})  # non-square pair
        with self.assertRaises(ValueError):
            reg.delta_cond({"glob_c": torch.zeros(1, 4, 2)})  # 3D instead of 2D

    def test_l1_fp64_gradcheck_and_broken_arm(self):
        reg = developability_channels(init="normal")
        reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        rng = np.random.default_rng(42)
        batch = {
            "residue_type": rng.integers(0, 20, size=(2, 8)),
            "padding_mask": np.ones((2, 8), dtype=np.float32),
        }
        batch["padding_mask"][1, 6:] = 0.0

        ok = reg.gradcheck_fp64(batch, seq_len=8, mask=batch["padding_mask"])
        self.assertTrue(ok["passed"], f"L1 gradcheck failed: {ok}")
        self.assertLess(ok["worst_rel_err"], 1e-4)

        broken = reg.gradcheck_fp64(batch, seq_len=8, mask=batch["padding_mask"], break_arm=True)
        self.assertFalse(broken["passed"], "Broken arm MUST fail L1 gradcheck")
        self.assertGreater(broken["worst_rel_err"], 1.0)

    def test_host_params_and_state_roundtrip(self):
        reg = developability_channels(init="normal")
        reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        hp = reg.host_params("cond.")
        self.assertEqual(len(hp), 6)  # 3 channels * (weight + bias)

        sd = reg.state_dict()
        reg2 = developability_channels(init="zero")
        reg2.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        reg2.load_state_dict(sd)
        for (n1, p1), (n2, p2) in zip(reg.named_parameters(), reg2.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertTrue(torch.equal(p1, p2))

    def test_load_registry_factory(self):
        reg = load_registry("tt_bio.train.conditioning:developability_channels")
        self.assertEqual(set(reg.names), {"res_developability", "pair_developability", "global_developability"})

    def test_no_ttnn_import_on_conditioning(self):
        import subprocess
        r = subprocess.run(
            [sys.executable, "-c", "import tt_bio.train.conditioning, sys; assert 'ttnn' not in sys.modules"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
