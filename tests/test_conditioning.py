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
    renal_clearance_channels,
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
        reg_rc = load_registry("tt_bio.train.conditioning:renal_clearance_channels")
        self.assertEqual(set(reg_rc.names), {"res_renal_clearance", "pair_renal_clearance", "global_energetics"})

    def test_renal_clearance_channels_motifs_explicit_and_gradcheck(self):
        reg = renal_clearance_channels(init="normal")
        reg.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        # Sequence with NG (2,7), MM (12,12), DS (3,15), and padded tail
        rt = np.array(
            [
                [0, 2, 7, 12, 12, 1, 3, 15],
                [4, 17, 1, 11, 6, 9, 2, 7],
            ],
            dtype=np.int64,
        )
        mask = np.ones((2, 8), dtype=np.float32)
        mask[1, 6:] = 0.0  # masks out trailing NG on example 1
        batch = {"residue_type": rt, "padding_mask": mask}

        ok = reg.gradcheck_fp64(batch, seq_len=8, mask=mask)
        self.assertTrue(ok["passed"], f"renal_clearance L1 gradcheck failed: {ok}")
        self.assertLess(ok["worst_rel_err"], 1e-4)

        broken = reg.gradcheck_fp64(batch, seq_len=8, mask=mask, break_arm=True)
        self.assertFalse(broken["passed"], "Broken arm MUST fail L1 gradcheck")

        # Verify explicit cond/<name> overrides sequence-derived features without dropping
        explicit_g = torch.tensor([[1.5, -0.5, 0.25, 0.8], [-0.2, 0.7, -0.1, 0.4]], dtype=torch.float32)
        batch_exp = {**batch, "cond": {"global_energetics": explicit_g}}
        d_default = reg.delta_cond(batch, seq_len=8, mask=mask)
        d_explicit = reg.delta_cond(batch_exp, seq_len=8, mask=mask)
        self.assertFalse(torch.allclose(d_default, d_explicit))

    def test_spmd_per_rank_cond_batching_and_sum_grad_reduction(self):
        """Per-chip cond/<name> batches flow without broadcast and grads sum exactly across chips."""
        from tt_bio.train.spmd_rfd4 import (
            WINNER_SMALL_KEYS,
            gather_winner_batches,
            select_rank_batches,
        )

        world, K, L = 4, 3, 6
        rng = np.random.default_rng(7)
        pool = []
        for i in range(world):
            pool.append(
                {
                    "residue_type": torch.from_numpy(rng.integers(0, 20, size=(K, L))),
                    "padding_mask": torch.ones((K, L), dtype=torch.float32),
                    "cond": {
                        "res_renal_clearance": torch.randn(K, L, 5),
                        "pair_renal_clearance": torch.randn(K, L, L, 2),
                        "global_energetics": torch.randn(K, 4),
                    },
                }
            )

        _, rank_bts, stacked_bt = select_rank_batches(pool, step_idx=0, world=world, stack=True)
        self.assertEqual(stacked_bt["cond"]["global_energetics"].shape, (world * K, 4))
        win_indices = [2, 0, 1, 2]
        rank_bws, stacked_bw = gather_winner_batches(rank_bts, win_indices, keys=WINNER_SMALL_KEYS)
        self.assertEqual(stacked_bw["cond"]["res_renal_clearance"].shape, (world, L, 5))
        for r, w in enumerate(win_indices):
            self.assertTrue(
                torch.equal(
                    stacked_bw["cond"]["global_energetics"][r : r + 1],
                    pool[r]["cond"]["global_energetics"][w : w + 1],
                )
            )

        # Compare batched SPMD backward (MeshBridge.backward_ups) vs explicit per-chip sum
        reg_spmd = renal_clearance_channels(init="normal")
        reg_spmd.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        reg_ref = renal_clearance_channels(init="zero")
        reg_ref.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        reg_ref.load_state_dict(reg_spmd.state_dict())

        cot_s = torch.randn(world, L, 16)
        cot_z = torch.randn(world, L, L, 8)
        cot_c = torch.randn(world, L, 12)

        # SPMD batched pass across all `world` chips
        ds = reg_spmd.delta_sequence(stacked_bw, seq_len=L, mask=stacked_bw["padding_mask"])
        dz = reg_spmd.delta_pair(stacked_bw, mask=stacked_bw["padding_mask"])
        dc = reg_spmd.delta_cond(stacked_bw, seq_len=L, mask=stacked_bw["padding_mask"])
        torch.autograd.backward([ds, dz, dc], [cot_s, cot_z, cot_c])
        spmd_grads = {nm: p.grad.detach().clone() for nm, p in reg_spmd.named_parameters("cond.")}

        # Reference: sum of independent per-chip gradients (exact scale=1.0 DP sum)
        for r in range(world):
            bw_r = rank_bws[r]
            ds_r = reg_ref.delta_sequence(bw_r, seq_len=L, mask=bw_r["padding_mask"])
            dz_r = reg_ref.delta_pair(bw_r, mask=bw_r["padding_mask"])
            dc_r = reg_ref.delta_cond(bw_r, seq_len=L, mask=bw_r["padding_mask"])
            torch.autograd.backward(
                [ds_r, dz_r, dc_r],
                [cot_s[r : r + 1], cot_z[r : r + 1], cot_c[r : r + 1]],
            )
        ref_grads = {nm: p.grad.detach().clone() for nm, p in reg_ref.named_parameters("cond.")}

        self.assertEqual(set(spmd_grads), set(ref_grads))
        for nm in spmd_grads:
            self.assertTrue(torch.isfinite(spmd_grads[nm]).all(), nm)
            self.assertGreater(float(spmd_grads[nm].norm().item()), 0.0, nm)
            self.assertTrue(
                torch.allclose(spmd_grads[nm], ref_grads[nm], atol=1e-5, rtol=1e-5),
                f"SPMD grad mismatch on {nm}: max_diff={(spmd_grads[nm] - ref_grads[nm]).abs().max().item()}",
            )

        # Broken arm: broadcasting chip 0's batch to all `world` chips MUST mismatch
        reg_bad = renal_clearance_channels(init="zero")
        reg_bad.resolve_dims(seq_dim=16, pair_dim=8, cond_dim=12)
        reg_bad.load_state_dict(reg_spmd.state_dict())
        _, bad_bw = gather_winner_batches([rank_bts[0]] * world, [win_indices[0]] * world, keys=WINNER_SMALL_KEYS)
        ds_b = reg_bad.delta_sequence(bad_bw, seq_len=L, mask=bad_bw["padding_mask"])
        torch.autograd.backward([ds_b], [cot_s])
        bad_g = dict(reg_bad.named_parameters("cond."))["cond.res_renal_clearance.weight"].grad
        self.assertFalse(torch.allclose(bad_g, ref_grads["cond.res_renal_clearance.weight"], atol=1e-4))

    def test_no_ttnn_import_on_conditioning(self):
        import subprocess
        r = subprocess.run(
            [sys.executable, "-c", "import tt_bio.train.conditioning, sys; assert 'ttnn' not in sys.modules"],
            capture_output=True, text=True, check=False,
        )
        self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == "__main__":
    unittest.main()
