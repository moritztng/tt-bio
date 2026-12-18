"""PXDesign-d: the generator, assembled from tt-bio's Protenix modules.

The whole model is `design_condition_embedder` + `diffusion_module`. There is no trunk, no
MSA stack and no confidence head, so this class is `Protenix` with the trunk replaced by
two lookups:

  * `s_trunk` is zeros. Upstream does the same (`ProtenixDesign.get_condition_embedding`),
    and it is the reason a design costs a third of a fold.
  * `z_trunk` is an `Embedding(65, 128)` over the 64-bin distogram of the target, so the
    structural conditioning enters as a pair-tensor lookup rather than 48 Pairformer blocks.

Everything after that -- the diffusion pair conditioning, the atom caches, the EDM sampler,
the 16-block token DiT -- is `tt_bio.protenix` unchanged, running the design checkpoint's
own depths and widths (16 DiT blocks, 4+4 atom transformer, c_z=128), which it reads off
the weights.

What is new arithmetic, and therefore what this file actually adds, is two lines: the
`Embedding(65, 128)` lookup and `input_map`, a `Linear(430 -> 449)` over a per-token
channel set that differs from Protenix's.

Input features come from `tt_bio.pxdesign.featurize` (the design-specific half) on top of a
Protenix-style atom array. tt-bio does not yet build that atom array from a CIF; see
`scripts/pxdesign_port/design_e2e.py` for the captured-input path.
"""
from __future__ import annotations

import torch
import ttnn

from .. import tenstorrent as _T
from ..protenix import (BH_DIT_FP32_NORMAL, DIT_MM_WH, QSPLIT_NORMAL, AtomAttentionEncoder, AtomFeaturization,
                        DiffusionModule, Protenix, edm_sample)
from .featurize import condition_template_index
from ..envflags import env_flag

# Upstream's sampler settings, as an actual `pxdesign` run uses them. 400 steps and a
# constant eta of 2.5 both differ from Protenix's fold defaults (200 steps, eta 1.5).
#
# The eta is the one to be careful about, because `configs_base.py` and the CLI disagree and
# the CLI wins. `configs_base.py` declares `eta_schedule = piecewise_65, 1.0 -> 2.5`, but
# `pxdesign/runner/cli.py common_run_options` defaults `--eta_type const --eta_min 2.5
# --eta_max 2.5` and `pxdesign/utils/infer.py ALIASES` remaps those three flags straight onto
# `sample_diffusion.eta_schedule`. Both `pxdesign infer` and `pxdesign pipeline` go through
# that wrapper on every invocation, and neither preset overrides it, so piecewise_65 never
# reaches a real run. Verified against the upstream reference on the PD-L1 anchor
# (`scripts/pxdesign_port/upstream_ref.py`): const 2.5 reproduces the conditioned target to
# 0.62 / 0.63 A, piecewise_65 to 0.69 / 8.34 A. Pass the `eta_schedule` argument to run the
# config's declared schedule instead.
DESIGN_N_STEP = 400
DESIGN_ETA_SCHEDULE = {"type": "const", "min": 2.5, "max": 2.5}
DESIGN_ETA_SCHEDULE_CONFIG = {"type": "piecewise_65", "min": 1.0, "max": 2.5}
# Churn. These have no CLI flag, so `configs_base.py` is the last word on them and they
# differ from Protenix-v2's 0.8 / 1.0. gamma_min 0.01 keeps the noise re-injection on for
# effectively the whole trajectory instead of stopping once sigma drops below 1.0.
DESIGN_GAMMA0 = 1.0
DESIGN_GAMMA_MIN = 0.01

# PXDesign's Wormhole set (both modes: --fast is a trunk lever and there is no trunk): the family normal set plus the
# Protenix diffusion levers that act on a design. Graded on the design page cell (laczc_512_nomsa, 400 steps), 8 seeds
# pooled against the family set with a second family arm as the floor (perf/pxdesign/lever_grade.py): a design's
# trajectory re-rolls on any numeric change, so no same-seed bar can pass. Galaxy chip at 1000 MHz (spd-m-pxdesign lv5,
# 2026-10-27), PASS: CA-CA bond error 0.0258 -> 0.0257 A, fit-RMSD -0.03 [-0.63, +0.58] A, radius of gyration -0.08
# [-0.39, +0.24] A, contact residues +0.1 [-4.1, +4.3]; warm 23.00 -> 21.43 s a design. atom_kvcat is bit-identical on
# top of adaln_mod. atom_mm16 on top of that set, same protocol (lv6, chip 13 at 1000 MHz), PASS: CA-CA bond error
# +0.0007 [-0.0018, +0.0031] A, fit-RMSD -0.03 [-0.62, +0.56] A, contact residues -0.1 [-5.1, +4.8]; warm 20.78 -> 19.18 s.
# dit_kc + dit_mask8 on top (lv7, chip 29 at 1000 MHz), PASS: CA-CA bond error -0.0010 [-0.0045, +0.0024] A, fit-RMSD
# +0.08 [-0.49, +0.65] A, contact residues -0.1 [-4.5, +4.2]; warm 19.08 -> 17.96 s.
# S16 diffusion stack on top (spd-m-pxdesign-2 wh_diff_s1, .107 node 1 @1000 MHz, 2026-12-04), PASS pooled:
# +adaln32+atom_adaln32+atom_frame+dit_gres+dit_kv_res+dit_mask_mcast+edm_device+atom_ws+dit_adaln_m5+dit_z16;
# CA-CA bond error +0.0012 [-0.0013, +0.0038] A, fit-RMSD +0.19 [-0.38, +0.76] A, rg -0.36 [-0.97, +0.24] A,
# contact residues -0.5 [-3.9, +2.9]; warm 19.69 -> 17.91 s (-9.1 %, 0.90x A100).
# Blackhole takes the shared Protenix-family fp32 recentred token-DiT stack (BH_DIT_FP32_NORMAL).
# Graded on qb1 p150a card 2 @ 1350 MHz (laczc_512_nomsa, 400 steps, 12 paired seeds, 2026-12-18), PASS pooled
# (pass_pose FAIL as expected for chaotic 400-step sampling under numeric change; same bar as WH_DESIGN_LEVERS):
# CA-CA bond error +0.0002 [-0.0021, +0.0026] A, fit-RMSD +0.0146 [-0.4863, +0.5155] A, CA clashes 0 [0.0, 0.0],
# rg +0.1656 [-0.2176, +0.5489] A, contact residues -2.4167 [-6.5201, +1.6868]; interleaved ABBA warm 12.556 -> 11.869 s
# (-5.47 %, min AICLK >= 1343 MHz). Larger ragged shapes on qb1 (indicative, single-order):
# laczc_768 (848 tok) 17.391 -> 16.021 s, laczc_960 (1040 tok) 21.616 -> 19.887 s, 0 clashes, finite coords.
BH_DESIGN_LEVERS = _T.NORMAL_LEVERS | BH_DIT_FP32_NORMAL
WH_DESIGN_LEVERS = (_T.NORMAL_LEVERS | QSPLIT_NORMAL | DIT_MM_WH
                    | {"adaln_mod", "atom_kvcat", "atom_mm16", "pz_device", "dit_shoist", "dit_kc", "dit_mask8",
                       "adaln32", "atom_adaln32", "atom_frame", "dit_gres", "dit_kv_res", "dit_mask_mcast",
                       "edm_device", "atom_ws", "dit_adaln_m5", "dit_z16"})

_EMBEDDER = "design_condition_embedder.condition_template_embedder.embedder.weight"
_INPUT_MAP = "design_condition_embedder.input_embedder.input_map."


class ProtenixDesign(Protenix):
    """PXDesign-d binder generator on Tenstorrent (inference-only).

    design(feats) -> atom coords (n_sample, N_atom, 3). `feats` is a Protenix-style
    input_feature_dict plus the design keys `conditional_templ`, `conditional_templ_mask`,
    `hotspot` and a 36-way `restype`.
    """

    C_S = 384          # s_trunk width; zeros, but the conditioning LN expects the channels

    def __init__(self, model_state_dict, compute_kernel_config, device=None,
                 diffusion_fp32=None, levers=None):
        # Deliberately not Protenix.__init__: there is no trunk and no confidence head in
        # this checkpoint, and building either from an empty state dict would silently make
        # a wrong module rather than fail.

        import tt_bio.tenstorrent as _TT
        from ..tenstorrent import get_device
        self._w = model_state_dict
        self.compute_kernel_config = compute_kernel_config
        self.dev = device or get_device()
        resolved_fp32 = (env_flag("PROTENIX_DIFFUSION_FP32_DEVICE", True)
                         if diffusion_fp32 is None else diffusion_fp32)
        self._fast = _TT._FAST_MODE
        self.distogram_grid = None   # Protenix.__init__ state read by the inherited full-data path
        _TT.set_fast_mode(False)     # --fast is a trunk lever, and there is no trunk here
        # The diffusion module is Protenix's, so it builds and samples under the family's
        # normal lever set, plus WH_DESIGN_LEVERS on Wormhole (`levers` / TT_BIO_LEVERS
        # override it); the trunk levers in that set have nothing to act on here.
        self._levers = _TT.model_levers(normal=WH_DESIGN_LEVERS if _TT.is_wormhole() else BH_DESIGN_LEVERS, spec=levers)
        with _TT.levers(self._levers):
            self._build(resolved_fp32, compute_kernel_config)

    def _build(self, resolved_fp32, compute_kernel_config):
        # Skipping Protenix.__init__ means state added there has to be mirrored here, and this
        # memo is read by an INHERITED method: _diffusion_pair_cond (protenix.py:2221) passes
        # it to row_block_after_refusal. pxdesign's diffusion is fp32 by default, which is the
        # branch that takes the refusal path, so without this every pxdesign run whose pair
        # conditioning gets refused dies on AttributeError. Measured on whglx 2026-09-23: 1024
        # and 1536 target residues, both 50-55 s in, both cards wasted.
        self._paircond_rows_refused: dict = {}

        def under(pfx):
            return {k[len(pfx):]: v for k, v in self._w.items() if k.startswith(pfx)}

        self.input_aae = AtomAttentionEncoder(
            under("design_condition_embedder.input_embedder.atom_attention_encoder."),
            compute_kernel_config)
        diffusion_dtype = ttnn.float32 if resolved_fp32 else ttnn.bfloat16
        self.diff_feat = AtomFeaturization(under("diffusion_module.atom_attention_encoder."),
                                           compute_kernel_config, dtype=diffusion_dtype)
        self.diffusion = DiffusionModule(under("diffusion_module."), self.dev,
                                         compute_kernel_config, diffusion_fp32=resolved_fp32)
        self.templ_embed = self._w[_EMBEDDER]                        # (65, c_z)
        self.C_Z = int(self.templ_embed.shape[-1])
        self.trunk = None
        self.confidence_head = None

    @classmethod
    def load_from_checkpoint(cls, path, compute_kernel_config=None, device=None):
        """Load the pxdesign generator checkpoint (.pt). Untrusted weights, weights_only."""
        from ..tenstorrent import get_device
        dev = device or get_device()
        ckc = compute_kernel_config or ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
            packer_l1_acc=True)
        ck = torch.load(path, map_location="cpu", weights_only=True)
        return cls(cls.design_state_dict(ck, path), ckc, dev)

    @staticmethod
    def design_state_dict(checkpoint, path="<checkpoint>"):
        """Strip the `module.` prefix and refuse anything that is not the generator.
        Handed protenix-v2 this would otherwise build a design model with no conditioning
        embedding and no input_map, and fail much later with a shape error."""
        ck = checkpoint.get("model", checkpoint)
        sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck.items()}
        if _EMBEDDER not in sd:
            raise ValueError(f"{path} is not a PXDesign generator checkpoint: no {_EMBEDDER}")
        return sd

    def _s_inputs(self, feats, fi):
        """InputFeatureEmbedderDesign: the shared atom encoder, a design-specific per-token
        concat, then `input_map`.

        `add_feat1`/`add_feat2` are `one_hot(0, 4)` per token -- upstream overwrites whatever
        it was handed with zeros before the one-hot, so they are constant, not features.
        `plddt` and `hotspot` default to zeros when absent, same as upstream."""
        tt, N = self._tt, fi["N"]
        NT = fi["NT"]
        zeros = torch.zeros(NT, 1)
        one_hot0 = torch.zeros(NT, 4)
        one_hot0[:, 0] = 1.0

        def tok(name, width):
            v = feats.get(name)
            if v is None:
                return zeros if width == 1 else one_hot0
            return v.reshape(NT, width).float()

        atoms, emb_mt, Mmat = self._embedder_atoms(feats, fi)
        return self.input_aae(
            *map(tt, atoms), emb_mt, tt(Mmat),
            tt(feats["restype"].reshape(NT, -1).float()), tt(tok("plddt", 1)),
            tt(tok("hotspot", 1)), tt(one_hot0), tt(one_hot0))

    def _condition_z(self, feats, NT):
        """ConditionTemplateEmbedder: `embedder[mask * (1 + bin)]`, on host.

        A gather of NT*NT rows out of a 65-row table is 4 MB of table lookups at the anchor
        and no arithmetic at all, so it stays on host; the tensor is uploaded once, in the
        diffusion's own dtype, and every op after it is on device."""
        idx = condition_template_index(feats["conditional_templ"],
                                       feats["conditional_templ_mask"])
        if idx.shape != (NT, NT):
            raise ValueError(f"conditional_templ is {tuple(idx.shape)}, expected "
                             f"({NT}, {NT}) -- one row per token")
        hi = int(idx.max())
        if hi >= self.templ_embed.shape[0]:
            raise ValueError(f"condition index {hi} is outside the "
                             f"{self.templ_embed.shape[0]}-row conditioning embedding")
        return self.templ_embed[idx].to(torch.float32)               # (NT, NT, c_z)

    def _trunk_cond(self, feats, *, progress_fn=None, n_cycles=None):
        """Everything before the sampler. Same contract and same `cond` dict as
        `Protenix._trunk_cond`, with the trunk's two outputs replaced by the design's."""
        if n_cycles is not None:
            raise ValueError("PXDesign-d has no trunk, so there is nothing to recycle; "
                             "drop n_cycles")
        fi = self._atom_feat_inputs(feats)
        N, NT, nb, nq, nk = fi["N"], fi["NT"], fi["nb"], fi["nq"], fi["nk"]
        mt, S = fi["mt"], fi["S"]
        s_inputs_tt = self._s_inputs(feats, fi)
        s_inputs_tt = ttnn.linear(
            s_inputs_tt, self._tt(self._w[_INPUT_MAP + "weight"].t().contiguous()),
            bias=self._tt(self._w[_INPUT_MAP + "bias"].reshape(1, -1)),
            compute_kernel_config=self.compute_kernel_config)
        s_inputs = self._to_host(s_inputs_tt)[:NT]
        s_trunk = torch.zeros(NT, self.C_S)

        dtt = self.diffusion._up
        mt_dev = dtt(mt.reshape(-1, 1).float())
        c_l = self._to_host(self.diff_feat.c_l(dtt(feats["ref_pos"]), dtt(fi["ref_charge_asinh"]),
                                               dtt(feats["ref_mask"].reshape(N, 1)),
                                               dtt(fi["f_in"])), (N, 128))
        p_lm = self._to_host(self.diff_feat.p_lm(dtt(fi["d"]), dtt(fi["v"]), dtt(fi["invd"]),
                                                 mt_dev), (nb, nq, nk, 16))
        relp = feats["relp"] if "relp" in feats else self._generate_relp(feats)
        z_tt = dtt(self._condition_z(feats, NT))
        pair_z = self._diffusion_pair_cond(z_tt, relp).reshape(NT, NT, self.C_Z)
        p_lm = p_lm + self._plm_z_term(pair_z, fi["a2t"], nb, nq, nk)
        cond = {"s_trunk": s_trunk, "s_inputs": s_inputs, "pair_z": pair_z, "c_l": c_l,
                "p_lm": p_lm, "S": S, "mask_trunked": mt.float()}
        cond = self._bucket_token_axis(cond, NT)
        if self.diffusion.device_dit:
            cond["dit_z"] = self.diffusion._dit_z_device(cond["pair_z"])
        else:
            cond["dit_biases"] = self.diffusion._dit_pair_biases(
                cond["pair_z"], cond.get("structural_pair_attn_bias"))
        return cond, dict(N=N, NT=NT, s_inputs=s_inputs, s_trunk=s_trunk, z_trunk=None)

    def _bucket_token_axis(self, cond, NT):
        """Pad the token axis out to ``token_axis.BUCKET_MULTIPLE["pxdesign"]``, masked.

        Same pad + mask as every other model, and no slice-back: PXDesign's output is atom
        coordinates, so the token axis never reaches it. What the padded tokens must not do is
        reach a REAL token, and there are exactly two routes.

          * As attention KEYS in the 24-block token DiT. ``structural_pair_attn_bias`` is the hook
            already threaded to both the host (``_dit_pair_biases``) and device
            (``_dit_block_biases``) bias precomputes, so the additive -1e9 goes there. OpenDDE
            uses the same slot for its structural bias; PXDesign leaves it unset, which is
            asserted rather than assumed.
          * Through the atom<->token matrix S (N_atom, NT). Zero-padding its token axis closes
            both directions at once: ``S_dev`` gives a padded token no atom to write to, and
            ``Smean_dev`` divides its all-zero column by sum + 1e-6, so it reads no atom either.

        Everything downstream takes NT from ``cond["s_inputs"].shape[0]`` (protenix.py
        ``_denoise``, ``_prepare_device``), so padding the cond dict is the whole change. ``aux``
        keeps the real NT and the unpadded tensors; the callers that write output use those.
        """
        import torch.nn.functional as F
        from ..token_axis import bucket_enabled, bucket_multiple, pad_amount, token_pad_masks_torch
        pad = pad_amount(NT, bucket_multiple("pxdesign")) if bucket_enabled() else 0
        if not pad:
            return cond
        NTp = NT + pad
        assert "structural_pair_attn_bias" not in cond, \
            "PXDesign now sets a structural bias; add the pad mask to it instead of replacing it"
        _, _, additive = token_pad_masks_torch(NT, NTp)
        out = dict(cond)
        out["s_trunk"] = F.pad(cond["s_trunk"], (0, 0, 0, pad))
        out["s_inputs"] = F.pad(cond["s_inputs"], (0, 0, 0, pad))
        out["pair_z"] = F.pad(cond["pair_z"], (0, 0, 0, pad, 0, pad))
        out["S"] = F.pad(cond["S"], (0, pad))
        # (1, NTp): a per-KEY additive, broadcast over heads and queries by both bias precomputes.
        out["structural_pair_attn_bias"] = additive.reshape(1, NTp)
        return out

    @_T.under_levers
    def design(self, feats, *, n_step=DESIGN_N_STEP, n_sample=1, seed=None,
               eta_schedule=None, progress_fn=None, max_parallel_samples=None, trace=False):
        """Generate binder coordinates. Returns (n_sample, N_atom, 3) host fp32.

        Defaults are what an upstream run uses: 400 steps, eta constant 2.5, gamma0 1.0,
        gamma_min 0.01. The design_token_mask half of the output is the designed binder;
        the rest reproduces the conditioned target. trace=True replays a captured trace of
        each denoise step (needs a device opened with get_device(trace="protenix")).

        Sample k is meant to come from seed + k whether it was generated alone or in a
        batch, so that `--num_designs` changes how many designs come back and not which
        ones. It does not hold across the n_sample == 1 boundary: measured on Wormhole
        (9ck4 chain B, 60-residue binder, seed 42, 50 steps), n_sample 2 and 3 agree with
        each other bit-for-bit on designs 0 and 1, and both differ from n_sample 1. The
        device denoise is batch-invariant, so the difference is the seeding branch below,
        where n_sample 1 takes the single-stream `member_seeds=None` path. Do not rely on
        a design surviving a change of --num_designs until that is closed."""
        if trace:
            _T.require_trace_region("design(trace=True)")
        cond, aux = self._trunk_cond(feats, progress_fn=progress_fn)
        eta = DESIGN_ETA_SCHEDULE if eta_schedule is None else eta_schedule
        M = int(n_sample)
        sampler = dict(n_step=n_step, step_scale=eta, gamma0=DESIGN_GAMMA0,
                       gamma_min=DESIGN_GAMMA_MIN, progress_fn=progress_fn, trace=trace)
        if M > 1 and getattr(self.diffusion, "supports_multiplicity", False):
            # Design k draws from its own `seed + k` stream, the same one it would draw
            # from as a run of its own, so --num_designs is a throughput knob and not a
            # different set of designs. Without member_seeds the batch shares one stream
            # and design 0 of three is not the design a single-design run at that seed
            # produced, which makes --seed reproducible only at a fixed --num_designs.
            return edm_sample(self.diffusion, cond, aux["N"], multiplicity=M,
                              max_parallel_samples=max_parallel_samples or M, seed=seed,
                              member_seeds=None if seed is None else
                              [seed + k for k in range(M)],
                              **sampler)
        return torch.stack([edm_sample(self.diffusion, cond, aux["N"],
                                       seed=None if seed is None else seed + k, **sampler)[0]
                            for k in range(M)], 0)

    def fold(self, *args, **kwargs):
        raise NotImplementedError(
            "PXDesign-d generates binders rather than folding a sequence, and it has no "
            "confidence head; call design() and score with the Protenix filter stage")
