"""OpenFold3 ``SampleDiffusion`` (AF3 Algorithm 18) device sampler -- the EDM sampler
loop around the gated ``OF3DiffusionModule``.

This is the P9 leg-2 sub-leg: a host-orchestrated rollout that, per step ``tau``,
runs the gated ``OF3DiffusionConditioning`` (with the step's t-dependent Fourier noise
embedding) + the gated ``OF3DiffusionModule`` to denoise the atom positions, then
applies the EDM update. The random per-step artefacts (``centre_random_augmentation``
rotation/translation, the additive noise) are replayed from a reference golden
(``scripts/of3_sample_diffusion_golden.py`` -> ``sample_diffusion_rollout_real``) so the
gate isolates the device conditioning+DiffusionModule precision from the random host
math -- the same isolation discipline as the other OF3 golden legs. The Fourier noise
embedding ``n = fourier_emb(0.25 * log(t / sigma_data))`` is computed on host
(``fourier_emb.w``/``b`` are in the checkpoint; the host computation is bit-exact vs the
reference, verified) and fed to the conditioning.

Topology (reference ``openfold3.core.model.structure.diffusion_module.SampleDiffusion``):

    xl = noise_schedule[0] * randn
    for tau, c_tau in noise_schedule[1:]:
        xl_aug = centre_random_augmentation(xl, atom_mask)          # replayed (rots, trans)
        t = noise_schedule[tau] * (gamma_0 + 1)                     # gamma_0 if c_tau > gamma_min
        noise = noise_scale * sqrt(t^2 - noise_schedule[tau]^2) * randn_like(xl)   # replayed
        xl_noisy = xl_aug + noise
        si, zij = DiffusionConditioning(si_input, si_trunk, zij_trunk, t)          # device, per step
        xl_denoised = DiffusionModule(xl_noisy, t, si, zij, ...)                   # device, per step
        delta = (xl_noisy - xl_denoised) / t
        xl = xl_noisy + step_scale * (c_tau - t) * delta

This is a reduced-step rollout gate (4 steps, 1 sample) -- it proves the EDM loop +
per-step conditioning compose on device. It is NOT the full ``fold()`` Kabsch merge
gate (the full production rollout is 200 steps x 5 samples = 1000 DiffusionModule
forwards; ``fold()`` additionally runs the trunk + confidence heads -- see
``tt_bio/openfold3_fold.py`` and ``docs/openfold3-port.md``).
"""
from __future__ import annotations

import math

import torch
import ttnn

from .envflags import env_flag
from . import tenstorrent as _T
from .tenstorrent import _dtype, dram_peak, pad_dim, stack_samples, trace_region_size
from .openfold3_diffusion import OF3DiffusionConditioning
from .openfold3_diffusion_module import OF3DiffusionModule
from .openfold3_weights import _sub
from .edm_device import edm_step_scalars, matmul_f32 as _matmul_f32  # noqa: F401 (tests import them here)
from .runtime import serial_host
from .sample_chunks import denoise_in_chunks, resolve_sample_chunk_width

# Replay the rollout's per-step device work from a ttnn trace when the device reserved a region
# (`_traceable`). OF3_DIFFUSION_TRACE=0 runs every step eagerly.
TRACE = env_flag("OF3_DIFFUSION_TRACE", True)


def _free_cached(obj):
    """Free a cache entry: tensors, and the tuples/lists of tensors the hoists store.

    A TAPED tensor is a leaf here, not a container. `tt_bio.autograd.Tensor` answers
    `__getitem__` with a slice of ITSELF, so `for v in obj` on one never ends: it recursed 982
    frames and raised `RecursionError` the first time the shipped sampler ran under the tape
    shim, which is what `tt_bio.train` does on every step. The type is matched by module name
    because nothing under `tt_bio/` imports `autograd`, and that is exactly what keeps an
    inference fold from reaching the tape at all.
    """
    if isinstance(obj, ttnn.Tensor) or type(obj).__module__ == "tt_bio.autograd":
        ttnn.deallocate(obj)
    else:
        for v in obj:
            _free_cached(v)


def fourier_noise_emb(t: float, sigma_data: float, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Host replication of OF3 ``FourierEmbedding``: ``n = 0.25*log(t/sigma_data)`` ->
    ``cos(2*pi*(n*w + b))`` -> [c_fourier_emb=256]. Bit-exact vs the reference
    (``fourier_emb.w``/``b`` come from the checkpoint)."""
    n = 0.25 * math.log(t / sigma_data)
    return torch.cos(2.0 * math.pi * (n * w + b)).float()           # [256]


def edm_device_step_reference(x, m, rot, trans, noise, scalars, denoise):
    """Pure-torch mirror of one ``edm_device`` step, op for op in the device order.

    ``x`` [NP, 3] (pad rows zero), ``m`` [NP] 0/1 mask, ``rot`` [3, 3], ``trans`` [3],
    ``noise`` [NP, 3], ``scalars`` from `edm_step_scalars`, ``denoise(rl) -> rl_update``
    [NP, 3]. Returns the next ``x``. The host path (`OF3SampleDiffusion._augment` + the EDM
    step) is the same function up to the order of float operations: it divides where this
    multiplies by a reciprocal and takes the mean as sum / count.
    """
    inv_s, c_skip, c_out, inv_t, h = scalars
    mc = m[:, None]
    mrow = (m / m.sum().clamp_min(1.0))[None, :]
    mean = mrow @ x                                   # [1, 3]
    xn = ((x - mean) @ rot.t() + trans) * mc + noise
    xnm = xn * mc
    ru = denoise(xnm * inv_s)
    xd = (xnm * c_skip + ru * c_out) * mc
    return xn + ((xn - xd) * inv_t) * h


class OF3SampleDiffusion:
    """Device EDM sampler loop around ``OF3DiffusionConditioning`` + ``OF3DiffusionModule``.

    Constructed once with the ``diffusion_module`` sub-dict + compute config + the host
    Fourier embedding buffers. ``__call__`` runs the full rollout, replaying the per-step
    ``(rots, trans, noise, t, c_tau)`` from the golden (host) and the fixed trunk /
    ref-atom / mask aux on device. Returns the final ``xl`` [1, n_atom, 3] on device.

    The fixed device inputs (si_trunk, si_input, zij_trunk, relpos, token_mask, cl0,
    plm0, atom masks, gather aux, atom_to_token_mean) are passed once; only the
    per-step ``(xl, t)`` evolve. The conditioned ``(si, zij)`` are recomputed each step
    (the Fourier noise embedding depends on ``t``).
    """

    def __init__(self, state_dict, compute_kernel_config, fourier_w: torch.Tensor,
                 fourier_b: torch.Tensor, sigma_data: float):
        # state_dict is already the diffusion_module sub-dict.
        self._act_dtype = _dtype(ttnn.bfloat16)
        self.dc = OF3DiffusionConditioning(_sub(state_dict, "diffusion_conditioning"),
                                           compute_kernel_config)
        self.dm = OF3DiffusionModule(state_dict, compute_kernel_config)
        self.fourier_w = fourier_w
        self.fourier_b = fourier_b
        self.sigma_data = sigma_data
        self.ckc = compute_kernel_config
        self.device = self.dc.device

    def to_act_dtype(self, x):
        """The fp32-diffusion boundary, as a method so both callers cross it the same way.

        `OF3_DIFFUSION_FP32_DEVICE` (default on) builds this module's weights in fp32 while
        the trunk stays bf16, so every trunk-side tensor is upcast once before any diffusion
        op sees it. The rollout does it inline; a TRAINING forward that drives `dc`/`dm`
        directly has to do exactly the same thing, and a second copy of the rule is how the
        two drift into handing fp32 weights bf16 activations. Same op, same order, so the
        shipped rollout is unchanged.
        """
        return ttnn.typecast(x, self._act_dtype) if x.dtype == ttnn.bfloat16 else x

    def _to_dev(self, x, dtype=None, layout=ttnn.TILE_LAYOUT):
        if dtype is None:
            dtype = self._act_dtype
        return ttnn.from_torch(x, layout=layout, device=self.device, dtype=dtype)

    def _member_invariants(self, si_trunk_dev, si_input_dev, zij_trunk_dev, relpos_dev,
                           pair_mask_dev, cl0_dev, plm0_dev, atom_mask_col_dev,
                           atom_mask_col_na_dev, enc_mask_bias, enc_pair_mask,
                           atom_to_token_mean_tt, npe_zij_mask, n_token, n_tok_pad):
        """One member's rollout invariants: the fp32-diffusion casts and the conditioned pair.

        Only the single conditioning branch and the atom-level legs see the noise level. The
        pair branch, its fp32 cast, and every value downstream that is a pure function of
        (zij, cl0, plm0, si_trunk) are the same on all 200 steps, so they are built once --
        once per MEMBER, since across targets none of them is shared.

        A single fold has one member and a batched fold has B, and both have to cross the
        fp32-diffusion boundary the same way; carving this out keeps one definition of the cast
        set and of the pair branch instead of a second copy on the batched path. The two token
        masks are not here: the token DiT runs once over the member stack, so they are shared
        and the caller casts them.

        Returns the cast tensors the step loop still reads plus ``zij_pad``, the conditioned
        pair at the token bucket. Every returned tensor belongs to the caller.
        """
        pair_inputs = (zij_trunk_dev, relpos_dev)
        if self._act_dtype != ttnn.bfloat16:
            _c = self.to_act_dtype
            si_trunk_dev, si_input_dev = _c(si_trunk_dev), _c(si_input_dev)
            zij_trunk_dev, relpos_dev = _c(zij_trunk_dev), _c(relpos_dev)
            cl0_dev, plm0_dev = _c(cl0_dev), _c(plm0_dev)
            atom_mask_col_dev = _c(atom_mask_col_dev)
            atom_mask_col_na_dev = _c(atom_mask_col_na_dev)
            enc_mask_bias, enc_pair_mask = _c(enc_mask_bias), _c(enc_pair_mask)
            atom_to_token_mean_tt = _c(atom_to_token_mean_tt)
            npe_zij_mask = _c(npe_zij_mask)
        zij_dev = self.dc.pair(zij_trunk_dev, relpos_dev, pair_mask_dev)
        # The pair branch is their only reader, so its fp32 casts go now rather than riding the
        # whole rollout beside the conditioned pair: 2.7 GB at 1536 tokens, where this chip
        # refused the next pair op. The caller's bf16 originals are the caller's.
        for t, orig in zip((zij_trunk_dev, relpos_dev), pair_inputs):
            if t is not orig:
                ttnn.deallocate(t)
        n_pair = int(zij_dev.shape[1])
        if n_pair != n_token:
            # The pair came in at the token bucket (already n_tok_pad wide): zero its pad, which
            # is what padding the n_token result would have left there.
            zij_dev = ttnn.multiply_(zij_dev, pair_mask_dev if self._act_dtype == ttnn.bfloat16
                                     else self.to_act_dtype(pair_mask_dev))
        zij_pad = pad_dim(zij_dev, self._act_dtype, n_pair, n_tok_pad, dims=2)
        if zij_pad is not zij_dev:
            ttnn.deallocate(zij_dev)
        dram_peak("of3 sampler: conditioning pair built")
        return {"si_trunk_dev": si_trunk_dev, "si_input_dev": si_input_dev,
                "cl0_dev": cl0_dev, "plm0_dev": plm0_dev,
                "atom_mask_col_dev": atom_mask_col_dev,
                "atom_mask_col_na_dev": atom_mask_col_na_dev,
                "enc_mask_bias": enc_mask_bias, "enc_pair_mask": enc_pair_mask,
                "atom_to_token_mean_tt": atom_to_token_mean_tt,
                "npe_zij_mask": npe_zij_mask, "zij_pad": zij_pad}

    @serial_host()  # the per-step host math (augmentation, EDM step) is atom-sized
    def __call__(self, xl_init_dev, si_trunk_dev, si_input_dev, zij_trunk_dev, relpos_dev,
                 token_mask_dev, pair_mask_dev, tok_mask_dev, cl0_dev, plm0_dev,
                 atom_mask_col_dev, atom_mask_col_na_dev, atom_to_token_idx_tt,
                 npe_flat_idx_tt, npe_zij_mask, enc_key_block_idxs_tt, enc_valid_mask,
                 enc_mask_bias, enc_pair_mask, atom_to_token_mean_tt,
                 token_mask_pad_tt, tok_mask_col_pad_tt,
                 n_atom, NP, nb, n_token, n_tok_pad,
                 noise_schedule, rots_list, trans_list, noise_list, t_list, c_tau_list,
                 step_scale, progress_fn=None, max_parallel_samples=None,
                 atom_mask_host=None, xl_init_host=None):
        """Run the rollout. Per-step host artefacts (rots/trans/noise/t/c_tau) are
        python lists of host tensors/floats from the golden. Returns final xl [1, n_atom, 3] device.

        ``xl_init_dev`` may instead be a list, one start per sample, with ``rots_list``,
        ``trans_list`` and ``noise_list`` lists of per-sample lists; the return is then a list
        in the same order. The samples step together: a step's conditioning depends on ``t``
        alone, so it is built once for all of them, and the samples go through the diffusion
        module ``max_parallel_samples`` at a time, one token-DiT call per chunk
        (``denoise_in_chunks``, which narrows the chunk if DRAM refuses it). Each sample keeps
        its own draws, so the arithmetic of a sample does not depend on the chunk width."""
        many = isinstance(xl_init_dev, (list, tuple))
        if not many:
            xl_init_dev, rots_list, trans_list, noise_list = (
                [xl_init_dev], [rots_list], [trans_list], [noise_list])
        S = len(xl_init_dev)
        inv = self._member_invariants(
            si_trunk_dev, si_input_dev, zij_trunk_dev, relpos_dev, pair_mask_dev,
            cl0_dev, plm0_dev, atom_mask_col_dev, atom_mask_col_na_dev,
            enc_mask_bias, enc_pair_mask, atom_to_token_mean_tt, npe_zij_mask,
            n_token, n_tok_pad)
        si_trunk_dev, si_input_dev = inv["si_trunk_dev"], inv["si_input_dev"]
        cl0_dev, plm0_dev = inv["cl0_dev"], inv["plm0_dev"]
        atom_mask_col_dev = inv["atom_mask_col_dev"]
        atom_mask_col_na_dev = inv["atom_mask_col_na_dev"]
        enc_mask_bias, enc_pair_mask = inv["enc_mask_bias"], inv["enc_pair_mask"]
        atom_to_token_mean_tt = inv["atom_to_token_mean_tt"]
        npe_zij_mask = inv["npe_zij_mask"]
        zij_pad = inv["zij_pad"]
        # The two token masks are shared across the members a batched rollout carries, so they
        # are cast here and not inside the per-member invariants.
        if self._act_dtype != ttnn.bfloat16:
            token_mask_pad_tt = self.to_act_dtype(token_mask_pad_tt)
            tok_mask_col_pad_tt = self.to_act_dtype(tok_mask_col_pad_tt)

        if atom_mask_host is None:
            atom_mask_host = ttnn.to_torch(atom_mask_col_na_dev).float().reshape(-1)[:n_atom]  # [n_atom]
        else:
            atom_mask_host = atom_mask_host.float().reshape(n_atom)
        if xl_init_host is None:
            xl_host = torch.stack([ttnn.to_torch(x).float().reshape(n_atom, 3)
                                   for x in xl_init_dev])                            # [S, n_atom, 3]
        else:
            xl_host = torch.stack([x.float().reshape(n_atom, 3) for x in xl_init_host])

        inv_cache: dict = {}
        width = resolve_sample_chunk_width(S, max_parallel_samples)

        dm_args = (si_trunk_dev, None, zij_pad, cl0_dev, plm0_dev, None, None,
                   atom_mask_col_dev, atom_mask_col_na_dev, atom_to_token_idx_tt,
                   npe_flat_idx_tt, npe_zij_mask, enc_key_block_idxs_tt, enc_valid_mask,
                   enc_mask_bias, enc_pair_mask, atom_to_token_mean_tt,
                   token_mask_pad_tt, tok_mask_col_pad_tt,
                   n_atom, NP, nb, n_token, n_tok_pad)
        if self._traceable(S, width):
            xl_host = self._rollout_traced(
                xl_host, atom_mask_host, rots_list, trans_list, noise_list, t_list, c_tau_list,
                step_scale, progress_fn, dm_args, inv_cache,
                (si_trunk_dev, si_input_dev, tok_mask_dev), n_atom, NP, n_token, n_tok_pad)
        else:
            for tau in range(len(t_list)):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=len(t_list))
                t = float(t_list[tau])
                xl_noisy = self._augment(xl_host, atom_mask_host, rots_list, trans_list,
                                         noise_list, tau)
                # per-step conditioning: host n_emb(t) -> device single branch -> si, one for every
                # sample (the pair branch and zij_pad are loop-invariant and were hoisted above).
                n_emb = fourier_noise_emb(t, self.sigma_data, self.fourier_w, self.fourier_b)
                si_dev = self.dc.single(si_trunk_dev, si_input_dev,
                                        self._to_dev(n_emb.reshape(1, 1, 256)), tok_mask_dev,
                                        cache=inv_cache)
                si_pad = pad_dim(si_dev, self._act_dtype, n_token, n_tok_pad)
                if si_pad is not si_dev:
                    ttnn.deallocate(si_dev)

                def denoise(chunk, _w, t=t, si_pad=si_pad):
                    # rl_noisy = xl_noisy * atom_mask / sqrt(t^2 + sigma_data^2) (host -> device);
                    # the device returns rl_update and the EDM scaling stays on the host in fp32.
                    rls = [self._to_dev(self._pad_atoms_host(
                               x * atom_mask_host[:, None] / math.sqrt(t * t + self.sigma_data ** 2),
                               n_atom, NP)) for x in chunk]
                    outs = self.dm(*dm_args, None, self.sigma_data, cache=inv_cache, edm=False,
                                   samples=[(si_pad, rl, None, None) for rl in rls])
                    ru = torch.stack([ttnn.to_torch(o).float().reshape(-1, 3)[:n_atom] for o in outs])
                    for y in (*outs, *rls):
                        ttnn.deallocate(y)
                    return self._edm_host(chunk, ru, atom_mask_host, t, self.sigma_data)

                xl_denoised, width = denoise_in_chunks(xl_noisy, width, denoise, tag="of3 diffusion")
                ttnn.deallocate(si_pad)
                # EDM step (host).
                delta = (xl_noisy - xl_denoised) / t
                dt = float(c_tau_list[tau]) - t
                xl_host = xl_noisy + step_scale * dt * delta

        ttnn.deallocate(zij_pad)
        _free_cached(inv_cache.values())
        # Coordinates leave in fp32: the act dtype (bf16 under diffusion_bf16) would round every
        # atom to a grid that coarsens with its distance from the origin (0.5 A at 64-128 A).
        out = [self._to_dev(x.unsqueeze(0), ttnn.float32) for x in xl_host]
        return out if many else out[0]

    @serial_host()  # same atom-sized host math as __call__, one row a member
    def run_members(self, members, token_mask_pad_tt, tok_mask_col_pad_tt,
                    n_atom, NP, nb, n_token, n_tok_pad, t_list, c_tau_list, step_scale,
                    progress_fn=None):
        """Roll B DIFFERENT TARGETS out together. Returns one final ``xl`` [1, n_atom, 3] each.

        ``__call__``'s sample axis batches samples of one target, which share their
        conditioning. Members are different targets and share none of it, so every term that
        is a function of the target -- the invariants, the single branch, the atom legs, the
        host augmentation and the EDM update -- runs per member, and what the batch buys is the
        token DiT: one taller call a step instead of B. The members must already share their
        PADDED atom count ``NP`` and their token count (bucket first); ``denoise_members``
        refuses a token mask that differs across them rather than folding member 0's over
        everyone's coordinates. Their REAL atom counts may differ: ``n_atom`` takes a list,
        every per-atom host tensor is padded to ``NP`` with a zero mask, and each member is cut
        back to its own atoms at the end. Real targets of one token count do not share an atom
        count -- the eleven 512-token targets in spd-data bring eleven -- so requiring that too
        would mean a batch of real work never batches.

        Each entry of ``members`` is that target's ``_trunk_cond`` output plus its own rollout
        draws: ``rots``/``trans``/``noise`` (per-step lists), ``xl_init_host`` and
        ``atom_mask_host``. ``t_list``/``c_tau_list`` come from the shared noise schedule, so
        the members step in lockstep down one trajectory of noise levels, each with its own
        draws at each level -- member b sees exactly what folding it alone would have drawn.
        """
        B = len(members)
        na = list(n_atom) if isinstance(n_atom, (list, tuple)) else [int(n_atom)] * B
        if len(na) != B:
            raise ValueError(f"{len(na)} atom counts for {B} members")
        if max(na) > NP:
            raise ValueError(f"a member brings {max(na)} atoms over a padded {NP}")
        invs = [self._member_invariants(
            m["si_trunk_dev"], m["si_input_dev"], m["zij_trunk_dev"], m["relpos_dev"],
            m["pair_mask_dev"], m["cl0_dev"], m["plm0_dev"], m["atom_mask_col_dev"],
            m["atom_mask_col_na_dev"], m["enc_mask_bias"], m["enc_pair_mask"],
            m["atom_to_token_mean_tt"], m["npe_zij_mask"], n_token, n_tok_pad)
            for m in members]
        if self._act_dtype != ttnn.bfloat16:
            token_mask_pad_tt = self.to_act_dtype(token_mask_pad_tt)
            tok_mask_col_pad_tt = self.to_act_dtype(tok_mask_col_pad_tt)
        # Stacked ONCE for the whole rollout: the conditioned pair does not depend on the noise
        # level, and restacking it per step would pay the copy 200 times.
        zij_stack = stack_samples([inv["zij_pad"] for inv in invs]) if B > 1 else invs[0]["zij_pad"]
        # Everything host-side runs at NP, the shared padded atom count: a pad atom carries a
        # zero mask, so it drops out of the augmentation mean, the EDM update and the device
        # legs alike, and each member is cut back to its own atoms on the way out.
        masks = [self._pad_rows(m["atom_mask_host"].float().reshape(na[k]), NP)
                 for k, m in enumerate(members)]
        xl_host = torch.stack([self._pad_rows(m["xl_init_host"].float().reshape(na[k], 3), NP)
                               for k, m in enumerate(members)])
        # Padded once, not once a step. A member's draws at its own atoms are untouched, so it
        # still sees exactly the noise it would have drawn folding alone.
        noises = [[self._pad_rows(z, NP) for z in m["noise"]] for m in members]
        sd = self.sigma_data
        single_caches: list = [{} for _ in members]
        dm_cache: dict = {}
        for tau in range(len(t_list)):
            if progress_fn:
                progress_fn("diffusion", step=tau, total=len(t_list))
            t = float(t_list[tau])
            xl_noisy = self._augment(xl_host, masks, [m["rots"] for m in members],
                                     [m["trans"] for m in members], noises, tau)
            # The noise embedding is a function of t alone, so it is built once a step and every
            # member's single branch reads the same device tensor.
            n_emb_dev = self._to_dev(fourier_noise_emb(
                t, sd, self.fourier_w, self.fourier_b).reshape(1, 1, 256))
            bundle, si_pads, rls = [], [], []
            for k, (m, inv) in enumerate(zip(members, invs)):
                si_dev = self.dc.single(inv["si_trunk_dev"], inv["si_input_dev"], n_emb_dev,
                                        m["tok_mask_dev"], cache=single_caches[k])
                si_pad = pad_dim(si_dev, self._act_dtype, n_token, n_tok_pad)
                if si_pad is not si_dev:
                    ttnn.deallocate(si_dev)
                si_pads.append(si_pad)
                rl = self._to_dev(self._pad_atoms_host(
                    xl_noisy[k] * masks[k][:, None] / math.sqrt(t * t + sd ** 2), NP, NP))
                rls.append(rl)
                bundle.append({"si": si_pad, "rl_noisy": rl, "zij": inv["zij_pad"],
                               "si_trunk": inv["si_trunk_dev"],
                               "cl0": inv["cl0_dev"], "plm0": inv["plm0_dev"],
                               "atom_mask_col": inv["atom_mask_col_dev"],
                               "atom_mask_col_na": inv["atom_mask_col_na_dev"],
                               "atom_to_token_idx_tt": m["atom_to_token_idx_tt"],
                               "npe_flat_idx_tt": m["npe_flat_idx_tt"],
                               "npe_zij_mask": inv["npe_zij_mask"],
                               "enc_key_block_idxs_tt": m["enc_key_block_idxs_tt"],
                               "enc_valid_mask": m["enc_valid_mask"],
                               "enc_mask_bias": inv["enc_mask_bias"],
                               "enc_pair_mask": inv["enc_pair_mask"],
                               "atom_to_token_mean_tt": inv["atom_to_token_mean_tt"]})
            # Each member keeps its own atom count here: the atom legs run inside a per-member
            # loop, so only the padded NP has to be shared. The results come back at each
            # member's own length and are padded back to NP for the stacked host arithmetic.
            outs = self.dm.denoise_members(bundle, zij_stack, token_mask_pad_tt,
                                           tok_mask_col_pad_tt, na, NP, nb, n_token,
                                           n_tok_pad, sd, dm_cache, edm=False)
            ru = torch.stack([self._pad_rows(
                ttnn.to_torch(o).float().reshape(-1, 3)[:na[k]], NP) for k, o in enumerate(outs)])
            for y in (*outs, *rls, *si_pads):
                ttnn.deallocate(y)
            ttnn.deallocate(n_emb_dev)
            xl_denoised = torch.stack([
                self._edm_host(xl_noisy[k], ru[k], masks[k], t, sd) for k in range(B)])
            delta = (xl_noisy - xl_denoised) / t
            xl_host = xl_noisy + step_scale * (float(c_tau_list[tau]) - t) * delta
        if zij_stack is not invs[0]["zij_pad"]:
            ttnn.deallocate(zij_stack)
        for inv in invs:
            ttnn.deallocate(inv["zij_pad"])
        # dm_cache's own values are the two SLOTS, not tensors: free what is inside them.
        for c in single_caches:
            _free_cached(c.values())
        _free_cached(dm_cache.get("dit", {}).values())
        for slot in dm_cache.get("members", []):
            _free_cached(slot.values())
        return [self._to_dev(xl_host[k][:na[k]].contiguous().unsqueeze(0), ttnn.float32)
                for k in range(B)]

    @staticmethod
    def _edm_host(xl_noisy, rl_update, atom_mask_host, t, sigma_data):
        """EDM output scaling on the host in fp32, ``(c_skip * x + c_out * rl_update)``, masked.
        It combines absolute coordinates, so it never runs in the act dtype: bf16 there rounds
        every atom to a grid that coarsens with its distance from the origin."""
        mask = atom_mask_host[:, None]
        sd2 = sigma_data ** 2
        c_skip = sd2 / (sd2 + t * t)
        c_out = sigma_data * t / math.sqrt(sd2 + t * t)
        return ((xl_noisy * mask) * c_skip + rl_update * c_out) * mask

    @staticmethod
    def _augment(xl_host, atom_mask_host, rots_list, trans_list, noise_list, tau):
        """centre_random_augmentation + the step's noise, on the host, each sample its own draws.

        ``atom_mask_host`` may be a list, one mask per row: samples of one target share a mask,
        members of a batched rollout are different targets and do not."""
        xl_noisy = torch.empty_like(xl_host)
        per_row = isinstance(atom_mask_host, (list, tuple))
        for k in range(xl_host.shape[0]):
            x = xl_host[k]
            mask = atom_mask_host[k] if per_row else atom_mask_host
            rots = rots_list[k][tau].to(x.dtype)             # [3, 3]
            trans = trans_list[k][tau].to(x.dtype)           # [3]
            mean_xl = (x * mask[:, None]).sum(0) / mask.sum().clamp_min(1.0)
            xl_aug = (x - mean_xl) @ rots.t() + trans
            xl_aug = xl_aug * mask[:, None]
            xl_noisy[k] = xl_aug + noise_list[k][tau].to(x.dtype)
        return xl_noisy

    def _traceable(self, S, width):
        """Replay one captured step instead of dispatching ~1,500 ops 200 times. Needs the trace
        region reserved at device open and every sample in one call (a chunked step has a short
        tail). Both the fp32 and the bf16 (`diffusion_bf16`) module pad atoms on device."""
        return TRACE and trace_region_size() > 0 and width >= S

    def _rollout_traced(self, xl_host, atom_mask_host, rots_list, trans_list, noise_list,
                        t_list, c_tau_list, step_scale, progress_fn, dm_args, inv_cache,
                        single_args, n_atom, NP, n_token, n_tok_pad):
        """The rollout with the device half of every step replayed from one ttnn trace.

        A step's device work is conditioning ``single`` -> diffusion module up to the decoder's
        ``rl_update``; its only per-step inputs are the noise embedding and each sample's
        scaled noisy coordinates, staged into persistent buffers before each replay. ``t``
        enters only the EDM scaling, which runs here on the host in fp32 next to the update
        it feeds. Step 0 runs eagerly (it compiles every program and fills the rollout cache),
        the step is captured right behind step 0's dispatch (so the capture's host time overlaps
        step 0 on the device) and every step from 1 on replays it (a capture that fails, e.g. on a
        trace region too small for the step, leaves every step eager). Between replays nothing but
        the staging copies and the output reads touch the device, and the trace is released
        before the cache it reads is freed.
        """
        if _T.lever("edm_device"):
            return self._rollout_edm_device(
                xl_host, atom_mask_host, rots_list, trans_list, noise_list, t_list, c_tau_list,
                step_scale, progress_fn, dm_args, inv_cache, single_args, n_atom, NP, n_token,
                n_tok_pad)
        S = xl_host.shape[0]
        mask = atom_mask_host[:, None]
        si_trunk_dev, si_input_dev, tok_mask_dev = single_args
        dev = self.device
        host = lambda x: ttnn.from_torch(x.float(), layout=ttnn.TILE_LAYOUT,
                                         dtype=self._act_dtype)
        n_buf = self._to_dev(torch.zeros(1, 1, 256))
        rl_bufs = [self._to_dev(torch.zeros(1, NP, 3)) for _ in range(S)]

        def step():
            si = self.dc.single(si_trunk_dev, si_input_dev, n_buf, tok_mask_dev, cache=inv_cache)
            si_pad = pad_dim(si, self._act_dtype, n_token, n_tok_pad)
            if si_pad is not si:
                ttnn.deallocate(si)
            outs = self.dm(*dm_args, None, self.sigma_data, cache=inv_cache, edm=False,
                           samples=[(si_pad, rl, None, None) for rl in rl_bufs])
            ttnn.deallocate(si_pad)
            return outs

        tid = outs = None
        traced = True
        try:
            for tau in range(len(t_list)):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=len(t_list))
                t = float(t_list[tau])
                xl_noisy = self._augment(xl_host, atom_mask_host, rots_list, trans_list,
                                         noise_list, tau)
                n_emb = fourier_noise_emb(t, self.sigma_data, self.fourier_w, self.fourier_b)
                ttnn.copy_host_to_device_tensor(host(n_emb.reshape(1, 1, 256)), n_buf)
                for k in range(S):
                    rl = xl_noisy[k] * mask / math.sqrt(t * t + self.sigma_data ** 2)
                    ttnn.copy_host_to_device_tensor(host(self._pad_atoms_host(rl, n_atom, NP)),
                                                    rl_bufs[k])
                if tid is not None:
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                    res = outs
                else:                           # step 0, or the capture failed: the same program
                    res = step()
                if tid is None and traced and tau + 1 < len(t_list):
                    # Record the replayed step now, behind step 0's eager dispatch and before
                    # its read: capture is host work only (nothing executes), so it overlaps
                    # the device still running step 0 instead of idling it. It reads the
                    # staging buffers, which the next step refills after this step's read.
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    try:
                        outs = step()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                    except Exception as e:      # e.g. the step outgrew the trace region
                        print(f"  [of3 diffusion] trace capture failed, steps run eagerly: {e}")
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        ttnn.release_trace(dev, tid)
                        tid = outs = None
                        traced = False
                rl_update = torch.stack([ttnn.to_torch(o).float().reshape(-1, 3)[:n_atom]
                                         for o in res])
                if res is not outs:
                    for o in res:
                        ttnn.deallocate(o)
                xl_denoised = self._edm_host(xl_noisy, rl_update, atom_mask_host, t, self.sigma_data)
                delta = (xl_noisy - xl_denoised) / t
                xl_host = xl_noisy + step_scale * (float(c_tau_list[tau]) - t) * delta
        finally:
            if tid is not None:
                ttnn.release_trace(dev, tid)
            for o in (outs or ()):
                ttnn.deallocate(o)
            ttnn.deallocate(n_buf)
            for b in rl_bufs:
                ttnn.deallocate(b)
        return xl_host

    def _rollout_edm_device(self, xl_host, atom_mask_host, rots_list, trans_list, noise_list,
                            t_list, c_tau_list, step_scale, progress_fn, dm_args, inv_cache,
                            single_args, n_atom, NP, n_token, n_tok_pad):
        """`_rollout_traced` with the coordinates resident on the card (lever ``edm_device``).

        Every per-step host artefact -- each sample's rotation, translation and noise (drawn by
        the caller, in the caller's order, so the random stream is the one the host path reads),
        the fourier embedding of ``t`` and the step's scalars (`edm_step_scalars`) -- is built on
        the host once before the loop. A captured step then does `edm_device_step_reference` in
        fp32 on the card: masked mean, centre, rotate, translate, mask, add noise, scale to
        ``rl``, conditioning + diffusion module, EDM output scaling and the EDM step, writing the
        new coordinates back into a persistent buffer. Between replays the host only writes step
        ``tau``'s inputs into the staging buffers the trace reads; nothing is read back until the
        last step. A failed capture leaves every step eager, still on the card.
        """
        S = xl_host.shape[0]
        T = len(t_list)
        dev, f32, act = self.device, ttnn.float32, self._act_dtype
        si_trunk_dev, si_input_dev, tok_mask_dev = single_args
        sd = self.sigma_data
        up = lambda x, dt=f32: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                               device=dev, dtype=dt)
        ckc = ttnn.init_device_compute_kernel_config(
            dev.arch(), math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True,
            packer_l1_acc=False)
        m_np = self._pad_atoms_host(atom_mask_host[:, None], n_atom, NP)        # [1, NP, 1]
        m_dev = up(m_np)
        mrow_dev = up((m_np / atom_mask_host.sum().clamp_min(1.0)).transpose(1, 2))  # [1, 1, NP]
        xl_bufs = [up(self._pad_atoms_host(xl_host[k], n_atom, NP)) for k in range(S)]
        # Per-step inputs, built once on the host and written into the staging buffers the
        # captured step reads, one step at a time. Holding all 200 steps on the card cost ~42 MB
        # and 1,600 small buffers at 1,568 tokens, the headroom OpenBind-0's warm fold ran out of.
        # The noise travels dense, row-major [1, NP/32, 96] fp32: a TILE [1, NP, 3] pads its 3
        # columns to 32.
        host = lambda x, dt=f32: ttnn.from_torch(x.float().contiguous(), layout=ttnn.TILE_LAYOUT,
                                                 dtype=dt)
        sc = [edm_step_scalars(float(t_list[i]), float(c_tau_list[i]), sd, step_scale)
              for i in range(T)]
        pre_sc = [[host(torch.tensor(v, dtype=torch.float64).reshape(1, 1, 1)) for v in row]
                  for row in sc]
        pre_emb = [host(fourier_noise_emb(float(t_list[i]), sd, self.fourier_w,
                                          self.fourier_b).reshape(1, 1, 256), act)
                   for i in range(T)]
        pre_smp = [[(host(rots_list[k][i].float().t().reshape(1, 3, 3)),
                     host(trans_list[k][i].float().reshape(1, 1, 3)),
                     ttnn.from_torch(self._pad_atoms_host(noise_list[k][i].float(), n_atom, NP)
                                     .reshape(1, NP // 32, 96).contiguous(),
                                     layout=ttnn.ROW_MAJOR_LAYOUT, dtype=f32))
                    for i in range(T)] for k in range(S)]
        # Staging buffers the captured step reads (refilled before every replay).
        st_sc = [ttnn.to_device(x, dev) for x in pre_sc[0]]
        st_emb = ttnn.to_device(pre_emb[0], dev)
        st_smp = [tuple(ttnn.to_device(x, dev) for x in pre_smp[k][0]) for k in range(S)]

        def stage(i):
            for src, dst in zip(pre_sc[i], st_sc):
                ttnn.copy_host_to_device_tensor(src, dst)
            ttnn.copy_host_to_device_tensor(pre_emb[i], st_emb)
            for k in range(S):
                for src, dst in zip(pre_smp[k][i], st_smp[k]):
                    ttnn.copy_host_to_device_tensor(src, dst)

        def step():
            inv_s, c_skip, c_out, inv_t, h = st_sc
            xns, rls = [], []
            for k in range(S):
                rt, tr, nz_rm = st_smp[k]
                nz = ttnn.to_layout(ttnn.reshape(nz_rm, (1, NP, 3)), ttnn.TILE_LAYOUT)
                x = xl_bufs[k]
                mean = _matmul_f32(mrow_dev, x, ckc)                         # [1, 1, 3]
                xc = ttnn.subtract(x, mean)
                xr = _matmul_f32(xc, rt, ckc)                                # [1, NP, 3]
                xa = ttnn.add(xr, tr)
                xam = ttnn.multiply(xa, m_dev)
                xn = ttnn.add(xam, nz)
                xnm = ttnn.multiply(xn, m_dev)
                rl = ttnn.multiply(xnm, inv_s)
                rl_a = ttnn.typecast(rl, act) if act != f32 else rl
                for y in (mean, xc, xr, xa, xam, nz):
                    ttnn.deallocate(y)
                if rl_a is not rl:
                    ttnn.deallocate(rl)
                xns.append((xn, xnm))
                rls.append(rl_a)
            si = self.dc.single(si_trunk_dev, si_input_dev, st_emb, tok_mask_dev, cache=inv_cache)
            si_pad = pad_dim(si, act, n_token, n_tok_pad)
            if si_pad is not si:
                ttnn.deallocate(si)
            outs = self.dm(*dm_args, None, sd, cache=inv_cache, edm=False,
                           samples=[(si_pad, rl, None, None) for rl in rls])
            ttnn.deallocate(si_pad)
            for rl in rls:
                ttnn.deallocate(rl)
            for k, (o, (xn, xnm)) in enumerate(zip(outs, xns)):
                ru = ttnn.typecast(o, f32) if o.dtype != f32 else o
                if ru is not o:
                    ttnn.deallocate(o)
                if int(ru.shape[1]) < NP:
                    # Row-major pad: a TILE-layout ttnn.pad of a computed [1, n_atom, 3] at an
                    # unaligned n_atom diverged the rollout on p300c (probe edm_probe2.py).
                    rr = ttnn.to_layout(ru, ttnn.ROW_MAJOR_LAYOUT)
                    ttnn.deallocate(ru)
                    rp = ttnn.pad(rr, padding=[(0, 0), (0, NP - n_atom), (0, 0)], value=0.0)
                    ttnn.deallocate(rr)
                    ru = ttnn.to_layout(rp, ttnn.TILE_LAYOUT)
                    ttnn.deallocate(rp)
                a = ttnn.multiply(xnm, c_skip)
                b = ttnn.multiply(ru, c_out)
                xd0 = ttnn.add(a, b)
                xd = ttnn.multiply(xd0, m_dev)
                d0 = ttnn.subtract(xn, xd)
                d = ttnn.multiply(d0, inv_t)
                hd = ttnn.multiply(d, h)
                xnew = ttnn.add(xn, hd)
                ttnn.copy(xnew, xl_bufs[k])
                for y in (ru, a, b, xd0, xd, d0, d, hd, xnew, xn, xnm):
                    ttnn.deallocate(y)

        tid = None
        traced = True
        try:
            for tau in range(T):
                if progress_fn:
                    progress_fn("diffusion", step=tau, total=T)
                stage(tau)
                if tid is not None:
                    ttnn.execute_trace(dev, tid, cq_id=0, blocking=False)
                else:
                    step()
                if tid is None and traced and tau + 1 < T:
                    tid = ttnn.begin_trace_capture(dev, cq_id=0)
                    try:
                        step()
                        ttnn.end_trace_capture(dev, tid, cq_id=0)
                    except Exception as e:
                        print(f"  [of3 diffusion] edm_device trace capture failed, steps run "
                              f"eagerly: {e}")
                        try:
                            ttnn.end_trace_capture(dev, tid, cq_id=0)
                        except Exception:
                            pass
                        ttnn.release_trace(dev, tid)
                        tid = None
                        traced = False
            out = torch.stack([ttnn.to_torch(b).float().reshape(NP, 3)[:n_atom]
                               for b in xl_bufs])
        finally:
            if tid is not None:
                ttnn.release_trace(dev, tid)
            for y in [m_dev, mrow_dev, st_emb, *xl_bufs, *st_sc,
                      *(x for st in st_smp for x in st)]:
                ttnn.deallocate(y)
        return out

    @staticmethod
    def _pad_rows(x, NP):
        """Pad a per-atom host tensor up to the batch's padded atom count, zeros below."""
        n = x.shape[0]
        if n == NP:
            return x
        return torch.nn.functional.pad(x, (0, NP - n) if x.dim() == 1 else (0, 0, 0, NP - n))

    @staticmethod
    def _pad_atoms_host(x, n_atom, NP):
        if NP > n_atom:
            x = torch.nn.functional.pad(x, (0, 0, 0, NP - n_atom))
        return x.unsqueeze(0)

