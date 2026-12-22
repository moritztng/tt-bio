"""The engine: features in, one batch of designs out.

An engine takes a feature batch and returns four tensors; ``write_design`` needs exactly those
and reads nothing else off the model:

    coords_nm        (designs, tokens, 37, 3)   nanometres, atom37 slots
    residue_type     (designs, tokens)          vocabulary indices, -1 outside the emitted set
    atom_mask        (designs, tokens, 37)      which atom37 slots are real
    insertion_logits (designs, tokens, tokens)  unindexed-motif insertion mapping

:class:`DesignEngine` is the real one: the sampler (`sampler.py`) integrates the flow, calling the
flow network (`network.py`) once per step, which runs the trunk (`trunk.py`) on the card at that
step's recycle depth; the autoencoder's decoder (`autoencoder.py`) turns the final latents into
atoms and residue types. That is upstream's `VanillaStrategy.generate` plus
`Proteina._format_sample_local_latents`, in the order upstream runs them.

The recipe is the released one and is not negotiable: `thinking_medium` is 60 steps and 180 trunk
passes, and the sampler refuses a depth list that is not as long as the step count. Doing fewer
passes is a different model, not a faster one.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from collections.abc import Callable, Sequence
from typing import Any, Protocol, runtime_checkable

from tt_bio.runtime import card_share_threads, host_threads

logger = logging.getLogger(__name__)

#: The released bundle, as `tt_bio.weights` resolves it.
DEFAULT_WEIGHTS = "nvidia/RFD4-Proteina"

#: Torch threads a design's host work runs on at most: this card's share of the host. Between
#: trunk calls the card waits on token-sized host math (heads, bins, uploads), and torch's own
#: pool is sized to the machine, so it stalls the card whenever the other cards' processes are
#: busy too. At 512 tokens on a 16-core, four-card host at load 11-15 a design took 22.8-31.3 s
#: on torch's 8 threads and 21.0-21.6 s on 2 or 4, same designs.
HOST_THREADS = card_share_threads()


@dataclass(frozen=True)
class DesignOutput:
    """What an engine returns. Attribute names are upstream's, so write_cif takes it as is."""

    coords_nm: object
    residue_type: object
    atom_mask: object
    insertion_logits: object
    #: Saved trajectory snapshots, empty unless the run asked for them
    #: (`tt_bio.rfd4.trajectory.write_trajectory` puts them on disk).
    trajectory: list = field(default_factory=list)

    def digests(self) -> list[str]:
        """sha256 of each design's decoded output: coordinates, residue types, atom mask and insertion logits,
        as little-endian float32 / int64 / bool bytes. Two runs of one design on one seed at one width agree on
        it, so a measured batch can be rerun and checked, and skipped or cached work shows."""
        import hashlib

        import torch

        parts = [(self.coords_nm, torch.float32), (self.residue_type, torch.int64), (self.atom_mask, torch.bool),
                 (self.insertion_logits, torch.float32)]
        b = int(self.coords_nm.shape[0])
        out = []
        for k in range(b):
            h = hashlib.sha256()
            for t, dtype in parts:
                if isinstance(t, torch.Tensor) and t.dim() and t.shape[0] == b:
                    a = t[k].detach().to("cpu", dtype).contiguous().numpy()
                    h.update(str(a.shape).encode())
                    h.update(a.astype(a.dtype.newbyteorder("<"), copy=False).tobytes())
            out.append(h.hexdigest())
        return out

    def digest(self) -> str:
        """One sha256 over the batch's `digests`, in design order."""
        import hashlib
        return hashlib.sha256("".join(self.digests()).encode()).hexdigest()


#: The bytes T1, the trimul's fused in-projection, may write in one call (`tenstorrent._TRIMUL_INPROJ_FUSED_BYTES`),
#: and what one design costs it a pair row: a and b (256 hidden channels each) and g_out (c_z 384), bf16.
T1_BUDGET_BYTES = 1024 * 2 ** 20
T1_BYTES_PER_PAIR_ROW = (2 * 256 + 384) * 2


def auto_width(n_tokens: int) -> int:
    """The default sample width at `n_tokens`: the most designs whose T1 outputs fit T1's byte budget, at most 16,
    the widest graded (128 tokens). That is 16 to 192 tokens, 9 at 256, 5 at 320, 2 at 512, 1 from 545. The trunk
    takes the batch as one triangle call (`pair_batch`); a wider batch would fall off T1 onto the channel loop, the
    slow path at every size. Up to that bound wider is faster on Blackhole, in whole designs, paired: 256 tokens at
    8 against 4 1.042x, 320 at 5 against 2 1.071x, 352 at 4 against 2 1.072x (p300c, ~1240 MHz). The width does not
    change a design's numerics: with the a / b dtype held, 256 tokens at 8 and at 4 give the same digests. A width
    DRAM refuses narrows by itself."""
    n = -(-max(1, int(n_tokens)) // 32) * 32
    return min(16, max(1, T1_BUDGET_BYTES // (T1_BYTES_PER_PAIR_ROW * n * n)))


def job_batch(n_tokens: int) -> tuple[int, int]:
    """``(floor, cap)``: the fewest and the most designs one fleet job carries at `n_tokens`
    (`host_controller.designs_per_job`).

    A design's time follows the pair rows the card moves, and under one 256-token design's rows the card is
    launch-bound: on a Wormhole chip 4 designs at 128 tokens take 14.7 s against 10.8 s for one, the time of one
    256-token design (14.7 s). So the floor is the designs that fit those rows, 4 at 128, 2 to 181, 1 above: a
    job that small costs a chip a third longer and bills 2.9x fewer chip-seconds a design at 128. Above it a
    wider batch buys little (1.14x at 256 for 4, 1.07x at 352) and costs the run its other chips, so a job
    only batches the designs the fleet has no chip for.

    The cap is four `auto_width` batches, which run as lanes of one trajectory.
    """
    n = max(1, int(n_tokens))
    return max(1, 256 ** 2 // n ** 2), 4 * auto_width(n)


@runtime_checkable
class Engine(Protocol):
    """Generate designs from one featurized example."""

    def design(self, features: dict, *, num_designs: int, nsteps: int, seed: int,
               first: int = 0) -> DesignOutput:
        ...


def load_trunk(glue, state: dict, cfg: dict, training: bool = False, dtype=None, attn_fp32: bool = False,
               matmul_fidelity: str | None = None, bfp8_mode: str = "none"):
    """The device trunk over the `nn.` weights the heads left to it. Refuses a checkpoint where a
    weight is read by neither, so a renamed or extra tensor fails the load instead of designing.
    `training` builds it on the training lever set (`trunk.TRAIN_DROPS`). `dtype` is the trunk compute dtype
    (bf16 by default; the gradient control passes float32). `attn_fp32`: see `Trunk`."""
    import ttnn

    from tt_bio.rfd4 import network as _network
    from tt_bio.rfd4.trunk import Trunk, compute_kernel_config
    from tt_bio.tenstorrent import WeightScope, trunk_compute_kernel_config

    scope = WeightScope.recording({k: v.float() for k, v in _network._sub(state, "nn.").items()})
    # Through `trunk_compute_kernel_config` like boltz2, esmfold2, openfold3 and protenix, so the
    # shared `trunk_hifi3` / `trunk_hifi2` levers reach RFD4's trunk at all. They did not before: this
    # call passed the bare HiFi4 default, which is why the family read as "screened and dead" when it
    # had never been connected. Nothing changes without a lever -- the wrapper returns HiFi4 unless one
    # is set -- and `trunk_hifi3` is ungraded FOR RFD4 until grade620 + quality.py pass on it, so it
    # stays out of NORMAL_LEVERS and is reachable only through TT_BIO_LEVERS.
    trunk = Trunk(scope, trunk_compute_kernel_config(compute_kernel_config()), nlayers=cfg["nlayers"],
                  n_heads=cfg["nheads"],
                  every_n=cfg["update_pair_repr_every_n"], residual_dtype=ttnn.float32,
                  training=training, dtype=dtype, attn_fp32=attn_fp32,
                  matmul_fidelity=matmul_fidelity, bfp8_mode=bfp8_mode)
    glue.check_trunk_reads(scope.reads)
    return trunk


class DesignEngine:
    """RFD4 on Tenstorrent: the sampler driving the trunk and the autoencoder on one card.

    The weights are loaded once and stay on the device, so a second design on the same engine
    pays no load. `recipe` names a shipped recycle strategy (any of `sampler.RECYCLE_SCHEDULES`:
    the three `thinking_*` aliases, and `{low,medium,high}/{flat,front_loaded,midpeak}`); the
    step count comes from the recipe unless the caller overrides it. `tsr_k` is the sequence
    temperature, upstream's `local_latents.simulation_step_params.tsr_k`: lower is hotter.
    """

    def __init__(self, weights: str | Path = DEFAULT_WEIGHTS, *, recipe: str = "thinking_medium",
                 tsr_k: float | None = None, adapter: str | Path | None = None,
                 checkpoint: str | Path | None = None, conditioning: Any = None,
                 use_ema: bool = True,
                 max_parallel_samples: int | None | str = "auto"):
        from tt_bio.rfd4 import network as _network
        from tt_bio.rfd4 import sampler as _sampler
        from tt_bio.rfd4.autoencoder import RFD4AutoEncoder
        from tt_bio.rfd4.trunk import mode_levers
        from tt_bio.tenstorrent import get_device

        if "trunk_trace" in mode_levers():
            # The trunk replays its calls, which needs a trace region reserved at open, and the
            # device is opened by whoever asks first -- here the autoencoder below. Only the
            # process's first open takes effect, so the capture has to be named before it.
            get_device(trace="rfd4")
        path = _resolve_weights(weights)
        state, config = _network.load_checkpoint(path, adapter=adapter)
        if checkpoint is not None:
            state, cond_reg = _network.apply_training_checkpoint(
                state, config, checkpoint, conditioning=conditioning, use_ema=use_ema
            )
        else:
            cond_reg = _network.resolve_conditioning(conditioning, config)
        self.conditioning = cond_reg
        cfg = config["nn"]
        self.spec = _sampler.recycle_strategy(recipe)
        if tsr_k is not None:
            latents = self.spec.modalities[_sampler.LOCAL_LATENTS]
            self.spec = replace(self.spec, modalities=dict(self.spec.modalities,
                                                           **{_sampler.LOCAL_LATENTS: replace(latents, tsr_k=tsr_k)}))
        self.config = config
        self.glue = _network.FlowGlue(state, config)
        self.trunk = load_trunk(self.glue, state, cfg)
        # The bundle stores the AE under `autoencoder.`; it is byte-identical to the AE's own
        # checkpoint (699/699 tensors), which is what the AE was graded on.
        ae_fast_decoder = "ae_fast_decoder" in getattr(self.trunk, "_levers", ())
        self.autoencoder = RFD4AutoEncoder(
            _network._sub(state, "autoencoder."),
            parts=("decoder",),
            fast_decoder=ae_fast_decoder,
        )
        # "auto" batches as many designs a device step as `auto_width` allows. A batched design is not
        # bit-identical to the same design alone (the token transition's matmul config moves with M), and
        # the 31-seed grade puts the difference far under the seed floor (state/rfd4/bets/b128.md).
        self.max_parallel_samples = max_parallel_samples
        self._device = self.autoencoder.dev["decoder"].device
        from tt_bio.rfd4.pair import PairOnCard

        import sys
        _ops = sys.modules.get("tt_bio.ops")
        use_rfd4_pair_init = (
            "rfd4_pair_init" in getattr(self.trunk, "_levers", ())
            and not (_ops is not None and _ops.taping())
        )
        if self.glue.pair_split is not None:
            self.glue.pair_split.use_rfd4_pair_init = use_rfd4_pair_init
        self.pair = (None if self.glue.pair_split is None
                     else PairOnCard(self.glue.pair_split, self._device,
                                     use_rfd4_pair_init=use_rfd4_pair_init))
        self._weights = path
        self._encoder = None
        #: The heads on the card where they would sit between trunk calls (`FlowNetwork.device_heads`).
        #: Off until graded: float32 on the card is not the host's float32 bit for bit.
        self.heads_on_card = False
        self._device_heads = None

    def _card_heads(self):
        if self._device_heads is None:
            from tt_bio.rfd4.heads import DeviceHeads

            self._device_heads = DeviceHeads(self.glue, self._device)
        return self._device_heads

    @property
    def encoder(self):
        """The AE's encoder, brought up on first use.

        Only partial diffusion and inverse folding need it, and they are the minority of runs, so
        a generation from pure noise pays neither the host memory nor the device bring-up. The
        cost of asking later is one re-read of the bundle.
        """
        if self._encoder is None:
            from tt_bio.rfd4 import network as _network
            from tt_bio.rfd4.autoencoder import RFD4AutoEncoder

            # No adapter here: a LoRA adapts the trunk (`nn.`), and the encoder is the
            # `autoencoder.` half of the same bundle.
            state, _ = _network.load_checkpoint(self._weights)
            self._encoder = RFD4AutoEncoder(_network._sub(state, "autoencoder."), parts=("encoder",))
        return self._encoder

    def counted(self) -> dict:
        """What this engine has run so far, counted where it runs rather than derived from the recipe:
        trunk passes and trunk-block forwards summed over designs, and designs decoded. The difference of
        two readings around a `design` call is what that call did; `perf/rfd4/fair/run.py` fails a batch
        whose count is not the recipe's."""
        return {"trunk_passes": self.trunk.counted["passes"], "trunk_blocks": self.trunk.counted["blocks"],
                "blocks_per_pass": self.trunk.nlayers, "decoded": self.autoencoder.decoded}

    @classmethod
    def from_pretrained(cls, weights: str | Path = DEFAULT_WEIGHTS, **kwargs) -> "DesignEngine":
        """Load the released bundle onto a card. Upstream spells this
        ``rfd4.Proteina.from_pretrained``; the arguments and the default checkpoint are the same."""
        return cls(weights, **kwargs)

    @host_threads(HOST_THREADS)
    def design(self, features: dict, *, num_designs: int, nsteps: int, seed: int,
               first: int = 0,
               rng: str = "per_design", partial_t_backbone: float | None = None,
               partial_t_latent: float | None = None, couple_partial_t: bool = False,
               partial_trajectory_fraction_steps: float | None = None,
               inverse_folding: bool = False,
               inverse_folding_method: str = "resampled_forward_marginal",
               transforms: "Sequence[Callable]" = (), guidance=None,
               save_trajectory_every: int = 0,
               cond_values: dict | None = None,
               guidance_w: float = 1.0,
               cfg_weights: dict[str, float] | None = None,
               ablate_channels: Sequence[str] | None = None) -> DesignOutput:
        """`first` is the design index of row 0: designs `first .. first + num_designs - 1` of a
        larger run come out exactly as they would in it, which is how a run splits across cards.

        `rng="per_design"` gives every design its own stream (`sampler.DesignRng`).
        `rng="upstream"` seeds the global stream with `seed` and draws in upstream's order, which
        is how a design is compared one to one against upstream's run of the same seed.

        `transforms` are per-replicate sampling transforms (`tt_bio.rfd4.replicates`): each one
        runs once per design, so a batch can cover a surface instead of repeating one condition.
        `guidance` is a metric-gradient callable (`tt_bio.rfd4.guidance`).

        The partial-diffusion and inverse-folding arguments are upstream's, with upstream's
        meanings and upstream's mutual exclusions (`sampler.resolve_partial_start`). Any of them
        starts the trajectory from the input structure rather than from pure noise, which needs
        the clean state `x_1` and so the AE's encoder.
        """
        import gc

        import torch

        from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_flow_emit_masks
        from tt_bio.rfd4 import network as _network
        from tt_bio.rfd4 import sampler as _sampler
        from tt_bio.sample_chunks import resolve_sample_chunk_width
        from tt_bio.size_limits import is_alloc_refusal

        from tt_bio.rfd4.replicates import apply_transforms

        batch = preprocess(features)
        if transforms:
            batch = apply_transforms(batch, num_designs=num_designs, transforms=transforms,
                                     seed=seed)
        if cond_values:
            batch = _network.merge_cond_values(batch, cond_values, self.conditioning)
        n_tokens = batch["padding_mask"].shape[1]
        spec = self.spec
        cfg_spec = _sampler.CFGSpec.from_args(
            guidance_w=guidance_w, cfg_weights=cfg_weights, ablate_channels=ablate_channels
        )
        if cfg_spec.guidance_w != spec.guidance_w:
            spec = replace(spec, guidance_w=cfg_spec.guidance_w)
        if nsteps != spec.nsteps:
            # Fewer steps is a different (worse) recipe, not a faster one; say which ran.
            logger.info("rfd4: %d steps instead of the recipe's %d", nsteps, spec.nsteps)
            spec = replace(spec, nsteps=nsteps)
        cfg_channel_names = tuple(dict.fromkeys(
            (self.conditioning.names if self.conditioning is not None else ())
            + tuple(getattr(self.glue, "custom_channel_names", ()))
        ))
        if not cfg_spec.is_default:
            _sampler.check_guidance_w(spec, cfg_capable=bool(cfg_channel_names))
            if not cfg_channel_names:
                raise ValueError(
                    "CFG (guidance_w != 1.0, cfg_weights, or ablate_channels) requires a conditioned "
                    "checkpoint (--checkpoint with --cond-spec / conditioning)."
                )
            n_branches = len(cfg_spec.resolve_branches(cfg_channel_names)[0])
        else:
            n_branches = 1

        start = _sampler.resolve_partial_start(
            spec, partial_t_backbone=partial_t_backbone, partial_t_latent=partial_t_latent,
            couple_partial_t=couple_partial_t,
            partial_trajectory_fraction_steps=partial_trajectory_fraction_steps,
            inverse_folding=inverse_folding, inverse_folding_method=inverse_folding_method)
        x_1 = self.clean_sample(batch, num_designs=num_designs, seed=seed) if start.is_partial else None

        cap = auto_width(n_tokens) if self.max_parallel_samples == "auto" else self.max_parallel_samples
        design_cap = max(1, cap // n_branches) if cap is not None else None
        network = _network.FlowNetwork(self.glue, _CardTrunk(self.trunk, self._device, self.pair), batch,
                                       plan=_sampler.step_plan(spec, start),
                                       conditioning=self.conditioning,
                                       cfg=cfg_spec, max_branch_batch=cap,
                                       save_trajectory_every=save_trajectory_every,
                                       cond_b1=("cond_b1" in getattr(self.trunk, "_levers", ())))
        # Keep on-card heads enabled for interleaved lanes too: collect() otherwise downloads the
        # full [width, n, 768] fp32 token stream (25 MB/step at 128 b64) before launching the next
        # lane instead of the [width, n, 35] head outputs (~12x smaller), and lanes would differ
        # from single-chunk runs of the same width.
        network.device_heads = self._card_heads() if self.heads_on_card else None
        args = dict(n_designs=num_designs, n_tokens=n_tokens, seed=seed, rng_mode=rng, first=first,
                    emit_masks=compute_flow_emit_masks(batch), groups=_groups(batch),
                    coord_cond_mask=batch.get("coord_cond_mask"), start=start, x_1=x_1,
                    guidance=guidance, save_trajectory_every=save_trajectory_every)
        out = None
        width = resolve_sample_chunk_width(num_designs, design_cap)
        if rng == "per_design" and guidance is None and width < num_designs:
            # The chunks ChunkedNetwork would run one after another, run as interleaved lanes:
            # same designs, but the host prepares one chunk while the card runs another.
            # Guidance sees the whole batch, so it stays on the chunker.
            ran = dict(self.trunk.counted)
            try:
                out = _sampler.generate(spec, network, lane_width=width, **args)
                self.chunk_width = width
            except Exception as exc:  # noqa: BLE001 -- only a DRAM refusal falls through
                if not is_alloc_refusal(exc):
                    raise
                logger.info("rfd4: %d-wide lanes refused DRAM, narrowing in chunks instead", width)
            if out is None:  # the refused call's device tensors go before the chunker allocates
                self.trunk.counted = ran  # an abandoned trajectory produced nothing; the chunker reruns it whole
                gc.collect()
        if out is None:
            if rng == "upstream":
                torch.manual_seed(seed)
            chunked = _sampler.ChunkedNetwork(network, spec, max_parallel_samples=design_cap)
            out = _sampler.generate(spec, chunked, **args)
            #: The sample width the trajectory finished at: `max_parallel_samples`, or less where DRAM
            #: refused a chunk and the chunker halved it. A throughput number quotes this, not the cap.
            self.chunk_width = chunked.width
        logger.info("rfd4: %d designs, %d steps, %d trunk passes, %d at a time%s", num_designs,
                    start.nsteps or nsteps, out.trunk_passes, self.chunk_width,
                    f", from t={start.t}" if start.is_partial else "")

        network.release()
        if self.pair is not None:
            # the design's constant pair projection, unless the next design of this input reuses it
            self.pair.release(keep=self.glue.pair_split.kept)
        decoded = self.decode(batch, out, num_designs=num_designs)
        return DesignOutput(coords_nm=decoded["coors_nm"], residue_type=decoded["residue_type"],
                            atom_mask=decoded["atom_mask"],
                            insertion_logits=out.insertion_logits,
                            trajectory=out.trajectory)

    def clean_sample(self, batch: dict, *, num_designs: int, seed: int) -> dict:
        """`Proteina.add_clean_samples`: the input structure as the flow's clean state `x_1`.

        The backbone is the CA slot of the input coordinates. The latents are the AE encoder's
        draw, `mean + eps * exp(log_scale)` — upstream's encode is stochastic, so a parent
        structure does not have one latent, it has a distribution, and every design gets its own
        draw from it. The draw is seeded off the design seed, so a run reproduces.
        """
        import torch

        from tt_bio.rfd4 import network as _network
        from tt_bio.rfd4.sampler import BB_CA, LOCAL_LATENTS

        wide = _network._broadcast_batch(dict(batch), num_designs)
        encoded = self.encoder.encode(wide, noise=None)
        gen = torch.Generator().manual_seed(seed)
        eps = torch.randn(encoded["log_scale"].shape, generator=gen,
                          dtype=encoded["log_scale"].dtype)
        latents = (encoded["mean"] + eps * torch.exp(encoded["log_scale"])) * encoded["emit_mask"][..., None]
        return {BB_CA: wide["coords_nm"][:, :, 1, :], LOCAL_LATENTS: latents}

    def decode(self, batch: dict, out, *, num_designs: int) -> dict:
        """The autoencoder's decoder on the final latents, then upstream's assembly of the result.

        With the release's `condition_decoder_on_sequence_prediction`, the flow's sequence readout
        picks the residue type for every emitted token the user did not pin through `C_SEQ`, and
        the decoder is conditioned on that, so the structure and the sequence agree.
        """
        import torch

        from tt_bio._vendor.rfd4_prep._cif.model_masks import compute_ae_masks
        from tt_bio.rfd4 import network as _network
        from tt_bio.rfd4.ae_fold import C_SEQ

        tables = self.autoencoder.tab
        padding_mask = batch["padding_mask"]
        decode_batch = _network._broadcast_batch(dict(batch), num_designs)
        decode_batch["z_latent"] = out.x["local_latents"]
        decode_batch["ca_coors_nm"] = out.x["bb_ca"]

        if out.sequence_logits is not None:
            logits = out.sequence_logits
            if "token_type" in decode_batch:
                allowed = tables["allowed"][decode_batch["token_type"].long()]
                logits = logits.masked_fill(~allowed, torch.finfo(logits.dtype).min)
            predicted = logits.argmax(dim=-1)
            _, emit = compute_ae_masks(decode_batch)
            pinned = decode_batch[C_SEQ] != tables["mask_token"]
            decode_batch[C_SEQ] = torch.where(emit & ~pinned, predicted, decode_batch[C_SEQ])

        coord_groups = decode_batch.get("condition_CoordinateGroup_1_atom")
        decoded = self.autoencoder.decode(
            decode_batch, required_atom_mask=None if coord_groups is None else coord_groups >= 0)

        emit = decoded["emit_mask"]
        coords_nm = decoded["coors_nm"].clone()
        atom_mask = decoded["atom_mask"].clone()
        residue_type = decoded["residue_type"].long()
        # Tokens with no latents (unfixed ligands and the like) keep the sampled CA in slot 1 and
        # are marked unencoded, which is how upstream reports a token the decoder did not emit.
        no_latent = (~emit) & _as_bool(padding_mask, num_designs)
        atom_mask[..., 1] |= no_latent
        coords_nm[..., 1, :] = torch.where(no_latent[..., None], out.x["bb_ca"], coords_nm[..., 1, :])
        residue_type = torch.where(emit, residue_type, torch.full_like(residue_type, -1))
        return {"coors_nm": coords_nm, "residue_type": residue_type, "atom_mask": atom_mask}


class _CardTrunk:
    """The trunk on one card, as `FlowNetwork` calls it: `launch` enqueues, `collect` reads s.
    With a `PairOnCard` it also builds z_init on the card."""

    def __init__(self, trunk, device, pair=None):
        self.trunk, self.device, self.pair = trunk, device, pair
        self.builds_pair = pair is not None

    def __call__(self, s_init, z_init, conds, mask):
        return self.collect(self.launch(s_init, z_init, conds, mask))

    def launch(self, s_init, z_init, conds, mask):
        return self.trunk.launch(s_init, z_init, conds, mask, self.device, pair=False,
                                 z_builder=self.pair)

    def collect(self, pending, readout=None):
        return self.trunk.collect(pending, readout)


def preprocess(features: dict) -> dict:
    """`Proteina.preprocess_batch_for_generation`: the two derived keys the network reads."""
    batch = dict(features)
    batch["coords_nm"] = features["coords"] / 10.0
    batch["coord_mask"] = features["atom37_mask"]
    return batch


def _groups(batch: dict) -> dict:
    """The token-level group tensors stochastic centering is scoped by (`extract_groups`)."""
    crdgrp = batch.get("condition_CoordinateGroup_1_atom")
    out = {name: (batch[name].long() if name in batch else None)
           for name in ("chain_iid", "pn_unit_iid", "molecule_iid")}
    out["coord_group"] = crdgrp.long().max(dim=-1).values if crdgrp is not None else None
    return out


def _as_bool(mask, num_designs: int):
    import torch

    mask = mask.to(torch.bool)
    return mask.expand(num_designs, *mask.shape[1:]) if mask.shape[0] == 1 else mask


def _resolve_weights(weights: str | Path) -> Path:
    """The released bundle's directory, downloading it on first use.

    The default goes through the weights registry (pinned revision, `TT_BIO_RFD4` override,
    `tt-bio weights` sees it). Another hub id is snapshotted whole, at its HF_REVISIONS pin if any."""
    from tt_bio import weights as _w

    path = Path(str(weights)).expanduser()
    if path.exists():
        return path
    if str(weights) == DEFAULT_WEIGHTS:
        return _w.fetch("rfd4")
    return _w.fetch_hf_repo(str(weights))


def get_engine(name: str = "auto", **kwargs) -> Engine:
    """The engine to design with."""
    if name not in ("auto", "device"):
        raise ValueError(f"unknown RFD4 engine {name!r}")
    return DesignEngine(**kwargs)
