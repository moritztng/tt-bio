# RFD4-Proteina (RFD4)

[RFD4-Proteina](https://huggingface.co/nvidia/RFD4-Proteina) (NVIDIA) designs all-atom proteins
through a latent flow: a trunk integrates a flow in an autoencoder's latent space, and the decoder
turns the final latents into coordinates and a sequence in one step. `tt-bio` runs the model as an
independent ttnn reimplementation and uses RFD4's own host code for input preparation and output
writing, vendored under `tt_bio/_vendor/rfd4_prep/`, so a spec means here exactly what it means
upstream.

## Install

```bash
pip install 'tt-bio[tenstorrent]'
```

One wheel, no container: RFD4's host package is vendored, so the only extra is the Tenstorrent
runtime. Upstream's `cuda12`/`cuda13` extras and its Dockerfile package NVIDIA hardware and have no
counterpart here. The weights download on first use.

## Basic usage

```bash
tt-bio design binder.yaml --model rfd4 --num_designs 4 --out_dir ./designs
```

`binder.yaml` is an RFD4 condition spec: one key per design, naming the input structure, a contig
and the conditions that pin parts of it.

```yaml
binder-1:
  input: target.cif                      # the target structure
  contig: "60-60, /0, A17-131"           # a 60-residue designed chain, then the target
  conditions:
    C_CRDGRP:                            # hold the target's backbone where it is
      1:
        - select: "sel('A/*/*/[N,CA,C,O]')"
    C_SEQ:                               # keep the target's sequence
      true:
        - select: "sel('A')"
    C_HOT:                               # atoms the designed chain must contact
      true:
        - select: "sel('A/*/56/[CG,OH]')"
```

A condition block is the condition's name, then the value to set, then the selections it applies
to.

`C_CRDGRP` gives the model the target's internal geometry and lets it place the complex where it
likes, which is RFD4's recommended binder recipe. It also means the design carries no absolute
coordinates, so the two binder-pose RMSDs under `ppi_refolding` have nothing to align on and the
`ppi` criterion comes back indeterminate (`all_metrics_present = 0`). Pin the target with
`C_CRD: {true: [{select: "sel('A/*/*/[N,CA,C,O]')"}]}` instead if you intend to grade the designs
that way; that is what upstream's own PPI benchmark inputs do. See
[rfd4-evaluate](rfd4-evaluate.md).

The contig reads left to right: `A10-20` takes residues 10-20 of chain A from the input verbatim,
a bare number is a designed region of that length, a range (`50-120`) randomizes the designed
length per design, and `/0` is a chain break. `global_args:` sets defaults every design inherits;
a design's own keys win.

Each design is first built into an annotated CIF under `<out_dir>/inputs/`. That file is the
model's actual input, and it is kept rather than hidden in a temp directory because a design that
comes out wrong is almost always a selection that matched the wrong atoms, which is visible there
and nowhere else. Designs land beside it as `<design-id>_generated.cif`, in the input structure's
own frame, so they open alongside your target. A design is never overwritten: a run on one card whose output directory
already holds one of its designs stops before it starts and names the file.

An annotated CIF you already have (one from an earlier run, or one written by upstream) is an input
on its own:

```bash
tt-bio design prepared.cif --model rfd4 --annotated_cif
```

Building each input runs checks on the structure before it is saved, and they are what catches a
selection that matched nothing. On a large spec they are also the slow part of preparation;
`--no_validate` skips them once a spec is known to be right.

## From Python

The same call, same defaults:

```python
from tt_bio import rfd4

paths = rfd4.design("binder.yaml", "designs/", num_designs=4, seed=0)
```

Sweeping seeds or specs pays the weight load once if you keep the engine:

```python
engine = rfd4.DesignEngine.from_pretrained()
for seed in range(8):
    rfd4.design("binder.yaml", f"designs/seed{seed}", seed=seed, engine=engine)
```

`rfd4.load_spec`, `rfd4.prepare_examples`, `rfd4.featurize` and `rfd4.write_design` are the same
steps separately, for when you want the features or the atom array in hand.

## The thinking budget

RFD4 buys accuracy with trunk passes rather than with integration steps. A recipe is a recycle
schedule: how often the trunk runs at each step and where those passes are spent. The released
recipe, `thinking_medium`, is 60 steps and **180** trunk passes, and it is what a run uses unless
you say otherwise.

| `--recipe` | trunk passes |
|---|---:|
| `thinking_low`, `low/flat`, `low/front_loaded`, `low/midpeak` | 120 |
| `medium/midpeak` | 150 |
| `thinking_medium` (= `medium/front_loaded`), `medium/flat`, `high/midpeak` | 180 |
| `thinking_high` (= `high/front_loaded`), `high/flat` | 300 |

All of them run 60 steps; they differ in how many passes each step gets and where the expensive
steps are. `front_loaded` spends them early, `midpeak` in the middle, `flat` evenly.

Upstream picks per design family: binders at `medium/front_loaded`, antibody and nanobody CDRs at
`high/front_loaded`, enzymes and motif scaffolds at `medium/midpeak`.

`--nsteps` changes the number of integration steps instead. Lowering it is a different, worse model
rather than a faster one, so tt-bio says which count ran and takes the pass schedule from the
recipe, refusing a schedule that does not match the step count.

## What a spec can condition on

| condition | what it pins |
|---|---|
| `C_CRDGRP` | the exact coordinates of a numbered group of atoms: a target, a ligand, a motif |
| `C_CRD` | coordinates, per atom, without grouping |
| `C_SEQ` | the residue type at the selected positions; everything else is designed |
| `C_HOT` | atoms the designed chain must contact |
| `C_RAS` | solvent accessibility per residue: `BURIED`, `INTERMEDIATE`, `EXPOSED` |
| `C_SEC` | secondary structure: `HELIX`, `SHEET`, `LOOP` |
| `C_HB`, `C_SALT`, `C_PISTACK`, `C_PICATION`, `C_HPHOB`, `C_MCOORD` | an interaction the position should make: hydrogen bond, salt bridge, pi-stack, pi-cation, hydrophobic contact, metal coordination |
| `C_IDX`, `C_IDXGRP` | whether a motif's residue numbering is given to the model or left for it to place |
| `C_CATH`, `C_CENTROID` | a CATH fold label, or where a chain's centre of mass should sit |

Conditions are one-body: they annotate atoms. A pairwise condition (`C_BP`, a distance) is refused
by the spec, and nucleic-acid secondary structure reaches the model through an annotated CIF
instead (`--annotated_cif`).

Selections use RFD4's `sel()` mini-language over chain, residue and atom (`sel('A/*/[54,56]')`).
A selection that matches nothing is refused when the input is built, not after the design runs.
Ligands, DNA, RNA and glycans reach the model with their elements, formal charges and bond orders;
a sugar tree arrives with its glycosidic bonds intact.

## Design families and what they cost

Measured on one Blackhole p300 chip at 1325-1350 MHz AICLK (sampled during the design), at the full
recipe: every step, every recycle. Each run made two designs with the kernels already compiled;
s/design is the run's wall time over two, so model load is included.

| family | tokens | recipe | s/design |
|---|---:|---|---:|
| motif scaffolding | 82 | `medium/midpeak` | 9.2 |
| unconditional monomer | 100 | `thinking_medium` | 11.7 |
| structure prediction | 138 | `thinking_medium` | 14.0 |
| enzyme (catalytic site + ligands) | 223 | `medium/midpeak` | 16.3 |
| binder against a protein target | 225 | `medium/front_loaded` | 21.7 |
| nanobody CDRs | 224 | `high/front_loaded` | 21.8 |
| antibody CDRs (Fab) | 329 | `high/front_loaded` | 63.7 |

Cost grows with the token count and with the recipe. A run of several designs at a small token
count batches them on the card and is cheaper per design: see [Many designs at once](#many-designs-at-once).

Partial diffusion and inverse folding, which start from an input structure instead of noise, are
not on the CLI yet.

A design is reproducible from its seed, featurization included. Note that featurization is part of
that: a contig with a variable-length segment samples its length per seed, so the same spec at two
seeds is two different designs with two different token counts.

## Precision

The trunk's pair transition and the triangle multiplication's input projection run with block-fp8
weights and a bf16 matmul kernel by default, and the pair transition and the triangle multiplication's
output each run as one program with their residual add into the pair representation. Together that
takes the trunk of a 512-token design from 64.3 to 44.1 s on a Blackhole chip. Forming each block's pair
biases and writing the pair update as one program each is a further 1.10x at 512 tokens, graded on 31
designs with radius of gyration, bond outliers and clashes unchanged. Running the triangle multiplication's
input kernel as one launch, with block-fp8 weights at HiFi2, takes the 512-token trunk from 40.6 to 37.2 s
(1.09x, 1.08-1.13x from 160 to 640 tokens). It is not bit-exact against
fp32 numerics: on 30 seed-matched 512-token binder designs the designed chain moved 7.2 A median (23.9 A at
most) while a different seed moves it 37.2 A, and radius of gyration, bond outliers and clashes were
unchanged. `TT_BIO_LEVERS=trimul_t1` restores fp32 numerics
([`tuning-flags.md`](tuning-flags.md#tt_bio_levers)).

From 288 tokens the triangle contraction also runs on a kernel that keeps one operand resident per
channel, at reduced matmul precision. On a Blackhole chip at 1331 MHz that takes a 512-token design from
41.3 to 39.8 s (1.04x) and the trunk of a 384-token one 1.09x faster; at 256 tokens and below ttnn's own
plan is faster and nothing changes. Over 31 seed-matched 512-token designs the designed chain moved 2.2 A
median against the previous default, while a different seed moves it 38 A, and the binder grade
(radius of gyration, bond outliers, clashes, sequence diversity) passes. `--fast` runs the same set as
the default.

Between sublayers the pair representation is carried in bf16 rather than fp32. The fused programs read it
and write it in place, accumulating in fp32 and rounding once on each write, so every memory-bound pair op
moves half the bytes. On a Blackhole chip that takes a 512-token design from 37.6 to 30.3 s (1.24x, clock
1287-1325 MHz); the trunk pass is 1.22x faster at 512 tokens and 1.15x at 256. Over 31 seed-matched
512-token designs the designed chain moved 2.8 A median against the previous default, while a different
seed moves it 39 A, and the binder grade passes.

The triangle multiplication's input kernel writes its two projections in block-fp8, so the contraction
reads half the bytes. At 1350 MHz that takes the trunk of a 512-token design from 26.5 to 25.8 s (1.03x)
and of a 384-token one 1.02x. Where block-fp8 would leave one core more work than the others (256 tokens
on a p300 chip) the projections stay bf16 and nothing changes. Over 31 seed-matched 512-token designs the designed chain moved 2.2 A median against the
previous default, while a different seed moves it 39 A, and the binder grade passes.

The pair transition's two matmuls run at HiFi2 rather than full matmul precision. The block-fp8 weights keep
every bit; the bf16 pair input loses its last mantissa bit, which adds about half the error block-fp8 weights
already add to that op. At 1350 MHz the trunk of a 512-token design goes from 25.9 to 24.3 s (1.06x) and of a
256-token one 1.04x. Over 31 seed-matched 512-token designs the designed chain moved 5.1 A median against the
previous default, while a different seed moves it 39 A, and the binder grade passes.

The triangle multiplication's input kernel also writes its gate in block-fp8, and the output kernel's projection
runs at HiFi2. At 1350 MHz the trunk of a 512-token design goes from 23.8 to 23.2 s (1.03x), of a 384-token one
1.02x and of a 256-token one 1.03x. Over 31 seed-matched 512-token designs the designed chain moved 2.4 A median
against the previous default, while a different seed moves it 38 A, and the binder grade passes.

A design whose token count is not a multiple of 32 is padded, and the padded tokens are masked only where tokens
mix: the attention over keys and the triangle multiplication's two projections. Every other trunk op works per token
or per token pair, so a pad cannot reach a real token through it, and the pads are zeroed once when the trunk
returns. The padded design then runs the same fused programs as an unpadded one. A 568-residue binder design (620
tokens, padded to 640) goes from 71.8 to 39.5 s on a Blackhole chip (1.82x, 1250-1331 MHz); a length that is already
a multiple of 32 does not change. Over 31 seed-matched 620-token designs the designed chain moved 3.9 A median
against the previous default, while a different seed moves it 25.7 A, and the binder grade passes.

## Many designs at once

A spec can hold any number of designs and `--num_designs` multiplies them. Locally, one card
denoises several of a spec's designs in one batched step: as many as the trunk's triangle multiplication can take in
one fused call, and at most 16: 16 up to 192 tokens, 11 at 224, 9 at 256, 5 at 320, 4 at 352 and 384, 2 at 448 and
512, and one from 545 tokens up. Each design keeps its own seed and trajectory. At 128 tokens a design then takes 2.3 s
of card time instead of 4.9 s one at a time (Blackhole p300, 1318-1337 MHz median during the run, 32 designs). Paired
against the previous, narrower widths, a design runs 1.04x faster at 256 tokens, 1.07x at 320 and 352 (Blackhole,
~1240 MHz) and 1.02x at 336 (Wormhole, 1000 MHz).
A batched design is not bit-identical to the same design run alone: on 31 seeds at 128 tokens the
designed chain moves 0.08 A median against 5.4 A between seeds, and the binder grade passes. At 224 and 192 tokens
the wider batch passes the same binder grade on 31 seeds, and so does 336 tokens at 4 against 2 (32 seeds). Across a fleet the designs are cut into jobs, one job a card:

```bash
tt-bio design specs.yaml --model rfd4 --num_designs 32 --controller http://127.0.0.1:8765
```

The inputs are built once on the submitting host and each prepared CIF rides with its job, so a
worker needs no view of your filesystem and a spec that selects nothing fails here rather than on
every worker. Design *k* gets seed `seed + k`, so a single design out of a 32-design run
reproduces on its own. `<out_dir>/metrics.json` lists every design that landed with its token
count, its runtime, the seconds its card spent building the engine first (`load_s`, about zero on
a card that already held it) and the card (`chip`).

A run spreads over the workers the controller has online, and with more designs than workers each card
batches its share. Designs of up to 181 tokens share a card even when others are free, four to a card at
128 tokens: on a Wormhole card four such designs take 14.7 s against 10.8 s for one, so the run waits a
few seconds longer and uses a third of the card time. No job is longer than four batches, so a long run
hands its cards back every few minutes and other users get a turn. `--chips N` tells a run it was given
N of the controller's cards; a service that schedules jobs itself passes what it granted, and a run given
fewer cards than designs batches them instead of queueing.

Without a controller, a local run uses one card. `--devices N` makes card N the only one the
process opens, so a scheduler can pack a multi-card host with one process per card:

```bash
for card in 0 1 2 3; do
  tt-bio design spec.yaml --model rfd4 --devices $card --seed $((1000 * card)) --out_dir run$card &
done
```

A list such as `--devices 0,1` is refused: one process runs on one card.

From Python: `rfd4.design_via_controller(spec, out_dir, controller_url=...)`.

## Backends

Upstream has two: `native`, the model, and `bioir`, which runs the whole workflow through NVIDIA's
BioNeMo-IR with the trunk captured as a CUDA graph. tt-bio runs `native` on Tenstorrent.
`--backend bioir` is declined with that reason rather than quietly ignored; it produces the same
designs on hardware tt-bio does not target.

## What upstream has and tt-bio does not

Autoencoder-only inference. Upstream's `configs/inference_ae.yaml` reconstructs a structure through
the autoencoder and reports all-atom RMSD, sequence recovery and KL, with the latents dumped for
analysis. It is a diagnostic for the AE itself, not a way to design anything, and tt-bio has no
command for it. The device autoencoder it would need is already here (`tt_bio/rfd4/autoencoder.py`),
so this is a missing entry point rather than missing work. Nobody has asked for it; say so if you
want it.

## Fine-tuned weights

A LoRA fine-tune loads on top of the released weights and is merged once at load, so it costs
nothing per design:

```bash
tt-bio design binder.yaml --model rfd4 --lora my-lora/
```

```python
rfd4.design("binder.yaml", "designs/", adapter="my-lora/")
```

`adapter` is a PEFT directory (`adapter_config.json` plus `adapter_model.safetensors`); its rank
and alpha come from that config. An adapter naming a layer the checkpoint does not have is
refused rather than silently skipped, and a path that is not a directory is refused before the
weights load. An adapter is not shipped to fleet workers, so `--lora` and `--controller` together
are refused rather than quietly dropping the fine-tune. Training a LoRA adapter is not something
tt-bio does (it runs one you already have); for full-weight RFD4-Proteina training, see
[`docs/training.md`](training.md#rfd4-proteina-a-model-whose-step-is-its-own).

### Trained and conditioned checkpoints

A checkpoint written by `tt-bio train --model rfd4` (either a `.safetensors` file or a
`Checkpointer` directory, which picks the latest checkpoint) overlays onto the base RFD4 trunk
weights while keeping the frozen autoencoder:

```bash
tt-bio design binder.yaml --model rfd4 \
  --checkpoint runs/rfd4/ \
  --cond-spec tt_bio.train.conditioning:developability_channels \
  --cond-values '{"solubility_tm": [0.8, 0.5]}'
```

- `--checkpoint PATH` loads EMA weights by default when present; pass `--no-ema` to load the raw
  master weights instead.
- `--cond-spec MOD:FN` supplies the `ConditioningRegistry` factory matching a conditioned training
  checkpoint.
- `--cond-values PATH_OR_JSON` supplies the conditioning values as a `.npz` or `.json` file or an
  inline JSON object mapping channel names to values.
- `--guidance-w FLOAT` sets the classifier-free guidance scale for conditioned checkpoints (`1.0`
  is off, `0.0` is unconditional).
- `--cfg-weights JSON_OR_PATH` sets per-channel CFG weights as inline JSON or a `.json` file,
  e.g. `'{"res_renal_clearance": 2.0, "global_energetics": 1.5}'`.
- `--ablate-channels CH1,CH2` turns off (ablates) the named comma-separated conditioning channels
  during inference.

From Python, pass `checkpoint=`, `conditioning=`, `cond_values=`, `use_ema=False`, `guidance_w=`,
`cfg_weights=`, and `ablate_channels=` to `rfd4.design(...)`. Custom checkpoints are not shipped to
fleet workers, so `--checkpoint`, `--cond-spec`, `--cond-values`, `--guidance-w`, `--cfg-weights`,
and `--ablate-channels` are refused with `--controller`.

## Checkpoint

The `nvidia/RFD4-Proteina` bundle downloads from HuggingFace on first use and carries both the flow
model and the autoencoder.

## License

RFD4-Proteina's code and weights are BSD-3-Clause. tt-bio vendors upstream's host side
(`tt_bio/_vendor/rfd4_prep/`, BSD-3-Clause, Institute for Protein Design) and reimplements the
model itself for ttnn; no upstream compute code is vendored. See [`NOTICE`](../NOTICE).
