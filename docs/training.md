# Training: the four tiers, and what each one guarantees

Training has four tiers, and each one is cut where the **thing you write** changes: a config,
an objective, the loop, an op. The cut is not where the amount of configuration grows. You know
which of the four you are writing before you start; how much configuration you need only shows
once you hit a wall.

| Tier | Surface | You own | Cut line, and its test |
|---|---|---|---|
| 0 | `tt-bio train ...` | a config | no callables in the signature |
| 1 | `train.finetune(...) -> Run` | the objective | no `for` over steps in your code |
| 2 | `plan`, `batches`, `objectives`, `AdamW`, `Checkpointer`, `Mesh`, `LoraConfig`, `trainable`, `attach` | the `for` statement | no `ttnn` call in your code |
| 3 | `tt_bio.autograd` + `train.gradcheck` | an op and its backward | `ttnn` appears here |

Each cut line has a test in `tests/test_train_interface.py` that can fail. A boundary that is
only described drifts, and three of the four tests below caught a real defect while being
written: the Tier-0 dry run was importing the tape, `from tt_bio.train import plan` was handing
back a module where the tier promised a callable, and the naming collision was flagged by a
gate rather than by taste.

## The three calls, and what changes between them

These are the three commands a user writes. The first two differ by one argument, and the third
folds with what either of them trained.

```bash
tt-bio train data/ --model openfold3 --out runs/a --global-batch 8 --steps 2000
tt-bio train data/ --model openfold3 --out runs/b --global-batch 8 --steps 2000 --chips 0,2
tt-bio predict target.yaml --model openfold3 --checkpoint runs/b/weights.pt
```

Every flag after `--model` has a default, so the shortest of these is `tt-bio train --model
openfold3`: upstream's 8-structure sample, the shipped weights, a 384-token crop, one sample per
chip, one pass. `--help` shows the flags above and `--help-all` the expert ones.

```python
from tt_bio import train

run = train.finetune(forward, dataset, out_dir="runs/a", global_batch=8, steps=2000)
run = train.finetune(forward, dataset, out_dir="runs/b", global_batch=8, steps=2000,
                     mesh=train.Mesh({"dp": [0, 2]}))
run = train.finetune(forward, dataset, out_dir="runs/c", global_batch=8, steps=2000,
                     train="adapters")
```

**Multi-card is `--chips`, and nothing else moves.** The recipe is one process; it sees a wide
axis and hands the run to the launcher, which re-runs your program once per chip. The loop is
the loop it was on one chip.

**Adapters or weights is `train=`, and nothing else moves either.** `adapters` puts a LoRA
factor pair beside each site and freezes the trunk; `weights` trains the model's own weights at
those same sites. `tt-bio train` refuses `--train adapters` for both models it trains today
(OpenFold3 and RFD4-Proteina): neither has a measured LoRA run, and both train their own
weights. The loop, the objective, the optimizer, the checkpointer and the data-parallel
axis are the same code, and the escape-hatch test below compares them instruction for
instruction rather than taking the claim on trust. What does change is the memory arithmetic, so
`--train weights` is a name a flag can carry and `plan()` answers differently for it.

## Why four, and why here

Three would leave too wide a gap. Going from "fine-tune with LoRA" to "write ops on a tape" is
weeks of work, not an afternoon: costing a per-module backward by hand
(`perf/hall_grad/DECISION.md`) puts it at 3 to 6 engineer-days per module. Tier 2 is the step
in between, and it exists so nobody has to take the whole drop at once.

The boundaries come from what the surveyed frameworks got wrong rather than from taste.
Hugging Face cuts at quantity of configuration, so its boundary lands in the middle of the
loop and its escape hatch has to hand an invariant back to the user. Lightning cuts at
inversion of control, so crossing costs the entire loop in one go. `accelerate` silently
redefines global batch and scheduler cadence in terms of device count
(`data_loader.py:347-348`, `scheduler.py:69-76`). That is exactly the axis a published recipe
pins, so the same script trains a different recipe on a different machine and nothing says so.

## The escape hatch is a mechanism, not a promise

Everyone ships a hatch. Almost nobody ships one that still works a year later, because the tier
above quietly grows a dependency on something the tier below cannot reach. The durable form:
**an escape hatch is only real if the tier above is expressible in the tier below's public API,
and it only stays real if a test asserts it.**

So the arrangement is deliberately rigid:

- `train.finetune` implements no loop. It looks a recipe up in `tt_bio/train/recipes.py` and
  calls it. There is one code path, so "the hatch reproduces the Tier-1 result" is identity
  rather than two implementations agreeing today.
- `train.recipes.source(name)` returns that same function's own text, via `inspect.getsource`.
- `tt_bio.train.TIER2` is the complete vocabulary a recipe body may use. The test compiles the
  body and reads its `LOAD_GLOBAL` instructions, which is what CPython will actually look up in
  globals, so the check is exact rather than an AST approximation of scoping. Today the recipe
  reaches 22 globals: 16 Tier-2 names and 6 builtins, zero leaks.
- A deliberately broken body that reaches a private helper fails the same check. The gate is
  known to be able to fail, which is the only reason to trust it when it passes.
- A second arm execs the returned text in a namespace holding nothing but `TIER2` and compares
  the result to the shipped recipe instruction by instruction. It runs where the wheel is
  installed.

If a recipe ever needs something private, that test fails and the name becomes public (a
deliberate widening of `TIER2`) or the recipe changes. There is no third option.

Note on comparing compiled code: raw `co_code` equality is the wrong assertion. Two
compilations of the same text legitimately differ, because a nested code object embeds its
filename, jump targets shift with it, and CPython picks between `LOAD_METHOD` and
`LOAD_GLOBAL`+`LOAD_ATTR` depending on how the enclosing code was compiled. Measured on this
recipe: 383 instructions either way, identical names and identical nested constants, three
positional differences and one such pair. The test compares the normalised program, so it
cannot pass on a changed recipe and cannot fail on a compiler detail.

## Invariants that live in the API

Each is a bug that happened, so each is enforced where it is cheap to act on rather than
written down where it can be skipped.

**`gradcheck` keeps three levels of evidence, in the order that makes each trustworthy.** The
float64 reference is checked against central finite differences first, in float64, never
touching a device. A reference nobody verified is how a campaign spends weeks chasing a
confident wrong number. Then the device gradient is compared to that verified reference, with
inputs rounded to the device dtype first so what is measured is the op's error and not the
input quantisation. Then the controls: an fp32 arm must show the error collapse, and a
deliberately broken arm must fail. A reference that fails level 1 reports itself rather than
the device, because sending the next reader to the wrong file is worse than no result.

Level 1 runs anywhere, including a box with no card:

```bash
pytest tests/test_autograd_reference_gate.py
```

Twenty-six references, one second. It checks what the device is scored against, not the
device. `--seed 7` reproduces a run exactly, in any process.

**The bars are per op class, off measured floors.** One bar for every op is wrong twice over.

| class | fp32 | bf16 | where the bar comes from |
|---|---|---|---|
| eltwise | 3.0e-06 | 1.0e-02 | 10x the measured fp32 eltwise floor 3.0e-07 |
| reduction-carrying | 2.5e-02 | 1.0e-02 | 3.5x the measured fp32 HiFi2 matmul floor 7.05e-03 |
| kinked | not scored | not scored | direction and gate-mask agreement instead |

A matmul on fp32 operands keeps about 11 mantissa bits whatever the kernel config says, and
reductions round like matmuls, so an fp32 arm does **not** collapse a reduction-carrying
gradient to machine epsilon, and scoring one against an eltwise bar fails a correct op. And a
mantissa-derived bar assumes the gradient is continuous in its input, which it is not at a
kink. `linear`, `linear_nobias`, `linear_silu`, `linear_sigmoid` and `layernorm` land at
0.0024 to 0.0049 against a 0.01 bar while `linear_relu` fails at 0.0625, and raising fidelity
to HiFi4 only reaches 0.0128. So a kinked op is scored on direction and on the fraction of gate
coordinates it agrees on. What it must not get is a smooth-op bar plus an excuse.

**The optimizer refuses a bf16 master, at construction.** Only 0.209 of an `eps=0.01` step
survived a bf16 round-trip while the gradient's own norm still read healthy. The failure has no
signature in the loss, the gradient norm or the step count, the weight simply stops moving, so
before the run starts is the only cheap place to catch it. The device copy the forward reads
stays bf16; that is the point of having a master, and it is written by casting the master down
each step.

**The step control is on the cumulative displacement ratio, never per-step.** With an fp32
master behind a bf16 device copy, a single step below bf16 spacing is *supposed* to round to
zero, so the per-step kept ratio scatters far from 1 on a run that is working perfectly. A
per-step assertion fails the healthy case. What has to hold is that the device weight has
travelled as far as the master has over the run: `opt.check_displacement()` asserts
`0.9 < ratio < 1.1` and raises, with the two displacements quoted, rather than warning.

**Every run carries provenance, and the clock is sampled during the work.** On this hardware
the clock sets the time. The 512 aa cell reads 21.90 s at 800 MHz, 17.34 s at about 1063 and
14.69 s in the 1350 burst, so a number recorded against a clock read before the work started
is not a measurement of the work. The sampler reads sysfs and `/proc/<pid>/fd` and opens
nothing, so it cannot perturb what it measures. It samples every card and separately records
which device nodes the process holds, because a sampler keyed to `TT_VISIBLE_DEVICES` can watch
a different chip than the one computing. Below 1200 MHz the record says the timing is a
governor artifact instead of reporting a regression. Accuracy is recorded as a deviation
against the 0.60 A bar with the 1.84 A seed floor beside it, never as a bare "passed".

## `plan()`: what is measured, and where it says UNMEASURED

`plan()` answers "will this fit and how long" and will not dress a projection as a number.
`UNMEASURED` is a first-class answer.

Measured, and each carries its source:

- **34.23 GB** of card DRAM, read live off a Blackhole chip as 8 banks x 4,278,190,016 B.
- A Protenix-v2 training replica at 256 aa is **5.06 GB, 14.8 %**: 0.929 GB bf16 weights over
  464,442,431 censused parameters, 0.429 GB fp32 trunk gradients, 3.70 GB activations at the
  backward sync point under per-block checkpointing. With optimizer state resident it would be
  **10.63 GB, 31.1 %**. It is not, because masters and both Adam moments are host-side.
- **Host RAM for the optimizer, 4 bytes per parameter element per buffer.** `AdamW` holds an
  fp32 master and one copy of the initial weights from construction, and the two Adam moments
  from the first `step()`. On OpenFold3's full 381,302,188-element parameter set that is
  **2.84 GiB before the first step and 5.68 GiB after it**, measured
  (`perf/of3t_optorder/optmem.py`). It is host RAM and not card DRAM, so it does not come out
  of the 34.23 GB above.
- **1.87x on two chips, 93.5 % efficiency**: 8.08 tokens/s on one chip, 15.11 on two, 1350 MHz
  sampled during on both.
- Protenix-v2's **shipped 48-block pairformer forward**, untaped, at the checkpoint's own widths:
  **0.699 GB at 256 aa, 0.877 GB at 384, 1.055 GB at 512, 1.284 GB at 640, 1.614 GB at 768**,
  2.0 % to 4.7 % of the card. Measured by `ptx-crop` on qb1 card 1 and re-measured by
  `train-x-cropunblock` on qb1 card 2 at 256 / 384 / 512, the two runs 16 to 32 KB apart, 1350
  MHz median sampled during on both.
- What a **trained Protenix-v2 trunk retains** under per-block checkpointing: **4.074 GB at 256
  aa, 7.762 GB at 384 (22.7 %), 13.047 GB at 512**. Four terms, two read off the allocator on the
  card (the 48 block-boundary pairs, and one block's 38 DRAM intermediates in recompute) and two
  from the checkpoint's censused parameter counts. The 384 aa pair reproduced byte for byte across
  the two campaigns: 3,638,034,432 B and 2,283,307,008 B.
- **3.69x on four chips, 92.2 % efficiency**: ABodyBuilder3 on four qb1 p150a chips, 7.647 s a
  step against 28.189 s on one, arms interleaved, 1350 MHz median and minimum during every arm.
  The 7.8 % that does not scale is host torch; the exchange is 127.87 MB in 0.293 s, 3.8 % of the
  step. It holds only with the host's cores divided across the ranks, which `launcher.py` now does
  by default: at torch's own width the same step takes 931 s.
- **RFD4-Proteina at 256 tokens on Blackhole**: a full 558-parameter device-resident step peaks at
  **15.83 GB** (14.75 GiB: 3.50 GB resident state plus 12.34 GB retained tape) of 34.23 GB and
  runs in **1.69 s/step** mean (**1.45 s/step** at fixed depth 2) on one Blackhole Galaxy chip at
  1350 MHz (`k=4`, upstream Poisson(3) recycle schedule with mean depth 2.75). Blackhole Galaxy
  SPMD (`1x4`, `2x4`, `4x4`, `8x4`) is measured at 1.42, 1.40, 1.45 s/step (depth 2) and
  **1.75 s/step** (Poisson(3); 1.62 s/step at depth 2) with 18.89 to 20.48 GB per chip. Crops
  above 256 tokens and Wormhole return `UNMEASURED`.

Refused rather than estimated. **A memory wall belongs to a model, not to a token count**, so
these are per model and `plan()` applies only the one you asked for:

- **Protenix-v2: nothing.** 384 and 512 aa used to be refused on 4.14 GB allocated / 75,497,472
  B refused and 7.15 GB / 536,870,912 B. Those were measured against a differentiable twin of the
  pair track rather than the shipped module, and the twin has since been deleted. The shipped
  forward fits at both (above). Its table is kept empty rather than deleted, and any entry put
  back carries its own citation, which a test checks.
- **OpenFold3: 576 aa runs with `--exact` and is the largest measured to; the device path fits to 512. 640 and 768 refuse.** The backward
  peaks at 30,230,471,680 B of the card's 34,225,520,128 B at 576 aa, 88.3 % full, with the
  clock at a median 1350 MHz polled during. 640 and 768 die with the card full, 23,710,208 B
  and 6,231,552 B free. **This frontier moved on 2026-09-23 and the reason is worth reading**:
  576 used to refuse with 6,671,522,304 B still free, short by 77,930,560 B per bank, beaten by
  contiguity inside `ttnn::concat` rather than by capacity, and splitting the concat-heads
  gradient on `dh` instead of a dim of extent `H` removed exactly that allocation. So one of the
  two walls was never a capacity wall at all, which is also why a capacity extrapolation cannot
  find this frontier and why these are measurements and not a slope. 544 sits below a crop that
  runs and has not been re-measured since the fix, so it is not claimed in either direction.

**One model's wall does not transfer to another**, and a model with no entry gets no refusal from this
table. Asking for a 512 aa OpenFold3 crop used to be refused on Protenix-v2's number for a crop
OpenFold3 is measured to run; asking for 640 used to come back `UNMEASURED` when it is measured
to refuse. Both were wrong, in opposite directions, and both came from one flat table.

`UNMEASURED`, with the reason:

- **Above 256 aa**, and not a size that model's own forward OOM was measured at. Activation
  volume is neither linear nor quadratic in tokens across the triangle operations' chunking
  thresholds, so interpolating between 256 and 384 would be a guess with a plausible shape.
  Where the memory fit *is* measured even though the step time is not, the answer says so:
  OpenFold3 at 512 aa comes back `UNMEASURED` and adds that the memory fits up to 512 aa, so
  the crop is expected to run and what is missing is a step time.
- **Protenix-v2 above a LoRA adapter on a frozen trunk**, for one term rather than the whole
  arithmetic. Retention is measured, the peak is not: no taped pairformer exists, so the
  backward's own working set inside the block being recomputed has never been allocated. The
  27.58 GB feasibility projection in `perf/hall_grad/DECISION.md` is retired: it was at 800 aa
  for work that is not built, and it is not the same claim as 7.762 GB measured at 384.
- **A step time at three chips, or above four.** One, two and four are measured; three is not,
  and above four the world leaves the box and pays a link the same-box points say nothing about.

Below 256 aa `plan()` reports the 256 aa figure as an **upper bound** rather than scaling it
down: a smaller crop carries the same weights and optimizer state and strictly fewer
activations, so the bound is sound and the scaling would be the guess.

`plan()` answers memory. For time, a taped gradient step through a pairformer stack costs
`a + b*K` over `K` blocks, `a` is under half a percent of it, and the per-block cost runs at
about 7 % of a matmul roof measured on the same chip at the same clock. The fits, the FLOPs
scaling and what is and is not recoverable: [`gradient-step-cost.md`](gradient-step-cost.md).

## Distribution

Single box, up to 4 chips, data-parallel. In user code it appears exactly twice:

```python
mesh = train.Mesh({"dp": [0, 1]})
opt = train.AdamW(params, lr=3e-4, data_parallel=mesh.axis("dp"))
```

**The all-reduce belongs to `step()`, not to a callback.** tt-train's own inconsistency is the
argument: `SFTTrainer` requires the user to remember a `DDPCallback` while `GRPOTrainer` does it
itself, and forgetting it trains N diverging replicas behind N loss curves that all look right,
because each replica's loss is real, it is just a different model's loss. No warning is
available at the callback layer, since a missing callback is indistinguishable from a user who
meant one chip. So `opt.step()` raises `UnreducedGradients` when the axis is wider than one
chip and no per-chip gradients were passed. Sum, not mean: the divisor is the global batch you
pinned, and dividing by chip count here is the substitution that turns one recipe into a
different one per box.

### The launcher: one process per chip

A wide axis needs one process per chip, and `tt_bio/train/launcher.py` is what makes one. Ask
for it and it happens: `tt-bio train ... --chips 2`, or `train.finetune(..., mesh=Mesh({"dp":
[0, 1]}))`. The Tier-1 recipe is a single process, so when it sees a wide axis and nothing
launched it as a rank, it hands the run to `launcher.drive`.

**A count picks the chips for you.** `--chips 8` takes eight chips round-robin across the box's PCIe root complexes (`launcher.spread`): 0,1,8,9,16,17,24,25 on a Galaxy, whose 32 chips sit on four complexes of eight, and the first N on a QuietBox, which has one. Every rank moves weights and activations over PCIe each step and ranks on one complex share its bandwidth; measured on a Blackhole Galaxy, eight ranks step in 10.9 s on chips 0-7 and 9.1 s on 0-3 + 8-11, with identical digests. Name the chips, `--chips 0,2`, to place them yourself.

**It re-runs your program, it does not ship objects to it.** `TT_VISIBLE_DEVICES` is read at
`import ttnn`, so a fork cannot give a child a different chip than its parent, and an unpinned
open brings up every visible chip rather than the one being computed on. A rank therefore has to
be a fresh interpreter, and a fresh interpreter cannot be handed a live forward or a dataset
holding a device. So the driver re-executes your command line with `TT_BIO_DP_RANK` set, like
`torchrun`, and each rank builds its own forward and dataset. Two things follow, and both are
checked before anything is spawned rather than documented and hoped for:

- **Your program must be re-runnable** up to the `finetune` call. `python -c` and an interactive
  session are refused by name, because there is no program to re-run.
- **It must hold no card when it gets there.** Resolve your dataset's `device` lazily, on first
  use, so the open happens inside the rank that computes on it. A driver that already has
  `/dev/tenstorrent/N` open is refused with that sentence.

**The gradients are summed on the host, through `/dev/shm`, deliberately not on the device.**
The masters and both Adam moments already live on the host because `ttnn.moreh_adamw` cannot
hold an fp32 master, so the gradient crosses PCIe to reach them whatever happens; an on-device
collective would move it to the device and back for nothing. The whole parameter set goes in one
message per step, because across processes the cost is the barrier and not the bytes.

**Two failures look exactly like a healthy run, so both are refused rather than reported.**

- *The ranks diverged.* They start from one seed and a reduce before every step keeps them
  identical, so the launcher hashes every rank's masters at the end and requires exactly one
  distinct hash. This is not hypothetical: it caught `lora_factors` seeding its adapter init
  from entropy, which had every rank starting from a different `A`. Both loss curves fell and
  the step times were normal.
- *Two ranks shared a chip.* `TT_VISIBLE_DEVICES=N` does not open `/dev/tenstorrent/N`; on a
  QuietBox the UMD ids run in PCI-BDF order and the node numbers do not, so `1` lands on node 2.
  Two ranks on one chip with a third idle still finish, still agree on their masters, and still
  show a speedup. So each rank's node is read from that rank's own `/proc/<pid>/fd` after the
  device is up, and the set has to be distinct and of size `world`.

Measured on qb1, two p150a chips, both arms at 1350 MHz sampled during the run from inside the
measuring process, cotenants on the other two chips:

| adapter gradient | 1 chip | 2 chips | speedup | efficiency | exchange | barrier |
|---|---|---|---|---|---|---|
| 0.33 MB | 0.2578 s/step | 0.2636 s/step | 1.956x | 97.8 % | 1.01 ms | 1.09 ms |
| 5.24 MB | 0.2793 s/step | 0.3288 s/step | 1.699x | 84.9 % | 7.48 ms | 4.96 ms |

The exchange is 2.3 % of the step at 5.24 MB, so it is not what costs the 15 %: the host-side
Adam is. It runs on the CPU because the optimizer keeps an fp32 master, its cost scales with the
adapter size (+21 ms per step from the 16x larger adapter on one chip alone), and two ranks on
one host contend for it. That is the thing to attack if DP efficiency ever needs to be higher,
not the collective. `perf/train_d_dp/` holds the harness and the raw results.

Tensor parallelism is deliberately absent. A full replica is 14.8 % of one chip, so there is no
memory argument for it, and it returns only if something later forces it.

Multi-host runs, and the cable it wants is a speed-up rather than a prerequisite. Name the other
boxes on the mesh and it gives you the rendezvous the transport already takes:

```python
mesh = train.Mesh({"dp": [0, 1]}, hosts=["ttuser@tt-quietbox2"])
mesh.rendezvous("/dev/shm/abb3-dp")     # /dev/shm/abb3-dp+ttuser@tt-quietbox2
```

Each host names the others. `tt_bio/train/xhost.py` mirrors the shared-directory rendezvous to
those peers over one persistent ssh channel each, so a rank still sums 0..world-1 over local files
and the per-rank masters stay bit-identical across the boundary, checked at every step of a 12-step
run. Measured on ABodyBuilder3: two chips in one box step in 11.154 s, the same two chips split
across qb1 and qb2 step in 13.545 s, the median of steps 2-12, so 1.554x against one chip's
21.043 s where one box gives 1.887x at 94.3 %. The whole gap is the exchange.

**77.7 % is close to a floor, not a typical result.** qb2 has no cable, so that run crossed its
WiFi, where the 28.4 MB each rank sends per step costs 1.768 s. At 1000 Mb/s the same exchange is
about 0.24 s each way, near 2 % of the step instead of 13-18 %, and two wired hosts should land
much closer to the 94.3 % the same two chips give inside one box.

`Mesh.auto()` still reports one host, because it can only count the chips on the box it runs on,
and `--chips` is still one box: driving ranks across a host boundary today means your own launcher,
of which `scripts/train_xhost/xhost_gate.py` is a worked example. `perf/train_xhost/` holds the
results, including the 12-step run the numbers above come from.

## Data

`tt-bio train --model openfold3 DATA` reads upstream OpenFold3's training-set layout, the one
its own `WeightedPDBDataset` reads:

```text
DATA/
  pdb_training_set/
    mmcif_files/ ...  preprocessed/ ...  msas/ ...  templates/ ...
  training_cache_<anything>.json      exactly one
```

Each step's sample is drawn from the cache's `datapoint_probabilities` and cropped by
upstream's own featuriser, in the training process, at about 2 to 4 s a sample on the host.
Both the draw and the crop are seeded by `(--seed, index)` alone, so a resumed or data-parallel
run sees the same sample at the same step. The featuriser needs `pytorch_lightning` and
`ml_collections`, which `pip install 'tt-bio[train]'` adds, and the run says so if they are
missing. A directory of pre-featurised `.pt` files, one sample each, is also accepted.

Without DATA the run uses upstream's own 8-structure sample (the subset its
`sample_subset_cache` draws at seed 42): 435 files, 73 MB, fetched once over HTTPS from the
`openfold3-data` public bucket into the tt-bio cache and checked against the sha256 list in
`tt_bio/data/openfold3_train_sample_files.json`. It is for trying the command, not for
training a model.

## RFD4-Proteina: a model whose step is its own

RFD4 does not train through `train.loop`, and the reason is the step rather than the stack.
Upstream's recipe runs `k` noise candidates through the trunk with gradients off, picks the
winner the way inference does, and tapes only that candidate's LAST recycle; a generic loop
that taped the whole forward would train a different model. So the step body lives in
`tt_bio/train/rfd4_run.py` and `tt_bio/train/rfd4_tier0.py` puts the Tier-0 surface over it.
Everything around the step is the shared stack: `Folds`, `AdamW` (with Muon on the 2-D weights
outside `MUON_EXCLUDE`), `Checkpointer`, data-parallel gradient sync and `GradientCoverage` for
the every-parameter-trains guard.

```bash
tt-bio train --model rfd4 --dry-run
tt-bio train batches/ --model rfd4 --steps 2000
tt-bio train batches/ --model rfd4 --steps 2000 --chips 4
tt-bio train batches/ --model rfd4 --steps 2000 --mesh 8x4
tt-bio train --model rfd4 --data-loader my_pkg.data:make_loader \
  --cond-spec tt_bio.conditioning:renal_clearance_channels \
  --steps 2000 --lr 1e-4 --lr-schedule cosine --warmup-steps 100 \
  --ema-decay 0.999 --mesh 8x4 --out runs/rfd4-custom
```

`tt-bio train --model rfd4` accepts either a live PyTorch `DataLoader` (`--data-loader
module:factory` on the CLI, or `dataloader=` in `tt_bio.train.train_rfd4`) or a directory of
`.npz` batches dumped by `perf/r4t/loss_parity_reference.py`. With a live `DataLoader`, raw
structure batches run through the frozen RFD4 autoencoder `encode()` on the fly (or reuse
precomputed `local_latents` if present), sample noise, timestep `t`, and recycle depth
dynamically, and raise explicit errors on missing keys or wrong shapes rather than zero-filling.
When using a `.npz` directory, step `i` trains on batch `i % len(DATA)` and all batch files must
agree on token length because that fixes the trimul prewarm.

### Quickstart: PyTorch `DataLoader`, custom conditioning, and 1 to 8 Blackhole Galaxies

Pass any standard PyTorch `DataLoader` yielding structure dicts (with `padding_mask`,
`residue_type`, coordinates, and any custom conditioning tensors) directly to `train_rfd4`:

```python
from torch.utils.data import DataLoader
from tt_bio.conditioning import ConditioningRegistry, renal_clearance_channels
from tt_bio.train import train_rfd4

# Built-in renal-clearance recipe (per-residue charge, hydrophobicity, oxidation motifs
# + global energetics), or build your own ConditioningRegistry().
cond = renal_clearance_channels(init="normal")
loader = DataLoader(my_structure_dataset, batch_size=1, shuffle=True)

res = train_rfd4(
    dataloader=loader,
    out_dir="runs/rfd4-binder",
    steps=2000,
    lr=1e-4,
    lr_schedule="cosine",
    warmup_steps=100,
    min_lr=1e-5,
    ema_decay=0.999,
    mesh="8x4",                         # 32-chip Blackhole Galaxy SPMD
    conditioning=cond,
    ae_backend="auto",                  # frozen RFD4 AE encode() on-the-fly
    metrics_jsonl="runs/rfd4-binder/metrics.jsonl",
    checkpoint_every=50,
)
```

To scale the same run across 2 to 8 Galaxies (64 to 256 chips), pass `host_ring` and `host_rank`
(or `--host-ring` and `--host-rank` on the CLI below). When training finishes, sample binders
directly from the checkpoint with zero weight conversion:

```bash
tt-bio design binder.json --model rfd4 \
  --checkpoint runs/rfd4-binder \
  --cond-spec tt_bio.conditioning:renal_clearance_channels \
  --cond-values '{"global_energetics": [-0.2, -0.3, 0.05, 0.5]}'
```

**Device-resident training is the default on Blackhole.** With `--optimizer muon` (the default),
`tt-bio train --model rfd4` passes `--resident`, keeping weights, fp32 masters, Muon and Adam
moments, and EMA weights on the card. Pass `--no-resident` to keep optimizer state on the host,
or `--optimizer adamw` to fall back to the host AdamW path automatically.

**Multi-chip Galaxy SPMD uses `--mesh`.** On a 32-chip Blackhole Galaxy, passing `--mesh` with
`1x4`, `2x4`, `4x4` or `8x4` (or passing `--chips 4|8|16|32` with resident training active) runs
single-process 2D Ring CCL SPMD data parallelism over the Galaxy Ethernet fabric, sharding the
Muon optimizer across rows and synchronizing gradients on device. Non-Galaxy multi-chip boxes
(such as a 4-chip QuietBox), chip counts outside `{4, 8, 16, 32}`, and `--no-resident` runs fall
back cleanly to `--dp-cards` multi-process data parallelism.

**Multi-Galaxy data parallelism (2 to 8 Blackhole Galaxies) uses `--host-ring` and `--host-rank`.**
Each Galaxy runs one `--mesh 8x4` process: intra-Galaxy 2D Ring CCL reduces gradients across the
32 local chips first, then the cross-Galaxy TCP ring (`tt_bio/train/xhost.py`, `2*(H-1)/H` wire
traffic per step) reduces both the device trunk gradients and all host-side gradients (`cond.*`,
heads, and glue) in deterministic key order. Async ring overlap (`AsyncRingReducer`, enabled by
default) pipelines cross-host TCP reduction against intra-Galaxy collectives and PCIe transfers,
reducing cross-host sync time by 32 % in 2-rank Blackhole measurements with bit-identical output.

Launch the same command on each Galaxy host `RANK` in `0..H-1` (for example with `pdsh`, `srun`,
or parallel `ssh`):

```bash
# 2 to 8 Blackhole Galaxies (64 to 256 chips); list one host:port per Galaxy.
RING="glx0:29500,glx1:29500"                                      # 2 Galaxies (64 chips)
# RING="glx0:29500,glx1:29500,glx2:29500,glx3:29500"              # 4 Galaxies (128 chips)
# RING="glx0:29500,glx1:29500,glx2:29500,glx3:29500,glx4:29500,glx5:29500,glx6:29500,glx7:29500"

tt-bio train batches/ --model rfd4 --tokens 384 --steps 2000 \
  --mesh 8x4 --checkpoint-every 50 --out /shared/rfd4-run \
  --host-ring "$RING" --host-rank "$RANK" --ring-bind "0.0.0.0:29500"
```

Add `--cond-spec my_pkg.cond:build_registry` or `--data-loader my_pkg.data:make_loader` on every
rank to combine custom conditioning or live PyTorch data loading with multi-Galaxy training.

**Networking, firewalls, and fault-tolerant resume:**
- **Ports and bind address:** every rank listens on its ring port and connects to its right peer
  `(rank + 1) % H`, so allow bidirectional TCP on the chosen port (for example `29500`) between
  adjacent hosts in `--host-ring`. Pass `--ring-bind 0.0.0.0:29500` when the advertised endpoint
  is a NAT address, VIP, or non-local hostname (if a direct bind hits `EADDRNOTAVAIL`, tt-bio
  falls back to `0.0.0.0` automatically). Unreachable peers fail fast with the exact peer address
  and port.
- **Consensus and hardware homogeneity:** every step checks `cond_digest` and checkpoint/final
  `master_digest` across all hosts via `check_equal`. Multi-Galaxy `--resident` runs assume
  identical Blackhole Galaxy hardware on every rank; mixed board classes (for example a Galaxy
  paired with a QuietBox) can use `--no-resident` for bit-identical host fp32 optimizer steps.
- **Atomic checkpoint and resume:** rank 0 verifies cross-host consensus before saving, writes
  each checkpoint atomically via a PID-unique temporary file, and syncs all ranks before moving
  on. If a Galaxy drops mid-step, the remaining hosts detect the closed socket and exit cleanly
  instead of hanging. Re-running the same command resumes every Galaxy from the newest checkpoint
  in `--out` and verifies bit-identical post-resume consensus across ranks.

**A flag the step does not honour is refused, not ignored.** `--train adapters`,
`--rank`/`--alpha`/`--target`, and `--objective` refuse by name before the run directory is
claimed. `--lr`, `--lr-schedule`, `--warmup-steps`, `--min-lr`, `--ema-decay`, `--seed`,
`--data-loader`, `--cond-spec`, `--metrics-jsonl`, `--mesh`, and `--host-ring` are all wired
through to the RFD4 runner. Invalid `--mesh` shapes, mismatched `--mesh` and `--chips` counts,
and `--mesh` combined with `--no-resident` or `--optimizer adamw` refuse on `--dry-run` too.
Untouched defaults never trip a refusal.

**Accuracy and parity.** The float64 flow-matching objective matches upstream at relative error
`8.2e-6` across all 5 loss terms and 8/8 candidate winners. Training runs the trunk's attention
in float32, which tracks upstream's 2,000-step loss curve within 3.2 % running mean (tail-200
gap 0.507 against the 0.928 bar); bf16 attention is not validated for training
([why](#training-runs-on-the-device-float64-is-a-diagnostic)). Inference and design outputs are
bit-identical (`0.000 A`) when gradients are off.

Resume works as it does for OpenFold3 (run the same command again). Single-chip and `--mesh`
SPMD runs checkpoint directly under `OUT`; multi-process `--dp-cards` runs checkpoint under
`OUT/rank0` and write per-rank rows to `OUT/rank<r>.log`, with `status.json` and
`progress.jsonl` following rank 0. A checkpoint saves the fp32 masters together with Adam
moments and Muon momentum, so a resumed step matches an uninterrupted run bit for bit on the
same chip.

**Measured Blackhole vs DGX B200 performance** (crop 256, `k=4`, all 558 parameters, 1300-1350 MHz
median 1350 MHz sampled during every Blackhole run; list-price basis $160,000 per 32-chip BH
Galaxy vs $562,154 per 8-GPU DGX B200; DGX B200 runs upstream's compiled `bf16-mixed` mode at
**0.1907 s/step**, 5.24 examples/s per GPU at 1965 MHz):

- **Single Blackhole chip** (identical Poisson(3) recycle schedule, mean depth 2.75, 40 timed
  steps, `anx-glx` chip 10): **1.69 s/step** mean (**1.59 s/step** median, **1.58x throughput per
  dollar** vs DGX B200; **1.45 s/step** median at fixed depth 2), **15.83 GB** peak DRAM
  (14.75 GiB), 26.0 MB/step host transfer.
- **Full 32-chip Blackhole Galaxy SPMD** (`--mesh 8x4`, identical Poisson(3) schedule, 40 timed
  steps, `anx-glx` chips 0-31): **1.75 s/step** mean (**18.30 examples/s**, **1.53x throughput per
  dollar** vs a whole DGX B200, 69.1 ms 2D Ring all-reduce, 19.06 GB per chip with 0 B steady-state
  DRAM drift, 558/558 bit-identical parameter consensus across all 32 ranks, and bit-exact 32-chip
  checkpoint resume). On fixed depth 2, 1, 4, 8, 16 and 32 chips run in 1.36, 1.42, 1.40, 1.45 and
  1.62 s/step (95.8 %, 97.1 %, 93.5 % and 83.7 % scaling efficiency; 19.74 examples/s on 32 chips).
- **Protocol note:** upstream back-propagates through all 4 candidates' batched graph on GPU, while
  tt-bio runs the 4 candidates with gradients off and tapes the selected winner (proven equal
  selected loss at `8.2e-6` relative error).

## What a run writes

`OUT` is `--out`, `runs/<model>` by default.

- `OUT/status.json`: `status` is `running`, `succeeded` or `failed`, JapanFold's words. It
  carries the config, the chips, the pid and host, `step`/`steps`/`loss`, and after success the
  provenance summary (seed, commit, the clock sampled during the run, the device nodes the ranks
  held), the best and the latest checkpoint, and the data-parallel summary. A failure is
  `error: {title, detail}` plus `OUT/traceback.txt`.
- `OUT/progress.jsonl`: one line per step, `{step, loss, lr, grad_norm, s, healthy}`. `s` is
  wall seconds since the previous row, so the first row includes loading the model. A loss or
  gradient norm that is not finite fails the run at that step.
- `OUT/run.json`: after success, the history, the full provenance (the parameter census
  included) and the per-rank data-parallel record.
- `OUT/adapter-<step>.safetensors`: the fp32 masters and both Adam moments, every
  `--checkpoint-every` steps and at the last one, three kept. About 6.4 GB each when training
  OpenFold3's weights. These resume a run; they are not what a model loads.
- `OUT/weights.pt`: after the last step, the trained weights in the format of the checkpoint
  the run started from (2.3 GB for OpenFold3), for `tt-bio predict --checkpoint`. A run on
  several chips writes it once, from rank 0.

### How `weights.pt` is made

The optimizer holds each weight the way the device reads it: transposed, fused with its
neighbours, padded to tiles. The checkpoint `predict` loads holds upstream's tensors. At the end
of the run tt-bio rebuilds the model from the starting weights while recording which checkpoint
tensors each device weight was made from, differentiates that build, and pulls each weight's
change back into those tensors (`tt_bio.train.lineage.fold_back`). No per-module rule for how a
weight reaches the card is written down, so a new fused layout cannot fall out of step with it.

It is checked before the file is written: rebuilding each weight training moved must reproduce
that movement, or the run fails naming the weight. That catches one value that reached the card
twice and trained apart, which a checkpoint cannot represent. Some modules keep a weight in more
than one fused layout and read one per call; the layouts the run never read did not move, and
rebuilt from the file they carry the trained values too. A weights run trains the checkpoint's parameters and nothing else. Where the build fills part of a
device weight with constants (OpenFold3 fuses q, k and v biases, and its checkpoint has only the q
bias, so the k and v thirds are zeros), those elements are found before the first step and the
optimizer never moves them. Every tensor the run did not move is the
starting file's own tensor, unchanged.

Running the same command on the same `OUT` resumes: it loads the newest checkpoint and starts
at the step after it, and the rows `progress.jsonl` already has past that checkpoint appear
again. Different settings on the same `OUT` are refused with the difference named.

A resume restores the fp32 masters, both Adam moments and the optimizer's step count and beta
powers bit for bit, and the device weights it uploads equal the masters rounded, as an
uninterrupted run holds them. The losses after it are not bit-identical to an uninterrupted
run's, and neither are two uninterrupted runs': on OpenFold3 the step-0 loss varies at 1e-7
between runs and chips, and by the step after the first real update that has grown to about
1 % (three uninterrupted runs read 1.3684, 1.3723 and 1.3812 at step 2; two resumed ones read
1.3721 and 1.3944).

## Featurisation is per model, on purpose

The one thing this design refuses to generalise, and the biggest trap in it rather than the
biggest win. A shared data layer would have to model every family's cropping and MSA handling,
and each family's is exactly the part that is genuinely different. So
`tt_bio/train/catalogue.py` ships one, OpenFold3's (`tt_bio/train/openfold3.py`), and another
model registers its own:

```python
from tt_bio.train import catalogue
catalogue.register("mymodel", lambda path, tokens=None: (forward, MyDataset(path)))
```

A dataset needs four members (`__len__`, `tokens`, `device`, `batch(indices) -> dict`) and no
base class. Until a model registers one, `train.finetune` on it refuses with the name of
what is missing, which is the featuriser and not the interface.

## Adapting a model: how the weights and the sites are found

`trainable()` is the one call the loop makes, and what it hands back is the whole of the
adapters-versus-weights choice: a LoRA config gets `{site: (A, B)}` factors, `None` gets the
model's own weights. Either way it is one discovery forward and then `attach`, which is why the
loop above does not branch on which mode it is in.

**Pass `model=` the built model.** With it, `--train weights` discovers by WALKING the model, and
that is the only form that reaches every weight: a module that fuses two projections in its own
`__init__`, or pushes a fused weight on its first call, holds a tensor the loader never produced
and no routed call ever passes. Measured on a 4-block pair stack at 64 tokens, and the same
numbers on OpenFold3, Boltz-2 and BoltzGen: 156 weights visible at the loader, 188 reachable from
the built model, 204 after one forward. Without `model=` discovery falls back to the call-site
census below, which is what LoRA uses and what a Tier-2 caller holding a forward and no model
still gets.

Two things follow from walking, and both are checked rather than assumed.

* **The discovery forward runs first, and it runs taped.** Weights a module fuses lazily do not
  exist until the first call at a given shape, so a walk of a freshly built model is a walk of a
  smaller model than the one that runs. And several fused kernels decline while a tape is open,
  which routes the call down a composed path that fuses a different weight again: an untaped
  discovery forward reached 196 of the 204 weights the taped forward then used. `walked_weights`
  spends one `no_grad` forward with the hook installed, which costs the same one inference the
  census costs.
* **`params.rebind()` after every `step()`.** `AdamW.step` replaces a parameter's device tensor
  rather than writing into it, so the model's own attribute still holds the tensor discovery saw.
  `rebind()` puts the new one back where the walk found it. Skip it and the gradients are real,
  the loss curve falls and the model stands still. The loop in `recipes.py` calls it; a weight
  held somewhere unwritable raises by name instead of being skipped.

`train.checks.weight_coverage(model)` reports what a run reaches as leaves against total and
names every miss, because a leaf count with no denominator cannot show a shortfall.

**A run in which some parameter never trains is refused, not reported.** After the fifth step
the loop intersects the set of parameters whose gradient was missing or identically zero on
every step so far, and raises naming them. Five steps rather than one: most published
initialisations zero each residual branch's output projection, so the weights behind it have an
exactly zero gradient on step 1 and a normal one on step 2 (36 of 174 parameters on
RFD4-Proteina's own blocks). Nothing else catches this -- ABodyBuilder3 once ran 1,388 steps
with 356 of 436 parameters dead while the loss, the gradient norm and the per-step checkpoint
digest all looked healthy. `coverage_steps=` sets the count; a parameter that legitimately
never trains goes in by name with its reason rather than by widening anything
(`train.GradientCoverage(names, exempt={...})`).

`lora_factors_for` runs the shipped forward once with a census hook installed. Every call that
routes through `tt_bio.ops.linear` announces itself with its own shapes; a call that does not
route through it is not adaptable, and the census says so by not listing it. The hook records
and then declines every call, so a census pass computes exactly what an inference pass computes
and the output is comparable byte for byte.

Sites are named by call site (`file:line:qualname`) rather than by weight identity, because the
same weight is read at one site while two different weights are read at one shared helper. The
call site is the thing you can find and target with `--target`.

**A weight cannot be named that way, and the difference is correctness rather than taste.** A
48-block trunk whose blocks run the same line reports one site carrying 48 different weights.
One adapter that every block reads is a legitimate model; one weight that every block reads is a
different model from the one on disk. So `--train weights` names a parameter per
`(site, weight)`, numbered by first appearance: `site`, `site#1`, `site#2`. The numbering is the
same on every data-parallel rank, because every rank walks the same blocks in the same order off
the same checkpoint.

Two failures of that mode are refused rather than reported, both because they look like healthy
runs. The forward is handed the **parameter** and never the weight it passed in: `AdamW.step`
replaces the parameter's device tensor while the model's own cache still holds the one it
uploaded, so a forward reading the passed weight would train perfectly and never move. And a
forward that uploads a fresh weight per call is refused by name, because the optimizer would own
tensors nothing reads twice. The obvious version of that second check does not work: parameter
names are a deterministic function of call order, so a re-uploading forward mints exactly the
same names. The identities discovery saw are carried into the run instead.

`attach` composes over whatever hook is already installed instead of replacing it. A frozen
trunk still has to stay taped downstream of its first adapter or the gradient never reaches the
adapters in the early layers, so declining a non-adapter site outright would train only
whatever sits after the last adapter, with no error and a loss curve that still falls.

## The learning-rate schedule: your first step runs at lr(0)

`AdamW` reads its schedule before it advances its step counter, so update k runs at `lr(k-1)`
and the first update runs at `lr(0)`. Under the AF3 warmup that is exactly zero, so step 1
moves nothing. This is not a quirk to work around: it is the order upstream trains in.
Lightning calls `optimizer.step()` and then `scheduler.step()`, and `AlphaFoldLRScheduler` is
constructed with `last_epoch=-1`, which steps it once to 0 before training starts.

It matters if you are comparing a run against a reference: read the rate off `opt.last_lr`
rather than computing `af3_lr(k)` yourself, or you will be one rung further along the warmup
than the run was. Checked against upstream's own scheduler driven on a real `torch.optim.Adam`
over 2,005 steps, exact at every one: `perf/of3t_updaterule/lr_wiring.py`.

## Labels a loss term uses only if you supply them

`batch(indices)` returns the labels the objective names, and for `mse` three of them are
optional in the API and not optional in the loss. AlphaFold 3 upweights DNA and RNA tokens by
5 and ligand tokens by 10, and `losses.mse` applies that weighting only through `is_dna`,
`is_rna` and `is_ligand`. A featuriser that does not emit them trains every nucleic-acid and
ligand token at protein weight, and the term still fires, so no loss value looks wrong.

You can supply the fact either way. OpenFold3's pipeline emits the three flags directly.
Protenix-v2, Boltz-2 and BoltzGen call the same fact `mol_type`, a single integer column, and
`af3_loss` derives the three flags from it, so those batches carry the weighting without a
featuriser change.

Two things to know when you write a dataset:

* **If you emit `mol_type`, say which convention it uses.** The stacks disagree. Set
  `batch["mol_type_convention"]` to `"af3"` (protein 0, rna 1, dna 2, ligand 3, which is
  OpenFold3's and Protenix-v2's) or `"boltz"` (protein 0, dna 1, rna 2, nonpolymer 3, which is
  Boltz-2's and BoltzGen's). Both put ligand at 3 and they swap dna and rna. Leave it out and
  the split is assumed, which is harmless while AlphaFold 3 weights dna and rna the same;
  `entity_flags` refuses rather than guessing if that ever stops being true.
* **Check the breakdown.** `af3_loss` lists absent labels under `breakdown["mse"]["without"]`
  and records a derived set under `breakdown["mse"]["derived"]`. `without` is the only
  difference between a batch with no ligand and a batch whose featuriser never mentioned one:
  the loss value and the gradient are identical in both cases.

On a 56-token OpenFold3 batch with two ligand tokens, supplying the three flags moves the loss
0.233 and the gradient it seeds 0.764. Deriving them from a `mol_type` column instead gives
the same loss and the same gradient, bit for bit.

## What the recipe pins, and where it differs from Adam's defaults

`finetune` reproduces OpenFold3's optimizer setup rather than the library defaults it would
otherwise inherit. Three of those differ, all three are arguments, and none of them shows up
in a loss curve or a gradient norm:

| argument | recipe | library default | why |
|---|---|---|---|
| `betas` | `(0.9, 0.95)` | `(0.9, 0.999)` | OpenFold3 sets `beta2: 0.95`. Adam's usual 0.999 is a second-moment horizon twenty times longer and it changes the size of every update. |
| `weight_decay` | `0.0` | `0.01` | OpenFold3 builds a plain `torch.optim.Adam`. Any decay moves every weight whose gradient is zero. |
| `plateau_until` | `50000` | `None` | Selects AlphaFold 2's schedule, which holds the rate flat before decaying. `None` selects Protenix's, which decays from step zero. |

Pass your own if you are training against a different recipe. `plateau_until=None` is the one
to reach for first: it is the whole difference between the two AlphaFold-family schedules, and
over 200,005 steps they disagree at exactly one of them.

**The loop runs one sample at a time.** Per-sample clipping needs each sample's own gradient,
so `finetune` does one forward and one backward per index in the batch and accumulates, rather
than one forward over the whole micro-batch. At `--global-batch 8` on one chip that is eight
forwards per step. It is the same arithmetic upstream does and the reason is below.

## Gradient clipping: two things to pass, or you train a different rule

`AdamW` clips on the global norm at `clip_norm=10.0`, which is upstream's own value. Two
things decide whether that is the same rule the reference applies. `finetune` does both for
you; at Tier 2 you own the loop, so you own them:

* **`disabled=` the parameter names this sample does not activate.** They are excluded from the
  global norm and from the update, which is what OpenFold3 does, and it is not a corner case.
  Their runner disables the confidence head whenever a sample's summed confidence weight is
  zero, which the initial-training config does on four of its five datasets. Norm over a set the
  reference excluded and the coefficient applied to every gradient in the step is different:
  measured at 8.368e-01 relative on one small enabled tensor beside one large disabled one.
* **`clip_and_accumulate()` after each sample's backward, instead of one clip per batch.**
  Per-sample clipping is a different algorithm and not a different constant: it bounds each
  sample's contribution, so it changes the direction of the accumulated update, not just its
  length. Measured at 1.948e-01 relative over three samples with one 200x outlier.
  `per_sample_clipping: True` at `clip_val 10.0` is upstream's shipped default. `step()` then
  divides each parameter's accumulated gradient by the number of samples that actually
  activated it, and does not clip again.

Both clipping rules are verified against OpenFold3's own `grad_manager`, executed rather than
transcribed: `perf/of3t_leaves/clip_equiv.py`.

## `release_pins()` after every backward, or you run out of card

Checkpointing is what makes a 48-block trunk fit at all, and each checkpointed block pins its
own input across its untaped forward: the recompute that reads that input happens inside the
backward, so the block cannot know when the pin is dead. The loop can, and `release_pins()` is
how it says so. `finetune` calls it for you.

At OpenFold3's crop 384 one step takes 120 pins holding 1.02 GB of card DRAM. A loop that
never releases them grows by about a gigabyte a step whatever else it does, and is refused its
seventh step with 61 MB of contiguous DRAM left. `train_loop` itself did exactly that until
`08cf847df`, which capped every OF3T training run at six steps.

## The host float64 softmax: for when fp32 is not fp32

`TT_BIO_HOST_F64_SOFTMAX_AB` moves a softmax off the card and computes it on the host in
float64. It is off everywhere and it is a training lever: what it buys is gradient fidelity.

The reason it exists is that a Tenstorrent fp32 is a few mantissa bits short of an IEEE one, and
a softmax is where that shows. On `[1,16,384,384]` fp32, scored against a float64 softmax of the
same values on one Blackhole processor of a p300c at 1350 MHz:

| softmax | error vs float64 | ms/call |
| --- | --- | --- |
| the op's own default | 2.029e-02 | 0.0545 |
| `TT_BIO_SOFTMAX_PRECISE_AB` | 1.646e-03 | 0.0790 |
| `TT_BIO_ACCURATE_SOFTMAX_AB` | 5.156e-04 | 0.2576 |
| `TT_BIO_HOST_F64_SOFTMAX_AB` | 2.082e-08 | 9.0966 |

A real fp32 softmax lands around 1e-7, so the first three are all four or more orders of
magnitude away from it and no configuration closes that: it is the silicon. OpenFold3 trains in
IEEE fp32 on GPU, so the round trip is not overshooting them, it is the route to what they
already do.

What it is worth. On the OpenFold3 diffusion module's gradient over 547 parameters, 51.1358 % of
the model's squared gradient norm, against upstream's own bf16 training step, it takes the
mass-weighted relative error from 7.426217e+00 to 7.777580e-02, 95.5x of the gap. Against an
exact float64 reference it reads 5.930664e-02, which is 1.013x what upstream's own bf16 step
reaches against the same reference. It is not free: 167x on the softmax alone, and 1.47x on the
whole gradient arm, because the softmax is a small share of what the step runs.

Syntax is the one the other per-site softmax flags use. A bare token turns one construction site
on, a `-` prefix turns it off, and `all` / `-all` move every site without a token of its own:

```bash
TT_BIO_HOST_F64_SOFTMAX_AB=all                          # every site
TT_BIO_HOST_F64_SOFTMAX_AB=openfold3.diffusion_transformer
```

The sites are `openfold3.diffusion_transformer`, `openfold3.atom_transformer` and
`protenix.atom_transformer`.

Predictions are untouched. With the flag unset, OpenFold3, Protenix-v2 and OpenDDE each write a
structure byte-identical to the one they wrote before this path existed, same card and same seed.

**You already have the cheap fix.** `TT_BIO_SOFTMAX_BW_RENORM` is on by default. It divides the
softmax backward's inner sum by the row sum, two extra ops and no change to any forward. It
exists because `d_logits = y(g - Σ g·y)` is only row-sum-free when the row sums to one, and
`ttnn.softmax` returns rows that miss it by up to 3.9e-02. On the same OpenFold3 gradient it reads 1.057023e-01 against upstream's bf16 step
for 1.049x the runtime, which is 99.6 % of the ground the host round trip buys at a tenth of the
cost. What the round trip still has over it is the forward: the renormalisation cannot fix a
softmax that was computed imprecisely, only the backward's use of it. Turning both on is safe and
pointless: a float64 softmax already sums to one, so the division is a no-op there, measured as a
bit-identical gradient.

Set `TT_BIO_SOFTMAX_BW_RENORM=0` for the old backward. **It cannot change a prediction.** Every
branch on the flag is inside a backward closure, checked by AST rather than by reading, and a
fold on OpenFold3, Protenix-v2 and OpenDDE writes the same structure with it on and off, same
card and same seed. A prediction never imports the module the branch lives in at all. It
costs 6.385e-05 s per softmax backward at 16 heads and 384 tokens, 1.0879x that op, measured
interleaved on a p150a at 1350 MHz against an A/A floor of 1.163e-05 s (`perf/of3t_d56renorm/`).

### Training runs on the device; float64 is a diagnostic

A training step keeps softmax and layer norm on the device kernels inference uses, and runs the
softmax backward in fp32 (`TT_BIO_SOFTMAX_BW_FP32`, on by default). On OpenFold3 that is enough:
the model-frame gradient against upstream OpenFold3 0.4.3 reads 0.99736x its accuracy bar,
where the same device kernels with a bf16 softmax backward read 2.168x
(`perf/of3t_p10exact`). A crop-384 step on a p150a at 1350 MHz takes 54.3 s, 7.1x an H200's 7.620 s
(`perf/of3t_p10default`).

RFD4-Proteina's trunk trains with its attention in float32: the q/k/v projections, the q/k norms
and the attention itself (`load_trunk(..., training=True, attn_fp32=True)`, the default of
`tt-bio train --model rfd4` and `perf/r4t_step/trunk_step.py`, where `--attn-fp32 off` opts out). With bf16 attention a 2,000-step
run against upstream's loss curve spikes at step 823 (loss 20362) and fails the curve bar; in
float32 the same step reads 127.5 and the run passes. Inference is unchanged: `attn_fp32` is off
unless a caller asks for it, and off builds the serving trunk, output for output.

The device path keeps the attention probabilities on the card for the backward, so on one card it
fits OpenFold3 up to 512 aa (26.0 GB of 34.2 GB at 512). 544 and 576 fit only with `--exact`, and
`tt-bio train` turns it on for those crops by itself and says so. Lower `--tokens` to stay on
the device path.

`--exact` swaps softmax and layer norm for a float64 computation on the host, in the forward,
the backward, and every forward the backward recomputes. It reads 0.98737x the same bar, so it
buys almost nothing over the device path, and each call is a PCIe round trip: on the 48-block
trunk backward at crop 384 it took 1541 s against 37 s without it. Keep it for what it is good
for, a float64 reference when you are chasing a precision question:

```bash
tt-bio train ... --exact
```

```python
with tt_bio.autograd.exact_training(True):
    ...                     # tapes and backwards opened here run softmax and layer norm in float64
```

When it is on, the training stack opens it, not a flag on each call. `tt_bio.autograd.install()`
opens the float64 ops until its `uninstall()`, and the recipe holds one install across the whole
fit, so the discovery forward, every step and the structure rollout between OpenFold3's two tapes
all run them. `tape()` and `backward()` also open them for their own extent, for a caller that
drives a tape without `install()`. There is no environment variable. No inference module imports
the module these live in, so a fold cannot reach them. A run records which ops ran exact in its
provenance, under `exact_ops`, which is empty on the default path.

`tt_bio.autograd.exact_softmax()` and `install(exact_softmax=True)` still exist for scripts that
want every softmax exact outside a tape as well.

## Opt-in, and inert when off

Importing `tt_bio` does not reach the tape, the optimizer or the loss set, and
`tests/test_training_opt_in.py` enforces it. Importing `tt_bio.train` costs nothing either:
every public name resolves lazily, so `plan()`, `batches()`, `Mesh`, `AdamW` and its refusals
all work with no wheel and no card. That is Tier 0's cut line holding one level down: a dry run
answers on a laptop. The `train` verb is registered on the CLI group by dotted path and
loaded only when named, so `tt-bio predict` and `tt-bio --help` never pay for any of it.

## Custom conditioning channels

Any training loop can inject custom sequence (`[B, L, C]`), pair (`[B, L, L, C]`), or global
(`[B, C]`) conditioning features into the trunk via `tt_bio.train.ConditioningRegistry`:

```python
from tt_bio.train import ConditioningRegistry

reg = ConditioningRegistry()
reg.register("res_charge", kind="sequence", in_dim=3, target="seq")
reg.register("contact_patch", kind="pair", in_dim=2, target="pair")
reg.register("solubility_tm", kind="global", in_dim=2, target="cond")
```

Or pass a factory on the command line for RFD4 flow-matching training:

```bash
python -m tt_bio.train.rfd4_run --batch batch01.npz --steps 5 \
    --cond-spec tt_bio.train.conditioning:developability_channels
```

Key properties:

- **Zero overhead when empty.** When no channels are registered, `apply_sequence`, `apply_pair`,
  and `apply_cond` return the input tensor unchanged and `rfd4_run` skips all conditioning hooks.
- **No silent zero-fill.** A channel reads `batch[name]` (or `batch["cond"][name]`) unless an
  `extractor` callable is given; a missing feature raises `KeyError` naming the channel.
- **Automatic VJP, optimizer, coverage, and checkpointing.** `reg.host_params("cond.")` exposes
  every projection parameter as a `HostParam` leaf, so gradients flow through `Bridge.backward`,
  `AdamW`/`Muon` steps them, `GradientCoverage` verifies none stay dead, and `Checkpointer`
  saves and restores them bit-exact.
- **L1 gradcheck.** `reg.gradcheck_fp64(batch, seq_len=L, mask=mask)` validates every channel's
  projection gradients against central finite differences in float64 (`break_arm=True` provides
  the failing control).

### Sampling from a conditioned checkpoint

A trained checkpoint can be loaded directly in `tt-bio design --model rfd4` with the matching
conditioning factory and values:

```bash
tt-bio design binder.yaml --model rfd4 \
    --checkpoint runs/rfd4/ \
    --cond-spec tt_bio.train.conditioning:developability_channels \
    --cond-values cond.json
```

`--cond-values` accepts a `.npz` or `.json` file or an inline JSON object. EMA weights are loaded
by default when present in the checkpoint; pass `--no-ema` to load the raw master weights instead.
See [`docs/rfd4-design.md`](rfd4-design.md#trained-and-conditioned-checkpoints).
