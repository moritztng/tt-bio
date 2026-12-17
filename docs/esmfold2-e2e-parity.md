# ESMFold2 end-to-end real-weight parity (on-hardware)

The ttnn on-device ESMFold2 pipeline vs the **vendored** torch reference
(`tt_bio._vendor.esmfold2_hf` — no external repo/clone needed), on the real
`biohub/ESMFold2` weights (and, in the ESMFold2.1 section below, on `biohub/ESMFold2.1`),
with the ttnn ESMC-6B producing the language-model
hidden states fed to **both** paths (so this isolates the ESMFold2 neural port
from the separately-validated ESMC port and from featurization).

Reproduce:

```bash
TT_VISIBLE_DEVICES=0 MKL_THREADING_LAYER=GNU \
  python scripts/esmfold2_e2e_parity.py --proteins trpcage --steps 20 --loops 3 \
    --out /tmp/ef2_parity.json
```

## Result — trpcage (L=20), Blackhole (pc card 0), normal (non-fast) path

| metric | value | reading |
|---|---|---|
| `plddt_pcc` | **0.9989** | per-residue confidence — the metric ESMFold ranks on |
| `plddt_mae` | 0.0031 | mean pLDDT 0.824 (tt) vs 0.821 (ref) |
| `distogram_pcc` | **0.9997** | pairwise distance-bin logits |
| `distogram_rel_l2` | **0.053** | gated: the harness fails the leg above 0.25. PCC is scale-blind, so this relative-L2 bound is the actual distogram anchor |
| `coord_dm_pcc` | 0.928 | alignment-free atom-atom distance matrix |
| `kabsch_rmsd` | 2.15 Å | tt-vs-ref, after weighted rigid alignment |
| `ref_selfvar_rmsd` | 1.98 Å | reference's **own** two-seed sample-to-sample spread |
| `ptm` | 0.251 (tt) / 0.247 (ref) | predicted TM-score |

## Verdict

**Pass.** pLDDT and distogram match (PCC ~0.999, rel L2 0.05) and pTM matches.
The tt-vs-ref
coordinate RMSD (2.15 Å) is within the reference's own sample-to-sample
variance (1.98 Å, two torch seeds) — the spread is intrinsic diffusion
stochasticity (independent RNG streams), not a port error, so coords are
compared alignment-free (distance matrix) and against that variance baseline
rather than element-wise. No accuracy regression from the ttnn port.

Diffusion is not bit-identical across the torch and ttnn samplers by design;
that is why the coordinate comparison is variance-relative, mirroring the
Boltz-2 `--fast` parity methodology (`docs/boltz2-fast-parity.md`).

## Result — a protein-ligand cocrystal (1FKG, 107 aa + SB3), Wormhole (japanfold-ssh card 1), `--fast`

The port carries no molecule-type logic, so a ligand is not a new code path on device — it is
33 more tokens on the same axis. That is a claim worth measuring rather than asserting, because
every protein-only metric in this file is dominated by the L² protein block and would barely
move if the ligand ended up in solvent.

Target: **PDB 1FKG**, FKBP12 (107 aa) with the synthetic ligand **SB3**, `examples/fkg_ligand.yaml`.
The token axis runs **140** (107 residues + 33 SB3 heavy atoms), which buckets to 160 — a
different rung from the protein alone, which buckets to 128.

```bash
TT_VISIBLE_DEVICES=1 PYTHONPATH=$PWD:$PWD/scripts \
  python3 scripts/esmfold2_e2e_parity.py --fast --proteins examples/fkg_ligand.yaml \
    --seeds 0,1 --loops 3 --steps 100 --fixture_dir /tmp/fx_fkg_lig --out /tmp/cocrystal.json
```

| metric | 107 aa + SB3 (140 tokens) | 107 aa alone (107 tokens) | reading |
|---|---|---|---|
| `plddt_pcc` | 0.9992 | 0.9971 | per-residue confidence |
| `plddt_mae` | 0.0023 | 0.0071 | mean pLDDT 0.931 (tt) / 0.930 (ref) |
| `distogram_pcc` | 0.9993 | 0.9987 | |
| `distogram_rel_l2` | **0.050** | 0.077 | gated at 0.25 |
| `ptm` | 0.951 (tt) / 0.950 (ref) | 0.870 / 0.861 | |
| `kabsch_rmsd` | 0.550 Å | 0.579 A | tt-vs-ref |
| noise floor | 0.588 Å | 0.636 A | reference/device own seed spread |
| within noise floor | yes (0.94x) | yes, 0.91x | |

The ligand-specific metrics, which the table above cannot see:

| | reference (torch fp32) | device (ttnn `--fast`) |
|---|---|---|
| closest ligand-protein contact | 2.78 Å | 2.82 Å |
| protein atoms within 4.5 Å of the ligand | 54 | 52 |
| ligand RMSD in the reference's protein frame | — | **0.89 Å** |

And against the deposited crystal structure, scored by `scripts/esmfold2_ligand_pocket.py`:

| | protein CA RMSD | ligand heavy-atom RMSD | pocket recall |
|---|---|---|---|
| reference, seed 0 / 1 | 0.30 / 0.28 Å | 1.62 / 1.43 Å | 1.00 / 1.00 |
| device, seed 0 / 1 | 0.30 / 0.28 Å | **1.47 / 1.37 Å** | 1.00 / 0.91 |

Ligand RMSD is measured after superposing the shared protein CA atoms, so the ligand plays no
part in the fit it is then scored against; ligand atoms are matched by CCD atom name. Pocket
recall is the fraction of the 11 protein residues within 4.5 Å of SB3 in the crystal that are
also in contact in the prediction. Controls for that script: identical files give 0.000 Å and
recall 1.0, and displacing the deposited ligand 30 Å gives exactly 30.000 Å and recall 0.0.

Record: `docs/implementation-parity-data/esmfold2-cocrystal-1fkg.json` (all three runs and the
four pocket scores).

The CLI path was checked against the harness, since the harness builds its own input and a user
does not: `tt-bio predict examples/fkg_ligand.yaml --model esmfold2 --recycling_steps 3
--sampling_steps 100` folds in 14.7 s on one Wormhole card at pLDDT 0.9312 / pTM 0.9512 — the same
numbers to four decimals — reports `n_ligands: 1`, and its written CIF scores 0.297 Å protein CA,
1.466 Å ligand, pocket recall 1.00 against the crystal.

### Verdict

**Pass, and the ligand is in the right pocket.** Device and reference agree to the same
tolerances the protein-only legs report (pLDDT PCC 0.9992, distogram rel L2 0.050, coordinates
inside the reference's own seed spread), and the placement metrics say the agreement is real
rather than an average over a mostly-protein structure: the device puts SB3 0.89 Å from where
the reference puts it, with the same 52-54 pocket contacts. Against the crystal the device pose
is 1.37-1.47 Å, marginally *better* than the torch reference's own 1.43-1.62 Å, which is seed
noise, not a device advantage.

The protein-only control is the useful comparison and it goes the other way: on the same protein
at 107 tokens, `plddt_pcc` is 0.9971 and `distogram_rel_l2` 0.077, both slightly *worse* than the
140-token cocrystal. Adding the ligand does not cost parity. It also raises confidence the way a
real binder should — mean pLDDT 0.889 without SB3, 0.931 with it.

Nothing about the device path needed changing. The blockers were three host-side spots in
tt-bio's own plumbing (a protein-only input reader, a `ProteinInput`-only SPI builder, and the
platform capability row), not the port.

### Nucleic acid chains

The same target plus a 2x12-mer DNA duplex (131 tokens) folds on device too, at one recycle and
20 steps: `distogram_pcc` 0.9986, `distogram_rel_l2` 0.069, `ptm` 0.796 (tt) / 0.791 (ref),
`plddt_pcc` 0.964. That is a path check, not an accuracy claim — the DNA sequence is arbitrary and
has no binding relationship to FKBP12, so the fold is genuinely low-confidence and the pLDDT
correlation is correspondingly noisy. It says DNA and RNA chains reach the device and track the
reference; it does not say ESMFold2 is good at protein-DNA complexes, which is upstream's question,
not the port's.

## Result — ESMFold2.1 and ESMFold2.1-Fast (the 2026-11-30 checkpoints), Blackhole (qb1 card 2)

Biohub published `biohub/ESMFold2.1` and `biohub/ESMFold2.1-Fast` on 2026-11-30. tt-bio serves
them as `esmfold2.1` and `esmfold2.1-fast`; `esmfold2` and `esmfold2-fast` keep the checkpoints
they have always had, so nothing already folded moves under its own model id.

### The architecture claim is measured, not taken from the card

The model card says only the confidence head was retrained. That is checked rather than trusted,
at the two revisions tt-bio pins (`scripts/hub_shard_tensor_diff.py`, which streams both
checkpoints' shards in lockstep and hashes each tensor without writing either to disk):

| pair | tensors compared | identical | differing |
|---|---:|---:|---|
| `ESMFold2@8f063b19` vs `ESMFold2.1@af73f4eb` | 1791 (shard 1) | 1695 | 96, every one `confidence_head.*` |
| `ESMFold2-Fast@dbe38976` vs `ESMFold2.1-Fast@7ccf7ba3` | 1237 | 1141 | 96, every one `confidence_head.*` |

Shards 2 to 6 of both pairs are byte-identical by their LFS sha256, and `model.safetensors.index.json`
is identical. The two configs differ in exactly one field, `structure_head.inference_num_steps`
(14 to 68), which no tt-bio entry point reads: every one of them passes the step count
explicitly. The two 2.1 confidence heads share 1 of their 97 tensors, so the Fast checkpoint got
its own retrain rather than a copy of the other's.

### Parity against the vendored torch reference, on the 2.1 weights

Same harness, same metrics and the same gate as the sections above: `distogram_rel_l2` fails the
leg above 0.25, and the Kabsch distance is read against the reference's own seed-to-seed floor
rather than against zero. qb1 card 2 (Blackhole), 3 seeds, `--steps 20 --loops 3`, normal
(non-`--fast`) lever set.

**ESMFold2.1** (48-block trunk):

| target | L | `plddt_pcc` | `distogram_rel_l2` | Kabsch cross | floor | cross/floor | pTM tt/ref | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| trp-cage | 20 | 0.9985 | 0.0219 | 0.586 Å | 0.600 Å | 0.98 | 0.323 / 0.329 | within noise floor |
| GB1 | 56 | 0.9987 | 0.0354 | 0.414 Å | 0.535 Å | 0.77 | 0.906 / 0.910 | within noise floor |
| ubiquitin | 76 | 0.9998 | 0.0245 | 1.119 Å | 1.265 Å | 0.88 | 0.906 / 0.905 | within noise floor |
| α-synuclein | 140 | 0.9701 | 0.0356 | 11.259 Å | 15.699 Å | 0.72 | 0.346 / 0.360 | within noise floor |

**ESMFold2.1-Fast** (24-block trunk):

| target | L | `plddt_pcc` | `distogram_rel_l2` | Kabsch cross | floor | cross/floor | pTM tt/ref | verdict |
|---|---:|---:|---:|---:|---:|---:|---|---|
| trp-cage | 20 | 0.9990 | 0.0401 | 0.500 Å | 0.584 Å | 0.86 | 0.374 / 0.363 | within noise floor |
| GB1 | 56 | 0.9998 | 0.0370 | 0.492 Å | 0.581 Å | 0.85 | 0.919 / 0.921 | within noise floor |
| ubiquitin | 76 | 0.9993 | 0.0375 | 1.309 Å | 1.282 Å | 1.02 | 0.901 / 0.902 | within noise floor |
| α-synuclein | 140 | 0.8383 | 0.0427 | 26.059 Å | 31.657 Å | 0.82 | 0.181 / 0.235 | within noise floor |

α-synuclein is the disordered target, added to the harness for this release. It is the one place
`plddt_pcc` drops out of the 0.99 band, and that is a property of the target rather than of the
port: on a protein with no ordered core the per-residue confidence is nearly flat, so a
correlation coefficient over it is dominated by whatever variance is left. The gated metric,
`distogram_rel_l2`, sits at 0.036 and 0.043, in the same band as the ordered targets, and the
coordinate spread stays inside the reference's own.

### `--fast`, on both 2.1 checkpoints

The `--fast` lever set is shared with ESMFold2 and is not a second code path, so what this checks
is that the shared levers behave the same on the 2.1 weights. They do. Same card, same seeds,
same three ordered targets:

| checkpoint | target | `plddt_pcc` | `distogram_rel_l2` | Kabsch cross | floor | cross/floor |
|---|---|---:|---:|---:|---:|---:|
| `esmfold2.1` | trp-cage | 0.9988 | 0.0621 | 0.567 Å | 0.530 Å | 1.07 |
| `esmfold2.1` | GB1 | 0.9996 | 0.0571 | 0.425 Å | 0.547 Å | 0.78 |
| `esmfold2.1` | ubiquitin | 0.9996 | 0.0552 | 1.151 Å | 1.362 Å | 0.85 |
| `esmfold2.1-fast` | trp-cage | 0.9977 | 0.0753 | 0.506 Å | 0.585 Å | 0.87 |
| `esmfold2.1-fast` | GB1 | 0.9990 | 0.0924 | 0.543 Å | 0.662 Å | 0.82 |
| `esmfold2.1-fast` | ubiquitin | 0.9987 | 0.0880 | 1.325 Å | 1.336 Å | 0.99 |

Every target is within the reference's own seed floor. `distogram_rel_l2` rises from the 0.02-0.04
band to 0.055-0.092, which is the lever set spending precision and is the same move it makes on
the 2.0 checkpoints; it stays far inside the 0.25 gate. The largest same-seed mean-pLDDT gap over
the six rows is 0.019.

### The structure is unchanged, and that is the strongest form of the claim

Folding 2.0 and 2.1 through the same harness on the same seeds gives the same structure. On
α-synuclein, `distogram_rel_l2` is 0.035596 for both `esmfold2` and `esmfold2.1` and 0.042737 for
both `esmfold2-fast` and `esmfold2.1-fast`; Kabsch cross is 11.2591 Å against 11.2592 Å and
26.0581 Å against 26.0586 Å. The confidence numbers move and nothing else does, which is what a
retrained confidence head on an otherwise identical checkpoint has to look like.

### What the retrained head actually changed

Reference side, so this is the checkpoint's behaviour and not the port's. Mean pLDDT over the
same three seeds, same harness, qb1 card 2, 2026-12-17, on three ordered targets and on
α-synuclein, which is disordered end to end. The disordered target alone misreads what happened,
so all four are here:

| target | L | ordered | `esmfold2` | `esmfold2.1` | change |
|---|---:|---|---:|---:|---:|
| trpcage | 20 | yes | 0.8197 | 0.8875 | **+0.068** |
| gb1 | 56 | yes | 0.8477 | 0.9254 | **+0.078** |
| ubiquitin | 76 | yes | 0.8028 | 0.9057 | **+0.103** |
| α-synuclein | 140 | no | 0.7897 | 0.7535 | **−0.036** |

| target | L | ordered | `esmfold2-fast` | `esmfold2.1-fast` | change |
|---|---:|---|---:|---:|---:|
| trpcage | 20 | yes | 0.7912 | 0.8995 | **+0.108** |
| gb1 | 56 | yes | 0.8387 | 0.9342 | **+0.096** |
| ubiquitin | 76 | yes | 0.8212 | 0.8974 | **+0.076** |
| α-synuclein | 140 | no | 0.4165 | 0.4341 | **+0.018** |

Both retrained heads raise ordered-target confidence, by 0.083 and 0.093 on average. The 2.1
recalibration is therefore a **separation**, not a shift downwards. Under 2.0 the 48-block model
scored ubiquitin, a well packed 76 aa fold, at 0.803 and a chain with no structure at all at
0.790: 0.013 apart, which is no signal. Under 2.1 the same two targets sit 0.152 apart. That is
the overconfidence the model card and Biohub/esm issue #434 describe, and it is the ordered half
of the comparison that makes it visible, not the disordered number by itself.

The 24-block pair separates as well, 0.405 to 0.463, but it had nothing to climb down from here:
it already read 0.42 on α-synuclein under 2.0, so its disordered number moves slightly up while
its ordered ones move up far more. A release note that reports the 48-block model's −0.036 as
"2.1 lowers confidence" would be wrong about both checkpoints. The two heads share 1 of their 97
tensors, so they are independent retrains and neither number predicts the other.

Four targets and three seeds are enough to establish the direction and not the magnitude. The
pLDDT values are reference-side and unaffected by the port; the device reproduces them to within
the same-seed gaps recorded in the parity tables above.

The device-vs-reference same-seed pLDDT gap on this target runs to 0.055 across the four
checkpoints, against reference seed spreads of 0.002 to 0.016, where the ordered targets sit at
0.0004 to 0.005. That is why the `esmfold2.1-disordered` gate leg grades at 0.08 and is a
gross-failure bar: a device that loaded the wrong confidence head would move this target by 0.036
and pass it. Which head a model id loads is pinned by the revision sha in `tt_bio/weights.py`,
not by this leg.

### How the 2.1 weights reach a user

Not as a 26 GB download. The published 2.1 repositories carry the whole ESMC-6B language model
alongside the folding trunk, 26.32 GB at the pinned revision, of which 29.7 MB is the only part
that differs from 2.0. So `esmfold2.1` is a DERIVED artifact in `tt_bio/weights.py`: the registry
fetches the pinned 2.0 snapshot it already has (1.35 GB), range-reads the 97 `confidence_head.*`
tensors out of the 2.1 repository (29.7 MB), and assembles the checkpoint locally
(`tt_bio/esmfold2_variant.py`). 1.38 GB instead of 26.32 GB, and the assembled file is verified
tensor by tensor against the reference state dict.


## Result — ESMFold2-Fast (L=20 to L=129), Blackhole (qb2 card 1), non-fast path

Same harness, same targets, same metrics, on the 24-block `biohub/ESMFold2-Fast`
checkpoint (sha256 `60ca19f2…`, no MSA encoder). Trunk depth is read from the
checkpoint config on both sides, so one script covers both released depths:

```bash
TT_VISIBLE_DEVICES=1 MKL_THREADING_LAYER=GNU PYTHONPATH=$PWD \
  python scripts/esmfold2_e2e_parity.py --checkpoint esmfold2-fast \
    --proteins trpcage,gb1,ubiquitin,lysozyme --seeds 0,1,2,3,4 \
    --out docs/implementation-parity-data/esmfold2-fast.json
```

| target | `plddt_pcc` | `plddt_mae` | `distogram_pcc` | `distogram_rel_l2` | `kabsch_rmsd` | noise floor | ratio |
|---|---|---|---|---|---|---|---|
| trp-cage, L20 | 0.9989 | 0.0061 | 0.9997 | 0.041 | 0.66 Å | 0.76 Å (device) | 0.88 |
| GB1, L56 | 0.9995 | 0.0017 | 0.9997 | 0.044 | 0.44 Å | 0.46 Å (device) | 0.96 |
| ubiquitin, L76 | 0.9976 | 0.0034 | 0.9995 | 0.048 | 1.46 Å | 1.25 Å (reference) | 1.17 |
| lysozyme, L129 | 0.9997 | 0.0008 | 0.9997 | 0.039 | 0.27 Å | 0.31 Å (device) | 0.86 |

Five sampler seeds per target on both backends. `kabsch_rmsd` is the mean over the 25
device-vs-reference pairs. The noise floor is the larger of the two self-consistency
means, and the bracket says which side set it: on three of four targets the device
samples spread wider than the reference's, so the floor is the device's own. The pass
band is that floor plus one standard deviation of the wider side, the same
`noise_floor_verdict` criterion every parity leg in this repo uses
(`scripts/pharma_parity.py`). Ubiquitin is the one ratio above 1.0, and it sits well
inside its band: 1.46 Å against 1.76 Å, because the reference's own seed-to-seed spread
on this target has a standard deviation of 0.51 Å.

Mean-plDDT agreement between the two backends on the same seed is 0.0045 (L20), 0.0024
(L56), 0.0029 (L76) and 0.0005 (L129). It does not grow with length over this range.

**Pass.** Every metric is at or better than the 48-block leg measured the same way
(`docs/implementation-parity-data/esmfold2.json`: `plddt_pcc` 0.995-0.999,
`distogram_pcc` 0.999, Kabsch inside the floor on 3 of 4 targets against 4 of 4 here).
The alignment-free distance-matrix metric leaves the floor on ubiquitin, the same
target and the same way it does on the 48-block leg, which is why the leg's verdict
reads the Kabsch floor and reports the distance-matrix count rather than gating on it.

## Result — ESMFold2-Fast at L=512, the size the perf page publishes

**Re-measured 2026-10-15 on acbce1322: the confidence gap below is closed.** Same command and
fixture, qb2, with the lever set `predict` folds under. The device reads mean plDDT 0.9225 and
0.9211 on seeds 0 and 1 where the reference reads 0.9231 and 0.9189, a same-seed gap of 0.0014
against the reference's own 0.0042 seed spread. `ptm` is 0.802 against 0.800, Kabsch 0.85 Å
inside a 1.05 Å floor, `distogram_rel_l2` 0.048. With no levers the gap is 0.0025, also inside
the spread. It closed somewhere in the ESMFold2 commits between 05327d6ce and acbce1322; that
range was not bisected. Running the 24-block trunk's pair state in fp32 now reads 0.0017, no
better than bf16, so the precision fix proposed below is not needed. The release gate grades
this every release: leg `esmfold2-fast-512-confidence` folds against a committed reference
(`ref-fixtures/esmfold2-fast/cdk2x2_512/`) and fails above a 0.005 gap. Record:
`docs/implementation-parity-data/esmfold2-fast-512aa.json`.

The rest of this section is the 2026-09-02 measurement (05327d6ce) and its investigation.

The L20-L129 leg above passes, so the leg was re-run at the fixture the public perf page
measures its ESMFold2-Fast cell on. Same harness, same checkpoint, same protocol the page's
own cell uses: 10 recycles, 100 requested sampler steps (68 executed after the sigma_max=256
clip), qb2 card 1, non-fast path.

```
  python scripts/esmfold2_e2e_parity.py --checkpoint esmfold2-fast \
    --proteins cdk2x2_512 --loops 10 --steps 100 --seeds 0,1
```

The length ladder below is the same line with `--proteins cdk2x2_128` and `cdk2x2_256`.
Records: `docs/implementation-parity-data/esmfold2-fast-{cdk2x2_256,cdk2x2_128}.json` (the
512aa record now holds the 2026-10-15 re-measure).

| metric | value | floor / band | verdict |
|---|---|---|---|
| `kabsch_rmsd` | 0.92 Å | 1.19 Å (device) | inside |
| `coord_dm_pcc` (1-pcc) | 0.00080 | 0.00108 (device) | inside |
| `distogram_pcc` | 0.9942 | — | — |
| `distogram_rel_l2` | 0.125 | 0.25 (gate bound) | inside |
| `plddt_pcc` | 0.9900 | — | — |
| `plddt_mae` | 0.0234 | — | — |
| mean plDDT, same seed | 0.8987 device / 0.9197 reference | 0.0043 (reference seed spread) | **outside, 4.9x** |

Geometry passes, confidence does not. The two backends place the same atoms: Kabsch and the
alignment-free distance-matrix metric both sit inside the device's own seed-to-seed floor, and
`distogram_rel_l2` is half the gate bound. But the device reads mean plDDT 0.8987 where the
reference reads 0.9197 on the same seed, a 0.0210 gap against a reference seed spread of 0.0043
and a device seed spread of 0.0003. That is 4.9x the wider of the two noise floors, so it is not
sampler variance. `ptm` moves the same way, 0.7679 device against 0.7980 reference.

**Floor, not a pass.** The 24-block port loses confidence, not structure, and only at length.

### What this settles about the perf page's 0.017

The page's ESMFold2-Fast cell carried an open note: its plDDT 0.8987 sat 0.017 below the three
NVIDIA folds' 0.9148-0.9155, where the ESMFold2 row's two sides agree to 0.0005. Two readings
were open, a difference in the NVIDIA stack (those cells ran `esm` 3.4.0 where the ESMFold2
row's ran 3.3.0) or a real port gap on the 24-block trunk.

It is the port. The vendored CPU fp32 torch reference, run here on the same fixture with the
same featurization and the same shared ttnn ESMC-6B hidden states, reads 0.9197. It lands 0.004
above the NVIDIA band where the device lands 0.016 below it, so an independent implementation on
our own box, with no `esm` release anywhere in the path, agrees with NVIDIA to within a quarter
of the disputed gap. Two independent references agreeing rules out the NVIDIA stack; the device
side is the odd one out.

The gap turns on with length, and the onset sits between L=256 and L=512. The L20-L129 leg
above uses four different monomers, so on its own it confounds length with target. The perf
page's own `cdk2x2_N` fixtures remove that: they are one CDK2 tandem construct truncated to a
length ladder, so N moves and the sequence family does not. Run at the same protocol on the
same box:

| `cdk2x2_N` | L=128 | L=256 | L=512 |
|---|---|---|---|
| same-seed mean-plDDT gap | target unusable | 0.0033 | **0.0210** |
| reference seed spread | 6.94 Å Kabsch | 0.0024 | 0.0043 |
| `plddt_pcc` | — | 0.9939 | 0.9900 |
| `distogram_rel_l2` | 0.365 | 0.045 | 0.125 |
| `ptm`, device vs reference | — | 0.9673 / 0.9683 | 0.7679 / 0.7980 |

L=128 is excluded on the reference's own evidence, not the device's: truncating CDK2 to 128
residues cuts the domain in half, and the reference folds it to a different structure on every
seed, 6.94 Å Kabsch between its own two seeds. Nothing can be measured against a reference that
does not converge. These fixtures were built to time folds at a given length, where sequence
content does not matter, so the short rungs are not automatically valid accuracy targets.

L=256 is a real target and the port tracks it: plDDT gap 0.0033 against a 0.0024 reference seed
spread, `ptm` agreeing to 0.001, `distogram_rel_l2` 0.045. Between there and L=512 the plDDT gap
grows 6x to 0.0210 and `ptm` opens from 0.001 to 0.030, while the coordinates stay inside the
noise floor.

The 48-block ESMFold2 row is the control that confines this to one checkpoint: on the same
512aa fixture, the same box and the same shared stack (ttnn ESMC-6B, featurization, diffusion
sampler), it reads 0.9285 against NVIDIA's 0.929, agreeing to 0.0005. So the shared
infrastructure is not what loses 0.021, and depth-wise error accumulation is not the mechanism
either: the checkpoint that diverges is the one with half as many trunk blocks.

`site/data/perf-512aa.json` therefore carried `parity_pending: true` on the ESMFold2-Fast row.
The structural claim the row makes is sound and now measured; the confidence number it prints
was 0.021 low against this repo's own reference, and that was a real defect, not a
measurement artefact.

### Where the 0.021 comes from

The gap is the folding trunk's pair state. Not the confidence head, not the sampled structure,
not the featurization.

The confidence head is host fp32 in the port except its own 4-block pair trunk, so the gap has
to enter through one of the head's inputs. Each input can be substituted with the reference's
value, and `scripts/esmfold2_e2e_parity.py` does exactly that on one device fold at cdk2x2_512,
seed 0 (`--conf_ab` plus `--trunk_probe`, `--z_sens`, `--x_swap_pdb`, `--inputs_swap`,
`--ref_z`). Device baseline 0.897708 on qb2 card 0:

| substituted input | probe | mean plDDT | move |
|---|---|---|---|
| nothing (baseline) | — | 0.897708 | — |
| the head's own pair trunk | ttnn -> reference fp32 | 0.897731 | +2.2e-5 |
| `s_inputs` + relpos + token bonds | reference values | 0.897647 | -6.1e-5 |
| `x_pred` | NVIDIA reference structure, 0.65 Å away | 0.897070 | -6.4e-4 |
| `z` | **reference trunk's own pair state** | **0.914742** | **+0.017034** |

Substituting `z` alone recovers 0.017 of the 0.024 gap and lands the device pipeline inside the
0.9148-0.9171 the three NVIDIA folds report. `ptm` moves 0.7560 -> 0.7822 against the
reference's 0.7980. The head itself is exact: on identical inputs the device's head and the
reference's head agree to 8e-6 (0.9147418 against 0.9147503).

The pair state differs by 12.1 % relative L2, and that is what ordinary bf16 arithmetic
accumulates to: one 24-block trunk pass on device sits 3.4 % from the same pass in host fp32,
and the recurrence runs four of them (`total_steps = num_loops + 1`), so the error adds
coherently rather than in quadrature. Trunk matmuls already run HiFi4 with
`fp32_dest_acc_en=True`, so the L-length triangle contraction is fp32-accumulated; what is left
is bf16 operand precision inside each block.

Two things make this specific to this checkpoint rather than to bf16 in general.

**The direction of the error matters far more than its size.** Perturbing `z` by the same 12.1 %
in a random direction costs 3.3e-4, 1/52 of what the port's own error costs. The port's error is
structured, not noise: the device's pair state is also uniformly ~5 % smaller than the
reference's across its whole distribution (rms 29.00 against 30.37, median 10.75 against 11.42,
p99 91.0 against 95.6).

**The 48-block checkpoint carries more pair error and does not lose confidence.** Its trunk sits
5.6 % from host fp32 per pass against the 24-block's 3.4 %, at both L=256 and L=512, yet its
plDDT agrees with its reference to 0.0005. Pair-state precision alone therefore cannot predict
the deficit; the two checkpoints' confidence heads read the same pair error differently. Their
coordinate sensitivities differ the same way: 0.5 Å of displacement costs the 24-block head
0.127 of plDDT and the 48-block head 0.024.

So there is no wrong formula here to correct. Closing the gap means running the 24-block trunk's
pair state at higher precision than bf16, which is a performance and memory change, not a bug
fix, and the 48-block checkpoint does not need it. (Superseded: see the 2026-10-15 re-measure
at the top of this section.)

Two measurement notes for anyone repeating this. ESMFold2's representative atom is CB, with CA
only as the glycine fallback (`compute_representative_atoms`); substituting CA for every residue
feeds the head a CA-CA distance map where it expects CB-CB and reads mean plDDT 0.65 on
reference structures that are fine. And a plDDT-versus-displacement slope measured on random
noise overstates the coordinate channel by more than an order of magnitude: it reads -0.127 at
0.5 Å, while a coherent alternative fold 2.8 Å away costs 0.018, because noise destroys local
geometry that a genuine refold preserves.
