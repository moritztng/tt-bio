# Releasing TT-Bio

A release is cut only from the exact commit that passes the host suite and every
on-device gate below, on both Blackhole and Wormhole (JapanFold serves on Wormhole).
Correctness checks are independent folds and run side by side, one per card, on as many
cards as you have; only the timed checks (`perf_regression.py`) need a card on an otherwise
quiet host. `scripts/gate_fanout.py` does both for you, see [Run the gate](#run-the-gate).

## What ships

The newest commit whose gate passed. A gate that passes is cut as it stands, even if newer
stagings landed on `main` while it ran: they are the next release, not a reason to restart this
one. `scripts/release_next.py` answers what to do next from `main`, the last tag and the gate
runs:

```bash
python3 scripts/release_next.py --gates ~/gates   # CUT <sha> | GATE <sha> | WAIT | FIX | NOTHING
```

A candidate is any gated commit after the last tag, on `main` or on a release branch carrying a
gate fix. Never re-cut a candidate because `main` moved: from 2026-10-10 to 10-12 that habit
started 13 gates on successive heads and shipped none of them. Aim for a release at least every
48 hours.

A failed gate is fixed forward, not replaced. List the fix commits in the gate's directory, one
per line, oldest first (`#` starts a comment):

```bash
echo '37f7c681f  # ESMFold2 parity harness OOM on Wormhole' >> ~/gates/rel-2d65d109f/FIXES
```

The train then gates the failed commit with each fix's own change applied on top, pushed as
`rel-cand/<sha9>`. Only the legs that failed and the legs whose files a fix touched run again, so a
harness fix costs a few legs instead of a full gate. Gating `main`'s newer head instead reuses
almost nothing: nearly every staging edits a module that every leg imports
(`tt_bio/tenstorrent.py`), and on 2026-10-12 the gate on 2d65d109f reused 0 of 240 legs from the
gate on 948ac4600 an hour older. A failed gate with no FIXES stays the candidate for 12 hours
after its verdict (or after FIXES last changed); after that the train gates `main`'s head.

A failure that is not a regression is waived in the same directory, one leg per line with the
reason (a line without one waives nothing):

```bash
echo 'ladder:nesso1 wh  # DUAL_NOC superseded by <lever> on WH; perf leg +51 % vs 0.15.1' >> ~/gates/rel-2d65d109f/WAIVE
```

A waived ladder leg is re-recorded with the drift; any other waived leg stops blocking, and the
waivers are written into the train's release record. FIXES and WAIVE both live in the frozen gate's
directory and cover every candidate fixed forward from it. The train's `FIX` line in
`state/rel-train/cron.log` names the failed legs and both paths.

A leg that failed on its card rather than the code (a card left dirty, two legs racing) needs
neither: run it again on the same commit with `gate_fanout.py --legs '<leg>' --arch <arch>` into a
new `--out`. A pass there is filed under the same ledger key, and the train counts it.

`scripts/release_train.py` does all of this unattended and runs from cron. On CUT it cuts the
release (see [Cut the release](#cut-the-release)); on GATE, given `--gate-config` with
`gate_fanout.py`'s `--hosts`, `--workers` and `--timed`, it starts the gate on the candidate:
the fixed-forward commit when a failed gate lists FIXES, else `main`'s head. Each leg records the
files its Python read, and a leg whose files a commit did not touch keeps its earlier PASS (the
module docstring of `gate_fanout.py`, READS). C++ kernels are read by the JIT, not by Python, so
any change to a non-Python file still reruns every leg.

Anything committed for a release (re-recorded baselines and records, gate fixes, a hotfix the
gate forced) goes back to `main` as soon as the tag is cut. Otherwise the next gate on `main`
owes every baseline again: 0.15.1's branch held 44 such commits and `main`'s next gate read 11
size ladders OWED.

## Run the gate

`scripts/gate_fanout.py` runs every gate below as independent legs (each parity leg, each
`release_gate.py` arm, the size ladder and capacity gate per model, UX per model, pytest in
shards, the BindCraft 2 wheel check, plus the card-free legs) once per architecture, on any free
card of that architecture, each under the card's own `flock`, longest legs first. It writes one
`VERDICT.md` with a row per leg and a column per architecture.

Each size ladder runs as up to four legs by rung group (`ladder:<model>@256-768`, `@896-1024`,
`@1152-1280`, `@1408-1536`), so the longest ladder no longer sets the gate's wall clock. The first
group keeps 256, 512 and 768 together because the exponent check reads those intervals. A group leg
only goes to a card whose ladder walks one of its rungs: on Blackhole the top groups need a p150a.
Select a whole ladder with `--legs 'ladder:opendde@*'`. A tree whose `release_gate.py` predates
`--size-ladder-part` runs one ladder leg per model, as before.

`opendde-v2` is on the size ladder on the Wormhole Galaxy only, the one board that serves it and
carries its weights (`SIZE_LADDER_CARD_ONLY` in `release_gate.py`). A WH host without the weights
fails the leg rather than skipping it.

```bash
PYTHONPATH="$PWD" python3 scripts/gate_fanout.py --sha <commit> --hosts hosts.json \
    --workers qb1:0,qb1:1,qb1:2,qb1:3,g114:4,g114:5,g114:6,g114:7 \
    --timed qb1:3,g114:7 --out ~/gates/gate-<sha9>
```

`hosts.json` says, per host, how to reach it, its architecture and card type, the interpreter
(the wheel's venv, see below), the card lock path and the environment the legs need
(`ESM_ROOT`, `AF2IG_PARAMS`, `OF3_CKPT`, `OPENDDE_DOCKQ_PYTHON`, ...); the module docstring has
the format. The runner builds its own tree at exactly `<commit>` on every host and never moves
a shared checkout. Every host installs one package set: the one this commit was gated with, or
else the one the last commit with the same `pyproject.toml` dependencies was gated with (both kept
in `<ledger>/pins/`). Only a dependency change resolves from PyPI again, on the first host in
`--workers`, and the others install exactly that set. Without this a PyPI patch release between two
preps moves every leg's key: beartype 0.23.1 on 2026-10-11 would have rerun the whole Wormhole half
of 0.15.0. The runner refuses to start if two hosts of one architecture still differ. Run it
detached; re-running the same command resumes, because every passed leg is in the ledger.

A leg whose ssh connection drops (exit 255 with ssh's own error) is run again once the host
answers; it is never recorded as a failure. The rerun first ends the attempt it replaces, which
the host may still be running, so a leg never runs twice. A result fetch that times out is
retried the same way. A leg that hits a full disk on its host waits and runs again (up to an
hour). A pool leg that stops because a fold timed out and its card reset was refused runs once
more, since the pool probes every chip before handing it out; on a named qb card that stop is the
result, because reopening the card can hard-reset the host. A leg that finds another process
on its card (the device lease refuses the open) runs again up to three times: nothing of the tree
was measured. Two legs that write the same results directory, such as a model and its `--fast`
arm, never run at the same time on one host. A capacity leg passes when every cell it fails is a
size-guard refusal that `docs/capacity_gate_baseline.json` records for that card type
(OpenDDE on Blackhole is capped at 1024 tokens, so its 1536 cell is refused every run); any
other failing cell fails the leg.

**Reuse, never redo.** Each leg result is keyed by the content of every tracked file except
Markdown and pyproject's version line, the interpreter's installed packages, the card type, and
the leg's exact command. A leg whose key already passed is not run again and the verdict names
the run it reused. Recorded measurements (`perf/**.txt` files with a `RECORDED-AT:` line) are
not part of the key either, so re-recording them in the release commit reuses everything (see
"abb3 records" below). The card-free legs always run. The gate baselines
(`docs/size_ladder_baseline*`, `docs/perf_baselines.json`, `docs/capacity_gate_baseline.json`)
key only the legs that compare against them, so re-recording the size ladder reruns the ladder
legs and nothing else. Likewise a `tests/test_*.py` file that no Python file outside `tests/` loads keys
only the pytest legs, so a test fix does not rerun the folds; a test a gate script loads (such as
`tests/test_structure.py`) stays in the code key. The gate's own runner (`gate_fanout.py`,
`release_next.py`, `flock_first.sh`, `gate_host_prep.sh`, `splice_ladder_fragments.py` and
their tests) decides where and when a leg runs, not what it computes, so a fix to it is not
part of the key either. So a docs-only commit, or the release commit's version bump and
re-recordings, costs nothing, and a grade-time crossmodel or suite run done through
`gate_fanout.py --legs 'rg:*'` on the same wheel venv counts for the release. Any change to code,
tests, data, fixtures, packages or card type is a new key and runs fresh. `--legs` also takes
`!glob` to leave legs out.

**More cards mid-gate.** A gate cannot take new cards once it runs, but a second runner can join
it: start `gate_fanout.py` again at the same `--sha` and `--ledger` with only the new cards in
`--workers` and its own `--out`. Every card leg runs under a claim file in the ledger, so each
runner skips what the other holds, takes the leg's row as REUSED when it lands, and runs it itself
if the holder stops without a pass. Both write a full verdict. A claim left by a dead runner on the
same host is dropped; one left by a dead runner on another host has to be deleted by hand
(`<ledger>/<key>.claim`). Runners from before 2026-10-10 do not claim, so a joiner beside one runs
legs twice. A host whose card reproduces another card type's results exactly can set
`key_card_type` in hosts.json and file its results under that type (qb2's p300c keys as p150a:
its digests equal p150a seed for seed). It can then serve the same gate as qb1, but it may not run
timed legs, which measure the card itself.

**Baselines a new lever owes.** A census lever that lands without a size-ladder row fails every
ladder leg at every rung. The runner reads that from the baseline when it plans, so such a leg
reports OWED without folding (`--dry-run` shows it). Record the missing levers on every card
type, one fold per rung, refused unless every other lever still matches:

```bash
python3 scripts/gate_fanout.py --sha <commit> ... --legs 'record:*' \
    --record-lever SDPA_FUSED_PADDED --out ~/gates/record-<sha9>
```

Each model gets one record leg per card type among `--workers` (`record:<model>@<card_type>`), so
give the record gate a worker of every card type the ladder runs on (p150a, p300c, Wormhole).
The fragments land in `<out>/recorded/<card_type>/<model>.json`; splice them into the release
commit with `python3 scripts/splice_ladder_fragments.py <out>/recorded`, which takes only the
recorded card type's entry (a plain copy would undo any other card type's re-record since). Only
that model's ladder legs on that architecture then rerun: a ladder leg's key holds just the rows
its own card types read, so Wormhole rows leave the Blackhole legs reused, and so is every other leg. A model whose splice is refused (something besides the new lever
moved, e.g. a guard's decline reason) needs a full re-record of its own fragment: add
`--record-full <model>` and that model's record leg re-records every rung instead.

**Ladder drift.** A staging that adds a lever makes it start firing on some rungs, and the size
ladder then fails with "size-ladder drift". When that is a gate's only failure (a lever started
firing, declines on a new clause, or resolves differently; never a lever that went dark, partial
darkness, an unmeasured rung or a crash), the train re-records those models on the same commit
(`--legs 'record:*' --record-full <models>`, into `~/gates/rec-<sha9>`), and once that passes it
cuts the commit with the spliced fragments in the release commit. It refuses to cut while a fragment carries more `TODO` exemption reasons than the same file at the gated commit, and prints the recorded fragments to fill. Parity, capacity and perf are
what judge the new lever; the ladder records where it fires. Anything else in the gate failing
leaves it a FIX, with one exception: a ladder leg the card failed (a hang, a dead card) whose model
drifted on another arch is already in the record set, so the record run starts alongside that
leg's rerun and the cut waits for both.

**abb3 records.** `perf/abb3_port/model_gate_qb1c3.txt` and `step_gate_default_qb1c3.txt` go
stale whenever their scripts' import closure moves, and `tests/test_recorded_claims.py` then fails
the release commit. The train's gate config carries `--record-abb3`, so nobody re-records them by
hand: its `record:abb3` leg runs both gates
on a p300c card, checks every ok/FAIL and gradient row, the losses (within 2e-4), the taped
parameter count, the DRAM peak and the `--micro 8` OOM against the committed records, and on a
match writes both files with `RECORDED-AT` at the gate's commit to `<out>/abb3/`, and the train puts
them in the release commit (by hand: `cp -r <out>/abb3/perf .`). With the flag the pytest legs leave
the staleness test to that leg. Any difference fails the leg and names the rows that moved.

**Duplicates.** The parity gate runs `release_gate.py`'s boltzgen, opendde-abag, capacity,
nesso1 and rf3-1024aa arms in-process with the same arguments and adds a drift check, so the
runner does not run those five arms a second time.

## Prerequisites

- Python 3.10 or 3.12 with the project and test dependencies installed
- A supported Tenstorrent card with the matching driver and TT-NN runtime
- Model checkpoints already cached or reachable
- `ESM_ROOT` pointing to an upstream `evolutionaryscale/esm` checkout
- ColabFold access or a cached A3M for `examples/prot.yaml`

## Required gates

Run from the repository root, and run them with the interpreter that carries the
**pinned** TT-NN, not whatever the gate host's system `python3` happens to have.
`pyproject.toml` pins an exact `ttnn==` version and that is what a user gets from
`pip install tt-bio`; a gate run against a different TT-NN certifies a runtime
nobody ships. The difference is not cosmetic: on a boltz2 no-MSA target, ttnn
0.67.4 and 0.68.0 disagree by several angstrom of Kabsch RMSD on identical code
(see the note in `docs/implementation-parity-data/boltz2-9ncy.json`), which reads
as a parity regression that is not one.

All three gates now check this themselves and refuse before they open a card: the
interpreter has to satisfy every requirement in `pyproject.toml`, versions included,
not just TT-NN. That check exists because a gate host missing one declared package
does not report a missing package, it reports the model that needed it as FAIL. On
2026-08-23 the 0.6.7 UX gate called `rf3` broken when the host env was simply missing
`toolz`, declared the day before, and it took a full gate run to find out. If a gate
refuses here, install what it names rather than working around it:

```bash
python3 -c "import importlib.metadata as m; print(m.version('ttnn'))"   # must equal the pyproject pin
```

The surest way is to build the release artifacts first and run every gate from the
venv you installed the wheel into, with `PYTHONPATH="$PWD"` so the tree under test
stays the repository. `scripts/gate_host_prep.sh <root> <sha>` does exactly that on a gate host
(`gate_fanout.py` runs it for you): it builds the commit's wheel with plain PyPI (no extra index,
so torch is the build a user gets), installs it with `[tenstorrent,test]` into
`<root>/venv-<sha12>`, and builds `<root>/venv312-<sha12>` on Python 3.12 with BindCraft 2
installed after the wheel, which pytest and the BindCraft 2 leg need. By hand:

```bash
python3 -m build && python3 -m venv ~/scratch/relvenv
~/scratch/relvenv/bin/pip install "$(echo dist/tt_bio-*.whl)[tenstorrent,test]"
PYTHONPATH="$PWD" ~/scratch/relvenv/bin/python3 scripts/full_parity_gate.py ...
```

BindCraft 2 goes in as a second install because one resolve of both is unsatisfiable: its jax
needs numpy >= 2 and ttnn pins numpy < 2. That is also the order a user installs them in.

Keep that venv off `/tmp`. A gate chain runs for hours and a box can reboot under it:
on 2026-09-17 qb2 rebooted mid-gate, `/tmp` went with it, and the next three arms
each exited 127 in the same second and wrote a DONE marker over an empty gate.

`full_parity_gate.py`, `perf_regression.py` and `ux_regression.py` all spawn their
folds and scorers as `sys.executable`, so the choice propagates to every leg.

The three af2ig legs need their checkpoint named. Point `AF2IG_PARAMS` at the
`params_model_1_ptm.npz` file (or the directory holding it) before running the gate:
without it the legs resolve the cache root, find nothing, and report `checkpoint
absent` as a GAP. That is not a failure and it is not a pass either -- it means the
leg never ran, which reads the same as a leg that ran and had nothing to say. Check
the log rather than the verdict for any leg you expected to open a card.

### The gate host on qb2 (Blackhole p300c)

0.9.0 was gated here, so this is the current recipe. Every path below was reconstructed from
scratch that pass; none of it is discoverable from the gate output.

```bash
ESM_ROOT=/home/ttuser/esm                                        # the ESMC embedding-parity leg
AF2IG_PARAMS=/home/ttuser/.boltz/af2/params/params_model_1_ptm.npz
OF3_CKPT=/home/ttuser/.boltz/of3-p2-155k.pt
OPENDDE_DOCKQ_PYTHON=/home/ttuser/.coworker/dockq-venv/bin/python # opendde-abag ERRORs without it
```

Write `--workers localhost:0,localhost:1`, never `pc:0`. `pc` is an ssh alias that exists in the
orchestrator's config and not in qb2's, so the gate would ssh to nothing and every device leg would
exit 255 in 0 s while the in-process legs passed. The preflight catches it, but only if you read it.

**Never card 2.** qb2 has four chips on two boards. Cards 0 and 1 run the booth demo and are
used only when it lends them; card 3 is a release card ahead of grading. A `tt-smi -r` on any card
takes its whole board pair down rather than that chip, so the capacity legs run with
`--no-card-reset`, and no wedge-risk arm runs on qb2 at all. In `gate_fanout.py`'s hosts file qb2
keys as p150a (`key_card_type`), so its correctness legs serve the same gate as qb1's.

The perf arm is timed: an arm of your own gate running beside it is a co-tenant like any other, so
run it with nothing else of the gate on the host (`gate_fanout.py` does this for `--timed` cards).
The parity, capacity and size-ladder arms are correctness checks and may run on sibling cards, but
the ladder also times its rungs, and its small rungs are mostly host work. A fold sizes its thread
pools to every core unless capped, so three ladder folds on qb2 oversubscribed its 16 cores and
boltz2's 256 aa rung read 12.9 s against 4.2 s timed alone (1024 aa held at 0.97x). Every ladder and
record leg therefore runs at a fixed share of its host, set in hosts.json as
`"args": {"ladder": ["--host-threads", "N"], "record": ["--host-threads", "N"]}`: cores divided by
the cards the gate runs there (qb1 32/4 = 8, qb2 16/3 = 5, Galaxy 2). The other legs on that host
fold beside it, so the host's `env` carries the same share in `OMP_NUM_THREADS`, `MKL_NUM_THREADS`,
`OPENBLAS_NUM_THREADS` and `NUMEXPR_NUM_THREADS`, and every leg's folds stay inside it. The cap is stamped into each
recorded fragment, and a ladder leg run at another cap than its baseline fails with "re-record at
this cap" instead of scoring the timings. Change a host's cap and you re-record its card type.
`gate_fanout.py` reads each baseline's cap when it plans: a ladder leg goes only to a host whose
cap matches its card type's rows, and when no granted host matches it reads OWED with the
`--record-full` run that clears it, before anything folds.

A committed perf cell ages: qb1's dated from 0.6.x and failed boltz2-affinity and nesso1 on a
release that changed neither. So every host sets `"perf_against": "last"` in hosts.json and its
perf leg is an A/B: the newest release tag is measured on the same card in the same session, and
the commit is gated on those numbers rather than on the committed file. "last" moves with each
release, so nothing needs editing after a cut.

A perf leg that FAILs runs once more, and the two attempts are judged per model: the leg fails if a
model regressed in both, or if the last attempt failed to measure a model or had no baseline for it.
A model that regressed in only one attempt is listed under FLAPPED in VERDICT.md with both deltas.
If either table cannot be read, the last attempt's own verdict stands.

The clock sets the fold time on this part. `fold_s = 2.901 + 15355 / AICLK_MHz` on the 512 aa cell,
so the same tree reads 21.90 s at 800 MHz and 17.34 s at ~1063. An idle card reports 800 because the
governor has not ramped; sample the clock DURING a fold, not before, and record it beside any number
you publish. `perf_regression.py` samples it during every measurement and refuses to seed a baseline
from a chip whose clock never reached its busy floor: 1200 MHz on Blackhole, 950 on a Wormhole Galaxy
chip (which runs at 1000).

### The gate interpreter on the WH Galaxy

A release never waits on our own experiments. Gate legs queue at prio 0 in a Galaxy pool, ahead
of every grading job, and on a card shared through its `flock` (qb1, qb2) the host sets
`"first": true`: each leg then waits through `scripts/flock_first.sh`, which pauses the other
waiters on that card (never the job holding it) and resumes them a few minutes after the gate's
last leg there, also when a leg is killed. Another gate's wait is never paused, so two gates on one card queue in order.
A leg still waits for the job already running on its card.

When a row has been given a box's cards for a deadline, set `"yield": true` on that host instead of
taking the cards out of `--workers`: a leg then starts on a card only if it is expected to end before
the card's next booked window (`perf/spd/book.py list`), and the gate fills the gaps between windows.

On an SPD pool Galaxy (`.114`, `.107`) use the same `gate_host_prep.sh` venvs as any other host,
under a root of your own (`~/spd/<row>`), and give the legs a private lease dir, `XDG_CACHE_HOME`,
`TT_METAL_CACHE` and `MPLCONFIGDIR` so nothing collides with the JapanFold agent's. The pool's chip
ids are UMD ids and its locks are `~/spd/locks/chip<N>.lock`. Grant the gate pool slots rather
than chips: with `"pool": {"queue": "~/spd/pool/queue", "prio": 0, "row": "<row>"}` in hosts.json,
`--workers g114:pool,g114:pool,g114:pool,g114:pool` keeps at most four legs queued or running
there, each as one job file the pool starts on an idle healthy chip. Stopping the runner (SIGINT)
takes back the jobs that have not started. A Galaxy booked out of the pool (`~/spd/galaxy/LEND-AT`)
or with its pool paused takes no leg whose budget runs into the lend, and a leg it queued before the
lend was booked is taken back and run by another worker, so grant slots on more than one Galaxy.
The host has no C compiler, so put a DockQ wheel built elsewhere at `<root>/prereq/`.
The Galaxies have no route to `api.colabfold.com`, so every MSA-search leg there (the rg folds,
parity opendde-abag) dies on its first request. Copy a `msa/` directory from a fresh search on a
host that does reach it (a gate tree's `msa/`, which holds the paired files for 1ahw too) and set
`RELEASE_GATE_MSA_DIR` to it in the host's hosts.json `env`; `release_gate.py` refuses to start
if it misses a chain. The pxdesign checkpoint is in the agent's `~/japanfold/cache/weights/`.

With `"perf_against": "last"` (the train's hosts) Wormhole is an A/B like every other host. Without
it, Wormhole perf is gated against the `tt-galaxy-wh-l` cells for GWH02 (.114), seeded from v0.15.1's
gate on a lent pool chip under sibling load; another perf run on that box the same day read up to 42 %
faster on some models, so that comparison catches a large slowdown only. A perf leg on a card type or machine with no
cells at all records the run as the first baseline and reads SEEDED (no reference, so no regression):
commit `<out>/seeded/<arch>/perf_baselines.json` with the release, and the next gate on that machine
compares against it.

The older recipe below is for GWH02, the production Galaxy, and is kept for it.

`japanfold-ssh` (GWH02) has exactly one tt-bio env, `/home/cust-team/mthuening/tt-bio/env`, and
that env serves JapanFold. It stays on the versions prod ships, so it fails the preflight above
against main's `transformers>=5.5.0` / `huggingface_hub>=1.5.0` floors and no gate will run on it.
Do not pip into it.

Use `/home/cust-team/mthuening/gatevenv` instead. It is built empty from prod's own 3.10.19 and
inherits prod's torch and TT-NN by appending prod's `site-packages` to `sys.path`, so the venv's
own packages win and prod's tree is never written:

```bash
PROD=/home/cust-team/mthuening/tt-bio/env/lib/python3.10/site-packages
GV=/home/cust-team/mthuening/gatevenv
/home/cust-team/.local/bin/python3.10 -m venv $GV
printf 'import sys; _p="%s"; _p in sys.path or sys.path.append(_p)\n' "$PROD" \
    > $GV/lib/python3.10/site-packages/zzz-prod-inherit.pth
$GV/bin/python -m pip install --no-deps 'transformers>=5.5.0,<6.0' \
    'huggingface_hub>=1.5.0,<2.0' 'tokenizers>=0.23.1,<0.24.0' 'click>=8.4.2,<9' \
    'hf-xet>=1.5.2,<2.0.0' httpx httpcore h11 anyio sniffio typer shellingham
```

`--system-site-packages` does not work here. `~/.local/lib/python3.10/site-packages/zz-ttnn-path.pth`
does `sys.path.insert(0, <prod site-packages>)`, and a system-site venv processes the user site, so
prod's transformers 4.57.6 would shadow the venv's 5.x. `--no-deps` is what keeps the venv from
installing a second numpy on top of prod's 1.26.4; the list above is exactly the set prod's env
either lacks or carries below a floor transformers 5.x needs.

Run every gate there with `PYTHONPATH="$PWD"` from the checkout under test, and pick the card by
checking which chips are actually free rather than by which ones the pool config names:

```bash
for c in $(seq 0 31); do lsof /dev/tenstorrent/$c >/dev/null 2>&1 || printf '%s ' $c; done; echo
```

`AIAND_BIO_DEVICE_IDS` on GWH02 is `6-31` minus `18,25,26`, so 0-5 read like free loaner cards, and
they are not. Those ids are UMD logical ids and the `/dev/tenstorrent/N` node numbers are a
different numbering: with 23 prod workers up on that pool, the 23 held nodes measured
2026-09-08 were `0 3 4 5 6 7 8 9 11 12 13 14 15 22 23 24 25 26 27 28 29 30 31`, which includes
every "loaner" card and excludes six ids the pool does name. A gate that opens a chip a prod worker
already holds does not fail, it hangs in `futex_wait` on that chip's `CHIP_IN_USE` mutex, so this is
worth the one `lsof` loop before launching.

Keep the venv. It has since run the whole protenix-v2 size ladder (16 folds over six rungs) and the
rf3-1024aa accuracy leg, and prod still reads transformers 4.57.6 / huggingface_hub 0.36.2 with
JapanFold serving folds throughout. If the directory ever goes missing the recipe above rebuilds it
in one pip install, so treat the recipe as the artifact rather than the path.

The `[tenstorrent,test]` extras are not optional here. Without `tenstorrent` the venv has
no TT-NN at all, and the dependency preflight above counts a missing declared dependency
as a problem, so every gate refuses before it opens a card. `test` supplies pytest, which
is not a runtime dependency and so is absent from a plain wheel install.

```bash
# Pin the card. Much of the suite opens a device, and with TT_VISIBLE_DEVICES unset it
# takes the whole mesh, which collides with anything else running on the host -- so on a
# host that has cards, pytest refuses to start unpinned rather than guess.
TT_VISIBLE_DEVICES=0 python3 -m pytest -v --tb=short

# No card free? Set it empty and the device tests skip, so the rest of the suite is
# readable on its own. Same invocation on a machine with no TT hardware at all.
TT_VISIBLE_DEVICES= python3 -m pytest -v --tb=short

# Packaging guard — catches a dropped data file in the wheel/sdist before it
# ships to PyPI (the v0.3.3 bug class: protenix-v2/opendde/boltzgen crashed on
# a clean `pip install` because the package-data globs were missing). Card-free.
python3 scripts/packaging_smoke.py

# Card-free preflight — validates every leg's yaml / fixture+fingerprint / committed-JSON /
# target-id / MSA wiring in seconds. Run it first; it catches a misconfigured leg before a
# device turn is wasted on it. (It also runs automatically at the start of the gate below.)
python3 scripts/full_parity_gate.py --check

# When --check reports a leg "present but INCOMPLETE (reference CIFs missing)", the fetch it
# suggests only helps if those binaries are actually IN the release asset. The asset is a
# snapshot under the tag parity-fixtures-latest, and nothing refreshes it when new fixtures are
# harvested, so a leg added since the last cut has nothing to fetch. Two are in that state
# today: the 2026-07-27 asset carries no protenix-v1 tree at all, and for 9ncy only the staged
# MSAs, so protenix-v1-prot-msa and protenix-9ncy-msa report BLOCKED-REF-REGEN-NEEDED. They do
# NOT fail the gate. Closing one means harvesting its fp32 CPU references with
# scripts/pharma_harvest_ref_fixtures.py, then re-tarring and re-cutting the release per the
# recipe in the header of fetch_parity_fixtures.sh. Re-cut the asset whenever you harvest
# fixtures, or the next release repeats this.
scripts/fetch_parity_fixtures.sh   # restores the fixture binaries that ARE in the asset

TT_VISIBLE_DEVICES=0 ESM_ROOT=/path/to/esm OPENDDE_DOCKQ_PYTHON=/path/to/dockq_venv/bin/python \
  PYTHONPATH="$PWD" \
  python3 scripts/full_parity_gate.py --workers pc:0

# Name the interpreter for this one. The perf gate does not just need imports to
# work, its numbers move with the runtime: on qb1 the same tree reads 63-64 s on the
# release venv (ttnn 0.68.0, torch 2.13.0) and 51 s under the system python, a ~25%
# swing on the boltz2-affinity leg alone. Cells are seeded on the release venv, so a
# bare `python3` can hand you a 25% "regression" or "win" that is only the instrument.
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  ~/scratch/relvenv/bin/python3 scripts/perf_regression.py

# Size-generality arm: folds every structure model at 256/512/640/768/896/1024 aa,
# plus a model's own top rung where it reaches past that (rf3 also folds 1088)
# and fails if the fired/dark perf-lever set or the runtime scaling exponent
# drifted from docs/size_ladder_baseline.json plus docs/size_ladder_baseline.d/,
# read as one. A model whose guard refuses a rung records the refusal. A perf
# lever may not ship default-ON on the strength of one sequence length; re-record
# after an intentional size-affecting change with --size-ladder-record (once per
# card type — a card with no baseline fails loudly). See docs/size-generality.md.
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  python3 scripts/release_gate.py --model size-ladder

# Capacity arm: does every model still ALLOCATE and COMPLETE at 1536 tokens, at the
# MSA depth it is served with? Two tiers -- a one-block screen that catches an
# oversized shape in seconds, then the full pipeline with a stall detector. This
# is a capacity check and not a correctness one; it does not substitute for the
# accuracy gate above. See docs/model-bringup-checklist.md.
#
# RE-RUN IT WHENEVER A CEILING MOVES. tests/test_capacity_gate.py pins the
# ceiling table this run was measured against, so raising a ceiling fails that
# test until the gate has run at the new size and the baseline is re-recorded.
# That is the check that was missing when the ceilings went to 1024 and three
# models broke in traffic at 40-50%.
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  python3 scripts/capacity_gate.py

# On a multi-card host, --workers runs one model per card. The gate sets
# TT_VISIBLE_DEVICES and the card grant per leg itself, so do not pin it here:
#   PYTHONPATH="$PWD" python3 scripts/capacity_gate.py --workers pc:0,pc:1,pc:2,pc:3
# It refuses to start if any of those cards cannot dispatch, and it will not
# tt-smi reset a card while a sibling on the same host is in flight, because a
# reset takes the whole board pair down.
#
# Check the host's RAM before fanning out. A residency leg at this bar peaks at
# 10-24 GiB of HOST memory, so on a box with less than roughly 16 GiB per card
# concurrent legs OOM-kill each other and the gate records HOST_OOM for models
# that pass alone. Four of the roster's models already hit that wall one at a
# time on a 30 GB host.
#
# The run above measures but does not record. Add --record to fold the result
# into docs/capacity_gate_baseline.json, which is the file the ceiling test
# reads -- so after a ceiling moves, re-running alone does not clear the test,
# recording does. A full sweep at this bar takes hours and normally runs in
# stages, so --record-from <report.json> folds a stage that already finished
# into the baseline without spending its card time twice. It refuses a report
# measured at a different bar, since every bisect rung is one.
#
# Each cell records the ceiling table it was measured against, so a --models
# subset clears only the models it measured. After a ceiling moves, the whole
# roster is owed, not one model; the gate prints BASELINE STALE naming what is
# left, and so does the test.

TT_VISIBLE_DEVICES=0 OF3_CKPT=/path/to/of3-p2-155k.pt PYTHONPATH="$PWD" \
  python3 scripts/ux_regression.py
```

OpenFold3 and OpenBind are the two checkpoints tt-bio does not download, so the
accuracy, perf and UX gates need them on disk before they can run those legs.
OpenFold3 is a release-host prerequisite: set `OF3_CKPT` or place the file at
`~/.boltz/of3-p2-155k.pt`, and `ux_regression.py` refuses to start without it
rather than skipping the leg (see `docs/openfold3-port.md`). OpenBind is not a
prerequisite, so its UX leg is skipped with the reason printed on its own row and
again in the verdict line when the checkpoint is absent; fetch it per
`docs/weights.md` to gate it. `ux_regression.py` derives its gated set from the
`--model` choice lists in `tt_bio/main.py` and refuses to start if a shipped model
has no leg, so a new port cannot reach a tag with zero UX coverage.

The packaging guard (`scripts/packaging_smoke.py`) builds the wheel and sdist
from the current tree and asserts every non-`.py` data file under `tt_bio/`
ships in both artifacts and lands on disk after a clean `pip install --no-deps
--target` of the wheel. The expected file set is derived from the repo, so a
newly committed data file is automatically required to ship — no allowlist to
forget. It checks dependencies from both ends too: every name in
`[project.dependencies]` must survive into the wheel's `Requires-Dist`, and every
third-party module `tt_bio/` imports at module level must be declared in the
first place. An import nobody declared is consistent between pyproject and the
wheel and only crashes on someone else's machine, so it is read off the source.
A new import fails the gate until it is either declared or listed in the script's
`_UNDECLARED_OK` with the reason it needs no declaration. Pass `--fold` to also
install the wheel into a deps-inheriting venv and
run one protenix-v2 + one opendde + one boltzgen fold on a card, asserting each
gets past the missing-data-file gate. The card-free default is the required
pre-tag step; `--fold` is the deeper on-device confirmation.

The parity gate is `scripts/full_parity_gate.py` — the FULL
`docs/implementation-parity.md` story (every leg, every model/target, 5-seed
depth) as one command. It reuses the committed reference fixtures under
`docs/implementation-parity-data/ref-fixtures/` and only re-runs the device side
plus the comparison, so it finishes in well under an hour when references are
cached and cards are free. Fan it across every card that is up for parallelism:

```bash
python3 scripts/full_parity_gate.py --workers pc:0,qb1:0,qb1:1,qb2:0
```

Three guards can stop either gate before it folds anything:

* **Worker names.** Every host in `--workers` that is not this box is probed once over ssh before
  the first fold: reachable, actually a different machine, and carrying the card numbers you asked
  for. Run the gate *on* qb2 with `--workers qb2:2` and `qb2` is an ssh alias that box cannot
  resolve, so it would ssh to nothing and every device leg would exit 255 in 0s while the
  in-process legs passed — a FAIL after 47 minutes with no model run. Write `localhost:2` for cards
  on the box you are running on.
* **Card grant.** `TT_VISIBLE_DEVICES` is the set of cards the run may open. Ask `--workers` for
  a card outside it and the gate refuses in preflight rather than taking a card a sibling job
  holds. A release run leaves it unset, which means the whole box and is the unchanged path; the
  fan-out line above needs it unset. A leg that needs more cards than the grant is skipped as
  `SKIPPED-CARD-GRANT` and listed under `COVERAGE REDUCED`. **A release run must show zero of
  those**: a skipped leg is not coverage, and an all-skipped run reports `GATE INCONCLUSIVE`.
* **Load ceiling.** Both gates refuse to start when the 1-min loadavg is above 1.5x nproc, since
  the numbers would be noise and the gate's own fan-out on top of a loaded box is how a QuietBox
  stops answering. Wait for the box to settle, move hosts, or pass `--load-ceiling 0`.
  gate_fanout passes `--load-ceiling 0` on a pool host: the pool's chip queue bounds the fan-out
  there, and a busy Galaxy pool sits above the ceiling on its own load.

Each leg's reference fixture carries a `meta.json` pinning the reference
implementation, version, commit, and settings; the runner fingerprints that
meta and compares it to
`docs/implementation-parity-data/ref-fixture-fingerprints.json`. A match takes
the fast path (device-only); a mismatch means the model code, weights, or test
settings changed and the reference must be regenerated, so the leg is flagged
`BLOCKED-REF-REGEN-NEEDED` (the slow opt-in path — run
`scripts/pharma_harvest_ref_fixtures.py` to re-harvest it, then
`scripts/full_parity_gate.py --init-fingerprints` to refresh the index). The
runner never silently overwrites `docs/implementation-parity.md`: a leg that
reproduces within its recorded noise floor is marked `REPRODUCES`; a leg that
drifts outside the floor is flagged `DRIFT — investigate` and exits non-zero.

The gate also carries a **capacity** leg, which is about device memory rather
than accuracy. Every other leg compares numbers, so a change that grows the
footprint is invisible to it: the fold either still fits and the numbers match,
or it runs out of memory on a target the gate never folds. The capacity leg folds
the largest supported target (`examples/abag_pilot_expansion/9j4c_abag.yaml`,
1095 tokens) at 50 diffusion samples, measures the peak device DRAM, and fails if
it exceeds the budget or if the run writes fewer structures than it was asked
for. Set `RELEASE_GATE_CAPACITY_MAX_GIB` to gate a card with a different budget.

The **rf3-1024aa** leg is RF3's accuracy floor at a length a customer target actually has.
Every fold model here is otherwise scored on the same 117-residue target, and the defects that
hide at length are size-specific: a token axis that stops bucketing to 32, an L1 gate fitted at
512 aa, a fused-SDPA chunk that declines off-lattice. The leg folds 7EIP at 997 aa and gates the
device's CA-RMSD to the deposited crystal at 4.0 A against 1.9687 A measured. It gates the crystal
rather than X (device vs reference) on purpose: X moves when the reference cache is regenerated on
another backend, so a release would fail for the reference moving rather than for the port. X and
the reference's own crystal distance are reported alongside as evidence. One seed, one device
rollout, about 5 minutes. It needs the RF3 checkpoint (`tt-bio weights fetch rf3`), which
`--check` verifies card-free.

The **opendde-v2-dsdna** leg is OpenDDE v2's accuracy floor, and the only one it has. The
checkpoint is not public, so every other harness exempts the model and nothing graded the 5665
predict jobs a month it serves. The galaxies that serve it do carry the weights, so on that
hardware the leg folds PDB 1A3Q, the NF-kappa-B p52 homodimer on its kappaB site (2 x 285 aa plus
an 11 bp DNA duplex, 592 tokens), and gates CA-RMSD/TM to the deposited structure with the same
harness and the same floor the other fold legs use. It is also the only leg that folds protein
plus nucleic acid at the size users run: production jobs between 513 and 768 tokens were running
out of device memory on nucleic-acid inputs while every all-protein leg passed, so the chip is
opened with the trace region a serving worker leaves behind and a fold that cannot allocate is a
FAIL. On a tree without the checkpoint the leg SKIPs and says so; set `TT_BIO_OPENDDE_V2` and
`TT_BIO_OPENDDE_V2_CONFORMERS` (or stage both under `<cache>/opendde-v2/`) to run it:

```bash
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  python3 scripts/release_gate.py --model opendde-v2-dsdna
```

The **rfd3-fusion** arm gates two size-conditioned RFD3 diffusion levers by their decline
predicate rather than by a number. Both are bit-exact where they serve and both decline
silently: the atom attention's fused softmax needs the kernel to engage at the gathered key
width, and the pair Transition's split first projection needs its third L1 resident to leave
the chunk height alone. Both ship ON (`RFD3_SOFTMAX_PV_FUSED`, `RFD3_FC1_SPLIT_SILU`) since the
composed fold A/B measured 1.0671x at 685 tokens, and the arm forces them on for its own folds
anyway, because what rots here is the guard and not the default: the predicates decide where each
lever is bit-exact, and forcing keeps the arm reading the same thing if the default ever moves. A regression in one is silent either way, and no other leg can see it — the gate's own
rfd3 spec is a 120-token binder where both levers correctly serve zero. So the arm censuses two
designs at 4 timesteps and
asserts opposite things about them: 685 tokens (`perf/dsfix/fixtures/rfd3_R4.json`, the size the
perf page's RFD3 row quotes), where the expected serve and decline counts are exact integers
from `_rfd3_fusion_expected(steps)` and each lever's decline clauses pin the site as well as the
count, and the 40-token IAI motif scaffold, where both levers must serve zero. The small leg is
the accuracy half: a lever that starts firing outside the shapes it was proven bit-exact on
writes a wrong structure, not a slow one. It is also the fixture `scripts/perf_regression.py`
folds for rfd3, so zero served there is the proof that `docs/perf_baselines.json`'s rfd3 rows
still describe the code path they were recorded on. About 4 minutes; set
`RELEASE_GATE_RFD3_FUSION_TIMEOUT` to change the per-design timeout.

The **l1-budget** arm gates a part rather than a number. It and **batch-position** below
run in `release_gate.py`, not in the full gate, so a release runs both commands.
Every L1-edge budget in `tt_bio/tenstorrent.py` was fitted on a 130-core p150a, and `_apply_grid_thresholds`
keeps those values on any grid of 110 cores or more, so a P300's 110 cores ran budgets
fitted for 130 and a mid-size target died at program creation with an L1
circular-buffer clash (#11). No other leg could see it: they compare numbers, and a
part that dies before any kernel runs produces none. The leg runs the trimul chunk-width
arithmetic for every part class in `L1_BUDGET_PARTS` and folds the target from that
issue across the grid ladder the running part can express, checking that a clash can
always be narrowed out of and that the narrow path returns the same bytes as a run that
never clashed. **A part-specific resource figure entering `tenstorrent.py` gets a row in
`L1_BUDGET_PARTS` in the same commit** — the leg fails if a selectable grid has no row.
See `docs/part-l1-budgets.md` for the measured figures and their provenance.

The **batch-position** arm gates a job shape rather than a target. Every other leg
folds one target per process, so a result that depends on where a target sits in the
batch has nothing to differ from and none of them can see it. v0.6.4 shipped exactly
that: three byte-identical Boltz-2 affinity targets in one job scored 0.648724 /
0.722511 / 0.687149, because unseeded RDKit ETKDG redrew the ligand conformer on every
parse and the affinity checkpoint's lazy load advanced the RNG the first target's
diffusion drew from. The leg folds three identical targets plus one genuinely different
control in a single process and requires the three to agree exactly on the structure and
both affinity heads while the control does not. The control is what keeps the leg honest:
without it, a run where every fold collapsed to one constant would also pass.

**Both gate scripts must pass before a tag, and neither is a subset of the
other.** `full_parity_gate.py` is the parity gate of record: it owns the
multi-seed reference-fixture comparison for the models it has legs for.
`release_gate.py` owns the per-model ground-truth accuracy floors in its `MODELS`
dict (the table above) plus the `DEFAULT_ARMS` legs; the `l1-budget` and
`batch-position` arms exist ONLY in `release_gate.py` — skipping it ships those
checks not run at all. Do not read "parity gate of record" as "the only gate
that has to pass".

The two do not overlap awkwardly: the full gate runs the BoltzGen designability
and OpenDDE-abag DockQ legs by calling `release_gate`'s vetted `run_boltzgen` /
`run_opendde_abag` / `run_nesso1` / `run_capacity_all` / `run_rf3_1024aa`
**in-process**, capturing the real scRMSD, DockQ, scalar, DRAM and crystal-RMSD
numbers, so there is one implementation of each leg, not two.

Before a tag, check which command scores each shipped model rather than assuming
one covers everything: `grep -n <model> scripts/full_parity_gate.py
scripts/release_gate.py`. A model named in a gate's docstring but missing from its
leg list is not covered, and a leg that does not run reports no failure.

Nesso-1 is scored by `release_gate.py --model nesso1`, which needs no ccd.pkl setup:
`find_ccd` downloads the 413 MB file from the checkpoint repo on a miss, so `NESSO_CACHE`
is an override rather than a prerequisite. Run it standalone with:

```bash
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  python3 scripts/release_gate.py --model nesso1
```

### Gate behavior you can rely on

- **Resume is the default.** The gate reuses completed device folds and per-leg
  reports already in `--workdir`, so a run interrupted partway (a bounded shell,
  a lost connection) resumes where it stopped instead of re-folding everything.
  Use a fresh `--workdir` per release commit, or pass `--fresh`, for a clean
  from-scratch run.
- **No leg can hang forever.** Every device fold is bounded by `--fold-timeout`
  (default 2400 s); a fold that never produces `results.json` in that window
  (e.g. a flaky MSA server) is killed with a clear error. A fold that succeeds
  but hangs on shutdown is reaped once its `results.json` is written.
  The boltz2 affinity legs carry a higher floor of 7200 s
  (`Leg.min_fold_timeout`): their affinity trunk runs in fp32 on the host, so a
  co-tenanted host makes them slow rather than wrong — the wider window keeps
  that from reading as an ERROR.
- **Offline MSA fallback.** When the public ColabFold service is down or flaky,
  set `RELEASE_GATE_MSA_DIR` to a directory holding the cached
  `{sha256(sequence)[:16]}.a3m` files; the network-MSA legs then fold with
  `--msa_dir` and never touch the network. It must cover **every** chain of every
  MSA-dependent target you select, `examples/prot.yaml` and `examples/1ahw_abag.yaml`
  both, not just the single-chain fold legs. `release_gate.py` checks this up front and
  prints the exact files to seed; a dir seeded for one target only used to fail an hour
  in, as a missed accuracy floor. `RELEASE_GATE_FOLD_TIMEOUT` tunes the
  `release_gate.py` fold timeout for a slow host.

### Verdict semantics

| verdict | meaning | gate effect |
|---|---|---|
| `PASS` | diffusion leg: every metric within the measured bf16 envelope (§ below); other legs: metric within its threshold / recorded noise floor | pass |
| `PASS-caveated` | (legacy R/D/X only) gate metric passes; a documented secondary metric GAPs on a known bf16 floor | pass (equivalent to PASS for drift) |
| `GAP` | diffusion leg: a metric exceeds the bf16 envelope — a real residual to hunt; other legs: metric outside its floor | **fail** — unless it reproduces a committed `GAP-evidenced` |
| `GAP-evidenced` | a GAP proven to be a genuine bf16-backend floor, accepted in `docs/implementation-parity.md` (a committed verdict only) | a live GAP that matches it reproduces (pass) |
| `DRIFT` | live verdict does not reproduce the committed one and is not an improvement | **fail**; never silently overwrites the doc |
| `BLOCKED-REF-REGEN-NEEDED` | reference missing or its fingerprint changed — diffusion legs need `ref_fp32`+`ref_bf16` CPU references (`--regen-refs`) | not a failure — the slow opt-in regen path, reported separately; if EVERY leg is blocked the run prints `GATE INCONCLUSIVE` and exits nonzero |
| `ERROR` | the fold or scorer produced no report | **fail** |
| `NO-DATA` | a report with no comparable metric | drift check skipped; a live NO-DATA still fails |

### Integration-parity envelope — the correctness test (supersedes R/D/X)

The correctness question "is this port numerically right end-to-end" is answered by a
DETERMINISTIC shared-draws, measured-bf16-envelope integration test — NOT by the old R/D/X
same-backend self-consistency floor, which is unsound for that question (it compares independent
stochastic samples against a guessed self-spread floor, so it cannot separate a real backend bug
from ordinary sample-to-sample diffusion noise; a correct port could fail it and a subtle bug
could hide in it).

A diffusion model is a deterministic function of its input noise. So the test feeds byte-identical
noise (initial coords + every per-step eps) to three CLOSED-LOOP runs and compares their FINAL
structures with the same per-leg distance the leg already uses (CA/ligand Kabsch-RMSD,
pocket-lDDT, |Δ| for the affinity scalar):

- `device_bf16`    — tt-bio on Tenstorrent (the port under test)
- `reference_fp32` — tt-bio on CPU, `--no_kernels`, fp32 (ground truth)
- `reference_bf16` — tt-bio on CPU, `--no_kernels`, `TT_BIO_REF_BF16=1` (bf16 autocast)

All three are tt-bio's OWN torch path (CPU references via `--accelerator cpu --no_kernels`), so
they are the same code with a backend/dtype toggle. But shared draws do NOT hold from the single
`--seed` alone: the device (ttnn) trunk and the CPU (torch) trunk consume the global RNG
differently between that seed and the sampler, so the device would otherwise draw DIFFERENT
diffusion noise than the reference (measured 2026-07-23 — the device vs CPU initial noise diverged
completely). The gate therefore sets `TT_BIO_SHARED_DRAW_SEED` on all three runs, which re-seeds in
`AtomDiffusion.sample` immediately before the first `torch.randn` (covering the structure AND
affinity samplers); with it, device and reference draw byte-identical noise (verified bit-exact) so
the only difference between any two runs is arithmetic. `--regen-refs` and the device fold both set
it automatically; it is unset in production. Pass, per leg per metric `d(.,.)`:

    d(device_bf16, reference_fp32)  <=  d(reference_bf16, reference_fp32) * (1 + margin) + abs_floor

The device may differ from the fp32 reference by no more than a bf16 recomputation of the reference
differs from itself (plus a small honest residual for TT-bf16 vs torch-bf16 accumulation,
absorbed by `margin`). The floor is MEASURED per leg, not guessed. If the numerator blows well
past the envelope, that is an unambiguous bug signal — surfaced, never excused as "floor". Scorer:
`scripts/integration_envelope.py`; bf16 reference hook: `tt_bio/worker.py:_maybe_ref_bf16`.

This is the DEFAULT correctness criterion for every diffusion (structure/affinity) leg in
`full_parity_gate.py`. Per leg the gate folds the device once at the reference seed, reads the
leg's two cached CPU references under `<fixture>/ref_fp32/` and `<fixture>/ref_bf16/`, and scores
via `integration_envelope.py` through the one `finalize_leg` path (PASS iff every metric is within
the envelope; else GAP — a real residual to hunt). The CPU references are the cached fixture,
fingerprinted like the old ones, so only the device fold + scoring re-run per release. Generate or
regenerate them (2 CPU folds per leg, run serially — concurrent pure-torch CPU folds oversubscribe
the host) with:

```
# one leg (or drop --leg for every envelope leg); ~2 CPU folds/leg, slow but cached
PYTHONPATH="$PWD" python3 scripts/full_parity_gate.py --regen-refs --leg boltz2-affinity-fkbp12-nomsa
```

A leg whose `ref_fp32`/`ref_bf16` are absent (or whose fingerprint drifted) reports
`BLOCKED-REF-REGEN-NEEDED` and does not fail the gate — regenerate rather than trust a false pass.
If EVERY leg in a run is blocked this way, the gate prints `GATE INCONCLUSIVE` and exits
nonzero — zero scored legs is no evidence of parity.
The retired R/D/X floor stays available as an opt-in device self-consistency (`D`) DIAGNOSTIC via
`--legacy-rdx`; it is no longer a pass criterion. `--margin` overrides the envelope margin
(default 0.50, justified in `~/.coworker/state/tt-bio-integration-parity-gate.md §4`).

Landed: the scorer, the CPU bf16-reference hook (boltz2 + affinity path), the `--regen-refs`
reference generator, and the envelope verdict wired into `full_parity_gate.py:finalize_leg`. Proven
end-to-end on FKBP12 (no-MSA affinity, seed 0): `full_parity_gate.py --leg
boltz2-affinity-fkbp12-nomsa` folds the device (136 s) and returns `PASS` (all four metrics within
envelope; device-vs-fp32 affinity residual 0.0227 log10(IC50) vs a measured bf16 envelope of 0.0620,
ratio 0.37) with no manual intervention. See `docs/implementation-parity.md` for the head-to-head.
Remaining (CPU-bound, not a code gap): regenerate the cached CPU references for the rest of the leg
matrix — DHFR / trypsin / the MSA legs / Protenix-v2 HSA — so those legs score instead of blocking.
Gate of record: needs Moritz's OK before merge.

### Trusting a new or changed gate

**Any new gate-of-record script, or a significant change to one, must be dry-run
end-to-end on a real release candidate before it is trusted to gate a tag.** The
v0.3.3 release learned this the hard way: `full_parity_gate.py` was made the
parity gate of record and first exercised during the release itself, so a string
of harness/config bugs (leg-id mismatches, a live-vs-committed shape mismatch, no
resume, no network timeout, broken remote fan-out) surfaced one device turn at a
time — an all-day thrash with zero model-numerics problems. Run `--check` and a
one-leg `--dry-run`/fold smoke first; they catch that whole class in minutes.

The accuracy gate covers Boltz-2, ESMFold2, ESMFold2-fast, Protenix-v2,
OpenFold3, OpenDDE, RF3, OpenBind, BoltzGen designability, RFD3 designed-region
correctness, OpenDDE-abag antibody-antigen docking, Nesso-1 affinity scalars, and
ESMC-300m/600m reference parity. It folds 7ROA at production sampling settings,
parses every written mmCIF, and checks the confidence-selected structure against
these regression limits:

| model | maximum CA-RMSD | minimum TM-score |
|---|---:|---:|
| Boltz-2 | 3.0 Å | 0.75 |
| ESMFold2 | 8.0 Å | 0.40 |
| ESMFold2-fast | 4.5 Å | 0.60 |
| Protenix-v1 | 5.0 Å | 0.60 |
| Protenix-v2 | 6.0 Å | 0.50 |
| OpenFold3 | 3.5 Å | 0.70 |
| OpenDDE | 6.0 Å | 0.50 |
| RF3 | 3.0 Å | 0.75 |
| OpenBind | 3.5 Å | 0.70 |

Every predict leg is also scored on geometry, not just on that global fit. RMSD/TM
cannot see a broken backbone or overlapping atoms: OpenDDE shipped folds with 19
chain breaks and 9.5% of heavy atoms clashing for nine days in August 2026 while
this gate stayed green. So each delivered sample now goes through the same
`perf/wh-correctness/check_structure.py` bands the RFD3 leg uses, and a model fails
if any sample has a backbone gap over 5 Å, drops below 90% of CA-CA steps in the
3.60-4.10 Å band, or clashes on more than 2% of its heavy atoms. That clash budget
is deliberately looser than the 0.1% the checker applies to crystal structures:
correct predictions measure up to 0.56%, and the corruption this catches measures
9.5-25%.

ESMFold2's floor is loose because it is anchored to the **default single-sequence**
fold (measured 5.80 Å / TM 0.508 on Blackhole), not the MSA-on fold the old 4.0 Å /
0.65 came from. Needing an MSA on 7ROA is a model-quality property of that
checkpoint, not a port defect — its tight numerics live in `full_parity_gate.py`'s
esmfold2 leg. `scripts/release_gate.py:MODELS` is the source of truth for these
numbers; keep this table in sync with it.

BoltzGen passes when at least half of four generated binders refold within
2 Å scRMSD. RFD3 scores the mmCIF it delivers, not its featurizer input: over four
designs it needs a clean designed-region backbone in at least half of them, no
heavy-atom clashes beyond 6, a real sequence at the designed positions, and
byte-identical coordinates from a repeated seed in a fresh process. Every number is
computed over the designed residues only, because for a binder RFD3 merges them into
the target's own chain and a chain-level number passes by dilution.
ESMC passes at per-residue PCC ≥0.99 against upstream ESM. Nesso-1 predicts no
coordinates, so it is not in that table: it passes when the worst of its eleven output
scalars stays inside 5.0x upstream's own run-to-run spread and the device repeats agree to
1e-6. Floors live in `scripts/nesso1_port/device_parity.py`.

RF3 is gated a second time, at 997 aa. The table above scores every fold model on the
same 117-residue target, and the accuracy defects that hide at length are size-specific:
a token axis that stops bucketing to 32, an L1 gate fitted at 512 aa going dark above 640,
a fused-SDPA chunk that declines off-lattice. None of them touch 117 aa. The `rf3-1024aa`
leg folds the 7EIP anchor (997 residues, `scripts/rf3_port/size_ladder/7eip_997`) on the
device and requires the fold to sit within 4.0 Å CA-RMSD of the deposited structure over
the 966 modelled residues; measured 1.9687 Å. It gates that rather than device-vs-reference
error, which moves whenever the reference cache is regenerated on another backend. Reuses
`scripts/rf3_port/accuracy_cell.py` and the reference cache committed beside it, so the leg
computes no reference and needs no GPU — one device rollout, about 4 minutes. Run it alone
with:

```bash
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  python3 scripts/release_gate.py --model rf3-1024aa
```

OpenDDE-abag co-folds the 1AHW Fab + antigen complex and passes when the
confidence-selected complex scores global DockQ ≥0.50 against the experimental
1AHW structure (a floor that catches a gross mis-dock; the measured baseline is
0.863 best-confidence). DockQ is an eval-time requirement, not a project runtime
dep — set `OPENDDE_DOCKQ_PYTHON` to a venv with DockQ (==2.1.3) installed if the
gate venv does not carry it. The 1AHW implementation-parity detail stays in
`docs/implementation-parity.md`.

The performance gate measures warm throughput for every shipped architecture
— the fold models, the ESMC embed path, and all three design models
(BoltzGen via `tt-bio design --model boltzgen` on `examples/binder.yaml`,
RFD3 via `tt-bio design --model rfd3`, PXDesign via
`tt-bio design --model pxdesign`, each reported as designs/s) — and
compares each with the matching card-type baseline in
`docs/perf_baselines.json`. A slowdown beyond 15% fails.

"Every shipped architecture" is enforced, not aspirational: `perf_regression.py`
cross-checks its `SPECS` dict against every `*_MODELS` tuple in `tt_bio.main`
(the same lists each CLI `--model` choice is built from, discovered rather than
named so a new verb's tuple cannot slip past) before running anything, and
refuses to start if any shipped model has neither a `SPECS` entry nor a
documented `SPECS_EXEMPT` reason. This closes
the gap that let OpenDDE's antibody-antigen checkpoint (`opendde-abag`) ship a
>60x diffusion-precision slowdown in v0.3.3/v0.3.4 with zero perf coverage — it
shared its implementation class with the already-covered `opendde` entry, so a
per-model perf gap for an "already covered" model was invisible until a real
fold caught it days after release. Two models sharing one class (`opendde` /
`opendde-abag`, like `boltz2` / `boltz2-affinity` already did) now get
independent `SPECS` entries. Adding a new `--model` choice anywhere in
`tt_bio/main.py` and forgetting its perf entry is now a loud gate failure
naming the exact model, not a silent gap.

Update a baseline only for an intentional performance change:

```bash
TT_VISIBLE_DEVICES=0 PYTHONPATH="$PWD" \
  ~/scratch/relvenv/bin/python3 scripts/perf_regression.py --update-baseline --note "reason"
```

Seed a cell with the same release-venv interpreter that measures it. A cell written
under one runtime and judged under another compares two instruments, not two trees.

The UX gate also carries an **input-contracts** leg: the three OpenFold3 inputs
0.6.7 fixed, folded through the shipped CLI. A `cyclic: true` chain must be
refused rather than folded as a linear one, a YAML `msa:` pointing at the user's
own alignment must fold, and a CCD ligand's reference conformer must keep the
handedness its code names. Each has a card-free host test; none of the accuracy
legs folds these inputs, which is how all three reached a release. Diagnostic
opt-out is `--no-contracts`; a release run gates all three.

The UX gate checks CLI help, live progress phase ordering, strict output parsing,
and results or manifest shape for every user-facing architecture — the fold
models, ESMC embed, and both design models (BoltzGen via
`tt-bio design --model boltzgen`, whose progress is the pipeline's own stdout
stage stream under `--debug --log`, and RFD3 via `tt-bio design --model rfd3`).
BoltzGen therefore has full three-leg coverage: designability accuracy,
designs/s perf, and design UX plumbing.

Also run the documented supported-size and multi-card smoke cases for the target
hardware. Record hard limits in the changelog; do not infer OOM safety from the
small gate inputs.

If the public ColabFold service is unavailable, use the offline MSA fallback
described above: set `RELEASE_GATE_MSA_DIR` to a directory holding the previously
generated `{sha256(sequence)[:16]}.a3m` files and rerun. (Equivalently, for a
single leg, drop the a3m into the gate output's `msa/` directory, which is
`predict`'s default `msa_dir`.)

## Cut the release

`scripts/release_train.py` does these steps itself: it turns `[Unreleased]` into the version's
section, sets the version and the README install tag in one commit on the gated commit (and
refuses to tag if that commit changed gated code), pushes the tag, waits for PyPI and installs
the version into a fresh venv. By hand:

1. Add a dated changelog section with the measured accuracy, performance, UX,
   and supported-size results.
2. Set the version in `pyproject.toml` and update the README install tag.
3. Tag and push:

```bash
git tag vX.Y.Z
git push origin main --tags
```

The release workflow builds the wheel and source archive, verifies that the tag
matches the package version, checks both artifacts, publishes to PyPI, and
creates the GitHub release.
