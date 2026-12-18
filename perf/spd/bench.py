"""SPD speed harness: warm fold time on ONE chip, the serving path, AICLK sampled during the fold.

One process = one arm (a flag set) on one chip, over a list of inputs. Arms run in separate processes so no
arm can be handed another arm's compiled program or module-level state. Per input: one cold rep (first of
shape, compile) then N warm reps, each on its own seed. Every rep appends one JSON record to <out>/bench.jsonl.

    python perf/spd/bench.py --out RUN/exact --chip 3 --arm exact --inputs c730,l512 --warm 3
    python perf/spd/bench.py --out RUN/lpx   --chip 3 --arm lpx:TT_BIO_LPX=1 --inputs c730
    python perf/spd/bench.py --out RUN/fast  --chip 3 --arm fast:fast --inputs c730
    python perf/spd/bench.py --out RUN/of3   --chip 3 --model openfold3 --inputs c730
    python perf/spd/bench.py --out RUN/bc2   --chip 3 --model bindcraft2 --warm 2

--model: protenix-v2 (default), protenix-v1, opendde, opendde-v2, opendde-abag, openfold3, openbind, boltz2, rf3, af2ig, esmfold2 or esmfold2-fast fold
through `Worker.load_model` and `predict_one`, the code a JapanFold worker runs, and time the model's own fold call
(`fold`; Boltz-2's `predict_step`, RF3's `predict`, ESMFold2's `forward`; AF2-IG's `af2ig.fold`, which draws no samples
and reads no seed, so its warm reps are repeats).
Protenix-v2 alone is built by hand, as before, because it is the one model that reads
the `L=` lever set. bindcraft2 is a design loop, not a fold: see "BindCraft 2" below.

ARM grammar: NAME[:K=V[,K=V...]][:L=<set>[+lever|-lever...]][:fast]. K=V are environment variables set
before tt_bio is imported; `fast` passes --fast; `L=` builds Protenix-v2, OpenFold3, OpenBind-0, RF3, OpenDDE, Boltz-2 or ESMFold2
under that precision-lever set
(tenstorrent.LEVERS, e.g. `L=fast-lofi`, `L=normal+opm_b8`), otherwise the mode's own set. `L=+lever` / `L=-lever` is the model's own
mode set with that edit, the arm to A/B a lever against the served fold (`normal` is the shared set, not Boltz-2's or Protenix-v2's). Nothing here edits the model: an arm is only switches the engine already has.
`L=` is refused for every other model: none of them reads tenstorrent.LEVERS, so the arm would be a no-op.

Inputs live in --data (default ~/spd-data, built by perf/spd/make_inputs.py): <data>/inputs/<name>.yaml with
the MSA cache at <data>/msa, read cache-only, so every box folds the same alignment without a search.

Record fields: git sha + dirty, tt_bio version, arm, env (every TT_BIO_/PROTENIX_/TT_METAL_ variable), argv,
host, arch, chip, opened device nodes, input, tokens, seed, kind (cold|warm), fold_s (model.fold only),
wall_s (predict_one end to end), per-sample confidences by rank (samples_conf) with the sample CIFs in
struct_dir (<input>.cif is rank 0, <input>_model_<k>.cif rank k; grade.py scores these), aiclk median/min/max/n per opened node sampled every 0.5 s DURING the rep,
loadavg, programs (device program-cache entries after the rep), jit_new/jit_top (kernel binaries the rep
compiled into the JIT disk cache, in all and by kernel name; exact only on a cache no other process writes), finite (coords and confidences), plddt/ptm/iptm, coords digest. Coordinates of every sample are kept
as coords_<input>_s<seed>.pt so summarize.py can quote an arm's structural deviation in Angstrom.
Records of a non-Protenix model also carry `model`; a Protenix-v2 record is unchanged.

BindCraft 2 (--model bindcraft2): one rep = one design trajectory, the unit a JapanFold campaign is
billed and capped in. It runs BindCraft 2's own campaign on its shipped PD-L1 example (examples/pdl1.json,
settings unedited but auto_multi_gpu=false, which bc2_gpu.py needs on a GPU and is a no-op here) the way
japanfold.bc2run does: `campaign_predictor` on this chip, validation on BindCraft
2's host JAX, one trajectory per card, `max_trajectories` = 1 + --warm. The campaign seed is --seed.
Trajectory 1 compiles (`cold`), the rest are `warm`. Per trajectory: design_s is BindCraft 2's
`run_trajectory` call (the gradient design on the card, every stage), validate_s is MPNN redesign + validation
of its sequences (host JAX, so device levers barely move it), traj_s both together; the speed number is
design_s. Design metrics are the trajectory's row in the project's trajectory CSV plus the accepted count.
A trajectory BindCraft 2 stops early (`terminated` names the stage) is shorter by design: compare completed
trajectories with completed ones.
--inputs names the binder length (default 80, `--inputs 80`); --data is unused.
`--trajectories N|auto` runs the campaign the way a served one runs by default (`trajectories_per_card="auto"`,
2-3 trajectories interleaved on one card so BindCraft 2's host JAX overlaps the device) and writes one
`campaign` record: wall, total design iterations over every trajectory, wall per iteration, and each
trajectory's own design timing. That is a throughput figure; the default 1 stays the per-iteration protocol.
"""
import argparse, gc, glob, hashlib, json, os, re, socket, subprocess, sys, threading, time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--chip", required=True, type=int, help="UMD index handed to TT_VISIBLE_DEVICES")
ap.add_argument("--model", default="protenix-v2",
                choices=("protenix-v2", "protenix-v1", "opendde", "opendde-abag", "openfold3", "openbind", "boltz2", "rf3", "bindcraft2", "af2ig",
                         "esmfold2", "esmfold2-fast", "mol1", "opendde-v2"))
ap.add_argument("--arm", default="exact")
ap.add_argument("--inputs", default="c730")
ap.add_argument("--warm", type=int, default=3)
ap.add_argument("--between", choices=("cache", "latches", "both"), default=None,
                help="before each input after the first: clear the device program cache and/or reset tt-bio's "
                     "process-global refusal latches (*_REFUSED sets, *_RUNG ladders), to test process-history effects")
ap.add_argument("--trace-fillpad", type=Path, default=None,
                help="log every call that runs ttnn's in-place fill_pad (a TILE input whose last two dims are not tile "
                     "multiples, into pad/reductions/slice-with-pad/gather/topk/sort), one JSONL line per new (fold, op, shape)")
ap.add_argument("--seed", type=int, default=101, help="cold rep seed; warm reps use seed+1..seed+warm")
ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
ap.add_argument("--share", type=int, default=None,
                help="host thread share (runtime.host_thread_cap_env). Default: one share per TT chip on the host, "
                     "the way serving runs a worker per chip, so concurrent rows on one box do not contend. 0 = all")
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--max-parallel-samples", dest="mps", type=int, default=None,
                help="cap on how many diffusion samples share one device denoise call (the engine "
                     "CLI's --max_parallel_samples; unset = the shipped default 5). A rate cell on "
                     "the sample axis has to set it or the batch it names is not the batch that ran: "
                     "at --samples 16 the shipped cap folds 4 chunks of 4, and the device-resident "
                     "EDM rollout (lever edm_device, which needs the whole multiplicity in one chunk) "
                     "never fires.")
ap.add_argument("--recycles", type=int, default=None,
                help="Protenix-v2: 10. Other models: the engine's own default unless given")
ap.add_argument("--bc2", type=Path, default=Path("~/bcx_shipped/bc2").expanduser(),
                help="BindCraft 2 checkout (examples/pdl1.json); bindcraft itself must be importable")
ap.add_argument("--trajectories", default="1",
                help="BindCraft 2 trajectories per card: 1 (the GAP protocol, one at a time) or N / auto, the "
                     "interleaved campaign a served run takes by default; then one campaign record, no per-rep ones")
ap.add_argument("--structure", choices=("card", "host"),
                help="BindCraft 2: where AF2's structure module runs; default: bindcraft2.campaign_predictor's own choice "
                     "(card under the fast round on Blackhole)")
ap.add_argument("--hold-program-cache", action="store_true",
                help="MEASUREMENT ONLY: make `program_cache_for` a no-op, so the ttnn program cache is "
                     "held across inputs instead of cleared whenever the shape signature changes. This "
                     "prices what the clear costs a served queue of distinct targets, which no "
                     "single-target page cell can see. ttnn 0.68.0 keys its cache on a colliding 64-bit "
                     "hash with no equality check (tt-metal #45821), so a fold under this flag may be "
                     "WRONG: read every rep's digest and confidence, and never ship it.")
ap.add_argument("--no-coords", action="store_true")
ap.add_argument("--profile", action="store_true",
                help="cProfile each fold into OUT/prof_<i>_<input>_s<seed>.pstats (+ .txt, top by own time); "
                     "a C++ call that holds the GIL shows here and not in the stack sampler")
ap.add_argument("--dry", action="store_true", help="build the run config, log it, stop before weights and device")
a = ap.parse_args()
if a.recycles is None and a.model == "protenix-v2":
    a.recycles = 10


def _latches():
    """Cumulative tenstorrent.LATCH_STATS counters, so a fold shows which tuned paths served or were refused."""
    tt = sys.modules.get("tt_bio.tenstorrent")
    return {k: {f: v for f, v in r.items() if f != "why" and v} for k, r in getattr(tt, "LATCH_STATS", {}).items()
            if any(v for f, v in r.items() if f != "why")}


def _reach():
    """Cumulative [served, declined] of the gated OPM paths. The TT_BIO_CAPACITY_CENSUS atexit dump never runs here
    (this script leaves through os._exit), so an A/B of a gated lever reads whether it fired from this record."""
    tt = sys.modules.get("tt_bio.tenstorrent")
    out = {k: list(getattr(tt, n)) for k, n in (("opm_small_depth", "OPM_SMALL_DEPTH_STATS"),
                                                 ("opm_depth_join", "OPM_DEPTH_JOIN_STATS")) if hasattr(tt, n)}
    # The trimul T1 input side the same way: [served, declined] and the call-site decline reasons.
    # getattr, not attribute access: this harness is run from trees whose engine predates a counter
    # (T1_WS_STATS arrived with trimul_t1_wstream), and a missing counter must not kill the leg after
    # the fold it was measuring already ran.
    t1 = sys.modules.get("tt_bio.trimul_tail")
    if t1 is not None and any(getattr(t1, "T1_STATS", ())):
        out["trimul_t1"] = list(t1.T1_STATS)
        out["trimul_t1_why"] = dict(getattr(t1, "T1_WHY", {}))
        if hasattr(t1, "T1_WS_STATS"):
            out["trimul_t1_ws"] = list(t1.T1_WS_STATS)
    return out


_LATCH_MODS = ("tt_bio.tenstorrent", "tt_bio.protenix", "tt_bio.triatt_qkv")


def _latch_sets():
    """Every process-global refusal latch (*_REFUSED*, *_RUNG) of the tt-bio modules, by name."""
    out = {}
    for mn in _LATCH_MODS:
        mod = sys.modules.get(mn)
        for k, v in vars(mod or object).items():
            if ("REFUSED" in k or k.endswith("_RUNG")) and isinstance(v, (set, dict)):
                out[f"{mn.split('.')[-1]}.{k}"] = v
    return out


def _refused():
    """The latches' contents, so a fold records which refusal state it started from."""
    return {k: sorted((f"{x}={v[x]}" if isinstance(v, dict) else str(x)) for x in v)
            for k, v in _latch_sets().items() if v}


def _between(what):
    if what in ("cache", "both"):
        dev = sys.modules["tt_bio.tenstorrent"].get_device()
        dev.disable_and_clear_program_cache(); dev.enable_program_cache()
    if what in ("latches", "both"):
        for v in _latch_sets().values():
            v.clear()


def parse_arm(spec):
    parts = spec.split(":")
    env, fast, lv, trace = {}, False, None, None
    for p in parts[1:]:
        if p == "fast":
            fast = True
        elif p in ("trace", "notrace"):
            trace = p == "trace"
        elif p.startswith("L="):
            # `L=` with nothing after it means "the shipped default set, override nothing".
            # Passing "" through would export TT_BIO_LEVERS="" and fold with NO levers at all,
            # i.e. silently grade a different model than the arm name claims (and before this,
            # lever_set("") raised IndexError and killed the arm).
            lv = p[2:] or None
        elif p:
            # A comma starts a new pair only before NAME=, so a value can list several sites.
            env.update(kv.split("=", 1) for kv in re.split(r",(?=[A-Za-z_][A-Za-z0-9_]*=)", p))
    return parts[0], env, fast, lv, trace


ARM, ARM_ENV, FAST, LEVER_SPEC, TRACE = parse_arm(a.arm)
PV2 = a.model == "protenix-v2"
# `L=+lever` edits the model's own mode set (tenstorrent.model_levers), which every model reads from TT_BIO_LEVERS.
RELATIVE = LEVER_SPEC is not None and LEVER_SPEC[:1] in ("+", "-")
if LEVER_SPEC is not None and (RELATIVE and PV2 or a.model in ("openfold3", "openbind", "rf3", "opendde", "opendde-abag", "boltz2", "esmfold2",
                                           "esmfold2-fast", "mol1", "opendde-v2")):
    # OpenFold3, OpenBind-0, RF3, OpenDDE and Boltz-2 build under `tenstorrent.model_levers()`, ESMFold2 folds under
    # `lever_scope`; all read the set from TT_BIO_LEVERS.
    ARM_ENV["TT_BIO_LEVERS"] = LEVER_SPEC
elif LEVER_SPEC is not None and not PV2:
    sys.exit(f"L= arms build Protenix-v2, OpenFold3, OpenBind-0, RF3, OpenDDE, Boltz-2 and ESMFold2 only; {a.model} reads no tenstorrent.LEVERS, so "
             f"`{a.arm}` would fold its default. Use K=V switches for {a.model}.")
os.environ.update(ARM_ENV)
a.out.mkdir(parents=True, exist_ok=True)
LOG = open(a.out / "bench.jsonl", "a")
REPO = Path(__file__).resolve().parents[2]


ERRED = []  # records that carried an err: every rep is still written, then the run exits 1


def log(**kw):
    kw["t_unix"] = time.time()
    if kw.get("err"):
        ERRED.append(kw.get("ev"))
    line = json.dumps(kw, default=str)
    LOG.write(line + "\n"); LOG.flush(); print(line, flush=True)


def end():
    """Close the log and leave. A crashed rep is a recorded result, but not a run that passed."""
    log(ev="end", errored=len(ERRED))
    os._exit(1 if ERRED else 0)


def git(*args):
    try:
        return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception:
        return None


SHA, DIRTY = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
ENV = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("TT_BIO_", "PROTENIX_", "TT_METAL_"))}

from tt_bio import runtime  # noqa: E402  (after the arm's environment is in place)
if os.environ.get("TT_BIO_L1DIAG"):
    sys.path.insert(0, str(Path(__file__).parent))
    import l1diag  # noqa: E402,F401  (names the live L1 tensors at a CB clash)
if a.share is None:
    a.share = len(glob.glob("/sys/class/tenstorrent/tenstorrent!*"))
if a.share:
    os.environ.update(runtime.host_thread_cap_env(a.share, None))

# AICLK of every node, from sysfs, every 0.5 s for the life of the process. A dead ARC answers 0xFFFFFFFF
# without raising, so anything outside 100..3000 MHz is dropped as a non-reading.
NODES = sorted(int(p.rsplit("!", 1)[1]) for p in glob.glob("/sys/class/tenstorrent/tenstorrent!*"))
samples = []


def _sampler():
    while True:
        row = {}
        for n in NODES:
            try:
                v = int(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk").read_text().split()[0])
                if 100 <= v <= 3000:
                    row[n] = v
            except Exception:
                pass
        samples.append((time.monotonic(), row)); time.sleep(0.5)


threading.Thread(target=_sampler, daemon=True).start()



def clock(t0, t1, nodes):
    win = [r for ts, r in samples if t0 <= ts <= t1]
    out = {}
    for n in nodes:
        v = sorted(r[n] for r in win if n in r)
        if v:
            out[n] = dict(median=v[len(v) // 2], min=v[0], max=v[-1], n=len(v))
    return out


def worker_env():
    """What a serving worker sets before it opens its chip: TT_VISIBLE_DEVICES, the lease, host threads."""
    from tt_bio import worker as W
    from tt_bio.host_controller import worker_payload
    winfo = worker_payload(runtime.build_local_workers("tenstorrent", [object()], [a.chip])[0])
    W._apply_tt_environment(winfo); W._bind_host_threads()
    return winfo


def opened_nodes():
    def target(fd):
        try:  # the runtime's threads open and close fds while we list them
            return os.readlink(f"/proc/self/fd/{fd}")
        except OSError:
            return ""
    return sorted({int(t.rsplit("/", 1)[1]) for t in map(target, os.listdir("/proc/self/fd"))
                   if t.startswith("/dev/tenstorrent/")})


if a.model == "bindcraft2":
    import contextlib, csv, traceback
    winfo = worker_env()
    sys.path.insert(0, str(a.bc2))
    import bindcraft.campaign as campaign  # noqa: E402
    from bindcraft.campaign_output import TRAJECTORY_STAGE, stage_table  # noqa: E402
    from bindcraft.settings import parse_setting_overrides, read_settings  # noqa: E402
    from bindcraft.preflight import cleaned_campaign_settings  # noqa: E402
    import tt_bio  # noqa: E402
    from tt_bio import bindcraft2 as bc2  # noqa: E402
    sys.path.insert(0, str(Path(__file__).parents[1] / "kitcmp"))
    import bc2_traj  # noqa: E402  (the trajectory timing bc2_gpu.py uses on the GPU)
    blen = int(a.inputs) if a.inputs.isdigit() else 80
    project = a.out / f"campaign_s{a.seed}"
    example = a.bc2 / "examples" / "pdl1.json"
    settings = cleaned_campaign_settings(read_settings(str(example), parse_setting_overrides(
        [f"campaign_seed={a.seed}", f"max_trajectories={1 + a.warm}", f"project_folder={project}", "auto_multi_gpu=false",
         f"binder_lengths=[{blen}]"])))
    HEAD = dict(sha=SHA, dirty=DIRTY, engine=str(Path(tt_bio.__file__).parent), model=a.model, arm=ARM,
                arm_env=ARM_ENV, fast=FAST, host=socket.gethostname(), ncpu=os.cpu_count(), share=a.share,
                chip=a.chip, env=ENV, example=str(example), binder_length=blen, campaign_seed=a.seed,
                cpu=bc2_traj.cpu_model(), bc2_sha=subprocess.run(["git", "-C", str(a.bc2), "rev-parse", "HEAD"], capture_output=True,
                                       text=True).stdout.strip())
    log(ev="start", argv=sys.argv, worker=winfo, TT_VISIBLE_DEVICES=os.environ.get("TT_VISIBLE_DEVICES"),
        settings={k: v for k, v in settings.items() if k != "targets"}, **HEAD)
    if a.dry:
        os._exit(0)
    opened = []

    def emit(i):
        tr = traj[i]
        row, acc = bc2_traj.table_row(project, tr["n"])
        nodes = opened_nodes() or opened
        log(ev="rep", input=f"pdl1_b{blen}", seed=a.seed, trajectory=tr["n"], kind="cold" if i == 0 else "warm",
            design_s=tr.get("design_s"), validate_s=tr.get("validate_s"), traj_s=time.monotonic() - tr["t0"],
            fold_s=tr.get("design_s"), iterations=tr.get("iterations"), s_per_iter=bc2_traj.s_per_iter(tr),
            loadavg=tr.get("loadavg"), other_load=tr.get("other_load"), aiclk=clock(tr["t0"], tr["t0"] + (tr.get("design_s") or 0), nodes),
            aiclk_traj=clock(tr["t0"], time.monotonic(), nodes), nodes=nodes, terminated=row.get("terminated") or None,
            finite=bool(row) and tr.get("err") is None, accepted_total=acc, csv_row=row,
            err=tr.get("err"), **HEAD)

    weights = {k: os.environ[v] for k, v in (("af2_weights", "JAPANFOLD_BC2_AF2_WEIGHTS"),
                                            ("mpnn_weights", "JAPANFOLD_BC2_MPNN_WEIGHTS")) if os.environ.get(v)}
    predictor_kw = {**({"checkpoints": weights["af2_weights"]} if "af2_weights" in weights else {}),
                    **({"structure": a.structure == "card"} if a.structure else {})}

    def stamp(build):
        """What the round armed and whether the structure module ran on card, so a leg names its own stack."""
        sm = build.structure
        log(ev="predictor", fast={k: str(v) for k, v in (build.fast or {}).items()},
            structure_calls=dict(sm.calls) if sm is not None else None)

    if a.trajectories != "1":
        # Interleaved trajectories run on their own threads, so the per-rep hooks above (which
        # take the latest trajectory as the running one) do not apply. Time the whole campaign
        # and read each trajectory's iterations and BindCraft 2's own design timing from its CSVs.
        n = a.trajectories if a.trajectories == "auto" else int(a.trajectories)
        t0, err = time.monotonic(), None
        try:
            with bc2.campaign_predictor(**predictor_kw) as build:
                stamp(build)
                bc2.run_campaign(settings, str(project), trajectories_per_card=n, **weights)
                stamp(build)
        except Exception:
            err = traceback.format_exc()[-3000:]
        wall = time.monotonic() - t0
        per = []
        with contextlib.suppress(OSError):
            for r in csv.DictReader(open(stage_table(str(project), TRAJECTORY_STAGE))):
                t = dict(kv.split("=") for kv in r.get("Timing", "").split(";") if "=" in kv)
                L = glob.glob(str(project / "1_Trajectories" / r["design"] / "*_losses.csv"))
                per.append(dict(trajectory=r.get("trajectory"), design_s=float(t.get("design", "nan")),
                                iterations=sum(1 for _ in csv.DictReader(open(L[0]))) if L else None,
                                terminated=r.get("terminated") or None))
        iters = sum(p["iterations"] or 0 for p in per)
        nodes = opened_nodes() or opened
        log(ev="campaign", trajectories_per_card=n, wall_s=wall, trajectories=per, iterations=iters,
            wall_per_iter=wall / iters if iters else None, aiclk=clock(t0, t0 + wall, nodes), nodes=nodes,
            err=err, **HEAD)
        end()
    traj = bc2_traj.hook(campaign, project, emit)
    real_design = campaign.run_trajectory

    def design(*args, **kw):
        try:
            return real_design(*args, **kw)
        finally:
            opened[:] = opened_nodes() or opened

    campaign.run_trajectory = design
    try:
        # the card's trunk pool reads the same AF2 params the campaign does, not tt-bio's weights cache
        with bc2.campaign_predictor(**predictor_kw) as build:
            stamp(build)
            bc2.run_campaign(settings, str(project), trajectories_per_card=1, **weights)
            stamp(build)
    except Exception:
        if traj:
            traj[-1]["err"] = traceback.format_exc()[-3000:]
        else:
            log(ev="crash", err=traceback.format_exc()[-3000:], **HEAD)
    if traj:
        emit(len(traj) - 1)
    end()

def jit_kernels():
    """{kernel name: compiled variants} in the JIT disk cache this process writes (TT_METAL_CACHE)."""
    root = Path(os.environ.get("TT_METAL_CACHE") or Path.home() / ".cache" / "tt-metal-cache")
    out = {}
    for k in (k for g in ("kernels", "*/kernels", "*/*/kernels") for k in root.glob(g)):
        for d in os.scandir(k):
            if d.is_dir():
                out[d.name] = out.get(d.name, 0) + sum(1 for _ in os.scandir(d.path))
    return out


INPUTS = []
for name in a.inputs.split(","):
    y = a.data / "inputs" / f"{name}.yaml"
    if not y.exists():
        sys.exit(f"no input {y}; run perf/spd/make_inputs.py")
    INPUTS.append((name, y))

# The CLI builds the run config exactly as a user's `tt-bio predict` would; we take it and fold through the
# serving worker (predict_one), which is what JapanFold runs.
from tt_bio import main as M  # noqa: E402
captured = {}


class _Stop(Exception):
    pass


def _grab(*args, **kw):
    captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
    raise _Stop


M._dispatch_run = _grab; M._dispatch_to_controller = _grab
AF2IG = a.model == "af2ig"
argv = ["predict", str(INPUTS[0][1]), "--model", a.model,
        *([] if AF2IG else ["--diffusion_samples", str(a.samples)]),
        *(["--max_parallel_samples", str(a.mps)] if (a.mps is not None and not AF2IG) else []),
        *(["--recycling_steps", str(a.recycles)] if a.recycles is not None else []),
        "--accelerator", "tenstorrent", "--output_format", "cif",
        *([] if AF2IG else ["--msa_dir", str(a.data / "msa"), "--msa_cache_only"]), "--out_dir", str(a.out / "cli")]
if FAST:
    argv.append("--fast")
if TRACE is not None:  # arm token trace / notrace; unset folds at the shipped default
    argv.append("--trace" if TRACE else "--no_trace")
try:
    M.cli.main(argv, standalone_mode=False)
except _Stop:
    pass
cfg0 = dict(captured["payload"]["config"])
# the CLI can turn --fast on itself (ESMFold2 on Wormhole: the normal ESMC-6B does not fit 12 GB);
# every build below passes fast=FAST, so take the CLI's word or a normal arm OOMs at preload
FAST = FAST or bool(cfg0.get("fast"))
if a.dry:  # the run config the CLI built, before any weights or device
    log(ev="dry", model=a.model, cli=argv, cfg={k: v for k, v in cfg0.items() if "key" not in k and "pass" not in k})
    os._exit(0)

from tt_bio import worker as W  # noqa: E402
winfo = worker_env()
W._ensure_local_artifacts(cfg0)
import torch  # noqa: E402
import ttnn  # noqa: E402
import tt_bio  # noqa: E402
import tt_bio.tenstorrent as T  # noqa: E402
import tt_bio.protenix as P  # noqa: E402

if a.hold_program_cache:  # a measurement arm, not a shippable mode: see --hold-program-cache
    T.program_cache_for = lambda *x, **k: None

FOLD = ["-"]
if a.trace_fillpad:
    def _fillpad_tracer(path):
        seen, f = set(), open(path, "a", buffering=1)

        def site():
            fr = sys._getframe(2)
            while fr and "/tt_bio/" not in fr.f_code.co_filename:
                fr = fr.f_back
            return f"{Path(fr.f_code.co_filename).name}:{fr.f_lineno}" if fr else "?"

        def wrap(name, fn):
            def traced(x, *args, **kw):
                if isinstance(x, ttnn.Tensor) and x.layout == ttnn.TILE_LAYOUT and len(x.shape) >= 2 \
                        and (x.shape[-1] % 32 or x.shape[-2] % 32):
                    key = (FOLD[0], name, tuple(x.shape), str(x.dtype), str(x.memory_config()), site())
                    if key not in seen:
                        seen.add(key)
                        f.write(json.dumps(dict(fold=key[0], op=name, shape=list(key[2]), padded=list(x.padded_shape),
                                                dtype=key[3], mem=key[4], site=key[5], t=time.time())) + "\n")
                return fn(x, *args, **kw)
            return traced

        for name in ("pad", "sum", "mean", "max", "min", "var", "std", "slice", "fill_implicit_tile_padding",
                     "gather", "topk", "sort"):
            if hasattr(ttnn, name):
                setattr(ttnn, name, wrap(name, getattr(ttnn, name)))
    _fillpad_tracer(a.trace_fillpad)

HEAD = dict(sha=SHA, dirty=DIRTY, engine=str(Path(tt_bio.__file__).parent), arm=ARM, arm_env=ARM_ENV,
            fast=FAST, host=socket.gethostname(), ncpu=os.cpu_count(), share=a.share, chip=a.chip, env=ENV, samples=a.samples, recycles=a.recycles)
if not PV2:  # a Protenix-v2 record stays byte for byte what it was
    HEAD["model"] = a.model
log(ev="start", argv=sys.argv, cli=argv, worker=winfo, TT_VISIBLE_DEVICES=os.environ.get("TT_VISIBLE_DEVICES"),
    torch_threads=torch.get_num_threads(), affinity=len(os.sched_getaffinity(0)), **HEAD)

state = W._WorkerState("tenstorrent")
t = time.monotonic(); dev = T.get_device(); t_open = time.monotonic() - t


OPENED = opened_nodes()
try:
    ARCH = str(dev.arch()).split(".")[-1].lower()
except Exception as e:
    ARCH = f"?{type(e).__name__}"
CARD = {}
for n in OPENED:
    for attr in ("tt_card_type", "tt_serial"):
        try:
            CARD.setdefault(attr, []).append(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/{attr}").read_text().strip())
        except Exception:
            pass
log(ev="device_open", s=t_open, nodes=OPENED, arch=ARCH, card=CARD)

t = time.monotonic()


def lever_set(spec):
    """`fast-lofi+opm_b8` -> the fast set without lofi, plus opm_b8."""
    import re
    toks = re.findall(r"([+-]?)([A-Za-z0-9_]+)", spec)
    out = T.parse_levers(toks[0][1])
    for sign, name in toks[1:]:
        out = out - T.parse_levers(name) if sign == "-" else out | T.parse_levers(name)
    return sorted(out)


LEVER_SET = None if LEVER_SPEC is None or RELATIVE else lever_set(LEVER_SPEC)
if PV2:
    # What `Worker.load_model` does before it builds. Without it `load_from_checkpoint` reads fast mode
    # as off, takes NORMAL_LEVERS, and a `:fast` arm folds exact (same digest as `exact` at seed 101).
    T.set_fast_mode(FAST)
    # and what it does before that: reserve the trace region, or the fold runs untraced (and edm_device never engages)
    W.protenix_open(cfg0)
    # levers only when asked, so the same harness still runs a tree that predates them (main before SPD)
    state.model = P.Protenix.load_from_checkpoint(
        cfg0["protenix_ckpt"], **({} if LEVER_SET is None else dict(levers=LEVER_SET)))
    state.bind_run("spd", dict(cfg0, fast=FAST))
    state.model_id = cfg0["model"]; state.config_hash = W.run_config_hash(cfg0)
else:  # JapanFold's own load: fast mode, checkpoint and config exactly as a worker builds them
    state.load_model(dict(cfg0, fast=FAST))
    state.bind_run("spd", dict(cfg0, fast=FAST))
m = state.model
# a Protenix-family model built by the worker keeps its own fast flag and resets the global one
BUILT_FAST = T._FAST_MODE if PV2 else getattr(m, "_fast", T._FAST_MODE)
log(ev="build", s=time.monotonic() - t, fast=BUILT_FAST, levers=sorted(getattr(m, "_levers", ())),
    trace_region=T.trace_region_size())
LAST = {}
# ESMFold2 has no fold method of its own: `fold_complex` calls the vendored forward through the input builder.
FOLD_CALL = {"boltz2": "predict_step", "rf3": "predict", "esmfold2": "forward",
             "esmfold2-fast": "forward"}.get(a.model, "fold")
orig = None if AF2IG else getattr(m, FOLD_CALL)
CONF = {"plddt": "plddt", "ptm": "ptm", "iptm": "iptm"}


def unpack(r):
    """(coords, per-sample confidences) from whatever the model's fold call returns: Protenix-v2 and
    OpenDDE a (coords, conf) tuple, OpenFold3 a FoldResult, Boltz-2 its prediction dict, RF3 its output dict
    (coordinates only: the worker reduces RF3's confidence logits after the call, into the record's metrics)."""
    if isinstance(r, dict) and "X_L" in r:
        return r["X_L"], None
    if isinstance(r, dict) and "sample_atom_coords" in r:  # ESMFold2's forward
        conf = [{"plddt": float(v)} for v in r["complex_plddt"].reshape(-1)] if "complex_plddt" in r else None
        return r["sample_atom_coords"], conf
    if isinstance(r, dict):  # Boltz-2: per-sample tensors; complex_plddt is the scalar pLDDT
        if r.get("exception") or r.get("coords") is None:
            return None, None
        n = r["coords"].shape[0]
        keys = {"plddt": "complex_plddt", "ptm": "ptm", "iptm": "iptm"}
        return r["coords"], [{k: float(r[v][i]) for k, v in keys.items() if v in r} for i in range(n)]
    if hasattr(r, "binder_length"):  # AF2-IG: one structure, ColabDesign's scalars
        return torch.from_numpy(r.coords), [{k: float(r.metrics[k]) for k in CONF if k in r.metrics}]
    if hasattr(r, "samples"):  # OpenFold3
        return torch.stack(list(r.samples)), [{k: float(c[k]) for k in CONF if k in c} for c in r.confidence]
    coords, conf = r if isinstance(r, tuple) else (r, None)
    if callable(conf):  # Protenix confidence_later=True returns a host-finish thunk
        conf = conf()
    if conf is not None:
        conf = [{k: float(v) for k, v in c.items() if k in CONF} for c in (conf if isinstance(conf, list) else [conf])]
    return coords, conf


def fold(*args, **kw):
    t0 = time.monotonic(); r = orig(*args, **kw)
    if isinstance(r, tuple) and len(r) == 2 and callable(r[1]):
        _c = r[1]()
        r = (r[0], (lambda _v=_c: _v))
    LAST["fold_s"] = time.monotonic() - t0
    coords, conf = unpack(r)
    if coords is not None:
        LAST["coords"] = coords.detach().float().cpu().clone()
    if conf is not None:
        LAST["conf"] = conf
    feats = args[0] if args else kw.get("feats")
    if isinstance(feats, dict):
        LAST["feats"] = {k: v.detach().cpu().clone() for k, v in feats.items()
                         if k in ("asym_id", "atom_to_token_idx", "atom_to_token", "atom_mask", "ref_mask",
                                  "token_index", "residue_index", "is_protein") and hasattr(v, "detach")}
    return r


if AF2IG:  # the model is the trunk module; the fold is af2ig.fold, which the worker calls by module
    import tt_bio.af2ig as AF2IG_MOD  # noqa: E402
    orig = AF2IG_MOD.fold
    AF2IG_MOD.fold = fold
else:
    setattr(m, FOLD_CALL, fold)


for i_in, (name, y) in enumerate(INPUTS):
    if a.between and i_in:
        _between(a.between); log(ev="between", what=a.between, refused=_refused())
    seeds = [(a.seed, "cold")] + [(a.seed + i, "warm") for i in range(1, a.warm + 1)]
    for sd, kind in seeds:
        rcfg = dict(cfg0, seed=sd, fast=FAST)
        FOLD[0] = f"{i_in}:{name}:{sd}"
        sdir = a.out / f"struct_{name}_s{sd}"; sdir.mkdir(exist_ok=True); rcfg["struct_dir"] = str(sdir)
        LAST.clear(); gc.collect()
        jit0 = jit_kernels()
        la0 = os.getloadavg(); t0 = time.monotonic()
        prof = None
        if a.profile:
            import cProfile
            prof = cProfile.Profile(); prof.enable()
        try:
            metrics, _best, _feats = state.predict_one(y, rcfg); err = None
        except Exception as e:  # a crashing rep is a result, not the end of the run
            import traceback  # python frames + the message head; a ttnn message ends in a long C++ backtrace
            err = "".join(traceback.format_tb(e.__traceback__)[-12:]) + f"{type(e).__name__}: {str(e)[:600]}"
            metrics = {}
        t1 = time.monotonic()
        if prof:
            import io, pstats
            prof.disable(); stem = a.out / f"prof_{i_in}_{name}_s{sd}"
            prof.dump_stats(f"{stem}.pstats"); buf = io.StringIO()
            pstats.Stats(prof, stream=buf).sort_stats("tottime").print_stats(60)
            Path(f"{stem}.txt").write_text(buf.getvalue())
        jit1 = jit_kernels(); jit_new = {n: c - jit0.get(n, 0) for n, c in jit1.items() if c != jit0.get(n, 0)}
        try:
            programs = int(T.get_device().num_program_cache_entries())
        except Exception:
            programs = None
        c = LAST.get("coords")
        finite = bool(c is not None and torch.isfinite(c).all().item()
                      and all(v == v and abs(v) != float("inf") for d in LAST.get("conf") or [] for v in d.values()))
        digest = hashlib.sha256(c.numpy().tobytes()).hexdigest()[:16] if c is not None else None
        if c is not None and not a.no_coords:
            torch.save({"coords": c, "conf": LAST.get("conf"), "feats": LAST.get("feats")},
                       a.out / f"coords_{name}_s{sd}.pt")
        tokens = metrics.get("n_tokens") or metrics.get("n_residues")
        log(ev="rep", input=name, tokens=tokens, seed=sd, kind=kind, fold_s=LAST.get("fold_s"), wall_s=t1 - t0,
            aiclk=clock(t0, t1, OPENED), arch=ARCH, nodes=OPENED, finite=finite, digest=digest, err=err,
            loadavg=[round(la0[0], 2), round(os.getloadavg()[0], 2)], programs=programs, jit_new=sum(jit_new.values()), jit_top=dict(sorted(jit_new.items(), key=lambda x: -x[1])[:12]),
            jit_cache=os.environ.get("TT_METAL_CACHE"), conf=LAST.get("conf"),
            # PWA head-path calls the pwa_heads kernel served so far (0: lever off, or it declined every one)
            pwa_kernel=T.PWA_KERNEL_STATS[0],
            metrics={k: metrics.get(k) for k in ("plddt", "ptm", "iptm", "msa_depth", "n_tokens", "confidence_score")
                     if k in metrics},
            samples_conf=[{k: v for k, v in r.items() if not isinstance(v, dict)} for r in metrics.get("all_runs", [])],
            struct_dir=str(sdir), latches=_latches(), reach=_reach(), refused=_refused(), **HEAD)
end()
