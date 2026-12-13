"""spd-census: op-level device profile of one Protenix-v2 fold of the SPD staging stack on ONE chip.

lpx-census's method (perf/lpx_census on wk/lpx-census) with spd-bench's setup (perf/spd/bench.py): the input and
its MSA come from ~/spd-data cache-only, the host thread share defaults to one share per TT chip on the box (the
serving share), and the arm grammar is bench.py's, so `fast:fast` and `L=<set>` fold exactly what the BOARD's
speed lines folded.

Needs a Tracy-enabled tt-metal (the pip wheel has the device profiler compiled out) and
TT_METAL_DEVICE_PROFILER=1 TT_METAL_PROFILER_MID_RUN_DUMP=1 TT_METAL_PROFILER_CPP_POST_PROCESS=1.

Attribution without a per-op sync: every device program carries the runtime id ttnn hands out per device
operation, so each top-level ttnn call records the id range [id0, id1) it consumed, and the profiler records
read every FLUSH device ops are joined back by runtime id. The fold runs at its own dispatch pace, and
device-idle gaps between consecutive programs inside a flush batch are real gaps. Programs launched outside a
top-level ttnn call fall in the id holes and are recorded as "<unhooked>" at the next call's site.

Each fold in --folds (name:cycles:steps) is profiled the same way; a short one first makes the measured fold warm.
A "-" keeps the model's own value. --model picks the model as bench.py does: Protenix-v2 is built by hand (levers),
opendde, openfold3 and boltz2 through Worker.load_model with the engine's own recycles and steps.
Outputs in OUT as lpx-census (census.jsonl, sig_<f>.jsonl, ops_<f>.jsonl, progs_<f>.jsonl); perf/spd_census/analyze.py
reads them unchanged.

    python perf/spd_census/census.py --out r1/normal --chip 31 --arm exact --input c730
    python perf/spd_census/census.py --out r1/fast   --chip 31 --arm fast:fast --input c730
    python perf/spd_census/census.py --out m9/of3    --chip 7  --model openfold3 --input c730
"""
import argparse, glob, json, os, resource, subprocess, sys, threading, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, type=Path)
ap.add_argument("--chip", required=True, type=int, help="UMD index handed to TT_VISIBLE_DEVICES")
ap.add_argument("--arm", default="exact", help="bench.py arm grammar: NAME[:K=V,...][:L=<set>][:fast]")
ap.add_argument("--input", default="c730")
ap.add_argument("--job", type=Path, default=None, help="fold this job file instead of --input from --data: a YAML, or an "
                "upstream JSON job list run with cwd beside its MSAs (its MSA paths are relative)")
ap.add_argument("--model", default="protenix-v2", choices=("protenix-v2", "opendde", "opendde-v2", "openfold3", "boltz2", "esmfold2", "esmfold2-fast"))
ap.add_argument("--checkpoint", default=None, help="local checkpoint for a model without a download (opendde-v2)")
ap.add_argument("--folds", default=None, help="name:cycles:steps,...; default warm:1:2,full:10:200 for Protenix-v2, "
                "warm:1:2,full:-:- otherwise")
ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
ap.add_argument("--share", type=int, default=None, help="host thread share; default one share per TT chip")
ap.add_argument("--samples", type=int, default=5)
ap.add_argument("--seed", type=int, default=101)
a = ap.parse_args()

os.environ.setdefault("TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT", "5000")
OUT = a.out; CHIP = a.chip
PV2 = a.model == "protenix-v2"
a.folds = a.folds or ("warm:1:2,full:10:200" if PV2 else "warm:1:2,full:-:-")
FOLDS = [(n, None if c == "-" else int(c), None if s == "-" else int(s))
         for n, c, s in (f.split(":") for f in a.folds.split(","))]
FLUSH = [1000]
OUT.mkdir(parents=True, exist_ok=True)
LOG = open(OUT / "census.jsonl", "a")
def log(**kw):
    kw["t_unix"] = time.time(); LOG.write(json.dumps(kw, default=str) + "\n"); LOG.flush()
    print(json.dumps(kw, default=str)[:400], flush=True)

def parse_arm(spec):
    parts = spec.split(":"); env, fast, lv = {}, False, None
    for p in parts[1:]:
        if p == "fast": fast = True
        elif p.startswith("L="): lv = p[2:]
        elif p: env.update(kv.split("=", 1) for kv in p.split(","))
    if parts[0] == "fast" and not fast:  # `--arm fast` names an EXACT arm "fast"; cen13 folded exact this way
        sys.exit("--arm fast folds exact: write fast:fast")
    return parts[0], env, fast, lv
ARM, ARM_ENV, FAST, LEVER_SPEC = parse_arm(a.arm)
os.environ.update(ARM_ENV)
YAML = a.job.resolve() if a.job else a.data / "inputs" / f"{a.input}.yaml"
if not YAML.exists():
    sys.exit(f"no input {YAML}; run perf/spd/make_inputs.py")
if a.job:
    a.input = YAML.stem

from tt_bio import runtime
import tt_bio
REPO = Path(tt_bio.__file__).resolve().parents[1]
def git(*args):
    try: return subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True, timeout=20).stdout.strip()
    except Exception: return None
if a.share is None:
    a.share = len(glob.glob("/sys/class/tenstorrent/tenstorrent!*"))
if a.share:
    os.environ.update(runtime.host_thread_cap_env(a.share, None))
# Only the opened chip's clock, filled in at device open. Polling every chip on a 32-chip Galaxy from five censuses
# at once coincided with ReadDeviceProfiler's own ARC message timing out (r9b, 07:57Z).
NODES = []
samples = []
def _sampler():
    while True:
        row = {}
        for n in NODES:
            try:
                v = int(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk").read_text().split()[0])
                if 100 <= v <= 3000: row[n] = v
            except Exception: pass
        samples.append((time.monotonic(), row)); time.sleep(0.5)
threading.Thread(target=_sampler, daemon=True).start()

from tt_bio import main as M
M.ensure_p300_mesh_descriptor()  # a lone p300 chip is a CUSTOM topology without it
captured = {}
class _Stop(Exception): pass
def _grab(*args, **kw):
    captured["payload"] = args[1] if isinstance(args[0], str) else args[0]; raise _Stop
M._dispatch_run = _grab; M._dispatch_to_controller = _grab
argv = ["predict", str(YAML), "--model", a.model, "--diffusion_samples", str(a.samples),
        *(["--recycling_steps", "10"] if PV2 else []), "--accelerator", "tenstorrent", "--output_format", "cif",
        # cache-only always: a job file's own MSAs are the source; without the flag the CLI turns the online
        # paired search on for a multi-chain job, which deepens the frozen MSA and sends the sequences out
        "--msa_dir", str(OUT / "msa" if a.job else a.data / "msa"), "--msa_cache_only", "--out_dir", str(OUT / "cli"),
        *(["--checkpoint", a.checkpoint] if a.checkpoint else [])]
if a.job:
    (OUT / "msa").mkdir(exist_ok=True)
if FAST:
    argv.append("--fast")
# A traced fold replays the diffusion steps with no Python op calls, so the per-op hook cannot
# attribute them (kernel times are the same untraced). Off also keeps load_model from closing
# and reopening the chip to reserve the trace region under the census's device handle. Both
# traces default on for Blackhole: boltz2 has its own flag, the Protenix family and OpenDDE --trace.
argv.append("--no_diffusion_trace" if a.model == "boltz2" else "--no_trace")
try:
    M.cli.main(argv, standalone_mode=False)
except _Stop:
    pass
cfg0 = dict(captured["payload"]["config"])
if a.job:  # the job as the worker stages it (worker.run_job), seeded as the fair harness does
    from tt_bio.worker import stage_input
    from tt_bio.protenix_json import SEED_SEP, split_stem
    j = captured["payload"]["jobs"][0]
    if isinstance(j, dict):
        (OUT / "jobs").mkdir(exist_ok=True); j = stage_input(j, OUT / "jobs" / j["name"])
    YAML = Path(j); stem, s_ = split_stem(YAML.stem)
    if s_ is not None:
        YAML = YAML.with_name(f"{stem}{SEED_SEP}{a.seed}{YAML.suffix}")
        if not YAML.exists(): YAML.write_bytes(Path(j).read_bytes())
log(ev="cfg", sha=git("rev-parse", "HEAD"), dirty=bool(git("status", "--porcelain", "--untracked-files=no")),
    engine=str(REPO), arm=a.arm, fast=FAST, share=a.share, input=a.input,
    cfg={k: v for k, v in cfg0.items() if "pass" not in k and "key" not in k})

from tt_bio import worker as W
from tt_bio.host_controller import worker_payload
slot = runtime.build_local_workers("tenstorrent", [object()], [CHIP])[0]
winfo = worker_payload(slot)
W._apply_tt_environment(winfo); W._bind_host_threads()
W._ensure_local_artifacts(cfg0)
import torch, ttnn
import ttnn.decorators as D
import tt_bio.tenstorrent as T
import tt_bio.protenix as P
import tt_bio.ops as OPS
log(ev="env", ttnn=ttnn.__file__, TT_VISIBLE_DEVICES=os.environ.get("TT_VISIBLE_DEVICES"),
    prof={k: os.environ.get(k) for k in os.environ if "PROFILER" in k})

# ---------------- region stack (module path of every op) ----------------
REG = []; CTR = {}; CUR = {"cyc": -1, "step": -1}
def wrap_method(cls, meth, key):
    f = cls.__dict__.get(meth)
    if f is None: return
    def w(*a, **k):
        REG.append(key)
        try: return f(*a, **k)
        finally: REG.pop()
    setattr(cls, meth, w)
def wrap_func(mod, name, key):
    f = getattr(mod, name, None)
    if f is None: return
    def w(*a, **k):
        REG.append(key)
        try: return f(*a, **k)
        finally: REG.pop()
    setattr(mod, name, w)
for cls, meth, key in [
        (P.Protenix, "_trunk_cond", "trunk_cond"), (P.Protenix, "_atom_feat_inputs", "atom_feats"),
        (P.AtomAttentionEncoder, "__call__", "input_aae"), (P.TrunkInput, "__call__", "trunk_input"),
        (P.Trunk, "__call__", "trunk"), (P.Trunk, "_msa", "msa"), (P.Trunk, "_template", "template"),
        (P.Protenix, "_diffusion_pair_cond", "diff_pair_cond"), (P.Protenix, "_plm_z_term", "plm_z_term"),
        (P.DiffusionModule, "_atom_cond", "atom_cond"), (P.DiffusionModule, "_dit_block_biases", "dit_biases"),
        (P.AtomTransformer, "__call__", "atom_tx"), (P.AtomTransformer, "precompute_biases", "atom_tx_bias"),
        (P.ConfidenceHead, "confidence", "confidence"), (P.ConfidenceHead, "confidence_device", "confidence"),
        (P.ConfidenceHead, "z_base_device", "conf_zbase"),
        (T.Pairformer, "__call__", "pairformer"), (T.MSA, "__call__", "msa_stack"),
        (T.DiffusionTransformer, "__call__", "dit"),
        (T.PairformerLayer, "__call__", "pf_layer"), (T.MSALayer, "__call__", "msa_layer"),
        (T.TriangleMultiplication, "__call__", "trimul"), (T.TriangleAttention, "__call__", "triatt"),
        (T.AttentionPairBias, "__call__", "apb"), (T.PairWeightedAveraging, "__call__", "pwa"),
        (T.PairWeightedAveraging, "head_weights", "pwa_w"),
        (T.OuterProductMean, "__call__", "opm"), (T.Transition, "__call__", "transition"),
        (T.DiffusionTransformerLayer, "__call__", "dit_layer")]:
    wrap_method(cls, meth, key)
wrap_func(P, "edm_sample", "sampler")
wrap_func(P, "msa_update_chunks", "upd_chunks")
_den = P.DiffusionModule.__dict__["denoise"]
def _denoise(self, *a, **k):
    CUR["step"] += 1; REG.append("denoise")
    try: return _den(self, *a, **k)
    finally: REG.pop()
P.DiffusionModule.denoise = _denoise
_rr = OPS.recycle_region
def _recycle_region(cyc, last):
    CUR["cyc"] = cyc; return _rr(cyc, last)
OPS.recycle_region = _recycle_region

# ---------------- per-op attribution by runtime id ----------------
OPID = ttnn._ttnn.get_device_operation_id
def callsite():
    f = sys._getframe(2); out = []
    while f is not None and len(out) < 3:
        fn = f.f_code.co_filename
        if "/tt_bio/" in fn:
            out.append(f"{fn.split('/tt_bio/')[1]}:{f.f_lineno}:{f.f_code.co_name}")
        f = f.f_back
    return out
def tinfo(t):
    try:
        d = dict(shape=list(t.shape), padded=list(t.padded_shape), dtype=str(t.dtype).split(".")[-1],
                 layout=str(t.layout).split(".")[-1])
        if t.storage_type() == ttnn.StorageType.DEVICE:
            d["mem"] = str(t.memory_config())
        return d
    except Exception as e:
        return {"err": type(e).__name__}
CKC = ("math_fidelity", "fp32_dest_acc_en", "packer_l1_acc", "math_approx_mode", "dst_full_sync_en")
def ckc(x):
    """A compute kernel config's fields; its repr is only the object address."""
    return {"CKC": {a: str(getattr(x, a)).split(".")[-1] for a in CKC if hasattr(x, a)}}
def arginfo(x, depth=0):
    if isinstance(x, ttnn.Tensor): return {"T": tinfo(x)}
    if hasattr(x, "math_fidelity"): return ckc(x)
    if isinstance(x, (list, tuple)) and depth < 2 and len(x) <= 16: return [arginfo(y, depth + 1) for y in x]
    if isinstance(x, (int, float, bool, str)) or x is None: return x
    r = repr(x)
    return r if len(r) < 1500 else r[:1500] + "..."
def skey(x, depth=0):
    """Cheap identity of an argument for signature dedup: tensor shape+dtype+memory layout, scalars by value."""
    if isinstance(x, ttnn.Tensor):
        try: return (tuple(x.shape), int(x.dtype.value) if hasattr(x.dtype, "value") else str(x.dtype),
                     x.is_sharded() if x.storage_type() == ttnn.StorageType.DEVICE else None)
        except Exception: return "T?"
    if isinstance(x, (list, tuple)):
        return (len(x),) + tuple(skey(y, depth + 1) for y in x[:4]) if depth < 2 else len(x)
    if isinstance(x, (int, float, bool, str)) or x is None: return x
    if hasattr(x, "math_fidelity"): return str(ckc(x))
    return type(x).__name__ + ":" + str(hash(repr(x)) if depth == 0 else "")
KEYS = ("DEVICE KERNEL DURATION [ns]", "DEVICE FW DURATION [ns]", "DEVICE TRISC0 KERNEL DURATION [ns]",
        "DEVICE TRISC1 KERNEL DURATION [ns]", "DEVICE TRISC2 KERNEL DURATION [ns]",
        "DEVICE BRISC KERNEL DURATION [ns]", "DEVICE NCRISC KERNEL DURATION [ns]")
SHORT = ("k", "fw", "t0", "t1", "t2", "br", "nc")
F = {"sig": None, "ops": None, "progs": None}
SIGS = {}; ST = {"on": False, "depth": 0, "last": 0, "flushed": 0, "batch": 0, "nprog": 0, "nops": 0, "missing": 0}
def drain():
    ttnn.synchronize_device(DEV["d"])
    for attempt in range(4):  # the read asks ARC for the clock; on a loaded box ARC can miss its 1 s deadline
        try:
            ttnn.ReadDeviceProfiler(DEV["d"]); break
        except RuntimeError as e:
            if not any(m in str(e) for m in ("ARC to respond", "Failed to get AICLK")) or attempt == 3: raise
            log(ev="arc_retry", attempt=attempt); time.sleep(2)
    hi = OPID(); n = 0; seen = set()
    for chip, progs in ttnn.get_latest_programs_perf_data().items():
        for p in progs:
            r = p.program_analyses_results; u = p.program_execution_uid
            d = [u.runtime_id, ST["batch"], p.core_count]
            for k in KEYS:
                d.append(r[k].duration if k in r else None)
            kk = r.get("DEVICE KERNEL DURATION [ns]")
            d += [kk.start_timestamp, kk.end_timestamp] if kk is not None else [None, None]
            if F["progs"]: F["progs"].write(json.dumps(d) + "\n")
            seen.add(u.runtime_id >> 10); n += 1   # mesh workloads carry (device op id << 10) | sub-id
    # every id handed out since the last flush should have come back once
    miss = sum(1 for i in range(ST["flushed"], hi) if i not in seen)
    if miss and ST["on"]:
        ST["missing"] += miss
        # a profiler buffer that overflowed drops a run of programs; shrink the batch. A stray id or two is
        # an id consumed without a launch, not an overflow.
        if miss > 0.01 * (hi - ST["flushed"]) and FLUSH[0] > 50:
            FLUSH[0] //= 2; log(ev="flush_missing", missing=miss, expected=hi - ST["flushed"], new_flush=FLUSH[0])
    ST["flushed"] = hi; ST["batch"] += 1; ST["nprog"] += n
def emit(name, a, k, id0, id1):
    site = callsite(); reg = "/".join(REG)
    key = (name, tuple(site), reg, tuple(skey(x) for x in a), tuple((kk, skey(v)) for kk, v in k.items()))
    sid = SIGS.get(key)
    if sid is None:
        sid = SIGS[key] = len(SIGS)
        F["sig"].write(json.dumps(dict(sig=sid, op=name, site=site, reg=reg, args=[arginfo(x) for x in a],
                                       kw={kk: arginfo(v) for kk, v in k.items()}), default=str) + "\n")
    F["ops"].write(f"[{sid},{id0},{id1},{CUR['cyc']},{CUR['step']}]\n"); ST["nops"] += 1
    return sid
def make(orig):
    def call(self, *a, **k):
        if not ST["on"] or ST["depth"] > 0:
            return orig(self, *a, **k)
        ST["depth"] += 1
        try:
            id0 = OPID()
            if id0 > ST["last"]:
                emit("<unhooked>", (), {}, ST["last"], id0)
            out = orig(self, *a, **k)
            id1 = OPID(); ST["last"] = id1
            if id1 > id0:
                sid = emit(self.python_fully_qualified_name, a, k, id0, id1)
                if sid not in OUTS:
                    OUTS.add(sid); F["sig"].write(json.dumps(dict(sig=sid, out=arginfo(out)), default=str) + "\n")
            if id1 - ST["flushed"] >= FLUSH[0]:
                drain()
            return out
        finally:
            ST["depth"] -= 1
    return call
OUTS = set()
D.FastOperation.__call__ = make(D.FastOperation.__call__)
D.Operation.__call__ = make(D.Operation.__call__)

state = W._WorkerState("tenstorrent")
DEV = {}
t = time.monotonic(); DEV["d"] = T.get_device(); log(ev="device_open", s=time.monotonic() - t)
def _fdnode(fd):
    try: l = os.readlink(f"/proc/self/fd/{fd}")
    except OSError: return None
    return int(l.rsplit("/", 1)[1]) if l.startswith("/dev/tenstorrent/") else None
opened = sorted({n for n in map(_fdnode, os.listdir("/proc/self/fd")) if n is not None})
NODE = opened[0]; NODES[:] = opened; log(ev="nodes_open", nodes=opened, grid=str(DEV["d"].compute_with_storage_grid_size()))
def lever_set(spec):
    import re
    toks = re.findall(r"([+-]?)([A-Za-z0-9_]+)", spec)
    out = T.parse_levers(toks[0][1])
    for sign, name in toks[1:]:
        out = out - T.parse_levers(name) if sign == "-" else out | T.parse_levers(name)
    return sorted(out)
LEVER_SET = None if LEVER_SPEC is None else lever_set(LEVER_SPEC)
if LEVER_SET is not None and not PV2:
    sys.exit(f"L= arms build Protenix-v2 only; {a.model} reads no tenstorrent.LEVERS")
if PV2:
    T.set_fast_mode(FAST)  # what Worker.load_model does; without it a fast arm folds exact
    state.model = P.Protenix.load_from_checkpoint(
        cfg0["protenix_ckpt"], **({} if LEVER_SET is None else dict(levers=LEVER_SET)))
    state.model_id = cfg0["model"]; state.config_hash = W.run_config_hash(cfg0)
else:  # JapanFold's own load, as bench.py
    state.load_model(dict(cfg0, fast=FAST))
state.bind_run("spd-census", dict(cfg0, fast=FAST))
DEV["d"] = T.get_device()  # a load that reopens the chip leaves the handle above freed
m = state.model
log(ev="build", model=a.model, fast=T._FAST_MODE if PV2 else getattr(m, "_fast", T._FAST_MODE), levers=sorted(getattr(m, "_levers", ())),
    torch_threads=torch.get_num_threads(), affinity=len(os.sched_getaffinity(0)))
drain()

for name, cyc, steps in FOLDS:
    rcfg = dict(cfg0, seed=a.seed, fast=FAST)
    rcfg.update({k: v for k, v in (("recycling_steps", cyc), ("sampling_steps", steps)) if v is not None})
    sdir = OUT / f"struct_{name}"; sdir.mkdir(exist_ok=True); rcfg["struct_dir"] = str(sdir)
    CUR.update(cyc=-1, step=-1)
    for kk in ("sig", "ops", "progs"):
        F[kk] = open(OUT / f"{kk}_{name}.jsonl", "w", buffering=1 << 20)
    SIGS.clear(); OUTS.clear()
    drain(); ST.update(on=True, last=OPID(), nprog=0, nops=0, missing=0, batch=0)
    n0 = len(samples); t0 = time.monotonic(); err = None
    try:
        metrics, best, feats = state.predict_one(YAML, rcfg)
    except Exception:
        import traceback; err = traceback.format_exc()[-3000:]; metrics = {}
    t1 = time.monotonic()
    ST["on"] = False
    try:
        drain()
    except Exception:  # keep the fold's own error: a failing profiler read must not hide it
        import traceback; err = (err or "") + "\ndrain: " + traceback.format_exc()[-1500:]
    clk = sorted(r[NODE] for s_, r in samples[n0:] if t0 <= s_ <= t1)
    for kk in F:
        F[kk].close(); F[kk] = None
    log(ev="fold", fold=name, wall_s=t1 - t0, err=err, n_ops=ST["nops"], n_sigs=len(SIGS), n_progs=ST["nprog"],
        missing=ST["missing"], flush=FLUSH[0], n_flush=ST["batch"], cycles=CUR["cyc"] + 1, steps=CUR["step"] + 1,
        aiclk_n=len(clk), aiclk_median=clk[len(clk) // 2] if clk else None, aiclk_min=clk[0] if clk else None,
        aiclk_max=clk[-1] if clk else None, maxrss_gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
        metrics={k: metrics.get(k) for k in ("plddt", "ptm", "iptm", "n_residues", "msa_depth") if k in metrics})
def _plain(v, depth=0):
    """A stats container as JSON: tuple keys as strings, nested one level deep."""
    if isinstance(v, dict):
        return {str(k): (_plain(x, depth + 1) if depth < 2 else str(x)) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x, depth + 1) if depth < 2 else str(x) for x in v]
    return v if isinstance(v, (int, float, bool, str)) or v is None else str(v)
# Every module-level served/declined counter of the engine after the folds (warm + full): which fused kernels took
# this model's shapes and which fell back, keyed by the clause that refused them where the counter records it.
STATS = {}
for mn, mod in list(sys.modules.items()):
    if not mn.startswith("tt_bio.") or mod is None:
        continue
    for k, v in list(vars(mod).items()):
        if k.isupper() and any(t in k for t in ("STATS", "REJECT", "DECLIN", "SERVED")) and isinstance(v, (dict, list)) and v:
            pv = _plain(v)
            if any(x not in (0, None, [], {}, "0") for x in (pv.values() if isinstance(pv, dict) else pv)):
                STATS[f"{mn[7:]}.{k}"] = pv
log(ev="stats", stats=STATS)
log(ev="end")
os._exit(0)
