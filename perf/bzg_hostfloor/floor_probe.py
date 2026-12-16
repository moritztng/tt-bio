#!/usr/bin/env python3
"""BZG host floor: where the main (dispatch) thread's CPU goes in a warm Boltz-2 fold, and how much of it is work.

SCALE32 reads ~5 s of main-thread CPU per cfcb_512 fold. CPU time counts a thread that busy-polls the device
(command-queue space, completion reads) the same as a thread that dispatches, so that number is a floor only if
the main thread is never spinning. This probe splits it, unsynced (nothing added to the fold):

  plain  warm folds: wall, main-thread CPU, process CPU, per-thread CPU (/proc/self/task), AICLK during, CIF
         digests, and main-thread CPU per stage (inclusive and exclusive, top-level wrappers only, no syncs).
  spy    the same folds with py-spy (--native) attached to this process: main-thread samples grouped by what the
         thread is doing in C++ (waiting on the device vs issuing ops vs host torch). Sampling pauses the process,
         so spy walls are not reported as time.

Usage (one chip, recipe from SCALE32.md):
  taskset -c k,k+32 env OMP_NUM_THREADS=2 python perf/bzg_hostfloor/floor_probe.py --tree . --out out/x.json \\
      --spy /home/ttuser/bzg/bzg-host-floor/spy/bin/py-spy
"""
from __future__ import annotations

import argparse, ctypes, hashlib, importlib, json, os, subprocess, sys, threading, time
from collections import Counter
from pathlib import Path

B2, TT = "tt_bio.boltz2", "tt_bio.tenstorrent"
STAGES = [("state", "prepare"), ("mod", "tt_bio.main:to_batch"), ("mod", "tt_bio.main:write_result"),
          ("mod", f"{B2}:InputEmbedder.forward"), ("mod", f"{TT}:TrunkModule.forward"),
          ("mod", f"{TT}:MSAModule.forward"), ("mod", f"{TT}:PairformerModule.forward"),
          ("mod", f"{B2}:DistogramModule.forward"), ("mod", f"{B2}:DiffusionConditioning.forward"),
          ("mod", f"{B2}:AtomDiffusion.sample"), ("mod", f"{B2}:ConfidenceModule.forward")]

# Leaf-side buckets for a main-thread native stack, checked in order against the whole stack string.
BUCKETS = [
    ("wait:issue-queue-full", ("fetch_queue_reserve_back", "issue_queue_reserve", "wrap_issue_queue",
                               "issue_queue_wait")),
    ("wait:finish/read", ("finish", "Finish", "read_completion", "completion_queue_wait", "wait_for_",
                          "EnqueueReadBuffer", "enqueue_read_buffer", "read_buffer", "Tensor::cpu",
                          "synchronize", "loop_and_wait")),
    ("trace:replay", ("replay_trace", "execute_trace", "enqueue_trace")),
    ("ttnn:dispatch", ("enqueue_program", "EnqueueProgram", "enqueue_mesh_workload", "launch_op",
                       "launch_on_device", "compute_program_hash", "program_cache", "create_program",
                       "override_runtime", "device_operation", "ttnn::", "tt::tt_metal")),
    ("torch:host", ("at::", "c10::", "torch::", "mkl", "omp", "gomp", "blas")),
    ("python", ("_PyEval", "PyObject", "_Py", "Py")),
]


def bucket(stack: str) -> str:
    for name, keys in BUCKETS:
        if any(k in stack for k in keys):
            return name
    return "other"


def threads_cpu() -> dict[int, list]:
    tick = os.sysconf("SC_CLK_TCK")
    out = {}
    for t in os.listdir("/proc/self/task"):
        try:
            s = open(f"/proc/self/task/{t}/stat").read()
            comm = s[s.index("(") + 1:s.rindex(")")]
            f = s[s.rindex(")") + 2:].split()
            out[int(t)] = [comm, (int(f[11]) + int(f[12])) / tick]
        except (OSError, ValueError):
            pass
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--warm", type=int, default=4, help="plain warm folds after the discarded cold one")
    ap.add_argument("--spy-folds", type=int, default=2)
    ap.add_argument("--spy", default=None, help="py-spy binary; omit to skip the spy arm")
    ap.add_argument("--rate", type=int, default=200)
    ap.add_argument("--sync-folds", type=int, default=0,
                    help="folds with every trunk layer synced on both sides: issue CPU per layer, census method")
    ap.add_argument("--ab-trunk-trace", type=int, default=0,
                    help="rounds of interleaved folds with the trunk_trace lever off / on (one process)")
    ap.add_argument("--ab-on-only", action="store_true", help="every A/B round on (no eager trunk between replays)")
    ap.add_argument("--ab-keep-cache", type=int, default=0,
                    help="rounds of interleaved folds with Boltz-2's per-fold program-cache clear on / off")
    ap.add_argument("--timing-lock", default=None, help="flock taken after the cold fold, held to the end")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    # Let a non-child py-spy attach (yama ptrace_scope 1 allows only ancestors otherwise).
    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)

    tree = a.tree.resolve()
    for p in (tree, tree / "scripts" / "gpu_vs_tt", tree / "perf"):
        sys.path.insert(0, str(p))
    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import _resolve_sampling_steps, _resolve_recycling_steps
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(tree / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=None)
    fix = tree / "perf" / "size512" / "fixtures"
    one_fold, meta, state = B.build_fold("boltz2", tree / f".msa_hostfloor_{a.size}",
                                         fix / f"{a.target}_{a.size}.yaml", fix / f"{a.target}_{a.size}.a3m",
                                         recycling_steps=None)[:3]
    struct_dir = Path(meta["struct_dir"])
    main_tid = threading.get_native_id()

    # Stage wrappers: thread CPU only, no device sync, so the fold runs exactly as shipped.
    st = {}
    stack = []

    def wrap(key, fn):
        def w(*args, **kw):
            if threading.get_native_id() != main_tid or key in stack:
                return fn(*args, **kw)
            c0, t0 = time.thread_time(), time.perf_counter()
            stack.append([key, 0.0])
            try:
                return fn(*args, **kw)
            finally:
                _, child = stack.pop()
                dc = time.thread_time() - c0
                r = st.setdefault(key, {"cpu": 0.0, "self_cpu": 0.0, "wall": 0.0, "n": 0})
                r["cpu"] += dc; r["self_cpu"] += dc - child; r["wall"] += time.perf_counter() - t0; r["n"] += 1
                if stack:
                    stack[-1][1] += dc
        return w

    missing = []
    for kind, spec in STAGES:
        if kind == "state":
            owner, attr, key = state, spec, f"state.{spec}"
        else:
            mod, path = spec.split(":")
            owner = importlib.import_module(mod)
            *cls, attr = path.split(".")
            key = path
            try:
                for c in cls:
                    owner = getattr(owner, c)
            except AttributeError:
                missing.append(spec); continue
        if not hasattr(owner, attr):
            missing.append(spec); continue
        setattr(owner, attr, wrap(key, getattr(owner, attr)))

    import importlib.metadata as im
    res = {"tree": str(tree), "target": a.target, "size": a.size, "ttnn": im.version("ttnn"),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "omp": os.environ.get("OMP_NUM_THREADS"),
           "affinity": sorted(os.sched_getaffinity(0)), "recycling_steps": meta["recycling_steps"],
           "sampling_steps": B.SAMPLING_STEPS, "missing_stages": missing, "main_tid": main_tid,
           "main_ident": threading.main_thread().ident, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "folds": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    flush = lambda: a.out.write_text(json.dumps(res, indent=1))

    def one(tag):
        st.clear()
        th0, p0, m0 = threads_cpu(), time.process_time(), time.thread_time()
        with clocksample.during(period=1.0) as clk:
            fold_s, m = one_fold()
        m1, p1, th1 = time.thread_time(), time.process_time(), threads_cpu()
        cs = clk.summary().get(0) or {}
        per = sorted(((round(v[1] - th0.get(t, [0, 0])[1], 2), t, v[0]) for t, v in th1.items()), reverse=True)
        return {"tag": tag, "fold_s": round(fold_s, 3), "main_cpu_s": round(m1 - m0, 3),
                "proc_cpu_s": round(p1 - p0, 3), "threads_top": [x for x in per[:6] if x[0] > 0.05],
                "n_threads": len(th1), "plddt": m.get("complex_plddt", m.get("plddt")),
                "cif_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:16]
                               for p in sorted(struct_dir.glob("*.cif"))},
                "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
                "loadavg": open("/proc/loadavg").read().split()[:3],
                "stages": {k: {kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in v.items()}
                           for k, v in st.items()}}

    res["cold"] = one("cold"); flush()
    if a.timing_lock:                      # JIT and load stay outside the shared timing window
        import fcntl
        lk = open(a.timing_lock, "a")
        t0 = time.time(); fcntl.flock(lk, fcntl.LOCK_EX)
        res["timing_lock_wait_s"] = round(time.time() - t0, 1)
        res["loadavg_at_lock"] = open("/proc/loadavg").read().split()[:3]
    for i in range(a.warm):
        res["folds"].append(one(f"warm{i}")); flush()
        f = res["folds"][-1]
        print(f"warm{i} {f['fold_s']}s main {f['main_cpu_s']} proc {f['proc_cpu_s']} aiclk {f['aiclk']}", flush=True)

    if a.spy and a.spy_folds:
        raw = a.out.with_suffix(".spy.txt")
        dur = int(max(f["fold_s"] for f in res["folds"]) * a.spy_folds * 1.6) + 10
        sp = subprocess.Popen([a.spy, "record", "--pid", str(os.getpid()), "--native", "--threads",
                               "--rate", str(a.rate), "--format", "raw", "--duration", str(dur), "-o", str(raw)],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(3)
        spy_folds = [one(f"spy{i}") for i in range(a.spy_folds)]
        sp.send_signal(2)
        _, err = sp.communicate(timeout=120)
        res["spy"] = {"folds": spy_folds, "rc": sp.returncode, "stderr": err.decode()[-400:], "raw": str(raw)}
        if raw.exists():
            res["spy"]["summary"] = summarize(raw, res["main_ident"], main_tid)
        flush()
    if a.ab_trunk_trace:
        holders = [o for o in [state.model, *vars(state.model).values()]
                   if isinstance(getattr(o, "_levers", None), frozenset)]
        base = {id(o): o._levers - {"trunk_trace"} for o in holders}

        def arm(on):
            for o in holders:
                o._levers = base[id(o)] | {"trunk_trace"} if on else base[id(o)]
        res["ab"] = []
        # The first "on" fold captures (two eager passes, one measured, one replayed); it is tagged so.
        for i in range(a.ab_trunk_trace + 1):
            for on in ((True,) if i == 0 or a.ab_on_only else (False, True)):
                arm(on)
                f = one(("capture" if i == 0 else "on" if on else "off") + str(i))
                f["trunk_trace"] = on
                res["ab"].append(f); flush()
                print(f"{f['tag']} {f['fold_s']}s main {f['main_cpu_s']} proc {f['proc_cpu_s']} "
                      f"trunk {f['stages'].get('TrunkModule.forward')} cif {list(f['cif_sha256'].values())} "
                      f"aiclk {f['aiclk']}", flush=True)
        arm(False)

    if a.ab_keep_cache:
        res["keep"] = []
        for i in range(a.ab_keep_cache):
            for keep in (False, True):
                os.environ["TT_BIO_BOLTZ2_KEEP_PROGRAM_CACHE"] = "1" if keep else "0"
                f = one(("keep" if keep else "clear") + str(i))
                f["keep_cache"] = keep
                res["keep"].append(f); flush()
                print(f"{f['tag']} {f['fold_s']}s main {f['main_cpu_s']} cif {list(f['cif_sha256'].values())} "
                      f"aiclk {f['aiclk']}", flush=True)

    if a.sync_folds:
        import ttnn
        dev = T.get_device()
        lay = {}

        def synced(key, fn):
            def w(*args, **kw):
                if T.CAPTURING[0]:
                    return fn(*args, **kw)
                ttnn.synchronize_device(dev)
                c0, t0 = time.thread_time(), time.perf_counter()
                try:
                    return fn(*args, **kw)
                finally:
                    c1 = time.thread_time()
                    ttnn.synchronize_device(dev)
                    r = lay.setdefault(key, {"issue_cpu": 0.0, "wall": 0.0, "sync_cpu": 0.0, "n": 0})
                    r["issue_cpu"] += c1 - c0; r["sync_cpu"] += time.thread_time() - c1
                    r["wall"] += time.perf_counter() - t0; r["n"] += 1
            return w
        for name in ("PairformerLayer", "MSALayer"):
            cls = getattr(T, name)
            cls.__call__ = synced(name, cls.__call__)
        res["sync"] = []
        for i in range(a.sync_folds):
            lay.clear()
            f = one(f"sync{i}")
            f["layers"] = {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in lay.items()}
            res["sync"].append(f); flush()
            print(f"sync{i} {f['fold_s']}s main {f['main_cpu_s']} layers {f['layers']}", flush=True)
    return 0


def summarize(raw: Path, ident: int, tid: int) -> dict:
    """Group samples by thread, and the main thread's samples by bucket and by top native leaf frames."""
    by_thread, buckets, leaves, outer = Counter(), Counter(), Counter(), Counter()
    tags = {hex(ident).lower(), hex(tid).lower(), str(tid)}
    for line in raw.read_text().splitlines():
        stack, _, n = line.rpartition(" ")
        if not n.isdigit():
            continue
        n = int(n)
        frames = stack.split(";")
        head = frames[0]
        by_thread[head] += n
        if not any(t in head.lower() for t in tags):
            continue
        buckets[bucket(stack)] += n
        leaves[";".join(f.split(" (")[0] for f in frames[-3:])] += n
        py = [f for f in frames if ".py:" in f]
        outer[py[-1].split(" (")[0] if py else "-"] += n
    return {"threads": by_thread.most_common(8), "main_buckets": buckets.most_common(),
            "main_leaves": leaves.most_common(40), "main_py_innermost": outer.most_common(30)}


if __name__ == "__main__":
    sys.exit(main())
