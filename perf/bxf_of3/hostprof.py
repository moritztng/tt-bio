#!/usr/bin/env python3
"""Where OpenFold3's page fold spends HOST time (bxf-of3 pass 4).

Pass 3 showed the fold is host-dispatch-bound: three folds of identical work, the device clock
pinned at 1343-1350 MHz throughout, ran 7.73, 11.62 and 16.68 s as host load climbed. The clock is
the device's speed and it never moved, so the extra seconds were the host failing to feed the card.
That says the limiter sits on the host. It does not say WHICH host cost, and on a shared box no
wall can tell them apart.

This file puts CPU time beside the wall, because CPU time is what co-tenants steal last:

  per fold      main-thread CPU, whole-process CPU, CPU per thread NAME, wall, AICLK sampled during
  over the run  py-spy (--nonblocking, so the process is never paused) for the frames themselves

How to read the three outcomes:

  MAIN cpu/fold near the wall          the host thread IS the fold. Cut host work; the py-spy top
                                       frames name it. This is the shape of Boltz-2's -3.4 % win.
  MAIN low, process CPU near the wall  the cost is in other threads (ttnn's completion reader).
  process CPU well under the wall      nobody is busy: the fold really does wait on the device, and
                                       pass 3's load sensitivity was contention on the dispatch
                                       path rather than host compute.

The timed region is the served one, predict_one (featurise + fold + CIF write), so the prep and the
write that an overlap lever (L1) could hide sit inside the number rather than beside it.
build_fold's `hoist` would have split them off, but it raises for every model except protenix-v2,
so that split comes from the py-spy frames instead.

    TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/hostprof.py --tree $WT --out out/n.json --repeat 4 \
        --spy /home/ttuser/.local/bin/py-spy
"""
import argparse, ctypes, json, os, resource, signal, statistics, subprocess, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--model", default="openfold3")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1,
                    help="diffusion samples per fold; the served path, trace on, one fold carries all")
    ap.add_argument("--label", default="hostprof")
    ap.add_argument("--spy", default="", help="py-spy binary; omit to skip the frame profile")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)   # let a non-child py-spy attach

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))            # perf/ for clocksample
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "bzg_hostcpu"))

    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from attrib import per_name, summarize, threading_native_id, threads_cpu
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"
    assert Path(B.__file__).resolve().is_relative_to(tree), f"tt_baseline came from {B.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import torch
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
    main_tid = threading_native_id()
    tick = os.sysconf("SC_CLK_TCK")

    def main_cpu():
        s = open(f"/proc/self/task/{main_tid}/stat").read()
        f = s[s.rindex(")") + 2:].split()
        return (int(f[11]) + int(f[12])) / tick

    def proc_cpu():
        r = resource.getrusage(resource.RUSAGE_SELF)
        return r.ru_utime + r.ru_stime

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_{a.model}_{a.size}"
    one_fold, meta = B.build_fold(a.model, msa_dir, tgt, a3m, samples=a.samples, fast=a.fast)[:2]

    rec = {"label": a.label, "model": a.model, "tree": str(tree), "fast": a.fast,
           "size": a.size, "target": a.target, "samples": a.samples, "pid": os.getpid(),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "torch_threads": torch.get_num_threads(), "ncpu": os.cpu_count(),
           "omp": os.environ.get("OMP_NUM_THREADS"),
           "timed_region": meta.get("timed_region"),
           "sampling_steps": B.SAMPLING_STEPS, "recycling_steps": meta.get("recycling_steps"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "folds": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def dump():
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, a.out)

    def one(tag):
        th0, m0, p0 = threads_cpu(), main_cpu(), proc_cpu()
        with clocksample.during(period=1.0) as clk:
            t0 = time.perf_counter()
            fold_s, m = one_fold()
            wall = time.perf_counter() - t0
        th1, m1, p1 = threads_cpu(), main_cpu(), proc_cpu()
        cs = clk.summary().get(0) or {}
        r = {"tag": tag, "fold_s": round(fold_s, 3), "wall_s": round(wall, 3),
             "main_cpu_s": round(m1 - m0, 3), "proc_cpu_s": round(p1 - p0, 3),
             "main_cpu_frac": round((m1 - m0) / wall, 3), "proc_cpu_frac": round((p1 - p0) / wall, 3),
             "threads_cpu_s": per_name(th0, th1, main_tid, 1),
             "plddt": m.get("plddt", m.get("complex_plddt")),
             "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
             "loadavg": open("/proc/loadavg").read().split()[:3]}
        print(f"[{a.label}] {tag} wall {r['wall_s']}s fold {r['fold_s']}s main {r['main_cpu_s']}s "
              f"({r['main_cpu_frac']}) proc {r['proc_cpu_s']}s ({r['proc_cpu_frac']}) "
              f"aiclk {r['aiclk']['median']} load {r['loadavg'][0]} thr {r['threads_cpu_s']}", flush=True)
        return r

    rec["cold"] = one("cold")
    dump()

    sp = raw = None
    if a.spy:
        raw = a.out.with_suffix(".spy.txt")
        sp = subprocess.Popen([a.spy, "record", "--pid", str(os.getpid()), "--nonblocking",
                               "--threads", "--format", "raw", "--rate", "100",
                               "--output", str(raw), "--duration",
                               str(int(rec["cold"]["wall_s"] * a.repeat * 2 + 60))],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(3)

    for i in range(a.repeat):
        rec["folds"].append(one(f"warm{i}"))
        dump()

    walls = [f["wall_s"] for f in rec["folds"]]
    rec["median"] = {"wall_s": round(statistics.median(walls), 3),
                     "fold_s": round(statistics.median([f["fold_s"] for f in rec["folds"]]), 3),
                     "main_cpu_s": round(statistics.median([f["main_cpu_s"] for f in rec["folds"]]), 3),
                     "proc_cpu_s": round(statistics.median([f["proc_cpu_s"] for f in rec["folds"]]), 3),
                     "spread_s": round(max(walls) - min(walls), 3),
                     "aiclk": statistics.median([f["aiclk"]["median"] for f in rec["folds"]
                                                 if f["aiclk"]["median"]] or [0])}
    dump()

    if sp is not None:
        if sp.poll() is None:
            sp.send_signal(signal.SIGINT)      # py-spy writes its output on SIGINT
            try:
                sp.wait(timeout=90)
            except subprocess.TimeoutExpired:
                sp.kill()
        rec["spy"] = {"rc": sp.returncode, "raw": str(raw), "main_tid": main_tid,
                      "stderr": sp.stderr.read().decode()[-400:]}
        if raw.exists():
            rec["spy"]["summary"] = summarize(raw, main_tid)
        dump()
    print(f"[{a.label}] MEDIAN {rec['median']}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
