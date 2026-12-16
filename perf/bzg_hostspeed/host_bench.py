#!/usr/bin/env python3
"""BZG host speed: how much of a warm Boltz-2 fold on a Galaxy chip is set by the host CPU, and which
per-process placement gives it back. One chip per process (TT_VISIBLE_DEVICES), model loaded once.

Arms are switched inside the process between folds, interleaved round by round:
  asis   leave affinity and threads as launched (validates a launch line: taskset + OMP_NUM_THREADS)
  free   default affinity (every CPU), torch threads at the process default
  core   every thread of the process pinned to one physical core and its SMT sibling (2 CPUs),
         torch intra-op threads 2: the full-Galaxy share (32 chips on 32 cores)
  core1  core with torch intra-op threads 1
  ccd    every thread pinned to the chip's CCD (4 cores, 8 CPUs), torch threads 2
  fill   core + a nice-19 spinner on the main thread's CPU. It only runs while the main thread sleeps,
         so the core never drops into a C-state or a lower P-state between device waits. Diagnostic
         for C-state / frequency-ramp cost; not a recipe.
  hog    core + a nice-0 spinner on the SMT sibling (confounded: the other threads then queue on the
         main thread's CPU; use solo/solohog for the slope).
  solo   main thread alone on one CPU, every other thread on the rest of the CCD (off its core)
  solohog  solo + a nice-0 spinner on the main thread's SMT sibling: only the main thread slows, by a
         measurable factor (its CPU time grows); d(wall)/d(main CPU) is how much of the fold the host sets.

Per fold: wall, main-thread CPU, process CPU, main-thread voluntary/involuntary switches and
migrations, AICLK sampled during the fold, the CPU clock of the core the main thread ran on (sampled
during the fold), CIF digest. Optional: py-spy (non-blocking) over the warm folds of one arm.
"""
from __future__ import annotations

import argparse, ctypes, hashlib, json, os, subprocess, sys, threading, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts" / "gpu_vs_tt"))
sys.path.insert(0, str(ROOT / "perf"))

NCPU = os.cpu_count()
NCORE = NCPU // 2                                # SMT2: CPU c and c + NCORE share a core


def siblings(core):
    return {core, core + NCORE}


def ccd_cpus(core):
    lst = Path(f"/sys/devices/system/cpu/cpu{core}/cache/index3/shared_cpu_list").read_text().strip()
    out = set()
    for part in lst.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def pin_all(cpus, main_cpu=None):
    """Pin every thread of this process (Linux sched_setaffinity is per thread)."""
    me = threading.get_native_id()
    for tid in os.listdir("/proc/self/task"):
        try:
            os.sched_setaffinity(int(tid), {main_cpu} if (main_cpu is not None and int(tid) == me) else cpus)
        except OSError:
            pass


def thread_stat(tid):
    st = Path(f"/proc/self/task/{tid}/status").read_text()
    sw = {l.split(":")[0]: int(l.split()[1]) for l in st.splitlines() if "ctxt_switches" in l}
    mig = None
    try:
        for l in Path(f"/proc/self/task/{tid}/sched").read_text().splitlines():
            if l.startswith("se.nr_migrations"):
                mig = int(l.split()[-1])
    except OSError:
        pass
    return sw.get("voluntary_ctxt_switches", 0), sw.get("nonvoluntary_ctxt_switches", 0), mig


class CpuClock:
    """Sample the cpufreq of whichever CPU the main thread is on, every `period` s."""

    def __init__(self, tid, period=0.05):
        self.tid, self.period, self.mhz, self.cpus = tid, period, [], {}
        self._stop = threading.Event()

    def _run(self):
        while not self._stop.is_set():
            try:
                cpu = int(Path(f"/proc/self/task/{self.tid}/stat").read_text().rsplit(")", 1)[1].split()[36])
                self.cpus[cpu] = self.cpus.get(cpu, 0) + 1
                self.mhz.append(int(Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq").read_text()) // 1000)
            except (OSError, ValueError, IndexError):
                pass
            self._stop.wait(self.period)

    def __enter__(self):
        self._t = threading.Thread(target=self._run, daemon=True); self._t.start(); return self

    def __exit__(self, *e):
        self._stop.set(); self._t.join()

    def summary(self):
        s = sorted(self.mhz)
        return {"median": s[len(s) // 2] if s else None, "p10": s[len(s) // 10] if s else None,
                "n": len(s), "distinct_cpus": len(self.cpus)}


def thread_cpu():
    """CPU seconds per thread name (comm) of this process."""
    tick, out = os.sysconf("SC_CLK_TCK"), {}
    for tid in os.listdir("/proc/self/task"):
        try:
            st = Path(f"/proc/self/task/{tid}/stat").read_text()
        except OSError:
            continue
        comm, rest = st[st.index("(") + 1:st.rindex(")")], st[st.rindex(")") + 2:].split()
        out[comm] = out.get(comm, 0.0) + (int(rest[11]) + int(rest[12])) / tick
    return out


def spinner(cpu, nice):
    return subprocess.Popen([sys.executable, "-c",
                             f"import os; os.sched_setaffinity(0, {{{cpu}}}); os.nice({nice})\nwhile True: pass"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--core", type=int, required=True, help="physical core for the core/fill/hog arms")
    ap.add_argument("--arms", default="free,core,ccd,fill,hog")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--single", action="store_true", help="their protocol: fold the query alone")
    ap.add_argument("--pyspy", default=None, help="py-spy binary; profiles the warm folds of --pyspy-arm")
    ap.add_argument("--pyspy-arm", default="core")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    arms = a.arms.split(",")

    import torch
    import tt_baseline as B
    import clocksample
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    snap = list(sys.path)
    sys.path.insert(0, str(ROOT / "perf" / "other512"))
    from fold_ab_multi import patch_boltz2_cfg
    sys.path[:] = snap
    patch_boltz2_cfg(diffusion_trace=None)          # shipped default (traced on Blackhole)
    fix = ROOT / "perf" / "size512" / "fixtures"
    a3m, msa_dir = fix / "cdk2x2_512.a3m", ROOT / f".msa_bzg_hostspeed_{a.core}"
    if a.single:
        lines = a3m.read_text().splitlines()
        q = next(i for i, l in enumerate(lines) if l.startswith(">"))
        a3m = a.out.parent / f"cdk2x2_512_single_{a.core}.a3m"
        a3m.write_text("\n".join(lines[q:q + 2]) + "\n")
        msa_dir = ROOT / f".msa_bzg_hostspeed_single_{a.core}"
    one_fold, meta, state = B.build_fold("boltz2", msa_dir, fix / "cdk2x2_512.yaml", a3m, samples=1,
                                         trace=None, recycling_steps=B.RECYCLING_STEPS)[:3]
    struct_dir = Path(meta["struct_dir"])
    me = threading.get_native_id()
    all_cpus = set(range(NCPU))
    t_default = torch.get_num_threads()
    out = {"core": a.core, "chip": os.environ.get("TT_VISIBLE_DEVICES"), "single": a.single,
           "omp_env": os.environ.get("OMP_NUM_THREADS"), "torch_threads_default": t_default,
           "ncpu": NCPU, "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
           "threads_after_load": len(os.listdir("/proc/self/task")), "folds": []}
    flush = lambda: a.out.write_text(json.dumps(out, indent=1))

    def setup(arm):
        side = []
        if arm == "asis":                           # whatever the launch line set (taskset, OMP_NUM_THREADS)
            pass
        elif arm == "free":
            pin_all(all_cpus); torch.set_num_threads(t_default)
        elif arm == "ccd":
            pin_all(ccd_cpus(a.core)); torch.set_num_threads(2)
        elif arm in ("solo", "solohog"):            # main thread alone on its core, the rest elsewhere on the CCD
            pin_all(ccd_cpus(a.core) - siblings(a.core), main_cpu=a.core); torch.set_num_threads(2)
            if arm == "solohog":
                side.append(spinner(a.core + NCORE, 0))
        else:                                       # core, core1, fill, hog
            pin_all(siblings(a.core), main_cpu=a.core if arm == "hog" else None)
            torch.set_num_threads(1 if arm == "core1" else 2)
            if arm == "fill":
                side.append(spinner(a.core, 19))
            elif arm == "hog":
                side.append(spinner(a.core + NCORE, 0))
        return side

    def fold(arm, prof=None):
        side = setup(arm)
        try:
            v0, n0, m0 = thread_stat(me)
            tc0 = thread_cpu()
            with clocksample.during(period=0.5) as clk, CpuClock(me) as cc:
                t0, c0, p0 = time.perf_counter(), time.thread_time(), time.process_time()
                _s, m = one_fold()
                wall = time.perf_counter() - t0
                cpu, pcpu = time.thread_time() - c0, time.process_time() - p0
            v1, n1, m1 = thread_stat(me)
            tc1 = thread_cpu()
        finally:
            for p in side:
                p.kill(); p.wait()
        cs = clk.summary().get(0) or {}
        rec = {"arm": arm, "wall_s": round(wall, 3), "main_cpu_s": round(cpu, 3), "process_cpu_s": round(pcpu, 3),
               "vol_sw": v1 - v0, "invol_sw": n1 - n0, "migrations": (m1 - m0) if m0 is not None else None,
               "torch_threads": torch.get_num_threads(), "host_mhz": cc.summary(),
               "affinity": len(os.sched_getaffinity(0)),
               "thread_cpu_s": dict(sorted(((k, round(v - tc0.get(k, 0.0), 2)) for k, v in tc1.items()
                                            if v - tc0.get(k, 0.0) >= 0.05), key=lambda kv: -kv[1])),
               "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
               "loadavg": open("/proc/loadavg").read().split()[:3],
               "cif": [hashlib.sha256(p.read_bytes()).hexdigest()[:16] for p in sorted(struct_dir.glob("*.cif"))]}
        for p in sorted(struct_dir.glob("*.cif")):      # keep one CIF per digest, for the Angstrom check
            keep = a.out.parent / f"{a.out.stem}.{hashlib.sha256(p.read_bytes()).hexdigest()[:16]}.cif"
            if not keep.exists():
                keep.write_bytes(p.read_bytes())
        out["folds"].append(rec); flush()
        print(f"[{arm}] wall {wall:.3f} cpu {cpu:.3f} pcpu {pcpu:.2f} vol {rec['vol_sw']} invol {rec['invol_sw']} "
              f"mig {rec['migrations']} host {rec['host_mhz']['median']} aiclk {cs.get('median')}/{cs.get('min')} "
              f"{rec['cif']}", flush=True)

    fold("cold")
    for r in range(a.rounds):
        for arm in (arms if r % 2 == 0 else arms[::-1]):
            fold(arm)
    if a.pyspy:
        libc = ctypes.CDLL(None)
        libc.prctl(0x59616d61, ctypes.c_ulong(-1 & 0xFFFFFFFFFFFFFFFF), 0, 0, 0)   # PR_SET_PTRACER_ANY
        setup(a.pyspy_arm)
        stem = a.out.with_suffix("")
        prof = subprocess.Popen([a.pyspy, "record", "--pid", str(os.getpid()), "--nonblocking", "--idle",
                                 "--rate", "200", "--format", "raw", "-o", f"{stem}.pyspy.txt"],
                                stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        time.sleep(3)
        for i in range(2):
            fold(f"pyspy_{a.pyspy_arm}")
        prof.send_signal(2); prof.wait(timeout=120)
        out["pyspy"] = f"{stem}.pyspy.txt"
    flush()
    print("DONE", a.out, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
