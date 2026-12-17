#!/usr/bin/env python3
"""Where the serving cell's extra seconds go (BZG row bzg-hostcpu, Step 1).

One process, one chip, the FAIR cfcb_512 B=8 protocol of perf/bzg_cell1/cell1.py, with four arms
interleaved in ABBA rounds so clock and loadavg drift land on every arm alike:

  plain     census protocol: predict_many on batches built once, nothing else on the host.
  cell      the cell loop: next block's featurisation and this block's CIF write on one host thread
            wrapped in hostlane.beside (20 us GIL switch interval while it runs).
  nobeside  the cell loop with the host thread at the interpreter's default switch interval.
  idlehost  the cell loop with featurisation done before the block and the write after it, so the
            host thread is idle during the fold (cell minus contention).

Modifiers: "<arm>+tt" replays the trunk from a capture; "<arm>+oldaug" featurises with the per-uid
conformer augmentation loop instead of the batched augment_conformers; "<arm>+spin|yield|pause|sleep[us]|hybrid[us]"
sets how ttnn's host threads wait for the device (perf/bzg_hostspin/spinwait.c, loaded with LD_PRELOAD).

Every block records wall, the gap to the previous block, main-thread and process CPU, CPU per
thread name, AICLK sampled during it and loadavg. A final optional block runs the cell arm under
py-spy (--nonblocking, so the process is not paused) for what each thread is doing.

    TT_VISIBLE_DEVICES=14 taskset -c 14,46 python perf/bzg_hostcpu/attrib.py --rounds 3 --out out/a.json
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import json
import os
import resource
import shutil
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]


def threads_cpu() -> dict[int, tuple[str, float]]:
    tick = os.sysconf("SC_CLK_TCK")
    out = {}
    for t in os.listdir("/proc/self/task"):
        try:
            s = open(f"/proc/self/task/{t}/stat").read()
            comm = s[s.index("(") + 1:s.rindex(")")]
            f = s[s.rindex(")") + 2:].split()
            out[int(t)] = (comm, (int(f[11]) + int(f[12])) / tick)
        except (OSError, ValueError):
            pass
    return out


def per_name(th0, th1, main_tid, folds):
    """CPU s/fold per thread name: Python's own name where the thread is a Python thread (the OS comm of
    every thread is 'python'), the OS comm for native ones (ttnn's completion reader, OpenMP)."""
    import threading
    pyname = {t.native_id: t.name.split("_")[0] for t in threading.enumerate() if t.native_id}
    agg = defaultdict(float)
    for tid, (comm, c1) in th1.items():
        c0 = th0.get(tid, (comm, 0.0))[1]
        name = "MAIN" if tid == main_tid else pyname.get(tid, "native:" + comm)
        agg[name] += c1 - c0
    return {k: round(v / folds, 3) for k, v in sorted(agg.items(), key=lambda kv: -kv[1]) if v / folds >= 0.01}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--width", type=int, default=8)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--blocks", type=int, default=2, help="blocks per arm per round")
    ap.add_argument("--arms", default="plain,cell,nobeside,idlehost")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--timing-lock", default="", help="flock held (exclusive) around each timed leg")
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--quiet-wait", type=float, default=900.0)
    ap.add_argument("--spy", default="", help="py-spy binary; omit to skip the spy block")
    ap.add_argument("--spy-blocks", type=int, default=2)
    ap.add_argument("--sleep-ns", type=int, default=20000, help="nanosleep of the sleep/hybrid policies")
    ap.add_argument("--hybrid-ns", type=int, default=50000, help="PAUSE phase of a wait under the hybrid policy")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    ctypes.CDLL(None).prctl(0x59616D61, ctypes.c_ulong(-1), 0, 0, 0)   # let a non-child py-spy attach
    work = Path(a.work_dir)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    main_tid = threading_native_id()
    rec: dict = {"chip": os.environ["TT_VISIBLE_DEVICES"], "pid": os.getpid(),
                 "git": (REPO / ".commit").read_text().strip() if (REPO / ".commit").exists() else "",
                 "affinity": sorted(os.sched_getaffinity(0)), "omp": os.environ.get("OMP_NUM_THREADS"),
                 "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "blocks": []}

    def dump():
        tmp = out_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, out_path)

    for p in (REPO, REPO / "scripts" / "gpu_vs_tt", REPO / "perf", REPO / "perf" / "other512"):
        sys.path.insert(0, str(p))
    import torch
    torch.set_grad_enabled(False)
    torch.set_num_threads(a.threads)
    import clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    from fold_ab_multi import patch_boltz2_cfg
    from tt_bio import hostlane
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_recycling_steps,
                             _resolve_sampling_steps, to_batch, write_result)
    from tt_bio.runtime import seed_everything

    assert Path(T.__file__).resolve().is_relative_to(REPO), T.__file__
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "boltz2")
    B.RECYCLING_STEPS = _resolve_recycling_steps(None, "boltz2")
    patch_boltz2_cfg(diffusion_trace=None)
    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_512.yaml", fixdir / f"{a.target}_512.a3m"
    _one, meta, state = B.build_fold("boltz2", work / "msa", tgt, a3m)[:3]
    cfg, arch = meta["job_cfg"], meta["hardware"]
    rec.update(recycling_steps=meta["recycling_steps"], sampling_steps=B.SAMPLING_STEPS,
               samples=meta["diffusion_samples"], seed=cfg.get("seed"))

    host = ThreadPoolExecutor(1, thread_name_prefix="bzg-host")
    nstage = [0]

    def stage_paths() -> list[Path]:
        nstage[0] += 1
        d = work / "inputs" / f"s{nstage[0]}"
        d.mkdir(parents=True)
        ps = []
        for i in range(a.width):
            ps.append(d / f"t{i}.yaml")
            shutil.copy(tgt, ps[-1])
        return ps

    def prep_raw(paths):
        out = []
        for p in paths:
            feats, st = state.prepare(p, method=cfg.get("method"), progress=state.pfn)
            out.append((feats, st, to_batch(feats, state.torch_device)))
        return out

    def write_raw(prepared, preds, sdir: Path):
        sdir.mkdir(parents=True, exist_ok=True)
        for (_f, st, batch), pred in zip(prepared, preds):
            write_result(pred, batch, st, sdir, cfg["output_format"], cfg["write_pae"], cfg["write_pde"],
                         cfg["write_embeddings"], cfg.get("contact_cutoff", 8.0))
        dg = sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sdir.rglob("*.cif"))
        shutil.rmtree(sdir, ignore_errors=True)
        return dg

    prep_b, write_b = hostlane.beside(prep_raw), hostlane.beside(write_raw)
    fixed = prep_raw(stage_paths())             # census batches, built once
    nout = [0]

    def fold(batches):
        if cfg.get("seed") is not None:
            seed_everything(cfg["seed"])
        with torch.no_grad(), state._maybe_ref_bf16():
            return state.model.predict_many(batches)

    def timed(arm, rnd, body):
        sw = (ctypes.c_long * 3)()
        if sw_stats is not None:
            sw_stats(sw)
        th0, ru0, tc0 = threads_cpu(), resource.getrusage(resource.RUSAGE_SELF), time.thread_time()
        with clocksample.during(period=0.5) as clk:
            t0 = time.time()
            extra = body()
            t1 = time.time()
        tc1, ru1, th1 = time.thread_time(), resource.getrusage(resource.RUSAGE_SELF), threads_cpu()
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        r = {"arm": arm, "round": rnd, "t0": t0, "t1": t1, "wall_s": round(t1 - t0, 3),
             "s_per_fold": round((t1 - t0) / a.width, 4), "main_cpu_s": round(tc1 - tc0, 3),
             "proc_cpu_s": round(ru1.ru_utime + ru1.ru_stime - ru0.ru_utime - ru0.ru_stime, 3),
             "threads_per_fold": per_name(th0, th1, main_tid, a.width), "aiclk": med,
             "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
             "loadavg": round(os.getloadavg()[0], 2)}
        if sw_stats is not None:
            sw_stats(sw)
            r["spinwait_per_fold"] = {"calls": sw[0] // a.width, "waits": sw[1] // a.width,
                                      "slept_s": round(sw[2] / 1e9 / a.width, 3)}
        r.update(extra or {})
        return r

    holders = [o for o in [state.model, *vars(state.model).values()]
               if isinstance(getattr(o, "_levers", None), frozenset)]
    base_levers = {id(o): o._levers - {"trunk_trace"} for o in holders}
    rec["base_has_trunk_trace"] = any("trunk_trace" in o._levers for o in holders)

    import tt_bio.data.featurizer as F
    batched_aug = F.augment_conformers

    def loop_aug(ref_pos, resolved_mask, ref_space_uid, generator=None):
        """The per-uid conformer augmentation that augment_conformers replaced (the "+oldaug" arms)."""
        for i in range(torch.max(ref_space_uid)):
            included = ref_space_uid == i
            if torch.sum(included) > 0 and torch.any(resolved_mask[included]):
                ref_pos[included] = F.center_random_augmentation(
                    ref_pos[included][None], resolved_mask[included][None], centering=True,
                    generator=generator)[0]

    # "<arm>+<policy>": how ttnn's host threads wait for the device, switched in-process by the LD_PRELOAD
    # probe perf/bzg_hostspin/spinwait.c (needs TT_METAL_OPERATION_TIMEOUT_SECONDS > 0, which routes every
    # completion-queue and prefetch-queue poll through sched_yield). (mode, a, b) as in spinwait.c.
    sw_set = getattr(ctypes.CDLL(None), "spinwait_set", None)
    sw_stats = getattr(ctypes.CDLL(None), "spinwait_stats", None)
    policies = {"spin": (1, 0, 0), "yield": (0, 0, 0), "pause": (2, 32, 0), "sleep": (3, a.sleep_ns, 0),
                "hybrid": (4, a.sleep_ns, a.hybrid_ns)}
    rec["spinwait"] = {"shim": sw_set is not None,
                       "timeout_knob": os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS"),
                       "sleep_ns": a.sleep_ns, "hybrid_ns": a.hybrid_ns}

    for m in {m for arm in a.arms.split(",") for m in arm.split("+")[1:]}:
        k = m.rstrip("0123456789")  # "sleep<us>" / "hybrid<us>": that nap, or that PAUSE phase, in microseconds
        if m != k and k in ("sleep", "hybrid"):
            us = int(m[len(k):]) * 1000
            policies[m] = (3, us, 0) if k == "sleep" else (4, a.sleep_ns, us)
    for arm in a.arms.split(","):   # fail before the first fold, not after the model load
        if set(arm.split("+")[1:]) - {"tt", "oldaug", *policies}:
            raise SystemExit(f"unknown modifier in {arm!r}")

    def run_arm(arm, rnd, nblocks):
        # "<arm>+tt": the same arm with the Boltz-2 trunk replayed from a capture (lever trunk_trace);
        # "<arm>+oldaug": featurisation with the per-uid conformer augmentation loop;
        # "<arm>+<policy>": the device-wait policy above
        tag, (arm, *mods) = arm, arm.split("+")
        pol = [m for m in mods if m in policies]
        if pol and (sw_set is None or not float(os.environ.get("TT_METAL_OPERATION_TIMEOUT_SECONDS") or 0)):
            raise SystemExit(f"{tag!r} needs LD_PRELOAD=spinwait.so and TT_METAL_OPERATION_TIMEOUT_SECONDS > 0")
        if sw_set is not None:
            sw_set(*map(ctypes.c_long, policies[pol[0] if pol else "yield"]))
        for o in holders:
            o._levers = base_levers[id(o)] | ({"trunk_trace"} if "tt" in mods else set())
        F.augment_conformers = loop_aug if "oldaug" in mods else batched_aug
        blocks = run_arm_(arm, rnd, nblocks)
        for b in blocks:
            b["arm"] = tag
        return blocks

    def run_arm_(arm, rnd, nblocks):
        blocks = []
        if arm == "plain":
            for _ in range(nblocks):
                blocks.append(timed(arm, rnd, lambda: (fold([p[2] for p in fixed]), None)[1]))
            return blocks
        prep = prep_raw if arm == "nobeside" else prep_b
        write = write_raw if arm == "nobeside" else write_b
        if arm == "idlehost":
            for _ in range(nblocks):
                prepared = prep_raw(stage_paths())
                holder = {}
                blocks.append(timed(arm, rnd, lambda: holder.update(p=fold([p[2] for p in prepared])) or None))
                blocks[-1]["digests"] = write_raw(prepared, holder["p"], work / f"o{nout[0]}")
                nout[0] += 1
            return blocks
        nxt = host.submit(prep, stage_paths())
        nxt.result()                             # steady state: the first block's inputs are ready
        writes = []
        for _ in range(nblocks):
            holder = {}

            def body():
                prepared = holder["prepared"] = nxt_box[0].result()
                nxt_box[0] = host.submit(prep, stage_paths())
                holder["preds"] = fold([p[2] for p in prepared])

            nxt_box = [nxt]
            blocks.append(timed(arm, rnd, body))
            nxt = nxt_box[0]
            writes.append(host.submit(write, holder["prepared"], holder["preds"], work / f"o{nout[0]}"))
            nout[0] += 1
        for b, w in zip(blocks, writes):
            b["digests"] = w.result()
        nxt.result()
        return blocks

    # warm: one block of each kind of path, untimed (a "+tt" arm captures its trunk here)
    arms = a.arms.split(",")
    run_arm("plain", -1, 1)
    for arm in dict.fromkeys(x.replace("plain", "cell").replace("nobeside", "cell").replace("idlehost", "cell")
                             for x in arms):
        rec.setdefault("warm", []).extend(run_arm(arm, -1, 1))
    def locked(fn):
        """Run ``fn`` holding the timing lock (exclusive), taken once loadavg < --max-load or after --quiet-wait s."""
        if not a.timing_lock:
            return fn(), {}
        t_w = time.time()
        while os.getloadavg()[0] >= a.max_load and time.time() - t_w < a.quiet_wait:
            time.sleep(5)
        with open(a.timing_lock, "a+") as fh:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
            info = {"lock_wait_s": round(time.time() - t_w, 1), "load_at_lock": round(os.getloadavg()[0], 2)}
            try:
                return fn(), info
            finally:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)

    rec["legs"] = []
    for rnd in range(a.rounds):
        for arm in (arms if rnd % 2 == 0 else arms[::-1]):
            bs, info = locked(lambda: run_arm(arm, rnd, a.blocks))
            # effective s/fold over the leg, gaps between its blocks included (the cell's headline metric)
            rec["legs"].append({"arm": bs[0]["arm"], "round": rnd, **info,
                                "eff_s_per_fold": round((bs[-1]["t1"] - bs[0]["t0"]) / (a.width * len(bs)), 4),
                                "block_mean": round(statistics.mean(b["s_per_fold"] for b in bs), 4)})
            for b in bs:
                rec["blocks"].append(b)
                print(f"[{arm} r{rnd}] {b['s_per_fold']:.4f} s/fold main {b['main_cpu_s']} proc {b['proc_cpu_s']} "
                      f"aiclk {b['aiclk']} load {b['loadavg']} thr {b['threads_per_fold']}", flush=True)
            dump()

    if a.spy:
        raw = out_path.with_suffix(".spy.txt")
        sp = subprocess.Popen([a.spy, "record", "--pid", str(os.getpid()), "--nonblocking", "--threads",
                               "--format", "raw", "--rate", "100", "--output", str(raw),
                               "--duration", str(int(40 * a.spy_blocks + 20))],
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        time.sleep(3)
        rec["spy_blocks"] = run_arm("cell", "spy", a.spy_blocks)
        sp.wait()
        rec["spy"] = {"rc": sp.returncode, "stderr": sp.stderr.read().decode()[-400:], "raw": str(raw),
                      "main_tid": main_tid}
        if raw.exists():
            rec["spy"]["summary"] = summarize(raw, main_tid)
        dump()

    host.shutdown(wait=True)
    summ = {}
    for arm in arms:
        bs = [b for b in rec["blocks"] if b["arm"] == arm]
        if not bs:
            continue
        thr = Counter()
        for b in bs:
            thr.update(b["threads_per_fold"])
        legs = [g for g in rec["legs"] if g["arm"] == arm]
        summ[arm] = {"n": len(bs), "eff_median_s_per_fold": round(statistics.median(g["eff_s_per_fold"] for g in legs), 4),
                     "median_s_per_fold": round(statistics.median(b["s_per_fold"] for b in bs), 4),
                     "mean_s_per_fold": round(statistics.mean(b["s_per_fold"] for b in bs), 4),
                     "main_cpu_per_fold": round(statistics.mean(b["main_cpu_s"] for b in bs) / a.width, 3),
                     "proc_cpu_per_fold": round(statistics.mean(b["proc_cpu_s"] for b in bs) / a.width, 3),
                     "threads_per_fold": {k: round(v / len(bs), 3) for k, v in thr.most_common(8)},
                     "aiclk_median": statistics.median(b["aiclk"] for b in bs if b["aiclk"]),
                     "digest_sets": len({tuple(b["digests"]) for b in bs if "digests" in b})}
    rec["summary"] = summ
    rec["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    print("SUMMARY", json.dumps(summ), flush=True)
    return 0


def threading_native_id() -> int:
    import threading
    return threading.get_native_id()


def summarize(raw: Path, main_tid: int) -> dict:
    """Samples per thread, and per thread its top innermost Python frames."""
    by_thread, frames = Counter(), defaultdict(Counter)
    for line in raw.read_text().splitlines():
        stack, _, n = line.rpartition(" ")
        if not n.isdigit():
            continue
        fs = stack.split(";")
        head = fs[0]
        name = "MAIN" if str(main_tid) in head or hex(main_tid) in head.lower() else head[:60]
        by_thread[name] += int(n)
        py = [f.split(" (")[0] + " " + f.rsplit("/", 1)[-1].rstrip(")") for f in fs[1:] if ".py:" in f]
        frames[name][" < ".join(py[-1:-4:-1]) if py else "-"] += int(n)
    return {"threads": by_thread.most_common(10),
            "top": {k: v.most_common(15) for k, v in frames.items() if by_thread[k] >= 50}}


if __name__ == "__main__":
    sys.exit(main())
