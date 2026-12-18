#!/usr/bin/env python3
"""Mol-1 `rate` cell: steady-state s/fold on one Blackhole chip, with CPU + AICLK attribution.

Measures steady-state throughput on the 512-aa cdk2x2 page fixture across:
  - width=1, --overlap: mirrors tt_bio/worker.py (`fold_one` + 1-worker background finisher thread
    overlapping confidence post-processing and CIF emit with the next fold on the chip).
  - width=1, --no-overlap: serial `predict_one` back to back.
  - width=B (B>1): `predict_many` (`Protenix.fold_many`, B targets sharing one batched diffusion).

AICLK is sampled DURING every fold/batch; a number without its clock is not a measurement.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]


def _hash_cifs(d: Path) -> list[str]:
    return sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(d.rglob("*.cif")))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mol1")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--width", type=int, default=1, help="1=fold_one/predict_one; >1=predict_many")
    ap.add_argument("--overlap", action=argparse.BooleanOptionalAction, default=True,
                    help="for width=1, overlap finish() on a background thread as worker.py does")
    ap.add_argument("--warmup", type=int, default=1, help="warm batches/folds after cold (discarded)")
    ap.add_argument("--duration-s", type=float, default=190.0)
    ap.add_argument("--min-folds", type=int, default=4, help="minimum steady folds (or batches*width)")
    ap.add_argument("--max-folds", type=int, default=40)
    ap.add_argument("--levers", default=None, help="TT_BIO_LEVERS string set before model load (e.g. +a-b)")
    ap.add_argument("--label", default="rate")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    if a.levers is not None:
        os.environ["TT_BIO_LEVERS"] = a.levers

    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(REPO / "perf"))

    git_sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--short", "HEAD"],
                             capture_output=True, text=True).stdout.strip()

    rec: dict = {
        "label": a.label, "model": a.model, "fast": a.fast, "cell": "rate",
        "width": a.width, "overlap": bool(a.overlap and a.width == 1),
        "host": socket.gethostname(), "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "pid": os.getpid(), "git": git_sha, "tree": str(REPO),
        "duration_target_s": a.duration_s,
        "min_folds": a.min_folds, "warmup_target": a.warmup,
        "levers_arg": a.levers, "tt_bio_levers_env": os.environ.get("TT_BIO_LEVERS"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "warmup": [], "folds": [],
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)

    def dump() -> None:
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec, indent=1) + "\n")
        os.replace(tmp, a.out)

    dump()

    import torch
    torch.set_grad_enabled(False)
    rec["torch_threads"] = torch.get_num_threads()

    import clocksample
    import tt_baseline as B
    import tt_bio.hostlane as hostlane
    import tt_bio.tenstorrent as T
    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)

    assert Path(T.__file__).resolve().is_relative_to(REPO), f"tt_bio from {T.__file__}"
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)

    fixdir = REPO / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = REPO / f".msa_rate_{a.model}_{a.size}_c{_c}"

    t_load = time.perf_counter()
    _one_fold, meta, state = B.build_fold(a.model, msa_dir, tgt, a3m, fast=a.fast)[:3]
    rec["load_s"] = round(time.perf_counter() - t_load, 2)
    arch = meta["hardware"]
    base_cfg = dict(meta["job_cfg"])
    struct_root = Path(meta["struct_dir"])
    levers_live = sorted(getattr(state.model, "_levers", frozenset())
                         | getattr(state.model, "_size_levers", frozenset()))
    fold_many_widths: list[int] = []
    if hasattr(state.model, "fold_many"):
        _orig_fm = state.model.fold_many
        def _count_fm(feats_list, *args, **kwargs):
            fold_many_widths.append(len(feats_list))
            return _orig_fm(feats_list, *args, **kwargs)
        state.model.fold_many = _count_fm
    rec.update(arch=arch, grid=meta.get("grid"), recycling_steps=meta["recycling_steps"],
               sampling_steps=B.SAMPLING_STEPS, samples=meta["diffusion_samples"],
               levers_live=levers_live, fold_many_widths=fold_many_widths)
    dump()

    def _finish_slot(fn, sdir: Path):
        t0 = time.perf_counter()
        metrics, _best, _feats = fn()
        dg = _hash_cifs(sdir)
        shutil.rmtree(sdir, ignore_errors=True)
        return round(time.perf_counter() - t0, 4), metrics, dg

    def run_serial_unit(tag: str) -> dict:
        sdir = struct_root / tag
        shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True)
        cfg = dict(base_cfg, struct_dir=str(sdir))
        ru0 = resource.getrusage(resource.RUSAGE_SELF)
        tc0 = time.thread_time()
        with clocksample.during(period=0.5) as clk:
            t0 = time.time()
            if a.width > 1:
                outs = state.predict_many([tgt] * a.width, cfg)
                metrics = outs[0][0]
            else:
                metrics, _best, _feats = state.predict_one(tgt, cfg)
            t1 = time.time()
        tc1 = time.thread_time()
        ru1 = resource.getrusage(resource.RUSAGE_SELF)
        s = clk.summary()
        med = min((v["median"] for v in s.values()), default=None)
        wall = t1 - t0
        proc_cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
        dg = _hash_cifs(sdir)
        shutil.rmtree(sdir, ignore_errors=True)
        return {
            "tag": tag, "t0": t0, "t1": t1, "n_folds": a.width,
            "wall_s": round(wall, 4), "s_per_fold": round(wall / a.width, 4),
            "main_cpu_s": round(tc1 - tc0, 3), "proc_cpu_s": round(proc_cpu, 3),
            "host_frac_main": round((tc1 - tc0) / wall, 3),
            "proc_cpu_per_wall": round(proc_cpu / wall, 3),
            "aiclk": s, "aiclk_median": med,
            "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
            "plddt": None if not isinstance(metrics, dict) else metrics.get("plddt"),
            "ptm": None if not isinstance(metrics, dict) else metrics.get("ptm"),
            "digests": dg,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }

    # Warmup (cold + a.warmup warm units) — always drained before steady state starts.
    for w in range(a.warmup + 1):
        tag = "cold" if w == 0 else f"warm{w - 1}"
        r = run_serial_unit(tag)
        rec["warmup"].append(r)
        print(f"[{tag}] {r['s_per_fold']:.4f} s/fold (wall={r['wall_s']:.3f}s, B={a.width}) "
              f"aiclk={r['aiclk_median']} cpu/wall={r['proc_cpu_per_wall']} "
              f"load={r['loadavg'][0]} plddt={r['plddt']} dg={r['digests'][:1]}", flush=True)
        dump()

    # Steady state
    t_steady0 = time.time()
    steady_folds = 0
    if a.width == 1 and a.overlap:
        finisher = ThreadPoolExecutor(1, thread_name_prefix="finish")
        pending = None
        pending_row = None
        i = 0
        try:
            while True:
                tag = f"s{i}"
                sdir = struct_root / tag
                shutil.rmtree(sdir, ignore_errors=True)
                sdir.mkdir(parents=True, exist_ok=True)
                cfg = dict(base_cfg, struct_dir=str(sdir))
                ru0 = resource.getrusage(resource.RUSAGE_SELF)
                tc0 = time.thread_time()
                with clocksample.during(period=0.5) as clk:
                    t0 = time.time()
                    finish_fn = state.fold_one(tgt, cfg)
                    t_chip = time.time()
                    t_wait0 = time.time()
                    if pending is not None:
                        fin_s, prev_m, prev_dg = pending.result()
                        pending_row["finish_s"] = fin_s
                        pending_row["plddt"] = prev_m.get("plddt") if isinstance(prev_m, dict) else None
                        pending_row["ptm"] = prev_m.get("ptm") if isinstance(prev_m, dict) else None
                        pending_row["digests"] = prev_dg
                        pending = None
                    t1 = time.time()
                tc1 = time.thread_time()
                ru1 = resource.getrusage(resource.RUSAGE_SELF)
                s = clk.summary()
                med = min((v["median"] for v in s.values()), default=None)
                wall = t1 - t0
                proc_cpu = (ru1.ru_utime + ru1.ru_stime) - (ru0.ru_utime + ru0.ru_stime)
                row = {
                    "tag": tag, "t0": t0, "t1": t1, "n_folds": 1,
                    "wall_s": round(wall, 4), "s_per_fold": round(wall, 4),
                    "chip_s": round(t_chip - t0, 4), "wait_prev_finish_s": round(t1 - t_wait0, 4),
                    "main_cpu_s": round(tc1 - tc0, 3), "proc_cpu_s": round(proc_cpu, 3),
                    "host_frac_main": round((tc1 - tc0) / wall, 3),
                    "proc_cpu_per_wall": round(proc_cpu / wall, 3),
                    "aiclk": s, "aiclk_median": med,
                    "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
                    "plddt": None, "ptm": None, "digests": [],
                    "loadavg": [round(x, 2) for x in os.getloadavg()],
                }
                rec["folds"].append(row)
                pending_row = row
                pending = finisher.submit(hostlane.beside(lambda fn=finish_fn, d=sdir: _finish_slot(fn, d)))
                steady_folds += 1
                i += 1
                elapsed = time.time() - t_steady0
                print(f"[steady {i-1}] {row['s_per_fold']:.4f} s/fold (chip={row['chip_s']:.3f}s, "
                      f"wait_fin={row['wait_prev_finish_s']:.3f}s) aiclk={med} "
                      f"main_cpu={row['main_cpu_s']} proc_cpu={row['proc_cpu_s']} "
                      f"load={row['loadavg'][0]} elapsed={elapsed:.1f}s", flush=True)
                dump()
                if (elapsed >= a.duration_s and steady_folds >= a.min_folds) or steady_folds >= a.max_folds:
                    break
            if pending is not None:
                t_tail0 = time.time()
                fin_s, prev_m, prev_dg = pending.result()
                pending_row["finish_s"] = fin_s
                pending_row["tail_drain_s"] = round(time.time() - t_tail0, 4)
                pending_row["plddt"] = prev_m.get("plddt") if isinstance(prev_m, dict) else None
                pending_row["ptm"] = prev_m.get("ptm") if isinstance(prev_m, dict) else None
                pending_row["digests"] = prev_dg
        finally:
            finisher.shutdown(wait=True)
        t_steady1 = time.time()
    else:
        i = 0
        while True:
            r = run_serial_unit(f"s{i}")
            rec["folds"].append(r)
            steady_folds += a.width
            i += 1
            elapsed = time.time() - t_steady0
            print(f"[steady {i-1}] {r['s_per_fold']:.4f} s/fold (wall={r['wall_s']:.3f}s, B={a.width}) "
                  f"aiclk={r['aiclk_median']} main_cpu={r['main_cpu_s']} proc_cpu={r['proc_cpu_s']} "
                  f"load={r['loadavg'][0]} elapsed={elapsed:.1f}s", flush=True)
            dump()
            if (elapsed >= a.duration_s and steady_folds >= a.min_folds) or steady_folds >= a.max_folds:
                break
        t_steady1 = time.time()

    f = rec["folds"]
    spfs = [x["s_per_fold"] for x in f]
    clks = [x["aiclk_median"] for x in f if x["aiclk_median"] is not None]
    steady_wall = t_steady1 - t_steady0
    mean = statistics.mean(spfs)
    rec["summary"] = {
        "units": len(f),
        "folds": steady_folds,
        "width": a.width,
        "overlap": bool(a.overlap and a.width == 1),
        "steady_wall_s": round(steady_wall, 3),
        "s_per_fold_throughput": round(steady_wall / steady_folds, 4),
        "s_per_fold_median": round(statistics.median(spfs), 4),
        "s_per_fold_mean": round(mean, 4),
        "s_per_fold_min": round(min(spfs), 4),
        "s_per_fold_max": round(max(spfs), 4),
        "cv_pct": round(100.0 * statistics.stdev(spfs) / mean, 2) if len(spfs) > 1 else 0.0,
        "aiclk_median": round(statistics.median(clks), 1) if clks else None,
        "aiclk_min": min(clks) if clks else None,
        "clock_artifact_folds": sum(1 for x in f if x["clock_artifact"]),
        "main_cpu_s_per_fold_median": round(statistics.median([x["main_cpu_s"] / x["n_folds"] for x in f]), 3),
        "proc_cpu_s_per_fold_median": round(statistics.median([x["proc_cpu_s"] / x["n_folds"] for x in f]), 3),
        "proc_cpu_per_wall_median": round(statistics.median([x["proc_cpu_per_wall"] for x in f]), 3),
        "plddt": f[0].get("plddt"),
        "ptm": f[0].get("ptm"),
        "digests": sorted({d for x in f for d in x.get("digests", [])}),
        "loadavg_max": max(x["loadavg"][0] for x in f),
        "fold_many_widths": list(fold_many_widths),
    }
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    dump()
    s = rec["summary"]
    print(f"[rate] {a.label} throughput={s['s_per_fold_throughput']:.4f} s/fold "
          f"med={s['s_per_fold_median']:.4f} @ AICLK {s['aiclk_median']} MHz "
          f"(folds={s['folds']}, B={a.width}, overlap={s['overlap']}, CV {s['cv_pct']}%, "
          f"cpu/wall {s['proc_cpu_per_wall_median']}, plddt={s['plddt']}, digests={s['digests']})",
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
