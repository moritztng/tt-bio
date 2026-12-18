"""Host-thread attribution for WARM Mol-1 folds.

Runs cold + warm folds, then N steady folds, writing absolute timestamps for every
phase so a py-spy speedscope profile can be sliced to the steady folds only (the cold
fold is dominated by kernel compile and tells you nothing about the served path).

Untimed: this is a census, not a cell. Run it pinned on one card; it does NOT take the
benchlock and its wall times must never be quoted as a rate cell.

  py-spy record --format speedscope --rate 100 --idle --threads -o prof.json -- \
      python perf/bxf_mol1/hostprof.py --width 1 --steady 2 --out meta.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import resource
import shutil
import socket
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parents[2]
T_PROC0 = time.time()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="mol1")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--width", type=int, default=1)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--steady", type=int, default=2, help="steady units to profile")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--label", default="hostprof")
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
        "label": a.label, "model": a.model, "fast": a.fast, "cell": "census-hostprof",
        "width": a.width, "host": socket.gethostname(),
        "card": os.environ.get("TT_VISIBLE_DEVICES"), "pid": os.getpid(),
        "git": git_sha, "tree": str(REPO), "levers_arg": a.levers,
        "tt_bio_levers_env": os.environ.get("TT_BIO_LEVERS"),
        "omp": os.environ.get("OMP_NUM_THREADS"),
        "t_proc0": T_PROC0,
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "units": [],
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
    base_cfg = dict(meta["job_cfg"])
    struct_root = Path(meta["struct_dir"])
    rec.update(arch=meta["hardware"], grid=meta.get("grid"),
               recycling_steps=meta["recycling_steps"], sampling_steps=B.SAMPLING_STEPS,
               samples=meta["diffusion_samples"],
               levers_live=sorted(getattr(state.model, "_levers", frozenset())
                                  | getattr(state.model, "_size_levers", frozenset())))
    dump()

    def run_unit(tag: str) -> dict:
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
        shutil.rmtree(sdir, ignore_errors=True)
        return {
            "tag": tag, "t0": t0, "t1": t1, "n_folds": a.width,
            "wall_s": round(wall, 4), "s_per_fold": round(wall / a.width, 4),
            "main_cpu_s": round(tc1 - tc0, 3), "proc_cpu_s": round(proc_cpu, 3),
            "host_frac_main": round((tc1 - tc0) / wall, 3),
            "proc_cpu_per_wall": round(proc_cpu / wall, 3),
            "aiclk": s, "aiclk_median": med,
            "plddt": None if not isinstance(metrics, dict) else metrics.get("plddt"),
            "ptm": None if not isinstance(metrics, dict) else metrics.get("ptm"),
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }

    for w in range(a.warmup + 1):
        tag = "cold" if w == 0 else f"warm{w - 1}"
        r = run_unit(tag)
        rec["units"].append(r)
        print(f"[{tag}] {r['s_per_fold']:.4f} s/fold main_cpu={r['main_cpu_s']} "
              f"host_frac_main={r['host_frac_main']} aiclk={r['aiclk_median']} "
              f"load={r['loadavg'][0]}", flush=True)
        dump()

    rec["steady_t0"] = time.time()
    dump()
    for i in range(a.steady):
        r = run_unit(f"steady{i}")
        rec["units"].append(r)
        print(f"[steady {i}] {r['s_per_fold']:.4f} s/fold main_cpu={r['main_cpu_s']} "
              f"host_frac_main={r['host_frac_main']} aiclk={r['aiclk_median']} "
              f"load={r['loadavg'][0]}", flush=True)
        dump()
    rec["steady_t1"] = time.time()
    rec["ended"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    st = [u for u in rec["units"] if u["tag"].startswith("steady")]
    rec["steady_summary"] = {
        "folds": sum(u["n_folds"] for u in st),
        "s_per_fold_mean": round(sum(u["wall_s"] for u in st) / max(1, sum(u["n_folds"] for u in st)), 4),
        "main_cpu_s_per_fold": round(sum(u["main_cpu_s"] for u in st) / max(1, sum(u["n_folds"] for u in st)), 3),
        "host_frac_main": round(sum(u["main_cpu_s"] for u in st) / max(1e-9, sum(u["wall_s"] for u in st)), 3),
        "aiclk_median": min((u["aiclk_median"] for u in st if u["aiclk_median"]), default=None),
    }
    dump()
    print(f"[hostprof] {json.dumps(rec['steady_summary'])}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
