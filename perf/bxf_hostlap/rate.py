"""Served RATE cell for the shared host prefetch (tt_bio.host_prefetch), any model with a hook.

Carried from perf/bxf_of3/rate.py (wk/bxf-of3). N distinct targets run as ONE lease's job list, the way
`run_worker_loop` runs them: the fold's lookahead lease (`state.lease_ahead`) returns the next job, each input is staged from its bytes into its own
temp dir, `state.fold_one` folds it, and its `finish` runs on a one-thread finisher beside the next fold (drained
before the next finish is queued), as the loop does for `_finishes_on_host` models. Every target is distinct,
so no cache keyed on content can read as a win. A pass's rate is the wall from job 2's start to the last
finish, over N-1 (job 1 has no prefetch in front of it).

ONE process runs warm, serial, prefetch, prefetch, serial (ABBA, no process-to-process variance), with AICLK
sampled during every pass, and hashes every job's ATOM/HETATM records. A fold repeats bit-identically within a
process, so equal hashes across serial and prefetch passes prove the prefetch changes no arithmetic.

  python perf/bxf_hostlap/rate.py --model mol1 --data ~/spd-data --inputs 9TH6_512,... --out x.json
"""
import argparse, base64, hashlib, json, os, sys, tempfile, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def atoms_digest(out):
    h = hashlib.sha256()
    for f in sorted(out.rglob("*.cif")):
        h.update(b"".join(ln for ln in f.read_bytes().splitlines(True) if ln.startswith((b"ATOM", b"HETATM"))))
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(TREE)); sys.path.insert(0, str(TREE / "perf")); sys.path.insert(0, str(TREE / "perf/bxf_hostlap"))
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    from host_census import run_cfg
    names = a.inputs.split(",")
    assert len(set(names)) == len(names) >= 3, "need >= 3 distinct targets"
    cfg = run_cfg(a.model, a.data / "inputs" / f"{names[0]}.yaml", a.data, a.fast, a.samples)
    cfg["fast"] = a.fast or bool(cfg.get("fast"))
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio import worker as W
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"tt_bio came from {T.__file__}"
    assert W._prefetch_hook(a.model), f"{a.model} has no prefetch hook"
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("hostlap-rate", cfg)
    state.pfn = noop
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="hostlap-rate-"))
    rec = {"model": a.model, "fast": cfg["fast"], "inputs": names, "samples": a.samples,
           "tree_head": os.popen(f"git -C {TREE} rev-parse --short HEAD").read().strip(),
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "threads": os.environ.get("OMP_NUM_THREADS"), "prefetch_threads": os.environ.get("TT_BIO_PREFETCH_THREADS"),
           "levers": sorted(getattr(state.model, "_levers", ()) or ()),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "passes": []}
    fin_pool = ThreadPoolExecutor(1)
    for p, mode in enumerate(["warm", "serial", "prefetch", "prefetch", "serial"]):
        os.environ["TT_BIO_PREFETCH"] = "1" if mode == "prefetch" else "0"
        jobs = [{"id": f"p{p}-{n}", "name": f"{n}.yaml",
                 "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
                for n in names]
        folds, pending = [], None
        with clocksample.during(period=1.0) as clk:
            t_start = None
            for k, job in enumerate(jobs):
                # The loop's lookahead lease, answered from this pass's list: what the controller
                # would hand this chip next (tt_bio.worker._WorkerState._prefetch_next).
                nxt = jobs[k + 1] if k + 1 < len(jobs) else None
                state.lease_ahead = (lambda j=nxt: {"run_id": state.run_id, "jobs": [j]}) if nxt else None
                d = Path(tempfile.mkdtemp(prefix=f"{job['id']}-", dir=work)); (d / "out").mkdir()
                path = W.stage_input(job, d / job["name"])
                t0 = time.perf_counter()
                if k == 1:
                    t_start = t0
                fin = state.fold_one(path, dict(cfg, struct_dir=str(d / "out"), job_id=job["id"]))
                t_fold = time.perf_counter() - t0
                state.collect_ahead()          # the loop joins the lookahead before it leases again
                if pending is not None:
                    pending[0].result(); folds.append(pending[1])
                row = {"job": job["id"], "fold_s": round(t_fold, 3), "out": d / "out"}
                pending = (fin_pool.submit(fin), row)
                print(f"[rate] pass {p} {mode} {job['id']} fold {t_fold:.3f} s", flush=True)
            pending[0].result(); folds.append(pending[1])
            t_end = time.perf_counter()
        for f in folds:
            f["atoms"] = atoms_digest(f.pop("out"))
        cs = clk.summary().get(0) or {}
        rate = (t_end - t_start) / (len(jobs) - 1)
        rec["passes"].append({"mode": mode, "folds": folds, "rate_s": round(rate, 3), "loadavg": os.getloadavg()[0],
                              "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})
        print(f"[rate] pass {p} {mode} RATE {rate:.3f} s/fold (jobs 2..{len(jobs)}), aiclk {cs.get('median')}", flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
    by = {}
    for ps in rec["passes"]:
        for f in ps["folds"]:
            by.setdefault(f["job"].split("-", 1)[1], set()).add(f["atoms"])
    rec["identical"] = f"{sum(len(v) == 1 for v in by.values())}/{len(by)}"
    r = lambda m: [ps["rate_s"] for ps in rec["passes"] if ps["mode"] == m]
    s, q = r("serial"), r("prefetch")
    rec["abba"] = {"serial": s, "prefetch": q, "speedup": round(sum(s) / sum(q), 4)}
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"[rate] ABBA serial {s} prefetch {q} speedup {rec['abba']['speedup']}x; atoms identical "
          f"{rec['identical']} targets across all passes", flush=True)
    state.reset()


if __name__ == "__main__":
    main()
