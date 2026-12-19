"""Width-1 steady-state rate cell for OpenFold3 through the serving path.

N distinct targets run as ONE lease's job list: `state.upcoming` is the
next job, each job's input is staged from its bytes into its own temp dir, `state.fold_one` folds it. So the
one-slot host prefetch (`_WorkerState._prefetch_openfold3`, side branch wk/bxf-of3-prefetch) shows up when the
tree has it, and a tree without it measures the same loop serially. Every target is distinct, so no cache keyed
on content can read as a win. The rate is the wall of jobs 2..N over N-1 (job 1 pays the compiles and has no
prefetch in front of it); `--passes 2` runs the list twice and reads only the second pass.

NOT the served path. `run_worker_loop` leases `batch_size=1`, so a served lease holds one job and
`state.upcoming` is always None there: a prefetch this cell prices never fires in serving until the loop
leases its next job ahead (state/bxf/OF3.md pass 54).

`--abba` (prefetch tree only): ONE process runs a warm pass, then serial / prefetch / prefetch / serial passes, so the
A/B carries no process-to-process variance, and hashes every job's ATOM/HETATM records. A fold repeats bit-identically
within a process, so equal hashes across the serial and prefetch passes prove the prefetch changes no arithmetic.

  python perf/bxf_of3/rate.py --tree $WT --data ~/spd-data --inputs 9TH6_512,9W89_512,... [--fast] --out x.json
"""
import argparse
import base64
import json
import os
import sys
import tempfile
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--inputs", required=True, help="comma list of <data>/inputs/<name>.yaml stems, all distinct")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=5)
    ap.add_argument("--passes", type=int, default=2)
    ap.add_argument("--abba", action="store_true", help="warm, serial, prefetch, prefetch, serial in one process")
    ap.add_argument("--width", type=int, default=1,
                    help="batch W targets per predict_many call (the fold_many rate cell). The rate is "
                         "the wall of groups 2..G over the targets in them, so group 1 pays the compiles.")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "perf"))                       # clocksample
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio.main import _resolve_sampling_steps
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts, stage_input
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    names = a.inputs.split(",")
    assert len(set(names)) == len(names) >= 3, "need >= 3 distinct targets"
    if a.width > 1:
        a.samples = 1          # predict_many folds one sample a target; the member axis is the batch
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    T.get_device()
    work = Path(tempfile.mkdtemp(prefix="of3-rate-"))
    cfg = dict(model="openfold3", fast=a.fast, output_format="cif", recycling_steps=None,
               sampling_steps=_resolve_sampling_steps(None, "openfold3"), diffusion_samples=a.samples, seed=101,
               trace=False, msa_dir=str(a.data / "msa"), msa_cache_only=True, struct_dir=str(work / "out"),
               use_msa_server=True, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=False,
               msa_server_url="https://api.colabfold.com", msa_pairing_strategy="greedy",
               msa_server_username=None, msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("of3-rate", cfg)
    state.pfn = noop
    prefetch = hasattr(state, "_prefetch_openfold3")
    rec = {"tree": str(tree), "fast": a.fast, "inputs": names, "samples": a.samples, "prefetch": prefetch,
           "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "passes": []}

    import hashlib
    modes = ["warm", "serial", "prefetch", "prefetch", "serial"] if a.abba else ["auto"] * a.passes
    assert not a.abba or prefetch, "--abba needs the prefetch tree"

    def atoms_digest(out):
        h = hashlib.sha256()
        for f in sorted(out.rglob("*.cif")):
            h.update(b"".join(ln for ln in f.read_bytes().splitlines(True) if ln.startswith((b"ATOM", b"HETATM"))))
        return h.hexdigest()[:16]

    for p, mode in enumerate(modes):
        jobs = [{"id": f"p{p}-{n}", "name": f"{n}.yaml",
                 "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
                for n in names]
        folds = []
        if a.width > 1:
            # The batched cell: W targets go down one predict_many call, which is the entry
            # point the serving loop uses. A group's wall over its W targets is the per-fold
            # rate; group 1 pays the compiles and is dropped, exactly as job 1 is below.
            groups = [jobs[i:i + a.width] for i in range(0, len(jobs), a.width)]
            groups = [g for g in groups if len(g) == a.width]
            assert groups, f"--width {a.width} needs at least that many inputs"
            with clocksample.during(period=1.0) as clk:
                t_all = time.perf_counter()
                for gi, grp in enumerate(groups):
                    d = Path(tempfile.mkdtemp(prefix=f"of3-rate-g{gi}-", dir=work))
                    (d / "out").mkdir()
                    paths = [stage_input(job, d / f"{job['id']}-{job['name']}") for job in grp]
                    t0 = time.perf_counter()
                    state.predict_many(paths, dict(cfg, struct_dir=str(d / "out"),
                                                   job_id=f"{p}-g{gi}"))
                    wall = time.perf_counter() - t0
                    folds.append({"job": f"g{gi}", "members": [j["id"] for j in grp],
                                  "wall_s": round(wall, 3),
                                  "per_fold_s": round(wall / a.width, 3)})
                    print(f"[rate] pass {p} group {gi} {wall:.3f} s for {a.width} "
                          f"({wall / a.width:.3f} s/fold)", flush=True)
                total = time.perf_counter() - t_all
            cs = clk.summary().get(0) or {}
            steady = (sum(f["wall_s"] for f in folds[1:]) / ((len(folds) - 1) * a.width)
                      if len(folds) > 1 else folds[0]["per_fold_s"])
            rec["passes"].append({"mode": f"width{a.width}", "folds": folds,
                                  "total_s": round(total, 3), "rate_s": round(steady, 3),
                                  "groups": len(folds), "width": a.width,
                                  "loadavg": os.getloadavg()[0],
                                  "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})
            print(f"[rate] pass {p} width{a.width} RATE {steady:.3f} s/fold, aiclk "
                  f"{cs.get('median')} load {os.getloadavg()[0]:.1f}", flush=True)
            a.out.parent.mkdir(parents=True, exist_ok=True)
            a.out.write_text(json.dumps(rec, indent=1) + "\n")
            continue
        with clocksample.during(period=1.0) as clk:
            t_all = time.perf_counter()
            for k, job in enumerate(jobs):
                serial = mode in ("warm", "serial")
                state.upcoming = jobs[k + 1] if k + 1 < len(jobs) and not serial else None
                d = Path(tempfile.mkdtemp(prefix=f"of3-rate-{job['id']}-", dir=work))
                (d / "out").mkdir()
                path = stage_input(job, d / job["name"])
                t0 = time.perf_counter()
                state.fold_one(path, dict(cfg, struct_dir=str(d / "out"), job_id=job["id"]))
                folds.append({"job": job["id"], "wall_s": round(time.perf_counter() - t0, 3),
                              "atoms": atoms_digest(d / "out")})
                print(f"[rate] pass {p} {job['id']} {folds[-1]['wall_s']} s", flush=True)
            total = time.perf_counter() - t_all
        cs = clk.summary().get(0) or {}
        steady = sum(f["wall_s"] for f in folds[1:]) / (len(folds) - 1)
        rec["passes"].append({"mode": mode, "folds": folds, "total_s": round(total, 3), "rate_s": round(steady, 3),
                              "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})
        print(f"[rate] pass {p} {mode} RATE {steady:.3f} s/fold (jobs 2..{len(folds)}), aiclk {cs.get('median')}",
              flush=True)
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
    if a.abba:
        by = {}
        for ps in rec["passes"]:
            for f in ps["folds"]:
                by.setdefault(f["job"].split("-", 1)[1], set()).add(f["atoms"])
        rec["identical"] = sum(len(v) == 1 for v in by.values())
        r = lambda m: [ps["rate_s"] for ps in rec["passes"] if ps["mode"] == m]
        rec["abba"] = {"serial": r("serial"), "prefetch": r("prefetch")}
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
        print(f"[rate] ABBA serial {r('serial')} prefetch {r('prefetch')}; atoms identical "
              f"{rec['identical']}/{len(by)} targets across all passes", flush=True)


if __name__ == "__main__":
    main()
