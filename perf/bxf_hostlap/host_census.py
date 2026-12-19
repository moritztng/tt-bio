#!/usr/bin/env python3
"""How much of a SERVED fold is host work a prefetch child could hide, per model.

OpenFold3's prefetch (`tt_bio/of3_prefetch.py`) hides the featurisation of job N+1 behind the
fold of job N. Whether that pays on another model is one number: the seconds of host work that
happen before the model's first device call. This runs the worker's own path (`stage_input` ->
`_WorkerState.fold_one` -> `finish`) on served targets and stamps four instants per fold:

  t0      fold_one entered
  entry   featurisation done: the model's device entry is called (`model.fold` for the
          Protenix family and OpenDDE; `ESMFold2InputBuilder.prepare_input` returning for ESMFold2)
  dev     device entry returned, card drained (`synchronize_device`)
  ret     fold_one returned            fin   finish() returned

featurise_s = entry - t0 is the hideable lane. device_s = dev - entry. post_s = ret - dev and
finish_s = fin - ret are the output write, already lane-split for OpenDDE and the Protenix family
by `worker._finishes_on_host`. Cold first fold per input shape is discarded (compile).

    TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-hostlap \
      python3 perf/bxf_hostlap/host_census.py --model mol1 --inputs 28VJ_512,9DBP_512 --out x.json
"""
import argparse, base64, json, os, statistics, sys, tempfile, time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


class _Stop(Exception):
    pass


def run_cfg(model, first_input, data, fast, samples):
    """The run config `tt-bio predict` hands a worker, captured before dispatch (as perf/spd/bench.py)."""
    import tt_bio.main as M
    got = {}

    def grab(*args, **kw):
        got["p"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    M._dispatch_run = grab; M._dispatch_to_controller = grab
    argv = ["predict", str(first_input), "--model", model, "--diffusion_samples", str(samples),
            "--accelerator", "tenstorrent", "--output_format", "cif",
            "--msa_dir", str(data / "msa"), "--msa_cache_only", "--out_dir", tempfile.mkdtemp()]
    if fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    return dict(got["p"]["config"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--inputs", required=True, help="comma list of <data>/inputs/<name>.yaml")
    ap.add_argument("--data", type=Path, default=Path("~/spd-data").expanduser())
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2, help="warm passes over the input list")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(TREE)); sys.path.insert(0, str(TREE / "perf"))
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    names = a.inputs.split(",")
    cfg = run_cfg(a.model, a.data / "inputs" / f"{names[0]}.yaml", a.data, a.fast, a.samples)
    a.fast = a.fast or bool(cfg.get("fast"))
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import esmfold2 as _E
    from tt_bio import worker as W
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"tt_bio came from {T.__file__}"
    noop = lambda *x, **k: None
    _E.set_progress(noop)
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    state.load_model(dict(cfg, fast=a.fast))
    state.bind_run("hostlap-census", dict(cfg, fast=a.fast))
    state.pfn = noop
    dev = T.get_device()
    marks = {}

    def sync():
        ttnn.synchronize_device(dev)

    # The device entry: the first call that dispatches device work, everything before it is host.
    esm = a.model.startswith("esmfold2")
    if esm:
        from tt_bio._vendor.esm.models.esmfold2.processor import ESMFold2InputBuilder as B
        import tt_bio.esmfold2_runtime as R
        orig_prep, orig_fc = B.prepare_input, R.fold_complex

        def prep(self, *x, **k):
            r = orig_prep(self, *x, **k); sync(); marks.setdefault("entry", time.perf_counter()); return r

        def fc(*x, **k):
            r = orig_fc(*x, **k); sync(); marks["dev"] = time.perf_counter(); return r
        B.prepare_input, R.fold_complex = prep, fc
        # worker imports fold_complex inside the method, from the module, so the patch is seen
    else:
        m = state.model
        orig_fold = m.fold

        def fold(*x, **k):
            marks.setdefault("entry", time.perf_counter())
            r = orig_fold(*x, **k); sync(); marks["dev"] = time.perf_counter(); return r
        m.fold = fold

    work = Path(tempfile.mkdtemp(prefix="hostlap-census-"))
    folds = []
    seen_shape = set()
    with clocksample.during(period=0.5) as clk:
        for rep in range(a.reps + 1):
            for n in names:
                job = {"id": f"r{rep}-{n}", "name": f"{n}.yaml",
                       "input_b64": base64.b64encode((a.data / "inputs" / f"{n}.yaml").read_bytes()).decode()}
                d = Path(tempfile.mkdtemp(prefix=job["id"], dir=work)); (d / "out").mkdir()
                path = W.stage_input(job, d / job["name"])
                marks.clear(); sync()
                t0 = time.perf_counter()
                fin = state.fold_one(path, dict(cfg, fast=a.fast, struct_dir=str(d / "out"), job_id=job["id"]))
                ret = time.perf_counter()
                res = fin()
                tf = time.perf_counter()
                met = res[0] if isinstance(res, tuple) else {}
                row = {"job": job["id"], "rep": rep, "wall_s": round(tf - t0, 4),
                       "featurise_s": round(marks.get("entry", ret) - t0, 4),
                       "device_s": round(marks.get("dev", ret) - marks.get("entry", ret), 4),
                       "post_s": round(ret - marks.get("dev", ret), 4), "finish_s": round(tf - ret, 4),
                       "plddt": met.get("complex_plddt", met.get("plddt")),
                       "cold": n not in seen_shape, "loadavg": os.getloadavg()[0]}
                seen_shape.add(n)
                folds.append(row)
                print("[census]", json.dumps(row), flush=True)
    warm = [f for f in folds if not f["cold"]]
    med = {k: round(statistics.median(f[k] for f in warm), 4)
           for k in ("wall_s", "featurise_s", "device_s", "post_s", "finish_s")} if warm else {}
    cs = clk.summary()
    res = {"model": a.model, "fast": a.fast, "inputs": names, "reps": a.reps,
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "threads": os.environ.get("OMP_NUM_THREADS"), "levers": sorted(getattr(state.model, "_levers", ()) or ()),
           "aiclk": {str(k): v for k, v in cs.items()}, "warm_median": med,
           "hideable_frac": round(med["featurise_s"] / med["wall_s"], 4) if med else None, "folds": folds}
    print(json.dumps({k: v for k, v in res.items() if k != "folds"}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
