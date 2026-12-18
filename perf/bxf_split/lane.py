"""How much post-fold host work a model leaves on the main thread (bxf-split, step 1).

The serving loop can run a job's ``finish`` on its finisher thread while the chip folds the next job
(``tt_bio/worker.py:_finishes_on_host``). What that can hide is only the work AFTER the model's device
fold returns: ranking, structure write, confidence write-out, plus ``settle``'s output read. This times
each warm fold through the serving entry (``_WorkerState.predict_one`` for ESMFold2 / OpenFold3,
``rfd4.design`` for RFD4, the call ``_execute_rfd4_job_inprocess`` makes) in three segments:

    pre   entry -> device fold entered      (featurization; the finisher cannot hide it)
    fold  device fold entered -> returned   (device plus its in-line host glue)
    post  device fold returned -> entry end (what a finish split moves off the main thread)

plus ``outputs`` (``_read_outputs``, base64 of the output dir, which ``settle`` runs after finish).
Main-thread CPU is recorded per segment beside the wall, and AICLK is sampled during each fold.
"""
from __future__ import annotations

import argparse, hashlib, json, os, statistics, sys, tempfile, time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--model", required=True, help="esmfold2-fast | esmfold2 | openfold3 | rfd4")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--write_pae", action="store_true")
    ap.add_argument("--repeat", type=int, default=4)
    ap.add_argument("--designs", type=int, default=4, help="rfd4: designs a call (bxf-rfd4's b4 cell)")
    ap.add_argument("--keep_writers", action="store_true",
                    help="rfd4: keep the CIF writers across calls, as the serving worker does")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path[:0] = [str(tree), str(tree / "scripts" / "gpu_vs_tt"), str(tree / "perf")]
    import clocksample
    import torch
    torch.set_grad_enabled(False)
    import tt_bio.tenstorrent as T
    import tt_bio.worker as W
    assert Path(T.__file__).resolve().is_relative_to(tree), T.__file__

    seg: dict[str, float] = {}

    def stamp(k):
        seg[k] = time.perf_counter(); seg[k + "_cpu"] = time.thread_time()

    def bracket(mod, name):
        fn = getattr(mod, name)

        def w(*x, **k):
            stamp("in")
            try:
                return fn(*x, **k)
            finally:
                stamp("out")
        setattr(mod, name, w)

    rec = {"model": a.model, "fast": a.fast, "write_pae": a.write_pae, "tree": str(tree),
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "host": os.uname().nodename,
           "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "folds": []}

    if a.model == "rfd4":
        import tt_bio.rfd4.io as IO
        from tt_bio.rfd4.engine import get_engine
        from tt_bio.rfd4.run import design
        fixture = tree / "perf" / "dsfix" / "fixtures" / "rfd4_S336.yaml"
        engine = get_engine()
        _design = engine.design

        def eng(*x, **k):
            stamp("in")
            try:
                return _design(*x, **k)
            finally:
                stamp("out")
        engine.design = eng
        # Where the post-design wall goes: the writes themselves vs tearing the writer pool and its
        # forkserver down at the end of every design() call (writer_scope -> close_writers).
        for name in ("write_designs", "close_writers"):
            fn = getattr(IO, name)

            def timed(*x, _fn=fn, _k=name, **k):
                t = time.perf_counter()
                try:
                    return _fn(*x, **k)
                finally:
                    seg[_k + "_s"] = seg.get(_k + "_s", 0.0) + time.perf_counter() - t
            setattr(IO, name, timed)
        out_root = Path(tempfile.mkdtemp(prefix="bxf-split-rfd4-"))
        n = {"i": 0}

        keep = {"keep_writers": True} if a.keep_writers else {}

        def one_call():
            n["i"] += 1
            out = out_root / f"c{n['i']}"
            design(fixture, out, num_designs=a.designs, seed=42, engine=engine, **keep)
            return out, a.designs
        rec["region"] = f"rfd4.design({fixture.name}, num_designs={a.designs}, {keep})"
    else:
        import tt_baseline as B
        from tt_bio.main import _resolve_sampling_steps
        B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
        if a.model.startswith("esmfold2"):
            import tt_bio.esmfold2_runtime as R
            bracket(R, "fold_complex")
        else:
            bracket(W, "openfold3_device_fold")
        fix = tree / "perf" / "size512" / "fixtures"
        one_fold, meta, _state = B.build_fold(
            a.model, tree / f".msa_xmodel_{a.model}_512", fix / "cdk2x2_512.yaml",
            fix / "cdk2x2_512.a3m", fast=a.fast, write_pae=a.write_pae)

        def one_call():
            one_fold()
            return Path(meta["struct_dir"]), 1
        rec["region"] = meta["timed_region"]

    def one(tag):
        seg.clear()
        with clocksample.during(period=1.0) as clk:
            stamp("t0")
            out, per = one_call()
            stamp("t1")
        t = time.perf_counter(); W._read_outputs(out); outputs_s = time.perf_counter() - t
        # every output file but its write clock (`_entry.time`), so two trees can be compared
        digests = {p.name: hashlib.sha256(b"".join(
            ln for ln in p.read_bytes().splitlines(True) if not ln.startswith(b"_entry.time"))).hexdigest()[:16]
            for p in sorted(Path(out).glob("*.cif"))}
        cs = clk.summary().get(0) or {}
        r = {"tag": tag, "per_call": per,
             "wall_s": round(seg["t1"] - seg["t0"], 4),
             "pre_s": round(seg["in"] - seg["t0"], 4), "pre_cpu_s": round(seg["in_cpu"] - seg["t0_cpu"], 4),
             "fold_s": round(seg["out"] - seg["in"], 4), "fold_cpu_s": round(seg["out_cpu"] - seg["in_cpu"], 4),
             "post_s": round(seg["t1"] - seg["out"], 4), "post_cpu_s": round(seg["t1_cpu"] - seg["out_cpu"], 4),
             "outputs_s": round(outputs_s, 4),
             **{k: round(v, 4) for k, v in seg.items() if k in ("write_designs_s", "close_writers_s")},
             "aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")},
             "loadavg": open("/proc/loadavg").read().split()[:3], "digests": digests}
        r["movable_frac"] = round((r["post_s"] + r["outputs_s"]) / (r["wall_s"] + r["outputs_s"]), 4)
        print(json.dumps(r), flush=True)
        return r

    rec["cold"] = one("cold")
    for i in range(a.repeat):
        rec["folds"].append(one(f"warm{i}"))
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
    med = lambda k: round(statistics.median(f[k] for f in rec["folds"]), 4)
    rec["median"] = {k: med(k) for k in ("wall_s", "pre_s", "fold_s", "post_s", "post_cpu_s",
                                         "outputs_s", "movable_frac")}
    rec["median"]["aiclk"] = statistics.median(f["aiclk"]["median"] or 0 for f in rec["folds"])
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print("MEDIAN", json.dumps(rec["median"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
