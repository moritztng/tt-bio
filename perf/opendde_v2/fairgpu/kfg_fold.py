"""Time the OpenDDE v2 drop on one NVIDIA GPU under state/opendde-v2/PROTOCOL.md (derived from pvo_fold.py).

K resident processes share the GPU (the drop predicts one job per process; K is the same-work concurrency knob).
Each process builds the drop's InferenceRunner once ("load" line). For every input, rounds 0..warm: all K processes
predict the input at consecutive seeds; round 0 is the input's first-of-shape fold, rounds 1..warm are warm. A
round's wall runs from the start barrier to the last process's written output and includes the drop's own
preprocess_input + featurise + predict + dump (the CLI's span). One JSON line per round to --out/runs.jsonl.

  python -I kfg_fold.py --src DROP --inputs a.json .. --arm NAME --k 1 --warm 5 --out DIR --ckpt CKPT
      [--dtype fp32|bf16] [--trimul auto|torch|cuequivariance] [--triatt ..] [--no-tf32] [--no-fusion] [--seed0 101]
LAYERNORM_TYPE is read from the environment, as upstream does. Recipe = drop defaults (10 cycles, 200 steps,
5 samples, MSA on, templates off); there is no flag to change it.
"""
import argparse, json, multiprocessing as mp, os, sys, time, traceback
from datetime import datetime, timezone
from pathlib import Path

RECIPE = {"cycle": 10, "step": 200, "sample": 5, "use_msa": True, "use_template": False, "use_rna_msa": False,
          "need_atom_confidence": True, "model_name": "opendde_v2"}


def worker(rank, a, todo, done):
    sys.path.insert(0, a.src)
    import torch
    try:
        t0 = time.time()
        init = Path(a.out) / f"init-p{rank}"; init.mkdir(parents=True, exist_ok=True); os.chdir(init)
        from runner.batch_inference import build_predict_config, preprocess_input
        from runner.inference import InferenceRunner, load_inference_jobs
        from runner.dumper import DataDumper
        cfg = build_predict_config(out_dir=str(init), seeds=str(a.seed0), dtype=a.dtype, load_checkpoint_path=a.ckpt,
                                   trimul_kernel=a.trimul, triatt_kernel=a.triatt, enable_tf32=a.tf32,
                                   enable_fusion=a.fusion, **RECIPE)
        runner = InferenceRunner(cfg)
        ntok = {}
        feat = runner.featurizer.featurize
        def featurize(job, _f=feat):
            data, aa = _f(job)
            ntok.update(n_token=int(data["N_token"]), n_atom=int(data["N_atom"]), n_msa=int(data["N_msa"]))
            return data, aa
        runner.featurizer.featurize = featurize
        done.put(("ready", rank, time.time() - t0, None, {}))
    except Exception:
        done.put(("ready", rank, 0.0, traceback.format_exc(), {}))
        return
    while (job := todo.get()) is not None:
        inp, rnd, seed = job
        os.chdir(Path(inp).parent)  # precomputed_msa_dir paths are relative to the inputs directory
        d = Path(a.out) / Path(inp).stem / f"r{rnd}" / f"p{rank}"
        runner.configs.dump_dir, runner.configs.seeds = str(d), [seed]
        runner.dumper = DataDumper(base_dir=str(d), need_atom_confidence=runner.configs.need_atom_confidence,
                                   sorted_by_ranking_score=runner.configs.sorted_by_ranking_score)
        runner.error_dir = str(d / "ERR")
        torch.cuda.reset_peak_memory_stats()
        err = None
        try:
            jobs = load_inference_jobs(preprocess_input(inp, out_dir=str(d), use_msa=True))
            runner.run_jobs(jobs)
        except Exception:
            err = traceback.format_exc()[-2000:]
        torch.cuda.synchronize()
        mem = {"peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
               "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 2), **ntok}
        done.put(("done", rank, time.time(), err, mem))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--inputs", required=True, nargs="+", type=Path)
    ap.add_argument("--arm", required=True)
    ap.add_argument("--k", type=int, default=1)
    ap.add_argument("--warm", type=int, default=5)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--seed0", type=int, default=101)
    ap.add_argument("--dtype", default="fp32", choices=("fp32", "bf16"))
    ap.add_argument("--trimul", default="auto")
    ap.add_argument("--triatt", default="auto")
    ap.add_argument("--no-tf32", dest="tf32", action="store_false")
    ap.add_argument("--no-fusion", dest="fusion", action="store_false")
    a = ap.parse_args()
    a.out = a.out.resolve(); a.out.mkdir(parents=True, exist_ok=True)
    a.inputs = [str(p.resolve()) for p in a.inputs]
    # A missing MSA dir makes the drop search for one, which changes the work and the wall: refuse up front.
    for inp in a.inputs:
        for e in json.loads(Path(inp).read_text())[0]["sequences"]:
            m = e.get("proteinChain", {}).get("msa", {}).get("precomputed_msa_dir")
            if m and not (Path(inp).parent / m / "non_pairing.a3m").is_file():
                sys.exit(f"{inp}: MSA dir {m} missing")
    runs = a.out / "runs.jsonl"
    base = {"arm": a.arm, "k": a.k, "batch": a.k, "workers": a.k, "session": os.environ.get("KFG_SESSION", ""),
            "sha": os.environ.get("KFG_SHA", ""), "gpu": os.environ.get("KFG_GPU", ""), "raw": str(a.out),
            "recipe": RECIPE, "knobs": {"dtype": a.dtype, "trimul": a.trimul, "triatt": a.triatt, "tf32": a.tf32,
            "fusion": a.fusion, "layernorm": os.environ.get("LAYERNORM_TYPE", "torch")}}

    def emit(rec):
        rec["t"] = datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")
        with runs.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)

    ctx = mp.get_context("spawn")
    done, todos = ctx.Queue(), [ctx.Queue() for _ in range(a.k)]
    t0 = time.time()
    procs = [ctx.Process(target=worker, args=(r, a, todos[r], done)) for r in range(a.k)]
    for p in procs:
        p.start()
    ready = [done.get() for _ in procs]
    errs = [e for _, _, _, e, _ in ready if e]
    emit({**base, "kind": "cold", "phase": "load", "predictions": 0, "wall_s": round(time.time() - t0, 3),
          **({"kind": "failed", "error": errs[0][-2000:]} if errs else {})})
    seed = a.seed0
    for inp in a.inputs:
        if errs:
            break
        for rnd in range(a.warm + 1):
            seeds = list(range(seed, seed + a.k)); seed += a.k
            t0 = time.time(); start = time.time()
            for r, q in enumerate(todos):
                q.put((inp, rnd, seeds[r]))
            res = [done.get() for _ in procs]
            wall = round(max(t for _, _, t, _, _ in res) - t0, 3)
            errs = [e for _, _, _, e, _ in res if e]
            cifs = len(list((a.out / Path(inp).stem / f"r{rnd}").rglob("*.cif")))
            made = cifs // RECIPE["sample"]
            m0 = res[0][4]
            rec = {**base, "input": Path(inp).stem, "kind": "warm" if rnd else "cold", "phase": None if rnd else "first",
                   "round": rnd, "predictions": made, "wall_s": wall, "seed": seeds, "t0": start, "t1": start + wall,
                   "n_tokens": m0.get("n_token"), "n_atom": m0.get("n_atom"), "n_msa": m0.get("n_msa"),
                   "peak_alloc_gib": max(m.get("peak_alloc_gib", 0) for *_, m in res),
                   "peak_reserved_gib": max(m.get("peak_reserved_gib", 0) for *_, m in res)}
            if rec["phase"] is None:
                del rec["phase"]
            if errs or made != a.k:
                rec["kind"] = "failed"
                rec["error"] = (errs[0] if errs else f"wrote {cifs} CIFs, expected {a.k * RECIPE['sample']}")[-2000:]
            emit(rec)
            if errs:
                break
    for q in todos:
        q.put(None)
    for p in procs:
        p.join(timeout=60)
    sys.exit(1 if errs else 0)


if __name__ == "__main__":
    main()
