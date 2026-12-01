"""Back-to-back throughput on one chip: N folds served serially vs with each fold's finish overlapped.

`serial` is today's worker: predict_one per job, so rank + structure + confidence write-out of fold i sits between
fold i and fold i+1 while the chip idles. `overlap` calls `fold_one` and hands the returned `finish` to one host
thread, so fold i+1 starts as soon as fold i's coordinates are on the host. Same seeds in both arms, so the coords
digests must match per seed (the lever moves no number). Blocks alternate (serial, overlap, serial, overlap ...)
after one warm fold; a block's rate is N / (last finish - first fold start). AICLK sampled at 1 Hz during each block.

    TT_VISIBLE_DEVICES=<chip> PYTHONPATH=<tree> python perf/opendde_v2/batch/stream.py --model opendde-v2 \
        --input k256_5sak.json --checkpoint <ckpt> --out <dir> [--folds 6 --blocks 4]
"""
import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[2] / "mol1" / "fair"))
sys.path.insert(0, str(HERE.parents[2]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="opendde-v2")
    ap.add_argument("--input", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--folds", type=int, default=6)
    ap.add_argument("--blocks", type=int, default=4)
    ap.add_argument("--seed", type=int, default=101)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import clocksample
    from run import run_config, seeded
    from tt_bio import worker as W

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "msa-none").mkdir(exist_ok=True)  # the input's own a3m files are the only MSA source (PROTOCOL 10)
    log = open(out / "stream.jsonl", "a")

    def emit(rec):
        rec["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    cfg, jobs = run_config(a.model, Path(a.input).resolve(), out,
                           ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5",
                            "--msa_cache_only", "--msa_dir", str(out / "msa-none"), "--checkpoint", a.checkpoint])
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    t0 = time.time()
    state.load_model(cfg)
    state.bind_run(f"{a.model}-stream", cfg)
    emit({"phase": "load", "wall_s": round(time.time() - t0, 2),
          "work": {k: cfg.get(k) for k in ("recycling_steps", "sampling_steps", "diffusion_samples")}})

    digest = {}
    fold = state.model.fold

    def recorded_fold(*args, **kw):  # the coords digest per seed: overlap must not move a bit
        r = fold(*args, **kw)
        c = r[0] if isinstance(r, tuple) else r
        digest["c"] = hashlib.sha256(c.detach().float().cpu().numpy().tobytes()).hexdigest()[:16]
        return r

    state.model.fold = recorded_fold

    def job(block, i):
        seed = a.seed + i
        sdir = out / f"b{block}-f{i}-s{seed}"
        sdir.mkdir(parents=True, exist_ok=True)
        return seeded(jobs[0], seed), dict(cfg, seed=seed, struct_dir=str(sdir)), seed

    p, c, _ = job("warm", 0)
    t0 = time.time()
    state.predict_one(p, c)
    emit({"phase": "warm", "wall_s": round(time.time() - t0, 2)})

    pool = ThreadPoolExecutor(1)
    for b in range(a.blocks):
        arm = "serial" if b % 2 == 0 else "overlap"
        folds, pending = [], None
        with clocksample.during(period=1.0) as clk:
            start = time.time()
            for i in range(a.folds):
                path, jc, seed = job(b, i)
                f0 = time.time()
                if arm == "serial":
                    m, _, _ = state.predict_one(path, jc)
                    f1 = time.time()
                else:
                    finish = state.fold_one(path, jc)
                    f1 = time.time()
                    if pending is not None:
                        pending.result()  # one finish in flight: the host never queues work behind the chip
                    pending = pool.submit(finish)
                folds.append({"seed": seed, "fold_s": round(f1 - f0, 3), "coords": digest.get("c")})
            if pending is not None:
                pending.result()
            wall = time.time() - start
        cs = clk.summary().get(0) or {}
        emit({"phase": "block", "block": b, "arm": arm, "folds": a.folds, "wall_s": round(wall, 3),
              "s_per_fold": round(wall / a.folds, 3), "preds_per_s": round(a.folds / wall, 6),
              "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"), "aiclk_n": cs.get("n"),
              "per_fold": folds})
    emit({"phase": "done"})


if __name__ == "__main__":
    main()
