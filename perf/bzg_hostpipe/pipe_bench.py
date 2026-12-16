#!/usr/bin/env python3
"""Steady-state Boltz-2 folds/hour on one chip with the host stages beside the fold (BZG B3).

One resident model, one process, one chip (TT_VISIBLE_DEVICES). Three arms, run as alternating
blocks of --block folds so drift lands on every arm alike:

    serial  fold_one(p)() in line: featurise, fold, write, then the next target. Main before B3.
    finish  the worker loop since B3: fold N's write-out (a host-only finish) runs on one
            thread, wrapped in hostlane.beside, while the chip folds N+1.
    pipe    predict_many -> _stream_boltz2: one host thread writes N-1 and featurises N+1
            while the chip folds N.

A block's rate is folds / (last written output - block start), so a write still running after
the last fold is inside the block. Fold k of every arm reads the same staged file (fold_k.yaml,
same content, same seed), so its CIF must be byte-identical across arms; the run fails if not.
AICLK is sampled DURING each block (perf/clocksample.py) and a block under the arch floor is
marked clock_artifact. Protocol defaults are the ColabFold-CUDA cell: single sequence, 3
recycles, 200 steps, 1 sample, 512 tokens (state/bzg/CHARTER.md).

    pipe_bench.py --out <json> [--folds-per-arm 20] [--block 10] [--msa] [--size 512]
"""
import argparse
import hashlib
import json
import os
import socket
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "perf" / "b2x-flag-levers"))

import ab_flag_levers as AB  # noqa: E402  -- fixtures, cfg, MSA seeding
import clocksample  # noqa: E402

ARMS = ("serial", "finish", "pipe")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--folds-per-arm", type=int, default=20)
    ap.add_argument("--block", type=int, default=10)
    ap.add_argument("--arms", default=",".join(ARMS))
    ap.add_argument("--size", default="512")
    ap.add_argument("--msa", action="store_true", help="fold with the fixture's MSA instead of single sequence")
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--warmup", type=int, default=2)
    args = ap.parse_args()
    arms = args.arms.split(",")
    assert set(arms) <= set(ARMS), arms
    nblocks = -(-args.folds_per_arm // args.block)

    import torch
    torch.set_grad_enabled(False)
    from tt_bio import hostlane
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio import esmfold2 as _E
    import tt_bio as _TB
    _E.set_progress(lambda *a, **k: None)
    assert Path(_TB.__file__).resolve().is_relative_to(REPO), f"tt_bio from {_TB.__file__}"
    arch = None
    try:
        from tt_bio.tenstorrent import arch_name
        arch = arch_name()
    except Exception:
        pass

    work = Path(tempfile.mkdtemp(prefix="bzg-hostpipe-"))
    msa_dir = work / "msa"
    fix = AB.FIX / f"cdk2x2_{args.size}.yaml"
    if args.msa:
        AB._seed_msa(fix, (AB.FIX / f"cdk2x2_{args.size}.a3m").read_text(), msa_dir)
    msa_dir.mkdir(parents=True, exist_ok=True)
    AB.SAMPLING_STEPS, AB.RECYCLING_STEPS = args.steps, args.recycles
    cfg = AB.build_cfg(msa_dir, work / "unused")
    cfg["single_sequence"] = not args.msa
    staged = work / "in"
    staged.mkdir()
    n = args.block
    paths = [staged / f"fold_{k}.yaml" for k in range(n)]
    for p in paths:
        p.write_bytes(fix.read_bytes())

    out = {"doc": __doc__, "env": {
        "host": socket.gethostname(), "tt_visible_devices": os.environ.get("TT_VISIBLE_DEVICES"),
        "commit": os.popen(f"git -C {REPO} rev-parse HEAD").read().strip(),
        "dirty": bool(os.popen(f"git -C {REPO} status --porcelain tt_bio").read().strip()),
        "torch_threads": torch.get_num_threads(), "omp": os.environ.get("OMP_NUM_THREADS"),
        "arch": arch, "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol": {"size": args.size, "single_sequence": not args.msa, "recycling_steps": args.recycles,
                     "sampling_steps": args.steps, "diffusion_samples": AB.DIFFUSION_SAMPLES, "seed": AB.SEED},
    }, "blocks": []}
    args.out.parent.mkdir(parents=True, exist_ok=True)

    def dump():
        args.out.write_text(json.dumps(out, indent=1))

    _ensure_local_artifacts(cfg)
    t = time.perf_counter()
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-hostpipe", cfg)
    out["model_load_s"] = round(time.perf_counter() - t, 2)
    dump()

    def run_block(arm, sdir, k_paths):
        c = dict(cfg, struct_dir=str(sdir))
        stamps = []
        if arm == "serial":
            for p in k_paths:
                state.fold_one(p, c)()
                stamps.append(time.time())
        elif arm == "finish":
            pool, pending = ThreadPoolExecutor(1), None
            for p in k_paths:
                fin = state.fold_one(p, c)
                assert fin.on_host
                if pending is not None:
                    stamps.append(pending.result())
                pending = pool.submit(hostlane.beside(lambda f=fin: (f(), time.time())[1]))
            stamps.append(pending.result())
            pool.shutdown()
        else:
            state.predict_many(k_paths, c)
            stamps.append(time.time())
        return stamps

    def digests(sdir):
        return {f.name: hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(sdir.rglob("*.cif"))}

    for w in range(args.warmup):
        sdir = work / f"warm{w}"
        sdir.mkdir()
        t = time.time()
        run_block("serial", sdir, paths[:1])
        out["blocks"].append({"arm": "warmup", "wall_s": round(time.time() - t, 3)})
        print(f"warmup {w}: {out['blocks'][-1]['wall_s']} s", flush=True)
    dump()

    ref = None
    for b in range(nblocks):
        for arm in (arms if b % 2 == 0 else arms[::-1]):
            sdir = work / f"{arm}_{b}"
            sdir.mkdir()
            with clocksample.during(period=1.0) as clk:
                t0 = time.time()
                stamps = run_block(arm, sdir, paths)
                t1 = time.time()
            s = clk.summary()
            med = min((v["median"] for v in s.values()), default=None)
            dg = digests(sdir)
            assert len(dg) == n, f"{arm} block {b}: {len(dg)} CIFs, expected {n}"
            ref = ref or dg
            rec = {"arm": arm, "block": b, "folds": n, "wall_s": round(t1 - t0, 3),
                   "s_per_fold": round((t1 - t0) / n, 4), "folds_per_hour": round(3600 * n / (t1 - t0), 1),
                   "aiclk": s, "clock_artifact": med is None or clocksample.is_clock_artifact(med, arch),
                   "cif_identical_to_first_block": dg == ref, "loadavg": os.getloadavg(),
                   "stamps_rel": [round(x - t0, 3) for x in stamps]}
            out["blocks"].append(rec)
            print(f"{arm:6s} block {b}: {rec['s_per_fold']:.3f} s/fold {rec['folds_per_hour']:.0f} f/h "
                  f"aiclk {med} identical={rec['cif_identical_to_first_block']}", flush=True)
            dump()

    timed = [r for r in out["blocks"] if r["arm"] in arms]
    summ = {}
    for arm in arms:
        rs = [r for r in timed if r["arm"] == arm]
        tot_f, tot_s = sum(r["folds"] for r in rs), sum(r["wall_s"] for r in rs)
        summ[arm] = {"folds": tot_f, "s_per_fold": round(tot_s / tot_f, 4),
                     "folds_per_hour": round(3600 * tot_f / tot_s, 1),
                     "clock_artifact_blocks": sum(r["clock_artifact"] for r in rs)}
    if "serial" in summ:
        for arm in arms:
            summ[arm]["saved_s_per_fold_vs_serial"] = round(summ["serial"]["s_per_fold"] - summ[arm]["s_per_fold"], 4)
    out["summary"] = summ
    out["all_cifs_identical"] = all(r["cif_identical_to_first_block"] for r in timed)
    dump()
    print(json.dumps({"summary": summ, "all_cifs_identical": out["all_cifs_identical"]}, indent=1))
    return 0 if out["all_cifs_identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
