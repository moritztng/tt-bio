"""Warm folds of one model on one chip, the host side sampled by py-spy during chosen folds only.

One process: load, one cold fold, then --warm folds. Folds listed in --profile run under
`py-spy record --pid <self> --native --idle` (collapsed stacks, one file per fold); the others are clean walls.
Each fold records its wall, AICLK (min/median/max sampled during the fold), host load and coords digest, one JSON
line in OUT/folds.jsonl. The process grants ptrace to any tracer (PR_SET_PTRACER) so py-spy works under
yama ptrace_scope 1 without sudo.

usage: python warm_profile.py OUT --model opendde|opendde-v2 --input JOB.json --chip N [--checkpoint CKPT]
       [--warm 3] [--profile 2] [--size 256]   (cwd = the input's directory; env as the fair harness)
"""
import argparse
import ctypes
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "perf"), str(ROOT / "perf/mol1/fair")]

WORK = ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5"]


def allow_any_tracer():
    PR_SET_PTRACER, ANY = 0x59616D61, ctypes.c_ulong(-1)
    ctypes.CDLL(None, use_errno=True).prctl(PR_SET_PTRACER, ANY, 0, 0, 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--profile", type=int, nargs="*", default=[2])
    ap.add_argument("--pyspy", default="py-spy")
    ap.add_argument("--rate", type=int, default=100)
    a = ap.parse_args()

    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    os.environ["TT_BIO_LEASE_CARDS"] = str(a.chip)
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import clocksample
    import run as fair
    from tt_bio import worker as W

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    (out / "msa-none").mkdir(exist_ok=True)
    extra = [*WORK, "--msa_cache_only", "--msa_dir", str(out / "msa-none")]
    if a.checkpoint:
        extra += ["--checkpoint", str(Path(a.checkpoint).resolve())]
    cfg, jobs = fair.run_config(a.model, Path(a.input).resolve(), out, extra)
    W._ensure_local_artifacts(cfg)
    state = W._WorkerState("tenstorrent")
    t0 = time.time()
    state.load_model(cfg)
    state.bind_run(f"{a.model}-host256", cfg)
    m = state.model
    fold, got = m.fold, {}

    def keep(*args, **kw):
        r = fold(*args, **kw)
        got["c"] = (r[0] if isinstance(r, tuple) else r).detach().float().cpu()
        return r
    m.fold = keep
    allow_any_tracer()
    sha = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log = open(out / "folds.jsonl", "a")
    log.write(json.dumps({"ev": "load", "model": a.model, "chip": a.chip, "s": round(time.time() - t0, 2),
                          "sha": sha, "host": os.uname().nodename}) + "\n")
    log.flush()
    for i in range(1 + a.warm):
        seed = 101 + i
        sdir = out / f"f{i}-s{seed}"
        sdir.mkdir(exist_ok=True)
        spy = None
        if i in a.profile:
            spy = subprocess.Popen([a.pyspy, "record", "--pid", str(os.getpid()), "--native", "--idle", "--threads",
                                    "--rate", str(a.rate), "--format", "raw",
                                    "-o", str(out / f"pyspy-f{i}.txt")],
                                   stdout=open(out / f"pyspy-f{i}.log", "w"), stderr=subprocess.STDOUT)
            time.sleep(3)   # attach before the fold starts
        load0 = os.getloadavg()[0]
        got.clear()
        with clocksample.during(period=1.0) as clk:
            t0 = time.time()
            metrics, _, _ = state.predict_one(fair.seeded(jobs[0], seed), dict(cfg, seed=seed, struct_dir=str(sdir)))
            wall = time.time() - t0
        if spy:
            spy.send_signal(signal.SIGINT)
            spy.wait(timeout=120)
        c = got.get("c")
        if c is not None:
            torch.save(c, sdir / "coords.pt")   # structure deviation between arms of a lever A/B
        s = clocksample.during.summary(clk)
        clk0 = next(iter(s.values()), {})
        log.write(json.dumps({
            "ev": "fold", "model": a.model, "fold": i, "kind": "cold" if i == 0 else "warm",
            "profiled": i in a.profile, "seed": seed, "wall_s": round(wall, 3),
            "aiclk_mhz": clk0.get("median"), "aiclk_min": clk0.get("min"), "aiclk_max": clk0.get("max"),
            "aiclk_n": clk0.get("n"), "load": [round(load0, 1), round(os.getloadavg()[0], 1)],
            "plddt": metrics.get("plddt"), "tokens": metrics.get("n_tokens"),
            "coords_sha256": hashlib.sha256(c.numpy().tobytes()).hexdigest() if c is not None else None,
            "finite": bool(c is not None and torch.isfinite(c).all()), "sha": sha}) + "\n")
        log.flush()


if __name__ == "__main__":
    main()
