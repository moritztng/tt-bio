"""Unprofiled stage split of warm OpenDDE v2 folds on one chip: where the served fold's wall goes, segment by segment.

One process: load, one cold fold, then --warm timed folds, then --probe folds. Every fold records host timestamps at
the fold's segment boundaries (input embed + trunk, each trunk cycle, refiner, pair conditioning, seam, sampler,
confidence) plus AICLK sampled during the fold and the coords sha256, one JSON line in OUT/folds.jsonl.

Timed folds add nothing to the device stream: the marks are time.perf_counter() on entry and exit of a Python call,
so a mark only means "the host got here", and the chip may still be working through what was queued before it.
Probe folds put ttnn.synchronize_device at every boundary, so a probe segment is device time plus whatever host
work the segment does with the chip drained. Probe walls are never a timed number; they attribute idle.

idle per segment = segment wall - Tracy kernel sum of the same segment (census, scaled to the in-fold clock).

usage: python split.py OUT --model opendde-v2 --input JOB.json --chip N --checkpoint CKPT [--warm 2] [--probe 1]
       (cwd = the input's directory; env as the fair harness; TT_VISIBLE_DEVICES set from --chip)
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
ROOT = HERE.parents[3]
sys.path[:0] = [str(ROOT), str(ROOT / "perf"), str(ROOT / "perf/mol1/fair")]

WORK = ["--recycling_steps", "10", "--sampling_steps", "200", "--diffusion_samples", "5"]

# (object path, attribute, segment name). Patched on the loaded model, so a renamed method fails loudly.
SEGMENTS = [("eng", "_residue_trunk", "trunk"), ("eng", "expand_and_refine", "refiner"),
            ("P", "_diffusion_pair_cond", "pair_cond"), ("P", "_pair_z_seam", "seam"),
            ("D", "_atom_cond", "atom_cond"), ("mod", "edm_sample", "sampler"), ("P", "_confidences", "confidence")]


class Marks:
    def __init__(self):
        self.ev, self.sync = [], None

    def mark(self, what):
        if self.sync:
            self.sync()
        self.ev.append((what, time.perf_counter()))

    def wrap(self, fn, name):
        def w(*a, **kw):
            self.mark(f"{name}>")
            try:
                return fn(*a, **kw)
            finally:
                self.mark(f"{name}<")
        return w

    def progress(self, inner):
        def p(stage, *a, **kw):
            if stage == "trunk" and "step" in kw:
                self.mark(f"cycle{kw['step']}")
            return inner(stage, *a, **kw) if inner else None
        return p


def install(m, marks):
    """Wrap every segment boundary of the loaded engine. Returns the coords holder."""
    import tt_bio.protenix as PX
    eng = m
    P = eng._protenix
    objs = {"eng": eng, "P": P, "D": P.diffusion, "mod": PX}
    for o, attr, name in SEGMENTS:
        tgt = objs[o]
        setattr(tgt, attr, marks.wrap(getattr(tgt, attr), name))
    fold, got = eng.fold, {}

    def keep(*a, **kw):
        kw["progress_fn"] = marks.progress(kw.get("progress_fn"))
        marks.mark("fold>")
        r = fold(*a, **kw)
        marks.mark("fold<")
        got["c"] = (r[0] if isinstance(r, tuple) else r).detach().float().cpu()
        return r
    eng.fold = keep
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--model", required=True)
    ap.add_argument("--input", required=True)
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--checkpoint")
    ap.add_argument("--warm", type=int, default=2)
    ap.add_argument("--probe", type=int, default=1)
    a = ap.parse_args()

    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    os.environ["TT_BIO_LEASE_CARDS"] = str(a.chip)
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    import ttnn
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
    state.bind_run(f"{a.model}-idle", cfg)
    marks = Marks()
    got = install(state.model, marks)
    dev = state.model._protenix.diffusion.dev
    sha = (ROOT / ".sha").read_text().strip() if (ROOT / ".sha").exists() else subprocess.run(
        ["git", "-C", str(ROOT), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    log = open(out / "folds.jsonl", "a")
    log.write(json.dumps({"ev": "load", "model": a.model, "chip": a.chip, "s": round(time.time() - t0, 2),
                          "sha": sha, "host": os.uname().nodename}) + "\n")
    log.flush()
    kinds = ["cold"] + ["warm"] * a.warm + ["probe"] * a.probe
    for i, kind in enumerate(kinds):
        seed = 101 + (i if kind != "probe" else 1)   # a probe refolds warm fold 1's seed: same work, same digest
        sdir = out / f"f{i}-s{seed}"
        sdir.mkdir(exist_ok=True)
        marks.ev.clear()
        marks.sync = (lambda: ttnn.synchronize_device(dev)) if kind == "probe" else None
        got.clear()
        load0 = os.getloadavg()[0]
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            metrics, _, _ = state.predict_one(fair.seeded(jobs[0], seed), dict(cfg, seed=seed, struct_dir=str(sdir)))
            wall = time.perf_counter() - t0
        c = got.get("c")
        s = clocksample.during.summary(clk)
        clk0 = next(iter(s.values()), {})
        log.write(json.dumps({
            "ev": "fold", "model": a.model, "fold": i, "kind": kind, "seed": seed, "wall_s": round(wall, 3),
            "aiclk_mhz": clk0.get("median"), "aiclk_min": clk0.get("min"), "aiclk_max": clk0.get("max"),
            "aiclk_n": clk0.get("n"), "load": [round(load0, 1), round(os.getloadavg()[0], 1)],
            "marks": [(w, round(t - t0, 4)) for w, t in marks.ev],
            "plddt": metrics.get("plddt"), "tokens": metrics.get("n_tokens"),
            "coords_sha256": hashlib.sha256(c.numpy().tobytes()).hexdigest() if c is not None else None,
            "dit_gres": list(getattr(sys.modules.get("tt_bio.tenstorrent"), "DIT_GRES_STATS", []) or []),
            "sha": sha}) + "\n")
        log.flush()


if __name__ == "__main__":
    main()
