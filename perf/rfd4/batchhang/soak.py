"""Soak a batched RFD4 design call on one chip, to count calls that never return.

    TT_VISIBLE_DEVICES=<chip> python soak.py --spec pdl1-224.yaml --weights nvidia/RFD4-Proteina --batch 4 \
        --budget-s 240 --out <dir>

One width-1 call (it pays the first compile, as perf/rfd4/fair/run.py does), then width `--batch` calls until
`--budget-s` has passed. `<out>/calls.jsonl` gets a line before and after every call. The hang this looks for spins
in a device read with the GIL held, so nothing in this process can report it: soak_cell.sh watches the file's age
from outside. Seeds cycle over four values, so a digest can be compared between calls, cells and trees.

`--rendezvous DIR N` makes N cells start their first batched call in the same second: each drops a file in DIR after
its width-1 call and waits for N of them (at most `--rendezvous-wait` seconds, then it goes alone and says so).
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--budget-s", type=float, default=240, help="no batched call starts after this many seconds")
    ap.add_argument("--seed", type=int, default=1010)
    ap.add_argument("--no-b1", action="store_true", help="skip the width-1 call")
    ap.add_argument("--rendezvous", nargs=2, metavar=("DIR", "N"), help="start the first batched call with N-1 others")
    ap.add_argument("--rendezvous-wait", type=float, default=420)
    a = ap.parse_args()

    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4.trunk import mode_levers

    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    os.chdir(Path(a.spec).resolve().parent)  # the spec names its structure file relative to itself
    log = open(out / "calls.jsonl", "a")

    def emit(**rec):
        log.write(json.dumps({"t": round(time.time(), 2), **rec}) + "\n")
        log.flush()

    t_start = time.time()
    engine = E.DesignEngine(a.weights, recipe="thinking_medium")
    emit(ev="open", levers=sorted(mode_levers()))
    ex = rfd4.prepare_examples(a.spec, out / "inputs")[0]

    def call(width, seed, phase, i):
        engine.max_parallel_samples = width
        features, _ = rfd4.featurize(ex.cif, seed=seed)
        emit(ev="start", phase=phase, i=i, width=width, seed=seed)
        with clocksample.during(period=1.0) as clk:
            t0 = time.perf_counter()
            o = engine.design(features, num_designs=width, nsteps=engine.spec.nsteps, seed=seed, rng="per_design")
            wall = time.perf_counter() - t0
        cs = clk.summary().get(0) or {}
        emit(ev="done", phase=phase, i=i, width=width, width_achieved=engine.chunk_width, seed=seed,
             size=int(features["padding_mask"].shape[-1]), design_s=round(wall, 3),
             digest=hashlib.sha256("".join(o.digests()).encode()).hexdigest(),
             aiclk_mhz=cs.get("median"), aiclk_min_mhz=cs.get("min"))

    if not a.no_b1:
        call(1, 1000, "b1", 0)
    if a.rendezvous:
        rdv, n = Path(a.rendezvous[0]), int(a.rendezvous[1])
        rdv.mkdir(parents=True, exist_ok=True)
        (rdv / f"{os.getpid()}.ready").touch()
        deadline = time.time() + a.rendezvous_wait
        beat = time.time()
        while len(ready := sorted(f.stat().st_mtime for f in rdv.glob("*.ready"))) < n and time.time() < deadline:
            time.sleep(0.2)
            if time.time() - beat > 30:  # soak_cell.sh reads a quiet file as a hang
                emit(ev="waiting", cells=len(ready))
                beat = time.time()
        go = ready[n - 1] + 5 if len(ready) >= n else time.time()  # every cell derives the same instant
        emit(ev="rendezvous", cells=len(ready), go=round(go, 2))
        time.sleep(max(0.0, go - time.time()))
        t_start = time.time()
    i = 0
    while i == 0 or time.time() - t_start < a.budget_s:
        call(a.batch, a.seed + i % 4, "compile" if i == 0 else "warm", i)
        i += 1
    emit(ev="end", batched_calls=i)


if __name__ == "__main__":
    main()
