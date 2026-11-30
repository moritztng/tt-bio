"""The fair TT number for RFD4: one size, one chip, under state/rfd4/PROTOCOL.md section 10.

    TT_VISIBLE_DEVICES=<card> python perf/rfd4/fair/run.py --spec state/rfd4/inputs/pdl1-128.yaml \
        --weights <bundle> --out <dir> --part p150a [--ceiling 128] [--batches 5]

Two phases, one process, every line appended to `<out>/runs.jsonl`:

1. Climb. The sample width doubles from 1 (or grows by `--ladder-step` from `--ladder-start`) until the card pushes back (a rung that errors, a rung
   the chunker had to run narrower because DRAM refused it, or two rungs in a row that buy under
   2 %) or the protocol's ceiling (b128 / b64 / b32 at 128 / 256 / 512 tokens). Each rung pays one
   compile call, then one warm screen batch.
2. Measure. At the best rung, warm batches until `--batches` (>= 5) of them are clean (at most
   `--max-attempts`), each one full batch of finished designs on its own seed. These are the lines the evidence file is built from.

A warm line spans what a user waits for: spec parse, featurisation, all 60 sampler steps of the
released `thinking_medium` recipe (180 trunk passes), the decode and every CIF written. The engine
takes its depth from the recipe and refuses a shorter one, and every batch checks it: the trunk counts the
passes and block forwards that actually ran and the decoder the designs it decoded (`DesignEngine.counted`),
and a batch whose count is not the recipe's ends the run (`work_mismatch`). Each line carries a sha256 of
every design's decoded output (`DesignOutput.digests`) and one over the batch, so any line can be rerun on
its seed and width and checked.

Clock and contention are sampled DURING each batch, on threads, never once at a boundary:

* AICLK at 1 Hz (`perf/clocksample.py`). A median under 1200 MHz marks the line `clock_artifact`.
* Foreign CPU: busy cores on the box that are not this process or its children, from /proc/stat.
  A median over `--max-foreign-cores` marks the line `contended`. Before every batch the harness waits
  (up to `--quiet-timeout`) for a 10 s window under that cap, so a loud box costs a wait, not a batch.
  Each line names the busiest surviving foreign processes (`foreign_top`), the share of foreign load
  they do not explain (`foreign_unattributed_cores`, work by processes that already exited) and the
  commands spawned during the batch (`foreign_spawned`).
* Foreign device holders: any other pid with a /dev/tenstorrent node open, from /proc/*/fd. A lease
  file does not see a short-lived process per arm; an open fd does. Any one marks it `contended`.

`sha` and `tree_dirty` describe the tree `tt_bio` is imported from (PYTHONPATH), so this harness
can drive a pristine checkout of main without being part of it.

A line with a `discard` reason stays in runs.jsonl for the record and never reaches the evidence
file (`verdict.py`): a contended or under-clocked run is discarded, not averaged.
"""
import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/ for clocksample

from tt_bio.main import ensure_p300_mesh_descriptor

ensure_p300_mesh_descriptor()

import clocksample  # noqa: E402
from fairbox import Contention, board_type  # noqa: E402

MIN_GAIN = 0.02
CEILING = {128: 128, 256: 64, 512: 32}  # PROTOCOL section 4


def per_design(total, width):
    return total // width if total % width == 0 else round(total / width, 3)


def work_mismatch(ran, passes, width, blocks_per_pass):
    """Why the counted work of a `width`-design batch is not the recipe's `passes` trunk passes a design,
    each of `blocks_per_pass` blocks, and one decode a design; None when it is."""
    want = {"trunk_passes": passes * width, "trunk_blocks": passes * width * blocks_per_pass, "decoded": width}
    bad = [f"{k} counted {ran[k]}, scheduled {v}" for k, v in want.items() if ran[k] != v]
    return "; ".join(bad) or None


def _median(xs):
    return round(statistics.median(xs), 1) if xs else None


def git(*args):
    """git in the tree tt_bio is imported from: that is the code being measured, not this harness."""
    import tt_bio
    return subprocess.run(["git", *args], capture_output=True, text=True,
                          cwd=Path(tt_bio.__file__).resolve().parent).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True, help="p150a for the gated number; anything else is a dev line")
    ap.add_argument("--host", default=os.uname().nodename)
    ap.add_argument("--ceiling", type=int, help="widest rung; default the protocol's per-size ceiling")
    ap.add_argument("--ladder-start", type=int, default=1)
    ap.add_argument("--ladder-step", type=int, help="grow each rung by this many designs instead of doubling")
    ap.add_argument("--batch", type=int, help="skip the climb and measure at this width")
    ap.add_argument("--batches", type=int, default=5, help="warm batches at the best width (protocol: >= 5)")
    ap.add_argument("--seed", type=int, default=1000, help="batch i runs on seed + i")
    ap.add_argument("--max-foreign-cores", type=float, default=1.0)
    ap.add_argument("--quiet-timeout", type=float, default=1800,
                    help="before each batch, wait up to this many s for the box to fall under --max-foreign-cores")
    ap.add_argument("--max-attempts", type=int,
                    help="measure batches to try for --batches clean ones; default 3 x --batches")
    ap.add_argument("--shared-box", action="store_true",
                    help="dev line on a multi-chip box other rows share: other pids holding a device are recorded "
                         "in every line instead of aborting or discarding it; refused with --part p150a")
    ap.add_argument("--lane-width", type=int,
                    help="run a batch as interleaved lanes of at most this many designs a trunk call "
                         "(`sampler.run_lanes`), so one lane's host work hides behind another's trunk; "
                         "default: the whole batch in one trunk call")
    ap.add_argument("--overlap-writes", action="store_true",
                    help="measure batches back to back, each batch's CIFs written while the next one designs "
                         "(a served stream): a line's write_s is the wait on the previous batch's writes, the "
                         "last batch's flush is its own line and the summary's stream rate counts it")
    ap.add_argument("--heads-on-card", action="store_true",
                    help="run the readout heads on the card (`DesignEngine.heads_on_card`); moves numerics, a dev line")
    a = ap.parse_args()
    if a.shared_box and a.part == "p150a":
        ap.error("--shared-box is a dev line; the gated p150a number needs the box to itself")

    from tt_bio import rfd4
    from tt_bio.rfd4 import engine as E
    from tt_bio.rfd4 import sampler

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "runs.jsonl", "a")
    card = os.environ.get("TT_VISIBLE_DEVICES")
    sha, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    base = {"part": a.part, "host": a.host, "card": card, "sha": sha, "tree_dirty": dirty,
            # tt-smi walks every chip on the box, including ones other users hold, and hangs behind a dead ARC
            "board_type": "unprobed (--shared-box)" if a.shared_box else board_type(), "raw": str(out), "spec": a.spec}

    def emit(rec):
        rec = {**rec, **base, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    before = Contention.device_holders()
    if before and not a.shared_box:
        emit({"kind": "abort", "why": "another process holds a Tenstorrent device on this box",
              "foreign_device_holders": sorted(before)})
        sys.exit(2)

    with clocksample.during(period=1.0) as clk:
        t0 = time.perf_counter()
        engine = E.DesignEngine(a.weights, recipe="thinking_medium")
        engine.heads_on_card = a.heads_on_card
        t_build = time.perf_counter() - t0
    emit({"kind": "cold", "phase": "load", "what": "device open + weight upload", "wall_s": round(t_build, 2),
          "aiclk": clk.summary()})
    passes = int(sum(sampler.recycle_depths(engine.spec, engine.spec.nsteps)))
    size = None
    pending = None  # --overlap-writes: the previous measured batch's writes, still running

    def batch(width, seed, kind, phase, overlap=False):
        """One full batch of `width` finished designs on `seed`, timed end to end. With `overlap` its
        writes are left running and the next batch's line waits for them instead (no quiet wait in
        between: the writes must overlap timed work, never an untimed pause)."""
        nonlocal size, pending
        engine.max_parallel_samples = lane = min(width, a.lane_width or width)
        d = out / (f"b{width}" if lane == width else f"b{width}l{lane}") / f"{phase}-s{seed}"
        if pending is None:
            waited, loud, wait_con = Contention.wait_quiet(a.max_foreign_cores, timeout=a.quiet_timeout)
        else:
            waited = 0
        with clocksample.during(period=1.0) as clk, Contention() as con:
            t0 = time.perf_counter()
            ex = rfd4.prepare_examples(a.spec, d / "inputs")[0]
            features, atom_array = rfd4.featurize(ex.cif, seed=seed)
            t_feat = time.perf_counter() - t0
            c0 = engine.counted()
            o = engine.design(features, num_designs=width, nsteps=engine.spec.nsteps, seed=seed, rng="per_design")
            t_design = time.perf_counter() - t0 - t_feat
            if pending is not None:
                pending.result()
                pending = None
            writes = rfd4.write_designs(o, features, atom_array,
                                        [d / f"{ex.example_id}_s{seed}_d{k}.cif" for k in range(width)], wait=False)
            if overlap:
                pending = writes
            else:
                writes.result()
            wall = time.perf_counter() - t0
        c1 = engine.counted()
        size = int(features["padding_mask"].shape[-1])
        ran = {k: c1[k] - c0[k] for k in ("trunk_passes", "trunk_blocks", "decoded")}
        digests = o.digests()
        cs = clk.summary().get(0) or {}
        mhz = cs.get("median")
        rec = {"kind": kind, "phase": phase, "size": size, "batch": width, "lane_width": lane, "width_achieved": engine.chunk_width,
               "designs": width, "wall_s": round(wall, 3), "designs_per_s": round(width / wall, 5),
               "featurize_s": round(t_feat, 3), "design_s": round(t_design, 3),
               "write_s": round(wall - t_feat - t_design, 3), "overlap_writes": overlap,
               "heads_on_card": engine.heads_on_card, "recipe": "thinking_medium",
               "steps": engine.spec.nsteps, "trunk_passes": passes, "seed": seed, "rng": "per_design",
               "trunk_passes_counted": per_design(ran["trunk_passes"], width),
               "trunk_blocks_counted": per_design(ran["trunk_blocks"], width),
               "decoded_counted": ran["decoded"],
               "digest": hashlib.sha256("".join(digests).encode()).hexdigest(), "design_digests": digests,
               "aiclk_mhz": mhz, "aiclk_min_mhz": cs.get("min"), "aiclk_samples": cs.get("n", 0),
               "power_w": _median(clk.power.get(0)), "power_w_peak": max(clk.power.get(0) or [None]),
               "host_load_per_core_median": round(statistics.median(clk.load), 3) if clk.load else None,
               **con.summary(), "quiet_wait_s": waited}
        if waited:
            rec["quiet_wait_last"] = {"foreign_cores_median": loud, **{k: wait_con[k] for k in
                                      ("foreign_top", "foreign_unattributed_cores", "foreign_spawned")}}
        why = []
        floor = clocksample.clock_floor_mhz()
        if mhz is None or mhz < floor:
            why.append(f"clock_artifact: AICLK median {mhz} < {floor} MHz")
        if con.holders and not a.shared_box:
            why.append(f"contended: device held by {sorted(con.holders)}")
        if (rec["foreign_cores_median"] or 0) > a.max_foreign_cores:
            why.append(f"contended: {rec['foreign_cores_median']} foreign cores > {a.max_foreign_cores}")
        if engine.chunk_width < lane:
            why.append(f"chunked: DRAM ran width {lane} at {engine.chunk_width}")
        short = work_mismatch(ran, passes, width, c1["blocks_per_pass"])
        if short:
            why.append(f"work_mismatch: {short}")
        if why:
            rec["discard"] = "; ".join(why)
        emit(rec)
        if short:  # the no-cheat rule is checked, not assumed: a batch that ran other work than the recipe ends the cell
            raise SystemExit(f"rfd4 fair: {short} (seed {seed}, width {width}); the cell is invalid")
        return rec

    with rfd4.io.writer_scope():
        # Width 1 pays the first compile of everything; it is reported, never amortised.
        first = batch(1, a.seed, "cold", "compile")
        ceiling = a.ceiling or CEILING.get(size, 32)

        if a.batch:
            best = a.batch
            if a.batch != 1:
                batch(best, a.seed, "cold", "compile")
        else:
            rungs, best, top, flat = [], 1, 0.0, 0
            width = a.ladder_start
            while width <= ceiling:
                try:
                    if width != 1:
                        batch(width, a.seed, "cold", "compile")
                    r = batch(width, a.seed + 1, "warm", "screen")
                except Exception as exc:  # noqa: BLE001 -- the climb records why a rung failed, then stops
                    emit({"kind": "error", "phase": "screen", "batch": width, "size": size,
                          "error": f"{type(exc).__name__}: {str(exc)[:600]}"})
                    break
                rungs.append(r)
                if r["width_achieved"] < r["lane_width"]:
                    break  # DRAM refused this width
                dps = r["designs_per_s"]
                flat = flat + 1 if dps < top * (1 + MIN_GAIN) else 0
                if dps > top:
                    best, top = width, dps
                if flat >= 2:
                    break
                width = width + a.ladder_step if a.ladder_step else width * 2
            stop = ("ceiling" if width > ceiling else "pushback")
            emit({"kind": "climb", "size": size, "best_batch": best, "stopped": stop, "ceiling": ceiling,
                  "rungs": [{k: r.get(k) for k in ("batch", "width_achieved", "designs_per_s", "aiclk_mhz",
                                                   "foreign_cores_median", "discard")} for r in rungs]})

        lines, good = [], []
        while len(good) < a.batches and len(lines) < (a.max_attempts or 3 * a.batches):
            r = batch(best, a.seed + 10 + len(lines), "warm", "measure", overlap=a.overlap_writes)
            lines.append(r)
            if "discard" not in r:
                good.append(r["designs_per_s"])
        stream = {}
        if pending is not None:  # the last batch is done when its last CIF is on disk
            t0 = time.perf_counter()
            pending.result()
            flush = time.perf_counter() - t0
            emit({"kind": "flush", "phase": "measure", "size": size, "batch": best, "seed": lines[-1]["seed"],
                  "wall_s": round(flush, 3)})
            total = sum(r["wall_s"] for r in lines) + flush
            stream = {"overlap_writes": True, "stream_wall_s": round(total, 3), "flush_s": round(flush, 3),
                      "designs_per_s_stream": round(best * len(lines) / total, 5)}
        emit({"kind": "summary", "size": size, "batch": best, "batches": len(lines), "clean": len(good), **stream,
              "designs_per_s_median": round(statistics.median(good), 5) if good else None,
              "designs_per_s_min": min(good, default=None), "designs_per_s_max": max(good, default=None),
              "compile_wall_s": first["wall_s"]})


if __name__ == "__main__":
    main()
