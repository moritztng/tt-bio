"""The fair TT number for Mol-1: one gated size on one or more chips of one box, under state/mol1/PROTOCOL.md
section 10.

    cd state/mol1/inputs && python <tt-bio>/perf/mol1/fair/run.py --input mol1-512.json --chips 0 \
        --part p150a --out <dir> [--rounds 5] [--model mol1]

One process per chip, each with its own device context, loads the model the way a JapanFold worker does
(`tt-bio predict` builds the run config, `_WorkerState.load_model` builds the model) and then folds through
`predict_one`, the serving path. The parent opens no device. Every line goes to `<out>/runs.jsonl`.

A round: every chip starts one prediction (the input on its own seed) at one barrier, and the round's
`wall_s` runs from the barrier to the last chip's written output. predictions = chips, so the rate is
predictions / wall_s and the gate divides it by `chips`. The first round per process compiles and is
`"kind":"cold"`; then `--rounds` warm rounds (protocol: >= 5), up to `--max-attempts` to get that many clean.

`--stream` times the chips free-running instead, the way the B200's K>1 rungs are timed (OpenDDE v2 PROTOCOL section 10,
D-ko-327): after the cold round, one start for all chips, then each chip folds `--rounds` warm predictions back to back
with no barrier. Each chip gets one line, its rate = folds / (its last output - the start), and its clock is read over
its own stretch only. `predictions_per_s` on that line is chips x that rate, so dividing by `chips` gives the chip, as
for a round. Every line says `timing: lockstep|stream`; a verdict never mixes the two in one cell.
A streamed chip serves back-to-back folds the way the worker loop does (`worker._finishes_on_host`): for OpenDDE,
OpenDDE v2 and Protenix the finish of fold N (rank, structure files, confidence write-out, host only) runs on one finisher
thread while the chip folds N+1. The line says `finish: overlap|inline`; `--inline-finish` gives the serial order.

Sampled during each round, never at a boundary: AICLK per chip at 1 Hz (`perf/clocksample.py`; a chip under its
arch floor discards the round as `clock_artifact`), foreign CPU and foreign device holders (`perf/fairbox.py`).
With `--part p150a` a foreign holder or more than `--max-foreign-cores` discards the round; on a Wormhole Galaxy
(`--part wh`) the rest of the box is serving by design, so its load is recorded and nothing is discarded for it.
`--part p300c` is one Blackhole chip of a p300c box whose other chips keep working, recorded the same way as wh.

Each line carries the sha of the tree `tt_bio` is imported from (PYTHONPATH), whether it is dirty, the run config's
recycles / steps / samples next to the protocol's 20 / 200 / 5, and a sha256 of each chip's sampled coordinates,
so any line can be rerun on its seed and checked.
"""
import argparse
import hashlib
import json
import multiprocessing as mp
import os
import re
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))  # perf/, for clocksample and fairbox

import clocksample  # noqa: E402
from fairbox import Contention, board_type  # noqa: E402

WORK = {"recycling_steps": 20, "sampling_steps": 200, "diffusion_samples": 5}  # Mol-1 PROTOCOL section 1, the default --work


def run_config(model, inp, out, extra=()):
    """The worker config `tt-bio predict <inp> --model <model>` builds, captured before it dispatches, and the
    staged job paths. Anything the CLI does first (input checks, MSA files read, weights fetched) happens here,
    outside the timed span, as for a user whose model is already loaded."""
    from tt_bio import main as M

    got = {}

    class Stop(Exception):
        pass

    def grab(*args, **kw):
        got["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise Stop

    M._dispatch_run = M._dispatch_to_controller = grab
    try:
        M.cli.main(["predict", str(inp), "--model", model, "--accelerator", "tenstorrent",
                    "--out_dir", str(out / "cli"), *extra], standalone_mode=False)
    except Stop:
        pass
    p = got["payload"]
    return dict(p["config"]), [stage_job(j, out / "jobs") for j in p["jobs"]]


def stage_job(job, d):
    """A dispatched job as the worker sees it: its input bytes written to a file (tt_bio/worker.py, run_job)."""
    if not isinstance(job, dict):
        return Path(job)
    d.mkdir(parents=True, exist_ok=True)
    from tt_bio.worker import stage_input
    return stage_input(job, d / job["name"])


def seeded(job, seed):
    """The staged input that folds ``seed``. An upstream JSON input is staged as ``<job>__seed_<s>.yaml`` and the
    worker takes the seed from that stem before ``cfg["seed"]`` (worker._target_seed), so each seed gets its own
    copy beside the shared sidecar."""
    from tt_bio.protenix_json import SEED_SEP, split_stem
    name, s = split_stem(job.stem)
    if s is None:
        return job
    path = job.with_name(f"{name}{SEED_SEP}{seed}{job.suffix}")
    if not path.exists():
        path.write_bytes(job.read_bytes())
    return path


def chip_main(chip, a, barrier, results):
    """One chip: load once, then one prediction per round, after the barrier."""
    os.environ["TT_VISIBLE_DEVICES"] = str(chip)
    os.environ["TT_BIO_LEASE_CARDS"] = str(chip)
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    from tt_bio import worker as W

    out = Path(a.out) / f"chip{chip}"
    out.mkdir(parents=True, exist_ok=True)
    try:
        cfg, jobs = run_config(a.model, Path(a.input).resolve(), out, [*harness_flags(a, out), *a.cli_extra])
        W._ensure_local_artifacts(cfg)
        state = W._WorkerState("tenstorrent")
        t0 = time.time()
        state.load_model(cfg)
        state.bind_run(f"{a.model}-fair", cfg)
        results.put({"chip": chip, "phase": "load", "wall_s": round(time.time() - t0, 2),
                     "work": {k: cfg.get(k) for k in WORK}, "jobs": [str(j) for j in jobs]})
        m, coords = state.model, {}
        fold = m.fold

        def counted_fold(*args, **kw):
            r = fold(*args, **kw)
            c = r[0] if isinstance(r, tuple) else r
            coords["c"] = c.detach().float().cpu()
            return r

        m.fold = counted_fold
    except Exception as exc:  # noqa: BLE001 -- the parent records it and stops the cell
        results.put({"chip": chip, "phase": "error", "error": f"{type(exc).__name__}: {str(exc)[:600]}"})
        barrier.abort()
        return
    rounds(state, a, chip, cfg, jobs[0], out, coords, barrier, results,
           overlap=a.stream and not a.inline_finish and W._finishes_on_host(cfg))


def rounds(state, a, chip, cfg, job, out, coords, barrier, results, overlap):
    """The chip's folds, one per round. A streamed chip folds the way the worker loop serves back-to-back jobs: with
    ``overlap`` (the model finishes on the host: rank, structure files, confidence write-out) fold N's finish runs on
    one finisher thread while the chip folds N+1, at most one in flight. A fold's t1 is still its written output."""
    from tt_bio import hostlane
    finisher, pending = ThreadPoolExecutor(1, thread_name_prefix="finish"), None
    for i in range(1 + (a.rounds if a.stream else a.max_attempts)):
        seed = a.seed + 1000 * a.chips.index(chip) + i
        try:
            if i <= 1 or not a.stream:  # streamed: the cold round, then one start for every warm fold
                barrier.wait()
        except Exception:  # noqa: BLE001 -- the parent ended the run
            return
        sdir = out / f"r{i}-s{seed}"
        sdir.mkdir(parents=True, exist_ok=True)  # the worker makes it before predict_one (run_job)
        t0 = time.time()
        coords.clear()
        try:
            finish, err = state.fold_one(seeded(job, seed), dict(cfg, seed=seed, struct_dir=str(sdir))), None
        except Exception as exc:  # noqa: BLE001 -- a failing prediction is a result
            finish, err = None, _err(exc)
        if pending is not None:
            pending.result()
        settle = partial(_settle, results, finish, err, coords.get("c"),
                         {"chip": chip, "phase": "round", "round": i, "seed": seed, "t0": t0, "struct_dir": str(sdir),
                          "finish": "overlap" if overlap and i >= 1 else "inline"})
        pending = finisher.submit(hostlane.beside(settle)) if overlap and i >= 1 else settle()
    if pending is not None:
        pending.result()


def _err(exc):
    import traceback
    frames = "".join(traceback.format_tb(exc.__traceback__)[-8:])  # the Python frames, not a C++ backtrace
    return f"{type(exc).__name__}: {str(exc)[:600]} | {frames}"


def _settle(results, finish, err, c, rec):
    """Run a fold's finish and report the fold. ``c`` is the fold's sampled coordinates, taken when it returned."""
    import torch
    metrics = {}
    if finish is not None:
        try:
            metrics, _, _ = finish()
        except Exception as exc:  # noqa: BLE001 -- a failing prediction is a result
            err = _err(exc)
    results.put({**rec, "t1": time.time(), "err": err, "tokens": metrics.get("n_tokens"),
                 "finite": bool(c is not None and torch.isfinite(c).all()),
                 "samples": int(c.shape[0]) if c is not None and c.dim() == 3 else None,
                 "coords_sha256": hashlib.sha256(c.numpy().tobytes()).hexdigest() if c is not None else None,
                 "plddt": metrics.get("plddt"), "ptm": metrics.get("ptm"), "iptm": metrics.get("iptm")})


def harness_flags(a, out):
    """The `tt-bio predict` flags the protocol itself sets, so a gated line needs no --cli-extra: the work (passed
    explicitly, then checked against the run config) and, with --frozen-msa, the input's own MSA files as the only
    source. Without --msa_cache_only the CLI enables the online server before any input is parsed and the worker's
    multi-chain paired search deepens a frozen MSA (main.py `_resolve_msa_default`); the empty --msa_dir makes a
    chain without its own a3m fail loudly instead."""
    flags = [x for k, v in (a.work or {}).items() for x in (f"--{k}", str(v))]
    if a.checkpoint:
        flags += ["--checkpoint", str(Path(a.checkpoint).resolve())]
    if a.frozen_msa:
        (out / "msa-none").mkdir(parents=True, exist_ok=True)
        flags += ["--msa_cache_only", "--msa_dir", str(out / "msa-none")]
    return flags


def git(*args):
    """git in the tree tt_bio is imported from: that is the code measured, not this harness."""
    import importlib.util
    root = Path(importlib.util.find_spec("tt_bio").origin).resolve().parent
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=root).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="a frozen state/mol1/inputs/mol1-<size>.json; run with cwd there")
    ap.add_argument("--chips", required=True, help="comma-separated chip ids of ONE box, each in its own process")
    ap.add_argument("--part", required=True, choices=("p150a", "p300c", "wh", "dev"),
                    help="p150a: the gated BH number, box held quiet; p300c: a BH chip on a loaded p300c box (only a "
                         "campaign whose verdict admits it counts it); wh: Galaxy chips, box keeps serving; dev: neither")
    ap.add_argument("--out", required=True)
    ap.add_argument("--model", default="mol1")
    ap.add_argument("--arm", default="normal", help="names the tt-bio mode measured; only a PASS-graded mode counts")
    ap.add_argument("--firmware", default=None, help="recorded on every line, e.g. 19.15.0.0")
    ap.add_argument("--host", default=os.uname().nodename)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--max-attempts", type=int, help="warm rounds to try for --rounds clean ones; default 3 x --rounds")
    ap.add_argument("--seed", type=int, default=101, help="upstream's default; chip k round i runs seed + 1000 k + i")
    ap.add_argument("--max-foreign-cores", type=float, default=1.0)
    ap.add_argument("--cli-extra", nargs=argparse.REMAINDER, default=[],
                    help="dev only: more `tt-bio predict` flags (e.g. an MSA cache); recorded, and verdict.py refuses the line")
    ap.add_argument("--quiet-timeout", type=float, default=1800)
    ap.add_argument("--work", type=lambda v: {k: int(x) for k, x in (kv.split("=") for kv in v.split(","))},
                    help="the protocol's work, checked against the run config: recycling_steps=..,sampling_steps=..,"
                         "diffusion_samples=..; default Mol-1's for --model mol1, unchecked otherwise")
    ap.add_argument("--checkpoint", help="weights other than the shipped ones; named on every line")
    ap.add_argument("--frozen-msa", action="store_true",
                    help="the input JSON's precomputed MSAs are the only source; nothing is searched (OpenDDE v2 PROTOCOL)")
    ap.add_argument("--size", type=int, help="the protocol's size label; default the number ending --input's name")
    ap.add_argument("--hang-s", type=float, default=900,
                    help="a chip that has not reported this long after another chip's last fold (lockstep), or after "
                         "twice the longest fold so far (stream, if longer), has hung: the run stops with rc 6")
    ap.add_argument("--stream", action="store_true",
                    help="free-running: each chip folds --rounds warm predictions back to back, one line per chip")
    ap.add_argument("--inline-finish", action="store_true",
                    help="--stream only: finish each fold before the next starts instead of on the finisher thread")
    a = ap.parse_args()
    a.work = a.work or (WORK if a.model == "mol1" else None)
    a.chips = [int(c) for c in a.chips.split(",")]
    grant = os.environ.get("TT_BIO_LEASE_CARDS")
    if grant and not set(a.chips) <= {int(c) for c in grant.split(",")}:
        ap.error(f"--chips {a.chips} outside this process's card grant TT_BIO_LEASE_CARDS={grant}")
    m = re.search(r"(\d+)\.json$", a.input)
    size = a.size or (int(m.group(1)) if m else None)  # the protocol's size label (256 / 512 / 1024), not the token count
    a.max_attempts = a.max_attempts or 3 * a.rounds
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "runs.jsonl", "a")
    gated = a.part == "p150a"
    os.environ["TT_VISIBLE_DEVICES"] = ",".join(map(str, sorted(a.chips)))  # tt-smi then lists exactly these chips
    sha, dirty = git("rev-parse", "HEAD"), bool(git("status", "--porcelain", "--untracked-files=no"))
    base = {"model": a.model, "protocol_work": a.work, "arm": a.arm, "part": a.part, "host": a.host, "chips": len(a.chips),
            "chip_ids": a.chips, "batch": 1, "cli_extra": a.cli_extra, "timing": "stream" if a.stream else "lockstep",
            "msa": "frozen" if a.frozen_msa else "cli", "checkpoint": a.checkpoint and Path(a.checkpoint).name, "sha": sha, "tree_dirty": dirty, "firmware": a.firmware,
            "board_type": board_type() if a.part in ("p150a", "p300c") else None, "input": a.input, "raw": str(out)}

    def emit(rec):
        rec = {**rec, **base, "t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        log.write(json.dumps(rec) + "\n")
        log.flush()
        print(json.dumps(rec), flush=True)

    if gated and Contention.device_holders():
        emit({"kind": "abort", "why": "another process holds a Tenstorrent device on this box",
              "foreign_device_holders": sorted(Contention.device_holders())})
        sys.exit(2)

    ctx = mp.get_context("spawn")
    barrier, results = ctx.Barrier(len(a.chips) + 1), ctx.Queue()
    procs = [ctx.Process(target=chip_main, args=(c, a, barrier, results), daemon=True) for c in a.chips]
    for p in procs:
        p.start()
    work = None
    for _ in a.chips:
        r = results.get(timeout=3600)
        if r["phase"] == "error":
            emit({"kind": "error", "phase": "load", **r})
            sys.exit(3)
        emit({"kind": "cold", **r})
        work = r["work"]
    short = {k: (work[k], v) for k, v in (a.work or {}).items() if work.get(k) is not None and work[k] != v}
    if short:  # the no-cheat rule is checked, not assumed
        emit({"kind": "error", "why": f"work_mismatch: run config {short} (configured, protocol)"})
        sys.exit(4)
    def judge(rec, rs, aiclk, con, waited, loud):
        """The round's discard reasons, or none; rs are the folds it covers, aiclk {chip: median MHz}."""
        why = [f"error on chip {r['chip']}: {r['err']}" for r in rs if r["err"]]
        why += [f"non-finite on chip {r['chip']}" for r in rs if not r["err"] and not r["finite"]]
        n = (a.work or {}).get("diffusion_samples")
        why += [f"samples {r['samples']} on chip {r['chip']}, protocol {n}" for r in rs
                if n and not r["err"] and r["samples"] != n]
        floor = clocksample.clock_floor_mhz()
        low = {c: m for c, m in aiclk.items() if m is None or m < floor}
        if low:
            why.append(f"clock_artifact: AICLK {low} < {floor} MHz")
        if gated and con.holders:
            why.append(f"contended: device held by {sorted(con.holders)}")
        if gated and (rec["foreign_cores_median"] or 0) > a.max_foreign_cores:
            why.append(f"contended: {rec['foreign_cores_median']} foreign cores > {a.max_foreign_cores}")
        if loud is not None and waited:
            rec["quiet_wait_foreign_cores"] = loud
        if why:
            rec["discard"] = "; ".join(why)
        return not why

    fold_keys = ("chip", "seed", "err", "finite", "samples", "coords_sha256", "plddt", "ptm", "iptm", "struct_dir")
    good = 0
    for i in range(1 + (0 if a.stream else a.max_attempts)):
        kind = "cold" if i == 0 else "warm"
        waited, loud = 0, None
        if gated:
            waited, loud, _ = Contention.wait_quiet(a.max_foreign_cores, timeout=a.quiet_timeout)
        with clocksample.during(period=1.0) as clk, Contention() as con:
            barrier.wait()
            start = time.time()
            rs = collect(a, results, len(a.chips), procs, emit, i)
        wall = max(r["t1"] for r in rs) - start
        cs = clk.summary()
        aiclk = {c: (cs.get(k) or {}).get("median") for k, c in enumerate(sorted(a.chips))}
        rec = {"kind": kind, "phase": "compile" if i == 0 else "measure", "round": i,
               "size": size or rs[0]["tokens"], "tokens": rs[0]["tokens"], "predictions": len(rs), "wall_s": round(wall, 3),
               "predictions_per_s": round(len(rs) / wall, 6), "work": work, "seed": [r["seed"] for r in rs],
               "per_chip": [{k: r[k] for k in fold_keys} | {"wall_s": round(r["t1"] - start, 3)} for r in rs],
               "aiclk_mhz": statistics.median(v for v in aiclk.values() if v) if any(aiclk.values()) else None,
               "aiclk_per_chip": aiclk, "aiclk_min_mhz": min((s["min"] for s in cs.values()), default=None),
               "aiclk_samples": min((s["n"] for s in cs.values()), default=0),
               "host_load_per_core_median": round(statistics.median(clk.load), 3) if clk.load else None,
               **con.summary(), "quiet_wait_s": waited}
        if judge(rec, rs, aiclk, con, waited, loud) and kind == "warm":
            good += 1
        emit(rec)
        if any(r["err"] for r in rs) and i == 0:
            break
        if good >= a.rounds:
            break
    need = a.rounds
    if a.stream and not any(r["err"] for r in rs):
        need, good = len(a.chips), stream(a, barrier, results, emit, judge, size, work, fold_keys, procs)
    barrier.abort()
    for p in procs:
        p.join(timeout=60)
    emit({"kind": "summary", "clean": good, "rounds_tried": i})
    if good < need:
        sys.exit(5)  # too few clean rounds (streamed: chips): a gate's control must not read this as a pass


def collect(a, results, n, procs, emit, label):
    """n fold results. The first may take the full 7200 s; after it, silence longer than --hang-s (stream: or twice the
    longest fold so far) means a chip hung. g401 (WH 1024, 11-21) lost 4 of 8 chips mid-round and waited 2 h on a
    7200 s get while the other 4 had finished in 14 min; this ends such a round, names the chips and exits rc 6."""
    import queue
    rs = []
    while len(rs) < n:
        gap = 7200 if not rs else max(a.hang_s, 2 * max(r["t1"] - r["t0"] for r in rs) if a.stream else 0)
        try:
            rs.append(results.get(timeout=gap))
        except queue.Empty:
            per = n // len(a.chips)  # folds owed by each chip
            silent = sorted(c for c in a.chips if sum(r["chip"] == c for r in rs) < per)
            emit({"kind": "error", "phase": "hang", "round": label, "why": f"no result for {gap:.0f} s",
                  "chips_silent": silent, "results": len(rs), "expected": n})
            for p in procs:
                p.kill()
            sys.exit(6)
    return rs


def stream(a, barrier, results, emit, judge, size, work, fold_keys, procs):
    """The warm folds free-running (--stream): one start, then every chip folds --rounds predictions back to back.
    One line per chip; returns how many chips came out clean."""
    order = sorted(a.chips)
    waited, loud = 0, None
    if a.part == "p150a":
        waited, loud, _ = Contention.wait_quiet(a.max_foreign_cores, timeout=a.quiet_timeout)
    with clocksample.during(period=1.0) as clk, Contention() as con:
        barrier.wait()
        start = time.time()
        rs = collect(a, results, a.rounds * len(a.chips), procs, emit, "stream")
    folds = {c: sorted((r for r in rs if r["chip"] == c), key=lambda r: r["t1"]) for c in a.chips}
    end = {c: f[-1]["t1"] for c, f in folds.items()}
    cs = clk.summary(windows={order.index(c): (start, end[c]) for c in a.chips})
    shared = {"host_load_per_core_median": round(statistics.median(clk.load), 3) if clk.load else None,
              **con.summary(), "quiet_wait_s": waited, "stream_wall_s": round(max(end.values()) - start, 3)}
    good = 0
    for k, c in enumerate(a.chips):
        s, wall = cs.get(order.index(c)) or {}, end[c] - start
        rate = a.rounds / wall
        rec = {"kind": "warm", "phase": "measure", "round": k, "size": size or folds[c][0]["tokens"],
               "tokens": folds[c][0]["tokens"], "folds": a.rounds, "chip": c, "chip_wall_s": round(wall, 3),
               "predictions": len(a.chips), "wall_s": round(1 / rate, 3),
               "predictions_per_s": round(len(a.chips) * rate, 6), "chip_predictions_per_s": round(rate, 6),
               "work": work, "seed": [r["seed"] for r in folds[c]], "finish": folds[c][-1]["finish"],
               "per_chip": [{x: r[x] for x in fold_keys} | {"wall_s": round(r["t1"] - r["t0"], 3),
                                                            "end_s": round(r["t1"] - start, 3)} for r in folds[c]],
               "aiclk_mhz": s.get("median"), "aiclk_per_chip": {c: s.get("median")},
               "aiclk_min_mhz": s.get("min"), "aiclk_samples": s.get("n", 0), **shared}
        good += judge(rec, folds[c], {c: s.get("median")}, con, waited, loud)
        emit(rec)
    return good


if __name__ == "__main__":
    main()
