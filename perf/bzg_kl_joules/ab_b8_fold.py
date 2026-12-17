#!/usr/bin/env python3
"""B=8 cfcb_512 ABBA for trimul_gin_hifi2 on T1: main's BH_LEVERS_NORMAL (off) vs the same set + the lever (on),
one process, one chip. Cold + warm per arm outside the lock, then --pairs ABBA pairs behind /tmp/bzg-timing.lock
with the 20 Hz sysfs sampler running: per leg s/fold, AICLK, board W and J/fold, T1 served/declined, digests.

The lever runs T1's LayerNorm + input projection at HiFi2 over the trunk's HiFi3. On the fold's own call it reads
0.718-0.733 ms against 0.798-0.819 (-7.0 % at equal clock) and 90.8-94.8 mJ against 99.5-111.5 (-12 %), on two
chips interleaved with base (state/bzg/KLJOULES.md). Under the 130 W cap both halves should show up as fold time."""
from __future__ import annotations

import argparse
import fcntl
import json
import os
import socket
import statistics
import subprocess
import time
from pathlib import Path

from common import ROOT, LEVER, Sampler, digest, fidelity_counter, load, node_of, sequence, set_arm, summ

LOCK_PATH = "/tmp/bzg-timing.lock"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--quiet-wait", type=int, default=1200)
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--lever", default=LEVER, help="the lever the `on` arm adds to main's served set")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    state, model, batches = load("ab", [sequence(shift=i * 37) for i in range(a.batch)])
    import torch
    from tt_bio import trimul_tail as _tt
    base = frozenset(model._levers)
    assert a.lever not in base, "main's served set already carries the lever"
    fid = fidelity_counter()
    # T1 takes its compute config as a plain tuple (`_mm_generic.ckc_args`), not a ComputeKernelConfig, so
    # `fidelity_counter` cannot see it: with the lever on it still reads HiFi3 4352 / HiFi4 128 on both arms
    # while the fold's digest moves. Count T1's own calls by the fidelity they were launched with.
    t1fid: dict = {}
    _t1 = _tt._t1_launches

    def t1_counted(*args, **kw):
        t1fid[str(args[6][0]).split(".")[-1]] = t1fid.get(str(args[6][0]).split(".")[-1], 0) + 1
        yield from _t1(*args, **kw)

    _tt._t1_launches = t1_counted
    S = Sampler(node_of(chip)).start()

    def run():
        torch.manual_seed(0)
        f0, b0, t0f = dict(fid), list(_tt.T1_STATS), dict(t1fid)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        served = {k: fid.get(k, 0) - f0.get(k, 0) for k in fid}
        served["t1"] = {k: t1fid.get(k, 0) - t0f.get(k, 0) for k in t1fid}
        return [t.float().clone() for p in preds for t in (p["coords"], p["plddt"], p.get("z")) if t is not None], \
            served, \
            [_tt.T1_STATS[i] - b0[i] for i in range(2)]

    out = dict(machine=socket.gethostname(), chip=chip, node=node_of(chip), B=a.batch, lever=a.lever,
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               legs=[], walls={"off": [], "on": []}, digests={"off": [], "on": []})
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    ref = {}
    for on in (False, True):
        key = "on" if on else "off"
        set_arm(model, on, base, a.lever)
        _, served_c, _ = run()
        ref[key], served_w, bres_w = run()
        out[f"warm_{key}"] = dict(digest=digest(ref[key]), fidelity=served_w, cold_fidelity=served_c,
                                  t1_served_declined=bres_w)
        print(json.dumps(dict(event="warm", arm=key, **out[f"warm_{key}"])), flush=True)
        flush()
    assert out["warm_on"]["fidelity"]["t1"].get("HiFi2", 0) > 0, out["warm_on"]
    assert out["warm_off"]["fidelity"]["t1"].get("HiFi2", 0) == 0, out["warm_off"]
    assert out["warm_on"]["t1_served_declined"][0] > 0, out["warm_on"]
    out["outputs_equal"] = all(torch.equal(x, y) for x, y in zip(ref["off"], ref["on"]))
    stride = len(ref["off"]) // a.batch
    out["coords_maxdiff_A"] = max(float((x - y).abs().max())
                                  for x, y in zip(ref["off"][0::stride], ref["on"][0::stride]))
    flush()

    t_wait = time.time()
    lock_fd = open(LOCK_PATH, "w")
    while True:
        if os.getloadavg()[0] < a.max_load or time.time() - t_wait >= a.quiet_wait:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            break
        time.sleep(10)
    out["lock_taken"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["quiet_wait_s"] = round(time.time() - t_wait, 1)
    print(json.dumps(dict(event="lock_taken", at=out["lock_taken"], load=os.getloadavg()[0])), flush=True)
    try:
        order = [on for p in range(a.pairs) for on in ((False, True) if p % 2 == 0 else (True, False))]
        for on in order:
            key = "on" if on else "off"
            set_arm(model, on, base, a.lever)
            la0 = os.getloadavg()[0]
            t0 = time.perf_counter()
            ts, served, bres = run()
            t1 = time.perf_counter()
            s_fold = (t1 - t0) / a.batch
            pw = summ(S.window(t0, t1), S.pmax, t_s=t1 - t0)
            leg = dict(arm=key, s_fold=round(s_fold, 4), J_fold=round(pw.get("J", 0) / a.batch, 1),
                       digest=digest(ts), fidelity=served, t1_served_declined=bres,
                       load=[round(la0, 2), round(os.getloadavg()[0], 2)], power=pw)
            out["legs"].append(leg)
            out["walls"][key].append(leg["s_fold"])
            out["digests"][key].append(leg["digest"])
            print(json.dumps(dict(event="leg", **{k: v for k, v in leg.items() if k != "power"},
                                  aiclk_med=pw.get("aiclk_med"), W=pw.get("W_mean"))), flush=True)
            flush()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        S.stop()
        out["lock_released"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    off, on = out["walls"]["off"], out["walls"]["on"]
    joff = [l["J_fold"] for l in out["legs"] if l["arm"] == "off"]
    jon = [l["J_fold"] for l in out["legs"] if l["arm"] == "on"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(off, on)]
    out["delta_J_per_fold"] = [round(y - x, 1) for x, y in zip(joff, jon)]
    out["median_off"], out["median_on"] = round(statistics.median(off), 4), round(statistics.median(on), 4)
    out["median_delta"] = round(statistics.median(out["delta_s_per_fold"]), 4)
    out["median_delta_J"] = round(statistics.median(out["delta_J_per_fold"]), 1)
    out["deterministic"] = {k: len(set(v)) == 1 for k, v in out["digests"].items()}
    flush()
    print(json.dumps(dict(event="done", median_off=out["median_off"], median_on=out["median_on"],
                          median_delta=out["median_delta"], median_delta_J=out["median_delta_J"],
                          deltas=out["delta_s_per_fold"], deterministic=out["deterministic"])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
