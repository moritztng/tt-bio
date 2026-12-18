#!/usr/bin/env python3
"""B=8 cfcb_512 ABBA between two lever arms of the SAME tree, one process, one chip.

Arm A and arm B are specs applied to the set the model was built with (`--a ''` is main as shipped,
`--a '-triatt_lofi'` drops it, `--a '-triatt_lofi+triatt_lofi_lx'` swaps in the scoped form). Cold + warm per
arm outside the lock, then --pairs ABBA pairs behind /tmp/bzg-timing.lock with the 20 Hz sysfs sampler
running: per leg s/fold, AICLK sampled DURING the folds, board W and J/fold, triangle-attention LoFi/HiFi2
call counts, sdpa_tail served/declined, and one coordinate digest per leg.

Order is A B B A per pair, so each arm sees the same thermal position in the pair.
"""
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

from common import (ROOT, Sampler, digest, fidelity_counter, load, node_of, sequence, set_arm,
                    summ, trimul_counter)

LOCK_PATH = "/tmp/bzg-timing.lock"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=6)
    ap.add_argument("--quiet-wait", type=int, default=300)
    ap.add_argument("--max-load", type=float, default=48.0)
    ap.add_argument("--a", default="", help="arm A lever spec against the built set (default: main as shipped)")
    ap.add_argument("--b", required=True, help="arm B lever spec, e.g. -triatt_lofi")
    ap.add_argument("--warm-switch", action="store_true",
                    help="run one untimed fold after switching arms so every timed leg has a warm program cache")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    chip = int(os.environ["TT_VISIBLE_DEVICES"])
    state, model, batches = load("ab", [sequence(shift=i * 37) for i in range(a.batch)])
    import torch
    import tt_bio.triatt_sdpa_tail as TT
    base = frozenset(model._levers)
    fid = fidelity_counter()
    tfid = trimul_counter()
    specs = {"a": a.a, "b": a.b}

    def run():
        torch.manual_seed(0)
        f0, t0f, s0 = dict(fid), dict(tfid), list(TT.STATS)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        served = {k: fid.get(k, 0) - f0.get(k, 0) for k in fid}
        served.update({"trimul_" + k: tfid.get(k, 0) - t0f.get(k, 0) for k in tfid})
        return [t.float().clone() for p in preds for t in (p["coords"], p["plddt"], p.get("z")) if t is not None], \
            served, [TT.STATS[i] - s0[i] for i in range(2)]

    out = dict(machine=socket.gethostname(), chip=chip, node=node_of(chip), B=a.batch, arms=specs,
               warm_switch=bool(a.warm_switch),
               git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                                  capture_output=True, text=True).stdout.strip(),
               started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
               legs=[], walls={"a": [], "b": []}, digests={"a": [], "b": []})
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    ref = {}
    for key in ("a", "b"):
        out[f"levers_{key}"] = sorted(set_arm(model, specs[key], base))
        _, served_c, _ = run()
        ref[key], served_w, stats_w = run()
        out[f"warm_{key}"] = dict(digest=digest(ref[key]), triatt=served_w, cold_triatt=served_c,
                                  tail_served_declined=stats_w)
        print(json.dumps(dict(event="warm", arm=key, **out[f"warm_{key}"])), flush=True)
        flush()
    assert out["warm_a"]["tail_served_declined"][0] > 0, out["warm_a"]
    out["outputs_equal"] = all(torch.equal(x, y) for x, y in zip(ref["a"], ref["b"]))
    stride = len(ref["a"]) // a.batch
    out["coords_maxdiff_A"] = max(float((x - y).abs().max())
                                  for x, y in zip(ref["a"][0::stride], ref["b"][0::stride]))
    flush()

    S = Sampler(node_of(chip)).start()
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
        order = [k for p in range(a.pairs) for k in (("a", "b") if p % 2 == 0 else ("b", "a"))]
        prev_key = "b"  # warm loop above ends on arm b
        for key in order:
            set_arm(model, specs[key], base)
            if a.warm_switch and key != prev_key:
                # program_signature() includes self._levers, so switching arms clears the device program
                # cache; refill it untimed so every timed leg measures steady-state serving speed.
                run()
            prev_key = key
            la0 = os.getloadavg()[0]
            t0 = time.perf_counter()
            ts, served, stats = run()
            t1 = time.perf_counter()
            pw = summ(S.window(t0, t1), S.pmax, t_s=t1 - t0)
            leg = dict(arm=key, s_fold=round((t1 - t0) / a.batch, 4), J_fold=round(pw.get("J", 0) / a.batch, 1),
                       digest=digest(ts), triatt=served, tail_served_declined=stats,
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

    wa, wb = out["walls"]["a"], out["walls"]["b"]
    if not wa or not wb:   # --pairs 0: a verify-only run, where the warm digests are the whole result
        print(json.dumps(dict(event="done", pairs=0, warm_a=out["warm_a"], warm_b=out["warm_b"])), flush=True)
        return 0
    ja = [l["J_fold"] for l in out["legs"] if l["arm"] == "a"]
    jb = [l["J_fold"] for l in out["legs"] if l["arm"] == "b"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(wa, wb)]
    out["delta_J_per_fold"] = [round(y - x, 1) for x, y in zip(ja, jb)]
    out["median_a"], out["median_b"] = round(statistics.median(wa), 4), round(statistics.median(wb), 4)
    out["median_delta"] = round(statistics.median(out["delta_s_per_fold"]), 4)
    out["median_delta_J"] = round(statistics.median(out["delta_J_per_fold"]), 1)
    out["aiclk_med"] = {k: statistics.median([l["power"]["aiclk_med"] for l in out["legs"] if l["arm"] == k])
                        for k in ("a", "b")}
    out["deterministic"] = {k: len(set(v)) == 1 for k, v in out["digests"].items()}
    flush()
    print(json.dumps(dict(event="done", median_a=out["median_a"], median_b=out["median_b"],
                          median_delta=out["median_delta"], median_delta_J=out["median_delta_J"],
                          aiclk_med=out["aiclk_med"], deltas=out["delta_s_per_fold"],
                          deterministic=out["deterministic"])), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
