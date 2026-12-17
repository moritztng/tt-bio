#!/usr/bin/env python3
"""B=8 cfcb_512 fold-level ABBA for bzg-kl-trimul (origin/main PR #55 baseline vs branch defaults).

Holds /tmp/bzg-timing.lock ONLY around the quiet timed ABBA pairs (waits for loadavg < max_load without holding
the lock), samples AICLK during every fold, and reports coords/z digests and maxdiff.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))
FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
LOCK_PATH = "/tmp/bzg-timing.lock"


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--quiet-wait", type=int, default=1200)
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--arm", choices=("default", "bit_exact"), default="default")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    from clocksample import during
    from tt_bio import boltz2, esmfold2 as _E, trimul_tail as TT
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kl-trimul-ab-"))
    seq = next(l.split(":", 1)[1].strip() for l in FIXTURE.read_text().splitlines() if l.strip().startswith("sequence:"))
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
               diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
               use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
               msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
               msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
               write_pae=False, write_pde=False, write_embeddings=False, method=None)
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("bzg-kl-trimul-ab", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    shipped_levers = set(boltz2.BH_LEVERS_NORMAL)
    off_levers = shipped_levers - {"trimul_sig6", "trimul_t2_psig", "trimul_sig_lut2"}
    on_levers = off_levers if a.arm == "bit_exact" else shipped_levers

    def set_arm(on: bool):
        if on:
            boltz2.BH_LEVERS_NORMAL = frozenset(on_levers)
            TT.SIGPOLY_OV = None
            TT.T1_ROWS = 0
            TT.T1_NB = 0
            TT.T2_LN_BATCH = None
            TT.T2_XPACE = None
            TT.T2_GPACE = None
            TT.T2_WPACE = None
            TT.T2_ZW = False
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)}
            TT.T2_PSIG = 0
            TT.T2_PSIG_FIRST = None
        else:
            boltz2.BH_LEVERS_NORMAL = frozenset(off_levers)
            TT.SIGPOLY_OV = 1
            TT.T1_ROWS = 4
            TT.T1_NB = 32
            TT.T2_LN_BATCH = False
            TT.T2_XPACE = 0
            TT.T2_GPACE = 0
            TT.T2_WPACE = 0
            TT.T2_ZW = False
            TT.T2_ZW_KEYS = {(10, 10), (4, 4)}
            TT.T2_PSIG = 0
            TT.T2_PSIG_FIRST = False
        TT._CACHE.clear()

    def run():
        torch.manual_seed(0)
        t1_0, t2_0 = TT.T1_STATS[0], TT.T2_STATS[0]
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return ([t.float().clone() for p in preds for t in (p["coords"], p["z"])],
                TT.T1_STATS[0] - t1_0, TT.T2_STATS[0] - t2_0)

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        arm=a.arm,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        walls={"off": [], "on": []},
        t1_served={"off": [], "on": []},
        t2_served={"off": [], "on": []},
        digests={"off": [], "on": []},
    )
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    ref = {}
    for on in (False, True):
        key = "on" if on else "off"
        set_arm(on)
        _, s1c, s2c = run()
        ref[key], s1w, s2w = run()
        out[f"warm_{key}"] = dict(t1=s1w, t2=s2w, cold_t1=s1c, cold_t2=s2c, digest=_digest(ref[key]))
        print(json.dumps(dict(event="warm", arm=key, t1=s1w, t2=s2w, digest=out[f"warm_{key}"]["digest"])), flush=True)
        flush()

    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref["off"], ref["on"]))
    out["coords_maxdiff"] = max(float((x - y).abs().max()) for x, y in zip(ref["off"], ref["on"]))
    print(json.dumps(dict(event="parity", coords_equal=out["coords_equal"],
                          coords_maxdiff=out["coords_maxdiff"])), flush=True)
    if a.arm == "bit_exact":
        assert out["coords_equal"], f"PARITY MISMATCH: maxdiff={out['coords_maxdiff']}"
    assert out["warm_on"]["t1"] > 0 and out["warm_on"]["t2"] > 0, out["warm_on"]
    flush()

    t_wait = time.time()
    lock_fd = open(LOCK_PATH, "w")
    while True:
        if os.getloadavg()[0] < a.max_load:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if os.getloadavg()[0] < a.max_load or time.time() - t_wait >= a.quiet_wait:
                break
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        if time.time() - t_wait >= a.quiet_wait:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            break
        time.sleep(10)

    out["lock_taken"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    out["quiet_wait_s"] = round(time.time() - t_wait, 1)
    out["loadavg_start"] = round(os.getloadavg()[0], 2)
    print(json.dumps(dict(event="lock_taken", at=out["lock_taken"], load=out["loadavg_start"])), flush=True)
    flush()

    try:
        order = [on for p in range(a.pairs) for on in ((False, True) if p % 2 == 0 else (True, False))]
        la = [round(os.getloadavg()[0], 2)]
        with during(period=0.5) as clk:
            for on in order:
                key = "on" if on else "off"
                set_arm(on)
                t0 = time.perf_counter()
                ts, s1, s2 = run()
                w = time.perf_counter() - t0
                s_fold = round(w / a.batch, 4)
                dg = _digest(ts)
                out["walls"][key].append(s_fold)
                out["t1_served"][key].append(s1)
                out["t2_served"][key].append(s2)
                out["digests"][key].append(dg)
                la.append(round(os.getloadavg()[0], 2))
                print(json.dumps(dict(event="leg", arm=key, s_fold=s_fold, t1=s1, t2=s2,
                                      digest=dg, load=la[-1])), flush=True)
                flush()
        out["clock"] = clk.summary()
        out["clock_line"] = clk.line()
        out["loadavg"] = la
    finally:
        set_arm(True)
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        out["lock_released"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    off, on = out["walls"]["off"], out["walls"]["on"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(off, on)]
    out["median_off"] = round(statistics.median(off), 4)
    out["median_on"] = round(statistics.median(on), 4)
    out["median_delta"] = round(statistics.median(out["delta_s_per_fold"]), 4)
    flush()
    print(json.dumps(dict(
        event="done",
        arm=a.arm,
        coords_equal=out["coords_equal"],
        median_off=out["median_off"],
        median_on=out["median_on"],
        median_delta=out["median_delta"],
        deltas=out["delta_s_per_fold"],
        clock_line=out["clock_line"],
        max_load=max(out["loadavg"]),
    )), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
