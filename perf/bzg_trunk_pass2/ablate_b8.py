#!/usr/bin/env python3
"""Locked B=8 cfcb_512 fold-level ABBA for bzg-trunk-pass2 on Galaxy .33.

Arm A is the untouched Blackhole normal path. Arm B DELETES one or more trunk op handoffs
(`--ablate back,bias`) and so computes WRONG VALUES: this prices the ceiling of fusing a handoff
away before any kernel is built, it is never a correctness run. Both arms fold 8 circular shifts
of cfcb_512 in one warm process via `predict_many`.
Warmup (1 cold + 1 warm per arm) runs OUTSIDE /tmp/bzg-timing.lock; the lock
is acquired only for the quiet timed ABBA pairs (loadavg < 10) with live AICLK
sampling during the folds.
"""
from __future__ import annotations

import argparse
import fcntl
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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--ablate", default="back,bias",
                    help="handoffs arm B deletes: back (reblock_permute_back), bias (triatt_ln_b8 bias typecast)")
    ap.add_argument("--quiet-wait", type=int, default=900)
    ap.add_argument("--lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2, esmfold2 as _E, reblock_permute as RP
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-trunk-pass2-ab-"))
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
    state.bind_run("bzg-trunk-pass2-ab", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    abl = {s.strip() for s in a.ablate.split(",") if s.strip()}
    known = {"back", "bias", "trans_s", "s_track"}
    assert abl <= known, f"unknown ablation {abl - known}"
    model._levers = set(boltz2.BH_LEVERS_NORMAL)

    def apply_arm(b: int):
        """Arm 0 is the untouched path; arm 1 deletes the chosen handoffs (wrong values, timing only)."""
        RP.SKIP_BACK = bool(b) and "back" in abl
        T.SKIP_BIAS_B8 = bool(b) and "bias" in abl
        T.SKIP_S_TRACK = ("all" if "s_track" in abl else "trans" if "trans_s" in abl else "") if b else ""

    def run(b: int):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return [t.float().clone() for p in preds for t in (p["coords"], p["plddt"])]

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        levers=sorted(model._levers),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        walls={"A": [], "B": []},
    )
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    # Warmup outside timing lock: 1 cold + 1 warm per arm
    ref = {}
    for b in (0, 1):
        apply_arm(b)
        run(b)
        ref[b] = run(b)
        out[f"skipped_back_{'AB'[b]}"] = RP.STATS_SKIP[0]
    out["ablate"] = sorted(abl)
    # Arm B is EXPECTED to differ: it deletes real work. Equal coords would mean the ablation never fired.
    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref[0], ref[1]))
    out["all_finite_A"] = all(bool(torch.isfinite(x).all()) for x in ref[0])
    flush()
    if a.pairs == 0:
        print(json.dumps({k: out[k] for k in ("ablate", "coords_equal", "all_finite_A",
                                              "skipped_back_A", "skipped_back_B")}), flush=True)
        return 0

    # Acquire timing lock only once host is quiet (loadavg < 10) so we never hold the lock idle
    lock_fd = open(a.lock, "w")
    t_lock0 = time.time()
    t_wait = time.time()
    acquired = False
    try:
        while True:
            while os.getloadavg()[0] >= 10 and time.time() - t_wait < a.quiet_wait:
                time.sleep(10)
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            acquired = True
            if os.getloadavg()[0] < 10 or time.time() - t_wait >= a.quiet_wait:
                break
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
            acquired = False
            time.sleep(10)
        out["lock_wait_s"] = round(time.time() - t_lock0, 1)
        out["quiet_wait_s"] = round(time.time() - t_wait, 1)
        out["lock_taken_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out["loadavg_start"] = round(os.getloadavg()[0], 2)
        order = [b for i in range(a.pairs) for b in ((0, 1) if i % 2 == 0 else (1, 0))]
        la = [round(os.getloadavg()[0], 2)]
        with during(period=0.5) as clk:
            for b in order:
                apply_arm(b)
                ttnn.synchronize_device(dev)
                t0 = time.perf_counter()
                run(b)
                ttnn.synchronize_device(dev)
                w = time.perf_counter() - t0
                out["walls"]["AB"[b]].append(round(w / a.batch, 4))
                la.append(round(os.getloadavg()[0], 2))
                flush()
        out["lock_released_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    finally:
        if acquired:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()

    apply_arm(0)
    A, B = out["walls"]["A"], out["walls"]["B"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(A, B)]
    out["median_A"], out["median_B"] = round(statistics.median(A), 4), round(statistics.median(B), 4)
    out["median_delta"] = round(statistics.median(out["delta_s_per_fold"]), 4)
    out["x32_folds_per_h_A"] = round(32 * 3600 / out["median_A"], 1)
    out["x32_folds_per_h_B"] = round(32 * 3600 / out["median_B"], 1)
    out["clock"], out["clock_line"], out["loadavg"] = clk.summary(), clk.line(), la
    flush()
    print(json.dumps({k: out[k] for k in ("ablate", "coords_equal", "median_A", "median_B",
                                          "median_delta", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
