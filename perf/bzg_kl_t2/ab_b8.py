#!/usr/bin/env python3
"""Locked B=8 cfcb_512 fold-level ABBA for bzg-kl-t2 (trimul_t2_zgate) on Galaxy .33."""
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


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--add-levers", default="trimul_t2_zgate")
    ap.add_argument("--drop-levers-a", default="trimul_t2_zgate")
    ap.add_argument("--quiet-wait", type=int, default=900)
    ap.add_argument("--lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--no-lock", action="store_true")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2, esmfold2 as _E, trimul_tail as TT1
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kl-t2-ab-"))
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
    state.bind_run("bzg-kl-t2-ab", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    base_levs = set(boltz2.BH_LEVERS_NORMAL)
    drop_a = {s.strip() for s in a.drop_levers_a.split(",") if s.strip()}
    add_b = {s.strip() for s in a.add_levers.split(",") if s.strip()}
    levs_a = base_levs - drop_a
    levs_b = base_levs | add_b

    def apply_arm(b: int):
        model._levers = levs_b if b else levs_a

    def run(b: int):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return [t.float().clone() for p in preds for t in (p["coords"], p["plddt"])]

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        zgate_cfg=dict(ext=TT1.T2_ZGATE_EXT, fold=TT1.T2_ZGATE_FOLD, fid=TT1.T2_ZGATE_FID,
                       zpace=TT1.T2_ZGATE_ZPACE, xpace=TT1.T2_ZGATE_XPACE),
        levers_a=sorted(levs_a),
        levers_b=sorted(levs_b),
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        walls={"A": [], "B": []},
        digests={"A": [], "B": []},
        leg_clocks={"A": [], "B": []},
    )
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    # Warmup outside timing lock: 1 cold + 1 warm per arm
    ref = {}
    for b in (0, 1):
        apply_arm(b)
        run(b)
        TT1.T1_STATS[:] = [0, 0]
        TT1.T2_STATS[:] = [0, 0]
        TT1.T2_ZGATE_STATS[:] = [0, 0]
        ref[b] = run(b)
        out[f"t1_stats_{'AB'[b]}"] = list(TT1.T1_STATS)
        out[f"t2_stats_{'AB'[b]}"] = list(TT1.T2_STATS)
        out[f"t2_zgate_stats_{'AB'[b]}"] = list(TT1.T2_ZGATE_STATS)
        out[f"warm_digest_{'AB'[b]}"] = _digest(ref[b])
    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref[0], ref[1]))
    out["coords_maxdiff"] = round(max(float((x - y).abs().max()) for x, y in zip(ref[0], ref[1])), 6)
    flush()
    if a.pairs == 0:
        print(json.dumps(out, indent=1), flush=True)
        return 0

    order = [b for i in range(a.pairs) for b in ((0, 1) if i % 2 == 0 else (1, 0))]
    la = []

    def _run_timed():
        la.append(round(os.getloadavg()[0], 2))
        with during(period=0.5) as clk_all:
            for b in order:
                apply_arm(b)
                ttnn.synchronize_device(dev)
                with during(period=0.5) as clk_leg:
                    t0 = time.perf_counter()
                    res = run(b)
                    ttnn.synchronize_device(dev)
                    dt = round((time.perf_counter() - t0) / a.batch, 4)
                arm = "AB"[b]
                out["walls"][arm].append(dt)
                out["digests"][arm].append(_digest(res))
                out["leg_clocks"][arm].append(clk_leg.summary())
                la.append(round(os.getloadavg()[0], 2))
                flush()
        return clk_all

    if a.no_lock:
        clk = _run_timed()
    else:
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
            clk = _run_timed()
            out["lock_released_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        finally:
            if acquired:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            lock_fd.close()

    A, B = out["walls"]["A"], out["walls"]["B"]
    out["delta_s_per_fold"] = [round(y - x, 4) for x, y in zip(A, B)]
    out["median_A"], out["median_B"] = round(statistics.median(A), 4), round(statistics.median(B), 4)
    out["median_delta"] = round(statistics.median(out["delta_s_per_fold"]), 4)
    out["x32_folds_per_h_A"] = round(32 * 3600 / out["median_A"], 1)
    out["x32_folds_per_h_B"] = round(32 * 3600 / out["median_B"], 1)
    out["clock"], out["clock_line"], out["loadavg"] = clk.summary(), clk.line(), la
    out["deterministic_A"] = len(set(out["digests"]["A"])) == 1
    out["deterministic_B"] = len(set(out["digests"]["B"])) == 1
    flush()
    print(json.dumps({k: out[k] for k in ("zgate_cfg", "t2_zgate_stats_B", "median_A", "median_B",
                                          "median_delta", "x32_folds_per_h_B", "deterministic_A",
                                          "deterministic_B", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
