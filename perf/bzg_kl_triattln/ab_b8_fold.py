#!/usr/bin/env python3
"""B=8 cfcb_512 fold-level ABBA for triatt_ln optimizations (off=main defaults vs on=branch defaults).

Holds /tmp/bzg-timing.lock ONLY around the quiet timed ABBA section (waits for loadavg < max_load without holding
the lock), samples AICLK during every fold, verifies bit-identical coords + z across all B folds, and checks
triatt_ln.STATS.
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
LOCK_PATH = "/tmp/bzg-timing.lock"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--quiet-wait", type=int, default=1200)
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument(
        "--off-json",
        default='{"SPLIT": 16, "W_MCAST": false, "CMP_BATCH": 1, "R_PACE": 0, "BG_CPU": false}',
        help="JSON overrides for triatt_ln attrs in OFF arm (default: main PR #55 behavior)",
    )
    ap.add_argument("--on-json", default="{}", help="JSON overrides for triatt_ln attrs in ON arm (default: branch defaults)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    off_cfg = json.loads(a.off_json)
    on_cfg = json.loads(a.on_json)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_ln as TL
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-kl-triattln-ab-"))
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
    state.bind_run("bzg-kl-triattln-ab", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    all_keys = sorted(set(off_cfg) | set(on_cfg))
    saved_defaults = {k: getattr(TL, k) for k in all_keys}

    def set_arm(on: bool):
        for k, v in saved_defaults.items():
            setattr(TL, k, v)
        for k, v in (on_cfg if on else off_cfg).items():
            setattr(TL, k, v)
        TL._CACHE.clear()

    def run():
        torch.manual_seed(0)
        s0 = list(TL.STATS)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        served = TL.STATS[0] - s0[0]
        declined = TL.STATS[1] - s0[1]
        return [t.float().clone() for p in preds for t in (p["coords"], p["z"])], served, declined

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        off_cfg=off_cfg,
        on_cfg=on_cfg,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        walls={"off": [], "on": []},
        served={"off": [], "on": []},
        declined={"off": [], "on": []},
    )
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    ref = {}
    for on in (False, True):
        key = "on" if on else "off"
        set_arm(on)
        _, s_c, d_c = run()
        ref[key], s_w, d_w = run()
        out[f"warm_{key}"] = dict(served=s_w, declined=d_w, cold_served=s_c, cold_declined=d_c)
        print(json.dumps(dict(event="warm", arm=key, served=s_w, declined=d_w)), flush=True)
        flush()

    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref["off"], ref["on"]))
    out["coords_maxdiff"] = max(float((x - y).abs().max()) for x, y in zip(ref["off"], ref["on"]))
    print(json.dumps(dict(event="parity", coords_equal=out["coords_equal"],
                          coords_maxdiff=out["coords_maxdiff"])), flush=True)
    assert out["coords_equal"], f"PARITY MISMATCH: maxdiff={out['coords_maxdiff']}"
    assert out["warm_on"]["served"] > 0 and out["warm_on"]["declined"] == 0, out["warm_on"]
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
                _, sv, dc = run()
                w = time.perf_counter() - t0
                s_fold = round(w / a.batch, 4)
                out["walls"][key].append(s_fold)
                out["served"][key].append(sv)
                out["declined"][key].append(dc)
                la.append(round(os.getloadavg()[0], 2))
                print(json.dumps(dict(event="leg", arm=key, s_fold=s_fold, served=sv,
                                      declined=dc, load=la[-1])), flush=True)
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
