#!/usr/bin/env python3
"""Locked B=8 cfcb_512 ABBA for bit-exact trunk sequence optimizations on Galaxy .33.

Modes:
  triatt_end_l1 : pass L1 output placement (`--l1-outs`, default "qgb") to BOTH starting and ending
                  triatt_ln -> triatt_sdpa_tail (main currently omits l1_outs on ending TriAtt).
  gmv_cache     : price eliminating the 5,374 per-fold ttnn.get_memory_view(L1) pipeline-drain calls
                  by caching per (caller_site, device, buf_type) in warm steady state.
  both          : triatt_end_l1 + gmv_cache together.
"""
from __future__ import annotations

import argparse
import fcntl
import inspect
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
    ap.add_argument("--mode", choices=("triatt_end_l1", "gmv_cache", "both", "ws_single"), required=True)
    ap.add_argument("--l1-outs", default="qgb")
    ap.add_argument("--quiet-wait", type=int, default=900)
    ap.add_argument("--lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2, esmfold2 as _E, triatt_ln as TL, triatt_sdpa_tail as TST
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    dev = T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="bzg-trunk-levers-"))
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
    state.bind_run("bzg-trunk-levers", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    model._levers = set(boltz2.BH_LEVERS_NORMAL)
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    orig_gmv = ttnn.get_memory_view
    gmv_cache: dict = {}
    gmv_hits = [0, 0]  # [misses, hits]

    def cached_gmv(d, bt):
        f = inspect.currentframe().f_back
        # Walk one more frame if called through _lcf / _free_l1 helper
        f2 = f.f_back if f and f.f_code.co_name in ("_lcf", "_free_l1", "_cb_room") else f
        k = (f2.f_code.co_filename, f2.f_lineno, d.id(), str(bt))
        v = gmv_cache.get(k)
        if v is None:
            gmv_hits[0] += 1
            v = gmv_cache[k] = orig_gmv(d, bt)
        else:
            gmv_hits[1] += 1
        return v

    from tt_bio import pair_swiglu_ws as PWS
    ws_calls = {"hsplit3d": 0, "ws3d": 0}
    _hs, _ws = PWS.pair_swiglu_hsplit, T.ws_swiglu

    def hs_count(x, *k, **kw):
        ws_calls["hsplit3d"] += len(x.shape) == 3
        return _hs(x, *k, **kw)

    def ws_count(x, *k, **kw):
        ws_calls["ws3d"] += len(x.shape) == 3
        return _ws(x, *k, **kw)
    PWS.pair_swiglu_hsplit, T.ws_swiglu = hs_count, ws_count

    use_tal1 = a.mode in ("triatt_end_l1", "both")
    use_gmv = a.mode in ("gmv_cache", "both")

    def apply_arm(b: int):
        TL.L1_OUTS = a.l1_outs if (b and use_tal1) else None
        ttnn.get_memory_view = cached_gmv if (b and use_gmv) else orig_gmv
        model._levers = set(boltz2.BH_LEVERS_NORMAL) | ({"ws_single", "ws_hsplit"} if (b and a.mode == "ws_single") else set())

    def run(b: int):
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        return [t.float().clone() for p in preds for t in (p["coords"], p["plddt"])]

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        mode=a.mode,
        l1_outs=a.l1_outs if use_tal1 else None,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        walls={"A": [], "B": []},
    )
    flush = lambda: Path(a.out).write_text(json.dumps(out, indent=1) + "\n")  # noqa: E731

    ref = {}
    for b in (0, 1):
        apply_arm(b)
        tl0, tst0 = list(TL.STATS), list(TST.STATS)
        run(b)
        ref[b] = run(b)
        out[f"tl_stats_{'AB'[b]}"] = [x - y for x, y in zip(TL.STATS, tl0)]
        out[f"tst_stats_{'AB'[b]}"] = [x - y for x, y in zip(TST.STATS, tst0)]
    out["gmv_misses_hits"] = list(gmv_hits)
    out["ws_calls_3d"] = dict(ws_calls)
    out["coords_equal"] = all(torch.equal(x, y) for x, y in zip(ref[0], ref[1]))
    out["max_abs_diff"] = round(max(float((x - y).abs().max().item()) for x, y in zip(ref[0], ref[1])), 6)
    out["all_finite_A"] = all(bool(torch.isfinite(x).all()) for x in ref[0])
    out["all_finite_B"] = all(bool(torch.isfinite(x).all()) for x in ref[1])
    flush()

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
        apply_arm(0)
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
    flush()
    print(json.dumps({k: out[k] for k in ("mode", "l1_outs", "coords_equal", "max_abs_diff",
                                          "median_A", "median_B", "median_delta", "clock_line")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
