#!/usr/bin/env python3
"""Fast paired ABBA + parity probe for Boltz-2 cfcb_512 on Blackhole.

Supports:
  --mode single      measure one lever/knob configuration (with stats + stage split)
  --mode abba_knobs  in-process ABBA toggle of model._bh_fast_knobs (False vs True) + coords diff
  --mode abba_levers in-process ABBA toggle of --extra-levers (off vs on) + coords diff
Always records in-fold AICLK (20 Hz sysfs sampler) and 160 W power check.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


class Telemetry:
    def __init__(self, node: int, hz: float = 20.0):
        d = f"/sys/class/tenstorrent/tenstorrent!{node}"
        h = glob.glob(f"{d}/device/hwmon/hwmon*")[0]
        self.paths = [f"{d}/tt_aiclk", f"{h}/power1_input", f"{h}/power1_max", f"{h}/temp1_input"]
        self.pmax = int(Path(self.paths[2]).read_text()) / 1e6
        self.period = 1.0 / hz
        self.rows: list[tuple[float, int, float, float]] = []
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def _run(self):
        nxt = time.perf_counter()
        while not self._stop.is_set():
            try:
                clk = int(Path(self.paths[0]).read_text())
                pw = int(Path(self.paths[1]).read_text()) / 1e6
                tc = int(Path(self.paths[3]).read_text()) / 1e3
                self.rows.append((time.perf_counter(), clk, pw, tc))
            except (OSError, ValueError):
                pass
            nxt += self.period
            dt = nxt - time.perf_counter()
            if dt > 0:
                self._stop.wait(dt)
            else:
                nxt = time.perf_counter()

    def start(self):
        self._th.start()
        return self

    def stop(self):
        self._stop.set()
        self._th.join()

    def summ(self, t0: float, t1: float) -> dict:
        w = [r for r in self.rows if t0 <= r[0] < t1]
        if not w:
            return {"n": 0}
        clks = [r[1] for r in w]
        pws = [r[2] for r in w]
        return dict(
            n=len(w),
            aiclk_med=round(statistics.median(clks), 1),
            aiclk_min=min(clks),
            W_mean=round(statistics.fmean(pws), 1),
            W_max=round(max(pws), 1),
            pmax_W=round(self.pmax, 1),
            temp_max_C=round(max(r[3] for r in w), 1),
        )


def coords_diff(res_a, res_b):
    import numpy as np
    import torch
    if not (isinstance(res_a, list) and isinstance(res_b, list) and len(res_a) == len(res_b)):
        return {"error": "mismatched outputs"}
    max_abs = []
    rmsd = []
    for oa, ob in zip(res_a, res_b):
        ca = oa.get("coords") if isinstance(oa, dict) else getattr(oa, "coords", None)
        cb = ob.get("coords") if isinstance(ob, dict) else getattr(ob, "coords", None)
        if ca is None or cb is None:
            continue
        a = ca.detach().float().cpu().numpy() if isinstance(ca, torch.Tensor) else np.asarray(ca, dtype=np.float32)
        b = cb.detach().float().cpu().numpy() if isinstance(cb, torch.Tensor) else np.asarray(cb, dtype=np.float32)
        if a.shape != b.shape:
            continue
        d = a - b
        max_abs.append(float(np.max(np.abs(d))))
        rmsd.append(float(np.sqrt(np.mean(np.sum(d * d, axis=-1)))))
    if not max_abs:
        return {"n": 0}
    return dict(n=len(max_abs), max_abs_A=round(max(max_abs), 4), rmsd_med_A=round(statistics.median(rmsd), 4),
                rmsd_max_A=round(max(rmsd), 4))


def collect_stats(T):
    import tt_bio.dit_mcast as dm
    import tt_bio.trimul_tail as tt1
    out = {k: list(getattr(T, k)) if isinstance(getattr(T, k), (list, tuple)) else getattr(T, k)
           for k in ("DIT_GRES_STATS", "DIT_MMGATE_STATS", "DIT_QKVF_STATS", "B2_TOKEN_DIT_SDPA_STATS",
                     "APB_SDPA_STATS", "DIT_BIAS8_STATS", "ATOM_KVW_STATS", "TRIMUL_TAIL_L1_STATS",
                     "TRIMUL_GOUT_STATS", "TRIMUL_TAIL_ROWS_STATS", "TRANSITION_H_CHUNK_STATS",
                     "TRANSITION_ADD_ROWS_STATS", "PAIR_INPLACE_STATS", "PAIR_BIAS_STATS",
                     "RESIDUAL_L1_STATS", "ATOM_L1_STATS") if hasattr(T, k)}
    for k in dir(dm):
        if k.endswith("_STATS") or k.startswith("STATS_"):
            v = getattr(dm, k)
            out[f"dm.{k}"] = list(v) if isinstance(v, (list, tuple)) else v
    for k in ("T1_STATS", "T2_STATS"):
        if hasattr(tt1, k):
            v = getattr(tt1, k)
            out[f"tt1.{k}"] = list(v) if isinstance(v, (list, tuple)) else v
    return out


def reset_stats(T):
    import tt_bio.dit_mcast as dm
    import tt_bio.trimul_tail as tt1
    for mod in (T, dm, tt1):
        for k in dir(mod):
            if k.endswith("_STATS") or k.startswith("STATS_"):
                v = getattr(mod, k)
                if isinstance(v, list):
                    for i in range(len(v)):
                        if isinstance(v[i], int):
                            v[i] = 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("single", "abba_knobs", "abba_levers"), default="single")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--extra-levers", default="", help="comma-separated levers to add to arm B")
    ap.add_argument("--drop-levers", default="", help="comma-separated levers to drop from arm B")
    ap.add_argument("--knobs", choices=("on", "off"), default="on", help="model._bh_fast_knobs for single/abba_levers")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    extra = frozenset(x.strip() for x in a.extra_levers.split(",") if x.strip())
    drop = frozenset(x.strip() for x in a.drop_levers.split(",") if x.strip())

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.runtime import umd_index_to_dev_node
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg
    def _sequence(path):
        import re
        m = re.search(r"sequence:\s*(\S+)", Path(path).read_text())
        return m.group(1)

    chip = int(os.environ.get("TT_VISIBLE_DEVICES", "0").split(",")[0])
    node = umd_index_to_dev_node()[chip]
    tel = Telemetry(node).start()

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    work = Path(tempfile.mkdtemp(prefix="b2-probe-"))
    seq = _sequence(FIXTURE)
    paths = []
    for i in range(a.batch):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text("version: 1\nsequences:\n  - protein:\n      id: A\n"
                     f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n")
        paths.append(p)
    cfg = dict(
        model="boltz2", fast=a.fast, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run("b2-probe", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    raw_model = getattr(model, "model", model)
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    dev = T.get_device()

    base_levers = raw_model._levers
    base_knobs = (a.knobs == "on") and getattr(raw_model, "_bh_fast_knobs", False)

    def run_arm(label, levers, knobs_on, n_warm, n_rep):
        raw_model._levers = levers
        raw_model._bh_fast_knobs = knobs_on
        def once():
            torch.manual_seed(0)
            with state._maybe_ref_bf16():
                return model.predict_many(batches)
        for _ in range(n_warm):
            once()
            ttnn.synchronize_device(dev)
        reset_stats(T)
        times = []
        tels = []
        last_out = None
        for _ in range(n_rep):
            t0 = time.perf_counter()
            last_out = once()
            ttnn.synchronize_device(dev)
            t1 = time.perf_counter()
            times.append(round(t1 - t0, 4))
            tels.append(tel.summ(t0, t1))
        med = round(statistics.median(times), 4)
        return dict(label=label, wall_s=times, med_s=med, s_per_fold=round(med / a.batch, 4),
                    telemetry=tels, stats=collect_stats(T)), last_out

    git_rev = (subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
               or ((ROOT / ".commit").read_text().strip()[:10] if (ROOT / ".commit").exists() else ""))
    out = dict(host=socket.gethostname(), chip=chip, node=node, git=git_rev,
               mode=a.mode, batch=a.batch, fast=a.fast, extra=sorted(extra), drop=sorted(drop),
               knobs_default=bool(getattr(raw_model, "_bh_fast_knobs", False)))

    try:
        if a.mode == "single":
            lev = (base_levers | extra) - drop
            res, _ = run_arm("single", lev, base_knobs, a.warmup, a.reps)
            out["results"] = [res]
        elif a.mode == "abba_knobs":
            a1, oa = run_arm("A_knobs_off_1", base_levers, False, a.warmup, a.reps)
            b1, ob = run_arm("B_knobs_on_1", base_levers, True, a.warmup, a.reps)
            b2, _ = run_arm("B_knobs_on_2", base_levers, True, 0, a.reps)
            a2, _ = run_arm("A_knobs_off_2", base_levers, False, 0, a.reps)
            a_med = statistics.median([a1["s_per_fold"], a2["s_per_fold"]])
            b_med = statistics.median([b1["s_per_fold"], b2["s_per_fold"]])
            out["results"] = [a1, b1, b2, a2]
            out["summary"] = dict(A_s_per_fold=round(a_med, 4), B_s_per_fold=round(b_med, 4),
                                  delta_s=round(b_med - a_med, 4), coords_diff=coords_diff(oa, ob))
        else:
            lev_b = (base_levers | extra) - drop
            a1, oa = run_arm("A_base_1", base_levers, base_knobs, a.warmup, a.reps)
            b1, ob = run_arm("B_cand_1", lev_b, base_knobs, a.warmup, a.reps)
            b2, _ = run_arm("B_cand_2", lev_b, base_knobs, 0, a.reps)
            a2, _ = run_arm("A_base_2", base_levers, base_knobs, 0, a.reps)
            a_med = statistics.median([a1["s_per_fold"], a2["s_per_fold"]])
            b_med = statistics.median([b1["s_per_fold"], b2["s_per_fold"]])
            out["results"] = [a1, b1, b2, a2]
            out["summary"] = dict(A_s_per_fold=round(a_med, 4), B_s_per_fold=round(b_med, 4),
                                  delta_s=round(b_med - a_med, 4), coords_diff=coords_diff(oa, ob))
    finally:
        tel.stop()

    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out.get("summary") or out["results"][0]["s_per_fold"]), flush=True)


if __name__ == "__main__":
    main()
