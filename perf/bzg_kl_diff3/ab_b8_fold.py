#!/usr/bin/env python3
"""Locked 4-pair B=8 cfcb_512 cross-tree ABBA for bzg-kl-diff3 (untouched origin/main vs untouched branch).

Supports running a single leg (`--leg --root <tree> --arm <off|on> --out <json>`) or driving the full
interleaved 4-pair ABBA (`A, B, B, A, A, B, B, A`) on one chip. Each leg warms (1 cold + 1 warm) OUTSIDE
/tmp/bzg-timing.lock, waits for host loadavg < max_load without holding the lock, acquires the lock ONLY
around the timed B=8 batch, samples AICLK via clocksample.during(period=0.5) DURING the fold, and releases
the lock immediately after.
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

LOCK_PATH = "/tmp/bzg-timing.lock"


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def run_leg(root: Path, arm: str, batch: int, quiet_wait: int, max_load: float, out_path: Path,
            levers_env: str | None = None) -> int:
    for p in (root, root / "perf", root / "perf" / "other512", root / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))
    if levers_env is not None:
        os.environ["TT_BIO_LEVERS"] = levers_env
    else:
        os.environ.pop("TT_BIO_LEVERS", None)

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import boltz2 as B2, esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = root / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(l.split(":", 1)[1].strip() for l in fixture.read_text().splitlines() if l.strip().startswith("sequence:"))
    work = Path(tempfile.mkdtemp(prefix=f"bzg-diff3-ab-{arm}-"))
    paths = []
    for i in range(batch):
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
    state.bind_run(f"bzg-diff3-ab-{arm}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    diff_times: list[float] = []
    orig_sample = B2.AtomDiffusion.sample

    def timed_sample(self, *a, **kw):
        ttnn.synchronize_device(T.get_device())
        t0 = time.perf_counter()
        out = orig_sample(self, *a, **kw)
        ttnn.synchronize_device(T.get_device())
        diff_times.append(time.perf_counter() - t0)
        return out

    B2.AtomDiffusion.sample = timed_sample

    def run_once():
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(T.get_device())
        return [t.detach().cpu().float().clone() for p in preds for t in (p.get("coords"), p.get("z")) if t is not None]

    # 1 cold + 1 warm outside the timing lock
    run_once()
    run_once()
    diff_times.clear()

    ew_mod = sys.modules.get("tt_bio.dit_ew_f32")
    sp_mod = sys.modules.get("tt_bio.sparse_bmm")
    if ew_mod is not None:
        ew_mod.STATS[:] = [0, 0]
    if sp_mod is not None:
        sp_mod.STATS[:] = [0, 0]

    # Wait for quiet host without holding lock
    t_wait = time.time()
    lock_fd = open(LOCK_PATH, "w")
    while True:
        if os.getloadavg()[0] < max_load:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            if os.getloadavg()[0] < max_load or time.time() - t_wait >= quiet_wait:
                break
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        if time.time() - t_wait >= quiet_wait:
            fcntl.flock(lock_fd, fcntl.LOCK_EX)
            break
        time.sleep(10)

    lock_taken = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    load_start = round(os.getloadavg()[0], 2)
    try:
        with during(period=0.5) as clk:
            t0 = time.perf_counter()
            ts = run_once()
            wall_s = time.perf_counter() - t0
        load_end = round(os.getloadavg()[0], 2)
        clock_sum = clk.summary()
        clock_line = clk.line()
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        lock_fd.close()
        lock_released = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    rec = dict(
        arm=arm,
        root=str(root),
        git=subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=batch,
        s_fold=round(wall_s / batch, 4),
        diff_s_fold=round(diff_times[-1] / batch, 4) if diff_times else None,
        digest=_digest(ts),
        dit_ew_f32=list(ew_mod.STATS) if ew_mod is not None else None,
        sparse_bmm=list(sp_mod.STATS) if sp_mod is not None else None,
        lock_taken=lock_taken,
        lock_released=lock_released,
        quiet_wait_s=round(time.time() - t_wait, 1),
        load_start=load_start,
        load_end=load_end,
        clock=clock_sum,
        clock_line=clock_line,
    )
    out_path.write_text(json.dumps(rec, indent=1) + "\n")
    print("LEG " + json.dumps(rec), flush=True)
    return 0


def run_driver(main_root: Path, branch_root: Path, pairs: int, batch: int, quiet_wait: int, max_load: float,
               out_path: Path, levers_on: str | None = None) -> int:
    order = [arm for p in range(pairs) for arm in (("off", "on") if p % 2 == 0 else ("on", "off"))]
    legs = []
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx, arm in enumerate(order):
        leg_json = out_dir / f"{out_path.stem}_leg{idx}_{arm}.json"
        tree = branch_root if arm == "on" else main_root
        cmd = [
            sys.executable, str(Path(__file__).resolve()),
            "--leg", "--root", str(tree), "--arm", arm,
            "--batch", str(batch), "--quiet-wait", str(quiet_wait),
            "--max-load", str(max_load), "--out", str(leg_json),
        ]
        if arm == "on" and levers_on is not None:
            cmd.append(f"--levers-on={levers_on}")  # "=" form: a value like "-atom_msilu" is not a flag
        env = dict(os.environ)
        env["PYTHONPATH"] = str(tree)
        r = subprocess.run(cmd, env=env, check=True)
        assert r.returncode == 0
        legs.append(json.loads(leg_json.read_text()))

    off = [x["s_fold"] for x in legs if x["arm"] == "off"]
    on = [x["s_fold"] for x in legs if x["arm"] == "on"]
    diff_off = [x["diff_s_fold"] for x in legs if x["arm"] == "off"]
    diff_on = [x["diff_s_fold"] for x in legs if x["arm"] == "on"]
    deltas = [round(y - x, 4) for x, y in zip(off, on)]
    diff_deltas = [round(y - x, 4) for x, y in zip(diff_off, diff_on)]
    summary = dict(
        B=batch,
        pairs=pairs,
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        main_git=legs[0]["git"] if legs[0]["arm"] == "off" else legs[1]["git"],
        branch_git=legs[1]["git"] if legs[0]["arm"] == "off" else legs[0]["git"],
        off_s_fold=off,
        on_s_fold=on,
        deltas_s_fold=deltas,
        median_off=round(statistics.median(off), 4),
        median_on=round(statistics.median(on), 4),
        median_delta=round(statistics.median(deltas), 4),
        diff_off=diff_off,
        diff_on=diff_on,
        diff_deltas=diff_deltas,
        median_diff_delta=round(statistics.median(diff_deltas), 4),
        digests_off=sorted({x["digest"] for x in legs if x["arm"] == "off"}),
        digests_on=sorted({x["digest"] for x in legs if x["arm"] == "on"}),
        legs=legs,
    )
    out_path.write_text(json.dumps(summary, indent=1) + "\n")
    print("SUMMARY " + json.dumps({k: v for k, v in summary.items() if k != "legs"}), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--leg", action="store_true")
    ap.add_argument("--root", type=Path)
    ap.add_argument("--arm", choices=("off", "on"), default="on")
    ap.add_argument("--main-root", type=Path)
    ap.add_argument("--branch-root", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--quiet-wait", type=int, default=1200)
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--levers-on", type=str, default=None)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    if a.leg:
        return run_leg(a.root, a.arm, a.batch, a.quiet_wait, a.max_load, a.out, a.levers_on)
    return run_driver(a.main_root, a.branch_root, a.pairs, a.batch, a.quiet_wait, a.max_load, a.out, a.levers_on)


if __name__ == "__main__":
    raise SystemExit(main())
