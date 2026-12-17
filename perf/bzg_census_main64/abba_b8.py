#!/usr/bin/env python3
"""B=8 cfcb_512 locked ABBA & cross-chip parity for bzg-census-main64 (pair_trans_pb).

Modes:
  --mode single : 1 cold + 1 warm B=8 outside /tmp/bzg-timing.lock, then waits for
                  loadavg < --max-load without holding the lock, acquires /tmp/bzg-timing.lock
                  for 1 timed B=8 batch (~32 s) with AICLK polled DURING folds.
  --mode abba   : 4 interleaved ABBA pairs (A B B A A B B A) on one chip, separate TT_METAL_CACHE
                  per arm, guard.sh before every leg. Supports --levers (same tree) OR
                  --repo-a / --repo-b (cross-tree untouched defaults).
  --mode xchip  : 1 cold + 1 warm B=8 on a second chip (no timing lock) for cross-chip determinism.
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
        h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


def _ptpb_stats():
    try:
        from tt_bio import pair_trans_pb
        return list(pair_trans_pb.STATS)
    except Exception:
        return None


def _setup_model(repo: Path, batch_n: int, arm: str):
    for p in (repo, repo / "perf", repo / "perf" / "other512", repo / "scripts" / "gpu_vs_tt"):
        sys.path.insert(0, str(p))

    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    from tt_bio.runtime import seed_everything
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")

    fixture = repo / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"
    seq = next(
        line.split(":", 1)[1].strip()
        for line in fixture.read_text().splitlines()
        if line.strip().startswith("sequence:")
    )
    work = Path(tempfile.mkdtemp(prefix=f"bzg-c64-{arm}-"))
    paths = []
    for i in range(batch_n):
        k = (i * 37) % len(seq)
        p = work / f"v{i}.yaml"
        p.write_text(
            "version: 1\nsequences:\n  - protein:\n      id: A\n"
            f"      sequence: {seq[k:] + seq[:k]}\n      msa: empty\n"
        )
        paths.append(p)

    cfg = dict(
        model="boltz2", fast=False, output_format="cif", recycling_steps=3, sampling_steps=200,
        diffusion_samples=1, seed=0, trace=True, msa_dir=str(work / "msa"), struct_dir=str(work / "out"),
        use_msa_server=False, msa_db_path=None, use_envdb=False, msa_endpoint=None, single_sequence=True,
        msa_server_url=None, msa_pairing_strategy="greedy", msa_server_username=None,
        msa_server_password=None, api_key_value=None, max_msa_seqs=8192,
        write_pae=False, write_pde=False, write_embeddings=False, method=None,
    )
    _ensure_local_artifacts(cfg)
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    state.bind_run(f"bzg-c64-{arm}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    def run_once():
        seed_everything(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(T.get_device())
        return preds

    return run_once


def _run_xchip(args) -> int:
    repo = Path(args.repo).resolve()
    run_once = _setup_model(repo, args.batch, args.arm)
    s0 = _ptpb_stats()
    cold_preds = run_once()
    s1 = _ptpb_stats()
    warm_preds = run_once()
    s2 = _ptpb_stats()
    res = dict(
        arm=args.arm,
        levers=os.environ.get("TT_BIO_LEVERS"),
        repo=str(repo),
        git=subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=args.batch,
        cold_coords_digest=_digest([p["coords"] for p in cold_preds]),
        warm_coords_digest=_digest([p["coords"] for p in warm_preds]),
        cold_plddt_digest=_digest([p["plddt"] for p in cold_preds]),
        warm_plddt_digest=_digest([p["plddt"] for p in warm_preds]),
        ptpb_warm_delta=([s2[i] - s1[i] for i in range(3)] if s1 and s2 else None),
        ptpb_total=s2,
        plddt_mean=[round(float(p["plddt"].mean().item()), 6) for p in warm_preds],
        ptm=[round(float(p["ptm"].item()), 6) for p in warm_preds],
    )
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


def _run_single(args) -> int:
    repo = Path(args.repo).resolve()
    run_once = _setup_model(repo, args.batch, args.arm)
    from clocksample import during

    # Cold + warm outside /tmp/bzg-timing.lock
    _ = run_once()
    warm_preds = run_once()
    warm_digest = _digest([p["coords"] for p in warm_preds])

    t_wait = time.time()
    lock_fd = open(LOCK_PATH, "a+")
    try:
        while True:
            if os.getloadavg()[0] < args.max_load:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                if os.getloadavg()[0] < args.max_load or time.time() - t_wait >= args.quiet_wait:
                    break
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
            if time.time() - t_wait >= args.quiet_wait:
                fcntl.flock(lock_fd, fcntl.LOCK_EX)
                break
            time.sleep(10)

        lock_taken = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        load_start = round(os.getloadavg()[0], 2)
        s_before = _ptpb_stats()
        t0 = time.perf_counter()
        with during(period=0.5) as clk:
            preds = run_once()
        dt = time.perf_counter() - t0
        s_after = _ptpb_stats()
        load_end = round(os.getloadavg()[0], 2)
        lock_released = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    finally:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_UN)
        finally:
            lock_fd.close()

    clk_raw = clk.summary()
    clk_entry = next(iter(clk_raw.values())) if clk_raw and isinstance(next(iter(clk_raw.values())), dict) else clk_raw

    res = dict(
        arm=args.arm,
        levers=os.environ.get("TT_BIO_LEVERS"),
        repo=str(repo),
        git=subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=args.batch,
        wall_s=round(dt, 4),
        s_per_fold=round(dt / args.batch, 4),
        aiclk=clk_entry,
        load_start=load_start,
        load_end=load_end,
        quiet_wait_s=round(time.time() - t_wait, 1),
        lock_taken=lock_taken,
        lock_released=lock_released,
        warm_digest=warm_digest,
        coords_digest=_digest([p["coords"] for p in preds]),
        plddt_digest=_digest([p["plddt"] for p in preds]),
        ptpb_delta=([s_after[i] - s_before[i] for i in range(3)] if s_before and s_after else None),
        plddt_mean=[round(float(p["plddt"].mean().item()), 6) for p in preds],
        ptm=[round(float(p["ptm"].item()), 6) for p in preds],
    )
    Path(args.out).write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res), flush=True)
    return 0


def _run_abba(args) -> int:
    out_path = Path(args.out).resolve()
    leg_dir = out_path.parent / f"{out_path.stem}_legs"
    leg_dir.mkdir(parents=True, exist_ok=True)
    cache_a = out_path.parent / f"metal-cache-{out_path.stem}-a-c{args.chip}"
    cache_b = out_path.parent / f"metal-cache-{out_path.stem}-b-c{args.chip}"
    cache_a.mkdir(parents=True, exist_ok=True)
    cache_b.mkdir(parents=True, exist_ok=True)

    schedule = []
    for p in range(args.pairs):
        schedule.extend([("A", p), ("B", p)] if p % 2 == 0 else [("B", p), ("A", p)])

    repo_a = Path(args.repo_a or Path(__file__).resolve().parents[2]).resolve()
    repo_b = Path(args.repo_b or repo_a).resolve()

    legs = []
    for idx, (arm, pair_idx) in enumerate(schedule):
        if args.guard:
            g = subprocess.run(["bash", args.guard], capture_output=True, text=True)
            if g.returncode != 0:
                print(f"GUARD FAILED before leg {idx}: {g.stdout} {g.stderr}", file=sys.stderr, flush=True)
                return 4
        repo = repo_a if arm == "A" else repo_b
        mcache = cache_a if arm == "A" else cache_b
        leg_json = leg_dir / f"leg{idx}_p{pair_idx}_{arm}.json"
        env = os.environ.copy()
        if arm == "A":
            env.pop("TT_BIO_LEVERS", None)
        elif args.levers:
            env["TT_BIO_LEVERS"] = args.levers
        else:
            env.pop("TT_BIO_LEVERS", None)
        env.update({
            "TT_VISIBLE_DEVICES": str(args.chip),
            "TT_BIO_LEASE_CARDS": str(args.chip),
            "TT_BIO_LEASE_HOLDER": "worker:bzg-census-main64",
            "TT_METAL_CACHE": str(mcache),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONPATH": str(repo),
        })
        cmd = [
            "flock", f"/tmp/bzg-chip-{args.chip}.lock",
            "taskset", "-c", args.cores,
            sys.executable, str(Path(__file__).resolve()),
            "--mode", "single",
            "--repo", str(repo),
            "--arm", arm,
            "--batch", str(args.batch),
            "--max-load", str(args.max_load),
            "--quiet-wait", str(args.quiet_wait),
            "--out", str(leg_json),
        ]
        print(f"=== LEG {idx} pair={pair_idx} arm={arm} repo={repo} levers={env.get('TT_BIO_LEVERS')} ===", flush=True)
        r = subprocess.run(cmd, env=env)
        if r.returncode != 0:
            print(f"LEG {idx} failed rc={r.returncode}", file=sys.stderr, flush=True)
            return r.returncode
        legs.append(json.loads(leg_json.read_text()))

    by_pair = {p: {} for p in range(args.pairs)}
    for leg, (arm, pair_idx) in zip(legs, schedule):
        by_pair[pair_idx][arm] = leg

    pair_rows, deltas, a_vals, b_vals = [], [], [], []
    for p in range(args.pairs):
        la, lb = by_pair[p]["A"], by_pair[p]["B"]
        d = round(lb["s_per_fold"] - la["s_per_fold"], 4)
        a_vals.append(la["s_per_fold"])
        b_vals.append(lb["s_per_fold"])
        deltas.append(d)
        pair_rows.append(dict(
            pair=p,
            off_s_per_fold=la["s_per_fold"],
            on_s_per_fold=lb["s_per_fold"],
            delta_s_per_fold=d,
            off_aiclk_med=la["aiclk"].get("median"),
            on_aiclk_med=lb["aiclk"].get("median"),
            off_load=[la["load_start"], la["load_end"]],
            on_load=[lb["load_start"], lb["load_end"]],
            on_ptpb_delta=lb.get("ptpb_delta"),
        ))

    summary = dict(
        finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        chip=args.chip,
        B=args.batch,
        pairs=args.pairs,
        levers=args.levers,
        git_a=legs[0]["git"] if schedule[0][0] == "A" else legs[1]["git"],
        git_b=legs[1]["git"] if schedule[1][0] == "B" else legs[0]["git"],
        off_median_s_per_fold=round(statistics.median(a_vals), 4),
        on_median_s_per_fold=round(statistics.median(b_vals), 4),
        paired_delta_median_s_per_fold=round(statistics.median(deltas), 4),
        paired_deltas=deltas,
        linear_32x_folds_per_hour=round(32 * 3600 / statistics.median(b_vals), 1),
        a_coords_digests=sorted({l["coords_digest"] for l in legs if l["arm"] == "A"}),
        b_coords_digests=sorted({l["coords_digest"] for l in legs if l["arm"] == "B"}),
        b_plddt_digests=sorted({l["plddt_digest"] for l in legs if l["arm"] == "B"}),
        pair_rows=pair_rows,
        legs=legs,
    )
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("single", "abba", "xchip"), required=True)
    ap.add_argument("--repo", help="Checkout path (--mode single / xchip)")
    ap.add_argument("--arm", default="B", help="Arm label")
    ap.add_argument("--repo-a", help="Baseline checkout (--mode abba)")
    ap.add_argument("--repo-b", help="Branch checkout (--mode abba)")
    ap.add_argument("--levers", default="", help="TT_BIO_LEVERS for arm B (--mode abba)")
    ap.add_argument("--chip", type=int, default=16)
    ap.add_argument("--cores", default="16,48")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--quiet-wait", type=int, default=1200)
    ap.add_argument("--guard", default="/home/ttuser/bzg/census/guard.sh")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if args.mode == "single":
        return _run_single(args)
    if args.mode == "xchip":
        return _run_xchip(args)
    return _run_abba(args)


if __name__ == "__main__":
    raise SystemExit(main())
