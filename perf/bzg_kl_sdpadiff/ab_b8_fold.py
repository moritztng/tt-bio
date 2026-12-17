#!/usr/bin/env python3
"""B=8 cfcb_512 fold-level ABBA & cross-chip parity for bzg-kl-sdpadiff (copy of perf/bzg_kl_sdpa2/ab_b8_fold.py).

Arms differ by checkout and/or by TT_BIO_LEVERS (--levers-a/--levers-b, e.g. "+dit_bias8"). Each timed leg
also records board power sampled during the folds and J/fold, and the dit_bias8 stage counters.

Modes:
  --mode single : 1 cold + 1 warm B=8 outside lock, then acquires /tmp/bzg-timing.lock only at
                  quiet loadavg < --max-load for 1 timed B=8 batch with AICLK polled DURING folds.
  --mode abba   : 4 interleaved ABBA pairs (A B B A A B B A) across two checkouts on one chip,
                  with separate TT_METAL_CACHE per arm and pod guard check before every leg.
  --mode xchip  : 1 cold + 1 warm B=8 on a second chip (no timing lock) to verify cross-chip
                  bit-exact determinism against arm B.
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
DIFF_WALL: list = []


def _digest(tensors) -> str:
    h = hashlib.sha256()
    for t in tensors:
        h.update(t.detach().cpu().float().contiguous().numpy().tobytes())
    return h.hexdigest()[:16]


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
    work = Path(tempfile.mkdtemp(prefix=f"bzg-sdpadiff-{arm}-"))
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
    state.bind_run(f"bzg-sdpadiff-{arm}", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]

    # Diffusion-stage wall: the lever only changes the rollout, and the whole-fold wall carries host noise
    # (+-0.1 s/fold a pair on a loaded pod) larger than the effect. One sync either side of the rollout,
    # the same on both arms.
    sm = model.structure_module
    inner = sm.sample

    def timed_sample(*a, **k):
        ttnn.synchronize_device(T.get_device())
        t = time.perf_counter()
        out = inner(*a, **k)
        ttnn.synchronize_device(T.get_device())
        DIFF_WALL.append(time.perf_counter() - t)
        return out

    sm.sample = timed_sample

    def run_once():
        DIFF_WALL.clear()
        seed_everything(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(T.get_device())
        return preds

    return run_once


def _bias8_stats():
    try:
        import tt_bio.tenstorrent as T
        return list(T.DIT_BIAS8_STATS)
    except Exception:
        return None


def _power(clk):
    """Mean board watts over the samples taken during the folds (first visible device)."""
    xs = next(iter(clk.power.values()), []) if clk.power else []
    return (round(sum(xs) / len(xs), 2), len(xs)) if xs else (None, 0)


def _sdpa_stats():
    try:
        from tt_bio import triatt_sdpa_tail
        return list(triatt_sdpa_tail.STATS)
    except Exception:
        return None


def _run_xchip(args) -> int:
    repo = Path(args.repo).resolve()
    run_once = _setup_model(repo, args.batch, args.arm)
    _ = run_once()
    s1 = _sdpa_stats()
    warm_preds = run_once()
    s2 = _sdpa_stats()
    res = dict(
        arm=args.arm,
        repo=str(repo),
        git=subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=args.batch,
        warm_coords_digest=_digest([p["coords"] for p in warm_preds]),
        warm_plddt_digest=_digest([p["plddt"] for p in warm_preds]),
        sdpa_tail_warm_delta=([s2[0] - s1[0], s2[1] - s1[1]] if s1 and s2 else None),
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
        s_before = _sdpa_stats()
        b8_before = _bias8_stats()
        t0 = time.perf_counter()
        with during(period=0.5) as clk:
            preds = run_once()
        dt = time.perf_counter() - t0
        s_after = _sdpa_stats()
        b8_after = _bias8_stats()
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
        repo=str(repo),
        git=subprocess.run(["git", "-C", str(repo), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=args.batch,
        wall_s=round(dt, 4),
        diff_wall_s=round(sum(DIFF_WALL), 4),
        diff_s_per_fold=round(sum(DIFF_WALL) / args.batch, 4),
        s_per_fold=round(dt / args.batch, 4),
        aiclk=clk_entry,
        levers=os.environ.get("TT_BIO_LEVERS"),
        watts_mean=_power(clk)[0],
        watts_n=_power(clk)[1],
        j_per_fold=(round(_power(clk)[0] * dt / args.batch, 1) if _power(clk)[0] else None),
        bias8_delta=([b8_after[0] - b8_before[0], b8_after[1] - b8_before[1]] if b8_before and b8_after else None),
        load_start=load_start,
        load_end=load_end,
        quiet_wait_s=round(time.time() - t_wait, 1),
        lock_taken=lock_taken,
        lock_released=lock_released,
        warm_digest=warm_digest,
        coords_digest=_digest([p["coords"] for p in preds]),
        plddt_digest=_digest([p["plddt"] for p in preds]),
        sdpa_tail_delta=([s_after[0] - s_before[0], s_after[1] - s_before[1]] if s_before and s_after else None),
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
    cache_a = out_path.parent / f"metal-cache-ab-a-c{args.chip}"
    cache_b = out_path.parent / f"metal-cache-ab-b-c{args.chip}"
    cache_a.mkdir(parents=True, exist_ok=True)
    cache_b.mkdir(parents=True, exist_ok=True)

    schedule = []
    for p in range(args.pairs):
        schedule.extend([("A", p), ("B", p)] if p % 2 == 0 else [("B", p), ("A", p)])

    legs = []
    for idx, (arm, pair_idx) in enumerate(schedule):
        if args.guard:
            g = subprocess.run(["bash", args.guard], capture_output=True, text=True)
            if g.returncode != 0:
                print(f"GUARD FAILED before leg {idx}: {g.stdout} {g.stderr}", file=sys.stderr, flush=True)
                return 4
        repo = args.repo_a if arm == "A" else args.repo_b
        mcache = cache_a if arm == "A" else cache_b
        leg_json = leg_dir / f"leg{idx}_p{pair_idx}_{arm}.json"
        env = os.environ.copy()
        env.update({
            "TT_VISIBLE_DEVICES": str(args.chip),
            "TT_BIO_LEASE_CARDS": str(args.chip),
            "TT_BIO_LEASE_HOLDER": "worker:bzg-kl-sdpadiff",
            "TT_METAL_CACHE": str(mcache),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
            "TORCH_NUM_THREADS": "2",
            "PYTHONPATH": str(repo),
        })
        spec = args.levers_a if arm == "A" else args.levers_b
        env.pop("TT_BIO_LEVERS", None)
        if spec:
            env["TT_BIO_LEVERS"] = spec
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
        print(f"=== LEG {idx} pair={pair_idx} arm={arm} repo={repo} ===", flush=True)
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
            on_sdpa_tail=lb.get("sdpa_tail_delta"),
            off_j_per_fold=la.get("j_per_fold"),
            on_j_per_fold=lb.get("j_per_fold"),
            on_bias8=lb.get("bias8_delta"),
            off_diff_s_per_fold=la.get("diff_s_per_fold"),
            on_diff_s_per_fold=lb.get("diff_s_per_fold"),
            diff_delta_s_per_fold=(round(lb["diff_s_per_fold"] - la["diff_s_per_fold"], 4)
                                   if la.get("diff_s_per_fold") is not None and lb.get("diff_s_per_fold") is not None
                                   else None),
        ))

    summary = dict(
        finished=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        chip=args.chip,
        B=args.batch,
        pairs=args.pairs,
        git_a=legs[0]["git"] if schedule[0][0] == "A" else legs[1]["git"],
        git_b=legs[1]["git"] if schedule[1][0] == "B" else legs[0]["git"],
        off_median_s_per_fold=round(statistics.median(a_vals), 4),
        on_median_s_per_fold=round(statistics.median(b_vals), 4),
        paired_delta_median_s_per_fold=round(statistics.median(deltas), 4),
        paired_deltas=deltas,
        diff_paired_deltas=[r["diff_delta_s_per_fold"] for r in pair_rows],
        diff_paired_delta_median_s_per_fold=_med([r["diff_delta_s_per_fold"] for r in pair_rows], 4),
        off_median_j_per_fold=_med([l.get("j_per_fold") for l in legs if l["arm"] == "A"]),
        on_median_j_per_fold=_med([l.get("j_per_fold") for l in legs if l["arm"] == "B"]),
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


def _med(xs, nd=1):
    xs = [x for x in xs if x is not None]
    return round(statistics.median(xs), nd) if xs else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=("single", "abba", "xchip"), required=True)
    ap.add_argument("--repo", help="Checkout path (--mode single / xchip)")
    ap.add_argument("--arm", default="B", help="Arm label")
    ap.add_argument("--repo-a", help="Baseline origin/main checkout (--mode abba)")
    ap.add_argument("--repo-b", help="Branch checkout (--mode abba)")
    ap.add_argument("--levers-a", default="", help="TT_BIO_LEVERS for arm A (empty: the served set)")
    ap.add_argument("--levers-b", default="", help="TT_BIO_LEVERS for arm B, e.g. +dit_bias8")
    ap.add_argument("--chip", type=int, default=24)
    ap.add_argument("--cores", default="24,56")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--max-load", type=float, default=12.0)
    ap.add_argument("--quiet-wait", type=int, default=900)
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
