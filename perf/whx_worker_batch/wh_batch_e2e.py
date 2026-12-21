#!/usr/bin/env python3
"""End-to-end served controller/worker multi-fold batching benchmark for Wormhole.

Runs a real ``ControllerServer``, ``ControllerClient``, and ``_WorkerState`` on one
leased chip, comparing:
  1. Single isolated job (verifies immediate lease_size=1 execution).
  2. Burst of ``--batch`` same-bucket jobs at B=1 (``TT_BIO_WORKER_BATCH=0``).
  3. Same burst batched via ``_execute_leased_batch`` (``TT_BIO_WORKER_BATCH=1``).
  4. Optional error-isolation burst (1 corrupt input + valid siblings).

Records wall time, burst speedup, per-job CIF SHA-256 / confidence parity vs B=1,
and peak AICLK sampled from ``run_cell.sh``'s ``aiclk.tsv``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import yaml

REPO = Path(__file__).resolve().parents[2]


def _make_input(size: int, fmt: str) -> tuple[str, bytes, str]:
    src = yaml.safe_load((REPO / "examples" / "hsa_no_msa.yaml").read_text())
    seq = src["sequences"][0]["protein"]["sequence"]
    while len(seq) < size:
        seq = seq + src["sequences"][0]["protein"]["sequence"]
    seq = seq[:size]
    if fmt == "fasta":
        return "fasta", f">A\n{seq}\n".encode(), seq
    doc = {
        "version": 1,
        "sequences": [{"protein": {"id": "A", "sequence": seq, "msa": "empty"}}],
    }
    return "yaml", yaml.safe_dump(doc, sort_keys=False).encode(), seq


def _make_jobs(n: int, ext: str, payload: bytes) -> list[dict[str, Any]]:
    b64 = base64.b64encode(payload).decode("ascii")
    return [{"id": f"t{i}", "name": f"t{i}.{ext}", "input_b64": b64} for i in range(n)]


def _extract_job_info(store, run_id: str) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    with store._connect() as conn:
        rows = conn.execute(
            "SELECT job_id, status, result_json, outputs_json, error FROM jobs WHERE run_id=?",
            (run_id,),
        ).fetchall()
    for r in rows:
        res = json.loads(r["result_json"]) if r["result_json"] else {}
        outs = json.loads(r["outputs_json"]) if r["outputs_json"] else {}
        cif_sha = None
        for k, v in outs.items():
            if k.endswith((".cif", ".mmcif")) and isinstance(v, str):
                cif_sha = hashlib.sha256(base64.b64decode(v)).hexdigest()
                break
        if cif_sha is None and res.get("cif_sha256"):
            cif_sha = res["cif_sha256"]
        # Fall back to reading any metrics dict keys
        out[r["job_id"]] = {
            "status": r["status"],
            "error": r["error"],
            "cif_sha256": cif_sha,
            "plddt": res.get("plddt") if res.get("plddt") is not None else res.get("complex_plddt"),
            "ptm": res.get("ptm"),
            "iptm": res.get("iptm"),
            "runtime_s": res.get("runtime_s") if res.get("runtime_s") is not None else res.get("elapsed_s"),
        }
    return out


def _read_aiclk(out_dir: Path) -> dict[str, Any]:
    nodes_f = out_dir / "nodes.txt"
    tsv_f = out_dir / "aiclk.tsv"
    if not tsv_f.exists():
        return {}
    nodes: set[str] = set()
    if nodes_f.exists():
        for ln in nodes_f.read_text().splitlines():
            tok = ln.strip().split("/")[-1]
            if tok.isdigit():
                nodes.add(tok)
    vals: list[int] = []
    for ln in tsv_f.read_text().splitlines():
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        if nodes and parts[1] not in nodes:
            continue
        try:
            vals.append(int(parts[2]))
        except ValueError:
            pass
    if not vals:
        return {}
    return {
        "nodes": sorted(nodes),
        "n_samples": len(vals),
        "min_mhz": min(vals),
        "median_mhz": round(statistics.median(vals), 1),
        "max_mhz": max(vals),
    }


def _create_run(store, run_id: str, cfg: dict[str, Any], jobs: list[dict[str, Any]], tmp: Path) -> None:
    store.create_run({
        "run_id": run_id,
        "data": str(tmp / "in"),
        "out_dir": str(tmp / "out"),
        "result_dir": str(tmp / "res"),
        "owner": "whx-bench",
        "config": cfg,
        "jobs": jobs,
    })


def _worker_info(state, cfg) -> dict[str, Any]:
    dev = os.environ.get("TT_VISIBLE_DEVICES", "0")
    return {
        "worker_id": "whx-w0",
        "host": os.uname().nodename,
        "device_id": dev,
        "label": f"{os.uname().nodename}:{dev}",
        "accelerator": "tenstorrent",
        "warm": state.config_hash or W_HASH_FN(cfg),
        "model": state.model_id,
    }


W_HASH_FN = None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--steps", type=int, default=None)
    ap.add_argument("--error-iso", action="store_true")
    ap.add_argument("--skip-b1", action="store_true")
    ap.add_argument("--skip-warm-batch", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("TT_BIO_ESMFOLD2_WH_BATCH", "1")
    sys.path.insert(0, str(REPO))
    sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))

    import tt_baseline as B
    from tt_bio import worker as W
    from tt_bio.host_controller import ControllerClient, ControllerServer, run_config_hash
    from tt_bio.main import _resolve_recycling_steps, _resolve_sampling_steps
    from tt_bio.tenstorrent import is_wormhole

    global W_HASH_FN
    W_HASH_FN = run_config_hash

    B.SAMPLING_STEPS = _resolve_sampling_steps(args.steps, args.model)
    B.RECYCLING_STEPS = _resolve_recycling_steps(args.recycles, args.model)
    if args.model == "boltz2":
        snap = list(sys.path)
        sys.path.insert(0, str(REPO / "perf" / "other512"))
        from fold_ab_multi import patch_boltz2_cfg
        sys.path[:] = snap
        patch_boltz2_cfg(diffusion_trace=False)

    tmp = Path(tempfile.mkdtemp(prefix=f"whx-wb-{args.model}-"))
    msa_dir = tmp / "msa"
    msa_dir.mkdir(parents=True, exist_ok=True)
    ext = "fasta" if args.model.startswith("esmfold2") else "yaml"
    ext, payload, seq = _make_input(args.size, ext)
    tgt = tmp / f"seed0.{ext}"
    tgt.write_bytes(payload)
    a3m = tmp / "seed0.a3m"
    a3m.write_text(f">query\n{seq}\n")

    _bf: dict[str, Any] = {"recycling_steps": args.recycles}
    _one_fold, meta, state = B.build_fold(
        args.model, msa_dir, tgt, a3m, fast=args.fast, trace=None, **_bf
    )[:3]

    # Build a clean worker config matching what JapanFold submits.
    cfg = dict(state.last_cfg or {})
    cfg.update({
        "model": args.model,
        "diffusion_samples": 1,
        "sampling_steps": int(B.SAMPLING_STEPS),
        "recycling_steps": int(meta["recycling_steps"]),
        "output_format": "mmcif",
        "write_pae": False,
        "write_pde": False,
        "write_embeddings": False,
        "seed": 42,
        "fast": bool(args.fast),
        "use_msa_server": False,
        "msa_dir": str(msa_dir),
    })

    srv = ControllerServer(0, tmp / "ctrl.sqlite3", lease_s=300)
    srv.serve_in_background()
    result: dict[str, Any] = {
        "model": args.model,
        "size": args.size,
        "batch": args.batch,
        "fast": bool(args.fast),
        "wormhole": bool(is_wormhole()),
        "host": os.uname().nodename,
        "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "sampling_steps": cfg["sampling_steps"],
        "recycling_steps": cfg["recycling_steps"],
        "worker_batch_cap": W.worker_batch_cap(args.model, args.size),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    try:
        client = ControllerClient(f"http://127.0.0.1:{srv.port}")
        winfo = _worker_info(state, cfg)
        wmeta = {"dev": winfo["device_id"], "worker": winfo["worker_id"], "host": winfo["host"],
                 "accelerator": winfo["accelerator"], "label": winfo["label"]}

        # Warmup (compile programs once).
        os.environ["TT_BIO_WORKER_BATCH"] = "1"
        _create_run(srv.store, "warm", cfg, _make_jobs(1, ext, payload), tmp)
        warm_bs = W.worker_lease_batch_size(
            state.model_id, cfg, state.model, accelerator=state.accelerator
        )
        lease = client.lease(winfo, batch_size=warm_bs)
        t0 = time.monotonic()
        settle = W._execute_job(state, lease["jobs"][0], cfg, "warm", client, "whx-w0", wmeta, time.time())
        settle()
        result["warmup_s"] = round(time.monotonic() - t0, 3)
        print(f"[warm] {args.model} size={args.size} {result['warmup_s']}s", flush=True)

        # 1. Isolated single job (batching ON -> must lease 1 and run immediately).
        os.environ["TT_BIO_WORKER_BATCH"] = "1"
        _create_run(srv.store, "iso", cfg, _make_jobs(1, ext, payload), tmp)
        iso_bs = W.worker_lease_batch_size(
            state.model_id, cfg, state.model, accelerator=state.accelerator
        )
        t0 = time.monotonic()
        lease = client.lease(winfo, batch_size=iso_bs)
        assert len(lease["jobs"]) == 1, f"expected 1 job, got {len(lease['jobs'])}"
        settle = W._execute_job(state, lease["jobs"][0], cfg, "iso", client, "whx-w0", wmeta, time.time())
        settle()
        result["isolated_s"] = round(time.monotonic() - t0, 3)
        result["isolated_lease_bs"] = iso_bs
        result["isolated_leased_n"] = len(lease["jobs"])
        result["isolated_jobs"] = _extract_job_info(srv.store, "iso")
        print(f"[iso] {args.model} size={args.size} lease_bs={iso_bs} n={len(lease['jobs'])} {result['isolated_s']}s", flush=True)

        # 2. Burst at B=1.
        jobs = _make_jobs(args.batch, ext, payload)
        if not args.skip_b1:
            os.environ["TT_BIO_WORKER_BATCH"] = "0"
            _create_run(srv.store, "b1", cfg, jobs, tmp)
            b1_bs = W.worker_lease_batch_size(
                state.model_id, cfg, state.model, accelerator=state.accelerator
            )
            assert b1_bs == 1, f"expected b1_bs=1, got {b1_bs}"
            t0 = time.monotonic()
            for _ in range(args.batch):
                lease = client.lease(winfo, batch_size=b1_bs)
                assert len(lease["jobs"]) == 1
                settle = W._execute_job(state, lease["jobs"][0], cfg, "b1", client, "whx-w0", wmeta, time.time())
                settle()
            b1_s = time.monotonic() - t0
            b1_jobs = _extract_job_info(srv.store, "b1")
            result["b1"] = {
                "wall_s": round(b1_s, 3),
                "per_job_s": round(b1_s / args.batch, 3),
                "all_ok": len(b1_jobs) == args.batch and all(j["status"] == "ok" for j in b1_jobs.values()),
                "jobs": b1_jobs,
            }
            print(f"[b1] {args.model} size={args.size} B=1x{args.batch} wall={b1_s:.3f}s ({b1_s/args.batch:.3f}s/job) ok={result['b1']['all_ok']}", flush=True)

        # 3. Burst batched (optional warmup round so JIT compile for B=N is excluded from timing).
        os.environ["TT_BIO_WORKER_BATCH"] = "1"
        lease_bs = W.worker_lease_batch_size(
            state.model_id, cfg, state.model, accelerator=state.accelerator
        )

        def _run_burst(run_name: str):
            _create_run(srv.store, run_name, cfg, jobs, tmp)
            t_start = time.monotonic()
            sizes: list[int] = []
            n_done = 0
            while n_done < args.batch:
                lease = client.lease(winfo, batch_size=lease_bs)
                if not lease["jobs"]:
                    break
                sizes.append(len(lease["jobs"]))
                if len(lease["jobs"]) > 1:
                    W._execute_leased_batch(state, lease["jobs"], cfg, run_name, client, "whx-w0", wmeta, time.time())
                else:
                    settle = W._execute_job(state, lease["jobs"][0], cfg, run_name, client, "whx-w0", wmeta, time.time())
                    settle()
                n_done += len(lease["jobs"])
            return time.monotonic() - t_start, sizes, _extract_job_info(srv.store, run_name)

        if not args.skip_warm_batch:
            bw_s, bw_sizes, _bw_jobs = _run_burst("batched_warm")
            result["batched_cold_s"] = round(bw_s, 3)
            result["batched_cold_leased"] = bw_sizes
            print(f"[batched_warm] {args.model} size={args.size} leased={bw_sizes} {bw_s:.3f}s", flush=True)

        bn_s, leased_sizes, bn_jobs = _run_burst("batched")
        result["batched"] = {
            "wall_s": round(bn_s, 3),
            "per_job_s": round(bn_s / args.batch, 3),
            "lease_bs": lease_bs,
            "leased_sizes": leased_sizes,
            "all_ok": len(bn_jobs) == args.batch and all(j["status"] == "ok" for j in bn_jobs.values()),
            "jobs": bn_jobs,
        }
        if "b1" in result:
            b1_jobs = result["b1"]["jobs"]
            parity = {}
            for jid, bj in bn_jobs.items():
                rj = b1_jobs.get(jid, {})
                pd = (abs(bj["plddt"] - rj["plddt"])
                      if bj.get("plddt") is not None and rj.get("plddt") is not None else None)
                ptd = (abs(bj["ptm"] - rj["ptm"])
                       if bj.get("ptm") is not None and rj.get("ptm") is not None else None)
                parity[jid] = {
                    "exact_cif_sha": bool(bj.get("cif_sha256") and bj.get("cif_sha256") == rj.get("cif_sha256")),
                    "plddt_abs_diff": round(pd, 6) if pd is not None else None,
                    "ptm_abs_diff": round(ptd, 6) if ptd is not None else None,
                }
            result["speedup_vs_b1"] = round(result["b1"]["wall_s"] / bn_s, 3) if bn_s > 0 else None
            result["parity"] = parity
            result["all_exact_cif"] = all(v["exact_cif_sha"] for v in parity.values())
        print(
            f"[batched] {args.model} size={args.size} leased={leased_sizes} "
            f"wall={bn_s:.3f}s ({bn_s/args.batch:.3f}s/job) "
            f"speedup={result.get('speedup_vs_b1')}x exact={result.get('all_exact_cif')}",
            flush=True,
        )

        # 4. Optional error-isolation test (1 corrupt input + 2 valid siblings).
        if args.error_iso:
            bad_jobs = [
                {"id": "ok0", "name": f"ok0.{ext}", "input_b64": base64.b64encode(payload).decode("ascii")},
                {"id": "bad", "name": f"bad.{ext}", "input_b64": base64.b64encode(b":::CORRUPT:::{{{\n").decode("ascii")},
                {"id": "ok1", "name": f"ok1.{ext}", "input_b64": base64.b64encode(payload).decode("ascii")},
            ]
            _create_run(srv.store, "erriso", cfg, bad_jobs, tmp)
            lease = client.lease(winfo, batch_size=max(3, lease_bs))
            W._execute_leased_batch(state, lease["jobs"], cfg, "erriso", client, "whx-w0", wmeta, time.time())
            e_jobs = _extract_job_info(srv.store, "erriso")
            result["error_iso"] = {
                "passed": (
                    e_jobs.get("bad", {}).get("status") == "failed"
                    and e_jobs.get("ok0", {}).get("status") == "ok"
                    and e_jobs.get("ok1", {}).get("status") == "ok"
                ),
                "jobs": e_jobs,
            }
            print(f"[erriso] passed={result['error_iso']['passed']}", flush=True)
    finally:
        srv.shutdown()
        result["aiclk"] = _read_aiclk(args.out.parent)
        b1_ok = result.get("b1", {}).get("all_ok", True) if not args.skip_b1 else True
        bn_ok = result.get("batched", {}).get("all_ok", False)
        err_ok = result.get("error_iso", {}).get("passed", True) if args.error_iso else True
        result["passed"] = bool(b1_ok and bn_ok and err_ok)
        args.out.write_text(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
