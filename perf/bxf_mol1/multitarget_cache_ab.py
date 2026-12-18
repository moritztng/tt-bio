#!/usr/bin/env python3
"""Multi-target served-queue program-cache A/B harness for Mol-1 (BXF ruling 1218s).

Folds a sequence of distinct targets in ONE process for `--passes` passes (p0 cold, p1.. warm),
using the serving worker path (`_WorkerState.predict_one`), comparing:
  - `--cache-mode clear`: shipped `tenstorrent.program_cache_for` (clears on host input_shapes change)
  - `--cache-mode hold`:  measurement-only probe that skips the shape-change `_clear_programs`
                          (still evicts on DRAM_REFUSALS and runs settle_shape_keyed).
                          NOT shippable on ttnn 0.68.0 (#45821); measures the exact ceiling of
                          avoiding cache clears and checks bit-exactness / 6-dp pLDDT per target.
"""
from __future__ import annotations

import argparse
import gc
import glob
import hashlib
import json
import os
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[2],
                    help="tt-bio worktree to import and time")
    ap.add_argument("--data", type=Path, default=Path("/home/ttuser/bxf/spd-data"))
    ap.add_argument("--model", default="mol1")
    ap.add_argument("--inputs", default="28VJ_512,9DBP_512,9HL2_512,9LLG_512,9LV4_512,9PCQ_512")
    ap.add_argument("--chip", type=int, required=True)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--recycles", type=int, default=None)
    ap.add_argument("--passes", type=int, default=2, help="p0 cold + p1.. warm")
    ap.add_argument("--seed", type=int, default=101)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--levers", default=None)
    ap.add_argument("--cache-mode", choices=("clear", "hold"), default="clear")
    ap.add_argument("--label", default="leg")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = a.tree.resolve()
    sys.path.insert(0, str(tree))
    if a.levers is not None:
        os.environ["TT_BIO_LEVERS"] = a.levers
    os.environ["TT_VISIBLE_DEVICES"] = str(a.chip)
    os.environ.setdefault("TT_BIO_LEASE_CARDS", str(a.chip))
    os.environ.setdefault("TT_BIO_LEASE_HOLDER", "worker:bxf-mol1")

    a.out.parent.mkdir(parents=True, exist_ok=True)
    jsonl_path = a.out.with_suffix(".jsonl")
    log_f = open(jsonl_path, "w", buffering=1)

    def git(*args: str) -> str | None:
        try:
            return subprocess.run(["git", "-C", str(tree), *args],
                                  capture_output=True, text=True, timeout=20).stdout.strip()
        except Exception:
            return None

    inputs: list[tuple[str, Path]] = []
    for name in a.inputs.split(","):
        y = a.data / "inputs" / f"{name}.yaml"
        if not y.exists():
            sys.exit(f"missing input: {y}")
        inputs.append((name, y))

    # Background AICLK sampler (same sysfs mechanism as perf/spd/bench.py).
    clk_samples: list[tuple[float, dict[int, int]]] = []

    def _sampler() -> None:
        nodes = [int(p.rsplit("!", 1)[1]) for p in glob.glob("/sys/class/tenstorrent/tenstorrent!*")]
        while True:
            row: dict[int, int] = {}
            for n in nodes:
                try:
                    v = int(Path(f"/sys/class/tenstorrent/tenstorrent!{n}/tt_aiclk").read_text().split()[0])
                    if 100 <= v <= 3000:
                        row[n] = v
                except Exception:
                    pass
            clk_samples.append((time.monotonic(), row))
            time.sleep(0.5)

    threading.Thread(target=_sampler, daemon=True).start()

    def clock_window(t0: float, t1: float, nodes: list[int]) -> dict[int, dict[str, int]]:
        win = [r for ts, r in clk_samples if t0 <= ts <= t1]
        out: dict[int, dict[str, int]] = {}
        for n in nodes:
            vals = sorted(r[n] for r in win if n in r)
            if vals:
                out[n] = dict(median=vals[len(vals) // 2], min=vals[0], max=vals[-1], n=len(vals))
        return out

    def opened_nodes() -> list[int]:
        out = set()
        for fd in os.listdir("/proc/self/fd"):
            try:
                t = os.readlink(f"/proc/self/fd/{fd}")
                if t.startswith("/dev/tenstorrent/"):
                    out.add(int(t.rsplit("/", 1)[1]))
            except OSError:
                pass
        return sorted(out)

    def jit_kernel_count() -> int:
        root = Path(os.environ.get("TT_METAL_CACHE", str(Path.home() / ".cache" / "tt-metal-cache")))
        if not root.exists():
            return 0
        total = 0
        for g in ("kernels", "*/kernels", "*/*/kernels"):
            for k in root.glob(g):
                for d in os.scandir(k):
                    if d.is_dir():
                        total += sum(1 for _ in os.scandir(d.path))
        return total

    from tt_bio import main as M
    from tt_bio import runtime
    from tt_bio import worker as W
    from tt_bio.host_controller import worker_payload

    assert Path(M.__file__).resolve().is_relative_to(tree), f"imported {M.__file__} outside {tree}"

    captured: dict = {}

    class _Stop(Exception):
        pass

    def _grab(*args, **kw):
        captured["payload"] = args[1] if isinstance(args[0], str) else args[0]
        raise _Stop

    M._dispatch_run = _grab
    M._dispatch_to_controller = _grab
    cli_dir = a.out.parent / f"_cli_{a.label}"
    argv = [
        "predict", str(inputs[0][1]), "--model", a.model,
        "--diffusion_samples", str(a.samples),
        *(["--recycling_steps", str(a.recycles)] if a.recycles is not None else []),
        "--accelerator", "tenstorrent", "--output_format", "cif",
        "--msa_dir", str(a.data / "msa"), "--msa_cache_only",
        "--out_dir", str(cli_dir),
    ]
    if a.fast:
        argv.append("--fast")
    try:
        M.cli.main(argv, standalone_mode=False)
    except _Stop:
        pass
    cfg0 = dict(captured["payload"]["config"])

    winfo = worker_payload(runtime.build_local_workers("tenstorrent", [object()], [a.chip])[0])
    W._apply_tt_environment(winfo)
    W._bind_host_threads()
    W._ensure_local_artifacts(cfg0)

    import torch
    import tt_bio.tenstorrent as T

    torch.set_grad_enabled(False)
    state = W._WorkerState("tenstorrent")
    t_open0 = time.monotonic()
    dev = T.get_device()
    open_s = time.monotonic() - t_open0
    nodes = opened_nodes()
    arch = str(dev.arch()).split(".")[-1].lower()

    t_build0 = time.monotonic()
    state.load_model(dict(cfg0, fast=a.fast))
    state.bind_run("bxf-cache-ab", dict(cfg0, fast=a.fast))
    build_s = time.monotonic() - t_build0
    m = state.model

    # Wrap program_cache_for to time it and (in hold mode) skip only the shape-change clear.
    orig_pcf = T.program_cache_for
    last_pcf = {"s": 0.0, "cleared": False}

    def wrapped_pcf(shapes, dev_=None) -> None:
        t0 = time.monotonic()
        if a.cache_mode == "hold":
            if T.DRAM_REFUSALS[0]:
                T.evict_shape_keyed(dev_)
                last_pcf["cleared"] = True
            else:
                last_pcf["cleared"] = False
            T._PROGRAM_CACHE_SHAPES[0] = shapes
            T.settle_shape_keyed()
        else:
            prev = T._PROGRAM_CACHE_SHAPES[0]
            last_pcf["cleared"] = bool(T.DRAM_REFUSALS[0] or shapes is None or shapes != prev)
            orig_pcf(shapes, dev_)
        last_pcf["s"] += time.monotonic() - t0

    T.program_cache_for = wrapped_pcf

    # Wrap m.fold to measure device fold wall and grab coords + conf without altering return values.
    orig_fold = m.fold
    last_fold: dict = {}

    def wrapped_fold(*args, **kw):
        t0 = time.monotonic()
        r = orig_fold(*args, **kw)
        if isinstance(r, tuple) and len(r) == 2 and callable(r[1]):
            c_val = r[1]()
            r = (r[0], (lambda _v=c_val: _v))
        last_fold["fold_s"] = time.monotonic() - t0
        coords, conf = r if isinstance(r, tuple) else (r, None)
        if callable(conf):
            conf = conf()
        if coords is not None:
            last_fold["coords"] = coords.detach().float().cpu().clone()
        if conf is not None:
            cl = conf if isinstance(conf, list) else [conf]
            last_fold["conf"] = [{k: float(c[k]) for k in ("plddt", "ptm", "iptm") if k in c} for c in cl]
        feats = args[0] if args else kw.get("feats")
        if isinstance(feats, dict):
            last_fold["n_atoms"] = int(feats["ref_pos"].shape[0]) if "ref_pos" in feats else None
            last_fold["n_tokens"] = int(feats["atom_to_token_idx"].max()) + 1 if "atom_to_token_idx" in feats else None
            last_fold["msa_rows"] = int(feats["msa"].shape[0]) if "msa" in feats else None
        return r

    m.fold = wrapped_fold

    header = {
        "label": a.label, "cache_mode": a.cache_mode, "model": a.model, "fast": a.fast,
        "samples": a.samples, "recycles": a.recycles, "passes": a.passes, "seed": a.seed,
        "inputs": [nm for nm, _ in inputs], "chip": a.chip, "nodes": nodes, "arch": arch,
        "host": socket.gethostname(), "tree": str(tree), "sha": git("rev-parse", "--short", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "open_s": round(open_s, 3), "build_s": round(build_s, 3),
        "levers": sorted(getattr(m, "_levers", ())),
        "size_levers": sorted(getattr(m, "_size_levers", ())),
        "started": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "reps": [],
    }

    def save() -> None:
        tmp = a.out.with_suffix(".tmp")
        tmp.write_text(json.dumps(header, indent=1) + "\n")
        os.replace(tmp, a.out)

    save()
    struct_root = a.out.parent / f"_struct_{a.label}"
    if struct_root.exists():
        shutil.rmtree(struct_root, ignore_errors=True)
    struct_root.mkdir(parents=True, exist_ok=True)

    for p_idx in range(a.passes):
        for name, y in inputs:
            sdir = struct_root / f"p{p_idx}_{name}"
            sdir.mkdir(parents=True, exist_ok=True)
            rcfg = dict(cfg0, seed=a.seed, fast=a.fast, struct_dir=str(sdir))
            last_fold.clear()
            last_pcf["s"] = 0.0
            last_pcf["cleared"] = False
            gc.collect()
            jit0 = jit_kernel_count()
            prog0 = int(dev.num_program_cache_entries())
            ref0 = int(T.DRAM_REFUSALS[0])
            la0 = os.getloadavg()[0]
            t0 = time.monotonic()
            err = None
            metrics = {}
            try:
                metrics, _best, _feats = state.predict_one(y, rcfg)
            except Exception as exc:
                import traceback
                err = "".join(traceback.format_tb(exc.__traceback__)[-8:]) + f"{type(exc).__name__}: {str(exc)[:400]}"
            t1 = time.monotonic()
            la1 = os.getloadavg()[0]
            prog1 = int(dev.num_program_cache_entries())
            ref1 = int(T.DRAM_REFUSALS[0])
            jit1 = jit_kernel_count()
            clk = clock_window(t0, t1, nodes)
            med_clk = min((v["median"] for v in clk.values()), default=None)
            c = last_fold.get("coords")
            finite = bool(
                err is None and c is not None and torch.isfinite(c).all().item()
                and all(v == v and abs(v) != float("inf") for d in (last_fold.get("conf") or []) for v in d.values())
            )
            digest = hashlib.sha256(c.numpy().tobytes()).hexdigest()[:16] if c is not None else None
            shutil.rmtree(sdir, ignore_errors=True)
            rep = {
                "pass": p_idx, "input": name, "seed": a.seed,
                "wall_s": round(t1 - t0, 4),
                "fold_s": round(last_fold.get("fold_s", 0.0), 4),
                "cache_for_s": round(last_pcf["s"], 4),
                "cache_cleared": last_pcf["cleared"],
                "programs_before": prog0, "programs_after": prog1,
                "jit_new": jit1 - jit0, "dram_refusals_delta": ref1 - ref0,
                "aiclk": clk, "aiclk_median": med_clk,
                "loadavg": [round(la0, 2), round(la1, 2)],
                "finite": finite, "digest": digest, "err": err,
                "plddt": None if not isinstance(metrics, dict) else metrics.get("plddt"),
                "ptm": None if not isinstance(metrics, dict) else metrics.get("ptm"),
                "iptm": None if not isinstance(metrics, dict) else metrics.get("iptm"),
                "n_tokens": last_fold.get("n_tokens"),
                "n_atoms": last_fold.get("n_atoms"),
                "msa_rows": last_fold.get("msa_rows"),
            }
            header["reps"].append(rep)
            log_f.write(json.dumps(rep) + "\n")
            print(
                f"[p{p_idx} {name}] wall={rep['wall_s']:.3f}s fold={rep['fold_s']:.3f}s "
                f"pcf={rep['cache_for_s']:.3f}s clr={int(rep['cache_cleared'])} "
                f"prog={prog0}->{prog1} jit+={rep['jit_new']} clk={med_clk} "
                f"plddt={rep['plddt']} dg={digest} err={bool(err)}",
                flush=True,
            )
            save()

    # Summary by pass
    by_pass = {}
    for p_idx in range(a.passes):
        preps = [r for r in header["reps"] if r["pass"] == p_idx and r["finite"]]
        if preps:
            by_pass[f"p{p_idx}"] = {
                "n": len(preps),
                "mean_wall_s": round(sum(r["wall_s"] for r in preps) / len(preps), 4),
                "mean_fold_s": round(sum(r["fold_s"] for r in preps) / len(preps), 4),
                "total_wall_s": round(sum(r["wall_s"] for r in preps), 4),
                "total_fold_s": round(sum(r["fold_s"] for r in preps), 4),
                "aiclk_min_median": min((r["aiclk_median"] for r in preps if r["aiclk_median"]), default=None),
            }
    header["summary"] = by_pass
    header["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    save()
    shutil.rmtree(struct_root, ignore_errors=True)
    shutil.rmtree(cli_dir, ignore_errors=True)
    log_f.close()
    print(f"[summary] {a.label} ({a.cache_mode}) {json.dumps(by_pass)}", flush=True)


if __name__ == "__main__":
    main()
