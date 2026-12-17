#!/usr/bin/env python3
"""B=8 fold A/B for triatt_sdpa_tail on cfcb_512 (8 circular shifts, 4 passes, 200 steps, 1 sample, trace on)."""
from __future__ import annotations

import argparse, fcntl, hashlib, json, os, socket, statistics, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (ROOT, ROOT / "perf", ROOT / "perf" / "other512", ROOT / "scripts" / "gpu_vs_tt"):
    sys.path.insert(0, str(p))

FIXTURE = ROOT / "perf" / "size512" / "fixtures" / "cfcb_512.yaml"


def _sequence(path: Path) -> str:
    for line in path.read_text().splitlines():
        if line.strip().startswith("sequence:"):
            return line.split(":", 1)[1].strip()
    raise ValueError(f"no sequence in {path}")


def _parse_val(cur, v: str):
    if isinstance(cur, bool):
        return v.lower() in ("1", "true", "yes")
    if isinstance(cur, int):
        return int(v)
    return v


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--pairs", type=int, default=4)
    ap.add_argument("--off-knobs", required=True, help="K=V[,K=V]: triatt_sdpa_tail attributes for `off` arm")
    ap.add_argument("--timing-lock", default="/tmp/bzg-timing.lock")
    ap.add_argument("--max-load", type=float, default=10.0)
    ap.add_argument("--quiet-wait", type=float, default=1200.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out_path = Path(a.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    import torch
    torch.set_grad_enabled(False)
    import ttnn
    from clocksample import during
    from tt_bio import esmfold2 as _E
    import tt_bio.tenstorrent as T
    import tt_bio.triatt_sdpa_tail as ST
    from tt_bio.main import to_batch
    from tt_bio.worker import _WorkerState, _ensure_local_artifacts
    import tt_baseline
    from fold_ab_multi import patch_boltz2_cfg

    tt_baseline.RECYCLING_STEPS, tt_baseline.SAMPLING_STEPS, tt_baseline.DIFFUSION_SAMPLES = 3, 200, 1
    patch_boltz2_cfg(diffusion_trace=True)
    _E.set_progress(lambda *x, **k: None)
    T.get_device(trace="diffusion")
    work = Path(tempfile.mkdtemp(prefix="bzg-kl-sdpa-ab-"))
    seq = _sequence(FIXTURE)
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
    state.bind_run("bzg-kl-sdpa", cfg)
    state.pfn = lambda *x, **k: None
    model = state.model
    batches = [to_batch(state.prepare(p, method=None, progress=state.pfn)[0], state.torch_device) for p in paths]
    dev = T.get_device()

    def run():
        ST.STATS[0] = 0
        ST.STATS[1] = 0
        torch.manual_seed(0)
        with state._maybe_ref_bf16():
            preds = model.predict_many(batches)
        ttnn.synchronize_device(dev)
        return preds, tuple(ST.STATS)

    def digest(preds):
        h = hashlib.sha256()
        for p in preds:
            for k in sorted(p):
                v = p[k]
                if hasattr(v, "detach"):
                    h.update(k.encode())
                    h.update(v.detach().float().cpu().contiguous().numpy().tobytes())
        return h.hexdigest()[:16]

    def coords_cat(preds):
        return torch.cat([t.detach().float().cpu().reshape(-1) for p in preds for t in (p["coords"], p["z"])])

    off = {}
    for kv in a.off_knobs.split(","):
        k, v = kv.split("=")
        off[k] = _parse_val(getattr(ST, k), v)
    on = {k: getattr(ST, k) for k in off}

    def arm(name):
        for k, v in (off if name == "off" else on).items():
            setattr(ST, k, v)

    out = dict(
        machine=socket.gethostname(),
        visible=os.environ.get("TT_VISIBLE_DEVICES"),
        B=a.batch,
        git=subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True).stdout.strip(),
        off_knobs=off,
        on_knobs=on,
        omp=os.environ.get("OMP_NUM_THREADS"),
        started=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        legs=[],
    )
    flush = lambda: out_path.write_text(json.dumps(out, indent=1, default=str) + "\n")  # noqa: E731
    dig = {}
    ref_coords = None
    max_coord_diff = 0.0
    for name in ("off", "on", "off", "on"):
        arm(name)
        t0 = time.perf_counter()
        preds, stats = run()
        w = round(time.perf_counter() - t0, 3)
        d = digest(preds)
        dig.setdefault(name, []).append(d)
        c = coords_cat(preds)
        if ref_coords is None:
            ref_coords = c
        else:
            max_coord_diff = max(max_coord_diff, float((c - ref_coords).abs().max()))
        out.setdefault("warm", []).append([name, w, d, list(stats)])
        print("warm", name, w, d, stats, flush=True)
    out["plddt"] = [round(float(p["complex_plddt"]), 6) for p in preds]
    out["cache_cbs"] = {
        str(k[-8:-1]): (sum(c.total_size for c in e["cbs"]) if e is not None else None)
        for k, e in ST._CACHE.items()
    }
    flush()

    lk = None
    if a.timing_lock:
        lk = open(a.timing_lock, "a")
        tw = time.time()
        while True:
            if os.getloadavg()[0] < a.max_load:
                fcntl.flock(lk, fcntl.LOCK_EX)
                if os.getloadavg()[0] < a.max_load or time.time() - tw >= a.quiet_wait:
                    break
                fcntl.flock(lk, fcntl.LOCK_UN)
            if time.time() - tw >= a.quiet_wait:
                fcntl.flock(lk, fcntl.LOCK_EX)
                break
            time.sleep(10)
        out["lock_wait_s"] = round(time.time() - tw, 1)
        out["lock_taken"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        out["loadavg_at_take"] = round(os.getloadavg()[0], 2)
        print("lock_taken", out["lock_taken"], f"wait={out['lock_wait_s']}s", f"load={out['loadavg_at_take']}", flush=True)
        flush()
    try:
        for i in range(a.pairs):
            for name in (("off", "on") if i % 2 == 0 else ("on", "off")):
                arm(name)
                la = round(os.getloadavg()[0], 2)
                with during(period=0.5) as clk:
                    t0 = time.perf_counter()
                    preds, stats = run()
                    w = time.perf_counter() - t0
                d = digest(preds)
                dig[name].append(d)
                c = coords_cat(preds)
                max_coord_diff = max(max_coord_diff, float((c - ref_coords).abs().max()))
                out["legs"].append(dict(
                    arm=name, pair=i, s_per_fold=round(w / a.batch, 4),
                    aiclk=clk.summary(), aiclk_line=clk.line(),
                    loadavg=[la, round(os.getloadavg()[0], 2)],
                    digest=d, stats=list(stats),
                ))
                print(name, i, round(w / a.batch, 4), clk.line(), f"load={la}", d, stats, flush=True)
                flush()
    finally:
        if lk is not None:
            fcntl.flock(lk, fcntl.LOCK_UN)
            lk.close()
            out["lock_released"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    deltas = []
    for i in range(a.pairs):
        r = {l["arm"]: l["s_per_fold"] for l in out["legs"] if l["pair"] == i}
        deltas.append(round(r["on"] - r["off"], 4))
    out["delta_s_per_fold"] = deltas
    out["median_delta"] = round(statistics.median(deltas), 4)
    out["off_med"] = round(statistics.median(l["s_per_fold"] for l in out["legs"] if l["arm"] == "off"), 4)
    out["on_med"] = round(statistics.median(l["s_per_fold"] for l in out["legs"] if l["arm"] == "on"), 4)
    out["digests"] = {k: sorted(set(v)) for k, v in dig.items()}
    out["identical"] = len(set(dig["off"]) | set(dig["on"])) == 1
    out["coords_equal"] = (max_coord_diff == 0.0)
    out["coords_maxdiff"] = max_coord_diff
    out["finished"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    flush()
    print(json.dumps({k: out[k] for k in ("delta_s_per_fold", "median_delta", "off_med", "on_med",
                                          "identical", "coords_equal", "coords_maxdiff", "digests")}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
