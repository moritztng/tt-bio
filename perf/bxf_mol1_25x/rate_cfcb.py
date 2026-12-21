#!/usr/bin/env python3
"""Steady-state B=4 rate measurement for Mol-1 with explicit recycles/steps/samples."""
import argparse
import hashlib
import json
import os
import shutil
import statistics
import sys
import time
from pathlib import Path


def _hash_cifs(d: Path) -> list[str]:
    return sorted(hashlib.sha256(f.read_bytes()).hexdigest()[:16] for f in sorted(d.rglob("*.cif")))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--target", default="cfcb")
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--recycles", type=int, default=3)
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--width", type=int, default=4)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--label", default="rate_cfcb")
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import tt_baseline as B
    import clocksample
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "mol1")

    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    _c = os.environ.get("TT_VISIBLE_DEVICES", "0").replace(",", "_")
    msa_dir = tree / f".msa_rate_cfcb_{a.size}_c{_c}"
    _one_fold, meta, state = B.build_fold(
        "mol1", msa_dir, tgt, a3m, fast=a.fast,
        recycling_steps=a.recycles, samples=a.samples)[:3]
    base_cfg = dict(meta["job_cfg"])
    struct_root = Path(meta["struct_dir"])

    def run_batch(tag):
        sdir = struct_root / tag
        shutil.rmtree(sdir, ignore_errors=True)
        sdir.mkdir(parents=True, exist_ok=True)
        cfg = dict(base_cfg, struct_dir=str(sdir))
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            if a.width > 1:
                outs = state.predict_many([tgt] * a.width, cfg)
                metrics = outs[0][0]
            else:
                metrics, _best, _feats = state.predict_one(tgt, cfg)
            wall = time.perf_counter() - t0
        sm = clk.summary()
        med = min((v["median"] for v in sm.values()), default=None)
        dg = _hash_cifs(sdir)
        shutil.rmtree(sdir, ignore_errors=True)
        rec = {
            "tag": tag, "wall_s": round(wall, 4), "s_per_fold": round(wall / a.width, 4),
            "aiclk_median": med, "aiclk": sm,
            "plddt": metrics.get("plddt") if isinstance(metrics, dict) else None,
            "ptm": metrics.get("ptm") if isinstance(metrics, dict) else None,
            "digests": dg,
            "loadavg": [round(x, 2) for x in os.getloadavg()],
        }
        print(f"[{tag}] wall={rec['wall_s']:.4f}s s/f={rec['s_per_fold']:.4f}s aiclk={med} plddt={rec['plddt']} dg={dg[:2]}", flush=True)
        return rec

    cold = run_batch("cold")
    warmups = [run_batch(f"warm{i}") for i in range(a.warmup)]
    batches = [run_batch(f"b{i}") for i in range(a.batches)]
    med_spf = statistics.median(b["s_per_fold"] for b in batches)
    res = {
        "label": a.label, "target": a.target, "size": a.size,
        "recycles": a.recycles, "steps": B.SAMPLING_STEPS, "samples": a.samples,
        "width": a.width, "fast": a.fast, "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "cold": cold, "warmup": warmups, "batches": batches,
        "median_s_per_fold": round(med_spf, 4),
        "ratio_vs_a100_5p5299": round(4.0 * 5.5299 / med_spf, 3),
    }
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(f"=== MEDIAN s/f={med_spf:.4f}s ({res['ratio_vs_a100_5p5299']}x vs 8xA100) ===", flush=True)


if __name__ == "__main__":
    main()
