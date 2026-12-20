#!/usr/bin/env python3
"""Single-arm fast B=4 benchmark for BXF-OF3-25X lever screening."""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "perf"))
sys.path.insert(0, str(REPO / "scripts" / "gpu_vs_tt"))

A100_S = 1.4983


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fixture", type=Path, default=REPO / "perf/size512/fixtures/cfcb_512.yaml")
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--seed", type=int, default=101)
    args = ap.parse_args()

    import torch
    import clocksample
    import tt_bio.tenstorrent as T
    from tt_bio import addcmul_at, dit_mcast
    from tt_bio.worker import _WorkerState, openfold3_host_inputs, openfold3_device_fold_many

    cfg = {
        "model": "openfold3",
        "fast": True,
        "recycling_steps": 3,
        "sampling_steps": 200,
        "diffusion_samples": 1,
        "write_pae": False,
        "seed": args.seed,
    }
    from tt_bio import weights
    cfg["of3_ckpt"] = str(weights.fetch("openfold3"))
    cfg["msa_dir"] = os.path.join(os.environ.get("TT_BIO_CACHE", "/home/ttuser/bzg/cache"), "msa")
    cfg["of3_max_msa_seqs"] = None
    state = _WorkerState("tenstorrent")
    state.load_model(cfg)
    model = state.model
    host = openfold3_host_inputs(args.fixture, cfg, model_name="openfold3")
    hosts = [host] * args.batch

    # Cold warmup
    _ = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
    addcmul_at.STATS[:] = [0, 0]
    dit_mcast.STATS_GRES[:] = [0, 0]
    dit_mcast.STATS_FUSED[:] = [0, 0]
    dit_mcast.STATS_QKVG[:] = [0, 0]

    times, clks = [], []
    last_res = None
    for _ in range(args.reps):
        with clocksample.during(period=0.15) as clk:
            t0 = time.perf_counter()
            res = openfold3_device_fold_many(model, hosts, sampling_steps=200, distogram=False)
            dt = time.perf_counter() - t0
        times.append(dt / args.batch)
        clks.extend(clk.clocks.get(0, []))
        last_res = res

    med = statistics.median(times)
    ratio = 4.0 * A100_S / med
    fin = all(bool(torch.isfinite(r.samples[0].coordinates).all()) for r in last_res)
    plddts = [float(r.confidence["plddt"]) for r in last_res]
    max_diff = 0.0
    if args.batch > 1:
        c0 = last_res[0].samples[0].coordinates
        max_diff = max(float((r.samples[0].coordinates - c0).abs().max()) for r in last_res[1:])
    cs = sorted(clks)
    clk_info = {"n": len(cs), "min": cs[0] if cs else None,
                "med": statistics.median(cs) if cs else None, "max": cs[-1] if cs else None}
    rec = {
        "label": args.label,
        "tt_bio_levers": os.environ.get("TT_BIO_LEVERS", ""),
        "batch": args.batch,
        "s_per_fold": round(med, 4),
        "ratio_4x": round(ratio, 3),
        "all": [round(t, 4) for t in times],
        "clk": clk_info,
        "fin": fin,
        "max_slot_diff": round(max_diff, 6),
        "p0": round(plddts[0], 6),
        "addcmul": list(addcmul_at.STATS),
        "gres": list(dit_mcast.STATS_GRES),
        "fused": list(dit_mcast.STATS_FUSED),
        "qkvg": list(dit_mcast.STATS_QKVG),
        "loadavg": [round(x, 2) for x in os.getloadavg()],
    }
    print(f"[ARM {args.label}] {med:.4f}s/f ({ratio:.2f}x) all={rec[all]} "
          f"clk=min={clk_info[min]}/med={clk_info[med]}/max={clk_info[max]}(n={clk_info[n]}) "
          f"fin={fin} diff={max_diff:.6f} p0={plddts[0]:.4f} "
          f"load={rec[loadavg][0]} lev={rec[tt_bio_levers]}", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rec, indent=2))


if __name__ == "__main__":
    main()
