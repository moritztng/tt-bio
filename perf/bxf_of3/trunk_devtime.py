#!/usr/bin/env python3
"""Pure device time of OpenFold3's 48-block Pairformer, read from its own trace replay.

A replay dispatches nothing from the host, so a blocking replay's wall is the card's time for
one full Pairformer pass (48 blocks). Host load on a shared box barely touches it, which makes
this a reading a busy qb2 can take without the benchlock. Four of these per fold (one per
recycle cycle) is the trunk's device floor; whatever the trunk spends above that is dispatch.
Also times one eager pass + synchronize on the same inputs for the comparison.

`--diffusion` then runs one more warm fold with every OTHER trace replay (the diffusion step, captured and
released inside each fold) made blocking and bracketed by synchronizes, so each of the ~199 replayed steps
reads its own device time. Their median x the step count is the diffusion's device floor per fold.

    TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      TT_BIO_LEVERS=+of3_trunk_trace TT_BIO_TRACE_REGION_MB=192 \
      python3 perf/bxf_of3/trunk_devtime.py [--fast] --out out.json
"""
import argparse, gc, json, os, statistics, sys, time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--diffusion", action="store_true")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import clocksample
    import ttnn
    import tt_baseline as B
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    from tt_bio.openfold3_trunk import _PairformerTrace
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fx = TREE / "perf" / "size512" / "fixtures"
    one_fold = B.build_fold("openfold3", TREE / ".msa_xmodel_openfold3_512", fx / "cdk2x2_512.yaml",
                            fx / "cdk2x2_512.a3m", samples=1, fast=a.fast)[0]
    one_fold()                                    # cold fold: compiles, captures on cycle 2
    t0 = time.perf_counter(); one_fold(); fold_s = time.perf_counter() - t0
    pts = [o for o in gc.get_objects() if isinstance(o, _PairformerTrace) and o.traces]
    assert len(pts) == 1 and len(pts[0].traces) == 1, f"expected one live capture, got {pts}"
    pt = pts[0]
    (key, tr), = pt.traces.items()
    dev = pt.scratch.dev
    ttnn.synchronize_device(dev)
    rep = []
    with clocksample.during(period=0.25) as clk:
        for _ in range(a.n):
            t0 = time.perf_counter()
            ttnn.execute_trace(dev, tr["tid"], cq_id=0, blocking=True)
            ttnn.synchronize_device(dev)
            rep.append(time.perf_counter() - t0)
        st = tr["stage"]
        eag = []
        for _ in range(3):
            s_in, z_in = ttnn.clone(st["s"]), ttnn.clone(st["z"])
            ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            out = pt.stack(s_in, z_in, st["pm"], st["am"], st["am"])
            ttnn.synchronize_device(dev)
            eag.append(time.perf_counter() - t0)
            for t in out:
                if t is not None:
                    ttnn.deallocate(t)
    cs = clk.summary().get(0) or {}
    dif = {}
    if a.diffusion:
        steps = []
        real = ttnn.execute_trace

        def timed(device, tid, cq_id=0, blocking=False):
            if tid == tr["tid"]:
                return real(device, tid, cq_id=cq_id, blocking=blocking)
            ttnn.synchronize_device(device)
            t0 = time.perf_counter()
            r = real(device, tid, cq_id=cq_id, blocking=True)
            ttnn.synchronize_device(device)
            steps.append(time.perf_counter() - t0)
            return r

        ttnn.execute_trace = timed
        try:
            with clocksample.during(period=0.25) as dclk:
                one_fold()
        finally:
            ttnn.execute_trace = real
        dcs = dclk.summary().get(0) or {}
        n_steps = B.SAMPLING_STEPS
        dif = {"diffusion_steps_timed": len(steps), "sampling_steps": n_steps,
               "step_median_s": round(statistics.median(steps), 5) if steps else None,
               "step_p90_s": round(sorted(steps)[int(0.9 * len(steps))], 5) if steps else None,
               "per_fold_diffusion_device_s": round(n_steps * statistics.median(steps), 3) if steps else None,
               "diffusion_aiclk_median": dcs.get("median"), "diffusion_aiclk_min": dcs.get("min")}
    res = {"fast": a.fast, "warm_fold_s": round(fold_s, 4),
           "replay_s": [round(x, 4) for x in rep], "replay_median_s": round(statistics.median(rep), 4),
           "eager_sync_s": [round(x, 4) for x in eag], "eager_median_s": round(statistics.median(eag), 4),
           "per_fold_trunk_device_s": round(4 * statistics.median(rep), 3),
           "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"),
           "loadavg": os.getloadavg()[0], **dif}
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
