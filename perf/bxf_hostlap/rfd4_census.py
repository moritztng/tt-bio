#!/usr/bin/env python3
"""RFD4-Proteina's half of the host-lane census (`host_census.py` covers the folding models).

A served RFD4 shard is one `rfd4.design(..., engine=engine, keep_writers=True)` call, as
`worker._execute_rfd4_job_inprocess` makes it. Per call this stamps:

  featurise_s   inside `rfd4.io.resolve_inputs` + `rfd4.io.featurize`: what a prefetch child could hide
  device_s      `engine.design` (trunk, sampler, decode), card drained after it
  write_s       `rfd4.io.write_designs`
  wall_s        the whole call

per design = per call / --designs. The first call compiles and is discarded.

    TT_VISIBLE_DEVICES=1 TT_BIO_LEASE_CARDS=1 TT_BIO_LEASE_HOLDER=worker:bxf-hostlap \
      python3 perf/bxf_hostlap/rfd4_census.py --designs 1 --calls 4 --out x.json
"""
import argparse, json, os, statistics, sys, tempfile, time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spec", default="perf/dsfix/fixtures/rfd4_S336.yaml")
    ap.add_argument("--designs", type=int, default=1, help="designs per call (a served shard's count)")
    ap.add_argument("--calls", type=int, default=4, help="warm calls after the cold one")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    sys.path.insert(0, str(TREE)); sys.path.insert(0, str(TREE / "perf"))
    from tt_bio.main import ensure_p300_mesh_descriptor
    ensure_p300_mesh_descriptor()
    import clocksample
    import ttnn
    import tt_bio.tenstorrent as T
    from tt_bio import rfd4
    from tt_bio.rfd4 import io as RIO
    from tt_bio.rfd4.engine import get_engine
    assert Path(T.__file__).resolve().is_relative_to(TREE), f"tt_bio came from {T.__file__}"
    engine = get_engine()
    dev = T.get_device()
    acc = {}

    def bracket(name, fn, sync=False):
        def w(*x, **k):
            if sync:
                ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = fn(*x, **k)
            if sync:
                ttnn.synchronize_device(dev)
            acc[name] = acc.get(name, 0.0) + time.perf_counter() - t0
            return r
        return w

    # rfd4.design imports these from the module at call time, so patching the module is seen
    RIO.featurize = bracket("featurize", RIO.featurize)
    RIO.resolve_inputs = bracket("resolve_inputs", RIO.resolve_inputs)
    RIO.write_designs = bracket("write", RIO.write_designs)
    engine.design = bracket("device", engine.design, sync=True)
    work = Path(tempfile.mkdtemp(prefix="hostlap-rfd4-"))
    calls = []
    with clocksample.during(period=0.5) as clk:
        for i in range(a.calls + 1):
            acc.clear()
            t0 = time.perf_counter()
            paths = rfd4.design(TREE / a.spec, work / f"c{i}", num_designs=a.designs, first_index=0,
                                total_designs=a.designs, seed=a.seed, engine=engine, keep_writers=True)
            wall = time.perf_counter() - t0
            row = {"call": i, "cold": i == 0, "wall_s": round(wall, 4),
                   "featurise_s": round(acc.get("featurize", 0) + acc.get("resolve_inputs", 0), 4),
                   "device_s": round(acc.get("device", 0), 4), "write_s": round(acc.get("write", 0), 4),
                   "n_out": len(paths), "loadavg": os.getloadavg()[0]}
            calls.append(row)
            print("[census]", json.dumps(row), flush=True)
    RIO.close_writers()
    warm = [c for c in calls if not c["cold"]]
    med = {k: round(statistics.median(c[k] for c in warm), 4)
           for k in ("wall_s", "featurise_s", "device_s", "write_s")}
    res = {"model": "rfd4", "spec": a.spec, "designs_per_call": a.designs, "seed": a.seed,
           "card": os.environ.get("TT_VISIBLE_DEVICES"), "threads": os.environ.get("OMP_NUM_THREADS"),
           "aiclk": {str(k): v for k, v in clk.summary().items()}, "warm_median_per_call": med,
           "featurise_s_per_design": round(med["featurise_s"] / a.designs, 4),
           "hideable_frac": round(med["featurise_s"] / med["wall_s"], 4), "calls": calls}
    print(json.dumps({k: v for k, v in res.items() if k != "calls"}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
