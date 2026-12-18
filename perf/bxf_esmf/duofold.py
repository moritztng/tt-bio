"""Price the two-fold interleave: does a SECOND fold in flight fill the device idle?

The served fold leaves the chip idle ~23 % of the wall (hostexp: +1.43 s when the host core is halved;
stageexp2, trace intact: +1.33 s of host CPU on the critical path, spread over every stage rather than
sitting in one). No single stage carries enough of it for a prep-ahead thread, so the only lever that can
cover it is a second fold dispatching while the first one's host work runs.

This is the SCREEN, not the shipping shape: it builds two full model instances, so device weights are
duplicated. A shipping interleave shares weights and doubles only activations. What the screen has to
answer is the part that no amount of refactoring can fix:
  1. does concurrent ttnn dispatch from two threads to one chip WORK (and stay correct), and
  2. do two folds in flight actually finish faster than two folds back to back?
If the answer to 2 is no, the whole class is dead and the weight-sharing work is not worth starting.
"""
import argparse, json, os, statistics, sys, threading, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="esmfold2-fast", choices=("esmfold2", "esmfold2-fast"))
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reps", type=int, default=2, help="seq/par pairs per arm, interleaved")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    tree = Path(__file__).resolve().parents[2]
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    import tt_bio.tenstorrent as T
    import tt_baseline as B
    import clocksample
    from tt_bio.main import (_resolve_sampling_steps, _detect_p300_devices,
                             _find_ttnn_mesh_graph_descriptor)

    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, a.model)
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"

    folds, build_err = [], None
    for i in (0, 1):
        msa_dir = tree / f".msa_duo{i}_{a.model}_{a.size}"
        try:
            t0 = time.perf_counter()
            one_fold = B.build_fold(a.model, msa_dir, tgt, a3m, fast=a.fast)[0]
            print(f"[duofold] instance {i} built in {time.perf_counter()-t0:.1f}s", flush=True)
            folds.append(one_fold)
        except Exception as e:                      # device OOM is a RESULT here, not a crash
            build_err = f"instance {i}: {type(e).__name__}: {e}"
            print(f"[duofold] instance {i} FAILED: {build_err}", flush=True)
            break

    rows = []
    def note(tag, wall, per, extra=None):
        r = {"tag": tag, "wall_s": round(wall, 4), "folds": per}
        if extra:
            r.update(extra)
        rows.append(r)
        print(f"[duofold] {tag}: wall {wall:.4f}s  per-fold {[round(p['s'],4) for p in per]}  "
              f"plddt {[round(p['plddt'],4) if p['plddt'] else None for p in per]}", flush=True)
        return r

    def run(fold, out, idx):
        t0 = time.perf_counter()
        s, m = fold()
        out[idx] = {"s": round(s, 4), "wall_s": round(time.perf_counter() - t0, 4),
                    "plddt": m.get("plddt") or m.get("complex_plddt"), "ptm": m.get("ptm")}

    # Cold folds first (kernels, weights, trace capture) -- never timed.
    for i, f in enumerate(folds):
        t0 = time.perf_counter()
        f()
        print(f"[duofold] instance {i} cold fold {time.perf_counter()-t0:.1f}s", flush=True)

    if len(folds) == 2:
        for rep in range(a.reps):
            for arm in ("seq", "par"):
                out = [None, None]
                with clocksample.during(period=0.5) as clk:
                    t0 = time.perf_counter()
                    if arm == "seq":
                        run(folds[0], out, 0)
                        run(folds[1], out, 1)
                    else:
                        th = [threading.Thread(target=run, args=(folds[i], out, i)) for i in (0, 1)]
                        [t.start() for t in th]
                        [t.join() for t in th]
                    wall = time.perf_counter() - t0
                cs = clk.summary().get(0) or {}
                note(f"{arm}{rep}", wall, out,
                     {"aiclk": {k: cs.get(k) for k in ("median", "min", "max", "n")}})

    res = {}
    for arm in ("seq", "par"):
        w = [r["wall_s"] for r in rows if r["tag"].startswith(arm)]
        if w:
            res[arm] = {"wall_median_s": round(statistics.median(w), 4),
                        "per_fold_s": round(statistics.median(w) / 2, 4), "n": len(w)}
    if "seq" in res and "par" in res:
        res["speedup"] = round(res["seq"]["wall_median_s"] / res["par"]["wall_median_s"], 4)
    print(f"=== DUOFOLD {a.model} fast={a.fast}: {json.dumps(res)} ===", flush=True)

    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({
        "model": a.model, "fast": a.fast, "size": a.size, "target": a.target,
        "host": os.uname().nodename, "card": os.environ.get("TT_VISIBLE_DEVICES"),
        "build_err": build_err, "rows": rows, "summary": res,
    }, indent=1))
    print(f"Wrote {a.out}", flush=True)


if __name__ == "__main__":
    main()
