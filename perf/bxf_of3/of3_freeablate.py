#!/usr/bin/env python3
"""Scale-free attribution: stub a kernel family to a no-op and read the BARE fold delta.

Why this exists. `subprof.py` charges families with a synchronised timer per call and its docstring
says to read the result as a share of the instrumented fold. That reading is unsafe when call counts
differ by orders of magnitude: on the normal fold the instrument adds 10.286 s over ~1586 brackets,
and `pf.*` holds 48.4 % of the brackets while showing only 18.4 % of instrumented time, so it
absorbs overhead far out of proportion to its work. Its share is an UPPER BOUND, not a measurement.
Independently: `dit.step`'s share predicts 3.776 s but it runs inside a sampler stage the
light-touch bracket measures at 2.467 s - the share over-predicts by 53 %.

This instrument has no brackets at all. Every Pairformer block calls its triangle ops with
`add_to_input=True`, i.e. each returns `z + update`, so replacing one with `lambda z, *a, **k: z`
makes that op FREE while preserving every shape and the rest of the graph. The fold is then timed
exactly as the bare warm fold is timed. The difference IS the op's cost, with no scaling step.

Accuracy is destroyed by construction - the stub returns z unchanged. plddt is printed only as a
tripwire that the stub actually took effect (it must move). This is a timing ablation and nothing
in it may be read as an accuracy result.

    TT_VISIBLE_DEVICES=3 TT_BIO_LEASE_CARDS=3 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      python3 perf/bxf_of3/of3_freeablate.py --out out/normal.json
"""
from __future__ import annotations

import argparse, json, os, statistics, sys, time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tree", type=Path, default=None)
    ap.add_argument("--size", type=int, default=512)
    ap.add_argument("--target", default="cdk2x2")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()

    tree = (a.tree or Path(__file__).resolve().parents[2]).resolve()
    sys.path.insert(0, str(tree))
    sys.path.insert(0, str(tree / "scripts" / "gpu_vs_tt"))
    sys.path.insert(0, str(tree / "perf"))

    from tt_bio.main import (_detect_p300_devices, _find_ttnn_mesh_graph_descriptor,
                             _resolve_sampling_steps)
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd

    import ttnn, clocksample
    import tt_baseline as B
    import tt_bio.tenstorrent as T
    assert Path(T.__file__).resolve().is_relative_to(tree), f"tt_bio came from {T.__file__}"

    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fixdir = tree / "perf" / "size512" / "fixtures"
    tgt, a3m = fixdir / f"{a.target}_{a.size}.yaml", fixdir / f"{a.target}_{a.size}.a3m"
    msa_dir = tree / f".msa_xmodel_openfold3_{a.size}"
    built = B.build_fold("openfold3", msa_dir, tgt, a3m, fast=a.fast)
    one_fold, state = built[0], built[2]
    m = state.model
    dev = getattr(m, "device", None) or m.diffusion.dev
    blocks = list(m.trunk.pairformer.blocks)

    ATTRS = {
        "trimul":  ("triangle_multiplication_start", "triangle_multiplication_end"),
        "triatt":  ("triangle_attention_start", "triangle_attention_end"),
    }
    orig = {}
    for names in ATTRS.values():
        for n in names:
            orig[n] = [getattr(b, n, None) for b in blocks]

    class Free:
        """Returns the pair tensor untouched. Every site calls with add_to_input=True, so the op's
        contribution is z + update and the free form of it is z."""
        def __init__(self, real):
            self._real = real
        def __getattr__(self, k):
            return getattr(self._real, k)
        def __call__(self, z, *args, **kw):
            return z

    def set_arm(arm):
        for n, saved in orig.items():
            for b, fn in zip(blocks, saved):
                if fn is not None:
                    setattr(b, n, fn)
        n_free = 0
        for fam in ([] if arm == "control" else (list(ATTRS) if arm == "all4" else [arm])):
            for n in ATTRS[fam]:
                for b, fn in zip(blocks, orig[n]):
                    if fn is not None:
                        setattr(b, n, Free(fn)); n_free += 1
        return n_free

    def run_timed(tag):
        with clocksample.during(period=0.5) as clk:
            t0 = time.perf_counter()
            fold_s, out = one_fold()
            ttnn.synchronize_device(dev)
            wall = time.perf_counter() - t0
        sm = clk.summary()
        node = next(iter(sm.values())) if sm else {}
        plddt = out.get("plddt", out.get("complex_plddt")) if isinstance(out, dict) else None
        load = open("/proc/loadavg").read().split()[:3]
        print(f"[{tag}] wall={wall:.3f}s fold_s={fold_s:.3f}s plddt={plddt} aiclk={node} load={load}",
              flush=True)
        return {"wall_s": round(wall, 3), "fold_s": round(fold_s, 3), "plddt": plddt,
                "aiclk": node, "load": load}

    res = {"mode": "fast" if a.fast else "normal", "tree": str(tree), "reps": a.reps,
           "size": a.size, "target": a.target, "blocks": len(blocks), "arms": {}}
    run_timed("cold")

    # ARMS ARE INTERLEAVED, NOT BLOCKED. The first version of this ran each arm as a block of
    # `reps` folds, and on a box whose load fell 35 -> 28 during the run that produced an
    # IMPOSSIBLE ordering: freeing trimul alone (5.362 s) beat freeing all four (5.581 s). Freeing
    # more work cannot cost more, so the drift was larger than the effect, and every blocked delta
    # was unreadable. Round-robin instead: within one rep each arm sees the same box, so drift hits
    # all arms equally and cancels in the difference. `control` and `control2` sit first and last
    # inside each rep, so their gap measures the residual drift ACROSS one rep rather than across
    # the whole run. Re-stubbing per fold is just attribute assignment and costs nothing.
    ORDER = ("control", "all4", "trimul", "triatt", "control2")
    runs = {k: [] for k in ORDER}
    sites = {}
    for i in range(a.reps):
        for arm in ORDER:
            sites[arm] = set_arm("control" if arm == "control2" else arm)
            runs[arm].append(run_timed(f"rep{i}.{arm}"))
    for arm in ORDER:
        med = statistics.median(r["fold_s"] for r in runs[arm])
        res["arms"][arm] = {"n_free_sites": sites[arm], "median_fold_s": round(med, 4),
                            "runs": runs[arm]}
        print(f"=== {arm}: median fold {med:.4f}s over {a.reps} ({sites[arm]} sites freed)",
              flush=True)

    c1 = res["arms"]["control"]["median_fold_s"]
    c2 = res["arms"]["control2"]["median_fold_s"]
    res["control_drift_s"] = round(c2 - c1, 4)
    base = (c1 + c2) / 2.0
    res["control_mean_s"] = round(base, 4)
    for arm in ("all4", "trimul", "triatt"):
        d = base - res["arms"][arm]["median_fold_s"]
        res["arms"][arm]["cost_s"] = round(d, 4)
        res["arms"][arm]["pct_of_fold"] = round(100.0 * d / base, 2)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2))

    a4 = res["arms"]["all4"]["cost_s"]
    tm, ta = res["arms"]["trimul"]["cost_s"], res["arms"]["triatt"]["cost_s"]
    bad = [n for n, v in (("trimul", tm), ("triatt", ta)) if v > a4 + 1e-9]
    res["additivity_ok"] = not bad
    res["superadditive_gap_s"] = round(a4 - (tm + ta), 4)

    print(f"\ncontrol {base:.4f}s (drift {res['control_drift_s']:+.4f}s within a rep)")
    for arm in ("all4", "trimul", "triatt"):
        r = res["arms"][arm]
        print(f"  {arm:8s} free -> {r['median_fold_s']:.4f}s  COSTS {r['cost_s']:+.4f}s "
              f"= {r['pct_of_fold']:.2f}% of the fold")
    print(f"  all4 - (trimul + triatt) = {res['superadditive_gap_s']:+.4f}s")
    if bad:
        print(f"  NOT READABLE: {', '.join(bad)} alone 'costs' more than all four freed, which is "
              f"impossible for additive work -- noise still exceeds the effect.")
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
