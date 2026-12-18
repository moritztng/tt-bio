#!/usr/bin/env python3
"""Where the OpenFold3 page fold's wall goes, stage by stage, and which stages hold the card idle.

The replay floors (`trunk_devtime.py`) explain trunk 3.18 s + diffusion 2.35 s of the 7.37 s normal
fold. This prices the rest. One plain warm fold gives the wall; then one warm fold with every named
stage bracketed by `synchronize_device` gives, per stage:
  host_s   time until the call returns (host work + dispatch, card may still be running)
  synced_s time until the card is drained after it (the stage's serialized cost)
A stage with synced_s ~= host_s and no device work is pure critical-path host time; a stage whose
synced_s >> host_s is device-bound. Brackets only at stage edges, so the synced fold pays the lost
overlap between stages once per edge, never per op. `outside_fold_s` = whole call minus model.fold
(featurisation before, structure write + disorder after) and is host by construction.

    TT_VISIBLE_DEVICES=2 TT_BIO_LEASE_CARDS=2 TT_BIO_LEASE_HOLDER=worker:bxf-of3 \
      [TT_BIO_LEVERS=...] python3 perf/bxf_of3/fold_timeline.py [--fast] --out out.json
"""
import argparse, gc, json, os, sys, time
from pathlib import Path

TREE = Path(__file__).resolve().parents[2]
STAGES = ("input_glue", "trunk", "_gen_rollout", "sampler", "_confidence")   # instance attrs of OpenFold3
MOD_STAGES = ("build_dm_device_aux",)                                          # module functions fold() calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--reps", type=int, default=2)
    # The sampler's S axis is the same device shape a cross-target `fold_many` would run on
    # (`resolve_sample_chunk_width`), so S=1,2,4 on one target prices the batched diffusion
    # without touching the model: the trunk and the confidence head stay per target either way.
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    for p in (TREE, TREE / "scripts" / "gpu_vs_tt", TREE / "perf"):
        sys.path.insert(0, str(p))
    import clocksample
    import ttnn
    import tt_baseline as B
    import tt_bio.openfold3_fold as F
    from tt_bio.main import _detect_p300_devices, _find_ttnn_mesh_graph_descriptor, _resolve_sampling_steps
    if _detect_p300_devices() and not os.environ.get("TT_MESH_GRAPH_DESC_PATH"):
        mgd = _find_ttnn_mesh_graph_descriptor("p150_mesh_graph_descriptor.textproto")
        if mgd:
            os.environ["TT_MESH_GRAPH_DESC_PATH"] = mgd
    B.SAMPLING_STEPS = _resolve_sampling_steps(None, "openfold3")
    fx = TREE / "perf" / "size512" / "fixtures"
    one_fold = B.build_fold("openfold3", TREE / ".msa_xmodel_openfold3_512", fx / "cdk2x2_512.yaml",
                            fx / "cdk2x2_512.a3m", samples=a.samples, fast=a.fast)[0]
    one_fold()                                                    # cold: compiles
    models = [o for o in gc.get_objects() if isinstance(o, F.OpenFold3)]
    assert len(models) == 1, f"expected one OpenFold3, got {len(models)}"
    m = models[0]
    dev = m.device

    plain = []
    for _ in range(a.reps):
        t0 = time.perf_counter(); one_fold(); plain.append(time.perf_counter() - t0)

    rec, fold_box = {}, {}

    def bracket(name, fn, sync):
        def w(*args, **kw):
            if sync:
                ttnn.synchronize_device(dev)
            t0 = time.perf_counter()
            r = fn(*args, **kw)
            th = time.perf_counter() - t0
            if sync:
                ttnn.synchronize_device(dev)
            ts = time.perf_counter() - t0
            row = rec.setdefault(name, {"n": 0, "host_s": 0.0, "synced_s": 0.0})
            row["n"] += 1; row["host_s"] += th; row["synced_s"] += ts
            return r
        return w

    orig_fold = m.fold
    saved = {s: getattr(m, s) for s in STAGES}
    saved_mod = {s: getattr(F, s) for s in MOD_STAGES}
    for s in STAGES:
        setattr(m, s, bracket(s, saved[s], True))
    for s in MOD_STAGES:
        setattr(F, s, bracket(s, saved_mod[s], True))
    m.fold = bracket("model.fold", orig_fold, True)
    runs = []
    try:
        with clocksample.during(period=0.25) as clk:
            for _ in range(a.reps):
                rec.clear()
                t0 = time.perf_counter(); one_fold(); wall = time.perf_counter() - t0
                runs.append({"wall_s": round(wall, 4),
                             "stages": {k: {kk: (round(vv, 4) if isinstance(vv, float) else vv)
                                            for kk, vv in v.items()} for k, v in rec.items()}})
    finally:
        for s in STAGES:
            setattr(m, s, saved[s])
        for s in MOD_STAGES:
            setattr(F, s, saved_mod[s])
        m.fold = orig_fold
    last = runs[-1]
    st = last["stages"]
    named = sum(v["synced_s"] for k, v in st.items() if k != "model.fold")
    cs = clk.summary().get(0) or {}
    res = {"fast": a.fast, "samples": a.samples, "levers": os.environ.get("TT_BIO_LEVERS", ""),
           "plain_wall_s": [round(x, 4) for x in plain], "synced_runs": runs,
           "fold_glue_s": round(st["model.fold"]["synced_s"] - named, 4),
           "outside_fold_s": round(last["wall_s"] - st["model.fold"]["synced_s"], 4),
           "sync_cost_s": round(last["wall_s"] - min(plain), 4),
           "aiclk_median": cs.get("median"), "aiclk_min": cs.get("min"), "loadavg": os.getloadavg()[0]}
    print(json.dumps(res), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
