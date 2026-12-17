#!/usr/bin/env python3
"""bzx-recensus report: turn perf/bzx_recensus/out/*.json into the RECENSUS.md tables.

  python3 perf/bzx_recensus/report.py [out_dir]

Prints markdown: admitted walls (median, spread, AICLK during the folds, loadavg, CIF digest), the
instrument-free trunk/diffusion/rest split from the two ablations, and the synced phase split from the
census folds next to the first census (CENSUS.md, c0cdb0197) so the two are comparable.
"""
import json, statistics, sys
from pathlib import Path

OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parent / "out"
B2, TT = "tt_bio.boltz2:", "tt_bio.tenstorrent:"

# First census, normal, synced s (CENSUS.md "Where the fold goes"), same stage names.
OLD = {"prepare": 0.147, "embedder": 0.186, "distogram+write": 0.120, "pair assembly+recycle": 0.118,
       "TriMul": 2.894, "TriAtt": 2.105, "transitions+glue (layer residual)": 1.533, "APB": 0.311, "MSA-only": 0.203,
       "diffusion": 3.424, "confidence (minus its 8 layers)": 0.136}


def load(name):
    p = OUT / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def timed_row(label, d):
    if not d or "median_s" not in d:
        return f"| {label} | (not run) | | | | |"
    f = d["folds"]
    loads = [float(x["loadavg"][0]) for x in f]
    digests = {json.dumps(x["cif_sha256"], sort_keys=True) for x in f}
    dig = next(iter(f[0]["cif_sha256"].values())) if len(digests) == 1 else f"{len(digests)} distinct"
    pl = statistics.median(x["plddt"] for x in f if x.get("plddt") is not None)
    return (f"| {label} | **{d['median_s']:.3f}** ({len(f)}) | {d['spread_s']:.3f} | {d['aiclk_mhz']} ({d['aiclk_min']}) "
            f"| {min(loads):.1f}-{max(loads):.1f} | {dig} | {pl:.6f} |")


def phases(d, prefix="phases"):
    """Mean over the census's synced folds: key -> (s, cpu_s, calls/fold, n)."""
    fs = [f for f in (d or {}).get("folds", []) if f["arm"].startswith(prefix) and "phases" in f]
    if not fs:
        return {}, None, None
    keys = set().union(*(f["phases"] for f in fs))
    agg = {k: {m: statistics.mean(f["phases"].get(k, {}).get(m, 0) for f in fs) for m in ("s", "cpu_s", "n", "top_s")}
           for k in keys}
    cnt = next((f for f in d["folds"] if f["arm"] == "count"), {})
    for k, v in agg.items():
        v["calls"] = cnt.get("phases", {}).get(k, {}).get("calls")
    synced = statistics.mean(f["wall_s"] for f in fs)
    plain = [f["wall_s"] for f in d["folds"] if f["arm"].startswith("plain")]
    return agg, synced, (statistics.median(plain) if plain else None)


def g(agg, *names, diff=False):
    """Sum the hooks named; trunk rows skip the eager diffusion calls (keys under diff/) unless diff=True."""
    s = c = 0.0
    calls = 0
    for n in names:
        for k, v in agg.items():
            if k.startswith("diff/") and not diff and not n.startswith("diff/"):
                continue
            if k.split(":")[-1] == n or k == n:
                s += v["s"]; c += v["cpu_s"]; calls += v.get("calls") or 0
    return s, c, calls


def split(agg):
    """Same named rows as CENSUS.md. Stage hooks nest (PairformerLayer contains TriMul ...), so each row is
    taken from the innermost hook that owns it and the remainder rows are differences."""
    r = {}
    r["prepare"] = g(agg, "state.prepare")
    r["embedder"] = g(agg, "InputEmbedder.forward")
    r["distogram+write"] = tuple(a + b for a, b in zip(g(agg, "DistogramModule.forward"), g(agg, "write_result")))
    r["pair assembly+recycle"] = tuple(a + b for a, b in zip(g(agg, "PairAssemblyDevice.__call__"),
                                                              g(agg, "TrunkRecycle.__call__")))
    r["TriMul"] = g(agg, "TriangleMultiplication.__call__")
    r["TriAtt"] = g(agg, "TriangleAttention.__call__")
    r["APB"] = g(agg, "AttentionPairBias.__call__")
    # The raw Transition hook (840 calls) overlaps other rows, so, as CENSUS.md did, transitions + layer glue is
    # the PairformerLayer residual after TriMul, TriAtt and APB.
    pl = g(agg, "PairformerLayer.__call__")
    r["transitions+glue (layer residual)"] = tuple(p - a - b - c for p, a, b, c in
                                                  zip(pl, r["TriMul"], r["TriAtt"], r["APB"]))
    r["_transition_hook_raw"] = g(agg, "Transition.__call__")
    msa = g(agg, "MSAModule.forward", "MSA.__call__")
    opm, pwa = g(agg, "OuterProductMean.__call__"), g(agg, "PairWeightedAveraging.__call__")
    r["MSA-only"] = (opm[0] + pwa[0], opm[1] + pwa[1], opm[2] + pwa[2])
    r["_msa_module"] = msa
    r["diffusion"] = g(agg, "AtomDiffusion.sample")
    r["diffusion/dit_token"] = g(agg, "diff/dit/token")
    r["diffusion/dit_atom"] = tuple(a + b for a, b in zip(g(agg, "diff/dit/atom_enc"), g(agg, "diff/dit/atom_dec")))
    r["diffusion/module"] = g(agg, f"diff/{TT}DiffusionModule.forward")
    r["diffusion/eager trunk-style ops"] = tuple(a + b for a, b in zip(g(agg, "diff/" + TT + "Transition.__call__"),
                                                                      g(agg, "diff/" + TT + "AttentionPairBias.__call__")))
    r["diffusion cond"] = tuple(a + b + c for a, b, c in zip(g(agg, "DiffusionConditioning.forward"),
                                                             g(agg, "PairConditioningDevice.__call__"),
                                                             g(agg, "AtomPairDevice.__call__")))
    # ConfidenceModule wraps 8 pairformer layers whose TriMul/TriAtt/transition time already sits in the trunk
    # rows (as in CENSUS.md); the row here is the rest. Layer cost split evenly over all layer calls.
    conf, pl = g(agg, "ConfidenceModule.forward"), g(agg, "PairformerLayer.__call__")
    n_pl = next((v["n"] for k, v in agg.items() if k.endswith("PairformerLayer.__call__") and not k.startswith("diff/")), 0)
    share = 8 / n_pl if n_pl else 0
    r["confidence (minus its 8 layers)"] = (conf[0] - share * pl[0], conf[1] - share * pl[1], conf[2] - share * pl[2])
    r["_confidence_total"] = conf
    r["_predict"] = g(agg, "Boltz2.predict_step")
    r["_pairformer_layer"] = g(agg, "PairformerLayer.__call__")
    return r


def main():
    tn, tf = load("timed_normal"), load("timed_fast")
    print("## Walls (xmodel_ab, warm, instrument off)")
    print("| arm | median s (n) | spread s | AICLK median (min) MHz | loadavg | CIF digest | plDDT |")
    print("|---|---|---|---|---|---|---|")
    for lab, d in (("normal", tn), ("--fast", tf), ("normal, 0 recycles (ablation)", load("abl_rec0")),
                   ("normal, 100 steps (ablation)", load("abl_steps100"))):
        print(timed_row(lab, d))
    r0, s1 = load("abl_rec0"), load("abl_steps100")
    if tn and r0 and s1 and "median_s" in r0 and "median_s" in s1:
        T, R0, S = tn["median_s"], r0["median_s"], s1["median_s"]
        trunk1 = (T - R0) / tn.get("recycling_steps", 3)
        step = (T - S) / (tn.get("sampling_steps", 200) / 2)
        print(f"\nAblation split: one trunk pass {trunk1:.3f} s, {tn.get('recycling_steps', 3) + 1} passes "
              f"{trunk1 * (tn.get('recycling_steps', 3) + 1):.3f} s; one diffusion step {step * 1000:.2f} ms, "
              f"{tn.get('sampling_steps', 200)} steps {step * tn.get('sampling_steps', 200):.3f} s; rest "
              f"{T - trunk1 * (tn.get('recycling_steps', 3) + 1) - step * tn.get('sampling_steps', 200):.3f} s")
    for lab, name, td in (("normal", "census_normal", tn), ("--fast", "census_fast", tf),
                          ("normal untraced", "notrace_normal", None)):
        d = load(name)
        agg, synced, plain = phases(d)
        if agg and td and "median_s" in td:
            plain = td["median_s"]          # scale the synced split to the admitted wall of the same mode
        if not agg:
            print(f"\n## Phases {lab}: (not run)")
            continue
        r = split(agg)
        named = sum(v[0] for k, v in r.items() if not k.startswith("_") and "/" not in k.replace("+glue (layer residual)", ""))
        print(f"\n## Phases {lab}: synced fold {synced:.3f} s, scaled to {plain:.3f} s, scale {plain / synced:.3f}; "
              f"named {named:.3f} s = {100 * named / synced:.0f} % of synced; missing hooks {d.get('missing')}")
        print("| phase | synced s | scaled s | issue CPU s | ttnn calls | census s (c0cdb0197) |")
        print("|---|---|---|---|---|---|")
        for k, (s, c, calls) in r.items():
            print(f"| {k} | {s:.3f} | {s * plain / synced:.3f} | {c:.3f} | {calls or ''} | {OLD.get(k, '')} |")
        cnt = next((f for f in d["folds"] if f["arm"] == "count"), {})
        print(f"ttnn calls per fold: {cnt.get('ttnn_calls')}; plain main-thread CPU "
              f"{statistics.median(f['main_thread_cpu_s'] for f in d['folds'] if f['arm'].startswith('plain')):.3f} s; "
              f"AICLK {[f['aiclk']['median'] for f in d['folds']]}; load {[f['loadavg'][0] for f in d['folds']]}")


if __name__ == "__main__":
    main()
