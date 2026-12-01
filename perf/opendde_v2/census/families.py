"""OpenDDE v2 census: perf/spd_census/analyze.py's per-signature rows reduced to the campaign's op families, beside the
unprofiled warm wall of the same arm, so host time = warm wall - device kernel time (the profiler slows the host, not
the kernels). Also the engine's served/declined counters (census.py `stats`) and the top signatures per family.

usage: families.py OUT_JSON ARM=PREFIX:CENSUS_DIR:WARM_RUNS_JSONL [...]
  PREFIX is analyze.py's OUT_PREFIX (reads PREFIX_summary.json, PREFIX_rows.json)."""
import collections, json, statistics, sys
from pathlib import Path

FAM = ("trimul", "tri-attn", "pair transition", "diffusion transformer", "confidence", "other")


def family(r):
    if r["phase"] == "confidence":
        return "confidence"
    if r["phase"] == "diffusion":
        return "diffusion transformer"
    c = r["cls"]
    if "triangle multiplication" in c:
        return "trimul"
    if "triangle attention" in c:
        return "tri-attn"
    if c == "transitions":
        return "pair transition"
    return "other"


def warm(path):
    rs = [json.loads(l[l.index("{"):]) for l in open(path) if l.lstrip().startswith("{") and '"kind": "warm"' in l]
    return dict(walls=[r["wall_s"] for r in rs], wall_s=statistics.median(r["wall_s"] for r in rs) if rs else None,
                aiclk=[r.get("aiclk_mhz") for r in rs], aiclk_min=[r.get("aiclk_min_mhz") for r in rs],
                plddt=[(r.get("per_chip") or [{}])[0].get("plddt") for r in rs], sha=rs[0]["sha"] if rs else None,
                tree_dirty=rs[0].get("tree_dirty") if rs else None)


out = {}
for spec in sys.argv[2:]:
    arm, rest = spec.split("=", 1)
    prefix, cdir, runs = rest.split(":")
    s = json.load(open(f"{prefix}_summary.json"))
    rows = json.load(open(f"{prefix}_rows.json"))
    fam, top = collections.Counter(), collections.defaultdict(list)
    for r in rows:
        f = family(r)
        fam[f] += r["s"]
        top[f].append(r)
    ev = [json.loads(l) for l in open(Path(cdir) / "census.jsonl")]
    stats = next((e["stats"] for e in ev if e.get("ev") == "stats"), {})
    w = warm(runs) if Path(runs).exists() else {}
    dev = s["device_kernel_s"]
    syncs = sum(r.get("calls", 0) for r in rows if any(k in r["op"] for k in ("from_device", "to_torch", "synchronize")))
    out[arm] = dict(warm=w, profiled_wall_s=s["wall_s"], device_kernel_s=round(dev, 2),
                    device_idle_gap_s=round(s["device_idle_gap_s"], 2), aiclk_profiled=s["aiclk"],
                    host_s=round(w["wall_s"] - dev, 2) if w.get("wall_s") else None,
                    device_s_by_family={f: round(fam[f], 2) for f in FAM}, device_to_host_reads=syncs,
                    bound=s["bound"], classes={k: round(v["s"], 2) for k, v in s["classes"].items()},
                    phases={k: round(v["s"], 2) for k, v in s["phases"].items()}, stats=stats,
                    top={f: [dict(op=r["op"], site=r["site"], s=round(r["s"], 3), calls=r.get("calls"), us=r.get("us"),
                                  roof=r.get("roof"), bound=r.get("bound"), shapes=r.get("shapes"))
                             for r in sorted(top[f], key=lambda r: -r["s"])[:8]] for f in FAM})
json.dump(out, open(sys.argv[1], "w"), indent=1, default=str)
for arm, d in out.items():
    print(arm, d["warm"].get("wall_s"), d["device_kernel_s"], d["host_s"], d["device_s_by_family"])
