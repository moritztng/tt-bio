import json, sys, statistics as st
from collections import defaultdict
for mode in ("fast", "normal"):
    try: j = json.load(open(f"/home/ttuser/bxf/artifacts/msacensus1219/{mode}.json"))
    except Exception as e: print(mode, "not ready", e); continue
    P = {p["tag"]: p for p in j["passes"]}
    if "p2" not in P: print(mode, "passes so far", list(P)); continue
    p1 = {f["job"]: f["wall_s"] for f in P["p1"]["folds"]}
    agg = defaultdict(list); kinds = set(); rows = []
    for f in P["p2"]["folds"]:
        s = f["stages"]; kinds |= set(f.get("msa_m_kind", []))
        for k, v in s.items(): agg[k].append(v["synced_s"])
        rows.append((f["job"], f["shape"].get("msa_rows"), p1[f["job"]], f["wall_s"], s.get("trunk.msa_module", {}).get("synced_s"), s.get("trunk", {}).get("synced_s")))
    print(f"== {mode} aiclk p1 {P['p1']['aiclk']} p2 {P['p2']['aiclk']} m arrives as {kinds}")
    for r in rows: print("  %-9s rows %5s p1 wall %6.3f | p2 wall %6.3f trunk %s msa_module %s" % (r[0], r[1], r[2], r[3], r[5], r[4]))
    print("  mean p1 wall %.3f  p2 wall %.3f" % (st.mean(p1.values()), st.mean(r[3] for r in rows)))
    for k in sorted(agg, key=lambda k: -st.mean(agg[k])):
        if k.startswith(("msa", "trunk", "model.fold", "sampler", "_conf", "openfold3", "input")):
            print("  %-28s mean %.3f s/fold  (n folds %d)" % (k, st.mean(agg[k]), len(agg[k])))
