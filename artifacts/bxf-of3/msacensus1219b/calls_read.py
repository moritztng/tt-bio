import json
for mode in ("fast","normal"):
    try: j=json.load(open(f"/home/ttuser/bxf/artifacts/msacensus1219b/{mode}.json"))
    except Exception as e: print(mode,"not ready"); continue
    P={p["tag"]:p for p in j["passes"]}
    if "p2" not in P: print(mode,"passes",list(P)); continue
    print("==",mode,P["p2"]["aiclk"])
    for f in P["p2"]["folds"]:
        print(" ",f["job"],f["wall_s"])
        for k,v in sorted(f["stages"].items()):
            if "calls" in v and ("pwa" in k or "msa_module" in k or "b0" in k): print("    %-22s %s"%(k,v["calls"]))
