import json,statistics
from pathlib import Path
cache=json.load(open("spd-data/grade_cache.json"))
folds={}
for f in Path("run4").rglob("bench.jsonl"):
    for line in f.read_text().splitlines():
        r=json.loads(line)
        if r.get("ev")!="rep" or r["arm"] not in ("n0","m6"): continue
        if r["err"] or not r["finite"] or not r.get("samples_conf"): continue
        sd=Path(r["struct_dir"]); sd=sd if sd.exists() else f.parent/sd.name
        c0=str(sd/(r["input"]+".cif"))
        if c0 in cache: folds[(r["arm"],r["input"],r["seed"])]=cache[c0]
tot=[]
for p in sorted({k[1] for k in folds}):
    if p=="l512": continue
    ds=[]
    for s in sorted({k[2] for k in folds if k[1]==p}):
        a=folds.get(("n0",p,s)); b=folds.get(("m6",p,s))
        if a and b and a.get("irmsd") is not None and b.get("irmsd") is not None:
            ds.append((s,b["irmsd"]-a["irmsd"],a["irmsd"],b["irmsd"]))
    if not ds: continue
    m=statistics.mean(d[1] for d in ds); tot.append(m)
    print(p, "mean %+.3f "%m + "  ".join("%s:%+.2f(%.2f->%.2f)"%(s,d,x,y) for s,d,x,y in ds))
print("overall mean of per-complex means %+.4f"%statistics.mean(tot))
