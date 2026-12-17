import json,statistics,random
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
def boot(v,n=20000,seed=0):
    rng=random.Random(seed); mu=statistics.mean(v)
    s=sorted(statistics.mean(rng.choices(v,k=len(v))) for _ in range(n))
    return mu,s[int(.025*n)],s[int(.975*n)]
per={}; basemed={}
for p in sorted({k[1] for k in folds}):
    if p=="l512": continue
    d=[];b=[]
    for s in sorted({k[2] for k in folds if k[1]==p}):
        a=folds.get(("n0",p,s)); t=folds.get(("m6",p,s))
        if a and t: d.append(t["irmsd"]-a["irmsd"]); b.append(a["irmsd"])
    if d: per[p]=statistics.mean(d); basemed[p]=statistics.median(b)
print("ALL %d: %+.4f [%+.4f, %+.4f]"%((len(per),)+boot(list(per.values()))))
for cut in (5.0,10.0):
    keep=[p for p in per if basemed[p]<cut]
    print("base irmsd < %.0f A, n=%d (%s): %+.4f [%+.4f, %+.4f]"%((cut,len(keep),",".join(sorted(keep)))+boot([per[p] for p in keep])))
print("leave-one-out (drop p -> CI):")
for p in sorted(per):
    v=[per[q] for q in per if q!=p]; mu,lo,hi=boot(v)
    print("  -%s: %+.4f [%+.4f, %+.4f] %s"%(p,mu,lo,hi,"excl 0" if lo>0 else "spans 0"))
