import json,sys,collections
# post-order records -> per-fold tree totals keyed by path under Trunk._msa
def folds(path):
    pend=[]; out=[]
    for l in open(path):
        try: j=json.loads(l)
        except Exception: continue
        if "name" not in j: continue
        d=j["depth"]; kids=[]
        while pend and pend[-1]["depth"]>d: kids.append(pend.pop())
        j["kids"]=kids[::-1]; pend.append(j)
        if d==0 and j["name"].endswith("Protenix.fold"): out.append(j); pend=[]
    return out
def walk(n,path,acc,inside):
    nm=n["name"].split(":")[1].replace(".__call__","")
    ins=inside or nm=="Trunk._msa"
    p=path+(nm,) if ins else path
    if ins:
        a=acc[p]; a[0]+=n["s"]; a[1]+=1; a[2]+=n["s"]-sum(k["s"] for k in n["kids"])
    else:
        a=acc[("TOP",nm)]; a[0]+=n["s"]; a[1]+=1; a[2]+=n["s"]-sum(k["s"] for k in n["kids"])
    for k in n["kids"]: walk(k,p,acc,ins)
for path in sys.argv[1:]:
    fs=folds(path); print("##",path,len(fs),"folds")
    for i,f in enumerate(fs):
        acc=collections.defaultdict(lambda:[0,0,0]); walk(f,(),acc,False)
        print(" fold",i,round(f["s"],2))
        for k,v in sorted(acc.items()):
            if v[0]>0.3: print("   %-70s tot %8.2f n %5d self %8.2f"%("/".join(k),v[0],v[1],v[2]))
