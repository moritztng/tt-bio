# python3 idle.py START_ISO CHIP end_s,end_s,... [W]: per-fold seconds the chip sits at idle power (head, body, tail) and trunk/sampler clock, from qb2 cardtel
import sys, datetime as dt, statistics as st, os
def ep(s): return dt.datetime.strptime(s,"%Y-%m-%dT%H:%M:%S.%fZ").replace(tzinfo=dt.timezone.utc).timestamp()
t0=ep(sys.argv[1]); c=int(sys.argv[2]); ends=[float(x) for x in sys.argv[3].split(",")]; THR=float(sys.argv[4]) if len(sys.argv)>4 else 62
t1=t0+ends[-1]
F="/home/ttuser/qbcard/cardtel.tsv"; sz=os.path.getsize(F); f=open(F,"rb"); lo,hi=0,sz
while hi-lo>1<<20:
    mid=(lo+hi)//2; f.seek(mid); f.readline(); l=f.readline().split(b"\t")
    try: e=float(l[0])
    except: lo=mid; continue
    if e<t0: lo=mid
    else: hi=mid
f.seek(lo); f.readline(); R=[]
for l in f:
    p=l.decode("ascii","replace").split("\t")
    try: e=float(p[0])
    except: continue
    if e<t0: continue
    if e>t1: break
    o=6+17*c
    try: R.append((e-t0,int(p[o+2]),int(p[o+8])/1e6))
    except: pass
dtm=(t1-t0)/len(R); a=0; tot=dict(head=0,body=0,tail=0); n=len(ends)
for i,b in enumerate(ends):
    g=[r for r in R if a<=r[0]<b]; L=b-a
    idl=[r for r in g if r[2]<THR]
    h=sum(1 for r in idl if r[0]-a<0.06*L)*dtm; t=sum(1 for r in idl if b-r[0]<0.06*L)*dtm; m=len(idl)*dtm-h-t
    # sampler = trailing stretch at clock>=1290 majority; report clock means of first 70% and 75-97%
    tr=[r[1] for r in g if 0.05*L<r[0]-a<0.70*L]; sa=[r[1] for r in g if 0.78*L<r[0]-a<0.95*L]
    ptr=[r[2] for r in g if 0.05*L<r[0]-a<0.70*L]; psa=[r[2] for r in g if 0.78*L<r[0]-a<0.95*L]
    print(f"fold {i+1}: {L:6.1f} s | idle<{THR:.0f}W head {h:4.1f} body {m:4.1f} tail {t:4.1f} | trunk clk {st.mean(tr):.0f} W {st.mean(ptr):.0f} | sampler clk {st.mean(sa):.0f} W {st.mean(psa):.0f} | fold clk mean {st.mean(r[1] for r in g):.0f} med {st.median(r[1] for r in g):.0f}")
    tot["head"]+=h; tot["body"]+=m; tot["tail"]+=t; a=b
print("per fold mean idle: "+" ".join(f"{k} {v/n:.1f}" for k,v in tot.items()), f"| dt {dtm:.2f} s")
