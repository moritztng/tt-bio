# python3 clock.py T0 T1 CHIP NFOLDS [dump]: clock cost and power bands of a warm stream from qb2 cardtel (~2 s), card-free
import sys, datetime as dt, statistics as st, os
def ep(s): return dt.datetime.strptime(s,"%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc).timestamp()
t0,t1=ep(sys.argv[1]),ep(sys.argv[2]); c=int(sys.argv[3]); n=int(sys.argv[4]); dump=len(sys.argv)>5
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
    try: R.append((e,int(p[o+2]),int(p[o+8])/1e6,int(p[o+6]),int(p[o+5])/1000))
    except: pass
T=t1-t0; dtm=T/len(R)
print(f"window {T:.0f} s, {len(R)} samples, {T/n:.1f} s a fold")
for e_ in (1.0,0.72,0.5):
    eq=sum((r[1]/1350)**e_ for r in R)*dtm/n
    print(f"  elasticity {e_}: 1350-equivalent {eq:.1f} s a fold, clock cost {T/n-eq:.1f} s")
idle=[r for r in R if r[2]<75]; print(f"  chip power < 75 W: {len(idle)*dtm/n:.1f} s a fold (clock med {st.median(r[1] for r in idle) if idle else 0})")
for lo_,hi_ in ((0,60),(60,75),(75,90),(90,110),(110,130),(130,150),(150,400)):
    g=[r for r in R if lo_<=r[2]<hi_]
    if g: print(f"  W {lo_:3d}-{hi_:3d}: {len(g)*dtm/n:6.1f} s a fold, clock med {st.median(r[1] for r in g):.0f}, mV {st.median(r[3] for r in g):.0f}")
for lo_,hi_ in ((800,1100),(1100,1180),(1180,1230),(1230,1300),(1300,1340),(1340,1351)):
    g=[r for r in R if lo_<=r[1]<hi_]
    if g: print(f"  clk {lo_}-{hi_}: {len(g)*dtm/n:6.1f} s a fold, W mean {st.mean(r[2] for r in g):.0f}, mV {st.median(r[3] for r in g):.0f}, T {st.mean(r[4] for r in g):.0f}")
print(f"  mean W {st.mean(r[2] for r in R):.0f}, mean clock {st.mean(r[1] for r in R):.0f}, median {st.median(r[1] for r in R)}")
if dump:
    print(" ".join(f"{r[1]}/{r[2]:.0f}" for r in R))
