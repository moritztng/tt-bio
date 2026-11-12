"""Inter-residue bond-length error (O3'-P, C-N) binned by distance from the model centroid, per arm.

A bf16 encoding of absolute atom positions gives an error that grows with radius; arithmetic noise inside the
network does not. Usage: python -I bond_radial.py CASE [CASE ...] (reads the quality arms under ~/conf/opendde-v2/quality).
"""
import gemmi, numpy as np, glob, sys
Q="/home/ttuser/conf/opendde-v2/quality"
def pairs(p):
    st=gemmi.read_structure(p); st.setup_entities()
    ns=gemmi.NeighborSearch(st[0],st.cell,3).populate()
    xyz=np.array([a.pos.tolist() for ch in st[0] for r in ch for a in r]); c=xyz.mean(0)
    out=[]
    for ch in st[0]:
        res=list(ch)
        for i,r in enumerate(res):
            names=[a.name for a in r]
            for k in ("O3'","C"):
                if k in names and i+1<len(res):
                    n2="P" if k=="O3'" else "N"
                    if n2 in [a.name for a in res[i+1]]:
                        a,b=r[k][0].pos,res[i+1][n2][0].pos
                        m=np.array([(a.x+b.x)/2,(a.y+b.y)/2,(a.z+b.z)/2])
                        out.append((np.linalg.norm(m-c),a.dist(b),1.607 if k=="O3'" else 1.329))
    return np.array(out)
for arm,base in (("gpu",f"{Q}/interim_arms/gpu"),("wh",f"{Q}/wh-copy/ttB_wh/opendde_v2_results_*"),("bh",f"{Q}/ttB_bh/opendde_v2_results_*")):
    fs=[]
    for case in sys.argv[1:]: fs+=glob.glob(f"{base}/{case}/seed_*/predictions/{case}_sample_*.cif")
    if not fs: continue
    D=np.concatenate([pairs(f) for f in fs]); err=D[:,1]-D[:,2]
    edges=[0,10,20,30,40,60,80,120]; row=[]
    for lo,hi in zip(edges,edges[1:]):
        m=(D[:,0]>=lo)&(D[:,0]<hi)
        if m.sum()>20: row.append("%d-%dA rms %.3f n%d"%(lo,hi,np.sqrt((err[m]**2).mean()),m.sum()))
    print(arm,len(fs),"files |"," | ".join(row))
