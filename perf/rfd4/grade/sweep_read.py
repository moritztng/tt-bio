import glob,os,re,math,sys
# rfn-grade2: read a sweep_bh.sh out dir: each shape has width measure designs, every coord finite, CA count = tokens.
# usage: python3 sweep_read.py <out dir>
root=os.path.expanduser(sys.argv[1])
bad=0;tot=0
for d in sorted(glob.glob(root+'/sw-*')):
    if d.endswith('.log'): continue
    m=re.match(r'sw-(\d+)b(\d+)(f?)$',os.path.basename(d)); t,w=int(m[1]),int(m[2])
    cifs=sorted(glob.glob(d+'/b*/measure-*/*_d*.cif'))
    issues=[]
    if len(cifs)!=w: issues.append(f'{len(cifs)} measure cifs for width {w}')
    for c in cifs:
        cas={};nonfin=0;natom=0
        hdr=[];
        for L in open(c):
            if L.startswith('_atom_site.'): hdr.append(L.strip()[11:])
            elif L.startswith(('ATOM','HETATM')):
                f=L.split(); r=dict(zip(hdr,f)); natom+=1
                xyz=[float(r[k]) for k in ('Cartn_x','Cartn_y','Cartn_z')]
                if not all(math.isfinite(v) and abs(v)<1e4 for v in xyz): nonfin+=1
                if r.get('label_atom_id')=='CA': cas[r.get('label_asym_id')]=cas.get(r.get('label_asym_id'),0)+1
        tot+=1
        if nonfin or not cas or sum(cas.values())!=t: issues.append(f'{os.path.basename(c)} nonfinite={nonfin} CA={cas}')
    if issues: bad+=1
    print(os.path.basename(d),len(cifs),'OK' if not issues else issues[:3])
print('designs',tot,'shapes bad',bad)
