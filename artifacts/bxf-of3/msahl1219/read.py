import json
d='/home/ttuser/bxf/artifacts/msahl1219'
for lane,mode,A in (('c0','fast',14.527),('c19','normal',15.099)):
    R={};D={}
    for a in 'S1 X1 X2 S2'.split():
        j=json.load(open(f'{d}/{lane}-{mode}-{a}.json')); R[a]=j['rate_s']; D[a]={f['job']:f['atoms'] for f in j['folds']}
        print(lane,mode,a,j['rate_s'],'aiclk',j['aiclk']['median'],'att',{f['attempts'] for f in j['folds']})
    S=(R['S1']+R['S2'])/2; X=(R['X1']+R['X2'])/2
    print(f'{mode}: S {S:.3f} X {X:.3f} S/X {S/X:.3f}x delta {X-S:+.3f}; A/X {A/X:.3f}x vs 1.5 bar {A/1.5:.3f}; digests S==X all: {all(D[x]==D["S1"] for x in D)}')
