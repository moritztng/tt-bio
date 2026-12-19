import json
d='/home/ttuser/bxf/artifacts/msaup1219'
for lane,mode in (('c0','fast'),('c19','normal')):
    R={};D={}
    for a in 'B1 M1 M2 B2'.split():
        j=json.load(open(f'{d}/{lane}-{mode}-{a}.json')); R[a]=j['rate_s']; D[a]={f['job']:f['atoms'] for f in j['folds']}
        print(lane,mode,a,j['sha'],j['rate_s'],'aiclk',j['aiclk']['median'],j['aiclk']['min'],j['aiclk']['n'],'att',{f['attempts'] for f in j['folds']},'rt',[f['runtime_s'] for f in j['folds']])
    B=(R['B1']+R['B2'])/2; M=(R['M1']+R['M2'])/2
    print(f'{mode}: B {B:.3f} M {M:.3f} B/M {B/M:.3f}x delta {M-B:+.3f} s/fold; digests all equal: {all(D[x]==D["B1"] for x in D)}')
