import json,os
d='/home/ttuser/bxf/artifacts/pwapad1219b'
for lane,mode in (('c0','fast'),('c19','normal')):
    R={};D={}
    for a in 'W U1 P1 P2 U2'.split():
        f=f'{d}/{lane}-{mode}-{a}.json'
        if not os.path.exists(f): print(mode,a,'missing'); continue
        j=json.load(open(f)); R[a]=j['rate_s']; D[a]={x['job']:x['atoms'] for x in j['folds']}
        print(mode,a,j['sha'],j['rate_s'],'aiclk',j['aiclk']['median'],'att',{x['attempts'] for x in j['folds']},'rt',[x['runtime_s'] for x in j['folds']])
    if all(k in R for k in ('U1','U2','P1','P2')):
        U=(R['U1']+R['U2'])/2; P=(R['P1']+R['P2'])/2
        print(f'{mode}: U {U:.3f} P(mean) {P:.3f} U/P {U/P:.3f}x | P2 only {R["P2"]:.3f} U/P2 {U/R["P2"]:.3f}x; digests all equal: {all(D[x]==D["U1"] for x in D)}')
