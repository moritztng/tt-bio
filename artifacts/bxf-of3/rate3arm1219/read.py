import json,glob,statistics as st
d='/home/ttuser/bxf/artifacts/rate3arm1219'
for lane,mode in (('c0','fast'),('c19','normal')):
    R={};D={}
    for a in 'A1 A2 B1 B2 C1 C2'.split():
        j=json.load(open(f'{d}/{lane}-{mode}-{a}.json'))
        R[a]=j['rate_s']; D[a]={f['job']:f['atoms'] for f in j['folds']}
        ck=j['aiclk']; print(lane,mode,a,j['sha'],j['rate_s'],'aiclk med/min/max/n',ck['median'],ck['min'],ck['max'],ck['n'],'attempts',{f['attempts'] for f in j['folds']},'order',[f['job'][:4] for f in j['folds']])
    m=lambda k:(R[k+'1']+R[k+'2'])/2
    A,B,C=m('A'),m('B'),m('C')
    print(f'{mode}: A {A:.3f} B {B:.3f} C {C:.3f}  A/B {A/B:.3f}x  A/C {A/C:.3f}x  B/C {B/C:.3f}x  bar A/1.5 {A/1.5:.3f}  C gap to bar {C/(A/1.5):.3f}x')
    print(' digests B1==B2==C1==C2:',all(D['B1'][t]==D[x][t] for x in ('B2','C1','C2') for t in D['B1']), ' A1==A2:',D['A1']==D['A2'], ' A==B:',D['A1']==D['B1'])
