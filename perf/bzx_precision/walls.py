import glob,json,sys,statistics as st
run=sys.argv[1]; arms=sys.argv[2].split(',')
d={}
for a in arms:
    try:
        for l in open(sorted(glob.glob(f'{run}/{a}/c*/bench.jsonl'))[0]):
            r=json.loads(l)
            if r.get('ev')=='rep' and r['seed']!=101: d[(a,r['input'],r['seed'])]=(r['fold_s'],next(iter(r['aiclk'].values()))['median'],next(iter(r['aiclk'].values()))['min'])
    except FileNotFoundError: pass
base=arms[0]
for a in arms[1:]:
    dl=[];rel=[];clk=[]
    for (aa,i,s),(f,c,cm) in d.items():
        if aa==a and (base,i,s) in d and not i.startswith('l512'):
            b=d[(base,i,s)][0]; dl.append(f-b); rel.append(b/f); clk.append(c)
    if dl: print(f'{a}: n={len(dl)} median delta {st.median(dl):+.2f} s/fold (5 samples), mean {st.mean(dl):+.2f}, median speedup {st.median(rel):.3f}x, AICLK median {st.median(clk)} (min of medians {min(clk)})')
    l=[(d[(a,'l512',s)][0]-d[(base,'l512',s)][0]) for s in (102,103,104) if (a,'l512',s) in d and (base,'l512',s) in d]
    if l: print(f'   l512 warm deltas {[round(x,2) for x in l]}')
bc=[v[1] for k,v in d.items() if k[0]==base]; print('base AICLK medians', min(bc), st.median(bc), max(bc))
