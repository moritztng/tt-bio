import json, glob, os, statistics as st
O='/home/ttuser/bxf/artifacts/mainhl1219'
for mode, c in (('fast', 0), ('normal', 19)):
    arms = {}
    for f in sorted(glob.glob(f'{O}/{mode}/c{c}-{mode}-*.json')):
        tag = os.path.basename(f).split('-')[-1][:-5]
        d = json.load(open(f)); arms[tag] = d
        print(mode, tag, d['sha'], 'rate', d['rate_s'], 'aiclk', d['aiclk'], 'ok', d['ok'],
              'attempts', sorted({x['attempts'] for x in d['folds']}), 'load', round(d['loadavg'], 1))
    m = lambda p: st.mean(arms[t]['rate_s'] for t in arms if t[0] == p and t != 'W')
    A, M, X = m('A'), m('M'), m('X')
    print(f'{mode}: A {A:.3f} M {M:.3f} X {X:.3f} s/fold  A/M {A/M:.3f}x  A/X {A/X:.3f}x  M/X {M/X:.3f}x  bar(A/1.5) {A/1.5:.3f}')
    dg = lambda t: {x['job']: x['atoms'] for x in arms[t]['folds']}
    tags = [t for t in arms if t != 'W']
    for p in 'AMX':
        ts = [t for t in tags if t[0] == p]
        print(' ', p, 'digests equal across replicates:', all(dg(t) == dg(ts[0]) for t in ts))
    print('  M == X per target:', dg('M1') == dg('X1'), ' A == M per target:', dg('A1') == dg('M1'))
    if dg('A1') != dg('M1'):
        print('  A vs M differing targets:', [j for j in dg('A1') if dg('A1')[j] != dg('M1').get(j)])
