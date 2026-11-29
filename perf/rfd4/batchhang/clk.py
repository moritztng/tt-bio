"""clk.py  (run on the Galaxy box)  per call of every soak cell: wall, AICLK min, and the last second the clock dipped.

A working Wormhole dips below its 1000 MHz setpoint and a stalled one sits flat at it, so the last dip in a call that
never returned is when the device stopped."""
import sys, json, glob, os
for o in sorted(glob.glob(os.path.expanduser('~/spd/rfn-batchhang/out/*/'))):
    try: node = open(o+'cell/nodes.txt').read().split()[0].split('/')[-1]
    except Exception: continue
    ev = [json.loads(l) for l in open(o+'calls.jsonl')]
    rows = []
    for l in open(o+'cell/aiclk.tsv', errors='replace'):
        p = l.split('\t')
        if len(p) >= 3 and p[1] == node:
            try: rows.append((float(p[0]), int(p[2])))
            except ValueError: pass
    hang = os.path.exists(o+'hang')
    out = []
    starts = [e for e in ev if e['ev'] == 'start']
    for s in starts:
        d = next((e for e in ev if e['ev'] == 'done' and e['phase'] == s['phase'] and e['i'] == s['i']), None)
        t1 = d['t'] if d else s['t'] + 400
        seg = [(t, c) for t, c in rows if s['t'] <= t <= t1]
        if not seg: continue
        dips = [(t, c) for t, c in seg if c < 990]
        last = dips[-1][0] - s['t'] if dips else -1
        out.append(f"{s['phase']}{s['i']}{'' if d else '(HUNG)'}: {'%.0fs'%(d['t']-s['t']) if d else '-'} min={min(c for _,c in seg)} dips={len(dips)}/{len(seg)} lastdip@{last:.1f}s")
    print(os.path.basename(o[:-1]).split('.')[0], 'HANG' if hang else 'ok', ' | '.join(out))
