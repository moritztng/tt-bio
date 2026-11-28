# python3 arb.py telem.tsv: which firmware throttler arbiter holds AICLK below 1300 per chip, from a 10 Hz ARC poll (chs poll.py columns)
import sys,collections,statistics as st
f=sys.argv[1]; S=collections.defaultdict(list)
for l in open(f):
    x=l.rstrip("\n").split("\t")
    if not l[0].isdigit() or len(x)!=12: continue
    S[x[1]].append([float(x[0])]+[int(v) for v in x[2:]])
# cols: t aiclk mV tdp tdc pin arbmin arbmax ppm gddr asic
for c,r in sorted(S.items()):
    busy=[x for x in r if x[3]>=60]
    if len(busy)<100: print("chip",c,"busy n",len(busy)); continue
    low=[x for x in busy if x[1]<1300]
    arb=collections.Counter(x[7]>>16 for x in low)
    print(f"chip {c} busy n={len(busy)} aiclk med {st.median(x[1] for x in busy)} <1300 {len(low)/len(busy):.2f} limiting arb {dict(arb)}")
    for a in arb:
        g=[x for x in low if x[7]>>16==a]
        q=lambda k:(st.median(x[k] for x in g))
        print(f"   arb {a}: n={len(g)} aiclk med {q(1)} tdp med {q(3)} tdc med {q(4)} gddr med {q(9)} asic {q(10)/65536:.0f} mV {q(2)} pin {q(5)}")
    # tdp-limited regulation: aiclk vs tdp bands when arb 1 limits
    for lo in range(60,260,20):
        g=[x for x in busy if lo<=x[3]<lo+20]
        if len(g)>50: print(f"   tdp {lo}-{lo+20}: n={len(g)} aiclk med {st.median(x[1] for x in g)} arbmax-freq med {st.median(x[7]&0xffff for x in g)} arb1-limited {sum((x[7]>>16)==1 and (x[7]&0xffff)<1350 for x in g)/len(g):.2f} gddr {st.median(x[9] for x in g)}")
    hi=[x for x in busy if x[1]>=1340]
    print(f"   at >=1340: n={len(hi)} tdp med {st.median(x[3] for x in hi) if hi else 0} p90 {sorted(x[3] for x in hi)[len(hi)*9//10] if hi else 0}")
