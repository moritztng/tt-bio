import json,collections,sys
d=json.load(open(sys.argv[1])); bp=d["by_program"]
R=collections.defaultdict(lambda:[0,0,0,0])
for p in bp:
    r=R[p["region"]]; r[0]+=p["us_per_rep"]; r[1]+=p["floor_us_per_call"]*p["calls_per_rep"]; r[2]+=p["calls_per_rep"]
    r[3]+=max(0,p["us_per_call"]-max(p["floor_us_per_call"],6.0))*p["calls_per_rep"]
T=[0,0,0,0]
for k,v in R.items():
    print(f"{k:10s} dev {v[0]/1e3:6.3f} ms floor {v[1]/1e3:6.3f} ms progs {v[2]:5.0f} above(max(floor,6us)) {v[3]/1e3:6.3f} ms")
    for i in range(4): T[i]+=v[i]
print("total dev %.3f floor %.3f progs %d above %.3f" % (T[0]/1e3,T[1]/1e3,T[2],T[3]/1e3))
small=[p for p in bp if p["us_per_call"]<12]; print("programs <12us: %.3f ms, %d programs" % (sum(p["us_per_rep"] for p in small)/1e3, sum(p["calls_per_rep"] for p in small)))
for p in sorted(bp,key=lambda p:-(p["us_per_call"]-p["floor_us_per_call"])*p["calls_per_rep"])[:14]:
    print("  %-9s %-26s c=%3d %-6s %-16s %7.2fus x%3.0f floor %6.2f dram %6.0fKB l1 %6.0fKB" % (p["region"],p["op"][:26],p["cores"],p["fid"],p["shape"],p["us_per_call"],p["calls_per_rep"],p["floor_us_per_call"],p["dram_kb_per_call"],p["l1_kb_per_call"]))
