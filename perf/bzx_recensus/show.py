import json, sys
d = json.load(open(sys.argv[1]))
for f in d["folds"]:
    print(f["arm"], f["wall_s"], f["main_thread_cpu_s"], f["aiclk"]["median"], f.get("ttnn_calls"))
for arm in sys.argv[2:]:
    f = [x for x in d["folds"] if x["arm"] == arm][0]
    print("==", arm)
    for k, v in sorted(f["phases"].items(), key=lambda kv: -kv[1]["s"]):
        print(f"{k:55s} s={v['s']:7.3f} cpu={v['cpu_s']:6.3f} n={v['n']:5d} top={v['top_s']:6.3f} calls={v['calls']}")
print("missing", d.get("missing"))
