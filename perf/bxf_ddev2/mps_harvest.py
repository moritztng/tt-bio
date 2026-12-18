import json
import os
import sys
from collections import defaultdict
from statistics import median

root = sys.argv[1]
rows = defaultdict(list)
clk = defaultdict(list)
errs = defaultdict(int)
status = {}

for fn in sorted(os.listdir(root)):
    if not fn.endswith(".log"):
        continue
    path = os.path.join(root, fn)
    tag = fn[:-4]
    last = ""
    for line in open(path, errors="replace"):
        line = line.strip()
        if line.startswith("=== END"):
            last = line
        if not line.startswith('{"ev": "rep"'):
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get("err"):
            errs[tag] += 1
            continue
        if d.get("kind") != "warm":
            continue
        rows[tag].append(d["fold_s"])
        a = next(iter(d["aiclk"].values()))
        clk[tag].append((a["median"], a["min"]))
    status[tag] = last

print("%-34s %5s %9s %9s %9s  %s" % ("leg", "warm", "s/fold", "s/sample", "aiclk", "end"))
summary = {}
for tag in sorted(set(list(rows) + list(errs) + list(status))):
    v = rows.get(tag, [])
    w = tag.split("_")[0][1:]
    try:
        width = int(w)
    except ValueError:
        width = 1
    if v:
        m = median(v)
        cm = median([c[0] for c in clk[tag]])
        cn = min([c[1] for c in clk[tag]])
        summary[tag] = m
        print("%-34s %5d %9.2f %9.3f %5d/%4d  %s" % (tag, len(v), m, m / width, cm, cn, status.get(tag, "")[:40]))
    else:
        print("%-34s %5d %9s %9s %10s  err=%d %s" % (tag, 0, "-", "-", "-", errs.get(tag, 0), status.get(tag, "")[:40]))

# pair mps16 vs mpsdef per chip per arm
print("\nin-chip pairs (same chip, same arm, mps lifted vs shipped):")
by = defaultdict(dict)
for tag, m in summary.items():
    parts = tag.split("_")  # wW mpsX arm cN suffix
    width, mps, arm, chip = parts[0], parts[1][3:], parts[2], parts[3]
    by[(width, arm, chip)][mps] = m
for k in sorted(by):
    d = by[k]
    if "def" in d:
        for other in sorted(d):
            if other == "def":
                continue
            print("  %s %s %s: mps=def %.2f s -> mps=%s %.2f s  = %.4fx" % (
                k[0], k[1], k[2], d["def"], other, d[other], d["def"] / d[other]))
    else:
        print("  %s %s %s: %s" % (k[0], k[1], k[2], {a: round(b, 2) for a, b in d.items()}))
