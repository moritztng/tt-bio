#!/usr/bin/env python3
"""Mixed-shape stream vs fresh process: every stream fold's coords digest and confidence must equal the fresh fold's.
Usage: compare.py RUN   (RUN/stream/bench.jsonl, RUN/ref/<input>/bench.jsonl from mixed.sh)"""
import json, sys
from pathlib import Path

run = Path(sys.argv[1])
rows = lambda p: [json.loads(l) for l in p.read_text().splitlines() if '"ev": "rep"' in l]
ref = {r["input"]: r for p in sorted((run / "ref").glob("*/bench.jsonl")) for r in rows(p)}
bad = 0
for i, r in enumerate(rows(run / "stream" / "bench.jsonl")):
    f = ref.get(r["input"])
    same = bool(f) and r["digest"] == f["digest"] and r["conf"] == f["conf"] and not r["err"] and not f["err"]
    bad += not same
    print(f"{i:2d} {r['input']:5s} stream {r['digest']} fresh {f and f['digest']} programs {r.get('programs')} "
          f"fold {r['fold_s'] and round(r['fold_s'], 1)} s {'SAME' if same else 'DIFF'}{' err' if r['err'] else ''}")
n = len(rows(run / "stream" / "bench.jsonl"))
print(f"{n - bad}/{n} stream folds identical to a fresh process; refs {len(ref)}")
sys.exit(1 if bad or n == 0 else 0)
