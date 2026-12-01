"""Per-op table of the token DiT attention block (AttentionPairBias.__call__ .. _gate_out) from a census.py run.

usage: census_apb.py CENSUS_DIR FOLD [LO HI]   (LO..HI = tenstorrent.py line range of the block, default 13958 14800)
Device kernel time per (op, block line, caller), denoise steps only (step >= 0), seconds a fold and ms a step.
"""
import json, re, sys, collections
from pathlib import Path
import numpy as np

RUN, FOLD = Path(sys.argv[1]), sys.argv[2]
LO, HI = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (13958, 14800)
sigs = {}
for l in open(RUN / f"sig_{FOLD}.jsonl"):
    e = json.loads(l)
    if "op" in e: sigs[e["sig"]] = e
    else: sigs[e["sig"]]["out"] = e["out"]
calls = np.array([json.loads(l) for l in open(RUN / f"ops_{FOLD}.jsonl")], dtype=np.int64)
calls = calls[np.argsort(calls[:, 1], kind="stable")]
P = np.array([[x if x is not None else -1 for x in json.loads(l)] for l in open(RUN / f"progs_{FOLD}.jsonl")], dtype=np.float64)
RID, BAT, CORES, K, ST, EN = 0, 1, 2, 3, 10, 11
P[:, RID] = np.floor(P[:, RID] / 1024)
T44 = 2.0 ** 44
_, inv = np.unique(P[:, BAT], return_inverse=True)
top = np.full(inv.max() + 1, -np.inf); np.maximum.at(top, inv, P[:, ST]); top = top[inv]
for c in (ST, EN): P[:, c] += np.where(top - P[:, c] > T44 / 2, T44, 0.0)
P[:, K] += np.where(P[:, K] > 2.0 ** 62, T44 - 2.0 ** 64, 0.0)
bad = P[:, K] > 1e9  # stale-high-word wraps: drop (reported)
idx = np.searchsorted(calls[:, 1], P[:, RID], side="right") - 1
ok = (idx >= 0) & (P[:, RID] < calls[np.clip(idx, 0, None), 2]) & ~bad
print(f"programs {len(P)} attributed {ok.sum()} dropped-wrap {bad.sum()}")
P, idx = P[ok], idx[ok]
steps = calls[:, 4]
nsteps = int(sys.argv[5]) if len(sys.argv) > 5 else 1000  # denoise steps x samples-batches a fold (200)
pat = re.compile(r"(tenstorrent|recentre)\.py:(\d+):(\w+)")

def key(sig):
    s = sigs[sig]; frames = s.get("site", [])
    inblk = [f for f in frames if (m := pat.match(f)) and (m[1] == "recentre" or LO <= int(m[2]) <= HI)]
    if not inblk: return None
    caller = "<".join(f for f in frames if not f.startswith("tenstorrent.py"))[:60]
    shp = [a["T"]["shape"] for a in s.get("args", []) if isinstance(a, dict) and "T" in a]
    dt = [a["T"]["dtype"][:4] for a in s.get("args", []) if isinstance(a, dict) and "T" in a]
    return (s["op"], inblk[0], caller, str(shp)[:70], ",".join(dt))

agg = collections.defaultdict(lambda: [0.0, 0, set(), []])
tot_step = 0.0
for p, i in zip(P, idx):
    tot_step += p[K]
    k = key(int(calls[i, 0]))
    if k is None: continue
    a = agg[k]; a[0] += p[K]; a[1] += 1; a[2].add(int(calls[i, 1])); a[3].append(p[CORES])
print(f"denoise steps {nsteps}, all denoise kernel time {tot_step/1e9:.3f} s ({tot_step/1e6/max(nsteps,1):.2f} ms/step)")
rows = sorted(agg.items(), key=lambda kv: -kv[1][0])
blk = sum(v[0] for _, v in rows)
print(f"block total {blk/1e9:.3f} s/fold, {blk/1e6/max(nsteps,1):.2f} ms/step")
print("s/fold | ms/step | calls | us/call | cores | op | block line | caller | shapes | dtypes")
for k, v in rows:
    n = len(v[2])
    print(f"{v[0]/1e9:6.3f} | {v[0]/1e6/nsteps:6.2f} | {n:6d} | {v[0]/1e3/max(n,1):7.1f} | {int(np.median(v[3])):3d} | {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[4]}")
