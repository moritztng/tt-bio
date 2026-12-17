#!/usr/bin/env python3
"""Compare every tensor in shard 1 of two hub checkpoints without storing them.

Biohub claims ESMFold2.1 changes only the confidence head. File hashes cannot check that:
shard 1 carries the whole model bar most of the ESMC LM, and the Cutoff2025 variants (a full
retrain) also differ only in shard 1. So stream both shards in lockstep and hash per tensor.
"""
import hashlib, json, struct, sys, urllib.request

BLOCK = 1 << 23


def _open(url, start=None, end=None):
    h = {"User-Agent": "tt-bio-weights-audit"}
    if start is not None:
        h["Range"] = f"bytes={start}-{end}"
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)


def header(url):
    n = struct.unpack("<Q", _open(url, 0, 7).read(8))[0]
    return json.loads(_open(url, 8, 8 + n - 1).read(n)), 8 + n


def main(repo_a, rev_a, repo_b, rev_b, shard, out):
    fn = f"model-{shard:05d}-of-00006.safetensors"
    ua = f"https://huggingface.co/{repo_a}/resolve/{rev_a}/{fn}"
    ub = f"https://huggingface.co/{repo_b}/resolve/{rev_b}/{fn}"
    ha, offa = header(ua)
    hb, offb = header(ub)
    ha.pop("__metadata__", None)
    hb.pop("__metadata__", None)
    if ha.keys() != hb.keys():
        print("KEY SETS DIFFER", file=sys.stderr)
        json.dump({"error": "key sets differ",
                   "only_a": sorted(ha.keys() - hb.keys()),
                   "only_b": sorted(hb.keys() - ha.keys())}, open(out, "w"), indent=1)
        return 2
    # Lockstep streaming needs the same byte layout; check it before trusting a single pass.
    layout = all(ha[k]["data_offsets"] == hb[k]["data_offsets"] and ha[k]["shape"] == hb[k]["shape"]
                 and ha[k]["dtype"] == hb[k]["dtype"] for k in ha)
    if not layout or offa != offb:
        print("LAYOUT DIFFERS -- lockstep invalid", file=sys.stderr)
        json.dump({"error": "layout differs"}, open(out, "w"), indent=1)
        return 2
    spans = sorted(((v["data_offsets"][0], v["data_offsets"][1], k) for k, v in ha.items()))
    total = spans[-1][1]
    ra, rb = _open(ua, offa, offa + total - 1), _open(ub, offb, offb + total - 1)
    res, pos, done = {}, 0, 0
    for s, e, name in spans:
        assert s == pos, (s, pos)
        da, db = hashlib.sha256(), hashlib.sha256()
        left = e - s
        while left:
            n = min(BLOCK, left)
            ba, bb = ra.read(n), rb.read(n)
            if len(ba) != n or len(bb) != n:
                raise IOError(f"short read at {name}: {len(ba)}/{len(bb)} of {n}")
            da.update(ba)
            db.update(bb)
            left -= n
        res[name] = da.hexdigest() == db.hexdigest()
        pos = e
        done += 1
        if done % 100 == 0:
            print(f"{done}/{len(spans)} tensors, {pos/1e9:.2f} GB", flush=True)
    same = [k for k, v in res.items() if v]
    diff = [k for k, v in res.items() if not v]
    json.dump({"repo_a": f"{repo_a}@{rev_a}", "repo_b": f"{repo_b}@{rev_b}", "shard": shard,
               "identical": len(same), "differing": len(diff), "differing_tensors": sorted(diff)},
              open(out, "w"), indent=1)
    print(f"identical {len(same)}  differing {len(diff)}")
    pref = {}
    for k in diff:
        pref[k.split(".")[0]] = pref.get(k.split(".")[0], 0) + 1
    print("differing by module:", pref)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4], int(sys.argv[5]), sys.argv[6]))
