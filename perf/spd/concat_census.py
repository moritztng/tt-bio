"""Does a tt-bio command issue two ttnn.concat calls that can share a program-cache entry?

Measured on ttnn 0.68 (Wormhole): three [N,U] parts at dim=1 and three [1,1,N,U] parts at dim=1 hit one entry, and
whichever runs second returns garbage for the life of the device. ttnn lifts every concat to rank 4 itself, so the
pair is "equal 4-D part shapes, different 4-D dim". This runs any tt-bio command in-process with ttnn.concat recorded
and reports every such pair, plus calls that differ in rank alone (same 4-D dim), which the source says are safe.

    python perf/spd/concat_census.py --out census.json -- predict in.yaml --model boltz2 ...

Exit code 1 when a different-dim pair was seen."""
import argparse, json, sys
from collections import defaultdict


def signature(shapes, dim, dtype="", layout=""):
    """(key, dim4, rank): key is what two calls must share to be candidates."""
    rank = len(shapes[0])
    parts = tuple((1,) * (4 - rank) + tuple(int(v) for v in s) for s in shapes)
    return (parts, str(dtype), str(layout)), (dim % rank) + 4 - rank, rank


def pairs(calls):
    """calls: {(key, dim4, rank): count}. Returns (different_dim, rank_only) lists of JSON-able groups."""
    by_key = defaultdict(lambda: defaultdict(set))
    for (key, dim4, rank) in calls:
        by_key[key][dim4].add(rank)
    different_dim, rank_only = [], []
    for (parts, dtype, layout), dims in by_key.items():
        row = {"parts": [list(p) for p in parts], "dtype": dtype, "layout": layout,
               "dims": {str(d): sorted(r) for d, r in sorted(dims.items())}}
        if len(dims) > 1:
            different_dim.append(row)
        elif any(len(r) > 1 for r in dims.values()):
            rank_only.append(row)
    return different_dim, rank_only


def record(calls):
    """Wrap ttnn.concat so every call lands in `calls`. Ranks above 4 are skipped: ttnn does not lift those."""
    import ttnn
    stock = ttnn.concat

    def concat(tensors, dim=0, *args, **kwargs):
        try:
            shapes = [tuple(t.shape) for t in tensors]
            if shapes and len(shapes[0]) <= 4:
                calls[signature(shapes, dim, tensors[0].dtype, tensors[0].layout)] += 1
        except Exception as e:                      # the census never changes what the fold does
            calls[(("unreadable", repr(e)), -1, -1)] += 1
        return stock(tensors, dim, *args, **kwargs)

    ttnn.concat = concat


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the tt-bio command line")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    calls = defaultdict(int)
    record(calls)
    from tt_bio.main import cli
    rc = 0
    try:
        cli.main(args=cmd, standalone_mode=False)
    except SystemExit as e:
        rc = e.code or 0
    finally:
        different_dim, rank_only = pairs(calls)
        json.dump({"cmd": cmd, "rc": rc, "calls": sum(calls.values()), "signatures": len(calls),
                   "different_dim": different_dim, "rank_only": rank_only}, open(a.out, "w"), indent=1)
        print(f"concat census: {sum(calls.values())} calls, {len(calls)} signatures, "
              f"{len(different_dim)} different-dim groups, {len(rank_only)} rank-only groups -> {a.out}", flush=True)
    sys.exit(1 if different_dim else rc)


if __name__ == "__main__":
    main()
