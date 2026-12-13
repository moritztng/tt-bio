"""Does a tt-bio command issue two ttnn.concat calls that can share a program-cache entry?

Measured on ttnn 0.68 (Wormhole): three [N,U] parts at dim=1 and three [1,1,N,U] parts at dim=1 hit one entry, and
whichever runs second returns garbage for the life of the device. ttnn lifts every concat to rank 4 itself, so the
pair is "equal 4-D part shapes, different 4-D dim". This runs any tt-bio command with ttnn.concat recorded and
reports every such pair, plus calls that differ in rank alone (same 4-D dim), which the source says are safe.

    python perf/spd/concat_census.py --out census.json -- predict in.yaml --model boltz2 ...

`predict` folds in spawned workers, so a wrapper installed in this process alone sees no call. The tool therefore
puts a sitecustomize on PYTHONPATH that hooks ttnn in every python process of the run; each appends its first-seen
signatures to one log, folded here at the end.

Exit code 1 when a different-dim pair was seen, 3 when no process recorded a concat (a blind run proves nothing)."""
import argparse, json, os, sys, tempfile
from collections import defaultdict

LOG_ENV = "CONCAT_CENSUS_LOG"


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


def hook(log):
    """Wrap ttnn.concat when this process imports ttnn; first-seen signatures go to `log`, one JSON line each."""
    import importlib.abc, importlib.util

    def write(**row):
        with open(log, "a") as f:
            f.write(json.dumps({"pid": os.getpid(), **row}) + "\n")

    def wrap(ttnn):
        stock, seen = ttnn.concat, set()

        def concat(tensors, dim=0, *args, **kwargs):
            try:
                shapes = [tuple(int(v) for v in t.shape) for t in tensors]
                sig = (tuple(shapes), int(dim), str(tensors[0].dtype), str(tensors[0].layout))
                if sig not in seen:
                    seen.add(sig)
                    write(shapes=shapes, dim=int(dim), dtype=sig[2], layout=sig[3])
            except Exception as e:                  # the census never changes what the fold does
                write(unreadable=repr(e))
            return stock(tensors, dim, *args, **kwargs)

        ttnn.concat = concat
        write(hooked=True)

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path, target=None):
            if name != "ttnn":
                return None
            sys.meta_path.remove(self)
            spec = importlib.util.find_spec(name)
            if spec is None:                        # no ttnn here: the import fails as it would unhooked
                return None
            exec_module = spec.loader.exec_module

            def patched(module):
                exec_module(module)
                wrap(module)
            spec.loader.exec_module = patched
            return spec

    sys.meta_path.insert(0, Finder())


def report(rows):
    """Fold the log rows of every process into one census. Ranks above 4 are skipped: ttnn does not lift those."""
    calls = {signature(r["shapes"], r["dim"], r["dtype"], r["layout"])
             for r in rows if "shapes" in r and r["shapes"] and len(r["shapes"][0]) <= 4}
    different_dim, rank_only = pairs(calls)
    return {"hooked_processes": len({r["pid"] for r in rows if r.get("hooked")}),
            "concat_processes": len({r["pid"] for r in rows if "shapes" in r}),
            "unreadable": sum("unreadable" in r for r in rows), "signatures": len(calls),
            "different_dim": different_dim, "rank_only": rank_only}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", required=True)
    ap.add_argument("cmd", nargs=argparse.REMAINDER, help="-- then the tt-bio command line")
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd[:1] == ["--"] else a.cmd
    with tempfile.TemporaryDirectory(prefix="concat_census_") as tmp:
        log = os.path.join(tmp, "log.jsonl")
        with open(os.path.join(tmp, "sitecustomize.py"), "w") as f:
            f.write(f"import os, sys\nif os.environ.get({LOG_ENV!r}):\n    sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})\n"
                    f"    import concat_census\n    concat_census.hook(os.environ[{LOG_ENV!r}])\n")
        os.environ[LOG_ENV] = log
        os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, [tmp, os.environ.get("PYTHONPATH")]))
        hook(log)
        from tt_bio.main import cli
        rc = 0
        try:
            cli.main(args=cmd, standalone_mode=False)
        except SystemExit as e:
            rc = e.code or 0
        finally:
            rows = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
            out = {"cmd": cmd, "rc": rc, **report(rows)}
            json.dump(out, open(a.out, "w"), indent=1)
            print(f"concat census: {out['signatures']} signatures in {out['concat_processes']} of "
                  f"{out['hooked_processes']} hooked processes, {len(out['different_dim'])} different-dim groups, "
                  f"{len(out['rank_only'])} rank-only groups -> {a.out}", flush=True)
    sys.exit(1 if out["different_dim"] else rc or (0 if out["signatures"] else 3))


if __name__ == "__main__":
    main()
