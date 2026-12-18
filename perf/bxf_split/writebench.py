"""Time and digest RFD4 CIF writes on the host alone, from a captured engine output (bxf-split).

Variants, each `--calls` back-to-back design calls written into fresh directories:
  scoped   what `rfd4.design` does today: start_writer before the (simulated) design, write_designs,
           then writer_scope tears the pool and its forkserver down at the end of the call
  kept     the same writes on one pool kept across calls (torn down once, at the end)
  inproc   every design written in this process, one after another (the 1-design path)
The simulated design is a sleep of `--design_s`, long enough for the forkserver preload (~3 s).
Prints per call: write wall, teardown wall, main-thread CPU, and a sha256 of every CIF.
"""
from __future__ import annotations

import argparse, hashlib, json, statistics, sys, tempfile, time
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tree", type=Path, required=True)
    ap.add_argument("--capture", type=Path, required=True)
    ap.add_argument("--variants", default="scoped,kept,inproc")
    ap.add_argument("--calls", type=int, default=5)
    ap.add_argument("--design_s", type=float, default=8.0)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    tree = a.tree.resolve()
    sys.path[:0] = [str(tree)]
    import torch
    import tt_bio.rfd4.io as IO
    assert Path(IO.__file__).resolve().is_relative_to(tree), IO.__file__
    cap = torch.load(a.capture, weights_only=False)
    output, features, atom_array, names = cap["output"], cap["features"], cap["atom_array"], cap["names"]
    root = Path(tempfile.mkdtemp(prefix="bxf-split-wb-"))
    rec = {"capture": str(a.capture), "designs": len(names), "design_s": a.design_s, "variants": {}}

    def digest(paths):
        # `_entry.time` is the wall clock of the write; every other byte must match
        return [hashlib.sha256(b"".join(ln for ln in Path(p).read_bytes().splitlines(True)
                                         if not ln.startswith(b"_entry.time"))).hexdigest()[:16]
                for p in paths]

    def call(v, i):
        out = root / v / f"c{i}"
        paths = [out / n for n in names]
        t0, c0 = time.perf_counter(), time.thread_time()
        if v == "inproc":
            written = [IO.write_design(output, features, atom_array, p, row=k) for k, p in enumerate(paths)]
        else:
            written = IO.write_designs(output, features, atom_array, paths)
        t1, c1 = time.perf_counter(), time.thread_time()
        return {"write_s": round(t1 - t0, 4), "write_cpu_s": round(c1 - c0, 4), "sha": digest(written)}

    for v in a.variants.split(","):
        rows = []
        if v == "kept":
            IO.start_writer(len(names)); time.sleep(a.design_s)
        for i in range(a.calls):
            if v == "scoped":
                with IO.writer_scope():
                    IO.start_writer(len(names)); time.sleep(a.design_s)
                    r = call(v, i)
                    t = time.perf_counter()
                r["close_s"] = round(time.perf_counter() - t, 4)
            else:
                if v == "kept":
                    time.sleep(a.design_s)
                r = call(v, i)
                r["close_s"] = 0.0
            r["loadavg"] = open("/proc/loadavg").read().split()[:3]
            print(v, json.dumps(r), flush=True)
            rows.append(r)
        if v == "kept":
            t = time.perf_counter(); IO.close_writers(); print("kept final close", round(time.perf_counter() - t, 4))
        warm = rows[1:] or rows
        rec["variants"][v] = {"calls": rows,
                              "median_warm": {k: statistics.median(r[k] for r in warm)
                                              for k in ("write_s", "write_cpu_s", "close_s")}}
        a.out.write_text(json.dumps(rec, indent=1) + "\n")
    shas = {v: [r["sha"] for r in d["calls"]] for v, d in rec["variants"].items()}
    flat = {tuple(s) for calls in shas.values() for s in calls}
    rec["identical_across_all"] = len(flat) == 1
    a.out.write_text(json.dumps(rec, indent=1) + "\n")
    print("identical_across_all", rec["identical_across_all"], json.dumps({v: d["median_warm"] for v, d in rec["variants"].items()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
