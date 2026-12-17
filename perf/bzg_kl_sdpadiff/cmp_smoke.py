#!/usr/bin/env python3
"""Join two `smoke_sizes.py` runs (lever off vs on): per size the digests, whether the lever engaged, and the
coordinate deviation in Angstrom. Prints one line per size and a PASS/FAIL against --bar (the 512 kill bar)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--bar", type=float, default=0.60, help="per-size RMS deviation kill bar, Angstrom")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import numpy
    off, on = json.loads(a.off.read_text()), json.loads(a.on.read_text())
    zo, zn = numpy.load(a.off.with_suffix(".npz")), numpy.load(a.on.with_suffix(".npz"))
    rows, ok = [], True
    for S in off["sizes"]:
        if S not in on["sizes"]:
            continue
        o, n = off["sizes"][S], on["sizes"][S]
        d = zn[f"s{S}"] - zo[f"s{S}"]
        dist = numpy.linalg.norm(d, axis=-1)
        rms, mx = float(numpy.sqrt((dist ** 2).mean())), float(dist.max())
        row = dict(S=int(S), identical=o["digest"] == n["digest"], finite=o["finite"] and n["finite"],
                   bias8_on=n.get("bias8"), rms_a=round(rms, 4), max_a=round(mx, 4),
                   off_s=o["wall_s"], on_s=n["wall_s"])
        staged = (n.get("bias8") or [0, 0])[0] > 0
        row["lever_engaged"] = staged
        row["ok"] = bool(row["finite"] and (rms <= a.bar) and (staged or row["identical"]))
        ok &= row["ok"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = dict(bar_a=a.bar, verdict="PASS" if ok else "FAIL", rows=rows,
               off=str(a.off), on=str(a.on), git_off=off.get("git"), git_on=on.get("git"))
    print(f"SMOKE {res['verdict']}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
