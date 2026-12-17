#!/usr/bin/env python3
"""Join two `smoke_sizes.py` runs (lever off vs on): per size, whether every fold came back finite, whether the
lever engaged, and how far the structure moved after a rigid (Kabsch) alignment.

The smoke is the hard-stop check -- every size users get today still folds, and the bfp8 bias is taken exactly
where the column guard allows it -- not the accuracy decision, which only the 44-fold grade makes. The aligned
deviation is printed for context: raw coordinates differ by a global rotation, so unaligned numbers mean nothing.
`--expect-decline` names the sizes whose padded mask is not 16-aligned, where the lever MUST keep bf16."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--off", type=Path, required=True)
    ap.add_argument("--on", type=Path, required=True)
    ap.add_argument("--expect-decline", default="500", help="sizes where dit_bias8 must decline the cast")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    import numpy
    off, on = json.loads(a.off.read_text()), json.loads(a.on.read_text())
    zo, zn = numpy.load(a.off.with_suffix(".npz")), numpy.load(a.on.with_suffix(".npz"))
    decline = {int(x) for x in a.expect_decline.split(",") if x}
    rows, ok = [], True
    for S in off["sizes"]:
        if S not in on["sizes"]:
            continue
        o, n = off["sizes"][S], on["sizes"][S]
        x, y = zo[f"s{S}"], zn[f"s{S}"]
        xc, yc = x - x.mean(0), y - y.mean(0)
        u, _, vt = numpy.linalg.svd(xc.T @ yc)
        d = numpy.sign(numpy.linalg.det(u @ vt))
        rot = u @ numpy.diag([1.0, 1.0, d]) @ vt
        dist = numpy.linalg.norm(yc - xc @ rot, axis=-1)
        rms, mx = float(numpy.sqrt((dist ** 2).mean())), float(dist.max())
        staged = (n.get("bias8") or [0, 0])[0] > 0
        row = dict(S=int(S), identical=o["digest"] == n["digest"], finite=o["finite"] and n["finite"],
                   bias8_on=n.get("bias8"), lever_engaged=staged,
                   aligned_rms_a=round(rms, 3), aligned_max_a=round(mx, 3),
                   off_s=o["wall_s"], on_s=n["wall_s"])
        row["ok"] = bool(row["finite"] and (staged != (int(S) in decline)))
        ok &= row["ok"]
        rows.append(row)
        print(json.dumps(row), flush=True)
    res = dict(expect_decline=sorted(decline), verdict="PASS" if ok else "FAIL", rows=rows,
               off=str(a.off), on=str(a.on), git_off=off.get("git"), git_on=on.get("git"))
    print(f"SMOKE {res['verdict']}")
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
