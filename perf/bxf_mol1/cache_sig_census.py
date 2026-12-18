#!/usr/bin/env python3
"""Program-cache signature census for a served Mol-1 panel (BXF ruling 1219b, item 3).

Answers one question with the engine's own helpers, on the host, with no device:
how often do two served requests share a program-cache signature, under the shipped
raw-shape key and under each candidate device-shape bucketing policy, and what does
the padding each policy implies cost in rows of extra work?

Input is the jsonl a multitarget_cache_ab.py leg writes (it records n_tokens, n_atoms,
msa_rows per fold), or an explicit --panel of `name:atoms:msa_rows` triples.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def pow2_rung(n: int, floor: int = 1024) -> int:
    r = floor
    while r < n:
        r *= 2
    return r


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tree", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--jsonl", type=Path, nargs="*", default=[])
    ap.add_argument("--panel", nargs="*", default=[], help="name:atoms:msa_rows")
    ap.add_argument("--json-out", type=Path, default=None)
    a = ap.parse_args()
    sys.path.insert(0, str(a.tree.resolve()))
    from tt_bio.token_axis import bounded_rows

    panel: dict[str, tuple[int, int]] = {}
    for p in a.jsonl:
        for line in Path(p).read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            if "n_atoms" in d and "msa_rows" in d:
                panel.setdefault(d["input"], (int(d["n_atoms"]), int(d["msa_rows"])))
    for s in a.panel:
        name, atoms, rows = s.split(":")
        panel.setdefault(name, (int(atoms), int(rows)))
    if not panel:
        ap.error("no targets: pass --jsonl and/or --panel")

    names = sorted(panel)
    policies = {
        "raw (shipped)": lambda n, m: (n, m),
        "atoms->bounded_rows": lambda n, m: (bounded_rows(n), m),
        "atoms+msa->bounded_rows": lambda n, m: (bounded_rows(n), bounded_rows(m)),
        "atoms->bounded_rows, msa->pow2": lambda n, m: (bounded_rows(n), pow2_rung(m)),
        "atoms->bounded_rows, msa->panel max": lambda n, m: (bounded_rows(n), max(v[1] for v in panel.values())),
    }

    out = {"panel": {k: {"atoms": v[0], "msa_rows": v[1]} for k, v in panel.items()}, "policies": {}}
    print(f"panel: {len(names)} targets")
    for n in names:
        print(f"  {n:12s} atoms={panel[n][0]:6d} msa_rows={panel[n][1]:6d}")
    print()
    hdr = f"{'policy':36s} {'distinct':>8s} {'collide':>8s} {'atom pad':>9s} {'msa pad':>9s}"
    print(hdr)
    print("-" * len(hdr))
    for label, f in policies.items():
        sigs = [f(*panel[n]) for n in names]
        distinct = len(set(sigs))
        collide = 1.0 - distinct / len(sigs)
        atom_pad = sum(s[0] for s in sigs) / sum(panel[n][0] for n in names) - 1.0
        msa_pad = sum(s[1] for s in sigs) / sum(panel[n][1] for n in names) - 1.0
        print(f"{label:36s} {distinct:8d} {collide*100:7.1f}% {atom_pad*100:8.1f}% {msa_pad*100:8.1f}%")
        out["policies"][label] = {
            "distinct_signatures": distinct,
            "collision_rate": round(collide, 4),
            "atom_row_overhead": round(atom_pad, 4),
            "msa_row_overhead": round(msa_pad, 4),
            "signatures": {n: list(s) for n, s in zip(names, sigs)},
        }
    if a.json_out:
        a.json_out.parent.mkdir(parents=True, exist_ok=True)
        a.json_out.write_text(json.dumps(out, indent=2) + "\n")
        print(f"\nwrote {a.json_out}")


if __name__ == "__main__":
    main()
